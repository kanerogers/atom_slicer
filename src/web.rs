use std::convert::Infallible;
use std::fs;
use std::net::{IpAddr, Ipv4Addr, SocketAddr, UdpSocket};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use anyhow::{Context, Result};
use axum::body::Body;
use axum::extract::{Path, State};
use axum::http::{HeaderMap, HeaderValue, StatusCode, header};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use hyper_util::rt::{TokioExecutor, TokioIo};
use hyper_util::server::conn::auto::Builder as AutoConnBuilder;
use hyper_util::service::TowerToHyperService;
use rustls::ServerConfig;
use rustls::pki_types::pem::PemObject;
use rustls::pki_types::{CertificateDer, PrivateKeyDer};
use serde_json::json;
use tokio::net::TcpListener;
use tokio::sync::{mpsc, watch};
use tokio_rustls::TlsAcceptor;
use tokio_stream::wrappers::ReceiverStream;

use crate::camera::{CameraHub, now_unix_ms};
use crate::job_analyzer::JobAnalyzer;
use crate::lan::{Printer, settings_path};
use crate::telemetry::{ControlAction, TelemetryHub};

const INDEX_HTML: &str = include_str!("../web/index.html");
const APP_CSS: &str = include_str!("../web/app.css");
const APP_JS: &str = include_str!("../web/app.js");
const MANIFEST_JSON: &str = include_str!("../web/manifest.webmanifest");
const ICON_SVG: &str = include_str!("../web/icon.svg");

#[derive(Clone)]
struct AppState {
    telemetry: Arc<TelemetryHub>,
    camera: Arc<CameraHub>,
    jobs: Arc<JobAnalyzer>,
    started_ms: u64,
    lan_urls: Vec<String>,
    https_url: Option<String>,
    read_only: bool,
}

pub fn run(
    bind: SocketAddr,
    tls_bind: Option<SocketAddr>,
    public_bind: Option<SocketAddr>,
) -> Result<()> {
    let printer = Printer::configured()?;
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .context("build tokio runtime")?;

    rt.block_on(async move {
        let camera = CameraHub::spawn(printer.clone());
        let jobs = JobAnalyzer::spawn(printer.clone());
        let telemetry = TelemetryHub::spawn(printer.clone(), Arc::clone(&camera), Arc::clone(&jobs));

        let http_listener = TcpListener::bind(bind)
            .await
            .with_context(|| format!("bind HTTP server on {bind}"))?;
        let http_addr = http_listener.local_addr()?;

        let (lan_ip, mdns_host) = discover_network_identity();
        let mut lan_urls = Vec::new();
        let mut https_url = None;

        let tls_setup = if let Some(tbind) = tls_bind {
            let tls_listener = TcpListener::bind(tbind)
                .await
                .with_context(|| format!("bind HTTPS server on {tbind}"))?;
            let tls_addr = tls_listener.local_addr()?;
            let tls_config = load_or_generate_tls(lan_ip, mdns_host.as_deref())?;
            let acceptor = TlsAcceptor::from(Arc::new(tls_config));
            if let Some(ip) = lan_ip {
                let u = format!("https://{ip}:{}", tls_addr.port());
                https_url = Some(u.clone());
                lan_urls.push(u);
            }
            if let Some(host) = &mdns_host {
                let u = format!("https://{host}.local:{}", tls_addr.port());
                if https_url.is_none() {
                    https_url = Some(u.clone());
                }
                lan_urls.push(u);
            }
            Some((tls_listener, tls_addr, acceptor))
        } else {
            None
        };

        if let Some(ip) = lan_ip {
            lan_urls.push(format!("http://{ip}:{}", http_addr.port()));
        }
        if let Some(host) = &mdns_host {
            lan_urls.push(format!("http://{host}.local:{}", http_addr.port()));
        }
        if lan_urls.is_empty() {
            lan_urls.push(format!("http://127.0.0.1:{}", http_addr.port()));
        }

        let public_listener = if let Some(pbind) = public_bind {
            let l = TcpListener::bind(pbind)
                .await
                .with_context(|| format!("bind public read-only server on {pbind}"))?;
            let addr = l.local_addr()?;
            Some((l, addr))
        } else {
            None
        };

        eprintln!("atom_slicer daemon listening:");
        eprintln!("  HTTP  -> http://{http_addr} (LAN full control)");
        if let Some((_, tls_addr, _)) = &tls_setup {
            eprintln!("  HTTPS -> https://{tls_addr} (LAN WebGPU secure context)");
        }
        if let Some((_, pub_addr)) = &public_listener {
            eprintln!("  PUBLIC-> http://{pub_addr} (strict read-only tunnel upstream)");
        }
        for url in &lan_urls {
            eprintln!("  mobile HUD -> {url}");
        }

        let lan_state = AppState {
            telemetry: Arc::clone(&telemetry),
            camera: Arc::clone(&camera),
            jobs: Arc::clone(&jobs),
            started_ms: now_unix_ms(),
            lan_urls: lan_urls.clone(),
            https_url: https_url.clone(),
            read_only: false,
        };

        let app = build_router(lan_state);

        let (shutdown_tx, shutdown_rx) = watch::channel(false);

        let tls_task = tls_setup.map(|(listener, _addr, acceptor)| {
            let tls_app = app.clone();
            let mut rx = shutdown_rx.clone();
            tokio::spawn(async move {
                serve_tls(listener, acceptor, tls_app, &mut rx).await;
            })
        });

        let public_task = public_listener.map(|(listener, _addr)| {
            let pub_state = AppState {
                telemetry,
                camera,
                jobs,
                started_ms: now_unix_ms(),
                lan_urls: Vec::new(),
                https_url: None,
                read_only: true,
            };
            let pub_app = build_router(pub_state);
            let mut rx = shutdown_rx.clone();
            tokio::spawn(async move {
                let _ = axum::serve(listener, pub_app)
                    .with_graceful_shutdown(async move {
                        let _ = rx.changed().await;
                    })
                    .await;
            })
        });

        let http_shutdown = async move {
            shutdown_signal().await;
            let _ = shutdown_tx.send(true);
        };

        axum::serve(http_listener, app)
            .with_graceful_shutdown(http_shutdown)
            .await
            .context("HTTP server error")?;

        if let Some(handle) = tls_task {
            let _ = tokio::time::timeout(Duration::from_secs(2), handle).await;
        }
        if let Some(handle) = public_task {
            let _ = tokio::time::timeout(Duration::from_secs(2), handle).await;
        }

        Ok(())
    })
}

fn build_router(state: AppState) -> Router {
    let base = Router::new()
        .route("/", get(serve_index))
        .route("/app.css", get(serve_css))
        .route("/app.js", get(serve_js))
        .route("/manifest.webmanifest", get(serve_manifest))
        .route("/icon.svg", get(serve_icon))
        .route("/api/health", get(api_health))
        .route("/api/state", get(api_state))
        .route("/api/events", get(api_events))
        .route("/api/job/analysis", get(api_job_analysis))
        .route("/api/job/geometry", get(api_job_geometry))
        .route("/api/job/thumbnail", get(api_job_thumbnail))
        .route("/api/camera/frame", get(api_camera_frame))
        .route("/api/camera/stream", get(api_camera_stream))
        .route("/api/camera/timelapse", get(api_timelapse_list))
        .route("/api/camera/timelapse/{id}", get(api_timelapse_frame));

    let router = if state.read_only {
        base.route("/api/control", post(api_control_forbidden))
    } else {
        base.route("/api/control", post(api_control))
    };

    router.with_state(state)
}

async fn serve_tls(
    listener: TcpListener,
    acceptor: TlsAcceptor,
    app: Router,
    shutdown: &mut watch::Receiver<bool>,
) {
    loop {
        let accepted = tokio::select! {
            res = listener.accept() => res,
            _ = shutdown.changed() => break,
        };
        let Ok((stream, _peer)) = accepted else {
            continue;
        };
        let acceptor = acceptor.clone();
        let service = app.clone();
        tokio::spawn(async move {
            let Ok(tls_stream) = acceptor.accept(stream).await else {
                return;
            };
            let io = TokioIo::new(tls_stream);
            let hyper_svc = TowerToHyperService::new(service);
            let _ = AutoConnBuilder::new(TokioExecutor::new())
                .serve_connection(io, hyper_svc)
                .await;
        });
    }
}

fn load_or_generate_tls(lan_ip: Option<Ipv4Addr>, mdns_host: Option<&str>) -> Result<ServerConfig> {
    let config_dir = settings_path()
        .ok()
        .and_then(|p| p.parent().map(PathBuf::from))
        .unwrap_or_else(|| PathBuf::from("/tmp/atom_slicer"));
    let _ = fs::create_dir_all(&config_dir);
    let cert_path = config_dir.join("web-cert.pem");
    let key_path = config_dir.join("web-key.pem");

    let (cert_pem, key_pem) = if cert_path.exists() && key_path.exists() {
        (
            fs::read_to_string(&cert_path).context("read cached web TLS cert")?,
            fs::read_to_string(&key_path).context("read cached web TLS key")?,
        )
    } else {
        let mut sans = vec!["localhost".to_owned(), "127.0.0.1".to_owned()];
        if let Some(ip) = lan_ip {
            sans.push(ip.to_string());
        }
        if let Some(host) = mdns_host {
            sans.push(host.to_owned());
            sans.push(format!("{host}.local"));
        }
        let certified = rcgen::generate_simple_self_signed(sans)
            .context("generate self-signed WebGPU HTTPS certificate")?;
        let cert_pem = certified.cert.pem();
        let key_pem = certified.key_pair.serialize_pem();
        let _ = fs::write(&cert_path, &cert_pem);
        let _ = fs::write(&key_path, &key_pem);
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = fs::set_permissions(&key_path, fs::Permissions::from_mode(0o600));
        }
        (cert_pem, key_pem)
    };

    let certs: Vec<CertificateDer<'static>> = CertificateDer::pem_slice_iter(cert_pem.as_bytes())
        .collect::<Result<Vec<_>, _>>()
        .context("parse web TLS certificate PEM")?;
    let key = PrivateKeyDer::from_pem_slice(key_pem.as_bytes())
        .context("parse web TLS private key PEM")?;

    let provider = Arc::new(rustls::crypto::aws_lc_rs::default_provider());
    let mut cfg = ServerConfig::builder_with_provider(provider)
        .with_safe_default_protocol_versions()
        .context("configure TLS versions")?
        .with_no_client_auth()
        .with_single_cert(certs, key)
        .context("configure server TLS identity")?;
    cfg.alpn_protocols = vec![b"h2".to_vec(), b"http/1.1".to_vec()];
    Ok(cfg)
}

async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    #[cfg(unix)]
    let terminate = async {
        if let Ok(mut sig) =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        {
            sig.recv().await;
        }
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => {},
        _ = terminate => {},
    }
    eprintln!("atom_slicer daemon shutting down");
}

fn discover_network_identity() -> (Option<Ipv4Addr>, Option<String>) {
    let lan_ip = UdpSocket::bind("0.0.0.0:0")
        .ok()
        .and_then(|sock| {
            sock.connect("192.168.1.1:80")
                .or_else(|_| sock.connect("1.1.1.1:80"))
                .ok()?;
            match sock.local_addr().ok()?.ip() {
                IpAddr::V4(ip) if !ip.is_loopback() => Some(ip),
                _ => None,
            }
        });
    let mdns_host = fs::read_to_string("/etc/hostname")
        .ok()
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty());
    (lan_ip, mdns_host)
}

async fn serve_index() -> Response {
    (
        [
            (header::CONTENT_TYPE, "text/html; charset=utf-8"),
            (header::CACHE_CONTROL, "no-cache"),
        ],
        INDEX_HTML,
    )
        .into_response()
}

async fn serve_css() -> Response {
    (
        [
            (header::CONTENT_TYPE, "text/css; charset=utf-8"),
            (header::CACHE_CONTROL, "no-cache"),
        ],
        APP_CSS,
    )
        .into_response()
}

async fn serve_js() -> Response {
    (
        [
            (header::CONTENT_TYPE, "application/javascript; charset=utf-8"),
            (header::CACHE_CONTROL, "no-cache"),
        ],
        APP_JS,
    )
        .into_response()
}

async fn serve_manifest() -> Response {
    (
        [
            (header::CONTENT_TYPE, "application/manifest+json"),
            (header::CACHE_CONTROL, "no-cache"),
        ],
        MANIFEST_JSON,
    )
        .into_response()
}

async fn serve_icon() -> Response {
    (
        [
            (header::CONTENT_TYPE, "image/svg+xml"),
            (header::CACHE_CONTROL, "public, max-age=3600"),
        ],
        ICON_SVG,
    )
        .into_response()
}

async fn api_health(State(state): State<AppState>) -> impl IntoResponse {
    let snap = state.telemetry.snapshot();
    let cam = state.camera.stats();
    let uptime_secs = now_unix_ms().saturating_sub(state.started_ms) / 1000;
    Json(json!({
        "ok": true,
        "read_only": state.read_only,
        "uptime_secs": uptime_secs,
        "mqtt_online": snap.online,
        "printer_state": snap.state,
        "camera_online": cam.online,
        "frame_id": cam.frame_id,
    }))
}

async fn api_state(State(state): State<AppState>) -> impl IntoResponse {
    let telemetry = state.telemetry.snapshot();
    let camera = state.camera.stats();
    let history = state.telemetry.history();
    let events = state.telemetry.events();
    let job = state.jobs.analysis();
    Json(json!({
        "read_only": state.read_only,
        "telemetry": telemetry,
        "camera": camera,
        "job": job,
        "history": history,
        "events": events,
        "lan_urls": state.lan_urls,
        "https_url": state.https_url,
        "server_ms": now_unix_ms(),
    }))
}

async fn api_job_analysis(State(state): State<AppState>) -> impl IntoResponse {
    Json(state.jobs.analysis())
}

async fn api_job_geometry(State(state): State<AppState>) -> Response {
    let Some(geom) = state.jobs.geometry() else {
        return (StatusCode::NOT_FOUND, "job geometry not ready").into_response();
    };
    let analysis = state.jobs.analysis();
    let mut headers = HeaderMap::new();
    headers.insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("application/octet-stream"),
    );
    headers.insert(
        header::CACHE_CONTROL,
        HeaderValue::from_static("no-cache"),
    );
    if let Ok(v) = HeaderValue::from_str(&analysis.file) {
        headers.insert("x-job-file", v);
    }
    if let Ok(v) = HeaderValue::from_str(&analysis.gpu_segments.to_string()) {
        headers.insert("x-gpu-segments", v);
    }
    (StatusCode::OK, headers, (*geom).clone()).into_response()
}

async fn api_job_thumbnail(State(state): State<AppState>) -> Response {
    let Some(png) = state.jobs.thumbnail() else {
        return (StatusCode::NOT_FOUND, "no embedded thumbnail").into_response();
    };
    (
        StatusCode::OK,
        [
            (header::CONTENT_TYPE, "image/png"),
            (header::CACHE_CONTROL, "no-cache"),
        ],
        (*png).clone(),
    )
        .into_response()
}

async fn api_events(State(state): State<AppState>) -> impl IntoResponse {
    let (tx, rx) = mpsc::channel::<Result<Event, Infallible>>(32);
    let mut telem_rx = state.telemetry.subscribe();
    let mut cam_rx = state.camera.subscribe_pulse();
    let mut job_rx = state.jobs.subscribe();

    let initial_payload = json!({
        "read_only": state.read_only,
        "telemetry": state.telemetry.snapshot(),
        "camera": state.camera.stats(),
        "job": state.jobs.analysis(),
        "history": state.telemetry.history(),
        "events": state.telemetry.events(),
        "lan_urls": state.lan_urls,
        "https_url": state.https_url,
        "server_ms": now_unix_ms(),
    });
    let _ = tx.try_send(Ok(Event::default()
        .event("init")
        .data(initial_payload.to_string())));

    tokio::spawn(async move {
        let mut last_event_id = state
            .telemetry
            .events()
            .last()
            .map(|e| e.id)
            .unwrap_or(0);

        loop {
            tokio::select! {
                res = telem_rx.recv() => {
                    match res {
                        Ok(snap) => {
                            let new_events: Vec<_> = state
                                .telemetry
                                .events()
                                .into_iter()
                                .filter(|e| e.id > last_event_id)
                                .collect();
                            if let Some(last) = new_events.last() {
                                last_event_id = last.id;
                            }
                            let payload = json!({
                                "telemetry": snap,
                                "new_events": new_events,
                                "server_ms": now_unix_ms(),
                            });
                            let ev = Event::default().event("telemetry").data(payload.to_string());
                            if tx.send(Ok(ev)).await.is_err() {
                                break;
                            }
                        }
                        Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => continue,
                        Err(tokio::sync::broadcast::error::RecvError::Closed) => break,
                    }
                }
                res = cam_rx.recv() => {
                    match res {
                        Ok(pulse) => {
                            if let Ok(data) = serde_json::to_string(&pulse) {
                                let ev = Event::default().event("camera").data(data);
                                if tx.send(Ok(ev)).await.is_err() {
                                    break;
                                }
                            }
                        }
                        Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => continue,
                        Err(tokio::sync::broadcast::error::RecvError::Closed) => break,
                    }
                }
                res = job_rx.recv() => {
                    match res {
                        Ok(analysis) => {
                            if let Ok(data) = serde_json::to_string(&analysis) {
                                let ev = Event::default().event("job").data(data);
                                if tx.send(Ok(ev)).await.is_err() {
                                    break;
                                }
                            }
                        }
                        Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => continue,
                        Err(tokio::sync::broadcast::error::RecvError::Closed) => break,
                    }
                }
            }
        }
    });

    Sse::new(ReceiverStream::new(rx)).keep_alive(
        KeepAlive::new()
            .interval(Duration::from_secs(12))
            .text("ping"),
    )
}

async fn api_camera_frame(State(state): State<AppState>) -> Response {
    let Some(frame) = state.camera.latest() else {
        return (StatusCode::SERVICE_UNAVAILABLE, "camera warming up").into_response();
    };
    let mut headers = HeaderMap::new();
    headers.insert(header::CONTENT_TYPE, HeaderValue::from_static("image/jpeg"));
    headers.insert(
        header::CACHE_CONTROL,
        HeaderValue::from_static("no-store, no-cache, must-revalidate"),
    );
    if let Ok(v) = HeaderValue::from_str(&frame.id.to_string()) {
        headers.insert("x-frame-id", v);
    }
    if let Ok(v) = HeaderValue::from_str(&frame.captured_ms.to_string()) {
        headers.insert("x-captured-ms", v);
    }
    (StatusCode::OK, headers, frame.bytes.clone()).into_response()
}

async fn api_camera_stream(State(state): State<AppState>) -> Response {
    let (tx, rx) = mpsc::channel::<Result<Vec<u8>, Infallible>>(4);
    let mut frame_rx = state.camera.subscribe_frames();

    tokio::spawn(async move {
        let mut last_id = 0u64;
        loop {
            let maybe_frame = frame_rx.borrow().clone();
            if let Some(frame) = maybe_frame
                && frame.id != last_id
            {
                last_id = frame.id;
                let mut part = Vec::with_capacity(frame.bytes.len() + 128);
                part.extend_from_slice(
                    format!(
                        "--atomframe\r\nContent-Type: image/jpeg\r\nContent-Length: {}\r\nX-Frame-Id: {}\r\n\r\n",
                        frame.bytes.len(),
                        frame.id
                    )
                    .as_bytes(),
                );
                part.extend_from_slice(&frame.bytes);
                part.extend_from_slice(b"\r\n");
                if tx.send(Ok(part)).await.is_err() {
                    break;
                }
            }
            if frame_rx.changed().await.is_err() {
                break;
            }
        }
    });

    let body = Body::from_stream(ReceiverStream::new(rx));
    let mut headers = HeaderMap::new();
    headers.insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("multipart/x-mixed-replace; boundary=atomframe"),
    );
    headers.insert(
        header::CACHE_CONTROL,
        HeaderValue::from_static("no-store, no-cache"),
    );
    (StatusCode::OK, headers, body).into_response()
}

async fn api_timelapse_list(State(state): State<AppState>) -> impl IntoResponse {
    Json(json!({
        "frames": state.camera.timelapse_index()
    }))
}

async fn api_timelapse_frame(State(state): State<AppState>, Path(id): Path<u64>) -> Response {
    let Some(frame) = state.camera.timelapse_frame(id) else {
        return (StatusCode::NOT_FOUND, "frame evicted or not found").into_response();
    };
    (
        StatusCode::OK,
        [
            (header::CONTENT_TYPE, "image/jpeg"),
            (header::CACHE_CONTROL, "public, max-age=3600"),
        ],
        frame.bytes.clone(),
    )
        .into_response()
}

async fn api_control_forbidden() -> impl IntoResponse {
    (
        StatusCode::FORBIDDEN,
        Json(json!({
            "ok": false,
            "error": "read-only public feed: printer controls are LAN-only"
        })),
    )
}

async fn api_control(
    State(state): State<AppState>,
    Json(action): Json<ControlAction>,
) -> impl IntoResponse {
    if state.read_only {
        return (
            StatusCode::FORBIDDEN,
            Json(json!({
                "ok": false,
                "error": "read-only public feed: printer controls are LAN-only"
            })),
        );
    }
    match state.telemetry.dispatch(action).await {
        Ok(msg) => (StatusCode::OK, Json(json!({ "ok": true, "message": msg }))),
        Err(err) => (
            StatusCode::BAD_GATEWAY,
            Json(json!({ "ok": false, "error": format!("{err:#}") })),
        ),
    }
}

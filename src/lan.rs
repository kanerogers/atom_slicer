use std::fs::File;
use std::net::{IpAddr, SocketAddr, TcpStream};
use std::time::Duration;

use anyhow::{Context, Result, ensure};
use openssl::ssl::{SslConnector, SslMethod, SslStream};
use openssl::x509::X509;
use serde::Deserialize;

pub type Stream = SslStream<TcpStream>;
const TIMEOUT: Duration = Duration::from_secs(15);

#[derive(Deserialize)]
struct Settings {
    ip: IpAddr,
    serial: String,
    access_code: String,
}

pub struct Printer {
    ip: IpAddr,
    pub serial: String,
    pub code: String,
    tls: SslConnector,
}

impl Printer {
    pub fn configured() -> Result<Self> {
        let file =
            File::open("settings.yml").context("open settings.yml in the working directory")?;
        let Settings {
            ip,
            serial,
            access_code: code,
        } = serde_yaml_ng::from_reader(file).context("read settings.yml")?;
        ensure!(
            !serial.is_empty() && serial.bytes().all(|b| b.is_ascii_alphanumeric()),
            "invalid printer serial number"
        );
        ensure!(
            !code.is_empty() && !code.chars().any(char::is_control),
            "invalid printer LAN access code"
        );
        let mut tls = SslConnector::builder(SslMethod::tls_client())?;
        for cert in X509::stack_from_pem(include_bytes!("../assets/bambu-ca.pem"))? {
            tls.cert_store_mut().add_cert(cert)?;
        }
        Ok(Self {
            ip,
            serial,
            code,
            tls: tls.build(),
        })
    }

    pub fn tcp(&self, port: u16) -> Result<TcpStream> {
        let addr = SocketAddr::new(self.ip, port);
        let socket = TcpStream::connect_timeout(&addr, TIMEOUT)
            .with_context(|| format!("could not connect to {addr}"))?;
        socket.set_read_timeout(Some(TIMEOUT))?;
        socket.set_write_timeout(Some(TIMEOUT))?;
        Ok(socket)
    }

    pub fn tls(&self, socket: TcpStream, control: Option<&Stream>) -> Result<Stream> {
        let mut config = self.tls.configure()?;
        if let Some(control) = control
            && let Some(session) = control.ssl().session()
        {
            ensure!(
                std::ptr::eq(control.ssl().ssl_context(), config.ssl_context()),
                "FTPS control socket belongs to a different TLS context"
            );
            // SAFETY: the session came from the same SSL context checked above.
            // Some firmware requires the data socket to resume this session.
            unsafe { config.set_session(session)? };
        }
        config
            .connect(&self.serial, socket)
            .context("printer TLS handshake")
    }
}

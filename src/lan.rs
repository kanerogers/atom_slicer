use std::env;
use std::ffi::OsStr;
use std::fs::File;
use std::io;
use std::net::{IpAddr, SocketAddr, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use anyhow::{Context, Result, bail, ensure};
use rustls::client::danger::{HandshakeSignatureValid, ServerCertVerified, ServerCertVerifier};
use rustls::client::{Resumption, verify_server_cert_signed_by_trust_anchor, verify_server_name};
use rustls::crypto::{WebPkiSupportedAlgorithms, verify_tls13_signature_with_raw_key};
use rustls::pki_types::pem::PemObject;
use rustls::pki_types::{CertificateDer, ServerName, SubjectPublicKeyInfoDer, UnixTime};
use rustls::server::ParsedCertificate;
use rustls::{
    CertificateError, ClientConfig, ClientConnection, DigitallySignedStruct, Error as TlsError,
    RootCertStore, SignatureScheme, StreamOwned,
};
use serde::Deserialize;
use webpki::RawPublicKeyEntity;
use x509_parser::oid_registry::{
    OID_PKCS1_SHA256WITHRSA, OID_PKCS1_SHA384WITHRSA, OID_PKCS1_SHA512WITHRSA,
    OID_SIG_ECDSA_WITH_SHA256, OID_SIG_ECDSA_WITH_SHA384,
};
use x509_parser::prelude::{ASN1Time, FromDer, GeneralName, X509Certificate, X509Version};

pub type Stream = StreamOwned<ClientConnection, TcpStream>;
const TIMEOUT: Duration = Duration::from_secs(15);
const BAMBU_CA: &[u8] = include_bytes!("../assets/bambu-ca.pem");

#[derive(Debug)]
struct PrinterVerifier {
    roots: RootCertStore,
    issuers: Vec<CertificateDer<'static>>,
    algorithms: WebPkiSupportedAlgorithms,
}

impl PrinterVerifier {
    fn verify_v1_certificate(
        &self,
        cert: &X509Certificate<'_>,
        server_name: &ServerName<'_>,
        now: UnixTime,
    ) -> Result<(), TlsError> {
        if !cert.extensions().is_empty() || cert.issuer_uid.is_some() || cert.subject_uid.is_some()
        {
            return Err(CertificateError::BadEncoding.into());
        }
        if !matches_printer_common_name(cert, server_name)? {
            return Err(CertificateError::NotValidForName.into());
        }
        let timestamp = i64::try_from(now.as_secs()).map_err(|_| CertificateError::Expired)?;
        let time = ASN1Time::from_timestamp(timestamp).map_err(|_| CertificateError::Expired)?;
        if time < cert.validity().not_before {
            return Err(CertificateError::NotValidYet.into());
        }
        if time > cert.validity().not_after {
            return Err(CertificateError::Expired.into());
        }
        if cert.signature != cert.signature_algorithm
            || cert.signature_value.unused_bits != 0
            || ![
                OID_PKCS1_SHA256WITHRSA,
                OID_PKCS1_SHA384WITHRSA,
                OID_PKCS1_SHA512WITHRSA,
                OID_SIG_ECDSA_WITH_SHA256,
                OID_SIG_ECDSA_WITH_SHA384,
            ]
            .contains(&cert.signature_algorithm.algorithm)
        {
            return Err(CertificateError::BadSignature.into());
        }
        for issuer in &self.issuers {
            let issuer = parse_certificate(issuer)?;
            if cert.issuer().as_raw() == issuer.subject().as_raw()
                && matches!(issuer.name_constraints(), Ok(None))
                && issuer.validity().is_valid_at(time)
                && cert.verify_signature(Some(issuer.public_key())).is_ok()
            {
                return Ok(());
            }
        }
        Err(CertificateError::UnknownIssuer.into())
    }
}

impl ServerCertVerifier for PrinterVerifier {
    fn verify_server_cert(
        &self,
        end_entity: &CertificateDer<'_>,
        intermediates: &[CertificateDer<'_>],
        server_name: &ServerName<'_>,
        _ocsp_response: &[u8],
        now: UnixTime,
    ) -> Result<ServerCertVerified, TlsError> {
        let identity = parse_certificate(end_entity)?;
        if identity.version() == X509Version::V1 {
            self.verify_v1_certificate(&identity, server_name, now)?;
            return Ok(ServerCertVerified::assertion());
        }
        let cert = ParsedCertificate::try_from(end_entity)?;
        let intermediates = match verify_server_name(&cert, server_name) {
            Ok(()) => intermediates,
            Err(TlsError::InvalidCertificate(
                CertificateError::NotValidForName | CertificateError::NotValidForNameContext { .. },
            )) if matches_printer_common_name(&identity, server_name)? => &[],
            Err(error) => return Err(error),
        };
        verify_server_cert_signed_by_trust_anchor(
            &cert,
            &self.roots,
            intermediates,
            now,
            self.algorithms.all,
        )?;
        Ok(ServerCertVerified::assertion())
    }

    fn verify_tls12_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        signature: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, TlsError> {
        let cert = parse_certificate(cert)?;
        let spki = SubjectPublicKeyInfoDer::from(cert.public_key().raw);
        let public_key =
            RawPublicKeyEntity::try_from(&spki).map_err(|_| CertificateError::BadEncoding)?;
        for (scheme, candidates) in self.algorithms.mapping {
            if *scheme == signature.scheme
                && candidates.iter().any(|algorithm| {
                    public_key
                        .verify_signature(*algorithm, message, signature.signature())
                        .is_ok()
                })
            {
                return Ok(HandshakeSignatureValid::assertion());
            }
        }
        Err(CertificateError::BadSignature.into())
    }

    fn verify_tls13_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        signature: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, TlsError> {
        let cert = parse_certificate(cert)?;
        let spki = SubjectPublicKeyInfoDer::from(cert.public_key().raw);
        verify_tls13_signature_with_raw_key(message, &spki, signature, &self.algorithms)
    }

    fn supported_verify_schemes(&self) -> Vec<SignatureScheme> {
        self.algorithms.supported_schemes()
    }
}

fn parse_certificate<'a>(der: &'a CertificateDer<'_>) -> Result<X509Certificate<'a>, TlsError> {
    let (rest, cert) = X509Certificate::from_der(der).map_err(|_| CertificateError::BadEncoding)?;
    if !rest.is_empty() {
        return Err(CertificateError::BadEncoding.into());
    }
    Ok(cert)
}

fn matches_printer_common_name(
    cert: &X509Certificate<'_>,
    server_name: &ServerName<'_>,
) -> Result<bool, TlsError> {
    let ServerName::DnsName(serial) = server_name else {
        return Ok(false);
    };
    let alt_names = cert
        .subject_alternative_name()
        .map_err(|_| CertificateError::BadEncoding)?;
    if alt_names.is_some_and(|alt| {
        alt.value
            .general_names
            .iter()
            .any(|name| matches!(name, GeneralName::DNSName(_)))
    }) {
        return Ok(false);
    }
    let mut common_names = cert.subject().iter_common_name();
    let common_name = common_names.next().and_then(|name| name.as_str().ok());
    Ok(common_names.next().is_none()
        && common_name.is_some_and(|name| name.eq_ignore_ascii_case(serial.as_ref())))
}

const APP_DIR: &str = "atom_slicer";
const SETTINGS_FILE: &str = "settings.yml";

pub fn settings_path() -> Result<PathBuf> {
    #[cfg(not(windows))]
    {
        resolve_settings_path(
            env::var_os("XDG_CONFIG_HOME").as_deref(),
            env::var_os("HOME").as_deref(),
        )
    }
    #[cfg(windows)]
    {
        resolve_settings_path(
            env::var_os("APPDATA").as_deref(),
            env::var_os("USERPROFILE").as_deref(),
        )
    }
}

#[cfg(not(windows))]
fn resolve_settings_path(
    xdg_config_home: Option<&OsStr>,
    home: Option<&OsStr>,
) -> Result<PathBuf> {
    if let Some(dir) = xdg_config_home
        && Path::new(dir).is_absolute()
    {
        return Ok(PathBuf::from(dir).join(APP_DIR).join(SETTINGS_FILE));
    }
    if let Some(dir) = home
        && !dir.is_empty()
    {
        return Ok(PathBuf::from(dir)
            .join(".config")
            .join(APP_DIR)
            .join(SETTINGS_FILE));
    }
    bail!("could not locate user config directory: set XDG_CONFIG_HOME or HOME")
}

#[cfg(windows)]
fn resolve_settings_path(
    appdata: Option<&OsStr>,
    userprofile: Option<&OsStr>,
) -> Result<PathBuf> {
    if let Some(dir) = appdata
        && !dir.is_empty()
    {
        return Ok(PathBuf::from(dir).join(APP_DIR).join(SETTINGS_FILE));
    }
    if let Some(dir) = userprofile
        && !dir.is_empty()
    {
        return Ok(PathBuf::from(dir)
            .join(".config")
            .join(APP_DIR)
            .join(SETTINGS_FILE));
    }
    bail!("could not locate user config directory: set APPDATA or USERPROFILE")
}

#[derive(Deserialize)]
struct Settings {
    ip: IpAddr,
    serial: String,
    access_code: String,
}

#[derive(Clone)]
pub struct Printer {
    ip: IpAddr,
    pub serial: String,
    pub code: String,
    pub settings_path: PathBuf,
    tls: ClientConfig,
}

impl Printer {
    pub fn configured() -> Result<Self> {
        Self::from_file(settings_path()?)
    }

    fn from_file(path: PathBuf) -> Result<Self> {
        let file = match File::open(&path) {
            Ok(file) => file,
            Err(error) if error.kind() == io::ErrorKind::NotFound => {
                return Err(anyhow::Error::new(error).context(format!(
                    "open {} (create it with ip, serial, and access_code)",
                    path.display()
                )));
            }
            Err(error) => {
                return Err(anyhow::Error::new(error).context(format!("open {}", path.display())));
            }
        };
        let Settings {
            ip,
            serial,
            access_code: code,
        } = serde_yaml_ng::from_reader(file)
            .with_context(|| format!("read {}", path.display()))?;
        ensure!(
            !serial.is_empty() && serial.bytes().all(|b| b.is_ascii_alphanumeric()),
            "invalid printer serial number"
        );
        ensure!(
            !code.is_empty() && !code.chars().any(char::is_control),
            "invalid printer LAN access code"
        );
        let issuers = CertificateDer::pem_slice_iter(BAMBU_CA).collect::<Result<Vec<_>, _>>()?;
        let mut roots = RootCertStore::empty();
        for cert in &issuers {
            roots.add(cert.clone())?;
        }
        let provider = rustls::crypto::aws_lc_rs::default_provider();
        let verifier = PrinterVerifier {
            roots,
            issuers,
            algorithms: provider.signature_verification_algorithms,
        };
        let tls = ClientConfig::builder_with_provider(Arc::new(provider))
            .with_safe_default_protocol_versions()?
            .dangerous()
            .with_custom_certificate_verifier(Arc::new(verifier))
            .with_no_client_auth();
        Ok(Self {
            ip,
            serial,
            code,
            settings_path: path,
            tls,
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

    pub fn tls_config(&self) -> Arc<ClientConfig> {
        let mut tls = self.tls.clone();
        tls.resumption = Resumption::in_memory_sessions(1);
        Arc::new(tls)
    }

    pub fn tls(&self, socket: TcpStream, config: &Arc<ClientConfig>) -> Result<Stream> {
        let server_name =
            ServerName::try_from(self.serial.clone()).context("invalid TLS serial")?;
        let mut stream = Stream::new(ClientConnection::new(config.clone(), server_name)?, socket);
        stream
            .conn
            .complete_io(&mut stream.sock)
            .context("printer TLS handshake")?;
        Ok(stream)
    }
}

#[cfg(test)]
mod tests {
    use std::io::Write;

    use super::*;

    #[cfg(not(windows))]
    #[test]
    fn resolves_xdg_config_home_and_home_fallback() {
        let xdg = resolve_settings_path(Some(OsStr::new("/tmp/xdg")), Some(OsStr::new("/home/u")))
            .expect("xdg path");
        assert_eq!(xdg, PathBuf::from("/tmp/xdg/atom_slicer/settings.yml"));

        let fallback = resolve_settings_path(None, Some(OsStr::new("/home/u"))).expect("home path");
        assert_eq!(
            fallback,
            PathBuf::from("/home/u/.config/atom_slicer/settings.yml")
        );

        let relative_xdg =
            resolve_settings_path(Some(OsStr::new("relative/cfg")), Some(OsStr::new("/home/u")))
                .expect("ignore relative XDG_CONFIG_HOME");
        assert_eq!(
            relative_xdg,
            PathBuf::from("/home/u/.config/atom_slicer/settings.yml")
        );

        let empty_xdg = resolve_settings_path(Some(OsStr::new("")), Some(OsStr::new("/home/u")))
            .expect("ignore empty XDG_CONFIG_HOME");
        assert_eq!(
            empty_xdg,
            PathBuf::from("/home/u/.config/atom_slicer/settings.yml")
        );

        assert!(resolve_settings_path(None, None).is_err());
        assert!(resolve_settings_path(Some(OsStr::new("rel")), Some(OsStr::new(""))).is_err());
    }

    #[test]
    fn loads_printer_settings_from_explicit_path() {
        let mut temp = tempfile::NamedTempFile::new().expect("temp file");
        writeln!(
            temp,
            "ip: 192.168.1.50\nserial: 01P00A123456789\naccess_code: '12345678'"
        )
        .expect("write settings");
        let path = temp.path().to_path_buf();
        let printer = Printer::from_file(path.clone()).expect("load settings");
        assert_eq!(printer.serial, "01P00A123456789");
        assert_eq!(printer.code, "12345678");
        assert_eq!(printer.settings_path, path);
    }

    #[test]
    fn missing_settings_error_mentions_resolved_path() {
        let dir = tempfile::tempdir().expect("temp dir");
        let missing = dir.path().join("atom_slicer").join("settings.yml");
        let err = Printer::from_file(missing.clone())
            .err()
            .expect("missing settings should fail");
        let msg = format!("{err:#}");
        assert!(msg.contains(&missing.display().to_string()), "{msg}");
    }
}

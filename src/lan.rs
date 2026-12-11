use std::fs::File;
use std::net::{IpAddr, SocketAddr, TcpStream};
use std::sync::Arc;
use std::time::Duration;

use anyhow::{Context, Result, ensure};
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
    tls: ClientConfig,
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

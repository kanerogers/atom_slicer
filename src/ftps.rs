use std::io::{BufRead, BufReader, ErrorKind, Read, Write};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail, ensure};

use crate::lan::{Printer, Stream};
use crate::project::Project;

struct Control(BufReader<Stream>);

impl Control {
    fn reply(&mut self) -> Result<(u16, String)> {
        let mut line = String::new();
        self.0.read_line(&mut line)?;
        let prefix = line.get(..3).context("missing FTP reply code")?.to_owned();
        let code = prefix.parse()?;
        if line.as_bytes().get(3) == Some(&b'-') {
            let end = format!("{prefix} ");
            while !line.starts_with(&end) {
                line.clear();
                ensure!(
                    self.0.read_line(&mut line)? > 0,
                    "incomplete multiline FTP reply"
                );
            }
        }
        Ok((code, line.trim_end().to_owned()))
    }

    fn expect(&mut self, codes: &[u16]) -> Result<String> {
        let (code, line) = self.reply()?;
        ensure!(codes.contains(&code), "FTPS returned {line}");
        Ok(line)
    }

    fn send(&mut self, command: &str) -> Result<()> {
        // The P1S can process the command before a separately written CRLF
        // arrives. Give TLS the complete FTP line in one write.
        self.0
            .get_mut()
            .write_all(format!("{command}\r\n").as_bytes())?;
        self.0.get_mut().flush()?;
        Ok(())
    }

    fn command(&mut self, command: &str, codes: &[u16]) -> Result<String> {
        let verb = command.split(' ').next().unwrap_or(command);
        self.send(command)
            .and_then(|()| self.expect(codes))
            .with_context(|| format!("FTPS {verb}"))
    }
}

fn passive_port(reply: &str) -> Result<u16> {
    let (_, fields) = reply.split_once('(').context("missing PASV address")?;
    let (fields, _) = fields.split_once(')').context("incomplete PASV address")?;
    let octets: Vec<u8> = fields
        .split(',')
        .map(|s| s.trim().parse())
        .collect::<Result<_, _>>()?;
    let [_, _, _, _, hi, lo] = octets[..] else {
        bail!("invalid PASV address")
    };
    Ok(u16::from_be_bytes([hi, lo]))
}

pub fn upload(
    printer: &Printer,
    project: &mut Project,
    progress: impl FnMut(u64, u64) -> Result<()>,
) -> Result<()> {
    let tls = printer.tls_config();
    let mut control = Control(BufReader::new(printer.tls(printer.tcp(990)?, &tls)?));
    control.expect(&[220])?;
    control.send("USER bblp")?;
    match control.reply()? {
        (230, _) => (),
        (331, _) => {
            control.command(&format!("PASS {}", printer.code), &[230])?;
        }
        (_, reply) => bail!("FTPS login failed: {reply}"),
    }
    control.command("PBSZ 0", &[200])?;
    control.command("PROT P", &[200])?;
    control.command("TYPE I", &[200])?;
    let addr = control.command("PASV", &[227])?;
    let data = printer.tcp(passive_port(&addr)?)?;
    control.command(&format!("STOR {}", project.name), &[125, 150])?;
    let data = printer.tls(data, &tls)?;
    let sent = send_project(data, project, progress)?;
    control.expect(&[226, 250])?;
    let reply = control.command(&format!("SIZE {}", project.name), &[213])?;
    let size: u64 = reply[3..].trim().parse().context("invalid FTPS SIZE")?;
    ensure!(
        size == sent && sent == project.file.metadata()?.len(),
        "upload size mismatch (sent {sent}, printer has {size})"
    );
    Ok(())
}

/// Download a print file (`.gcode.3mf` or `.gcode`) from the P1S FTPS storage into a temporary file.
pub fn download(
    printer: &Printer,
    remote_name: &str,
    max_bytes: u64,
    mut progress: impl FnMut(u64, u64),
) -> Result<tempfile::NamedTempFile> {
    let tls = printer.tls_config();
    let mut control = Control(BufReader::new(printer.tls(printer.tcp(990)?, &tls)?));
    control.expect(&[220])?;
    control.send("USER bblp")?;
    match control.reply()? {
        (230, _) => (),
        (331, _) => {
            control.command(&format!("PASS {}", printer.code), &[230])?;
        }
        (_, reply) => bail!("FTPS login failed: {reply}"),
    }
    control.command("PBSZ 0", &[200])?;
    control.command("PROT P", &[200])?;
    control.command("TYPE I", &[200])?;

    let bare = remote_name.trim_start_matches('/');
    let candidates = [
        bare.to_owned(),
        format!("/{bare}"),
        format!("/cache/{bare}"),
        format!("cache/{bare}"),
    ];

    let mut resolved = None;
    for candidate in &candidates {
        if let Ok(reply) = control.command(&format!("SIZE {candidate}"), &[213]) {
            if let Ok(size) = reply[3..].trim().parse::<u64>() {
                ensure!(
                    size > 0 && size <= max_bytes,
                    "remote file {candidate} size {size} exceeds limit ({max_bytes} bytes)"
                );
                resolved = Some((candidate.clone(), size));
                break;
            }
        }
    }
    let (remote_path, expected_size) = resolved
        .with_context(|| format!("could not locate {remote_name} on printer FTPS storage"))?;

    let addr = control.command("PASV", &[227])?;
    let data_tcp = printer.tcp(passive_port(&addr)?)?;
    control.command(&format!("RETR {remote_path}"), &[125, 150])?;
    let mut data = printer.tls(data_tcp, &tls)?;

    let mut out = tempfile::NamedTempFile::new().context("create temp file for job download")?;
    let mut buf = [0u8; 64 * 1024];
    let mut received = 0u64;
    let mut last_report = Instant::now();
    progress(0, expected_size);
    loop {
        match data.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => {
                received += n as u64;
                ensure!(
                    received <= max_bytes,
                    "download exceeded maximum allowed size ({max_bytes} bytes)"
                );
                out.write_all(&buf[..n])?;
                if last_report.elapsed() >= Duration::from_millis(500) || received >= expected_size {
                    progress(received, expected_size);
                    last_report = Instant::now();
                }
            }
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            // The P1S FTPS data socket frequently closes after EOF without TLS close_notify.
            Err(e) if e.kind() == ErrorKind::UnexpectedEof && received >= expected_size => break,
            Err(e) => return Err(e).context("read FTPS data stream"),
        }
    }
    out.flush()?;
    drop(data);
    let _ = control.expect(&[226, 250]);
    ensure!(
        received == expected_size,
        "FTPS download incomplete (got {received}, expected {expected_size})"
    );
    Ok(out)
}

fn send_project(
    mut data: Stream,
    project: &mut Project,
    mut progress: impl FnMut(u64, u64) -> Result<()>,
) -> Result<u64> {
    let total = project.file.metadata()?.len();
    let mut sent = 0;
    let mut last_report = Instant::now();
    let mut buffer = [0; 64 * 1024];
    progress(sent, total)?;
    loop {
        let n = match project.file.read(&mut buffer) {
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            result => result?,
        };
        if n == 0 {
            break;
        }
        data.write_all(&buffer[..n])?;
        sent += n as u64;
        if sent == total || last_report.elapsed() >= Duration::from_millis(100) {
            progress(sent, total)?;
            last_report = Instant::now();
        }
    }
    // Send the TLS end-of-stream once. The P1S signals completion on the
    // control channel and may never return a close_notify on the data socket.
    data.conn.send_close_notify();
    data.flush()?;
    Ok(sent)
}

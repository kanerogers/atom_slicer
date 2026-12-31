use std::fs::File;
use std::io::{self, BufRead, BufReader, ErrorKind, Read, Write};
use std::net::Shutdown;
use std::path::Path;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail, ensure};
use serde::Serialize;

use crate::lan::{Printer, Stream};
use format::Project;

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct RemoteFile {
    pub name: String,
    pub size: Option<u64>,
    pub is_dir: bool,
    pub raw: String,
}

/// Per-command timeout for normal FTPS control commands (`USER`, `PASS`, `PASV`, `STOR`, `SIZE`).
const CONTROL_TIMEOUT: Duration = Duration::from_secs(30);
/// Per-syscall poll timeout used when retrying `WouldBlock` while tracking a longer deadline.
const IO_POLL_TIMEOUT: Duration = Duration::from_secs(5);
/// Maximum continuous time with zero forward socket write progress during `STOR` before failing.
/// The P1S ESP32 + FAT32 microSD can pause for tens of seconds during cluster allocation or flash GC.
const DATA_STALL_TIMEOUT: Duration = Duration::from_secs(90);
/// Maximum time to wait for `226 Transfer complete` after the final byte and TLS `close_notify`
/// have been handed to the OS TCP send buffer (which on macOS can buffer megabytes in flight).
const COMPLETION_TIMEOUT: Duration = Duration::from_secs(180);
/// Read timeout for FTPS `RETR` downloads.
const DOWNLOAD_READ_TIMEOUT: Duration = Duration::from_secs(60);
/// 16 KiB matches the maximum TLS plaintext record size so each write loop flushes one TLS record.
const UPLOAD_CHUNK_SIZE: usize = 16 * 1024;
/// Fallback verification attempts if the control socket drops or times out waiting for `226`.
const VERIFY_RETRY_DELAYS: [Duration; 3] = [
    Duration::from_secs(2),
    Duration::from_secs(4),
    Duration::from_secs(6),
];

struct Control(BufReader<Stream>);

impl Control {
    fn set_timeouts(&mut self, read: Duration, write: Duration) {
        let sock = &mut self.0.get_mut().sock;
        let _ = sock.set_read_timeout(Some(read));
        let _ = sock.set_write_timeout(Some(write));
    }

    fn reply(&mut self) -> Result<(u16, String)> {
        self.reply_with_wait(CONTROL_TIMEOUT, || Ok(()))
    }

    fn reply_with_wait(
        &mut self,
        timeout: Duration,
        mut on_wait: impl FnMut() -> Result<()>,
    ) -> Result<(u16, String)> {
        self.set_timeouts(IO_POLL_TIMEOUT, CONTROL_TIMEOUT);
        let result = read_ftp_reply(&mut self.0, timeout, &mut on_wait);
        self.set_timeouts(CONTROL_TIMEOUT, CONTROL_TIMEOUT);
        result
    }

    fn expect(&mut self, codes: &[u16]) -> Result<String> {
        let (code, line) = self.reply()?;
        ensure!(codes.contains(&code), "FTPS returned {line}");
        Ok(line)
    }

    fn expect_with_wait(
        &mut self,
        codes: &[u16],
        timeout: Duration,
        on_wait: impl FnMut() -> Result<()>,
    ) -> Result<String> {
        let (code, line) = self.reply_with_wait(timeout, on_wait)?;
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

    fn login(printer: &Printer, tls: &std::sync::Arc<rustls::ClientConfig>) -> Result<Self> {
        let tcp = printer.tcp(990)?;
        let _ = tcp.set_read_timeout(Some(CONTROL_TIMEOUT));
        let _ = tcp.set_write_timeout(Some(CONTROL_TIMEOUT));
        let mut control = Self(BufReader::new(printer.tls(tcp, tls)?));
        control.expect(&[220]).context("FTPS greeting")?;
        control.send("USER bblp").context("FTPS USER")?;
        match control.reply().context("FTPS USER reply")? {
            (230, _) => (),
            (331, _) => {
                control.command(&format!("PASS {}", printer.code), &[230])?;
            }
            (_, reply) => bail!("FTPS login failed: {reply}"),
        }
        control.command("PBSZ 0", &[200])?;
        control.command("PROT P", &[200])?;
        control.command("TYPE I", &[200])?;
        Ok(control)
    }

    fn verify_remote_size(&mut self, remote_name: &str, expected: u64) -> Result<()> {
        let reply = self.command(&format!("SIZE {remote_name}"), &[213])?;
        let size: u64 = reply[3..].trim().parse().context("invalid FTPS SIZE")?;
        ensure!(
            size == expected,
            "upload size mismatch (sent {expected}, printer has {size})"
        );
        Ok(())
    }
}

fn read_line_with_wait<R: BufRead>(
    reader: &mut R,
    line: &mut String,
    deadline: Instant,
    timeout: Duration,
    on_wait: &mut impl FnMut() -> Result<()>,
) -> Result<usize> {
    let mut total = 0;
    loop {
        match reader.read_line(line) {
            Ok(0) => return Ok(total),
            Ok(n) => {
                total += n;
                if line.ends_with('\n') {
                    return Ok(total);
                }
            }
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(e) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut) => {
                on_wait()?;
                if Instant::now() >= deadline {
                    bail!(
                        "timed out after {}s waiting for printer FTPS reply",
                        timeout.as_secs()
                    );
                }
            }
            Err(e) => return Err(e.into()),
        }
    }
}

fn read_ftp_reply<R: BufRead>(
    reader: &mut R,
    timeout: Duration,
    on_wait: &mut impl FnMut() -> Result<()>,
) -> Result<(u16, String)> {
    let deadline = Instant::now() + timeout;
    let mut line = String::new();
    let n = read_line_with_wait(reader, &mut line, deadline, timeout, on_wait)?;
    ensure!(n > 0, "printer closed FTPS control connection");
    let prefix = line.get(..3).context("missing FTP reply code")?.to_owned();
    let code = prefix.parse()?;
    if line.as_bytes().get(3) == Some(&b'-') {
        let end = format!("{prefix} ");
        while !line.starts_with(&end) {
            line.clear();
            ensure!(
                read_line_with_wait(reader, &mut line, deadline, timeout, on_wait)? > 0,
                "incomplete multiline FTP reply"
            );
        }
    }
    Ok((code, line.trim_end().to_owned()))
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
    upload_file(printer, &mut project.file, &project.name, progress)
}

pub fn upload_path(
    printer: &Printer,
    local_path: &Path,
    remote_name: &str,
    progress: impl FnMut(u64, u64) -> Result<()>,
) -> Result<()> {
    let mut file = File::open(local_path)
        .with_context(|| format!("open {} for FTPS upload", local_path.display()))?;
    upload_file(printer, &mut file, remote_name, progress)
}

fn upload_file(
    printer: &Printer,
    file: &mut File,
    remote_name: &str,
    mut progress: impl FnMut(u64, u64) -> Result<()>,
) -> Result<()> {
    let tls = printer.tls_config();
    let mut control = Control::login(printer, &tls)?;
    let addr = control.command("PASV", &[227])?;
    let data_tcp = printer
        .tcp(passive_port(&addr)?)
        .context("FTPS data connect")?;
    let _ = data_tcp.set_read_timeout(Some(CONTROL_TIMEOUT));
    let _ = data_tcp.set_write_timeout(Some(CONTROL_TIMEOUT));
    control.command(&format!("STOR {remote_name}"), &[125, 150])?;
    let mut data = printer
        .tls(data_tcp, &tls)
        .context("FTPS data TLS handshake")?;
    let expected = file.metadata()?.len();
    let sent = send_file(&mut data, file, &mut progress).context("FTPS data transfer")?;
    ensure!(
        sent == expected,
        "local read size mismatch (sent {sent}, file is {expected})"
    );

    // Keep the half-closed `data` socket alive until the printer confirms `226`
    // so any TLS `close_notify` or `NewSessionTicket` it sends back is ACKed
    // cleanly instead of triggering a macOS TCP RST while data is still draining.
    let mut cancelled = false;
    let complete = control.expect_with_wait(&[226, 250], COMPLETION_TIMEOUT, || {
        if let Err(err) = progress(sent, expected) {
            cancelled = true;
            return Err(err);
        }
        Ok(())
    });
    drop(data);

    if cancelled {
        return complete.map(|_| ());
    }

    match complete {
        Ok(_) => control.verify_remote_size(remote_name, expected),
        Err(transfer_err) => {
            drop(control);
            verify_after_disconnect(printer, remote_name, expected)
                .with_context(|| format!("FTPS transfer completion ({transfer_err:#})"))
        }
    }
}

/// List files in a directory on the P1S microSD card over FTPS (`LIST`).
pub fn list_dir(printer: &Printer, dir: Option<&str>) -> Result<Vec<RemoteFile>> {
    let tls = printer.tls_config();
    let mut control = Control::login(printer, &tls)?;
    if let Some(d) = dir
        && !d.is_empty()
        && d != "/"
        && d != "."
    {
        control.command(&format!("CWD {d}"), &[250])?;
    }
    let addr = control.command("PASV", &[227])?;
    let data_tcp = printer
        .tcp(passive_port(&addr)?)
        .context("FTPS data connect")?;
    let _ = data_tcp.set_read_timeout(Some(CONTROL_TIMEOUT));
    let _ = data_tcp.set_write_timeout(Some(CONTROL_TIMEOUT));
    control.command("LIST", &[125, 150])?;
    let mut data = printer
        .tls(data_tcp, &tls)
        .context("FTPS data TLS handshake")?;

    let mut raw = Vec::new();
    let mut buf = [0u8; 8192];
    loop {
        match data.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => raw.extend_from_slice(&buf[..n]),
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(e) if e.kind() == ErrorKind::UnexpectedEof => break,
            Err(e) => return Err(e).context("read FTPS LIST stream"),
        }
    }
    drop(data);
    let _ = control.expect(&[226, 250]);

    let listing = String::from_utf8_lossy(&raw);
    let mut entries: Vec<RemoteFile> = listing.lines().filter_map(parse_list_line).collect();
    entries.sort_by(|a, b| b.is_dir.cmp(&a.is_dir).then_with(|| a.name.cmp(&b.name)));
    Ok(entries)
}

/// Delete a file on the P1S microSD card (`DELE`).
pub fn delete(printer: &Printer, remote_path: &str) -> Result<()> {
    let tls = printer.tls_config();
    let mut control = Control::login(printer, &tls)?;
    control.command(&format!("DELE {remote_path}"), &[250])?;
    Ok(())
}

fn parse_list_line(line: &str) -> Option<RemoteFile> {
    let trimmed = line.trim();
    if trimmed.is_empty() || trimmed.starts_with("total ") {
        return None;
    }
    // Typical Unix LIST output from P1S:
    // `-rw-rw-rw- 1 root root 123456 Jan 01 00:00 file name.gcode.3mf`
    // `drwxrwxrwx 1 root root      0 Jan 01 00:00 cache`
    let is_dir = trimmed.starts_with('d');
    let mut parts = trimmed.split_whitespace();
    let _perms = parts.next()?;
    let _links = parts.next()?;
    let _owner = parts.next()?;
    let _group = parts.next()?;
    let size = parts.next()?.parse::<u64>().ok();
    let _month = parts.next()?;
    let _day = parts.next()?;
    let time_or_year = parts.next()?;
    // Recover filename with preserved internal spaces by slicing after the 8th token.
    let mut cursor = trimmed;
    for _ in 0..7 {
        cursor = cursor.trim_start();
        let next_ws = cursor.find(char::is_whitespace)?;
        cursor = &cursor[next_ws..];
    }
    cursor = cursor.trim_start();
    let name = cursor.strip_prefix(time_or_year)?.trim_start();
    if name.is_empty() || name == "." || name == ".." {
        return None;
    }
    Some(RemoteFile {
        name: name.to_owned(),
        size: if is_dir { None } else { size },
        is_dir,
        raw: trimmed.to_owned(),
    })
}

fn verify_after_disconnect(printer: &Printer, remote_name: &str, expected: u64) -> Result<()> {
    let mut last_err = None;
    for delay in VERIFY_RETRY_DELAYS {
        std::thread::sleep(delay);
        let tls = printer.tls_config();
        match Control::login(printer, &tls)
            .and_then(|mut verify| verify.verify_remote_size(remote_name, expected))
        {
            Ok(()) => return Ok(()),
            Err(err) => last_err = Some(err),
        }
    }
    Err(last_err.expect("VERIFY_RETRY_DELAYS is non-empty"))
}

/// Download a print file (`.gcode.3mf` or `.gcode`) from the P1S FTPS storage into a temporary file.
pub fn download(
    printer: &Printer,
    remote_name: &str,
    max_bytes: u64,
    mut progress: impl FnMut(u64, u64),
) -> Result<tempfile::NamedTempFile> {
    let tls = printer.tls_config();
    let mut control = Control::login(printer, &tls)?;

    let bare = remote_name.trim_start_matches('/');
    let candidates = [
        bare.to_owned(),
        format!("/{bare}"),
        format!("/cache/{bare}"),
        format!("cache/{bare}"),
    ];

    let mut resolved = None;
    for candidate in &candidates {
        if let Ok(reply) = control.command(&format!("SIZE {candidate}"), &[213])
            && let Ok(size) = reply[3..].trim().parse::<u64>()
        {
            ensure!(
                size > 0 && size <= max_bytes,
                "remote file {candidate} size {size} exceeds limit ({max_bytes} bytes)"
            );
            resolved = Some((candidate.clone(), size));
            break;
        }
    }
    let (remote_path, expected_size) = resolved
        .with_context(|| format!("could not locate {remote_name} on printer FTPS storage"))?;

    let addr = control.command("PASV", &[227])?;
    let data_tcp = printer
        .tcp(passive_port(&addr)?)
        .context("FTPS data connect")?;
    let _ = data_tcp.set_read_timeout(Some(DOWNLOAD_READ_TIMEOUT));
    let _ = data_tcp.set_write_timeout(Some(CONTROL_TIMEOUT));
    control.command(&format!("RETR {remote_path}"), &[125, 150])?;
    let mut data = printer
        .tls(data_tcp, &tls)
        .context("FTPS data TLS handshake")?;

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
                if last_report.elapsed() >= Duration::from_millis(500) || received >= expected_size
                {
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

/// Drain pending writes with a stall deadline, retrying `Interrupted` and
/// `WouldBlock`/`TimedOut` while forward progress is still within `stall_timeout`.
fn drain_writes(
    mut write_step: impl FnMut() -> io::Result<Option<usize>>,
    stall_timeout: Duration,
    sent: u64,
    total: u64,
    on_wait: &mut impl FnMut() -> Result<()>,
) -> Result<()> {
    let mut last_progress = Instant::now();
    loop {
        match write_step() {
            Ok(None) => return Ok(()),
            Ok(Some(0)) => {
                return Err(io::Error::new(
                    ErrorKind::WriteZero,
                    "FTPS data socket closed while writing",
                )
                .into());
            }
            Ok(Some(_)) => {
                last_progress = Instant::now();
            }
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(e) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut) => {
                on_wait()?;
                if last_progress.elapsed() >= stall_timeout {
                    bail!(
                        "printer stalled receiving data for {}s ({sent}/{total} bytes sent)",
                        stall_timeout.as_secs()
                    );
                }
            }
            Err(e) => return Err(e.into()),
        }
    }
}

/// Drain pending TLS ciphertext directly to the socket without invoking
/// `rustls::ConnectionCommon::complete_io()`, which falls through to `read_tls()`
/// when a write returns `WouldBlock` and would block on a write-only `STOR` socket.
fn drain_tls_writes(
    data: &mut Stream,
    stall_timeout: Duration,
    sent: u64,
    total: u64,
    on_wait: &mut impl FnMut() -> Result<()>,
) -> Result<()> {
    drain_writes(
        || {
            if !data.conn.wants_write() {
                return Ok(None);
            }
            data.conn.write_tls(&mut data.sock).map(Some)
        },
        stall_timeout,
        sent,
        total,
        on_wait,
    )
}

fn write_all_tls(
    data: &mut Stream,
    mut plaintext: &[u8],
    stall_timeout: Duration,
    sent: u64,
    total: u64,
    on_wait: &mut impl FnMut() -> Result<()>,
) -> Result<()> {
    while !plaintext.is_empty() {
        let n = data.conn.writer().write(plaintext)?;
        if n == 0 {
            return Err(io::Error::new(
                ErrorKind::WriteZero,
                "failed to queue plaintext into TLS record buffer",
            )
            .into());
        }
        plaintext = &plaintext[n..];
        drain_tls_writes(data, stall_timeout, sent, total, on_wait)?;
    }
    Ok(())
}

fn send_file(
    data: &mut Stream,
    file: &mut File,
    progress: &mut impl FnMut(u64, u64) -> Result<()>,
) -> Result<u64> {
    let total = file.metadata()?.len();
    let _ = data.sock.set_write_timeout(Some(IO_POLL_TIMEOUT));
    let mut sent = 0;
    let mut last_report = Instant::now();
    let mut buffer = [0; UPLOAD_CHUNK_SIZE];
    progress(sent, total)?;
    loop {
        let n = match file.read(&mut buffer) {
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            result => result?,
        };
        if n == 0 {
            break;
        }
        write_all_tls(
            data,
            &buffer[..n],
            DATA_STALL_TIMEOUT,
            sent,
            total,
            &mut || progress(sent, total),
        )?;
        sent += n as u64;
        if sent == total || last_report.elapsed() >= Duration::from_millis(100) {
            progress(sent, total)?;
            last_report = Instant::now();
        }
    }
    data.conn.send_close_notify();
    drain_tls_writes(data, DATA_STALL_TIMEOUT, sent, total, &mut || {
        progress(sent, total)
    })?;
    data.sock.flush()?;
    let _ = data.sock.shutdown(Shutdown::Write);
    Ok(sent)
}

#[cfg(test)]
mod tests {
    use std::collections::VecDeque;
    use std::io::{self, BufReader, ErrorKind, Read};
    use std::thread;
    use std::time::Duration;

    use anyhow::bail;

    use super::{drain_writes, parse_list_line, passive_port, read_ftp_reply};

    struct ScriptedReader {
        steps: VecDeque<io::Result<Vec<u8>>>,
    }

    impl ScriptedReader {
        fn new(steps: Vec<io::Result<Vec<u8>>>) -> Self {
            Self {
                steps: steps.into(),
            }
        }
    }

    impl Read for ScriptedReader {
        fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            let Some(step) = self.steps.pop_front() else {
                return Ok(0);
            };
            match step {
                Ok(mut bytes) => {
                    let n = bytes.len().min(buf.len());
                    buf[..n].copy_from_slice(&bytes[..n]);
                    if n < bytes.len() {
                        bytes.drain(..n);
                        self.steps.push_front(Ok(bytes));
                    }
                    Ok(n)
                }
                Err(e) => Err(e),
            }
        }
    }

    #[test]
    fn parses_p1s_list_lines() {
        let f =
            parse_list_line("-rw-rw-rw- 1 root root 4812304 Apr 10 12:30 my benchy v2.gcode.3mf")
                .expect("file entry");
        assert_eq!(f.name, "my benchy v2.gcode.3mf");
        assert_eq!(f.size, Some(4_812_304));
        assert!(!f.is_dir);

        let d = parse_list_line("drwxrwxrwx 1 root root 0 Jan 01 1970 cache").expect("dir entry");
        assert_eq!(d.name, "cache");
        assert_eq!(d.size, None);
        assert!(d.is_dir);

        assert!(parse_list_line("drwxrwxrwx 1 root root 0 Jan 01 1970 .").is_none());
        assert!(parse_list_line("total 128").is_none());
    }

    #[test]
    fn parses_pasv_port() {
        assert_eq!(
            passive_port("227 Entering Passive Mode (192,168,1,50,195,149).").unwrap(),
            195 * 256 + 149
        );
        assert!(passive_port("227 missing parens").is_err());
        assert!(passive_port("227 (1,2,3)").is_err());
    }

    #[test]
    fn ftp_reply_retries_would_block_and_interrupted() {
        let reader = ScriptedReader::new(vec![
            Err(io::Error::from(ErrorKind::WouldBlock)),
            Err(io::Error::from(ErrorKind::Interrupted)),
            Ok(b"226 ".to_vec()),
            Err(io::Error::from(ErrorKind::WouldBlock)),
            Ok(b"Transfer complete\r\n".to_vec()),
        ]);
        let mut buf = BufReader::new(reader);
        let mut waits = 0usize;
        let (code, line) = read_ftp_reply(&mut buf, Duration::from_secs(5), &mut || {
            waits += 1;
            Ok(())
        })
        .expect("should eventually read 226");
        assert_eq!(code, 226);
        assert_eq!(line, "226 Transfer complete");
        assert_eq!(waits, 2);
    }

    #[test]
    fn ftp_reply_reads_multiline_and_stops_on_cancel() {
        let reader = ScriptedReader::new(vec![
            Ok(b"220-Welcome\r\n".to_vec()),
            Err(io::Error::from(ErrorKind::WouldBlock)),
            Ok(b"220 Ready\r\n".to_vec()),
        ]);
        let mut buf = BufReader::new(reader);
        let (code, line) =
            read_ftp_reply(&mut buf, Duration::from_secs(5), &mut || Ok(())).unwrap();
        assert_eq!(code, 220);
        assert_eq!(line, "220 Ready");

        let blocked = ScriptedReader::new(vec![
            Err(io::Error::from(ErrorKind::WouldBlock)),
            Ok(b"226 Never reached\r\n".to_vec()),
        ]);
        let mut buf = BufReader::new(blocked);
        let err = read_ftp_reply(&mut buf, Duration::from_secs(5), &mut || {
            bail!("terminal detached")
        })
        .unwrap_err();
        assert!(format!("{err:#}").contains("terminal detached"));
    }

    #[test]
    fn ftp_reply_times_out_with_clear_message() {
        struct AlwaysWouldBlock;
        impl Read for AlwaysWouldBlock {
            fn read(&mut self, _buf: &mut [u8]) -> io::Result<usize> {
                thread::sleep(Duration::from_millis(5));
                Err(io::Error::from(ErrorKind::WouldBlock))
            }
        }
        let mut buf = BufReader::new(AlwaysWouldBlock);
        let err = read_ftp_reply(&mut buf, Duration::from_millis(20), &mut || Ok(())).unwrap_err();
        let msg = format!("{err:#}");
        assert!(
            msg.contains("timed out"),
            "expected clear timeout message, got: {msg}"
        );
    }

    #[test]
    fn ftp_reply_reports_premature_eof() {
        let mut empty = BufReader::new(ScriptedReader::new(vec![]));
        let err = read_ftp_reply(&mut empty, Duration::from_secs(5), &mut || Ok(())).unwrap_err();
        assert!(format!("{err:#}").contains("closed FTPS control connection"));

        let mut truncated_multiline =
            BufReader::new(ScriptedReader::new(vec![Ok(b"220-Line 1\r\n".to_vec())]));
        let err = read_ftp_reply(
            &mut truncated_multiline,
            Duration::from_secs(5),
            &mut || Ok(()),
        )
        .unwrap_err();
        assert!(format!("{err:#}").contains("incomplete multiline FTP reply"));
    }

    #[test]
    fn drain_writes_retries_would_block_and_resets_stall_timer() {
        let mut steps = VecDeque::from([
            Err(io::Error::from(ErrorKind::WouldBlock)),
            Err(io::Error::from(ErrorKind::Interrupted)),
            Ok(Some(1024)),
            Err(io::Error::from(ErrorKind::WouldBlock)),
            Ok(Some(512)),
            Ok(None),
        ]);
        let mut waits = 0usize;
        drain_writes(
            || {
                thread::sleep(Duration::from_millis(8));
                steps.pop_front().unwrap()
            },
            Duration::from_millis(40),
            2048,
            4096,
            &mut || {
                waits += 1;
                Ok(())
            },
        )
        .expect("should finish draining after transient WouldBlock");
        assert_eq!(waits, 2);
    }

    #[test]
    fn drain_writes_reports_stall_timeout_and_respects_cancel() {
        let err = drain_writes(
            || {
                thread::sleep(Duration::from_millis(5));
                Err(io::Error::from(ErrorKind::WouldBlock))
            },
            Duration::from_millis(20),
            1234,
            5678,
            &mut || Ok(()),
        )
        .unwrap_err();
        let msg = format!("{err:#}");
        assert!(msg.contains("stalled receiving data"), "{msg}");
        assert!(msg.contains("1234/5678"), "{msg}");

        let err = drain_writes(
            || Err(io::Error::from(ErrorKind::WouldBlock)),
            Duration::from_secs(5),
            0,
            100,
            &mut || bail!("terminal detached"),
        )
        .unwrap_err();
        assert!(format!("{err:#}").contains("terminal detached"));

        let err = drain_writes(|| Ok(Some(0)), Duration::from_secs(5), 0, 100, &mut || {
            Ok(())
        })
        .unwrap_err();
        assert!(format!("{err:#}").contains("closed while writing"));
    }
}

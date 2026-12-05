use std::io::{ErrorKind, Read, Write};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail, ensure};
use serde_json::Value;

use crate::lan::{Printer, Stream};

const KEEP_ALIVE: u16 = 30;

fn put_string(bytes: &mut Vec<u8>, s: &str) -> Result<()> {
    bytes.extend_from_slice(&u16::try_from(s.len())?.to_be_bytes());
    bytes.extend_from_slice(s.as_bytes());
    Ok(())
}

fn send(stream: &mut Stream, header: u8, body: &[u8]) -> Result<()> {
    let mut bytes = vec![header];
    let mut remaining = body.len();
    loop {
        let digit = (remaining % 128) as u8;
        remaining /= 128;
        bytes.push(if remaining == 0 { digit } else { digit | 128 });
        if remaining == 0 {
            break;
        }
    }
    bytes.extend_from_slice(body);
    stream.write_all(&bytes)?;
    stream.flush()?;
    Ok(())
}

fn packet(stream: &mut Stream) -> Result<Option<(u8, Vec<u8>)>> {
    let mut header = [0];
    // A timeout between packets is an opportunity to check the clock. A
    // timeout inside a packet loses framing, so the caller must reconnect.
    match stream.read_exact(&mut header) {
        Err(e) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut) => {
            return Ok(None);
        }
        result => result?,
    }
    let mut length = 0usize;
    for shift in [0, 7, 14, 21] {
        let mut digit = [0];
        stream.read_exact(&mut digit)?;
        length |= ((digit[0] & 127) as usize) << shift;
        if digit[0] & 128 == 0 {
            ensure!(
                length <= 4 * 1024 * 1024,
                "oversized MQTT report ({length} bytes)"
            );
            let mut body = vec![0; length];
            stream.read_exact(&mut body)?;
            return Ok(Some((header[0], body)));
        }
    }
    bail!("invalid MQTT remaining length")
}

pub struct Client {
    stream: Stream,
    request_topic: String,
    report_topic: String,
    last_ping: Instant,
    awaiting_pong: bool,
}

impl Client {
    pub fn connect(printer: &Printer) -> Result<Self> {
        let mut stream = printer.tls(printer.tcp(8883)?, None)?;
        let mut connect = vec![0, 4, b'M', b'Q', b'T', b'T', 4, 0xc2];
        connect.extend_from_slice(&KEEP_ALIVE.to_be_bytes());
        let mut nonce = [0; 8];
        openssl::rand::rand_bytes(&mut nonce)?;
        put_string(
            &mut connect,
            &format!("atom-{:016x}", u64::from_be_bytes(nonce)),
        )?;
        put_string(&mut connect, "bblp")?;
        put_string(&mut connect, &printer.code)?;
        send(&mut stream, 0x10, &connect)?;
        let (kind, ack) = packet(&mut stream)?.context("timed out waiting for MQTT CONNACK")?;
        ensure!(kind == 0x20 && ack.len() == 2, "invalid MQTT CONNACK");
        ensure!(ack[1] == 0, "MQTT login refused (code {})", ack[1]);

        let report_topic = format!("device/{}/report", printer.serial);
        let mut subscribe = vec![0, 1]; // packet identifier
        put_string(&mut subscribe, &report_topic)?;
        subscribe.push(0); // status is live; reconnects request a fresh snapshot
        send(&mut stream, 0x82, &subscribe)?;
        let deadline = Instant::now() + Duration::from_secs(15);
        loop {
            let (kind, body) = packet(&mut stream)?.context("timed out waiting for MQTT SUBACK")?;
            if kind == 0x90 {
                ensure!(
                    body == [0, 1, 0],
                    "printer refused the report subscription; check the selected printer in Bambu Studio"
                );
                break;
            }
            // A broker can deliver a PUBLISH before acknowledging SUBSCRIBE.
            ensure!(
                kind >> 4 == 3 && Instant::now() < deadline,
                "expected MQTT SUBACK"
            );
        }
        stream
            .get_ref()
            .set_read_timeout(Some(Duration::from_secs(1)))?;
        Ok(Self {
            stream,
            report_topic,
            request_topic: format!("device/{}/request", printer.serial),
            last_ping: Instant::now(),
            awaiting_pong: false,
        })
    }

    pub fn publish(&mut self, command: &Value) -> Result<()> {
        let mut body = Vec::new();
        put_string(&mut body, &self.request_topic)?;
        serde_json::to_writer(&mut body, command)?;
        send(&mut self.stream, 0x30, &body)
    }

    pub fn report(&mut self) -> Result<Option<Value>> {
        if self.last_ping.elapsed() >= Duration::from_secs(u64::from(KEEP_ALIVE / 2)) {
            ensure!(!self.awaiting_pong, "printer did not answer MQTT PINGREQ");
            send(&mut self.stream, 0xc0, &[])?;
            self.last_ping = Instant::now();
            self.awaiting_pong = true;
        }
        let Some((kind, body)) = packet(&mut self.stream)? else {
            return Ok(None);
        };
        match kind {
            0xd0 if body.is_empty() => {
                self.awaiting_pong = false;
                Ok(None)
            }
            0x30 | 0x31 => {
                let len = body.get(..2).context("missing MQTT topic length")?;
                let end = 2 + u16::from_be_bytes([len[0], len[1]]) as usize;
                let topic = body.get(2..end).context("truncated MQTT topic")?;
                if kind == 0x31 || topic != self.report_topic.as_bytes() {
                    return Ok(None);
                }
                Ok(Some(
                    serde_json::from_slice(&body[end..]).context("invalid printer JSON")?,
                ))
            }
            _ => bail!("unexpected MQTT packet {kind:#04x}"),
        }
    }
}

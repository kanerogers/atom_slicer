use std::collections::VecDeque;
use std::io::{Read, Write};
use std::sync::{Arc, Mutex, RwLock};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use anyhow::{Result, bail, ensure};
use serde::Serialize;
use tokio::sync::{broadcast, watch};

use crate::lan::Printer;

const CAMERA_PORT: u16 = 6000;
const MAX_FRAME_BYTES: usize = 4 * 1024 * 1024;
const MAX_TIMELAPSE_FRAMES: usize = 180;
const FRAME_READ_TIMEOUT: Duration = Duration::from_secs(15);

#[derive(Debug)]
pub struct CameraFrame {
    pub id: u64,
    pub captured_ms: u64,
    pub bytes: Vec<u8>,
    pub layer: Option<u64>,
    pub percent: Option<u64>,
}

#[derive(Clone, Debug, Serialize)]
pub struct CameraStats {
    pub online: bool,
    pub frame_id: u64,
    pub frame_count: u64,
    pub fps: f32,
    pub frame_bytes: usize,
    pub last_frame_ms: Option<u64>,
    pub timelapse_count: usize,
    pub error: Option<String>,
}

impl Default for CameraStats {
    fn default() -> Self {
        Self {
            online: false,
            frame_id: 0,
            frame_count: 0,
            fps: 0.0,
            frame_bytes: 0,
            last_frame_ms: None,
            timelapse_count: 0,
            error: None,
        }
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct TimelapseEntry {
    pub id: u64,
    pub captured_ms: u64,
    pub size: usize,
    pub layer: Option<u64>,
    pub percent: Option<u64>,
}

#[derive(Clone, Debug, Serialize)]
pub struct CameraPulse {
    pub id: u64,
    pub captured_ms: u64,
    pub size: usize,
    pub fps: f32,
    pub online: bool,
    pub timelapse_count: usize,
}

#[derive(Clone, Copy, Default)]
pub struct PrintTag {
    pub layer: Option<u64>,
    pub percent: Option<u64>,
}

pub struct CameraHub {
    latest_tx: watch::Sender<Option<Arc<CameraFrame>>>,
    pulse_tx: broadcast::Sender<CameraPulse>,
    stats: RwLock<CameraStats>,
    timelapse: Mutex<VecDeque<Arc<CameraFrame>>>,
    tag: RwLock<PrintTag>,
}

impl CameraHub {
    pub fn spawn(printer: Printer) -> Arc<Self> {
        let (latest_tx, _) = watch::channel(None);
        let (pulse_tx, _) = broadcast::channel(64);
        let hub = Arc::new(Self {
            latest_tx,
            pulse_tx,
            stats: RwLock::new(CameraStats::default()),
            timelapse: Mutex::new(VecDeque::with_capacity(MAX_TIMELAPSE_FRAMES)),
            tag: RwLock::new(PrintTag::default()),
        });

        let worker_hub = Arc::clone(&hub);
        thread::Builder::new()
            .name("p1s-camera".into())
            .spawn(move || worker_hub.run_loop(printer))
            .expect("spawn camera worker");

        hub
    }

    pub fn update_print_tag(&self, layer: Option<u64>, percent: Option<u64>) {
        if let Ok(mut tag) = self.tag.write() {
            tag.layer = layer;
            tag.percent = percent;
        }
    }

    pub fn latest(&self) -> Option<Arc<CameraFrame>> {
        self.latest_tx.borrow().clone()
    }

    pub fn subscribe_frames(&self) -> watch::Receiver<Option<Arc<CameraFrame>>> {
        self.latest_tx.subscribe()
    }

    pub fn subscribe_pulse(&self) -> broadcast::Receiver<CameraPulse> {
        self.pulse_tx.subscribe()
    }

    pub fn stats(&self) -> CameraStats {
        self.stats.read().map(|s| s.clone()).unwrap_or_default()
    }

    pub fn timelapse_index(&self) -> Vec<TimelapseEntry> {
        let Ok(ring) = self.timelapse.lock() else {
            return Vec::new();
        };
        ring.iter()
            .map(|f| TimelapseEntry {
                id: f.id,
                captured_ms: f.captured_ms,
                size: f.bytes.len(),
                layer: f.layer,
                percent: f.percent,
            })
            .collect()
    }

    pub fn timelapse_frame(&self, id: u64) -> Option<Arc<CameraFrame>> {
        let ring = self.timelapse.lock().ok()?;
        ring.iter().find(|f| f.id == id).cloned()
    }

    fn run_loop(self: Arc<Self>, printer: Printer) {
        let mut backoff = Duration::from_secs(1);
        let mut next_id: u64 = 1;
        let mut recent_times: VecDeque<Instant> = VecDeque::with_capacity(16);
        let mut last_timelapse_at: Option<Instant> = None;
        let mut last_timelapse_layer: Option<u64> = None;

        loop {
            match self.stream_session(
                &printer,
                &mut next_id,
                &mut recent_times,
                &mut last_timelapse_at,
                &mut last_timelapse_layer,
                &mut backoff,
            ) {
                Ok(()) => {}
                Err(err) => {
                    let msg = format!("{err:#}");
                    if let Ok(mut stats) = self.stats.write() {
                        stats.online = false;
                        stats.fps = 0.0;
                        stats.error = Some(msg);
                    }
                    recent_times.clear();
                    thread::sleep(backoff);
                    backoff = (backoff * 2).min(Duration::from_secs(15));
                }
            }
        }
    }

    fn stream_session(
        &self,
        printer: &Printer,
        next_id: &mut u64,
        recent_times: &mut VecDeque<Instant>,
        last_timelapse_at: &mut Option<Instant>,
        last_timelapse_layer: &mut Option<u64>,
        backoff: &mut Duration,
    ) -> Result<()> {
        let socket = printer.tcp(CAMERA_PORT)?;
        socket.set_read_timeout(Some(FRAME_READ_TIMEOUT))?;
        let mut stream = printer.tls(socket, &printer.tls_config())?;

        let auth = build_auth_packet(&printer.code)?;
        stream.write_all(&auth)?;
        stream.flush()?;

        loop {
            let jpeg = read_jpeg_frame(&mut stream)?;

            let now = Instant::now();
            recent_times.push_back(now);
            while recent_times.len() > 10 {
                recent_times.pop_front();
            }
            let fps = if recent_times.len() >= 2 {
                let span = now
                    .duration_since(*recent_times.front().unwrap())
                    .as_secs_f32();
                if span > 0.05 {
                    ((recent_times.len() - 1) as f32 / span).min(60.0)
                } else {
                    0.0
                }
            } else {
                0.5
            };

            let tag = self.tag.read().map(|t| *t).unwrap_or_default();
            let id = *next_id;
            *next_id += 1;
            let captured_ms = now_unix_ms();
            let size = jpeg.len();

            let frame = Arc::new(CameraFrame {
                id,
                captured_ms,
                bytes: jpeg,
                layer: tag.layer,
                percent: tag.percent,
            });

            let timelapse_count = {
                let mut ring = self.timelapse.lock().expect("timelapse lock");
                let interval = if ring.len() < 24 {
                    Duration::from_secs(4)
                } else {
                    Duration::from_secs(12)
                };
                let layer_changed = tag.layer.is_some() && tag.layer != *last_timelapse_layer;
                let due = last_timelapse_at
                    .map(|t| now.duration_since(t) >= interval)
                    .unwrap_or(true);
                if due || layer_changed {
                    if ring.len() >= MAX_TIMELAPSE_FRAMES {
                        ring.pop_front();
                    }
                    ring.push_back(Arc::clone(&frame));
                    *last_timelapse_at = Some(now);
                    *last_timelapse_layer = tag.layer;
                }
                ring.len()
            };

            let _ = self.latest_tx.send_replace(Some(frame));
            let _ = self.pulse_tx.send(CameraPulse {
                id,
                captured_ms,
                size,
                fps,
                online: true,
                timelapse_count,
            });

            if let Ok(mut stats) = self.stats.write() {
                stats.online = true;
                stats.frame_id = id;
                stats.frame_count += 1;
                stats.fps = (fps * 100.0).round() / 100.0;
                stats.frame_bytes = size;
                stats.last_frame_ms = Some(captured_ms);
                stats.timelapse_count = timelapse_count;
                stats.error = None;
            }

            *backoff = Duration::from_secs(1);
        }
    }
}

/// Capture a single live JPEG snapshot from the P1S camera stream (port 6000 TLS).
pub fn capture_frame(printer: &Printer) -> Result<Vec<u8>> {
    let socket = printer.tcp(CAMERA_PORT)?;
    socket.set_read_timeout(Some(FRAME_READ_TIMEOUT))?;
    let mut stream = printer.tls(socket, &printer.tls_config())?;
    let auth = build_auth_packet(&printer.code)?;
    stream.write_all(&auth)?;
    stream.flush()?;
    read_jpeg_frame(&mut stream)
}

fn read_jpeg_frame(stream: &mut impl Read) -> Result<Vec<u8>> {
    let mut header = [0u8; 16];
    stream.read_exact(&mut header)?;
    let payload_len = u32::from_le_bytes([header[0], header[1], header[2], header[3]]) as usize;
    ensure!(
        (4..=MAX_FRAME_BYTES).contains(&payload_len),
        "unexpected camera frame size: {payload_len} bytes"
    );

    let mut jpeg = vec![0u8; payload_len];
    stream.read_exact(&mut jpeg)?;

    if jpeg.len() < 4 || jpeg[0] != 0xFF || jpeg[1] != 0xD8 {
        bail!("invalid camera JPEG header");
    }
    if jpeg[jpeg.len() - 2] != 0xFF || jpeg[jpeg.len() - 1] != 0xD9 {
        // Occasionally trailing zero padding can follow EOI; trim to EOI if present nearby.
        if let Some(pos) = jpeg.windows(2).rposition(|w| w == [0xFF, 0xD9]) {
            jpeg.truncate(pos + 2);
        } else {
            bail!("truncated camera JPEG frame");
        }
    }
    Ok(jpeg)
}

fn build_auth_packet(access_code: &str) -> Result<[u8; 80]> {
    let code_bytes = access_code.as_bytes();
    ensure!(
        code_bytes.len() <= 32,
        "printer access code exceeds 32-byte camera auth slot"
    );
    let mut packet = [0u8; 80];
    packet[0..4].copy_from_slice(&0x0000_0040u32.to_le_bytes());
    packet[4..8].copy_from_slice(&0x0000_3000u32.to_le_bytes());
    packet[16..20].copy_from_slice(b"bblp");
    packet[48..48 + code_bytes.len()].copy_from_slice(code_bytes);
    Ok(packet)
}

pub fn now_unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builds_valid_80_byte_camera_auth_packet() {
        let pkt = build_auth_packet("12345678").expect("auth packet");
        assert_eq!(&pkt[0..4], &0x40u32.to_le_bytes());
        assert_eq!(&pkt[4..8], &0x3000u32.to_le_bytes());
        assert_eq!(&pkt[8..16], &[0u8; 8]);
        assert_eq!(&pkt[16..20], b"bblp");
        assert_eq!(&pkt[20..48], &[0u8; 28]);
        assert_eq!(&pkt[48..56], b"12345678");
        assert_eq!(&pkt[56..80], &[0u8; 24]);
    }
}

use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::{Arc, RwLock, mpsc};
use std::thread;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use serde::Serialize;
use tokio::sync::broadcast;
use zip::ZipArchive;

use crate::camera::now_unix_ms;
use crate::ftps;
use crate::lan::Printer;
use format::{FeatureKind, Segment, Toolpath};
use geom::P1S_BUILD_VOLUME;

const MAX_DOWNLOAD_BYTES: u64 = 200 * 1024 * 1024;
const MAX_GPU_SEGMENTS: usize = 75_000;
const CHAMBER_HALF: f32 = 0.85;
const GEOMETRY_MAGIC: u32 = 0x4D4F_5441; // "ATOM" LE

#[derive(Clone, Debug, Serialize)]
pub struct FeatureBreakdown {
    pub id: u8,
    pub label: String,
    pub length_mm: f64,
    pub pct: f32,
    pub segments: usize,
}

#[derive(Clone, Debug, Serialize)]
pub struct LayerSummary {
    pub layer: u32,
    pub z_mm: f32,
    pub extrusion_mm: f32,
    pub cumulative_mm: f32,
    pub est_secs: f32,
    pub segments: u32,
}

#[derive(Clone, Debug, Serialize)]
pub struct JobAnalysis {
    pub status: String,
    pub file: String,
    pub download_pct: Option<u8>,
    pub error: Option<String>,
    pub file_bytes: u64,
    pub line_count: usize,
    pub layer_count: usize,
    pub extrusion_segments: usize,
    pub travel_segments: usize,
    pub retractions: usize,
    pub gpu_segments: usize,
    pub bounds_min: [f32; 3],
    pub bounds_max: [f32; 3],
    pub size_mm: [f32; 3],
    pub center_mm: [f32; 3],
    pub fits_p1s: bool,
    pub layer_height_mm: Option<f32>,
    pub filament_mm: f64,
    pub filament_m: f64,
    pub filament_g: f64,
    pub filament_g_from_header: bool,
    pub estimated_time: Option<String>,
    pub min_speed_mms: f32,
    pub max_speed_mms: f32,
    pub nozzle_temp_sliced: Option<u32>,
    pub bed_temp_sliced: Option<u32>,
    pub printer_model: Option<String>,
    pub has_feature_tags: bool,
    pub has_thumbnail: bool,
    pub features: Vec<FeatureBreakdown>,
    pub layers: Vec<LayerSummary>,
    pub total_extrusion_mm: f64,
    pub total_est_secs: f64,
    pub analyzed_ms: Option<u64>,
}

impl Default for JobAnalysis {
    fn default() -> Self {
        Self {
            status: "idle".into(),
            file: String::new(),
            download_pct: None,
            error: None,
            file_bytes: 0,
            line_count: 0,
            layer_count: 0,
            extrusion_segments: 0,
            travel_segments: 0,
            retractions: 0,
            gpu_segments: 0,
            bounds_min: [0.0; 3],
            bounds_max: [0.0; 3],
            size_mm: [0.0; 3],
            center_mm: [128.0, 128.0, 0.0],
            fits_p1s: true,
            layer_height_mm: None,
            filament_mm: 0.0,
            filament_m: 0.0,
            filament_g: 0.0,
            filament_g_from_header: false,
            estimated_time: None,
            min_speed_mms: 0.0,
            max_speed_mms: 0.0,
            nozzle_temp_sliced: None,
            bed_temp_sliced: None,
            printer_model: None,
            has_feature_tags: false,
            has_thumbnail: false,
            features: Vec::new(),
            layers: Vec::new(),
            total_extrusion_mm: 0.0,
            total_est_secs: 0.0,
            analyzed_ms: None,
        }
    }
}

struct StoredJob {
    analysis: JobAnalysis,
    geometry: Option<Arc<Vec<u8>>>,
    thumbnail: Option<Arc<Vec<u8>>>,
}

pub struct JobAnalyzer {
    stored: RwLock<StoredJob>,
    updates_tx: broadcast::Sender<JobAnalysis>,
    req_tx: mpsc::Sender<String>,
}

impl JobAnalyzer {
    pub fn spawn(printer: Printer) -> Arc<Self> {
        let (updates_tx, _) = broadcast::channel(16);
        let (req_tx, req_rx) = mpsc::channel::<String>();
        let analyzer = Arc::new(Self {
            stored: RwLock::new(StoredJob {
                analysis: JobAnalysis::default(),
                geometry: None,
                thumbnail: None,
            }),
            updates_tx,
            req_tx,
        });

        let worker = Arc::clone(&analyzer);
        thread::Builder::new()
            .name("p1s-job-analyzer".into())
            .spawn(move || worker.run_loop(printer, req_rx))
            .expect("spawn job analyzer");

        analyzer
    }

    pub fn notify_file(&self, file: &str) {
        let trimmed = file.trim();
        if trimmed.is_empty() {
            return;
        }
        let _ = self.req_tx.send(trimmed.to_owned());
    }

    pub fn analysis(&self) -> JobAnalysis {
        self.stored
            .read()
            .map(|s| s.analysis.clone())
            .unwrap_or_default()
    }

    pub fn geometry(&self) -> Option<Arc<Vec<u8>>> {
        self.stored.read().ok().and_then(|s| s.geometry.clone())
    }

    pub fn thumbnail(&self) -> Option<Arc<Vec<u8>>> {
        self.stored.read().ok().and_then(|s| s.thumbnail.clone())
    }

    pub fn subscribe(&self) -> broadcast::Receiver<JobAnalysis> {
        self.updates_tx.subscribe()
    }

    fn publish_status(
        &self,
        analysis: JobAnalysis,
        geometry: Option<Arc<Vec<u8>>>,
        thumbnail: Option<Arc<Vec<u8>>>,
    ) {
        if let Ok(mut guard) = self.stored.write() {
            guard.analysis = analysis.clone();
            if geometry.is_some() || analysis.status == "downloading" {
                guard.geometry = geometry;
            }
            if thumbnail.is_some() || analysis.status == "downloading" {
                guard.thumbnail = thumbnail;
            }
        }
        let _ = self.updates_tx.send(analysis);
    }

    fn run_loop(self: Arc<Self>, printer: Printer, req_rx: mpsc::Receiver<String>) {
        let mut last_ok_file = String::new();
        let mut last_fail: Option<(String, Instant)> = None;

        while let Ok(mut target) = req_rx.recv() {
            // Drain burst notifications to keep only the newest filename
            while let Ok(newer) = req_rx.try_recv() {
                target = newer;
            }
            if target == last_ok_file {
                continue;
            }
            if let Some((ref failed_name, at)) = last_fail
                && failed_name == &target
                && at.elapsed() < Duration::from_secs(30)
            {
                continue;
            }

            let mut loading = JobAnalysis {
                status: "downloading".into(),
                file: target.clone(),
                ..Default::default()
            };
            self.publish_status(loading.clone(), None, None);

            match self.fetch_and_analyze(&printer, &target) {
                Ok((analysis, geometry, thumbnail)) => {
                    last_ok_file = target;
                    last_fail = None;
                    self.publish_status(
                        analysis,
                        Some(Arc::new(geometry)),
                        thumbnail.map(Arc::new),
                    );
                }
                Err(err) => {
                    loading.status = "error".into();
                    loading.error = Some(format!("{err:#}"));
                    last_fail = Some((target, Instant::now()));
                    self.publish_status(loading, None, None);
                }
            }
        }
    }

    fn fetch_and_analyze(
        &self,
        printer: &Printer,
        remote_name: &str,
    ) -> Result<(JobAnalysis, Vec<u8>, Option<Vec<u8>>)> {
        let cached = cache_path_for(remote_name);
        let temp_holder;
        let local_path: &Path = if let Some(ref cp) = cached
            && cp.is_file()
            && cp.metadata().map(|m| m.len() > 0).unwrap_or(false)
        {
            cp.as_path()
        } else {
            let mut last_pct = 255u8;
            temp_holder = ftps::download(printer, remote_name, MAX_DOWNLOAD_BYTES, |got, total| {
                let pct = got
                    .saturating_mul(100)
                    .checked_div(total)
                    .map_or(0, |p| p.min(100) as u8);
                if pct != last_pct {
                    last_pct = pct;
                    self.publish_status(
                        JobAnalysis {
                            status: "downloading".into(),
                            file: remote_name.to_owned(),
                            download_pct: Some(pct),
                            file_bytes: total,
                            ..Default::default()
                        },
                        None,
                        None,
                    );
                }
            })
            .with_context(|| format!("download {remote_name} via FTPS"))?;

            if let Some(ref cp) = cached {
                if let Some(parent) = cp.parent() {
                    let _ = fs::create_dir_all(parent);
                    prune_job_cache(parent, 3);
                }
                if fs::copy(temp_holder.path(), cp).is_ok() {
                    cp.as_path()
                } else {
                    temp_holder.path()
                }
            } else {
                temp_holder.path()
            }
        };

        let analyzing = JobAnalysis {
            status: "analyzing".into(),
            file: remote_name.to_owned(),
            download_pct: Some(100),
            file_bytes: fs::metadata(local_path).map(|m| m.len()).unwrap_or(0),
            ..Default::default()
        };
        self.publish_status(analyzing, None, None);

        let thumbnail = extract_3mf_thumbnail(local_path);
        let toolpath = if remote_name.to_ascii_lowercase().ends_with(".gcode") {
            Toolpath::load_gcode(local_path)?
        } else {
            Toolpath::load_3mf(local_path).or_else(|_| Toolpath::load_gcode(local_path))?
        };

        let (analysis, geometry) = summarize_toolpath(remote_name, &toolpath, thumbnail.is_some());
        Ok((analysis, geometry, thumbnail))
    }
}

fn cache_path_for(remote_name: &str) -> Option<PathBuf> {
    let base = std::env::var_os("XDG_CACHE_HOME")
        .map(PathBuf::from)
        .filter(|p| p.is_absolute())
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".cache")))?;
    let safe: String = remote_name
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | '_') {
                c
            } else {
                '_'
            }
        })
        .collect();
    if safe.is_empty() {
        return None;
    }
    Some(base.join("atom_slicer").join("jobs").join(safe))
}

fn prune_job_cache(dir: &Path, keep: usize) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    let mut files: Vec<(std::time::SystemTime, PathBuf)> = entries
        .flatten()
        .filter_map(|e| {
            let meta = e.metadata().ok()?;
            meta.is_file()
                .then(|| (meta.modified().unwrap_or(std::time::UNIX_EPOCH), e.path()))
        })
        .collect();
    if files.len() < keep {
        return;
    }
    files.sort_by_key(|(t, _)| *t);
    let remove_count = files.len().saturating_sub(keep.saturating_sub(1));
    for (_, path) in files.into_iter().take(remove_count) {
        let _ = fs::remove_file(path);
    }
}

fn extract_3mf_thumbnail(path: &Path) -> Option<Vec<u8>> {
    let file = std::fs::File::open(path).ok()?;
    let mut archive = ZipArchive::new(file).ok()?;
    let candidates = [
        "Metadata/plate_1.png",
        "Metadata/plate_no_light_1.png",
        "Metadata/top_1.png",
        "Auxiliaries/.thumbnails/thumbnail_middle.png",
    ];
    for name in candidates {
        if let Ok(mut entry) = archive.by_name(name)
            && entry.size() > 64
            && entry.size() <= 4 * 1024 * 1024
        {
            let mut buf = Vec::with_capacity(entry.size() as usize);
            if entry.read_to_end(&mut buf).is_ok() && buf.starts_with(&[0x89, b'P', b'N', b'G']) {
                return Some(buf);
            }
        }
    }
    None
}

fn summarize_toolpath(file: &str, tp: &Toolpath, has_thumbnail: bool) -> (JobAnalysis, Vec<u8>) {
    let stats = &tp.stats;
    let layer_count = stats.layer_count.max(tp.layer_z.len());

    let mut feat_len = [0.0f64; FeatureKind::COUNT];
    let mut feat_segs = [0usize; FeatureKind::COUNT];
    let mut layer_ext = vec![0.0f64; layer_count];
    let mut layer_secs = vec![0.0f64; layer_count];
    let mut layer_segs = vec![0u32; layer_count];
    let mut total_ext_mm = 0.0f64;
    let mut total_est_secs = 0.0f64;

    for seg in &tp.segments {
        let len = f64::from((seg.b - seg.a).len());
        let dt = if seg.feedrate > 1.0 {
            len / (f64::from(seg.feedrate) / 60.0)
        } else {
            0.0
        };
        let li = seg.layer as usize;
        if li < layer_count {
            layer_secs[li] += dt;
        }
        total_est_secs += dt;

        if seg.feature != FeatureKind::Travel {
            let fi = seg.feature as usize;
            feat_len[fi] += len;
            feat_segs[fi] += 1;
            total_ext_mm += len;
            if li < layer_count {
                layer_ext[li] += len;
                layer_segs[li] = layer_segs[li].saturating_add(1);
            }
        }
    }

    let mut features = Vec::new();
    let all_kinds = [
        FeatureKind::OuterWall,
        FeatureKind::InnerWall,
        FeatureKind::Infill,
        FeatureKind::TopBottom,
        FeatureKind::Support,
        FeatureKind::Bridge,
        FeatureKind::SkirtBrim,
        FeatureKind::Other,
    ];
    for kind in all_kinds {
        let fi = kind as usize;
        if feat_segs[fi] > 0 {
            let pct = if total_ext_mm > 0.0 {
                ((feat_len[fi] / total_ext_mm) * 100.0) as f32
            } else {
                0.0
            };
            features.push(FeatureBreakdown {
                id: kind as u8,
                label: kind.label().to_owned(),
                length_mm: (feat_len[fi] * 10.0).round() / 10.0,
                pct: (pct * 10.0).round() / 10.0,
                segments: feat_segs[fi],
            });
        }
    }
    features.sort_by(|a, b| {
        b.length_mm
            .partial_cmp(&a.length_mm)
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let mut layers = Vec::with_capacity(layer_count);
    let mut cum_mm = 0.0f64;
    for i in 0..layer_count {
        cum_mm += layer_ext[i];
        let z_mm = tp.layer_z.get(i).copied().unwrap_or(0.0);
        layers.push(LayerSummary {
            layer: (i + 1) as u32,
            z_mm: (z_mm * 100.0).round() / 100.0,
            extrusion_mm: (layer_ext[i] as f32 * 10.0).round() / 10.0,
            cumulative_mm: (cum_mm as f32 * 10.0).round() / 10.0,
            est_secs: (layer_secs[i] as f32 * 10.0).round() / 10.0,
            segments: layer_segs[i],
        });
    }

    let (geometry, gpu_segments) = pack_gpu_geometry(tp);
    let (filament_g, filament_g_from_header) = stats.display_filament_grams();

    let bmin = stats.bounds.min;
    let bmax = stats.bounds.max;
    let size = stats.bounds.size();
    let center = stats.bounds.center();

    let analysis = JobAnalysis {
        status: "ready".into(),
        file: file.to_owned(),
        download_pct: Some(100),
        error: None,
        file_bytes: stats.file_bytes,
        line_count: stats.line_count,
        layer_count,
        extrusion_segments: stats.extrusion_segments,
        travel_segments: stats.travel_segments,
        retractions: stats.retractions,
        gpu_segments,
        bounds_min: [round2(bmin.x), round2(bmin.y), round2(bmin.z)],
        bounds_max: [round2(bmax.x), round2(bmax.y), round2(bmax.z)],
        size_mm: [round2(size.x), round2(size.y), round2(size.z)],
        center_mm: [round2(center.x), round2(center.y), round2(center.z)],
        fits_p1s: stats.fits_p1s,
        layer_height_mm: stats.layer_height_mm.map(round2),
        filament_mm: (stats.filament_mm * 10.0).round() / 10.0,
        filament_m: ((stats.filament_mm / 1000.0) * 100.0).round() / 100.0,
        filament_g: (filament_g * 10.0).round() / 10.0,
        filament_g_from_header,
        estimated_time: stats.estimated_time.clone(),
        min_speed_mms: round1(stats.min_feedrate / 60.0),
        max_speed_mms: round1(stats.max_feedrate / 60.0),
        nozzle_temp_sliced: stats.nozzle_temp,
        bed_temp_sliced: stats.bed_temp,
        printer_model: stats.printer_model.clone(),
        has_feature_tags: stats.has_feature_tags,
        has_thumbnail,
        features,
        layers,
        total_extrusion_mm: (total_ext_mm * 10.0).round() / 10.0,
        total_est_secs: (total_est_secs * 10.0).round() / 10.0,
        analyzed_ms: Some(now_unix_ms()),
    };

    (analysis, geometry)
}

fn feature_priority(kind: FeatureKind) -> u8 {
    match kind {
        FeatureKind::OuterWall => 0,
        FeatureKind::Bridge => 1,
        FeatureKind::TopBottom => 2,
        FeatureKind::InnerWall => 3,
        FeatureKind::Support => 4,
        FeatureKind::Infill => 5,
        FeatureKind::Other => 6,
        FeatureKind::SkirtBrim => 7,
        FeatureKind::Travel => 255,
    }
}

/// Simplifies consecutive extrusion chords along the same (layer, feature) polyline into
/// continuous gap-free segments, preserving sharp corners and closed contours.
fn simplify_polylines(segments: &[Segment], min_chord_mm: f32) -> Vec<Segment> {
    if min_chord_mm <= 0.0 {
        return segments
            .iter()
            .copied()
            .filter(|s| s.feature != FeatureKind::Travel)
            .collect();
    }
    let mut out = Vec::with_capacity(segments.len() / 3);
    let mut pending: Option<Segment> = None;
    let mut dir_acc = geom::Vec3::ZERO;

    for &seg in segments {
        if seg.feature == FeatureKind::Travel {
            if let Some(p) = pending.take() {
                out.push(p);
            }
            continue;
        }
        match pending {
            None => {
                dir_acc = (seg.b - seg.a).normalize().unwrap_or(geom::Vec3::ZERO);
                pending = Some(seg);
            }
            Some(mut cur) => {
                let connected = cur.layer == seg.layer
                    && cur.feature == seg.feature
                    && (seg.a - cur.b).len_sq() < 0.04;
                if connected {
                    let cur_len = (cur.b - cur.a).len();
                    let next_dir = (seg.b - seg.a).normalize().unwrap_or(dir_acc);
                    let cos_turn = dir_acc.dot(next_dir);
                    // Merge short curve chords smoothly; flush on sharp corners (> ~28 deg) or long spans
                    if cur_len < min_chord_mm && cos_turn > 0.88 {
                        cur.b = seg.b;
                        pending = Some(cur);
                        continue;
                    }
                }
                out.push(cur);
                dir_acc = (seg.b - seg.a).normalize().unwrap_or(geom::Vec3::ZERO);
                pending = Some(seg);
            }
        }
    }
    if let Some(p) = pending {
        out.push(p);
    }
    out
}

/// Packs extrusion segments into a zero-copy GPU vertex buffer binary:
/// - 32-byte header: magic, segment_count, layer_count, flags, bounds_min[3], max_z
/// - `segment_count * 2` vertices of 16 bytes each: `[gx, gy, gz, layer_1based * 16 + feature_id]`
fn pack_gpu_geometry(tp: &Toolpath) -> (Vec<u8>, usize) {
    // Adaptive polyline chord threshold keeps continuous contours gap-free even on 2M-segment prints
    let min_chord = if tp.stats.extrusion_segments > 600_000 {
        2.6
    } else if tp.stats.extrusion_segments > 200_000 {
        1.6
    } else if tp.stats.extrusion_segments > MAX_GPU_SEGMENTS {
        0.9
    } else {
        0.0
    };
    let simplified = simplify_polylines(&tp.segments, min_chord);

    let chosen: Vec<&Segment> = if simplified.len() <= MAX_GPU_SEGMENTS {
        simplified.iter().collect()
    } else {
        // Reserve budget proportionally across priority tiers so OuterWall + Bridges + TopBottom + Infill all shine!
        let mut buckets: [Vec<&Segment>; 8] = Default::default();
        for seg in &simplified {
            let p = feature_priority(seg.feature) as usize;
            if p < 8 {
                buckets[p].push(seg);
            }
        }
        // Budget shares: 50% OuterWall, 8% Bridge, 16% TopBottom, 12% InnerWall, 6% Support, 6% Infill, 2% Other/Skirt
        let shares: [usize; 8] = [
            MAX_GPU_SEGMENTS * 50 / 100,
            MAX_GPU_SEGMENTS * 8 / 100,
            MAX_GPU_SEGMENTS * 16 / 100,
            MAX_GPU_SEGMENTS * 12 / 100,
            MAX_GPU_SEGMENTS * 6 / 100,
            MAX_GPU_SEGMENTS * 6 / 100,
            MAX_GPU_SEGMENTS / 100,
            MAX_GPU_SEGMENTS / 100,
        ];
        let mut out = Vec::with_capacity(MAX_GPU_SEGMENTS);
        let mut spare = 0usize;
        for (idx, bucket) in buckets.iter().enumerate() {
            let cap = shares[idx] + spare;
            if bucket.len() <= cap {
                out.extend(bucket.iter().copied());
                spare = cap - bucket.len();
            } else {
                // Keep contiguous chunks/layers rather than breaking chords into dust
                let layer_stride = ((bucket.len() as f64) / (cap as f64)).ceil() as usize;
                let layer_stride = layer_stride.max(1);
                for seg in bucket.iter() {
                    if (seg.layer as usize).is_multiple_of(layer_stride) {
                        out.push(*seg);
                        if out.len() >= MAX_GPU_SEGMENTS {
                            break;
                        }
                    }
                }
                spare = 0;
            }
            if out.len() >= MAX_GPU_SEGMENTS {
                break;
            }
        }
        out
    };

    let seg_count = chosen.len();
    let mut buf = Vec::with_capacity(32 + seg_count * 32);
    buf.extend_from_slice(&GEOMETRY_MAGIC.to_le_bytes());
    buf.extend_from_slice(&(seg_count as u32).to_le_bytes());
    buf.extend_from_slice(&(tp.stats.layer_count as u32).to_le_bytes());
    buf.extend_from_slice(&0u32.to_le_bytes());
    buf.extend_from_slice(&tp.stats.bounds.min.x.to_le_bytes());
    buf.extend_from_slice(&tp.stats.bounds.min.y.to_le_bytes());
    buf.extend_from_slice(&tp.stats.bounds.min.z.to_le_bytes());
    buf.extend_from_slice(&tp.stats.bounds.max.z.to_le_bytes());

    let inv_x = (2.0 * CHAMBER_HALF) / P1S_BUILD_VOLUME.x;
    let inv_y = (2.0 * CHAMBER_HALF) / P1S_BUILD_VOLUME.y;
    let inv_z = (2.0 * CHAMBER_HALF) / P1S_BUILD_VOLUME.z;

    let push_vert = |out: &mut Vec<u8>, p: geom::Vec3, meta: f32| {
        let gx = p.x * inv_x - CHAMBER_HALF;
        let gy = p.z * inv_z - CHAMBER_HALF;
        let gz = (P1S_BUILD_VOLUME.y - p.y) * inv_y - CHAMBER_HALF;
        out.extend_from_slice(&gx.to_le_bytes());
        out.extend_from_slice(&gy.to_le_bytes());
        out.extend_from_slice(&gz.to_le_bytes());
        out.extend_from_slice(&meta.to_le_bytes());
    };

    for seg in chosen {
        // 1-based layer number matching Bambu MQTT `layer_num`
        let meta = ((seg.layer + 1) as f32) * 16.0 + (seg.feature as u8 as f32);
        push_vert(&mut buf, seg.a, meta);
        push_vert(&mut buf, seg.b, meta);
    }

    (buf, seg_count)
}

fn round1(v: f32) -> f32 {
    if v.is_finite() {
        (v * 10.0).round() / 10.0
    } else {
        0.0
    }
}

fn round2(v: f32) -> f32 {
    if v.is_finite() {
        (v * 100.0).round() / 100.0
    } else {
        0.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::BufReader;

    #[test]
    fn packs_gpu_geometry_header_and_vertices() {
        let gcode = ";TYPE:Outer wall\nG1 X10 Y20 Z0.2 E1.0 F1800\nG1 X50 Y20 Z0.2 E2.5\n;LAYER_CHANGE\n;TYPE:Infill\nG1 X50 Y60 Z0.4 E4.0\n";
        let tp = Toolpath::parse_reader(BufReader::new(gcode.as_bytes()), gcode.len() as u64, None)
            .expect("parse sample gcode");
        let (analysis, bin) = summarize_toolpath("test.gcode", &tp, false);
        assert_eq!(analysis.status, "ready");
        assert!(analysis.gpu_segments >= 2);
        assert_eq!(bin.len(), 32 + analysis.gpu_segments * 32);
        assert_eq!(&bin[0..4], &GEOMETRY_MAGIC.to_le_bytes());
    }
}

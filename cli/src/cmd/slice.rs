use std::fs::{self, File};
use std::io::{BufReader, Seek};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use anyhow::{Context, Result, bail, ensure};
use clap::Args;
use format::{Project, Sliced3mfInput, Toolpath, write_sliced_3mf};
use geom::Vec3;
use profile::{
    BedPlate, BrimType, FilamentProfile, InfillPattern, MachineProfile, PrintSequence,
    ProcessProfile, ScarfSeam, SeamPosition, SliceConfig, SupportType, WallOrder,
};
use render::{PreviewContent, ViewPreset, render_offscreen_png, render_plate_thumbnails};
use serde_json::Value;
use slicer::{
    PlatePrepOptions, SliceOutput, load_plate_inputs, prepare_plate, slice_prepared_plate,
};

use crate::theme::{ATOM_GLYPH, format_bytes, format_count};

/// Shared slicing & plate-preparation CLI flags used by both `slice` and `print`.
#[derive(Args, Clone, Debug, Default)]
pub struct SliceOptions {
    /// Nozzle diameter in mm (0.2, 0.4, 0.6, 0.8)
    #[arg(long)]
    pub nozzle: Option<f32>,
    /// Process preset (e.g. 0.08mm-extra-fine, 0.12mm-hq, 0.16mm-hq, 0.20mm-standard, 0.24mm-draft, 0.28mm-extra-draft)
    #[arg(long)]
    pub process: Option<String>,
    /// Filament preset (e.g. pla, pla-matte, pla-silk, petg-hf, petg, abs, asa, tpu)
    #[arg(long)]
    pub filament: Option<String>,
    /// Build plate type (textured-pei, smooth-pei, cool, engineering)
    #[arg(long)]
    pub plate: Option<String>,
    /// Apply BambuStudio / OrcaSlicer JSON profile overrides from a file
    #[arg(long, value_name = "FILE")]
    pub profile_json: Option<PathBuf>,
    /// Ignore embedded Metadata/project_settings.config inside .3mf inputs
    #[arg(long)]
    pub ignore_3mf_settings: bool,

    /// Layer height in mm
    #[arg(long)]
    pub layer_height: Option<f32>,
    /// First layer height in mm
    #[arg(long)]
    pub initial_layer_height: Option<f32>,
    /// Number of perimeter wall loops
    #[arg(long)]
    pub walls: Option<u8>,
    /// Wall printing order (inner-outer, outer-inner, inner-outer-inner)
    #[arg(long)]
    pub wall_order: Option<String>,
    /// Disable Arachne thin-wall gap fill
    #[arg(long)]
    pub no_arachne: bool,
    /// Number of solid top shell layers
    #[arg(long)]
    pub top_layers: Option<u8>,
    /// Number of solid bottom shell layers
    #[arg(long)]
    pub bottom_layers: Option<u8>,
    /// Sparse infill density percentage (0..100)
    #[arg(long)]
    pub infill: Option<f32>,
    /// Sparse infill pattern (grid, gyroid, rectilinear, aligned-rectilinear, triangles, cubic, honeycomb, concentric)
    #[arg(long)]
    pub infill_pattern: Option<String>,

    /// Bed adhesion brim (none, auto, outer, inner, both)
    #[arg(long)]
    pub brim: Option<String>,
    /// Brim width in mm
    #[arg(long)]
    pub brim_width: Option<f32>,
    /// Number of skirt loops around the plate
    #[arg(long)]
    pub skirt: Option<u8>,

    /// Support generation mode (none, normal, tree)
    #[arg(long)]
    pub support: Option<String>,
    /// Overhang threshold angle in degrees from horizontal (default 30)
    #[arg(long)]
    pub support_angle: Option<f32>,

    /// Seam placement strategy (aligned, nearest, back, random)
    #[arg(long)]
    pub seam: Option<String>,
    /// Scarf joint seam slope (none, contour, all)
    #[arg(long)]
    pub scarf_seam: Option<String>,
    /// Print sequence for multi-object plates (by-layer, by-object)
    #[arg(long)]
    pub sequence: Option<String>,
    /// Avoid crossing outer walls during travel moves
    #[arg(long, conflicts_with = "no_reduce_crossing_wall")]
    pub reduce_crossing_wall: bool,
    /// Allow direct travel across walls even for PETG
    #[arg(long)]
    pub no_reduce_crossing_wall: bool,
    /// Enable top surface ironing pass
    #[arg(long)]
    pub ironing: bool,
    /// Disable G2/G3 circular arc fitting
    #[arg(long)]
    pub no_arcs: bool,
    /// First-layer elephant foot compensation in mm
    #[arg(long)]
    pub elephant_foot: Option<f32>,
    /// XY outer contour compensation in mm (negative shrinks)
    #[arg(long)]
    pub xy_contour_comp: Option<f32>,
    /// XY inner hole compensation in mm (positive enlarges holes)
    #[arg(long)]
    pub xy_hole_comp: Option<f32>,

    /// Override nozzle temperature in °C
    #[arg(long)]
    pub nozzle_temp: Option<u16>,
    /// Override bed plate temperature in °C
    #[arg(long)]
    pub bed_temp: Option<u16>,
    /// Override auxiliary part-cooling fan percentage (0..100)
    #[arg(long)]
    pub aux_fan: Option<u8>,

    /// Auto-arrange parts on the P1S plate avoiding the front-left cutter zone
    #[arg(long)]
    pub arrange: bool,
    /// Allow 90° Z rotations while auto-arranging
    #[arg(long)]
    pub allow_rotations: bool,
    /// Center single part on the P1S build plate
    #[arg(long)]
    pub center: bool,
    /// Drop parts so their lowest Z sits on the build plate (Z=0)
    #[arg(long)]
    pub ensure_on_bed: bool,
    /// Orient each part onto its largest flat face before slicing
    #[arg(long)]
    pub lay_flat: bool,
    /// Split disconnected shells in an STL into separate objects
    #[arg(long)]
    pub split_shells: bool,
    /// Scale input geometry uniformly (`S`) or per axis (`SX,SY,SZ`)
    #[arg(long, value_name = "SCALE")]
    pub scale: Option<String>,
    /// Rotate input geometry in degrees (`RX,RY,RZ`)
    #[arg(long, value_name = "RX,RY,RZ")]
    pub rotate: Option<String>,
    /// Spacing between arranged objects in mm
    #[arg(long)]
    pub part_spacing: Option<f32>,

    /// Emit timelapse snapshot pauses at each layer change
    #[arg(long)]
    pub slice_timelapse: bool,
    /// Skip Vulkan thumbnail rendering when writing .3mf packages
    #[arg(long)]
    pub no_thumbnails: bool,
    /// Disable Vulkan GPU compute slicing and use CPU fallback
    #[arg(long)]
    pub cpu: bool,
}

#[derive(Args, Debug)]
pub struct SliceCommandArgs {
    /// Input .stl or .3mf files to slice
    #[arg(required = true, value_name = "INPUT")]
    pub inputs: Vec<PathBuf>,
    /// Output path (.gcode, .3mf, or .gcode.3mf)
    #[arg(short = 'o', long, value_name = "PATH")]
    pub out: Option<PathBuf>,
    /// Explicit G-code output path
    #[arg(long, value_name = "PATH")]
    pub out_gcode: Option<PathBuf>,
    /// Explicit Bambu P1S .gcode.3mf output path
    #[arg(long, value_name = "PATH")]
    pub out_3mf: Option<PathBuf>,
    /// Output directory (writes plate_1.gcode and result.json, matching BambuStudio CLI)
    #[arg(long, value_name = "DIR")]
    pub outputdir: Option<PathBuf>,
    /// Write slice summary JSON to a file
    #[arg(long, value_name = "PATH")]
    pub result_json: Option<PathBuf>,
    /// Render an offscreen Vulkan PNG preview of the sliced toolpath
    #[arg(long, value_name = "PATH")]
    pub png: Option<PathBuf>,
    /// Camera preset for --png output
    #[arg(long, value_enum, default_value_t = ViewPreset::Iso)]
    pub png_view: ViewPreset,
    /// Image width for --png output
    #[arg(long, default_value_t = 1280)]
    pub png_width: u32,
    /// Image height for --png output
    #[arg(long, default_value_t = 960)]
    pub png_height: u32,
    /// Emit JSON summary to stdout
    #[arg(long)]
    pub json: bool,

    #[command(flatten)]
    pub opts: SliceOptions,
}

pub struct ExecutedSlice {
    pub output: SliceOutput,
    pub cfg: SliceConfig,
}

/// Resolve configuration (defaults -> embedded 3MF -> --profile-json -> CLI overrides),
/// prepare plate, and slice on Vulkan GPU (or CPU if `--cpu`).
pub fn execute_slice(inputs: &[PathBuf], opts: &SliceOptions) -> Result<ExecutedSlice> {
    let path_refs: Vec<&Path> = inputs.iter().map(PathBuf::as_path).collect();
    let raw = load_plate_inputs(&path_refs)?;

    let mut cfg = SliceConfig::default();

    // 1. Embedded 3MF settings (unless ignored)
    if !opts.ignore_3mf_settings
        && let Some(ref embedded) = raw.embedded_settings
    {
        cfg.apply_bambu_json(embedded);
    }

    // 2. Explicit --profile-json file
    if let Some(ref profile_path) = opts.profile_json {
        let text = fs::read_to_string(profile_path)
            .with_context(|| format!("read profile JSON {}", profile_path.display()))?;
        let val: Value = serde_json::from_str(&text)
            .with_context(|| format!("parse profile JSON {}", profile_path.display()))?;
        cfg.apply_bambu_json(&val);
    }

    // 3. Explicit CLI presets & overrides always win
    apply_cli_overrides(&mut cfg, opts)?;

    let prep = build_prep_options(opts)?;
    let plate = prepare_plate(raw, &prep, &cfg)?;
    let output = slice_prepared_plate(&plate, &cfg)?;

    Ok(ExecutedSlice { output, cfg })
}

/// Slice inputs and build an in-memory Bambu P1S `.gcode.3mf` `Project` ready for FTPS upload.
pub fn slice_to_project(
    inputs: &[PathBuf],
    opts: &SliceOptions,
) -> Result<(Project, ExecutedSlice)> {
    let exec = execute_slice(inputs, opts)?;
    let mut temp = tempfile::tempfile().context("create temporary .gcode.3mf")?;
    write_3mf_package(&mut temp, &exec, !opts.no_thumbnails)?;
    temp.rewind()?;
    let stem = inputs
        .first()
        .and_then(|p| p.file_stem())
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "print".into());
    let project = Project::from_3mf_file(temp, &stem)?;
    Ok((project, exec))
}

pub fn run(args: SliceCommandArgs) -> Result<ExitCode> {
    let exec = execute_slice(&args.inputs, &args.opts)?;

    // Determine output destinations
    let mut gcode_paths: Vec<PathBuf> = Vec::new();
    let mut threemf_paths: Vec<PathBuf> = Vec::new();
    let mut json_paths: Vec<PathBuf> = Vec::new();

    if let Some(ref out) = args.out {
        let lower = out.to_string_lossy().to_ascii_lowercase();
        if lower.ends_with(".3mf") {
            threemf_paths.push(out.clone());
        } else {
            gcode_paths.push(out.clone());
        }
    }
    if let Some(ref p) = args.out_gcode {
        gcode_paths.push(p.clone());
    }
    if let Some(ref p) = args.out_3mf {
        threemf_paths.push(p.clone());
    }
    if let Some(ref dir) = args.outputdir {
        fs::create_dir_all(dir).with_context(|| format!("create outputdir {}", dir.display()))?;
        gcode_paths.push(dir.join("plate_1.gcode"));
        json_paths.push(dir.join("result.json"));
    }
    if let Some(ref p) = args.result_json {
        json_paths.push(p.clone());
    }

    // Default output if none specified and not --png / --json only
    if gcode_paths.is_empty() && threemf_paths.is_empty() && args.png.is_none() && !args.json {
        let stem = args.inputs[0]
            .file_stem()
            .unwrap_or_default()
            .to_string_lossy();
        let default_out = args.inputs[0]
            .parent()
            .unwrap_or_else(|| Path::new("."))
            .join(format!("{stem}.gcode.3mf"));
        threemf_paths.push(default_out);
    }

    for path in &gcode_paths {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }
        fs::write(path, exec.output.gcode.as_bytes())
            .with_context(|| format!("write {}", path.display()))?;
    }

    for path in &threemf_paths {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }
        let file = File::create(path).with_context(|| format!("create {}", path.display()))?;
        write_3mf_package(file, &exec, !args.opts.no_thumbnails)?;
    }

    let summary_json = serde_json::to_string_pretty(&exec.output.summary)?;
    for path in &json_paths {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }
        fs::write(path, &summary_json).with_context(|| format!("write {}", path.display()))?;
    }

    if let Some(ref png_path) = args.png {
        if let Some(parent) = png_path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }
        let tp = Toolpath::parse_reader(
            BufReader::new(exec.output.gcode.as_bytes()),
            exec.output.gcode.len() as u64,
            None,
        )?;
        let png_bytes = render_offscreen_png(
            &PreviewContent::Toolpath(Box::new(tp)),
            args.png_view,
            args.png_width,
            args.png_height,
        )?;
        fs::write(png_path, &png_bytes).with_context(|| format!("write {}", png_path.display()))?;
    }

    if args.json {
        println!("{summary_json}");
    } else {
        print_slice_summary(&exec, &gcode_paths, &threemf_paths, args.png.as_deref());
    }

    Ok(ExitCode::SUCCESS)
}

fn write_3mf_package<W: std::io::Write + Seek>(
    writer: W,
    exec: &ExecutedSlice,
    render_thumbs: bool,
) -> Result<()> {
    let (thumb_iso, thumb_top) = if render_thumbs {
        match Toolpath::parse_reader(
            BufReader::new(exec.output.gcode.as_bytes()),
            exec.output.gcode.len() as u64,
            None,
        )
        .and_then(|tp| render_plate_thumbnails(&PreviewContent::Toolpath(Box::new(tp))))
        {
            Ok(thumbs) => (
                Some((512, 512, thumbs.iso_rgba_512)),
                Some((512, 512, thumbs.top_rgba_512)),
            ),
            Err(err) => {
                eprintln!("warning: skipping Vulkan 3MF thumbnails ({err:#})");
                (None, None)
            }
        }
    } else {
        (None, None)
    };

    let s = &exec.output.summary;
    let input = Sliced3mfInput {
        gcode: &exec.output.gcode,
        object_names: &s.object_names,
        bounds: exec.output.bounds,
        prediction_secs: s.total_time_secs,
        filament_m: s.filament_mm / 1000.0,
        filament_g: s.filament_g,
        filament_type: &exec.cfg.filament.material,
        filament_color_hex: &exec.cfg.filament.color_hex,
        tray_info_idx: &exec.cfg.filament.tray_info_idx,
        nozzle_diameter_mm: exec.cfg.machine.nozzle_diameter_mm,
        layer_height_mm: exec.cfg.process.layer_height_mm,
        layer_count: s.layer_count,
        bed_plate_key: exec.cfg.plate.plate_json_key(),
        support_used: s.support_used,
        is_seq_print: exec.cfg.sequence == PrintSequence::ByObject,
        thumbnail_iso_rgba: thumb_iso,
        thumbnail_top_rgba: thumb_top,
    };
    write_sliced_3mf(writer, &input)
}

fn apply_cli_overrides(cfg: &mut SliceConfig, opts: &SliceOptions) -> Result<()> {
    if let Some(d) = opts.nozzle {
        cfg.machine = MachineProfile::p1s(d)?;
        cfg.process.scale_for_nozzle(d);
    }
    if let Some(ref p) = opts.process {
        cfg.process = ProcessProfile::by_name(p)?;
        cfg.process.scale_for_nozzle(cfg.machine.nozzle_diameter_mm);
    }
    if let Some(ref f) = opts.filament {
        cfg.filament = FilamentProfile::by_name(f)?;
        cfg.reduce_crossing_wall = cfg.filament.prefer_reduce_crossing_wall;
    }
    if let Some(ref p) = opts.plate {
        cfg.plate = BedPlate::parse(p)?;
    }

    if let Some(h) = opts.layer_height {
        ensure!(
            (0.04..=0.64).contains(&h),
            "layer-height must be 0.04..=0.64 mm"
        );
        cfg.process.layer_height_mm = h;
    }
    if let Some(h) = opts.initial_layer_height {
        ensure!(
            (0.08..=0.64).contains(&h),
            "initial-layer-height must be 0.08..=0.64 mm"
        );
        cfg.process.initial_layer_height_mm = h;
    }
    if let Some(w) = opts.walls {
        cfg.process.wall_loops = w.max(1);
    }
    if let Some(ref o) = opts.wall_order {
        cfg.wall_order = WallOrder::parse(o)?;
    }
    if opts.no_arachne {
        cfg.arachne_thin_walls = false;
    }
    if let Some(n) = opts.top_layers {
        cfg.process.top_shell_layers = n;
    }
    if let Some(n) = opts.bottom_layers {
        cfg.process.bottom_shell_layers = n;
    }
    if let Some(pct) = opts.infill {
        ensure!((0.0..=100.0).contains(&pct), "infill must be 0..=100%");
        cfg.process.sparse_infill_density = if pct > 1.0 { pct / 100.0 } else { pct };
    }
    if let Some(ref pat) = opts.infill_pattern {
        cfg.process.sparse_infill_pattern = InfillPattern::parse(pat)?;
    }
    if let Some(ref b) = opts.brim {
        cfg.brim = BrimType::parse(b)?;
    }
    if let Some(w) = opts.brim_width {
        cfg.process.brim_width_mm = w.max(0.0);
    }
    if let Some(n) = opts.skirt {
        cfg.skirt_loops = n;
    }
    if let Some(ref s) = opts.support {
        cfg.support = SupportType::parse(s)?;
    }
    if let Some(a) = opts.support_angle {
        cfg.support_threshold_deg = a.clamp(5.0, 80.0);
    }
    if let Some(ref s) = opts.seam {
        cfg.seam = SeamPosition::parse(s)?;
    }
    if let Some(ref sc) = opts.scarf_seam {
        cfg.scarf_seam = ScarfSeam::parse(sc)?;
    }
    if let Some(ref seq) = opts.sequence {
        cfg.sequence = PrintSequence::parse(seq)?;
    }
    if opts.reduce_crossing_wall {
        cfg.reduce_crossing_wall = true;
    } else if opts.no_reduce_crossing_wall {
        cfg.reduce_crossing_wall = false;
    }
    if opts.ironing {
        cfg.ironing = true;
    }
    if opts.no_arcs {
        cfg.arc_fitting = false;
    }
    if let Some(ef) = opts.elephant_foot {
        cfg.process.elephant_foot_comp_mm = ef.max(0.0);
    }
    if let Some(c) = opts.xy_contour_comp {
        cfg.xy_contour_comp_mm = c;
    }
    if let Some(c) = opts.xy_hole_comp {
        cfg.xy_hole_comp_mm = c;
    }
    if let Some(t) = opts.nozzle_temp {
        ensure!((150..=300).contains(&t), "nozzle-temp must be 150..=300°C");
        cfg.filament.nozzle_temp = t;
        cfg.filament.nozzle_temp_initial = t;
    }
    if let Some(t) = opts.bed_temp {
        ensure!(t <= 100, "bed-temp must be <= 100°C");
        cfg.filament.textured_plate_temp = t;
        cfg.filament.textured_plate_temp_initial = t;
        cfg.filament.hot_plate_temp = t;
        cfg.filament.hot_plate_temp_initial = t;
        cfg.filament.cool_plate_temp = t;
        cfg.filament.cool_plate_temp_initial = t;
        cfg.filament.eng_plate_temp = t;
        cfg.filament.eng_plate_temp_initial = t;
    }
    if let Some(p) = opts.aux_fan {
        ensure!(p <= 100, "aux-fan must be 0..=100%");
        cfg.filament.aux_fan_speed = p;
    }
    if opts.slice_timelapse {
        cfg.timelapse = true;
    }
    if opts.cpu {
        cfg.use_gpu = false;
    }
    Ok(())
}

fn build_prep_options(opts: &SliceOptions) -> Result<PlatePrepOptions> {
    let scale = match opts.scale.as_deref() {
        None => None,
        Some(raw) => Some(parse_vec3_or_uniform(raw, "scale")?),
    };
    let rotate_deg = match opts.rotate.as_deref() {
        None => None,
        Some(raw) => {
            let v = parse_vec3_triple(raw, "rotate")?;
            Some([f64::from(v.x), f64::from(v.y), f64::from(v.z)])
        }
    };
    Ok(PlatePrepOptions {
        arrange: opts.arrange,
        allow_rotations: opts.allow_rotations,
        center: opts.center,
        ensure_on_bed: opts.ensure_on_bed,
        lay_flat: opts.lay_flat,
        split_shells: opts.split_shells,
        scale,
        rotate_deg,
        part_spacing_mm: opts.part_spacing.unwrap_or(0.0),
    })
}

fn parse_vec3_or_uniform(raw: &str, name: &str) -> Result<Vec3> {
    let parts: Vec<&str> = raw.split(',').map(str::trim).collect();
    match parts.as_slice() {
        [s] => {
            let v: f32 = s
                .parse()
                .with_context(|| format!("invalid --{name} `{raw}`"))?;
            ensure!(v > 0.0 && v.is_finite(), "--{name} must be positive");
            Ok(Vec3::new(v, v, v))
        }
        [x, y, z] => {
            let vx: f32 = x.parse().with_context(|| format!("invalid --{name} X"))?;
            let vy: f32 = y.parse().with_context(|| format!("invalid --{name} Y"))?;
            let vz: f32 = z.parse().with_context(|| format!("invalid --{name} Z"))?;
            ensure!(
                vx > 0.0 && vy > 0.0 && vz > 0.0,
                "--{name} components must be positive"
            );
            Ok(Vec3::new(vx, vy, vz))
        }
        _ => bail!("--{name} expects `S` or `SX,SY,SZ`"),
    }
}

fn parse_vec3_triple(raw: &str, name: &str) -> Result<Vec3> {
    let parts: Vec<&str> = raw.split(',').map(str::trim).collect();
    let [x, y, z] = parts.as_slice() else {
        bail!("--{name} expects `RX,RY,RZ`");
    };
    let vx: f32 = x.parse().with_context(|| format!("invalid --{name} X"))?;
    let vy: f32 = y.parse().with_context(|| format!("invalid --{name} Y"))?;
    let vz: f32 = z.parse().with_context(|| format!("invalid --{name} Z"))?;
    Ok(Vec3::new(vx, vy, vz))
}

fn print_slice_summary(
    exec: &ExecutedSlice,
    gcode_paths: &[PathBuf],
    threemf_paths: &[PathBuf],
    png_path: Option<&Path>,
) {
    let s = &exec.output.summary;
    let dim = exec.output.bounds.size();
    println!(
        "{ATOM_GLYPH} atom_slicer / slice  ·  {}",
        s.object_names.join(", ")
    );
    println!(
        "  Engine:      {}",
        if let Some(ref gpu) = s.gpu_device {
            format!("Vulkan 1.3 compute ({gpu})")
        } else {
            "CPU".into()
        }
    );
    println!(
        "  Profile:     {} · {} · {} ({:.1} mm nozzle)",
        s.process_name, s.filament_name, s.bed_plate, s.nozzle_diameter_mm
    );
    println!(
        "  Temps:       Nozzle {}°C (1st {}°C)  ·  Bed {}°C  ·  Aux fan {}%",
        exec.cfg.filament.nozzle_temp,
        exec.cfg.filament.nozzle_temp_initial,
        exec.cfg.filament.plate_temp(exec.cfg.plate),
        exec.cfg.filament.aux_fan_speed
    );
    println!(
        "  Layers:      {} ({:.2} mm, max Z {:.2} mm)",
        format_count(s.layer_count),
        s.layer_height_mm,
        s.max_z_mm
    );
    println!(
        "  Footprint:   {:.1} × {:.1} × {:.1} mm  (X {:.1}..{:.1}, Y {:.1}..{:.1})",
        dim.x, dim.y, dim.z, s.bounds_min[0], s.bounds_max[0], s.bounds_min[1], s.bounds_max[1]
    );
    println!(
        "  Filament:    {:.2} m  ({:.2} g, {:.2} cm³)",
        s.filament_mm / 1000.0,
        s.filament_g,
        s.filament_cm3
    );
    println!("  Est. time:   {}", s.estimated_time);
    for p in gcode_paths {
        println!(
            "  G-code:      {} ({})",
            p.display(),
            format_bytes(exec.output.gcode.len() as u64)
        );
    }
    for p in threemf_paths {
        let bytes = fs::metadata(p).map(|m| m.len()).unwrap_or(0);
        println!("  3MF:         {} ({})", p.display(), format_bytes(bytes));
    }
    if let Some(p) = png_path {
        println!("  Preview PNG: {}", p.display());
    }
    for w in &s.warnings {
        println!("  Warning:     {w}");
    }
}

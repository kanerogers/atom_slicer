use anyhow::{Result, bail};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::filament::FilamentProfile;
use crate::machine::MachineProfile;
use crate::process::ProcessProfile;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum BedPlate {
    #[default]
    TexturedPei,
    SmoothPei,
    CoolPlate,
    EngineeringPlate,
}

impl BedPlate {
    pub fn bambu_name(self) -> &'static str {
        match self {
            Self::TexturedPei => "Textured PEI Plate",
            Self::SmoothPei => "High Temp Plate",
            Self::CoolPlate => "Cool Plate",
            Self::EngineeringPlate => "Engineering Plate",
        }
    }

    pub fn plate_json_key(self) -> &'static str {
        match self {
            Self::TexturedPei => "textured_plate",
            Self::SmoothPei => "hot_plate",
            Self::CoolPlate => "cool_plate",
            Self::EngineeringPlate => "eng_plate",
        }
    }

    pub fn parse(s: &str) -> Result<Self> {
        let lower = s.trim().to_ascii_lowercase();
        if lower.contains("textured") || lower == "pei" {
            Ok(Self::TexturedPei)
        } else if lower.contains("smooth") || lower.contains("high") || lower.contains("hot") {
            Ok(Self::SmoothPei)
        } else if lower.contains("cool") {
            Ok(Self::CoolPlate)
        } else if lower.contains("eng") {
            Ok(Self::EngineeringPlate)
        } else {
            bail!("unknown bed plate `{s}` (expected: textured-pei, smooth-pei, cool, engineering)")
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum InfillPattern {
    #[default]
    Grid,
    Gyroid,
    Rectilinear,
    AlignedRectilinear,
    Triangles,
    Cubic,
    Honeycomb,
    Concentric,
}

impl InfillPattern {
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().replace('_', "-").as_str() {
            "grid" => Ok(Self::Grid),
            "gyroid" => Ok(Self::Gyroid),
            "rectilinear" | "line" | "lines" => Ok(Self::Rectilinear),
            "aligned-rectilinear" | "alignedrectilinear" | "monotonic" | "monotonicline" => {
                Ok(Self::AlignedRectilinear)
            }
            "triangles" | "triangle" => Ok(Self::Triangles),
            "cubic" | "adaptivecubic" | "supportcubic" => Ok(Self::Cubic),
            "honeycomb" | "3dhoneycomb" => Ok(Self::Honeycomb),
            "concentric" => Ok(Self::Concentric),
            _ => bail!(
                "unknown infill pattern `{s}` (expected: grid, gyroid, rectilinear, aligned-rectilinear, triangles, cubic, honeycomb, concentric)"
            ),
        }
    }

    pub fn bambu_name(self) -> &'static str {
        match self {
            Self::Grid => "grid",
            Self::Gyroid => "gyroid",
            Self::Rectilinear => "rectilinear",
            Self::AlignedRectilinear => "alignedrectilinear",
            Self::Triangles => "triangles",
            Self::Cubic => "cubic",
            Self::Honeycomb => "honeycomb",
            Self::Concentric => "concentric",
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum WallOrder {
    #[default]
    InnerOuter,
    OuterInner,
    InnerOuterInner,
}

impl WallOrder {
    pub fn parse(s: &str) -> Result<Self> {
        match s
            .trim()
            .to_ascii_lowercase()
            .replace(['/', ' ', '_'], "-")
            .as_str()
        {
            "inner-outer" => Ok(Self::InnerOuter),
            "outer-inner" => Ok(Self::OuterInner),
            "inner-outer-inner" => Ok(Self::InnerOuterInner),
            _ => bail!(
                "unknown wall order `{s}` (expected: inner-outer, outer-inner, inner-outer-inner)"
            ),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum BrimType {
    #[default]
    None,
    Auto,
    OuterOnly,
    InnerOnly,
    OuterAndInner,
}

impl BrimType {
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().replace('_', "-").as_str() {
            "none" | "no-brim" | "off" => Ok(Self::None),
            "auto" | "auto-brim" => Ok(Self::Auto),
            "outer" | "outer-only" => Ok(Self::OuterOnly),
            "inner" | "inner-only" => Ok(Self::InnerOnly),
            "both" | "outer-and-inner" => Ok(Self::OuterAndInner),
            _ => bail!("unknown brim type `{s}` (expected: none, auto, outer, inner, both)"),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum SupportType {
    #[default]
    None,
    Normal,
    Tree,
}

impl SupportType {
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "none" | "off" | "0" => Ok(Self::None),
            "normal" | "grid" | "auto" | "1" => Ok(Self::Normal),
            "tree" | "organic" => Ok(Self::Tree),
            _ => bail!("unknown support type `{s}` (expected: none, normal, tree)"),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum SeamPosition {
    #[default]
    Aligned,
    Nearest,
    Back,
    Random,
}

impl SeamPosition {
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "aligned" => Ok(Self::Aligned),
            "nearest" => Ok(Self::Nearest),
            "back" | "rear" => Ok(Self::Back),
            "random" => Ok(Self::Random),
            _ => bail!("unknown seam position `{s}` (expected: aligned, nearest, back, random)"),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ScarfSeam {
    #[default]
    None,
    Contour,
    All,
}

impl ScarfSeam {
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().replace('_', "-").as_str() {
            "none" | "off" => Ok(Self::None),
            "contour" | "outer" => Ok(Self::Contour),
            "all" | "contour-and-hole" => Ok(Self::All),
            _ => bail!("unknown scarf seam `{s}` (expected: none, contour, all)"),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum PrintSequence {
    #[default]
    ByLayer,
    ByObject,
}

impl PrintSequence {
    pub fn parse(s: &str) -> Result<Self> {
        match s
            .trim()
            .to_ascii_lowercase()
            .replace([' ', '_'], "-")
            .as_str()
        {
            "by-layer" | "layer" => Ok(Self::ByLayer),
            "by-object" | "object" => Ok(Self::ByObject),
            _ => bail!("unknown print sequence `{s}` (expected: by-layer, by-object)"),
        }
    }
}

/// Complete, self-contained slicing configuration for the Bambu Lab P1S.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SliceConfig {
    pub machine: MachineProfile,
    pub process: ProcessProfile,
    pub filament: FilamentProfile,
    pub plate: BedPlate,
    pub wall_order: WallOrder,
    pub arachne_thin_walls: bool,
    pub brim: BrimType,
    pub skirt_loops: u8,
    pub skirt_distance_mm: f32,
    pub support: SupportType,
    pub support_threshold_deg: f32,
    pub support_top_z_distance_mm: f32,
    pub support_xy_distance_mm: f32,
    pub support_interface_layers: u8,
    pub seam: SeamPosition,
    pub scarf_seam: ScarfSeam,
    pub scarf_length_mm: f32,
    pub sequence: PrintSequence,
    pub reduce_crossing_wall: bool,
    pub xy_contour_comp_mm: f32,
    pub xy_hole_comp_mm: f32,
    pub ironing: bool,
    pub arc_fitting: bool,
    pub infill_wall_overlap: f32, // fraction of line width, e.g. 0.15
    pub extruder_idx: u8,
    pub timelapse: bool,
    pub use_gpu: bool,
}

impl Default for SliceConfig {
    fn default() -> Self {
        Self::new(
            MachineProfile::p1s_04(),
            ProcessProfile::standard_020(),
            FilamentProfile::bambu_pla_basic(),
            BedPlate::TexturedPei,
        )
    }
}

impl SliceConfig {
    pub fn new(
        machine: MachineProfile,
        mut process: ProcessProfile,
        filament: FilamentProfile,
        plate: BedPlate,
    ) -> Self {
        process.scale_for_nozzle(machine.nozzle_diameter_mm);
        let reduce_crossing_wall = filament.prefer_reduce_crossing_wall;
        Self {
            machine,
            process,
            filament,
            plate,
            wall_order: WallOrder::InnerOuter,
            arachne_thin_walls: true,
            brim: BrimType::None,
            skirt_loops: 0,
            skirt_distance_mm: 2.0,
            support: SupportType::None,
            support_threshold_deg: 30.0,
            support_top_z_distance_mm: 0.20,
            support_xy_distance_mm: 0.35,
            support_interface_layers: 2,
            seam: SeamPosition::Aligned,
            scarf_seam: ScarfSeam::None,
            scarf_length_mm: 20.0,
            sequence: PrintSequence::ByLayer,
            reduce_crossing_wall,
            xy_contour_comp_mm: 0.0,
            xy_hole_comp_mm: 0.0,
            ironing: false,
            arc_fitting: true,
            infill_wall_overlap: 0.15,
            extruder_idx: 0,
            timelapse: false,
            use_gpu: true,
        }
    }

    pub fn retraction_length(&self) -> f32 {
        self.filament
            .retraction_length_override
            .unwrap_or(self.machine.retraction_length_mm)
    }

    pub fn retraction_speed(&self) -> f32 {
        self.filament
            .retraction_speed_override
            .unwrap_or(self.machine.retraction_speed_mms)
    }

    pub fn z_hop(&self) -> f32 {
        self.filament
            .z_hop_override
            .unwrap_or(self.machine.z_hop_mm)
    }

    /// Apply BambuStudio / OrcaSlicer `project_settings.config` JSON overrides (such as those
    /// embedded inside `.3mf` files or passed via `--profile-json`).
    pub fn apply_bambu_json(&mut self, json: &Value) {
        let Some(obj) = json.as_object() else {
            return;
        };
        let get_str = |k: &str| -> Option<&str> {
            let v = obj.get(k)?;
            v.as_str().or_else(|| v.as_array()?.first()?.as_str())
        };
        let get_f32 = |k: &str| -> Option<f32> {
            if let Some(s) = get_str(k) {
                s.trim().trim_end_matches('%').parse::<f32>().ok()
            } else {
                obj.get(k)?.as_f64().map(|f| f as f32)
            }
        };
        let get_u8 = |k: &str| get_f32(k).map(|v| v.round().clamp(0.0, 255.0) as u8);
        let get_u16 = |k: &str| get_f32(k).map(|v| v.round().clamp(0.0, 65535.0) as u16);
        let get_bool = |k: &str| -> Option<bool> {
            match get_str(k) {
                Some("1" | "true" | "True") => Some(true),
                Some("0" | "false" | "False") => Some(false),
                _ => obj.get(k)?.as_bool(),
            }
        };

        // Filament preset hint first so individual overrides still win
        if let Some(fs) = get_str("filament_settings_id") {
            let lower = fs.to_ascii_lowercase();
            if lower.contains("petg hf") {
                self.filament = FilamentProfile::bambu_petg_hf();
            } else if lower.contains("petg") {
                self.filament = FilamentProfile::bambu_petg_basic();
            } else if lower.contains("pla matte") {
                self.filament = FilamentProfile::bambu_pla_matte();
            } else if lower.contains("abs") {
                self.filament = FilamentProfile::bambu_abs();
            } else if lower.contains("asa") {
                self.filament = FilamentProfile::bambu_asa();
            } else if lower.contains("tpu") {
                self.filament = FilamentProfile::bambu_tpu_95a();
            }
        }
        if let Some(ps) = get_str("print_settings_id") {
            let lower = ps.to_ascii_lowercase();
            if lower.contains("0.08") {
                self.process = ProcessProfile::extra_fine_008();
            } else if lower.contains("0.12") {
                self.process = ProcessProfile::hq_012();
            } else if lower.contains("0.16") && lower.contains("high quality") {
                self.process = ProcessProfile::hq_016();
            } else if lower.contains("0.16") {
                self.process = ProcessProfile::optimal_016();
            } else if lower.contains("0.20") && lower.contains("strength") {
                self.process = ProcessProfile::strength_020();
            } else if lower.contains("0.24") {
                self.process = ProcessProfile::draft_024();
            } else if lower.contains("0.28") {
                self.process = ProcessProfile::extra_draft_028();
            }
        }

        if let Some(v) = get_str("curr_bed_type")
            && let Ok(p) = BedPlate::parse(v)
        {
            self.plate = p;
        }
        if let Some(v) = get_f32("nozzle_diameter")
            && let Ok(m) = MachineProfile::p1s(v)
        {
            self.machine = m;
        }
        if let Some(v) = get_f32("layer_height") {
            self.process.layer_height_mm = v.clamp(0.04, 0.64);
        }
        if let Some(v) = get_f32("initial_layer_print_height") {
            self.process.initial_layer_height_mm = v.clamp(0.08, 0.64);
        }
        if let Some(v) = get_f32("outer_wall_line_width")
            && v > 0.1
        {
            self.process.outer_wall_width_mm = v;
        }
        if let Some(v) = get_f32("inner_wall_line_width")
            && v > 0.1
        {
            self.process.inner_wall_width_mm = v;
        }
        if let Some(v) = get_f32("sparse_infill_line_width")
            && v > 0.1
        {
            self.process.sparse_infill_width_mm = v;
        }
        if let Some(v) = get_f32("internal_solid_infill_line_width")
            && v > 0.1
        {
            self.process.solid_infill_width_mm = v;
        }
        if let Some(v) = get_f32("top_surface_line_width")
            && v > 0.1
        {
            self.process.top_surface_width_mm = v;
        }
        if let Some(v) = get_f32("initial_layer_line_width")
            && v > 0.1
        {
            self.process.initial_layer_width_mm = v;
        }
        if let Some(v) = get_u8("wall_loops") {
            self.process.wall_loops = v.max(1);
        }
        if let Some(v) = get_u8("top_shell_layers") {
            self.process.top_shell_layers = v;
        }
        if let Some(v) = get_u8("bottom_shell_layers") {
            self.process.bottom_shell_layers = v;
        }
        if let Some(v) = get_f32("sparse_infill_density") {
            self.process.sparse_infill_density =
                if v > 1.0 { v / 100.0 } else { v }.clamp(0.0, 1.0);
        }
        if let Some(v) = get_str("sparse_infill_pattern")
            && let Ok(p) = InfillPattern::parse(v)
        {
            self.process.sparse_infill_pattern = p;
        }
        if let Some(v) = get_str("wall_sequence")
            && let Ok(o) = WallOrder::parse(v)
        {
            self.wall_order = o;
        }
        if let Some(v) = get_str("wall_generator") {
            self.arachne_thin_walls = v.eq_ignore_ascii_case("arachne");
        }
        if let Some(v) = get_str("brim_type")
            && let Ok(b) = BrimType::parse(v)
        {
            self.brim = b;
        }
        if let Some(v) = get_f32("brim_width") {
            self.process.brim_width_mm = v.max(0.0);
        }
        if let Some(v) = get_f32("brim_object_gap") {
            self.process.brim_gap_mm = v.max(0.0);
        }
        if let Some(en) = get_bool("enable_support") {
            if en {
                let st = get_str("support_type").unwrap_or("normal");
                self.support = if st.to_ascii_lowercase().contains("tree") {
                    SupportType::Tree
                } else {
                    SupportType::Normal
                };
            } else {
                self.support = SupportType::None;
            }
        }
        if let Some(v) = get_f32("support_threshold_angle") {
            self.support_threshold_deg = v.clamp(5.0, 80.0);
        }
        if let Some(v) = get_f32("support_top_z_distance") {
            self.support_top_z_distance_mm = v.max(0.0);
        }
        if let Some(v) = get_str("seam_position")
            && let Ok(s) = SeamPosition::parse(v)
        {
            self.seam = s;
        }
        if let Some(v) = get_str("seam_slope_type")
            && let Ok(sc) = ScarfSeam::parse(v)
        {
            self.scarf_seam = sc;
        }
        if let Some(v) = get_f32("seam_slope_entire_loop")
            && v > 0.5
        {
            self.scarf_length_mm = 20.0;
        }
        if let Some(v) = get_str("print_sequence")
            && let Ok(seq) = PrintSequence::parse(v)
        {
            self.sequence = seq;
        }
        if let Some(v) = get_bool("reduce_crossing_wall") {
            self.reduce_crossing_wall = v;
        }
        if let Some(v) = get_f32("elefant_foot_compensation") {
            self.process.elephant_foot_comp_mm = v.max(0.0);
        }
        if let Some(v) = get_f32("xy_contour_compensation") {
            self.xy_contour_comp_mm = v;
        }
        if let Some(v) = get_f32("xy_hole_compensation") {
            self.xy_hole_comp_mm = v;
        }
        if let Some(v) = get_f32("outer_wall_speed")
            && v > 1.0
        {
            self.process.outer_wall_speed = v;
        }
        if let Some(v) = get_f32("inner_wall_speed")
            && v > 1.0
        {
            self.process.inner_wall_speed = v;
        }
        if let Some(v) = get_f32("sparse_infill_speed")
            && v > 1.0
        {
            self.process.sparse_infill_speed = v;
        }
        if let Some(v) = get_f32("internal_solid_infill_speed")
            && v > 1.0
        {
            self.process.solid_infill_speed = v;
        }
        if let Some(v) = get_f32("top_surface_speed")
            && v > 1.0
        {
            self.process.top_surface_speed = v;
        }
        if let Some(v) = get_f32("initial_layer_speed")
            && v > 1.0
        {
            self.process.initial_layer_speed = v;
        }
        if let Some(v) = get_f32("travel_speed")
            && v > 1.0
        {
            self.process.travel_speed = v;
        }
        if let Some(v) = get_f32("bridge_speed")
            && v > 1.0
        {
            self.process.bridge_speed = v;
        }
        if let Some(v) = get_f32("default_acceleration")
            && v > 50.0
        {
            self.process.default_accel = v;
        }
        if let Some(v) = get_f32("outer_wall_acceleration")
            && v > 50.0
        {
            self.process.outer_wall_accel = v;
        }
        if let Some(v) = get_u16("nozzle_temperature")
            && v >= 150
        {
            self.filament.nozzle_temp = v;
        }
        if let Some(v) = get_u16("nozzle_temperature_initial_layer")
            && v >= 150
        {
            self.filament.nozzle_temp_initial = v;
        }
        if let Some(v) = get_u16("textured_plate_temp") {
            self.filament.textured_plate_temp = v;
        }
        if let Some(v) = get_u16("textured_plate_temp_initial_layer") {
            self.filament.textured_plate_temp_initial = v;
        }
        if let Some(v) = get_u8("fan_min_speed") {
            self.filament.fan_min_speed = v.min(100);
        }
        if let Some(v) = get_u8("fan_max_speed") {
            self.filament.fan_max_speed = v.min(100);
        }
        if let Some(v) = get_u8("close_fan_the_first_x_layers") {
            self.filament.close_fan_first_layers = v;
        }
        if let Some(v) = get_u8("additional_cooling_fan_speed") {
            self.filament.aux_fan_speed = v.min(100);
        }
        if let Some(v) = get_f32("filament_max_volumetric_speed")
            && v > 0.5
        {
            self.filament.max_volumetric_speed = v;
        }
        if let Some(v) = get_f32("filament_flow_ratio")
            && v > 0.5
        {
            self.filament.flow_ratio = v;
        }
        if let Some(v) = get_f32("filament_density")
            && v > 0.5
        {
            self.filament.density_g_cm3 = v;
        }
        if let Some(v) = get_str("filament_type")
            && !v.is_empty()
        {
            self.filament.material = v.to_owned();
        }
        if let Some(v) = get_str("ironing_type") {
            self.ironing = !v.eq_ignore_ascii_case("no ironing") && !v.eq_ignore_ascii_case("none");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn resolves_presets_and_applies_bambu_3mf_overrides() {
        let mut cfg = SliceConfig::default();
        assert_eq!(cfg.filament.nozzle_temp, 220);
        assert_eq!(cfg.filament.textured_plate_temp, 55);
        assert_eq!(cfg.filament.aux_fan_speed, 70);

        cfg.apply_bambu_json(&json!({
            "filament_settings_id": ["Bambu PETG HF @BBL P1S 0.4 nozzle"],
            "print_settings_id": "0.16mm High Quality @BBL X1C",
            "wall_loops": "3",
            "sparse_infill_density": "25%",
            "seam_slope_type": "contour",
            "print_sequence": "by object"
        }));
        assert_eq!(cfg.filament.material, "PETG");
        assert_eq!(cfg.filament.nozzle_temp, 245);
        assert_eq!(cfg.filament.textured_plate_temp, 70);
        assert_eq!(cfg.filament.aux_fan_speed, 0);
        assert!((cfg.process.layer_height_mm - 0.16).abs() < 1e-4);
        assert_eq!(cfg.process.wall_loops, 3);
        assert!((cfg.process.sparse_infill_density - 0.25).abs() < 1e-4);
        assert_eq!(cfg.scarf_seam, ScarfSeam::Contour);
        assert_eq!(cfg.sequence, PrintSequence::ByObject);
    }

    #[test]
    fn start_gcode_includes_textured_pei_trim_and_bed_temps() {
        let cfg = SliceConfig::default();
        let gcode = cfg.machine.render_start_gcode(
            &cfg.filament,
            BedPlate::TexturedPei,
            [90.0, 90.0],
            [76.0, 76.0],
            0,
            15.0,
        );
        assert!(gcode.contains("M190 S55"));
        assert!(gcode.contains("M109 S220"));
        assert!(gcode.contains("G29.1 Z-0.04"));
        assert!(gcode.contains("G29 A X90.00 Y90.00 I76.00 J76.00"));
        assert!(gcode.contains("M106 P3 S180")); // PLA chamber fan
    }
}

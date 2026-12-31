use anyhow::{Result, bail};
use serde::{Deserialize, Serialize};

use crate::config::InfillPattern;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ProcessProfile {
    pub id: String,
    pub name: String,
    pub layer_height_mm: f32,
    pub initial_layer_height_mm: f32,
    pub outer_wall_width_mm: f32,
    pub inner_wall_width_mm: f32,
    pub sparse_infill_width_mm: f32,
    pub solid_infill_width_mm: f32,
    pub top_surface_width_mm: f32,
    pub initial_layer_width_mm: f32,
    pub support_width_mm: f32,
    pub wall_loops: u8,
    pub top_shell_layers: u8,
    pub bottom_shell_layers: u8,
    pub sparse_infill_density: f32, // 0.0 ..= 1.0
    pub sparse_infill_pattern: InfillPattern,
    pub outer_wall_speed: f32,
    pub inner_wall_speed: f32,
    pub sparse_infill_speed: f32,
    pub solid_infill_speed: f32,
    pub top_surface_speed: f32,
    pub initial_layer_speed: f32,
    pub initial_layer_infill_speed: f32,
    pub travel_speed: f32,
    pub bridge_speed: f32,
    pub overhang_speeds: [f32; 4], // [10-25%, 25-50%, 50-75%, 75-100%]; 0 = unchanged
    pub default_accel: f32,
    pub outer_wall_accel: f32,
    pub inner_wall_accel: f32,
    pub initial_layer_accel: f32,
    pub top_surface_accel: f32,
    pub travel_accel: f32,
    pub elephant_foot_comp_mm: f32,
    pub brim_width_mm: f32,
    pub brim_gap_mm: f32,
    pub resolution_mm: f32,
}

impl ProcessProfile {
    pub fn by_name(name: &str) -> Result<Self> {
        let key = name.trim().to_ascii_lowercase().replace([' ', '_'], "-");
        match key.as_str() {
            "0.08" | "0.08mm" | "0.08mm-extra-fine" | "extra-fine" => Ok(Self::extra_fine_008()),
            "0.12" | "0.12mm" | "0.12mm-hq" | "0.12mm-high-quality" | "fine" => Ok(Self::hq_012()),
            "0.16" | "0.16mm" | "0.16mm-hq" | "0.16mm-high-quality" => Ok(Self::hq_016()),
            "0.16mm-optimal" | "optimal" => Ok(Self::optimal_016()),
            "0.20" | "0.20mm" | "0.2" | "0.20mm-standard" | "standard" => Ok(Self::standard_020()),
            "0.20mm-strength" | "strength" => Ok(Self::strength_020()),
            "0.24" | "0.24mm" | "0.24mm-draft" | "draft" => Ok(Self::draft_024()),
            "0.28" | "0.28mm" | "0.28mm-extra-draft" | "extra-draft" => Ok(Self::extra_draft_028()),
            _ => bail!(
                "unknown process preset `{name}` (available: {})",
                Self::list_names().join(", ")
            ),
        }
    }

    pub fn list_names() -> &'static [&'static str] {
        &[
            "0.08mm-extra-fine",
            "0.12mm-hq",
            "0.16mm-hq",
            "0.16mm-optimal",
            "0.20mm-standard",
            "0.20mm-strength",
            "0.24mm-draft",
            "0.28mm-extra-draft",
        ]
    }

    pub fn standard_020() -> Self {
        Self {
            id: "0.20mm-standard".into(),
            name: "0.20mm Standard @BBL X1C".into(),
            layer_height_mm: 0.20,
            initial_layer_height_mm: 0.20,
            outer_wall_width_mm: 0.42,
            inner_wall_width_mm: 0.45,
            sparse_infill_width_mm: 0.45,
            solid_infill_width_mm: 0.42,
            top_surface_width_mm: 0.42,
            initial_layer_width_mm: 0.50,
            support_width_mm: 0.42,
            wall_loops: 2,
            top_shell_layers: 5,
            bottom_shell_layers: 3,
            sparse_infill_density: 0.15,
            sparse_infill_pattern: InfillPattern::Grid,
            outer_wall_speed: 200.0,
            inner_wall_speed: 300.0,
            sparse_infill_speed: 270.0,
            solid_infill_speed: 250.0,
            top_surface_speed: 200.0,
            initial_layer_speed: 50.0,
            initial_layer_infill_speed: 105.0,
            travel_speed: 500.0,
            bridge_speed: 50.0,
            overhang_speeds: [0.0, 50.0, 30.0, 10.0],
            default_accel: 10_000.0,
            outer_wall_accel: 5_000.0,
            inner_wall_accel: 8_000.0,
            initial_layer_accel: 500.0,
            top_surface_accel: 2_000.0,
            travel_accel: 10_000.0,
            elephant_foot_comp_mm: 0.15,
            brim_width_mm: 5.0,
            brim_gap_mm: 0.1,
            resolution_mm: 0.012,
        }
    }

    pub fn strength_020() -> Self {
        Self {
            id: "0.20mm-strength".into(),
            name: "0.20mm Strength @BBL X1C".into(),
            wall_loops: 6,
            sparse_infill_density: 0.25,
            outer_wall_speed: 60.0,
            ..Self::standard_020()
        }
    }

    pub fn hq_016() -> Self {
        Self {
            id: "0.16mm-hq".into(),
            name: "0.16mm High Quality @BBL X1C".into(),
            layer_height_mm: 0.16,
            top_shell_layers: 6,
            bottom_shell_layers: 4,
            sparse_infill_pattern: InfillPattern::Gyroid,
            outer_wall_speed: 60.0,
            inner_wall_speed: 150.0,
            sparse_infill_speed: 200.0,
            solid_infill_speed: 200.0,
            top_surface_speed: 150.0,
            overhang_speeds: [60.0, 30.0, 10.0, 10.0],
            default_accel: 4_000.0,
            outer_wall_accel: 2_000.0,
            ..Self::standard_020()
        }
    }

    pub fn optimal_016() -> Self {
        Self {
            id: "0.16mm-optimal".into(),
            name: "0.16mm Optimal @BBL X1C".into(),
            layer_height_mm: 0.16,
            top_shell_layers: 6,
            bottom_shell_layers: 4,
            sparse_infill_speed: 330.0,
            solid_infill_speed: 300.0,
            overhang_speeds: [60.0, 30.0, 10.0, 10.0],
            ..Self::standard_020()
        }
    }

    pub fn hq_012() -> Self {
        Self {
            id: "0.12mm-hq".into(),
            name: "0.12mm High Quality @BBL X1C".into(),
            layer_height_mm: 0.12,
            top_shell_layers: 5,
            bottom_shell_layers: 5,
            sparse_infill_pattern: InfillPattern::Gyroid,
            outer_wall_speed: 60.0,
            inner_wall_speed: 150.0,
            sparse_infill_speed: 180.0,
            solid_infill_speed: 180.0,
            top_surface_speed: 150.0,
            overhang_speeds: [60.0, 30.0, 10.0, 10.0],
            default_accel: 4_000.0,
            outer_wall_accel: 2_000.0,
            ..Self::standard_020()
        }
    }

    pub fn extra_fine_008() -> Self {
        Self {
            id: "0.08mm-extra-fine".into(),
            name: "0.08mm Extra Fine @BBL X1C".into(),
            layer_height_mm: 0.08,
            top_shell_layers: 9,
            bottom_shell_layers: 7,
            inner_wall_speed: 350.0,
            sparse_infill_speed: 450.0,
            solid_infill_speed: 350.0,
            overhang_speeds: [60.0, 30.0, 10.0, 10.0],
            ..Self::standard_020()
        }
    }

    pub fn draft_024() -> Self {
        Self {
            id: "0.24mm-draft".into(),
            name: "0.24mm Draft @BBL X1C".into(),
            layer_height_mm: 0.24,
            top_surface_width_mm: 0.45,
            top_shell_layers: 4,
            inner_wall_speed: 230.0,
            sparse_infill_speed: 230.0,
            solid_infill_speed: 230.0,
            ..Self::standard_020()
        }
    }

    pub fn extra_draft_028() -> Self {
        Self {
            id: "0.28mm-extra-draft".into(),
            name: "0.28mm Extra Draft @BBL X1C".into(),
            layer_height_mm: 0.28,
            top_surface_width_mm: 0.45,
            top_shell_layers: 4,
            inner_wall_speed: 200.0,
            sparse_infill_speed: 200.0,
            solid_infill_speed: 200.0,
            ..Self::standard_020()
        }
    }

    /// Scale line widths proportionally when using a non-0.4 mm nozzle.
    pub fn scale_for_nozzle(&mut self, nozzle_mm: f32) {
        let ratio = nozzle_mm / 0.4;
        if (ratio - 1.0).abs() < 0.02 {
            return;
        }
        self.outer_wall_width_mm *= ratio;
        self.inner_wall_width_mm *= ratio;
        self.sparse_infill_width_mm *= ratio;
        self.solid_infill_width_mm *= ratio;
        self.top_surface_width_mm *= ratio;
        self.initial_layer_width_mm *= ratio;
        self.support_width_mm *= ratio;
        self.layer_height_mm = self.layer_height_mm.min(nozzle_mm * 0.75);
        self.initial_layer_height_mm = self.initial_layer_height_mm.min(nozzle_mm * 0.75);
    }
}

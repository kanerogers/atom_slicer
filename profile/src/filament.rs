use anyhow::{Result, bail};
use serde::{Deserialize, Serialize};

use crate::config::BedPlate;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FilamentProfile {
    pub id: String,
    pub name: String,
    pub material: String,
    pub tray_info_idx: String,
    pub color_hex: String,
    pub density_g_cm3: f32,
    pub diameter_mm: f32,
    pub flow_ratio: f32,
    pub max_volumetric_speed: f32,
    pub nozzle_temp: u16,
    pub nozzle_temp_initial: u16,
    pub textured_plate_temp: u16,
    pub textured_plate_temp_initial: u16,
    pub hot_plate_temp: u16,
    pub hot_plate_temp_initial: u16,
    pub cool_plate_temp: u16,
    pub cool_plate_temp_initial: u16,
    pub eng_plate_temp: u16,
    pub eng_plate_temp_initial: u16,
    pub fan_min_speed: u8,
    pub fan_max_speed: u8,
    pub close_fan_first_layers: u8,
    pub overhang_fan_speed: u8,
    pub aux_fan_speed: u8,
    pub chamber_fan_speed: u8,
    pub slow_down_layer_time: f32,
    pub slow_down_min_speed: f32,
    pub retraction_length_override: Option<f32>,
    pub retraction_speed_override: Option<f32>,
    pub z_hop_override: Option<f32>,
    pub pressure_advance_k: f32,
    pub prefer_reduce_crossing_wall: bool,
}

impl FilamentProfile {
    pub fn plate_temp(&self, plate: BedPlate) -> u16 {
        match plate {
            BedPlate::TexturedPei => self.textured_plate_temp,
            BedPlate::SmoothPei => self.hot_plate_temp,
            BedPlate::CoolPlate => self.cool_plate_temp,
            BedPlate::EngineeringPlate => self.eng_plate_temp,
        }
    }

    pub fn plate_temp_initial(&self, plate: BedPlate) -> u16 {
        match plate {
            BedPlate::TexturedPei => self.textured_plate_temp_initial,
            BedPlate::SmoothPei => self.hot_plate_temp_initial,
            BedPlate::CoolPlate => self.cool_plate_temp_initial,
            BedPlate::EngineeringPlate => self.eng_plate_temp_initial,
        }
    }

    pub fn by_name(name: &str) -> Result<Self> {
        let key = name.trim().to_ascii_lowercase().replace([' ', '_'], "-");
        match key.as_str() {
            "pla" | "bambu-pla" | "bambu-pla-basic" | "pla-basic" => Ok(Self::bambu_pla_basic()),
            "pla-matte" | "bambu-pla-matte" => Ok(Self::bambu_pla_matte()),
            "pla-silk" | "bambu-pla-silk" => Ok(Self::bambu_pla_silk()),
            "generic-pla" => Ok(Self::generic_pla()),
            "petg-hf" | "bambu-petg-hf" => Ok(Self::bambu_petg_hf()),
            "petg" | "bambu-petg" | "bambu-petg-basic" | "petg-basic" => {
                Ok(Self::bambu_petg_basic())
            }
            "generic-petg" => Ok(Self::generic_petg()),
            "abs" | "bambu-abs" => Ok(Self::bambu_abs()),
            "asa" | "bambu-asa" => Ok(Self::bambu_asa()),
            "tpu" | "tpu-95a" | "bambu-tpu" | "bambu-tpu-95a" => Ok(Self::bambu_tpu_95a()),
            _ => bail!(
                "unknown filament preset `{name}` (available: {})",
                Self::list_names().join(", ")
            ),
        }
    }

    pub fn list_names() -> &'static [&'static str] {
        &[
            "pla",
            "pla-matte",
            "pla-silk",
            "generic-pla",
            "petg-hf",
            "petg",
            "generic-petg",
            "abs",
            "asa",
            "tpu",
        ]
    }

    pub fn bambu_pla_basic() -> Self {
        Self {
            id: "pla".into(),
            name: "Bambu PLA Basic @BBL P1S 0.4 nozzle".into(),
            material: "PLA".into(),
            tray_info_idx: "GFA00".into(),
            color_hex: "#00AE42".into(),
            density_g_cm3: 1.26,
            diameter_mm: 1.75,
            flow_ratio: 0.98,
            max_volumetric_speed: 21.0,
            nozzle_temp: 220,
            nozzle_temp_initial: 220,
            textured_plate_temp: 55,
            textured_plate_temp_initial: 55,
            hot_plate_temp: 55,
            hot_plate_temp_initial: 55,
            cool_plate_temp: 35,
            cool_plate_temp_initial: 35,
            eng_plate_temp: 55,
            eng_plate_temp_initial: 55,
            fan_min_speed: 100,
            fan_max_speed: 100,
            close_fan_first_layers: 1,
            overhang_fan_speed: 100,
            aux_fan_speed: 70,
            chamber_fan_speed: 70,
            slow_down_layer_time: 4.0,
            slow_down_min_speed: 20.0,
            retraction_length_override: None,
            retraction_speed_override: None,
            z_hop_override: None,
            pressure_advance_k: 0.02,
            prefer_reduce_crossing_wall: false,
        }
    }

    pub fn bambu_pla_matte() -> Self {
        Self {
            id: "pla-matte".into(),
            name: "Bambu PLA Matte @BBL P1S 0.4 nozzle".into(),
            tray_info_idx: "GFA01".into(),
            density_g_cm3: 1.32,
            max_volumetric_speed: 22.0,
            ..Self::bambu_pla_basic()
        }
    }

    pub fn bambu_pla_silk() -> Self {
        Self {
            id: "pla-silk".into(),
            name: "Bambu PLA Silk+ @BBL P1S 0.4 nozzle".into(),
            tray_info_idx: "GFA05".into(),
            density_g_cm3: 1.30,
            max_volumetric_speed: 15.0,
            nozzle_temp: 230,
            nozzle_temp_initial: 230,
            ..Self::bambu_pla_basic()
        }
    }

    pub fn generic_pla() -> Self {
        Self {
            id: "generic-pla".into(),
            name: "Generic PLA @BBL P1S 0.4 nozzle".into(),
            tray_info_idx: "GFL99".into(),
            density_g_cm3: 1.24,
            max_volumetric_speed: 12.0,
            ..Self::bambu_pla_basic()
        }
    }

    pub fn bambu_petg_hf() -> Self {
        Self {
            id: "petg-hf".into(),
            name: "Bambu PETG HF @BBL P1S 0.4 nozzle".into(),
            material: "PETG".into(),
            tray_info_idx: "GFG02".into(),
            color_hex: "#FFFFFF".into(),
            density_g_cm3: 1.28,
            diameter_mm: 1.75,
            flow_ratio: 0.95,
            max_volumetric_speed: 21.0,
            nozzle_temp: 245,
            nozzle_temp_initial: 230,
            textured_plate_temp: 70,
            textured_plate_temp_initial: 70,
            hot_plate_temp: 70,
            hot_plate_temp_initial: 70,
            cool_plate_temp: 0,
            cool_plate_temp_initial: 0,
            eng_plate_temp: 70,
            eng_plate_temp_initial: 70,
            fan_min_speed: 20,
            fan_max_speed: 40,
            close_fan_first_layers: 3,
            overhang_fan_speed: 100,
            aux_fan_speed: 0,
            chamber_fan_speed: 0,
            slow_down_layer_time: 10.0,
            slow_down_min_speed: 20.0,
            retraction_length_override: None,
            retraction_speed_override: None,
            z_hop_override: None,
            pressure_advance_k: 0.04,
            prefer_reduce_crossing_wall: true,
        }
    }

    pub fn bambu_petg_basic() -> Self {
        Self {
            id: "petg".into(),
            name: "Bambu PETG Basic @BBL X1C".into(),
            tray_info_idx: "GFG00".into(),
            density_g_cm3: 1.25,
            max_volumetric_speed: 15.0,
            nozzle_temp: 255,
            nozzle_temp_initial: 245,
            overhang_fan_speed: 50,
            slow_down_layer_time: 12.0,
            slow_down_min_speed: 10.0,
            retraction_length_override: Some(0.4),
            ..Self::bambu_petg_hf()
        }
    }

    pub fn generic_petg() -> Self {
        Self {
            id: "generic-petg".into(),
            name: "Generic PETG @BBL P1S 0.4 nozzle".into(),
            tray_info_idx: "GFG99".into(),
            max_volumetric_speed: 12.0,
            ..Self::bambu_petg_basic()
        }
    }

    pub fn bambu_abs() -> Self {
        Self {
            id: "abs".into(),
            name: "Bambu ABS @BBL P1S 0.4 nozzle".into(),
            material: "ABS".into(),
            tray_info_idx: "GFB00".into(),
            color_hex: "#444444".into(),
            density_g_cm3: 1.04,
            diameter_mm: 1.75,
            flow_ratio: 0.95,
            max_volumetric_speed: 16.0,
            nozzle_temp: 270,
            nozzle_temp_initial: 260,
            textured_plate_temp: 90,
            textured_plate_temp_initial: 90,
            hot_plate_temp: 90,
            hot_plate_temp_initial: 90,
            cool_plate_temp: 0,
            cool_plate_temp_initial: 0,
            eng_plate_temp: 90,
            eng_plate_temp_initial: 90,
            fan_min_speed: 10,
            fan_max_speed: 60,
            close_fan_first_layers: 3,
            overhang_fan_speed: 80,
            aux_fan_speed: 0,
            chamber_fan_speed: 0,
            slow_down_layer_time: 12.0,
            slow_down_min_speed: 20.0,
            retraction_length_override: Some(0.4),
            retraction_speed_override: None,
            z_hop_override: None,
            pressure_advance_k: 0.02,
            prefer_reduce_crossing_wall: false,
        }
    }

    pub fn bambu_asa() -> Self {
        Self {
            id: "asa".into(),
            name: "Bambu ASA @BBL X1C".into(),
            material: "ASA".into(),
            tray_info_idx: "GFB01".into(),
            density_g_cm3: 1.05,
            max_volumetric_speed: 18.0,
            nozzle_temp: 270,
            nozzle_temp_initial: 270,
            textured_plate_temp: 100,
            textured_plate_temp_initial: 100,
            hot_plate_temp: 100,
            hot_plate_temp_initial: 100,
            eng_plate_temp: 100,
            eng_plate_temp_initial: 100,
            fan_min_speed: 25,
            fan_max_speed: 35,
            ..Self::bambu_abs()
        }
    }

    pub fn bambu_tpu_95a() -> Self {
        Self {
            id: "tpu".into(),
            name: "Bambu TPU 95A @BBL X1C".into(),
            material: "TPU".into(),
            tray_info_idx: "GFU01".into(),
            color_hex: "#222222".into(),
            density_g_cm3: 1.22,
            diameter_mm: 1.75,
            flow_ratio: 1.0,
            max_volumetric_speed: 3.6,
            nozzle_temp: 230,
            nozzle_temp_initial: 230,
            textured_plate_temp: 35,
            textured_plate_temp_initial: 35,
            hot_plate_temp: 35,
            hot_plate_temp_initial: 35,
            cool_plate_temp: 30,
            cool_plate_temp_initial: 30,
            eng_plate_temp: 30,
            eng_plate_temp_initial: 30,
            fan_min_speed: 100,
            fan_max_speed: 100,
            close_fan_first_layers: 1,
            overhang_fan_speed: 100,
            aux_fan_speed: 70,
            chamber_fan_speed: 0,
            slow_down_layer_time: 8.0,
            slow_down_min_speed: 10.0,
            retraction_length_override: Some(0.4),
            retraction_speed_override: Some(25.0),
            z_hop_override: Some(0.0),
            pressure_advance_k: 0.0,
            prefer_reduce_crossing_wall: true,
        }
    }
}

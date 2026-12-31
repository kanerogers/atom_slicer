use anyhow::{Result, bail};
use serde::{Deserialize, Serialize};

use crate::config::BedPlate;
use crate::filament::FilamentProfile;

/// Hardware limits & Bambu Lab P1S firmware G-code templates.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MachineProfile {
    pub name: String,
    pub model: String,
    pub nozzle_diameter_mm: f32,
    pub bed_size_x: f32,
    pub bed_size_y: f32,
    pub bed_size_z: f32,
    pub max_speed_xy: f32,
    pub max_speed_z: f32,
    pub max_speed_e: f32,
    pub max_accel_xy: f32,
    pub max_accel_z: f32,
    pub max_accel_travel: f32,
    pub max_jerk_xy: f32,
    pub retraction_length_mm: f32,
    pub retraction_speed_mms: f32,
    pub deretraction_speed_mms: f32,
    pub z_hop_mm: f32,
    pub wipe_distance_mm: f32,
}

impl MachineProfile {
    pub fn p1s(nozzle_mm: f32) -> Result<Self> {
        let nozzle_label = if (nozzle_mm - 0.2).abs() < 0.02 {
            "0.2"
        } else if (nozzle_mm - 0.4).abs() < 0.02 {
            "0.4"
        } else if (nozzle_mm - 0.6).abs() < 0.02 {
            "0.6"
        } else if (nozzle_mm - 0.8).abs() < 0.02 {
            "0.8"
        } else {
            bail!(
                "unsupported P1S nozzle diameter {nozzle_mm:.2} mm (supported: 0.2, 0.4, 0.6, 0.8)"
            );
        };
        Ok(Self {
            name: format!("Bambu Lab P1S {nozzle_label} nozzle"),
            model: "Bambu Lab P1S".into(),
            nozzle_diameter_mm: nozzle_mm,
            bed_size_x: 256.0,
            bed_size_y: 256.0,
            bed_size_z: 256.0,
            max_speed_xy: 500.0,
            max_speed_z: 20.0,
            max_speed_e: 30.0,
            max_accel_xy: 20_000.0,
            max_accel_z: 500.0,
            max_accel_travel: 9_000.0,
            max_jerk_xy: 9.0,
            retraction_length_mm: if nozzle_mm <= 0.25 { 0.6 } else { 0.8 },
            retraction_speed_mms: 30.0,
            deretraction_speed_mms: 30.0,
            z_hop_mm: 0.4,
            wipe_distance_mm: 2.0,
        })
    }

    pub fn p1s_04() -> Self {
        Self::p1s(0.4).unwrap()
    }

    /// Emit exact Bambu Lab P1S start G-code sequence (matching Bambu Studio's P1S template).
    #[allow(clippy::too_many_arguments)]
    pub fn render_start_gcode(
        &self,
        filament: &FilamentProfile,
        plate: BedPlate,
        first_layer_min: [f32; 2],
        first_layer_size: [f32; 2],
        extruder_idx: u8,
        outer_wall_volumetric_speed: f32,
    ) -> String {
        let bed_init = filament.plate_temp_initial(plate);
        let bed_main = filament.plate_temp(plate);
        let noz_init = filament.nozzle_temp_initial;
        let noz_drop = noz_init.saturating_sub(20).max(140);
        let flush_speed = (filament.max_volumetric_speed / 2.4053 * 60.0).clamp(120.0, 900.0);
        let flush_temp = noz_init.max(filament.nozzle_temp);
        let load_feed = (outer_wall_volumetric_speed / (0.3 * 0.5) * 60.0).clamp(600.0, 4800.0);
        let load_feed_slow = (load_feed / 4.0).max(200.0);

        let pla_chamber_fan =
            if filament.material.eq_ignore_ascii_case("PLA") && (bed_main > 45 || bed_init > 45) {
                "    M106 P3 S180 ; Prevent PLA heat creep\n"
            } else {
                ""
            };
        let textured_z_trim = if plate == BedPlate::TexturedPei {
            "G29.1 Z-0.04 ; for Textured PEI Plate\n"
        } else {
            ""
        };

        let min_x = first_layer_min[0].clamp(5.0, 240.0);
        let min_y = first_layer_min[1].clamp(5.0, 240.0);
        let size_x = first_layer_size[0].clamp(10.0, 250.0 - min_x);
        let size_y = first_layer_size[1].clamp(10.0, 250.0 - min_y);

        let nozzle_tag = format!("{:.1}", self.nozzle_diameter_mm);
        format!(
            "\
;===== machine: P1S-{nozzle_tag} (atom_slicer) ========================
;===== turn on the HB fan & MC board fan =================
M104 S75 ;set extruder temp to turn on the HB fan and prevent filament oozing from nozzle
M710 A1 S255 ;turn on MC fan by default(P1S)
;===== reset machine status =================
M290 X40 Y40 Z2.6666666
G91
M17 Z0.4 ; lower the z-motor current
G380 S2 Z30 F300 ; lower the hotbed to prevent nozzle collision
G380 S2 Z-25 F300 ;
G1 Z5 F300;
G90
M17 X1.2 Y1.2 Z0.75 ; reset motor current to default
M960 S5 P1 ; turn on logo lamp
G90
M220 S100 ;Reset Feedrate
M221 S100 ;Reset Flowrate
M73.2   R1.0 ;Reset left time magnitude
M1002 set_gcode_claim_speed_level : 5
M221 X0 Y0 Z0 ; turn off soft endstop
G29.1 Z+0.0 ; clear z-trim value first
M204 S10000 ; init ACC set to 10m/s^2

;===== heatbed preheat ====================
M1002 gcode_claim_action:54
M140 S{bed_init} ;set bed temp
M190 S{bed_init} ;wait for bed temp

;=============turn on fans to prevent PLA jamming=================
{pla_chamber_fan}M106 P2 S100 ; turn on big fan to cool down toolhead

;===== prepare print temperature and material ==========
M104 S{noz_init} ;set extruder temp
G91
G0 Z10 F1200
G90
G28 X
M975 S1 ; turn on vibration suppression
G1 X60 F12000
G1 Y245
G1 Y265 F3000
M620 M
M620 S{extruder_idx}A   ; switch material if AMS exist
    M109 S{noz_init}
    G1 X120 F12000
    G1 X20 Y50 F12000
    G1 Y-3
    T{extruder_idx}
    G1 X54 F12000
    G1 Y265
    M400
M621 S{extruder_idx}A
M620.1 E F{flush_speed:.1} T{flush_temp}

M412 S1 ; ===turn on filament runout detection===

M109 S250 ;set nozzle to common flush temp
M106 P1 S0
G92 E0
G1 E50 F200
M400
M104 S{noz_init}
G92 E0
G1 E50 F200
M400
M106 P1 S255
G92 E0
G1 E5 F300
M109 S{noz_drop} ; drop nozzle temp, make filament shrink a bit
G92 E0
G1 E-0.5 F300

G1 X70 F9000
G1 X76 F15000
G1 X65 F15000
G1 X76 F15000
G1 X65 F15000; shake to put down garbage
G1 X80 F6000
G1 X95 F15000
G1 X80 F15000
G1 X165 F15000; wipe and shake
M400
M106 P1 S0
;===== prepare print temperature and material end =====

;===== wipe nozzle ===============================
M1002 gcode_claim_action : 14
M975 S1
M106 S255
G1 X65 Y230 F18000
G1 Y264 F6000
M109 S{noz_drop}
G1 X100 F18000 ; first wipe mouth

G0 X135 Y253 F20000  ; move to exposed steel surface edge
G28 Z P0 T300; home z with low precision, permit 300deg temperature
G29.2 S0 ; turn off ABL
G0 Z5 F20000

G1 X60 Y265
G92 E0
G1 E-0.5 F300 ; retract more
G1 X100 F5000; second wipe mouth
G1 X70 F15000
G1 X100 F5000
G1 X70 F15000
G1 X100 F5000
G1 X70 F15000
G1 X100 F5000
G1 X70 F15000
G1 X90 F5000
G0 X128 Y261 Z-1.5 F20000  ; move to exposed steel surface and stop the nozzle
M104 S140 ; set temp down to heatbed acceptable
M106 S255 ; turn on fan (G28 has turned off fan)

M221 S; push soft endstop status
M221 Z0 ;turn off Z axis endstop
G0 Z0.5 F20000
G0 X125 Y259.5 Z-1.01
G0 X131 F211
G0 X124
G0 Z0.5 F20000
G0 X125 Y262.5
G0 Z-1.01
G0 X131 F211
G0 X124
G0 Z0.5 F20000
G0 X125 Y260.0
G0 Z-1.01
G0 X131 F211
G0 X124
G0 Z0.5 F20000
G0 X125 Y262.0
G0 Z-1.01
G0 X131 F211
G0 X124
G0 Z0.5 F20000
G0 X125 Y260.5
G0 Z-1.01
G0 X131 F211
G0 X124
G0 Z0.5 F20000
G0 X125 Y261.5
G0 Z-1.01
G0 X131 F211
G0 X124
G0 Z0.5 F20000
G0 X125 Y261.0
G0 Z-1.01
G0 X131 F211
G0 X124
G0 X128
G2 I0.5 J0 F300
G2 I0.5 J0 F300
G2 I0.5 J0 F300
G2 I0.5 J0 F300

M109 S140 ; wait nozzle temp down to heatbed acceptable
G2 I0.5 J0 F3000
G2 I0.5 J0 F3000
G2 I0.5 J0 F3000
G2 I0.5 J0 F3000

M221 R; pop softend status
G1 Z10 F1200
M400
G1 Z10
G1 F30000
G1 X230 Y15
G29.2 S1 ; turn on ABL
M106 S0 ; turn off fan
;===== wipe nozzle end ================================

;===== bed leveling ==================================
M1002 judge_flag g29_before_print_flag
M622 J1
    M1002 gcode_claim_action : 1
    G29 A X{min_x:.2} Y{min_y:.2} I{size_x:.2} J{size_y:.2}
    M400
    M500 ; save cali data
M623
;===== bed leveling end ================================

;===== home after wipe mouth============================
M1002 judge_flag g29_before_print_flag
M622 J0
    M1002 gcode_claim_action : 13
    G28
M623
;===== home after wipe mouth end =======================

M975 S1 ; turn on vibration suppression

{pla_chamber_fan}M106 P2 S100 ; turn on big fan to cool down toolhead
M104 S{noz_init} ; set extrude temp earlier

;===== mech mode fast check============================
G1 X128 Y128 Z10 F20000
M400 P200
M970.3 Q1 A7 B30 C80 H15 K0
M974 Q1 S2 P0
G1 X128 Y128 Z10 F20000
M400 P200
M970.3 Q0 A7 B30 C90 Q0 H15 K0
M974 Q0 S2 P0
M975 S1
G1 F30000
G1 X230 Y15
G28 X ; re-home XY
;===== mech mode fast check end ========================

;===== nozzle load line ===============================
M975 S1
G90
M83
T1000
G1 X18.0 Y1.0 Z0.8 F18000;Move to start position
M109 S{noz_init}
G1 Z0.2
G0 E2 F300
G0 X240 E15 F{load_feed:.0}
G0 Y11 E0.700 F{load_feed_slow:.0}
G0 X239.5
G0 E0.2
G0 Y1.5 E0.700
G0 X18 E15 F{load_feed:.0}
M400

;===== bed plate Z trim ===============================
;curr_bed_type={plate_name}
{textured_z_trim};========prepare for first layer =============
M1002 gcode_claim_action : 0
M106 S0 ; turn off fan
M106 P2 S0 ; turn off big fan
M106 P3 S0 ; turn off chamber fan
M975 S1 ; turn on mech mode suppression
",
            plate_name = plate.bambu_name()
        )
    }

    /// Emit exact Bambu Lab P1S end G-code sequence.
    pub fn render_end_gcode(&self, max_layer_z: f32) -> String {
        let lift_z = (max_layer_z + 0.5).min(250.0);
        let (park_z1, park_z2) = if max_layer_z + 100.0 < 250.0 {
            (max_layer_z + 100.0, max_layer_z + 98.0)
        } else {
            (250.0, 248.0)
        };
        format!(
            "\
;===== machine end gcode (P1S) =====================
M400 ; wait for buffer to clear
G92 E0 ; zero the extruder
G1 E-0.8 F1800 ; retract
G1 Z{lift_z:.2} F900 ; lower z a little
G1 X65 Y245 F12000 ; move to safe pos
G1 Y265 F3000
G1 X65 Y245 F12000
G1 Y265 F3000
M140 S0 ; turn off bed
M106 S0 ; turn off fan
M106 P2 S0 ; turn off remote part cooling fan
M106 P3 S0 ; turn off chamber cooling fan

G1 X100 F12000 ; wipe
; pull back filament to AMS
M620 S255
G1 X20 Y50 F12000
G1 Y-3
T255
G1 X65 F12000
G1 Y265
G1 X100 F12000 ; wipe
M621 S255
M104 S0 ; turn off hotend

M622.1 S1
M1002 judge_flag timelapse_record_flag
M622 J1
    M400 ; wait all motion done
    M991 S0 P-1 ; end smooth timelapse at safe pos
    M400 S3 ; wait for last picture
M623

M400 ; wait all motion done
M17 S
M17 Z0.4 ; lower z motor current to reduce impact
G1 Z{park_z1:.2} F600
G1 Z{park_z2:.2}
M400 P100
M17 R ; restore z current

M220 S100  ; Reset feedrate magnitude
M201.2 K1.0 ; Reset acc magnitude
M73.2   R1.0 ; Reset left time magnitude
M1002 set_gcode_claim_speed_level : 0
M17 X0.8 Y0.8 Z0.5 ; lower motor current to 45% power
"
        )
    }

    pub fn render_layer_change_gcode(
        layer_idx: usize,
        total_layers: usize,
        timelapse: bool,
    ) -> String {
        let mut s = format!(
            "; layer num/total_layer_count: {}/{total_layers}\n; update layer progress\nM73 L{}\nM991 S0 P{layer_idx} ;notify layer change\n",
            layer_idx + 1,
            layer_idx + 1
        );
        if timelapse {
            s.push_str(
                "; SKIPPABLE_START\n; SKIPTYPE: timelapse\nM622.1 S1\nM1002 judge_flag timelapse_record_flag\nM622 J1\nM971 S11 C10 O0\nM1004 S5 P1\nM623\n; SKIPPABLE_END\n",
            );
        }
        s
    }
}

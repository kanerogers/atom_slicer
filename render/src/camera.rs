use std::f32::consts::{FRAC_PI_2, PI};

use clap::ValueEnum;
use geom::Bounds;
use glam::{Mat4, Vec3 as GVec3, Vec4};

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum ViewPreset {
    Iso,
    Top,
    Front,
    Right,
}

impl ViewPreset {
    pub fn angles(self) -> (f32, f32) {
        match self {
            Self::Iso => (0.62, 0.46),
            Self::Top => (0.0, FRAC_PI_2 - 0.002),
            Self::Front => (0.0, 0.0),
            Self::Right => (FRAC_PI_2, 0.0),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MeshShade {
    Studio,
    Overhang,
    Elevation,
    Meshlets,
    Wireframe,
}

impl MeshShade {
    pub(crate) fn next(self) -> Self {
        match self {
            Self::Studio => Self::Overhang,
            Self::Overhang => Self::Elevation,
            Self::Elevation => Self::Meshlets,
            Self::Meshlets => Self::Wireframe,
            Self::Wireframe => Self::Studio,
        }
    }

    pub(crate) fn label(self) -> &'static str {
        match self {
            Self::Studio => "Studio PBR",
            Self::Overhang => "Overhang",
            Self::Elevation => "Elevation",
            Self::Meshlets => "Meshlets",
            Self::Wireframe => "Wireframe",
        }
    }

    pub(crate) fn shader_id(self) -> u32 {
        match self {
            Self::Studio => 0,
            Self::Overhang => 1,
            Self::Elevation => 2,
            Self::Meshlets => 3,
            Self::Wireframe => 4,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ToolpathColor {
    Feature,
    Height,
    Speed,
}

impl ToolpathColor {
    pub(crate) fn next(self) -> Self {
        match self {
            Self::Feature => Self::Height,
            Self::Height => Self::Speed,
            Self::Speed => Self::Feature,
        }
    }

    pub(crate) fn label(self) -> &'static str {
        match self {
            Self::Feature => "Feature",
            Self::Height => "Height",
            Self::Speed => "Speed",
        }
    }

    pub(crate) fn shader_id(self) -> u32 {
        match self {
            Self::Feature => 0,
            Self::Height => 1,
            Self::Speed => 2,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct OrbitCamera {
    pub(crate) yaw: f32,
    pub(crate) pitch: f32,
    pub(crate) target: GVec3,
    pub(crate) distance: f32,
    pub(crate) goal_yaw: f32,
    pub(crate) goal_pitch: f32,
    pub(crate) goal_target: GVec3,
    pub(crate) goal_distance: f32,
}

impl OrbitCamera {
    pub(crate) fn frame_bounds(bounds: Bounds, preset: ViewPreset) -> Self {
        let (yaw, pitch) = preset.angles();
        let c = bounds.center();
        let target = GVec3::new(c.x, c.y, c.z);
        let radius = bounds.radius().max(12.0);
        let fov = 38.0_f32.to_radians();
        let distance = (radius / (fov * 0.5).sin()) * 1.18;
        Self {
            yaw,
            pitch,
            target,
            distance: distance.max(18.0),
            goal_yaw: yaw,
            goal_pitch: pitch,
            goal_target: target,
            goal_distance: distance.max(18.0),
        }
    }

    pub(crate) fn set_preset(&mut self, preset: ViewPreset) {
        let (yaw, pitch) = preset.angles();
        let delta = (yaw - self.yaw + PI).rem_euclid(2.0 * PI) - PI;
        self.goal_yaw = self.yaw + delta;
        self.goal_pitch = pitch;
    }

    pub(crate) fn orbit_immediate(&mut self, dyaw: f32, dpitch: f32) {
        self.yaw += dyaw;
        self.pitch = (self.pitch + dpitch).clamp(-FRAC_PI_2 + 0.002, FRAC_PI_2 - 0.002);
        self.goal_yaw = self.yaw;
        self.goal_pitch = self.pitch;
    }

    pub(crate) fn pan_immediate(&mut self, dx_pixels: f32, dy_pixels: f32, viewport_h: f32) {
        let (_, right, up) = self.basis();
        let world_per_px =
            (2.0 * self.distance * (19.0_f32.to_radians()).tan()) / viewport_h.max(1.0);
        let shift = right * (-dx_pixels * world_per_px) + up * (dy_pixels * world_per_px);
        self.target += shift;
        self.goal_target = self.target;
    }

    pub(crate) fn zoom_immediate(&mut self, factor: f32) {
        self.distance = (self.distance * factor).clamp(3.0, 5000.0);
        self.goal_distance = self.distance;
    }

    pub(crate) fn step(&mut self, dt: f32) -> bool {
        let alpha = 1.0 - (-dt * 14.0).exp();
        let mut moving = false;
        if (self.goal_yaw - self.yaw).abs() > 1e-4 {
            self.yaw += (self.goal_yaw - self.yaw) * alpha;
            moving = true;
        } else {
            self.yaw = self.goal_yaw;
        }
        if (self.goal_pitch - self.pitch).abs() > 1e-4 {
            self.pitch += (self.goal_pitch - self.pitch) * alpha;
            moving = true;
        } else {
            self.pitch = self.goal_pitch;
        }
        if (self.goal_target - self.target).length_squared() > 1e-4 {
            self.target = self.target.lerp(self.goal_target, alpha);
            moving = true;
        } else {
            self.target = self.goal_target;
        }
        if (self.goal_distance - self.distance).abs() > 1e-2 {
            self.distance += (self.goal_distance - self.distance) * alpha;
            moving = true;
        } else {
            self.distance = self.goal_distance;
        }
        moving
    }

    pub(crate) fn basis(&self) -> (GVec3, GVec3, GVec3) {
        let cp = self.pitch.cos();
        let sp = self.pitch.sin();
        let cy = self.yaw.cos();
        let sy = self.yaw.sin();
        let eye_dir = GVec3::new(cp * sy, -cp * cy, sp);
        let forward = -eye_dir;
        let right = GVec3::new(cy, sy, 0.0);
        let up = right.cross(forward);
        (eye_dir, right, up)
    }

    pub(crate) fn eye(&self) -> GVec3 {
        let (eye_dir, _, _) = self.basis();
        self.target + eye_dir * self.distance
    }

    pub(crate) fn view_proj(&self, aspect: f32) -> Mat4 {
        let (eye_dir, _, up) = self.basis();
        let eye = self.target + eye_dir * self.distance;
        let view = Mat4::look_at_rh(eye, self.target, up);
        let near = (self.distance * 0.003).clamp(0.05, 20.0);
        let far = (self.distance * 25.0).max(2500.0);
        let mut proj = Mat4::perspective_rh(38.0_f32.to_radians(), aspect.max(0.01), near, far);
        proj.y_axis.y *= -1.0;
        proj * view
    }

    pub(crate) fn gizmo_view_proj(&self) -> Mat4 {
        let (eye_dir, _, up) = self.basis();
        let view = Mat4::look_at_rh(eye_dir * 3.2, GVec3::ZERO, up);
        let mut proj = Mat4::perspective_rh(36.0_f32.to_radians(), 1.0, 0.1, 20.0);
        proj.y_axis.y *= -1.0;
        proj * view
    }
}

/// Extracts normalized Gribb-Hartmann frustum planes for Vulkan `[0, 1]` clip depth.
pub(crate) fn extract_frustum_planes(vp: Mat4) -> [[f32; 4]; 6] {
    let r0 = vp.row(0);
    let r1 = vp.row(1);
    let r2 = vp.row(2);
    let r3 = vp.row(3);
    let raw = [
        r3 + r0, // Left:   x + w >= 0
        r3 - r0, // Right:  w - x >= 0
        r3 + r1, // Bottom: y + w >= 0
        r3 - r1, // Top:    w - y >= 0
        r2,      // Near:   z >= 0 (Vulkan [0, 1] depth)
        r3 - r2, // Far:    w - z >= 0
    ];
    raw.map(|p: Vec4| {
        let n = GVec3::new(p.x, p.y, p.z).length().max(1e-6);
        [p.x / n, p.y / n, p.z / n, p.w / n]
    })
}

#[cfg(test)]
mod tests {
    use geom::Vec3;

    use super::*;

    #[test]
    fn orbit_camera_basis_and_frustum_planes_are_valid() {
        let bounds = Bounds {
            min: Vec3::new(100.0, 100.0, 0.0),
            max: Vec3::new(156.0, 156.0, 50.0),
        };
        let center = GVec3::new(128.0, 128.0, 25.0);
        for preset in [
            ViewPreset::Iso,
            ViewPreset::Top,
            ViewPreset::Front,
            ViewPreset::Right,
        ] {
            let cam = OrbitCamera::frame_bounds(bounds, preset);
            let (eye_dir, right, up) = cam.basis();
            assert!((eye_dir.length() - 1.0).abs() < 1e-4);
            assert!((right.length() - 1.0).abs() < 1e-4);
            assert!((up.length() - 1.0).abs() < 1e-4);
            let vp = cam.view_proj(16.0 / 9.0);
            let planes = extract_frustum_planes(vp);
            for pl in planes {
                let d = pl[0] * center.x + pl[1] * center.y + pl[2] * center.z + pl[3];
                assert!(d > 0.0, "model center must lie inside all 6 frustum planes");
            }
        }
    }
}

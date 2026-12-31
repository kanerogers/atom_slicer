pub mod camera;
pub mod gpu;
pub mod headless;
pub mod scene;
pub mod viewer;

use std::path::Path;

use anyhow::{Result, anyhow, bail};
use format::{ThreeMfContent, Toolpath, inspect_3mf, load_stl};
use geom::{Mesh, MeshFormat, Vec3};

pub use camera::ViewPreset;
pub use headless::{
    PlateThumbnails, render_offscreen_png, render_offscreen_rgba, render_plate_thumbnails,
};
pub use viewer::run_window;

pub enum PreviewContent {
    Mesh(Box<Mesh>),
    Toolpath(Box<Toolpath>),
}

pub struct PreviewFile {
    pub name: String,
    pub content: PreviewContent,
}

impl PreviewFile {
    pub fn load(path: &Path) -> Result<Self> {
        let name = path
            .file_name()
            .unwrap_or(path.as_os_str())
            .to_string_lossy()
            .into_owned();
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .map(|e| e.to_ascii_lowercase());

        let content = match ext.as_deref() {
            Some("stl") => PreviewContent::Mesh(Box::new(load_stl(path)?)),
            Some("gcode" | "gco" | "g") => {
                PreviewContent::Toolpath(Box::new(Toolpath::load_gcode(path)?))
            }
            Some("3mf") => match inspect_3mf(path)? {
                ThreeMfContent::Toolpath(tp) => PreviewContent::Toolpath(tp),
                ThreeMfContent::Scene(scene) => {
                    let mesh = merge_3mf_scene(&scene)?;
                    PreviewContent::Mesh(Box::new(mesh))
                }
            },
            Some(other) => bail!(
                "unsupported file type `.{other}` for preview (supported: .stl, .gcode, .3mf)"
            ),
            None => bail!("missing file extension (supported: .stl, .gcode, .3mf)"),
        };

        Ok(Self { name, content })
    }
}

fn merge_3mf_scene(scene: &format::Loaded3mf) -> Result<Mesh> {
    if scene.objects.len() == 1 {
        return Ok(scene.objects[0].mesh.clone());
    }
    let total_tris: usize = scene.objects.iter().map(|o| o.mesh.faces.len()).sum();
    let mut tris: Vec<[Vec3; 3]> = Vec::with_capacity(total_tris);
    for obj in &scene.objects {
        for &[a, b, c] in &obj.mesh.faces {
            tris.push([
                obj.mesh.vertices[a as usize],
                obj.mesh.vertices[b as usize],
                obj.mesh.vertices[c as usize],
            ]);
        }
    }
    let label = format!("{} objects", scene.objects.len());
    Mesh::from_triangles(&tris, MeshFormat::ThreeMf, Some(label), scene.file_bytes)
        .map_err(|e| anyhow!("combine 3MF scene: {e}"))
}

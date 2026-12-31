use std::collections::HashMap;
use std::fs::File;
use std::io::{Cursor, Read, Write};
use std::path::Path;

use anyhow::{Context, Result, anyhow, bail, ensure};
use geom::{Bounds, Mat4, Mesh, MeshFormat, Vec3};
use serde_json::{Value, json};
use zip::write::SimpleFileOptions;
use zip::{CompressionMethod, ZipArchive, ZipWriter};

use crate::gcode::Toolpath;
use crate::png::{encode_rgba_png, resize_rgba_box};
use crate::project::{PLATE, TEMPLATE};

/// Single mesh object extracted from an unsliced 3MF scene.
#[derive(Clone, Debug)]
pub struct Loaded3mfObject {
    pub id: String,
    pub name: String,
    pub mesh: Mesh,
    pub elephant_foot_override: Option<f32>,
}

/// Complete scene parsed from an unsliced 3MF package.
#[derive(Clone, Debug)]
pub struct Loaded3mf {
    pub objects: Vec<Loaded3mfObject>,
    pub project_settings: Option<Value>,
    pub file_bytes: u64,
}

/// Whether a `.3mf` file holds sliced toolpaths, unsliced meshes, or both.
pub enum ThreeMfContent {
    Toolpath(Box<Toolpath>),
    Scene(Loaded3mf),
}

/// Inspect a `.3mf`: if it contains sliced G-code (`Metadata/plate_*.gcode`), return `Toolpath`,
/// otherwise load its 3D mesh objects (`Scene`).
pub fn inspect_3mf(path: &Path) -> Result<ThreeMfContent> {
    if let Ok(tp) = Toolpath::load_3mf(path) {
        return Ok(ThreeMfContent::Toolpath(Box::new(tp)));
    }
    Ok(ThreeMfContent::Scene(load_3mf_scene(path)?))
}

/// Load all 3D mesh objects and optional Bambu `Metadata/project_settings.config` from a `.3mf`.
pub fn load_3mf_scene(path: &Path) -> Result<Loaded3mf> {
    let file = File::open(path).with_context(|| format!("open {}", path.display()))?;
    let file_bytes = file.metadata()?.len();
    let mut archive =
        ZipArchive::new(file).with_context(|| format!("open 3MF archive {}", path.display()))?;

    let project_settings = read_zip_string(&mut archive, "Metadata/project_settings.config")
        .ok()
        .and_then(|s| serde_json::from_str::<Value>(&s).ok());

    let model_meta = read_zip_string(&mut archive, "Metadata/model_settings.config")
        .ok()
        .map(|xml| parse_model_settings(&xml))
        .unwrap_or_default();

    let main_xml = read_zip_string(&mut archive, "3D/3dmodel.model")
        .or_else(|_| find_first_model_xml(&mut archive))
        .with_context(|| format!("3MF {} missing 3D/3dmodel.model", path.display()))?;

    let mut parsed_files: HashMap<String, ParsedModelFile> = HashMap::new();
    let root_model = parse_3dmodel_xml(&main_xml)?;
    let unit_scale = unit_to_mm(&root_model.unit);

    // Load any external component model files referenced via `p:path`
    let mut external_paths = Vec::new();
    for obj in root_model.objects.values() {
        for comp in &obj.components {
            if let Some(p) = &comp.path {
                let norm = p.trim_start_matches('/').to_owned();
                if !external_paths.contains(&norm) {
                    external_paths.push(norm);
                }
            }
        }
    }
    for ep in external_paths {
        if let Ok(xml) = read_zip_string(&mut archive, &ep)
            && let Ok(parsed) = parse_3dmodel_xml(&xml)
        {
            parsed_files.insert(ep, parsed);
        }
    }

    let mut objects = Vec::new();
    let build_items = if root_model.build_items.is_empty() {
        // Fallback: instantiate all mesh objects directly if `<build>` is empty
        root_model
            .objects
            .keys()
            .map(|id| BuildItem {
                object_id: id.clone(),
                transform: Mat4::IDENTITY,
            })
            .collect()
    } else {
        root_model.build_items.clone()
    };

    for (idx, item) in build_items.iter().enumerate() {
        let mut tris = Vec::new();
        collect_object_triangles(
            &root_model,
            &parsed_files,
            &item.object_id,
            Mat4::scale(unit_scale, unit_scale, unit_scale).concat(item.transform),
            &mut tris,
            0,
        );
        if tris.is_empty() {
            continue;
        }
        let meta = model_meta.get(&item.object_id);
        let obj_name = meta
            .and_then(|m| m.name.clone())
            .or_else(|| {
                root_model
                    .objects
                    .get(&item.object_id)
                    .and_then(|o| o.name.clone())
            })
            .unwrap_or_else(|| format!("object_{}", idx + 1));
        let mesh = Mesh::from_triangles(
            &tris,
            MeshFormat::ThreeMf,
            Some(obj_name.clone()),
            file_bytes,
        )
        .map_err(|e| anyhow!("3MF object `{obj_name}`: {e}"))?;
        objects.push(Loaded3mfObject {
            id: item.object_id.clone(),
            name: obj_name,
            mesh,
            elephant_foot_override: meta.and_then(|m| m.elephant_foot),
        });
    }

    ensure!(
        !objects.is_empty(),
        "3MF {} contains no 3D mesh geometry",
        path.display()
    );

    Ok(Loaded3mf {
        objects,
        project_settings,
        file_bytes,
    })
}

fn read_zip_string(archive: &mut ZipArchive<File>, name: &str) -> Result<String> {
    let mut entry = archive.by_name(name)?;
    let mut s = String::with_capacity(entry.size().min(16 * 1024 * 1024) as usize);
    entry.read_to_string(&mut s)?;
    Ok(s)
}

fn find_first_model_xml(archive: &mut ZipArchive<File>) -> Result<String> {
    let mut found = None;
    for i in 0..archive.len() {
        if let Ok(f) = archive.by_index(i)
            && f.name().to_ascii_lowercase().ends_with(".model")
        {
            found = Some(f.name().to_owned());
            break;
        }
    }
    let name = found.context("no .model entry in 3MF archive")?;
    read_zip_string(archive, &name)
}

#[derive(Default)]
struct ObjectMeta {
    name: Option<String>,
    elephant_foot: Option<f32>,
}

fn parse_model_settings(xml: &str) -> HashMap<String, ObjectMeta> {
    let mut map: HashMap<String, ObjectMeta> = HashMap::new();
    let mut cur_obj: Option<String> = None;
    for tag in iter_xml_tags(xml) {
        if tag.is_close {
            if tag.name == "object" {
                cur_obj = None;
            }
            continue;
        }
        if tag.name == "object" {
            cur_obj = tag.attr("id").map(str::to_owned);
        } else if tag.name == "metadata"
            && let Some(ref oid) = cur_obj
        {
            let key = tag.attr("key").unwrap_or("");
            let val = tag.attr("value").unwrap_or("");
            let entry = map.entry(oid.clone()).or_default();
            if key == "name" && entry.name.is_none() && !val.is_empty() {
                entry.name = Some(val.to_owned());
            } else if key == "elefant_foot_compensation"
                && let Ok(v) = val.parse::<f32>()
            {
                entry.elephant_foot = Some(v);
            }
        }
    }
    map
}

#[derive(Clone)]
struct ComponentRef {
    object_id: String,
    path: Option<String>,
    transform: Mat4,
}

#[derive(Default)]
struct ModelObject {
    name: Option<String>,
    vertices: Vec<Vec3>,
    triangles: Vec<[u32; 3]>,
    components: Vec<ComponentRef>,
}

#[derive(Clone)]
struct BuildItem {
    object_id: String,
    transform: Mat4,
}

struct ParsedModelFile {
    unit: String,
    objects: HashMap<String, ModelObject>,
    build_items: Vec<BuildItem>,
}

fn parse_3dmodel_xml(xml: &str) -> Result<ParsedModelFile> {
    let mut unit = "millimeter".to_owned();
    let mut objects: HashMap<String, ModelObject> = HashMap::new();
    let mut build_items = Vec::new();
    let mut cur_id: Option<String> = None;

    for tag in iter_xml_tags(xml) {
        if tag.is_close {
            if tag.name == "object" {
                cur_id = None;
            }
            continue;
        }
        match tag.name {
            "model" => {
                if let Some(u) = tag.attr("unit") {
                    unit = u.to_owned();
                }
            }
            "object" => {
                if let Some(id) = tag.attr("id") {
                    let obj = ModelObject {
                        name: tag.attr("name").map(str::to_owned),
                        ..Default::default()
                    };
                    objects.insert(id.to_owned(), obj);
                    cur_id = Some(id.to_owned());
                }
            }
            "vertex" => {
                if let Some(ref oid) = cur_id
                    && let (Some(xs), Some(ys), Some(zs)) =
                        (tag.attr("x"), tag.attr("y"), tag.attr("z"))
                    && let (Ok(x), Ok(y), Ok(z)) =
                        (xs.parse::<f32>(), ys.parse::<f32>(), zs.parse::<f32>())
                    && let Some(obj) = objects.get_mut(oid)
                {
                    obj.vertices.push(Vec3::new(x, y, z));
                }
            }
            "triangle" => {
                if let Some(ref oid) = cur_id
                    && let (Some(s1), Some(s2), Some(s3)) =
                        (tag.attr("v1"), tag.attr("v2"), tag.attr("v3"))
                    && let (Ok(v1), Ok(v2), Ok(v3)) =
                        (s1.parse::<u32>(), s2.parse::<u32>(), s3.parse::<u32>())
                    && let Some(obj) = objects.get_mut(oid)
                {
                    obj.triangles.push([v1, v2, v3]);
                }
            }
            "component" => {
                if let Some(ref oid) = cur_id
                    && let Some(target_id) = tag.attr("objectid")
                    && let Some(obj) = objects.get_mut(oid)
                {
                    let transform = tag
                        .attr("transform")
                        .and_then(parse_3mf_transform)
                        .unwrap_or(Mat4::IDENTITY);
                    let path = tag
                        .attr("p:path")
                        .or_else(|| tag.attr("path"))
                        .map(str::to_owned);
                    obj.components.push(ComponentRef {
                        object_id: target_id.to_owned(),
                        path,
                        transform,
                    });
                }
            }
            "item" => {
                if let Some(oid) = tag.attr("objectid") {
                    let transform = tag
                        .attr("transform")
                        .and_then(parse_3mf_transform)
                        .unwrap_or(Mat4::IDENTITY);
                    build_items.push(BuildItem {
                        object_id: oid.to_owned(),
                        transform,
                    });
                }
            }
            _ => (),
        }
    }

    Ok(ParsedModelFile {
        unit,
        objects,
        build_items,
    })
}

fn collect_object_triangles(
    file: &ParsedModelFile,
    external: &HashMap<String, ParsedModelFile>,
    object_id: &str,
    transform: Mat4,
    out: &mut Vec<[Vec3; 3]>,
    depth: u8,
) {
    if depth > 16 {
        return;
    }
    let Some(obj) = file.objects.get(object_id) else {
        return;
    };
    let flip = transform.det3() < 0.0;
    for &[i0, i1, i2] in &obj.triangles {
        let (Some(&a), Some(&b), Some(&c)) = (
            obj.vertices.get(i0 as usize),
            obj.vertices.get(i1 as usize),
            obj.vertices.get(i2 as usize),
        ) else {
            continue;
        };
        let ta = transform.transform_point(a);
        let tb = transform.transform_point(b);
        let tc = transform.transform_point(c);
        if flip {
            out.push([ta, tc, tb]);
        } else {
            out.push([ta, tb, tc]);
        }
    }
    for comp in &obj.components {
        let next_tf = transform.concat(comp.transform);
        if let Some(ref ext_path) = comp.path {
            let norm = ext_path.trim_start_matches('/');
            if let Some(ext_file) = external.get(norm) {
                collect_object_triangles(
                    ext_file,
                    external,
                    &comp.object_id,
                    next_tf,
                    out,
                    depth + 1,
                );
            }
        } else {
            collect_object_triangles(file, external, &comp.object_id, next_tf, out, depth + 1);
        }
    }
}

fn parse_3mf_transform(s: &str) -> Option<Mat4> {
    let nums: Vec<f64> = s
        .split_whitespace()
        .filter_map(|t| t.parse::<f64>().ok())
        .collect();
    if nums.len() != 12 {
        return None;
    }
    let mut arr = [0.0f64; 12];
    arr.copy_from_slice(&nums);
    Some(Mat4::from_3mf_12(arr))
}

fn unit_to_mm(unit: &str) -> f64 {
    match unit.trim().to_ascii_lowercase().as_str() {
        "micron" => 0.001,
        "millimeter" => 1.0,
        "centimeter" => 10.0,
        "inch" => 25.4,
        "foot" => 304.8,
        "meter" => 1000.0,
        _ => 1.0,
    }
}

/// Zero-dependency streaming XML tag scanner sufficient for 3MF `.model` and `.config` files.
struct XmlTag<'a> {
    name: &'a str,
    attrs_raw: &'a str,
    is_close: bool,
}

impl<'a> XmlTag<'a> {
    fn attr(&self, target: &str) -> Option<&'a str> {
        let bytes = self.attrs_raw.as_bytes();
        let mut i = 0;
        while i < bytes.len() {
            while i < bytes.len() && bytes[i].is_ascii_whitespace() {
                i += 1;
            }
            if i >= bytes.len() || bytes[i] == b'/' {
                break;
            }
            let k_start = i;
            while i < bytes.len() && !bytes[i].is_ascii_whitespace() && bytes[i] != b'=' {
                i += 1;
            }
            let key = &self.attrs_raw[k_start..i];
            while i < bytes.len() && bytes[i].is_ascii_whitespace() {
                i += 1;
            }
            if i >= bytes.len() || bytes[i] != b'=' {
                break;
            }
            i += 1;
            while i < bytes.len() && bytes[i].is_ascii_whitespace() {
                i += 1;
            }
            if i >= bytes.len() {
                break;
            }
            let quote = bytes[i];
            if quote != b'"' && quote != b'\'' {
                break;
            }
            i += 1;
            let v_start = i;
            while i < bytes.len() && bytes[i] != quote {
                i += 1;
            }
            let val = &self.attrs_raw[v_start..i];
            if i < bytes.len() {
                i += 1;
            }
            if key == target || key.ends_with(&format!(":{target}")) {
                return Some(val);
            }
        }
        None
    }
}

fn iter_xml_tags(xml: &str) -> Vec<XmlTag<'_>> {
    let bytes = xml.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    while i < bytes.len() {
        let Some(rel_lt) = xml[i..].find('<') else {
            break;
        };
        let start = i + rel_lt + 1;
        if start >= bytes.len() {
            break;
        }
        if bytes[start] == b'?' || bytes[start] == b'!' {
            if xml[start..].starts_with("!--") {
                if let Some(end) = xml[start..].find("-->") {
                    i = start + end + 3;
                    continue;
                }
            } else if let Some(end) = xml[start..].find('>') {
                i = start + end + 1;
                continue;
            }
            break;
        }
        let Some(rel_gt) = xml[start..].find('>') else {
            break;
        };
        let end = start + rel_gt;
        let inner = xml[start..end].trim();
        let is_close = inner.starts_with('/');
        let body = inner.trim_start_matches('/').trim_end_matches('/').trim();
        let name_end = body
            .find(|c: char| c.is_ascii_whitespace())
            .unwrap_or(body.len());
        let raw_name = &body[..name_end];
        let local_name = raw_name.rsplit(':').next().unwrap_or(raw_name);
        let attrs_raw = &body[name_end..];
        out.push(XmlTag {
            name: local_name,
            attrs_raw,
            is_close,
        });
        i = end + 1;
    }
    out
}

/// Inputs required to emit a complete Bambu Lab P1S sliced `.gcode.3mf` package.
pub struct Sliced3mfInput<'a> {
    pub gcode: &'a str,
    pub object_names: &'a [String],
    pub bounds: Bounds,
    pub prediction_secs: u64,
    pub filament_m: f64,
    pub filament_g: f64,
    pub filament_type: &'a str,
    pub filament_color_hex: &'a str,
    pub tray_info_idx: &'a str,
    pub nozzle_diameter_mm: f32,
    pub layer_height_mm: f32,
    pub layer_count: usize,
    pub bed_plate_key: &'a str,
    pub support_used: bool,
    pub is_seq_print: bool,
    /// Optional 512x512 RGBA iso thumbnail rendered by Vulkan headless pass.
    pub thumbnail_iso_rgba: Option<(u32, u32, Vec<u8>)>,
    /// Optional 512x512 RGBA top-down thumbnail rendered by Vulkan headless pass.
    pub thumbnail_top_rgba: Option<(u32, u32, Vec<u8>)>,
}

/// Write a complete Bambu Lab P1S `.gcode.3mf` archive to `writer`.
pub fn write_sliced_3mf<W: Write + std::io::Seek>(
    writer: W,
    input: &Sliced3mfInput<'_>,
) -> Result<()> {
    let mut template =
        ZipArchive::new(Cursor::new(TEMPLATE)).context("open embedded p1s-plate.zip template")?;
    let mut out = ZipWriter::new(writer);
    let opts = SimpleFileOptions::default().compression_method(CompressionMethod::Deflated);

    let custom_entries: [&str; 9] = [
        PLATE,
        "Metadata/plate_1.gcode.md5",
        "Metadata/slice_info.config",
        "Metadata/plate_1.json",
        "Metadata/plate_1.png",
        "Metadata/plate_1_small.png",
        "Metadata/plate_no_light_1.png",
        "Metadata/top_1.png",
        "Metadata/pick_1.png",
    ];

    let has_iso = input.thumbnail_iso_rgba.is_some();
    let has_top = input.thumbnail_top_rgba.is_some();

    for i in 0..template.len() {
        let entry = template.by_index(i)?;
        let name = entry.name().to_owned();
        let skip = name == PLATE
            || name == "Metadata/plate_1.gcode.md5"
            || name == "Metadata/slice_info.config"
            || name == "Metadata/plate_1.json"
            || (has_iso
                && matches!(
                    name.as_str(),
                    "Metadata/plate_1.png"
                        | "Metadata/plate_1_small.png"
                        | "Metadata/plate_no_light_1.png"
                ))
            || (has_top && name == "Metadata/top_1.png");
        let _ = custom_entries;
        if !skip {
            out.raw_copy_file(entry)?;
        }
    }

    // G-code + MD5
    let gcode_bytes = input.gcode.as_bytes();
    out.start_file(
        PLATE,
        opts.large_file(gcode_bytes.len() >= u32::MAX as usize),
    )?;
    out.write_all(gcode_bytes)?;
    let digest = md5::compute(gcode_bytes);
    out.start_file(format!("{PLATE}.md5"), opts)?;
    write!(out, "{digest:X}")?;

    // Metadata/slice_info.config
    let mut objects_xml = String::new();
    for (idx, name) in input.object_names.iter().enumerate() {
        let escaped = xml_escape(name);
        objects_xml.push_str(&format!(
            "    <object identify_id=\"{}\" name=\"{escaped}\" skipped=\"false\" />\n",
            15 + idx
        ));
    }
    if objects_xml.is_empty() {
        objects_xml
            .push_str("    <object identify_id=\"15\" name=\"model.stl\" skipped=\"false\" />\n");
    }
    let last_layer = input.layer_count.saturating_sub(1);
    let slice_info = format!(
        r#"<?xml version="1.0" encoding="UTF-8"?>
<config>
  <header>
    <header_item key="X-BBL-Client-Type" value="slicer"/>
    <header_item key="X-BBL-Client-Version" value="02.09.02.62"/>
  </header>
  <plate>
    <metadata key="index" value="1"/>
    <metadata key="extruder_type" value="0"/>
    <metadata key="nozzle_volume_type" value="0"/>
    <metadata key="printer_model_id" value="C12"/>
    <metadata key="nozzle_diameters" value="{nozzle:.1}"/>
    <metadata key="timelapse_type" value="0"/>
    <metadata key="prediction" value="{pred}"/>
    <metadata key="weight" value="{weight:.2}"/>
    <metadata key="pause_count" value="0"/>
    <metadata key="first_layer_time" value="0.000000"/>
    <metadata key="outside" value="false"/>
    <metadata key="support_used" value="{support}"/>
    <metadata key="label_object_enabled" value="false"/>
    <metadata key="support_material_on_wipe_tower" value="false"/>
    <metadata key="enable_filament_dynamic_map" value="false"/>
    <metadata key="has_filament_switcher" value="false"/>
    <metadata key="multi_nozzle_diameter_mode" value="0"/>
    <metadata key="filament_maps" value="1"/>
    <metadata key="limit_filament_maps" value="0"/>
{objects_xml}    <filament id="1" tray_info_idx="{tray}" type="{mat}" color="{color}" used_m="{used_m:.2}" used_g="{weight:.2}" group_id="0" nozzle_diameter="{nozzle:.2}" volume_type="Standard" used_for_object="true" used_for_support="{support}" directly_used="true" total_load_time="29.00" total_unload_time="0.00"/>
    <nozzle id="0" extruder_id="1" nozzle_diameter="{nozzle:.1}" volume_type="Standard"/>
    <layer_filament_lists>
      <layer_filament_list filament_list="0" layer_ranges="0 {last_layer}" />
    </layer_filament_lists>
  </plate>
</config>
"#,
        nozzle = input.nozzle_diameter_mm,
        pred = input.prediction_secs,
        weight = input.filament_g,
        support = input.support_used,
        tray = xml_escape(input.tray_info_idx),
        mat = xml_escape(input.filament_type),
        color = xml_escape(input.filament_color_hex),
        used_m = input.filament_m,
    );
    out.start_file("Metadata/slice_info.config", opts)?;
    out.write_all(slice_info.as_bytes())?;

    // Metadata/plate_1.json
    let b = input.bounds;
    let bbox_all = [b.min.x, b.min.y, b.max.x, b.max.y];
    let area = (b.size().x * b.size().y).max(1.0);
    let primary_name = input
        .object_names
        .first()
        .map(String::as_str)
        .unwrap_or("model.stl");
    let plate_json = json!({
        "bbox_all": bbox_all,
        "bbox_objects": [{
            "area": area,
            "bbox": bbox_all,
            "id": 30,
            "layer_height": input.layer_height_mm,
            "name": primary_name
        }],
        "bed_type": input.bed_plate_key,
        "filament_colors": [input.filament_color_hex],
        "filament_ids": [0],
        "first_extruder": 0,
        "first_layer_time": 0.0,
        "is_seq_print": input.is_seq_print,
        "nozzle_diameter": input.nozzle_diameter_mm,
        "version": 2
    });
    out.start_file("Metadata/plate_1.json", opts)?;
    out.write_all(plate_json.to_string().as_bytes())?;

    // Optional Vulkan-rendered thumbnails
    if let Some((w, h, ref rgba)) = input.thumbnail_iso_rgba {
        let png = encode_rgba_png(w, h, rgba)?;
        out.start_file("Metadata/plate_1.png", opts)?;
        out.write_all(&png)?;
        out.start_file("Metadata/plate_no_light_1.png", opts)?;
        out.write_all(&png)?;

        let small = resize_rgba_box(rgba, w, h, 128, 128);
        let small_png = encode_rgba_png(128, 128, &small)?;
        out.start_file("Metadata/plate_1_small.png", opts)?;
        out.write_all(&small_png)?;
    }
    if let Some((w, h, ref rgba)) = input.thumbnail_top_rgba {
        let png = encode_rgba_png(w, h, rgba)?;
        out.start_file("Metadata/top_1.png", opts)?;
        out.write_all(&png)?;
    }

    out.finish()?;
    Ok(())
}

fn xml_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            _ => out.push(c),
        }
    }
    out
}

/// Write a minimal unsliced 3MF file containing one or more meshes (for tests & export).
pub fn write_mesh_3mf<W: Write + std::io::Seek>(
    writer: W,
    objects: &[(&str, &Mesh)],
) -> Result<()> {
    if objects.is_empty() {
        bail!("cannot write empty 3MF");
    }
    let mut out = ZipWriter::new(writer);
    let opts = SimpleFileOptions::default().compression_method(CompressionMethod::Deflated);

    out.start_file("[Content_Types].xml", opts)?;
    out.write_all(
        br#"<?xml version="1.0" encoding="UTF-8"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
 <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
 <Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>
</Types>"#,
    )?;

    out.start_file("_rels/.rels", opts)?;
    out.write_all(
        br#"<?xml version="1.0" encoding="UTF-8"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
 <Relationship Target="/3D/3dmodel.model" Id="rel-1" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/>
</Relationships>"#,
    )?;

    let mut xml = String::from(
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<model xmlns=\"http://schemas.microsoft.com/3dmanufacturing/core/2015/02\" unit=\"millimeter\">\n<resources>\n",
    );
    let mut build = String::from("<build>\n");
    for (idx, (name, mesh)) in objects.iter().enumerate() {
        let oid = idx + 1;
        xml.push_str(&format!(
            "<object id=\"{oid}\" type=\"model\" name=\"{}\"><mesh><vertices>\n",
            xml_escape(name)
        ));
        for v in &mesh.vertices {
            xml.push_str(&format!(
                "<vertex x=\"{:.5}\" y=\"{:.5}\" z=\"{:.5}\" />\n",
                v.x, v.y, v.z
            ));
        }
        xml.push_str("</vertices><triangles>\n");
        for &[a, b, c] in &mesh.faces {
            xml.push_str(&format!("<triangle v1=\"{a}\" v2=\"{b}\" v3=\"{c}\" />\n"));
        }
        xml.push_str("</triangles></mesh></object>\n");
        build.push_str(&format!("<item objectid=\"{oid}\" />\n"));
    }
    xml.push_str("</resources>\n");
    xml.push_str(&build);
    xml.push_str("</build>\n</model>\n");

    out.start_file("3D/3dmodel.model", opts)?;
    out.write_all(xml.as_bytes())?;
    out.finish()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Seek;

    fn sample_cube() -> Mesh {
        let p = |x: f32, y: f32, z: f32| Vec3::new(x * 10.0, y * 10.0, z * 10.0);
        let v = [
            p(0.0, 0.0, 0.0),
            p(1.0, 0.0, 0.0),
            p(1.0, 1.0, 0.0),
            p(0.0, 1.0, 0.0),
            p(0.0, 0.0, 1.0),
            p(1.0, 0.0, 1.0),
            p(1.0, 1.0, 1.0),
            p(0.0, 1.0, 1.0),
        ];
        let tris = vec![
            [v[0], v[2], v[1]],
            [v[0], v[3], v[2]],
            [v[4], v[5], v[6]],
            [v[4], v[6], v[7]],
            [v[0], v[1], v[5]],
            [v[0], v[5], v[4]],
            [v[2], v[3], v[7]],
            [v[2], v[7], v[6]],
            [v[0], v[4], v[7]],
            [v[0], v[7], v[3]],
            [v[1], v[2], v[6]],
            [v[1], v[6], v[5]],
        ];
        Mesh::from_triangles(&tris, MeshFormat::ThreeMf, None, 0).unwrap()
    }

    #[test]
    fn roundtrips_mesh_3mf_and_writes_sliced_3mf() {
        let cube = sample_cube();
        let mut tmp = tempfile::NamedTempFile::new().unwrap();
        write_mesh_3mf(&mut tmp, &[("cube_part", &cube)]).unwrap();
        tmp.flush().unwrap();

        let scene = load_3mf_scene(tmp.path()).unwrap();
        assert_eq!(scene.objects.len(), 1);
        assert_eq!(scene.objects[0].name, "cube_part");
        assert_eq!(scene.objects[0].mesh.stats.triangle_count, 12);
        assert!((scene.objects[0].mesh.stats.volume_mm3 - 1000.0).abs() < 0.1);

        let mut sliced_tmp = tempfile::NamedTempFile::new().unwrap();
        let gcode = "; printer_model = Bambu Lab P1S\nG90\nM83\nG1 X10 Y10 Z0.2 E1.0 F1800\nG1 X20 Y10 E2.0\n";
        let names = vec!["cube_part".to_owned()];
        write_sliced_3mf(
            &mut sliced_tmp,
            &Sliced3mfInput {
                gcode,
                object_names: &names,
                bounds: cube.stats.bounds,
                prediction_secs: 120,
                filament_m: 1.5,
                filament_g: 4.5,
                filament_type: "PLA",
                filament_color_hex: "#00AE42",
                tray_info_idx: "GFA00",
                nozzle_diameter_mm: 0.4,
                layer_height_mm: 0.2,
                layer_count: 50,
                bed_plate_key: "textured_plate",
                support_used: false,
                is_seq_print: false,
                thumbnail_iso_rgba: Some((4, 4, vec![200u8; 4 * 4 * 4])),
                thumbnail_top_rgba: None,
            },
        )
        .unwrap();
        sliced_tmp.rewind().unwrap();
        let tp = Toolpath::load_3mf(sliced_tmp.path()).unwrap();
        assert_eq!(tp.stats.extrusion_segments, 2);
    }
}

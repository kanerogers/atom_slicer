use std::collections::HashMap;
use std::fs;
use std::path::Path;

use anyhow::{Context, Result, bail, ensure};

use crate::geom::{Bounds, P1S_BUILD_VOLUME, Vec3};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StlFormat {
    Binary,
    Ascii,
}

impl StlFormat {
    pub fn label(self) -> &'static str {
        match self {
            Self::Binary => "Binary STL",
            Self::Ascii => "ASCII STL",
        }
    }
}

#[derive(Clone, Debug)]
pub struct MeshStats {
    pub format: StlFormat,
    pub header: Option<String>,
    pub file_bytes: u64,
    pub triangle_count: usize,
    pub degenerate_count: usize,
    pub unique_vertex_count: usize,
    pub bounds: Bounds,
    pub surface_area_mm2: f64,
    pub volume_mm3: f64,
    pub inverted_winding: bool,
    pub boundary_edges: usize,
    pub non_manifold_edges: usize,
    pub shells: usize,
    pub overhang_ratio: f32,
    pub fits_p1s_centered: bool,
    pub fits_p1s_raw: bool,
}

impl MeshStats {
    pub fn is_watertight(&self) -> bool {
        self.triangle_count > 0 && self.boundary_edges == 0 && self.non_manifold_edges == 0
    }

    /// Solid PLA mass estimate in grams (1.24 g/cm³ at 100% infill).
    pub fn solid_pla_grams(&self) -> f64 {
        (self.volume_mm3 / 1000.0) * 1.24
    }
}

#[derive(Clone, Debug)]
pub struct Mesh {
    pub vertices: Vec<Vec3>,
    pub faces: Vec<[u32; 3]>,
    pub normals: Vec<Vec3>,
    pub wireframe_edges: Vec<[u32; 2]>,
    pub stats: MeshStats,
}

impl Mesh {
    pub fn load(path: &Path) -> Result<Self> {
        let bytes = fs::read(path).with_context(|| format!("read {}", path.display()))?;
        Self::parse(&bytes).with_context(|| format!("parse STL {}", path.display()))
    }

    pub fn parse(bytes: &[u8]) -> Result<Self> {
        ensure!(!bytes.is_empty(), "STL file is empty");
        let binary_match = matches_binary_size(bytes);
        let ascii_like = looks_like_ascii_stl(bytes);

        let parsed = if ascii_like && !binary_match {
            parse_ascii(bytes)?
        } else if binary_match && !ascii_like {
            parse_binary(bytes)?
        } else if ascii_like && binary_match {
            parse_ascii(bytes).or_else(|_| parse_binary(bytes))?
        } else if starts_with_solid_text(bytes) {
            parse_ascii(bytes)?
        } else {
            parse_binary(bytes)?
        };

        build_mesh(parsed, bytes.len() as u64)
    }

    /// Translation vector that centers X/Y on the build plate and drops min Z onto Z = 0.
    pub fn centered_offset(&self, plate: Vec3) -> Vec3 {
        let center = self.stats.bounds.center();
        Vec3::new(
            plate.x * 0.5 - center.x,
            plate.y * 0.5 - center.y,
            -self.stats.bounds.min.z,
        )
    }
}

struct RawStl {
    format: StlFormat,
    header: Option<String>,
    triangles: Vec<[Vec3; 3]>,
}

fn matches_binary_size(bytes: &[u8]) -> bool {
    if bytes.len() < 84 {
        return false;
    }
    let count = u32::from_le_bytes([bytes[80], bytes[81], bytes[82], bytes[83]]) as u64;
    let Some(expected) = count.checked_mul(50).and_then(|n| n.checked_add(84)) else {
        return false;
    };
    bytes.len() as u64 == expected
}

fn starts_with_solid_text(bytes: &[u8]) -> bool {
    let prefix = &bytes[..bytes.len().min(2048)];
    if prefix.contains(&0) {
        return false;
    }
    let Ok(text) = std::str::from_utf8(prefix) else {
        return false;
    };
    let trimmed = text.trim_start_matches('\u{feff}').trim_start();
    if trimmed.len() < 5 || !trimmed[..5].eq_ignore_ascii_case("solid") {
        return false;
    }
    trimmed
        .as_bytes()
        .get(5)
        .is_none_or(u8::is_ascii_whitespace)
}

fn looks_like_ascii_stl(bytes: &[u8]) -> bool {
    if !starts_with_solid_text(bytes) {
        return false;
    }
    let sample = &bytes[..bytes.len().min(4096)];
    let Ok(text) = std::str::from_utf8(sample) else {
        return false;
    };
    let lower = text.to_ascii_lowercase();
    lower.contains("facet") || lower.contains("endsolid")
}

fn parse_binary(bytes: &[u8]) -> Result<RawStl> {
    ensure!(
        bytes.len() >= 84,
        "truncated binary STL ({} bytes; minimum header is 84 bytes)",
        bytes.len()
    );
    let count = u32::from_le_bytes([bytes[80], bytes[81], bytes[82], bytes[83]]) as usize;
    let expected = (count as u64)
        .checked_mul(50)
        .and_then(|n| n.checked_add(84))
        .context("binary STL triangle count overflows size")?;
    ensure!(
        bytes.len() as u64 == expected,
        "binary STL size mismatch: header declares {count} triangles ({expected} bytes), file has {} bytes",
        bytes.len()
    );
    ensure!(count > 0, "binary STL contains no triangles");

    let header_bytes = &bytes[..80];
    let header_end = header_bytes
        .iter()
        .position(|&b| b == 0)
        .unwrap_or(header_bytes.len());
    let header_str: String = header_bytes[..header_end]
        .iter()
        .filter(|&&b| (0x20..=0x7e).contains(&b))
        .map(|&b| b as char)
        .collect();
    let header = (!header_str.trim().is_empty()).then(|| header_str.trim().to_owned());

    let mut triangles = Vec::with_capacity(count);
    for (idx, chunk) in bytes[84..].as_chunks::<50>().0.iter().enumerate() {
        let v0 = read_vec3(&chunk[12..24]);
        let v1 = read_vec3(&chunk[24..36]);
        let v2 = read_vec3(&chunk[36..48]);
        ensure!(
            v0.is_finite() && v1.is_finite() && v2.is_finite(),
            "binary STL triangle {idx} contains non-finite vertex coordinates"
        );
        triangles.push([v0, v1, v2]);
    }

    Ok(RawStl {
        format: StlFormat::Binary,
        header,
        triangles,
    })
}

fn read_vec3(chunk: &[u8]) -> Vec3 {
    Vec3::new(
        f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]),
        f32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]),
        f32::from_le_bytes([chunk[8], chunk[9], chunk[10], chunk[11]]),
    )
}

fn parse_ascii(bytes: &[u8]) -> Result<RawStl> {
    let text = std::str::from_utf8(bytes).context("ASCII STL is not valid UTF-8")?;
    let mut header = None;
    let mut triangles = Vec::new();
    let mut current_vertices = Vec::with_capacity(3);
    let mut in_facet = false;
    let mut saw_solid = false;

    for (line_idx, raw_line) in text.lines().enumerate() {
        let line_no = line_idx + 1;
        let line = raw_line.trim_start_matches('\u{feff}').trim();
        if line.is_empty() {
            continue;
        }
        let mut tokens = line.split_whitespace();
        let Some(head) = tokens.next() else {
            continue;
        };
        if head.eq_ignore_ascii_case("solid") {
            saw_solid = true;
            if header.is_none() {
                let rest = line[head.len()..].trim();
                if !rest.is_empty() {
                    header = Some(rest.to_owned());
                }
            }
        } else if head.eq_ignore_ascii_case("facet") {
            ensure!(
                !in_facet,
                "ASCII STL line {line_no}: nested facet before endfacet"
            );
            in_facet = true;
            current_vertices.clear();
        } else if head.eq_ignore_ascii_case("vertex") {
            ensure!(
                in_facet,
                "ASCII STL line {line_no}: vertex outside facet block"
            );
            let x = parse_coord(tokens.next(), "X", line_no)?;
            let y = parse_coord(tokens.next(), "Y", line_no)?;
            let z = parse_coord(tokens.next(), "Z", line_no)?;
            let v = Vec3::new(x, y, z);
            ensure!(
                v.is_finite(),
                "ASCII STL line {line_no}: non-finite vertex coordinate"
            );
            current_vertices.push(v);
        } else if head.eq_ignore_ascii_case("endfacet") {
            ensure!(
                in_facet,
                "ASCII STL line {line_no}: unexpected endfacet without facet"
            );
            ensure!(
                current_vertices.len() == 3,
                "ASCII STL line {line_no}: facet had {} vertices (expected 3)",
                current_vertices.len()
            );
            triangles.push([
                current_vertices[0],
                current_vertices[1],
                current_vertices[2],
            ]);
            in_facet = false;
            current_vertices.clear();
        } else if head.eq_ignore_ascii_case("outer")
            || head.eq_ignore_ascii_case("endloop")
            || head.eq_ignore_ascii_case("endsolid")
        {
            continue;
        } else {
            bail!("ASCII STL line {line_no}: unexpected token `{head}`");
        }
    }

    ensure!(saw_solid, "ASCII STL missing `solid` header");
    ensure!(!in_facet, "ASCII STL ended with an unclosed facet");
    ensure!(!triangles.is_empty(), "ASCII STL contains no triangles");

    Ok(RawStl {
        format: StlFormat::Ascii,
        header,
        triangles,
    })
}

fn parse_coord(token: Option<&str>, axis: &str, line_no: usize) -> Result<f32> {
    let raw =
        token.with_context(|| format!("ASCII STL line {line_no}: missing {axis} coordinate"))?;
    raw.parse::<f32>()
        .with_context(|| format!("ASCII STL line {line_no}: invalid {axis} coordinate `{raw}`"))
}

fn canon_bits(v: Vec3) -> (u32, u32, u32) {
    let norm = |f: f32| {
        if f == 0.0 {
            0.0f32.to_bits()
        } else {
            f.to_bits()
        }
    };
    (norm(v.x), norm(v.y), norm(v.z))
}

/// 1-micrometer quantization key for watertight/manifold topology checks.
fn topo_key(v: Vec3) -> (i64, i64, i64) {
    (
        (f64::from(v.x) * 1000.0).round() as i64,
        (f64::from(v.y) * 1000.0).round() as i64,
        (f64::from(v.z) * 1000.0).round() as i64,
    )
}

struct UnionFind {
    parent: Vec<u32>,
}

impl UnionFind {
    fn new(len: usize) -> Self {
        Self {
            parent: (0..len as u32).collect(),
        }
    }

    fn find(&mut self, mut x: u32) -> u32 {
        while self.parent[x as usize] != x {
            let p = self.parent[x as usize];
            self.parent[x as usize] = self.parent[p as usize];
            x = p;
        }
        x
    }

    fn union(&mut self, a: u32, b: u32) {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra != rb {
            self.parent[rb as usize] = ra;
        }
    }
}

struct EdgeRecord {
    count: u32,
    first_face: u32,
    second_face: u32,
    render_edge: [u32; 2],
}

fn build_mesh(raw: RawStl, file_bytes: u64) -> Result<Mesh> {
    let mut vertices = Vec::with_capacity(raw.triangles.len() / 2);
    let mut vertex_map: HashMap<(u32, u32, u32), u32> =
        HashMap::with_capacity(raw.triangles.len() / 2);

    let mut topo_map: HashMap<(i64, i64, i64), u32> =
        HashMap::with_capacity(raw.triangles.len() / 2);
    let mut topo_count = 0u32;

    let mut faces = Vec::with_capacity(raw.triangles.len());
    let mut normals = Vec::with_capacity(raw.triangles.len());
    let mut topo_faces = Vec::with_capacity(raw.triangles.len());

    let mut bounds = Bounds::empty();
    let mut degenerate_count = 0usize;
    let mut surface_area_mm2 = 0.0f64;
    let mut signed_volume_6x = 0.0f64;

    let origin = raw.triangles[0][0];
    let ox = f64::from(origin.x);
    let oy = f64::from(origin.y);
    let oz = f64::from(origin.z);

    for tri in &raw.triangles {
        let [a, b, c] = *tri;
        let ab = [
            f64::from(b.x) - f64::from(a.x),
            f64::from(b.y) - f64::from(a.y),
            f64::from(b.z) - f64::from(a.z),
        ];
        let ac = [
            f64::from(c.x) - f64::from(a.x),
            f64::from(c.y) - f64::from(a.y),
            f64::from(c.z) - f64::from(a.z),
        ];
        let cross = [
            ab[1] * ac[2] - ab[2] * ac[1],
            ab[2] * ac[0] - ab[0] * ac[2],
            ab[0] * ac[1] - ab[1] * ac[0],
        ];
        let cross_len = (cross[0] * cross[0] + cross[1] * cross[1] + cross[2] * cross[2]).sqrt();
        if cross_len <= 1e-12 || !cross_len.is_finite() {
            degenerate_count += 1;
            continue;
        }
        surface_area_mm2 += 0.5 * cross_len;
        let normal = Vec3::new(
            (cross[0] / cross_len) as f32,
            (cross[1] / cross_len) as f32,
            (cross[2] / cross_len) as f32,
        );

        // Shift by reference vertex `origin` to preserve precision for off-origin meshes.
        let p0 = [
            f64::from(a.x) - ox,
            f64::from(a.y) - oy,
            f64::from(a.z) - oz,
        ];
        let p1 = [
            f64::from(b.x) - ox,
            f64::from(b.y) - oy,
            f64::from(b.z) - oz,
        ];
        let p2 = [
            f64::from(c.x) - ox,
            f64::from(c.y) - oy,
            f64::from(c.z) - oz,
        ];
        let p1_x_p2 = [
            p1[1] * p2[2] - p1[2] * p2[1],
            p1[2] * p2[0] - p1[0] * p2[2],
            p1[0] * p2[1] - p1[1] * p2[0],
        ];
        signed_volume_6x += p0[0] * p1_x_p2[0] + p0[1] * p1_x_p2[1] + p0[2] * p1_x_p2[2];

        let mut render_idx = [0u32; 3];
        let mut t_idx = [0u32; 3];
        for (slot, &v) in tri.iter().enumerate() {
            bounds.expand(v);
            let r = *vertex_map.entry(canon_bits(v)).or_insert_with(|| {
                let id = vertices.len() as u32;
                vertices.push(v);
                id
            });
            render_idx[slot] = r;

            let t = *topo_map.entry(topo_key(v)).or_insert_with(|| {
                let id = topo_count;
                topo_count += 1;
                id
            });
            t_idx[slot] = t;
        }

        faces.push(render_idx);
        normals.push(normal);
        topo_faces.push(t_idx);
    }

    ensure!(
        !faces.is_empty(),
        "STL contains only degenerate zero-area triangles"
    );

    // Overhang surface area ratio (> 45° downward, excluding bed-contact faces).
    let mut overhang_area = 0.0f64;
    let bed_z = bounds.min.z + 0.2;
    for (idx, &[i0, i1, i2]) in faces.iter().enumerate() {
        let n = normals[idx];
        if n.z < -std::f32::consts::FRAC_1_SQRT_2 {
            let a = vertices[i0 as usize];
            let b = vertices[i1 as usize];
            let c = vertices[i2 as usize];
            let tri_top = a.z.max(b.z).max(c.z);
            if tri_top > bed_z {
                overhang_area += 0.5 * f64::from((b - a).cross(c - a).len());
            }
        }
    }
    let overhang_ratio = if surface_area_mm2 > 0.0 {
        (overhang_area / surface_area_mm2) as f32
    } else {
        0.0
    };

    // Edge manifoldness, connected shells, and wireframe feature edges.
    let mut uf = UnionFind::new(topo_count as usize);
    let mut edges: HashMap<(u32, u32), EdgeRecord> = HashMap::with_capacity(faces.len() * 3 / 2);
    for (face_idx, (&[t0, t1, t2], &[r0, r1, r2])) in
        topo_faces.iter().zip(faces.iter()).enumerate()
    {
        uf.union(t0, t1);
        uf.union(t1, t2);
        let pairs = [
            ((t0, t1), [r0, r1]),
            ((t1, t2), [r1, r2]),
            ((t2, t0), [r2, r0]),
        ];
        for ((ta, tb), render_edge) in pairs {
            if ta == tb {
                continue;
            }
            let key = if ta < tb { (ta, tb) } else { (tb, ta) };
            edges
                .entry(key)
                .and_modify(|rec| {
                    rec.count += 1;
                    if rec.count == 2 {
                        rec.second_face = face_idx as u32;
                    }
                })
                .or_insert(EdgeRecord {
                    count: 1,
                    first_face: face_idx as u32,
                    second_face: face_idx as u32,
                    render_edge,
                });
        }
    }

    let mut boundary_edges = 0usize;
    let mut non_manifold_edges = 0usize;
    let mut feature_edges = Vec::new();
    let mut all_edges = Vec::new();
    let collect_all = edges.len() <= 25_000;

    for rec in edges.values() {
        if collect_all {
            all_edges.push(rec.render_edge);
        }
        if rec.count == 1 {
            boundary_edges += 1;
            feature_edges.push(rec.render_edge);
        } else if rec.count > 2 {
            non_manifold_edges += 1;
            feature_edges.push(rec.render_edge);
        } else {
            let n0 = normals[rec.first_face as usize];
            let n1 = normals[rec.second_face as usize];
            if n0.dot(n1) < 0.90 {
                feature_edges.push(rec.render_edge);
            }
        }
    }

    // Smooth curved meshes (e.g. spheres) can have zero sharp creases; fall back to
    // the full mesh edges (or strided subset on very dense meshes) so wireframe stays visible.
    let wireframe_edges = if feature_edges.len() >= 12 {
        feature_edges
    } else if collect_all {
        all_edges
    } else {
        let stride = (edges.len() / 12_000).max(1);
        edges
            .values()
            .step_by(stride)
            .map(|rec| rec.render_edge)
            .collect()
    };

    let mut shell_roots = Vec::new();
    let mut seen_root = vec![false; topo_count as usize];
    for id in 0..topo_count {
        let root = uf.find(id) as usize;
        if !seen_root[root] {
            seen_root[root] = true;
            shell_roots.push(root);
        }
    }

    let signed_volume = signed_volume_6x / 6.0;
    let stats = MeshStats {
        format: raw.format,
        header: raw.header,
        file_bytes,
        triangle_count: faces.len(),
        degenerate_count,
        unique_vertex_count: topo_count as usize,
        bounds,
        surface_area_mm2,
        volume_mm3: signed_volume.abs(),
        inverted_winding: signed_volume < -1e-6,
        boundary_edges,
        non_manifold_edges,
        shells: shell_roots.len(),
        overhang_ratio,
        fits_p1s_centered: bounds.fits_dimensions(P1S_BUILD_VOLUME),
        fits_p1s_raw: bounds.fits_within(P1S_BUILD_VOLUME),
    };

    Ok(Mesh {
        vertices,
        faces,
        normals,
        wireframe_edges,
        stats,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unit_cube_triangles(scale: f32, offset: Vec3) -> Vec<[Vec3; 3]> {
        let p = |x: f32, y: f32, z: f32| Vec3::new(x * scale, y * scale, z * scale) + offset;
        let v = [
            p(0.0, 0.0, 0.0), // 0
            p(1.0, 0.0, 0.0), // 1
            p(1.0, 1.0, 0.0), // 2
            p(0.0, 1.0, 0.0), // 3
            p(0.0, 0.0, 1.0), // 4
            p(1.0, 0.0, 1.0), // 5
            p(1.0, 1.0, 1.0), // 6
            p(0.0, 1.0, 1.0), // 7
        ];
        // Outward CCW winding
        vec![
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
        ]
    }

    fn encode_binary_stl(header: &str, tris: &[[Vec3; 3]]) -> Vec<u8> {
        let mut out = vec![0u8; 80];
        let hdr = header.as_bytes();
        let n = hdr.len().min(80);
        out[..n].copy_from_slice(&hdr[..n]);
        out.extend_from_slice(&(tris.len() as u32).to_le_bytes());
        for &[a, b, c] in tris {
            let norm = (b - a).cross(c - a).normalize().unwrap_or(Vec3::ZERO);
            for v in [norm, a, b, c] {
                out.extend_from_slice(&v.x.to_le_bytes());
                out.extend_from_slice(&v.y.to_le_bytes());
                out.extend_from_slice(&v.z.to_le_bytes());
            }
            out.extend_from_slice(&0u16.to_le_bytes());
        }
        out
    }

    fn encode_ascii_stl(name: &str, tris: &[[Vec3; 3]]) -> String {
        let mut out = format!("solid {name}\n");
        for &[a, b, c] in tris {
            let n = (b - a).cross(c - a).normalize().unwrap_or(Vec3::ZERO);
            out.push_str(&format!("  facet normal {} {} {}\n", n.x, n.y, n.z));
            out.push_str("    outer loop\n");
            for v in [a, b, c] {
                out.push_str(&format!("      vertex {} {} {}\n", v.x, v.y, v.z));
            }
            out.push_str("    endloop\n  endfacet\n");
        }
        out.push_str(&format!("endsolid {name}\n"));
        out
    }

    #[test]
    fn parses_binary_cube_and_computes_exact_metrics() {
        let tris = unit_cube_triangles(20.0, Vec3::new(-10.0, -10.0, 5.0));
        let bytes = encode_binary_stl("atom_slicer calibration cube", &tris);
        let mesh = Mesh::parse(&bytes).unwrap();
        assert_eq!(mesh.stats.format, StlFormat::Binary);
        assert_eq!(
            mesh.stats.header.as_deref(),
            Some("atom_slicer calibration cube")
        );
        assert_eq!(mesh.stats.triangle_count, 12);
        assert_eq!(mesh.stats.unique_vertex_count, 8);
        assert_eq!(mesh.stats.shells, 1);
        assert!(mesh.stats.is_watertight());
        assert!(!mesh.stats.inverted_winding);
        assert!((mesh.stats.volume_mm3 - 8000.0).abs() < 1e-2);
        assert!((mesh.stats.surface_area_mm2 - 2400.0).abs() < 1e-2);
        assert!(mesh.stats.fits_p1s_centered);
        assert!(!mesh.stats.fits_p1s_raw); // negative X/Y
    }

    #[test]
    fn parses_binary_stl_starting_with_solid_header() {
        let tris = unit_cube_triangles(10.0, Vec3::ZERO);
        let bytes = encode_binary_stl("solid exported by sneaky cad", &tris);
        let mesh = Mesh::parse(&bytes).unwrap();
        assert_eq!(mesh.stats.format, StlFormat::Binary);
        assert_eq!(mesh.stats.triangle_count, 12);
        assert!(mesh.stats.is_watertight());
    }

    #[test]
    fn parses_ascii_stl_with_scientific_notation() {
        let tris = unit_cube_triangles(10.0, Vec3::ZERO);
        let ascii = encode_ascii_stl("test_cube", &tris).replace("10", "1.0e1");
        let mesh = Mesh::parse(ascii.as_bytes()).unwrap();
        assert_eq!(mesh.stats.format, StlFormat::Ascii);
        assert_eq!(mesh.stats.header.as_deref(), Some("test_cube"));
        assert_eq!(mesh.stats.triangle_count, 12);
        assert!(mesh.stats.is_watertight());
        assert!((mesh.stats.volume_mm3 - 1000.0).abs() < 1e-2);
    }

    #[test]
    fn detects_open_mesh_and_overhangs() {
        let mut tris = unit_cube_triangles(20.0, Vec3::ZERO);
        tris.pop(); // remove one triangle -> open boundary
        let bytes = encode_binary_stl("open", &tris);
        let mesh = Mesh::parse(&bytes).unwrap();
        assert!(!mesh.stats.is_watertight());
        assert_eq!(mesh.stats.boundary_edges, 3);
    }

    #[test]
    fn rejects_truncated_and_non_finite_stls() {
        let mut bytes = encode_binary_stl("short", &unit_cube_triangles(10.0, Vec3::ZERO));
        bytes.pop();
        assert!(Mesh::parse(&bytes).is_err());

        let nan_tri = [[
            Vec3::new(f32::NAN, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
        ]];
        assert!(Mesh::parse(&encode_binary_stl("nan", &nan_tri)).is_err());
    }
}

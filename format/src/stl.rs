use std::fs;
use std::path::Path;

use anyhow::{Context, Result, anyhow, bail, ensure};
use geom::{Mesh, MeshFormat, Vec3};

pub fn load_stl(path: &Path) -> Result<Mesh> {
    let bytes = fs::read(path).with_context(|| format!("read {}", path.display()))?;
    parse_stl(&bytes).with_context(|| format!("parse STL {}", path.display()))
}

pub fn parse_stl(bytes: &[u8]) -> Result<Mesh> {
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

    Mesh::from_triangles(
        &parsed.triangles,
        parsed.format,
        parsed.header,
        bytes.len() as u64,
    )
    .map_err(|e| anyhow!("{e}"))
}

pub fn write_binary_stl(mesh: &Mesh, header: &str) -> Vec<u8> {
    let mut out = vec![0u8; 80];
    let hdr = header.as_bytes();
    let n = hdr.len().min(80);
    out[..n].copy_from_slice(&hdr[..n]);
    out.extend_from_slice(&(mesh.faces.len() as u32).to_le_bytes());
    for (idx, &[i0, i1, i2]) in mesh.faces.iter().enumerate() {
        let norm = mesh.normals.get(idx).copied().unwrap_or(Vec3::ZERO);
        let a = mesh.vertices[i0 as usize];
        let b = mesh.vertices[i1 as usize];
        let c = mesh.vertices[i2 as usize];
        for v in [norm, a, b, c] {
            out.extend_from_slice(&v.x.to_le_bytes());
            out.extend_from_slice(&v.y.to_le_bytes());
            out.extend_from_slice(&v.z.to_le_bytes());
        }
        out.extend_from_slice(&0u16.to_le_bytes());
    }
    out
}

struct RawStl {
    format: MeshFormat,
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
        format: MeshFormat::BinaryStl,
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
        format: MeshFormat::AsciiStl,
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

#[cfg(test)]
mod tests {
    use super::*;

    fn unit_cube_triangles(scale: f32, offset: Vec3) -> Vec<[Vec3; 3]> {
        let p = |x: f32, y: f32, z: f32| Vec3::new(x * scale, y * scale, z * scale) + offset;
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

    #[test]
    fn roundtrips_binary_stl_with_exact_metrics() {
        let mesh = Mesh::from_triangles(
            &unit_cube_triangles(20.0, Vec3::new(-10.0, -10.0, 5.0)),
            MeshFormat::BinaryStl,
            Some("atom_slicer calibration cube".into()),
            0,
        )
        .unwrap();
        let bytes = write_binary_stl(&mesh, "atom_slicer calibration cube");
        let parsed = parse_stl(&bytes).unwrap();
        assert_eq!(parsed.stats.format, MeshFormat::BinaryStl);
        assert_eq!(parsed.stats.triangle_count, 12);
        assert!(parsed.stats.is_watertight());
        assert!((parsed.stats.volume_mm3 - 8000.0).abs() < 1e-2);
    }

    #[test]
    fn parses_ascii_stl_with_scientific_notation() {
        let tris = unit_cube_triangles(10.0, Vec3::ZERO);
        let mut out = String::from("solid test_cube\n");
        for &[a, b, c] in &tris {
            out.push_str("  facet normal 0 0 1\n    outer loop\n");
            for v in [a, b, c] {
                out.push_str(&format!("      vertex {} {} {}\n", v.x, v.y, v.z));
            }
            out.push_str("    endloop\n  endfacet\n");
        }
        out.push_str("endsolid test_cube\n");
        let ascii = out.replace("10", "1.0e1");
        let mesh = parse_stl(ascii.as_bytes()).unwrap();
        assert_eq!(mesh.stats.format, MeshFormat::AsciiStl);
        assert!((mesh.stats.volume_mm3 - 1000.0).abs() < 1e-2);
    }
}

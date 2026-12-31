use std::collections::HashMap;

use crate::vec::{Bounds, Mat4, P1S_BUILD_VOLUME, Vec2, Vec3};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MeshFormat {
    BinaryStl,
    AsciiStl,
    ThreeMf,
}

impl MeshFormat {
    pub fn label(self) -> &'static str {
        match self {
            Self::BinaryStl => "Binary STL",
            Self::AsciiStl => "ASCII STL",
            Self::ThreeMf => "3MF Mesh",
        }
    }
}

#[derive(Clone, Debug)]
pub struct MeshStats {
    pub format: MeshFormat,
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
    /// Build a deduplicated, analyzed mesh from raw triangles.
    pub fn from_triangles(
        triangles: &[[Vec3; 3]],
        format: MeshFormat,
        header: Option<String>,
        file_bytes: u64,
    ) -> Result<Self, String> {
        if triangles.is_empty() {
            return Err("mesh contains no triangles".into());
        }

        let mut vertices = Vec::with_capacity(triangles.len() / 2);
        let mut vertex_map: HashMap<(u32, u32, u32), u32> =
            HashMap::with_capacity(triangles.len() / 2);

        let mut topo_map: HashMap<(i64, i64, i64), u32> =
            HashMap::with_capacity(triangles.len() / 2);
        let mut topo_count = 0u32;

        let mut faces = Vec::with_capacity(triangles.len());
        let mut normals = Vec::with_capacity(triangles.len());
        let mut topo_faces = Vec::with_capacity(triangles.len());

        let mut bounds = Bounds::empty();
        let mut degenerate_count = 0usize;
        let mut surface_area_mm2 = 0.0f64;
        let mut signed_volume_6x = 0.0f64;

        let origin = triangles[0][0];
        let ox = f64::from(origin.x);
        let oy = f64::from(origin.y);
        let oz = f64::from(origin.z);

        for tri in triangles {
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
            let cross_len =
                (cross[0] * cross[0] + cross[1] * cross[1] + cross[2] * cross[2]).sqrt();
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

        if faces.is_empty() {
            return Err("mesh contains only degenerate zero-area triangles".into());
        }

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

        let mut uf = UnionFind::new(topo_count as usize);
        let mut edges: HashMap<(u32, u32), EdgeRecord> =
            HashMap::with_capacity(faces.len() * 3 / 2);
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

        let mut shell_count = 0usize;
        let mut seen_root = vec![false; topo_count as usize];
        for id in 0..topo_count {
            let root = uf.find(id) as usize;
            if !seen_root[root] {
                seen_root[root] = true;
                shell_count += 1;
            }
        }

        let signed_volume = signed_volume_6x / 6.0;
        let stats = MeshStats {
            format,
            header,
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
            shells: shell_count,
            overhang_ratio,
            fits_p1s_centered: bounds.fits_dimensions(P1S_BUILD_VOLUME),
            fits_p1s_raw: bounds.fits_within(P1S_BUILD_VOLUME),
        };

        Ok(Self {
            vertices,
            faces,
            normals,
            wireframe_edges,
            stats,
        })
    }

    pub fn triangles(&self) -> Vec<[Vec3; 3]> {
        self.faces
            .iter()
            .map(|&[i0, i1, i2]| {
                [
                    self.vertices[i0 as usize],
                    self.vertices[i1 as usize],
                    self.vertices[i2 as usize],
                ]
            })
            .collect()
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

    /// Apply an affine transform (preserving outward winding if `det3 < 0`).
    pub fn transformed(&self, mat: Mat4) -> Self {
        let flip = mat.det3() < 0.0;
        let tris: Vec<[Vec3; 3]> = self
            .faces
            .iter()
            .map(|&[i0, i1, i2]| {
                let a = mat.transform_point(self.vertices[i0 as usize]);
                let b = mat.transform_point(self.vertices[i1 as usize]);
                let c = mat.transform_point(self.vertices[i2 as usize]);
                if flip { [a, c, b] } else { [a, b, c] }
            })
            .collect();
        Self::from_triangles(
            &tris,
            self.stats.format,
            self.stats.header.clone(),
            self.stats.file_bytes,
        )
        .unwrap_or_else(|_| self.clone())
    }

    pub fn translated(&self, offset: Vec3) -> Self {
        self.transformed(Mat4::translation(
            f64::from(offset.x),
            f64::from(offset.y),
            f64::from(offset.z),
        ))
    }

    pub fn scaled(&self, factor: Vec3) -> Self {
        self.transformed(Mat4::scale(
            f64::from(factor.x),
            f64::from(factor.y),
            f64::from(factor.z),
        ))
    }

    pub fn rotated_deg(&self, rx: f64, ry: f64, rz: f64) -> Self {
        let m = Mat4::rotation_z(rz.to_radians())
            .concat(Mat4::rotation_y(ry.to_radians()))
            .concat(Mat4::rotation_x(rx.to_radians()));
        self.transformed(m)
    }

    /// Flip all triangles if the mesh has inverted (inward) winding.
    pub fn with_fixed_winding(self) -> Self {
        if !self.stats.inverted_winding {
            return self;
        }
        let tris: Vec<[Vec3; 3]> = self
            .faces
            .iter()
            .map(|&[i0, i1, i2]| {
                [
                    self.vertices[i0 as usize],
                    self.vertices[i2 as usize],
                    self.vertices[i1 as usize],
                ]
            })
            .collect();
        Self::from_triangles(
            &tris,
            self.stats.format,
            self.stats.header,
            self.stats.file_bytes,
        )
        .unwrap()
    }

    /// Orient the largest flat face cluster downward onto Z = 0.
    pub fn lay_flat(&self) -> Self {
        // Bucket normals quantized to ~2 degrees and accumulate face area on the convex-hull-like
        // outer faces (weighted by area).
        let mut clusters: HashMap<(i32, i32, i32), (f64, Vec3)> = HashMap::new();
        for (idx, &[i0, i1, i2]) in self.faces.iter().enumerate() {
            let a = self.vertices[i0 as usize];
            let b = self.vertices[i1 as usize];
            let c = self.vertices[i2 as usize];
            let area = 0.5 * f64::from((b - a).cross(c - a).len());
            let n = self.normals[idx];
            let key = (
                (n.x * 25.0).round() as i32,
                (n.y * 25.0).round() as i32,
                (n.z * 25.0).round() as i32,
            );
            clusters
                .entry(key)
                .and_modify(|(tot, acc)| {
                    *tot += area;
                    *acc = *acc + n.scale(area as f32);
                })
                .or_insert((area, n.scale(area as f32)));
        }

        // Prefer face clusters that lie on the outer extreme along their normal (actual restable faces).
        let mut best_score = -1.0f64;
        let mut best_normal = Vec3::new(0.0, 0.0, -1.0);
        for (area, weighted_n) in clusters.values() {
            let Some(n) = weighted_n.normalize() else {
                continue;
            };
            // Max projection of all vertices along n.
            let mut max_proj = f32::NEG_INFINITY;
            for &v in &self.vertices {
                let p = v.dot(n);
                if p > max_proj {
                    max_proj = p;
                }
            }
            // Accumulate area of faces coplanar with the extreme plane `v · n ≈ max_proj`.
            let mut extreme_area = 0.0f64;
            for (idx, &[i0, i1, i2]) in self.faces.iter().enumerate() {
                if self.normals[idx].dot(n) < 0.995 {
                    continue;
                }
                let a = self.vertices[i0 as usize];
                let b = self.vertices[i1 as usize];
                let c = self.vertices[i2 as usize];
                if (a.dot(n) - max_proj).abs() < 0.15
                    && (b.dot(n) - max_proj).abs() < 0.15
                    && (c.dot(n) - max_proj).abs() < 0.15
                {
                    extreme_area += 0.5 * f64::from((b - a).cross(c - a).len());
                }
            }
            let score = extreme_area.max(*area * 0.01);
            if score > best_score {
                best_score = score;
                best_normal = n;
            }
        }

        let target = Vec3::new(0.0, 0.0, -1.0);
        let dot = best_normal.dot(target).clamp(-1.0, 1.0);
        let rotated = if dot > 0.9999 {
            self.clone()
        } else if dot < -0.9999 {
            self.transformed(Mat4::rotation_x(std::f64::consts::PI))
        } else {
            let axis = best_normal.cross(target);
            let angle = f64::from(dot).acos();
            self.transformed(Mat4::rotation_axis_angle(axis, angle))
        };
        rotated.translated(Vec3::new(0.0, 0.0, -rotated.stats.bounds.min.z))
    }

    /// Split a multi-shell mesh into independent connected-component meshes.
    pub fn split_shells(&self) -> Vec<Self> {
        if self.stats.shells <= 1 {
            return vec![self.clone()];
        }
        let mut topo_map: HashMap<(i64, i64, i64), u32> = HashMap::new();
        let mut topo_count = 0u32;
        let mut face_topo = Vec::with_capacity(self.faces.len());
        for &[i0, i1, i2] in &self.faces {
            let mut t = [0u32; 3];
            for (slot, vi) in [i0, i1, i2].into_iter().enumerate() {
                let key = topo_key(self.vertices[vi as usize]);
                t[slot] = *topo_map.entry(key).or_insert_with(|| {
                    let id = topo_count;
                    topo_count += 1;
                    id
                });
            }
            face_topo.push(t);
        }
        let mut uf = UnionFind::new(topo_count as usize);
        for &[t0, t1, t2] in &face_topo {
            uf.union(t0, t1);
            uf.union(t1, t2);
        }
        let mut buckets: HashMap<u32, Vec<[Vec3; 3]>> = HashMap::new();
        for (fi, &[i0, i1, i2]) in self.faces.iter().enumerate() {
            let root = uf.find(face_topo[fi][0]);
            buckets.entry(root).or_default().push([
                self.vertices[i0 as usize],
                self.vertices[i1 as usize],
                self.vertices[i2 as usize],
            ]);
        }
        let mut out: Vec<Self> = buckets
            .into_values()
            .filter_map(|tris| {
                Self::from_triangles(&tris, self.stats.format, self.stats.header.clone(), 0).ok()
            })
            .collect();
        out.sort_by(|a, b| {
            a.stats
                .bounds
                .min
                .x
                .total_cmp(&b.stats.bounds.min.x)
                .then_with(|| a.stats.bounds.min.y.total_cmp(&b.stats.bounds.min.y))
        });
        out
    }

    /// Exact CPU triangle-plane intersection across sorted `z_planes`.
    /// Emits directed 2D segments oriented so solid material is to the LEFT (CCW outers, CW holes).
    pub fn slice_z_cpu(&self, z_planes: &[f32]) -> Vec<Vec<(Vec2, Vec2)>> {
        let mut layers = vec![Vec::new(); z_planes.len()];
        if z_planes.is_empty() || self.faces.is_empty() {
            return layers;
        }
        let first_z = z_planes[0];
        let last_z = *z_planes.last().unwrap();

        for &[i0, i1, i2] in &self.faces {
            let a = self.vertices[i0 as usize];
            let b = self.vertices[i1 as usize];
            let c = self.vertices[i2 as usize];
            let z_min = a.z.min(b.z).min(c.z);
            let z_max = a.z.max(b.z).max(c.z);
            if z_max < first_z || z_min > last_z || (z_max - z_min) < 1e-7 {
                continue;
            }
            let start = z_planes.partition_point(|&z| z < z_min);
            for (offset, &z) in z_planes[start..].iter().enumerate() {
                if z > z_max {
                    break;
                }
                if let Some(seg) = intersect_triangle_plane(a, b, c, z) {
                    layers[start + offset].push(seg);
                }
            }
        }
        layers
    }

    /// Merge multiple meshes into a single mesh (for preview or combined slicing).
    pub fn merge_all(meshes: &[Self]) -> Result<Self, String> {
        let mut tris = Vec::new();
        for m in meshes {
            tris.extend(m.triangles());
        }
        let total_bytes = meshes.iter().map(|m| m.stats.file_bytes).sum();
        let fmt = meshes
            .first()
            .map(|m| m.stats.format)
            .unwrap_or(MeshFormat::ThreeMf);
        Self::from_triangles(&tris, fmt, None, total_bytes)
    }
}

/// Exact half-open `[z_min, z_max)` plane-triangle intersection with exact CCW/CW orientation.
#[inline]
pub fn intersect_triangle_plane(a: Vec3, b: Vec3, c: Vec3, z: f32) -> Option<(Vec2, Vec2)> {
    let ba = a.z < z;
    let bb = b.z < z;
    let bc = c.z < z;
    let below_count = u8::from(ba) + u8::from(bb) + u8::from(bc);
    if below_count == 0 || below_count == 3 {
        return None;
    }

    let lerp_xy = |u: Vec3, v: Vec3| -> Vec2 {
        let dz = f64::from(v.z) - f64::from(u.z);
        let t = if dz.abs() > 1e-12 {
            ((f64::from(z) - f64::from(u.z)) / dz).clamp(0.0, 1.0)
        } else {
            0.0
        };
        Vec2::new(
            (f64::from(u.x) + t * (f64::from(v.x) - f64::from(u.x))) as f32,
            (f64::from(u.y) + t * (f64::from(v.y) - f64::from(u.y))) as f32,
        )
    };

    // Cyclic order [v0, v1, v2] preserves outward normal.
    // 1 vertex below: emit p(v_below, v2) -> p(v_below, v1)
    // 1 vertex above: emit p(v_above, v1) -> p(v_above, v2)
    let (p, q) = if below_count == 1 {
        let (v0, v1, v2) = if ba {
            (a, b, c)
        } else if bb {
            (b, c, a)
        } else {
            (c, a, b)
        };
        (lerp_xy(v0, v2), lerp_xy(v0, v1))
    } else {
        let (v0, v1, v2) = if !ba {
            (a, b, c)
        } else if !bb {
            (b, c, a)
        } else {
            (c, a, b)
        };
        (lerp_xy(v0, v1), lerp_xy(v0, v2))
    };

    if (q - p).len_sq() < 1e-10 {
        return None;
    }
    Some((p, q))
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

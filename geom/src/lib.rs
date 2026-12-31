pub mod boolean;
pub mod clip;
pub mod mesh;
pub mod offset;
pub mod pack;
pub mod poly;
pub mod vec;

#[cfg(test)]
mod tests;

pub use boolean::{BoolOp, boolean, clean, union_all};
pub use clip::{ClippedLine, ThinSegment, clip_polyline, clip_segment, extract_thin_walls};
pub use mesh::{Mesh, MeshFormat, MeshStats};
pub use offset::offset_polyset;
pub use pack::{PackOptions, PackPlacement, arrange_on_plate, overlaps_p1s_exclusion_zone};
pub use poly::{Poly, PolySet, Pt, Ring, SCALE, chain_segments, polyset_area_mm2, polyset_bbox};
pub use vec::{Bounds, Mat4, P1S_BUILD_VOLUME, P1S_EXCLUDE_MAX, P1S_EXCLUDE_MIN, Vec2, Vec3};

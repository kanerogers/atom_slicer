use crate::boolean::{BoolOp, boolean};
use crate::clip::{clip_segment, extract_thin_walls};
use crate::mesh::{Mesh, MeshFormat};
use crate::offset::offset_polyset;
use crate::pack::{PackOptions, arrange_on_plate, overlaps_p1s_exclusion_zone};
use crate::poly::{
    Poly, PolySet, Pt, chain_segments, point_in_polyset, polyset_area_mm2, ring_area_mm2,
};
use crate::vec::{Vec2, Vec3};

fn rect_poly(x0: f64, y0: f64, x1: f64, y1: f64) -> Poly {
    Poly {
        outer: vec![
            Pt::from_mm(x0, y0),
            Pt::from_mm(x1, y0),
            Pt::from_mm(x1, y1),
            Pt::from_mm(x0, y1),
        ],
        holes: Vec::new(),
    }
}

fn rect_hole(x0: f64, y0: f64, x1: f64, y1: f64) -> Vec<Pt> {
    // CW hole
    vec![
        Pt::from_mm(x0, y0),
        Pt::from_mm(x0, y1),
        Pt::from_mm(x1, y1),
        Pt::from_mm(x1, y0),
    ]
}

fn unit_cube_mesh(scale: f32, offset: Vec3) -> Mesh {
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
    Mesh::from_triangles(&tris, MeshFormat::BinaryStl, None, 0).unwrap()
}

#[test]
fn boolean_union_intersection_difference_and_xor_have_exact_areas() {
    let a: PolySet = vec![rect_poly(0.0, 0.0, 10.0, 10.0)];
    let b: PolySet = vec![rect_poly(5.0, 0.0, 15.0, 10.0)];

    let u = boolean(&a, &b, BoolOp::Union);
    assert!(
        (polyset_area_mm2(&u) - 150.0).abs() < 0.05,
        "union={}",
        polyset_area_mm2(&u)
    );

    let i = boolean(&a, &b, BoolOp::Intersection);
    assert!(
        (polyset_area_mm2(&i) - 50.0).abs() < 0.05,
        "inter={}",
        polyset_area_mm2(&i)
    );

    let d = boolean(&a, &b, BoolOp::Difference);
    assert!(
        (polyset_area_mm2(&d) - 50.0).abs() < 0.05,
        "diff={}",
        polyset_area_mm2(&d)
    );

    let x = boolean(&a, &b, BoolOp::Xor);
    assert!(
        (polyset_area_mm2(&x) - 100.0).abs() < 0.05,
        "xor={}",
        polyset_area_mm2(&x)
    );
}

#[test]
fn boolean_difference_carves_interior_hole() {
    let outer: PolySet = vec![rect_poly(0.0, 0.0, 20.0, 20.0)];
    let inner: PolySet = vec![rect_poly(5.0, 5.0, 15.0, 15.0)];
    let ring = boolean(&outer, &inner, BoolOp::Difference);
    assert_eq!(ring.len(), 1);
    assert_eq!(ring[0].holes.len(), 1);
    assert!((polyset_area_mm2(&ring) - 300.0).abs() < 0.1);
    assert!(!point_in_polyset(Pt::from_mm(10.0, 10.0), &ring));
    assert!(point_in_polyset(Pt::from_mm(2.0, 2.0), &ring));
}

#[test]
fn offset_erodes_dilates_handles_holes_and_collapses_thin_walls() {
    // 20x20 square eroded by 2 mm -> 16x16 = 256 mm^2
    let sq: PolySet = vec![rect_poly(0.0, 0.0, 20.0, 20.0)];
    let eroded = offset_polyset(&sq, -2.0);
    assert_eq!(eroded.len(), 1);
    assert!(
        (polyset_area_mm2(&eroded) - 256.0).abs() < 0.5,
        "eroded={}",
        polyset_area_mm2(&eroded)
    );

    // 20x20 square dilated by 2 mm -> 20*20 + 4*20*2 + pi*4 = 572.57 mm^2
    let dilated = offset_polyset(&sq, 2.0);
    assert_eq!(dilated.len(), 1);
    let expected_dil = 400.0 + 160.0 + std::f64::consts::PI * 4.0;
    assert!(
        (polyset_area_mm2(&dilated) - expected_dil).abs() < 2.0,
        "dilated={} expected={}",
        polyset_area_mm2(&dilated),
        expected_dil
    );

    // Thin 0.6 mm bar eroded by 0.42 mm must collapse completely (no inverted bowtie!)
    let thin: PolySet = vec![rect_poly(0.0, 0.0, 20.0, 0.6)];
    let collapsed = offset_polyset(&thin, -0.42);
    assert!(
        collapsed.is_empty(),
        "expected thin bar to collapse, got {collapsed:?}"
    );

    // 20x20 square with 6x6 hole eroded by 1 mm -> outer 18x18 (324), hole 8x8 + rounded corners (~64 - 0.86)
    let with_hole: PolySet = vec![Poly {
        outer: rect_poly(0.0, 0.0, 20.0, 20.0).outer,
        holes: vec![rect_hole(7.0, 7.0, 13.0, 13.0)],
    }];
    let er_hole = offset_polyset(&with_hole, -1.0);
    assert_eq!(er_hole.len(), 1);
    assert_eq!(er_hole[0].holes.len(), 1);
    assert!(!point_in_polyset(Pt::from_mm(10.0, 10.0), &er_hole));
    assert!(
        (polyset_area_mm2(&er_hole) - (324.0 - (36.0 + 24.0 + std::f64::consts::PI))).abs() < 2.5,
        "er_hole={}",
        polyset_area_mm2(&er_hole)
    );
}

#[test]
fn offset_l_shape_handles_reflex_corner_cleanly() {
    // L-shape: [0,20]x[0,20] minus [10,20]x[10,20] -> area 300 mm^2
    let l: PolySet = vec![Poly {
        outer: vec![
            Pt::from_mm(0.0, 0.0),
            Pt::from_mm(20.0, 0.0),
            Pt::from_mm(20.0, 10.0),
            Pt::from_mm(10.0, 10.0),
            Pt::from_mm(10.0, 20.0),
            Pt::from_mm(0.0, 20.0),
        ],
        holes: Vec::new(),
    }];
    let eroded = offset_polyset(&l, -1.0);
    assert_eq!(eroded.len(), 1);
    // Expected: two arms of width 8 overlapping at 8x8 -> 18*8 + 10*8 + slight fillet at reflex corner
    let a = polyset_area_mm2(&eroded);
    assert!((220.0..226.0).contains(&a), "L eroded area={a}");
}

#[test]
fn mesh_slicing_produces_ccw_square_per_layer() {
    let cube = unit_cube_mesh(20.0, Vec3::new(100.0, 100.0, 0.0));
    let zs = vec![0.1, 5.0, 10.0, 19.9];
    let raw = cube.slice_z_cpu(&zs);
    for (i, segs) in raw.iter().enumerate() {
        let polys = chain_segments(segs, 0.01);
        assert_eq!(polys.len(), 1, "layer {i}");
        assert!(ring_area_mm2(&polys[0].outer) > 399.0);
        assert!(ring_area_mm2(&polys[0].outer) < 401.0);
    }
}

#[test]
fn clip_segment_splits_cleanly_across_hole() {
    let with_hole: PolySet = vec![Poly {
        outer: rect_poly(0.0, 0.0, 20.0, 20.0).outer,
        holes: vec![rect_hole(6.0, 6.0, 14.0, 14.0)],
    }];
    let clipped = clip_segment(Vec2::new(-5.0, 10.0), Vec2::new(25.0, 10.0), &with_hole);
    assert_eq!(clipped.len(), 2);
    assert!((clipped[0].a.x - 0.0).abs() < 0.05 && (clipped[0].b.x - 6.0).abs() < 0.05);
    assert!((clipped[1].a.x - 14.0).abs() < 0.05 && (clipped[1].b.x - 20.0).abs() < 0.05);
}

#[test]
fn thin_wall_extraction_recovers_narrow_feature() {
    let thin: PolySet = vec![rect_poly(0.0, 0.0, 20.0, 0.65)];
    let segs = extract_thin_walls(&thin, &Vec::new(), 0.25, 0.70);
    assert!(!segs.is_empty(), "expected thin wall centerline segments");
}

#[test]
fn plate_packing_avoids_p1s_exclusion_zone_and_overlaps() {
    let parts = vec![
        unit_cube_mesh(60.0, Vec3::ZERO),
        unit_cube_mesh(50.0, Vec3::ZERO),
        unit_cube_mesh(40.0, Vec3::ZERO),
        unit_cube_mesh(40.0, Vec3::ZERO),
    ];
    let placements = arrange_on_plate(&parts, PackOptions::default()).unwrap();
    assert_eq!(placements.len(), 4);
    for p in &placements {
        assert!(!overlaps_p1s_exclusion_zone(p.bounds, 0.0));
        assert!(p.bounds.min.z.abs() < 0.01);
        assert!(p.bounds.fits_within(crate::vec::P1S_BUILD_VOLUME));
    }
    for i in 0..placements.len() {
        for j in (i + 1)..placements.len() {
            let a = placements[i].bounds;
            let b = placements[j].bounds;
            let sep_x = a.max.x <= b.min.x + 0.01 || b.max.x <= a.min.x + 0.01;
            let sep_y = a.max.y <= b.min.y + 0.01 || b.max.y <= a.min.y + 0.01;
            assert!(sep_x || sep_y, "parts {i} and {j} overlap");
        }
    }
}

#[test]
fn offset_high_res_thin_annulus_never_produces_chords() {
    let n = 220usize;
    let cx = 128.0f64;
    let cy = 128.0f64;
    let r_out = 43.3f64;
    let r_in = 41.8f64;
    let outer: Vec<Pt> = (0..n)
        .map(|i| {
            let a = std::f64::consts::TAU * (i as f64) / (n as f64);
            Pt::from_mm(cx + r_out * a.cos(), cy + r_out * a.sin())
        })
        .collect();
    let hole: Vec<Pt> = (0..n)
        .rev()
        .map(|i| {
            let a = std::f64::consts::TAU * (i as f64) / (n as f64);
            Pt::from_mm(cx + r_in * a.cos(), cy + r_in * a.sin())
        })
        .collect();
    let annulus = vec![Poly {
        outer,
        holes: vec![hole],
    }];
    for &delta in &[-0.21, -0.645, 0.21] {
        let res = offset_polyset(&annulus, delta);
        assert_eq!(res.len(), 1, "delta={delta}: expected 1 annulus poly");
        assert_eq!(res[0].holes.len(), 1, "delta={delta}: expected 1 hole");
        for ring in std::iter::once(&res[0].outer).chain(res[0].holes.iter()) {
            let m = ring.len();
            for i in 0..m {
                let d_mm =
                    ((ring[i].dist_sq(ring[(i + 1) % m]) as f64).sqrt()) / crate::poly::SCALE;
                assert!(
                    d_mm < 5.0,
                    "delta={delta}: unexpected chord edge of {d_mm:.2} mm in offset ring (len={m})"
                );
            }
        }
    }
}

use super::*;
use crate::track::geom::height_at;
use crate::track::wasm::test_util::live as alive;

const NYC: (f64, f64) = (-73.985, 40.758);
const CUTS: [f64; 4] = [900.0, 3000.0, 5000.0, 6900.0];

fn api((lon, lat): (f64, f64)) -> TrackApi {
    let mut a = TrackApi::new(lon, lat, true);
    a.w = TrackWorld::new(Network::new(lon, lat, true));
    a.set_cash(1e9);
    a
}
fn base(a: &TrackApi, (lon, lat): (f64, f64)) -> (f64, f64) {
    let p = a.from_lonlat(lon, lat);
    (p[0], p[1])
}
/// Water where x (from `base`) lies between `x0` and `x1`.
fn water(a: &mut TrackApi, bx: f64, x0: f64, x1: f64) {
    a.w.net.set_water_mask(Box::new(move |x: f64, _y: f64| x > bx + x0 && x < bx + x1));
    a.w.reload();
}
/// Maximum height and lateral differences in ground metres along the old alignment.
fn moved(a: &TrackApi, pieces: &[crate::track::geom::Piece], vert: &[[f64; 2]], len: f64) -> (f64, f64) {
    let (mut worst, mut lateral) = (0.0f64, 0.0f64);
    let live = alive(a);
    let mut t = 0.0;
    while t <= len {
        let (x, y, _) = crate::track::geom::pos_at(pieces, t);
        let (q, (qs, gap)) = live.iter().copied().map(|q| (q, a.w.net.project(q, x, y))).min_by(|p, r| p.1 .1.total_cmp(&r.1 .1)).unwrap();
        worst = worst.max((height_at(a.w.net.edge_vert(q), qs) - height_at(vert, t)).abs());
        lateral = lateral.max(gap / a.w.net.k_at(y));
        t += 10.0;
    }
    (worst, lateral)
}

fn ramped_curve(origin: (f64, f64)) -> TrackApi {
    let mut a = api(origin);
    let (bx, by) = base(&a, origin);
    let scale = a.w.net.k_at(by) / a.w.net.k_at(base(&a, NYC).1);
    water(&mut a, bx, 7600.0 * scale, 10600.0 * scale);
    a.set_route_hsr(true);
    a.set_design_speed(320.0);
    let e = [0.0, 0.0, bx, by, 0.0, 0.0, 0.0, bx + 10000.0 * scale, by + 6000.0 * scale, 0.0];
    assert_eq!(a.add_route(&e, &[bx + 5000.0 * scale, by, 9000.0, 0.0], 2, false), 0, "{}", a.issues());
    a
}

/// Part of Edinburgh's Shore branch: a ramp from 619 to 819 m on one curve stored as four corners.
fn split_curve() -> TrackApi {
    let mut a = api((-3.165, 55.98));
    let e = [0.0, 0.0, -352350.572, 7543627.525, 0.0, 0.0, 0.0, -352895.808, 7545352.530, 1.0];
    let pis = [
        -352274.342, 7544003.642, 1044.224, 0.0,
        -352424.752, 7544724.461, 1044.128, 0.0,
        -352622.635, 7545027.008, 1044.085, 1.0,
        -352743.859, 7545208.530, 1044.061, 1.0,
    ];
    assert_eq!(a.add_route(&e, &pis, 2, false), 0, "{}", a.issues());
    a
}

#[test]
fn t6145_a_point_on_a_ramped_curve_moves_no_rail() {
    let far: Vec<Vec<f64>> = CUTS.iter().map(|&s| vec![s]).collect();
    let mut near: Vec<Vec<f64>> = [554.0, 570.0, 600.0, 612.0, 826.0, 840.0, 880.0].iter().map(|&s| vec![s]).collect();
    near.extend([vec![563.0, 612.0], vec![612.0, 563.0]]);
    let scenes = [("New York", ramped_curve(NYC), far.clone()), ("Tallinn", ramped_curve((24.75, 59.42)), far), ("Edinburgh", split_curve(), near)];
    for (name, mut a, cuts) in scenes {
        let p = alive(&a)[0];
        let pieces = a.w.net.edge_pieces(p).to_vec();
        let vert = a.w.net.edge_vert(p).to_vec();
        let len = a.w.net.edge_len[p as usize];
        assert_eq!(a.w.net.laid_ramps(p).len(), 1);
        for at in cuts {
            for &s in &at {
                let (x, y, _) = crate::track::geom::pos_at(&pieces, s);
                let q = alive(&a).into_iter().min_by(|&q, &r| a.w.net.project(q, x, y).1.total_cmp(&a.w.net.project(r, x, y).1)).unwrap();
                assert_eq!(a.add_point(q, x, y), 0, "{name} at {at:?}: {}", a.issues());
            }
            let (dh, gap) = moved(&a, &pieces, &vert, len);
            eprintln!("{name} at {at:?}: worst height={dh:.4} m, lateral={gap:.7} m");
            assert!(dh < 0.05, "{name} at {at:?}: the ramp moved ({dh} m of height)");
            assert!(gap < crate::track::invariants::RAIL_KEPT_M, "{name} at {at:?}: rail moved {gap} m");
            for _ in &at {
                assert_eq!(a.undo(), 0);
            }
        }
    }
}

/// R114: dragging a piece's end leaves its ramp over the same ground at its length, moves it over where the piece now
/// ends too near, shortens it where the whole piece is shorter, and is refused under the shortest ramp.
#[test]
fn t7959_a_reshape_leaves_a_ramp_on_the_ground() {
    let mut a = api(NYC);
    let (bx, by) = base(&a, NYC);
    let k = a.w.net.k_at(by);
    assert_eq!(a.add_route(&[0.0, 0.0, bx, by, 0.0, 0.0, 0.0, bx + 2000.0 * k, by, 1.0], &[], 2, false), 0, "{}", a.issues());
    let p = alive(&a)[0];
    let end = a.w.net.edge_b[p as usize];
    // its middle, m from the west end, and its length
    let ramp = |a: &TrackApi| {
        let r = a.w.net.laid_ramps(p)[0];
        let (x, _, _) = crate::track::geom::pos_at(a.w.net.edge_pieces(p), r.mid());
        [(x - bx) / k, r.span().1 - r.span().0]
    };
    for (to, want) in [(2600.0, [1000.0, 200.0]), (1050.0, [950.0, 200.0]), (150.0, [75.0, 150.0])] {
        assert_eq!(a.move_node(end, bx + to * k, by), 0, "to {to}: {}", a.issues());
        let got = ramp(&a);
        assert!(got.iter().zip(want).all(|(g, w)| (g - w).abs() < 0.05), "to {to}: middle and length {got:?}, wanted {want:?}");
        assert_eq!(a.undo(), 0);
    }
    assert_eq!(a.move_node(end, bx + 100.0 * k, by), 1);
    assert_eq!(a.issue_kinds(), "Geom:RampTooShort:120");
}

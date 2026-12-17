use super::*;
use crate::track::geom::height_at;
use crate::track::wasm::test_util::live as alive;

const NYC: (f64, f64) = (-73.985, 40.758);
const CUTS: [f64; 4] = [900.0, 3000.0, 5000.0, 6900.0];

fn api((lon, lat): (f64, f64)) -> TrackApi {
    let mut a = TrackApi::new(lon, lat, true);
    a.w = TrackWorld::new(Network::new_in(FrameKind::Merc, lon, lat, true));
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

#[test]
fn t6145_a_point_on_a_ramped_curve_moves_no_rail() {
    for origin in [NYC, (24.75, 59.42)] {
        let mut a = ramped_curve(origin);
        let p = alive(&a)[0];
        let pieces = a.w.net.edge_pieces(p).to_vec();
        let vert = a.w.net.edge_vert(p).to_vec();
        let len = a.w.net.edge_len[p as usize];
        assert_eq!(crate::track::geom::profile_ramps(&vert).len(), 1);
        for s in CUTS {
            let (x, y, _) = crate::track::geom::pos_at(&pieces, s);
            assert_eq!(a.add_point(p, x, y), 0, "{origin:?} at {s}: {}", a.issues());
            let (dh, gap) = moved(&a, &pieces, &vert, len);
            eprintln!("lat={} s={s} worst lateral={gap:.7} m", origin.1);
            assert!(dh < 0.05, "{origin:?} at {s}: the ramp moved ({dh} m of height)");
            assert!(gap < crate::track::invariants::RAIL_KEPT_M, "{origin:?} at {s}: rail moved {gap} m");
            assert_eq!(a.undo(), 0);
        }
    }
}

//! T-4112: a station placed on a blueprint piece that ramps over water, away from the ramp, leaves the ramp where
//! it was (a cut inside a wide curve gave the curve's PI, which held the ramp, a new middle, and the ramp slid onto the
//! water: "track at ground level can't cross water" for a station kilometres away).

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

/// Her case, rebuilt: high speed track drawn at 320 km/h through a wide curve onto a bridge, the ramp held by the
/// curve's PI. A station anywhere on the curve, kilometres from the ramp, is placed and the ramp stays; on the ramp
/// it is refused for the platform. A tram stop standing on water at ground level is still refused for that.
#[test]
fn t4112_a_station_far_from_a_ramp_leaves_it_where_it_was() {
    let mut a = ramped_curve(NYC);
    let p = alive(&a)[0];
    let (pieces, vert, len) = (a.w.net.edge_pieces(p).to_vec(), a.w.net.edge_vert(p).to_vec(), a.w.net.edge_len[p as usize]);
    let ramps = crate::track::geom::profile_ramps(&vert);
    assert_eq!(ramps.len(), 1, "{ramps:?}");
    for s in CUTS {
        let (x, y, _) = crate::track::geom::pos_at(&pieces, s);
        assert_eq!(a.add_station(2, p, x, y, 400, "S".into()), 0, "at {s}: {}", a.issues());
        let (dh, _) = moved(&a, &pieces, &vert, len);
        assert!(dh < 0.05, "at {s}: the ramp moved ({dh} m of height)");
        assert_eq!(a.undo(), 0);
    }
    let mid = (ramps[0][0] + ramps[0][1]) / 2.0;
    let (x, y, _) = crate::track::geom::pos_at(&pieces, mid);
    assert_ne!(a.add_station(2, p, x, y, 400, "S".into()), 0);
    assert_eq!(a.issue_kinds(), "PlatformNotLevel");

    let mut t = TrackApi::new(NYC.0, NYC.1, true);
    t.set_cash(1e9);
    let (bx, by) = base(&t, NYC);
    water(&mut t, bx, 1000.0, 1500.0);
    t.set_route_kind(2);
    assert_eq!(t.add_route(&[0.0, 0.0, bx, by, 0.0, 0.0, 0.0, bx + 3000.0, by, 0.0], &[], 2, false), 0, "{}", t.issues());
    let q = alive(&t)[0];
    let (x, y, _) = crate::track::geom::pos_at(t.w.net.edge_pieces(q), 1250.0);
    assert_ne!(t.add_station(2, q, x, y, 60, "S".into()), 0);
    assert_eq!(t.issue_kinds(), "StationGroundOverWater");
}

/// T-4754: street tram track skips the water check on its edge, so a station on it is refused over water at any height
/// nearer the ground than a whole level, 0.4 and 0.6 too, and passes at level 1.
#[test]
fn t4754_a_station_at_a_fraction_over_water_is_refused() {
    for (level, refused) in [(0.0, true), (0.4, true), (0.6, true), (-0.6, true), (1.0, false)] {
        let mut t = TrackApi::new(NYC.0, NYC.1, true);
        t.set_cash(1e9);
        let (bx, by) = base(&t, NYC);
        water(&mut t, bx, 1000.0, 1500.0);
        t.set_route_kind(2);
        assert_eq!(t.add_route(&[0.0, 0.0, bx, by, level, 0.0, 0.0, bx + 3000.0, by, level], &[], 2, false), 0, "at {level}: {}", t.issues());
        let q = alive(&t)[0];
        let (x, y, _) = crate::track::geom::pos_at(t.w.net.edge_pieces(q), 1250.0);
        let code = t.add_station(2, q, x, y, 60, "S".into());
        assert_eq!(code != 0, refused, "at {level}: {}", t.issues());
        if refused {
            assert_eq!(t.issue_kinds(), "StationGroundOverWater", "at {level}");
        }
    }
}

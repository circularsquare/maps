use super::*;
use crate::track::geom::height_at;
use crate::track::wasm::test_util::api_bare as api;

fn base(a: &TrackApi) -> (f64, f64) {
    let p = a.from_lonlat(-73.985, 40.758);
    (p[0], p[1])
}
fn ends(a: &TrackApi, from: (f64, f64), to: (f64, f64), level: i8) -> [f64; 10] {
    let (bx, by) = base(a);
    let l = level as f64;
    [0.0, 0.0, bx + from.0, by + from.1, l, 0.0, 0.0, bx + to.0, by + to.1, l]
}
fn alive(a: &TrackApi) -> Vec<u32> {
    (0..a.w.net.edge_count() as u32).filter(|&e| a.w.net.edge_ok(e)).collect()
}
fn flats(a: &TrackApi) -> usize {
    a.w.net.crossings.iter().filter(|c| matches!(c.kind, CrossKind::Flat(_))).count()
}
fn cost(a: &TrackApi) -> f64 {
    alive(a).iter().map(|&e| a.w.net.edge_cost[e as usize]).sum()
}
/// The lowest and highest heights along the edges added after `before`.
fn span(a: &TrackApi, before: &[u32]) -> (f64, f64) {
    let (mut lo, mut hi) = (f64::MAX, f64::MIN);
    for e in alive(a).into_iter().filter(|e| !before.contains(e)) {
        let (v, len) = (a.w.net.edge_vert(e), a.w.net.edge_len[e as usize]);
        let mut s = 0.0;
        while s <= len {
            let h = height_at(v, s);
            (lo, hi) = (lo.min(h), hi.max(h));
            s += 5.0;
        }
    }
    (lo, hi)
}
/// A line across x = 1500 at ground, then a route along y = 0 at the same level, drawn with the
/// switch `on`: the heights the route reaches, the flat crossings, and the preview's price against
/// the built one.
fn cross(kind: u8, on: bool, tracks: u8, blocked: bool) -> ((f64, f64), usize, f64, f64) {
    let mut a = api();
    assert_eq!(a.add_route(&ends(&a, (1500.0, -1500.0), (1500.0, 1500.0), 0), &[], 2, false), 0, "{}", a.issue_kinds());
    if blocked {
        assert_eq!(a.add_route(&ends(&a, (1520.0, -1500.0), (1520.0, 1500.0), 1), &[], 2, false), 0, "{}", a.issue_kinds());
    }
    a.set_route_kind(kind);
    let before = alive(&a);
    let c0 = cost(&a);
    a.set_route_ramp(on);
    let e = ends(&a, (0.0, 0.0), (3000.0, 0.0), 0);
    let pv = a.preview_route(&e, &[], tracks, false);
    assert_eq!(pv[0], 1.0, "{}", a.issue_kinds());
    assert_eq!(a.add_route(&e, &[], tracks, false), 0, "{}", a.issue_kinds());
    (span(&a, &before), flats(&a), pv[1], cost(&a) - c0)
}

#[test]
fn at_grade_the_route_ramps_over_and_off_it_crosses_flat() {
    let ((lo, hi), n, pv, built) = cross(0, true, 2, false);
    assert_eq!((lo, hi, n), (0.0, LEVEL_H, 0));
    assert!((pv - built).abs() < 1e-6, "preview {pv} built {built}");
    let ((lo, hi), n, _, _) = cross(0, false, 2, false);
    assert_eq!((lo, hi, n), (0.0, 0.0, 1));
    // quad: both pairs go over
    let ((lo, hi), n, pv, built) = cross(0, true, 4, false);
    assert_eq!((lo, hi, n), (0.0, LEVEL_H, 0));
    assert!((pv - built).abs() < 1e-6, "preview {pv} built {built}");

    // T-7912: a new end with no room for the ramp back stays a level further from the ground; an end
    // on existing track does not, nor does street tram track.
    // a line across x = 500 at `level`, with a 200 m platform on it where the route crosses
    let crossed = |level: i8| {
        let mut a = api();
        assert_eq!(a.add_route(&ends(&a, (500.0, -600.0), (500.0, 600.0), level), &[], 2, false), 0, "{}", a.issue_kinds());
        if level != 0 {
            let (bx, by) = base(&a);
            let line = alive(&a)[0];
            assert_eq!(a.add_station(0, line, bx + 500.0, by, 200, "Over".into()), 0, "{}", a.issues());
        }
        a.set_route_ramp(true);
        a
    };
    for level in [1i8, -1] {
        let mut a = crossed(level);
        let before = alive(&a);
        let e = ends(&a, (0.0, 0.0), (560.0, 0.0), level);
        assert_eq!(a.add_route(&e, &[], 2, false), 0, "{}", a.issue_kinds());
        let (own, far) = (level as f64 * LEVEL_H, 2.0 * level as f64 * LEVEL_H);
        assert_eq!((span(&a, &before), flats(&a)), ((own.min(far), own.max(far)), 0));
        let end = a.from_lonlat(-73.985, 40.758)[0] + 560.0;
        let m = (0..a.w.net.node_count()).find(|&m| a.w.net.node_ok(m as u32) && (a.w.net.node_x[m] - end).abs() < 1.0).unwrap();
        assert_eq!(a.w.net.node_level[m], Lv::of(2 * level));

        // onto existing track at the level there: the ramp back has to fit
        let mut b = crossed(level);
        assert_eq!(b.add_route(&ends(&b, (560.0, 0.0), (1500.0, 0.0), level), &[], 2, false), 0, "{}", b.issue_kinds());
        let end = b.from_lonlat(-73.985, 40.758)[0] + 560.0;
        let m = (0..b.w.net.node_count()).find(|&m| b.w.net.node_ok(m as u32) && (b.w.net.node_x[m] - end).abs() < 1.0).unwrap();
        let mut e = ends(&b, (0.0, 0.0), (560.0, 0.0), level);
        (e[5], e[6]) = (1.0, m as f64);
        assert_ne!(b.add_route(&e, &[], 2, false), 0);
    }
    let mut a = crossed(0);
    a.set_route_kind(TrackKind::StreetTram as u8);
    let before = alive(&a);
    let e = ends(&a, (0.0, 0.0), (560.0, 0.0), 0);
    assert_eq!(a.add_route(&e, &[], 2, false), 0, "{}", a.issue_kinds());
    assert_eq!(span(&a, &before), (0.0, 0.0));
}

#[test]
fn t4484_monorail_ramps_over_rail_and_never_under() {
    let (span, n, _, _) = cross(5, true, 2, false);
    assert_eq!((span, n), ((0.0, LEVEL_H), 0));
    let (span, n, _, _) = cross(5, false, 2, false);
    assert_eq!((span, n), ((0.0, 0.0), 1));
    let (span, n, _, _) = cross(0, true, 2, true);
    assert_eq!((span, n), ((-LEVEL_H, 0.0), 0));
    let (span, n, _, _) = cross(5, true, 2, true);
    assert_eq!((span, n), ((0.0, 0.0), 1));
}

fn ends_lv(a: &TrackApi, from: (f64, f64), l0: f64, to: (f64, f64), l1: f64) -> [f64; 10] {
    let (bx, by) = base(a);
    [0.0, 0.0, bx + from.0, by + from.1, l0, 0.0, 0.0, bx + to.0, by + to.1, l1]
}

/// T-5118 (18E): "Ramp over track you cross" clears T-4754 fractional-level track within `LEVEL_H`
/// (both in the preferred direction and when that side is still within `LEVEL_H` and it must take the other).
#[test]
fn t5118_18e_ramps_over_fractional_level() {
    let mut a = api();
    assert_eq!(a.add_route(&ends_lv(&a, (1500.0, -1500.0), -1.6, (1500.0, 1500.0), -1.6), &[], 2, false), 0, "{}", a.issue_kinds());
    let before = alive(&a);
    a.set_route_ramp(true);
    let e = ends_lv(&a, (0.0, 0.0), -2.0, (3000.0, 0.0), -2.0);
    let pv = a.preview_route(&e, &[], 2, false);
    assert_eq!(pv[0], 1.0, "{}", a.issue_kinds());
    assert_eq!(a.add_route(&e, &[], 2, false), 0, "{}", a.issue_kinds());
    assert_eq!((span(&a, &before), flats(&a)), ((-3.0 * LEVEL_H, -2.0 * LEVEL_H), 0));

    // -2.4 is below -2.0: going down to -3.0 leaves only 0.6 levels, so it must go up to -1.0
    let mut b = api();
    assert_eq!(b.add_route(&ends_lv(&b, (1500.0, -1500.0), -2.4, (1500.0, 1500.0), -2.4), &[], 2, false), 0, "{}", b.issue_kinds());
    let before = alive(&b);
    b.set_route_ramp(true);
    let e = ends_lv(&b, (0.0, 0.0), -2.0, (3000.0, 0.0), -2.0);
    assert_eq!(b.add_route(&e, &[], 2, false), 0, "{}", b.issue_kinds());
    assert_eq!((span(&b, &before), flats(&b)), ((-2.0 * LEVEL_H, -1.0 * LEVEL_H), 0));
}

/// T-5118 (18F): "Ramp over track you cross" clears a crossed track on a ramp, and a 2-vertex route
/// whose ends are 1 level apart ramps before a crossing on its flat portion.
#[test]
fn t5118_18f_ramps_over_crossed_ramp() {
    let mut a = api();
    assert_eq!(a.add_route(&ends_lv(&a, (1500.0, -1500.0), -2.0, (1500.0, 1500.0), -1.0), &[], 2, false), 0, "{}", a.issue_kinds());
    let before = alive(&a);
    a.set_route_ramp(true);
    let e = ends_lv(&a, (0.0, 0.0), -2.0, (3000.0, 0.0), -2.0);
    let pv = a.preview_route(&e, &[], 2, false);
    assert_eq!(pv[0], 1.0, "{}", a.issue_kinds());
    assert_eq!(a.add_route(&e, &[], 2, false), 0, "{}", a.issue_kinds());
    assert_eq!((span(&a, &before), flats(&a)), ((-3.0 * LEVEL_H, -2.0 * LEVEL_H), 0));

    // crossing the same -2 -> -1 ramp (at -1.5) from -1.0: down to -2.0 only gives 0.5 levels, so it goes up to 0
    let mut b = api();
    assert_eq!(b.add_route(&ends_lv(&b, (1500.0, -1500.0), -2.0, (1500.0, 1500.0), -1.0), &[], 2, false), 0, "{}", b.issue_kinds());
    let before = alive(&b);
    b.set_route_ramp(true);
    let e = ends_lv(&b, (0.0, 0.0), -1.0, (3000.0, 0.0), -1.0);
    assert_eq!(b.add_route(&e, &[], 2, false), 0, "{}", b.issue_kinds());
    assert_eq!((span(&b, &before), flats(&b)), ((-1.0 * LEVEL_H, 0.0), 0));

    // 2-vertex route from level 0 to level 1 crossing a level-0 track on its flat level-0 half
    let mut c = api();
    assert_eq!(c.add_route(&ends(&c, (600.0, -1500.0), (600.0, 1500.0), 0), &[], 2, false), 0, "{}", c.issue_kinds());
    let before = alive(&c);
    c.set_route_ramp(true);
    let e = ends_lv(&c, (0.0, 0.0), 0.0, (3000.0, 0.0), 1.0);
    assert_eq!(c.add_route(&e, &[], 2, false), 0, "{}", c.issue_kinds());
    assert_eq!((span(&c, &before), flats(&c)), ((0.0, LEVEL_H), 0));
}

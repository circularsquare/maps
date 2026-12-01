use super::*;
use crate::track::geom::height_at;
use crate::track::tests::{edge, node, world};

fn api() -> TrackApi {
    TrackApi::new(-73.985, 40.758, true)
}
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
/// A line across x = 1500 at `level`, then a route along y = 0 at the same level, drawn with the
/// switch `on`: the heights the route reaches, the flat crossings, and the preview's price against
/// the built one.
fn cross(level: i8, on: bool, from: f64, tracks: u8) -> ((f64, f64), usize, f64, f64) {
    let mut a = api();
    assert_eq!(a.add_route(&ends(&a, (1500.0, -1500.0), (1500.0, 1500.0), level), &[], 2, false), 0, "{}", a.issue_kinds());
    let before = alive(&a);
    let c0 = cost(&a);
    a.set_route_ramp(on);
    let e = ends(&a, (from, 0.0), (3000.0, 0.0), level);
    let pv = a.preview_route(&e, &[], tracks, false);
    assert_eq!(pv[0], 1.0, "{}", a.issue_kinds());
    assert_eq!(a.add_route(&e, &[], tracks, false), 0, "{}", a.issue_kinds());
    (span(&a, &before), flats(&a), pv[1], cost(&a) - c0)
}

#[test]
fn at_grade_the_route_ramps_over_and_off_it_crosses_flat() {
    let ((lo, hi), n, pv, built) = cross(0, true, 0.0, 2);
    assert_eq!((lo, hi, n), (0.0, LEVEL_H, 0));
    assert!((pv - built).abs() < 1e-6, "preview {pv} built {built}");
    let ((lo, hi), n, _, _) = cross(0, false, 0.0, 2);
    assert_eq!((lo, hi, n), (0.0, 0.0, 1));
    // quad: both pairs go over
    let ((lo, hi), n, pv, built) = cross(0, true, 0.0, 4);
    assert_eq!((lo, hi, n), (0.0, LEVEL_H, 0));
    assert!((pv - built).abs() < 1e-6, "preview {pv} built {built}");
}

#[test]
fn below_ground_the_route_ramps_under() {
    let ((lo, hi), n, pv, built) = cross(-1, true, 0.0, 2);
    assert_eq!((lo, hi, n), (-2.0 * LEVEL_H, -LEVEL_H, 0));
    assert!((pv - built).abs() < 1e-6);
    let ((lo, hi), n, _, _) = cross(1, true, 0.0, 2);
    assert_eq!((lo, hi, n), (LEVEL_H, 2.0 * LEVEL_H, 0));
    // at the top level the game offers there is no way up, so it goes under
    let ((lo, hi), n, _, _) = cross(3, true, 0.0, 2);
    assert_eq!((lo, hi, n), (2.0 * LEVEL_H, 3.0 * LEVEL_H, 0));
}

/// T-3691: with the app's setting for -5 to +5 on, a route at +3 ramps up to +4 and one at +5 under; track at
/// the outer levels is built, priced by its level and comes back from a save with the setting off.
#[test]
fn levels_past_three_with_the_setting() {
    let mut a = api();
    a.set_level_reach(5);
    assert_eq!(a.add_route(&ends(&a, (1500.0, -1500.0), (1500.0, 1500.0), 3), &[], 2, false), 0, "{}", a.issue_kinds());
    let before = alive(&a);
    a.set_route_ramp(true);
    assert_eq!(a.add_route(&ends(&a, (0.0, 0.0), (3000.0, 0.0), 3), &[], 2, false), 0, "{}", a.issue_kinds());
    assert_eq!(span(&a, &before), (3.0 * LEVEL_H, 4.0 * LEVEL_H));
    let mut b = api();
    b.set_level_reach(5);
    b.set_route_ramp(true);
    assert_eq!(b.add_route(&ends(&b, (1500.0, -1500.0), (1500.0, 1500.0), 5), &[], 2, false), 0, "{}", b.issue_kinds());
    let before = alive(&b);
    assert_eq!(b.add_route(&ends(&b, (0.0, 0.0), (3000.0, 0.0), 5), &[], 2, false), 0, "{}", b.issue_kinds());
    assert_eq!(span(&b, &before), (4.0 * LEVEL_H, 5.0 * LEVEL_H));
    // with the setting off, track already at +5 still ramps toward the ground
    b.set_level_reach(BASE_REACH);
    let before = alive(&b);
    assert_eq!(b.add_route(&ends(&b, (0.0, 600.0), (3000.0, 600.0), 5), &[], 2, false), 0, "{}", b.issue_kinds());
    assert_eq!(span(&b, &before), (4.0 * LEVEL_H, 5.0 * LEVEL_H));
    // -5 and +5 at their prices (US$210M and 225M a km), saved and loaded where the setting is off
    let mut c = api();
    assert_eq!(c.add_route(&ends(&c, (0.0, 5000.0), (1000.0, 5000.0), -5), &[], 2, false), 0, "{}", c.issue_kinds());
    assert_eq!(c.add_route(&ends(&c, (0.0, 7000.0), (1000.0, 7000.0), 5), &[], 2, false), 0, "{}", c.issue_kinds());
    let mut got: Vec<f64> = alive(&c).iter().map(|&e| (c.w.net.edge_cost[e as usize] / c.w.net.edge_len[e as usize] * 1000.0 * 10.0).round() / 10.0).collect();
    got.sort_by(f64::total_cmp);
    assert_eq!(got, vec![210.0, 225.0]);
    let bytes = c.save();
    let mut d = api();
    assert!(d.load(&bytes));
    let mut lv: Vec<i8> = (0..d.w.net.node_count()).filter(|&i| d.w.net.node_alive[i]).map(|i| d.w.net.node_level[i].whole()).collect();
    lv.sort();
    assert_eq!(lv, vec![-5, -5, 5, 5]);
    assert_eq!(d.save(), bytes);
}

/// T-4711: with Any level a route at +5 ramps up to +6 over another; track at -12 and +12 is built, priced by the
/// tables carried on (US$420M and 487.5M a km), and comes back from a save as it was; past +30 is refused.
#[test]
fn any_level() {
    let mut a = api();
    a.set_level_reach(MAX_LEVEL);
    a.set_route_ramp(true);
    assert_eq!(a.add_route(&ends(&a, (1500.0, -1500.0), (1500.0, 1500.0), 5), &[], 2, false), 0, "{}", a.issue_kinds());
    let before = alive(&a);
    assert_eq!(a.add_route(&ends(&a, (0.0, 0.0), (3000.0, 0.0), 5), &[], 2, false), 0, "{}", a.issue_kinds());
    assert_eq!(span(&a, &before), (5.0 * LEVEL_H, 6.0 * LEVEL_H));
    let mut c = api();
    assert_eq!(c.add_route(&ends(&c, (0.0, 5000.0), (1000.0, 5000.0), -12), &[], 2, false), 0, "{}", c.issue_kinds());
    assert_eq!(c.add_route(&ends(&c, (0.0, 7000.0), (1000.0, 7000.0), 12), &[], 2, false), 0, "{}", c.issue_kinds());
    let mut got: Vec<f64> = alive(&c).iter().map(|&e| (c.w.net.edge_cost[e as usize] / c.w.net.edge_len[e as usize] * 1000.0 * 10.0).round() / 10.0).collect();
    got.sort_by(f64::total_cmp);
    assert_eq!(got, vec![420.0, 487.5]);
    let bytes = c.save();
    let mut d = api();
    assert!(d.load(&bytes));
    let mut lv: Vec<i8> = (0..d.w.net.node_count()).filter(|&i| d.w.net.node_alive[i]).map(|i| d.w.net.node_level[i].whole()).collect();
    lv.sort();
    assert_eq!(lv, vec![-12, -12, 12, 12]);
    assert_ne!(c.add_route(&ends(&c, (0.0, 9000.0), (1000.0, 9000.0), MAX_LEVEL + 1), &[], 2, false), 0);
}

#[test]
fn without_room_for_a_ramp() {
    // T-2414: a new start with no room for the ramp up stays up and goes over
    let ((lo, hi), n, _, _) = cross(0, true, 1350.0, 2);
    assert_eq!((lo, hi, n), (0.0, LEVEL_H, 0));
    // from a track end there, it crosses flat
    let mut a = api();
    assert_eq!(a.add_route(&ends(&a, (1500.0, -1500.0), (1500.0, 1500.0), 0), &[], 2, false), 0);
    assert_eq!(a.add_route(&ends(&a, (0.0, 0.0), (1350.0, 0.0), 0), &[], 2, false), 0);
    let before = alive(&a);
    a.set_route_ramp(true);
    let (bx, by) = base(&a);
    let n = (0..a.w.net.node_count() as u32).find(|&n| a.w.net.node_ok(n) && (a.w.net.node_x[n as usize] - bx - 1350.0).abs() < 1.0).unwrap();
    assert_eq!(a.add_route(&[1.0, n as f64, 0.0, 0.0, 0.0, 0.0, 0.0, bx + 3000.0, by, 0.0], &[], 2, false), 0, "{}", a.issue_kinds());
    assert_eq!((span(&a, &before), flats(&a)), ((0.0, 0.0), 1));
}

#[test]
fn a_flat_crossing_on_the_way_up_sends_it_under() {
    let mut a = api();
    assert_eq!(a.add_route(&ends(&a, (1500.0, -1500.0), (1500.0, 1500.0), 0), &[], 2, false), 0);
    assert_eq!(a.add_route(&ends(&a, (1620.0, -1500.0), (1620.0, 1500.0), 1), &[], 2, false), 0, "{}", a.issue_kinds());
    let before = alive(&a);
    a.set_route_ramp(true);
    assert_eq!(a.add_route(&ends(&a, (0.0, 0.0), (3000.0, 0.0), 0), &[], 2, false), 0, "{}", a.issue_kinds());
    let (lo, hi) = span(&a, &before);
    assert_eq!((lo, hi, flats(&a)), (-LEVEL_H, 0.0, 0));
}

/// T-1917: two plain pieces at 0 / 1 / 1 levels along a line (nodes at `xs`), built, a ramp
/// between the first two; the edges and the api.
fn rising(xs: [f64; 3], levels: [i8; 3]) -> (TrackApi, [u32; 2]) {
    let mut w = world();
    let n: Vec<u32> = (0..3).map(|i| node(&mut w, xs[i], 0.0, levels[i])).collect();
    let e = [edge(&mut w, n[0], n[1], &[], levels[0]).unwrap(), edge(&mut w, n[1], n[2], &[], levels[1]).unwrap()];
    let mut a = TrackApi::new(-73.985, 40.758, true);
    a.w = w;
    (a, e)
}

#[test]
fn pieces_join_only_where_no_ramp_moves() {
    // a 160 m leg up one level (the least a ramp takes) is all ramp; joined to flat track beyond, the
    // ramp would have the room for its 200 m and move
    let (a, e) = rising([0.0, 160.0, 1160.0], [0, 1, 1]);
    let h = |a: &TrackApi, e: u32, s: f64| height_at(a.w.net.edge_vert(e), s);
    assert!((h(&a, e[0], 80.0) - LEVEL_H / 2.0).abs() < 1e-6, "the ramp is the whole leg");
    assert!(a.unjoin_near(e[1], 500.0, 1000.0).is_none(), "joined from the flat piece");
    assert!(a.unjoin_near(e[0], 80.0, 1000.0).is_none(), "joined from the rising piece");
    // with room for its ramp where it is, the pieces join and every height stays
    let (mut a, e) = rising([0.0, 1000.0, 2000.0], [0, 1, 1]);
    let was: Vec<f64> = [100.0, 450.0, 500.0, 550.0, 900.0].iter().map(|&s| h(&a, e[0], s)).collect();
    let (ops, s) = a.unjoin_near(e[1], 500.0, 1000.0).expect("the pieces join");
    assert_eq!(s, 1500.0);
    a.w.apply(Op::Batch(ops)).unwrap();
    let joined = alive(&a);
    assert_eq!(joined.len(), 1);
    let now: Vec<f64> = [100.0, 450.0, 500.0, 550.0, 900.0].iter().map(|&s| h(&a, joined[0], s)).collect();
    assert_eq!(was, now);
    // flat pieces join as before
    let (a, e) = rising([0.0, 160.0, 1160.0], [0, 0, 0]);
    assert!(a.unjoin_near(e[1], 500.0, 1000.0).is_some());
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

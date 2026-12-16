//! T-3122: a loop line stops at every pass of a station it stops at (`every_pass`), and which way each
//! stop is served (`line_stop_ways`). T-3140: a click never turns a line round a loop; the right click
//! (`turn_end`) does. T-3141: a one-way circle with one branch ends there (`Network::branch_end`).

use super::*;
use crate::track::tests::{edge, node, ring_fixture, station, terminals_at_dead_ends, world};
use crate::track::wasm::test_util::ones_at;

fn api(w: TrackWorld) -> TrackApi {
    let mut a = crate::track::wasm::test_util::api_rich();
    a.w = w;
    a
}

/// Build the turnbacks the last edit laid as blueprints: a line on part-built track runs (and reads) only the stretch
/// that is built.
fn build(a: &mut TrackApi) {
    let _ = a.construct_all();
}

/// A stem A - B - M - J along x and a loop at J through K, as `turn_tests::teardrop`; with `west`, a
/// loop at Jw past A too, through X, a station when `x_stop`. `[a, b, m, k, x]` (`x` the loop's node).
fn barbell(west: bool, x_stop: bool) -> (TrackWorld, [u32; 5]) {
    let mut w = world();
    let a = node(&mut w, -4000.0, 0.0, 0);
    let b = node(&mut w, -2000.0, 0.0, 0);
    let m = node(&mut w, 0.0, 0.0, 0);
    let j = node(&mut w, 250.0, 0.0, 0);
    let k = node(&mut w, 500.0, 180.0, 0);
    edge(&mut w, a, b, &[], 0).unwrap();
    edge(&mut w, b, m, &[], 0).unwrap();
    edge(&mut w, m, j, &[], 0).unwrap();
    edge(&mut w, j, k, &[(300.0, 0.0)], 0).unwrap();
    edge(&mut w, k, j, &[(700.0, 360.0), (875.0, -180.0), (350.0, 0.0)], 0).unwrap();
    let mut x = u32::MAX;
    if west {
        let jw = node(&mut w, -4250.0, 0.0, 0);
        x = node(&mut w, -4500.0, 180.0, 0);
        edge(&mut w, jw, a, &[], 0).unwrap();
        edge(&mut w, jw, x, &[(-4300.0, 0.0)], 0).unwrap();
        edge(&mut w, x, jw, &[(-4700.0, 360.0), (-4875.0, -180.0), (-4350.0, 0.0)], 0).unwrap();
        if x_stop {
            station(&mut w, x, 200);
        }
    }
    for n in [a, b, m, k] {
        station(&mut w, n, 200);
    }
    terminals_at_dead_ends(&mut w);
    (w, [a, b, m, k, x])
}

/// A new line from clicks on `order`, each as the line tool sends it.
fn clicked(a: &mut TrackApi, order: &[u32]) -> u32 {
    let id = a.new_line_id();
    assert_eq!(a.set_line_with_trains(id, &order[..1], 6, 4, 2, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
    for &s in &order[1..] {
        assert_eq!(a.add_stop(id, s), 0, "{}", a.issues());
    }
    build(a);
    id
}

/// How many times the line stops at `s` in a lap or a run.
fn visits(a: &TrackApi, id: u32, s: u32) -> usize {
    let st = a.w.net.line_stops(id);
    let c = if closed(st) { &st[..st.len() - 1] } else { st };
    c.iter().filter(|&&x| x == s).count()
}

fn one_way_at(a: &TrackApi, id: u32) -> Vec<u32> {
    let mut v: Vec<u32> = a.line_stop_ways(id).chunks_exact(2).map(|c| c[0] as u32).collect();
    v.sort_unstable();
    v
}

fn turn_one_way(a: &mut TrackApi, id: u32) {
    turn_all(a, id);
    assert_eq!(a.set_line_one_way(id, true), 0, "{}", a.issues());
}

/// Right clicks on every end the line offers to turn round a loop (`turn_end`), first offered first.
fn turn_all(a: &mut TrackApi, id: u32) {
    for _ in 0..2 {
        let Some(t) = turn_offers(&a.w.net, id).into_iter().next() else { return };
        assert_eq!(a.turn_end(id, t.branch), 0, "{}", a.issues());
        build(a);
    }
}

#[test]
fn a_click_never_turns_a_line_round_a_loop() {
    // T-3140: stations clicked once each, ends on loops included, make an open line run both ways
    let (w, [a0, b, m, k, x]) = barbell(true, true);
    let mut a = api(w);
    for order in [[x, a0, b, m, k], [k, m, b, a0, x], [k, x, a0, b, m], [b, m, k, a0, x]] {
        let id = clicked(&mut a, &order);
        let st = a.w.net.line_stops(id);
        assert_eq!((a.line_loop(id), a.line_one_way(id)), (0, false), "{order:?}: {st:?}");
        assert_eq!(st.len(), 5, "{order:?}: every station once, {st:?}");
        assert!(one_way_at(&a, id).is_empty());
        assert_eq!(a.remove_line(id), 0);
    }
}

#[test]
fn a_barbell_turned_at_both_ends_runs_round_both_loops_stopping_at_every_pass() {
    let (w, [a0, b, m, k, x]) = barbell(true, true);
    let mut a = api(w);
    let mut want = vec![k, x];
    want.sort_unstable();
    let check = |a: &mut TrackApi, id: u32, what: &str| {
        a.settle_owed();
        assert_eq!((a.line_loop(id), a.line_one_way(id)), (1, true), "{what}: {:?}", a.w.net.line_stops(id));
        assert!(a.line_reversals(id).is_empty());
        for s in [a0, b, m] {
            assert_eq!(visits(a, id, s), 2, "{what}: the stem both ways, {:?}", a.w.net.line_stops(id));
        }
        assert_eq!((visits(a, id, k), visits(a, id, x)), (1, 1));
        assert_eq!(one_way_at(a, id), want, "{what}: the loops' stops one way, the stem's both");
    };
    // clicked in any order, then both ends right clicked
    for order in [[x, a0, b, m, k], [k, m, b, a0, x], [k, x, a0, b, m], [b, m, k, a0, x]] {
        let id = clicked(&mut a, &order);
        turn_one_way(&mut a, id);
        check(&mut a, id, &format!("{order:?}"));
        assert_eq!(a.remove_line(id), 0);
    }
    // a loop turned while the stem is short, the stem then clicked on, the other loop turned last
    let id = clicked(&mut a, &[k, m]);
    turn_one_way(&mut a, id);
    assert_eq!(a.line_loop(id), 2, "{:?}", a.w.net.line_stops(id));
    for s in [b, a0, x] {
        assert_eq!(a.add_stop(id, s), 0, "{}", a.issues());
    }
    turn_one_way(&mut a, id);
    check(&mut a, id, "east loop first");
}

#[test]
fn a_stem_and_one_loop_turned_is_a_one_way_balloon() {
    let (w, [a0, b, m, k, _]) = barbell(false, false);
    let mut a = api(w);
    for order in [[a0, b, m, k], [k, m, b, a0], [m, k, a0, b]] {
        let id = clicked(&mut a, &order);
        assert_eq!(a.line_loop(id), 0);
        turn_one_way(&mut a, id);
        let st = a.w.net.line_stops(id);
        assert_eq!((a.line_loop(id), a.line_one_way(id)), (2, true), "{order:?}: {st:?}");
        assert_eq!(st.len(), 7, "{order:?}: {st:?}");
        assert_eq!(visits(&a, id, k), 1);
        for s in [b, m] {
            assert_eq!(visits(&a, id, s), 2, "{order:?}: {st:?}");
        }
        assert_eq!(one_way_at(&a, id), vec![k]);
        assert_eq!(a.remove_line(id), 0);
    }
}

#[test]
fn a_loop_with_no_stop_of_its_own_stops_at_its_station_once() {
    // the loop past A has no station: A's pass before it and after it would be two stops in a row
    let (w, [a0, b, m, k, _]) = barbell(true, false);
    let mut a = api(w);
    let id = clicked(&mut a, &[a0, b, m, k]);
    turn_one_way(&mut a, id);
    assert_eq!(a.line_one_way(id), true);
    assert_eq!(visits(&a, id, a0), 1, "{:?}", a.w.net.line_stops(id));
    assert_eq!((visits(&a, id, b), visits(&a, id, m)), (2, 2));
    // stopped at once, but its trains pass both ways, round the loop or turning back there: a terminal
    assert!(!one_way_at(&a, id).contains(&a0), "{:?}", a.w.net.line_stops(id));
    assert_eq!(one_way_at(&a, id), vec![k]);
}

#[test]
fn a_ring_clicked_once_each_stays_open_until_closed_and_then_stops_once_each() {
    let (w, ns) = ring_fixture();
    let mut a = api(w);
    let id = clicked(&mut a, &ns);
    assert_eq!(a.w.net.line_stops(id), &ns[..], "no end stands on a loop that comes back onto the line");
    assert_eq!(a.line_loop(id), 0);
    let mut closed_stops = ns.clone();
    closed_stops.push(ns[0]);
    assert_eq!(a.set_stops(id, &closed_stops), 0, "{}", a.issues());
    assert_eq!(a.w.net.line_stops(id), &closed_stops[..], "every station once");
    assert_eq!(a.line_loop(id), 1);
    assert!(one_way_at(&a, id).is_empty(), "a circle run both ways serves every stop both ways");
    assert_eq!(a.set_line_one_way(id, true), 0);
    let mut all = ns.clone();
    all.sort_unstable();
    assert_eq!(one_way_at(&a, id), all, "run one way, every stop one way");
}

#[test]
fn a_loop_whose_way_back_runs_past_its_stops_stops_there_too() {
    // a loop closing from K straight back to A passes B and M on its way: they become stops there
    let (w, [a0, b, m, k, _]) = barbell(false, false);
    let mut a = api(w);
    let id = a.new_line_id();
    assert_eq!(a.set_line_with_trains(id, &[a0, b, m, k, a0], 6, 4, 2, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
    assert_eq!(a.w.net.line_stops(id), &[a0, b, m, k, m, b, a0]);
    let net = &a.w.net;
    let at_k = |path: &[crate::track::net::PathEntry]| {
        path.iter().filter(|&&p| net.path_nodes(p).0 == k || net.path_nodes(p).1 == k)
            .map(|&p| crate::track::net::path_edge(p)).collect::<Vec<_>>()
    };
    let outward = at_k(net.line_path(id));
    let back = at_k(&net.line_back[id as usize].as_ref().unwrap().path);
    assert_eq!(outward.len(), 2);
    assert_ne!(outward[0], outward[1]);
    assert!(outward.iter().rev().eq(&back));
}

#[test]
fn a_save_whose_loop_passes_its_stops_loads_stopping_there() {
    let (w, [a0, b, m, k, _]) = barbell(false, false);
    let mut a = api(w);
    a.allow_invariant_breaks();
    let id = clicked(&mut a, &[a0, b, m, k]);
    turn_all(&mut a, id);
    assert_eq!(a.w.net.line_stops(id), &[a0, b, m, k, m, b, a0]);
    // as a save from before the rule could hold it: the same path, the way back past M and B
    let mut d = a.w.net.line_data(id).unwrap();
    d.stops = vec![a0, b, m, k, a0];
    a.w.net.set_line(id, Some(d)).unwrap();
    let bytes = a.save();
    let mut c = api(world());
    assert!(c.load(&bytes));
    assert_eq!(c.w.net.line_stops(id), &[a0, b, m, k, m, b, a0]);
    assert!(c.w.svc.lines[id as usize].ok);
}

#[test]
fn a_heading_points_the_way_the_trains_go() {
    let (w, [a0, b, m, k, _]) = barbell(false, false);
    let mut a = api(w);
    let id = clicked(&mut a, &[a0, b, m, k]);
    turn_one_way(&mut a, id);
    let ways = a.line_stop_ways(id);
    assert_eq!(ways.len(), 2);
    let (n, h) = (ways[0] as u32, ways[1]);
    assert_eq!(n, k);
    // the way the path leaves K: toward the leaving edge's first bend
    let net = &a.w.net;
    let path = net.line_path(id);
    let i = nodes_of(net, path).iter().position(|&x| x == k).unwrap();
    let p = path[i];
    let pts = net.edge_vertices(crate::track::net::path_edge(p));
    let next = if crate::track::net::path_dir(p) == 0 { pts[1] } else { pts[pts.len() - 2] };
    let (px, py) = (next.x - net.node_x[k as usize], next.y - net.node_y[k as usize]);
    assert!(h.cos() * px + h.sin() * py > 0.0, "heading {h} against the way on {px},{py}");
    // T-3139: along the track's tangent there, which points at the edge's first bend
    assert!((h.cos() * py - h.sin() * px).abs() / px.hypot(py) < 0.05, "heading {h} off the tangent {px},{py}");
}

/// `barbell(false, false)`'s track with a circle round the loop that runs out along the stem to B and
/// back (stops K, B, K), applied as a save could hold it, `one_way` as given.
fn branch_circle(one_way: bool) -> (TrackApi, u32, [u32; 4]) {
    let mut w = world();
    let a0 = node(&mut w, -4000.0, 0.0, 0);
    let b = node(&mut w, -2000.0, 0.0, 0);
    let m = node(&mut w, 0.0, 0.0, 0);
    let j = node(&mut w, 1000.0, 0.0, 0);
    let k = node(&mut w, 2000.0, 750.0, 0);
    edge(&mut w, a0, b, &[], 0).unwrap();
    let bm = crate::track::tests::single(&mut w, b, m, &[], 0).unwrap();
    let mj = edge(&mut w, m, j, &[], 0).unwrap();
    let jk = edge(&mut w, j, k, &[(1200.0, 0.0)], 0).unwrap();
    let kj = edge(&mut w, k, j, &[(2800.0, 1500.0), (3500.0, -750.0), (1400.0, 0.0)], 0).unwrap();
    for n in [a0, b, m, k] {
        station(&mut w, n, 200);
    }
    terminals_at_dead_ends(&mut w);
    let mut a = api(w);
    let id = a.new_line_id();
    assert_eq!(a.set_line_with_trains(id, &[], 6, 4, 2, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
    let mut d = a.w.net.line_data(id).unwrap();
    d.stops = vec![k, b, k];
    d.path = [(kj, 0), (mj, 1), (bm, 1), (bm, 0), (mj, 0), (jk, 0)].map(|(e, dir)| a.w.net.entry_for(e, dir)).to_vec();
    d.back = Some(crate::track::net::RoutedBack {
        stops: vec![k, b, k],
        path: [(jk, 1), (mj, 1), (bm, 1), (bm, 0), (mj, 0), (kj, 1)].map(|(e, dir)| a.w.net.entry_for(e, dir)).to_vec(),
    });
    d.one_way = false;
    a.w.apply(Op::Line { id, data: Some(d) }).unwrap();
    if one_way {
        assert_eq!(a.set_line_one_way(id, true), 0, "{}", a.issues());
    }
    (a, id, [b, k, bm, mj])
}

#[test]
fn a_one_way_circle_with_one_branch_ends_at_the_branch() {
    // T-3141: the circle starts at B, a balloon turning at B as at an end, no reversal partway
    let (a, id, [b, k, bm, mj]) = branch_circle(true);
    assert_eq!(a.w.net.line_stops(id), &[b, k, b]);
    assert_eq!(a.w.net.line_path(id)[..2], [a.w.net.entry_for(bm, 0), a.w.net.entry_for(mj, 0)]);
    assert_eq!(a.line_loop(id), 2);
    assert!(a.line_reversals(id).is_empty(), "{:?}", a.line_reversals(id));
    assert!(a.w.svc.lines[id as usize].ok);
}

#[test]
fn a_circle_with_one_branch_run_both_ways_keeps_its_reversal_until_set_one_way() {
    let (mut a, id, [b, k, ..]) = branch_circle(false);
    assert_eq!(a.w.net.line_stops(id), &[k, b, k]);
    assert_eq!(a.line_loop(id), 1);
    assert_eq!(a.line_reversals(id).len(), 1);
    assert_eq!(a.set_line_one_way(id, true), 0, "{}", a.issues());
    assert_eq!(a.w.net.line_stops(id), &[b, k, b]);
    assert_eq!(a.line_loop(id), 2);
    assert!(a.line_reversals(id).is_empty());
}

/// T-4817 (her case, 11-29): a ring of 3 km, two-way double track from Q (-60 degrees) through P (0) to X (60), one-way
/// single track on round from X through R (180) to Q, counterclockwise; stations at P and R only. The line P - R runs
/// out round the one-way track and back on round the same way, so both its runs stop at P heading north, as at R: both
/// are half dots, and a shift-click on either does nothing.
#[test]
fn t4817_a_line_out_and_on_round_a_one_way_loop_stops_one_way_at_both_ends() {
    let mut w = world();
    let r = 3000.0;
    let ns: Vec<u32> = (0..6).map(|i| {
        let a = i as f64 * std::f64::consts::PI / 3.0;
        node(&mut w, r * a.cos(), r * a.sin(), 0)
    }).collect();
    let pi = r / (std::f64::consts::PI / 6.0).cos();
    for i in 0..6 {
        let a = (i as f64 + 0.5) * std::f64::consts::PI / 3.0;
        let mut tracks = crate::track::tracks::Tracks::new(if (1..5).contains(&i) { 1 } else { 2 });
        if (1..5).contains(&i) {
            tracks.set_way(1);
        }
        crate::track::tests::edge_with(&mut w, ns[i], ns[(i + 1) % 6], &[(pi * a.cos(), pi * a.sin())], 0, tracks, true).unwrap();
    }
    let (p, r) = (ns[0], ns[3]);
    station(&mut w, p, 200);
    station(&mut w, r, 200);
    let mut a = api(w);
    let id = clicked(&mut a, &[p, r]);
    a.settle_owed();
    assert_eq!((a.line_loop(id), a.line_one_way(id)), (0, false), "an open line run both ways");
    assert!(a.w.svc.lines[id as usize].ok);
    let ways: Vec<(u32, f64)> = a.line_stop_ways(id).chunks_exact(2).map(|c| (c[0] as u32, c[1])).collect();
    let at = |s: u32| ways.iter().find(|x| x.0 == s).map(|x| x.1.sin());
    assert!(at(p).is_some_and(|y| y > 0.99), "P one way, north: {ways:?}");
    assert!(at(r).is_some_and(|y| y < -0.99), "R one way, south: {ways:?}");
    let was = a.w.net.line_data(id);
    for s in [p, r] {
        assert_eq!(a.one_way_stop(id, s), 0, "{}", a.issues());
    a.settle_owed();
        assert!(a.w.net.line_data(id) == was, "a shift-click on {s} changes nothing");
    }
}

fn anchored_corridor() -> (TrackApi, u32, u32, u32) {
    let mut w = world();
    let (wn, m, c) = (node(&mut w, 0.0, 0.0, 0), node(&mut w, 2000.0, 0.0, 0), node(&mut w, 4000.0, 0.0, 0));
    edge(&mut w, wn, m, &[], 0).unwrap();
    let cm = edge(&mut w, c, m, &[], 0).unwrap();
    station(&mut w, wn, 200);
    station(&mut w, c, 200);
    terminals_at_dead_ends(&mut w);
    let (px, py, _) = crate::track::geom::pos_at(w.net.edge_pieces(cm), 1000.0);
    let s = node(&mut w, px, py, 0);
    let st = crate::track::net::StationData { platform: 200, name: "A".into(), named: false, built: true, off: false, upgrades: 0, berth: None, day: 0, one: 0, fare: 0, own: String::new(), road: None, at: w.net.anchor_at(cm, 1000.0, 0), id: None };
    w.apply(Op::Station { node: s, data: Some(st) }).unwrap();
    let mut a = api(w);
    let id = clicked(&mut a, &[wn, s, c]);
    (a, id, s, m)
}

#[test]
fn stamped_rows_follow_owed_and_settled_stop() {
    let (mut a, id, s, _) = anchored_corridor();
    a.take_changed_lines();
    assert_eq!(a.one_way_stop(id, s), 0, "{}", a.issues());
    assert!(a.w.owed_line(id));
    super::changed_tests::check_stamped_rows(&mut a, id);
    a.settle_owed();
    super::changed_tests::check_stamped_rows(&mut a, id);
}

#[test]
fn t6675_owed_stop_fields_follow_each_click() {
    let (mut a, id, s, _) = anchored_corridor();
    let fields = |a: &TrackApi| (a.line_stop_ways(id), a.line_stop_runs(id));
    let both = fields(&a);
    assert_eq!(a.one_way_stop(id, s), 0, "{}", a.issues());
    assert!(a.w.owed_line(id));
    let run = a.w.owed_run();
    let one = fields(&a);
    assert_ne!(one.0, both.0);
    assert_ne!(one.1, both.1);
    assert_eq!(a.one_way_stop(id, s), 0, "{}", a.issues());
    assert_eq!(a.w.owed_run(), run);
    assert_eq!(fields(&a), both);
    a.take_back();
    assert!(a.w.owed_line(id));
    assert_eq!(fields(&a), one);
    a.settle_owed();
    assert_eq!(fields(&a), one);
}

/// T-4819: W - M drawn east and C - M drawn west, a one-way stop the player set at an anchor on C - M; the pieces joined
/// across M (`unjoin_near`) put the anchor on a piece running against its old one, and the stop is still served by the
/// trains heading the way they were; the undo puts the side back.
#[test]
fn t4819_a_one_way_stop_keeps_its_way_when_its_piece_joins_the_other_way() {
    let (mut a, id, s, m) = anchored_corridor();
    let way = |a: &TrackApi| a.line_stop_ways(id).chunks_exact(2).find(|c| c[0] as u32 == s).map(|c| c[1]);
    assert_eq!(way(&a), None);
    assert_eq!(a.one_way_stop(id, s), 0, "{}", a.issues());
    assert!(a.owes());
    let before = way(&a).expect("served one way before train work");
    let runs = a.line_stop_runs(id);
    assert!(runs.chunks_exact(2).any(|c| c[0] == s && matches!(c[1], 1 | 2)));
    a.settle_owed();
    assert_eq!(a.line_stop_runs(id), runs);
    let ones = ones_at(&a.w.net,id).to_vec();
    assert!(matches!(ones[..], [(x, side)] if x == s && side < 2), "{ones:?}");
    assert_eq!(way(&a), Some(before));
    let wm = (0..a.w.net.edge_count() as u32)
        .find(|&e| a.w.net.edge_ok(e) && a.w.net.edge_b[e as usize] == m && a.w.net.node_x[a.w.net.edge_a[e as usize] as usize] < 2000.0)
        .unwrap();
    let cm = (0..a.w.net.edge_count() as u32)
        .find(|&e| a.w.net.edge_ok(e) && a.w.net.edge_b[e as usize] == m && a.w.net.node_x[a.w.net.edge_a[e as usize] as usize] > 2000.0)
        .unwrap();
    let wm_len = a.w.net.edge_len[wm as usize];
    let (ops, _) = a.w.unjoin_near(wm, wm_len - 10.0, 50.0).expect("W - M and C - M join across M");
    assert_eq!(a.run(Op::Batch(ops)), 0, "{}", a.issues());
    assert!(!a.w.net.edge_ok(cm), "joined");
    assert_eq!(ones_at(&a.w.net,id), &[(s, ones[0].1 ^ 1)], "the side along the joined piece");
    assert!(way(&a).is_some_and(|h| (h - before).cos() > 0.99), "the same way: {before} then {:?}", way(&a));
    assert_eq!(a.undo(), 0, "{}", a.issues());
    assert_eq!(ones_at(&a.w.net,id), &ones[..]);
}

/// T-5200: a non-exact open line terminating at a mid-corridor station without a crossover (so run 0
/// arrives west and run 1 leaves west to turn around past the terminus before returning east through
/// it) stops on the opposite platform on its return pass (`end_back`) and is served both ways
/// (omitted from `line_stop_ways`, rendering a full stop dot rather than a half-dot). Exact lines and
/// one-track stations without an opposite platform stay untouched.
#[test]
fn t5200_mid_corridor_terminus_without_crossover_stops_both_ways() {
    let mut a = api(world());
    a.set_auto_crossovers(true);
    a.set_cash(1e9);
    // Double-track corridor 0..4000 with stations at 1800 (B) and 1930 (E): 10 m gap is too close for an
    // arrival-side crossover between them, so both ends turn on the far side and pass back through the opposite
    // platform.
    let free = |x: f64, y: f64| [0.0, 0.0, x, y, 0.0];
    assert_eq!(a.add_route(&[free(0.0, 0.0), free(4000.0, 0.0)].concat(), &[], 2, false), 0, "{}", a.issues());
    let e_id = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e)).unwrap();
    assert_eq!(a.add_station(3, e_id, 1800.0, 0.0, 120, "B".into()), 0, "{}", a.issues());
    assert_eq!(a.add_station(3, e_id, 1930.0, 0.0, 120, "E".into()), 0, "{}", a.issues());
    let near = |a: &TrackApi, x: f64| {
        (0..a.w.net.node_count() as u32)
            .filter(|&n| a.w.net.node_ok(n) && a.w.net.is_station(n))
            .min_by(|&p, &q| (a.w.net.node_x[p as usize] - x).abs().total_cmp(&(a.w.net.node_x[q as usize] - x).abs()))
            .unwrap()
    };
    let (b, e) = (near(&a, 1800.0), near(&a, 1930.0));
    let id = a.new_line_id();
    assert_eq!(a.set_line_with_trains(id, &[e, b], 6, 4, 2, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let ls = &a.w.svc.lines[id as usize];
    assert!(ls.ok && ls.running);
    let r1 = &ls.runs[1];
    let (ek, eb_s) = r1.end_back.expect("run 1 should stop on B's eastbound platform on the return pass");
    assert_eq!(r1.nodes[ek as usize], b);
    assert!(eb_s > 0.0 && eb_s < r1.len, "eb_s={eb_s}, len={}", r1.len);
    // Train actually comes to a halt and dwells for 30s at eb_s on run 1's profile
    let dwell_at_eb = r1.free.phases.windows(2).any(|p| {
        (p[0].s - eb_s).abs() < 1e-3 && p[0].v == 0.0 && p[0].a == 0.0 && (p[1].t - p[0].t - 30.0).abs() < 1e-3
    });
    assert!(dwell_at_eb, "expected 30s dwell at eb_s={eb_s}, phases={:?}", r1.free.phases);
    // Full two-way stop dot at B (and E): neither is in line_stop_ways
    let ways = a.line_stop_ways(id);
    assert!(ways.is_empty(), "expected both E and B two-way, got {ways:?}");
    let masks = a.line_stop_runs(id);
    let data = a.w.net.line_data(id);
    a.w.commit_local(Op::Line { id, data }).unwrap();
    assert!(a.w.owed_line(id));
    assert_eq!(a.line_stop_ways(id), ways);
    assert_eq!(a.line_stop_runs(id), masks);
    a.settle_owed();

    // Exact mode does not inject end_back
    let mut d = a.w.net.line_data(id).unwrap();
    d.exact = true;
    assert_eq!(a.run(Op::Line { id, data: Some(d) }), 0, "{}", a.issues());
    assert!(a.w.svc.lines[id as usize].runs[1].end_back.is_none(), "exact line should not auto-add end_back");
    assert_eq!(a.undo(), 0, "{}", a.issues());

    // One-track station at B: only one track has a platform, so B stays one-way in line_stop_ways
    assert_eq!(a.set_station_tracks(b, true), 0, "{}", a.issues());
    let ways_one: Vec<u32> = a.line_stop_ways(id).chunks_exact(2).map(|c| c[0] as u32).collect();
    assert!(ways_one.contains(&b), "one-track B should stay one-way: {ways_one:?}");
}

#[test]
fn t6544_barbell_both_ways() {
    let (w, [a0, b, m, k, x]) = barbell(true, true);
    let mut a = api(w);
    let id = clicked(&mut a, &[x, a0, b, m, k]);
    turn_all(&mut a, id);
    assert!(!a.line_one_way(id));
    build(&mut a);
    let ls = &a.w.svc.lines[id as usize];
    assert!(ls.running && ls.paired());
    for run in &ls.runs {
        assert!([a0, b, m, k, x].iter().all(|n| run.nodes.contains(n)));
    }
    assert!(a.runs_join(id) && a.w.net.line_breaks(id).is_empty());
}

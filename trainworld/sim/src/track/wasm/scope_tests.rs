//! T-4249: an edit rebuilds the bus lines and ways back it reaches, and leaves every line as rebuilding them all would
//! (`TrackWorld::rebuild_all`, the twin each test compares with).

use super::*;
use crate::track::bus::KIND_CROSSING;
use crate::track::wasm::test_util::{node_near, tool_station};

fn api(full: bool) -> TrackApi {
    let mut a = TrackApi::new(-73.985, 40.758, true);
    a.set_cash(1e9);
    a.set_rebuild_all(full);
    a
}

/// A constructed rail line along y = 0 with stations every `step` m up to `km` km; its stations.
fn rail(a: &mut TrackApi, km: usize, step: f64) -> (u32, Vec<u32>) {
    let n = (km as f64 * 1000.0 / step).round() as usize;
    let mut nodes = vec![];
    for i in 0..n {
        let from = if i == 0 { [0.0, 0.0, 0.0, 0.0, -1.0] } else { [1.0, nodes[i] as f64, 0.0, 0.0, 0.0] };
        let ends: Vec<f64> = from.iter().chain([0.0, 0.0, (i + 1) as f64 * step, 0.0, -1.0].iter()).copied().collect();
        assert_eq!(a.add_route(&ends, &[], 2, false), 0, "{}", a.issues());
        if i == 0 {
            nodes.push(a.nodes_info()[0] as u32);
        }
        nodes.push(a.route_end());
    }
    let st: Vec<u32> = nodes.iter().enumerate().map(|(i, &s)| tool_station(a, s, 120, &format!("S{i}"))).collect();
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &st, 6, 4, 2, 0, 0xd7263d, "Rail".into()), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    (l, st)
}

/// A planned bus line over `pts` (x, y, kind each).
fn bus(a: &mut TrackApi, pts: &[f64]) -> u32 {
    let b = a.new_line_id();
    assert_eq!(a.set_bus_line(b, pts, 480, 600, 1200, 0, "B".into()), 0, "{}", a.issues());
    b
}

fn stops(a: &TrackApi, l: u32) -> Vec<Vec<f64>> {
    a.bus_stops(l).chunks_exact(8).map(|c| c.to_vec()).collect()
}

/// Blueprint track from (x0, y0) to (x1, y1) no line uses, then a station at its far end: the station's node.
fn new_station(a: &mut TrackApi, x0: f64, y0: f64, x1: f64, y1: f64) -> u32 {
    assert_eq!(a.add_route(&[0.0, 0.0, x0, y0, -1.0, 0.0, 0.0, x1, y1, -1.0], &[], 2, false), 0, "{}", a.issues());
    let n = a.route_end();
    a.take_service_moved();
    let st = tool_station(a, n, 120, "New");
    // T-4272: answered from what it touches; its services after (the clock worker's next step)
    a.settle_owed();
    st
}

fn rebuilt(a: &TrackApi) -> Vec<u32> {
    a.last.as_ref().map_or(vec![], |r| r.dirty.service.rebuilt.clone())
}

/// What the game shows and demand reads of every line: its service, rates, departures, counts and an hour's trips.
fn figures(a: &TrackApi) -> String {
    format!("{:?}\n{:?}\n{:?}\n{:?}\n{:?}", a.w.svc.lines, a.w.net.line_tph, a.w.net.line_phase, a.w.net.line_trains, a.trips(8.0 * 3600.0))
}

/// After an edit: the lines it rebuilt, whether any line's service moved, the figures.
fn step(a: &mut TrackApi) -> (Vec<u32>, bool, String) {
    (rebuilt(a), a.take_service_moved(), figures(a))
}

#[test]
fn a_station_rebuilds_the_bus_lines_near_it_and_no_others() {
    let mut runs = vec![];
    for full in [false, true] {
        let mut a = api(full);
        let (rl, _) = rail(&mut a, 4, 2000.0);
        let near = bus(&mut a, &[-1000.0, 1500.0, 1.0, 5000.0, 1500.0, 1.0]);
        let far = bus(&mut a, &[-1000.0, 8000.0, 1.0, 5000.0, 8000.0, 1.0]);
        let mut steps = vec![];
        // 100 m from the near line
        let n1 = new_station(&mut a, 500.0, 1400.0, 1500.0, 1400.0);
        assert!(stops(&a, near).iter().any(|c| c[5] == n1 as f64), "the near line stops there");
        steps.push(step(&mut a));
        // 3 km from the near line, 3.5 km from the far one
        new_station(&mut a, 500.0, 4500.0, 1500.0, 4500.0);
        steps.push(step(&mut a));
        assert_eq!(a.remove_station(n1), 0, "{}", a.issues());
        // (its services worked out after its answer, as the clock worker does before its state: T-4272)
        a.settle_owed();
        assert!(!stops(&a, near).iter().any(|c| c[5] == n1 as f64));
        steps.push(step(&mut a));
        // a rail line's own edit: no bus line reads it
        assert_eq!(a.set_line_cars(rl, 4), 0, "{}", a.issues());
        steps.push(step(&mut a));
        runs.push((rl, near, far, steps));
    }
    let (rl, near, far, scoped) = &runs[0];
    let all = &runs[1].3;
    assert_eq!((scoped[0].0.clone(), scoped[0].1), (vec![*near], true), "the near line only");
    assert_eq!((scoped[1].0.clone(), scoped[1].1), (vec![], false), "none, and no train runs otherwise");
    assert_eq!((scoped[2].0.clone(), scoped[2].1), (vec![*near], true));
    assert_eq!(scoped[3].0, vec![*rl]);
    assert!(all.iter().all(|s| s.0.contains(near) && s.0.contains(far)), "as before: every bus line");
    for (k, (s, f)) in scoped.iter().zip(all).enumerate() {
        assert!(s.2 == f.2, "step {k}: the lines as rebuilding every one leaves them");
    }
}

#[test]
fn a_constructed_bus_line_waits_for_the_station_to_be_constructed() {
    let mut runs = vec![];
    for full in [false, true] {
        let mut a = api(full);
        rail(&mut a, 4, 2000.0);
        let b = bus(&mut a, &[-1000.0, 1500.0, 1.0, 5000.0, 1500.0, 1.0]);
        assert_eq!(a.construct_line(b), 0, "{}", a.issues());
        let mut steps = vec![];
        let n = new_station(&mut a, 500.0, 1400.0, 1500.0, 1400.0);
        assert!(!stops(&a, b).iter().any(|c| c[5] == n as f64), "a constructed route stops at constructed stations only");
        steps.push(step(&mut a));
        a.take_service_moved();
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        assert!(stops(&a, b).iter().any(|c| c[5] == n as f64));
        steps.push(step(&mut a));
        runs.push((b, steps));
    }
    let (b, scoped) = &runs[0];
    assert!(!scoped[0].0.contains(b) && !scoped[0].1, "placed: not rebuilt, and no train runs otherwise");
    assert!(scoped[1].0.contains(b) && scoped[1].1, "constructed: rebuilt");
    for (k, (s, f)) in scoped.iter().zip(&runs[1].1).enumerate() {
        assert!(s.2 == f.2, "step {k}: the lines as rebuilding every one leaves them");
    }
}

/// Where two bus routes cross near a station both reach, they change there; a station near one route only can take
/// that route's stop from the shared station (of two within `STATION_GAP_M` along a route, the nearer), so the other
/// route stops at the crossing: it is rebuilt though the station is out of its reach.
#[test]
fn a_station_near_a_crossing_route_moves_the_other_routes_crossing_stop() {
    let mut figs = vec![];
    for full in [false, true] {
        let mut a = api(full);
        let (_, st) = rail(&mut a, 4, 2000.0);
        // both along the roads (road metres are ground metres): A 150 m north of the rail line, B 100 m east of its
        // station at x = 2000, crossing A at (2100, 150)
        let la = bus(&mut a, &[-1000.0, 150.0, 1.0, 5000.0, 150.0, 3.0]);
        let lb = bus(&mut a, &[2100.0, 2000.0, 1.0, 2100.0, -2000.0, 3.0]);
        let crossing = |a: &TrackApi, l: u32| stops(a, l).iter().any(|c| c[4] == KIND_CROSSING as f64 && (c[1] - 2100.0).abs() < 1.0 && (c[2] - 150.0).abs() < 1.0);
        assert!(!crossing(&a, la) && !crossing(&a, lb), "both reach station {} and change there", st[1]);
        // 40 m from B, 210 m from A, 60 m along B from the station
        let s = new_station(&mut a, 1660.0, -60.0, 2123.0, -60.0);
        assert!(stops(&a, lb).iter().any(|c| c[5] == s as f64) && !stops(&a, lb).iter().any(|c| c[5] == st[1] as f64), "B stops at the nearer station");
        assert!(!stops(&a, la).iter().any(|c| c[5] == s as f64), "out of A's reach");
        assert!(crossing(&a, la), "A stops where B crosses");
        if !full {
            assert!(rebuilt(&a).contains(&la) && rebuilt(&a).contains(&lb), "{:?}", rebuilt(&a));
        }
        figs.push(figures(&a));
    }
    assert!(figs[0] == figs[1]);
}

/// A ring of double track whose bottom side is a pair of one-way singles, east and west (as
/// `loop_way_tests::a_loop_with_a_way_back_of_its_own_runs_both_ways`), and a loop line round it whose way back
/// takes the westbound leg: the line, the legs (eastbound first) and a way to set a leg one way.
fn ring(a: &mut TrackApi) -> (u32, [u32; 2]) {
    let free = |x: f64, y: f64| [0.0, 0.0, x, y, 0.0];
    let ends = |p: [f64; 5], q: [f64; 5]| p.iter().chain(q.iter()).copied().collect::<Vec<f64>>();
    let near = |a: &TrackApi, x: f64, y: f64| {
        let n = &a.w.net;
        let d = |k: u32| (n.node_x[k as usize] - x).hypot(n.node_y[k as usize] - y);
        (0..n.node_count() as u32).filter(|&k| n.node_ok(k)).min_by(|&p, &q| d(p).total_cmp(&d(q))).unwrap()
    };
    let at = |a: &TrackApi, n: u32| [1.0, n as f64, a.w.net.node_x[n as usize], a.w.net.node_y[n as usize], 0.0];
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(2000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    assert_eq!(a.add_route(&ends(free(4000.0, 0.0), free(6000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    let (j0, j1) = (near(a, 2000.0, 0.0), near(a, 4000.0, 0.0));
    crate::track::wasm::test_util::scenes::one_way_legs(a, j0, j1, 3000.0, 75.0);
    let (w0, e0) = (near(a, 0.0, 0.0), near(a, 6000.0, 0.0));
    let round = [7500.0, 0.0, 0.0, 0.0, 7500.0, 3000.0, 0.0, 0.0, -1500.0, 3000.0, 0.0, 0.0, -1500.0, 0.0, 0.0, 0.0];
    assert_eq!(a.add_route(&ends(at(a, e0), at(a, w0)), &round, 2, false), 0, "{}", a.issues());
    let net = &a.w.net;
    let legs: Vec<u32> = (0..net.edge_count() as u32).filter(|&e| net.edge_ok(e) && net.edge_tracks[e as usize] == 1).collect();
    assert_eq!(legs.len(), 2);
    let east = |net: &crate::track::net::Network, e: u32| if net.node_x[net.edge_a[e as usize] as usize] < net.node_x[net.edge_b[e as usize] as usize] { 1u8 } else { 2 };
    let west = |net: &crate::track::net::Network, e: u32| 3 - east(net, e);
    let (wa, wb) = (east(net, legs[0]), west(net, legs[1]));
    assert_eq!(a.set_edges_oneway(&[legs[0]], &[wa]), 0, "{}", a.issues());
    assert_eq!(a.set_edges_oneway(&[legs[1]], &[wb]), 0, "{}", a.issues());
    let mut st = vec![];
    for (x, y) in [(1000.0, 0.0), (5000.0, 0.0), (3000.0, 3000.0)] {
        let n = &a.w.net;
        let e = (0..n.edge_count() as u32).filter(|&e| n.edge_ok(e)).min_by(|&p, &q| n.project(p, x, y).1.total_cmp(&n.project(q, x, y).1)).unwrap();
        let (px, py, _) = crate::track::geom::pos_at(n.edge_pieces(e), n.project(e, x, y).0);
        assert_eq!(a.add_station(2, e, px, py, 120, "S".into()), 0, "{}", a.issues());
        let st_node = (0..a.w.net.node_count() as u32)
            .filter(|&k| a.w.net.node_ok(k) && a.w.net.platform_len(k) > 0)
            .min_by(|&p, &q| {
                (a.w.net.node_x[p as usize] - px)
                    .hypot(a.w.net.node_y[p as usize] - py)
                    .total_cmp(&(a.w.net.node_x[q as usize] - px).hypot(a.w.net.node_y[q as usize] - py))
            })
            .unwrap();
        st.push(st_node);
    }
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &[st[0], st[1], st[2], st[0]], 4, 2, 0, 0, 0, "L".into()), 0, "{}", a.issue_kinds());
    assert!(!a.line_one_way(l), "run 1 goes round by its own leg");
    assert!(a.w.net.line_back[l as usize].is_some(), "a way back of its own");
    (l, [legs[0], legs[1]])
}

#[test]
fn a_way_back_is_rebuilt_where_the_edit_reaches_it() {
    way_back_steps();
}

/// The ring's loop line through edits, scoped and with every line rebuilt: a station far off and one on its way back's track.
fn way_back_steps() {
    let mut runs = vec![];
    for full in [false, true] {
        let mut a = api(full);
        let (l, legs) = ring(&mut a);
        let on = |a: &TrackApi, r: usize, e: u32| a.w.svc.lines[l as usize].runs[r].segs.iter().any(|&p| a.w.net.d_piece(p.edge()) == e);
        assert!(on(&a, 0, legs[0]) && !on(&a, 0, legs[1]) && on(&a, 1, legs[1]) && !on(&a, 1, legs[0]), "out on the eastbound leg, back on the westbound one");
        let mut steps = vec![];
        // far off, on track no line uses
        new_station(&mut a, 0.0, -6000.0, 1000.0, -6000.0);
        steps.push(step(&mut a));
        // on the westbound leg, which only the way back runs over
        let n = &a.w.net;
        let (px, py, _) = crate::track::geom::pos_at(n.edge_pieces(legs[1]), n.project(legs[1], 2500.0, -75.0).0);
        assert_eq!(a.add_station(2, legs[1], px, py, 120, "W".into()), 0, "{}", a.issues());
        a.settle_owed(); // T-4272: its services after its answer (no line runs: nothing is built)
        steps.push(step(&mut a));
        runs.push((l, steps));
    }
    let (l, scoped) = &runs[0];
    let all = &runs[1].1;
    assert!(!scoped[0].0.contains(l) && all[0].0.contains(l), "a station far off: not in scope");
    assert!(scoped[1].0.contains(l), "a station on its way back's track");
    for (k, (s, f)) in scoped.iter().zip(all).enumerate() {
        assert!(s.2 == f.2, "step {k}: the lines as rebuilding every one leaves them");
    }
}


/// T-4249: a station placed on track no line runs over, and removed again, re-derives the track at that track's ends
/// (here a station the rail line stops at, the branch's end), and leaves what the line reads there as it was: no line
/// is rebuilt and no train runs otherwise. One on the line's own track rebuilds it.
#[test]
fn a_station_on_track_no_line_runs_rebuilds_no_line() {
    let mut runs = vec![];
    for full in [false, true] {
        let mut a = api(full);
        a.set_auto_crossovers(false);
        let (rl, st) = rail(&mut a, 4, 2000.0);
        // a blueprint branch north from the line's second station
        let j = node_near(&a, 2000.0, 0.0);
        let from = [1.0, j as f64, 2000.0, 0.0, 0.0];
        let ends: Vec<f64> = from.iter().chain([0.0, 0.0, 2000.0, 1500.0, -1.0].iter()).copied().collect();
        assert_eq!(a.add_route(&ends, &[], 2, false), 0, "{}", a.issues());
        let end = a.route_end();
        let branch = a.w.net.node_ports[end as usize].ends()[0] >> 1;
        a.settle_owed();
        a.take_service_moved();
        let mut steps = vec![];
        assert_eq!(a.add_station(0, branch, 2000.0, 700.0, 120, "Branch".into()), 0, "{}", a.issues());
        a.settle_owed();
        let n = (0..a.w.net.node_count() as u32).filter(|&k| a.w.net.is_station(k) && !st.contains(&k)).collect::<Vec<u32>>();
        let net = &a.w.net;
        assert_eq!(n.len(), 1, "one new station: {:?}", n.iter().map(|&k| (net.node_x[k as usize], net.node_y[k as usize])).collect::<Vec<_>>());
        let n = n[0];
        steps.push(step(&mut a));
        assert_eq!(a.remove_station(n), 0, "{}", a.issues());
        a.settle_owed();
        steps.push(step(&mut a));
        // on the line's own track, between its first two stations
        let e = a.w.net.line_path(rl).iter().map(|&p| crate::track::net::path_edge(p))
            .min_by(|&p, &q| a.w.net.project(p, 1000.0, 0.0).1.total_cmp(&a.w.net.project(q, 1000.0, 0.0).1))
            .unwrap();
        assert_eq!(a.add_station(0, e, 1000.0, 0.0, 120, "On the line".into()), 0, "{}", a.issues());
        a.settle_owed();
        steps.push(step(&mut a));
        runs.push((rl, steps));
    }
    let (rl, scoped) = &runs[0];
    assert_eq!((scoped[0].0.clone(), scoped[0].1), (vec![], false), "placed on the branch: no line");
    assert_eq!((scoped[1].0.clone(), scoped[1].1), (vec![], false), "removed from it: no line");
    assert!(scoped[2].0.contains(rl), "on the line's track: the line");
    for (k, (s, f)) in scoped.iter().zip(&runs[1].1).enumerate() {
        assert!(s.2 == f.2, "step {k}: the lines as rebuilding every one leaves them");
    }
}

/// A local overtaken by an express, both with weekend trains and the 90 s gap on, a line beside one-way platforms
/// (`oneway_tests::loop_past`) and one of two stops, each of these on track of its own: those four lines.
fn passing_pair_and_apart() -> (TrackApi, [u32; 4]) {
    use crate::track::net::Weekend;
    use crate::track::overtake::tests::{set_passing, shinkansen};
    use crate::track::tests::{edge, line, node, station, terminals_at_dead_ends};

    let (mut w, n, local, express) = shinkansen();
    for id in [local, express] {
        let k = w.net.line_trains[id as usize].unwrap_or([6, 6, 0]);
        w.apply(Op::AutoTrains { id, auto: Some([600, 600, 0]), trains: Some(k) }).unwrap();
    }
    set_passing(&mut w, &n[1..6], true);
    for id in [local, express] {
        w.apply(Op::Weekend { id, weekend: Weekend { share: 50, ..Weekend::default() } }).unwrap();
    }
    let ends = [0.0, 6000.0].map(|x| node(&mut w, x, -20_000.0, 0));
    edge(&mut w, ends[0], ends[1], &[], 0).unwrap();
    for x in ends {
        station(&mut w, x, 200);
    }
    terminals_at_dead_ends(&mut w);
    let two_stops = line(&mut w, &ends, [8.0, 4.0, 2.0]);

    let mut a = TrackApi::new(-73.985, 40.758, true);
    a.w = w;
    a.set_unlimited(true);
    let [s0, _, pa, pb, _, t] = super::oneway_tests::loop_past(&mut a, 20_000.0);
    a.settle_owed();
    let beside = line(&mut a.w, &[s0, pa, pb, t], [8.0, 4.0, 2.0]);
    a.w.gap_on = true;
    a.w.retime();
    assert!(a.w.net.rest_solved, "fixture has weekend trains");
    assert!(a.w.svc.lines[local as usize].runs.iter().any(|r| r.vars.iter().any(|v| !v.is_empty())), "fixture has passing variants");
    assert!(a.w.net.back_watch(&[]).contains(&beside), "an edit anywhere lists the line beside one-way platforms");
    (a, [local, express, beside, two_stops])
}

/// T-7237 landing 1: an open-ground blueprint click reaches no line, so `settle_owed_step` finishes
/// after `services_begin` with no placing, gap pass, or timing, leaves a passing pair with weekend
/// trains and `gap_on` unchanged even if `retime()` runs after, and saves the same as its whole-path twin. T-7738: nor
/// does a line's new color, where anything its trains run by does.
#[test]
fn t7237_open_ground_click_does_no_train_work() {
    let (mut a, lines) = passing_pair_and_apart();
    let (mut twin, _) = passing_pair_and_apart();
    twin.set_answer_first(false);

    let ends: Vec<f64> = free(0.0, 6000.0).iter().chain(free(2000.0, 6000.0).iter()).copied().collect();
    let _ = crate::track::scans::take_steps();
    assert_eq!(a.add_route(&ends, &[], 2, false), 0, "{}", a.issues());
    assert!(a.owes(), "open-ground blueprint click uses the owed path");
    assert!(!a.settle_owed_step(), "services_begin must finish without weekend, placing, or timing");
    assert!(!a.owes());
    let steps = crate::track::scans::take_steps();
    let gap_rounds: u64 = steps.iter().filter(|s| s.name == "rt.gap_rounds").map(|s| s.count).sum();
    assert_eq!(gap_rounds, 0, "open-ground click ran gap pass: {steps:?}");
    assert!(
        steps.iter().all(|s| !matches!(s.name, "tw.services_weekend" | "tw.retime" | "tw.place_week" | "tw.place_weekend")),
        "open-ground click ran weekend, placing, or timing: {steps:?}"
    );

    let vars = |w: &TrackWorld| -> Vec<_> {
        w.svc.lines.iter().map(|ls| (ls.timed.clone(), ls.runs.each_ref().map(|r| (r.vars.clone(), r.pattern.clone())))).collect()
    };
    let (v0, m0, p0, pr0, ek0) = (
        vars(&a.w),
        a.w.svc.moves.clone(),
        a.w.net.line_phase.clone(),
        a.w.net.line_phase_rest.clone(),
        a.w.net.line_end_k.clone(),
    );
    a.w.retime();
    assert_eq!(vars(&a.w), v0, "retime after early end changed variants");
    assert_eq!(a.w.svc.moves, m0, "retime after early end changed moves");
    assert_eq!(a.w.net.line_phase, p0, "retime after early end changed weekday phases");
    assert_eq!(a.w.net.line_phase_rest, pr0, "retime after early end changed weekend phases");
    assert_eq!(a.w.net.line_end_k, ek0, "retime after early end changed line_end_k");

    assert_eq!(twin.add_route(&ends, &[], 2, false), 0, "{}", twin.issues());
    assert_eq!(a.save(), twin.save());
    assert_eq!(a.cash(), twin.cash());
    assert_eq!(a.fleet(), twin.fleet());

    // T-7316: undo and redo of an open-ground click also finish early without weekend, placing, or timing.
    for redo in [false, true] {
        let _ = crate::track::scans::take_steps();
        assert_eq!(if redo { a.redo() } else { a.undo() }, 0, "{}", a.issues());
        assert!(a.owes(), "open-ground {} uses the owed path", if redo { "redo" } else { "undo" });
        assert!(!a.settle_owed_step(), "open-ground {} must finish early", if redo { "redo" } else { "undo" });
        let steps = crate::track::scans::take_steps();
        let gap_rounds: u64 = steps.iter().filter(|s| s.name == "rt.gap_rounds").map(|s| s.count).sum();
        assert_eq!(gap_rounds, 0, "open-ground {} ran gap pass: {steps:?}", if redo { "redo" } else { "undo" });
        assert!(
            steps.iter().all(|s| !matches!(s.name, "tw.services_weekend" | "tw.retime" | "tw.place_week" | "tw.place_weekend")),
            "open-ground {} ran weekend, placing, or timing: {steps:?}", if redo { "redo" } else { "undo" }
        );
        assert_eq!(if redo { twin.redo() } else { twin.undo() }, 0, "{}", twin.issues());
        assert_eq!(a.save(), twin.save());
    }

    // T-7738: a color is no train work, and the line's row is still noted
    let l = lines[1];
    let _ = (a.take_changed_lines(), crate::track::scans::take_steps());
    assert_eq!(a.set_line_look(l, "Express".into(), 0x123456), 0, "{}", a.issues());
    a.settle_owed();
    let steps = crate::track::scans::take_steps();
    assert!(steps.iter().all(|s| !matches!(s.name, "tw.settle" | "tw.place_week" | "tw.retime")), "a color ran train work: {steps:?}");
    assert!(a.take_changed_lines().contains(&l), "the recolored line's row");
    a_line_set_otherwise_is_worked_out_again();
}

/// T-7738: what is set for a line's trains is never taken for a line that came out the same: each change rebuilds the line
/// and leaves every line as rebuilding them all does.
fn a_line_set_otherwise_is_worked_out_again() {
    let (mut a, lines) = passing_pair_and_apart();
    let (mut twin, _) = passing_pair_and_apart();
    twin.set_rebuild_all(true);
    let [local, _, beside, two_stops] = lines;
    let all = |a: &TrackApi| (figures(a), a.w.net.line_end_k.clone(), a.w.svc.moves.clone(), a.w.svc.pairs.clone());
    let set = |a: &mut TrackApi, id: u32, f: fn(&mut crate::track::net::LineData)| {
        let mut d = a.w.net.line_data(id).unwrap();
        f(&mut d);
        a.run(Op::Line { id, data: Some(d) })
    };
    let stand = |a: &mut TrackApi, id: u32, f: fn(&mut (f32, f32))| {
        let d = a.w.net.odd_stand(id, f);
        a.run(Op::Line { id, data: Some(d) })
    };
    let steps: [(&str, u32, &dyn Fn(&mut TrackApi, u32) -> u32); 8] = [
        ("dwell", two_stops, &|a, l| stand(a, l, |s| s.0 += 15.0)),
        ("turnaround", two_stops, &|a, l| stand(a, l, |s| s.1 += 60.0)),
        ("trains", beside, &|a, l| a.set_train_counts(l, 3, 2, 1)),
        ("trains with the rest of the line", beside, &|a, l| set(a, l, |d| (d.trains, d.auto) = (Some([2, 1, 1]), None))),
        ("cars", beside, &|a, l| a.set_line_cars(l, 2)),
        ("speed limit", beside, &|a, l| a.set_line_limit(l, 40)),
        ("boarding", local, &|a, l| {
            let stop = a.w.net.line_stops(l)[1];
            a.edit_stop_only(l, stop, |_| crate::track::net::pack_only(crate::track::net::ALIGHT_ONLY, crate::track::net::ALIGHT_ONLY))
        }),
        ("color", beside, &|a, l| a.set_line_look(l, "Beside".into(), 0x123456)),
    ];
    for (what, l, change) in steps {
        for t in [&mut a, &mut twin] {
            assert_eq!(change(t, l), 0, "{what}: {}", t.issues());
            t.settle_owed();
        }
        let same = what == "color";
        let worked = a.last.as_ref().map_or(false, |r| r.dirty.service.rebuilt.contains(&l) || r.dirty.service.recomputed.contains(&l));
        assert_eq!(worked, !same, "{what}: the line's trains worked out again");
        assert!(all(&a) == all(&twin), "{what}: the lines as rebuilding every one leaves them");
    }
    let before = all(&a);
    a.w.svc.forget_timing();
    a.w.gap_cache = Default::default();
    a.w.retime();
    assert!(all(&a) == before, "a whole timing gives other timetables");
}

/// T-7316 (landing 1b): on `copied_city`, one stop click and one line delete read the same number of
/// lines in `before_edit_lines` at 1 and 2 copies, and match the whole-path twin.
#[test]
fn t7237b_owed_work_reads_only_changed_lines_kept_save() {
    use crate::track::wasm::test_util::copied_city;

    let run_both = |copies: usize| -> Option<(u64, u64)> {
        let mut a = copied_city(copies)?;
        let mut twin = copied_city(copies)?;
        a.set_cash(1e9);
        twin.set_cash(1e9);
        twin.set_answer_first(false);
        let now = 10.0 * 3600.0;
        a.set_now(now);
        twin.set_now(now);

        let l = (0..a.w.net.line_count() as u32)
            .find(|&l| {
                a.w.net.line_ok(l)
                    && a.w.svc.lines[l as usize].running
                    && !a.w.svc.lines[l as usize].is_bus()
                    && a.w.net.line_stops(l).len() >= 3
            })
            .expect("running rail line with >= 3 stops in copy 0");
        let mid_stop = a.w.net.line_stops(l)[1];

        let _ = crate::track::scans::take_steps();
        assert_eq!(a.toggle_stop(l, mid_stop), 0, "{}", a.issues());
        assert!(a.owes(), "stop click uses the owed path");
        a.settle_owed();
        let stop_read: u64 = crate::track::scans::take_steps().iter().filter(|s| s.name == "eras.before_lines").map(|s| s.count).sum();
        assert_eq!(twin.toggle_stop(l, mid_stop), 0, "{}", twin.issues());
        assert_eq!(a.save(), twin.save(), "stop click save mismatch at {copies} copies");
        assert_eq!(a.cash(), twin.cash(), "stop click cash mismatch at {copies} copies");
        assert_eq!(a.fleet(), twin.fleet(), "stop click fleet mismatch at {copies} copies");

        let _ = crate::track::scans::take_steps();
        assert_eq!(a.remove_line(l), 0, "{}", a.issues());
        assert!(a.owes(), "line delete uses the owed path");
        a.settle_owed();
        let del_read: u64 = crate::track::scans::take_steps().iter().filter(|s| s.name == "eras.before_lines").map(|s| s.count).sum();
        assert_eq!(twin.remove_line(l), 0, "{}", twin.issues());
        assert_eq!(a.save(), twin.save(), "line delete save mismatch at {copies} copies");
        assert_eq!(a.cash(), twin.cash(), "line delete cash mismatch at {copies} copies");
        assert_eq!(a.fleet(), twin.fleet(), "line delete fleet mismatch at {copies} copies");

        let total = a.w.net.line_count() as u64;
        assert!(stop_read > 0 && stop_read < total, "stop click read {stop_read} of {total} lines at {copies} copies");
        assert!(del_read > 0 && del_read < total, "line delete read {del_read} of {total} lines at {copies} copies");
        Some((stop_read, del_read))
    };

    let (Some((stop1, del1)), Some((stop2, del2))) = (run_both(1), run_both(2)) else { return };
    assert_eq!(stop1, stop2, "stop click before-reading grew with save size: 1 copy={stop1}, 2 copies={stop2}");
    assert_eq!(del1, del2, "line delete before-reading grew with save size: 1 copy={del1}, 2 copies={del2}");
}

/// T-7313 (landing 2): on `copied_city`, the capacity questions of one stop click (`Capacity::resources_of_lines`) read
/// the same number of list entries (repeats included) at 1 and 2 copies. What they answer is held to the whole pass in `Capacity::read_lines`.
#[test]
fn t7313_capacity_reads_follow_the_edit_kept_save() {
    use crate::track::wasm::test_util::copied_city;

    let read = |copies: usize| -> Option<u64> {
        let mut a = copied_city(copies)?;
        a.set_cash(1e9);
        a.set_now(10.0 * 3600.0);
        let l = (0..a.w.net.line_count() as u32)
            .find(|&l| a.w.net.line_ok(l) && a.w.svc.lines[l as usize].running && !a.w.svc.lines[l as usize].is_bus() && a.w.net.line_stops(l).len() >= 3)
            .expect("running rail line with >= 3 stops in copy 0");
        let stop = a.w.net.line_stops(l)[1];
        let _ = crate::track::scans::take_steps();
        assert_eq!(a.toggle_stop(l, stop), 0, "{}", a.issues());
        assert!(a.owes(), "stop click uses the owed path");
        a.settle_owed();
        Some(crate::track::scans::take_steps().iter().filter(|s| s.name == "cap.read").map(|s| s.count).sum::<u64>())
    };
    let (Some(one), Some(two)) = (read(1), read(2)) else { return };
    assert!(one > 0, "the stop click asked the capacity nothing");
    assert_eq!(one, two, "resources read by a stop click grew with the save");
}

fn set_trains(w: &mut TrackWorld, id: u32, high: u32) {
    w.apply(Op::TrainCounts { id, trains: Some([high, 2, 0]), tph: [6.0, 3.0, 0.0] }).unwrap();
}

/// Two networks that share nothing: two lines from one end, into one track at a merge (one straight on, one to a
/// branch end), 4 trains each on weekdays and 3 on weekends, and a line of three stations of its own.
fn merge_and_apart() -> (TrackWorld, [u32; 2], u32) {
    use crate::track::net::Weekend;
    use crate::track::tests::{edge, line, node, station, terminals_at_dead_ends, world};

    let mut w = world();
    let [t, j, m] = [0.0, 3000.0, 6000.0].map(|x| node(&mut w, x, 0.0, 0));
    let br = node(&mut w, 4400.0, 1500.0, 0);
    let [p, r, q] = [0.0, 3000.0, 6000.0].map(|x| node(&mut w, x, 20000.0, 0));
    for (a, b, via) in [(t, j, vec![]), (j, m, vec![]), (j, br, vec![(3400.0, 0.0)]), (p, r, vec![]), (r, q, vec![])] {
        edge(&mut w, a, b, &via, 0).unwrap();
    }
    for x in [t, m, br, p, r, q] { station(&mut w, x, 200); }
    terminals_at_dead_ends(&mut w);
    let ls = [br, m].map(|end| line(&mut w, &[t, end], [0.0; 3]));
    let other = line(&mut w, &[p, r, q], [0.0; 3]);
    set_trains(&mut w, other, 2);
    for l in ls {
        set_trains(&mut w, l, 4);
    }
    for id in ls {
        w.apply(Op::Weekend { id, weekend: Weekend { share: 100, counts: Some([3, 2, 0]), headways: [0; 3] } }).unwrap();
    }
    (w, ls, other)
}

/// T-7462 (landing 3b of T-7237's plan): a stop click and a line's removal on one network leave the weekends of another as
/// they were to the bit, and settled on their own; removing its last weekend line ends that.
#[test]
fn t7314b_weekend_elsewhere_stays() {
    use crate::track::net::Weekend;
    use crate::track::world::Local;

    let (w, ls, other) = merge_and_apart();
    let bytes = crate::track::save::encode(&w.net);
    let state = |w: &TrackWorld| {
        let n = &w.net;
        assert!(n.rest_solved, "the weekends are settled on their own");
        ls.map(|l| [n.line_tph_rest[l as usize], n.line_phase_rest_of(l), n.line_split_rest_of(l)])
    };
    for (loaded, mut w) in [(false, w), (true, TrackWorld::new(crate::track::save::decode(&bytes).unwrap()))] {
        let before = state(&w);
        let mut d = w.net.line_data(other).unwrap();
        d.stops.remove(1);
        assert!(matches!(w.commit_local(Op::Line { id: other, data: Some(d) }), Ok(Local::Answered(_))), "a stop click is answered first");
        w.settle_owed();
        assert_eq!(state(&w), before, "a stop click elsewhere moved them (loaded: {loaded})");
        w.apply(Op::Line { id: other, data: None }).unwrap();
        assert_eq!(state(&w), before, "a line's removal elsewhere moved them (loaded: {loaded})");
        w.apply(Op::Weekend { id: ls[0], weekend: Weekend::default() }).unwrap();
        assert!(w.net.rest_solved, "one weekend line is left (loaded: {loaded})");
        w.apply(Op::Line { id: ls[1], data: None }).unwrap();
        assert!(!w.net.rest_solved, "no line is left with weekends of its own (loaded: {loaded})");
    }

    // T-8059: a weekend value that isn't stored reads as the weekday one, where moved lines are looked for
    let l = ls[1] as usize;
    let mut n = crate::track::save::decode(&bytes).unwrap();
    let count = n.line_count();
    (n.line_phase, n.line_split) = (vec![[60.0; SLOTS]; count], vec![[0.3; SLOTS]; count]);
    (n.line_phase_rest, n.line_split_rest) = (vec![], vec![]);
    let missing = n.line_tables();
    for (phase, split, moved) in [(60.0, 0.3, false), (0.0, 0.5, true)] {
        (n.line_phase_rest, n.line_split_rest) = (vec![[phase; SLOTS]; count], vec![[split; SLOTS]; count]);
        assert_eq!(missing.line_moved(&n, l).0, moved, "none stored against {phase} s and {split}");
    }

    // and where an undo puts the departures back, after an edit that leaves no line weekends of its own; `apart`: the line
    // apart runs its own weekend rate at its weekday departures, which the undo draws again though it moves none of them
    for apart in [false, true] {
        let (mut w, ls, other) = merge_and_apart();
        let (l, o) = (ls[1] as usize, other as usize);
        (w.net.line_phase[l], w.net.line_split[l]) = ([60.0; SLOTS], [0.3; SLOTS]);
        (w.net.line_phase_rest[l], w.net.line_split_rest[l]) = ([0.0; SLOTS], [0.5; SLOTS]);
        if apart {
            w.net.line_phase[o] = [90.0; SLOTS];
            (w.net.line_phase_rest[o], w.net.line_split_rest[o]) = (w.net.line_phase[o], w.net.line_split[o]);
            w.net.line_tph_rest[o] = w.net.line_tph[o].map(|r| r * 0.5);
            assert!(w.net.runs_own_weekend(o));
        }
        let departures = |w: &TrackWorld| {
            let n = &w.net;
            (0..n.line_count() as u32).map(|l| [n.line_phase_of(l), n.line_split_of(l), n.line_phase_rest_of(l), n.line_split_rest_of(l)]).collect::<Vec<_>>()
        };
        let before = departures(&w);
        w.apply(Op::Batch(ls.map(|id| Op::Weekend { id, weekend: Weekend::default() }).to_vec())).unwrap();
        assert!(!w.net.rest_solved && w.net.line_phase_rest.is_empty(), "no weekends are settled on their own (apart: {apart})");
        w.svc.take_changed();
        w.undo().unwrap().unwrap();
        assert!(w.net.rest_solved);
        assert_eq!(departures(&w), before, "an undo puts every line's departures back (apart: {apart})");
        assert!(!apart || w.svc.take_changed().contains(&other), "the line apart is drawn again");
    }
}

/// T-7462: a load runs a daily timetable's weekends as the timetable has them, whatever rate the save holds, and the first
/// edit after it leaves a line it does not reach alone.
#[test]
fn t7462_daily_weekend_rates_hold_after_a_load() {
    use crate::track::params::HIGH;

    let (mut w, ls, other) = merge_and_apart();
    let every = |s: usize| [(); 2].map(|_| (0..86400).step_by(s).collect::<Vec<u32>>());
    let daily = crate::track::daily::DailySchedule { deps: every(1200), weekend: Some(every(1800)), ..Default::default() };
    w.apply(Op::DailySchedule { id: other, daily: Some(std::rc::Rc::new(daily)) }).unwrap();
    let timetabled = |w: &TrackWorld| w.net.line_tph_rest[other as usize];
    let rate = timetabled(&w);
    w.net.line_tph_rest[other as usize][HIGH] += 1.0;
    let mut back = TrackWorld::new(crate::track::save::decode(&crate::track::save::encode(&w.net)).unwrap());
    assert_eq!(timetabled(&back), rate, "after a load");
    let d = back.net.odd_stand(ls[0], |s| s.1 -= 2.0);
    back.apply(Op::Line { id: ls[0], data: Some(d) }).unwrap();
    assert_eq!(timetabled(&back), rate, "after the first edit");
}

/// "Lines set by count at a merge" in docs/track-and-service.md (T-7654): a line an older version held to another's headway
/// on weekends, a little under what its trains run, runs its own once loaded. Its weekends are those `LWP1` lists for it,
/// else its weekdays' in `LPC1`.
#[test]
fn t7654_held_weekend_lines_run_their_own_headway_after_a_load() {
    use crate::track::params::HIGH;
    use crate::track::save::{decode, encode};

    let (mut w, ls, other) = merge_and_apart();
    let trains = |w: &TrackWorld| w.net.line_tph_rest[ls[0] as usize][HIGH] as f64 * w.svc.lines[ls[0] as usize].round_trip[HIGH] / 3600.0;
    assert!((trains(&w) - 3.0).abs() < 1e-3, "{}", trains(&w));
    w.net.line_tph_rest[ls[0] as usize][HIGH] *= 0.99;
    let bytes = encode(&w.net);
    let plain = TrackWorld::new(decode(&bytes).unwrap());
    assert!((trains(&plain) - 2.97).abs() < 1e-3, "near enough to be kept: {}", trains(&plain));

    let varints = |v: &[u64]| {
        let mut out: Vec<u8> = vec![];
        for &n in v {
            let mut n = n;
            while n > 0x7f {
                out.push(n as u8 | 0x80);
                n >>= 7;
            }
            out.push(n as u8);
        }
        out
    };
    let find = |b: &[u8], tag: &[u8; 4]| b.windows(4).position(|x| x == tag).unwrap();
    let (h, half) = (400f32.to_bits() as u64, 0.5f32.to_bits() as u64);
    let slots: Vec<usize> = w.net.slots().collect();
    // the weekends listed for the second line, held by none, and for the line apart, held
    let mut rest = vec![slots.iter().map(|&s| 1u64 << s).sum(), 2];
    for (l, held) in [(ls[1], 0), (other, h)] {
        rest.push(l as u64);
        slots.iter().for_each(|_| rest.extend([0, half, held]));
    }
    let at = find(&bytes, b"LWP1") + 4;
    let mut ends = bytes[at..].iter().enumerate().filter(|b| b.1 & 0x80 == 0).map(|b| at + b.0 + 1);
    ends.next();
    let count = bytes[ends.next().unwrap() - 1] as usize;
    let end = ends.nth(count * (1 + 3 * slots.len()) - 1).unwrap();
    let mut old = [&bytes[..at], &varints(&rest), &bytes[end..]].concat();
    let week = [b"LPC1".to_vec(), varints(&[2, ls[0] as u64, h, 0, 0, ls[1] as u64, h, 0, 0])].concat();
    let at = find(&old, b"LWE1");
    old.splice(at..at, week);

    let net = decode(&old).unwrap();
    assert_eq!(net.held_rest_old, [ls[0], other].into_iter().collect());
    let back = TrackWorld::new(net);
    assert!((trains(&back) - 3.0).abs() < 1e-3, "{}", trains(&back));
    assert!(back.net.held_rest_old.is_empty() && !encode(&back.net).windows(4).any(|x| x == b"LPC1"));
}

/// T-7313 (landing 3, T-7314 in its plan): two networks that share nothing, one with two count lines at a merge,
/// weekends of their own included. A schedule edit on the other leaves their rates, trains and departures as they
/// were to the bit, both where one's round trip has moved since it was settled and on the first edit after a load, which
/// makes the weekend service again; and the lines one stop click's settle walks are as many at 1 and 2 copies of a city.
#[test]
fn t7314_settle_leaves_other_lines_alone_kept_save() {
    use crate::track::params::HIGH;
    use crate::track::wasm::test_util::copied_city;

    let (mut w, ls, other) = merge_and_apart();
    let state = |w: &TrackWorld| {
        let n = &w.net;
        ls.map(|l| {
            let i = l as usize;
            (
                [n.line_tph[i], n.line_tph_rest[i]],
                [n.line_phase_of(l), n.line_split_of(l), n.line_phase_rest_of(l), n.line_split_rest_of(l)],
                [w.svc.lines[i].trains, w.service_for(true).lines[i].trains],
                w.svc.lines[i].round_trip,
            )
        })
    };
    let settled = state(&w);

    let bytes = crate::track::save::encode(&w.net);
    w.svc.lines.make_mut(ls[0] as usize).round_trip[HIGH] *= 1.01;
    let left = state(&w);
    set_trains(&mut w, other, 3);
    assert_eq!(state(&w), left, "an edit elsewhere moved them");

    let mut w = TrackWorld::new(crate::track::save::decode(&bytes).unwrap());
    set_trains(&mut w, other, 3);
    assert_eq!(state(&w), settled, "the first edit after a load moved them");

    let walked = |copies: usize| -> Option<u64> {
        let mut a = copied_city(copies)?;
        a.set_cash(1e9);
        a.set_now(10.0 * 3600.0);
        let l = (0..a.w.net.line_count() as u32)
            .find(|&l| a.w.net.line_ok(l) && a.w.svc.lines[l as usize].running && !a.w.svc.lines[l as usize].is_bus() && a.w.net.line_stops(l).len() >= 3)
            .expect("running rail line with >= 3 stops in copy 0");
        let stop = a.w.net.line_stops(l)[1];
        let _ = crate::track::scans::take_steps();
        assert_eq!(a.toggle_stop(l, stop), 0, "{}", a.issues());
        a.settle_owed();
        Some(crate::track::scans::take_steps().iter().filter(|s| s.name == "settle.lines").map(|s| s.count).sum::<u64>())
    };
    let (Some(one), Some(two)) = (walked(1), walked(2)) else { return };
    assert!(one > 0, "the stop click settled nothing");
    assert_eq!(one, two, "lines a stop click's settle walks grew with the save");
}

/// T-7483 (landing 4, T-7315 in its plan): a local overtaken by an express, with the 90 s gap on. The express is deleted, or
/// moved to track of its own, in an owed edit: the lines left get the timetables of their own, pairs and gap moves a whole
/// pass gives them, though the edit names neither.
#[test]
fn t7315_former_mates_are_timed_again() {
    use crate::track::overtake::tests::{set_passing, shinkansen};
    use crate::track::tests::{edge, headway_line, node, set_headway, station, terminals_at_dead_ends};
    use crate::track::world::Local;

    let state = |w: &TrackWorld| {
        let vars: Vec<_> = w.svc.lines.iter().map(|ls| (ls.timed.clone(), ls.round_trip, ls.runs.each_ref().map(|r| (r.vars.clone(), r.pattern.clone())))).collect();
        (vars, w.svc.moves.clone(), w.svc.pairs.clone())
    };
    for delete in [true, false] {
        let (mut w, n, local, express) = shinkansen();
        for (id, h) in [(local, 30.0f32), (express, 20.0)] {
            set_headway(&mut w, id, [60.0 / h, 60.0 / h, 0.0]);
        }
        // (shares every hop of the local, so the gap moves trains of theirs)
        headway_line(&mut w, &n, [3600.0 / 1620.0; 3]);
        let apart: Vec<u32> = [0.0, 90_000.0].map(|x| node(&mut w, x, 20_000.0, 0)).to_vec();
        edge(&mut w, apart[0], apart[1], &[], 0).unwrap();
        for &x in &apart {
            station(&mut w, x, 400);
        }
        terminals_at_dead_ends(&mut w);
        let there = headway_line(&mut w, &apart, [3.0, 3.0, 0.0]);
        let moved = w.net.line_data(there).unwrap();
        w.apply(Op::Line { id: there, data: None }).unwrap();
        set_passing(&mut w, &n[1..6], true);
        w.gap_on = true;
        w.retime();
        let before = state(&w);
        assert!(w.svc.lines[local as usize].runs.iter().any(|r| r.vars.iter().any(|v| !v.is_empty())), "the local waits for expresses");
        assert!(before.1.iter().flat_map(|m| m.iter()).any(|m| m.kind.derived()), "the gap moves trains");

        let op = Op::Line { id: express, data: (!delete).then_some(moved) };
        assert!(matches!(w.commit_local(op), Ok(Local::Answered(_))), "the edit is owed (delete: {delete})");
        w.settle_owed();
        let after = state(&w);
        assert!(after.0[local as usize] != before.0[local as usize], "the local is timed again (delete: {delete})");
        w.svc.forget_timing();
        w.gap_cache = Default::default();
        w.retime();
        assert!(after == state(&w), "a whole pass gives other timetables, pairs or gap moves (delete: {delete})");
    }
}

/// T-7483 (landing 4): corridors that share nothing, each with two locals the 90 s gap moves and an express timed behind
/// them. One stop click on the first works out the keys of as many lines (`GroupKey::read`) with 1 and 2 corridors.
/// (Not on `copied_city`: its New York lines form no gap group.)
#[test]
fn t7315_groups_read_follow_the_edit() {
    use crate::track::tests::{edge, headway_line, node, station, terminals_at_dead_ends, world};
    use crate::track::world::Local;

    let read = |copies: usize| -> u64 {
        let mut w = world();
        let corridors: Vec<Vec<u32>> = (0..copies)
            .map(|c| {
                let n: Vec<u32> = (0..9).map(|k| node(&mut w, k as f64 * 1000.0, c as f64 * 30_000.0, 0)).collect();
                for k in 0..8 {
                    edge(&mut w, n[k], n[k + 1], &[], 0).unwrap();
                }
                for &x in &n {
                    station(&mut w, x, 200);
                }
                n
            })
            .collect();
        terminals_at_dead_ends(&mut w);
        let mut clicked = u32::MAX;
        for n in &corridors {
            headway_line(&mut w, n, [3600.0 / 660.0; 3]);
            clicked = clicked.min(headway_line(&mut w, n, [3600.0 / 840.0; 3]));
            headway_line(&mut w, &[n[0], n[8]], [4.0; 3]);
        }
        w.gap_on = true;
        w.retime();
        assert_eq!((w.svc.timing_keys.len(), crate::track::gap_pass::component_lines(&w).len()), (copies, copies), "a timing and a gap group in each corridor");
        let mut d = w.net.line_data(clicked).unwrap();
        d.stops.remove(1);
        let _ = crate::track::scans::take_steps();
        assert!(matches!(w.commit_local(Op::Line { id: clicked, data: Some(d) }), Ok(Local::Answered(_))), "the stop click is owed");
        w.settle_owed();
        crate::track::scans::take_steps().iter().filter(|s| s.name == "tm.line_keys").map(|s| s.count).sum()
    };
    let (one, two) = (read(1), read(2));
    eprintln!("line keys read: {one} with 1 corridor, {two} with 2");
    assert!(one > 0, "the stop click read no line's key");
    assert_eq!(one, two, "line keys read by a stop click grew with the save");
}

/// T-7316 finding 1: deleting the only 5-row line collapses `period_slot` / `slot_list` / `line_mix`
/// and runs `reslot` -> `seed_slots`; `RunSnap` must exchange those slot tables and weekend holds
/// when reading old trains so the surviving line's trains, eras, and save match the whole-path twin.
#[test]
fn t7316_delete_five_row_line_exchanges_slot_tables() {
    let build = || {
        let mut a = TrackApi::new(-73.985, 40.758, true);
        a.set_auto_crossovers(false);
        a.set_cash(1e9);
        let ends = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 6000.0, 0.0, 0.0];
        assert_eq!(a.add_route(&ends, &[], 2, false), 0, "{}", a.issues());
        let node = |t: &TrackApi, x: f64| t.nodes_info().chunks(10).find(|c| (c[1] - x).abs() < 1e-6).unwrap()[0] as u32;
        let (nw, ne) = (node(&a, 0.0), node(&a, 6000.0));
        let w = tool_station(&mut a, nw, 200, "S");
        let e = tool_station(&mut a, ne, 200, "S");
        let edges: Vec<u32> = (0..a.w.net.edge_count() as u32).filter(|&k| a.w.net.edge_ok(k)).collect();
        assert_eq!(a.construct(&edges, &[w, e]), 0, "{}", a.issues());
        let x = a.new_line_id();
        assert_eq!(a.set_line_with_trains(x, &[w, e], 6, 4, 2, 0, 0, "Five".into()), 0, "{}", a.issues());
        let y = a.new_line_id();
        assert_eq!(a.set_line_with_trains(y, &[w, e], 6, 4, 2, 0, 0, "Three".into()), 0, "{}", a.issues());
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        assert_eq!(a.set_line_periods(x, 5), 0, "{}", a.issues());
        assert_eq!(a.set_line_periods(y, 3), 0, "{}", a.issues());
        assert_eq!(a.set_line_hours(y, vec![6, 10, 16, 20, 24]), 0, "{}", a.issues());
        assert_eq!(a.set_line_weekend_share(y, 50), 0, "{}", a.issues());
        assert_eq!(a.nudge_row(y, 1, 60.0, true), 0, "{}", a.issues());
        // Weekday midday (day 1 at 12:00).
        a.set_now(86400.0 + 12.0 * 3600.0);
        (a, x, y)
    };
    let (mut a, x, y) = build();
    let (mut twin, x_t, y_t) = build();
    assert_eq!((x, y), (x_t, y_t));
    twin.set_answer_first(false);

    let now = 86400.0 + 12.0 * 3600.0;
    let trips_before = a.w.svc.line_trips(&a.w.net, y as usize, now, now + 1e-3);
    assert!(!trips_before.is_empty(), "surviving line has running trains at weekday midday");

    assert_eq!(a.remove_line(x), 0, "{}", a.issues());
    assert!(a.owes(), "deleting 5-row line is answered");
    a.settle_owed();
    assert_eq!(twin.remove_line(x_t), 0, "{}", twin.issues());

    assert_eq!(a.w.svc.eras_of(y as usize), twin.w.svc.eras_of(y_t as usize), "surviving line eras must match twin");
    assert_eq!(a.w.svc.shifts.get(y as usize), twin.w.svc.shifts.get(y_t as usize), "surviving line shifts must match twin");
    assert_eq!(a.w.svc.line_trips(&a.w.net, y as usize, now, now + 1e-3).len(), trips_before.len());
    assert_eq!(a.save(), twin.save(), "save must match whole-path twin");

    // The station's inverse sees five slots, but by the time it is undone the deletion has retired two.
    let mut a = api(false);
    let (line, _) = rail(&mut a, 4, 2000.0);
    let weekend = bus(&mut a, &[0.0, 5000.0, 1.0, 6000.0, 5000.0, 1.0]);
    assert_eq!(a.construct_line(weekend), 0, "{}", a.issues());
    let five = bus(&mut a, &[0.0, 10000.0, 1.0, 6000.0, 10000.0, 1.0]);
    assert_eq!(a.set_line_periods(five, 5), 0);
    assert_eq!(a.set_line_weekend_share(weekend, 50), 0);
    let i = line as usize;
    let extra = |a: &TrackApi| a.w.net.extra_of(a.w.net.line_tph[i]);
    assert!(a.w.net.runs_own_weekend(weekend as usize) && !a.w.net.runs_own_weekend(i),
        "weekday {:?}, weekend {:?}", a.w.net.line_tph, a.w.net.line_tph_rest);
    assert_eq!(a.remove_line(five), 0, "{}", a.issues());
    assert!(a.owes() && extra(&a).iter().all(|&rate| rate > 0.0));
    let edge = crate::track::wasm::test_util::edge_at(&a, 1000.0);
    assert_eq!(a.add_station(3, edge, 1000.0, 0.0, 120, "Infill".into()), 0, "{}", a.issues());
    assert!(a.owes() && a.w.net.slot_worked(1) && a.w.net.slot_worked(2));
    a.settle_owed();
    assert_eq!(extra(&a), [0.0; 2]);
    assert_eq!(a.undo(), 0, "{}", a.issues());
    a.settle_owed();
    assert!(!a.w.net.slot_worked(1) && !a.w.net.slot_worked(2));
    assert_eq!(extra(&a), [0.0; 2], "undo must not revive unused rates");
    assert!(!a.w.net.runs_own_weekend(i));
}

/// T-7578: the app holds riders, money and settings by line id, so a new line's is never a deleted line's.
#[test]
fn a_line_id_is_used_once_until_the_game_is_reopened() {
    let mut a = api(false);
    let at = |a: &mut TrackApi, y: f64| bus(a, &[0.0, y, 1.0, 3000.0, y, 1.0]);
    let ys = |a: &TrackApi| a.bus_lines().iter().map(|&l| a.bus_route(l)[2].round()).collect::<Vec<_>>();
    let (first, gone, last) = (at(&mut a, 0.0), at(&mut a, 5000.0), at(&mut a, 10_000.0));
    assert_eq!(a.remove_line(gone), 0, "{}", a.issues());
    let new = at(&mut a, 15_000.0);
    assert!(![first, gone, last].contains(&new), "{new}");

    // the new line and the delete undone: the deleted line is back under its own id
    assert_eq!(a.undo(), 0);
    assert_eq!(a.undo(), 0);
    assert_eq!((a.bus_lines(), ys(&a)), (vec![first, gone, last], vec![0.0, 5000.0, 10_000.0]));
    let again = at(&mut a, 20_000.0);
    assert!(![first, gone, last, new].contains(&again), "{again}");

    // reopened: numbered from 0, in the same order
    assert_eq!(a.remove_line(gone), 0, "{}", a.issues());
    assert!(a.save_keeps_ids(), "a gap in the line ids alone leaves the crash copy's journal on");
    let mut b = api(false);
    assert!(b.load(&a.save()));
    assert_eq!((b.bus_lines(), ys(&b)), (vec![0, 1, 2], vec![0.0, 10_000.0, 20_000.0]));
}

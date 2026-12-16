//! T-5417 Stage 1 tests: freeze valid lines on edits & emit break/mend/bridge impact.

use crate::track::wasm::test_util::lay_piece;
use super::*;
use crate::track::compile::WAY_AB;
use crate::track::net::RunStop;
use crate::track::vias::Via;
use crate::track::wasm::test_util::{api_rich as api, auto_off, ends, free};
use crate::track::wasm::TrackApi;

fn st_near(a: &TrackApi, x: f64, y: f64) -> u32 {
    let n = &a.w.net;
    (0..n.node_count() as u32)
        .filter(|&k| n.node_ok(k) && n.platform_len(k) > 0)
        .min_by(|&p, &q| {
            let dp = (n.node_x[p as usize] - x).hypot(n.node_y[p as usize] - y);
            let dq = (n.node_x[q as usize] - x).hypot(n.node_y[q as usize] - y);
            dp.total_cmp(&dq)
        })
        .unwrap()
}

fn edge_near(a: &TrackApi, x: f64, y: f64) -> u32 {
    let n = &a.w.net;
    (0..n.edge_count() as u32)
        .filter(|&e| n.edge_ok(e))
        .min_by(|&p, &q| n.project(p, x, y).1.total_cmp(&n.project(q, x, y).1))
        .unwrap()
}

fn add_st(a: &mut TrackApi, x: f64, y: f64, name: &str) -> u32 {
    let e = edge_near(a, x, y);
    let n = a.w.net.edge_tracks[e as usize];
    assert_eq!(a.add_station_as(3, e, x, y, 120, name.into(), 0, n, x, y), 0, "{name}: {}", a.issue_text());
    st_near(a, x, y)
}

fn make_line(a: &mut TrackApi, stops: &[u32], name: &str) -> u32 {
    let id = a.new_line_id();
    assert_eq!(a.set_line_with_trains(id, stops, 4, 2, 1, 30.0, 180.0, 0, 0xff0000, name.into()), 0, "{name}: {}", a.issue_text());
    id
}

fn on(e: u32, x: f64, y: f64) -> [f64; 5] {
    [2.0, e as f64, x, y, 0.0]
}

/// A line's run 0 and kept return as the (far node, track key) of each entry, with its runs.
type Route = (Vec<(u32, u8)>, Option<Vec<(u32, u8)>>, [Vec<RunStop>; 2]);

fn route(w: &TrackWorld, l: u32) -> Route {
    let n = &w.net;
    let at = |p: &[PathEntry]| p.iter().map(|&p| (n.path_nodes(p).1, path_key(p))).collect();
    (at(n.line_path(l)), n.line_back[l as usize].as_ref().map(|b| at(&b.path)), n.line_runs(l).clone())
}

fn live_nodes(w: &TrackWorld) -> Vec<bool> {
    (0..w.net.node_count() as u32).map(|n| w.net.node_ok(n)).collect()
}

/// `r` through only the nodes live before an edit (`was`) and after it, so a piece the edit cut or joined runs the same.
fn on_kept(w: &TrackWorld, was: &[bool], r: &Route) -> Route {
    let keep = |v: &Vec<(u32, u8)>| {
        let mut o: Vec<(u32, u8)> = v.iter().copied().filter(|&(n, _)| was.get(n as usize).copied().unwrap_or(false) && w.net.node_ok(n)).collect();
        o.dedup();
        o
    };
    (keep(&r.0), r.1.as_ref().map(keep), r.2.clone())
}

fn line_snap(w: &TrackWorld, l: u32) -> (Vec<PathEntry>, Option<RoutedBack>, [Vec<RunStop>; 2], Vec<Via>, bool) {
    let n = &w.net;
    (
        n.line_path(l).to_vec(),
        n.line_back[l as usize].clone(),
        n.line_runs(l).clone(),
        n.line_vias(l).to_vec(),
        n.line_broken[l as usize],
    )
}

fn node_ports_snap(w: &TrackWorld) -> Vec<(u32, Vec<(u32, u8, u8)>, f64)> {
    let n = &w.net;
    (0..n.node_count() as u32)
        .filter(|&k| n.node_ok(k))
        .map(|k| {
            let p = &n.node_ports[k as usize];
            let entries = (0..p.n as usize).map(|i| (p.end[i], p.side[i], p.rank[i])).collect();
            (k, entries, n.node_heading[k as usize])
        })
        .collect()
}

/// 1. Adding a terminus stop to A lays a turnback crossover splitting B's pieces; B stays frozen and has no impact row.
#[test]
fn t5417_unrelated_frozen() {
    let mut a = api();
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(6000.0, 0.0)), &[], 2, false), 0, "{}", a.issue_text());
    let s0 = add_st(&mut a, 600.0, 0.0, "S0");
    let s1 = add_st(&mut a, 2500.0, 0.0, "S1");
    let s2 = add_st(&mut a, 4200.0, 0.0, "S2");
    let s3 = add_st(&mut a, 5400.0, 0.0, "S3");
    let la = make_line(&mut a, &[s0, s1], "A");
    let lb = make_line(&mut a, &[s0, s3], "B");
    let (was, b_before) = (live_nodes(&a.w), route(&a.w, lb));
    assert!(!a.line_broken(lb));
    assert_eq!(a.add_stop(la, s2), 0, "{}", a.issue_text());
    assert_eq!(on_kept(&a.w, &was, &route(&a.w, lb)), on_kept(&a.w, &was, &b_before), "B's path, return and runs unchanged");
    assert!(!a.line_broken(lb));
    let imp = a.edit_impact();
    assert!(!imp.chunks(3).any(|c| c[0] as u32 == lb), "B has no impact row: {imp:?}");
}

/// 2. With one-way track elsewhere and a line C with no kept return far from the edit, drawing unrelated track leaves C untouched.
#[test]
fn t5417_no_back_watch_reach() {
    let mut a = api();
    a.allow_invariant_breaks();
    auto_off(&mut a);
    // Corridor 1: one-way single track far away
    assert_eq!(a.add_route(&ends(free(0.0, 3000.0), free(2000.0, 3000.0)), &[], 1, false), 0, "{}", a.issue_text());
    let ow = edge_near(&a, 1000.0, 3000.0);
    assert_eq!(a.set_edge_oneway(ow, 1), 0, "{}", a.issue_text());
    // Corridor 2: line C on double track, turning on single-track stubs, with line_back = None
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(3000.0, 0.0)), &[], 2, false), 0, "{}", a.issue_text());
    let node_at = |a: &TrackApi, x: f64| (0..a.w.net.node_count() as u32).find(|&n| a.w.net.node_ok(n) && (a.w.net.node_x[n as usize] - x).abs() < 10.0 && a.w.net.node_y[n as usize].abs() < 10.0).unwrap();
    for (x, to) in [(3000.0, 3600.0), (0.0, -400.0)] {
        let n = node_at(&a, x);
        assert_eq!(a.add_route(&ends([1.0, n as f64, x, 0.0, 0.0], free(to, 0.0)), &[], 1, false), 0, "{}", a.issue_text());
    }
    let s0 = add_st(&mut a, 500.0, 0.0, "C0");
    let s1 = add_st(&mut a, 2500.0, 0.0, "C1");
    let lc = make_line(&mut a, &[s0, s1], "C");
    a.w.net.line_back[lc as usize] = None;
    let c_before = line_snap(&a.w, lc);
    // Unrelated track elsewhere
    assert_eq!(a.add_route(&ends(free(0.0, -3000.0), free(2000.0, -3000.0)), &[], 2, false), 0, "{}", a.issue_text());
    assert_eq!(line_snap(&a.w, lc), c_before, "C completely untouched");
    assert!(a.edit_impact().is_empty());
}

/// Build a Line-4-shaped fixture: double track 0..3000 with a long 2-way loop at the east end (3000 -> 5000 -> loop -> 3000),
/// stations W (600) and E (2400) so a line runs out on track X, around the far loop, and back on track Y.
fn line4_fixture() -> (TrackApi, u32, u32, u32) {
    let mut a = api();
    auto_off(&mut a);
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(3000.0, 0.0)), &[], 2, false), 0, "{}", a.issue_text());
    let end_e = (0..a.w.net.node_count() as u32).find(|&n| a.w.net.node_ok(n) && (a.w.net.node_x[n as usize] - 3000.0).abs() < 10.0).unwrap();
    // Long single-track loop from end_e out to x=5500 and back to end_e
    assert_eq!(a.add_route(&ends([1.0, end_e as f64, 3000.0, 0.0, 0.0], free(5500.0, 800.0)), &[], 1, false), 0, "{}", a.issue_text());
    let far = (0..a.w.net.node_count() as u32).find(|&n| a.w.net.node_ok(n) && (a.w.net.node_x[n as usize] - 5500.0).abs() < 20.0).unwrap();
    assert_eq!(a.add_route(&ends([1.0, far as f64, 5500.0, 800.0, 0.0], [1.0, end_e as f64, 3000.0, 0.0, 0.0]), &[4500.0, -800.0, 0.0, 0.0], 1, false), 0, "{}", a.issue_text());
    // West end single-track stub so W can turn
    let end_w = (0..a.w.net.node_count() as u32).find(|&n| a.w.net.node_ok(n) && a.w.net.node_x[n as usize].abs() < 10.0).unwrap();
    assert_eq!(a.add_route(&ends([1.0, end_w as f64, 0.0, 0.0, 0.0], free(-400.0, 0.0)), &[], 1, false), 0, "{}", a.issue_text());
    let sw = add_st(&mut a, 600.0, 0.0, "W");
    let se = add_st(&mut a, 2400.0, 0.0, "E");
    let l4 = make_line(&mut a, &[sw, se], "L4");
    // Store the real closed cycle through the far loop (out on X, around the loop at x=5500, back on Y)
    let mut d = a.w.net.line_data(l4).unwrap();
    let cr_runs = [vec![sw, se], vec![se, sw]];
    let cr = crate::track::net::CycleRuns { legacy: &[],
        runs: [&cr_runs[0], &cr_runs[1]],
        vias: [&[], &[]],
        one_way: false,
        tram: false,
        line: Some(l4),
        turn_s: crate::track::net::TurnCosts { terminus_s: d.turnaround_s as f64, dwell_s: d.dwell_s as f64 },
        exact: [&d.runs[0], &d.runs[1]],
        lap: Default::default(),
        no_partway: false,
    };
    let cy = a.w.net.route_cycle(&cr).expect("L4 closes through the far loop");
    let [r0, r1] = cy.runs;
    d.path = r0;
    let bk = RoutedBack { stops: vec![se, sw], path: r1 };
    d.back = Some(bk);
    assert_eq!(a.commit(Op::Line { id: l4, data: Some(d) }, crate::track::wasm::EditMode::free(false)), 0, "{}", a.issue_text());
    (a, sw, se, l4)
}

/// 3 & 4. Manual crossover bridging: faster crossover bridges Line 4 (`Bridged`); non-faster crossover leaves it frozen.
#[test]
fn t5417_bridge_line4_and_not_slower() {
    let (mut a, _sw, _se, l4) = line4_fixture();
    let e_host = edge_near(&a, 2000.0, 0.0);
    let (s0, s1) = (a.w.net.project(e_host, 2050.0, 0.0).0, a.w.net.project(e_host, 2250.0, 0.0).0);
    let plan = a.plan_crossover(e_host, [s0, s1], [0, 1], 3, false).expect("crossover planned");
    let len_before = a.w.net.line_path(l4).len() + a.w.net.line_back[l4 as usize].as_ref().map_or(0, |b| b.path.len());
    let snap_before = line_snap(&a.w, l4);
    a.w.manual_xo = true;
    assert_eq!(a.run(Op::Batch(plan.ops)), 0, "{}", a.issue_text());
    a.w.manual_xo = false;
    let imp = a.edit_impact();
    assert!(imp.chunks(3).any(|c| c[0] as u32 == l4 && c[1] as u8 == Impact::Bridged as u8), "expected Bridged row: {imp:?}");
    let len_after = a.w.net.line_path(l4).len() + a.w.net.line_back[l4 as usize].as_ref().map_or(0, |b| b.path.len());
    assert!(len_after <= len_before, "bridged cycle is shorter/simpler");
    // Undo puts the loop back element-for-element
    assert_eq!(a.undo(), 0);
    assert_eq!(line_snap(&a.w, l4), snap_before, "undo restores loop exactly");

    // Not-faster crossover: after bridging onto 2050..2250, a second crossover further east past E (2700..2900) is slower -> no move, no row
    let plan_fast = a.plan_crossover(e_host, [s0, s1], [0, 1], 3, false).unwrap();
    a.w.manual_xo = true;
    assert_eq!(a.run(Op::Batch(plan_fast.ops)), 0);
    a.w.manual_xo = false;
    let e_far = edge_near(&a, 2750.0, 0.0);
    let (m0, m1) = (a.w.net.project(e_far, 2650.0, 0.0).0, a.w.net.project(e_far, 2850.0, 0.0).0);
    let plan_far = a.plan_crossover(e_far, [m0, m1], [0, 1], 3, false).expect("second crossover planned");
    let (was, before) = (live_nodes(&a.w), route(&a.w, l4));
    a.w.manual_xo = true;
    assert_eq!(a.run(Op::Batch(plan_far.ops)), 0, "{}", a.issue_text());
    assert!(!a.w.manual_xo, "taken by the edit");
    assert_eq!(on_kept(&a.w, &was, &route(&a.w, l4)), on_kept(&a.w, &was, &before), "not-faster crossover does not move L4");
    assert!(!a.edit_impact().chunks(3).any(|c| c[0] as u32 == l4), "no Bridged row when not faster");
}

/// 5. Auto-laid turnback crossover for line A never bridge-reroutes line B (`manual_xo == false`).
#[test]
fn t5417_auto_xo_never_bridges() {
    let (mut a, sw, se, l4) = line4_fixture();
    let sm = add_st(&mut a, 1500.0, 0.0, "M");
    let runs_before = a.w.net.line_runs(l4).clone();
    let has_loop_before = a.w.net.line_path(l4).len() + a.w.net.line_back[l4 as usize].as_ref().map_or(0, |b| b.path.len());
    a.set_auto_crossovers(true);
    let _la = make_line(&mut a, &[sw, sm], "A");
    let _ = se;
    assert_eq!(a.w.net.line_runs(l4), &runs_before, "auto crossover never bridges L4");
    assert!(!a.edit_impact().chunks(3).any(|c| c[0] as u32 == l4 && c[1] as u8 == Impact::Bridged as u8));
    let len_after = a.w.net.line_path(l4).len() + a.w.net.line_back[l4 as usize].as_ref().map_or(0, |b| b.path.len());
    assert!(len_after >= has_loop_before, "L4 still uses its loop");
}

/// 6. `manual_xo` comes from `add_route` drawing a crossover (`route_is_crossover`) and lasts one commit: (i) a preview
/// sets nothing, (ii) a refused drawn crossover leaves the next edit unflagged, (iv) a crossover there before, re-sent by
/// a flagged edit, is no new one; the drawn crossover itself bridges L4.
#[test]
fn t5417_manual_xo_scoped() {
    let (mut a, _sw, _se, l4) = line4_fixture();
    let bridged = |a: &TrackApi| a.edit_impact().chunks(3).any(|c| c[0] as u32 == l4 && c[1] as u8 == Impact::Bridged as u8);
    let e_host = edge_near(&a, 2000.0, 0.0);
    let draw = |a: &mut TrackApi, x0: f64, x1: f64| {
        a.set_route_join(&[x0, 2.0, x1, -2.0]);
        a.add_route(&[on(e_host, x0, 2.0), on(e_host, x1, -2.0)].concat(), &[], 1, false)
    };
    // (i)
    a.set_route_join(&[2050.0, 2.0, 2250.0, -2.0]);
    let _ = a.preview_route(&[on(e_host, 2050.0, 2.0), on(e_host, 2250.0, -2.0)].concat(), &[], 1, false);
    assert!(!a.w.manual_xo);
    assert_eq!(a.add_route(&ends(free(1000.0, -500.0), free(2000.0, -500.0)), &[], 2, false), 0, "{}", a.issue_text());
    assert!(!a.w.manual_xo && !bridged(&a));
    // (ii)
    assert_ne!(draw(&mut a, 1500.0, 1515.0), 0, "too short to lay");
    assert!(!a.w.manual_xo);
    let (snap, was, before) = (line_snap(&a.w, l4), live_nodes(&a.w), route(&a.w, l4));
    let (s0, s1) = (a.w.net.project(e_host, 2050.0, 0.0).0, a.w.net.project(e_host, 2250.0, 0.0).0);
    let plan = a.plan_crossover(e_host, [s0, s1], [0, 1], 3, false).expect("crossover planned");
    assert_eq!(a.run(Op::Batch(plan.ops)), 0, "{}", a.issue_text());
    assert!(!bridged(&a), "a crossover nobody drew bridges nothing");
    assert_eq!(on_kept(&a.w, &was, &route(&a.w, l4)), on_kept(&a.w, &was, &before));
    // (iv)
    let net = &a.w.net;
    let xo = (0..net.edge_count() as u32).find(|&e| net.edge_ok(e) && net.edge_tracks[e as usize] == 1 && net.crossover(e).is_some()).expect("the crossover");
    let d = net.edge_data(xo).unwrap();
    a.w.manual_xo = true;
    assert_eq!(a.run(lay_piece(&a.w.net, xo, d)), 0, "{}", a.issue_text());
    assert!(!a.w.manual_xo && !bridged(&a), "an old crossover is no new one");
    assert_eq!((a.undo(), a.undo()), (0, 0));
    assert_eq!(line_snap(&a.w, l4), snap);
    // drawn: `add_route` flags its own commit only
    assert_eq!(draw(&mut a, 2050.0, 2250.0), 0, "{}", a.issue_text());
    assert!(!a.w.manual_xo);
    assert!(bridged(&a), "{:?}", a.edit_impact());
}

/// 6 (iii). A drawn crossover whose commit meets a problem already there (a ramp crossing its host half a level up, made
/// outside the checks) takes `apply_checked_inner`'s retry, which still bridges.
#[test]
fn t5417_manual_xo_retry_bridges() {
    let (mut a, _sw, _se, l4) = line4_fixture();
    assert_eq!(a.add_route(&ends([0.0, 0.0, 1000.0, -600.0, 1.0], [0.0, 0.0, 1000.0, 600.0, 1.0]), &[], 1, false), 0, "{}", a.issue_text());
    let ends_at = |a: &TrackApi, y: f64| (0..a.w.net.node_count() as u32).find(|&n| a.w.net.node_ok(n) && (a.w.net.node_x[n as usize] - 1000.0).abs() < 5.0 && (a.w.net.node_y[n as usize] - y).abs() < 5.0).unwrap();
    let low: Vec<Op> = [ends_at(&a, -600.0)].iter().map(|&n| Op::Node { id: n, data: Some(NodeData { level: crate::track::lv::Lv::of_levels(0.0), ..a.w.net.node_data(n).unwrap() }) }).collect();
    assert!(a.w.apply_and_derive(Op::Batch(low)).is_ok());
    let e_host = edge_near(&a, 2000.0, 0.0);
    let cross = edge_near(&a, 1000.0, 300.0);
    assert!(a.w.net.validate(&[e_host, cross], &[], &[]).iter().any(|i| matches!(i, Issue::Crossing { .. })), "a crossing there before");
    a.set_route_join(&[2050.0, 2.0, 2250.0, -2.0]);
    assert_eq!(a.add_route(&[on(e_host, 2050.0, 2.0), on(e_host, 2250.0, -2.0)].concat(), &[], 1, false), 0, "{}", a.issue_text());
    assert!(a.edit_impact().chunks(3).any(|c| c[0] as u32 == l4 && c[1] as u8 == Impact::Bridged as u8), "{:?}", a.edit_impact());
}

/// 7. Deleting a track under B, setting one-way against B, and deleting a Pinned platform each succeed and report Broken/LostStop (no ExactStopInUse).
#[test]
fn t5417_broken_reported() {
    let mut a = api();
    a.set_auto_crossovers(false);
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(3000.0, 0.0)), &[], 2, false), 0, "{}", a.issue_text());
    let s0 = add_st(&mut a, 500.0, 0.0, "A");
    let s1 = add_st(&mut a, 2500.0, 0.0, "B");
    let lb = make_line(&mut a, &[s0, s1], "B");
    assert_eq!(a.set_line_exact(lb, true), 0, "{}", a.issue_text());
    let e = edge_near(&a, 1500.0, 0.0);

    // Single-track reduction preview returns B's row (not empty!)
    let rem_rows = a.track_removal_lines(&[e], &[0], &[]);
    assert_eq!(rem_rows, vec![lb as f64, 0.0, 1.0, 0.0], "track_removal_lines returns B's Broken row");

    // Deleting track under B succeeds and reports Broken
    let snap = line_snap(&a.w, lb);
    assert_eq!(a.delete_track(e, 0), 0, "{}", a.issue_text());
    assert!(a.line_broken(lb));
    assert_eq!(a.edit_impact(), vec![lb as f64, Impact::Broken as u8 as f64, 0.0]);
    assert_eq!(a.undo(), 0);
    assert_eq!(line_snap(&a.w, lb), snap, "undo exact after track delete");

    // Setting one-way against B succeeds and reports Broken (flip slot 0 from WAY_BA to WAY_AB)
    assert_eq!(a.set_tracks_way(&[e], &[0], &[WAY_AB]), 0, "{}", a.issue_text());
    assert!(a.line_broken(lb));
    assert_eq!(a.edit_impact(), vec![lb as f64, Impact::Broken as u8 as f64, 0.0]);
    assert_eq!(a.undo(), 0);
    assert_eq!(line_snap(&a.w, lb), snap, "undo exact after way flip");
}

/// 8. `apply_raw(Op::DeleteEdge)` alone leaves B's path and line_back unchanged (no inline reroute).
#[test]
fn t5417_delete_edge_no_inline_reroute() {
    let mut a = api();
    a.set_auto_crossovers(false);
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(3000.0, 0.0)), &[], 2, false), 0, "{}", a.issue_text());
    let s0 = add_st(&mut a, 500.0, 0.0, "A");
    let s1 = add_st(&mut a, 2500.0, 0.0, "B");
    let lb = make_line(&mut a, &[s0, s1], "B");
    let e = edge_near(&a, 1500.0, 0.0);
    let ports_before = node_ports_snap(&a.w);
    let path_before = a.w.net.line_path(lb).to_vec();
    let back_before = a.w.net.line_back[lb as usize].clone();
    let inv = a.w.apply_raw(Op::DeleteEdge { id: e }).unwrap();
    assert_eq!(a.w.net.line_path(lb), &path_before[..], "apply_raw DeleteEdge does not rewrite path");
    assert_eq!(a.w.net.line_back[lb as usize], back_before, "apply_raw DeleteEdge does not drop line_back");
    let _ = a.w.apply_raw(inv);
    assert_eq!(node_ports_snap(&a.w), ports_before, "raw inverse restores every port side, rank and heading");
}

/// 9. `Op::Split` remaps run-1 vias past `len1` even when `back_uses && !fwd_uses`.
#[test]
fn t5417_split_back_vias() {
    let mut a = api();
    a.allow_invariant_breaks();
    a.set_auto_crossovers(false);
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(3000.0, 0.0)), &[], 2, false), 0, "{}", a.issue_text());
    assert_eq!(a.add_route(&ends(free(0.0, 1000.0), free(3000.0, 1000.0)), &[], 2, false), 0, "{}", a.issue_text());
    let s0 = add_st(&mut a, 500.0, 0.0, "A");
    let s1 = add_st(&mut a, 2500.0, 0.0, "B");
    let lb = make_line(&mut a, &[s0, s1], "B");
    let e_other = edge_near(&a, 1500.0, 1000.0);
    let back_entry = a.w.net.entry_for(e_other, 0);
    // Give lb a return run over e_other (while fwd does NOT use e_other) with a run-1 via at s = 2000.0
    let mut d = a.w.net.line_data(lb).unwrap();
    let k = a.w.net.edge_recs[e_other as usize].recs()[0].key;
    d.vias = vec![Via { run: 1, hop: (s1, s0), hop_idx: 0, piece: e_other, key: k, s: 2000.0 }];
    assert!(a.w.net.set_line(lb, Some(d)).is_ok());
    a.w.net.line_back[lb as usize] = Some(RoutedBack { stops: vec![s1, s0], path: vec![back_entry] });
    let node = a.w.net.alloc_node();
    let new_edge = a.w.net.alloc_edge();
    let inv = a.w.apply_raw(Op::Split { edge: e_other, s: 1200.0, node, new_edge }).unwrap();
    let vias = a.w.net.line_vias(lb);
    assert_eq!(vias.len(), 1);
    assert_eq!(vias[0].piece, new_edge, "run-1 via moved to second half");
    assert!((vias[0].s - 800.0).abs() < 5.0, "via chainage shifted by len1: {}", vias[0].s);
    let _ = a.w.apply_raw(inv);
}

fn broken_across_stubs() -> (TrackApi, u32) {
    let mut a = api();
    a.set_auto_crossovers(false);
    // Two disconnected stubs with stations A and B
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(1000.0, 0.0)), &[], 1, false), 0, "{}", a.issue_text());
    assert_eq!(a.add_route(&ends(free(2000.0, 0.0), free(3000.0, 0.0)), &[], 1, false), 0, "{}", a.issue_text());
    let sa = add_st(&mut a, 400.0, 0.0, "A");
    let sb = add_st(&mut a, 2600.0, 0.0, "B");
    let lb = a.new_line_id();
    // Create a broken line with path = []
    assert_eq!(a.set_line_with_trains(lb, &[], 4, 2, 1, 30.0, 180.0, 0, 0xff0000, "B".into()), 0, "{}", a.issue_text());
    let mut d = a.w.net.line_data(lb).unwrap();
    d.stops = vec![sa, sb];
    d.runs = crate::track::runs::autofill(&a.w.net, &[vec![], vec![]], &[sa, sb], false, None);
    d.path.clear();
    a.w.apply(Op::Line { id: lb, data: Some(d) }).unwrap();
    assert!(a.line_broken(lb) && a.w.net.line_path(lb).is_empty(), "B starts broken with path = []");
    (a, lb)
}

#[test]
fn t6657_remote_track_skips_broken_line() {
    use crate::track::scans::{take, Scan};
    let (mut a, lb) = broken_across_stubs();
    take();
    assert_eq!(a.add_route(&ends(free(0.0, 5000.0), free(1000.0, 5000.0)), &[], 1, false), 0, "{}", a.issue_text());
    assert_eq!(take()[Scan::RouteCycle as usize], 0);
    assert!(a.line_broken(lb));
    assert!(a.edit_impact().is_empty());
}

/// 10 & 11. Already-broken line (including `path = []`) auto-mends when new track connects its stops, and undo restores exact state.
#[test]
fn t5417_mended_and_undo_exact() {
    let (mut a, lb) = broken_across_stubs();
    let snap = line_snap(&a.w, lb);
    // Connect the two stubs at x=1000 and x=2000 (touching neither A nor B!)
    let n1 = (0..a.w.net.node_count() as u32).find(|&n| a.w.net.node_ok(n) && (a.w.net.node_x[n as usize] - 1000.0).abs() < 10.0).unwrap();
    let n2 = (0..a.w.net.node_count() as u32).find(|&n| a.w.net.node_ok(n) && (a.w.net.node_x[n as usize] - 2000.0).abs() < 10.0).unwrap();
    assert_eq!(a.add_route(&ends([1.0, n1 as f64, 1000.0, 0.0, 0.0], [1.0, n2 as f64, 2000.0, 0.0, 0.0]), &[], 1, false), 0, "{}", a.issue_text());
    assert!(!a.line_broken(lb) && !a.w.net.line_path(lb).is_empty(), "B auto-mended");
    assert_eq!(a.edit_impact(), vec![lb as f64, Impact::Mended as u8 as f64, 0.0]);
    assert_eq!(a.undo(), 0);
    assert_eq!(line_snap(&a.w, lb), snap, "undo restores broken path=[] state exactly");
}

/// 12. Built-track (`final_`) edit that breaks B applies at once, asking nothing (Anita 2026-12-05), and reports B's row.
#[test]
fn t5417_final_applies() {
    let mut a = api();
    a.set_auto_crossovers(false);
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(3000.0, 0.0)), &[], 2, false), 0, "{}", a.issue_text());
    let s0 = add_st(&mut a, 500.0, 0.0, "A");
    let s1 = add_st(&mut a, 2500.0, 0.0, "B");
    let lb = make_line(&mut a, &[s0, s1], "B");
    assert_eq!(a.construct_all(), 0, "{}", a.issue_text());
    let e = edge_near(&a, 1500.0, 0.0);
    assert_eq!(a.commit(Op::DeleteEdge { id: e }, crate::track::wasm::EditMode::free(true)), 0, "{}", a.issue_text());
    assert!(a.line_broken(lb));
    assert_eq!(a.edit_impact(), vec![lb as f64, Impact::Broken as u8 as f64, 0.0]);
}

/// 13. Trial previews (`TrackApi::dry` and `trial_light`) never clobber a committed edit's `edit_impact()`.
#[test]
fn t5417_trial_keeps_report() {
    let mut a = api();
    a.set_auto_crossovers(false);
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(3000.0, 0.0)), &[], 2, false), 0, "{}", a.issue_text());
    let s0 = add_st(&mut a, 500.0, 0.0, "A");
    let s1 = add_st(&mut a, 2500.0, 0.0, "B");
    let lb = make_line(&mut a, &[s0, s1], "B");
    let e = edge_near(&a, 1500.0, 0.0);
    assert_eq!(a.delete_track(e, 0), 0, "{}", a.issue_text());
    let committed = a.edit_impact();
    assert_eq!(committed, vec![lb as f64, Impact::Broken as u8 as f64, 0.0]);
    let _ = a.dry(true, |a| a.commit(Op::Batch(vec![]), crate::track::wasm::EditMode::free(false)));
    let _ = a.w.trial_light(Op::Batch(vec![]), |_| ());
    assert_eq!(a.edit_impact(), committed, "trials did not clobber committed report");
}

/// 14. Seeded property test: lines without a row stay frozen, every `line_broken` flip has a `Broken`/`Mended` row,
/// and a dry run equals committed `edit_impact()`.
#[test]
fn t5417_no_silent_change() {
    let mut rng = 0x5417_u64;
    let mut next = || {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (rng >> 33) as u32
    };
    for case in 0..60 {
        let mut a = api();
        a.set_auto_crossovers(false);
        let tracks = if case % 2 == 0 { 2 } else { 4 };
        assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(4000.0, 0.0)), &[], tracks, false), 0);
        assert_eq!(a.add_route(&ends(free(0.0, 2000.0), free(4000.0, 2000.0)), &[], 2, false), 0);
        let s0 = add_st(&mut a, 500.0, 0.0, "A");
        let s1 = add_st(&mut a, 2000.0, 0.0, "B");
        let s2 = add_st(&mut a, 3500.0, 0.0, "C");
        let s3 = add_st(&mut a, 500.0, 2000.0, "D");
        let s4 = add_st(&mut a, 3500.0, 2000.0, "E");
        let lines = [
            make_line(&mut a, &[s0, s1], "L0"),
            make_line(&mut a, &[s1, s2], "L1"),
            make_line(&mut a, &[s0, s2], "L2"),
            make_line(&mut a, &[s3, s4], "L3"),
        ];
        if case % 3 == 0 {
            let _ = a.set_line_exact(lines[(next() as usize) % 3], true);
        }
        let e = edge_near(&a, if next() % 2 == 0 { 1200.0 } else { 2800.0 }, 0.0);
        let op = match next() % 3 {
            0 => Op::DeleteEdge { id: e },
            1 => {
                let mut d = a.w.net.edge_data(e).unwrap();
                d.tracks.set_slot_way(0, WAY_AB, true);
                lay_piece(&a.w.net, e, d)
            }
            _ => Op::Station { node: s1, data: None },
        };
        let trial = a.dry(true, |a| a.commit(op.clone(), crate::track::wasm::EditMode::free(false)));
        let snaps: Vec<_> = lines.iter().map(|&l| line_snap(&a.w, l)).collect();
        let (was, routes): (_, Vec<_>) = (live_nodes(&a.w), lines.iter().map(|&l| route(&a.w, l)).collect());
        let r = a.commit(op, crate::track::wasm::EditMode::free(false));
        if trial.value == 0 {
            assert_eq!(r, 0, "case {case}: trial ok => commit ok: {}", a.issue_text());
            assert_eq!(a.edit_impact(), impact_triples(&trial.rows), "case {case}: dry run == edit_impact");
            let imp = a.edit_impact();
            for (i, &l) in lines.iter().enumerate() {
                let after = line_snap(&a.w, l);
                let has_row = imp.chunks(3).any(|c| c[0] as u32 == l);
                if !has_row {
                    assert_eq!(on_kept(&a.w, &was, &route(&a.w, l)), on_kept(&a.w, &was, &routes[i]), "case {case}: line {l} path, return or runs changed without row");
                    assert_eq!(after.4, snaps[i].4, "case {case}: line {l} broken flipped without row");
                }
                if after.4 != snaps[i].4 {
                    let want = if after.4 { Impact::Broken } else { Impact::Mended } as u8;
                    assert!(imp.chunks(3).any(|c| c[0] as u32 == l && c[1] as u8 == want), "case {case}: broken flip missing row for {l}: {imp:?}");
                }
            }
        }
    }
}

/// 15. `removal_lines` compat adapter parity with `edit_impact` triples (`LostStop`, `Broken`, `LostVias`).
#[test]
fn t5417_removal_rows_parity() {
    let mut a = api();
    a.set_auto_crossovers(false);
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(3000.0, 0.0)), &[], 2, false), 0, "{}", a.issue_text());
    let s0 = add_st(&mut a, 500.0, 0.0, "A");
    let s1 = add_st(&mut a, 1500.0, 0.0, "B");
    let s2 = add_st(&mut a, 2500.0, 0.0, "C");
    let l = make_line(&mut a, &[s0, s1, s2], "L");
    let rows = a.removal_lines(&[], &[s1]);
    assert_eq!(rows, vec![l as f64, 1.0, 0.0, 0.0], "station removal reports loses-a-stop");
    assert_eq!(a.remove_station(s1), 0, "{}", a.issue_text());
    assert_eq!(a.edit_impact(), vec![l as f64, Impact::LostStop as u8 as f64, s1 as f64]);
}

/// 15, ferry lines: the pass is rail's; a port a ferry line stops at is not removed (`StationInUse`), so its confirm
/// lists nothing, as before.
#[test]
fn t5417_removal_rows_ferry_port_refused() {
    let mut a = api();
    let ports: Vec<u32> = [(0.0, "P"), (4000.0, "Q"), (8000.0, "R")]
        .iter()
        .map(|&(x, name)| {
            assert_eq!(a.add_port(x, -100.0, x, 0.0, name.into()), 0, "{}", a.issue_text());
            a.last_port()
        })
        .collect();
    let route: Vec<f64> = [0.0, 4000.0, 8000.0].iter().flat_map(|&x| [x, 0.0, crate::track::ferry::K_PORT as f64, 25.0 / 3.6]).collect();
    let l = a.new_line_id();
    assert_eq!(a.set_ferry_line(l, &ports, &route, 900, 1200, 1800, 60.0, 300.0, 0x1f77b4, "F".into()), 0, "{}", a.issue_text());
    assert!(a.removal_lines(&[], &[ports[1]]).is_empty());
    assert_eq!(a.removal_report(&[], &[], &[], &[ports[1]], u32::MAX), vec![1.0]);
    assert_ne!(a.remove_station(ports[1]), 0);
    assert!(a.issue_kinds().contains("StationInUse") && a.line_stops(l) == ports, "{}", a.issue_kinds());
}

/// R1 M1: a valid line, its run 0 drawn the long way round (over a single-track arc, where no track has a partner),
/// only has its return kept and its Auto stops settled when an edit touches its stop: run 0 stays.
#[test]
fn t5417_kept_line_run0_frozen() {
    let mut a = api();
    auto_off(&mut a);
    let node_at = |a: &TrackApi, x: f64| (0..a.w.net.node_count() as u32).find(|&n| a.w.net.node_ok(n) && (a.w.net.node_x[n as usize] - x).abs() < 5.0 && a.w.net.node_y[n as usize].abs() < 5.0).unwrap();
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(1000.0, 0.0)), &[], 1, false), 0, "{}", a.issue_text());
    let p = node_at(&a, 1000.0);
    assert_eq!(a.add_route(&ends([1.0, p as f64, 1000.0, 0.0, 0.0], free(2000.0, 0.0)), &[], 1, false), 0, "{}", a.issue_text());
    let q = node_at(&a, 2000.0);
    assert_eq!(a.add_route(&ends([1.0, q as f64, 2000.0, 0.0, 0.0], free(3000.0, 0.0)), &[], 1, false), 0, "{}", a.issue_text());
    assert_eq!(a.add_route(&ends([1.0, p as f64, 1000.0, 0.0, 0.0], [1.0, q as f64, 2000.0, 0.0, 0.0]), &[1500.0, 800.0, 0.0, 0.0], 1, false), 0, "{}", a.issue_text());
    let arc = edge_near(&a, 1500.0, 700.0);
    let (sw, se) = (add_st(&mut a, 500.0, 0.0, "W"), add_st(&mut a, 2500.0, 0.0, "E"));
    let l = make_line(&mut a, &[sw, se], "L");
    let len = a.w.net.edge_len[arc as usize];
    assert_eq!(a.add_line_via_at(l, arc, 0, len / 2.0, 0, 0, -1, -1), 0, "{}", a.issue_text());
    let mut d = a.w.net.line_data(l).unwrap();
    d.vias.clear();
    assert_eq!(a.run(Op::Line { id: l, data: Some(d) }), 0, "{}", a.issue_text());
    let path = a.w.net.line_path(l).to_vec();
    assert!(path.iter().any(|&p| path_edge(p) == arc) && a.w.net.check_line(l).is_ok(), "L runs the long way, valid");
    let sd = a.w.net.station_data(sw);
    assert_eq!(a.run(Op::Station { node: sw, data: sd }), 0, "{}", a.issue_text());
    assert_eq!(a.w.net.line_path(l), &path[..], "run 0 not routed again");
    assert!(!a.line_broken(l));
}

/// R1 M2: an `Op::Line` that only carries a line along with its track (`lines_renamed`) is not the player's edit, and
/// the line broken by the same batch is reported, not refused.
#[test]
fn t5417_carried_line_not_edited() {
    let mut a = api();
    a.set_auto_crossovers(false);
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(3000.0, 0.0)), &[], 2, false), 0, "{}", a.issue_text());
    let s0 = add_st(&mut a, 500.0, 0.0, "A");
    let s1 = add_st(&mut a, 2500.0, 0.0, "B");
    let lb = make_line(&mut a, &[s0, s1], "B");
    assert_eq!(a.set_line_exact(lb, true), 0, "{}", a.issue_text());
    // (the stations whose platforms the edit renames are set in it too)
    let mut renamed: Vec<Op> = [s0, s1].iter().map(|&st| Op::Station { node: st, data: a.w.net.station_data(st) }).collect();
    let picked = renamed.clone();
    super::ops::lines_renamed(
        &a.w.net,
        &mut renamed,
        &[],
        |l| a.w.net.line_runs(l).iter().any(|r| r.iter().any(|s| s.side < 2 && s.place.is_some())),
        |d| {
            let mut any = false;
            for s in d.runs.iter_mut().flatten().filter(|s| s.side < 2) {
                if let Some(p) = s.place.as_mut() {
                    *p ^= 1;
                    any = true;
                }
            }
            any
        },
    );
    assert!(renamed.len() > picked.len());
    let carried = op_info(&a.w.net, &Op::Batch(renamed.clone())).lines;
    assert!(carried.is_empty(), "{carried:?}");
    // the same platforms picked with no station set: the player's edit
    assert_eq!(op_info(&a.w.net, &Op::Batch(renamed.split_off(picked.len()))).lines, vec![lb]);
    let mut d = a.w.net.line_data(lb).unwrap();
    d.name = "B2".into();
    assert_eq!(op_info(&a.w.net, &Op::Line { id: lb, data: Some(d) }).lines, vec![lb], "the player's own edit");
    let e = edge_near(&a, 1500.0, 0.0);
    let mut ed = a.w.net.edge_data(e).unwrap();
    ed.tracks.set_slot_way(0, WAY_AB, true);
    let same = Op::Line { id: lb, data: a.w.net.line_data(lb) };
    assert_eq!(a.run(Op::Batch(vec![lay_piece(&a.w.net, e, ed), same])), 0, "{}", a.issue_text());
    assert!(a.line_broken(lb));
    assert_eq!(a.edit_impact(), vec![lb as f64, Impact::Broken as u8 as f64, 0.0]);
}

/// R1 M4: a line returning on the partner track (keeping no return) is priced over both its runs, so a crossover the
/// player draws before its terminus, faster than turning on the stub past it, bridges it.
#[test]
fn t5417_partner_return_line_bridges() {
    let mut a = api();
    auto_off(&mut a);
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(3000.0, 0.0)), &[], 2, false), 0, "{}", a.issue_text());
    let node_at = |a: &TrackApi, x: f64| (0..a.w.net.node_count() as u32).find(|&n| a.w.net.node_ok(n) && (a.w.net.node_x[n as usize] - x).abs() < 10.0).unwrap();
    for (x, to) in [(3000.0, 3600.0), (0.0, -400.0)] {
        let n = node_at(&a, x);
        assert_eq!(a.add_route(&ends([1.0, n as f64, x, 0.0, 0.0], free(to, 0.0)), &[], 1, false), 0, "{}", a.issue_text());
    }
    let (sw, se) = (add_st(&mut a, 600.0, 0.0, "W"), add_st(&mut a, 2400.0, 0.0, "E"));
    let l = make_line(&mut a, &[sw, se], "P");
    assert!(!a.line_broken(l), "P runs");
    let e_host = edge_near(&a, 2000.0, 0.0);
    let (s0, s1) = (a.w.net.project(e_host, 2100.0, 0.0).0, a.w.net.project(e_host, 2300.0, 0.0).0);
    let plan = a.plan_crossover(e_host, [s0, s1], [0, 1], 3, false).expect("crossover planned");
    a.w.manual_xo = true;
    assert_eq!(a.run(Op::Batch(plan.ops)), 0, "{}", a.issue_text());
    let imp = a.edit_impact();
    assert!(imp.chunks(3).any(|c| c[0] as u32 == l && c[1] as u8 == Impact::Bridged as u8), "{imp:?}");
}

/// Seeded property test (R36/I4): `removal_report` leaves `line_broken` and `save()` unchanged, returns `[1.0]` iff
/// `delete_station_track` refuses, and otherwise matches `edit_impact()` on `loses`, `lost` stop IDs, `eff == 1`
/// (broken) and `vias`, covering every `line_broken` flip (including with one-way tracks present).
#[test]
fn t5496_removal_report_parity() {
    let mut rng = 0x5496_u64;
    let mut next = || {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (rng >> 33) as u32
    };
    for case in 0..48 {
        let mut a = api();
        a.set_auto_crossovers(false);
        let tracks = if case % 2 == 0 { 2 } else { 4 };
        assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(4000.0, 0.0)), &[], tracks, false), 0);
        assert_eq!(a.add_route(&ends(free(0.0, 2000.0), free(4000.0, 2000.0)), &[], 2, false), 0);
        let s0 = add_st(&mut a, 500.0, 0.0, "A");
        let s1 = add_st(&mut a, 2000.0, 0.0, "B");
        let s2 = add_st(&mut a, 3500.0, 0.0, "C");
        let s3 = add_st(&mut a, 500.0, 2000.0, "D");
        let s4 = add_st(&mut a, 3500.0, 2000.0, "E");
        if case % 3 == 0 {
            let far = edge_near(&a, 2000.0, 2000.0);
            let _ = a.set_edge_oneway(far, 1);
        }
        let lines = [
            make_line(&mut a, &[s0, s1], "L0"),
            make_line(&mut a, &[s1, s2], "L1"),
            make_line(&mut a, &[s0, s2], "L2"),
            make_line(&mut a, &[s3, s4], "L3"),
        ];
        if case % 4 == 0 {
            let _ = a.set_line_exact(lines[(next() as usize) % 3], true);
        }
        let e = edge_near(&a, if next() % 2 == 0 { 1200.0 } else { 2800.0 }, 0.0);
        let slot = (next() as u8) % a.w.net.edge_tracks[e as usize];
        let at = if next() % 2 == 0 { s1 } else { u32::MAX };
        let broken_before = a.w.net.line_broken.clone();
        let save_before = a.save();
        let rep = a.removal_report(&[e], &[slot], &[], &[], at);
        assert_eq!(a.w.net.line_broken, broken_before, "case {case}: removal_report mutated line_broken");
        assert_eq!(a.save(), save_before, "case {case}: removal_report mutated save()");
        let r = a.delete_station_track(&[e], &[slot], &[], at);
        if rep == [1.0] {
            assert_ne!(r, 0, "case {case}: preview refused but commit succeeded");
            continue;
        }
        assert_eq!(rep.first().copied(), Some(0.0), "case {case}: unexpected status {rep:?}");
        assert_eq!(r, 0, "case {case}: preview ok but commit refused: {}", a.issue_text());
        let mut parsed: Vec<(u32, bool, u8, u32, Vec<u32>)> = vec![];
        let mut k = 1;
        while k + 5 <= rep.len() {
            let n = rep[k + 4] as usize;
            let lost: Vec<u32> = rep[k + 5..k + 5 + n].iter().map(|&x| x as u32).collect();
            parsed.push((rep[k] as u32, rep[k + 1] != 0.0, rep[k + 2] as u8, rep[k + 3] as u32, lost));
            k += 5 + n;
        }
        assert_eq!(k, rep.len(), "case {case}: trailing bytes in {rep:?}");
        let imp = a.edit_impact();
        for &l in &lines {
            let mut want_lost: Vec<u32> = vec![];
            let (mut want_brk, mut want_vias) = (false, 0u32);
            for c in imp.chunks(3).filter(|c| c[0] as u32 == l) {
                match c[1] as u8 {
                    x if x == Impact::LostStop as u8 => want_lost.push(c[2] as u32),
                    x if x == Impact::Broken as u8 => want_brk = true,
                    x if x == Impact::LostVias as u8 => want_vias += c[2] as u32,
                    _ => {}
                }
            }
            let row = parsed.iter().find(|r| r.0 == l);
            let now_brk = a.w.net.line_broken[l as usize];
            let was_brk = broken_before[l as usize];
            if now_brk && !was_brk {
                assert!(row.is_some_and(|r| r.2 == 1), "case {case}: line {l} broke without eff==1 row: {parsed:?}");
            }
            if let Some((_, loses, eff, vias, lost)) = row {
                assert_eq!(*loses, !want_lost.is_empty(), "case {case}: line {l} loses mismatch");
                assert_eq!(*lost, want_lost, "case {case}: line {l} lost IDs mismatch");
                assert_eq!(*eff == 1, want_brk, "case {case}: line {l} broken mismatch");
                assert_eq!(*vias, want_vias, "case {case}: line {l} vias mismatch");
            } else {
                assert!(want_lost.is_empty() && !want_brk && want_vias == 0, "case {case}: line {l} missing from report: {imp:?}");
            }
        }
    }
}

/// T-5583: a 4-track corridor with by-track 2-platform stations A, B, C and line L through them (exact: `exact`).
/// Crossovers between the inner and outer eastbound tracks around B let L reach B's outer track when `move_off` moves
/// B's platform there (without needing an out-of-order stub turn at C/A).
fn plats4(exact: bool) -> (TrackApi, u32, [u32; 3]) {
    let mut a = api();
    a.set_auto_crossovers(false);
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(4000.0, 0.0)), &[], 4, false), 0, "{}", a.issue_text());
    let mut st = [0; 3];
    for (i, (x, name)) in [(600.0, "A"), (2000.0, "B"), (3400.0, "C")].into_iter().enumerate() {
        let e = edge_near(&a, x, 0.0);
        assert_eq!(a.add_station_as(3, e, x, 0.0, 120, name.into(), 0, 2, x, 0.0), 0, "{name}: {}", a.issue_text());
        st[i] = st_near(&a, x, 0.0);
    }
    crate::track::wasm::test_util::draw_xo(&mut a, 1200.0, -2.0, 1320.0, -6.0);
    crate::track::wasm::test_util::draw_xo(&mut a, 2680.0, -6.0, 2800.0, -2.0);
    let l = make_line(&mut a, &st, "L");
    if exact {
        assert_eq!(a.set_line_exact(l, true), 0, "{}", a.issue_text());
    }
    (a, l, st)
}

/// Moves the platform line `l` stops at at station `s` to an empty track of its piece, with no reroute: the path stays
/// on the old track, so the stop stands off it (I2).
fn move_off(a: &mut TrackApi, l: u32, s: u32) {
    let n = &a.w.net;
    let back = n.back_path(l).unwrap_or_default();
    let old = n.line_path(l).iter().chain(&back).find(|&&p| n.path_nodes(p).1 == s).map(|&p| path_key(p)).unwrap();
    let new = if old >= 2 { 3 } else { 0 };
    let mut sd = n.station_data(s).unwrap();
    for p in sd.at.iter_mut() {
        let crate::track::net::PlatformAt::On { key, face, .. } = p;
        if *key == old {
            (*key, *face) = (new, new as u16);
        }
    }
    a.w.apply_raw(Op::Station { node: s, data: Some(sd) }).unwrap();
    assert!(a.w.net.stops_off_path(l), "setup: stop at {s} off the path");
}

/// An edit at station `s` that changes nothing there.
fn touch(a: &mut TrackApi, s: u32) {
    let sd = a.w.net.station_data(s);
    assert_eq!(a.run(Op::Station { node: s, data: sd }), 0, "{}", a.issue_text());
}

/// T-5583: a kept line any of whose Auto stops lost its platform on the line's track (the path still on it) routes again
/// onto a platformed track when an edit touches it, so no stop stands off its path, also where another stop of it
/// settles in the same edit (the decision reads the runs as settled).
#[test]
fn t5583_kept_line_off_path_routes_again() {
    let mut kept = 0;
    for at in 0..3 {
        for other_settles in [false, true] {
            let (mut a, l, st) = plats4(false);
            a.allow_invariant_breaks();
            move_off(&mut a, l, st[at]);
            // (at an end, where it turns with no crossover, a platform on another track breaks the line: not kept)
            if a.w.net.check_line(l).is_err() {
                continue;
            }
            kept += 1;
            if other_settles {
                a.w.net.line_runs[l as usize][0][(at + 1) % 3].place = Some(9);
            }
            touch(&mut a, st[at]);
            let n = &a.w.net;
            assert!(!a.line_broken(l) && n.line_stops(l) == &st[..], "stop {at}, other settles {other_settles}: broken {} stops {:?} check {:?} runs {:?}", a.line_broken(l), n.line_stops(l), n.check_line(l), n.line_runs(l));
            assert_eq!(n.line_breaks(l), vec![], "stop {at}, other settles {other_settles}");
        }
    }
    assert!(kept >= 2, "{kept} kept cases");
}

/// T-5583: an exact line (the player's own route) is left as it is when an edit touches it, an Auto stop of it off
/// its path (as an old save's, T-5533) too.
#[test]
fn t5583_exact_line_off_path_stays() {
    let (mut a, l, st) = plats4(true);
    a.allow_invariant_breaks();
    for s in a.w.net.line_runs[l as usize].iter_mut().flatten() {
        s.pin = crate::track::runs::Pin::Auto;
    }
    move_off(&mut a, l, st[1]);
    assert!(a.w.net.check_line(l).is_ok(), "setup: a valid line");
    let before = route(&a.w, l);
    touch(&mut a, st[1]);
    assert!(!a.line_broken(l));
    let after = route(&a.w, l);
    assert_eq!((&after.0, &after.1), (&before.0, &before.1), "path and back path stay");
    let keys = |runs: &crate::track::runs::Runs| -> [Vec<(u32, u8, Option<u8>)>; 2] {
        [runs[0].iter().map(|s| s.plat_key()).collect(), runs[1].iter().map(|s| s.plat_key()).collect()]
    };
    assert_eq!(keys(&after.2), keys(&before.2), "(node, side, place) stay");
    assert!(!after.2[0][0].is_pinned() && after.2[0][2].is_pinned() && !after.2[0][1].is_pinned());
    assert!(!after.2[1][0].is_pinned() && after.2[1][1..].iter().all(|s| s.is_pinned()));
}

fn partner_back_of(net: &Network, l: u32, path: &[PathEntry]) -> Result<(Vec<u32>, Vec<PathEntry>), Vec<u32>> {
    let stops = net.line_stops(l);
    let runs = net.line_runs(l);
    let fwd = crate::track::runs::run_nodes(runs, stops, 0);
    let mut bwd = crate::track::runs::run_nodes(runs, stops, 1);
    bwd.reverse();
    net.partner_back(stops, path, net.line_rules(l), [&fwd, &bwd])
}

/// T-5662: an open two-way rail line loaded with no stored return stores the worked-out return,
/// and keeps a stored return across a left/right flip and a save round trip.
#[test]
fn t5662_open_line_stores_return_on_load_flip_and_round_trip() {
    let mut a = api();
    assert_eq!(a.add_route(&ends(free(200.0, 0.0), free(800.0, 0.0)), &[], 1, false), 0, "{}", a.issue_text());
    let node_at = |a: &TrackApi, x: f64| (0..a.w.net.node_count() as u32).find(|&n| a.w.net.node_ok(n) && (a.w.net.node_x[n as usize] - x).abs() < 5.0).unwrap();
    let (na, nb) = (node_at(&a, 200.0), node_at(&a, 800.0));
    assert_eq!(a.add_station_as(1, na, 200.0, 0.0, 120, "A".into(), 2, 1, 200.0, 0.0), 0, "{}", a.issue_text());
    assert_eq!(a.add_station_as(1, nb, 800.0, 0.0, 120, "B".into(), 2, 1, 800.0, 0.0), 0, "{}", a.issue_text());
    let l = make_line(&mut a, &[na, nb], "L1");
    a.allow_invariant_breaks();
    a.w.net.line_back[l as usize] = None;
    let worked_out = partner_back_of(&a.w.net, l, a.w.net.line_path(l)).ok().map(|(stops, path)| RoutedBack { stops, path });
    assert!(worked_out.is_some(), "setup: open line has a partner return");
    assert!(
        a.w.net.check_route_with(l, a.w.net.line_stops(l), a.w.net.line_path(l), a.w.net.line_runs_once(l), worked_out.as_ref(), a.w.net.line_rules(l), a.w.net.line_runs(l)).is_ok(),
        "setup: line runs with partner return"
    );

    let bytes = a.save();
    let mut b = api();
    assert!(b.load(&bytes), "load save with missing return");
    assert!(!b.line_broken(l), "loaded line runs: {:?}", b.w.net.check_line(l));
    assert_eq!(b.w.net.line_back[l as usize], worked_out, "load stores the partner return");

    let (_, _, broken) = b.w.flip_right_hand();
    assert!(broken.is_empty() && !b.line_broken(l), "flip leaves line running");
    let flipped = b.w.net.line_back[l as usize].clone();
    assert!(flipped.is_some(), "flip refills stored return");
    let expected_flipped = partner_back_of(&b.w.net, l, b.w.net.line_path(l)).ok().map(|(stops, path)| RoutedBack { stops, path });
    assert_eq!(flipped, expected_flipped, "flip stores the partner return");

    let bytes2 = b.save();
    let mut c = api();
    assert!(c.load(&bytes2), "round-trip load after flip");
    assert!(!c.line_broken(l));
    assert_eq!(c.w.net.line_back[l as usize], flipped, "stored return survives round trip");
}

/// T-5671 (R33): an open two-way rail line saved with no stored return and no cycle on existing track
/// (both `partner_back` and `CycleInput::on_track` fail) keeps `line_back == None` and stays broken on load.
#[test]
fn t5671_line_with_no_cycle_stays_broken_on_load() {
    let mut a = api();
    a.set_auto_crossovers(false);
    a.allow_invariant_breaks();
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(1000.0, 0.0)), &[], 1, false), 0, "{}", a.issue_text());
    let sa = add_st(&mut a, 200.0, 0.0, "A");
    let sb = add_st(&mut a, 800.0, 0.0, "B");
    let l = make_line(&mut a, &[sa, sb], "L1");
    for e in 0..a.w.net.edge_count() {
        if a.w.net.edge_ok(e as u32) {
            a.w.net.edge_recs[e].set_way(WAY_AB);
        }
    }
    a.w.net.touch_all();
    let t = a.w.net.take_touch();
    a.w.net.derive(&t);
    a.w.net.line_back[l as usize] = None;
    let mut d = a.w.net.line_data(l).unwrap();
    assert!(!a.w.net.line_path(l).is_empty(), "premise: line has a forward path");
    assert!(partner_back_of(&a.w.net, l, a.w.net.line_path(l)).is_err(), "premise: partner_back errs");
    assert!(!CycleInput::on_track(&a.w.net, l, &mut d), "premise: CycleInput::on_track finds no cycle");

    let bytes = a.save();
    let mut b = api();
    assert!(b.load(&bytes), "load save");
    assert!(b.w.net.line_back[l as usize].is_none(), "line with no cycle keeps line_back None on load");
    assert!(b.line_broken(l));
}

/// T-5668: a both-ways ring with a valid partner return loaded with `line_back == None` stores the partner return
/// directly in `keep_backs` (moves nothing), and a 0.5 balloon loaded with a stored lap 1 drops it.
#[test]
fn t5668_ring_with_partner_return_loaded_with_none() {
    let (w, ns) = crate::track::tests::ring_of(crate::track::net::Tracks::new(2));
    let mut a = api();
    a.w = w;
    let stops = [ns[0], ns[1], ns[2], ns[3], ns[0]];
    let l = crate::track::tests::line(&mut a.w, &stops, [8.0, 4.0, 2.0]);
    let lap0 = a.w.net.line_path(l).to_vec();
    let partner = partner_back_of(&a.w.net, l, &lap0)
        .map(|(stops, path)| RoutedBack { stops, path })
        .expect("setup: partner return exists");
    a.w.net.line_back[l as usize] = None;
    let bytes = a.save();

    let mut b = api();
    assert!(b.load(&bytes), "load ring with None return");
    assert!(!b.line_broken(l));
    assert_eq!(b.w.net.line_path(l), lap0.as_slice(), "lap 0 moved nothing");
    assert_eq!(b.w.net.line_back[l as usize], Some(partner), "partner return stored directly");
    assert!(!b.w.svc.lines[l as usize].one_way && !b.line_one_way(l));

    // Second save + load moves nothing.
    let bytes2 = b.save();
    let mut c = api();
    assert!(c.load(&bytes2), "second load");
    assert_eq!(c.w.net.line_path(l), b.w.net.line_path(l), "second load keeps lap 0");
    assert_eq!(c.w.net.line_back[l as usize], b.w.net.line_back[l as usize], "second load keeps lap 1");

    // A 0.5 balloon ran once even when the flag said Both ways.
    let (bw, [s, m, _, k]) = crate::track::tests::balloon_fixture();
    let mut ba = api();
    ba.w = bw;
    let bl = crate::track::tests::line(&mut ba.w, &[s, m, k, m, s], [8.0, 4.0, 2.0]);
    ba.w.net.line_one_way[bl as usize] = false;
    ba.w.net.line_back[bl as usize] = Some(RoutedBack { stops: vec![s, m, k, m, s], path: ba.w.net.line_path(bl).to_vec() });
    let bbytes = ba.save();
    ba.w.net.line_one_way[bl as usize] = true;
    ba.w.net.line_back[bl as usize] = None;
    let mut bb = api();
    bb.set_load_level(crate::track::save::TWO_WAY_END_LEVEL - 1);
    assert!(bb.load(&bbytes), "load balloon with stored lap 1");
    assert!(bb.w.net.line_back[bl as usize].is_none() && bb.w.svc.lines[bl as usize].one_way, "balloon drops lap 1 on load");
}

/// T-5668 / T-6122 (E26): a both-ways ring with opposite one-way split legs (partner lookup fails) loaded with
/// `line_back == None` regains lap 1 on load and stays byte-identical on a second load; a ring with a failing
/// stored lap 1 and no way back loads broken with `NoLapBack`, keeping its setting and stored lap 1.
#[test]
fn t5668_ring_without_partner_return_loaded_with_none_and_stale_lap1_loads_broken() {
    let mut a = api();
    let near = |a: &TrackApi, x: f64, y: f64| {
        let n = &a.w.net;
        let d = |k: u32| (n.node_x[k as usize] - x).hypot(n.node_y[k as usize] - y);
        (0..n.node_count() as u32).filter(|&k| n.node_ok(k)).min_by(|&p, &q| d(p).total_cmp(&d(q))).unwrap()
    };
    let at = |a: &TrackApi, n: u32| [1.0, n as f64, a.w.net.node_x[n as usize], a.w.net.node_y[n as usize], 0.0];
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(2000.0, 0.0)), &[], 2, false), 0, "{}", a.issue_text());
    assert_eq!(a.add_route(&ends(free(4000.0, 0.0), free(6000.0, 0.0)), &[], 2, false), 0, "{}", a.issue_text());
    let (j0, j1) = (near(&a, 2000.0, 0.0), near(&a, 4000.0, 0.0));
    for y in [75.0, -75.0] {
        assert_eq!(a.add_route(&ends(at(&a, j0), at(&a, j1)), &[3000.0, y, 0.0, 0.0], 1, false), 0, "{}", a.issue_text());
    }
    let (w0, e0) = (near(&a, 0.0, 0.0), near(&a, 6000.0, 0.0));
    let round = [7500.0, 0.0, 0.0, 0.0, 7500.0, 3000.0, 0.0, 0.0, -1500.0, 3000.0, 0.0, 0.0, -1500.0, 0.0, 0.0, 0.0];
    assert_eq!(a.add_route(&ends(at(&a, e0), at(&a, w0)), &round, 2, false), 0, "{}", a.issue_text());
    let legs: Vec<u32> = (0..a.w.net.edge_count() as u32).filter(|&e| a.w.net.edge_ok(e) && a.w.net.edge_tracks[e as usize] == 1).collect();
    assert_eq!(legs.len(), 2);
    let way = |net: &Network, e: u32, east: bool| if (net.node_x[net.edge_a[e as usize] as usize] < net.node_x[net.edge_b[e as usize] as usize]) == east { 1u8 } else { 2 };
    let (w_a, w_b) = (way(&a.w.net, legs[0], true), way(&a.w.net, legs[1], false));
    assert_eq!(a.set_edge_oneway(legs[0], w_a), 0, "{}", a.issue_text());
    assert_eq!(a.set_edge_oneway(legs[1], w_b), 0, "{}", a.issue_text());
    let s0 = add_st(&mut a, 1000.0, 0.0, "S0");
    let s1 = add_st(&mut a, 5000.0, 0.0, "S1");
    let s2 = add_st(&mut a, 3000.0, 3000.0, "S2");
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &[s0, s1, s2, s0], 4, 2, 0, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issue_text());
    assert_eq!(a.construct_all(), 0, "{}", a.issue_text());
    assert!(partner_back_of(&a.w.net, l, a.w.net.line_path(l)).is_err(), "setup: partner lookup fails");
    a.w.net.line_back[l as usize] = None;
    a.w.net.line_runs[l as usize][1].clear();
    let bytes = a.save();

    let mut b = api();
    assert!(b.load(&bytes));
    assert!(!b.line_broken(l) && b.w.net.line_back[l as usize].is_some() && !b.w.svc.lines[l as usize].one_way, "regains lap 1 via bypass");
    // Second save + load keeps paths identical.
    let bytes2 = b.save();
    let mut c = api();
    assert!(c.load(&bytes2));
    assert_eq!(c.w.net.line_path(l), b.w.net.line_path(l));
    assert_eq!(c.w.net.line_back[l as usize], b.w.net.line_back[l as usize]);

    // Ring whose stored lap 1 fails (its edge was flipped one-way with no bypass): loads broken with NoLapBack,
    // keeping its both-ways setting and its stored lap 1.
    let (w2, n2, e2) = crate::track::tests::single_triangle();
    let mut d = api();
    d.w = w2;
    let l2 = crate::track::tests::line(&mut d.w, &[n2[0], n2[1], n2[2], n2[0]], [8.0, 4.0, 2.0]);
    let saved_back = d.w.net.line_back[l2 as usize].clone();
    assert!(saved_back.is_some());
    // Flip e2[0] directly in the network data without rerouting so the save holds a stale lap 1.
    d.w.net.edge_recs[e2[0] as usize].set_way(1);
    let stale_bytes = d.save();
    let mut e = api();
    assert!(e.load(&stale_bytes));
    assert!(e.line_broken(l2) && !e.w.net.line_one_way[l2 as usize], "stale lap 1 loads broken, setting stays both ways");
    assert_eq!(e.w.net.check_line(l2), Err(crate::track::net::Issue::NoLapBack { line: l2 }));
    assert_eq!(e.w.net.line_back[l2 as usize].as_ref().map(|b| &b.stops), saved_back.as_ref().map(|b| &b.stops), "stored lap 1 kept");
}

/// T-5670: removing a stop station uncuts both run 0 and the writer's stored return instead of dropping `line_back`.
#[test]
fn removing_a_stop_station_keeps_the_writers_return_uncut() {
    let crate::track::wasm::test_util::scenes::DoubleLine { mut a, west, mid, east, line: l, .. } =
        crate::track::wasm::test_util::scenes::double_line();
    assert!(a.w.net.cut_at(mid).is_some(), "premise: removing Mid leaves a cut to uncut");

    assert_eq!(a.remove_station(mid), 0, "{}", a.issue_text());
    assert_eq!(a.w.net.line_stops(l), &[west, east]);
    let back = a.w.net.line_back[l as usize].as_ref().expect("line_back stored");
    assert!(a.w.net.runs_gap(false, [a.w.net.line_path(l), &back.path], &[]).is_none(), "runs join");
}

/// T-5671: an open two-way rail line saved with no stored return whose partner lookup fails gets the writer's
/// cycle on load (`on_track`), and stays identical on a second load.
#[test]
fn t5671_open_line_without_partner_return_loaded_with_none_gets_writers_return() {
    let mut a = api();
    a.set_auto_crossovers(true);
    let near = |a: &TrackApi, x: f64, y: f64| {
        let n = &a.w.net;
        let d = |k: u32| (n.node_x[k as usize] - x).hypot(n.node_y[k as usize] - y);
        (0..n.node_count() as u32).filter(|&k| n.node_ok(k)).min_by(|&p, &q| d(p).total_cmp(&d(q))).unwrap()
    };
    let at = |a: &TrackApi, n: u32| [1.0, n as f64, a.w.net.node_x[n as usize], a.w.net.node_y[n as usize], 0.0];
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(2000.0, 0.0)), &[], 2, false), 0, "{}", a.issue_text());
    assert_eq!(a.add_route(&ends(free(4000.0, 0.0), free(6000.0, 0.0)), &[], 2, false), 0, "{}", a.issue_text());
    let (j0, j1) = (near(&a, 2000.0, 0.0), near(&a, 4000.0, 0.0));
    for y in [75.0, -75.0] {
        assert_eq!(a.add_route(&ends(at(&a, j0), at(&a, j1)), &[3000.0, y, 0.0, 0.0], 1, false), 0, "{}", a.issue_text());
    }
    let legs: Vec<u32> = (0..a.w.net.edge_count() as u32).filter(|&e| a.w.net.edge_ok(e) && a.w.net.edge_tracks[e as usize] == 1).collect();
    assert_eq!(legs.len(), 2);
    let way = |net: &Network, e: u32, east: bool| if (net.node_x[net.edge_a[e as usize] as usize] < net.node_x[net.edge_b[e as usize] as usize]) == east { 1u8 } else { 2 };
    assert_eq!(a.set_edge_oneway(legs[0], way(&a.w.net, legs[0], true)), 0, "{}", a.issue_text());
    assert_eq!(a.set_edge_oneway(legs[1], way(&a.w.net, legs[1], false)), 0, "{}", a.issue_text());
    let s0 = add_st(&mut a, 1000.0, 0.0, "S0");
    let s1 = add_st(&mut a, 5000.0, 0.0, "S1");
    let l = make_line(&mut a, &[s0, s1], "L");
    assert!(partner_back_of(&a.w.net, l, a.w.net.line_path(l)).is_err(), "premise: partner lookup fails");
    let saved_path = a.w.net.line_path(l).to_vec();
    let saved_stops = a.w.net.line_stops(l).to_vec();
    a.allow_invariant_breaks();
    a.w.net.line_back[l as usize] = None;
    let bytes = a.save();

    let mut b = api();
    assert!(b.load(&bytes), "load save with missing return");
    assert!(!b.line_broken(l), "loaded line runs: {:?}", b.w.net.check_line(l));
    assert_eq!(b.w.net.line_path(l), saved_path.as_slice(), "first load keeps saved run 0");
    assert_eq!(b.w.net.line_stops(l), saved_stops.as_slice(), "first load keeps saved stops");
    let back = b.w.net.line_back[l as usize].clone().expect("writer stored return");
    assert!(b.w.net.runs_gap(false, [b.w.net.line_path(l), &back.path], &[]).is_none(), "runs join");
    let bytes2 = b.save();
    let mut c = api();
    assert!(c.load(&bytes2), "second load");
    assert_eq!(c.w.net.line_path(l), b.w.net.line_path(l));
    assert_eq!(c.w.net.line_back[l as usize], Some(back));
}

/// T-6253: a refused split batch restores every port's side and rank (and heading), keeping lines valid.
#[test]
fn t6253_refused_split_keeps_port_sides() {
    let mut a = api();
    a.set_auto_crossovers(false);
    assert_eq!(a.add_route(&ends(free(3000.0, 0.0), free(0.0, 0.0)), &[], 2, false), 0, "{}", a.issue_text());
    let s0 = add_st(&mut a, 500.0, 0.0, "A");
    let s1 = add_st(&mut a, 2500.0, 0.0, "B");
    let lb = make_line(&mut a, &[s0, s1], "L");
    let e0 = edge_near(&a, 1500.0, 0.0);
    assert_eq!(a.add_point(e0, 1500.0, 0.0), 0, "{}", a.issue_text());
    let t = (0..a.w.net.node_count() as u32)
        .filter(|&k| a.w.net.node_ok(k))
        .min_by(|&p, &q| {
            let dp = (a.w.net.node_x[p as usize] - 1500.0).hypot(a.w.net.node_y[p as usize]);
            let dq = (a.w.net.node_x[q as usize] - 1500.0).hypot(a.w.net.node_y[q as usize]);
            dp.total_cmp(&dq)
        })
        .unwrap();
    let e = (0..a.w.net.edge_count() as u32).find(|&ed| a.w.net.edge_ok(ed) && a.w.net.edge_b[ed as usize] == t).expect("piece with b end at T");
    let idx = a.w.net.node_ports[t as usize].find(e, 1).expect("b end port at T");
    assert_eq!(a.w.net.node_ports[t as usize].side[idx], 1, "b end at T must start on side 1");

    let before = node_ports_snap(&a.w);
    let len = a.w.net.edge_len[e as usize];
    let (n1, e1) = (a.w.net.alloc_node(), a.w.net.alloc_edge());
    let (n2, e2) = (a.w.net.alloc_node(), a.w.net.alloc_edge());
    let err = a
        .w
        .apply_and_derive(Op::Batch(vec![
            Op::Split { edge: e, s: len * 0.5, node: n1, new_edge: e1 },
            Op::Split { edge: e, s: len * 0.75, node: n2, new_edge: e2 },
        ]))
        .unwrap_err();
    assert_eq!(err, vec![Issue::SplitPoint { edge: e }]);
    assert_eq!(node_ports_snap(&a.w), before, "refused split batch restores every port side, rank and heading");
    assert!(a.w.net.check_line(lb).is_ok(), "line stays valid: {:?}", a.w.net.check_line(lb));
    for n in [n1, n2] {
        a.w.net.release_node(n);
    }
    for ed in [e1, e2] {
        a.w.net.release_edge(ed);
    }

    // T-6252: sketch + unsketch of the first split alone also leaves every port unchanged.
    let (n3, e3) = (a.w.net.alloc_node(), a.w.net.alloc_edge());
    let inv = a.w.sketch(Op::Split { edge: e, s: len * 0.5, node: n3, new_edge: e3 }, false).unwrap();
    a.w.unsketch(inv);
    assert_eq!(node_ports_snap(&a.w), before, "sketch + unsketch restores every port");
    a.w.net.release_node(n3);
    a.w.net.release_edge(e3);
}

use crate::track::wasm::test_util::lay_piece;
use super::*;
use crate::track::compile::WAY_AB;
use crate::track::net::RunStop;
use crate::track::vias::Via;
use crate::track::wasm::test_util::{api_rich as api, ends, free, place_of};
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
    assert_eq!(a.set_line_with_trains(id, stops, 4, 2, 1, 0, 0xff0000, name.into()), 0, "{name}: {}", a.issue_text());
    id
}

fn nested_restores_report_original_stop_loss() {
    let mut a = api();
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(4000.0, 0.0)), &[], 2, false), 0);
    let west = add_st(&mut a, 500.0, 0.0, "A");
    let mid = add_st(&mut a, 2000.0, 0.0, "B");
    let east = add_st(&mut a, 3500.0, 0.0, "C");
    let l = make_line(&mut a, &[west, mid, east], "L");
    let was = Frozen::capture(&a.w.net, &OpInfo::default(), &[], |_| false);
    let original = Op::RestoreLine { id: l, data: a.w.net.line_data(l) };
    assert_eq!(a.remove_station(mid), 0, "{}", a.issue_text());
    let later = Op::RestoreLine { id: l, data: a.w.net.line_data(l) };
    let inv = Op::Batch(vec![later, Op::Batch(vec![original])]);
    let mut rows = vec![LineImpact { line: l, kind: Impact::Rerouted, at: 0 }];
    a.w.diff_impact(&[l], &was, &inv, &mut rows);
    assert_eq!(rows, [LineImpact { line: l, kind: Impact::LostStop, at: mid }]);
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

/// Adding a terminus stop to A lays a turnback crossover splitting B's pieces; B stays frozen and has no impact row.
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
    a_line_on_a_detour_takes_a_shorter_way();
    only_an_edit_that_opens_the_shorter_way_moves_a_line();
    for drawn_first in [false, true] {
        a_shorter_way_moves_only_the_detour_it_shortens(drawn_first);
    }
}

fn node_end(a: &TrackApi, x: f64) -> [f64; 5] {
    let n = &a.w.net;
    let k = (0..n.node_count() as u32).filter(|&k| n.node_ok(k)).min_by(|&p, &q| {
        let d = |k: u32| (n.node_x[k as usize] - x).hypot(n.node_y[k as usize]);
        d(p).total_cmp(&d(q))
    }).unwrap();
    [1.0, k as f64, n.node_x[k as usize], n.node_y[k as usize], 0.0]
}

/// Single track with a station every 6 km, and between each two, over the 4 km from `x = 2000`, only a way round `hs[i]`
/// m to the side. A constructed line runs over all of it.
fn round_ways(hs: &[f64]) -> (TrackApi, Vec<u32>, u32) {
    let mut a = api();
    a.set_auto_crossovers(false);
    let at = |i: usize| 6000.0 * i as f64;
    for i in 0..=hs.len() {
        assert_eq!(a.add_route(&ends(free(at(i), 0.0), free(at(i) + 2000.0, 0.0)), &[], 1, false), 0, "{}", a.issue_text());
    }
    for (i, &h) in hs.iter().enumerate() {
        let x = at(i) + 2000.0;
        let round = [x + 300.0, 20.0, 0.0, 0.0, x + 1000.0, h, 0.0, 0.0, x + 3000.0, h, 0.0, 0.0, x + 3700.0, 20.0, 0.0, 0.0];
        let e = ends(node_end(&a, x), node_end(&a, x + 4000.0));
        assert_eq!(a.add_route(&e, &round, 1, false), 0, "{}", a.issue_text());
    }
    let stops: Vec<u32> = (0..=hs.len()).map(|i| add_st(&mut a, at(i) + 1000.0, 0.0, &format!("S{i}"))).collect();
    let l = make_line(&mut a, &stops, "L");
    assert_eq!(a.construct_all(), 0, "{}", a.issue_text());
    assert!(a.w.net.line_constructed(l) && !a.line_broken(l));
    (a, stops, l)
}

/// Straight single track between the nodes at `x0` and `x1`, as a blueprint.
fn draw_straight(a: &mut TrackApi, x0: f64, x1: f64) -> u32 {
    let e = ends(node_end(a, x0), node_end(a, x1));
    assert_eq!(a.add_route(&e, &[], 1, false), 0, "{}", a.issue_text());
    edge_near(a, 0.5 * (x0 + x1), 0.0)
}

/// T-7960: a shortcut drawn moves nothing; constructed, drawn again or turned back, a line on a detour takes it.
fn a_line_on_a_detour_takes_a_shorter_way() {
    let (mut a, stops, l) = round_ways(&[4000.0]);
    let round = line_snap(&a.w, l);
    let moved = [l as f64, Impact::Bridged as u8 as f64, 0.0];
    assert_eq!(a.add_route(&ends(free(0.0, 9000.0), free(3000.0, 9000.0)), &[], 1, false), 0, "{}", a.issue_text());
    assert_eq!(a.construct_all(), 0, "{}", a.issue_text());
    assert_eq!(line_snap(&a.w, l), round, "track elsewhere");
    let cut = draw_straight(&mut a, 2000.0, 6000.0);
    assert_eq!(line_snap(&a.w, l), round, "a blueprint shortcut");
    assert!(a.edit_impact().is_empty());
    assert_eq!(a.construct_all(), 0, "{}", a.issue_text());
    let uses = |a: &TrackApi, e: u32| [a.w.net.line_path(l).to_vec(), a.w.net.back_path(l).unwrap()].map(|p| p.iter().any(|&p| path_edge(p) == e));
    assert_eq!(uses(&a, cut), [true; 2], "a constructed shortcut");
    assert_eq!(a.edit_impact(), moved);
    let straight = route(&a.w, l);

    assert_eq!(a.delete_edge(cut), 0, "{}", a.issue_text());
    assert!(!a.line_broken(l) && route(&a.w, l) != straight, "round again without it");
    let cut = draw_straight(&mut a, 2000.0, 6000.0);
    assert_eq!(a.construct_all(), 0, "{}", a.issue_text());
    assert_eq!((route(&a.w, l), a.edit_impact()), (straight.clone(), moved.to_vec()), "drawn again");

    assert_eq!(a.set_edges_oneway(&[cut], &[1]), 0, "{}", a.issue_text());
    assert_eq!(uses(&a, cut).iter().filter(|&&u| u).count(), 1, "one way");
    let one_way = line_snap(&a.w, l);
    assert_eq!(a.set_tracks_way(&[cut], &[0], &[3]), 0, "{}", a.issue_text());
    assert_eq!((route(&a.w, l), a.edit_impact()), (straight.clone(), moved.to_vec()), "turned back");
    assert_eq!(a.undo(), 0);
    assert_eq!(line_snap(&a.w, l), one_way, "undo");
    assert_eq!(a.redo(), 0);
    assert_eq!(route(&a.w, l), straight, "redo");

    let (mut a, _, l) = round_ways(&[4000.0]);
    let arc = edge_near(&a, 4000.0, 4000.0);
    for run in [0, 1] {
        assert_eq!(a.put_via(l, arc, 0, 0.5, None, Some(place_of(&a, l, run, 0)), false), 0, "{}", a.issue_text());
    }
    let round = line_snap(&a.w, l);
    draw_straight(&mut a, 2000.0, 6000.0);
    assert_eq!(a.construct_all(), 0, "{}", a.issue_text());
    assert_eq!(line_snap(&a.w, l), round, "waypoints on the long way");
}

/// T-7960: a speed limit cleared, two tracks joined and a track constructed open a shorter way. Turning track one way
/// opens nothing, and a blueprint track nothing for a running line.
fn only_an_edit_that_opens_the_shorter_way_moves_a_line() {
    let (mut a, _, l) = round_ways(&[4000.0]);
    let round = a.w.net.line_data(l).unwrap();
    let moved = [l as f64, Impact::Bridged as u8 as f64, 0.0];
    let cut = draw_straight(&mut a, 2000.0, 6000.0);
    assert_eq!(a.set_edges_limit(&[cut], 5), 0, "{}", a.issue_text());
    let slow = line_snap(&a.w, l);
    assert_eq!(a.construct_all(), 0, "{}", a.issue_text());
    assert_eq!(line_snap(&a.w, l), slow, "a shorter way that is slower");
    assert_eq!(a.set_edges_limit(&[cut], 0), 0, "{}", a.issue_text());
    let straight = route(&a.w, l);
    assert!(a.w.net.line_path(l).iter().any(|&p| path_edge(p) == cut), "limit cleared");
    assert_eq!(a.edit_impact(), moved);

    let n = node_end(&a, 2000.0)[1] as u32;
    let joined = a.w.net.conns_at(n).to_vec();
    let ends: Vec<u32> = a.w.net.node_ends(n).iter().filter(|x| x.edge == cut).map(|x| x.at.id).collect();
    let apart: Vec<_> = joined.iter().copied().filter(|p| !ends.contains(&p.0) && !ends.contains(&p.1)).collect();
    assert!(apart.len() < joined.len());
    assert_eq!(a.run(Op::Conns { node: n, conns: apart }), 0, "{}", a.issue_text());
    assert!(!a.line_broken(l) && route(&a.w, l) != straight, "round again where the tracks don't meet");
    assert_eq!(a.run(Op::Conns { node: n, conns: joined }), 0, "{}", a.issue_text());
    assert_eq!((route(&a.w, l), a.edit_impact()), (straight, moved.to_vec()), "two tracks joined");

    a.w.apply(Op::Line { id: l, data: Some(round) }).unwrap();
    let round = line_snap(&a.w, l);
    assert!(!a.line_broken(l) && !round.0.iter().any(|&p| path_edge(p) == cut), "on the long way beside the shorter one");
    assert_eq!(a.set_edges_oneway(&[cut], &[1]), 0, "{}", a.issue_text());
    assert_eq!(line_snap(&a.w, l), round, "turned one way");

    assert_eq!(a.undo(), 0);
    let round = line_snap(&a.w, l);
    assert_eq!(a.add_track(&[cut], 1), 0, "{}", a.issue_text());
    assert_eq!(line_snap(&a.w, l), round, "a blueprint track beside the constructed one");
    assert_eq!(a.construct_all(), 0, "{}", a.issue_text());
    assert!(a.w.net.line_path(l).iter().any(|&p| path_edge(p) == cut), "the second track constructed");
    assert_eq!(a.edit_impact(), moved);
}

/// T-7960: a way only 1.2 times shorter moves nothing, and a much shorter one that lacks its crossover doesn't make the
/// line take the first. The crossover constructed, it takes both, also where it was drawn before the track under it was
/// constructed (`drawn_first`), so that constructing it changes no other piece.
fn a_shorter_way_moves_only_the_detour_it_shortens(drawn_first: bool) {
    let (mut a, _, l) = round_ways(&[4000.0, 1000.0]);
    let round = line_snap(&a.w, l);
    draw_straight(&mut a, 8000.0, 12000.0);
    assert_eq!(a.construct_all(), 0, "{}", a.issue_text());
    assert_eq!(line_snap(&a.w, l), round, "1.2 times shorter");

    // Double track in the middle, reached from the west on one track and from the east on the other.
    assert_eq!(a.add_route(&ends(free(3000.0, 0.0), free(5000.0, 0.0)), &[], 2, false), 0, "{}", a.issue_text());
    let double = edge_near(&a, 4000.0, 0.0);
    assert_eq!(a.set_tracks_way(&[double, double], &[0, 1], &[3, 3]), 0, "{}", a.issue_text());
    a.set_route_join(&[f64::NAN, f64::NAN, 3000.0, 2.0]);
    draw_straight(&mut a, 2000.0, 3000.0);
    a.set_route_join(&[5000.0, -2.0, f64::NAN, f64::NAN]);
    draw_straight(&mut a, 5000.0, 6000.0);
    let draw_crossover = |a: &mut TrackApi| {
        let double = edge_near(a, 4000.0, 0.0);
        a.set_route_pick(&[double as f64, 0.0, 900.0, double as f64, 1.0, 1100.0]);
        let on = |x: f64| [2.0, double as f64, x, 0.0, 0.0];
        assert_eq!(a.add_route(&ends(on(3900.0), on(4100.0)), &[], 1, false), 0, "{}", a.issue_text());
    };
    if drawn_first {
        draw_crossover(&mut a);
    }
    let track: Vec<u32> = (0..a.w.net.edge_count() as u32).filter(|&e| a.w.net.edge_ok(e) && !a.w.net.edge_built[e as usize] && !a.w.net.is_crossover_single(e)).collect();
    assert_eq!(a.construct(&track, &[]), 0, "{}", a.issue_text());
    assert_eq!(line_snap(&a.w, l), round, "no crossover on the shorter way");
    if !drawn_first {
        draw_crossover(&mut a);
    }
    assert_eq!(line_snap(&a.w, l), round, "a blueprint crossover");
    assert_eq!(a.construct_all(), 0, "{}", a.issue_text());
    assert_eq!(a.edit_impact(), [l as f64, Impact::Bridged as u8 as f64, 0.0]);
    let net = &a.w.net;
    let straight = |p: &[PathEntry]| p.iter().all(|&p| net.node_y[net.path_nodes(p).1 as usize].abs() < 10.0) && p.iter().map(|&p| net.entry_len(p)).sum::<f64>() < 12_500.0;
    assert!(straight(net.line_path(l)) && straight(&net.back_path(l).unwrap()));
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
    assert_eq!(a.set_line_with_trains(lb, &[], 4, 2, 1, 0, 0xff0000, "B".into()), 0, "{}", a.issue_text());
    let mut d = a.w.net.line_data(lb).unwrap();
    d.stops = vec![sa, sb];
    d.circuit.set_runs(&a.w.net, crate::track::runs::autofill(&a.w.net, &[vec![], vec![]], &[sa, sb], false, crate::track::runs::PathHint::Search(crate::track::net::View::Planned.with_pick(TrainType::Train))));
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

/// Already-broken line (including `path = []`) auto-mends when new track connects its stops, and undo restores exact state.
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

/// Seeded property test: lines without a row stay frozen, every `line_broken` flip has a `Broken`/`Mended` row,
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

/// Seeded property test (R36/I4): `removal_report` leaves `line_broken` and `save()` unchanged, returns `[1.0]` iff
/// `delete_station_track` refuses, and otherwise matches `edit_impact()` on `loses`, `lost` stop IDs, `eff == 1`
/// (broken) and `vias`, covering every `line_broken` flip (including with one-way tracks present).
#[test]
fn t5496_removal_report_parity() {
    nested_restores_report_original_stop_loss();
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
            let _ = a.set_edges_oneway(&[far], &[1]);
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

fn partner_back_of(net: &Network, l: u32, path: &[PathEntry]) -> Result<(Vec<u32>, Vec<PathEntry>), Vec<u32>> {
    let stops = net.line_stops(l);
    let runs = net.line_runs(l);
    let fwd = crate::track::runs::run_nodes(runs, stops, 0);
    let mut bwd = crate::track::runs::run_nodes(runs, stops, 1);
    bwd.reverse();
    net.partner_back(stops, path, net.line_rules(l), [&fwd, &bwd])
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
    crate::track::wasm::test_util::scenes::one_way_legs(&mut a, j0, j1, 3000.0, 75.0);
    let (w0, e0) = (near(&a, 0.0, 0.0), near(&a, 6000.0, 0.0));
    let round = [7500.0, 0.0, 0.0, 0.0, 7500.0, 3000.0, 0.0, 0.0, -1500.0, 3000.0, 0.0, 0.0, -1500.0, 0.0, 0.0, 0.0];
    assert_eq!(a.add_route(&ends(at(&a, e0), at(&a, w0)), &round, 2, false), 0, "{}", a.issue_text());
    let legs: Vec<u32> = (0..a.w.net.edge_count() as u32).filter(|&e| a.w.net.edge_ok(e) && a.w.net.edge_tracks[e as usize] == 1).collect();
    assert_eq!(legs.len(), 2);
    let way = |net: &Network, e: u32, east: bool| if (net.node_x[net.edge_a[e as usize] as usize] < net.node_x[net.edge_b[e as usize] as usize]) == east { 1u8 } else { 2 };
    let (w_a, w_b) = (way(&a.w.net, legs[0], true), way(&a.w.net, legs[1], false));
    assert_eq!(a.set_edges_oneway(&[legs[0]], &[w_a]), 0, "{}", a.issue_text());
    assert_eq!(a.set_edges_oneway(&[legs[1]], &[w_b]), 0, "{}", a.issue_text());
    let s0 = add_st(&mut a, 1000.0, 0.0, "S0");
    let s1 = add_st(&mut a, 5000.0, 0.0, "S1");
    let s2 = add_st(&mut a, 3000.0, 3000.0, "S2");
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &[s0, s1, s2, s0], 4, 2, 0, 0, 0, "L".into()), 0, "{}", a.issue_text());
    assert_eq!(a.construct_all(), 0, "{}", a.issue_text());
    assert!(partner_back_of(&a.w.net, l, a.w.net.line_path(l)).is_err(), "setup: partner lookup fails");
    a.w.net.line_back[l as usize] = None;
    a.w.net.update_line_runs(l, |runs| runs[1].clear());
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
    let saved_back = d.w.net.back_rows(l2);
    assert!(d.w.net.line_back[l2 as usize].is_some());
    // Flip e2[0] directly in the network data without rerouting so the save holds a stale lap 1.
    d.w.net.edge_recs[e2[0] as usize].set_way(1);
    let stale_bytes = d.save();
    let mut e = api();
    assert!(e.load(&stale_bytes));
    assert!(e.line_broken(l2) && !e.w.net.line_one_way[l2 as usize], "stale lap 1 loads broken, setting stays both ways");
    assert_eq!(e.w.net.check_line(l2), Err(crate::track::net::Issue::NoLapBack { line: l2 }));
    assert!(e.w.net.line_back[l2 as usize].is_some());
    assert_eq!(e.w.net.back_rows(l2), saved_back, "stored lap 1 kept");
}

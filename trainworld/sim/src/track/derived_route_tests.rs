//! T-4036 (track rework stage f): routing to stop points. A line routed to an anchor (a station off the track, where
//! the compile cuts its piece's tracks) by the game's own entry points (a new line, a stop click, a reroute after an
//! edit) gets the stops, path and figures of the same line at the same station splitting the piece at a node.

use super::super::super::capacity::ResKind;
use super::super::super::net::{app_path, path_edge, Where};
use super::super::super::wasm::test_util::stand_in_of;
use super::super::super::wasm::TrackApi;
use super::super::super::world::Op;
use super::*;

/// A world as the app's API, money no object.
fn api_of(w: TrackWorld) -> TrackApi {
    let mut a = TrackApi::of_world(w);
    a.set_auto_crossovers(false);
    a
}

/// The fixture's nodes by where they are: B0, A, C, D.
fn at(w: &TrackWorld, x: f64, y: f64) -> u32 {
    let n = &w.net;
    (0..n.node_count() as u32).filter(|&k| n.node_ok(k) && n.node_ports[k as usize].n > 0).min_by(|&p, &q| {
        let d = |k: u32| (n.node_x[k as usize] - x).hypot(n.node_y[k as usize] - y);
        d(p).total_cmp(&d(q))
    }).unwrap()
}

/// The twins agree: every line's stops, its runs' stops, its runs' figures and every capacity resource. Paths are held to
/// each other by the runs' figures, not piece ids: the turnbacks the lines lay split the two twins' pieces under different
/// ids.
fn same(what: &str, split: &TrackWorld, cut: &TrackWorld, m: u32, rel: f64) {
    assert!((0..split.net.edge_count() as u32).any(|k| split.net.edge_ok(k) && split.net.edge_a[k as usize] == m), "{what}: the split's station node");
    assert_eq!(split.net.line_count(), cut.net.line_count(), "{what}");
    for l in 0..split.net.line_count() as u32 {
        assert_eq!(split.net.line_stops(l), cut.net.line_stops(l), "{what}: line {l}'s stops");
        assert_eq!(split.net.line_broken[l as usize], cut.net.line_broken[l as usize], "{what}: line {l}");
        let runs = |w: &TrackWorld| w.svc.lines[l as usize].runs.iter().map(|r| r.stop_idx.iter().map(|&k| r.nodes[k as usize]).collect::<Vec<_>>()).collect::<Vec<_>>();
        assert_eq!(runs(split), runs(cut), "{what}: line {l}'s runs' stops");
    }
    agree(&format!("runs, {what}"), &run_figures(split), &run_figures(cut), rel);
    agree(&format!("capacity, {what}"), &cap_figures(split), &cap_figures(cut), rel);
}

/// The resources of kind `k` standing at node `m`.
fn at_node(w: &TrackWorld, k: ResKind, m: u32) -> usize {
    w.svc.cap.res.iter().filter(|r| r.kind == k && r.node == m).count()
}

const COMBOS: [(bool, bool); 4] = [(false, false), (true, false), (false, true), (true, true)];

/// How close the twins' figures are: to the bit on straight track. On a curve the turnback crossovers cut the arc into
/// parts, and `split_plan` gives each part the radius that ends its curve on the millimetre grid, so the parts' curve
/// limits (and the times run under them) differ in the fifth digit.
fn rel(curved: bool) -> f64 {
    if curved { 1e-4 } else { 1e-12 }
}

/// A new line ending at the station, and one starting there the other way, made as the Lines tab makes them.
#[test]
fn t4036_terminus_at_anchor_as_split() {
    for (single, curved) in COMBOS {
        let what = format!("single {single} curved {curved}");
        let (split, cut, _, m) = twins(single, curved);
        let mut out = vec![];
        for w in [split, cut] {
            let (b0, a, d) = (at(&w, -3000.0, 0.0), at(&w, 0.0, 0.0), at(&w, 9000.0, 0.0));
            let mut api = api_of(w);
            api.set_cash(1e9);
            for stops in [vec![b0, a, m], vec![m, d]] {
                let id = api.world_mut().net.alloc_line();
                assert_eq!(api.set_line_with_trains(id, &stops, 4, 2, 1, 30.0, 180.0, 0, 0, format!("T{id}")), 0, "{what}: {}", api.issue_text());
                assert_eq!(api.world_mut().net.line_stops(id), &stops[..], "{what}");
                assert!(!api.world_mut().net.line_broken[id as usize], "{what}");
            }
            if api.blueprint_cost() > 0.0 {
                assert_eq!(api.construct_all(), 0, "{what}: {}", api.issue_text());
            }
            api.world_mut().reload();
            out.push(api.into_world());
        }
        let cut = out.pop().unwrap();
        let split = out.pop().unwrap();
        same(&what, &split, &cut, m, rel(curved));
        // the lines end there: each run of both stands at the station's platform, and turns there
        let ends = |w: &TrackWorld| (3..5).all(|l| w.svc.lines[l].runs.iter().all(|r| r.nodes.first() == Some(&m) || r.nodes.last() == Some(&m)));
        assert!(ends(&cut) && ends(&split), "{what}");
        for k in [ResKind::Platform, ResKind::Terminus] {
            assert!(at_node(&cut, k, m) >= 1, "{what}: {k:?}");
            assert_eq!(at_node(&cut, k, m), at_node(&split, k, m), "{what}: {k:?}");
        }
        // the runs start and end at the anchor, not at the piece's ends
        let run = &cut.svc.lines[3].runs[0];
        assert_eq!(run.nodes.last(), Some(&m), "{what}");
        assert!((run.len - split.svc.lines[3].runs[0].len).abs() < 1e-3, "{what}");
    }
}

/// What the app reads of a line ending at the station, or starting there, on both twins: no read fails on a run that
/// starts or ends inside a piece, and those holding no piece ids agree.
#[test]
fn t4036_reads_of_a_line_ending_at_anchor_as_split() {
    for (single, curved) in COMBOS {
        let what = format!("single {single} curved {curved}");
        let (split, cut, _, m) = twins(single, curved);
        let mut reads: Vec<Vec<String>> = vec![];
        for w in [split, cut] {
            let (b0, a, d) = (at(&w, -3000.0, 0.0), at(&w, 0.0, 0.0), at(&w, 9000.0, 0.0));
            let mut api = api_of(w);
            api.set_cash(1e9);
            let mut out = vec![];
            for stops in [vec![b0, a, m], vec![m, d]] {
                let id = api.world_mut().net.alloc_line();
                assert_eq!(api.set_line_with_trains(id, &stops, 4, 2, 1, 30.0, 180.0, 0, 0, format!("T{id}")), 0, "{what}");
                if api.blueprint_cost() > 0.0 {
                    assert_eq!(api.construct_all(), 0, "{what}: {}", api.issue_text());
                }
                // read for no failure only: these name pieces, which the split renumbers
                let _ = (api.line_path(id), api.line_run_path(id), api.line_back_path(id), api.line_part(id), api.lines_info(), api.nodes_info());
                out.push(format!("{:?}", (api.line_run_stops(id), api.line_back_stops(id), api.line_fwd_stops(id), api.line_path_tracks(id), api.line_back_tracks(id))));
                out.push(format!("{:?}", (api.passed_stations(id), api.stop_tiers(id), api.line_reversals(id), api.line_stop_ways(id), api.line_end_turns(id), api.line_loop(id))));
                for run in 0..2 {
                    let t: Vec<String> = (0..12).map(|k| format!("{:.6?}", api.train_at(id, run, 0, 0.0, k as f64 * 60.0))).collect();
                    out.push(t.join(" "));
                }
            }
            reads.push(out);
        }
        // trains at the same places to a millimetre on straight track (a curved split is fitted again)
        if !curved {
            assert_eq!(reads[0], reads[1], "{what}");
        } else {
            assert_eq!(reads[0].len(), reads[1].len(), "{what}");
            for k in [0, 1, 4, 5] {
                assert_eq!(reads[0][k], reads[1][k], "{what}");
            }
        }
    }
}

/// A stop clicked on a line passing the station (between its ends), and one making the station the line's new end.
#[test]
fn t4036_stop_clicked_at_anchor_as_split() {
    for (single, curved) in COMBOS {
        let what = format!("single {single} curved {curved}");
        let (split, cut, _, m) = twins(single, curved);
        let mut out = vec![];
        for w in [split, cut] {
            let (b0, a) = (at(&w, -3000.0, 0.0), at(&w, 0.0, 0.0));
            let mut api = api_of(w);
            // line 0 runs B0 to D past the station; the preview and the click agree
            let preview = api.click_path(0, m);
            assert_eq!(api.add_stop(0, m), 0, "{what}: {}", api.issue_text());
            assert!(preview.len() > 2 && preview[0] == 1.0, "{what}: {preview:?}");
            assert_eq!(api.world_mut().net.line_stops(0).len(), 3, "{what}: {:?}", api.world_mut().net.line_stops(0));
            assert_eq!(api.world_mut().net.line_stops(0)[1], m, "{what}");
            // a new line B0 - A, then the station clicked: it goes on the end, past A
            let id = api.world_mut().net.alloc_line();
            assert_eq!(api.set_line_with_trains(id, &[b0, a], 4, 2, 1, 30.0, 180.0, 0, 0, format!("T{id}")), 0, "{what}");
            assert_eq!(api.add_stop(id, m), 0, "{what}: {}", api.issue_text());
            assert_eq!(api.world_mut().net.line_stops(id), &[b0, a, m], "{what}");
            api.world_mut().reload();
            out.push(api.into_world());
        }
        let cut = out.pop().unwrap();
        let split = out.pop().unwrap();
        same(&what, &split, &cut, m, rel(curved));
        assert!(cut.svc.lines[0].runs.iter().all(|r| r.nodes.contains(&m) && !r.passes(1)), "{what}");
    }
}

/// A piece a line ending at the station runs over is deleted where track goes round: the line is routed again.
#[test]
fn t4036_rerouted_to_anchor_as_split() {
    for (single, curved) in COMBOS {
        let what = format!("single {single} curved {curved}");
        let (split, cut, _, m) = twins(single, curved);
        let mut out = vec![];
        for w in [split, cut] {
            let (c, d) = (at(&w, 6000.0, 0.0), at(&w, 9000.0, 0.0));
            let mut api = api_of(w);
            let id = api.world_mut().net.alloc_line();
            assert_eq!(api.set_line_with_trains(id, &[d, m], 4, 2, 1, 30.0, 180.0, 0, 0, format!("T{id}")), 0, "{what}: {}", api.issue_text());
            let w = api.world_mut();
            // the piece from C towards D (D's turnback ends it short of D)
            let cd = (0..w.net.edge_count() as u32).find(|&k| w.net.edge_ok(k) && w.net.edge_a[k as usize] == c && w.net.node_x[w.net.edge_b[k as usize] as usize] > 6000.0).unwrap();
            assert!(w.net.edge_b[cd as usize] == d || w.net.edge_len[cd as usize] > 2500.0, "{what}");
            // C to D split at P and Q (stations take no junction), and a way round P to Q by E
            let split_at = |w: &mut TrackWorld, e: u32, s: f64| {
                let (node, new_edge) = (w.net.alloc_node(), w.net.alloc_edge());
                w.apply(Op::Split { edge: e, s, node, new_edge }).unwrap();
                (node, new_edge)
            };
            let (p, pd) = split_at(w, cd, 500.0);
            let (q, _) = split_at(w, pd, 2000.0);
            edge(w, p, q, &[(6900.0, 0.0), (7500.0, 600.0), (8100.0, 0.0)], 0).unwrap();
            let before = w.net.line_path(id).to_vec();
            assert!(before.iter().any(|&e| path_edge(e) == pd), "{what}");
            // (the deletion's own reroute leaves these lines broken, on both twins alike, so they are routed again by
            // their stops, as the stop list does: the reroute tested is that one)
            assert_eq!(api.delete_edge(pd), 0, "{what}: {}", api.issue_text());
            let broken: Vec<u32> = (0..api.world_mut().net.line_count() as u32).filter(|&l| api.world_mut().net.line_broken[l as usize]).collect();
            for l in broken {
                let stops = api.world_mut().net.line_stops(l).to_vec();
                assert_eq!(api.set_stops(l, &stops), 0, "{what}: line {l}: {}", api.issue_text());
                assert!(!api.world_mut().net.line_broken[l as usize], "{what}: line {l} rerouted");
            }
            let w = api.world_mut();
            assert!(w.net.line_path(id).iter().all(|&e| path_edge(e) != pd) && w.net.line_path(id).len() == before.len(), "{what}: {:?}", app_path(w.net.line_path(id)));
            w.reload();
            out.push(api.into_world());
        }
        let cut = out.pop().unwrap();
        let split = out.pop().unwrap();
        same(&what, &split, &cut, m, rel(curved));
    }
}

/// T-4037: lines turning back at the station between their ends (A out to it and back past A to B0; C out to it and
/// back past C to D), made as the Lines tab makes them (the stops put in that order by the player, `order_stops`): the stops, path, runs, every capacity resource and where the
/// trains turn agree with the split station's; the turn is at the anchor, a stop.
#[test]
fn t4037_turn_at_middle_anchor_as_split() {
    for (single, curved) in COMBOS {
        // T-5049: real loops only — reversing at a middle station without a crossover is only valid on two-way single track.
        if !single {
            continue;
        }
        let what = format!("single {single} curved {curved}");
        let (split, cut, _, m) = twins(single, curved);
        let mut out = vec![];
        for w in [split, cut] {
            let (b0, a, c, d) = (at(&w, -3000.0, 0.0), at(&w, 0.0, 0.0), at(&w, 6000.0, 0.0), at(&w, 9000.0, 0.0));
            let mut api = api_of(w);
            for (init, stops) in [(vec![b0, a, m], vec![a, m, b0]), (vec![m, c, d], vec![c, m, d])] {
                let id = api.world_mut().net.alloc_line();
                assert_eq!(api.set_line_with_trains(id, &init, 4, 2, 1, 30.0, 180.0, 0, 0, format!("T{id}")), 0, "{what}: {}", api.issue_text());
                assert_eq!(api.order_stops(id, &stops), 0, "{what}: {}", api.issue_text());
                let net = &api.world_mut().net;
                assert_eq!(net.line_stops(id), &stops[..], "{what}");
                assert!(!net.line_broken[id as usize] && net.check_line(id).is_ok(), "{what}");
                let path = net.line_path(id);
                let turns = net.path_reversals(path);
                assert_eq!(turns.len(), 1, "{what}: one turn");
                assert_eq!(net.path_nodes(path[turns[0]]).0, m, "{what}: at the station");
            }
            api.world_mut().reload();
            out.push(api.into_world());
        }
        let cut = out.pop().unwrap();
        let split = out.pop().unwrap();
        same(&what, &split, &cut, m, rel(curved));
        for l in 3..5 {
            for w in [&split, &cut] {
                let ls = &w.svc.lines[l];
                assert!(ls.ok && ls.runs.iter().all(|r| r.turn.get(1) == Some(&true) && r.nodes[r.stop_idx[1] as usize] == m), "{what}: line {l} turns at the station");
            }
        }
        assert!(at_node(&cut, ResKind::Terminus, m) >= 1, "{what}");
        assert_eq!(at_node(&cut, ResKind::Terminus, m), at_node(&split, ResKind::Terminus, m), "{what}");
    }
}

/// T-4037: a circle closing at a station on a smooth loop (`m - k - m`): routed round from the
/// station and closed carrying on through it, as at the split station.
#[test]
fn t4037_loop_closing_at_anchor_as_split() {
    use super::super::super::net::LoopKind;
    let make = || {
        let mut w = world();
        let j = node(&mut w, 1000.0, 0.0, 0);
        let k = node(&mut w, 1000.0, 1000.0, 0);
        edge(&mut w, j, k, &[(1500.0, 0.0), (1500.0, 1000.0)], 0).unwrap();
        edge(&mut w, k, j, &[(500.0, 1000.0), (500.0, 0.0)], 0).unwrap();
        station(&mut w, k, 200);
        w
    };
    let (split, cut, m) = twins_of(make, 1, 500.0);
    let mut out = vec![];
    for w in [split, cut] {
        let k = at(&w, 1000.0, 1000.0);
        let mut api = api_of(w);
        let id = api.world_mut().net.alloc_line();
        assert_eq!(api.set_line_with_trains(id, &[m, k, m], 4, 2, 1, 30.0, 180.0, 0, 0, "C".into()), 0, "{}", api.issue_text());
        let net = &api.world_mut().net;
        assert_eq!(net.line_loop(id), LoopKind::Circle, "it carries on round through the station");
        assert!(!net.line_broken[id as usize] && net.check_line(id).is_ok());
        api.world_mut().reload();
        out.push(api.into_world());
    }
    let cut = out.pop().unwrap();
    let split = out.pop().unwrap();
    same("loop", &split, &cut, m, 2e-5);
}

/// Twins of the world `make` builds, on its piece `e` at chainage `s`: split there with a station at the new node, or
/// whole with an anchor station there (as `twins`).
fn twins_of(make: fn() -> TrackWorld, e: u32, s: f64) -> (TrackWorld, TrackWorld, u32) {
    let mut split = make();
    let (nd, _, _) = split.net.split_plan(e, s).unwrap();
    let (m, new_edge) = (split.net.alloc_node(), split.net.alloc_edge());
    split.apply(Op::Split { edge: e, s, node: m, new_edge }).unwrap();
    station(&mut split, m, 200);
    split.reload();
    let mut cut = make();
    assert_eq!(cut.net.alloc_node(), m);
    cut.apply(Op::Node { id: m, data: Some(nd.clone()) }).unwrap();
    let at = cut.net.project(e, nd.x, nd.y).0;
    let keys: Vec<u8> = cut.net.edge_recs[e as usize].recs().iter().map(|r| r.key).collect();
    anchor(&mut cut, m, e, at, &keys, 200).unwrap();
    cut.reload();
    (split, cut, m)
}

/// A0 - B - J and a loop J - K - J (stop_pass_tests' barbell), B to J one piece 3 km long, stations at A0, B and K.
fn barbell() -> TrackWorld {
    barbell_stem(2)
}

/// `barbell` with `stem` tracks on A0 - B - J.
fn barbell_stem(stem: u8) -> TrackWorld {
    let mut w = world();
    let a0 = node(&mut w, -4000.0, 0.0, 0);
    let b = node(&mut w, -2000.0, 0.0, 0);
    let j = node(&mut w, 1000.0, 0.0, 0);
    let k = node(&mut w, 1250.0, 180.0, 0);
    let stem = super::super::super::tracks::Tracks::new(stem);
    edge_with(&mut w, a0, b, &[], 0, stem.clone(), true).unwrap();
    edge_with(&mut w, b, j, &[], 0, stem, true).unwrap();
    edge(&mut w, j, k, &[(1050.0, 0.0)], 0).unwrap();
    edge(&mut w, k, j, &[(1450.0, 360.0), (1625.0, -180.0), (1100.0, 0.0)], 0).unwrap();
    for n in [a0, b, k] {
        station(&mut w, n, 200);
    }
    super::super::super::tests::terminals_at_dead_ends(&mut w);
    w
}

/// The loop tools and related lines at an anchor: a line ending at the station is turned round the loop past it
/// (`turn_end`: `turn_offers`, `every_pass`), and the lines related to a line stopping there see the other line's stop
/// there, as at the split station.
#[test]
fn t4036_loop_tools_and_related_at_anchor_as_split() {
    let (split, cut, m) = twins_of(barbell, 1, 2000.0);
    let mut out = vec![];
    let mut related = vec![];
    for w in [split, cut] {
        let (a0, b, k) = (at(&w, -4000.0, 0.0), at(&w, -2000.0, 0.0), at(&w, 1250.0, 180.0));
        let mut api = api_of(w);
        let id = api.world_mut().net.alloc_line();
        assert_eq!(api.set_line_with_trains(id, &[a0, b, m, k], 4, 2, 1, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", api.issue_text());
        // the end turned round the loop past it: out over the stem, round, and back to A0
        assert_eq!(api.turn_end(id, m), 0, "{}", api.issue_text());
        let stops = api.world_mut().net.line_stops(id).to_vec();
        assert_eq!(stops.first(), stops.last());
        assert!(stops.len() >= 5 && stops.contains(&m), "{stops:?}");
        let other = api.world_mut().net.alloc_line();
        assert_eq!(api.set_line_with_trains(other, &[b, m], 4, 2, 1, 30.0, 180.0, 0, 0, "O".into()), 0, "{}", api.issue_text());
        api.world_mut().reload();
        let n = api.world_mut().net.node_count();
        let cx: Vec<u32> = (0..n as u32).map(|k| if api.world_mut().net.is_station(k) { k } else { u32::MAX }).collect();
        related.push(api.line_related(id, &cx));
        out.push(api.into_world());
    }
    let cut = out.pop().unwrap();
    let split = out.pop().unwrap();
    same("barbell", &split, &cut, m, 1e-9);
    // the other line's stop at the station is marked on both (its stop index, not -1, in each meeting)
    assert!(!related[1].is_empty());
    assert_eq!(related[0].len(), related[1].len(), "{:?}\n{:?}", related[0], related[1]);
    assert!(related[0].iter().zip(&related[1]).all(|(a, b)| (a.is_nan() && b.is_nan()) || (a - b).abs() <= 1e-6 * a.abs().max(1.0)), "{:?}\n{:?}", related[0], related[1]);
}

/// 4a2's one-track pair (perdir_tests' `t3348_one_track_pair_on_double_stops_both_ways`) as twins: P - Q double, 4 km,
/// with E at 1500 m serving one track and W at 1650 m the other, split stations or anchors. Returns the twins and
/// [P, Q, E, W].
fn one_track_pair() -> (TrackWorld, TrackWorld, [u32; 4]) {
    let make = || {
        let mut w = world();
        let p = node(&mut w, 0.0, 0.0, 0);
        let q = node(&mut w, 4000.0, 0.0, 0);
        edge(&mut w, p, q, &[], 0).unwrap();
        for n in [p, q] {
            station(&mut w, n, 200);
        }
        super::super::super::tests::terminals_at_dead_ends(&mut w);
        (w, p, q)
    };
    let (mut split, p, q) = make();
    let mut nds = vec![];
    let mut ms = vec![];
    let mut cut_piece = 0;
    for (k, s) in [(0, 1500.0), (1, 150.0)] {
        let e = if k == 0 { 0 } else { cut_piece };
        let (nd, _, _) = split.net.split_plan(e, s).unwrap();
        let (m, new_edge) = (split.net.alloc_node(), split.net.alloc_edge());
        split.apply(Op::Split { edge: e, s, node: m, new_edge }).unwrap();
        cut_piece = new_edge;
        let mut d = split.net.station_data(p).unwrap();
        d.upgrades = 0;
        d.one = 1 + k as u8;
        d.platform = 100;
        d.name = format!("S{m}");
        // (p's platforms are on p's own piece: m's own are placed at m)
        d.at = Default::default();
        split.apply(Op::Station { node: m, data: Some(d) }).unwrap();
        nds.push(nd);
        ms.push(m);
    }
    split.reload();
    // the track each split station's platform serves, by its key (the halves keep the piece's records)
    let key_of = |m: u32| -> u8 {
        let net = &split.net;
        for c in net.node_ports[m as usize].ends().to_vec() {
            for t in net.piece_tracks(c >> 1) {
                for dir in 0..2 {
                    let x = net.track_entry(t, dir);
                    if net.track_of(x) == Some(t) && net.path_nodes(x).1 == m && net.arrive_side(x).and_then(|side| net.stop_point(m, side, t)).is_some() {
                        return net.track(t).key;
                    }
                }
            }
        }
        panic!("no platform track at {m}")
    };
    let keys = [key_of(ms[0]), key_of(ms[1])];
    assert_ne!(keys[0], keys[1]);
    let (mut cut, _, _) = make();
    for k in 0..2 {
        assert_eq!(cut.net.alloc_node(), ms[k]);
        cut.apply(Op::Node { id: ms[k], data: Some(nds[k].clone()) }).unwrap();
        let at = cut.net.project(0, nds[k].x, nds[k].y).0;
        anchor(&mut cut, ms[k], 0, at, &keys[k..k + 1], 100).unwrap();
    }
    cut.reload();
    (split, cut, [p, q, ms[0], ms[1]])
}

/// 4a2's picks at anchors: a click on the one-track station E takes W beside it for the way E does not serve, a
/// two-way stop in one click, each run at its own platform, as at the split stations.
#[test]
fn t4036_picks_at_anchors_as_split() {
    let (split, cut, [p, q, e, w]) = one_track_pair();
    let mut out = vec![];
    for world in [split, cut] {
        let mut api = api_of(world);
        let id = api.world_mut().net.alloc_line();
        assert_eq!(api.set_line_with_trains(id, &[p, q], 4, 2, 1, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", api.issue_text());
        assert_eq!(api.add_stop(id, e), 0, "{}", api.issue_text());
        let net = &api.world_mut().net;
        assert_eq!(net.line_stops(id), &[p, e, q]);
        assert_eq!(stand_in_of(net, id), &[(e, w)], "the click picked W for the other way");
        // (the line's turnbacks are laid as blueprints; unbuilt, it runs only the built part from E)
        api.construct_all();
        api.world_mut().reload();
        let ls = &api.world_mut().svc.lines[id as usize];
        assert!(ls.ok && ls.runs.iter().all(|r| !r.pass.contains(&true)), "nobody passes");
        let at: Vec<u32> = ls.runs.iter().map(|r| r.nodes[r.stop_idx[1] as usize]).collect();
        assert!(at.contains(&e) && at.contains(&w), "each run at its own platform: {at:?}");
        out.push(api.into_world());
    }
    let cut = out.pop().unwrap();
    let split = out.pop().unwrap();
    agree("one-track pair runs", &run_figures(&split), &run_figures(&cut), 1e-12);
    agree("one-track pair capacity", &cap_figures(&split), &cap_figures(&cut), 1e-12);
}

/// T-3961: her split (perdir_tests' `t3348_split_legs_stop_each_way_on_its_own_leg`: a double splits into two one-way
/// singles about 150 m apart and rejoins) with its leg stations split into the legs, or as anchors on them (as the
/// converter makes them from an old save). Returns the API, the ends P and Q, and the legs' stations N and S.
fn split_legs(right_hand: bool, anchors: bool) -> (TrackApi, u32, u32, u32, u32) {
    use super::super::super::net::{NodeData, PlatformAt};
    let mut a = TrackApi::new(-73.985, 40.758, right_hand);
    a.set_auto_crossovers(false);
    a.set_cash(1e9);
    let free = |x: f64, y: f64| [0.0, 0.0, x, y, 0.0];
    let ends = |p: [f64; 5], q: [f64; 5]| -> Vec<f64> { p.iter().chain(q.iter()).copied().collect() };
    let near = |a: &TrackApi, x: f64, y: f64| {
        let n = &a.world().net;
        let d = |k: u32| (n.node_x[k as usize] - x).hypot(n.node_y[k as usize] - y);
        (0..n.node_count() as u32).filter(|&k| n.node_ok(k) && n.node_ports[k as usize].n > 0).min_by(|&p, &q| d(p).total_cmp(&d(q))).unwrap()
    };
    let at_node = |a: &TrackApi, n: u32| [1.0, n as f64, a.world().net.node_x[n as usize], a.world().net.node_y[n as usize], 0.0];
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(2000.0, 0.0)), &[], 2, false), 0, "{}", a.issue_text());
    assert_eq!(a.add_route(&ends(free(4000.0, 0.0), free(6000.0, 0.0)), &[], 2, false), 0, "{}", a.issue_text());
    let (j0, j1) = (near(&a, 2000.0, 0.0), near(&a, 4000.0, 0.0));
    for y in [75.0, -75.0] {
        assert_eq!(a.add_route(&ends(at_node(&a, j0), at_node(&a, j1)), &[3000.0, y, 0.0, 0.0], 1, false), 0, "{}", a.issue_text());
    }
    // the legs run opposite ways, both set (a way only inferred stops at a station, `derive_ways`)
    let net = &a.world().net;
    let legs: Vec<u32> = (0..net.edge_count() as u32).filter(|&e| net.edge_ok(e) && net.edge_tracks[e as usize] == 1).collect();
    let east = |net: &crate::track::net::Network, e: u32, w: u8| (net.node_x[net.edge_a[e as usize] as usize] < net.node_x[net.edge_b[e as usize] as usize]) == (w == 1);
    let k = (0..2).find(|&k| net.edge_way(legs[k]) == 0).unwrap_or(0);
    let o = legs[1 - k];
    let ow = net.edge_way(o);
    let want_east = !east(net, o, ow);
    let w = if east(net, legs[k], 1) == want_east { 1 } else { 2 };
    assert_eq!(a.set_edge_oneway(legs[k], w), 0, "{}", a.issue_text());
    assert_eq!(a.set_edge_oneway(o, ow), 0, "{}", a.issue_text());
    let (p, q) = (near(&a, 0.0, 0.0), near(&a, 6000.0, 0.0));
    for n in [p, q] {
        let (x, y) = (a.world().net.node_x[n as usize], a.world().net.node_y[n as usize]);
        assert_eq!(a.add_station(1, n, x, y, 200, "T".into()), 0, "{}", a.issue_text());
    }
    let mut st = vec![];
    for y in [75.0, -75.0] {
        let net = &a.world().net;
        let e = (0..net.edge_count() as u32).filter(|&e| net.edge_ok(e) && net.edge_tracks[e as usize] == 1).min_by(|&p, &q| net.project(p, 3000.0, y).1.total_cmp(&net.project(q, 3000.0, y).1)).unwrap();
        let s = net.project(e, 3000.0, y).0;
        let (x, yy, _) = crate::track::geom::pos_at(net.edge_pieces(e), s);
        if !anchors {
            assert_eq!(a.add_station(4, e, x, yy, 120, "S".into()), 0, "{}", a.issue_text());
            st.push(near(&a, x, yy));
            continue;
        }
        let key = net.edge_recs[e as usize].recs()[0].key;
        let level = net.node_level[net.edge_a[e as usize] as usize];
        let mut d = net.station_data(p).unwrap();
        let m = a.new_node_id();
        (d.platform, d.name, d.one, d.upgrades, d.at) = (120, "S".into(), 1, 0, vec![PlatformAt::On { piece: e, key, along: Where::Mid(s), face: 0 }].into());
        let op = Op::Batch(vec![Op::Node { id: m, data: Some(NodeData { x, y: yy, level, flying: false }) }, Op::Station { node: m, data: Some(d) }]);
        assert_eq!(a.run_op(op), 0, "{}", a.issue_text());
        st.push(m);
    }
    // the two legs' stations are one station, 150 m apart: linked, a stop at one may stand at the other
    assert_eq!(a.link_stations(st[0], st[1]), 0, "{}", a.issue_text());
    (a, p, q, st[0], st[1])
}

/// T-3961 (T-4036's departure 4): one-way legs as anchors are one-way stations, as split into the legs: a line clicked
/// onto either leg's station is a two-way stop in one click, each run at its own leg, the pick stored; shift clicked it
/// is served one way; the stops, picks, runs and every capacity resource agree with the split legs'.
#[test]
fn t3961_split_legs_as_anchors_as_split() {
    for right_hand in [true, false] {
        let mut out = vec![];
        for anchors in [false, true] {
            let (mut a, p, q, n, s) = split_legs(right_hand, anchors);
            let what = format!("right hand {right_hand}, anchors {anchors}");
            let net = &a.world().net;
            assert_eq!(net.anchor_of(n).is_some(), anchors, "{what}");
            assert!(net.leg_stop(n) && net.leg_stop(s), "{what}: one-way stations");
            assert!(net.way_limited(n) && net.way_limited(s), "{what}");
            let mut picks = vec![];
            for click in [n, s] {
                let l = a.world_mut().net.alloc_line();
                assert_eq!(a.set_line_with_trains(l, &[p, q], 4, 2, 0, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issue_text());
                assert_eq!(a.add_stop(l, click), 0, "{what}: {}", a.issue_text());
                let other = if click == n { s } else { n };
                let net = &a.world().net;
                assert_eq!(net.line_stops(l), &[p, click, q], "{what}");
                assert_eq!(stand_in_of(net, l), &[(click, other)], "{what}");
                assert!(!net.line_broken[l as usize] && net.check_line(l).is_ok(), "{what}");
                assert!(net.path_reversals(net.line_path(l)).is_empty(), "{what}: no turn back on the way out");
                let ls = &a.world().svc.lines[l as usize];
                assert!(ls.ok && ls.runs.iter().all(|r| !r.passes(1)), "{what}: served both ways");
                let at: Vec<u32> = ls.runs.iter().map(|r| r.nodes[r.stop_idx[1] as usize]).collect();
                assert!(at.contains(&n) && at.contains(&s), "{what}: each run at its own leg, {at:?}");
                // shift clicked, served one way by its own leg's run; again, both ways
                assert_eq!(a.one_way_stop(l, click), 0, "{}", a.issue_text());
                assert!(stand_in_of(&a.world().net, l).is_empty(), "{what}");
                assert_eq!(a.world().svc.lines[l as usize].runs.iter().filter(|r| r.passes(1)).count(), 1, "{what}: served one way");
                assert_eq!(a.one_way_stop(l, click), 0, "{}", a.issue_text());
                picks.push(stand_in_of(&a.world().net, l));
            }
            // a line listing both legs: each stop served once, by the run its leg carries (T-3605)
            let l = a.world_mut().net.alloc_line();
            assert_eq!(a.set_line_with_trains(l, &[p, n, s, q], 4, 2, 0, 30.0, 180.0, 0, 0, "B".into()), 0, "{what}: {}", a.issue_text());
            let net = &a.world().net;
            assert!(!net.line_broken[l as usize] && stand_in_of(net, l).is_empty(), "{what}");
            assert_eq!(a.world().svc.lines[l as usize].runs.iter().map(|r| r.pass.iter().filter(|&&x| x).count()).collect::<Vec<_>>(), [1, 1], "{what}");
            let stops = net.line_stops(l).to_vec();
            a.world_mut().reload();
            out.push((a.into_world(), picks, stops));
        }
        let (cut, cpicks, cstops) = out.pop().unwrap();
        let (split, spicks, sstops) = out.pop().unwrap();
        assert_eq!((spicks, sstops), (cpicks, cstops), "right hand {right_hand}");
        // the legs are curved through their stations
        agree("split legs runs", &run_figures(&split), &run_figures(&cut), 2e-5);
        agree("split legs capacity", &cap_figures(&split), &cap_figures(&cut), 2e-5);
    }
}

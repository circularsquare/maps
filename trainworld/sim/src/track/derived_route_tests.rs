//! T-4036 (track rework stage f): routing to stop points. A line routed to an anchor (a station off the track, where
//! the compile cuts its piece's tracks) by the game's own entry points (a new line, a stop click, a reroute after an
//! edit) gets the stops, path and figures of the same line at the same station splitting the piece at a node.

use super::super::super::capacity::ResKind;
use super::super::super::net::{app_entry, app_path, path_edge};
use super::super::super::wasm::TrackApi;
use super::super::super::world::Op;
use super::*;

/// A world as the app's API, money no object.
fn api_of(w: TrackWorld) -> TrackApi {
    TrackApi::of_world(w)
}

/// The fixture's nodes by where they are: B0, A, C, D.
fn at(w: &TrackWorld, x: f64, y: f64) -> u32 {
    let n = &w.net;
    (0..n.node_count() as u32).filter(|&k| n.node_ok(k) && n.node_ports[k as usize].n > 0).min_by(|&p, &q| {
        let d = |k: u32| (n.node_x[k as usize] - x).hypot(n.node_y[k as usize] - y);
        d(p).total_cmp(&d(q))
    }).unwrap()
}

/// Line `l`'s path in the anchor twin's piece ids: the split twin's second half (`second`) is the whole piece `e`, and
/// pieces made after the split take one id less; the halves' two entries are one.
fn mapped(w: &TrackWorld, l: u32, e: u32, second: Option<u32>) -> Vec<u32> {
    let mut out: Vec<u32> = vec![];
    for &p in w.net.line_path(l) {
        let (piece, dir) = (path_edge(p), app_entry(p) & 1);
        let piece = match second {
            Some(s) if piece == s => e,
            Some(s) if piece > s => piece - 1,
            _ => piece,
        };
        let x = piece << 1 | dir;
        if out.last() != Some(&x) {
            out.push(x);
        }
    }
    out
}

/// The twins agree: every line's stops, its path in piece terms, its runs' figures and every capacity resource.
fn same(what: &str, split: &TrackWorld, cut: &TrackWorld, e: u32, m: u32, rel: f64) {
    // the split's second half: the piece from its station node
    let s = (0..split.net.edge_count() as u32).find(|&k| split.net.edge_ok(k) && split.net.edge_a[k as usize] == m);
    assert!(s.is_some(), "{what}");
    assert_eq!(split.net.line_count(), cut.net.line_count(), "{what}");
    for l in 0..split.net.line_count() as u32 {
        assert_eq!(split.net.line_stops(l), cut.net.line_stops(l), "{what}: line {l}'s stops");
        assert_eq!(mapped(split, l, e, s), mapped(cut, l, e, None), "{what}: line {l}'s path");
        assert_eq!(split.net.line_broken[l as usize], cut.net.line_broken[l as usize], "{what}: line {l}");
    }
    agree(&format!("runs, {what}"), &run_figures(split), &run_figures(cut), rel);
    agree(&format!("capacity, {what}"), &cap_figures(split), &cap_figures(cut), rel);
}

/// The resources of kind `k` standing at node `m`.
fn at_node(w: &TrackWorld, k: ResKind, m: u32) -> usize {
    w.svc.cap.res.iter().filter(|r| r.kind == k && r.node == m).count()
}

const COMBOS: [(bool, bool); 4] = [(false, false), (true, false), (false, true), (true, true)];

/// A new line ending at the station, and one starting there the other way, made as the Lines tab makes them.
#[test]
fn t4036_terminus_at_anchor_as_split() {
    for (single, curved) in COMBOS {
        let what = format!("single {single} curved {curved}");
        let (split, cut, e, m) = twins(single, curved);
        let mut out = vec![];
        for w in [split, cut] {
            let (b0, a, d) = (at(&w, -3000.0, 0.0), at(&w, 0.0, 0.0), at(&w, 9000.0, 0.0));
            let mut api = api_of(w);
            for stops in [vec![b0, a, m], vec![m, d]] {
                let id = api.world_mut().net.alloc_line();
                assert_eq!(api.set_line_with_trains(id, &stops, 4, 2, 1, 30.0, 180.0, 0, 0, format!("T{id}")), 0, "{what}: {}", api.issue_text());
                assert_eq!(api.world_mut().net.line_stops(id), &stops[..], "{what}");
                assert!(!api.world_mut().net.line_broken[id as usize], "{what}");
            }
            api.world_mut().reload();
            out.push(api.into_world());
        }
        let cut = out.pop().unwrap();
        let split = out.pop().unwrap();
        let rel = if curved { 2e-5 } else { 1e-12 };
        same(&what, &split, &cut, e, m, rel);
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
            let mut out = vec![];
            for stops in [vec![b0, a, m], vec![m, d]] {
                let id = api.world_mut().net.alloc_line();
                assert_eq!(api.set_line_with_trains(id, &stops, 4, 2, 1, 30.0, 180.0, 0, 0, format!("T{id}")), 0, "{what}");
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
        let (split, cut, e, m) = twins(single, curved);
        let mut out = vec![];
        for w in [split, cut] {
            let (b0, a) = (at(&w, -3000.0, 0.0), at(&w, 0.0, 0.0));
            let mut api = api_of(w);
            // line 0 runs B0 to D past the station; the preview and the click agree
            let shown = api.insert_stop(0, m);
            assert_eq!(api.add_stop(0, m), 0, "{what}: {}", api.issue_text());
            let stops: Vec<f64> = api.world_mut().net.line_stops(0).iter().map(|&s| s as f64).collect();
            assert_eq!(shown, stops, "{what}");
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
        same(&what, &split, &cut, e, m, if curved { 2e-5 } else { 1e-12 });
        assert!(cut.svc.lines[0].runs.iter().all(|r| r.nodes.contains(&m) && !r.passes(1)), "{what}");
    }
}

/// A piece a line ending at the station runs over is deleted where track goes round: the line is routed again.
#[test]
fn t4036_rerouted_to_anchor_as_split() {
    for (single, curved) in COMBOS {
        let what = format!("single {single} curved {curved}");
        let (split, cut, e, m) = twins(single, curved);
        let mut out = vec![];
        for w in [split, cut] {
            let (c, d) = (at(&w, 6000.0, 0.0), at(&w, 9000.0, 0.0));
            let mut api = api_of(w);
            let id = api.world_mut().net.alloc_line();
            assert_eq!(api.set_line_with_trains(id, &[d, m], 4, 2, 1, 30.0, 180.0, 0, 0, format!("T{id}")), 0, "{what}: {}", api.issue_text());
            let w = api.world_mut();
            let cd = (0..w.net.edge_count() as u32).find(|&k| w.net.edge_ok(k) && w.net.edge_a[k as usize] == c && w.net.edge_b[k as usize] == d).unwrap();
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
            assert!(broken.contains(&id), "{what}");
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
        same(&what, &split, &cut, e, m, if curved { 2e-5 } else { 1e-12 });
    }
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
    let mut w = world();
    let a0 = node(&mut w, -4000.0, 0.0, 0);
    let b = node(&mut w, -2000.0, 0.0, 0);
    let j = node(&mut w, 1000.0, 0.0, 0);
    let k = node(&mut w, 2000.0, 750.0, 0);
    edge(&mut w, a0, b, &[], 0).unwrap();
    edge(&mut w, b, j, &[], 0).unwrap();
    edge(&mut w, j, k, &[(1200.0, 0.0)], 0).unwrap();
    edge(&mut w, k, j, &[(2800.0, 1500.0), (3500.0, -750.0), (1400.0, 0.0)], 0).unwrap();
    for n in [a0, b, k] {
        station(&mut w, n, 200);
    }
    super::super::super::tests::terminals_at_dead_ends(&mut w);
    w
}

/// The loop tools and related lines at an anchor: a line ending at the station is turned round the loop past it
/// (`turn_end`: `turn_last`, `every_pass`), and the lines related to a line stopping there see the other line's stop
/// there, as at the split station.
#[test]
fn t4036_loop_tools_and_related_at_anchor_as_split() {
    let (split, cut, m) = twins_of(barbell, 1, 2000.0);
    let mut out = vec![];
    let mut related = vec![];
    for w in [split, cut] {
        let (a0, b) = (at(&w, -4000.0, 0.0), at(&w, -2000.0, 0.0));
        let mut api = api_of(w);
        let id = api.world_mut().net.alloc_line();
        assert_eq!(api.set_line_with_trains(id, &[a0, b, m], 4, 2, 1, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", api.issue_text());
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
    same("barbell", &split, &cut, 1, m, 1e-9);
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
        assert_eq!(net.line_picks(id), &[(e, w)], "the click picked W for the other way");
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

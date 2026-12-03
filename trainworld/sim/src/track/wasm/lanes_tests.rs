//! T-3137: the tracks of a piece and the moves at nodes, now from the compile (T-3444 stage 3a1, `compile.rs`).

use super::*;
use crate::track::capacity::junction_crosses;
use crate::track::compile::{WAY_AB, WAY_BA};
use crate::track::net::{path_dir, path_edge};

fn api(right_hand: bool) -> TrackApi {
    let mut a = TrackApi::new(-73.985, 40.758, right_hand);
    a.set_cash(1e9);
    a
}
fn free(x: f64, y: f64) -> [f64; 5] {
    [0.0, 0.0, x, y, 0.0]
}
fn ends(a: [f64; 5], b: [f64; 5]) -> Vec<f64> {
    a.iter().chain(b.iter()).copied().collect()
}
fn edge_at(a: &TrackApi, x: f64, y: f64) -> u32 {
    (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e) && a.w.net.project(e, x, y).1 < 1.0).unwrap()
}
fn junctions(a: &TrackApi) -> Vec<u32> {
    let n = &a.w.net;
    (0..n.node_count() as u32).filter(|&k| n.node_ok(k) && n.node_ports[k as usize].n >= 3).collect()
}

/// Every single-track piece's joins cleared, as a save from before joins has them (T-3137 C2), and so its base offset, which
/// a join gives (T-4727).
fn unjoin(a: &mut TrackApi) {
    let singles: Vec<u32> = (0..a.w.net.edge_count() as u32).filter(|&e| a.w.net.edge_ok(e) && a.w.net.edge_tracks[e as usize] == 1).collect();
    for e in singles {
        let d = a.w.net.edge_data(e).unwrap();
        let mut tracks = d.tracks.cleared_at(0).cleared_at(1);
        tracks.recs_mut()[0].off = None;
        a.w.apply(Op::Edge { id: e, data: Some(EdgeData { tracks, ..d }) }).unwrap();
    }
}

/// A double main with a double Y to one side and a single branch to the other, the single branch
/// one way if `oneway` is set; no joins (C1's tests: the move table before joins).
fn network(right_hand: bool, oneway: u8) -> TrackApi {
    let mut a = api(right_hand);
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(6000.0, 0.0)), &[], 2, false), 0);
    let e = edge_at(&a, 1500.0, 0.0);
    assert_eq!(a.add_route(&ends([2.0, e as f64, 1500.0, 0.0, 0.0], free(3500.0, -1500.0)), &[], 2, false), 0);
    let e = edge_at(&a, 3500.0, 0.0);
    assert_eq!(a.add_route(&ends([2.0, e as f64, 3500.0, 0.0, 0.0], free(5000.0, 1500.0)), &[], 1, false), 0);
    unjoin(&mut a);
    if oneway != 0 {
        let s = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e) && a.w.net.edge_tracks[e as usize] == 1).unwrap();
        assert_eq!(a.set_edge_oneway(s, oneway), 0, "{}", a.issues());
    }
    a
}

/// Each piece's tracks by running side: double track's two 2 m either side of the centre line, the right one looking
/// from a to b carrying a to b with right-hand running, the one running a to b first in id order; single track's one
/// on the centre line running its way. Ids come in blocks of two per piece in piece order on a fresh network.
#[test]
fn t3137_tracks_by_running_side() {
    for right_hand in [true, false] {
        let a = network(right_hand, 0);
        let net = &a.w.net;
        for e in (0..net.edge_count() as u32).filter(|&e| net.edge_ok(e)) {
            let ts: Vec<_> = net.piece_tracks(e).map(|t| net.track(t)).collect();
            assert!(ts.iter().all(|t| t.piece == e));
            assert_eq!(net.piece_tracks(e).next().unwrap().0, 2 * e, "ids in piece order");
            if net.edge_tracks[e as usize] == 1 {
                assert_eq!(ts.len(), 1);
                assert_eq!((ts[0].off, ts[0].way), (0.0, WAY_AB | WAY_BA));
                continue;
            }
            let (ab, ba) = (ts[0], ts[1]);
            assert_eq!((ab.way, ba.way), (WAY_AB, WAY_BA));
            // keep right: the right track looking from a to b (negative offset) carries a to b
            assert_eq!((ab.off, ba.off), if right_hand { (-2.0, 2.0) } else { (2.0, -2.0) });
            assert_eq!(net.track_of(net.entry_for(e, 0)).map(|t| net.track(t)), Some(ab));
            assert_eq!(net.track_of(net.entry_for(e, 1)).map(|t| net.track(t)), Some(ba));
        }
    }
    for (oneway, ways) in [(1, WAY_AB), (2, WAY_BA)] {
        let a = network(true, oneway);
        let s = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e) && a.w.net.edge_tracks[e as usize] == 1).unwrap();
        let t = a.w.net.piece_tracks(s).next().unwrap();
        assert_eq!(a.w.net.track(t).way, ways);
        assert_eq!(a.w.net.dir_ok(a.w.net.entry_for(s, 0)), oneway == 1);
        assert_eq!(a.w.net.dir_ok(a.w.net.entry_for(s, 1)), oneway == 2);
    }
}

/// Track ids stay put (T-3444 stage 3a1): an edit elsewhere keeps every piece's, a piece deleted and brought back by
/// undo gets its own back, and single track made double keeps its block.
#[test]
fn t3951_track_ids_stay_put() {
    let mut a = network(true, 0);
    let ids = |a: &TrackApi| -> Vec<(u32, Vec<u32>)> {
        let n = &a.w.net;
        (0..n.edge_count() as u32).filter(|&e| n.edge_ok(e)).map(|e| (e, n.piece_tracks(e).map(|t| t.0).collect())).collect()
    };
    let before = ids(&a);
    assert_eq!(a.add_route(&ends(free(0.0, 5000.0), free(3000.0, 5000.0)), &[], 2, false), 0, "{}", a.issues());
    let after = ids(&a);
    assert!(after.len() > before.len() && before.iter().all(|x| after.contains(x)), "{before:?} {after:?}");
    let e = edge_at(&a, 1000.0, 5000.0);
    assert_eq!(a.delete_edge(e), 0, "{}", a.issues());
    assert_eq!(a.w.net.piece_tracks(e).count(), 0);
    a.undo();
    assert_eq!(ids(&a), after);
    let s = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e) && a.w.net.edge_tracks[e as usize] == 1).unwrap();
    let first = a.w.net.piece_tracks(s).next().unwrap();
    let d = a.w.net.edge_data(s).unwrap();
    a.w.apply(Op::Edge { id: s, data: Some(EdgeData { tracks: Tracks::new(2), ..d }) }).unwrap();
    let now: Vec<_> = a.w.net.piece_tracks(s).collect();
    assert_eq!((now.len(), now[0]), (2, first));
    assert!(ids(&a).iter().filter(|x| x.0 != s).all(|x| after.contains(x)));
}

/// The rank arithmetic the move table replaced: ports right to left, a double port's two tracks by
/// running side, a single port in between, in units of one track.
fn old_track_pos(net: &Network, n: u32, k: usize, along: bool) -> f64 {
    let p = &net.node_ports[n as usize];
    let rank = p.rank[k] as f64 * 2.0;
    if net.edge_tracks[(p.end[k] >> 1) as usize] == 1 {
        rank + 0.5
    } else if along == net.right_hand {
        rank
    } else {
        rank + 1.0
    }
}

/// Every move the old rule allowed (opposite sides, both ways allowed) is in the table, and no other; and any two
/// moves cross at the node exactly when they crossed by the old rank positions, whatever the track ends' places in
/// metres (two double ends 8 m apart as before, a single end half its neighbour's width plus 4 m off).
#[test]
fn t3137_table_matches_the_rank_rule() {
    for right_hand in [true, false] {
        for oneway in [0, 1, 2] {
            let a = network(right_hand, oneway);
            let net = &a.w.net;
            assert_eq!(junctions(&a).len(), 2);
            for n in (0..net.node_count() as u32).filter(|&n| net.node_ok(n)) {
                let p = &net.node_ports[n as usize];
                let mut old_moves = vec![];
                for i in 0..p.n as usize {
                    for j in 0..p.n as usize {
                        let old = p.side[i] != p.side[j] && net.port_entries(p.end[i] ^ 1).next().is_some() && net.port_entries(p.end[j]).next().is_some();
                        assert_eq!(net.port_moves(n, i, j), old, "right hand {right_hand}, one way {oneway}, node {n}, {i} to {j}");
                        if old {
                            // arriving through an end on side 0, or leaving through one on side 1, runs along the heading
                            let (ai, bj) = (old_track_pos(net, n, i, p.side[i] == 0), old_track_pos(net, n, j, p.side[j] == 1));
                            old_moves.push(if p.side[i] == 0 { (ai, bj) } else { (bj, ai) });
                        }
                    }
                }
                let now = net.node_move_places(n);
                assert_eq!(now.len(), old_moves.len());
                let crosses = |m: &[(f64, f64)]| -> Vec<bool> { (0..m.len()).flat_map(|x| (0..m.len()).map(move |y| (x, y))).map(|(x, y)| (m[x].0 - m[y].0) * (m[x].1 - m[y].1) < 0.0).collect() };
                // both lists follow (arriving end, leaving end) in port order
                assert_eq!(crosses(&now), crosses(&old_moves), "node {n}");
            }
        }
    }
}

/// Routing, line checks and the badge read the table: a move taken out of it is no longer routed,
/// a line through it is broken, and a junction whose only crossing move is gone loses its badge.
#[test]
fn t3137_routing_reads_the_table() {
    let mut a = network(true, 0);
    let y = *junctions(&a).iter().find(|&&j| (a.w.net.node_x[j as usize] - 1500.0).abs() < 1.0).unwrap();
    let ends_ = |a: &TrackApi| -> Vec<u32> { (0..a.w.net.node_count() as u32).filter(|&n| a.w.net.node_ok(n) && a.w.net.node_ports[n as usize].n == 1).collect() };
    for n in ends_(&a) {
        let (x, yy) = (a.w.net.node_x[n as usize], a.w.net.node_y[n as usize]);
        assert_eq!(a.add_station(1, n, x, yy, 200, "S".into()), 0, "{}", a.issues());
    }
    let near = |a: &TrackApi, x: f64, y: f64| *ends_(a).iter().min_by(|&&p, &&q| {
        let d = |n: u32| (a.w.net.node_x[n as usize] - x).hypot(a.w.net.node_y[n as usize] - y);
        d(p).total_cmp(&d(q))
    }).unwrap();
    let (w, b) = (near(&a, 0.0, 0.0), near(&a, 3500.0, -1500.0));
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &[w, b], 4, 2, 0, 30.0, 180.0, 0, 0, "Y".into()), 0, "{}", a.issues());
    let path = a.w.net.line_path(l).to_vec();
    let at = path.iter().position(|&p| a.w.net.path_nodes(p).1 == y).unwrap();
    let (p, q) = (path[at], path[at + 1]);
    assert!(a.w.net.move_ok(p, q));
    assert!(junction_crosses(&a.w.net, y));
    // the branch move out of the table, both ways: no route, the line broken, no crossing left
    let ports = a.w.net.node_ports[y as usize];
    let (i, j) = (ports.find(path_edge(p), 1 - path_dir(p)).unwrap(), ports.find(path_edge(q), path_dir(q)).unwrap());
    a.w.net.drop_moves(y, i, j);
    assert!(!a.w.net.move_ok(p, q));
    assert_eq!(a.w.net.route(&[w, b], crate::track::net::StopRules::NONE), None);
    assert!(a.w.net.check_line(l).is_err());
    assert_eq!(a.w.net.node_compiled(y).moves.len(), 2, "only the main's two moves are left");
    assert!(!junction_crosses(&a.w.net, y));
}

/// Partners (T-3444 stage 3a2): a double's two tracks each other's, a two-way single its own, a one-way single none;
/// on drawn quad each pair's own, never across the bundle's slots.
#[test]
fn t3952_partners() {
    for oneway in [0, 1] {
        let a = network(true, oneway);
        let net = &a.w.net;
        for e in (0..net.edge_count() as u32).filter(|&e| net.edge_ok(e)) {
            let ts: Vec<_> = net.piece_tracks(e).collect();
            match ts[..] {
                [t] => assert_eq!(net.track(t).partner, (oneway == 0).then_some(t), "single {e}"),
                [x, y] => assert_eq!((net.track(x).partner, net.track(y).partner), (Some(y), Some(x)), "double {e}"),
                _ => unreachable!(),
            }
        }
    }
    let mut a = api(true);
    a.old_quads = true;
    a.set_route_tangent(true);
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(3000.0, 0.0)), &[], 4, false), 0, "{}", a.issues());
    let net = &a.w.net;
    let quad: Vec<u32> = (0..net.edge_count() as u32).filter(|&e| net.edge_ok(e)).collect();
    assert!(quad.len() >= 2 && quad.iter().all(|&e| net.edge_bundle[e as usize].is_some()));
    for &e in &quad {
        for t in net.piece_tracks(e) {
            let p = net.track(t).partner.unwrap();
            assert_eq!((net.track(p).piece, net.track(p).partner), (e, Some(t)));
        }
    }
}

/// Turn moves (T-5049 real loops only): at a bare end or station, only two-way tracks (`way == 3`, same track
/// `x.track == y.track`) have turn moves — never cross-track teleports on one-way double track; none at a junction.
/// Line checks and routing read them: a line turning at a station is broken once that station's turns are out of the
/// table, and a route that turns at a bare end is no longer found once that end's are.
#[test]
fn t3952_turns_read_the_table() {
    for oneway in [0, 1] {
        let a = network(true, oneway);
        let net = &a.w.net;
        for n in (0..net.node_count() as u32).filter(|&n| net.node_ok(n)) {
            let nt = net.node_compiled(n);
            let want = match net.node_ports[n as usize].n {
                1 => {
                    let e = net.node_ports[n as usize].end[0] >> 1;
                    net.slot_ways(e).iter().filter(|&&w| w == 3).count()
                }
                _ => 0,
            };
            assert_eq!(nt.turns.len(), want, "node {n}");
            for &(x, y) in &nt.turns {
                let (x, y) = (nt.ends[x as usize], nt.ends[y as usize]);
                assert_eq!(x.track, y.track, "same-track reversal only");
            }
        }
    }
    let mut a = network(true, 0);
    let ends_ = |a: &TrackApi| -> Vec<u32> { (0..a.w.net.node_count() as u32).filter(|&n| a.w.net.node_ok(n) && a.w.net.node_ports[n as usize].n == 1).collect() };
    for n in ends_(&a) {
        let (x, yy) = (a.w.net.node_x[n as usize], a.w.net.node_y[n as usize]);
        assert_eq!(a.add_station(1, n, x, yy, 200, "S".into()), 0, "{}", a.issues());
    }
    let near = |a: &TrackApi, x: f64, y: f64| *ends_(a).iter().min_by(|&&p, &&q| {
        let d = |n: u32| (a.w.net.node_x[n as usize] - x).hypot(a.w.net.node_y[n as usize] - y);
        d(p).total_cmp(&d(q))
    }).unwrap();
    let (w, east, b) = (near(&a, 0.0, 0.0), near(&a, 6000.0, 0.0), near(&a, 3500.0, -1500.0));
    assert_eq!(a.w.net.node_compiled(w).turns.len(), 0, "one-way double end has no cross-track turn");
    // Make the west stub two-way so trains physically reverse in-place at W
    let ew = a.w.net.node_ports[w as usize].end[0] >> 1;
    assert_eq!(a.set_tracks_way(&[ew, ew], &[0, 1], &[3, 3]), 0, "{}", a.issues());
    assert_eq!(a.w.net.node_compiled(w).turns.len(), 2, "two-way tracks at W each have a same-track turn");
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &[east, w, b], 4, 2, 0, 30.0, 180.0, 0, 0, "T".into()), 0, "{}", a.issues());
    let path = a.w.net.line_path(l).to_vec();
    let k = path.iter().position(|&p| a.w.net.path_nodes(p).1 == w).unwrap();
    assert!(a.w.net.turns_back(path[k], path[k + 1]) && a.w.net.turn_ok(path[k], path[k + 1]));
    assert!(a.w.net.check_line(l).is_ok());
    a.w.net.drop_turns(w);
    assert!(!a.w.net.turn_ok(path[k], path[k + 1]));
    assert!(a.w.net.check_line(l).is_err());
    // from a station east of the Y to the Y's end, the only way turns at the main's bare west end (once two-way)
    let mut a = network(true, 0);
    let b = near(&a, 3500.0, -1500.0);
    assert_eq!(a.add_station(1, b, a.w.net.node_x[b as usize], a.w.net.node_y[b as usize], 200, "B".into()), 0, "{}", a.issues());
    let e = edge_at(&a, 2500.0, 0.0);
    assert_eq!(a.add_station(2, e, 2500.0, 0.0, 200, "M".into()), 0, "{}", a.issues());
    let m = (0..a.w.net.node_count() as u32).find(|&n| a.w.net.node_ok(n) && a.w.net.platform_len(n) > 0 && n != b).unwrap();
    let w = near(&a, 0.0, 0.0);
    let ew = a.w.net.node_ports[w as usize].end[0] >> 1;
    assert_eq!(a.set_tracks_way(&[ew, ew], &[0, 1], &[3, 3]), 0, "{}", a.issues());
    let path = a.w.net.route(&[m, b], crate::track::net::StopRules::NONE).expect("a route turning at the west end");
    assert!(a.w.net.path_reversals(&path).iter().any(|&k| a.w.net.path_nodes(path[k]).0 == w), "{path:?}");
    a.w.net.drop_turns(w);
    assert_eq!(a.w.net.route(&[m, b], crate::track::net::StopRules::NONE), None);
}

// ---- C2: single track joined to one track of double track, and the way it runs

fn on_edge(a: &TrackApi, x: f64, y: f64) -> [f64; 5] {
    [2.0, edge_at(a, x, y) as f64, x, y, 0.0]
}
/// An end on the track nearest (x, y), at the point of it nearest.
fn near_track(a: &TrackApi, x: f64, y: f64) -> [f64; 5] {
    let n = &a.w.net;
    let e = (0..n.edge_count() as u32).filter(|&e| n.edge_ok(e)).min_by(|&p, &q| n.project(p, x, y).1.total_cmp(&n.project(q, x, y).1)).unwrap();
    let (px, py, _) = crate::track::geom::pos_at(n.edge_pieces(e), n.project(e, x, y).0);
    [2.0, e as f64, px, py, 0.0]
}
fn node_near(a: &TrackApi, x: f64, y: f64) -> u32 {
    let n = &a.w.net;
    let d = |k: u32| (n.node_x[k as usize] - x).hypot(n.node_y[k as usize] - y);
    (0..n.node_count() as u32).filter(|&k| n.node_ok(k)).min_by(|&p, &q| d(p).total_cmp(&d(q))).unwrap()
}
fn at_node(a: &TrackApi, n: u32) -> [f64; 5] {
    [1.0, n as f64, a.w.net.node_x[n as usize], a.w.net.node_y[n as usize], 0.0]
}
fn singles(a: &TrackApi) -> Vec<u32> {
    (0..a.w.net.edge_count() as u32).filter(|&e| a.w.net.edge_ok(e) && a.w.net.edge_tracks[e as usize] == 1).collect()
}
fn bare_ends(a: &TrackApi) -> Vec<u32> {
    (0..a.w.net.node_count() as u32).filter(|&n| a.w.net.node_ok(n) && a.w.net.node_ports[n as usize].n == 1).collect()
}
fn stations_at_ends(a: &mut TrackApi) {
    for n in bare_ends(a) {
        let (x, y) = (a.w.net.node_x[n as usize], a.w.net.node_y[n as usize]);
        assert_eq!(a.add_station(1, n, x, y, 200, "S".into()), 0, "{}", a.issues());
    }
}

/// A flyover laid by hand: a double main west to east, a double branch from J3 north-east, and two
/// single legs from one point J on the main, one off each side: the north one to the branch's end,
/// the south one round over the main to it too. Drawn with the tool's own joins, each runs one
/// way, the way trains come into it, and no move crosses at J or J3.
#[test]
fn t3137_hand_made_flyover_runs_one_way_with_no_badge() {
    let mut a = api(true);
    a.set_design_speed(80.0);
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(8000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    assert_eq!(a.add_route(&ends(free(3500.0, 1500.0), free(6000.0, 3500.0)), &[], 2, false), 0, "{}", a.issues());
    let j3 = node_near(&a, 3500.0, 1500.0);
    assert_eq!(a.add_route(&ends(on_edge(&a, 1000.0, 0.0), at_node(&a, j3)), &[], 1, false), 0, "{}", a.issues());
    // T-3956 / T-5172: at both the main and the branch's loose end, linked track-to-track (`Join::Link`)
    assert_eq!(a.w.net.end_join(*a.route_pieces.first().unwrap() << 1), Join::Link, "linked to the north track at start");
    assert_eq!(a.w.net.end_join(*a.route_pieces.last().unwrap() << 1 | 1), Join::Link, "linked to the north track at end");
    let north: Vec<u32> = singles(&a);
    let j = node_near(&a, 1000.0, 0.0);
    a.set_route_ramp(true);
    let r = a.add_route(&ends(at_node(&a, j), at_node(&a, j3)), &[2000.0, -300.0, 0.0, 0.0, 2800.0, 300.0, 0.0, 0.0], 1, false);
    a.set_route_ramp(false);
    assert_eq!(r, 0, "{}", a.issues());
    assert_eq!(a.w.net.end_join(*a.route_pieces.first().unwrap() << 1), Join::Link, "linked to the south track at J");
    assert_eq!(a.w.net.end_join(*a.route_pieces.last().unwrap() << 1 | 1), Join::Link, "linked at J3");
    let net = &a.w.net;
    for e in singles(&a) {
        // the north leg was drawn from J, so runs b to a, into the main; the south one a to b
        let want = if north.contains(&e) { 2 } else { 1 };
        assert_eq!(net.edge_way(e), want, "piece {e}");
    }
    for n in [j, j3] {
        assert!(!junction_crosses(net, n), "no move crosses at {n}");
    }
    // a line from the main's west end to the branch goes out by the south leg and back by the north
    stations_at_ends(&mut a);
    let (w, b) = (node_near(&a, 0.0, 0.0), node_near(&a, 6000.0, 3500.0));
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &[w, b], 4, 2, 0, 30.0, 180.0, 0, 0, "F".into()), 0, "{}", a.issues());
    let net = &a.w.net;
    assert!(!net.line_broken[l as usize]);
    let back = net.back_path(l).unwrap();
    assert!(net.line_path(l).iter().chain(&back).all(|&p| net.dir_ok(p)));
    assert!(back.iter().any(|&p| north.contains(&path_edge(p))) && !net.line_path(l).iter().any(|&p| north.contains(&path_edge(p))));
}

/// T-3954: the return run by partner lookup is today's path run backward wherever that runs: on every piece of
/// double, two-way single and one-way single track, either running side, an entry's partner entry is `p ^ 1` exactly
/// where both run, and none otherwise; and each entry's span names the slot the save writes.
#[test]
fn t3954_partner_is_reverse() {
    for right_hand in [true, false] {
        for oneway in [0, 1, 2] {
            let a = network(right_hand, oneway);
            let net = &a.w.net;
            for e in (0..net.edge_count() as u32).filter(|&e| net.edge_ok(e)) {
                for dir in 0..2 {
                    let (p, q) = (net.entry_for(e, dir), net.entry_for(e, 1 - dir));
                    assert_eq!(net.partner_entry(p), (net.dir_ok(p) && net.dir_ok(q)).then_some(q), "entry {p:?}");
                    let s = net.span_of(p);
                    assert_eq!((s.piece, s.dir as u32, net.span_entry(s)), (e, dir, p));
                    // the slot of the track running that way, from the left looking a to b
                    let t = net.piece_tracks(e).find(|&t| net.track(t).way & if dir == 0 { WAY_AB } else { WAY_BA } != 0);
                    if let (Some(t), 2) = (t, net.edge_tracks[e as usize]) {
                        assert_eq!(s.slot, Some((net.track(t).off > 0.0) as u8 ^ 1), "the left track is slot 0");
                    }
                }
            }
        }
    }
}

/// T-3954: a line whose return goes round one-way track keeps the route it found (`line_back`): an edit elsewhere
/// leaves it and no longer rebuilds the line; an edit of a piece it runs over routes it again in the same edit,
/// whose undo puts back the kept one exactly; the save carries it.
#[test]
fn t3954_kept_return_stays_until_its_track_is_touched() {
    let mut a = api(true);
    a.set_design_speed(80.0);
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(8000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    assert_eq!(a.add_route(&ends(free(3500.0, 1500.0), free(6000.0, 3500.0)), &[], 2, false), 0, "{}", a.issues());
    let j3 = node_near(&a, 3500.0, 1500.0);
    assert_eq!(a.add_route(&ends(on_edge(&a, 1000.0, 0.0), at_node(&a, j3)), &[], 1, false), 0, "{}", a.issues());
    let north: Vec<u32> = singles(&a);
    let j = node_near(&a, 1000.0, 0.0);
    a.set_route_ramp(true);
    let r = a.add_route(&ends(at_node(&a, j), at_node(&a, j3)), &[2000.0, -300.0, 0.0, 0.0, 2800.0, 300.0, 0.0, 0.0], 1, false);
    a.set_route_ramp(false);
    assert_eq!(r, 0, "{}", a.issues());
    stations_at_ends(&mut a);
    let (w, b) = (node_near(&a, 0.0, 0.0), node_near(&a, 6000.0, 3500.0));
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &[w, b], 4, 2, 0, 30.0, 180.0, 0, 0, "F".into()), 0, "{}", a.issues());
    let kept = a.w.net.line_back[l as usize].clone().expect("a routed return is kept");
    let fresh = a.w.net.back_run_of(a.w.net.line_stops(l), a.w.net.line_path(l), crate::track::net::StopRules::NONE).unwrap();
    assert_eq!((kept.stops.clone(), kept.path.clone()), fresh);
    assert!(kept.path.iter().any(|&p| north.contains(&path_edge(p))));
    assert_eq!(a.w.net.kept_back(l), Some(&kept), "it runs");
    // far track: the kept return stays, and the line is no longer one an edit rebuilds whatever it touches
    let before: Vec<u32> = (0..a.w.net.edge_count() as u32).collect();
    assert_eq!(a.add_route(&ends(free(0.0, -5000.0), free(3000.0, -5000.0)), &[], 2, false), 0, "{}", a.issues());
    let new: Vec<u32> = (0..a.w.net.edge_count() as u32).filter(|e| !before.contains(e) && a.w.net.edge_ok(*e)).collect();
    assert_eq!(a.w.net.line_back[l as usize].as_ref(), Some(&kept));
    assert!(!a.w.net.back_watch(&new).contains(&l));
    assert!(a.w.net.back_watch(&north).contains(&l), "a piece under its return watches it");
    // the save carries it: decoded as written, before any load routes one
    let bytes = a.save();
    let decoded = crate::track::save::decode(&bytes).unwrap();
    assert_eq!(decoded.line_back[l as usize].as_ref(), Some(&kept));
    let mut c = api(true);
    assert!(c.load(&bytes));
    assert_eq!(c.w.net.line_back[l as usize].as_ref(), Some(&kept));
    assert_eq!(c.save(), bytes);
    // a station split into the north leg: the return is routed again in the edit, over the leg's two parts; the
    // undo puts the kept one back
    let leg = *north.iter().find(|&&e| kept.path.iter().any(|&p| path_edge(p) == e)).unwrap();
    let path = a.w.net.line_path(l).to_vec();
    // T-5197: a split of that leg sketched splits `line_back` in place so the kept return still runs;
    // unsketching restores the original kept return.
    let (node, new_edge) = (a.w.net.alloc_node(), a.w.net.alloc_edge());
    let s = a.w.net.edge_len[leg as usize] / 2.0;
    let inv = a.w.sketch(Op::Split { edge: leg, s, node, new_edge }, false).unwrap();
    assert_eq!(a.w.net.kept_back(l).map(|b| b.path.len()), Some(kept.path.len() + 1));
    assert!(!a.w.net.line_broken[l as usize] && a.w.net.back_run(l).is_some());
    a.w.unsketch(inv);
    assert_eq!(a.w.net.kept_back(l), Some(&kept));
    // T-3954: a stale kept return that no longer runs counts for nothing and the return is worked out meanwhile.
    let stale = crate::track::net::RoutedBack { stops: kept.stops.clone(), path: vec![kept.path[0]] };
    let inv = a.w.sketch(Op::Back { id: l, back: Some(stale) }, false).unwrap();
    assert!(a.w.net.line_back[l as usize].is_some() && a.w.net.kept_back(l).is_none());
    assert!(!a.w.net.line_broken[l as usize] && a.w.net.back_run(l).is_some());
    a.w.unsketch(inv);
    assert_eq!(a.w.net.kept_back(l), Some(&kept));
    let (x, y, _) = crate::track::geom::pos_at(a.w.net.edge_pieces(leg), a.w.net.edge_len[leg as usize] / 2.0);
    assert_eq!(a.add_station(2, leg, x, y, 200, "N".into()), 0, "{}", a.issues());
    let now = a.w.net.line_back[l as usize].clone().expect("still routed round");
    assert_ne!(now, kept, "routed again in the edit");
    assert_eq!(now.path.len(), kept.path.len() + 1);
    assert_eq!(Some(now), a.w.net.back_to_keep(l));
    a.undo();
    assert_eq!(a.w.net.line_path(l), &path[..]);
    assert_eq!(a.w.net.line_back[l as usize].as_ref(), Some(&kept), "the undo puts back the kept return");
    assert!(!a.w.net.line_broken[l as usize]);
}

/// A single-track branch to a station (a terminus) runs both ways though joined to one track, and
/// its trains back cross the other track: the badge stays. A stub to open ground runs one way.
#[test]
fn t3137_terminus_branch_stays_two_way_with_its_badge() {
    for right_hand in [true, false] {
        let mut a = api(right_hand);
        assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(6000.0, 0.0)), &[], 2, false), 0);
        assert_eq!(a.add_route(&ends(on_edge(&a, 2000.0, 0.0), free(3500.0, 1500.0)), &[], 1, false), 0, "{}", a.issues());
        let j = junctions(&a)[0];
        let stub = singles(&a);
        // north of an eastward main: with right-hand running its track runs west, into the main
        let want = if right_hand { 2 } else { 1 };
        assert!(stub.iter().all(|&e| a.w.net.edge_way(e) == want));
        assert!(!junction_crosses(&a.w.net, j));
        stations_at_ends(&mut a);
        assert!(singles(&a).iter().all(|&e| a.w.net.edge_way(e) == 0));
        assert!(singles(&a).iter().any(|&e| (0..2u32).any(|k| a.w.net.end_join(e << 1 | k) == Join::Link)), "the link is kept");
        // T-5121: no automatic single-lead crossover when drawing single off double
        assert!(!junction_crosses(&a.w.net, j));
        assert_eq!(a.w.net.oneway_of(stub[0]), 0, "nothing stored but the link");
    }
}

/// Setting a stub's way moves its track-to-track link at the junction to the track that carries it; pinning both ways
/// and going back to automatic leave the link, and the way then follows it.
#[test]
fn t3137_setting_a_way_moves_the_join() {
    for right_hand in [true, false] {
        let mut a = api(right_hand);
        assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(6000.0, 0.0)), &[], 2, false), 0);
        assert_eq!(a.add_route(&ends(on_edge(&a, 2000.0, 0.0), free(3500.0, 1500.0)), &[], 1, false), 0, "{}", a.issues());
        let s = singles(&a)[0];
        let end = (0..2u32).find(|&k| a.w.net.join_applies(s << 1 | k)).expect("one end at the junction");
        let was = a.edge_way(s);
        assert!(was != 0);
        let slot_of = |a: &TrackApi| a.w.net.linked_ends(s << 1 | end, 0)[0].1;
        let slot_was = slot_of(&a);
        // the other way
        assert_eq!(a.set_edge_oneway(s, 3 - was), 0, "{}", a.issues());
        assert_eq!(a.edge_way(s), 3 - was);
        assert_ne!(slot_of(&a), slot_was, "the link moved to the other track");
        // pinned both ways: link stays, way 0, stored 3
        assert_eq!(a.set_edge_oneway(s, 3), 0, "{}", a.issues());
        assert_eq!((a.edge_oneway(s), a.edge_way(s)), (3, 0));
        assert_ne!(slot_of(&a), slot_was);
        // automatic: nothing stored, the way follows the moved link
        assert_eq!(a.set_edge_oneway(s, 0), 0, "{}", a.issues());
        assert_eq!((a.edge_oneway(s), a.edge_way(s)), (0, 3 - was));
        // and back
        assert_eq!(a.set_edge_oneway(s, was), 0, "{}", a.issues());
        assert_eq!(slot_of(&a), slot_was);
        assert_eq!(a.undo(), 0);
        assert_ne!(slot_of(&a), slot_was);
    }
}

/// A single-track link whose joins send trains out of it at both ends runs both ways (the setup
/// works badly, as Anita expects), its junctions flat. The player's way wins over the joins.
#[test]
fn t3137_inconsistent_joins_run_both_ways() {
    let mut a = api(true);
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(6000.0, 0.0)), &[], 2, false), 0);
    assert_eq!(a.add_route(&ends(free(0.0, 3000.0), free(6000.0, 3000.0)), &[], 2, false), 0);
    assert_eq!(a.add_route(&ends(on_edge(&a, 1500.0, 0.0), on_edge(&a, 4500.0, 3000.0)), &[], 1, false), 0, "{}", a.issues());
    let j0 = a.w.net.end_join(*a.route_pieces.first().unwrap() << 1);
    let j1 = a.w.net.end_join(*a.route_pieces.last().unwrap() << 1 | 1);
    assert!(j0 == Join::Link && j1 == Join::Link, "[{j0:?}, {j1:?}]");
    assert!(singles(&a).iter().all(|&e| a.w.net.edge_way(e) == 0));
    for j in junctions(&a) {
        // T-5121: no automatic single-lead crossover at either junction
        assert!(!junction_crosses(&a.w.net, j));
    }
    let s = singles(&a)[0];
    assert_eq!(a.set_edge_oneway(s, 1), 0, "{}", a.issues());
    assert_eq!(a.edge_way(s), 1);
    assert_eq!(a.set_edge_oneway(s, 3), 0, "{}", a.issues());
    assert_eq!((a.edge_oneway(s), a.edge_way(s)), (3, 0));
}

/// An edit that changes a run's way moves a line that ran against it onto another way through its
/// same stops, in the same edit.
#[test]
fn t3137_a_way_change_reroutes_a_line() {
    let mut a = api(true);
    // Double W -> J, double N -> E, with a single `leg` drawn straight between their bare ends (unjoined: both ways)
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(1000.0, 0.0)), &[], 2, false), 0);
    assert_eq!(a.add_route(&ends(free(4000.0, 0.0), free(6000.0, 0.0)), &[], 2, false), 0);
    let (j, n) = (node_near(&a, 1000.0, 0.0), node_near(&a, 4000.0, 0.0));
    assert_eq!(a.add_route(&ends(at_node(&a, j), at_node(&a, n)), &[], 1, false), 0, "{}", a.issues());
    let leg = singles(&a);
    assert!(leg.iter().all(|&e| a.w.net.edge_way(e) == 0));
    stations_at_ends(&mut a);
    let (w, e) = (node_near(&a, 0.0, 0.0), node_near(&a, 6000.0, 0.0));
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &[w, e], 4, 2, 0, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
    let was = a.w.net.line_path(l).to_vec();
    assert!(was.iter().any(|&p| leg.contains(&path_edge(p))), "the line runs over L");
    // K: a double link further north, another way between the stations
    assert_eq!(a.add_route(&ends(on_edge(&a, 500.0, 0.0), on_edge(&a, 5000.0, 0.0)), &[2750.0, 1200.0, 0.0, 0.0], 2, false), 0, "{}", a.issues());
    let was = a.w.net.line_path(l).to_vec();
    assert!(was.iter().any(|&p| leg.contains(&path_edge(p))), "no way changed: the line stays on L");
    // A second single from J to N curving south splits J and N: `leg` links to the north (westbound) track at both
    // ends, so `leg` runs one way (b->a, westbound) against L's eastbound run -> L reroutes off `leg` onto K / new leg
    assert_eq!(a.add_route(&ends(at_node(&a, j), at_node(&a, n)), &[2500.0, -500.0, 0.0, 0.0], 1, false), 0, "{}", a.issues());
    let net = &a.w.net;
    assert!(leg.iter().all(|&e| net.edge_way(e) == 2), "{:?}", leg.iter().map(|&e| net.edge_way(e)).collect::<Vec<_>>());
    assert!(!net.line_broken[l as usize]);
    let now = net.line_path(l).to_vec();
    assert!(now.iter().all(|&p| !leg.contains(&path_edge(p))), "rerouted off westbound leg: {now:?}");
    // one edit: undo puts the line back
    assert_eq!(a.undo(), 0, "{}", a.issues());
    assert_eq!(a.w.net.line_path(l), &was[..]);
    assert!(leg.iter().all(|&e| a.w.net.edge_way(e) == 0));
}

/// Joins and a way set to 3 survive a save; a save with none reads every way as both.
#[test]
fn t3137_save_keeps_joins() {
    let mut a = api(true);
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(6000.0, 0.0)), &[], 2, false), 0);
    assert_eq!(a.add_route(&ends(on_edge(&a, 2000.0, 0.0), free(3500.0, 1500.0)), &[], 1, false), 0, "{}", a.issues());
    assert_eq!(a.add_route(&ends(on_edge(&a, 4000.0, 0.0), free(5500.0, -1500.0)), &[], 1, false), 0, "{}", a.issues());
    // (its track ends at the click, its centre line 2 m off it: T-4727)
    let s = *singles(&a).iter().find(|&&e| a.w.net.project(e, 5500.0, -1500.0).1 < 3.0).unwrap();
    assert_eq!(a.set_edge_oneway(s, 3), 0, "{}", a.issues());
    let jcode = |j: Join| match j { Join::Auto => 0u8, Join::Left => 1, Join::Right => 2, Join::Loose => 3, Join::Link => 4 };
    let key = |n: &Network| -> Vec<([u8; 2], u8, u8)> {
        let mut v: Vec<_> = (0..n.edge_count() as u32).filter(|&e| n.edge_ok(e)).map(|e| ([jcode(n.end_join(e << 1)), jcode(n.end_join(e << 1 | 1))], n.oneway_of(e), n.edge_way(e))).collect();
        v.sort();
        v
    };
    let net = &a.w.net;
    assert_eq!(singles(&a).iter().filter(|&&e| (0..2u32).any(|k| net.end_join(e << 1 | k) == Join::Link)).count(), 2);
    let back = crate::track::world::TrackWorld::new(crate::track::save::decode(&crate::track::save::encode(net)).unwrap()).net;
    assert_eq!(key(&back), key(net));
    assert!(key(net).iter().any(|k| k.1 == 3) && key(net).iter().any(|k| k.2 != 0));
    unjoin(&mut a);
    let old = crate::track::world::TrackWorld::new(crate::track::save::decode(&crate::track::save::encode(&a.w.net)).unwrap()).net;
    assert!(key(&old).iter().all(|k| k.0 == [0, 0] && k.2 == 0));
}

/// T-3092's flyovers set their legs one way and join them at J and J3: the way the joins give by
/// themselves is the way the legs are set.
#[test]
fn t3137_flyover_legs_way_matches_their_flags() {
    for (right_hand, side) in [(true, 1.0), (true, -1.0), (false, 1.0), (false, -1.0)] {
        let mut a = api(right_hand);
        assert_eq!(a.add_route(&ends(free(-3000.0, 0.0), free(5000.0, 0.0)), &[], 2, false), 0);
        a.set_route_ramp(true);
        let r = a.add_route(&ends(on_edge(&a, 1000.0, 0.0), free(3500.0, side * 1500.0)), &[], 2, true);
        a.set_route_ramp(false);
        assert_eq!(r, 0, "{}", a.issues());
        assert_eq!(a.route_flyovers_flat(), 0);
        let net = &a.w.net;
        let legs = singles(&a);
        assert!(legs.len() >= 2);
        for e in legs {
            assert_eq!(net.edge_infer[e as usize], net.oneway_of(e), "right hand {right_hand}, side {side}, piece {e}");
        }
        let joined: usize = a.join_edges().chunks(2).map(|c| (c[1] & 3 != 0) as usize + (c[1] >> 2 != 0) as usize).sum();
        assert_eq!(joined, 4, "both legs joined at J and J3: {:?}", a.join_edges());
    }
}

// ---- T-3164: one-way single track no train can use

/// Two single pieces meeting at a plain joint b, west (W) and east (E). Pointing into each other or
/// away from each other flags b; one way through, or a station at b, does not. One-way branches off
/// double track never flag a node, and bare ends never do.
#[test]
fn t3164_one_way_pieces_no_train_can_use() {
    use crate::track::compile::{UNUSABLE_IN, UNUSABLE_OUT};
    for right_hand in [true, false] {
        let mut a = api(right_hand);
        assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(2000.0, 0.0)), &[], 1, false), 0, "{}", a.issues());
        let b = node_near(&a, 2000.0, 0.0);
        assert_eq!(a.add_route(&ends(at_node(&a, b), free(4000.0, 0.0)), &[], 1, false), 0, "{}", a.issues());
        let s = singles(&a);
        assert_eq!(s.len(), 2, "two pieces meet at b");
        let (w, e) = if a.w.net.node_x[a.w.net.end_node(s[0], 0) as usize] < 1000.0 || a.w.net.node_x[a.w.net.end_node(s[0], 1) as usize] < 1000.0 { (s[0], s[1]) } else { (s[1], s[0]) };
        // the way (1 a to b, 2 b to a) that runs piece `p` into b
        let into = |a: &TrackApi, p: u32| if a.w.net.end_node(p, 1) == b { 1 } else { 2 };
        let flag = |a: &TrackApi| a.w.net.node_unusable(b);
        let all_but_b = |a: &TrackApi| (0..a.w.net.node_count() as u32).filter(|&n| n != b && a.w.net.node_ok(n)).all(|n| a.w.net.node_unusable(n) == 0);
        assert_eq!(flag(&a), 0, "both ways");
        // W into b, E automatic (both ways): fine
        let (wi, ei) = (into(&a, w), into(&a, e));
        assert_eq!(a.set_edge_oneway(w, wi), 0, "{}", a.issues());
        assert_eq!(flag(&a), 0, "one way into a two-way piece");
        // one way through
        assert_eq!(a.set_edge_oneway(e, 3 - ei), 0, "{}", a.issues());
        assert_eq!(flag(&a), 0, "one way straight through");
        // pointing into each other (asked together, each keeps its own; one alone spreads through b, T-3957)
        assert_eq!(a.set_edges_oneway(&[w, e], &[wi, ei]), 0, "{}", a.issues());
        assert_eq!(flag(&a), UNUSABLE_IN, "converging");
        assert!(all_but_b(&a), "bare ends say nothing");
        // pointing away from each other
        assert_eq!(a.set_edges_oneway(&[w, e], &[3 - wi, 3 - ei]), 0, "{}", a.issues());
        assert_eq!(flag(&a), UNUSABLE_OUT, "diverging");
        assert!(all_but_b(&a));
        // the snapshot's flags column carries it
        let col = a.nodes_info().chunks_exact(10).find(|c| c[0] == b as f64).unwrap()[6] as u8;
        assert_eq!(col >> 2, UNUSABLE_OUT);
        // a station at b says nothing (a line may end there)
        let (x, y) = (a.w.net.node_x[b as usize], a.w.net.node_y[b as usize]);
        assert_eq!(a.add_station(1, b, x, y, 200, "S".into()), 0, "{}", a.issues());
        assert_eq!(flag(&a), 0, "a station");
    }
    // one-way branches off double track: either way, nothing is flagged
    for right_hand in [true, false] {
        for way in [1, 2] {
            let a = network(right_hand, way);
            let net = &a.w.net;
            assert!((0..net.node_count() as u32).filter(|&n| net.node_ok(n)).all(|n| net.node_unusable(n) == 0), "way {way}");
        }
    }
}

/// T-3190: single track carried on from one track of double track's loose end joins that track, runs the
/// way it sends trains, and the other side's join the other way; with no point named it joins the one on the side it
/// bends to (T-3956: never both, so no automatic merge).
#[test]
fn t3190_single_track_from_a_loose_end_joins_one_track() {
    for right_hand in [true, false] {
        let mut ways = vec![];
        for side in [2.0, -2.0, f64::NAN] {
            let mut a = api(right_hand);
            assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(6000.0, 0.0)), &[], 2, false), 0);
            let end = node_near(&a, 6000.0, 0.0);
            if side.is_finite() {
                a.set_route_join(&[6000.0, side, f64::NAN, f64::NAN]);
            }
            assert_eq!(a.add_route(&ends(at_node(&a, end), free(7500.0, 1500.0)), &[], 1, false), 0, "{}", a.issues());
            let s = singles(&a)[0];
            let k = (0..2u32).find(|&k| a.w.net.end_node(s, k) == end).unwrap();
            if side.is_finite() {
                assert!(a.w.net.join_applies(s << 1 | k), "the join counts at the loose end");
                assert!(a.w.net.edge_way(s) != 0, "the way follows the join");
                ways.push(a.w.net.edge_way(s));
            } else {
                assert_eq!(a.w.net.end_join(s << 1 | k), Join::Link, "linked to the track on the side it bends to");
                assert_eq!(a.w.net.linked_ends(s << 1 | k, 0)[0].1, 0, "north slot");
                assert_eq!(a.w.net.edge_way(s), ways[0]);
            }
        }
        assert_ne!(ways[0], ways[1], "the two tracks send trains opposite ways");
    }
}

/// A double (0, 0) to (4000, 0), split into two singles joined to its tracks through (5000, ±300), double again from
/// (6000, 0) to (10000, 0); a station on the north single at (5000, 300) and one at (0, 0).
fn split_with_a_station(right_hand: bool) -> TrackApi {
    let mut a = api(right_hand);
    a.set_auto_crossovers(false);
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(4000.0, 0.0)), &[], 2, false), 0);
    assert_eq!(a.add_route(&ends(free(6000.0, 0.0), free(10000.0, 0.0)), &[], 2, false), 0);
    let (j0, j1) = (node_near(&a, 4000.0, 0.0), node_near(&a, 6000.0, 0.0));
    for dy in [300.0, -300.0] {
        assert_eq!(a.add_route(&ends(at_node(&a, j0), at_node(&a, j1)), &[4600.0, dy, 0.0, 0.0, 5400.0, dy, 0.0, 0.0], 1, false), 0, "{}", a.issues());
    }
    assert!(singles(&a).iter().all(|&e| a.w.net.edge_way(e) != 0), "both singles one way by their joins");
    // (its track runs through the clicked corners, its centre line 2 m off them: T-4727)
    let north = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e) && a.w.net.edge_tracks[e as usize] == 1 && a.w.net.project(e, 5000.0, 300.0).1 < 3.0).unwrap();
    assert_eq!(a.add_station(2, north, 5000.0, 300.0, 200, "N".into()), 0, "{}", a.issues());
    let w = node_near(&a, 0.0, 0.0);
    assert_eq!(a.add_station(1, w, 0.0, 0.0, 200, "W".into()), 0, "{}", a.issues());
    a
}

/// T-3386: a station inside single track that runs one way by its joins leaves it running that way (on the piece, T-4037,
/// which it no longer splits).
#[test]
fn t3386_a_station_inside_the_run_keeps_its_way() {
    for right_hand in [true, false] {
        let a = split_with_a_station(right_hand);
        let ways: Vec<u8> = singles(&a).into_iter().map(|e| a.w.net.edge_way(e)).collect();
        assert_eq!(ways.len(), 3);
        assert!(ways.iter().all(|&w| w != 0), "right hand {right_hand}: {ways:?}");
    }
}

/// T-3647: single track off a double's track to a bare end runs one way by its join while it has no station, and
/// both ways once a station is on it anywhere (a terminus with a tail past its platform), as with the station at
/// the end (T-3386): trains go in, stop and come back.
#[test]
fn t3647_a_terminus_branch_runs_both_ways_wherever_its_station() {
    for right_hand in [true, false] {
        let mut a = api(right_hand);
        assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(6000.0, 0.0)), &[], 2, false), 0);
        let end = node_near(&a, 6000.0, 0.0);
        a.set_route_join(&[6000.0, 2.0, f64::NAN, f64::NAN]);
        assert_eq!(a.add_route(&ends(at_node(&a, end), free(8000.0, 0.0)), &[], 1, false), 0, "{}", a.issues());
        let s = singles(&a)[0];
        assert_ne!(a.w.net.edge_way(s), 0, "one way by its join with no station");
        assert_eq!(a.add_station(2, s, 7500.0, 0.0, 200, "S".into()), 0, "{}", a.issues());
        let ways: Vec<u8> = singles(&a).into_iter().map(|e| a.w.net.edge_way(e)).collect();
        assert_eq!(ways, vec![0], "right hand {right_hand}");
        // T-5121: no auto-crossover when drawing single off double; lay a manual crossover on the double and make the short tail track two-way so a line can run in and back
        let dbl = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e) && a.w.net.edge_tracks[e as usize] == 2).unwrap();
        let (p0, p1) = if right_hand { ((5500.0, -2.0), (5700.0, 2.0)) } else { ((5700.0, 2.0), (5500.0, -2.0)) };
        a.set_route_join(&[p0.0, p0.1, p1.0, p1.1]);
        assert_eq!(a.add_route(&ends([2.0, dbl as f64, p0.0, 0.0, 0.0], [2.0, dbl as f64, p1.0, 0.0, 0.0]), &[], 1, false), 0, "{}", a.issues());
        let tail = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e) && a.w.net.edge_tracks[e as usize] == 2 && (a.w.net.edge_a[e as usize] == end || a.w.net.edge_b[e as usize] == end)).unwrap();
        assert_eq!(a.set_tracks_way(&[tail], &[0], &[3]), 0, "{}", a.issues());
        // a line to it runs in and back
        let (w, st) = (node_near(&a, 0.0, 0.0), node_near(&a, 7500.0, 0.0));
        assert_eq!(a.add_station(1, w, 0.0, 0.0, 200, "W".into()), 0, "{}", a.issues());
        let l = a.new_line_id();
        assert_eq!(a.set_line_with_trains(l, &[w, st], 4, 2, 0, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
    }
}

/// T-3647: a game saved before 0.4 (save level 18) ran a single-track run with a station on it both ways; it
/// loads pinned both ways, so its lines run as then. The same network saved now keeps its joins' way.
#[test]
fn t3647_an_old_save_keeps_its_station_runs_both_ways() {
    let bytes = split_with_a_station(true).save();
    // the way it loads at this build's level: each single one way by its joins
    let mut b = api(true);
    assert!(b.load(&bytes));
    assert!(singles(&b).iter().all(|&e| b.w.net.oneway_of(e) == 0 && b.w.net.edge_way(e) != 0));
    // from before 0.4: no saved node_conns (`Auto` connections); the north leg's pieces pinned both ways, the south leg (no station) keeps its way
    let mut old_a = split_with_a_station(true);
    super::conns_tests::as_old_save(&mut old_a);
    let old_bytes = old_a.save();
    let mut c = api(true);
    c.set_auto_crossovers(false);
    c.set_load_level(18);
    assert!(c.load(&old_bytes));
    let (w, n) = (node_near(&c, 0.0, 0.0), node_near(&c, 5000.0, 300.0));
    let net = &c.w.net;
    let on_north = |e: u32| net.project(e, 5000.0, 300.0).1 < 400.0 && (0..2).any(|k| net.end_node(e, k) == n);
    for e in singles(&c) {
        if on_north(e) {
            assert_eq!((net.oneway_of(e), net.edge_way(e)), (3, 0), "north piece {e}");
        } else if net.project(e, 5000.0, -300.0).1 < 1.0 {
            assert_eq!(net.oneway_of(e), 0, "south leg {e}");
            assert_ne!(net.edge_way(e), 0, "south leg {e}");
        }
    }
    let l = c.new_line_id();
    assert_eq!(c.set_line_with_trains(l, &[w, n], 4, 2, 0, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", c.issues());
    let p = c.w.net.line_path(l).to_vec();
    assert!(p.len() <= 3, "in and back the way it came: {p:?}");
    // a later load at this build's level reads the pins as saved
    let again = c.save();
    let mut d = api(true);
    assert!(d.load(&again));
    assert_eq!(singles(&d).iter().filter(|&&e| d.w.net.oneway_of(e) == 3).count(), singles(&c).iter().filter(|&&e| c.w.net.oneway_of(e) == 3).count());
}

/// T-3171: double track branching off single track makes no flat badge and the single trunk keeps running both
/// ways (the double has both directions), as a single branch off double track makes none; no joins either way.
#[test]
fn t3171_double_off_single_no_badge_trunk_both_ways() {
    let mut a = api(true);
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(6000.0, 0.0)), &[], 1, false), 0);
    assert_eq!(a.add_route(&ends(on_edge(&a, 2000.0, 0.0), free(3500.0, 1500.0)), &[], 2, false), 0, "{}", a.issues());
    let j = junctions(&a)[0];
    assert!(!junction_crosses(&a.w.net, j));
    assert!(singles(&a).iter().all(|&e| a.w.net.edge_way(e) == 0 && a.w.net.join_codes(e) == [0; 2]));
}

// ---- T-3344: a double drawn at a node where single ends already are

/// The end of piece `e` at node `n`, as an edge end (`edge << 1 | end`).
fn end_at(a: &TrackApi, e: u32, n: u32) -> u32 {
    e << 1 | (a.w.net.end_node(e, 1) == n) as u32
}

/// A single set one way, then a double drawn on from its end: the single joins the double's track
/// that carries its way, and its way stays.
#[test]
fn t3344_double_after_a_one_way_single_joins_the_track_of_its_way() {
    for right_hand in [true, false] {
        for into in [true, false] {
            let mut a = api(right_hand);
            assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(3000.0, 0.0)), &[], 1, false), 0);
            let n = node_near(&a, 3000.0, 0.0);
            let s = singles(&a)[0];
            let way = if (a.w.net.end_node(s, 1) == n) == into { 1 } else { 2 };
            assert_eq!(a.set_edge_oneway(s, way), 0, "{}", a.issues());
            assert_eq!(a.add_route(&ends(at_node(&a, n), free(6000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
            let (net, c) = (&a.w.net, end_at(&a, s, n));
            assert!(net.join_applies(c));
            assert_eq!(a.edge_oneway(s), way, "the set way stays");
            assert_eq!(net.end_join(c), Join::Link, "right hand {right_hand}, into {into}");
            assert_eq!(net.linked_ends(c, 0).len(), 1, "paired with one matching track");
            assert_eq!(net.edge_way(s), way);
        }
    }
}

/// A single with no way set stays unjoined when a double is drawn on from its end.
#[test]
fn t3344_a_lone_single_then_a_double_stays_unjoined() {
    let mut a = api(true);
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(3000.0, 0.0)), &[], 1, false), 0);
    let n = node_near(&a, 3000.0, 0.0);
    assert_eq!(a.add_route(&ends(at_node(&a, n), free(6000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    assert!(singles(&a).iter().all(|&e| a.w.net.join_codes(e) == [0; 2] && a.w.net.edge_way(e) == 0));
}

/// A single in, the double out, then a second single beside the first: both end up on a track each.
#[test]
fn t3344_second_single_after_the_double_joins_both_tracks() {
    for right_hand in [true, false] {
        let mut a = api(right_hand);
        assert_eq!(a.add_route(&ends(free(1000.0, -300.0), free(3000.0, 0.0)), &[], 1, false), 0);
        let n = node_near(&a, 3000.0, 0.0);
        assert_eq!(a.add_route(&ends(at_node(&a, n), free(6000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
        assert_eq!(a.add_route(&ends(at_node(&a, n), free(500.0, 400.0)), &[], 1, false), 0, "{}", a.issues());
        let s = singles(&a);
        let net = &a.w.net;
        let j: Vec<Join> = s.iter().map(|&e| net.end_join(end_at(&a, e, n))).collect();
        let slots: Vec<usize> = s.iter().map(|&e| net.linked_ends(end_at(&a, e, n), 0)[0].1).collect();
        assert!(j.iter().all(|&j| j == Join::Link) && slots[0] != slots[1], "right hand {right_hand}: joins {j:?} slots {slots:?}");
        let ways: Vec<u8> = s.iter().map(|&e| net.edge_way(e)).collect();
        assert!(ways.iter().all(|&w| w != 0), "ways {ways:?}");
    }
}

/// T-3609: two singles between two doubles' loose ends, the second drawn from one end to the other:
/// the first single, joined at both its ends by that one route, keeps both joins and runs one way,
/// as does the second, so no move crosses at either end.
#[test]
fn t3609_singles_between_two_doubles_both_run_one_way() {
    for right_hand in [true, false] {
        let mut a = api(right_hand);
        assert_eq!(a.add_route(&ends(free(0.0, 2000.0), free(0.0, 0.0)), &[], 2, false), 0);
        assert_eq!(a.add_route(&ends(free(0.0, -3000.0), free(0.0, -5000.0)), &[], 2, false), 0);
        let (j, k) = (node_near(&a, 0.0, 0.0), node_near(&a, 0.0, -3000.0));
        assert_eq!(a.add_route(&ends(at_node(&a, j), at_node(&a, k)), &[], 1, false), 0, "{}", a.issues());
        let first = singles(&a)[0];
        assert_eq!(a.add_route(&ends(at_node(&a, j), at_node(&a, k)), &[-600.0, -1500.0, 0.0, 0.0], 1, false), 0, "{}", a.issues());
        let net = &a.w.net;
        assert!((0..2u32).all(|w| net.end_join(first << 1 | w) == Join::Link), "right hand {right_hand}: joins {:?}", net.edge_recs[first as usize].recs()[0].join);
        let ways: Vec<u8> = singles(&a).iter().map(|&e| net.edge_way(e)).collect();
        assert!(ways.iter().all(|&w| w != 0), "right hand {right_hand}: ways {ways:?}");
        assert!(!junction_crosses(net, j) && !junction_crosses(net, k));
    }
}

/// T-3609 / T-5194: where double track splits into two singles with no slot picked, the second single
/// takes the track on its own side so no move crosses at the split. When a slot is explicitly picked
/// (`set_route_pick`, T-5185), each single-track leg joins its picked slot even across from the first leg.
#[test]
fn t3609_split_into_singles_side_fallback_and_t5194_explicit_slot_pick() {
    for right_hand in [true, false] {
        // Unpicked second single takes its own side without crossing
        let mut a = api(right_hand);
        assert_eq!(a.add_route(&ends(free(0.0, 2000.0), free(0.0, 0.0)), &[], 2, false), 0);
        let j = node_near(&a, 0.0, 0.0);
        assert_eq!(a.add_route(&ends(at_node(&a, j), free(0.0, -2000.0)), &[], 1, false), 0, "{}", a.issues());
        assert_eq!(a.add_route(&ends(at_node(&a, j), free(-1500.0, -1500.0)), &[], 1, false), 0, "{}", a.issues());
        let n = node_near(&a, 0.0, -2000.0);
        let (x, y) = (a.w.net.node_x[n as usize], a.w.net.node_y[n as usize]);
        assert_eq!(a.add_station(1, n, x, y, 200, "S".into()), 0, "{}", a.issues());
        assert!(!junction_crosses(&a.w.net, j), "right hand {right_hand}, unpicked");

        // T-5194: explicit slot picks on two single legs rejoining a double-track end connect each leg to its picked slot
        let mut b = api(right_hand);
        assert_eq!(b.add_route(&ends(free(0.0, 0.0), free(1000.0, 0.0)), &[], 2, false), 0);
        let double_e = (0..b.w.net.edge_tracks.len() as u32).find(|&e| b.w.net.edge_ok(e) && b.w.net.edge_tracks[e as usize] == 2).unwrap();
        let east = node_near(&b, 1000.0, 0.0);
        let len = b.w.net.edge_len[double_e as usize];
        // Leg 1 approaches from south-east, explicitly picking slot 0 (north)
        b.set_route_pick(&[-1.0, -1.0, f64::NAN, -1.0, double_e as f64, 0.0, len, -1.0]);
        assert_eq!(b.add_route(&ends(free(1500.0, -100.0), at_node(&b, east)), &[], 1, false), 0, "{}", b.issues());
        // Leg 2 approaches from north-east, explicitly picking slot 1 (south)
        b.set_route_pick(&[-1.0, -1.0, f64::NAN, -1.0, double_e as f64, 1.0, len, -1.0]);
        assert_eq!(b.add_route(&ends(free(1500.0, 100.0), at_node(&b, east)), &[], 1, false), 0, "{}", b.issues());
        let s = singles(&b);
        assert_eq!(s.len(), 2);
        let net = &b.w.net;
        let slots: Vec<usize> = s.iter().map(|&e| net.linked_ends(end_at(&b, e, east), 0)[0].1).collect();
        assert_eq!(slots, vec![0, 1], "right hand {right_hand}: expected each leg on its picked slot, got {slots:?}");
        let ways: Vec<u8> = s.iter().map(|&e| net.edge_way(e)).collect();
        assert_ne!(ways[0], ways[1], "right hand {right_hand}: expected opposite travel directions, got {ways:?}");

        // a single off a double that carries on: the press picks the far track, whose trains cross the near one
        let mut c = api(right_hand);
        assert_eq!(c.add_route(&ends(free(0.0, 0.0), free(6000.0, 0.0)), &[], 2, false), 0);
        // the branch heads south: the north track is the far one
        c.set_route_join(&[2000.0, 3.0, f64::NAN, f64::NAN]);
        assert_eq!(c.add_route(&ends(on_edge(&c, 2000.0, 0.0), free(3500.0, -1500.0)), &[], 1, false), 0, "{}", c.issues());
        assert!(junction_crosses(&c.w.net, junctions(&c)[0]), "right hand {right_hand}: the far track's join stays");
    }
}

/// T-3353: a single came in at an angle, a double was drawn east from its end, then a second single
/// leaves the node for a close target on the other side: passes both ways round, with or without
/// tangent drawing, on both running sides, joining opposite tracks while staying tangent at the node.
#[test]
fn t3353_second_single_from_slanted_double_end_to_close_target() {
    for right_hand in [true, false] {
        for tangent in [false, true] {
            for rev in [false, true] {
                for &(tx, ty) in &[(2950.0, 50.0), (2960.0, 40.0), (2970.0, 50.0)] {
                    let mut a = api(right_hand);
                    a.set_route_tangent(tangent);
                    assert_eq!(a.add_route(&ends(free(2900.0, -40.0), free(3000.0, 0.0)), &[], 1, false), 0, "{}", a.issues());
                    let n = node_near(&a, 3000.0, 0.0);
                    assert_eq!(a.add_route(&ends(at_node(&a, n), free(6000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
                    let seg = if rev { ends(free(tx, ty), at_node(&a, n)) } else { ends(at_node(&a, n), free(tx, ty)) };
                    assert_eq!(
                        a.add_route(&seg, &[], 1, false),
                        0,
                        "right_hand={right_hand} tangent={tangent} rev={rev} to=({tx},{ty}): {}",
                        a.issues()
                    );
                    let s = singles(&a);
                    let net = &a.w.net;
                    let j: Vec<Join> = s.iter().map(|&e| net.end_join(end_at(&a, e, n))).collect();
                    let slots: Vec<usize> = s.iter().map(|&e| net.linked_ends(end_at(&a, e, n), 0)[0].1).collect();
                    assert!(j.iter().all(|&x| x == Join::Link) && slots[0] != slots[1], "joins {j:?} slots {slots:?}");
                    let ways: Vec<u8> = s.iter().map(|&e| net.edge_way(e)).collect();
                    assert!(ways.iter().all(|&w| w != 0), "ways {ways:?}");
                }
            }
        }
    }
}

/// T-3353: shared-leg lead-in (`lead_half_room`): connecting the slanted double's end to a second
/// node 100 m away (both ends have headings, so the lead-in shares its second leg) passes too.
#[test]
fn t3353_second_single_to_nearby_node_uses_half_leg_room() {
    let mut a = api(true);
    a.set_route_tangent(true);
    assert_eq!(a.add_route(&ends(free(2900.0, -40.0), free(3000.0, 0.0)), &[], 1, false), 0, "{}", a.issues());
    let n = node_near(&a, 3000.0, 0.0);
    assert_eq!(a.add_route(&ends(at_node(&a, n), free(6000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    // another single ending at (2930, 70) facing north-west (both ends get lead-ins)
    assert_eq!(a.add_route(&ends(free(2930.0, 70.0), free(2830.0, 220.0)), &[], 1, false), 0, "{}", a.issues());
    let m = node_near(&a, 2930.0, 70.0);
    assert_eq!(a.add_route(&ends(at_node(&a, n), at_node(&a, m)), &[], 1, false), 0, "{}", a.issues());
}

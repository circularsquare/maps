//! T-3137: the tracks of a piece and the moves at nodes, now from the compile (T-3444 stage 3a1, `compile.rs`).

use super::*;
use crate::track::capacity::junction_crosses;
use crate::track::compile::{WAY_AB, WAY_BA};
use crate::track::net::{path_dir, path_edge};
use crate::track::wasm::test_util::{api_rich_side as api, at_node, ends, free, node_near};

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
    a.unchecked(|a| {
        for e in singles {
            let d = a.w.net.edge_data(e).unwrap();
            let mut tracks = d.tracks.cleared_at(0).cleared_at(1);
            tracks.recs_mut()[0].off = None;
            a.w.apply(Op::Edge { id: e, data: Some(EdgeData { tracks, ..d }) }).unwrap();
        }
    });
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
/// on the centre line running its way.
#[test]
fn t3137_tracks_by_running_side() {
    for right_hand in [true, false] {
        let a = network(right_hand, 0);
        let net = &a.w.net;
        for e in (0..net.edge_count() as u32).filter(|&e| net.edge_ok(e)) {
            let ts: Vec<_> = net.piece_tracks(e).map(|t| net.track(t)).collect();
            assert!(ts.iter().all(|t| t.piece == e));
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
    a.unchecked(|a| a.w.apply(Op::Edge { id: s, data: Some(EdgeData { tracks: Tracks::new(2), ..d }) }).unwrap());
    let now: Vec<_> = a.w.net.piece_tracks(s).collect();
    assert_eq!((now.len(), now[0]), (2, first));
    assert!(ids(&a).iter().filter(|x| x.0 != s).all(|x| after.contains(x)));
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
    a.allow_invariant_breaks();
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
/// `x.track == y.track`) have turn moves — never cross-track teleports on one-way double track; none at a junction
/// (a shunt past a switch is a path's, T-5543).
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
    a.allow_invariant_breaks();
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
    assert_eq!(kept.stops, vec![b, w]);
    assert!(a.w.net.steps_on(*a.w.net.line_path(l).last().unwrap(), kept.path[0]));
    assert!(kept.path.iter().any(|&p| north.contains(&path_edge(p))));
    assert!(a.w.net.check_line(l).is_ok() && a.w.net.line_back[l as usize].as_ref() == Some(&kept), "it runs");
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
    assert_eq!(a.w.net.line_back[l as usize].as_ref().map(|b| b.path.len()), Some(kept.path.len() + 1));
    assert!(!a.w.net.line_broken[l as usize] && a.w.net.back_run(l).is_some());
    a.w.unsketch(inv);
    assert!(!a.w.net.line_broken[l as usize] && a.w.net.line_back[l as usize].as_ref() == Some(&kept));
    // T-5664: a stale stored return leaves the line broken until unsketched, and a direct edit leaving one is refused.
    let stale = crate::track::net::RoutedBack { stops: kept.stops.clone(), path: vec![kept.path[0]] };
    let mut d = a.w.net.line_data(l).unwrap();
    d.back = Some(stale);
    let inv = a.w.sketch(Op::Line { id: l, data: Some(d.clone()) }, false).unwrap();
    assert!(a.w.net.line_back[l as usize].is_some() && a.w.net.line_broken[l as usize] && a.w.net.check_line(l).is_err());
    a.w.unsketch(inv);
    assert!(!a.w.net.line_broken[l as usize] && a.w.net.line_back[l as usize].as_ref() == Some(&kept));
    assert!(a.w.apply(Op::Line { id: l, data: Some(d) }).is_err(), "stale stored return is refused");
    let (x, y, _) = crate::track::geom::pos_at(a.w.net.edge_pieces(leg), a.w.net.edge_len[leg as usize] / 2.0);
    assert_eq!(a.add_station(2, leg, x, y, 200, "N".into()), 0, "{}", a.issues());
    let now = a.w.net.line_back[l as usize].clone().expect("still routed round");
    assert_ne!(now, kept, "routed again in the edit");
    assert_eq!(now.path.len(), kept.path.len() + 1);
    assert!(a.w.net.steps_on(*a.w.net.line_path(l).last().unwrap(), now.path[0]));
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
    let back = &crate::track::world::TrackWorld::new(crate::track::save::decode(&crate::track::save::encode(net)).unwrap()).net;
    assert_eq!(key(back), key(net));
    assert!(key(net).iter().any(|k| k.1 == 3) && key(net).iter().any(|k| k.2 != 0));
    unjoin(&mut a);
    let old = &crate::track::world::TrackWorld::new(crate::track::save::decode(&crate::track::save::encode(&a.w.net)).unwrap()).net;
    assert!(key(old).iter().all(|k| k.0 == [0, 0] && k.2 == 0));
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

/// T-6085: a loose end where several one-way pieces stop on one side has no converging or diverging marker.
#[test]
fn t6081_a_loose_node_of_several_pieces_shows_no_marker() {
    for right_hand in [true, false] {
        let mut a = api(right_hand);
        assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(2000.0, 0.0)), &[], 1, false), 0, "{}", a.issues());
        let b = node_near(&a, 2000.0, 0.0);
        assert_eq!(a.add_route(&ends(at_node(&a, b), free(4000.0, 0.0)), &[], 1, false), 0, "{}", a.issues());
        assert_eq!(a.add_route(&ends(at_node(&a, b), free(4000.0, 800.0)), &[], 1, false), 0, "{}", a.issues());
        let s = singles(&a);
        assert_eq!(s.len(), 3, "west stem and two east pieces meet at b");
        let is_west = |e: u32| a.w.net.node_x[a.w.net.end_node(e, 0) as usize] < 1000.0 || a.w.net.node_x[a.w.net.end_node(e, 1) as usize] < 1000.0;
        let w = *s.iter().find(|&&e| is_west(e)).unwrap();
        let east: Vec<u32> = s.into_iter().filter(|&e| e != w).collect();
        assert_eq!(a.delete_edge(w), 0, "{}", a.issues());
        assert_eq!(a.w.net.node_ports[b as usize].n, 2, "two pieces remain at b");
        assert!(a.w.net.one_sided(b), "both remaining pieces lie on one side of b");

        let into = |a: &TrackApi, p: u32| if a.w.net.end_node(p, 1) == b { 1 } else { 2 };
        let (i0, i1) = (into(&a, east[0]), into(&a, east[1]));
        assert_eq!(a.set_edges_oneway(&east, &[i0, i1]), 0, "{}", a.issues());
        assert_eq!(a.w.net.node_unusable(b), 0, "loose end with converging one-ways shows no marker");
        let col = a.nodes_info().chunks_exact(10).find(|c| c[0] == b as f64).unwrap()[6] as u8;
        assert_eq!((col >> 2) & 3, 0, "snapshot carries no unusable flag");

        assert_eq!(a.set_edges_oneway(&east, &[3 - i0, 3 - i1]), 0, "{}", a.issues());
        assert_eq!(a.w.net.node_unusable(b), 0, "loose end with diverging one-ways shows no marker");

        // A 1-port dead-end station is one-sided but valid (no NodeOneSided).
        let end = node_near(&a, 4000.0, 0.0);
        assert_eq!(a.w.net.node_ports[end as usize].n, 1);
        assert!(a.w.net.one_sided(end));
        let (x, y) = (a.w.net.node_x[end as usize], a.w.net.node_y[end as usize]);
        assert_eq!(a.add_station(1, end, x, y, 200, "S".into()), 0, "{}", a.issues());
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

/// T-3386 / T-5773: a station inside single track that runs one way by its joins leaves it running that way (on the
/// piece, T-4037, which it no longer splits, and the corner joint under it stays unjoined under R41).
#[test]
fn t3386_a_station_inside_the_run_keeps_its_way() {
    for right_hand in [true, false] {
        let a = split_with_a_station(right_hand);
        let ways: Vec<u8> = singles(&a).into_iter().map(|e| a.w.net.edge_way(e)).collect();
        assert_eq!(ways.len(), 4);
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
    let w = node_near(&c, 0.0, 0.0);
    let n = (0..c.w.net.node_count() as u32)
        .find(|&n| c.w.net.node_ok(n) && c.w.net.platform_len(n) > 0 && (c.w.net.node_x[n as usize] - 5000.0).abs() < 10.0)
        .expect("station N");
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
    // the run starts on W's turnaround run-on, so the entry count includes that; what matters is that it turns at n
    // on the north leg, with no edge used twice
    let net = &c.w.net;
    let north: Vec<u32> = p.iter().map(|&x| path_edge(x)).filter(|&e| net.project(e, 5000.0, 300.0).1 < 400.0).collect();
    let mut edges: Vec<u32> = p.iter().map(|&x| path_edge(x)).collect();
    edges.sort_unstable();
    edges.dedup();
    assert!(!net.line_broken[l as usize] && !north.is_empty() && north.last() == Some(&path_edge(*p.last().unwrap())) && edges.len() == p.len(), "in and back the way it came: {p:?}");
    // a later load at this build's level reads the pins as saved
    let again = c.save();
    let mut d = api(true);
    assert!(d.load(&again));
    assert_eq!(singles(&d).iter().filter(|&&e| d.w.net.oneway_of(e) == 3).count(), singles(&c).iter().filter(|&&e| c.w.net.oneway_of(e) == 3).count());
}

/// The end of piece `e` at node `n`, as an edge end (`edge << 1 | end`).
fn end_at(a: &TrackApi, e: u32, n: u32) -> u32 {
    e << 1 | (a.w.net.end_node(e, 1) == n) as u32
}

/// Which track a single takes where it meets a double (T-3171, T-3344, T-3353, T-3609, T-5194), on both running sides:
/// - a double branching off single track makes no flat badge and the single trunk runs both ways, unjoined (T-3171); a
///   lone single with no way set stays unjoined when a double is drawn on from its end;
/// - a single set one way, then a double drawn on from its end: the single joins the one track carrying its way, and
///   its way stays;
/// - a second single beside the first at the double's end, or from a slanted single's end to a close target (with or
///   without tangent drawing, either way round, T-3353): both end up linked onto a track each, each one way; the
///   slanted end joined to a node 100 m away with lead-ins at both ends (`lead_half_room`) passes too;
/// - two singles between two doubles' loose ends (T-3609): the first, joined at both ends by one route, keeps both
///   joins, both run one way, and no move crosses at either end;
/// - a double split into two singles with no slot picked: the second takes its own side, so no move crosses; picked
///   slots (`set_route_pick`, T-5185/T-5194) put each leg on its pick even across the first; a single off a double that
///   carries on, pressed on the far track, keeps that join, whose trains cross the near one.
#[test]
fn t3344_which_track_a_single_joins_at_a_double() {
    let on_a_track_each = |a: &TrackApi, n: u32, what: &str| {
        let s = singles(a);
        let net = &a.w.net;
        let j: Vec<Join> = s.iter().map(|&e| net.end_join(end_at(a, e, n))).collect();
        let slots: Vec<usize> = s.iter().map(|&e| net.linked_ends(end_at(a, e, n), 0)[0].1).collect();
        assert!(j.iter().all(|&x| x == Join::Link) && slots[0] != slots[1], "{what}: joins {j:?} slots {slots:?}");
        let ways: Vec<u8> = s.iter().map(|&e| net.edge_way(e)).collect();
        assert!(ways.iter().all(|&w| w != 0), "{what}: ways {ways:?}");
    };
    let mut a = api(true);
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(6000.0, 0.0)), &[], 1, false), 0);
    assert_eq!(a.add_route(&ends(on_edge(&a, 2000.0, 0.0), free(3500.0, 1500.0)), &[], 2, false), 0, "{}", a.issues());
    assert!(!junction_crosses(&a.w.net, junctions(&a)[0]));
    assert!(singles(&a).iter().all(|&e| a.w.net.edge_way(e) == 0 && a.w.net.join_codes(e) == [0; 2]));
    let mut a = api(true);
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(3000.0, 0.0)), &[], 1, false), 0);
    let n = node_near(&a, 3000.0, 0.0);
    assert_eq!(a.add_route(&ends(at_node(&a, n), free(6000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    assert!(singles(&a).iter().all(|&e| a.w.net.join_codes(e) == [0; 2] && a.w.net.edge_way(e) == 0));
    let mut a = api(true);
    a.set_route_tangent(true);
    assert_eq!(a.add_route(&ends(free(2900.0, -40.0), free(3000.0, 0.0)), &[], 1, false), 0, "{}", a.issues());
    let n = node_near(&a, 3000.0, 0.0);
    assert_eq!(a.add_route(&ends(at_node(&a, n), free(6000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    assert_eq!(a.add_route(&ends(free(2930.0, 70.0), free(2830.0, 220.0)), &[], 1, false), 0, "{}", a.issues());
    let m = node_near(&a, 2930.0, 70.0);
    assert_eq!(a.add_route(&ends(at_node(&a, n), at_node(&a, m)), &[], 1, false), 0, "{}", a.issues());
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
        // (first single's start, tangent drawing, second drawn to the node, the second's far end)
        let mut seconds = vec![((1000.0, -300.0), false, false, (500.0, 400.0))];
        for tangent in [false, true] {
            for rev in [false, true] {
                for to in [(2950.0, 50.0), (2960.0, 40.0), (2970.0, 50.0)] {
                    seconds.push(((2900.0, -40.0), tangent, rev, to));
                }
            }
        }
        for (from, tangent, rev, (tx, ty)) in seconds {
            let mut a = api(right_hand);
            a.set_route_tangent(tangent);
            assert_eq!(a.add_route(&ends(free(from.0, from.1), free(3000.0, 0.0)), &[], 1, false), 0, "{}", a.issues());
            let n = node_near(&a, 3000.0, 0.0);
            assert_eq!(a.add_route(&ends(at_node(&a, n), free(6000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
            let what = format!("right_hand={right_hand} from={from:?} tangent={tangent} rev={rev} to=({tx},{ty})");
            let seg = if rev { ends(free(tx, ty), at_node(&a, n)) } else { ends(at_node(&a, n), free(tx, ty)) };
            assert_eq!(a.add_route(&seg, &[], 1, false), 0, "{what}: {}", a.issues());
            on_a_track_each(&a, n, &what);
        }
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

/// T-5418, T-5544 (12-06): a station on single track near where it meets double track lays its passing loop up to the
/// joint, the single kept where it lies on the centre line (R3) and its new track on the left, so the tracks do not
/// line up with the double's at the joint and a platform across it is refused, blueprint or built. (A single lying in
/// line with one double track: T-5574.)
#[test]
fn t5418_station_loop_meets_double() {
    let mut a = api(true);
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(1000.0, 0.0)), &[], 1, false), 0, "{}", a.issues());
    let n = node_near(&a, 1000.0, 0.0);
    assert_eq!(a.add_route(&ends(at_node(&a, n), free(2000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    let (e1, e2) = (edge_at(&a, 500.0, 0.0), edge_at(&a, 1500.0, 0.0));
    assert_ne!(a.preview_station(2, e1, 900.0, 0.0, 200), 0);
    assert_eq!(a.issue_kinds(), "PlatformJoint");
    assert_eq!(a.construct(&[e1, e2], &[]), 0, "{}", a.issues());
    assert_ne!(a.add_station(2, e1, 900.0, 0.0, 200, "P".into()), 0);
    assert_eq!(a.issue_kinds(), "PlatformJoint");
    assert_eq!(a.add_station(2, e1, 880.0, 0.0, 200, "P".into()), 0, "{}", a.issues());
    assert_platforms_on_joined_tracks("centre-line single", &a.w.net);
    let net = &a.w.net;
    let m = (0..net.node_count() as u32).find(|&m| net.node_ok(m) && net.platform_len(m) > 0).unwrap();
    let (lp, _) = net.anchor_of(m).expect("an anchor");
    assert_eq!(net.edge_recs[lp as usize].n(), 2, "on the loop's double");
    let end = if net.end_node(lp, 1) == n { 1 } else { 0 };
    assert_eq!(net.inline_other(lp, end), Some((e2, 0)), "the loop runs up to the joint");
    let mut offs: Vec<f64> = net.piece_tracks(lp).map(|t| net.track(t).off as f64).collect();
    offs.sort_by(f64::total_cmp);
    assert!(offs.iter().zip([0.0, 4.0]).all(|(o, w)| (o - w).abs() < 0.05), "the single where it lay: {offs:?}");
}

/// T-5579: every anchor's platform that reaches an end of its piece runs on there, track for track, onto the track the
/// joint carries it to (`track_step`, which pairs by `joint_slot`), lying in line with it.
fn assert_platforms_on_joined_tracks(label: &str, net: &crate::track::net::Network) {
    use crate::track::net::{PlatformAt, Through};
    for m in (0..net.node_count() as u32).filter(|&m| net.node_ok(m)) {
        let Some((e, mid)) = net.anchor_of(m) else { continue };
        let half = net.platform_len(m) as f64 / 2.0;
        let keys: Vec<u8> = net.node_platforms(m).filter_map(|x| if let Some(PlatformAt::On { key, .. }) = x.1.at() { Some(key) } else { None }).collect();
        for (end, room) in [(0usize, mid), (1, net.edge_len[e as usize] - mid)] {
            if room - half >= 1.0 {
                continue;
            }
            for &key in &keys {
                let slot = net.edge_recs[e as usize].slot_of(key).unwrap() as usize;
                let (o, w, t) = net.track_step(e, end, slot, Through::Plain).unwrap_or_else(|| panic!("{label}: station {m}'s track {key} runs on past end {end} of {e}, which no track carries on"));
                let sign = if end != w { 1.0 } else { -1.0 };
                let (own, next) = (net.track_own(e, key), net.track_own(o, net.edge_recs[o as usize].recs()[t].key));
                assert!((own - sign * next).abs() < 0.05, "{label}: station {m}'s track at {own} runs on onto the joint's track at {}", sign * next);
            }
        }
    }
}

/// T-5574, T-5579: a station on built single track that a change from two tracks to one left beside the centre line
/// (R3), placed with its platform up to and across the joint where the single meets the double it was part of: its
/// loop's new track goes on the side that lines the loop up with the double, the station goes in, its platform runs on
/// only along the tracks the joint really connects, and Construct joins the joint. Both running sides, the
/// single drawn either way.
/// A double from x 0 to 1000 (drawn back if `rev`) meeting a double on to 2000, built if `built`, the first changed
/// from two tracks to one (T-5544: the single kept where one of the two lay, beside the centre line). The single, the
/// double, the node where they meet, and the single's offset.
fn offset_single_at_double(rh: bool, rev: bool, built: bool) -> (TrackApi, u32, u32, u32, f64) {
    let mut a = api(rh);
    let (p, q) = if rev { (free(1000.0, 0.0), free(0.0, 0.0)) } else { (free(0.0, 0.0), free(1000.0, 0.0)) };
    assert_eq!(a.add_route(&ends(p, q), &[], 2, false), 0, "{}", a.issues());
    let n = node_near(&a, 1000.0, 0.0);
    assert_eq!(a.add_route(&ends(at_node(&a, n), free(2000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    if built {
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        assert_eq!(a.rebuild_pieces(&[edge_at(&a, 500.0, 0.0)], &[], 99.0, 0, 1), 0, "{}", a.issue_kinds());
    } else {
        assert_eq!(a.set_edges_tracks(&[edge_at(&a, 500.0, 0.0)], 1), 0, "{}", a.issue_kinds());
    }
    let (e1, e2) = (nearest_piece(&a, 500.0, 0.0).0, nearest_piece(&a, 1500.0, 0.0).0);
    let off = a.w.net.piece_tracks(e1).map(|t| a.w.net.track(t).off as f64).next().unwrap();
    assert!((off.abs() - 2.0).abs() < 0.05, "the single kept beside the centre line, at {off}");
    (a, e1, e2, n, off)
}

/// The one station with a platform.
fn the_station(a: &TrackApi) -> u32 {
    let net = &a.w.net;
    (0..net.node_count() as u32).find(|&m| net.node_ok(m) && net.platform_len(m) > 0).unwrap()
}

#[test]
fn t5574_station_loop_on_offset_single_lines_up() {
    for rh in [true, false] {
        for rev in [false, true] {
            for s in [900.0, 950.0] {
                let label = format!("right hand {rh}, drawn back {rev}, station at {s}");
                let (mut a, e1, e2, n, _) = offset_single_at_double(rh, rev, true);
                assert_eq!(a.preview_station(2, e1, s, 0.0, 200), 0, "{label}: {}", a.issue_kinds());
                assert_eq!(a.add_station(2, e1, s, 0.0, 200, "P".into()), 0, "{label}: {}", a.issue_kinds());
                assert_platforms_on_joined_tracks(&label, &a.w.net);
                let net = &a.w.net;
                let lp = net.anchor_of(the_station(&a)).expect("an anchor").0;
                let end = if net.end_node(lp, 1) == n { 1 } else { 0 };
                assert_eq!(net.inline_other(lp, end).map(|x| x.0), Some(e2), "{label}: the loop runs up to the joint");
                let line_cost = a.construct_cost(&[lp], &[], &[]);
                assert!(line_cost > 0.0, "{label}: the loop's second track priced as Construct builds it, not {line_cost}");
                assert_eq!(a.construct_all(), 0, "{label}: {}", a.issues());
                let net = &a.w.net;
                assert!(net.edge_ok(lp) && net.edge_ok(e2), "{label}: Construct keeps the built loop and the double separate");
                assert_platforms_on_joined_tracks(&format!("{label}, built"), net);
            }
        }
    }
}

/// In the blueprint, the station's loop lines up with the blueprint double and its platform runs across the joint.
#[test]
fn t5579_blueprint_loop_joins_double() {
    for rh in [true, false] {
        for rev in [false, true] {
            let label = format!("right hand {rh}, drawn back {rev}");
            let (mut a, e1, e2, _, _) = offset_single_at_double(rh, rev, false);
            assert_eq!(a.add_station(2, e1, 900.0, 0.0, 200, "P".into()), 0, "{label}: {}", a.issue_kinds());
            assert!(a.w.net.edge_ok(e2), "{label}: the loop and the double stay separate");
            assert_platforms_on_joined_tracks(&label, &a.w.net);
        }
    }
}

/// T-5603 / T-5773 (R41), on the `double_line` scene: Mid's platform, lengthened to 240 m, runs across a joint 100 m
/// east of its middle that can't be joined (the piece beyond has a speed limit). Taking the limit off makes the joint
/// joinable, and that edit keeps both joints (nothing joins pieces for a station); undo puts the limit back.
#[test]
fn t5603_a_joint_made_joinable_under_a_platform_stays_in_the_edit() {
    use crate::track::wasm::test_util::scenes::{double_line, piece_near};
    let s = double_line();
    let mut a = s.a;
    for x in [1600.0, 1621.5] {
        let e = piece_near(&a, x, 0.0);
        assert_eq!(a.add_point(e, x, 0.0), 0, "{}", a.issues());
    }
    let between = piece_near(&a, 1610.0, 0.0);
    assert_eq!(a.set_edges_limit(&[between], 80), 0, "{}", a.issue_kinds());
    assert_eq!(a.set_station_props(s.mid, 240, "Mid".into()), 0, "{}", a.issue_kinds());
    let (near, far) = (node_near(&a, 1600.0, 0.0), node_near(&a, 1621.5, 0.0));
    let joints = |a: &TrackApi| [near, far].map(|n| a.w.net.node_ok(n) && a.w.net.node_ports[n as usize].n == 2);
    assert_eq!(joints(&a), [true, true], "the platform runs across a joint that can't be joined");
    assert_eq!(a.set_edges_limit(&[between], 0), 0, "{}", a.issue_kinds());
    assert_eq!(joints(&a), [true, true], "both joints stay when the limit is cleared");
    assert_ne!(a.w.net.anchor_of(s.mid).map(|x| x.0), Some(between), "Mid stays on its piece");
    assert_eq!(a.undo(), 0, "{}", a.issues());
    assert_eq!(joints(&a), [true, true], "undo keeps the joints");
    assert!(a.w.net.edge_limit[piece_near(&a, 1610.0, 0.0) as usize] > 0, "and puts the limit back");
}

/// T-5610 / T-5773 (R41), on the `double_line` scene: Mid's platform, 220 m, runs across a joint 100 m east of its
/// middle that can't be joined (the 10 m piece beyond has a speed limit) and on across a second at 110 m, onto a piece
/// with another limit. Giving that piece the short one's limit makes the second joint joinable; both joints stay,
/// undo/redo restore and reapply the limit, and lengthening Mid again is taken.
#[test]
fn t5610_a_joint_past_an_unjoinable_one_under_a_platform_stays_in_the_edit() {
    use crate::track::wasm::test_util::scenes::{double_line, piece_near};
    let s = double_line();
    let mut a = s.a;
    for x in [1600.0, 1610.0] {
        let e = piece_near(&a, x, 0.0);
        assert_eq!(a.add_point(e, x, 0.0), 0, "{}", a.issues());
    }
    let short = piece_near(&a, 1605.0, 0.0);
    assert_eq!(a.set_edges_limit(&[short], 80), 0, "{}", a.issue_kinds());
    assert_eq!(a.set_station_props(s.mid, 220, "Mid".into()), 0, "{}", a.issue_kinds());
    let (near, far) = (node_near(&a, 1600.0, 0.0), node_near(&a, 1610.0, 0.0));
    let joints = |a: &TrackApi| [near, far].map(|n| a.w.net.node_ok(n) && a.w.net.node_ports[n as usize].n == 2);
    assert_eq!(joints(&a), [true, true], "the platform runs across two joints that can't be joined");
    let beyond = piece_near(&a, 1700.0, 0.0);
    assert_eq!(a.set_edges_limit(&[beyond], 80), 0, "{}", a.issue_kinds());
    assert_eq!(joints(&a), [true, true], "both joints stay when the second becomes joinable");
    assert_ne!(piece_near(&a, 1605.0, 0.0), piece_near(&a, 1700.0, 0.0), "the pieces stay separate");
    assert_eq!(a.undo(), 0, "{}", a.issues());
    assert_eq!(joints(&a), [true, true], "undo keeps both joints");
    assert_eq!(a.w.net.edge_limit[piece_near(&a, 1700.0, 0.0) as usize], 0, "and clears the limit");
    assert_eq!(a.redo(), 0, "{}", a.issues());
    assert_eq!(joints(&a), [true, true], "redo keeps both joints");
    assert_eq!(a.w.net.edge_limit[piece_near(&a, 1700.0, 0.0) as usize], 80, "and restores the limit");
    assert_eq!(a.set_station_props(s.mid, 240, "Mid".into()), 0, "{}", a.issue_kinds());
}

/// T-5722 (T-5410: split track is one track): Mid's passing tracks follow its platforms across a joint that can't be
/// joined (unlike limits) as on one piece, out to `RUN_OUT_M` past them, instead of stopping at the joint.
#[test]
fn t5722_passing_tracks_follow_a_platform_across_a_joint() {
    use crate::track::wasm::test_util::scenes::{double_line, piece_near};
    let s = double_line();
    let mut a = s.a;
    assert_eq!(a.add_point(s.main, 1540.0, 0.0), 0, "{}", a.issues());
    assert_eq!(a.set_edges_limit(&[piece_near(&a, 1600.0, 0.0)], 80), 0, "{}", a.issue_kinds());
    // the platforms 1440..1560, 20 m past the joint
    assert_eq!(a.set_station_props(s.mid, 120, "Mid".into()), 0, "{}", a.issue_kinds());
    let joint = node_near(&a, 1540.0, 0.0);
    assert_eq!(a.w.net.node_ports[joint as usize].n, 2, "the platform runs across the joint");
    assert_eq!(a.add_passing_tracks(&[s.mid]), 0, "{}", a.issue_kinds());
    let tracks = |a: &TrackApi, x: f64| a.w.net.edge_recs[piece_near(a, x, 0.0) as usize].n();
    for x in [1420.0, 1500.0, 1550.0, 1575.0] {
        assert_eq!(tracks(&a, x), 4, "passing tracks at {x}");
    }
    assert_eq!(tracks(&a, 2000.0), 2, "none past the run-out");
    assert!(a.w.net.node_ok(joint), "the joint kept");
    assert_eq!(a.check_invariants_lines(&a.invariant_lines()), "", "rule checks");
}

/// T-5722 L1: a platform running across a speed-limit joint refuses a ramp added on its far piece under the platform.
#[test]
fn t5722_ramp_on_far_piece_under_platform_refused() {
    use crate::track::geom::{Lv, Pi};
    use crate::track::wasm::test_util::scenes::{double_line, piece_near};
    let s = double_line();
    let mut a = s.a;
    assert_eq!(a.add_point(s.main, 1540.0, 0.0), 0, "{}", a.issues());
    assert_eq!(a.set_edges_limit(&[piece_near(&a, 1600.0, 0.0)], 80), 0, "{}", a.issue_kinds());
    // Mid at 1500, 200 m -> 1400..1600, running 60 m onto the far piece past the speed-limit joint at 1540
    assert_eq!(a.set_station_props(s.mid, 200, "Mid".into()), 0, "{}", a.issue_kinds());
    let far = piece_near(&a, 1600.0, 0.0);
    assert!(a.w.net.platform_cover(s.mid).iter().any(|c| c.piece == far), "platform covers the far piece");
    assert!(a.w.net.platforms_on(far, 0.0).iter().any(|p| p.node == s.mid), "platforms_on sees Mid on the far piece");
    let mut ed = a.w.net.edge_data(far).unwrap();
    ed.pis.push(Pi::new(1750.0, 0.0, 0.0, Lv::of(1)));
    let err = a.w.sketch(Op::Edge { id: far, data: Some(ed) }, true).expect_err("ramp under Mid's platform on the far piece must be refused");
    assert!(
        err.iter().any(|i| matches!(i, crate::track::net::Issue::PlatformNotLevel { node } if *node == s.mid)),
        "expected PlatformNotLevel on Mid, got: {err:?}"
    );
}

/// T-5722 L1: a loaded net whose station already stands over a turnout on its far piece still accepts an unrelated
/// edit 100 m away.
#[test]
fn t5722_preexisting_turnout_on_far_piece_allows_nearby_edit() {
    use crate::track::wasm::test_util::scenes::{double_line, piece_near};
    let s = double_line();
    let mut a = s.a;
    assert_eq!(a.add_point(s.main, 1540.0, 0.0), 0, "{}", a.issues());
    assert_eq!(a.set_edges_limit(&[piece_near(&a, 1600.0, 0.0)], 80), 0, "{}", a.issue_kinds());
    // Add the turnout at 1570 while Mid is 60 m (1470..1530), then lengthen Mid to 200 m unchecked (as a loaded save)
    assert_eq!(a.add_route(&ends(on_edge(&a, 1570.0, 0.0), free(2000.0, 500.0)), &[], 2, false), 0, "{}", a.issues());
    let mut d = a.w.net.station_data(s.mid).unwrap();
    d.platform = 200;
    a.w.apply_and_derive(Op::Station { node: s.mid, data: Some(d) }).unwrap();
    assert!(
        a.w.net.validate(&[], &[s.mid], &[]).iter().any(|i| matches!(i, crate::track::net::Issue::PlatformJunction { node } if *node == s.mid)),
        "pre-existing PlatformJunction on Mid"
    );
    // Unrelated edit ~100 m past Mid's platform end (within NEAR_REACH_M = 400 m) is accepted through both sketch and commit
    let far = piece_near(&a, 1700.0, 0.0);
    let mut ed = a.w.net.edge_data(far).unwrap();
    ed.limit = 100;
    let inv = a.w.sketch(Op::Edge { id: far, data: Some(ed) }, true).expect("checked sketch 100 m away must be accepted");
    a.w.unsketch(inv);
    let r = a.add_point(far, 1700.0, 0.0);
    assert_eq!(r, 0, "unrelated edit 100 m away must be accepted: {}", a.issues());
}

/// T-5771 (T-5722 L3): a passing loop split by a plain joint past its platform end stays priced as one loop, and
/// `Kept` invalidates it across the split when track beyond the far piece changes.
#[test]
fn t5771_loop_split_past_platform_stays_priced_as_one_loop() {
    use crate::track::loops::on_loop;
    use crate::track::wasm::test_util::scenes::{piece_near, single_loop};
    const HOURS: [f64; 5] = [4.0, 6.0, 4.0, 6.0, 4.0];
    let s = single_loop();
    let mut a = s.a;
    let st = s.loop_station;
    assert!(on_loop(&a.w.net, st, true) && on_loop(&a.w.net, st, false), "unsplit loop");
    assert_eq!(a.w.net.priced_tracks(st as usize, 2, true), 1);
    assert!(a.w.net.one_platform(st));
    let (t0, b0) = a.w.net.total_and_built_cost();
    assert!(a.kept_check(&HOURS).is_empty(), "initial kept_check");

    // Loop is 2950..3050 around the 60 m platform (2970..3030); split at 3040, 10 m past the platform end.
    assert_eq!(a.add_point(s.loop_piece, 3040.0, 0.0), 0, "{}", a.issues());
    let joint = node_near(&a, 3040.0, 0.0);
    assert_eq!(a.w.net.node_ports[joint as usize].n, 2, "plain joint past the platform");
    assert!(on_loop(&a.w.net, st, true) && on_loop(&a.w.net, st, false), "split loop stays a loop");
    assert_eq!(a.w.net.priced_tracks(st as usize, 2, true), 1);
    assert_eq!(a.w.net.priced_tracks(st as usize, 2, false), 1);
    assert!(a.w.net.one_platform(st), "split loop keeps one-platform upkeep");
    let (t1, b1) = a.w.net.total_and_built_cost();
    assert!((t1 - t0).abs() < 1e-6 && (b1 - b0).abs() < 1e-6, "split must not change loop cost: ({t0}, {b0}) -> ({t1}, {b1})");
    let d = a.kept_check(&HOURS);
    assert!(d.is_empty(), "kept_check after split: {d}");

    // Blueprint double branch off the far end of the split piece leaves built price/upkeep unchanged, while blueprint stops being a loop.
    let far_piece = piece_near(&a, 3045.0, 0.0);
    let far_end = if a.w.net.end_node(far_piece, 0) == joint { a.w.net.end_node(far_piece, 1) } else { a.w.net.end_node(far_piece, 0) };
    let ext = [1.0, far_end as f64, 0.0, 0.0, 0.0, 0.0, 0.0, a.w.net.node_x[far_end as usize], 500.0, 0.0];
    assert_eq!(a.add_route(&ext, &[], 2, false), 0, "{}", a.issues());
    assert!(on_loop(&a.w.net, st, true), "built loop unaffected by blueprint double off far end");
    assert!(!on_loop(&a.w.net, st, false), "blueprint sees double beyond far end");
    assert!(a.w.net.one_platform(st), "built upkeep stays one-platform until Construct");
    let (_, b2) = a.w.net.total_and_built_cost();
    assert!((b2 - b1).abs() < 1e-6, "built cost must not move: {b1} -> {b2}");
    let d = a.kept_check(&HOURS);
    assert!(d.is_empty(), "kept_check after blueprint branch: {d}");

    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert!(!on_loop(&a.w.net, st, true), "constructed double beyond far end ends the loop");
    assert!(!a.w.net.one_platform(st), "upkeep updates once constructed");
    let d = a.kept_check(&HOURS);
    assert!(d.is_empty(), "kept_check after construct: {d}");
}

/// T-5771 (review findings 1 & 3): two stations on a 710 m double-track loop split into four pieces (240 + 60 + 400 + 10 m)
/// both see the full loop, and an edit 470 m past the first station's piece invalidates its kept price and upkeep.
#[test]
fn t5771_two_station_split_loop_agrees_and_invalidates_kept() {
    use crate::track::loops::on_loop;
    use crate::track::wasm::test_util::api_rich;
    use crate::track::wasm::test_util::scenes::{piece_near, station_named};
    const HOURS: [f64; 5] = [4.0, 6.0, 4.0, 6.0, 4.0];
    let mut a = api_rich();
    assert_eq!(a.add_route(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 710.0, 0.0, 0.0], &[], 2, false), 0, "{}", a.issues());
    let (n0, n1) = (node_near(&a, 0.0, 0.0), node_near(&a, 710.0, 0.0));
    assert_eq!(a.add_route(&[1.0, n0 as f64, 0.0, 0.0, 0.0, 0.0, 0.0, -1000.0, 0.0, 0.0], &[], 1, false), 0, "{}", a.issues());
    assert_eq!(a.add_route(&[1.0, n1 as f64, 0.0, 0.0, 0.0, 0.0, 0.0, 1710.0, 0.0, 0.0], &[], 1, false), 0, "{}", a.issues());
    assert_eq!(a.add_station(2, piece_near(&a, 120.0, 0.0), 120.0, 0.0, 200, "A".into()), 0, "{}", a.issues());
    assert_eq!(a.add_station(2, piece_near(&a, 500.0, 0.0), 500.0, 0.0, 200, "B".into()), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let (st_a, st_b) = (station_named(&a, "A"), station_named(&a, "B"));
    for x in [240.0, 300.0, 700.0] {
        assert_eq!(a.add_point(piece_near(&a, x, 0.0), x, 0.0), 0, "split at {x}: {}", a.issues());
    }
    for (name, st) in [("A", st_a), ("B", st_b)] {
        assert!(on_loop(&a.w.net, st, true) && on_loop(&a.w.net, st, false), "{name} must be on the split loop");
        assert_eq!(a.w.net.priced_tracks(st as usize, 2, true), 1, "{name} priced as 1 track");
        assert!(a.w.net.one_platform(st), "{name} keeps one-platform upkeep");
    }
    let d = a.kept_check(&HOURS);
    assert!(d.is_empty(), "kept_check after splits: {d}");

    // Blueprint double branch at x = 710 (470 m past A's piece end, beyond NEAR_REACH_M = 400 m).
    let (_, b0) = a.w.net.total_and_built_cost();
    let ext = [1.0, n1 as f64, 0.0, 0.0, 0.0, 0.0, 0.0, 710.0, 500.0, 0.0];
    assert_eq!(a.add_route(&ext, &[], 2, false), 0, "{}", a.issues());
    for (name, st) in [("A", st_a), ("B", st_b)] {
        assert!(on_loop(&a.w.net, st, true), "{name} stays a loop as built");
        assert!(!on_loop(&a.w.net, st, false), "{name} leaves loop in blueprint");
    }
    let (_, b1) = a.w.net.total_and_built_cost();
    assert!((b1 - b0).abs() < 1e-6, "built cost unchanged: {b0} -> {b1}");
    let d = a.kept_check(&HOURS);
    assert!(d.is_empty(), "kept_check after blueprint branch 470 m away: {d}");

    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    for (name, st) in [("A", st_a), ("B", st_b)] {
        assert!(!on_loop(&a.w.net, st, true) && !a.w.net.one_platform(st), "{name} no longer a loop once built");
    }
    let d = a.kept_check(&HOURS);
    assert!(d.is_empty(), "kept_check after construct 470 m away: {d}");
}

/// T-5602: a built station on the offset single, 100 m from the joint, its loop only drawn, as an old save holds it:
/// loading lays the loop lined up with the double and joins the joint under its platform, so the loop is kept.
#[test]
fn t5602_drawn_loop_at_an_offset_joint_is_laid_on_load() {
    for rh in [true, false] {
        for rev in [false, true] {
            let label = format!("right hand {rh}, drawn back {rev}");
            let (mut a, _, e2, _, _) = offset_single_at_double(rh, rev, true);
            let (e, s) = nearest_piece(&a, 900.0, 0.0);
            let (px, py, _) = geom::pos_at(a.w.net.edge_pieces(e), s);
            let m = a.w.net.alloc_node();
            assert_eq!(a.run(Op::Node { id: m, data: Some(crate::track::net::NodeData { x: px, y: py, level: Lv::of(0), flying: false }) }), 0);
            let at = a.w.net.anchor_at(e, s, 0);
            let st = crate::track::net::StationData { platform: 200, name: "P".into(), named: false, built: true, off: false, upgrades: 0, berth: None, day: 0, one: 0, fare: 0, own: String::new(), road: None, at, id: None };
            // (unchecked, as a save holds it: today a stop there with no loop jogs off the double's track and is refused)
            a.w.apply_and_derive(Op::Station { node: m, data: Some(st) }).unwrap_or_else(|i| panic!("{label}: {i:?}"));
            assert_eq!(a.w.net.edge_recs[e as usize].n(), 1, "{label}: the loop only drawn");
            assert!(a.w.lay_old_loops() > 0, "{label}: the loop is laid");
            let net = &a.w.net;
            assert!(net.edge_ok(e2), "{label}: the loop and the double stay split");
            assert_eq!(net.edge_recs[net.anchor_of(m).expect("an anchor").0 as usize].n(), 2, "{label}: the loop is kept");
            assert_platforms_on_joined_tracks(&label, net);
        }
    }
}

/// The live piece nearest (x, y) and its chainage there.
fn nearest_piece(a: &TrackApi, x: f64, y: f64) -> (u32, f64) {
    let net = &a.w.net;
    let e = (0..net.edge_count() as u32).filter(|&e| net.edge_ok(e)).min_by(|&p, &q| net.project(p, x, y).1.total_cmp(&net.project(q, x, y).1)).unwrap();
    (e, net.project(e, x, y).0)
}

/// The tracks side by side at (x, y) over `span` m (`lanes_around`), as their offsets, left to right.
fn lane_offs(a: &TrackApi, x: f64, y: f64, span: f64) -> Vec<f64> {
    let (e, s) = nearest_piece(a, x, y);
    a.w.net.lanes_around(e, s, span).0.iter().map(|l| l.off).collect()
}

/// A point on `e` at chainage `s`.
fn at_chain(a: &TrackApi, e: u32, s: f64) -> (f64, f64) {
    let (x, y, _) = geom::pos_at(a.w.net.edge_pieces(e), s);
    (x, y)
}

/// Two double pieces drawn side by side `gap` m apart (centre lines), straight or bent round one corner of radius
/// `r` (0 straight). Returns the API and the south piece.
fn two_doubles(gap: f64, r: f64) -> (TrackApi, u32) {
    let mut a = api(true);
    let (h, len): (f64, f64) = (if r > 0.0 { 300.0 } else { 0.0 }, 4000.0);
    let pis = |d: f64| if r > 0.0 { vec![len / 2.0, h + d * (h.hypot(len / 2.0) / (len / 2.0)), r + d, 0.0] } else { vec![] };
    // each leg's normal, so the north piece's ends lie square to the south one's
    let n = (len / 2.0).hypot(h);
    let (n1, n2) = ((-h / n, len / 2.0 / n), (h / n, len / 2.0 / n));
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(len, 0.0)), &pis(0.0), 2, false), 0, "{}", a.issues());
    assert_eq!(a.add_route(&ends(free(gap * n1.0, gap * n1.1), free(len + gap * n2.0, gap * n2.1)), &pis(gap), 2, false), 0, "{}", a.issues());
    let south = nearest_piece(&a, 1.0, 0.0).0;
    (a, south)
}

/// T-5418 (T-5410: split track is the same track): the tracks side by side at a station read the same however the
/// pieces beside are split, on straight and curved track: split points within 10 m of the click and anywhere under
/// the platform, on either side of it, never drop a piece beside from the run or let the parallel test fail.
#[test]
fn t5418_lanes_split_invariant() {
    for r in [0.0, 1200.0] {
        for gap in [10.0, 12.0] {
            for cuts in [vec![10.0], vec![-7.0], vec![-60.0, 45.0], vec![-90.0, -3.0, 8.0, 95.0]] {
                let (mut a, south) = two_doubles(gap, r);
                let s = a.w.net.edge_len[south as usize] / 2.0;
                let (x, y) = at_chain(&a, south, s);
                let want = lane_offs(&a, x, y, 200.0);
                assert_eq!(want.len(), 4, "r {r} gap {gap}: both doubles side by side, {want:?}");
                for &c in &cuts {
                    // the north piece cut level with `s + c` on the south one
                    let (cx, cy) = at_chain(&a, south, s + c);
                    let (north, sn) = (0..a.w.net.edge_count() as u32)
                        .filter(|&e| a.w.net.edge_ok(e) && e != south)
                        .map(|e| (e, a.w.net.project(e, cx, cy)))
                        .min_by(|p, q| p.1 .1.total_cmp(&q.1 .1))
                        .map(|(e, (sn, _))| (e, sn))
                        .unwrap();
                    let (px, py) = at_chain(&a, north, sn);
                    assert_eq!(a.add_point(north, px, py), 0, "r {r} gap {gap} cut {c}: {}", a.issues());
                }
                let got = lane_offs(&a, x, y, 200.0);
                assert_eq!(got.len(), want.len(), "r {r} gap {gap} cuts {cuts:?}: {got:?} vs {want:?}");
                for (g, w) in got.iter().zip(&want) {
                    assert!((g - w).abs() < 0.01, "r {r} gap {gap} cuts {cuts:?}: {got:?} vs {want:?}");
                }
            }
        }
    }
}

/// T-5418 / T-5413: the gap rule is not widened by a split: unrelated doubles whose nearest tracks are 10 m apart
/// (over `LANE_GAP_M`) stay two runs after either is split under the click.
#[test]
fn t5418_t5413_unrelated_stay_apart() {
    for split_south in [true, false] {
        let (mut a, south) = two_doubles(14.0, 0.0);
        assert_eq!(lane_offs(&a, 2000.0, 0.0, 200.0).len(), 2, "unrelated doubles 10 m apart are two runs");
        let (e, y) = if split_south { (south, 0.0) } else { (nearest_piece(&a, 2000.0, 14.0).0, 14.0) };
        assert_eq!(a.add_point(e, 2005.0, y), 0, "{}", a.issues());
        assert_eq!(lane_offs(&a, 2000.0, 0.0, 200.0).len(), 2, "split south {split_south}: still two runs");
        assert_eq!(lane_offs(&a, 2000.0, 14.0, 200.0).len(), 2, "split south {split_south}: from the north too");
    }
}

/// T-5418: a station placed across the joints a deleted crossover left on a double is placed, with no
/// `PlatformJoint`; the leftover joints (eased by the split records, T-5427) are joined away, so the station is the
/// one an unsplit twin gets.
#[test]
fn t5418_station_across_leftover_split() {
    let double = || {
        let mut a = api(true);
        assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(4000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
        let e = edge_at(&a, 1000.0, 0.0);
        assert_eq!(a.set_tracks_way(&[e, e], &[0, 1], &[3, 3]), 0, "{}", a.issues());
        (a, e)
    };
    let station = |a: &mut TrackApi| {
        let m = edge_at(a, 1600.0, 0.0);
        assert_eq!(a.add_station(2, m, 1600.0, 0.0, 300, "S".into()), 0, "{}", a.issues());
        assert!(!a.issue_kinds().contains("PlatformJoint"), "{}", a.issue_kinds());
        let on = edge_at(a, 1600.0, 0.0);
        let n = (0..a.w.net.node_count() as u32).find(|&n| a.w.net.node_ok(n) && a.w.net.platform_len(n) > 0).expect("the station");
        let mut sd = a.w.net.station_data(n).unwrap();
        for at in sd.at.all_mut() {
            if let crate::track::net::PlatformAt::On { piece, .. } = at {
                assert_eq!(*piece, on, "the platform is on the piece under it");
                *piece = 0;
            }
        }
        (on, sd)
    };
    let (mut a, e) = double();
    a.set_route_join(&[1500.0, 2.0, 1700.0, -2.0]);
    assert_eq!(a.add_route(&ends([2.0, e as f64, 1500.0, 2.0, 0.0], [2.0, e as f64, 1700.0, -2.0, 0.0]), &[], 1, false), 0, "{}", a.issues());
    let single = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e) && a.w.net.edge_tracks[e as usize] == 1).unwrap();
    assert_eq!(a.delete_edge(single), 0, "{}", a.issues());
    assert_eq!(lane_offs(&a, 1600.0, 0.0, 300.0).len(), 2);
    let (on, got) = station(&mut a);
    for x in [1500.0, 1700.0] {
        assert_ne!(edge_at(&a, x - 50.0, 0.0), edge_at(&a, x + 50.0, 0.0), "the leftover joint at {x} stays under the platform");
    }
    let _ = on;
    let (mut twin, _) = double();
    let twin_sd = station(&mut twin).1;
    assert_eq!(got.at.len(), twin_sd.at.len(), "the station has the same platforms as the unsplit twin");
}

/// T-5418: an inline node whose halves cannot be joined (here they differ in speed limit) does not refuse a platform
/// across it as `PlatformJoint`: the platform runs on across it. One left joinable under a platform still does
/// (`add_point` there, T-5232's case (c)).
#[test]
fn t5418_unjoinable_inline_node() {
    let mut a = api(true);
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(4000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    let e = edge_at(&a, 1000.0, 0.0);
    assert_eq!(a.add_point(e, 2000.0, 0.0), 0, "{}", a.issues());
    let east = edge_at(&a, 3000.0, 0.0);
    let mut d = a.w.net.edge_data(east).unwrap();
    d.limit = 80;
    assert_eq!(a.run(Op::Edge { id: east, data: Some(d) }), 0, "{}", a.issues());
    let (west, _) = nearest_piece(&a, 1500.0, 0.0);
    assert!(a.w.net.inline_other(west, 1).is_some() && a.w.net.joint_joinable(west, 1).is_none(), "an inline node that cannot be joined");
    assert_eq!(a.add_station(2, west, 1960.0, 0.0, 200, "S".into()), 0, "{}", a.issues());
    let n = (0..a.w.net.node_count() as u32).find(|&n| a.w.net.node_ok(n) && a.w.net.platform_len(n) > 0).unwrap();
    assert!(a.w.net.anchor_of(n).is_some(), "an anchor whose platform spans the node");
    assert_eq!(a.w.net.edge_data(east).unwrap().limit, 80, "the halves kept apart");
    // T-5773 (R41): a joinable joint cut under the platform is accepted; the platform runs across it
    assert_eq!(a.add_point(west, 1930.0, 0.0), 0, "{}", a.issue_kinds());
    // R42: a joint between different track kinds under the platform is refused as PlatformJoint
    let mut d = a.w.net.edge_data(east).unwrap();
    d.kind = crate::track::wasm::TrackKind::HighSpeed;
    assert_ne!(a.run(Op::Edge { id: east, data: Some(d) }), 0);
    assert!(a.issue_kinds().contains("PlatformJoint"), "{}", a.issue_kinds());
}

/// T-5418: joins computed one after another for one edit compose. On a double split at 2000 and 2600:
/// - a piece an earlier join deleted is not joined again, nor deleted twice;
/// - a piece an earlier join wrote (the one it joined onto) is not read again as the network still holds it: a later
///   join neither takes it nor starts from it, so the piece joined into it is not lost;
/// - a line an earlier op rewrote is renamed from that rewrite, never from the network as it was: here the earlier op
///   leaves the line on none of the joined pieces, so the join changes only its picks at the anchor it moves, and keeps
///   the rest of the rewrite.
#[test]
fn t5418_lane_joins_compose() {
    let mut a = api(true);
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(4000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    let e = edge_at(&a, 1000.0, 0.0);
    assert_eq!(a.add_point(e, 2000.0, 0.0), 0, "{}", a.issues());
    assert_eq!(a.add_point(edge_at(&a, 3000.0, 0.0), 2600.0, 0.0), 0, "{}", a.issues());
    let (w, mid, east) = (edge_at(&a, 1000.0, 0.0), edge_at(&a, 2300.0, 0.0), edge_at(&a, 3300.0, 0.0));
    let sets = |ops: &[Op], p: u32, kept: bool| ops.iter().any(|o| matches!(o, Op::Edge { id, data } if *id == p && data.is_some() == kept));
    let (first, _) = a.w.unjoin_near_after(w, 1990.0, 50.0, &[]).expect("the west joint joins");
    assert!(sets(&first, mid, false), "{first:?}");
    assert!(a.w.unjoin_near_after(mid, 10.0, 50.0, &first).is_none(), "the middle piece is gone already");
    // (the east piece's joint is to the middle piece in the world as it is, which the first join takes)
    assert!(a.w.unjoin_near(east, 10.0, 50.0).is_some(), "alone, the east joint joins");
    assert!(a.w.unjoin_near_after(east, 10.0, 50.0, &first).is_none(), "after the first join, no piece is deleted twice");
    let (first, _) = a.w.unjoin_near_after(mid, 10.0, 50.0, &[]).expect("the west piece joins onto the middle one");
    assert!(sets(&first, mid, true) && sets(&first, w, false), "{first:?}");
    let (alone, _) = a.w.unjoin_near(east, 10.0, 50.0).expect("alone, the east piece joins the middle one");
    assert!(sets(&alone, mid, false), "and takes it: {alone:?}");
    assert!(a.w.unjoin_near_after(east, 10.0, 50.0, &first).is_none(), "not onto the piece the first join wrote");
    assert!(a.w.unjoin_near_after(mid, 590.0, 50.0, &first).is_none(), "nor from it");

    let mut a = api(true);
    a.set_auto_crossovers(false);
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(2000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    let m = node_near(&a, 2000.0, 0.0);
    assert_eq!(a.add_route(&ends(free(4000.0, 0.0), at_node(&a, m)), &[], 2, false), 0, "{}", a.issues());
    let (w, c) = (node_near(&a, 0.0, 0.0), node_near(&a, 4000.0, 0.0));
    for (n, x) in [(w, 0.0), (c, 4000.0)] {
        assert_eq!(a.add_station(1, n, x, 0.0, 200, "S".into()), 0, "{}", a.issues());
    }
    let (wm, cm) = (edge_at(&a, 1000.0, 0.0), edge_at(&a, 3000.0, 0.0));
    // an anchor on C - M, which runs against W - M
    let (px, py, _) = geom::pos_at(a.w.net.edge_pieces(cm), 1000.0);
    let s = a.w.net.alloc_node();
    assert_eq!(a.run(Op::Node { id: s, data: Some(crate::track::net::NodeData { x: px, y: py, level: Lv::of(0), flying: false }) }), 0);
    let at = a.w.net.anchor_at(cm, 1000.0, 0);
    let st = crate::track::net::StationData { platform: 200, name: "A".into(), named: false, built: false, off: false, upgrades: 0, berth: None, day: 0, one: 0, fare: 0, own: String::new(), road: None, at, id: None };
    assert_eq!(a.run(Op::Station { node: s, data: Some(st) }), 0, "{}", a.issues());
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &[w, s, c], 4, 2, 0, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
    // the line's stops at the anchor, as `(side, place)`
    let placed = |d: &crate::track::net::LineData| -> Vec<(u8, Option<u8>)> { d.runs.iter().flatten().filter(|x| x.node == s && x.side < 2).map(|x| (x.side, x.place)).collect() };
    let line_in = |ops: &mut Vec<Op>| crate::track::world::last_line_mut(ops, l).and_then(|d| d.clone()).expect("the edit sets the line");
    let wm = (0..a.w.net.edge_count() as u32)
        .find(|&e| a.w.net.edge_ok(e) && a.w.net.edge_b[e as usize] == m && a.w.net.node_x[a.w.net.edge_a[e as usize] as usize] < 2000.0)
        .unwrap();
    let wm_len = a.w.net.edge_len[wm as usize];
    let (mut alone, _) = a.w.unjoin_near(wm, wm_len - 10.0, 50.0).expect("W - M and C - M join across M");
    let want = placed(&line_in(&mut alone));
    let mut earlier = a.w.net.line_data(l).unwrap();
    assert!(placed(&earlier).iter().all(|x| x.1.is_some()) && !placed(&earlier).is_empty(), "{:?}", earlier.runs);
    assert_ne!(want, placed(&earlier), "the join renames the picks");
    earlier.path.clear();
    let (mut ops, _) = a.w.unjoin_near_after(wm, wm_len - 10.0, 50.0, &[Op::Line { id: l, data: Some(earlier) }]).expect("W - M and C - M join across M");
    let got = line_in(&mut ops);
    assert!(got.path.is_empty(), "the earlier rewrite kept: {:?}", got.path);
    assert_eq!(placed(&got), want, "the picks renamed with their anchor");
}

/// T-5418: platforms that run across an inline node that cannot be joined (unlike limits) push the piece past it even
/// where no S or open stretch follows them (the S clamped to nothing, as in a mixed cluster's price): the tracks stay
/// apart under the whole platform. Platforms ending at the node or short of it push nothing past it.
#[test]
fn t5418_platform_across_an_inline_node_pushes_the_piece_past_it() {
    let mut a = api(true);
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(4000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    assert_eq!(a.add_point(edge_at(&a, 1000.0, 0.0), 3000.0, 0.0), 0, "{}", a.issues());
    let (west, east) = (edge_at(&a, 1000.0, 0.0), edge_at(&a, 3500.0, 0.0));
    let mut d = a.w.net.edge_data(east).unwrap();
    d.limit = 80;
    assert_eq!(a.run(Op::Edge { id: east, data: Some(d) }), 0, "{}", a.issues());
    let net = &a.w.net;
    assert!(net.inline_other(west, 1).is_some() && net.joint_joinable(west, 1).is_none(), "an inline node that cannot be joined");
    for slot in 0..2 {
        // the platforms' end 40 m past the node, on the east piece
        assert_eq!(net.pushed_pieces(west, slot, 3040.0, true, 0.0), vec![east], "slot {slot}: with no S");
        assert_eq!(net.pushed_pieces(west, slot, 3040.0, true, 50.0), vec![east], "slot {slot}: with an S");
        // and toward the west from the east piece's side
        assert_eq!(net.pushed_pieces(east, slot, -40.0, false, 0.0), vec![west], "slot {slot}: the other way");
        assert!(net.pushed_pieces(west, slot, 3000.0, true, 0.0).is_empty(), "slot {slot}: ending at the node");
        assert!(net.pushed_pieces(west, slot, 2990.0, true, 5.0).is_empty(), "slot {slot}: an S short of the node");
        assert_eq!(net.pushed_pieces(west, slot, 2990.0, true, 50.0), vec![east], "slot {slot}: an S past the node");
    }
}

/// T-5773 (review finding 1): a way change at an old track-count node station whose wide piece is shorter than half a
/// platform + 6.5 m (here 60 m wide piece, 120 m platform) moves the station with `geom::pos_at` and lets
/// `check_anchor` judge (`PlatformJoint`), never refusing via `split_plan` as `PlatformNotLevel`.
#[test]
fn t5773_way_change_at_short_wide_piece_node_station_refuses_as_platform_joint() {
    let mut a = api(true);
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(60.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    let join = node_near(&a, 60.0, 0.0);
    assert_eq!(a.add_route(&ends(at_node(&a, join), free(600.0, 0.0)), &[], 1, false), 0, "{}", a.issues());
    let st = crate::track::net::StationData {
        platform: 120,
        name: "S".into(),
        named: false,
        built: false,
        off: false,
        upgrades: 0,
        berth: None,
        day: 0,
        one: 0,
        fare: 0,
        own: String::new(),
        road: None,
        at: Default::default(),
        id: None,
    };
    a.w.apply_and_derive(Op::Station { node: join, data: Some(st) }).unwrap_or_else(|i| panic!("{i:?}"));
    let wide = edge_at(&a, 30.0, 0.0);
    assert_ne!(a.set_tracks_way(&[wide], &[0], &[1]), 0, "60 m wide piece cannot fit a 120 m platform");
    let kinds = a.issue_kinds();
    assert!(kinds.contains("PlatformJoint"), "expected PlatformJoint, got: {kinds}");
    assert!(!kinds.contains("PlatformNotLevel"), "must not report PlatformNotLevel: {kinds}");
}

/// T-5773 (review finding 4): cutting at an anchor's middle (`mid = 0`) and at `mid ± 1 m` is accepted (R41); deleting
/// track beyond the platform afterwards keeps the anchor and its line's paths intact (removal planner `CUT_MARGIN_M`).
#[test]
fn t5773_cut_at_and_near_anchor_middle_survives_track_delete_beyond_platform() {
    use crate::track::wasm::test_util::scenes::{double_line, piece_near};
    for dx in [0.0, -1.0, 1.0] {
        let s = double_line();
        let mut a = s.a;
        let x = 1500.0 + dx;
        assert_eq!(a.add_point(piece_near(&a, x, 0.0), x, 0.0), 0, "dx {dx}: {}", a.issue_kinds());
        // cut beyond Mid's 120 m platform (ends at 1560 m) and beyond East (at 2400 m) to delete a stretch past Mid
        assert_eq!(a.add_point(piece_near(&a, 1800.0, 0.0), 1800.0, 0.0), 0, "dx {dx}: {}", a.issue_kinds());
        let beyond = piece_near(&a, 1700.0, 0.0);
        assert_eq!(a.delete_pieces(&[beyond], &[]), 0, "dx {dx}: {}", a.issue_kinds());
        assert!(a.w.net.node_ok(s.mid) && a.w.net.anchor_of(s.mid).is_some(), "dx {dx}: Mid anchor stays");
        let after = a.w.net.line_data(s.line).expect("line stays");
        assert!(!after.path.is_empty(), "dx {dx}: line path stays");
    }
}

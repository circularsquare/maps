//! T-4031 (track rework stage a): a piece's tracks as records, and the one new thing they hold, a track end that
//! connects to nothing across its node (`Join::Loose`).

use super::*;
use crate::track::compile::span_slot;

fn api() -> TrackApi {
    let mut a = TrackApi::new(-73.985, 40.758, true);
    a.set_cash(1e9);
    a
}
fn free(x: f64, y: f64) -> [f64; 5] {
    [0.0, 0.0, x, y, 0.0]
}
fn ends(a: [f64; 5], b: [f64; 5]) -> Vec<f64> {
    a.iter().chain(b.iter()).copied().collect()
}
fn node_near(a: &TrackApi, x: f64, y: f64) -> u32 {
    let n = &a.w.net;
    let d = |k: u32| (n.node_x[k as usize] - x).hypot(n.node_y[k as usize] - y);
    (0..n.node_count() as u32).filter(|&k| n.node_ok(k)).min_by(|&p, &q| d(p).total_cmp(&d(q))).unwrap()
}
fn at_node(a: &TrackApi, n: u32) -> [f64; 5] {
    [1.0, n as f64, a.w.net.node_x[n as usize], a.w.net.node_y[n as usize], 0.0]
}
/// The piece ending at node `n` and running toward it from the west.
fn piece_into(a: &TrackApi, n: u32) -> u32 {
    let net = &a.w.net;
    (0..net.edge_count() as u32).find(|&e| net.edge_ok(e) && net.end_node(e, 1) == n && net.node_x[net.edge_a[e as usize] as usize] < net.node_x[n as usize]).unwrap()
}
fn loaded(bytes: &[u8]) -> TrackApi {
    let mut b = api();
    assert!(b.load(bytes));
    b
}
/// Moves through node `n` (`NodeTracks::moves`).
fn moves(net: &crate::track::net::Network, n: u32) -> usize {
    net.node_compiled(n).moves.len()
}

/// A double from A (0, 0) to B (3000, 0) and on to C (6000, 0), drawn as two strokes, so B is a plain node; and the
/// piece A to B, its end b at B.
fn abc() -> (TrackApi, [u32; 3], u32) {
    let mut a = api();
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(3000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    let b = node_near(&a, 3000.0, 0.0);
    assert_eq!(a.add_route(&ends(at_node(&a, b), free(6000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    let (na, nc) = (node_near(&a, 0.0, 0.0), node_near(&a, 6000.0, 0.0));
    let e = piece_into(&a, b);
    (a, [na, b, nc], e)
}

/// Piece `e` with the track that runs a to b loose at its end b (right-hand running: the right one, slot 1).
fn loosen(a: &mut TrackApi, e: u32) -> EdgeData {
    let mut d = a.w.net.edge_data(e).unwrap();
    let slot = span_slot(2, true, 0).unwrap() as usize;
    d.tracks.recs_mut()[slot].join[1] = Join::Loose;
    assert_eq!(a.run(Op::Edge { id: e, data: Some(d.clone()) }), 0, "{}", a.issues());
    d
}

#[test]
fn t4031_a_loose_track_end_connects_nothing_across_its_node_and_keeps_through_save_and_undo() {
    let (mut a, [na, nb, nc], e) = abc();
    let before = moves(&a.w.net, nb);
    assert_eq!(before, 2, "a plain node between two doubles: each track carries on");
    assert!(a.w.net.find_path(na, nc, None).is_some() && a.w.net.find_path(nc, na, None).is_some());
    let d = loosen(&mut a, e);
    assert_eq!(moves(&a.w.net, nb), 1, "the loose track's move through B is gone, the other track's stays");
    assert!(a.w.net.find_path(na, nc, None).is_none(), "no way east: the eastbound track stops at B");
    assert!(a.w.net.find_path(nc, na, None).is_some(), "the westbound track still runs through");
    assert!(a.w.net.piece_tracks(e).any(|t| a.w.net.track(t).loose == [false, true]));
    // a save holds it (TWT7 body level 4) and a load compiles it the same
    let b = loaded(&a.save());
    let eb = piece_into(&b, node_near(&b, 3000.0, 0.0));
    assert_eq!(b.w.net.edge_data(eb).unwrap().tracks, d.tracks);
    assert_eq!(moves(&b.w.net, node_near(&b, 3000.0, 0.0)), 1);
    assert_eq!(b.save(), a.save(), "and writes the same bytes again");
    // undo puts the join back, redo takes it again
    assert_eq!(a.undo(), 0, "{}", a.issues());
    assert_eq!(moves(&a.w.net, nb), before);
    assert!(a.w.net.edge_data(e).unwrap().tracks.recs().iter().all(|t| t.join == [Join::Auto; 2]));
    assert_eq!(a.redo(), 0, "{}", a.issues());
    assert_eq!(a.w.net.edge_data(e).unwrap().tracks, d.tracks);
}

#[test]
fn t4031_a_split_keeps_the_loose_end_on_its_half_and_a_join_of_the_pieces_keeps_the_joint() {
    let (mut a, [_, nb, _], e) = abc();
    // joining pieces across a plain joint (a station placed or removed near it) takes B away, unless a track ends
    // loose there
    assert!(a.unjoin_near(e, 1500.0, 2000.0).is_some(), "the two doubles join across B");
    loosen(&mut a, e);
    assert!(a.unjoin_near(e, 1500.0, 2000.0).is_none(), "B stays while the eastbound track ends loose there");
    // a point added mid-piece splits it at a plain node: the half at B keeps the loose end, the new node has none
    let (x, y) = (1500.0, 0.0);
    let (px, py, _) = crate::track::geom::pos_at(a.w.net.edge_pieces(e), a.w.net.project(e, x, y).0);
    assert_eq!(a.add_point(e, px, py), 0, "{}", a.issues());
    let mid = node_near(&a, 1500.0, 0.0);
    let east = piece_into(&a, nb);
    let west = piece_into(&a, mid);
    assert!(a.w.net.edge_data(east).unwrap().tracks.loose_at(1));
    assert!(!a.w.net.edge_data(east).unwrap().tracks.loose_at(0) && !a.w.net.edge_data(west).unwrap().tracks.loose_at(1));
    assert_eq!(moves(&a.w.net, mid), 2);
    // B keeps its one through move after the split
    assert_eq!(moves(&a.w.net, nb), 1);
}

#[test]
fn t4031_a_double_keeps_its_keys_when_one_track_is_removed_and_gets_both_back_on_undo() {
    let (mut a, _, e) = abc();
    let keys = |a: &TrackApi| a.w.net.edge_data(e).unwrap().tracks.recs().iter().map(|t| t.key).collect::<Vec<_>>();
    assert_eq!(keys(&a), [0, 1]);
    // remove the track running b to a (slot 0 with right-hand running): the eastbound track, key 1, is left
    assert_eq!(a.delete_track(e, 1), 0, "{}", a.issues());
    assert_eq!(keys(&a), [1]);
    assert_eq!(a.w.net.oneway_of(e), 1, "the kept track runs a to b, set as the player's");
    let t = a.w.net.piece_tracks(e).next().unwrap();
    assert_eq!((a.w.net.track(t).key, a.w.net.track(t).partner), (1, None));
    assert_eq!(a.undo(), 0, "{}", a.issues());
    assert_eq!(keys(&a), [0, 1]);
    let ts: Vec<_> = a.w.net.piece_tracks(e).map(|t| a.w.net.track(t)).collect();
    assert!(ts.iter().all(|t| t.partner.is_some_and(|p| a.w.net.track(p).key != t.key)), "partners from the records");
}

/// T-4031: a station at B and a line A-B-C, then the eastbound track loose at B: what the edit does to the line
/// (recorded in notes/T-4031.md for T-4024, which makes loose ends with a tool).
#[test]
fn t4031_a_loose_end_at_a_station_a_line_runs_through() {
    let (mut a, [na, nb, nc], e) = abc();
    for n in [na, nb, nc] {
        let (x, y) = (a.w.net.node_x[n as usize], a.w.net.node_y[n as usize]);
        assert_eq!(a.add_station(1, n, x, y, 200, format!("S{n}")), 0, "{}", a.issues());
    }
    let (na, nb, nc) = (node_near(&a, 0.0, 0.0), node_near(&a, 3000.0, 0.0), node_near(&a, 6000.0, 0.0));
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &[na, nb, nc], 4, 2, 0, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
    assert!(!a.w.net.line_broken[l as usize]);
    let e = piece_into(&a, nb);
    let mut d = a.w.net.edge_data(e).unwrap();
    d.tracks.recs_mut()[span_slot(2, true, 0).unwrap() as usize].join[1] = Join::Loose;
    let r = a.run(Op::Edge { id: e, data: Some(d) });
    let broken = a.w.net.line_broken[l as usize];
    eprintln!("loose at a station a line runs through: run {r} ({}), line broken {broken}, path {:?}", a.issues(), a.w.net.line_path(l));
    // the line cannot run east through B on that track: either the edit is refused or the line is left broken,
    // never left running across a move the node does not hold
    assert!(r != 0 || broken || a.w.net.find_path(na, nc, None).is_some());
}

#[test]
fn t4031_what_the_model_cannot_hold_yet_is_refused() {
    let (mut a, _, e) = abc();
    let d = a.w.net.edge_data(e).unwrap();
    let mut left = d.clone();
    left.tracks.recs_mut()[0].join[0] = Join::Left;
    assert_ne!(a.run(Op::Edge { id: e, data: Some(left) }), 0, "a double's track joined left or right waits for stage c");
    let mut way = d.clone();
    way.tracks.recs_mut()[0].way = 1;
    assert_ne!(a.run(Op::Edge { id: e, data: Some(way) }), 0, "a double's ways follow the running side");
    assert_eq!(a.w.net.edge_data(e).unwrap(), d);
}

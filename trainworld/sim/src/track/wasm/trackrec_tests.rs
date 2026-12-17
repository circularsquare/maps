//! T-4031 (track rework stage a): a piece's tracks as records, and the one new thing they hold, a track end that
//! connects to nothing across its node (`Join::Loose`).

use crate::track::wasm::test_util::lay_piece;
use super::*;
use crate::track::compile::span_slot;
use crate::track::wasm::test_util::{api_rich as api, at_node, ends, free, node_near};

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
    assert_eq!(a.run(lay_piece(&a.w.net, e, d.clone())), 0, "{}", a.issues());
    d
}

#[test]
fn t4031_a_loose_track_end_connects_nothing_across_its_node_and_keeps_through_save_and_undo() {
    let (mut a, [na, nb, nc], e) = abc();
    let before = moves(&a.w.net, nb);
    assert_eq!(before, 2, "a plain node between two doubles: each track carries on");
    assert!(a.hop_reaches(na, nc, false, true, false) && a.hop_reaches(nc, na, false, true, false));
    let d = loosen(&mut a, e);
    assert_eq!(moves(&a.w.net, nb), 1, "the loose track's move through B is gone, the other track's stays");
    assert!(!a.hop_reaches(na, nc, false, true, false), "no way east: the eastbound track stops at B");
    assert!(a.hop_reaches(nc, na, false, true, false), "the westbound track still runs through");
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

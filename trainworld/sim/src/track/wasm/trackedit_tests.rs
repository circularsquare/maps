use super::*;
use crate::track::wasm::test_util::{api_rich_side as api, at_node, ends, free, node_near, scenes};

fn singles(a: &TrackApi) -> Vec<u32> {
    (0..a.w.net.edge_count() as u32).filter(|&e| a.w.net.edge_ok(e) && a.w.net.edge_tracks[e as usize] == 1).collect()
}
/// Piece `e`'s join at its end at node `n` (1 left, 2 right, or 3 linked).
fn join_at(a: &TrackApi, e: u32, n: u32) -> Join {
    a.w.net.end_join(e << 1 | (a.w.net.end_node(e, 1) == n) as u32)
}
/// Track slot of the 2+ track piece across node `n` that single piece `e` is linked to.
fn linked_slot(a: &TrackApi, e: u32, n: u32) -> Option<usize> {
    let w = (a.w.net.end_node(e, 1) == n) as u32;
    a.w.net.linked_ends(e << 1 | w, 0).into_iter().find(|&(o, _)| a.w.net.edge_recs[(o >> 1) as usize].n() >= 2).map(|(_, s)| s)
}
/// A double's loose end at (6000, 0), its far end at (0, 0).
fn double_end(right_hand: bool) -> (TrackApi, u32) {
    let a = scenes::straight_on(api(right_hand), 2, 6000.0, &[]).a;
    let n = node_near(&a, 6000.0, 0.0);
    (a, n)
}

/// A single from a double's loose end with no point named carries on the track on the side it bends to, never both.
#[test]
fn a_single_from_a_loose_end_takes_the_track_it_bends_to() {
    for right_hand in [true, false] {
        for (to, want_slot) in [((7500.0, 1500.0), 0usize), ((7500.0, -1500.0), 1)] {
            let (mut a, n) = double_end(right_hand);
            assert_eq!(a.add_route(&ends(at_node(&a, n), free(to.0, to.1)), &[], 1, false), 0, "{}", a.issues());
            let s = singles(&a)[0];
            assert_eq!(join_at(&a, s, n), Join::Link, "right hand {right_hand}, to {to:?}");
            assert_eq!(linked_slot(&a, s, n), Some(want_slot), "right hand {right_hand}, to {to:?}");
            assert_ne!(a.w.net.edge_way(s), 0, "it runs one way, the way of its track");
        }
    }
}

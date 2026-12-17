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

#[test]
fn a_single_links_both_tracks_directly_when_no_y_fits() {
    for (hsr, kind, r) in [(true, TrackKind::Regular, 40.0), (false, TrackKind::Tram, 21.0)] {
        let mut a = api(true);
        a.set_route_hsr(hsr);
        let mut a = scenes::straight_on(a, 2, 6000.0, &[]).a;
        let n = node_near(&a, 6000.0, 0.0);
        let wide = live_edges(&a)[0];
        let before = rail_points(&a.w.net, wide);
        a.set_route_hsr(false);
        a.set_route_kind(kind as u8);
        a.set_route_tangent(true);
        let stroke = ends(at_node(&a, n), free(6000.0 + r, r));
        assert_eq!(a.preview_route(&stroke, &[], 1, false)[0], 1.0, "{kind:?}: {}", a.issues());
        assert_eq!(a.add_route(&stroke, &[], 1, false), 0, "{kind:?}: {}", a.issues());
        let s = singles(&a)[0];
        assert_eq!(live_edges(&a).len(), 2);
        assert_eq!(a.w.net.edge_kind[s as usize], kind);
        assert_eq!(a.w.net.end_node(s, 0), n);
        assert_eq!(a.w.net.linked_ends(s << 1, 0).len(), 2);
        assert_eq!(rail_points(&a.w.net, wide), before);
    }
    for fifths in [5, 1] {
        let (mut a, n) = double_end(true);
        let level = Lv::of_fifths(-fifths);
        let mut to = free(6000.0 - level.levels() * RAMP_FLOOR, 0.0);
        to[4] = level.levels();
        assert_eq!(a.add_route(&ends(at_node(&a, n), to), &[], 1, false), 0, "{}", a.issues());
        let single = singles(&a)[0];
        assert_eq!(live_edges(&a).len(), 2, "a full slope has no room for a Y");
        assert_eq!(a.w.net.end_node(single, 0), n);
        assert_eq!(a.w.net.linked_ends(single << 1, 0).len(), 2, "both tracks link directly");
    }
    let (mut a, n) = double_end(true);
    let mut to = free(6280.0, 0.0);
    to[4] = -1.0;
    let stroke = ends(at_node(&a, n), to);
    assert_eq!(a.add_route(&stroke, &[6080.0, 0.0, 0.0, 0.0], 1, false), 0, "{}", a.issues());
    let s = singles(&a)[0];
    assert_eq!(a.w.net.end_node(s, 0), n, "a cut a metre before the ramp would snap onto it");
    assert_eq!(a.w.net.linked_ends(s << 1, 0).len(), 2);
}

fn rail_points(net: &Network, e: u32) -> Vec<Vec<(f64, f64, f64)>> {
    net.edge_recs[e as usize].recs().iter().map(|t| {
        let rail = net.rail(e, t.key);
        rail.chainages(0.0, rail.len()).into_iter().map(|s| rail.pos_at(s)).collect()
    }).collect()
}

fn check_y(a: &TrackApi, wide: u32, count: usize) -> (u32, u32) {
    let net = &a.w.net;
    let single = singles(a)[0];
    let y = live_edges(a).into_iter().find(|&e| e != wide && e != single).unwrap();
    assert_eq!(live_edges(a).len(), 3);
    assert_eq!(net.edge_recs[y as usize].recs().len(), count);
    assert_eq!(net.edge_way(single), 0, "the single runs both ways");
    let tip = net.end_node(y, 1);
    assert_eq!(net.end_node(single, 0), tip);
    assert_eq!(join_at(a, single, tip), Join::Link);
    assert_eq!(net.linked_ends(single << 1, 0).len(), count);
    let single_off = net.track_off_at(single, net.edge_recs[single as usize].recs()[0].key, 0.0);
    assert_eq!(single_off, 0.0);
    for (i, rec) in net.edge_recs[y as usize].recs().iter().enumerate() {
        assert_eq!(net.linked_ends(y << 1, i), vec![(wide << 1 | 1, i)]);
        assert_eq!(net.linked_ends(y << 1 | 1, i), vec![(single << 1, 0)]);
        assert_eq!(net.track_off_at(y, rec.key, 0.0), (count as f64 - 1.0 - 2.0 * i as f64) * 2.0);
        assert_eq!(net.track_off_at(y, rec.key, net.edge_len[y as usize]), single_off);
    }
    (y, single)
}

#[test]
fn a_single_carrying_on_a_double_joins_both_tracks() {
    for right_hand in [true, false] {
        for built in [false, true] {
            for dy in [1500.0, -1500.0, 0.0] {
                let (mut a, n) = double_end(right_hand);
                let wide = live_edges(&a)[0];
                if built { assert_eq!(a.construct(&[wide], &[]), 0, "{}", a.issues()); }
                let before = a.w.net.edge_data(wide);
                let rails = rail_points(&a.w.net, wide);
                let stroke = ends(at_node(&a, n), free(7500.0, dy));
                assert_eq!(a.preview_route(&stroke, &[], 1, false)[0], 1.0, "{}", a.issues());
                let ways = a.route_slot_ways();
                assert_eq!(a.add_route(&stroke, &[], 1, false), 0, "{}", a.issues());
                let (y, single) = check_y(&a, wide, 2);
                assert_eq!(ways, a.w.net.slot_ways(single));
                assert!((a.w.net.edge_len[y as usize] - EASE_M).abs() < 0.01);
                assert_eq!(rail_points(&a.w.net, wide), rails);
                assert_eq!(a.undo(), 0);
                assert_eq!(live_edges(&a), vec![wide]);
                assert_eq!(a.w.net.edge_data(wide), before);
            }
        }
    }
}

#[test]
fn a_single_carrying_on_a_quad_joins_all_four() {
    let mut a = scenes::straight_on(api(true), 4, 6000.0, &[]).a;
    let wide = live_edges(&a)[0];
    let n = node_near(&a, 6000.0, 0.0);
    let rails = rail_points(&a.w.net, wide);
    assert_eq!(a.add_route(&ends(at_node(&a, n), free(7500.0, 0.0)), &[], 1, false), 0, "{}", a.issues());
    check_y(&a, wide, 4);
    assert_eq!(rail_points(&a.w.net, wide), rails);
}

#[test]
fn a_single_from_a_clicked_track_joins_only_that_track() {
    for (dy, slot) in [(2.0, 0), (-2.0, 1)] {
        let (mut a, n) = double_end(true);
        a.set_route_join(&[6000.0, dy, f64::NAN, f64::NAN]);
        assert_eq!(a.add_route(&ends(at_node(&a, n), free(7500.0, -dy * 300.0)), &[], 1, false), 0, "{}", a.issues());
        assert_eq!(live_edges(&a).len(), 2);
        let s = singles(&a)[0];
        assert_eq!(join_at(&a, s, n), Join::Link);
        assert_eq!(linked_slot(&a, s, n), Some(slot));
        assert_eq!(a.w.net.linked_ends(s << 1, 0).len(), 1);
        assert_ne!(a.w.net.edge_way(s), 0);
    }
}

#[test]
fn a_short_single_keeps_the_y_when_deleted_and_reuses_it() {
    let (mut a, n) = double_end(true);
    let wide = live_edges(&a)[0];
    assert_eq!(a.add_route(&ends(at_node(&a, n), free(6012.0, 0.0)), &[], 1, false), 0, "{}", a.issues());
    let (y, single) = check_y(&a, wide, 2);
    assert_eq!(a.w.net.edge_len[y as usize], 6.0);
    let tip = a.w.net.end_node(y, 1);
    assert_eq!(a.delete_pick(&[single], &[], &[]), 0, "{}", a.issues());
    assert!(a.w.net.edge_ok(y));
    assert_eq!(a.add_route(&ends(at_node(&a, tip), free(7500.0, 0.0)), &[], 1, false), 0, "{}", a.issues());
    assert_eq!(check_y(&a, wide, 2).0, y);
}

#[test]
fn a_short_single_between_doubles_has_equal_ys_or_direct_links() {
    let mut a = api(true);
    let stroke = ends(free(0.0, 0.0), free(16.0, 0.0));
    assert_eq!(a.add_route(&stroke, &[6.9, 0.0, 0.0, 0.0], 1, false), 0, "{}", a.issues());
    let s = singles(&a)[0];
    for w in 0..2 {
        assert_eq!(draw::y_length(&a.w.net, s, w, 2.0, TrackKind::Regular, Some(TrackKind::Regular)), 0.0, "snapping 5.5 to 6.9 leaves too little middle");
    }
    for gap in [120.0, 15.0, 12.0, 8.0] {
        let (mut a, n) = double_end(true);
        let x = 6000.0 + gap;
        assert_eq!(a.add_route(&ends(free(x, 0.0), free(x + 6000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
        let m = node_near(&a, x, 0.0);
        let originals = live_edges(&a);
        assert_eq!(a.add_route(&ends(at_node(&a, n), at_node(&a, m)), &[], 1, false), 0, "gap {gap}: {}", a.issues());
        let s = singles(&a)[0];
        let net = &a.w.net;
        let ys: Vec<_> = live_edges(&a).into_iter().filter(|&e| e != s && !originals.contains(&e)).collect();
        for w in 0..2 { assert_eq!(net.linked_ends(s << 1 | w, 0).len(), 2); }
        if gap >= 15.0 {
            assert_eq!(ys.len(), 2);
            assert_eq!(net.edge_len[ys[0] as usize], net.edge_len[ys[1] as usize]);
            assert!(net.edge_len[s as usize] >= SPLIT_ROOM);
            assert!(net.edge_len[ys[0] as usize] >= SPLIT_ROOM);
        } else {
            assert!(ys.is_empty(), "gap {gap} cannot fit two equal Ys");
            assert_eq!(net.edge_len[s as usize], gap);
        }
    }
}

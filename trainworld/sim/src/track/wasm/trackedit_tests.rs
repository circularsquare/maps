use super::*;
use crate::track::ends::MEET_M;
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

fn rail_points(net: &Network, e: u32) -> Vec<Vec<(f64, f64, f64)>> {
    net.edge_recs[e as usize].recs().iter().map(|t| {
        let rail = net.rail(e, t.key);
        rail.chainages(0.0, rail.len()).into_iter().map(|s| rail.pos_at(s)).collect()
    }).collect()
}

fn end_offs(net: &Network, e: u32, w: usize) -> Vec<f64> {
    let s = if w == 0 { 0.0 } else { net.edge_len[e as usize] };
    net.edge_recs[e as usize].recs().iter().map(|r| net.track_off_at(e, r.key, s).own_line_m()).collect()
}

fn assert_all_joined_meet(net: &Network, node: u32) {
    let ends = net.node_ends(node);
    let pos = |id| net.end_pos_m(node, ends.iter().find(|e| e.at.id == id).unwrap()).node_left_m();
    for &(x, y) in net.conns_at(node) {
        assert!((pos(x) - pos(y)).abs() <= MEET_M, "node {node}: {x} at {} vs {y} at {}", pos(x), pos(y));
    }
}

#[test]
fn a_single_carrying_on_a_double_is_a_double_meeting_at_its_end() {
    for right_hand in [true, false] {
        for built in [false, true] {
            for dy in [1500.0, -1500.0, 0.0] {
                for rev in [false, true] {
                    let (mut a, n) = double_end(right_hand);
                    let wide = live_edges(&a)[0];
                    if built { assert_eq!(a.construct(&[wide], &[]), 0, "{}", a.issues()); }
                    let before = a.w.net.edge_data(wide);
                    let rails = rail_points(&a.w.net, wide);
                    let stroke = if rev {
                        ends(free(7500.0, dy), at_node(&a, n))
                    } else {
                        ends(at_node(&a, n), free(7500.0, dy))
                    };
                    let pv_double = a.preview_route(&stroke, &[], 2, false);
                    assert_eq!(pv_double[0], 1.0, "{}", a.issues());
                    let pv_single = a.preview_route(&stroke, &[], 1, false);
                    assert_eq!(pv_single[0], 1.0, "{}", a.issues());
                    assert!((pv_single[1] - pv_double[1]).abs() < 1e-3, "preview cost matches double: {} vs {}", pv_single[1], pv_double[1]);
                    let ways = a.route_slot_ways();
                    assert_eq!(a.add_route(&stroke, &[], 1, false), 0, "{}", a.issues());
                    assert_eq!(live_edges(&a).len(), 2);
                    let added = live_edges(&a).into_iter().find(|&e| e != wide).unwrap();
                    assert_eq!(a.w.net.edge_tracks[added as usize], 2);
                    assert_eq!(ways, a.w.net.slot_ways(added));
                    assert_eq!(rail_points(&a.w.net, wide), rails);
                    let open_w = if rev { 0 } else { 1 };
                    let offs = end_offs(&a.w.net, added, open_w);
                    assert!((offs[0] - offs[1]).abs() <= MEET_M, "open end rails meet: {offs:?}");
                    assert_all_joined_meet(&a.w.net, n);
                    assert_eq!(a.undo(), 0);
                    assert_eq!(live_edges(&a), vec![wide]);
                    assert_eq!(a.w.net.edge_data(wide), before);
                }
            }
        }
    }
    // One stroke with a level change.
    let (mut a, n) = double_end(true);
    let wide = live_edges(&a)[0];
    let rails = rail_points(&a.w.net, wide);
    let mut to = free(7500.0, 0.0);
    to[4] = -1.0;
    assert_eq!(a.add_route(&ends(at_node(&a, n), to), &[], 1, false), 0, "{}", a.issues());
    assert_eq!(live_edges(&a).len(), 2);
    let added = live_edges(&a).into_iter().find(|&e| e != wide).unwrap();
    assert_eq!(a.w.net.edge_tracks[added as usize], 2);
    assert_eq!(rail_points(&a.w.net, wide), rails);
    let offs = end_offs(&a.w.net, added, 1);
    assert!((offs[0] - offs[1]).abs() <= MEET_M, "level-change open end rails meet: {offs:?}");
}

#[test]
fn a_single_carrying_on_a_quad_brings_all_four_together() {
    let mut a = scenes::straight_on(api(true), 4, 6000.0, &[]).a;
    let wide = live_edges(&a)[0];
    let n = node_near(&a, 6000.0, 0.0);
    let rails = rail_points(&a.w.net, wide);
    assert_eq!(a.add_route(&ends(at_node(&a, n), free(7500.0, 0.0)), &[], 1, false), 0, "{}", a.issues());
    assert_eq!(live_edges(&a).len(), 2);
    let added = live_edges(&a).into_iter().find(|&e| e != wide).unwrap();
    assert_eq!(a.w.net.edge_tracks[added as usize], 4);
    assert_eq!(rail_points(&a.w.net, wide), rails);
    let offs = end_offs(&a.w.net, added, 1);
    for o in &offs {
        assert!((o - offs[0]).abs() <= MEET_M, "all four meet: {offs:?}");
    }
    assert_all_joined_meet(&a.w.net, n);
}

#[test]
fn fewer_carrying_on_more_narrow_like_more_drawn_off_fewer() {
    for right_hand in [true, false] {
        for (n, k, dys) in [
            (2u8, 1u8, &[0.0][..]),
            (4, 2, &[0.0]),
            (3, 2, &[0.0, 1500.0, -1500.0]),
            (4, 3, &[0.0]),
            (8, 7, &[0.0]),
        ] {
            for &dy in dys {
                // Fewer (k) carrying on more (n): far-end places of the laid n-track piece.
                let mut a = scenes::straight_on(api(right_hand), n, 6000.0, &[]).a;
                let na = node_near(&a, 6000.0, 0.0);
                assert_eq!(a.add_route(&ends(at_node(&a, na), free(7500.0, dy)), &[], k, false), 0, "{n}->{k} dy={dy}: {}", a.issues());
                let ea = live_edges(&a).into_iter().find(|&e| a.w.net.end_node(e, 0) == na).unwrap();
                assert_eq!(a.w.net.edge_tracks[ea as usize], n);
                let far = end_offs(&a.w.net, ea, 1);
                let tip = a.w.net.end_node(ea, 1);
                assert_eq!(a.w.net.end_places(tip).len(), k as usize, "{n}->{k} right_hand={right_hand} dy={dy}: end_places={:?}", a.w.net.end_places(tip));

                // More (n) drawn off fewer (k): near-end places of the laid n-track piece.
                let mut b = scenes::straight_on(api(right_hand), k, 6000.0, &[]).a;
                let nb = node_near(&b, 6000.0, 0.0);
                assert_eq!(b.add_route(&ends(at_node(&b, nb), free(7500.0, dy)), &[], n, false), 0, "{k}->{n} dy={dy}: {}", b.issues());
                let eb = live_edges(&b).into_iter().find(|&e| b.w.net.end_node(e, 0) == nb).unwrap();
                assert_eq!(b.w.net.edge_tracks[eb as usize], n);
                let near = end_offs(&b.w.net, eb, 0);

                assert_eq!(far.len(), near.len());
                for i in 0..far.len() {
                    assert!((far[i] - near[i]).abs() <= MEET_M, "{n}->{k} right_hand={right_hand} dy={dy} slot {i}: far={far:?} vs near={near:?}");
                }
            }
        }
    }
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
fn carrying_on_from_a_narrowed_end_uses_the_narrower_count() {
    // Double -> narrowed to 1 place -> single -> delete -> redraw single.
    let (mut a, n) = double_end(true);
    let wide = live_edges(&a)[0];
    assert_eq!(a.add_route(&ends(at_node(&a, n), free(6500.0, 0.0)), &[], 1, false), 0, "{}", a.issues());
    let carried = live_edges(&a).into_iter().find(|&e| e != wide).unwrap();
    let tip = a.w.net.end_node(carried, 1);
    assert_eq!(a.w.net.end_places(tip).len(), 1);
    let carried_rails = rail_points(&a.w.net, carried);

    assert_eq!(a.add_route(&ends(at_node(&a, tip), free(7500.0, 0.0)), &[], 1, false), 0, "{}", a.issues());
    let s1 = singles(&a)[0];
    assert_eq!(a.w.net.linked_ends(s1 << 1, 0).len(), 2);
    assert_eq!(rail_points(&a.w.net, carried), carried_rails);
    assert_all_joined_meet(&a.w.net, tip);

    assert_eq!(a.delete_pick(&[s1], &[], &[]), 0, "{}", a.issues());
    assert_eq!(rail_points(&a.w.net, carried), carried_rails);
    assert_eq!(a.w.net.end_places(tip).len(), 1);

    assert_eq!(a.add_route(&ends(at_node(&a, tip), free(7500.0, 0.0)), &[], 1, false), 0, "{}", a.issues());
    let s2 = singles(&a)[0];
    assert_eq!(a.w.net.linked_ends(s2 << 1, 0).len(), 2);
    assert_eq!(rail_points(&a.w.net, carried), carried_rails);
    assert_all_joined_meet(&a.w.net, tip);

    // 12 m stroke (single off double): laid, rails meet at its end, every joined pair within MEET_M.
    let (mut b, nb) = double_end(true);
    let wb = live_edges(&b)[0];
    assert_eq!(b.add_route(&ends(at_node(&b, nb), free(6012.0, 0.0)), &[], 1, false), 0, "{}", b.issues());
    let short = live_edges(&b).into_iter().find(|&e| e != wb).unwrap();
    assert_eq!(b.w.net.edge_tracks[short as usize], 2);
    let offs = end_offs(&b.w.net, short, 1);
    assert!((offs[0] - offs[1]).abs() <= MEET_M, "12m open end rails meet: {offs:?}");
    assert_all_joined_meet(&b.w.net, nb);

    // Double drawn unclicked off a quad narrowed to one place.
    let mut c = scenes::straight_on(api(true), 4, 6000.0, &[]).a;
    let nc = node_near(&c, 6000.0, 0.0);
    assert_eq!(c.add_route(&ends(at_node(&c, nc), free(6500.0, 0.0)), &[], 1, false), 0, "{}", c.issues());
    let q = live_edges(&c).into_iter().find(|&e| c.w.net.end_node(e, 0) == nc).unwrap();
    let qtip = c.w.net.end_node(q, 1);
    assert_eq!(c.w.net.end_places(qtip).len(), 1);
    let q_rails = rail_points(&c.w.net, q);
    assert_eq!(c.add_route(&ends(at_node(&c, qtip), free(7500.0, 0.0)), &[], 2, false), 0, "{}", c.issues());
    let d = live_edges(&c).into_iter().find(|&e| c.w.net.end_node(e, 0) == qtip).unwrap();
    assert_eq!(c.w.net.edge_tracks[d as usize], 2);
    for slot in 0..2 {
        assert_eq!(c.w.net.linked_ends(d << 1, slot).len(), 4);
    }
    assert_eq!(rail_points(&c.w.net, q), q_rails);
    let d_offs = end_offs(&c.w.net, d, 0);
    let q_offs = end_offs(&c.w.net, q, 1);
    for o in &d_offs {
        assert!((o - q_offs[0]).abs() <= MEET_M, "double near end meets quad point: {d_offs:?} vs {q_offs:?}");
    }
    assert_all_joined_meet(&c.w.net, qtip);

    // Quad drawn unclicked off a double narrowed to one place (fewer old tracks than drawn).
    let (mut e_api, ne) = double_end(true);
    assert_eq!(e_api.add_route(&ends(at_node(&e_api, ne), free(6500.0, 0.0)), &[], 1, false), 0, "{}", e_api.issues());
    let dbl = live_edges(&e_api).into_iter().find(|&e| e_api.w.net.end_node(e, 0) == ne).unwrap();
    let dtip = e_api.w.net.end_node(dbl, 1);
    assert_eq!(e_api.w.net.end_places(dtip).len(), 1);
    let dbl_rails = rail_points(&e_api.w.net, dbl);
    assert_eq!(e_api.add_route(&ends(at_node(&e_api, dtip), free(7500.0, 0.0)), &[], 4, false), 0, "{}", e_api.issues());
    let quad = live_edges(&e_api).into_iter().find(|&e| e_api.w.net.end_node(e, 0) == dtip).unwrap();
    assert_eq!(e_api.w.net.edge_tracks[quad as usize], 4);
    for slot in 0..4 {
        assert_eq!(e_api.w.net.linked_ends(quad << 1, slot).len(), 2);
    }
    assert_eq!(rail_points(&e_api.w.net, dbl), dbl_rails);
    let quad_offs = end_offs(&e_api.w.net, quad, 0);
    let dbl_offs = end_offs(&e_api.w.net, dbl, 1);
    for o in &quad_offs {
        assert!((o - dbl_offs[0]).abs() <= MEET_M, "quad near end meets double point: {quad_offs:?} vs {dbl_offs:?}");
    }
    assert_all_joined_meet(&e_api.w.net, dtip);

    // I6 still flags a stale non-meeting link crossing a meeting linked pair at a 3-to-2 node.
    let mut f = scenes::straight_on(api(true), 3, 2000.0, &[]).a;
    let nf = node_near(&f, 2000.0, 0.0);
    f.set_route_join(&[2000.0, 0.0, f64::NAN, f64::NAN]);
    assert_eq!(f.add_route(&ends(at_node(&f, nf), free(4000.0, 0.0)), &[], 2, false), 0, "{}", f.issues());
    let w3 = live_edges(&f).into_iter().find(|&e| f.w.net.edge_tracks[e as usize] == 3).unwrap();
    let n2 = live_edges(&f).into_iter().find(|&e| f.w.net.edge_tracks[e as usize] == 2).unwrap();
    let mut conns = f.w.net.conns_at(nf).to_vec();
    let w2_id = f.w.net.edge_recs[w3 as usize].recs()[2].end[1];
    let n0_id = f.w.net.edge_recs[n2 as usize].recs()[0].end[0];
    let stale = (w2_id.min(n0_id), w2_id.max(n0_id));
    conns.push(stale);
    conns.sort_unstable();
    conns.dedup();
    f.w.net.set_conns(nf, conns);
    assert!(f.w.net.off_track_pairs(nf).contains(&stale), "stale crossing link must be flagged by I6: {:?}", f.w.net.off_track_pairs(nf));
    f.w.allow_invariant_breaks();
}

#[test]
fn a_single_between_two_double_ends_is_a_double() {
    for gap in [120.0, 15.0, 8.0] {
        let (mut a, n) = double_end(true);
        let x = 6000.0 + gap;
        assert_eq!(a.add_route(&ends(free(x, 0.0), free(x + 6000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
        let m = node_near(&a, x, 0.0);
        let originals = live_edges(&a);
        assert_eq!(a.add_route(&ends(at_node(&a, n), at_node(&a, m)), &[], 1, false), 0, "gap {gap}: {}", a.issues());
        assert!(singles(&a).is_empty(), "gap {gap}: no single laid");
        let added: Vec<_> = live_edges(&a).into_iter().filter(|e| !originals.contains(e)).collect();
        assert_eq!(added.len(), 1, "gap {gap}: one bridging double");
        assert_eq!(a.w.net.edge_tracks[added[0] as usize], 2);
        assert_all_joined_meet(&a.w.net, n);
        assert_all_joined_meet(&a.w.net, m);
    }
}

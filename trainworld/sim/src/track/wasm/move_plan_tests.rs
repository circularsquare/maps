//! Tests for T-4864 M1: MovePlan for constructed track and stations.

use super::*;
use crate::track::wasm::test_util::{api_no_auto as api, free};

/// Helper: build a straight 4 km double-track piece (0,0)-(4000,0) with two anchor stations and a
/// running line, then construct it. Returns `(api, edge, west_st, east_st, line)`.
fn built_straight_line() -> (TrackApi, u32, u32, u32, u32) {
    let mut a = api();
    let ends: Vec<f64> = free(0.0, 0.0).iter().chain(free(4000.0, 0.0).iter()).copied().collect();
    assert_eq!(a.add_route(&ends, &[], 2, false), 0, "{}", a.issues());
    let e = a.edges_info()[0] as u32;
    // two-way tracks so the line turns on the single unsplit piece without auto-crossovers
    assert_eq!(a.set_tracks_way(&[e, e], &[0, 1], &[3, 3]), 0, "{}", a.issues());
    assert_eq!(a.add_station(2, e, 500.0, 0.0, 200, "West".into()), 0, "{}", a.issues());
    assert_eq!(a.add_station(2, e, 3500.0, 0.0, 200, "East".into()), 0, "{}", a.issues());
    let w = a.w.net.stops_cut_on(e).find(|&m| (a.w.net.node_x[m as usize] - 500.0).abs() < 1.0).unwrap();
    let ea = a.w.net.stops_cut_on(e).find(|&m| (a.w.net.node_x[m as usize] - 3500.0).abs() < 1.0).unwrap();
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &[w, ea], 4, 2, 0, 30.0, 180.0, 6, 0xcc0000, "L1".into()), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert!(a.w.svc.lines[l as usize].running, "line should be running after construct");
    (a, e, w, ea, l)
}

#[test]
fn t4864_reshape_built_curve_overlay_undo_discard_and_construct() {
    let (mut a, e, w, ea, l) = built_straight_line();
    let laid_len = a.w.net.edge_len[e as usize];
    let laid_cost = a.w.net.edge_cost[e as usize];
    let st_cost = a.w.net.station_base_built(w as usize, || a.w.net.node_is_wet(w as usize))
        + a.w.net.station_base_built(ea as usize, || a.w.net.node_is_wet(ea as usize));
    let cash0 = a.cash();

    // Preview reshaping the built edge with a curve PI at (2000, 400)
    let pv = a.preview_edge(e, &[2000.0, 400.0, 0.0, 0.0]);
    assert_eq!(pv[0], 1.0, "preview should succeed: {}", a.issues());
    assert!(!a.has_move_plan(), "preview must not mutate MovePlan");

    // Apply reshape -> enters MovePlan; laid edge and running line stay untouched
    assert_eq!(a.set_edge_pis(e, &[2000.0, 400.0, 0.0, 0.0]), 0, "{}", a.issues());
    assert!(a.has_move_plan());
    assert_eq!(a.w.net.edge_len[e as usize], laid_len, "laid edge must stay live and unchanged");
    assert!(a.w.svc.lines[l as usize].running, "running line must stay running");
    assert_eq!(a.cash(), cash0, "staging a move charges nothing");

    // edge_pis returns the planned PI
    let pis = a.edge_pis(e);
    assert_eq!(pis.len(), 1 + EDGE_PI_N, "one planned PI expected");
    assert!((pis[1] - 2000.0).abs() < 0.01 && (pis[2] - 400.0).abs() < 0.01);

    // Snapshot overlay reports the planned edge
    let rows = a.move_plan_rows();
    assert!(!rows.is_empty());
    assert_eq!(rows[0], 1.0, "1 group");
    assert_eq!(rows[1], 1.0, "1 planned edge");

    // Undo / Redo works cleanly
    assert_eq!(a.undo(), 0);
    assert!(!a.has_move_plan());
    assert_eq!(a.redo(), 0);
    assert!(a.has_move_plan());

    // Discard and undo discard
    assert_eq!(a.discard_move_plan(), 0);
    assert!(!a.has_move_plan());
    assert_eq!(a.undo(), 0);
    assert!(a.has_move_plan());

    // Quote is Option A: full new construction price of the moved piece (> laid_cost since curve is longer)
    let quote = a.move_plan_cost();
    assert!(quote > laid_cost, "longer curved piece must cost more than straight: {quote} vs {laid_cost}");

    // Construct applies in place, same edge ID, line keeps stops & stays running, charges exact quote
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert!(!a.has_move_plan());
    assert!(a.w.net.edge_ok(e));
    assert!(a.w.net.edge_len[e as usize] > laid_len, "edge now has the curved length");
    assert!(a.w.svc.lines[l as usize].running, "line still running after Construct");
    let paid = cash0 - a.cash();
    assert!((paid - quote).abs() < 1e-4, "paid {paid} vs quoted {quote}");
    assert!(
        (paid - (a.w.net.edge_cost[e as usize] + st_cost)).abs() < 1e-3,
        "Option A: full new piece + moved stations price: paid {paid} vs {}",
        a.w.net.edge_cost[e as usize] + st_cost
    );

    // Now smooth the curve BACK to straight (shorter piece): Option A still charges full new piece + moved stations, zero refund!
    let cash1 = a.cash();
    assert_eq!(a.set_edge_pis(e, &[]), 0, "{}", a.issues());
    let quote_straight = a.move_plan_cost();
    assert!((quote_straight - (laid_cost + st_cost)).abs() < 1e-3, "shortening still quotes full new price {quote_straight} vs {}", laid_cost + st_cost);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let paid_straight = cash1 - a.cash();
    assert!((paid_straight - (laid_cost + st_cost)).abs() < 1e-3, "shortening paid {paid_straight}, expected {} (no refund)", laid_cost + st_cost);
}

#[test]
fn t4864_add_point_on_built_track_unmoved_and_planned() {
    let (mut a, e, _w, _ea, l) = built_straight_line();
    let edge_count_before = (0..a.w.net.edge_count() as u32).filter(|&x| a.w.net.edge_ok(x)).count();

    // 1. Unmoved built edge: splits cleanly via Op::Split (zero cost, line stays running, undoable)
    let cash0 = a.cash();
    assert_eq!(a.add_point(e, 1500.0, 0.0), 0, "{}", a.issues());
    assert!(a.nodes_info().chunks(10).any(|c| (c[1] - 1500.0).abs() < 0.01 && c[2].abs() < 0.01));
    assert!(!a.has_move_plan());
    assert_eq!((0..a.w.net.edge_count() as u32).filter(|&x| a.w.net.edge_ok(x)).count(), edge_count_before + 1);
    assert!((a.cash() - cash0).abs() < 1e-9, "splitting unmoved built track is free");
    assert!(a.w.svc.lines[l as usize].running, "line stays running after split");
    assert_eq!(a.undo(), 0);
    assert_eq!((0..a.w.net.edge_count() as u32).filter(|&x| a.w.net.edge_ok(x)).count(), edge_count_before);

    assert_eq!(a.set_edge_pis(e, &[1200.0, 200.0, 0.0, 0.0]), 0, "{}", a.issues());
    assert!(a.has_move_plan());
    assert_eq!(a.w.net.move_plan.edges[&e].0.len(), 1);

    // 2. Built edge ALREADY in MovePlan: add_point inserts a PI into MovePlan.edges[e] without splitting laid edge
    let pis_before = a.w.net.move_plan.edges[&e].0.len();
    assert_eq!(a.add_point(e, 2600.0, 100.0), 0, "{}", a.issues());
    let pi = &a.w.net.move_plan.edges[&e].0[1];
    assert!((pi.x - 2600.0).abs() < 0.1 && (pi.y - 100.0).abs() < 0.1);
    let edge_count_after = (0..a.w.net.edge_count() as u32).filter(|&x| a.w.net.edge_ok(x)).count();
    assert_eq!(edge_count_after, edge_count_before, "must not split laid edge while in MovePlan");
    assert_eq!(a.w.net.move_plan.edges[&e].0.len(), pis_before + 1, "inserted a PI into MovePlan.edges[e]");

    // Construct applies everything cleanly
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert!(!a.has_move_plan());
    assert!(a.w.svc.lines[l as usize].running);
}

#[test]
fn t4864_groups_off_toggle_no_refund_and_lmp1_save_roundtrip() {
    let mut a = api();
    // Two separate built stretches
    let e1_ends: Vec<f64> = free(0.0, 0.0).iter().chain(free(3000.0, 0.0).iter()).copied().collect();
    let e2_ends: Vec<f64> = free(0.0, 2000.0).iter().chain(free(3000.0, 2000.0).iter()).copied().collect();
    assert_eq!(a.add_route(&e1_ends, &[1500.0, 400.0, 0.0, 0.0], 2, false), 0, "{}", a.issues());
    let e1 = a.edges_info()[0] as u32;
    assert_eq!(a.add_route(&e2_ends, &[], 2, false), 0, "{}", a.issues());
    let e2 = a.edges_info().chunks(10).find(|c| c[0] as u32 != e1).unwrap()[0] as u32;
    assert_eq!(a.construct_all(), 0, "{}", a.issues());

    // Move both: shorten e1 (straighten), lengthen e2 (add curve)
    assert_eq!(a.set_edge_pis(e1, &[]), 0, "{}", a.issues());
    assert_eq!(a.set_edge_pis(e2, &[1500.0, 2400.0, 0.0, 0.0]), 0, "{}", a.issues());

    let groups = a.w.net.move_plan.groups(&a.w.net);
    assert_eq!(groups.len(), 2, "two disjoint move groups");
    let r1 = groups[0].root;
    let r2 = groups[1].root;

    // Toggle r2 off -> excluded from move_plan_cost and construct_all
    let cost_both = a.move_plan_cost();
    let cost_r1 = a.move_plan_group_cost(r1);
    assert_eq!(a.set_move_plan_off(r2, true), 0);
    assert!((a.move_plan_cost() - cost_r1).abs() < 1e-4, "off group excluded from quote");
    assert!(cost_r1 < cost_both);

    // LMP1 save/load round-trip preserves MovePlan (including `off`)
    let bytes = a.save();
    let mut b = api();
    assert!(b.load(&bytes), "load failed: {}", b.issues());
    assert!(b.has_move_plan());
    assert_eq!(b.w.net.move_plan.edges.len(), 2);
    assert!(b.w.net.move_plan.off.contains(&r2), "off root preserved across save/load");
    assert!((b.move_plan_cost() - cost_r1).abs() < 1e-4);

    // Construct all on `b` builds only r1 (active) and leaves r2 pending!
    let cash_b = b.cash();
    assert_eq!(b.construct_all(), 0, "{}", b.issues());
    assert!(b.has_move_plan(), "off group r2 stays pending");
    assert_eq!(b.w.net.move_plan.groups(&b.w.net).len(), 1);
    assert!(((cash_b - b.cash()) - cost_r1).abs() < 1e-4);

    // Discard remaining group r2
    assert_eq!(b.discard_move_group(r2), 0);
    assert!(!b.has_move_plan());
}

#[test]
fn t4864_off_group_and_off_blueprint_station_not_constructed() {
    // Part A: switched-off MovePlan group touching an ON blueprint edge must stay pending.
    let mut a = api();
    let e1_ends: Vec<f64> = free(0.0, 0.0).iter().chain(free(3000.0, 0.0).iter()).copied().collect();
    assert_eq!(a.add_route(&e1_ends, &[], 2, false), 0, "{}", a.issues());
    let e1 = a.edges_info()[0] as u32;
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let nb = a.w.net.edge_b[e1 as usize];

    // Add an ON blueprint extension from nb to (5000, 0).
    let ext_ends: Vec<f64> = [1.0, nb as f64, 3000.0, 0.0, 0.0].iter().chain(free(5000.0, 0.0).iter()).copied().collect();
    assert_eq!(a.add_route(&ext_ends, &[], 2, false), 0, "{}", a.issues());
    let e_bp = a.edges_info().chunks(10).find(|c| c[0] as u32 != e1).unwrap()[0] as u32;
    let bp_cost = a.w.net.edge_cost[e_bp as usize];

    // Move nb north -> enters MovePlan (with e1 and e_bp), then switch the group OFF.
    assert_eq!(a.move_node(nb, 3000.0, 200.0), 0, "{}", a.issues());
    let root = a.w.net.move_plan.groups(&a.w.net)[0].root;
    assert_eq!(a.set_move_plan_off(root, true), 0);
    assert_eq!(a.move_plan_cost(), 0.0);

    let cash0 = a.cash();
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert!(a.w.net.edge_built[e_bp as usize], "ON blueprint edge was constructed");
    assert!((a.w.net.node_y[nb as usize] - 0.0).abs() < 0.1, "OFF move group must NOT move nb");
    assert!(a.has_move_plan(), "OFF move group must stay pending");
    assert!(a.w.net.move_plan.groups(&a.w.net)[0].off, "OFF move group stays off");
    let paid = cash0 - a.cash();
    assert!((paid - bp_cost).abs() < 1e-3, "paid {paid}, expected only blueprint edge {bp_cost}");

    // Part B: active MovePlan group reshaping a built edge with a switched-OFF blueprint station
    // must NOT construct the off blueprint station.
    let mut b = api();
    assert_eq!(b.add_route(&e1_ends, &[], 2, false), 0, "{}", b.issues());
    let eb = b.edges_info()[0] as u32;
    assert_eq!(b.construct_all(), 0, "{}", b.issues());
    assert_eq!(b.add_station(2, eb, 1500.0, 0.0, 200, "OffBP".into()), 0, "{}", b.issues());
    let st_bp = b.w.net.stops_cut_on(eb).next().unwrap();
    assert_eq!(b.set_blueprint_off(&[], &[st_bp], true), 0);
    assert!(b.w.net.station_off(st_bp));

    // Reshape built edge eb -> active MovePlan (projects st_bp into move_plan.anchors).
    assert_eq!(b.set_edge_pis(eb, &[1500.0, 300.0, 0.0, 0.0]), 0, "{}", b.issues());
    let quote = b.move_plan_cost();
    let cash_b = b.cash();
    assert_eq!(b.construct_all(), 0, "{}", b.issues());
    assert!(!b.has_move_plan());
    assert!(!b.w.net.station_built(st_bp), "OFF blueprint station must stay unbuilt");
    assert!(b.w.net.station_off(st_bp), "OFF blueprint station must stay off");
    let paid_b = cash_b - b.cash();
    assert!((paid_b - quote).abs() < 1e-3, "paid {paid_b} must match quote {quote}");
}

#[test]
fn t4864_delete_prunes_move_plan_and_prevents_id_reuse_corruption() {
    let mut a = api();
    let ends: Vec<f64> = free(0.0, 0.0).iter().chain(free(4000.0, 0.0).iter()).copied().collect();
    assert_eq!(a.add_route(&ends, &[], 2, false), 0, "{}", a.issues());
    let e = a.edges_info()[0] as u32;
    assert_eq!(a.add_station(2, e, 1500.0, 0.0, 200, "S1".into()), 0, "{}", a.issues());
    let st = a.w.net.stops_cut_on(e).next().unwrap();
    assert_eq!(a.construct_all(), 0, "{}", a.issues());

    // Slide built station st -> enters MovePlan.anchors.
    assert_eq!(a.move_node(st, 2200.0, 0.0), 0, "{}", a.issues());
    assert!(a.w.net.move_plan.anchors.contains_key(&st));

    // Delete the station -> MovePlan must be pruned immediately.
    assert_eq!(a.remove_station(st), 0, "{}", a.issues());
    assert!(!a.w.net.move_plan.anchors.contains_key(&st), "deleted station pruned from MovePlan");
    assert!(!a.has_move_plan());

    // Undo delete -> restores station AND its MovePlan entry.
    assert_eq!(a.undo(), 0);
    assert!(a.w.net.move_plan.anchors.contains_key(&st), "undo restored MovePlan entry");
    assert_eq!(a.redo(), 0);
    assert!(!a.has_move_plan());

    // Place a new blueprint station elsewhere on e -> reuses freed node id `st`, must NOT inherit stale plan.
    assert_eq!(a.add_station(2, e, 800.0, 0.0, 200, "S2".into()), 0, "{}", a.issues());
    let st2 = a.w.net.stops_cut_on(e).next().unwrap();
    assert_eq!(st2, st, "freed node id was reused");
    assert!(!a.has_move_plan());
    assert_eq!(a.move_node(st2, 1000.0, 0.0), 0, "{}", a.issues());
    assert!(!a.has_move_plan(), "reused station id drags normally as blueprint");
    assert!((a.w.net.node_x[st2 as usize] - 1000.0).abs() < 0.5);

    // Now test deleting a planned built edge: MovePlan.edges pruned, reused edge id clean.
    assert_eq!(a.remove_station(st2), 0, "{}", a.issues());
    assert_eq!(a.set_edge_pis(e, &[2000.0, 300.0, 0.0, 0.0]), 0, "{}", a.issues());
    assert!(a.w.net.move_plan.edges.contains_key(&e));
    assert_eq!(a.delete_edge(e), 0, "{}", a.issues());
    assert!(!a.has_move_plan(), "deleted edge pruned from MovePlan");
    assert_eq!(a.undo(), 0);
    assert!(a.w.net.move_plan.edges.contains_key(&e), "undo restored planned edge");
}

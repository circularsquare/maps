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
fn t7230_held_rails_rows_are_constructs_rails() {
    use std::collections::BTreeMap;
    use crate::track::net::{with_face_plan, PlatformAt, FACE_SIDES};
    use crate::track::wasm::tests::offset_tests::{assert_rails_kept, snapshot_rails};
    use crate::track::wasm::polylines::{rail_polylines_in, PT_STRIDE, RAIL_STRIDE, RAIL_TRACK};
    use crate::track::wasm::test_util::{edge_at, scenes::{station_named, straight, TEMPLATE_ISLAND}};

    let s = straight(2, 3000.0, &[(300.0, "W 2nd St")]);
    let mut a = s.a;
    let w2 = s.stations[0];
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let e = edge_at(&a, 1500.0);
    assert_eq!(a.add_station_as(3, e, 1500.0, 0.0, 120, "Av E".into(), TEMPLATE_ISLAND, 2, 1500.0, 0.0), 0, "{}", a.issues());
    let av = station_named(&a, "Av E");

    // Hold Av E's faces in `face_plan` (laid sides = 0) with one Op::Station.
    let mut sd = a.w.net.station_data(av).unwrap();
    for p in sd.at.all_mut() {
        let PlatformAt::On { face, .. } = p;
        let sides = *face & FACE_SIDES;
        assert_ne!(sides, 0);
        *face = with_face_plan(*face & !FACE_SIDES, sides);
    }
    assert_eq!(a.run(Op::Station { node: av, data: Some(sd) }), 0, "{}", a.issues());
    assert!(!a.w.net.station_built(av));
    assert!(a.w.net.station_planned(av));
    assert!(a.w.net.stored_spread(av).is_empty());

    let parse = |buf: &[f64]| -> (bool, BTreeMap<u32, Vec<f64>>) {
        let mut out = BTreeMap::new();
        if buf.is_empty() {
            return (false, out);
        }
        let full = buf[0] != 0.0;
        let mut k = 1;
        while k + 1 < buf.len() {
            let id = buf[k] as u32;
            let len = buf[k + 1] as usize;
            k += 2;
            out.insert(id, buf[k..k + len].to_vec());
            k += len;
        }
        assert_eq!(k, buf.len());
        (full, out)
    };

    let rails_before = snapshot_rails(&a.w.net, 2.0);
    let (full_node, by_node) = parse(&a.held_rails_rows(&[], &[av]));
    let (full_edge, by_edge) = parse(&a.held_rails_rows(&[e], &[]));
    let (full_all, by_all) = parse(&a.held_rails_rows(&[], &[]));
    assert!(!full_node && !full_edge && full_all);
    assert_rails_kept("held_rails_rows must not mutate live rails", &a.w.net, &rails_before, 0.001);

    let held_av = by_node.get(&av).expect("held station present when queried by node");
    assert!(!held_av.is_empty(), "held station must emit rail rows");
    assert_eq!(by_edge.get(&av), Some(held_av), "held station found when only its own piece is in changed edges");
    assert_eq!(by_all.get(&av), Some(held_av), "held station found on full pass");

    // Unheld station gives empty rows.
    let (_, by_unheld) = parse(&a.held_rails_rows(&[], &[w2]));
    assert_eq!(by_unheld.get(&w2).map(Vec::as_slice), Some(&[][..]));

    // Construct lays the spread; compare held_rails_rows against rail_polylines_in after construct_all (1 mm).
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let built_rails = rail_polylines_in(&a.w.net, &[e]);
    let extract_tracks = |buf: &[f64]| -> Vec<(u32, u8, Vec<[f64; 2]>)> {
        let n = buf[0] as usize;
        let p0 = 1 + n * RAIL_STRIDE;
        let mut tracks = vec![];
        for k in 0..n {
            let r = 1 + k * RAIL_STRIDE;
            if buf[r + 5] != RAIL_TRACK {
                continue;
            }
            let first = buf[r + 9] as usize;
            let count = buf[r + 10] as usize;
            let pts = (0..count).map(|i| [buf[p0 + (first + i) * PT_STRIDE], buf[p0 + (first + i) * PT_STRIDE + 1]]).collect();
            tracks.push((buf[r] as u32, buf[r + 2] as u8, pts));
        }
        tracks
    };
    let held_tracks = extract_tracks(held_av);
    let built_tracks = extract_tracks(&built_rails);
    assert_eq!(held_tracks.len(), built_tracks.len());
    assert!(!held_tracks.is_empty());
    // Construct must actually move the rails (held rails differ from pre-Construct rails).
    let net_a = &a.w.net;
    let max_shift_m = held_tracks.iter().flat_map(|&(he, hk, ref hpts)| {
        let before = rails_before.iter().find(|(be, bk, _)| *be == he && *bk == hk).unwrap();
        hpts.iter().map(move |hp| {
            before.2.iter().map(|bp| (hp[0] - bp[0]).hypot(hp[1] - bp[1])).fold(f64::INFINITY, f64::min) / net_a.k_at(hp[1])
        })
    }).fold(0.0f64, f64::max);
    assert!(max_shift_m > 1.0, "expected Construct to move rails by > 1 m, got {max_shift_m:.3} m");
    assert_rails_kept("held_rails_rows must equal Construct's rails (1 mm)", &a.w.net, &held_tracks, 1.0);
    for ((he, hk, hpts), (be, bk, bpts)) in held_tracks.iter().zip(&built_tracks) {
        assert_eq!((he, hk, hpts.len()), (be, bk, bpts.len()));
        for (hp, bp) in hpts.iter().zip(bpts) {
            let mm = (hp[0] - bp[0]).hypot(hp[1] - bp[1]) / a.w.net.k_at(bp[1]) * 1000.0;
            assert!(mm <= 1.0, "piece {he} key {hk} point differs by {mm:.3} mm");
        }
    }

    // After Construct, av is no longer held.
    let (_, after_node) = parse(&a.held_rails_rows(&[], &[av]));
    assert_eq!(after_node.get(&av).map(Vec::as_slice), Some(&[][..]));
    assert!(a.held_rails_rows(&[e], &[]).is_empty());
    let (after_full, after_all) = parse(&a.held_rails_rows(&[], &[]));
    assert!(after_full && after_all.is_empty());

    // Non-empty `before`: one platform laid (non-empty stored spread), the second held in `face_plan`.
    let s2 = straight(2, 3000.0, &[(300.0, "W 2nd St")]);
    let mut b = s2.a;
    assert_eq!(b.construct_all(), 0, "{}", b.issues());
    let e2 = edge_at(&b, 1500.0);
    assert_eq!(b.add_station_as(3, e2, 1500.0, 0.0, 120, "Av E".into(), TEMPLATE_ISLAND, 2, 1500.0, 0.0), 0, "{}", b.issues());
    let av2 = station_named(&b, "Av E");
    let mut sd2 = b.w.net.station_data(av2).unwrap();
    let mut held_one = false;
    for (i, p) in sd2.at.all_mut().enumerate() {
        if i == 1 {
            let PlatformAt::On { face, .. } = p;
            let sides = *face & FACE_SIDES;
            assert_ne!(sides, 0);
            *face = with_face_plan(*face & !FACE_SIDES, sides);
            held_one = true;
        }
    }
    assert!(held_one);
    assert_eq!(b.run(Op::Station { node: av2, data: Some(sd2) }), 0, "{}", b.issues());
    assert!(!b.w.net.stored_spread(av2).is_empty(), "one laid platform must leave a non-empty stored spread (before)");
    assert!(b.w.net.station_planned(av2));
    let before2 = snapshot_rails(&b.w.net, 2.0);
    let (_, by_node2) = parse(&b.held_rails_rows(&[], &[av2]));
    let held_av2 = by_node2.get(&av2).expect("held station with non-empty before");
    let held_tracks2 = extract_tracks(held_av2);
    assert!(!held_tracks2.is_empty());
    let net_b = &b.w.net;
    let shift2_m = held_tracks2.iter().flat_map(|&(he, hk, ref hpts)| {
        let bef = before2.iter().find(|(be, bk, _)| *be == he && *bk == hk).unwrap();
        hpts.iter().map(move |hp| {
            bef.2.iter().map(|bp| (hp[0] - bp[0]).hypot(hp[1] - bp[1])).fold(f64::INFINITY, f64::min) / net_b.k_at(hp[1])
        })
    }).fold(0.0f64, f64::max);
    assert!(shift2_m > 0.1, "expected held platform with non-empty before to move rails, got {shift2_m:.3} m");
    assert_eq!(b.construct_all(), 0, "{}", b.issues());
    let built_rails2 = rail_polylines_in(&b.w.net, &[e2]);
    let built_tracks2 = extract_tracks(&built_rails2);
    assert_eq!(held_tracks2.len(), built_tracks2.len());
    assert_rails_kept("held_rails_rows with non-empty before must equal Construct's rails (1 mm)", &b.w.net, &held_tracks2, 1.0);
}

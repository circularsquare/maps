//! T-6441: removing selected track also removes the platforms and stations standing on it (and BRT stops on selected
//! busways), while `delete_parts` / Delete tool keeps stations.

use crate::track::wasm::test_util::{api_bare as api, free, live as live_edges};
use crate::track::wasm::test_util::scenes::{double_line, four_track, joint_station};

#[test]
fn pick_removes_mid_station_while_delete_parts_keeps_it() {
    let mut s = double_line();
    let before_edges = live_edges(&s.a).len();
    assert_eq!(s.a.delete_pick(&[s.main], &[], &[]), 0, "{}", s.a.issues());
    assert!(s.a.w.net.station_data(s.mid).is_none(), "Mid station removed");
    assert!(!s.a.w.net.edge_ok(s.main), "main piece removed with no platform stub left");
    assert!(live_edges(&s.a).len() < before_edges, "no stub piece left behind");
    assert!(!s.a.w.net.line_stops(s.line).contains(&s.mid), "line L lost Mid");

    // In a fresh scene, `delete_parts` (the delete tool's path) still keeps Mid and its platform stub.
    let mut s2 = double_line();
    assert_eq!(s2.a.delete_parts(&[s2.main], &[], &[]), 0, "{}", s2.a.issues());
    assert!(s2.a.w.net.station_data(s2.mid).is_some(), "delete_parts still keeps Mid");
}

#[test]
fn pick_two_of_four_tracks_drops_platforms_and_keeps_station() {
    let mut s = four_track();
    // Slots 0-1 run one way and 2-3 the other; pick one of each way (1 and 2) so the remaining pair stays two-way.
    assert!(s.a.pick_stations(&[s.main, s.main], &[1, 2]).is_empty(), "B keeps two platforms so it stays");
    assert_eq!(s.a.pick_partial_stations(&[s.main, s.main], &[1, 2]), vec![s.st_b]);
    assert_eq!(s.a.delete_pick(&[s.main, s.main], &[1, 2], &[]), 0, "{}", s.a.issues());
    let b = s.a.w.net.station_data(s.st_b).expect("B stays with its other two platforms");
    assert_eq!(b.at.len(), 2, "B kept 2 platforms, got {:?}", b.at);
    let ways = s.a.w.net.slot_ways(s.main);
    assert_eq!(ways.len(), 2, "main has 2 tracks left");
    assert_ne!(ways[0], ways[1], "remaining two tracks run opposite ways: {ways:?}");
    assert!(!s.a.w.net.line_broken[s.local as usize], "Local still runs");
    assert!(!s.a.w.net.line_broken[s.express as usize], "Express still runs");
}

#[test]
fn pick_removes_joint_station_whole_and_from_non_home_side() {
    let mut s = joint_station();
    assert_eq!(s.a.pick_stations(&[s.xm, s.my], &[]), vec![s.mid]);
    assert_eq!(s.a.delete_pick(&[s.xm, s.my], &[], &[]), 0, "{}", s.a.issues());
    assert!(s.a.w.net.station_data(s.mid).is_none(), "Mid removed with xm and my");

    // Selecting only the non-home side of the joint station still maps its platforms via platform_on.
    let mut s2 = joint_station();
    let home = s2.a.w.net.home_of(s2.mid).map(|x| x.0).unwrap();
    let other = if home == s2.xm { s2.my } else { s2.xm };
    assert_eq!(s2.a.pick_stations(&[other], &[]), vec![s2.mid]);
    assert_eq!(s2.a.delete_pick(&[other], &[], &[]), 0, "{}", s2.a.issues());
    assert!(s2.a.w.net.station_data(s2.mid).is_none(), "Mid removed when non-home side is picked");
}

#[test]
fn pick_removal_report_and_pick_stations_on_double_line() {
    let mut s = double_line();
    assert_eq!(s.a.pick_stations(&[s.main], &[]), vec![s.mid]);
    let rep = s.a.pick_removal_report(&[s.main], &[], &[]);
    assert_eq!(rep[0], 0.0, "report ok: {rep:?}");
    // Row format: [line, loses, eff, vias, n, lost_0, ...]
    let mut found = false;
    let mut k = 1;
    while k + 5 <= rep.len() {
        let line = rep[k] as u32;
        let loses = rep[k + 1] != 0.0;
        let n = rep[k + 4] as usize;
        let lost: Vec<u32> = rep[k + 5..k + 5 + n].iter().map(|&v| v as u32).collect();
        if line == s.line {
            assert!(loses && lost.contains(&s.mid), "expected L to lose Mid, got {rep:?}");
            found = true;
        }
        k += 5 + n;
    }
    assert!(found, "line L not in pick_removal_report: {rep:?}");
}

#[test]
fn pick_busway_removes_its_brt_stop_only() {
    let mut a = api();
    a.set_route_kind(4); // busway
    let ends: Vec<f64> = free(0.0, 0.0).iter().chain(free(2000.0, 0.0).iter()).copied().collect();
    assert_eq!(a.add_route(&ends, &[], 2, false), 0, "{}", a.issues());
    let busway = live_edges(&a)[0];
    // BRT stop placed 10 m beside the busway, aligned along it (as stationTool.ts does)
    assert_eq!(a.add_brt_station(1000.0, 10.0, 0.0, "Along".into()), 0, "{}", a.issues());
    let along = a.last_brt_station();
    // Perpendicular BRT stop at a crossing street: must stay
    assert_eq!(a.add_brt_station(1000.0, 10.0, std::f64::consts::FRAC_PI_2, "Cross".into()), 0, "{}", a.issues());
    let cross = a.last_brt_station();
    // Unpicked parallel busway 12 m south with its own BRT stop 14 m south (2 m from it, 14 m from the picked busway): must stay
    let par_ends: Vec<f64> = free(0.0, -12.0).iter().chain(free(2000.0, -12.0).iter()).copied().collect();
    assert_eq!(a.add_route(&par_ends, &[], 2, false), 0, "{}", a.issues());
    assert_eq!(a.add_brt_station(1000.0, -14.0, 0.0, "Other".into()), 0, "{}", a.issues());
    let other = a.last_brt_station();

    assert_eq!(a.pick_stations(&[busway], &[]), vec![along]);
    let saved = a.save();
    assert_eq!(a.delete_pick(&[busway], &[], &[]), 0, "{}", a.issues());
    assert!(!a.w.net.edge_ok(busway));
    assert!(a.w.net.station_data(along).is_none(), "BRT stop along busway removed");
    assert!(a.w.net.station_data(cross).is_some(), "perpendicular BRT stop kept");
    assert!(a.w.net.station_data(other).is_some(), "BRT stop on unpicked parallel busway kept");
    assert_eq!(a.undo(), 0, "{}", a.issues());
    assert_eq!(a.save(), saved, "undo restores busway and BRT stop");
}

#[test]
fn t7190_delete_parts_clears_broken_line_path_and_undo_restores() {
    use crate::track::wasm::test_util::{edge_at, scenes};

    let scenes::Straight { mut a, stations } = scenes::straight(2, 4000.0, &[(800.0, "W"), (3200.0, "E")]);
    a.set_auto_crossovers(true);
    let id = a.new_line_id();
    assert_eq!(a.set_line_with_trains(id, &stations, 6, 4, 2, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
    assert!(!a.line_broken(id));
    let orig_path = a.w.net.line_path(id).to_vec();
    let orig_back = a.w.net.line_back[id as usize].clone();
    assert!(!orig_path.is_empty());

    let piece = edge_at(&a, 2000.0);
    assert_eq!(a.delete_parts(&[piece], &[], &[]), 0, "{}", a.issues());
    assert!(a.line_broken(id), "line should be broken after deleting its track");
    assert!(a.w.net.line_path(id).is_empty(), "broken line path must be cleared");
    assert_eq!(a.w.net.back_run(id), Some((vec![stations[1], stations[0]], vec![])));
    assert!(a.w.net.line_breaks(id).is_empty(), "no I1 break: {:?}", a.w.net.line_breaks(id));
    let faults = a.route_faults(&[id], &[u32::MAX]);
    assert!(faults.chunks_exact(9).all(|c| c[1] as u32 != 3), "no reason-3 fault: {faults:?}");

    assert_eq!(a.undo(), 0, "{}", a.issues());
    assert!(!a.line_broken(id));
    assert_eq!(a.w.net.line_path(id), orig_path.as_slice());
    assert_eq!(a.w.net.line_back[id as usize], orig_back);
}

#[test]
fn t7190_delete_pick_chain_with_station_clears_broken_line_path() {
    use crate::track::wasm::test_util::{edge_at, scenes};

    let scenes::Straight { mut a, stations } = scenes::straight(2, 6000.0, &[(800.0, "W"), (3000.0, "M"), (5200.0, "E")]);
    a.set_auto_crossovers(true);
    let id = a.new_line_id();
    assert_eq!(a.set_line_with_trains(id, &stations, 6, 4, 2, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
    assert!(!a.line_broken(id));

    let p_m = edge_at(&a, 3000.0);
    assert_eq!(a.delete_pick(&[p_m], &[], &[]), 0, "{}", a.issues());
    assert!(a.w.net.station_data(stations[1]).is_none(), "middle station M removed with its piece");
    assert!(a.line_broken(id), "line should be broken after pick-deleting a chain with a station");
    assert!(a.w.net.line_path(id).is_empty(), "broken line path must be cleared");
    assert_eq!(a.w.net.back_run(id), Some((vec![stations[2], stations[0]], vec![])));
    assert!(a.w.net.line_breaks(id).is_empty(), "no I1 break: {:?}", a.w.net.line_breaks(id));
}

#[test]
fn t7190_mend_after_clear_by_redraw_and_station_removal() {
    use crate::track::wasm::test_util::{at_node, ends, scenes};
    use crate::track::wasm::TrackApi;

    let stub_end = |a: &TrackApi, st: u32, east: bool| -> u32 {
        if let Some((e, _)) = a.w.net.anchor_of(st) {
            let ns = [a.w.net.edge_a[e as usize], a.w.net.edge_b[e as usize]];
            if east {
                ns.into_iter().max_by(|&u, &v| a.w.net.node_x[u as usize].total_cmp(&a.w.net.node_x[v as usize])).unwrap()
            } else {
                ns.into_iter().min_by(|&u, &v| a.w.net.node_x[u as usize].total_cmp(&a.w.net.node_x[v as usize])).unwrap()
            }
        } else {
            st
        }
    };

    // 1) Redrawing the deleted piece mends the empty-path broken line.
    let scenes::Straight { mut a, stations } = scenes::straight(1, 4000.0, &[(800.0, "W"), (3200.0, "E")]);
    let id = a.new_line_id();
    assert_eq!(a.set_line_with_trains(id, &stations, 6, 4, 2, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
    let mid_piece = scenes::piece_near(&a, 2000.0, 0.0);
    let parts: &[u32] = if a.w.net.pick_cuts(mid_piece).is_empty() { &[] } else { &[1] };
    assert_eq!(a.delete_parts(&[mid_piece], parts, &[]), 0, "{}", a.issues());
    assert!(a.line_broken(id));
    assert!(a.w.net.line_path(id).is_empty());
    assert_eq!(a.w.net.back_run(id), Some((vec![stations[1], stations[0]], vec![])));

    let end_w = stub_end(&a, stations[0], true);
    let end_e = stub_end(&a, stations[1], false);
    let redraw = ends(at_node(&a, end_w), at_node(&a, end_e));
    assert_eq!(a.add_route(&redraw, &[], 1, false), 0, "{}", a.issues());
    assert!(!a.line_broken(id), "redrawing deleted piece must mend empty-path broken line");
    assert!(!a.w.net.line_path(id).is_empty());
    assert!(a.w.net.line_breaks(id).is_empty(), "{:?}", a.w.net.line_breaks(id));

    // 2) On a 3-station line broken by deleting an end piece, removing the unreachable station mends it.
    let scenes::Straight { mut a, stations } = scenes::straight(1, 6000.0, &[(800.0, "W"), (3000.0, "M"), (5200.0, "E")]);
    let id = a.new_line_id();
    assert_eq!(a.set_line_with_trains(id, &stations, 6, 4, 2, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
    let piece = scenes::piece_near(&a, 2000.0, 0.0);
    let parts: &[u32] = if a.w.net.pick_cuts(piece).is_empty() { &[] } else { &[1] };
    assert_eq!(a.delete_parts(&[piece], parts, &[]), 0, "{}", a.issues());
    assert!(a.line_broken(id));
    assert!(a.w.net.line_path(id).is_empty());
    assert_eq!(a.w.net.back_run(id), Some((vec![stations[2], stations[1], stations[0]], vec![])));

    assert_eq!(a.remove_station(stations[0]), 0, "{}", a.issues());
    assert!(!a.line_broken(id), "removing unreachable station must mend empty-path broken line");
    assert!(!a.w.net.line_path(id).is_empty());
    assert!(a.w.net.line_breaks(id).is_empty(), "{:?}", a.w.net.line_breaks(id));
}

#[test]
fn t7190_circle_loop_reroutes_partway_when_piece_deleted() {
    use crate::track::net::LoopKind;
    use crate::track::world::Op;

    let (w, n, e) = crate::track::tests::single_triangle();
    let mut a = api();
    a.w = w;
    let l = crate::track::tests::line(&mut a.w, &[n[0], n[1], n[2], n[0]], [8.0, 4.0, 2.0]);
    let mut d = a.w.net.line_data(l).unwrap();
    d.exact = true;
    d.one_way = true;
    d.loop_kind = LoopKind::Circle;
    d.circuit.update_runs(&a.w.net, |runs| runs[1].clear());
    d.back = None;
    a.w.apply(Op::Line { id: l, data: Some(d) }).unwrap();
    assert!(!a.line_broken(l));
    assert_eq!(a.w.net.partway(&[a.w.net.line_path(l)], 0), 0);

    // Deleting the leg opposite n[0] keeps n[0] a through station for Circle mode while leaving only a
    // partway-reversing route; `gone_entry` in CycleInput::of must disable `no_partway` in the delete edit.
    assert_eq!(a.delete_parts(&[e[1]], &[], &[]), 0, "{}", a.issues());
    assert!(!a.line_broken(l), "hand-set Circle loop should reroute partway when a leg is deleted");
    assert!(a.w.net.partway(&[a.w.net.line_path(l)], 0) > 0);
    assert!(a.w.net.line_breaks(l).is_empty(), "{:?}", a.w.net.line_breaks(l));
}

#[test]
fn t7195_broken_line_counts_at_no_junction_while_owed() {
    use crate::track::wasm::test_util::{at_node, ends, free, node_near, scenes};

    const HOURS: [f64; 5] = [4.0, 6.0, 4.0, 6.0, 4.0];

    // 1. Delete an outer piece on the Main leg so all three junction pieces stay live while line M breaks.
    {
        let mut s = scenes::y_junction();
        s.a.set_answer_first(false);
        let east_end = node_near(&s.a, 5000.0, 0.0);
        assert_eq!(s.a.add_route(&ends(at_node(&s.a, east_end), free(7500.0, 0.0)), &[], 2, false), 0, "{}", s.a.issues());
        let outer = scenes::piece_near(&s.a, 6000.0, 0.0);
        assert_ne!(outer, s.main_piece, "outer piece must be distinct from main_piece");
        assert_eq!(
            s.a.add_station_as(3, outer, 6800.0, 0.0, 120, "Far".into(), scenes::TEMPLATE_SIDE, 2, 6800.0, 0.0),
            0,
            "{}",
            s.a.issues()
        );
        let far = scenes::station_named(&s.a, "Far");
        assert_eq!(s.a.toggle_stop(s.main_line, far), 0, "{}", s.a.issues());
        s.a.construct_all();
        assert!(!s.a.owes(), "setup starts settled");
        assert!(!s.a.line_broken(s.main_line));
        assert!(!s.a.line_broken(s.branch_line));

        let before_node = s.a.nodes_info_of(&[s.junction]);
        assert_ne!((before_node[6] as u32) & 2, 0, "junction must have crosses bit set before delete");

        s.a.set_answer_first(true);
        assert_eq!(s.a.delete_parts(&[outer], &[], &[]), 0, "{}", s.a.issues());
        assert!(s.a.owes(), "delete leaves service work owed");
        assert!(s.a.line_broken(s.main_line), "deleting outer piece breaks line M");
        assert!(!s.a.line_broken(s.branch_line), "line B stays unbroken");
        assert!(s.a.w.net.edge_ok(s.trunk_piece) && s.a.w.net.edge_ok(s.main_piece) && s.a.w.net.edge_ok(s.branch_piece));

        let owed_node = s.a.nodes_info_of(&[s.junction]);
        assert_eq!((owed_node[6] as u32) & 2, 0, "crosses bit must clear while owed after delete");
        let owed_conflicts = s.a.guard_conflicts();
        assert_eq!(s.a.kept_check(&HOURS), "", "kept_check must be clean while owed after delete");

        // Undoing the breaking delete while owed restores the line and its junction crossing.
        assert_eq!(s.a.undo(), 0, "{}", s.a.issues());
        assert!(!s.a.line_broken(s.main_line), "undo restores line M");
        let undone_node = s.a.nodes_info_of(&[s.junction]);
        assert_ne!((undone_node[6] as u32) & 2, 0, "crosses bit must return after undo while owed");
        assert_eq!(s.a.kept_check(&HOURS), "", "kept_check must be clean after undo");

        let outer = scenes::piece_near(&s.a, 6000.0, 0.0);
        assert_eq!(s.a.delete_parts(&[outer], &[], &[]), 0, "{}", s.a.issues());
        assert!(s.a.owes(), "re-delete leaves service work owed");
        let owed_node_2 = s.a.nodes_info_of(&[s.junction]);
        let owed_conflicts_2 = s.a.guard_conflicts();
        assert_eq!(owed_node_2, owed_node);
        assert_eq!(owed_conflicts_2, owed_conflicts);

        assert!(s.a.settle_owed(), "settle_owed processes the owed work");
        let settled_node = s.a.nodes_info_of(&[s.junction]);
        assert_eq!(owed_node_2, settled_node, "junction node row while owed must equal settled row");
        let settled_conflicts = s.a.guard_conflicts();
        assert_eq!(owed_conflicts_2, settled_conflicts, "guard_conflicts while owed must equal settled");
    }

    // 2. Routeless stop click on line B (isolated station) breaks B while leaving all junction pieces live.
    {
        let mut s = scenes::y_junction();
        s.a.set_answer_first(false);
        assert_eq!(s.a.add_route(&ends(free(0.0, -1500.0), free(1500.0, -1500.0)), &[], 2, false), 0, "{}", s.a.issues());
        let iso_e = scenes::piece_near(&s.a, 300.0, -1500.0);
        assert_eq!(
            s.a.add_station_as(3, iso_e, 300.0, -1500.0, 120, "IsoA".into(), scenes::TEMPLATE_SIDE, 2, 300.0, -1500.0),
            0,
            "{}",
            s.a.issues()
        );
        let iso_a = scenes::station_named(&s.a, "IsoA");
        s.a.construct_all();
        assert!(!s.a.owes(), "setup starts settled");
        assert!(!s.a.line_broken(s.main_line));
        assert!(!s.a.line_broken(s.branch_line));

        let before_node = s.a.nodes_info_of(&[s.junction]);
        assert_ne!((before_node[6] as u32) & 2, 0, "junction must have crosses bit set before stop click");

        s.a.set_answer_first(true);
        assert_eq!(s.a.toggle_stop(s.branch_line, iso_a), 0, "{}", s.a.issues());
        assert!(s.a.owes(), "stop click leaves service work owed");
        assert!(s.a.line_broken(s.branch_line), "routeless stop click breaks line B");
        assert!(!s.a.line_broken(s.main_line), "line M stays unbroken");

        let owed_node = s.a.nodes_info_of(&[s.junction]);
        assert_eq!((owed_node[6] as u32) & 2, 0, "crosses bit must clear while owed after stop click");
        let owed_conflicts = s.a.guard_conflicts();
        assert_eq!(s.a.kept_check(&HOURS), "", "kept_check must be clean while owed after stop click");

        assert!(s.a.settle_owed(), "settle_owed processes the owed work");
        let settled_node = s.a.nodes_info_of(&[s.junction]);
        assert_eq!(owed_node, settled_node, "junction node row while owed must equal settled row");
        let settled_conflicts = s.a.guard_conflicts();
        assert_eq!(owed_conflicts, settled_conflicts, "guard_conflicts while owed must equal settled");
    }
}

#[test]
fn t7260_delete_past_platform_across_joint() {
    use crate::track::wasm::test_util::{at_node, ends, node_near, scenes::{piece_between, TEMPLATE_SIDE}};
    use crate::track::wasm::stations::TEMPLATE_SINGLE;
    for left in [false, true] {
        let mut a = api();
        assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(1000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
        let j = node_near(&a, 1000.0, 0.0);
        assert_eq!(a.add_route(&ends(at_node(&a, j), free(2000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
        let west = piece_between(&a, node_near(&a, 0.0, 0.0), j);
        let east = piece_between(&a, j, node_near(&a, 2000.0, 0.0));
        let (home, target, x) = if left { (east, west, 1097.2) } else { (west, east, 902.8) };
        assert_eq!(a.add_station_as(3, home, x, 0.0, 200, "Across".into(), TEMPLATE_SIDE, 2, x, 0.0), 0, "{}", a.issues());
        let len = a.w.net.edge_len[target as usize];
        let spans = a.removal_spans(&[target], &[], &[], true);
        let (lo, hi) = if left { (0.0, len - 7.0) } else { (7.0, len) };
        assert_eq!(spans, vec![target as f64, lo, hi]);
        assert_eq!(a.delete_parts(&[target], &[], &[]), 0, "{}", a.issues());
        let kept: f64 = live_edges(&a).into_iter().filter(|&e| e != home).map(|e| a.w.net.edge_len[e as usize]).sum();
        assert!((kept - (len - (hi - lo))).abs() < 1e-5, "kept {kept}");
    }

    // T-7762: parts are cut at planned branches as well as stations, so a click past both names the part under it.
    let scene = |template: u8, platforms: u8| {
        let mut a = api();
        assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(1000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
        let e = live_edges(&a)[0];
        assert_eq!(a.add_station_as(3, e, 500.0, 0.0, 200, "Mid".into(), template, platforms, 500.0, 4.0), 0, "{}", a.issues());
        a.construct_all();
        assert_eq!(a.add_route(&ends([2.0, e as f64, 200.0, 0.0, 0.0], free(700.0, 450.0)), &[], 2, false), 0, "{}", a.issues());
        assert_eq!(a.w.net.edge_recs[e as usize].blueprint_nodes().len(), 1, "the branch is planned on the whole piece");
        (a, e)
    };

    let (mut a, e) = scene(TEMPLATE_SIDE, 2);
    let k = a.part_at(e, 700.0, 0.0);
    let spans = a.removal_spans(&[e], &[k], &[], true);
    assert_eq!(spans.len(), 3, "{}", a.issues());
    assert!(spans[1] > 500.0 && spans[1] < 700.0 && spans[2] == a.w.net.edge_len[e as usize], "{spans:?}");
    for slot in 0..2 {
        assert_eq!(a.track_parts_at(e, slot, 700.0, 0.0), vec![k], "both tracks have a platform");
    }
    // T-7779: the planned branch then cuts what stays, and the half takes the number the deleted part had. Nothing moved (I3).
    assert_eq!((a.part_at(e, 100.0, 0.0), a.part_at(e, 300.0, 0.0), k), (0, 1, 2));
    for part in [k, 0, 1] {
        let (mut a, e) = scene(TEMPLATE_SIDE, 2);
        assert_eq!(a.delete_parts(&[e], &[part], &[]), 0, "{}", a.issues());
    }

    // One platform: the track without it goes on past the station, up to the branch.
    let (a, e) = scene(TEMPLATE_SINGLE, 1);
    let mut parts = [0, 1].map(|slot| a.track_parts_at(e, slot, 700.0, 0.0));
    parts.sort_unstable();
    assert_eq!(parts, [vec![1, 2], vec![2]]);
}

#[test]
fn t7260_staggered_slot_cuts_keep_both_platforms() {
    use crate::track::wasm::test_util::ends;
    let mut a = api();
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(1000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    let e = live_edges(&a)[0];
    let len = a.w.net.edge_len[e as usize];
    // Feed the two slots directly because station placement can join nearby platforms.
    let rems = [vec![(0.0, 396.0), (604.0, len)], vec![(0.0, 401.0), (609.0, len)]];
    assert_eq!(crate::track::wasm::links::removal_bounds(&a.w.net, e, &rems, &[], len), vec![0.0, 396.0, 609.0, len]);

    // The first slot stops at 396. Spacing the second slot's start moves it from 401 to 403, inside the box.
    let rems = [vec![(0.0, 396.0)], vec![(401.0, len)]];
    let no_cut = [(402.0, 510.0)];
    assert_eq!(crate::track::wasm::links::removal_bounds(&a.w.net, e, &rems, &no_cut, len), vec![0.0, 396.0, 510.0, len]);
}

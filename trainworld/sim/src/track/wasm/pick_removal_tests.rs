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

    // T-8494: a piece with every track asked for goes whole beside another piece's single track, in one edit.
    assert_eq!(s.a.undo(), 0, "{}", s.a.issues());
    let other = *live_edges(&s.a).iter().find(|&&e| e != s.main).unwrap();
    let before: Vec<_> = live_edges(&s.a).iter().map(|&e| (e, s.a.w.net.edge_recs[e as usize].n())).collect();
    assert_ne!(s.a.delete_pick(&[s.main; 5], &[0, 1, 2, 3, 0], &[]), 0, "a track asked for twice is refused");
    let edges = [s.main, s.main, s.main, s.main, other];
    assert_eq!(s.a.delete_pick(&edges, &[0, 1, 2, 3, 0], &[]), 0, "{}", s.a.issues());
    assert!(!s.a.w.net.edge_ok(s.main), "the whole piece is gone");
    assert!(live_edges(&s.a).iter().any(|&e| s.a.w.net.edge_recs[e as usize].n() == 3), "the other lost one track");
    assert_eq!(s.a.undo(), 0, "{}", s.a.issues());
    let after: Vec<_> = live_edges(&s.a).iter().map(|&e| (e, s.a.w.net.edge_recs[e as usize].n())).collect();
    assert_eq!(after, before, "one undo puts both back");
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
    assert_eq!(a.set_line_with_trains(id, &stations, 6, 4, 2, 0, 0, "L".into()), 0, "{}", a.issues());
    assert!(!a.line_broken(id));
    let orig_path = a.w.net.line_path(id).to_vec();
    let orig_back = a.w.net.line_back[id as usize].clone();
    assert!(!orig_path.is_empty());

    let piece = edge_at(&a, 2000.0);
    assert_eq!(a.delete_parts(&[piece], &[], &[]), 0, "{}", a.issues());
    assert!(a.line_broken(id), "line should be broken after deleting its track");
    assert!(a.w.net.line_path(id).is_empty(), "broken line path must be cleared");
    assert_eq!((a.w.net.back_path(id), a.w.net.back_rows(id)), (Some(vec![]), vec![stations[1], stations[0]]));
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
    assert_eq!(a.set_line_with_trains(id, &stations, 6, 4, 2, 0, 0, "L".into()), 0, "{}", a.issues());
    assert!(!a.line_broken(id));

    let p_m = edge_at(&a, 3000.0);
    assert_eq!(a.delete_pick(&[p_m], &[], &[]), 0, "{}", a.issues());
    assert!(a.w.net.station_data(stations[1]).is_none(), "middle station M removed with its piece");
    assert!(a.line_broken(id), "line should be broken after pick-deleting a chain with a station");
    assert!(a.w.net.line_path(id).is_empty(), "broken line path must be cleared");
    assert_eq!((a.w.net.back_path(id), a.w.net.back_rows(id)), (Some(vec![]), vec![stations[2], stations[0]]));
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
    assert_eq!(a.set_line_with_trains(id, &stations, 6, 4, 2, 0, 0, "L".into()), 0, "{}", a.issues());
    let mid_piece = scenes::piece_near(&a, 2000.0, 0.0);
    let parts: &[u32] = if a.w.net.pick_cuts(mid_piece).is_empty() { &[] } else { &[1] };
    assert_eq!(a.delete_parts(&[mid_piece], parts, &[]), 0, "{}", a.issues());
    assert!(a.line_broken(id));
    assert!(a.w.net.line_path(id).is_empty());
    assert_eq!((a.w.net.back_path(id), a.w.net.back_rows(id)), (Some(vec![]), vec![stations[1], stations[0]]));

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
    assert_eq!(a.set_line_with_trains(id, &stations, 6, 4, 2, 0, 0, "L".into()), 0, "{}", a.issues());
    let piece = scenes::piece_near(&a, 2000.0, 0.0);
    let parts: &[u32] = if a.w.net.pick_cuts(piece).is_empty() { &[] } else { &[1] };
    assert_eq!(a.delete_parts(&[piece], parts, &[]), 0, "{}", a.issues());
    assert!(a.line_broken(id));
    assert!(a.w.net.line_path(id).is_empty());
    assert_eq!((a.w.net.back_path(id), a.w.net.back_rows(id)), (Some(vec![]), vec![stations[2], stations[1], stations[0]]));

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
    use crate::track::wasm::delete_stretches::plane_frac;
    use crate::track::wasm::stations::TEMPLATE_SINGLE;
    use crate::track::wasm::TrackApi;
    use crate::track::wasm::test_util::{at_node, ends, node_near, scenes::{double_line, four_track, joint_station, piece_between, TEMPLATE_SIDE}};

    #[derive(Debug)]
    struct DecRow {
        slot: i32,
        from: f64,
        to: f64,
        station: Option<u32>,
        takes_platform: bool,
        part_lo: i32,
        part_hi: i32,
        metres: f64,
        spans: Vec<(f64, f64)>,
        why: String,
    }

    let decode = |buf: &[f64]| -> std::collections::HashMap<u32, Vec<DecRow>> {
        let mut map = std::collections::HashMap::new();
        let mut i = 0;
        while i < buf.len() {
            let edge = buf[i] as u32;
            let count = buf[i + 1] as usize;
            i += 2;
            let mut rows = Vec::with_capacity(count);
            for _ in 0..count {
                let slot = buf[i] as i32;
                let from = buf[i + 1];
                let to = buf[i + 2];
                let station = if buf[i + 3] < 0.0 { None } else { Some(buf[i + 3] as u32) };
                let takes_platform = buf[i + 4] != 0.0;
                let part_lo = buf[i + 5] as i32;
                let part_hi = buf[i + 6] as i32;
                let metres = buf[i + 7];
                let n_spans = buf[i + 8] as usize;
                i += 9;
                let mut spans = Vec::with_capacity(n_spans);
                for _ in 0..n_spans {
                    spans.push((buf[i], buf[i + 1]));
                    i += 2;
                }
                let why_len = buf[i] as usize;
                i += 1;
                let u16s: Vec<u16> = buf[i..i + why_len].iter().map(|&v| v as u16).collect();
                i += why_len;
                let why = String::from_utf16(&u16s).unwrap();
                rows.push(DecRow { slot, from, to, station, takes_platform, part_lo, part_hi, metres, spans, why });
            }
            map.insert(edge, rows);
        }
        map
    };

    fn row_at(rows: &[DecRow], slot: i32, frac: f64) -> &DecRow {
        rows.iter()
            .find(|r| r.slot == slot && frac >= r.from - 1e-9 && frac <= r.to + 1e-9)
            .unwrap_or_else(|| panic!("no row for slot {slot} at frac {frac} in {rows:?}"))
    }

    let check_stretches = |a: &mut TrackApi, label: &str| {
        let edges = live_edges(a);
        let decoded = decode(&a.delete_stretches(&edges));
        assert_eq!(decoded.len(), edges.len(), "{label}: every live edge gets stretches");
        for &e in &edges {
            let n = a.w.net.edge_recs[e as usize].n() as i32;
            let rows = &decoded[&e];
            let mut expected_slots = vec![-1];
            if n >= 2 {
                expected_slots.extend(0..n);
            }
            for &slot in &expected_slots {
                let srows: Vec<&DecRow> = rows.iter().filter(|r| r.slot == slot).collect();
                assert!(!srows.is_empty(), "{label}: edge {e} slot {slot} has no rows");
                assert_eq!(srows[0].from, 0.0, "{label}: edge {e} slot {slot} starts at 0");
                assert_eq!(srows.last().unwrap().to, 1.0, "{label}: edge {e} slot {slot} ends at 1");
                for w in srows.windows(2) {
                    assert!((w[0].to - w[1].from).abs() < 1e-9, "{label}: edge {e} slot {slot} gap {:?} -> {:?}", w[0], w[1]);
                }
                for r in &srows {
                    assert!(r.to > r.from - 1e-9, "{label}: edge {e} slot {slot} empty row {r:?}");
                    let parts: Vec<u32> = if r.part_lo < 0 { vec![] } else { (r.part_lo as u32..=r.part_hi as u32).collect() };
                    let assert_matches = |net: &crate::track::net::Network, planned: &[f64], issues: &str, tag: &str| {
                        if planned.is_empty() {
                            assert!(r.spans.is_empty(), "{label} ({tag}): edge {e} slot {slot} row {r:?} expected refusal {issues}");
                            assert_eq!(r.metres, 0.0, "{label} ({tag}): edge {e} slot {slot} refused metres");
                            assert_eq!(r.why, issues, "{label} ({tag}): edge {e} slot {slot} refusal kind");
                        } else {
                            assert!(r.why.is_empty(), "{label} ({tag}): edge {e} slot {slot} unexpected refusal {}", r.why);
                            let mut exp_spans = vec![];
                            let mut exp_m = 0.0;
                            for ch in planned.chunks_exact(3) {
                                assert_eq!(ch[0] as u32, e, "{label} ({tag}): span on unexpected edge");
                                exp_m += ch[2] - ch[1];
                                exp_spans.push((plane_frac(net, e, ch[1]), plane_frac(net, e, ch[2])));
                            }
                            assert!((r.metres - exp_m).abs() < 1e-5, "{label} ({tag}): edge {e} slot {slot} metres {} vs {exp_m}", r.metres);
                            assert_eq!(r.spans.len(), exp_spans.len(), "{label} ({tag}): edge {e} slot {slot} spans {:?} vs {:?}", r.spans, exp_spans);
                            for (&(a0, a1), &(b0, b1)) in r.spans.iter().zip(&exp_spans) {
                                assert!((a0 - b0).abs() < 1e-9 && (a1 - b1).abs() < 1e-9, "{label} ({tag}): edge {e} slot {slot} span ({a0},{a1}) vs ({b0},{b1})");
                            }
                        }
                    };
                    if slot < 0 {
                        let planned = a.removal_spans(&vec![e; parts.len().max(1)], &parts, &[], true);
                        let issues = a.issue_kinds();
                        assert_matches(&a.w.net, &planned, &issues, "all");
                    } else {
                        let rep = parts.len().max(1);
                        let es = vec![e; rep];
                        let ss = vec![slot as u8; rep];
                        let at = if r.takes_platform { r.station.unwrap_or(u32::MAX) } else { u32::MAX };
                        let planned = a.station_track_removal_spans(&es, &ss, &parts, at);
                        let issues = a.issue_kinds();
                        assert_matches(&a.w.net, &planned, &issues, "row_at");
                        // Also call with `r.station` unconditionally so a wrongly false `takes_platform` is caught.
                        if let Some(st) = r.station {
                            let planned_st = a.station_track_removal_spans(&es, &ss, &parts, st);
                            let issues_st = a.issue_kinds();
                            assert_matches(&a.w.net, &planned_st, &issues_st, "with_station");
                        }
                    }
                }
            }
        }
        decoded
    };

    for left in [false, true] {
        let mut a = api();
        assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(1000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
        let j = node_near(&a, 1000.0, 0.0);
        assert_eq!(a.add_route(&ends(at_node(&a, j), free(2000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
        let west = piece_between(&a, node_near(&a, 0.0, 0.0), j);
        let east = piece_between(&a, j, node_near(&a, 2000.0, 0.0));
        let (home, target, x) = if left { (east, west, 1097.2) } else { (west, east, 902.8) };
        assert_eq!(a.add_station_as(3, home, x, 0.0, 200, "Across".into(), TEMPLATE_SIDE, 2, x, 0.0), 0, "{}", a.issues());
        let dec = check_stretches(&mut a, if left { "across_left" } else { "across_right" });
        let len = a.w.net.edge_len[target as usize];
        let station = a.w.net.anchors_by_record(home)[0].0;
        // The platform crosses the joint by 2.8 m. Its 6.8 m keep moves to the first legal cut at 7 m.
        for d in [1.0, 6.9] {
            let frac = plane_frac(&a.w.net, target, if left { len - d } else { d });
            for slot in [-1, 0, 1] {
                let r = row_at(&dec[&target], slot, frac);
                assert_eq!(r.station, Some(station));
                assert!(!r.takes_platform, "past the joint the pick is the station");
            }
        }
        let spans = a.removal_spans(&[target], &[], &[], true);
        let (lo, hi) = if left { (0.0, len - 7.0) } else { (7.0, len) };
        assert_eq!(spans, vec![target as f64, lo, hi]);
        assert_eq!(a.delete_parts(&[target], &[], &[]), 0, "{}", a.issues());
        let kept: f64 = live_edges(&a).into_iter().filter(|&e| e != home).map(|e| a.w.net.edge_len[e as usize]).sum();
        assert!((kept - (len - (hi - lo))).abs() < 1e-5, "kept {kept}");
        let stub = live_edges(&a).into_iter().find(|&e| e != home).unwrap();
        let dec = check_stretches(&mut a, "platform_stub");
        let r = row_at(&dec[&stub], -1, 0.5);
        assert_eq!((r.station, r.takes_platform, r.why.as_str()), (Some(station), false, "StationTrack"));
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
    let dec = check_stretches(&mut a, "branch_two_platforms");
    let rows = &dec[&e];
    let f700 = plane_frac(&a.w.net, e, 700.0);
    let r_all = row_at(rows, -1, f700);
    let k = r_all.part_lo as u32;
    assert_eq!((r_all.part_lo, r_all.part_hi), (k as i32, k as i32));
    let spans = a.removal_spans(&[e], &[k], &[], true);
    assert_eq!(spans.len(), 3, "{}", a.issues());
    assert!(spans[1] > 500.0 && spans[1] < 700.0 && spans[2] == a.w.net.edge_len[e as usize], "{spans:?}");
    for slot in 0..2 {
        let r = row_at(rows, slot, f700);
        assert_eq!((r.part_lo as u32, r.part_hi as u32), (k, k), "both tracks have a platform");
        // One track through a multi-platform station takes its platform along and removes past the stub.
        let r_mid = row_at(rows, slot, plane_frac(&a.w.net, e, 480.0));
        assert!(r_mid.takes_platform && r_mid.station.is_some(), "slot {slot} takes platform through station");
        assert!(r_mid.metres > 700.0, "slot {slot} removes through station without keeping stub, got {}", r_mid.metres);
    }
    // T-7779: the planned branch then cuts what stays, and the half takes the number the deleted part had. Nothing moved (I3).
    assert_eq!(
        (
            row_at(rows, -1, plane_frac(&a.w.net, e, 100.0)).part_lo as u32,
            row_at(rows, -1, plane_frac(&a.w.net, e, 300.0)).part_lo as u32,
            k,
        ),
        (0, 1, 2)
    );
    for part in [k, 0, 1] {
        let (mut a, e) = scene(TEMPLATE_SIDE, 2);
        assert_eq!(a.delete_parts(&[e], &[part], &[]), 0, "{}", a.issues());
    }

    // One platform: the track without it goes on past the station, up to the branch.
    let (mut a, e) = scene(TEMPLATE_SINGLE, 1);
    let dec = check_stretches(&mut a, "branch_one_platform");
    let rows = &dec[&e];
    let f700 = plane_frac(&a.w.net, e, 700.0);
    let mut parts = [0, 1].map(|slot| {
        let r = row_at(rows, slot, f700);
        (r.part_lo as u32..=r.part_hi as u32).collect::<Vec<_>>()
    });
    parts.sort_unstable();
    assert_eq!(parts, [vec![1, 2], vec![2]]);

    let (mut a, e) = scene(TEMPLATE_SIDE, 2);
    assert_eq!(a.add_route(&ends([2.0, e as f64, 206.0, 0.0, 0.0], free(706.0, -450.0)), &[], 2, false), 0, "{}", a.issues());
    let dec = check_stretches(&mut a, "short_between_branches");
    for slot in [-1, 0, 1] {
        let r = row_at(&dec[&e], slot, plane_frac(&a.w.net, e, 203.0));
        assert_eq!((r.station, r.part_lo, r.part_hi), (None, 1, 2));
        assert!(r.metres > 190.0, "{r:?}");
    }

    let (mut a, e) = scene(TEMPLATE_SINGLE, 1);
    assert_eq!(a.add_route(&ends([2.0, e as f64, 206.0, 0.0, 0.0], free(706.0, -450.0)), &[], 2, false), 0, "{}", a.issues());
    let dec = check_stretches(&mut a, "short_before_one_platform");
    let rows = &dec[&e];
    let bare = (0..2).find(|&s| row_at(rows, s, 0.5).station.is_none()).unwrap();
    let r = row_at(rows, bare, plane_frac(&a.w.net, e, 203.0));
    assert_eq!((r.station, r.part_lo, r.part_hi), (None, 1, 3));
    assert_eq!(r.spans.last().unwrap().1, 1.0);

    let (mut a, e) = scene(TEMPLATE_SIDE, 2);
    assert_eq!(a.add_route(&ends([2.0, e as f64, 390.0, 0.0, 0.0], free(890.0, -450.0)), &[], 2, false), 0, "{}", a.issues());
    let dec = check_stretches(&mut a, "short_beside_station");
    let r = row_at(&dec[&e], -1, plane_frac(&a.w.net, e, 393.0));
    assert_eq!(r.station, Some(a.w.net.anchors_by_record(e)[0].0));

    check_stretches(&mut double_line().a, "double_line");
    check_stretches(&mut four_track().a, "four_track");
    let mut joint = joint_station();
    let dec = check_stretches(&mut joint.a, "joint_station");
    for (e, f) in [(joint.xm, 0.99), (joint.my, 0.01)] {
        assert_eq!(row_at(&dec[&e], -1, f).station, Some(joint.mid));
        let bare: Vec<_> = (0..3).map(|s| row_at(&dec[&e], s, f)).filter(|r| r.station.is_none()).collect();
        assert_eq!(bare.len(), 1);
        assert_eq!(bare[0].spans, vec![(0.0, 1.0)]);
    }

    // Long north-south piece at 50 deg N (Mercator): plane fractions match `net.project` and differ from `s / len`.
    let mut ns = TrackApi::new(0.0, 50.0, true);
    let (x0, y0) = ns.w.net.frame().from_lonlat(0.0, 50.0);
    let (x1, y1) = ns.w.net.frame().from_lonlat(0.0, 50.5);
    assert_eq!(ns.add_route(&ends(free(x0, y0), free(x1, y1)), &[], 2, false), 0, "{}", ns.issues());
    let e = live_edges(&ns)[0];
    let y_mid = 0.5 * (y0 + y1);
    assert_eq!(ns.add_station_as(3, e, x0, y_mid, 200, "NorthMid".into(), TEMPLATE_SIDE, 2, x0, y_mid), 0, "{}", ns.issues());
    let dec = check_stretches(&mut ns, "north_south_50n");
    let len = ns.w.net.edge_len[e as usize];
    let s_mid = ns.w.net.project(e, x0, y_mid).0;
    let pf_mid = plane_frac(&ns.w.net, e, s_mid);
    assert!((pf_mid - 0.5).abs() < 1e-6, "plane midpoint must map to fraction 0.5, got {pf_mid}");
    assert!((s_mid / len - 0.5).abs() > 5e-4, "ground fraction s/len must diverge from plane fraction on 55 km N-S piece");
    let rows = &dec[&e];
    let first_all = row_at(rows, -1, 0.1);
    assert_eq!(first_all.spans.len(), 1);
    let cut_s = ns.removal_spans(&[e], &[0], &[], true)[2];
    let cut_y = crate::track::geom::pos_at(ns.w.net.edge_pieces(e), cut_s).1;
    let exp_frac = (cut_y - y0) / (y1 - y0);
    assert!((first_all.spans[0].1 - exp_frac).abs() < 1e-6, "span end {} vs plane frac {exp_frac}", first_all.spans[0].1);
    assert!((first_all.spans[0].1 - cut_s / len).abs() > 5e-4, "span end must not be ground s/len");

    ramps_beside_platforms(&|a, label| {
        check_stretches(a, label);
    });
}

/// T-8208: track goes with the ramp that starts right at a station, and the station keeps its platform on level track.
/// `shown`: the stretches the delete tool shows are the ones that go.
fn ramps_beside_platforms(shown: &dyn Fn(&mut crate::track::wasm::TrackApi, &str)) {
    use crate::track::heights::LaidRamp;
    use crate::track::wasm::test_util::{at_node, ends, lay_piece, node_near, scenes::{piece_between, station_named, TEMPLATE_SIDE}};
    use crate::track::wasm::TrackApi;
    // A piece's only ramp, moved to where a test wants it.
    let set_ramp = |a: &mut TrackApi, e: u32, from: f64, to: f64| {
        let mut d = a.w.net.edge_data(e).unwrap();
        let [r] = d.ramps[..] else { panic!("one ramp: {:?}", d.ramps) };
        d.ramps = vec![LaidRamp::new(from, to, r.to)];
        let op = lay_piece(&a.w.net, e, d);
        a.w.apply(op).unwrap_or_else(|v| panic!("ramp {from} - {to}: {v:?}"));
    };
    let station = |a: &mut TrackApi, e: u32, x: f64, name: &str| {
        assert_eq!(a.add_station_as(3, e, x, 0.0, 200, name.into(), TEMPLATE_SIDE, 2, x, 0.0), 0, "{name}: {}", a.issues());
        let at = a.w.net.anchor_of(station_named(a, name)).unwrap();
        let mid = crate::track::geom::pos_at(a.w.net.edge_pieces(at.0), at.1).0;
        assert!(at.0 == e && (mid - x).abs() < 6e-4, "premise: {name} stands at {x}, not {mid}");
    };
    // Deletes piece `e`, its part `part` where given: what stays is level, holds each station's whole platform and `kept` m of track.
    let deletes = |a: &mut TrackApi, e: u32, part: &[u32], kept: f64, label: &str| {
        shown(a, label);
        let before = a.save();
        assert_eq!(a.delete_parts(&[e], part, &[]), 0, "{label}: {}", a.issues());
        let left = live_edges(a);
        let m: f64 = left.iter().map(|&e| a.w.net.edge_len[e as usize]).sum();
        assert!((m - kept).abs() < 0.02, "{label}: {m} m left, not {kept}");
        for &e in &left {
            let n = &a.w.net;
            assert!(n.laid_ramps(e).is_empty(), "{label}: a ramp stays");
            assert_eq!(n.node_level[n.edge_a[e as usize] as usize], n.node_level[n.edge_b[e as usize] as usize], "{label}: level");
        }
        for n in (0..a.w.net.node_count() as u32).filter(|&n| a.w.net.is_station(n)) {
            assert_eq!(a.w.net.platform_len(n), 200, "{label}");
            assert_eq!(a.w.net.platform_cover(n).iter().map(|c| c.piece).collect::<std::collections::BTreeSet<_>>().len(), 1, "{label}: on one piece");
        }
        assert_eq!(a.check_invariants_edit(), "", "{label}");
        assert_eq!(a.undo(), 0);
        assert!(a.save() == before, "{label}: undo");
    };
    let up = |x: f64| [0.0, 0.0, x, 0.0, 1.0];

    for gap in [0.001, 0.5, 1.5, 2.2, 3.9, 4.5] {
        for left in [false, true] {
            let mut a = api();
            // A ramp from the platform's end on, to the right or the left of a station at 1000 m.
            let route = if left { ends(up(0.0), free(2000.0, 0.0)) } else { ends(free(0.0, 0.0), up(2000.0)) };
            assert_eq!(a.add_route(&route, &[], 2, false), 0, "{}", a.issues());
            let e = live_edges(&a)[0];
            let (from, to) = if left { (600.0, 900.0 - gap) } else { (1100.0 + gap, 1400.0) };
            set_ramp(&mut a, e, if left { 100.0 } else { 1600.0 }, if left { 400.0 } else { 1900.0 });
            station(&mut a, e, 1000.0, "S");
            set_ramp(&mut a, e, from, to);
            let label = format!("ramp {gap} m past the platform, left {left}");
            deletes(&mut a, e, &[], 208.0, &label);
            deletes(&mut a, e, &[if left { 0 } else { 1 }], 1104.0, &label);
            // One track of the two: the ramp has to stay for the other.
            let before = a.save();
            assert_ne!(a.delete_station_track(&[e], &[0], &[if left { 0 } else { 1 }], u32::MAX), 0, "{label}");
            assert_eq!(a.issue_kinds(), "SplitRamp:Junction", "{label}");
            assert!(a.save() == before, "{label}");
        }
    }

    for gap in [2.0, 3.0, 4.0] {
        for left in [false, true] {
            let mut a = api();
            assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(1000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
            let (j, far) = (node_near(&a, if left { 0.0 } else { 1000.0 }, 0.0), if left { -1000.0 } else { 2000.0 });
            assert_eq!(a.add_route(&ends(at_node(&a, j), up(far)), &[], 2, false), 0, "{}", a.issues());
            let next = piece_between(&a, j, node_near(&a, far, 0.0));
            let home = live_edges(&a).into_iter().find(|&e| e != next).unwrap();
            assert_eq!(a.w.net.end_node(next, 0), j, "premise: the ramp starts at the joint");
            set_ramp(&mut a, next, 0.0, 300.0);
            station(&mut a, home, if left { 100.0 + gap } else { 900.0 - gap }, "S");
            deletes(&mut a, next, &[], 1000.0, &format!("a joint {gap} m past the platform, left {left}"));
        }
    }

    // A cut that lands on the start of a curve 1.5 m farther out.
    let mut a = api();
    let turn = [1500.0, 0.0, 600.0, 0.0];
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), [0.0, 0.0, 2500.0, 1000.0, 1.0]), &turn, 2, false), 0, "{}", a.issues());
    let e = live_edges(&a)[0];
    let curve = a.w.net.edge_pieces(e)[1].s0;
    let len = a.w.net.edge_len[e as usize];
    set_ramp(&mut a, e, len - 350.0, len - 50.0);
    station(&mut a, e, curve - 105.5, "S");
    set_ramp(&mut a, e, curve - 1.0, curve + 299.0);
    deletes(&mut a, e, &[1], curve, "a cut on the start of a curve");

    // A ramp wholly on track that stays keeps its place.
    let near = [LaidRamp::new(50.0, 103.5, crate::track::geom::Lv::of(1))];
    assert_eq!(crate::track::heights::off_cuts(&near, &[(104.0, 900.0)], 900.0), None);

    // One ramp from station to station, with a cut at both its ends.
    let mut a = api();
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), up(3000.0)), &[], 2, false), 0, "{}", a.issues());
    let e = live_edges(&a)[0];
    station(&mut a, e, 500.0, "A");
    station(&mut a, e, 2500.0, "B");
    set_ramp(&mut a, e, 600.5, 2399.5);
    deletes(&mut a, e, &[1], 1208.0, "between two stations");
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

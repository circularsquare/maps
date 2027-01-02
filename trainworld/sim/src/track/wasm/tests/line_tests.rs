use super::*;
use crate::track::wasm::test_util::{ends as route_ends, free, live, node_near, scenes, three_row_line, tool_station};

#[test]
fn copy_defaults_are_one_answered_edit() {
    let mut a = api();
    let ends: Vec<f64> = free(0.0, 0.0).iter().chain(free(6000.0, 0.0).iter()).copied().collect();
    assert_eq!(a.add_route(&ends, &[], 2, false), 0);
    let last = a.route_end();
    let edges = a.ground_edges();
    assert!(!edges.is_empty());
    assert_eq!(a.set_blueprint_off(&edges, &[], true), 0);
    assert!(a.ground_edges().is_empty());
    assert!(a.selection_ground(&edges, &[])[0] > 0.0);
    assert_eq!(a.blueprint_ground(), [0.0, 0.0]);
    assert_eq!(a.undo(), 0);
    assert_eq!(a.ground_edges(), edges);
    let ends = [a.nodes_info()[0] as u32, last];
    let stops = ends.map(|n| tool_station(&mut a, n, 200, "S"));
    let source = a.new_line_id();
    assert_eq!(a.set_line_with_trains(source, &stops, 0, 0, 0, 0, 0, "Line 1".into()), 0);
    assert_eq!(a.set_line_periods(source, 5), 0);
    assert_eq!(a.line_ground(source), a.blueprint_ground());
    assert_eq!(a.construct_all(), 0);
    assert!(a.ground_edges().is_empty());
    a.set_answer_first(true);
    let copy = a.new_line_id();
    let h = vec![900, 1200, 900, 1500, 1800];
    assert_eq!(a.copy_line(source, copy, "Line 2".into(), Some("2".into()), Some(h.clone()), Some(70)), 0);
    assert!(a.owes());
    assert_eq!(a.line_symbol(copy), "2");
    assert_eq!(a.line_row_headways(copy), h);
    assert_eq!(a.w.net.line_weekend[copy as usize].share, 70);
    assert_eq!(a.line_group(source), a.line_group(copy));
    assert_eq!(a.new_line_group(), 2);
    assert_eq!(a.next_line_name(None), "Line 3");
    a.settle_owed();
    assert!(a.line_row_trains(copy)[0] > 0);
    assert_eq!(a.undo(), 0);
    assert!(!a.line_exists(copy));
    assert_eq!(a.new_line_group(), 1);
    assert_eq!(a.redo(), 0);
    assert_eq!(a.line_row_headways(copy), h);
    assert_eq!(a.line_badges(&[source]), ["Line 2", "2"]);
    // T-7839: deleting a line dissolves an unnamed, unbulleted, top-level group left with one line.
    let g = a.line_group(source);
    assert_eq!(a.remove_line(copy), 0);
    assert_eq!(a.line_group(source), 0);
    assert_eq!(a.undo(), 0);
    assert_eq!(a.line_group(source), g);
    assert_eq!(a.line_group(copy), g);
    assert_eq!(a.set_line_group_name(g, "Main".into()), 0);
    assert_eq!(a.remove_line(copy), 0);
    assert_eq!(a.line_group(source), g);
    assert_eq!(a.undo(), 0);
    assert_eq!(a.undo(), 0);
    assert_eq!(a.set_line_group_look(g, String::new(), 0x112233), 0);
    assert_eq!(a.remove_line(copy), 0);
    assert_eq!(a.line_group(source), g);
    assert_eq!(a.undo(), 0);
    assert_eq!(a.undo(), 0);
    let outer = a.new_line_group();
    assert_eq!(a.set_group_members(&[], &[g], outer, 0), 0);
    assert_eq!(a.remove_line(copy), 0);
    assert_eq!(a.line_group(source), g);
    assert_eq!(a.line_group_outer(source), [outer]);
    assert_eq!(a.undo(), 0);
    assert_eq!(a.undo(), 0);
    let copy2 = a.new_line_id();
    assert_eq!(a.copy_line(source, copy2, "Line 3".into(), None, None, None), 0);
    assert_eq!(a.remove_line(copy2), 0);
    assert_eq!(a.line_group(source), g);
    assert_eq!(a.line_group(copy), g);
    // Outermost unnamed group G holds source directly and nested H holding copy alone:
    // deleting copy ends H and dissolves G; one undo restores G, H, and copy.
    let sub = a.new_line_group();
    assert_eq!(a.set_group_members(&[copy], &[], sub, g), 0);
    assert_eq!(a.remove_line(copy), 0);
    assert_eq!(a.line_group(source), 0);
    assert_eq!(a.undo(), 0);
    assert_eq!(a.line_group(source), g);
    assert_eq!(a.line_group(copy), sub);
    assert_eq!(a.line_group_outer(copy), [g]);

    // T-8203: a tram line without a tram stop, copied and pasted, is one still
    let (mut a, st) = super::tram_tests::tram_between_rail();
    let source = a.new_line_id();
    assert_eq!(a.set_line_with_trains(source, &st, 2, 1, 0, 0, 0, "Tram".into()), 0, "{}", a.issues());
    assert_eq!(a.take_stop(source, st[1]), 0, "{}", a.issues());
    let copy = a.new_line_id();
    assert_eq!(a.copy_line(source, copy, "Copy".into(), None, None, None), 0, "{}", a.issues());
    let clip = a.clip(&live(&a), &st);
    let mut b = api();
    b.set_cash(1e6);
    assert_eq!(b.paste(&clip, crate::track::save::LEVEL), 0, "{}", b.issues());
    for (x, l) in [(&a, source), (&a, copy), (&b, 0), (&b, 1)] {
        assert!(x.line_tram(l) && x.line_stops(l).len() == 2 && !x.w.net.line_path(l).is_empty(), "{}", x.w.net.line_name[l as usize]);
    }

    // T-8731: a built piece with two planned branches, and a line over the far one. The copy is all planned, so a
    // copied branch leaves a real junction and one not copied leaves nothing.
    let scenes::Straight { mut a, stations } = scenes::straight(1, 3000.0, &[(300.0, "W")]);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let host = scenes::piece_near(&a, 1000.0, 0.0);
    let main = live(&a);
    let branches: Vec<u32> = [1000.0, 2000.0].into_iter().map(|x| {
        let before = live(&a);
        let at = scenes::piece_near(&a, x, 0.0) as f64;
        let route = route_ends([2.0, at, x, 0.0, 0.0], free(x + 600.0, 600.0));
        assert_eq!(a.add_route(&route, &[], 1, false), 0, "{}", a.issues());
        *live(&a).iter().find(|e| !before.contains(e)).expect("the branch is one piece")
    }).collect();
    assert_eq!(a.w.net.dedges.bp_hosts.len(), 2, "premise: the host stays whole");
    let end = node_near(&a, 2600.0, 600.0);
    let far = tool_station(&mut a, end, 200, "S");
    let line = a.new_line_id();
    assert_eq!(a.set_line_with_trains(line, &[stations[0], far], 2, 1, 0, 0, 0, "Branch".into()), 0, "{}", a.issues());
    let all = [stations[0], far];
    // the stations split pieces of their own: the straight's, and the far branch's end
    let far_end: Vec<u32> = live(&a).into_iter().filter(|e| !main.contains(e) && !branches.contains(e)).collect();
    let far_branch = [&far_end[..], &branches[1..]].concat();
    let (m, f) = (main.len(), far_branch.len());
    for (picked, pieces, lines) in [
        (vec![host], 1, 0),
        ([&main[..], &branches[..1]].concat(), m + 2, 0),
        ([&main[..], &far_branch].concat(), m + f + 1, 1),
        ([&main[..], &branches[..1], &far_branch].concat(), m + f + 3, 1),
    ] {
        let clip = a.clip(&picked, &all);
        let mut b = api();
        b.set_cash(1e9);
        assert_eq!(b.paste(&clip, crate::track::save::LEVEL), 0, "{picked:?} {}", b.issues());
        assert_eq!((live(&b).len(), b.w.net.dedges.bp_hosts.len()), (pieces, 0), "{picked:?}");
        assert_eq!(b.last_paste()[0] as usize, pieces, "{picked:?}: every new piece is named");
        let pasted: Vec<u32> = (0..b.w.net.line_count() as u32).filter(|&l| b.line_exists(l)).collect();
        assert_eq!(pasted.len(), lines, "{picked:?}");
        for l in pasted {
            assert!(!b.line_broken(l) && b.line_stops(l).len() == 2, "{picked:?}");
        }
    }

    // A built track widened but not constructed, a line on the held one: the copy carries no built-track marks, which
    // the reader of a clip takes for a newer build's.
    let mut a = api();
    a.set_cash(1e9);
    assert_eq!(a.add_route(&route_ends(free(0.0, 0.0), free(4000.0, 0.0)), &[], 1, false), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert_eq!(a.add_station(2, live(&a)[0], 2000.0, 0.0, 300, "Loop".into()), 0, "{}", a.issues());
    let loop_station = (0..a.w.net.node_count() as u32).find(|&n| a.w.net.node_ok(n) && a.w.net.is_station(n)).expect("the station");
    let main = a.w.net.anchor_of(loop_station).expect("it stands on the piece").0;
    assert!(a.w.net.edge_recs[main as usize].any_held(), "premise: the old track is held");
    let stops = [node_near(&a, 0.0, 0.0), node_near(&a, 4000.0, 0.0)].map(|n| tool_station(&mut a, n, 200, "End"));
    let line = a.new_line_id();
    assert_eq!(a.set_line_with_trains(line, &stops, 2, 1, 0, 0, 0, "Held".into()), 0, "{}", a.issues());
    let clip = a.clip(&live(&a), &stops);
    assert_eq!(TrackApi::clip_check(&clip, crate::track::save::LEVEL), 0);
    let mut b = api();
    b.set_cash(1e9);
    assert_eq!(b.paste(&clip, crate::track::save::LEVEL), 0, "{}", b.issues());
    assert!(b.line_exists(0) && !b.line_broken(0));

    // A clip's bundle is its own where it is pasted, though the game there has one of the same id.
    let beside = |y: f64| {
        let mut a = api();
        a.set_cash(1e9);
        a.set_route_tangent(true);
        assert_eq!(a.add_route(&route_ends(free(0.0, y), free(3000.0, y)), &[], 2, false), 0, "{}", a.issues());
        let local = live(&a)[0];
        a.set_route_beside(local, local);
        assert_eq!(a.add_route(&[0.0, 0.0, 200.0, y + 14.0, 0.0, 0.0, 0.0, 2800.0, y + 14.0, 0.0], &[], 2, false), 0, "{}", a.issues());
        a.set_route_beside(u32::MAX, u32::MAX);
        a
    };
    let ids = |a: &TrackApi, edges: &[u32]| edges.iter().map(|&e| a.w.net.edge_bundle[e as usize].id).collect::<std::collections::BTreeSet<_>>();
    let mut a = beside(0.0);
    let mut b = beside(2000.0);
    let there = live(&b);
    let clip = a.clip(&live(&a), &[]);
    assert_eq!(b.paste(&clip, crate::track::save::LEVEL), 0, "{}", b.issues());
    let pasted: Vec<u32> = live(&b).into_iter().filter(|e| !there.contains(e)).collect();
    let (old, new) = (ids(&b, &there), ids(&b, &pasted));
    assert!(old.len() == 1 && new.len() == 1 && old != new && !new.contains(&0), "{old:?} {new:?}");
}

#[test]
fn an_express_added_over_constructed_track_runs() {
    // T-849: five stations 10 km apart, an all-stops line constructed, then an express
    // calling at every other station over the same track
    let mut a = api();
    a.set_auto_crossovers(false);
    a.set_cash(1e6);
    a.set_route_hsr(true);
    a.set_design_speed(320.0);
    let mut nodes = vec![];
    for i in 0..4 {
        let from = if i == 0 { [0.0, 0.0, 0.0, 0.0, -1.0] } else { [1.0, nodes[i] as f64, 0.0, 0.0, 0.0] };
        let ends: Vec<f64> = from.iter().chain([0.0, 0.0, (i + 1) as f64 * 10_000.0, 0.0, -1.0].iter()).copied().collect();
        assert_eq!(a.add_route(&ends, &[], 2, false), 0, "{}", a.issues());
        if i == 0 {
            nodes.push(a.nodes_info()[0] as u32);
        }
        nodes.push(a.route_end());
    }
    let st: Vec<u32> = nodes.iter().enumerate().map(|(i, &n)| tool_station(&mut a, n, 400, &format!("S{i}"))).collect();
    let all = a.new_line_id();
    assert_eq!(a.set_line_with_trains(all, &st, 4, 3, 1, 0, 0, "All".into()), 0, "{}", a.issues());
    assert_eq!(a.set_line_type(all, TrainType::HighSpeed as u8), 0, "{}", a.issues());
    assert_eq!(a.set_line_cars(all, 10), 0, "{}", a.issues());
    assert_eq!(a.set_auto_headway(all, 900, 1200, 3600), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert!(a.w.svc.lines[all as usize].running);
    let ex = a.new_line_id();
    // as the app adds a line: no trains, then straight to headways (the edit API's setHeadway)
    assert_eq!(a.set_line_with_trains(ex, &[st[0], st[2], st[4]], 0, 0, 0, 0, 0, "Ex".into()), 0, "{}", a.issues());
    assert!(a.w.svc.lines[ex as usize].running, "over constructed track the line runs at once");
    assert_eq!(a.set_line_type(ex, TrainType::HighSpeed as u8), 0, "{}", a.issues());
    assert_eq!(a.set_line_cars(ex, 10), 0, "{}", a.issues());
    // (it turns where the all-stops line does, so takes its time, T-1965: a medium headway well
    // clear of a whole number of trains)
    assert_eq!(a.set_auto_headway(ex, 900, 1500, 0), 0, "{}", a.issues());
    let (trip, tph) = (slots_to_rows(a.w.svc.lines[ex as usize].round_trip), slots_to_rows(a.w.net.line_tph[ex as usize]));
    assert_eq!(slots_to_rows(a.w.svc.lines[ex as usize].trains), [auto_trains(trip[0], 900), auto_trains(trip[1], 1500), 0]);
    assert!(tph[0] > 3.9 && tph[1] > 2.3 && tph[2] == 0.0, "{tph:?}");
    // nothing to construct: refused, and the issue says so
    assert_eq!(a.construct_line(ex), 1);
    assert_eq!(a.issue_kinds(), "NothingToConstruct");
    assert_eq!(a.construct_all(), 1);
    assert_eq!(a.issue_kinds(), "NothingToConstruct");
    assert_eq!(slots_to_rows(a.w.net.line_tph[ex as usize]), tph);
}

#[test]
fn insert_stop_infill_ends_and_reduce_to_empty() {
    let mut a = api();
    let ends: Vec<f64> = free(0.0, 0.0).iter().chain(free(6000.0, 0.0).iter()).copied().collect();
    assert_eq!(a.add_route(&ends, &[], 2, false), 0);
    for x in [1000.0, 2000.0, 4000.0, 5000.0] {
        let edge = (0..a.w.net.edge_count() as u32).find(|&e| {
            let n = &a.w.net;
            n.edge_ok(e) && n.node_x[n.edge_a[e as usize] as usize] < x && n.node_x[n.edge_b[e as usize] as usize] > x
        }).unwrap();
        assert_eq!(a.add_station(2, edge, x, 0.0, 200, format!("S{x}")), 0, "{}", a.issues());
    }
    let station = |a: &TrackApi, x: f64| (0..a.w.net.node_count() as u32).find(|&n| a.w.net.platform_len(n) > 0 && a.w.net.node_x[n as usize] == x).unwrap();
    let (left, first, second, right) = (station(&a, 1000.0), station(&a, 2000.0), station(&a, 4000.0), station(&a, 5000.0));
    let id = a.new_line_id();
    assert_eq!(a.set_line_with_trains(id, &[first, right], 0, 0, 0, 0, 0, "Test".into()), 0);
    assert_eq!(a.add_stop(id, second), 0, "{}", a.issues());
    assert_eq!(a.line_stops(id), [first, second, right]);
    assert_eq!(a.undo(), 0);
    assert_eq!(a.add_stop(id, left), 0, "{}", a.issues());
    assert_eq!(a.line_stops(id), [left, first, right]);
    assert_eq!(a.set_stops(id, &[first, second]), 0);
    assert_eq!(a.add_stop(id, right), 0, "{}", a.issues());
    assert_eq!(a.line_stops(id), [first, second, right]);
    assert_eq!(a.undo(), 0);
    assert_ne!(a.add_stop(id, first), 0);
    assert_ne!(a.add_stop(id, u32::MAX), 0);
    assert_eq!(a.construct_all(), 0);
    assert_eq!(a.set_train_counts(id, 2, 1, 0), 0);
    let copy = a.new_line_id();
    assert_eq!(a.copy_line(id, copy, "Copy".into(), None, None, None), 0);
    a.settle_owed();
    assert_eq!(a.w.net.line_data(copy).unwrap().trains, Some([0, 0, 0]), "a copy starts with no trains (T-1161)");
    assert_eq!(slots_to_rows(a.w.svc.lines[copy as usize].trains), [0, 0, 0]);
    assert_eq!(slots_to_rows(a.w.svc.lines[id as usize].trains), [2, 1, 0], "the source keeps its trains");
    assert_eq!(a.set_auto_headway(id, 600, 900, 0), 0);
    let copy2 = a.new_line_id();
    assert_eq!(a.copy_line(id, copy2, "Copy 2".into(), None, None, None), 0);
    a.settle_owed();
    assert_eq!(a.line_auto(copy2), [0.0; 3], "a headway line's copy keeps headways, at none");
    assert_eq!(slots_to_rows(a.w.svc.lines[copy2 as usize].trains), [0, 0, 0]);
    assert_eq!(a.remove_line(copy2), 0);
    assert_eq!(a.clear_auto_headway(id), 0);
    assert_eq!(a.set_stops(id, &[first]), 0);
    a.settle_owed();
    assert_eq!(a.line_stops(copy), [first, second], "copy stops independent");
    assert!(!a.w.net.line_broken[id as usize]);
    assert!(!a.w.svc.lines[id as usize].running);
    assert_eq!(a.set_stops(id, &[]), 0);
    assert_eq!(a.add_stop(id, left), 0, "{}", a.issues());
    assert_eq!(a.line_stops(id), [left]);
    assert_eq!(a.undo(), 0);
    assert_eq!(a.undo(), 0);
    assert_eq!(a.line_stops(id), [first]);
    assert_eq!(a.redo(), 0);
    assert!(a.line_stops(id).is_empty());
    let loaded = super::super::super::world::TrackWorld::new(save::decode(&a.save()).unwrap());
    assert!(!loaded.svc.lines[0].running);
    assert!(loaded.net.line_stops(0).is_empty());
}

#[test]
fn render_segment_speeds_and_whole_line_fleet_charge() {
    let mut a = api();
    let ends: Vec<f64> = free(0.0, 0.0).iter().chain(free(1200.0, 600.0).iter()).copied().collect();
    assert_eq!(a.add_route(&ends, &[600.0, 0.0, 0.0, 0.0], 2, false), 0, "{}", a.issues());
    let edge = a.edges_info()[0] as u32;
    let pts = a.edge_render(edge);
    let speeds = a.edge_render_speeds(edge);
    assert_eq!(speeds.len(), pts.len() / 3 - 1);
    assert!(speeds.iter().any(|&s| s < V_TOP as f32 * 3.6 - 1.0), "curve speed present");
    assert!(speeds.iter().any(|&s| (s - V_TOP as f32 * 3.6).abs() < 0.01), "straight speed present");
    let nodes = a.nodes_info();
    let (n0, n1) = (nodes[0] as u32, nodes[10] as u32);
    let s0 = tool_station(&mut a, n0, 200, "West");
    let s1 = tool_station(&mut a, n1, 200, "East");
    let id = a.new_line_id();
    assert_ne!(a.set_line_with_trains(id, &[n0, n1], 2, 2, 1, 0, 0xd7263d, "Line".into()), 0);
    assert!(matches!(a.issues.as_slice(), [Issue::StopNotStation { line, node }] if *line == id && *node == n0), "{:?}", a.issues);
    assert_eq!(a.set_line_with_trains(id, &[s0, s1], 2, 2, 1, 0, 0xd7263d, "Line".into()), 0);
    assert_eq!(slots_to_rows(a.w.svc.lines[id as usize].trains), [2, 2, 1]);
    let before = a.save();
    let (cash_before, undo_before) = (a.cash(), a.can_undo());
    let quoted: f64 = a.blueprint_cost_items().chunks(7).map(|r| r[6]).sum();
    let repeated: f64 = a.blueprint_cost_items().chunks(7).map(|r| r[6]).sum();
    assert_eq!(quoted, repeated);
    assert_eq!(a.save(), before, "quoting leaves the count-scheduled save unchanged");
    assert_eq!((a.cash(), a.can_undo()), (cash_before, undo_before));
    assert_eq!(a.construct_all(), 0);
    assert!((a.last_charge() - quoted).abs() < 0.000001);
    let cars = a.w.svc.lines[id as usize].cars;
    assert_eq!(a.fleet(), 2 * cars);
    let cash = a.cash();
    assert_eq!(a.set_train_counts(id, 3, 2, 0), 0);
    assert!((cash - a.cash() - cars as f64 * CAR_PRICE).abs() < 0.000001);
    assert_eq!(slots_to_rows(a.w.svc.lines[id as usize].trains), [3, 2, 0]);
    let snapshot = a.save();
    let mut b = api();
    assert!(b.load(&snapshot));
    assert_eq!(slots_to_rows(b.w.svc.lines[0].trains), [3, 2, 0]);
}

#[test]
fn mixed_hours_none_low_reads_zero_trains_and_tph() {
    let mut a = api();
    let ends: Vec<f64> = free(0.0, 0.0).iter().chain(free(5000.0, 0.0).iter()).copied().collect();
    assert_eq!(a.add_route(&ends, &[2500.0, 0.0, 0.0, 0.0], 2, false), 0, "{}", a.issues());
    let nodes = a.nodes_info();
    let (n0, n1) = (nodes[0] as u32, nodes[10] as u32);
    let s0 = tool_station(&mut a, n0, 200, "West");
    let s1 = tool_station(&mut a, n1, 200, "East");
    let id = a.new_line_id();
    assert_eq!(a.set_line_with_trains(id, &[s0, s1], 4, 4, 0, 0, 0xd7263d, "Line".into()), 0);
    assert_eq!(a.construct_all(), 0);
    assert_eq!(a.set_auto_headway(id, 360, 360, 0), 0);
    // High 5-20, Medium 20-24, Low 0-5 -> night slot (0-6) mixes 1h High + 5h Low
    assert_eq!(a.set_game_hours(vec![5, 10, 16, 20, 24]), 0);
    let info = a.lines_info();
    assert_eq!(info[15], 0.0, "low weekday trains must be 0, not mixed-slot max");
    assert_eq!(info[7], 0.0, "low weekday tph must be 0, not mixed-slot blend");
    assert!(info[13] > 0.0 && info[5] > 0.0, "high weekday still runs");
    // Custom weekend with 0 trains in low
    let hi = info[13] as u32;
    assert_eq!(a.set_line_row_weekend(id, vec![hi.saturating_sub(1).max(1), hi.saturating_sub(1).max(1), 0], vec![360, 360, 0]), 0);
    let wk = a.line_weekend(id);
    assert_eq!(wk[4], 0.0, "weekend low trains must be 0");
    let rest = a.line_tph_rest(id);
    assert_eq!(rest[2], 0.0, "weekend low tph must be 0, not mixed-slot blend");
    assert!(rest[0] > 0.0 && rest[1] > 0.0, "weekend high/medium still run");
}

#[test]
fn t6267_row_setters_match_three_level_on_three_rows() {
    // the row setters (`a`) and the three-level ones (`b`) on twin worlds: the same line data after each edit, and one
    // undo takes each back to the same state
    let ((mut a, id), (mut b, _)) = (three_row_line(), three_row_line());
    let data = |w: &TrackApi| w.w.net.line_data(id).unwrap();
    let same = |a: &mut TrackApi, b: &mut TrackApi, ra: u32, rb: u32, what: &str| {
        assert_eq!((ra, rb), (0, 0), "{what}: {} / {}", a.issues(), b.issues());
        assert_eq!(data(a), data(b), "{what}");
        let before = data(a);
        assert_eq!((a.undo(), b.undo()), (0, 0), "{what}: undo");
        assert_eq!(data(a), data(b), "{what}: undone");
        assert_eq!((a.redo(), b.redo()), (0, 0), "{what}: redo");
        assert_eq!(data(a), before, "{what}: redone");
    };
    let (ra, rb) = (a.set_line_row_trains(id, vec![5, 3, 2]), b.set_train_counts(id, 5, 3, 2));
    same(&mut a, &mut b, ra, rb, "trains");
    let [ra, rb] = [&mut a, &mut b].map(|api| api.set_line_row_weekend(id, vec![3, 2, 1], vec![]));
    same(&mut a, &mut b, ra, rb, "weekend counts");
    let (ra, rb) = (a.set_line_row_headways(id, vec![600, 900, 1800]), b.set_auto_headway(id, 600, 900, 1800));
    same(&mut a, &mut b, ra, rb, "headways");
    let [ra, rb] = [&mut a, &mut b].map(|api| api.set_line_row_weekend(id, vec![2, 2, 1], vec![900, 0, 3600]));
    same(&mut a, &mut b, ra, rb, "weekend headways");
    let (ra, rb) = (a.set_line_row_trains(id, vec![6, 3, 1]), b.set_train_counts(id, 6, 3, 1));
    same(&mut a, &mut b, ra, rb, "trains on a headway line");
    // `line_rows` reads what `lines_info` does for every row
    let (info, rows) = (a.lines_info(), a.line_rows(id));
    assert_eq!(rows.len(), 3 * schedule::ROW_FIGS_STRIDE);
    for (r, f) in rows.chunks(schedule::ROW_FIGS_STRIDE).enumerate() {
        assert!((f[0] - info[10 + r]).abs() < 1e-6, "row {r} round trip {} vs {}", f[0], info[10 + r]);
        assert_eq!(f[1], info[13 + r], "row {r} trains");
        assert!((f[3] - info[5 + r]).abs() < 1e-4, "row {r} trains an hour {} vs {}", f[3], info[5 + r]);
    }
}

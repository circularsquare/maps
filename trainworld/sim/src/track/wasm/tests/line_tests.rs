use super::*;

#[test]
fn an_express_added_over_constructed_track_runs() {
    // T-849: five stations 10 km apart, an all-stops line constructed, then an express
    // calling at every other station over the same track
    let mut a = api();
    a.set_auto_crossovers(false);
    a.set_cash(1e6);
    a.set_route_hsr(true);
    a.set_design_speed(320.0);
    let mut st = vec![];
    for i in 0..4 {
        let from = if i == 0 { [0.0, 0.0, 0.0, 0.0, -1.0] } else { [1.0, st[i] as f64, 0.0, 0.0, 0.0] };
        let ends: Vec<f64> = from.iter().chain([0.0, 0.0, (i + 1) as f64 * 10_000.0, 0.0, -1.0].iter()).copied().collect();
        assert_eq!(a.add_route(&ends, &[], 2, false), 0, "{}", a.issues());
        if i == 0 {
            st.push(a.nodes_info()[0] as u32);
        }
        st.push(a.route_end());
    }
    for (i, &n) in st.iter().enumerate() {
        assert_eq!(a.add_station(1, n, 0.0, 0.0, 400, format!("S{i}")), 0, "{}", a.issues());
    }
    let all = a.new_line_id();
    assert_eq!(a.set_line_with_trains(all, &st, 4, 3, 1, 30.0, 180.0, 0, 0, "All".into()), 0, "{}", a.issues());
    assert_eq!(a.set_line_fast(all, true), 0, "{}", a.issues());
    assert_eq!(a.set_line_cars(all, 10), 0, "{}", a.issues());
    assert_eq!(a.set_auto_headway(all, 900, 1200, 3600), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert!(a.w.svc.lines[all as usize].running);
    let ex = a.new_line_id();
    // as the app adds a line: no trains, then straight to headways (the edit API's setHeadway)
    assert_eq!(a.set_line_with_trains(ex, &[st[0], st[2], st[4]], 0, 0, 0, 30.0, 180.0, 0, 0, "Ex".into()), 0, "{}", a.issues());
    assert!(a.w.svc.lines[ex as usize].running, "over constructed track the line runs at once");
    assert_eq!(a.set_line_fast(ex, true), 0, "{}", a.issues());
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
fn draft_line_copy_symbol_save_and_undo() {
    let mut a = api();
    let id = a.new_line_id();
    let name = a.next_line_name();
    assert_eq!(name, "Line 1");
    assert_eq!(a.set_line_with_trains(id, &[], 0, 0, 0, 30.0, 180.0, 0, 0xd7263d, name), 0);
    assert!(!a.w.net.line_broken[id as usize]);
    assert!(!a.w.svc.lines[id as usize].running);
    assert_eq!(a.lines_info()[5..8], [0.0; 3]);
    assert_eq!(a.set_line_badge(id, "Blue".into(), 0x123456, "AB".into()), 0);
    let copied = a.new_line_id();
    assert_eq!(a.copy_line(id, copied, "Blue copy".into()), 0);
    assert_eq!(a.line_symbol(copied), "AB");
    assert_eq!(a.set_line_look(copied, "Branch".into(), 0xffffff), 0);
    assert_eq!(a.line_name(id), "Blue");
    assert_eq!(a.line_symbol(copied), "AB");
    assert_eq!(a.undo(), 0);
    assert_eq!(a.line_name(copied), "Blue copy");
    assert_eq!(a.undo(), 0);
    assert!(!a.w.net.line_ok(copied));
    assert_eq!(a.redo(), 0);
    assert!(a.w.net.line_ok(copied));
    let bytes = a.save();
    let saved = save::decode(&bytes).unwrap();
    assert_eq!(saved.line_symbol, ["AB", "AB"]);
    assert_eq!(saved.next_line_number, 3);
    assert!(saved.line_stops(0).is_empty());
    // Core TWT4 without extension is still accepted, custom symbols default to initials.
    let extension = bytes.windows(4).rposition(|w| w == b"LUI1").unwrap();
    let old = save::decode(&bytes[..extension]).unwrap();
    assert_eq!(old.line_symbol, ["", ""]);
    assert_eq!(old.next_line_number, 3);
    assert!(save::decode(&bytes[..save::bare_end(&bytes) - 1]).is_err(), "truncated known extension refused");
    assert_eq!(a.remove_line(id), 0);
    let reused = a.new_line_id();
    assert_eq!(a.next_line_name(), "Line 3", "creation numbering survives id reuse");
    assert_eq!(a.set_line_with_trains(reused, &[], 0, 0, 0, 30.0, 180.0, 0, 0, "Line 4".into()), 0);
    assert_eq!(a.next_line_name(), "Line 5", "taken seeded names skipped");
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
    assert_eq!(a.set_line_with_trains(id, &[first, right], 0, 0, 0, 30.0, 180.0, 0, 0, "Test".into()), 0);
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
    assert_eq!(a.copy_line(id, copy, "Copy".into()), 0);
    assert_eq!(a.w.net.line_data(copy).unwrap().trains, Some([0, 0, 0]), "a copy starts with no trains (T-1161)");
    assert_eq!(slots_to_rows(a.w.svc.lines[copy as usize].trains), [0, 0, 0]);
    assert_eq!(slots_to_rows(a.w.svc.lines[id as usize].trains), [2, 1, 0], "the source keeps its trains");
    assert_eq!(a.set_auto_headway(id, 600, 900, 0), 0);
    let copy2 = a.new_line_id();
    assert_eq!(a.copy_line(id, copy2, "Copy 2".into()), 0);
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

/// T-1242: stops left at one station (a loop's middle stop taken out, say) make a one-stop line,
/// inactive like a line with none, never a refusal.
#[test]
fn stops_at_one_station_make_a_one_stop_line() {
    let mut a = api();
    let ends: Vec<f64> = free(0.0, 0.0).iter().chain(free(6000.0, 0.0).iter()).copied().collect();
    assert_eq!(a.add_route(&ends, &[], 2, false), 0);
    for x in [1000.0, 5000.0] {
        let edge = (0..a.w.net.edge_count() as u32).find(|&e| {
            let n = &a.w.net;
            n.edge_ok(e) && n.node_x[n.edge_a[e as usize] as usize] < x && n.node_x[n.edge_b[e as usize] as usize] > x
        }).unwrap();
        assert_eq!(a.add_station(2, edge, x, 0.0, 200, format!("S{x}")), 0, "{}", a.issues());
    }
    let station = |a: &TrackApi, x: f64| (0..a.w.net.node_count() as u32).find(|&n| a.w.net.platform_len(n) > 0 && a.w.net.node_x[n as usize] == x).unwrap();
    let (first, last) = (station(&a, 1000.0), station(&a, 5000.0));
    let id = a.new_line_id();
    assert_eq!(a.set_line_with_trains(id, &[first, last], 2, 1, 0, 30.0, 180.0, 0, 0, "Test".into()), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0);
    assert!(a.w.svc.lines[id as usize].running);
    assert_eq!(a.set_stops(id, &[first, first]), 0, "{}", a.issues());
    a.settle_owed();
    assert_eq!(a.line_stops(id), [first]);
    assert!(!a.w.net.line_broken[id as usize]);
    assert!(!a.w.svc.lines[id as usize].running);
    assert_eq!(a.set_stops(id, &[first, last, last]), 0, "{}", a.issues());
    assert_eq!(a.line_stops(id), [first, last]);
    let lone = a.new_line_id();
    assert_eq!(a.set_line_with_trains(lone, &[last, last], 2, 1, 0, 30.0, 180.0, 0, 0, "Lone".into()), 0, "{}", a.issues());
    assert_eq!(a.line_stops(lone), [last]);
    assert!(!a.w.svc.lines[lone as usize].running);
}

#[test]
fn crossing_and_junction_marks() {
    let mut a = api();
    a.set_auto_crossovers(false);
    let line = |x0: f64, y0: f64, x1: f64, y1: f64| -> Vec<f64> { free(x0, y0).iter().chain(free(x1, y1).iter()).copied().collect() };
    let node_crosses = |a: &mut TrackApi, id: u32| -> bool {
        let ni = a.nodes_info_of(&[id]);
        ni.len() >= 10 && ((ni[6] as u8) & 2) != 0
    };
    let construct_all = |a: &mut TrackApi| {
        let es: Vec<u32> = (0..a.w.net.edge_count() as u32).filter(|&e| a.w.net.edge_ok(e) && !a.w.net.edge_built[e as usize]).collect();
        let ns: Vec<u32> = (0..a.w.net.node_count() as u32).filter(|&n| a.w.net.node_ok(n) && a.w.net.platform_len(n) > 0 && !a.w.net.station_built(n)).collect();
        if !es.is_empty() || !ns.is_empty() {
            assert_eq!(a.construct(&es, &ns), 0, "{}", a.issues());
        }
    };
    let station_at = |a: &mut TrackApi, x: f64, y: f64, name: &str| -> u32 {
        let n = (0..a.w.net.node_count() as u32)
            .find(|&n| a.w.net.node_ok(n) && (a.w.net.node_x[n as usize] - x).hypot(a.w.net.node_y[n as usize] - y) < 5.0)
            .unwrap();
        assert_eq!(a.add_station(1, n, x, y, 200, name.into()), 0, "{}", a.issues());
        n
    };
    let add_line = |a: &mut TrackApi, name: &str, stops: &[u32], trains: u32| -> u32 {
        let id = a.new_line_id();
        assert_eq!(a.set_line_with_trains(id, stops, trains, trains, trains, 30.0, 120.0, 6, 0xe00000, name.into()), 0, "{}", a.issues());
        id
    };

    // --- Part 1: Flat crossing (X) ---
    assert_eq!(a.add_route(&line(0.0, 0.0, 1000.0, 0.0), &[], 2, false), 0);
    // T-5245: preview across bare track emits X badge while placing
    assert_eq!(a.preview_route(&line(500.0, -300.0, 500.0, 300.0), &[], 2, false)[0], 1.0);
    assert!(a.preview_marks().chunks(4).any(|r| r[2] == 0.0), "accepted preview emits X mark");
    assert_eq!(a.add_route(&line(500.0, -300.0, 500.0, 300.0), &[], 2, false), 0);
    // Blueprint crossing with no lines: hidden from always-shown crossings, present in inactive crossings
    assert!(a.crossings_info().is_empty(), "blueprint crossing is hidden");
    assert_eq!(a.inactive_crossings_info().len(), 6, "blueprint crossing is in inactive_crossings_info");
    assert!(a.kept_check(&[4.0, 6.0, 4.0, 6.0, 4.0]).is_empty());

    // Place 4 stations at the ends of the two crossing tracks, still blueprint
    let w = station_at(&mut a, 0.0, 0.0, "W");
    let e = station_at(&mut a, 1000.0, 0.0, "E");
    let s = station_at(&mut a, 500.0, -300.0, "S");
    let n = station_at(&mut a, 500.0, 300.0, "N");
    // Two blueprint lines crossing: still hidden because neither is running
    let l1 = add_line(&mut a, "EW", &[w, e], 4);
    let l2 = add_line(&mut a, "NS", &[s, n], 4);
    assert!(a.crossings_info().is_empty(), "blueprint lines emit no X mark");
    assert!(a.kept_check(&[4.0, 6.0, 4.0, 6.0, 4.0]).is_empty());

    // Construct everything: both lines now actively running -> X mark shows (kind=0, built=1)
    construct_all(&mut a);
    let c = a.crossings_info();
    assert_eq!(c.len(), 6, "two active crossing lines show one X mark: {c:?}");
    assert_eq!(&c[2..], &[0.0, 0.0, 1.0, 0.0], "active flat crossing at level 0, built, no trams");
    assert!(a.inactive_crossings_info().is_empty(), "active crossing is not in inactive_crossings_info");
    assert!(a.kept_check(&[4.0, 6.0, 4.0, 6.0, 4.0]).is_empty());

    // Set one line to 0 trains: only 1 active line -> X mark hides from always-shown, moves to inactive
    assert_eq!(a.set_line_with_trains(l2, &[s, n], 0, 0, 0, 30.0, 120.0, 6, 0x0000e0, "NS".into()), 0);
    assert!(a.crossings_info().is_empty(), "crossing with 0-train line on one side is hidden");
    assert_eq!(a.inactive_crossings_info().len(), 6, "0-train crossing is in inactive_crossings_info");
    assert!(a.kept_check(&[4.0, 6.0, 4.0, 6.0, 4.0]).is_empty());
    let _ = l1;

    // --- Part 2: Flat Y junction (Y) ---
    let mut b = api();
    b.set_auto_crossovers(false);
    assert_eq!(b.add_route(&line(0.0, 0.0, 2000.0, 0.0), &[], 2, false), 0);
    let trunk_e = b.edges_info()[0];
    let from_edge = [2.0, trunk_e, 1000.0, 0.0, 0.0];
    let branch_ends: Vec<f64> = from_edge.iter().chain(free(2000.0, -600.0).iter()).copied().collect();
    // T-5245: preview of branch emits Y badge while placing
    assert_eq!(b.preview_route(&branch_ends, &[], 2, false)[0], 1.0);
    assert!(b.preview_marks().chunks(4).any(|r| r[2] == 1.0), "accepted branch preview emits Y mark");
    assert_eq!(b.add_route(&branch_ends, &[], 2, false), 0);
    let j = (0..b.w.net.node_count() as u32)
        .find(|&id| b.w.net.node_ok(id) && b.w.net.node_ports[id as usize].n >= 3)
        .unwrap();
    // Bare blueprint Y junction: hidden from always-shown (bit 1 = 0), geometric flag set (bit 4 = 16)
    assert!(!node_crosses(&mut b, j), "blueprint Y junction is hidden");
    assert_ne!(b.nodes_info().chunks(10).find(|c| c[0] == j as f64).unwrap()[6] as u8 & 16, 0, "blueprint Y has geom flag");

    let st_t = station_at(&mut b, 0.0, 0.0, "Trunk");
    let st_a = station_at(&mut b, 2000.0, 0.0, "Main");
    let st_b = station_at(&mut b, 2000.0, -600.0, "Branch");
    construct_all(&mut b);
    // Built Y junction with 0 lines: hidden
    assert!(!node_crosses(&mut b, j), "built unused Y junction is hidden");
    // 1 active line on main trunk only: hidden
    let _la = add_line(&mut b, "A", &[st_t, st_a], 4);
    construct_all(&mut b);
    assert!(!node_crosses(&mut b, j), "single-line Y junction is hidden");
    // 2nd active line on branch: crossing moves at Y -> Y mark shows!
    let lb = add_line(&mut b, "B", &[st_t, st_b], 4);
    construct_all(&mut b);
    assert!(node_crosses(&mut b, j), "two active merging/crossing lines show Y mark");
    assert!(b.kept_check(&[4.0, 6.0, 4.0, 6.0, 4.0]).is_empty());
    // Set 2nd line to 0 trains: Y mark hides again!
    assert_eq!(b.set_line_with_trains(lb, &[st_t, st_b], 0, 0, 0, 30.0, 120.0, 6, 0x00e000, "B".into()), 0);
    assert!(!node_crosses(&mut b, j), "Y junction with 0-train 2nd line is hidden");
    assert!(b.kept_check(&[4.0, 6.0, 4.0, 6.0, 4.0]).is_empty());
}

#[test]
fn preview_render_speeds_match_committed_geometry() {
    let mut a = api();
    let ends: Vec<f64> = free(0.0, 0.0).iter().chain(free(1000.0, 500.0).iter()).copied().collect();
    let pis = [500.0, 0.0, 0.0, 0.0];
    let preview = a.preview_route(&ends, &pis, 2, false);
    let speed = a.preview_render_speeds();
    let p0 = 5 + preview[3] as usize * 4;
    assert_eq!(speed.len(), (preview.len() - p0) / 3 - 1);
    assert!(speed.iter().any(|&s| s < V_TOP as f32 * 3.6 - 1.0));
    assert!(speed.iter().any(|&s| (s - V_TOP as f32 * 3.6).abs() < 0.01));
    assert!(a.edges_info().is_empty(), "preview cannot create track");
    assert_eq!(a.add_route(&ends, &pis, 2, false), 0);
    let edge = a.edges_info()[0] as u32;
    assert_eq!(speed, a.edge_render_speeds(edge));
    assert_eq!(&preview[p0..], a.edge_render(edge).as_slice());
    let edge_preview = a.preview_edge(edge, &pis);
    let ep0 = 5 + edge_preview[3] as usize * 4;
    assert_eq!(a.preview_render_speeds().len(), (edge_preview.len()-ep0)/3-1);
    a.preview_edge(u32::MAX, &[]);
    assert!(a.preview_render_speeds().is_empty(), "refusal cannot reuse old preview speeds");
}

#[test]
fn render_segment_speeds_and_whole_line_fleet_charge() {
    let mut a = api();
    let ends: Vec<f64> = free(0.0, 0.0).iter().chain(free(1000.0, 500.0).iter()).copied().collect();
    assert_eq!(a.add_route(&ends, &[500.0, 0.0, 0.0, 0.0], 2, false), 0, "{}", a.issues());
    let edge = a.edges_info()[0] as u32;
    let pts = a.edge_render(edge);
    let speeds = a.edge_render_speeds(edge);
    assert_eq!(speeds.len(), pts.len() / 3 - 1);
    assert!(speeds.iter().any(|&s| s < V_TOP as f32 * 3.6 - 1.0), "curve speed present");
    assert!(speeds.iter().any(|&s| (s - V_TOP as f32 * 3.6).abs() < 0.01), "straight speed present");
    let nodes = a.nodes_info();
    let (n0, n1) = (nodes[0] as u32, nodes[10] as u32);
    assert_eq!(a.add_station(1, n0, 0.0, 0.0, 200, "West".into()), 0);
    assert_eq!(a.add_station(1, n1, 0.0, 0.0, 200, "East".into()), 0);
    let id = a.new_line_id();
    assert_eq!(a.set_line_with_trains(id, &[n0, n1], 2, 2, 1, 30.0, 180.0, 0, 0xd7263d, "Line".into()), 0);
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
    assert_eq!(a.add_station(1, n0, 0.0, 0.0, 200, "West".into()), 0);
    assert_eq!(a.add_station(1, n1, 0.0, 0.0, 200, "East".into()), 0);
    let id = a.new_line_id();
    assert_eq!(a.set_line_with_trains(id, &[n0, n1], 4, 4, 0, 30.0, 180.0, 0, 0xd7263d, "Line".into()), 0);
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
    assert_eq!(a.set_line_weekend_headways(id, hi.saturating_sub(1).max(1), hi.saturating_sub(1).max(1), 0, 360, 360, 0), 0);
    let wk = a.line_weekend(id);
    assert_eq!(wk[4], 0.0, "weekend low trains must be 0");
    let rest = a.line_tph_rest(id);
    assert_eq!(rest[2], 0.0, "weekend low tph must be 0, not mixed-slot blend");
    assert!(rest[0] > 0.0 && rest[1] > 0.0, "weekend high/medium still run");
}

/// T-6267: a line of three rows in a game of three at the default hours, built and run.
fn three_row_line() -> (TrackApi, u32) {
    let mut a = api();
    let ends: Vec<f64> = free(0.0, 0.0).iter().chain(free(5000.0, 0.0).iter()).copied().collect();
    assert_eq!(a.add_route(&ends, &[2500.0, 0.0, 0.0, 0.0], 2, false), 0, "{}", a.issues());
    let nodes = a.nodes_info();
    let (n0, n1) = (nodes[0] as u32, nodes[10] as u32);
    assert_eq!(a.add_station(1, n0, 0.0, 0.0, 200, "West".into()), 0);
    assert_eq!(a.add_station(1, n1, 0.0, 0.0, 200, "East".into()), 0);
    let id = a.new_line_id();
    assert_eq!(a.set_line_with_trains(id, &[n0, n1], 4, 3, 1, 30.0, 180.0, 0, 0xd7263d, "Line".into()), 0);
    assert_eq!(a.construct_all(), 0);
    assert_eq!(a.line_period_count(id), 3);
    (a, id)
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
    let (ra, rb) = (a.set_line_row_weekend(id, vec![3, 2, 1], vec![]), b.set_line_weekend_counts(id, 3, 2, 1));
    same(&mut a, &mut b, ra, rb, "weekend counts");
    let (ra, rb) = (a.set_line_row_headways(id, vec![600, 900, 1800]), b.set_auto_headway(id, 600, 900, 1800));
    same(&mut a, &mut b, ra, rb, "headways");
    let (ra, rb) = (a.set_line_row_weekend(id, vec![2, 2, 1], vec![900, 0, 3600]), b.set_line_weekend_headways(id, 2, 2, 1, 900, 0, 3600));
    same(&mut a, &mut b, ra, rb, "weekend headways");
    let (ra, rb) = (a.set_line_row_trains(id, vec![6, 3, 1]), b.set_train_counts(id, 6, 3, 1));
    same(&mut a, &mut b, ra, rb, "trains on a headway line");
    // `line_rows` reads what `lines_info` does for every row
    let (info, rows) = (a.lines_info(), a.line_rows(id));
    assert_eq!(rows.len(), 15);
    for r in 0..3 {
        let f = &rows[r * 5..r * 5 + 5];
        assert!((f[0] - info[10 + r]).abs() < 1e-6, "row {r} round trip {} vs {}", f[0], info[10 + r]);
        assert_eq!(f[1], info[13 + r], "row {r} trains");
        assert!((f[3] - info[5 + r]).abs() < 1e-4, "row {r} trains an hour {} vs {}", f[3], info[5 + r]);
    }
}

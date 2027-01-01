use super::*;

#[test]
fn t6362_station_over_built_and_planned_track() {
    use crate::track::wasm::test_util::{edge_at, scenes::{piece_near, station_named, straight, TEMPLATE_ISLAND, TEMPLATE_SIDE}};
    let scene = |template: u8| {
        let mut s = straight(2, 3000.0, &[(300.0, "W 2nd St")]);
        let mut a = s.a;
        for x in [1100.0, 2030.0] {
            assert_eq!(a.add_point(edge_at(&a, x), x, 0.0), 0, "{}", a.issues());
        }
        assert_eq!(a.add_station_as(3, edge_at(&a, 2000.0), 2000.0, 0.0, 120, "Av E".into(), template, 2, 2000.0, 0.0), 0, "{}", a.issues());
        s.stations.push(station_named(&a, "Av E"));
        (a, s.stations)
    };
    let with_line = || {
        let (mut a, stops) = scene(TEMPLATE_SIDE);
        let l = a.new_line_id();
        assert_eq!(a.set_line_with_trains(l, &stops, 4, 2, 1, 0, 0, "Line 1".into()), 0, "{}", a.issues());
        (a, l, stops)
    };

    // Every mix of built/planned for Av E, its home piece and the piece past the joint (Side and Island).
    for template in [TEMPLATE_SIDE, TEMPLATE_ISLAND] {
        for mask in 0u8..8 {
            let (st_built, home_built, past_built) = (mask & 1 != 0, mask & 2 != 0, mask & 4 != 0);
            let (mut a, stops) = scene(template);
            let (av, home, past) = (stops[1], edge_at(&a, 2000.0), edge_at(&a, 2050.0));
            let mut edges = vec![];
            if home_built { edges.push(home); }
            if past_built { edges.push(past); }
            let stations = if st_built { vec![av] } else { vec![] };
            if !edges.is_empty() || !stations.is_empty() {
                assert_eq!(a.construct(&edges, &stations), 0, "t={template} m={mask}: {}", a.issues());
            }
            assert_eq!(a.w.net.station_built(av), st_built, "t={template} m={mask}");
            assert_eq!(a.w.net.edge_built[home as usize], home_built, "t={template} m={mask}");
            assert_eq!(a.w.net.edge_built[past as usize], past_built, "t={template} m={mask}");
            let saved = a.save();
            let mut b = api();
            assert!(b.load(&saved), "t={template} m={mask}");
            assert_eq!(b.w.net.station_built(av), st_built);
            assert_eq!(b.w.net.edge_built[home as usize], home_built);
            assert_eq!(b.w.net.edge_built[past as usize], past_built);
            let quote: f64 = a.blueprint_cost_items().chunks_exact(7).map(|r| r[6]).sum();
            assert_eq!(a.construct_all(), 0, "t={template} m={mask}: {}", a.issues());
            assert!((quote - a.last_charge()).abs() < 1e-6, "t={template} m={mask}: quote {quote} charge {}", a.last_charge());
        }
    }

    // Line: Construct line builds the piece past the joint, charge equals quote, line runs.
    let (mut a, l, _) = with_line();
    let build = a.line_build_cost(l);
    let trains = a.line_train_cost(l);
    assert!(build > 0.0 && trains > 0.0);
    let quote = build + trains;
    a.set_cash(1.0);
    let before = a.save();
    assert_eq!(a.construct_line(l), 1);
    assert!(a.issue_kinds().starts_with("Money:"), "{}", a.issue_kinds());
    assert_eq!(before, a.save());
    a.set_cash(quote + 1.0);
    assert_eq!(a.construct_line(l), 0, "{}", a.issues());
    assert!(a.w.net.edge_built[edge_at(&a, 2050.0) as usize]);
    assert!((quote - a.last_charge()).abs() < 1e-8);
    assert!(a.line_running(l));

    // Construct on one piece builds and charges that piece alone.
    let (mut a, stops) = scene(TEMPLATE_SIDE);
    let (av, home, past) = (stops[1], edge_at(&a, 2000.0), edge_at(&a, 2050.0));
    let station = a.selection_ground(&[], &[av]);
    assert_eq!(station, [0.0, 1.0, a.w.net.node_x[av as usize], a.w.net.node_y[av as usize]], "the station alone needs only its water mask");
    let past_quote = a.construct_cost(&[past], &[]).unwrap();
    assert_eq!(a.construct(&[past], &[]), 0, "{}", a.issues());
    assert!(a.w.net.edge_built[past as usize]);
    assert!(!a.w.net.edge_built[home as usize] && !a.w.net.station_built(av));
    assert!((past_quote - a.last_charge()).abs() < 1e-8);

    // Switches: Disable on the piece, then on the station; only the picked one changes, Construct all leaves out just that one, Undo puts back one switch.
    let (mut a, stops) = scene(TEMPLATE_SIDE);
    let (av, home, past) = (stops[1], edge_at(&a, 2000.0), edge_at(&a, 2050.0));
    assert_eq!(a.set_blueprint_off(&[past], &[], true), 0, "{}", a.issues());
    assert_eq!(a.off_edges(), [past]);
    assert!(a.off_stations().is_empty());
    assert_eq!(a.set_blueprint_off(&[], &[av], true), 0, "{}", a.issues());
    assert_eq!(a.off_edges(), [past]);
    assert_eq!(a.off_stations(), [av]);
    assert_eq!(a.undo(), 0);
    assert_eq!(a.off_edges(), [past]);
    assert!(a.off_stations().is_empty());
    let quote: f64 = a.blueprint_cost_items().chunks_exact(7).map(|r| r[6]).sum();
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert!((quote - a.last_charge()).abs() < 1e-8);
    assert!(a.w.net.station_built(av) && a.w.net.edge_built[home as usize] && !a.w.net.edge_built[past as usize]);
    assert!(a.blueprint_cost_items().is_empty());
    assert_eq!(a.construct_all(), 1);
    assert_eq!(a.issue_kinds(), "NothingToConstruct");
    assert_eq!(a.off_edges(), [past]);

    // Passing loop with track switched off (or station built alone): Construct all quote matches charge.
    for station_alone in [false, true] {
        let mut a = api();
        a.set_cash(6000.0);
        let ends: Vec<f64> = free(0.0, 0.0).iter().chain(free(3000.0, 0.0).iter()).copied().collect();
        assert_eq!(a.add_route(&ends, &[], 1, false), 0, "{}", a.issues());
        assert_eq!(a.add_station(2, piece_near(&a, 1500.0, 0.0), 1500.0, 0.0, 200, "Loop".into()), 0, "{}", a.issues());
        let st = station_named(&a, "Loop");
        let edges: Vec<u32> = a.edges_info().chunks(EDGE_INFO_STRIDE).map(|c| c[0] as u32).collect();
        if station_alone {
            assert_eq!(a.construct(&[], &[st]), 0, "{}", a.issues());
        } else {
            assert_eq!(a.set_blueprint_off(&edges, &[], true), 0, "{}", a.issues());
        }
        let quote: f64 = a.blueprint_cost_items().chunks_exact(7).map(|r| r[6]).sum();
        assert!(quote > 0.0);
        assert_eq!(a.construct_all(), 0, "station_alone={station_alone}: {}", a.issues());
        assert!((quote - a.last_charge()).abs() < 1e-6, "station_alone={station_alone}: quote {quote} charge {}", a.last_charge());
    }

    // New station over a switched-off piece starts switched on.
    let mut a = straight(2, 3000.0, &[(300.0, "W 2nd St")]).a;
    for x in [1100.0, 2030.0] {
        assert_eq!(a.add_point(edge_at(&a, x), x, 0.0), 0, "{}", a.issues());
    }
    let past = edge_at(&a, 2050.0);
    assert_eq!(a.set_blueprint_off(&[past], &[], true), 0);
    assert_eq!(a.add_station_as(3, edge_at(&a, 2000.0), 2000.0, 0.0, 120, "Av E".into(), TEMPLATE_SIDE, 2, 2000.0, 0.0), 0, "{}", a.issues());
    assert!(a.off_stations().is_empty());
    assert_eq!(a.off_edges(), [past]);

    // Lengthening a built station over planned track is accepted, and its running line keeps running.
    let mut s = straight(2, 3000.0, &[(300.0, "W 2nd St")]);
    let mut a = s.a;
    for x in [1100.0, 2030.0] {
        assert_eq!(a.add_point(edge_at(&a, x), x, 0.0), 0, "{}", a.issues());
    }
    assert_eq!(a.add_station_as(3, edge_at(&a, 1950.0), 1950.0, 0.0, 120, "Av E".into(), TEMPLATE_SIDE, 2, 1950.0, 0.0), 0, "{}", a.issues());
    let av = station_named(&a, "Av E");
    s.stations.push(av);
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &s.stations, 4, 2, 1, 0, 0, "Line 1".into()), 0, "{}", a.issues());
    assert_eq!(a.construct_line(l), 0, "{}", a.issues());
    let past = edge_at(&a, 2050.0);
    assert!(!a.w.net.edge_built[past as usize]);
    assert!(a.line_running(l));
    assert_eq!(a.set_station_props(av, 200, "Av E".into()), 0, "{}", a.issues());
    assert!(!a.w.net.edge_built[past as usize]);
    assert!(a.w.svc.lines[l as usize].running && a.line_running(l));

    // Line terminating at a joint station: Construct line also builds the far piece incident to that joint.
    let mut s = straight(2, 3000.0, &[(300.0, "W 2nd St")]);
    let mut a = s.a;
    assert_eq!(a.add_point(edge_at(&a, 2000.0), 2000.0, 0.0), 0, "{}", a.issues());
    let joint = a.w.net.end_node(edge_at(&a, 1500.0), 1);
    let joint = tool_station(&mut a, joint, 120, "Joint");
    s.stations.push(joint);
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &s.stations, 4, 2, 1, 0, 0, "Line J".into()), 0, "{}", a.issues());
    let j_quote = a.line_build_cost(l) + a.line_train_cost(l);
    assert_eq!(a.construct_line(l), 0, "{}", a.issues());
    assert!(a.w.net.edge_built[edge_at(&a, 2500.0) as usize]);
    assert!((j_quote - a.last_charge()).abs() < 1e-8);
    assert!(a.line_running(l));

    // Passing tracks at a station on built track or a mix: a running line stays off the planned tracks (one not fully
    // built may take them, T-7404), and Construct all moves the stopping line onto the outer track.
    for (build_home, build_past) in [(true, false), (false, true), (true, true)] {
        let s = straight(2, 3000.0, &[(300.0, "W 2nd St"), (2700.0, "East")]);
        let mut a = s.a;
        for x in [1100.0, 2030.0] {
            assert_eq!(a.add_point(edge_at(&a, x), x, 0.0), 0, "{}", a.issues());
        }
        assert_eq!(a.add_station_as(3, edge_at(&a, 2000.0), 2000.0, 0.0, 120, "Av E".into(), TEMPLATE_SIDE, 2, 2000.0, 0.0), 0, "{}", a.issues());
        let (w2, east, av) = (s.stations[0], s.stations[1], station_named(&a, "Av E"));
        let stop_l = a.new_line_id();
        assert_eq!(a.set_line_with_trains(stop_l, &[w2, av, east], 4, 2, 1, 0, 0, "Local".into()), 0, "{}", a.issues());
        let thru_l = a.new_line_id();
        assert_eq!(a.set_line_with_trains(thru_l, &[w2, east], 4, 2, 1, 0, 0, "Express".into()), 0, "{}", a.issues());
        let (home, past) = (edge_at(&a, 2000.0), edge_at(&a, 2050.0));
        let mut to_build = vec![edge_at(&a, 300.0)];
        if build_home { to_build.push(home); }
        if build_past { to_build.push(past); }
        let all = build_home && build_past;
        // (all of it, with the crossovers the lines turn back on)
        assert_eq!(if all { a.construct_all() } else { a.construct(&to_build, &[w2, av, east]) }, 0, "{}", a.issues());
        assert_eq!(a.w.net.line_constructed(stop_l), all);
        assert_eq!(a.add_passing_tracks(&[av]), 0, "home={build_home} past={build_past}: {}", a.issues());
        if all {
            assert!(a.w.svc.lines[stop_l as usize].running && a.line_running(stop_l));
            for &p in a.w.net.line_path(stop_l).iter().chain(&a.w.net.back_path(stop_l).unwrap()) {
                assert!(a.w.net.entry_built(p), "running line moved onto planned track on piece {}", crate::track::net::path_edge(p));
            }
        }
        assert_eq!(a.construct_all(), 0, "home={build_home} past={build_past}: {}", a.issues());
        let key_on = |l: u32, e: u32| a.w.net.line_path(l).iter().find(|&&p| crate::track::net::path_edge(p) == e).map(|&p| crate::track::net::path_key(p)).unwrap();
        let home_after = edge_at(&a, 2000.0);
        assert_ne!(key_on(stop_l, home_after), key_on(thru_l, home_after), "home={build_home} past={build_past}: stopping line moved to outer passing track");
    }

    // T-8000: dragging blueprint track leaves a built station on it in place, or stages a MovePlan.
    let drag_scene = |st_built: bool, st_x: f64| {
        let mut a = api();
        a.set_cash(1e6);
        let e1_ends: Vec<f64> = free(0.0, 0.0).iter().chain(free(2000.0, 0.0).iter()).copied().collect();
        assert_eq!(a.add_route(&e1_ends, &[], 2, false), 0, "{}", a.issues());
        let n1 = a.route_end();
        let e2_ends: Vec<f64> = [1.0, n1 as f64, 0.0, 0.0, 0.0].into_iter().chain(free(4000.0, 0.0)).collect();
        assert_eq!(a.add_route(&e2_ends, &[], 2, false), 0, "{}", a.issues());
        let n2 = a.route_end();
        let e1 = edge_at(&a, 1000.0);
        let e2 = edge_at(&a, 3000.0);
        let n0 = a.w.net.end_node(e1, 0);
        assert_eq!(a.add_station(2, e1, st_x, 0.0, 200, "S".into()), 0, "{}", a.issues());
        let st = station_named(&a, "S");
        if st_built {
            assert_eq!(a.construct(&[], &[st]), 0, "{}", a.issues());
        }
        (a, n0, n1, n2, e1, e2, st)
    };
    let check_valid = |a: &TrackApi| {
        let edges: Vec<u32> = (0..a.w.net.edge_count() as u32).filter(|&e| a.w.net.edge_ok(e)).collect();
        let nodes: Vec<u32> = (0..a.w.net.node_count() as u32).filter(|&n| a.w.net.node_ok(n)).collect();
        assert_eq!(a.w.net.validate(&edges, &nodes, &[]), vec![]);
    };

    // 1. Corner dragged well away from the built station: stays in place, free, no planned move, undo restores save.
    {
        let (mut a, _, _, _, e1, _, st) = drag_scene(true, 500.0);
        let before = a.save();
        let cash = a.cash();
        let (sx, sy, slv) = (a.w.net.node_x[st as usize], a.w.net.node_y[st as usize], a.w.net.node_level[st as usize]);
        let pis = [1200.0, 0.0, 100.0, 1500.0, 150.0, 100.0, 1800.0, 0.0, 100.0];
        assert_eq!(a.preview_edge(e1, &pis)[0], 1.0, "{}", a.issues());
        assert_eq!(a.set_edge_pis(e1, &pis), 0, "{}", a.issues());
        assert!((a.w.net.node_x[st as usize] - sx).hypot(a.w.net.node_y[st as usize] - sy) < 0.05);
        assert_eq!(a.w.net.node_level[st as usize], slv);
        assert_eq!(a.cash(), cash);
        assert!(a.w.net.move_plan.is_empty());
        check_valid(&a);
        assert_eq!(a.undo(), 0);
        assert_eq!(a.save(), before);
    }

    // 2. Start of the piece lengthened straight: station stays on the same ground, chainage updated, one undo restores.
    {
        let (mut a, n0, _, _, e1, _, st) = drag_scene(true, 500.0);
        let before = a.save();
        let cash = a.cash();
        let (sx, sy, slv) = (a.w.net.node_x[st as usize], a.w.net.node_y[st as usize], a.w.net.node_level[st as usize]);
        assert_eq!(a.preview_move_node(n0, -500.0, 0.0)[0], 1.0, "{}", a.issues());
        assert_eq!(a.move_node(n0, -500.0, 0.0), 0, "{}", a.issues());
        assert!((a.w.net.node_x[st as usize] - sx).hypot(a.w.net.node_y[st as usize] - sy) < 0.05, "station moved to ({}, {})", a.w.net.node_x[st as usize], a.w.net.node_y[st as usize]);
        assert_eq!(a.w.net.node_level[st as usize], slv);
        assert_eq!(a.w.net.anchor_of(st), Some((e1, 1000.0)));
        assert_eq!(a.cash(), cash);
        assert!(a.w.net.move_plan.is_empty());
        check_valid(&a);
        assert_eq!(a.undo(), 0);
        assert_eq!(a.save(), before);
    }

    // 3. Corner dragged so track leaves built station: stages MovePlan, Construct moves it and charges quote (with station).
    {
        let (mut a, _, _, _, e1, _, st) = drag_scene(true, 1000.0);
        let cash = a.cash();
        let bp_only = a.construct_cost(&[e1], &[]).unwrap();
        let (sx, sy) = (a.w.net.node_x[st as usize], a.w.net.node_y[st as usize]);
        let pis = [1000.0, 200.0, 0.0, 1800.0, 0.0, 100.0];
        assert_eq!(a.preview_edge(e1, &pis)[0], 1.0, "{}", a.issues());
        assert_eq!(a.set_edge_pis(e1, &pis), 0, "{}", a.issues());
        assert_eq!((a.w.net.node_x[st as usize], a.w.net.node_y[st as usize]), (sx, sy));
        assert!(a.w.net.edge_data(e1).unwrap().pis.is_empty());
        assert!(!a.w.net.move_plan.is_empty());
        assert_eq!(a.cash(), cash);
        let quote = a.construct_cost(&[e1], &[]).unwrap();
        assert!(quote > bp_only + 1.0, "quote {quote} should include station price over bp {bp_only}");
        assert_eq!(a.construct(&[e1], &[]), 0, "{}", a.issues());
        assert!(a.w.net.node_y[st as usize] > 50.0);
        assert!((quote - a.last_charge()).abs() < 1e-6, "quote {quote} charge {}", a.last_charge());
        assert!(a.w.net.move_plan.is_empty());
    }

    // 4a. Same through a corner on the next piece (free_joint moves the joint and bends e1).
    {
        let (mut a, _, _, _, e1, e2, st) = drag_scene(true, 1000.0);
        assert_eq!(a.set_edge_pis(e2, &[2500.0, 0.0, 0.0]), 0, "{}", a.issues());
        assert!(a.w.net.move_plan.is_empty());
        let cash = a.cash();
        let (sx, sy) = (a.w.net.node_x[st as usize], a.w.net.node_y[st as usize]);
        let pis = [2500.0, 300.0, 0.0];
        assert_eq!(a.preview_edge(e2, &pis)[0], 1.0, "{}", a.issues());
        assert_eq!(a.set_edge_pis(e2, &pis), 0, "{}", a.issues());
        assert_eq!((a.w.net.node_x[st as usize], a.w.net.node_y[st as usize]), (sx, sy));
        assert!(!a.w.net.move_plan.is_empty());
        assert_eq!(a.cash(), cash);
        let quote = a.construct_cost(&[e1, e2], &[]).unwrap();
        assert_eq!(a.construct(&[e1, e2], &[]), 0, "{}", a.issues());
        assert!(a.w.net.node_y[st as usize] > 50.0);
        assert!((quote - a.last_charge()).abs() < 1e-6, "quote {quote} charge {}", a.last_charge());
    }

    // 4b. Same through an end node.
    {
        let (mut a, n0, _, _, e1, _, st) = drag_scene(true, 1000.0);
        let cash = a.cash();
        let bp_only = a.construct_cost(&[e1], &[]).unwrap();
        let (sx, sy) = (a.w.net.node_x[st as usize], a.w.net.node_y[st as usize]);
        assert_eq!(a.preview_move_node(n0, 0.0, 200.0)[0], 1.0, "{}", a.issues());
        assert_eq!(a.move_node(n0, 0.0, 200.0), 0, "{}", a.issues());
        assert_eq!((a.w.net.node_x[st as usize], a.w.net.node_y[st as usize]), (sx, sy));
        assert!(!a.w.net.move_plan.is_empty());
        assert_eq!(a.cash(), cash);
        let quote = a.construct_cost(&[e1], &[]).unwrap();
        assert!(quote > bp_only + 1.0, "quote {quote} should include station price over bp {bp_only}");
        assert_eq!(a.construct(&[e1], &[]), 0, "{}", a.issues());
        assert!(a.w.net.node_y[st as usize] > 50.0);
        assert!((quote - a.last_charge()).abs() < 1e-6, "quote {quote} charge {}", a.last_charge());
    }

    // 4c. Same with both ends moved together (station chainage unchanged, still charged at Construct).
    {
        let (mut a, n0, n1, _, e1, _, st) = drag_scene(true, 1000.0);
        let cash = a.cash();
        let bp_only = a.construct_cost(&[e1], &[]).unwrap();
        let (sx, sy) = (a.w.net.node_x[st as usize], a.w.net.node_y[st as usize]);
        assert_eq!(a.preview_move_nodes(&[n0, n1], 0.0, 200.0)[0], 1.0, "{}", a.issues());
        assert_eq!(a.move_nodes(&[n0, n1], 0.0, 200.0), 0, "{}", a.issues());
        assert_eq!((a.w.net.node_x[st as usize], a.w.net.node_y[st as usize]), (sx, sy));
        assert!(!a.w.net.move_plan.is_empty());
        assert_eq!(a.cash(), cash);
        let quote = a.construct_cost(&[e1], &[]).unwrap();
        assert!(quote > bp_only + 1.0, "quote {quote} should include station price over bp {bp_only}");
        assert_eq!(a.construct(&[e1], &[]), 0, "{}", a.issues());
        assert!((a.w.net.node_y[st as usize] - 200.0).abs() < 0.5);
        assert!((quote - a.last_charge()).abs() < 1e-6, "quote {quote} charge {}", a.last_charge());
    }

    // 5. With the station still a blueprint: moves along, free, no planned move.
    {
        let (mut a, _, _, _, e1, _, st) = drag_scene(false, 1000.0);
        let cash = a.cash();
        assert_eq!(a.set_edge_pis(e1, &[1000.0, 200.0, 0.0, 1800.0, 0.0, 100.0]), 0, "{}", a.issues());
        assert!(a.w.net.node_y[st as usize] > 50.0);
        assert_eq!(a.cash(), cash);
        assert!(a.w.net.move_plan.is_empty());
    }

    // 6. Built station spanning a joint onto e2: lengthening e1 stays put; bending e2 enters MovePlan.
    {
        let (mut a, n0, _, n2, e1, _, st) = drag_scene(true, 1950.0);
        assert_eq!(a.preview_move_node(n0, -500.0, 0.0)[0], 1.0, "{}", a.issues());
        assert_eq!(a.move_node(n0, -500.0, 0.0), 0, "{}", a.issues());
        assert!((a.w.net.node_x[st as usize] - 1950.0).hypot(a.w.net.node_y[st as usize]) < 0.05);
        assert!(a.w.net.move_plan.is_empty());
        assert_eq!(a.w.net.anchor_of(st), Some((e1, 2450.0)));
        assert_eq!(a.preview_move_node(n2, 2200.0, 400.0)[0], 1.0, "{}", a.issues());
        assert_eq!(a.move_node(n2, 2200.0, 400.0), 0, "{}", a.issues());
        assert!(!a.w.net.move_plan.is_empty());
    }

    // 7. Drag pushing a ramp onto one end of a built platform (middle still flat): refused, station untouched.
    {
        let mut a = api();
        a.set_cash(1e6);
        // Ramp between level 1 and level 0 sits around x = 1000 ([900, 1100]); station at x = 650 ([550, 750]) is flat at level 1.
        let ends: Vec<f64> = [0.0, 0.0, 0.0, 0.0, 1.0].into_iter().chain(free(2000.0, 0.0)).collect();
        assert_eq!(a.add_route(&ends, &[], 2, false), 0, "{}", a.issues());
        let e1 = edge_at(&a, 1000.0);
        let n1 = a.w.net.end_node(e1, 1);
        assert_eq!(a.add_station(2, e1, 650.0, 0.0, 200, "S".into()), 0, "{}", a.issues());
        let st = station_named(&a, "S");
        assert_eq!(a.construct(&[], &[st]), 0, "{}", a.issues());
        let before = a.save();
        // Shortening n1 to x = 900 pushes the 200 m ramp to [700, 900], hitting hi = 750 while lo = 550 and mid = 650 stay at level 1.
        let pv = a.preview_move_node(n1, 900.0, 0.0)[0];
        let pv_issues = a.issue_kinds();
        let rc = a.move_node(n1, 900.0, 0.0);
        let rc_issues = a.issue_kinds();
        let verts = a.w.net.edge_vert(e1).to_vec();
        let mp_empty = a.w.net.move_plan.is_empty();
        assert!(
            pv == 0.0 && rc == 1 && rc_issues.contains("PlatformNotLevel") && mp_empty && a.save() == before,
            "pv={pv} ({pv_issues}) rc={rc} ({rc_issues}) mp_empty={mp_empty} verts={verts:?}"
        );
    }

    // 8. Opus review cases: (a) built + blueprint station on one piece dragged by 500 m and 800 m;
    // (b) shortening past an unbuilt station on a piece with a built station;
    // (c) joint moved both ways along straight track under a built platform (1960 and 2100).
    let mut notes: Vec<String> = vec![];
    for shift in [500.0, 800.0] {
        let mut a = api();
        a.set_cash(1e6);
        let ends: Vec<f64> = free(0.0, 0.0).iter().chain(free(3000.0, 0.0).iter()).copied().collect();
        assert_eq!(a.add_route(&ends, &[], 2, false), 0, "{}", a.issues());
        let e1 = edge_at(&a, 1500.0);
        let n0 = a.w.net.end_node(e1, 0);
        assert_eq!(a.add_station(2, e1, 1000.0, 0.0, 200, "BuiltA".into()), 0, "{}", a.issues());
        assert_eq!(a.add_station(2, e1, 1500.0, 0.0, 200, "BpB".into()), 0, "{}", a.issues());
        let st_a = station_named(&a, "BuiltA");
        let st_b = station_named(&a, "BpB");
        assert_eq!(a.construct(&[], &[st_a]), 0, "{}", a.issues());
        let pv = a.preview_move_node(n0, -shift, 0.0)[0];
        let rc = a.move_node(n0, -shift, 0.0);
        let (ax, bx) = (a.w.net.node_x[st_a as usize], a.w.net.node_x[st_b as usize]);
        let mp_empty = a.w.net.move_plan.is_empty();
        if !(pv == 1.0 && rc == 0 && (ax - 1000.0).abs() < 0.05 && (bx - 1500.0).abs() < 0.05 && mp_empty) {
            notes.push(format!("shift={shift}: pv={pv} rc={rc} ({}) ax={ax} bx={bx} mp_empty={mp_empty}", a.issue_kinds()));
        }
    }
    {
        let mut a = api();
        a.set_cash(1e6);
        let ends: Vec<f64> = free(0.0, 0.0).iter().chain(free(3000.0, 0.0).iter()).copied().collect();
        assert_eq!(a.add_route(&ends, &[], 2, false), 0, "{}", a.issues());
        let e1 = edge_at(&a, 1500.0);
        let n0 = a.w.net.end_node(e1, 0);
        assert_eq!(a.add_station(2, e1, 300.0, 0.0, 200, "BpB".into()), 0, "{}", a.issues());
        assert_eq!(a.add_station(2, e1, 1500.0, 0.0, 200, "BuiltA".into()), 0, "{}", a.issues());
        let st_a = station_named(&a, "BuiltA");
        let st_b = station_named(&a, "BpB");
        assert_eq!(a.construct(&[], &[st_a]), 0, "{}", a.issues());
        let pv = a.preview_move_node(n0, 400.0, 0.0)[0];
        let rc = a.move_node(n0, 400.0, 0.0);
        let (ax, bx) = (a.w.net.node_x[st_a as usize], a.w.net.node_x[st_b as usize]);
        let mp_empty = a.w.net.move_plan.is_empty();
        if !(pv == 1.0 && rc == 0 && (ax - 1500.0).abs() < 0.05 && (bx - 501.002).abs() < 0.1 && mp_empty) {
            notes.push(format!("shorten: pv={pv} rc={rc} ({}) ax={ax} bx={bx} mp_empty={mp_empty}", a.issue_kinds()));
        }
    }
    for jx in [1960.0, 2100.0] {
        let (mut a, _, n1, _, e1, _, st) = drag_scene(true, 1950.0);
        let cash = a.cash();
        let pv = a.preview_move_node(n1, jx, 0.0)[0];
        let rc = a.move_node(n1, jx, 0.0);
        let (sx, sy) = (a.w.net.node_x[st as usize], a.w.net.node_y[st as usize]);
        let mp_empty = a.w.net.move_plan.is_empty();
        let anchor = a.w.net.anchor_of(st);
        if !(pv == 1.0 && rc == 0 && (sx - 1950.0).abs() < 0.05 && sy.abs() < 0.05 && mp_empty && a.cash() == cash && anchor == Some((e1, 1950.0))) {
            notes.push(format!("joint={jx}: pv={pv} rc={rc} ({}) st=({sx},{sy}) mp_empty={mp_empty} anchor={anchor:?}", a.issue_kinds()));
        }
    }
    assert!(notes.is_empty(), "{}", notes.join("\n"));

    // T-8251: a planned station too stays where it stands when its track is reshaped, whichever end the piece is drawn from.
    let bent = |flip: bool, at: f64| {
        let mut a = api();
        let mut ends = [free(0.0, 0.0), free(900.0, 900.0)];
        if flip {
            ends.reverse();
        }
        assert_eq!(a.add_route(&ends.concat(), &[900.0, 0.0], 2, false), 0, "{}", a.issues());
        let e = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e)).unwrap();
        assert_eq!(a.set_edge_pis(e, &[900.0, 0.0, 300.0]), 0, "{}", a.issues());
        assert_eq!(a.add_station(2, e, 900.0, at, 200, "P".into()), 0, "{}", a.issues());
        let st = station_named(&a, "P");
        (a, e, st)
    };
    let at = |a: &TrackApi, st: u32| [a.w.net.node_x[st as usize], a.w.net.node_y[st as usize]];
    let reshape = |a: &mut TrackApi, e: u32, st: u32, pis: &[f64], within: f64, what: &str| {
        let (was, before) = (at(a, st), a.save());
        assert_eq!(a.preview_edge(e, pis)[0], 1.0, "{what}: {}", a.issues());
        assert_eq!(a.set_edge_pis(e, pis), 0, "{what}: {}", a.issues());
        let now = at(a, st);
        assert!((now[0] - was[0]).hypot(now[1] - was[1]) < within, "{what}: {was:?} to {now:?}");
        assert!(a.w.net.move_plan.is_empty());
        check_valid(a);
        assert_eq!(a.undo(), 0);
        assert_eq!(a.save(), before, "{what}");
    };
    for flip in [false, true] {
        // at the end of the track, or halfway along its straight; the way there from the corner shorter and longer
        for (y, within) in [(798.9, 1.1), (600.0, 0.05)] {
            for (dx, dy) in [(0.0, 10.0), (0.0, -10.0), (0.0, 0.3), (60.0, 40.0)] {
                let (mut a, e, st) = bent(flip, y);
                let within = if dx > 0.0 { 60.0 } else { within };
                reshape(&mut a, e, st, &[900.0 + dx, dy, 300.0], within, &format!("flip {flip}, station at {y}, corner by {dx}, {dy}"));
            }
        }
        // the whole track moved: the station with it
        let (mut a, e, st) = bent(flip, 600.0);
        let (was, mid) = (at(&a, st), a.w.net.anchor_of(st));
        let ends = [0, 1].map(|k| a.w.net.end_node(e, k));
        assert_eq!(a.preview_move_nodes(&ends, 30.0, 200.0)[0], 1.0, "{}", a.issues());
        assert_eq!(a.move_nodes(&ends, 30.0, 200.0), 0, "{}", a.issues());
        assert_eq!((at(&a, st), a.w.net.anchor_of(st)), ([was[0] + 30.0, was[1] + 200.0], mid));
    }
    // track dragged shorter than the platform: refused, the station left
    let mut a = api();
    assert_eq!(a.add_route(&[free(0.0, 0.0), free(200.0, 0.0)].concat(), &[100.0, 180.0], 2, false), 0, "{}", a.issues());
    let e = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e)).unwrap();
    assert_eq!(a.set_edge_pis(e, &[100.0, 180.0, 60.0]), 0, "{}", a.issues());
    let [x, y, _] = <[f64; 3]>::from(crate::track::geom::pos_at(a.w.net.edge_pieces(e), 0.5 * a.w.net.edge_len[e as usize]));
    assert_eq!(a.add_station(2, e, x, y, 200, "P".into()), 0, "{}", a.issues());
    let (st, before) = (station_named(&a, "P"), a.save());
    let was = at(&a, st);
    for r in [a.preview_edge(e, &[100.0, 5.0, 0.0])[0] as u32, 1 - a.set_edge_pis(e, &[100.0, 5.0, 0.0])] {
        assert!(r == 0 && a.issue_kinds().contains("PlatformRoom"), "{}", a.issues());
    }
    assert_eq!((at(&a, st), a.save()), (was, before));
    // a platform across a plain joint, a corner dragged on either side of it
    for (st_x, k) in [(1950.0, 0), (1950.0, 1), (2050.0, 0), (2050.0, 1)] {
        let (mut a, _, _, _, e1, e2, st) = drag_scene(false, st_x);
        let x = 2000.0 * k as f64;
        let pis = [x + 500.0, 0.0, 0.0, x + 1000.0, 60.0, 0.0, x + 1500.0, 0.0, 0.0];
        reshape(&mut a, [e1, e2][k], st, &pis, 1.0, &format!("station at {st_x} over a joint, piece {k}"));
    }

    // 9. Type picked after a staged blueprint drag survives Construct (the plan holds no type of its own).
    {
        let (mut a, _, _, _, e1, _, _) = drag_scene(true, 1000.0);
        let pis = [1000.0, 200.0, 0.0, 1800.0, 0.0, 100.0];
        assert_eq!(a.set_edge_pis(e1, &pis), 0, "{}", a.issues());
        assert!(!a.w.net.move_plan.is_empty());
        assert_eq!(a.set_edges_kind(&[e1], 2, &[]), 0, "{}", a.issues());
        assert_eq!(a.w.net.edge_kind[e1 as usize], TrackKind::HighSpeed);
        assert_eq!(a.construct(&[e1], &[]), 0, "{}", a.issues());
        assert_eq!(a.w.net.edge_kind[e1 as usize], TrackKind::HighSpeed);
    }

    // 10. Street tram track dragged by a corner no longer follows its street: planned, saved and constructed as tram track,
    // built before the drag or not. A type picked by hand after the drag is the one constructed.
    for built in [true, false] {
        for pick in [None, Some(1)] {
            let case = format!("built {built}, picked {pick:?}");
            let mut a = api();
            a.set_cash(1e6);
            a.set_route_kind(TrackKind::StreetTram as u8);
            let ends: Vec<f64> = free(0.0, 0.0).into_iter().chain(free(2000.0, 0.0)).collect();
            assert_eq!(a.add_route(&ends, &[], 2, false), 0, "{case}: {}", a.issues());
            let e = edge_at(&a, 1000.0);
            assert_eq!(a.add_station(2, e, 1000.0, 0.0, 60, "S".into()), 0, "{case}: {}", a.issues());
            let st = station_named(&a, "S");
            assert_eq!(if built { a.construct_all() } else { a.construct(&[], &[st]) }, 0, "{case}: {}", a.issues());
            assert_eq!((a.w.net.edge_kind[e as usize], a.w.net.edge_built[e as usize]), (TrackKind::StreetTram, built), "{case}");
            let start = a.save();
            let planned = |a: &mut TrackApi| a.try_with_planned_view(false, |this| Ok(this.w.net.edge_kind[e as usize])).unwrap();
            for y in [200.0, 300.0] {
                assert_eq!(a.set_edge_pis(e, &[1000.0, y, 0.0]), 0, "{case}: {}", a.issues());
                assert_eq!((a.w.net.edge_kind[e as usize], planned(&mut a)), (TrackKind::StreetTram, TrackKind::Tram), "{case}, dragged to {y}");
            }
            let dragged = a.save();
            if !built {
                let (_, new_edge, cut) = a.w.net.split_op(e, 400.0);
                a.w.apply(cut).unwrap();
                let parts = a.try_with_planned_view(false, |this| Ok([e, new_edge].map(|e| this.w.net.edge_kind[e as usize]))).unwrap();
                assert_eq!(parts, [TrackKind::Tram; 2], "{case}: cut");
                assert_eq!((a.undo(), a.save() == dragged), (0, true), "{case}");
                // so do those of a branch drawn from it past its corner
                let drawn = [[2.0, e as f64, 1800.0, 60.0, 0.0], [0.0, 0.0, 2600.0, 500.0, 0.0]].concat();
                assert_eq!(a.add_route(&drawn, &[], 2, false), 0, "{case}: {}", a.issues());
                let parts = a.try_with_planned_view(false, |this| Ok([e, new_edge].map(|e| this.w.net.edge_kind[e as usize]))).unwrap();
                assert_eq!(a.w.net.edge_vertices(new_edge).len(), 2, "{case}: past the corner's curve");
                assert_eq!(parts, [TrackKind::Tram; 2], "{case}: branched");
                assert_eq!((a.undo(), a.save() == dragged), (0, true), "{case}");
            }
            let mut other = api();
            assert!(other.load(&dragged) && other.save() == dragged, "{case}: {}", other.issues());
            assert_eq!(other.discard_move_plan(), 0, "{case}: {}", other.issues());
            assert_eq!(other.save(), start, "{case}: discarded, it follows its street again");
            if let Some(kind) = pick {
                let r = if built { a.rebuild_pieces(&[e], &[], f64::NAN, kind, &[]) } else { a.set_edges_kind(&[e], kind, &[]) };
                assert_eq!(r, 0, "{case}: {}", a.issues());
            }
            let want = if pick.is_some() { TrackKind::Regular } else { TrackKind::Tram };
            assert_eq!(planned(&mut a), want, "{case}");
            let picked = a.save();
            assert!(other.load(&picked) && other.save() == picked, "{case}: {}", other.issues());
            let quotes = [&mut a, &mut other].map(|x| {
                let (quote, cash) = (if built { x.move_plan_cost() } else { x.construct_cost(&[e], &[]).unwrap() }, x.cash());
                assert_eq!(if built { x.construct_all() } else { x.construct(&[e], &[]) }, 0, "{case}: {}", x.issues());
                assert!(!x.has_move_plan());
                assert_eq!(x.w.net.edge_kind[e as usize], want, "{case}");
                assert!((cash - x.cash() - quote).abs() < 0.01, "{case}: paid {} of {quote}", cash - x.cash());
                quote
            });
            assert!((quotes[0] - quotes[1]).abs() < 0.01, "{case}: {quotes:?}");
        }
    }
}

fn cut_running_quote(build: impl Fn() -> TrackApi) {
    let state = |a: &TrackApi| {
        let n = &a.w.net;
        let trips: Vec<_> = (0..n.line_count() as u32).map(|l| {
            a.line_trips(l, 0.0, 7.0 * 86400.0).into_iter().map(f64::to_bits).collect::<Vec<_>>()
        }).collect();
        let weekend = (n.rest_solved, n.line_tph_rest.clone(), a.w.weekend_own());
        (a.save(), n.line_tph.clone(), trips, weekend, a.phases(), a.w.svc.spans.clone(), a.cash(), a.fleet(), a.can_undo(), a.can_redo())
    };
    let undo = |a: &mut TrackApi| {
        assert_eq!(a.undo(), 0, "{}", a.issues());
        a.settle_owed();
        state(a)
    };
    let mut twin = build();
    let before = state(&twin);
    assert!(before.2.iter().all(|trips| !trips.is_empty()) && before.3.0);
    let undone = undo(&mut twin);
    assert!(undone.0 != before.0 && undone.1 == before.1);
    let mut finished = build();
    let quote = finished.blueprint_quote();
    assert!(quote.len() > 1);
    let bits = |rows: &[f64]| rows.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    let price: f64 = quote[1..].chunks_exact(7).map(|r| r[6]).sum();
    let kept = finished.save() == before.0;
    for looks in 0.. {
        let ask = || {
            let mut a = build();
            a.begin_question();
            let rows = crate::track::hover::with_looks(looks, || a.blueprint_quote());
            let off = a.end_question();
            (a, rows, off)
        };
        let (mut a, rows, off) = ask();
        let after = state(&a);
        assert!(after.0 == before.0, "save changed after {looks} looks, completed quote kept save = {kept}");
        assert!(after.2 == before.2, "timetables after {looks} looks");
        assert!(after.3 == before.3, "weekend after {looks} looks");
        assert!(after == before, "line or money changed after {looks} looks");
        assert!(undo(&mut a) == undone, "undo after {looks} looks");
        let (mut a, _, _) = ask();
        super::kept_tests::same(&mut a, "after a quote on a running line");
        assert_eq!(bits(&a.blueprint_quote()), bits(&quote), "repeated after {looks} looks");
        super::kept_tests::same(&mut a, "after repeating the quote");
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        assert!((price - a.last_charge()).abs() < 1e-8, "charge after {looks} looks");
        super::kept_tests::same(&mut a, "after Construct");
        if !off {
            assert!(kept && looks > 3 && rows.len() > 1);
            break;
        }
        assert!(rows.is_empty());
    }
}

#[test]
fn blueprint_construct_run() {
    cut_running_quote(|| {
        let (mut a, mid, _, line) = super::reach_tests::t7329_scene_at(620.0, 700.0, 520.0);
        a.set_auto_crossovers(true);
        assert_eq!(a.set_line_weekend_share(line, 50), 0);
        let bus = crate::track::wasm::test_util::planned_brt(&mut a);
        let rates = a.w.net.line_tph[bus as usize];
        assert_eq!(a.set_station_props(mid, 340, "Mid".into()), 0, "{}", a.issues());
        a.settle_owed();
        assert_eq!(a.w.net.line_tph[bus as usize], rates);
        assert!(a.line_running(line) && !a.w.net.crossovers_in_way(mid).is_empty());
        a
    });

    let mut a = api();
    a.set_auto_crossovers(false);
    // A straight 3 km route, then a station at each end and one in the middle.
    let ends: Vec<f64> = free(0.0, 0.0).iter().chain(free(3000.0, 0.0).iter()).copied().collect();
    let pv = a.preview_route(&ends, &[], 2, false);
    assert_eq!(pv[0], 1.0, "{}", a.issues());
    assert!((pv[1] - 3.0 * 37.5).abs() < 0.5, "cost {}", pv[1]);
    assert_eq!(a.add_route(&ends, &[], 2, false), 0, "{}", a.issues());
    assert_eq!(a.built_cost(), 0.0);
    assert!((a.blueprint_cost() - 112.5).abs() < 0.5);
    let nodes = a.nodes_info();
    let (n0, n1) = (nodes[0] as u32, nodes[10] as u32);
    let e = a.edges_info()[0] as u32;
    let s0 = tool_station(&mut a, n0, 200, "West");
    let s1 = tool_station(&mut a, n1, 200, "East");
    assert_eq!(a.add_station(2, e, 1500.0, 30.0, 200, "Middle".into()), 0, "{}", a.issues());
    let mid = a.nodes_info().chunks(10).find(|c| (c[1] - 1500.0).abs() < 1.0).unwrap()[0] as u32;
    let id = a.new_line_id();
    assert_eq!(a.set_line_with_trains(id, &[s0, mid, s1], 0, 0, 0, 0, 0xd7263d, "Line 1".into()), 0, "{}", a.issues());
    // by headway, 12, 8 and 4 an hour, with the trains those take (T-849)
    assert_eq!(a.set_auto_headway(id, 300, 450, 900), 0, "{}", a.issues());
    // Planned over blueprint: times shown, no trips.
    let info = a.lines_info();
    assert_eq!((info[2], info[3]), (1.0, 0.0));
    assert!(a.stop_times(id, 0, 0)[2] > 100.0);
    assert!(a.trips(8.0 * 3600.0).is_empty());
    assert!(a.can_undo());
    // Not enough money.
    a.set_cash(10.0);
    assert_eq!(a.construct_line(id), 1);
    assert!(a.issue_kinds().starts_with("Money:"));
    assert!(a.can_undo(), "a refused construct keeps the history");
    a.set_cash(6000.0);
    let trains = a.line_train_cost(id);
    assert!(trains > 0.0);
    let state = |a: &TrackApi| (a.save(), a.phases(), a.w.svc.spans.clone(), a.cash(), a.fleet(), a.can_undo(), a.can_redo());
    let before = state(&a);
    for looks in 0.. {
        use crate::track::scans::{self, Scan};
        scans::take();
        a.begin_question();
        let rows = crate::track::hover::with_looks(looks, || a.blueprint_quote());
        let off = a.end_question();
        assert_eq!(scans::take()[Scan::TotalCost as usize], 0, "quote after {looks} looks");
        super::kept_tests::same(&mut a, "after a blueprint question");
        assert_eq!(state(&a), before, "blueprint after {looks} looks");
        if !off {
            assert!(looks > 0 && rows.len() > 1);
            break;
        }
        assert!(rows.is_empty(), "a cancelled price ran the refusal path");
    }
    let quote = a.blueprint_cost_items();
    let total: f64 = quote.chunks_exact(7).map(|r| r[6]).sum();
    assert!((total - (a.blueprint_cost() + trains)).abs() < 1e-8);
    assert_eq!(quote.chunks_exact(7).filter(|r| r[0] == 1.0).map(|r| r[5]).sum::<f64>(), 3.0);
    assert_eq!(a.construct_line(id), 0, "{}", a.issues());
    assert!((total - a.last_charge()).abs() < 1e-8, "quote must include the actual fleet charge");
    assert!(a.blueprint_cost_items().is_empty());
    // Construction plus the trains its busiest schedule needs (T-028).
    assert_eq!(a.fleet(), cars_needed(&a.w)[0]);
    assert!((a.fleet() as f64 * CAR_PRICE - trains).abs() < 1e-9);
    // three stations at grade, 75 each (T-1267), 3 km of double track, and the two turnbacks: each a 58.13 m crossover
    // (single track, 0.6 of double's price) and the two junctions at its ends
    let xo = 0.11626 * 37.5 * 0.6 + 4.0 * crate::track::cost::junction_cost(Lv::GROUND, false, false);
    assert!((xo - 40.11585).abs() < 1e-9, "{xo}");
    assert!((6000.0 - a.cash() - (112.5 + 225.0 + xo + trains)).abs() < 1e-9, "paid {}", 6000.0 - a.cash());
    assert!((a.last_charge() - (112.5 + 225.0 + xo + trains)).abs() < 1e-9);
    assert!(!a.can_undo(), "construct is final");
    // More trains an hour buys more trains; short of money it is refused and nothing changes.
    let (fleet, cash) = (a.fleet(), a.cash());
    a.set_cash(1.0);
    assert_eq!(a.set_auto_headway(id, 120, 450, 900), 1);
    assert!(a.issue_kinds().starts_with("Money:"), "{}", a.issue_kinds());
    assert_eq!((a.fleet(), a.lines_info()[5]), (fleet, 12.0));
    // A sandbox (T-728) refuses nothing for money; the cash still pays, into the red.
    a.set_unlimited(true);
    assert_eq!(a.set_auto_headway(id, 120, 450, 900), 0, "{}", a.issues());
    assert!(a.fleet() > fleet && a.last_train_charge() > 0.0);
    assert!((a.cash() - (1.0 - a.last_train_charge())).abs() < 1e-9 && a.cash() < 0.0);
    a.set_unlimited(false);
    a.set_cash(cash - a.last_train_charge());
    // Fewer trains keeps the cars; going back up again is free, and so is undo / redo.
    let (fleet, cash) = (a.fleet(), a.cash());
    assert_eq!(a.set_auto_headway(id, 300, 450, 900), 0);
    assert_eq!(a.undo(), 0);
    assert_eq!(a.redo(), 0);
    assert_eq!(a.set_auto_headway(id, 120, 450, 900), 0);
    assert_eq!((a.fleet(), a.cash()), (fleet, cash));
    // Running cost (T-807, T-867, T-8182): 4 a train-km plus 2.50 a car-km, trains an hour both ways times length.
    let len_km = a.lines_info()[9] / 1000.0;
    let cars = a.lines_info()[21];
    // (a train every 2 minutes asked; one platform at each end turns 15 an hour, T-517)
    let train_km = a.lines_info()[5] * 2.0 * len_km;
    let train = TrainType::Train.spec();
    assert_eq!((train.run_train_km, train.run_car_km), (4.0, 2.5));
    // (`upkeep_is_cheaper_for_track_that_stays_on_the_ground` has the station rates' figures)
    let r = crate::track::params::upkeep_rates();
    assert_eq!(a.money_params(), vec![CAR_PRICE, 2.5, ECONOMY, 4.0, 3.75, 3.5, 5.0, 350.0, r.station, 0.6, 1.5, 0.6, 6.0, 30.0, BUS_ROUTE_COST_PER_KM, 500.0, 1000.0, 1300.0, 8.0, 30.0, r.port, 10.0, r.station_under, 0.6, 15.0, 30.0, 50.0, 75.0, BRT_COST_PER_KM, UPKEEP_BRT_KM, crate::track::streets::lane_kmh(true), 0.002, 0.9, 8.0, r.stop, r.bus_station, r.rider, r.rider_stop, r.rider_bus]);
    // (stops about 1.4 km apart are too close for the trains' top speed)
    let saving = a.lines_info()[26];
    assert!(saving > 0.04 && saving < 0.10, "{saving}");
    assert!((run_hour(&a, 0) - (4.0 * train_km + 2.5 * train_km * cars) * (1.0 - saving) * ECONOMY / 1e6).abs() < 1e-9);
    // Upkeep (T-867, T-1931, T-7997): $15k a km of double track on the ground and a station's rate at
    // grade a game day, all on the one line; built track no line uses goes to the rest.
    let up = a.upkeep();
    // (and the turnbacks' 116.26 m of crossover at 0.6 of that; the line turns over the west crossover, not the 58.13 m
    // double stub beside it, which goes to the rest with the east crossover no train runs)
    assert!((up[3] - 3.11626).abs() < 1e-9 && up[4] == 3.0, "{up:?}");
    let km = 0.015;
    assert!((up[1] - km * (3.0 + 0.11626 * 0.6)).abs() < 1e-9 && (up[2] - 3.0 * r.station * ECONOMY / 1e6).abs() < 1e-9);
    let shares = a.line_upkeep(&[8.0, 10.0, 6.0]);
    assert_eq!(shares.len(), 4, "{shares:?}");
    assert_eq!(shares[0], id as f64);
    assert!((shares[3] - 0.05813 * km * 1.6).abs() < 1e-9 && (shares[1] + shares[3] - up[0]).abs() < 1e-9, "{shares:?}");
    // In debt, edits that cost nothing still go through.
    a.set_cash(-50.0);
    assert_eq!(a.set_auto_headway(id, 180, 450, 900), 0, "{}", a.issues());
    assert_eq!(a.blueprint_cost(), 0.0);
    let info = a.lines_info();
    assert_eq!(info[3], 1.0, "running");
    assert!(!a.trips(8.0 * 3600.0).is_empty());
    // T-2603: one line's trips over a window are the drawn trips of each hour in it
    let t0 = 8.0 * 3600.0;
    let (from, to) = crate::track::service::hour_window(t0);
    let one = a.line_trips(id, from, to);
    let all = a.trips(t0);
    let stride = a.line_trip_stride() as usize;
    assert_eq!(one.len() / stride, all.len() / 4, "{one:?} {all:?}");
    for (x, y) in one.chunks(stride).zip(all.chunks(4)) {
        assert_eq!(x[0] as f32, y[0]);
        assert!((x[1] - t0 - y[1] as f64).abs() < 0.01 && (x[2] - t0 - y[2] as f64).abs() < 0.01, "{x:?} {y:?}");
    }
    assert!(a.line_trips(id, t0, t0 + 4.0 * 3600.0).len() > one.len());
    assert!(a.line_trips(id + 1, t0, t0 + 3600.0).is_empty());
    // Removing constructed track refunds nothing and breaks the line.
    let cash = a.cash();
    // pick a mainline edge between stations (not a turnback stub carrying a station)
    let e0 = a.edges_info().chunks(EDGE_INFO_STRIDE).map(|c| c[0] as u32)
        .find(|&e| a.w.net.edge_tracks[e as usize] == 2 && a.w.net.stops_cut_on(e).next().is_none() && !a.w.net.is_station(a.w.net.edge_a[e as usize]) && !a.w.net.is_station(a.w.net.edge_b[e as usize]))
        .unwrap();
    assert_eq!(a.delete_edge(e0), 0, "{}", a.issues());
    // (its services worked out after its answer, as the clock worker does before its state: T-4272)
    a.settle_owed();
    assert_eq!(a.cash(), cash);
    assert!(a.trips(8.0 * 3600.0).is_empty());
}

#[test]
fn blueprint_switched_off_is_skipped_saved_and_undone() {
    let mut a = api();
    a.set_cash(6000.0);
    for y in [0.0, 5000.0] {
        let ends: Vec<f64> = free(0.0, y).iter().chain(free(2000.0, y).iter()).copied().collect();
        assert_eq!(a.add_route(&ends, &[], 2, false), 0, "{}", a.issues());
    }
    let nodes = a.nodes_info();
    let n0 = nodes[0] as u32;
    let n0 = tool_station(&mut a, n0, 200, "A");
    let edges: Vec<u32> = a.edges_info().chunks(EDGE_INFO_STRIDE).map(|c| c[0] as u32).collect();
    let all = a.blueprint_cost();
    let first = a.blueprint_cost_items().chunks_exact(7).map(|r| r[6]).sum::<f64>();
    assert!((all - first).abs() < 1e-8);
    // switch the second route off: the quote drops by its track, the station stays
    assert_eq!(a.set_blueprint_off(&edges[1..], &[], true), 0, "{}", a.issues());
    assert_eq!(a.off_edges(), edges[1..].to_vec());
    let quote: f64 = a.blueprint_cost_items().chunks_exact(7).map(|r| r[6]).sum();
    assert!(quote < first - 25.0, "{quote} vs {first}");
    // the same again changes nothing; switching the station off drops its price too
    assert_eq!(a.set_blueprint_off(&edges[1..], &[], true), 1);
    assert_eq!(a.set_blueprint_off(&[], &[n0], true), 0);
    assert_eq!(a.off_stations(), vec![n0]);
    assert!(a.blueprint_cost_items().chunks_exact(7).map(|r| r[6]).sum::<f64>() < quote - 1.0);
    // saved and loaded
    let snapshot = a.save();
    let mut b = api();
    assert!(b.load(&snapshot));
    assert_eq!(b.off_edges(), edges[1..].to_vec());
    assert_eq!(b.off_stations(), vec![n0]);
    // undo puts the station back
    assert_eq!(a.undo(), 0);
    assert!(a.off_stations().is_empty());
    // Construct builds only what is on, and clears nothing else
    let quoted = a.blueprint_quote();
    let quote2: f64 = quoted[1..].chunks_exact(7).map(|r| r[6]).sum();
    assert!((quote2 - quote).abs() < 1e-8, "the first switch-off left the station on");
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let left = a.blueprint_cost();
    assert!((quoted[0] - left).abs() < 1e-8, "off={} left={left}", quoted[0]);
    assert!((a.last_charge() - quote2).abs() < 1e-6, "charge {} quote {}", a.last_charge(), quote2);
    assert!(a.blueprint_cost_items().is_empty());
    assert!(a.built_cost() > 0.0 && a.blueprint_cost() > 0.0, "the switched off track is still blueprint");
    assert_eq!(a.off_edges(), edges[1..].to_vec());
    // building a switched off piece by hand clears the switch
    assert_eq!(a.construct(&edges[1..], &[]), 0, "{}", a.issues());
    assert!(a.off_edges().is_empty());

    // unbuilt station piece cost matches station_price + upgrades_cost and Construct quote
    let mut c = crate::track::wasm::test_util::scenes::straight(2, 1600.0, &[]).a;
    let e = crate::track::wasm::test_util::scenes::piece_near(&c, 800.0, 0.0);
    assert_eq!(c.add_station_as(3, e, 800.0, 0.0, 120, "Mid".into(), crate::track::wasm::test_util::scenes::TEMPLATE_ISLAND, 2, 800.0, 0.0), 0, "{}", c.issues());
    let st = crate::track::wasm::test_util::scenes::station_named(&c, "Mid");
    assert_eq!(c.set_station_upgrade(&[st], crate::track::upgrades::WAITING_ROOM, true), 0, "{}", c.issues());
    let expected = c.w.net.station_build_price(st) + c.w.net.upgrades_cost(st as usize);
    let pieces = c.blueprint_piece_costs();
    let row = pieces.chunks_exact(5).find(|r| r[0] == 1.0 && r[1] == st as f64).expect("station piece row");
    assert!((row[3] - expected).abs() < 1e-9, "piece {} vs station_price+upgrades {}", row[3], expected);
    let pieces_sum: f64 = pieces.chunks_exact(5).filter(|r| r[4] > 0.5).map(|r| r[3]).sum();
    let items_sum: f64 = c.blueprint_cost_items().chunks_exact(7).map(|r| r[6]).sum();
    assert!((pieces_sum - items_sum).abs() < 1e-6, "pieces {pieces_sum} vs items {items_sum}");
    assert!((pieces_sum - c.blueprint_cost()).abs() < 1e-6, "pieces {pieces_sum} vs quote {}", c.blueprint_cost());
}

#[test]
fn junction_inspector_and_delay_split() {
    let mut a = api();
    let ends: Vec<f64> = free(0.0, 0.0).iter().chain(free(6000.0, 0.0).iter()).copied().collect();
    assert_eq!(a.add_route(&ends, &[], 2, false), 0);
    let e = a.edges_info()[0];
    let ends = [2.0, e, 3000.0, 5.0, 0.0, 0.0, 0.0, 5000.0, 2500.0, 0.0];
    assert_eq!(a.add_route(&ends, &[], 2, false), 0, "{}", a.issues());
    let node_at = |a: &TrackApi, x: f64, y: f64| a.nodes_info().chunks(10).find(|c| (c[1] - x).abs() < 1.0 && (c[2] - y).abs() < 1.0).unwrap()[0] as u32;
    let (w, east, branch) = (node_at(&a, 0.0, 0.0), node_at(&a, 6000.0, 0.0), node_at(&a, 5000.0, 2500.0));
    let j = a.nodes_info().chunks(10).find(|c| c[4] == 3.0).unwrap()[0] as u32;
    let [w, east, branch] = [w, east, branch].map(|s| tool_station(&mut a, s, 200, "S"));
    let l1 = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l1, &[w, east], 15, 8, 4, 0, 0xff0000, "Main".into()), 0, "{}", a.issues());
    let l2 = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l2, &[w, branch], 18, 8, 4, 0, 0x0000ff, "Branch".into()), 0, "{}", a.issues());
    // by headway, 15 an hour each asked at high (what each gets, 8 minutes, is a headway the box can show)
    assert_eq!(a.set_auto_headway(l1, 240, 450, 900), 0, "{}", a.issues());
    assert_eq!(a.set_auto_headway(l2, 240, 450, 900), 0, "{}", a.issues());
    let flyover = a.flyover_cost(j);
    assert!(flyover > 0.0);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert!((a.flyover_cost(j) - flyover).abs() < 1e-9, "the same price built or not");
    let v = a.junction_info(j);
    // T-5462: both lines turn back at W over the one auto crossover there, whose terminus takes 15 an hour in all, so
    // T-517's fill shares that out (15 + 15 asked would fill it twice over)
    let rate = |l: u32| a.w.net.line_tph[l as usize][a.w.net.row_slot(l as usize, 0)] as f64;
    assert!((rate(l1) + rate(l2) - 15.0).abs() < 1e-3 && rate(l1) < 15.0 && rate(l2) < 18.0, "{} + {}", rate(l1), rate(l2));
    let np = v[0] as usize;
    assert_eq!(np, 3);
    let mut i = 1 + np * 4;
    let nm = v[i] as usize;
    i += 1;
    assert_eq!(nm, 4, "each line both ways");
    let mut crossing = 0;
    let mut delayed = 0;
    for _ in 0..nm {
        let tph = v[i + 2];
        let delay = v[i + 5];
        let nl = v[i + 11] as usize;
        assert_eq!(nl, 1);
        assert_eq!(tph, rate(v[i + 12] as u32), "a move's rate is its line's");
        let nc = v[i + 12 + nl] as usize;
        crossing += nc;
        if delay > 0.0 {
            delayed += 1;
        }
        i += 13 + nl + nc;
    }
    assert_eq!(i, v.len());
    // one crossing pair (SPEC 6.2: a double-track Y has one), seen from both moves
    assert_eq!(crossing, 2);
    assert!(delayed >= 1);
    // the round trip splits into running, dwell, turnaround and delay
    let s = a.line_summary(l1);
    let dd = a.line_dwell_split(l1);
    let delay = s[2];
    assert!(delay > 0.0 || a.line_summary(l2)[2] > 0.0);
    assert!(s[0] - dd[0] - dd[1] - delay > 0.0);
    assert!((dd[1] - 360.0).abs() < 1e-9);
    let worst = a.line_delays(l2, 0);
    assert!(worst.is_empty() || worst[4] > 0.0);
    // the main line's route shows the flat junction between its two stops, with the branch line there
    let m = a.line_marks(l1);
    assert_eq!(m.len(), 7, "{m:?}");
    assert_eq!((m[0], m[1], m[5], m[6]), (4.0, 0.0, 1.0, l2 as f64));
    assert!(m[2] > 0.0 && m[2] < 1.0);

    // T-8100: a line on other tracks of the main line's way through, crossing nothing, has a row of its own
    let mut a = api();
    let ends: Vec<f64> = free(0.0, 0.0).iter().chain(free(6000.0, 0.0).iter()).copied().collect();
    assert_eq!(a.add_route(&ends, &[], 4, false), 0);
    let e = a.edges_info()[0];
    let ends = [2.0, e, 3000.0, 5.0, 0.0, 0.0, 0.0, 5000.0, 2500.0, 0.0];
    assert_eq!(a.add_route(&ends, &[], 2, false), 0, "{}", a.issues());
    let (w, east, branch) = (node_at(&a, 0.0, 0.0), node_at(&a, 6000.0, 0.0), node_at(&a, 5000.0, 2500.0));
    let j = a.nodes_info().chunks(10).find(|c| c[4] == 3.0).unwrap()[0] as u32;
    let [w, east, branch] = [w, east, branch].map(|s| tool_station(&mut a, s, 200, "S"));
    let line = |a: &mut TrackApi, to: u32, name: &str| {
        let l = a.new_line_id();
        assert_eq!(a.set_line_with_trains(l, &[w, to], 2, 2, 2, 0, 0xff0000, name.into()), 0, "{}", a.issues());
        // 4 an hour each: the three together stay under the 15 their shared terminus takes
        assert_eq!(a.set_auto_headway(l, 900, 900, 900), 0, "{}", a.issues());
        l
    };
    let main = line(&mut a, east, "Main");
    line(&mut a, branch, "Branch");
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    // (way through, [trains an hour, delay, utilisation] by row, lines, crossing count)
    let rows = |a: &TrackApi| {
        let v = a.junction_info(j);
        let mut i = 2 + v[0] as usize * 4;
        (0..v[i - 1] as usize)
            .map(|_| {
                let nl = v[i + 11] as usize;
                let nc = v[i + 12 + nl] as usize;
                let row = ((v[i] as u32, v[i + 1] as u32), v[i + 2..i + 11].to_vec(), v[i + 12..i + 12 + nl].to_vec(), nc);
                i += 13 + nl + nc;
                row
            })
            .collect::<Vec<_>>()
    };
    let before = rows(&a).into_iter().find(|r| r.2 == [main as f64] && r.3 > 0).expect("the main line crosses one way");
    assert!(before.1[3] > 0.0, "and waits for it");
    let beside = line(&mut a, east, "Beside");
    let piece = crate::track::wasm::test_util::edge_at(&a, 1500.0);
    assert_eq!(a.add_line_via(beside, piece, 2, 0.5), 0, "{}", a.issues());
    a.construct_all();
    let after = rows(&a);
    let own = after.iter().find(|r| r.0 == before.0 && r.2 == [beside as f64]).expect("a row of its own");
    assert!(own.1[3..].iter().all(|&x| x == 0.0) && own.3 == 0, "{own:?}");
    let kept = after.iter().find(|r| r.0 == before.0 && r.2 == [main as f64]).expect("the main line's row");
    assert!(kept.3 == before.3 && kept.1.iter().zip(&before.1).all(|(x, y)| (x - y).abs() < 1e-3), "{before:?} -> {kept:?}");
}

#[test]
fn t6522_train_at_line_end_stands_only_on_built_track() {
    use crate::track::params::CAR_LEN;
    use crate::track::wasm::test_util::{api_no_auto, draw_xo, edge_at, scenes::{piece_near, station_named, straight, straight_on, TEMPLATE_SIDE}};

    let end_shorts = |a: &TrackApi, l: u32| -> (f64, f64) {
        let ls = &a.w.svc.lines[l as usize];
        let r0 = &ls.runs[0];
        let r1 = &ls.runs[1];
        let last0 = r0.stop_s.len() - 1;
        let s0 = r0.node_s[r0.stop_idx[last0] as usize] - r0.stop_s[last0];
        let s1 = r1.stop_s[0] - r1.node_s[r1.stop_idx[0] as usize];
        (s0, s1)
    };

    let mut s = straight(2, 3000.0, &[(300.0, "W 2nd St")]);
    let mut a = s.a;
    for x in [1100.0, 2030.0] {
        assert_eq!(a.add_point(edge_at(&a, x), x, 0.0), 0, "{}", a.issues());
    }
    assert_eq!(a.add_station_as(3, edge_at(&a, 2000.0), 2000.0, 0.0, 120, "Av E".into(), TEMPLATE_SIDE, 2, 2000.0, 0.0), 0, "{}", a.issues());
    let av = station_named(&a, "Av E");
    s.stations.push(av);
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &s.stations, 6, 2, 1, 0, 0, "Line 1".into()), 0, "{}", a.issues());

    // Planned line preview stands at the middle even with 6 cars.
    assert!(!a.w.svc.lines[l as usize].running);
    let (s0, s1) = end_shorts(&a, l);
    assert!(s0.abs() < 1e-6 && s1.abs() < 1e-6, "planned preview stood short: ({s0}, {s1})");

    // Build the route, both stations and the trains, leaving the far piece planned.
    let past = edge_at(&a, 2050.0);
    assert_eq!(a.set_blueprint_off(&[past], &[], true), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert!(!a.w.net.edge_built[past as usize]);
    assert!(a.w.svc.lines[l as usize].running && a.line_running(l));

    // Short trains (3 cars = 60 m, half = 30 m <= 30 m built past middle) don't move.
    assert_eq!(a.set_line_cars(l, 3), 0, "{}", a.issues());
    let (s0, s1) = end_shorts(&a, l);
    assert!(s0.abs() < 1e-6 && s1.abs() < 1e-6, "3-car train stood short: ({s0}, {s1})");

    // Longer trains (4 and 6 cars) stand back so their front is at the joint in both runs, without cutting cars.
    for cars in [4u8, 6] {
        assert_eq!(a.set_line_cars(l, cars), 0, "{}", a.issues());
        assert!(a.w.svc.lines[l as usize].running && a.line_running(l));
        assert_eq!(a.w.svc.lines[l as usize].cars, cars as u32);
        let want = cars as f64 * CAR_LEN / 2.0 - 30.0;
        let (s0, s1) = end_shorts(&a, l);
        assert!((s0 - want).abs() < 1e-6 && (s1 - want).abs() < 1e-6, "{cars} cars: want {want}, got ({s0}, {s1})");
    }
    // Undoing an edit that moved the stand point restores where they stood.
    assert_eq!(a.undo(), 0);
    let (s0, s1) = end_shorts(&a, l);
    assert!((s0 - 10.0).abs() < 1e-6 && (s1 - 10.0).abs() < 1e-6, "after undo cars: ({s0}, {s1})");
    assert_eq!(a.set_line_cars(l, 6), 0, "{}", a.issues());

    // Lengthening both built stations (Av E over planned track): line keeps running, trains grow, front stays at joint.
    assert_eq!(a.set_line_cars(l, 0), 0, "{}", a.issues());
    assert_eq!(a.set_station_props(s.stations[0], 200, "W 2nd St".into()), 0, "{}", a.issues());
    assert_eq!(a.set_station_props(av, 200, "Av E".into()), 0, "{}", a.issues());
    assert!(!a.w.net.edge_built[past as usize]);
    assert!(a.w.svc.lines[l as usize].running && a.line_running(l));
    assert_eq!(a.w.svc.lines[l as usize].cars, 10);
    let want = 10.0 * CAR_LEN / 2.0 - 30.0;
    let (s0, s1) = end_shorts(&a, l);
    assert!((s0 - want).abs() < 1e-6 && (s1 - want).abs() < 1e-6, "after lengthen: want {want}, got ({s0}, {s1})");

    // Constructing the far piece puts trains back at the middle in that same edit, matching a fresh build.
    assert_eq!(a.set_blueprint_off(&[past], &[], false), 0, "{}", a.issues());
    assert_eq!(a.construct(&[past], &[]), 0, "{}", a.issues());
    let (s0, s1) = end_shorts(&a, l);
    assert!(s0.abs() < 1e-6 && s1.abs() < 1e-6, "after construct: ({s0}, {s1})");
    assert!(crate::track::service::laid_afresh(&a.w.net, l, &a.w.svc.lines[l as usize]));

    // Planned track only beside the line's own: with one of the far piece's two tracks planned,
    // trains at a Terminal stand short on both platforms.
    let mut a = straight(1, 3000.0, &[]).a;
    for x in [1100.0, 2030.0] {
        assert_eq!(a.add_point(piece_near(&a, x, 0.0), x, 0.0), 0, "{}", a.issues());
    }
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let (e0, e1, past) = (piece_near(&a, 300.0, 0.0), piece_near(&a, 2000.0, 0.0), piece_near(&a, 2050.0, 0.0));
    assert_eq!(a.add_track(&[e0, e1, past], 1), 0, "{}", a.issues());
    let (e0, e1) = (piece_near(&a, 300.0, 0.0), piece_near(&a, 2000.0, 0.0));
    assert_eq!(a.construct(&[e0, e1], &[]), 0, "{}", a.issues());
    assert_eq!(a.add_station_as(3, piece_near(&a, 300.0, 0.0), 300.0, 0.0, 120, "W 2nd St".into(), TEMPLATE_SIDE, 2, 300.0, 0.0), 0, "{}", a.issues());
    assert_eq!(a.add_station_as(3, piece_near(&a, 2000.0, 0.0), 2000.0, 0.0, 120, "Av E".into(), TEMPLATE_SIDE, 2, 2000.0, 0.0), 0, "{}", a.issues());
    let (w2, av) = (station_named(&a, "W 2nd St"), station_named(&a, "Av E"));
    assert_eq!(a.construct(&[], &[w2, av]), 0, "{}", a.issues());
    assert_eq!(a.set_station_upgrade(&[av], crate::track::upgrades::TERMINAL, true), 0, "{}", a.issues());
    let (w2, av) = (station_named(&a, "W 2nd St"), station_named(&a, "Av E"));
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &[w2, av], 6, 2, 1, 0, 0, "Line T".into()), 0, "{}", a.issues());
    let past = piece_near(&a, 2050.0, 0.0);
    // The Terminal upgrade and the line lay blueprint turnback crossovers; build them, but keep `past`'s second track planned.
    let unbuilt: Vec<u32> = (0..a.w.net.edge_count() as u32).filter(|&e| a.w.net.edge_ok(e) && !a.w.net.edge_built[e as usize] && e != past).collect();
    if !unbuilt.is_empty() {
        assert_eq!(a.construct(&unbuilt, &[]), 0, "{}", a.issues());
    }
    let (av, past) = (station_named(&a, "Av E"), piece_near(&a, 2050.0, 0.0));
    let home = a.w.net.anchor_of(av).unwrap().0;
    assert_eq!(a.w.net.anchor_keys(av, home).len(), 2);
    assert!(a.w.net.edge_built[past as usize]);
    assert!(a.w.net.edge_recs[past as usize].recs().iter().any(|r| r.planned));
    assert!(a.w.svc.lines[l as usize].running && a.line_running(l));
    let (s0, s1) = end_shorts(&a, l);
    assert!((s0 - 30.0).abs() < 1e-6 && (s1 - 30.0).abs() < 1e-6, "terminal with one planned track: ({s0}, {s1})");

    // Unchanged: a line whose trains go on past the last platform to turn stands at the middle, even when a
    // third platform track on the far piece is still planned (so `built_past` is Some and only the carries-on check yields 0).
    // The crossover has a 50 m tail past it and goes in on the two built tracks first; the third track is built
    // up to the joint at 2530 inside the platform and planned from there to the crossover.
    let mut a = straight_on(api_no_auto(), 2, 2770.0, &[(500.0, "S0"), (1500.0, "S1")]).a;
    for x in [2000.0, 2530.0] {
        assert_eq!(a.add_point(piece_near(&a, x, 0.0), x, 0.0), 0, "{}", a.issues());
    }
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let xos = [draw_xo(&mut a, 420.0, -2.0, 350.0, 2.0), draw_xo(&mut a, 2650.0, 2.0, 2720.0, -2.0)];
    assert_eq!(a.construct(&xos, &[]), 0, "{}", a.issues());
    let (e1, past) = (piece_near(&a, 2300.0, 0.0), piece_near(&a, 2550.0, 0.0));
    assert_eq!(a.add_track(&[e1, past], 1), 0, "{}", a.issues());
    assert_eq!(a.construct(&[piece_near(&a, 2300.0, 0.0)], &[]), 0, "{}", a.issues());
    assert_eq!(a.add_station_as(3, piece_near(&a, 2500.0, 0.0), 2500.0, 0.0, 120, "S2".into(), TEMPLATE_SIDE, 3, 2500.0, 0.0), 0, "{}", a.issues());
    let (s0, s1, av) = (station_named(&a, "S0"), station_named(&a, "S1"), station_named(&a, "S2"));
    assert_eq!(a.w.net.anchor_keys(av, a.w.net.anchor_of(av).unwrap().0).len(), 3);
    assert_eq!(a.construct(&[], &[av]), 0, "{}", a.issues());
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &[s0, s1, av], 6, 2, 1, 0, 0, "Line Past".into()), 0, "{}", a.issues());
    let unbuilt: Vec<u32> = (0..a.w.net.edge_count() as u32).filter(|&e| a.w.net.edge_ok(e) && !a.w.net.edge_built[e as usize]).collect();
    if !unbuilt.is_empty() {
        assert_eq!(a.construct(&unbuilt, &[]), 0, "{}", a.issues());
    }
    let av = station_named(&a, "S2");
    assert!(a.w.svc.lines[l as usize].running && a.line_running(l));
    let path = a.w.net.line_path(l);
    let back = a.w.net.back_path(l).unwrap();
    let last = *path.last().unwrap();
    assert!(!a.w.net.turns_back(last, back[0]), "trains carry on past S2 to turn");
    let side = usize::from(crate::track::net::path_dir(last) == 0);
    assert!(a.w.net.built_past(av, side).is_some_and(|b| (b - 30.0).abs() < 1e-6), "expected built_past=30m, got {:?}", a.w.net.built_past(av, side));
    let (s0, s1) = end_shorts(&a, l);
    assert!(s0.abs() < 1e-6 && s1.abs() < 1e-6, "turning past end stood short: ({s0}, {s1})");
}

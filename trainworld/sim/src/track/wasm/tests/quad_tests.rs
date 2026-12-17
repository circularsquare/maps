use super::*;

/// T-244: dragging a corner of a piece moves the joints next to it along, so the stroke
/// reshapes as if it were still one edge.
#[test]
fn reshaping_a_piece_moves_its_joints() {
    let (ends, pis) = stroke(&|_| 0);
    let mut a = api();
    a.set_auto_crossovers(false);
    assert_eq!(a.add_route(&ends, &pis, 2, false), 0, "{}", a.issues());
    let edges = live_edges(&a);
    let mid = edges[1];
    let moved = [2700.0, -900.0, 0.0, 0.0];
    let pv = a.preview_edge(mid, &moved);
    assert_eq!(pv[0], 1.0, "{}", a.issues());
    assert_eq!(a.preview_render_speeds().len(), (pv.len() - 5 - 4 * pv[3] as usize) / 3 - 1);
    assert_eq!(a.set_edge_pis(mid, &moved), 0, "{}", a.issues());
    let mut whole = pis.clone();
    whole[4..8].copy_from_slice(&moved);
    let (b, e) = one_edge(&whole);
    same_track(&a, &b, e, 0.01);
    assert_eq!(live_edges(&a), edges, "the same pieces");
    assert_eq!(a.undo(), 0);
    let (b, e) = one_edge(&pis);
    same_track(&a, &b, e, 0.005);
    // a joint drags like any blueprint node, keeping its heading
    let j = a.w.net.edge_b[edges[0] as usize];
    let (x, y) = (a.w.net.node_x[j as usize], a.w.net.node_y[j as usize]);
    assert_eq!(a.move_node(j, x + 40.0, y + 60.0), 0, "{}", a.issues());
    // a line still routes over the pieces through the joints
    let end = |t: &TrackApi, x: f64| t.nodes_info().chunks(10).find(|c| (c[1] - x).abs() < 1e-6).unwrap()[0] as u32;
    let (w, east) = (end(&a, 0.0), end(&a, 7600.0));
    assert_eq!(a.add_station(1, w, 0.0, 0.0, 200, "West".into()), 0);
    assert_eq!(a.add_station(1, east, 0.0, 0.0, 200, "East".into()), 0);
    let id = a.new_line_id();
    assert_eq!(a.set_line_with_trains(id, &[w, east], 6, 4, 2, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
    assert!(a.line_path(id).len() >= 4 && !a.w.net.line_broken[id as usize]);
}

/// T-1161: removing the piece past a station on the track's last stretch stops at the platform's
/// far end, so the station stays where it was; between two stations both keep theirs.
#[test]
fn removing_past_a_station_stops_at_its_platform_end() {
    for built in [false, true] {
        let mut a = api();
        a.set_cash(1e6);
        let ends: Vec<f64> = free(0.0, 0.0).iter().chain(free(4000.0, 0.0).iter()).copied().collect();
        assert_eq!(a.add_route(&ends, &[], 2, false), 0, "{}", a.issues());
        for x in [1000.0, 3000.0] {
            let e = (0..a.w.net.edge_count() as u32).find(|&e| {
                let n = &a.w.net;
                n.edge_ok(e) && n.node_x[n.edge_a[e as usize] as usize] < x && n.node_x[n.edge_b[e as usize] as usize] > x
            }).unwrap();
            // (stations splitting the track, as placed before T-4037: removing the piece past an anchor takes the whole
            // piece until a removal can name a part, T-4627)
            assert_eq!(a.add_station(4, e, x, 0.0, 200, format!("S{x}")), 0, "{}", a.issues());
        }
        if built {
            assert_eq!(a.construct_all(), 0, "{}", a.issues());
        }
        let station = |t: &TrackApi, x: f64| (0..t.w.net.node_count() as u32).find(|&n| t.w.net.node_ok(n) && t.w.net.platform_len(n) > 0 && (t.w.net.node_x[n as usize] - x).abs() < 1e-6).unwrap();
        let edge_between = |t: &TrackApi, p: u32, q: u32| live_edges(t).into_iter().find(|&e| {
            let (ea, eb) = (t.w.net.edge_a[e as usize], t.w.net.edge_b[e as usize]);
            (ea == p && eb == q) || (ea == q && eb == p)
        }).unwrap();
        let loose = |t: &TrackApi| -> Vec<f64> {
            let mut v: Vec<f64> = (0..t.w.net.node_count() as u32).filter(|&n| t.w.net.node_ok(n) && t.w.net.node_ports[n as usize].n == 1).map(|n| t.w.net.node_x[n as usize]).collect();
            v.sort_by(f64::total_cmp);
            v
        };
        let (s1, s3) = (station(&a, 1000.0), station(&a, 3000.0));
        let far = (0..a.w.net.node_count() as u32).find(|&n| a.w.net.node_ok(n) && a.w.net.node_x[n as usize] == 4000.0).unwrap();
        // the last stretch, past the station at 3 km
        assert_eq!(a.delete_edge(edge_between(&a, s3, far)), 0, "{}", a.issues());
        assert_eq!(a.w.net.node_x[s3 as usize], 3000.0, "the station keeps its place");
        assert_eq!(a.w.net.node_ports[s3 as usize].n, 2);
        let ends = loose(&a);
        assert_eq!(ends.len(), 2, "{ends:?}");
        let past = ends[1] - 3000.0 - 100.0;
        assert!(past > 1.0 && past <= super::links::STATION_TRIM_MARGIN_M + 0.01, "track ends {past} m past the platform");
        // between the two stations: both stay, with the platform's length of track past each
        let mid = edge_between(&a, s1, s3);
        assert_eq!(a.delete_edge(mid), 0, "{}", a.issues());
        assert_eq!((a.w.net.node_x[s1 as usize], a.w.net.node_x[s3 as usize]), (1000.0, 3000.0));
        assert_eq!((a.w.net.node_ports[s1 as usize].n, a.w.net.node_ports[s3 as usize].n), (2, 2));
        let ends = loose(&a);
        assert_eq!(ends.len(), 4, "{ends:?}");
        assert!(ends[1] > 1101.0 && ends[1] <= 1104.01 && ends[2] < 2899.0 && ends[2] >= 2895.99, "{ends:?}");
        if !built {
            // undone in two steps, back to the whole track
            assert_eq!(a.undo(), 0);
            assert_eq!(a.undo(), 0);
            assert_eq!(loose(&a), [0.0, 4000.0]);
        }
    }
}

/// T-1667: track drawn on from a station at a dead end, at either end of its edge, leaves the
/// platform where it was: the station's node moves back to the platform's middle, keeping its id
/// and its line, and the new track starts from the old end.
#[test]
fn drawing_on_from_a_dead_end_station_keeps_its_platform() {
    for (built, from_a) in [(false, false), (true, false), (false, true), (true, true)] {
        let mut a = api();
        a.set_cash(1e6);
        let ends: Vec<f64> = free(0.0, 0.0).iter().chain(free(1000.0, 0.0).iter()).copied().collect();
        assert_eq!(a.add_route(&ends, &[], 2, false), 0, "{}", a.issues());
        let node_at = |t: &TrackApi, x: f64| (0..t.w.net.node_count() as u32).find(|&n| t.w.net.node_ok(n) && (t.w.net.node_x[n as usize] - x).abs() < 1e-6).unwrap();
        let (s0, s1) = (node_at(&a, 0.0), node_at(&a, 1000.0));
        assert_eq!(a.add_station(1, s0, 0.0, 0.0, 120, "West".into()), 0, "{}", a.issues());
        assert_eq!(a.add_station(1, s1, 0.0, 0.0, 120, "East".into()), 0, "{}", a.issues());
        let l = a.new_line_id();
        assert_eq!(a.set_line_with_trains(l, &[s0, s1], 2, 0, 0, 30.0, 180.0, 0, 0xd7263d, "Line".into()), 0, "{}", a.issues());
        if built {
            assert_eq!(a.construct_all(), 0, "{}", a.issues());
        }
        let (st, x0, far) = if from_a { (s0, 0.0, -1500.0) } else { (s1, 1000.0, 2500.0) };
        let e: Vec<f64> = [1.0, st as f64, 0.0, 0.0, 0.0].iter().chain(free(far, 400.0).iter()).copied().collect();
        assert_eq!(a.add_route(&e, &[], 2, false), 0, "{}", a.issues());
        let back = if from_a { 60.0 } else { -60.0 };
        assert!((a.w.net.node_x[st as usize] - (x0 + back)).abs() < 2.01, "station at {}", a.w.net.node_x[st as usize]);
        assert_eq!(a.w.net.node_ports[st as usize].n, 2);
        assert_eq!(a.w.net.station_data(st).unwrap().built, built);
        let old_end = node_at(&a, x0 - back / 30.0);
        assert_eq!((a.w.net.node_ports[old_end as usize].n, a.w.net.platform_len(old_end)), (2, 0), "the route starts 2 m past the old end");
        assert_eq!(a.line_stops(l), [s0, s1]);
        assert!(!a.w.net.line_broken[l as usize]);
        let nodes: Vec<u32> = (0..a.w.net.node_count() as u32).filter(|&n| a.w.net.node_ok(n)).collect();
        let bad = a.w.net.validate(&live_edges(&a), &nodes, &[]);
        assert!(bad.is_empty(), "{bad:?}");
        assert_eq!(a.undo(), 0);
        assert_eq!((a.w.net.node_x[st as usize], a.w.net.node_ports[st as usize].n), (x0, 1), "one undo step");
    }
}

/// T-1805: blueprint off two lines' shared constructed track, branching mid-edge or crossing it
/// at grade, changes no train's run, so nothing goes to demand.
#[test]
fn blueprint_beside_shared_track_wakes_no_demand() {
    let mut a = api();
    a.set_auto_crossovers(false);
    a.set_cash(1e6);
    let ends: Vec<f64> = free(0.0, 0.0).iter().chain(free(6000.0, 0.0).iter()).copied().collect();
    assert_eq!(a.add_route(&ends, &[], 2, false), 0, "{}", a.issues());
    let nodes = a.nodes_info();
    let (n0, n1) = (nodes[0] as u32, nodes[10] as u32);
    assert_eq!(a.add_station(1, n0, 0.0, 0.0, 200, "West".into()), 0, "{}", a.issues());
    assert_eq!(a.add_station(1, n1, 0.0, 0.0, 200, "East".into()), 0, "{}", a.issues());
    let l4 = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l4, &[n0, n1], 8, 6, 4, 30.0, 180.0, 0, 0x00933c, "4".into()), 0);
    let l5 = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l5, &[n0, n1], 8, 6, 4, 30.0, 180.0, 0, 0x00933c, "5".into()), 0);
    assert_eq!(a.construct_line(l4), 0, "{}", a.issues());
    let times = |a: &TrackApi| [a.stop_times(l4, 0, 0), a.stop_times(l5, 0, 0), a.stop_times(l4, 1, 1)];
    let before = times(&a);
    let edge = a.edges_info().chunks(10).find(|c| c[5] > 5000.0).unwrap()[0];
    // a branch from the middle of the shared edge, splitting it
    let branch = [2.0, edge, 3000.0, 0.0, 0.0, 0.0, 0.0, 4500.0, 900.0, 0.0];
    assert_eq!(a.add_route(&branch, &[], 2, false), 0, "{}", a.issues());
    a.settle_owed();
    assert!(a.dirty_demand_lines().is_empty(), "{:?}", a.dirty_demand_lines());
    assert_eq!(times(&a), before);
    // a blueprint across the track at grade
    let across: Vec<f64> = free(1500.0, -800.0).iter().chain(free(1500.0, 800.0).iter()).copied().collect();
    assert_eq!(a.add_route(&across, &[], 2, false), 0, "{}", a.issues());
    a.settle_owed();
    assert!(!a.w.net.crossings.is_empty());
    assert!(a.dirty_demand_lines().is_empty(), "{:?}", a.dirty_demand_lines());
    assert_eq!(times(&a), before);
    // and the same track constructed, with no line on it
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert!(a.dirty_demand_lines().is_empty(), "{:?}", a.dirty_demand_lines());
    assert_eq!(times(&a), before);
}

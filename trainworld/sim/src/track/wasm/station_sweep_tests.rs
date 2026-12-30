use crate::track::wasm::test_util::lay_piece;
use super::*;

fn kinked(y: f64) -> (TrackApi, [u32; 2]) {
    let mut a = TrackApi::new(-73.985, 40.758, true);
    a.set_cash(1e9);
    let n = [a.new_node_id(), a.new_node_id(), a.new_node_id()];
    for (k, x) in [0.0, 1000.0, 2000.0].into_iter().enumerate() {
        assert_eq!(a.run(Op::Node { id: n[k], data: Some(NodeData { x: x, y: if k == 2 { y } else { 0.0 }, level: Lv::GROUND, flying: false }) }), 0);
    }
    let e = [a.new_edge_id(), a.new_edge_id()];
    for k in 0..2 {
        let op = lay_piece(&a.w.net, e[k], EdgeData { a: n[k], b: n[k + 1], tracks: Tracks::new(2), pis: vec![], ramps: vec![], built: false, off: false, kind: TrackKind::Regular, sep: false, day: 0, limit: 0, ramp: 0, bundle: Default::default(), shift: Default::default() });
        let r = a.w.apply(op);
        assert!(r.is_ok(), "y {y}: {:?}", r.err());
    }
    let bad = a.w.net.validate(&e, &n, &[]);
    assert!(bad.is_empty(), "{bad:?}");
    (a, e)
}

/// T-5787: a station clicked 1 m from a joint (joinable straight/kinked, or unjoinable where tracks continue in line)
/// stays at the exact clicked position with no nudge, and preview quote matches the actual charge.
#[test]
fn t5787_station_stays_where_clicked_near_a_joint() {
    use crate::track::wasm::stations::TEMPLATE_SIDE;
    // 1. Joinable joint with a slight kink (so the joined piece has a vertex/arc boundary at x=1000)
    for y in [0.0, 2.9] {
        for x in [999.0, 1001.0] {
            let (mut a, e) = kinked(y);
            let on = if x < 1000.0 { e[0] } else { e[1] };
            let click_y = if x <= 1000.0 { 0.0 } else { y * (x - 1000.0) / 1000.0 };
            assert_eq!(a.preview_station_as(3, on, x, click_y, 200, TEMPLATE_SIDE, 2, x, click_y), 0, "y={y} x={x}: {}", a.issues());
            let quoted = a.station_cost();
            let before = a.blueprint_cost();
            assert_eq!(a.add_station_as(3, on, x, click_y, 200, "P".into(), TEMPLATE_SIDE, 2, x, click_y), 0, "y={y} x={x}: {}", a.issues());
            let charged = a.blueprint_cost() - before;
            assert!((quoted - charged).abs() < 1e-6, "y={y} x={x}: quote {quoted} != charge {charged}");
            let st = a.last_stations()[0];
            assert!(a.w.net.anchor_of(st).is_some(), "y={y} x={x}: placed as anchor");
            let sx = a.w.net.node_x[st as usize];
            assert!((sx - x).abs() < 0.05, "y={y} x={x}: placed at x={sx:.3} instead of {x}");
        }
    }

    // 2. Unjoinable joint (different speed limit on the two pieces) where tracks continue 1-to-1 in line across it
    for x in [999.0, 1001.0] {
        let (mut a, e) = kinked(0.0);
        assert_eq!(a.set_edges_limit(&[e[1]], 80), 0, "{}", a.issues());
        let on = if x < 1000.0 { e[0] } else { e[1] };
        assert_eq!(a.preview_station_as(3, on, x, 0.0, 200, TEMPLATE_SIDE, 2, x, 0.0), 0, "limit x={x}: {}", a.issues());
        let quoted = a.station_cost();
        let before = a.blueprint_cost();
        assert_eq!(a.add_station_as(3, on, x, 0.0, 200, "P".into(), TEMPLATE_SIDE, 2, x, 0.0), 0, "limit x={x}: {}", a.issues());
        let charged = a.blueprint_cost() - before;
        assert!((quoted - charged).abs() < 1e-6, "limit x={x}: quote {quoted} != charge {charged}");
        let st = a.last_stations()[0];
        let (piece, mid) = a.w.net.anchor_of(st).expect("placed as anchor");
        assert_eq!(piece, on, "limit x={x}: stayed on clicked piece");
        let sx = a.w.net.node_x[st as usize];
        assert!((sx - x).abs() < 0.05, "limit x={x}: placed at x={sx:.3} (mid={mid:.3}) instead of {x}");
    }

    // 3. Track-count joint (single | double): clicking 1 m from the joint on the double with a 2-track station is
    // refused where both tracks merge and never moved onto the joint
    {
        let mut a = TrackApi::new(-73.985, 40.758, true);
        a.set_cash(1e9);
        assert_eq!(a.add_route(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1000.0, 0.0, 0.0], &[], 1, false), 0, "{}", a.issues());
        let j = (0..a.w.net.node_count() as u32).find(|&n| a.w.net.node_ok(n) && (a.w.net.node_x[n as usize] - 1000.0).abs() < 1.0).unwrap();
        assert_eq!(a.add_route(&[1.0, j as f64, 0.0, 0.0, 0.0, 0.0, 0.0, 2000.0, 0.0, 0.0], &[], 2, false), 0, "{}", a.issues());
        let dbl = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e) && a.w.net.edge_tracks[e as usize] == 2).unwrap();
        assert_ne!(a.add_station_as(3, dbl, 1001.0, 0.0, 200, "S".into(), TEMPLATE_SIDE, 2, 1001.0, 0.0), 0);
        assert_eq!(a.issue_kinds(), format!("PlatformRoom:Junction:{j}:-1.0\nNoRoomToSpread"));
        assert!(a.last_stations().is_empty());
    }

    // 4. Anchor 1 m from a speed-limit joint: adding a crossover next to it and removing the track beside it
    // (with a line running through the station) never panics and leaves no zero-length edge or line part
    {
        use crate::track::wasm::stations::TEMPLATE_SINGLE;
        let (mut a, e) = kinked(0.0);
        assert_eq!(a.set_edges_limit(&[e[1]], 80), 0, "{}", a.issues());
        let n_west = a.w.net.edge_a[e[0] as usize];
        let n_east = a.w.net.edge_b[e[1] as usize];
        let st_west = crate::track::wasm::test_util::tool_station(&mut a, n_west, 200, "W");
        let st_east = crate::track::wasm::test_util::tool_station(&mut a, n_east, 200, "E");
        // Single-platform anchor 1 m east of the speed-limit joint on slot 0 (north, y > 0)
        assert_eq!(a.add_station_as(3, e[1], 1001.0, 2.0, 200, "M".into(), TEMPLATE_SINGLE, 1, 1001.0, 2.0), 0, "{}", a.issues());
        let mid_st = a.last_stations()[0];
        assert!(a.w.net.anchor_of(mid_st).is_some());
        assert_eq!(a.set_line_with_trains(0, &[st_west, mid_st, st_east], 2, 1, 1, 4, 0x1188ff, "L".into()), 0, "{}", a.issues());
        // Add a crossover next to the station on e[1] (clear of the 200 m platform reaching 1101 m)
        a.set_route_join(&[1250.0, 2.0, 1310.0, -2.0]);
        assert_eq!(a.add_route(&[2.0, e[1] as f64, 1250.0, 2.0, 0.0, 2.0, e[1] as f64, 1310.0, -2.0, 0.0], &[], 1, false), 0, "{}", a.issues());
        // Remove the non-platform track (slot 1): on one side of the joint only is cleanly refused (the track count changes);
        // across both sides of the joint succeeds with no panic and no zero-length edge or line part
        let (anchor_edge, _) = a.w.net.anchor_of(mid_st).unwrap();
        // T-6551: removing the non-platform track (slot 1) on one side keeps the platform track (slot 0) joined 1-to-1
        // in line across the joint, so it cleanly succeeds; removing slot 1 on the west side too leaves no zero-length edge.
        assert_eq!(a.delete_station_track(&[anchor_edge], &[1], &[], u32::MAX), 0, "{}", a.issues());
        // (found now, as the crossovers planned for the line went with that track and the pieces they cut are whole again)
        let (anchor_edge, _) = a.w.net.anchor_of(mid_st).unwrap();
        let joint = a.w.net.edge_a[anchor_edge as usize];
        let west_edge = (0..a.w.net.edge_count() as u32)
            .find(|&id| id != anchor_edge && a.w.net.edge_ok(id) && (a.w.net.edge_a[id as usize] == joint || a.w.net.edge_b[id as usize] == joint))
            .unwrap();
        assert_eq!(a.delete_station_track(&[west_edge], &[1], &[], u32::MAX), 0, "{}", a.issues());
        assert!(a.w.net.edge_len.iter().enumerate().all(|(i, &l)| !a.w.net.edge_ok(i as u32) || l > 0.01), "no zero-length edge");
        let l = (0..a.w.net.line_count() as u32).find(|&i| a.w.net.line_ok(i)).unwrap();
        let ld = a.w.net.line_data(l).unwrap();
        assert!(a.line_broken(l) && ld.path.is_empty(), "broken line clears gone-track path");
        assert!(a.w.net.line_breaks(l).is_empty(), "{:?}", a.w.net.line_breaks(l));
    }
}

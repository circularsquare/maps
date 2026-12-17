use super::*;

/// What `preview_station` says at (x, y) on the track along y = 0: its issue kinds, and whether
/// `add_station` agrees (undone again).
fn platform_at(a: &mut TrackApi, x: f64, plat: u16) -> String {
    let e = edge_under(a, x, 0.0);
    platform_on(a, e, x, 0.0, plat)
}
/// The same on edge `e` at (x, y): "" when it works, else the issue kinds. The real edit must
/// agree with the preview, and is undone.
fn platform_on(a: &mut TrackApi, e: u32, x: f64, y: f64, plat: u16) -> String {
    let dry = a.preview_station(2, e, x, y, plat);
    let kinds = a.issue_kinds();
    let nodes = live_edges(a).len();
    let real = a.add_station(2, e, x, y, plat, "P".into());
    assert_eq!(dry == 0, real == 0, "at {x}: preview {dry} ({kinds}) real {real} ({})", a.issues());
    if real == 0 {
        assert_eq!(a.undo(), 0);
        assert_eq!(live_edges(a).len(), nodes, "undone");
        return String::new();
    }
    assert_eq!(kinds, a.issue_kinds(), "at {x}: preview and edit give the same reasons");
    kinds
}

/// Two pieces along y = 0 joined at x = 1000, then a 200 m platform every 10 m from 850 to
/// 1150. `setup` turns the pieces into the case (built, ramped, ...) and returns what to
/// prepare; the answer at each x.
fn joint_scan(setup: &dyn Fn(&mut TrackApi, u32, u32), levels: [i8; 3], tracks: [u8; 2]) -> Vec<(f64, String)> {
    let mut a = api();
    a.set_cash(1e9);
    let mut ends = free_at(0.0, 0.0, levels[0]);
    ends.extend(free_at(1000.0, 0.0, levels[1]));
    assert_eq!(a.add_route(&ends, &[], tracks[0], false), 0, "{}", a.issues());
    let n = a.route_end();
    let e1 = live_edges(&a)[0];
    let mut ends = vec![1.0, n as f64, 0.0, 0.0, 0.0];
    ends.extend(free_at(2000.0, 0.0, levels[2]));
    assert_eq!(a.add_route(&ends, &[], tracks[1], false), 0, "{}", a.issues());
    let e2 = *live_edges(&a).last().unwrap();
    setup(&mut a, e1, e2);
    let mut out = vec![];
    let mut x = 850.0;
    while x <= 1150.0 {
        out.push((x, platform_at(&mut a, x, 200)));
        x += 10.0;
    }
    out
}
/// The heights along y = 0 every 49 m from x = 25.
fn heights(a: &TrackApi) -> Vec<f64> {
    (0..=40)
        .map(|k| {
            let x = 25.0 + 49.0 * k as f64;
            let e = edge_under(a, x, 0.0);
            geom::height_at(a.w.net.edge_vert(e), a.w.net.project(e, x, 0.0).0)
        })
        .collect()
}
fn same_heights(before: &[f64], after: &[f64], what: &str) {
    for (k, (p, q)) in before.iter().zip(after).enumerate() {
        assert!((p - q).abs() < 1e-6, "{what} at x {}: {p} before, {q} after", 25 + 49 * k);
    }
}

#[test]
fn t6661_type_and_spacing_joints_never_refuse() {
    for east in [false, true] {
        never(&joint_scan(&|a, l, r| assert_eq!(a.set_edges_kind(&[if east { r } else { l }], 2), 0), [0; 3], [2; 2]));
    }
    for built in [false, true] {
        let setup = |a: &mut TrackApi, l, r| {
            if built {
                assert_eq!(a.construct(&[l, r], &[]), 0, "{}", a.issues());
            }
        };
        for (x, k) in joint_scan(&setup, [0; 3], [1, 2]) {
            if x > 1000.0 && x < 1105.0 {
                let (m, _, room) = room_kind(&k).unwrap_or_else(|| panic!("{x}: {k}"));
                assert_eq!((m.as_str(), room, k.lines().count()), ("Junction", -1.0, 1));
            } else {
                assert!(k.is_empty(), "built {built} at {x}: {k}");
            }
        }
    }
}

#[test]
fn t6661_a_joint_changes_no_answer() {
    use crate::track::wasm::stations::{TEMPLATE_SIDE, TEMPLATE_ISLAND};
    use crate::track::wasm::test_util::scenes::{piece_near, station_named, straight};
    for (split, high_speed) in [(false, false), (true, false), (true, true)] {
        let mut a = straight(2, 3000.0, &[]).a;
        if split {
            let e = piece_near(&a, 1500.0, 0.0);
            assert_eq!(a.add_point(e, 1500.0, 0.0), 0);
        }
        if high_speed {
            let east = piece_near(&a, 2000.0, 0.0);
            assert_eq!(a.set_edges_kind(&[east], 2), 0);
        }
        for template in [TEMPLATE_SIDE, TEMPLATE_ISLAND] {
            for x in (1300..=1700).step_by(20) {
                let x = x as f64;
                let e = piece_near(&a, x, 0.0);
                assert_eq!(a.add_station_as(3, e, x, 0.0, 200, "P".into(), template, 2, x, 0.0), 0, "{x}: {}", a.issues());
                let cover = a.w.net.platform_cover(station_named(&a, "P"));
                let len: f64 = cover.iter().map(|c| c.to - c.from).sum();
                assert!((len - 200.0).abs() < 0.01, "{x}: {len}");
                assert_eq!(a.undo(), 0);
            }
        }
    }
}

#[test]
fn t6661_single_platform_reaches_into_the_double() {
    use crate::track::wasm::stations::TEMPLATE_SINGLE;
    use crate::track::wasm::test_util::scenes::{eased_joint, eased_joint_with_pick, piece_near, station_named};
    let place = |a: &mut TrackApi, y| {
        let e = piece_near(a, 3040.0, 0.0);
        a.add_station_as(3, e, 3040.0, 0.0, 200, "P".into(), TEMPLATE_SINGLE, 1, 3040.0, y)
    };
    let mut fan = eased_joint();
    assert_ne!(place(&mut fan.a, 0.0), 0);
    assert!(fan.a.issue_kinds().contains(&format!("PlatformRoom:Junction:{}:", fan.single_joint)), "{}", fan.a.issues());

    let mut a = eased_joint_with_pick(true).a;
    assert_eq!(place(&mut a, 3.0), 0, "{}", a.issues());
    let cover = a.w.net.platform_cover(station_named(&a, "P"));
    assert!(cover.iter().any(|c| a.w.net.edge_tracks[c.piece as usize] == 2 && c.keys.len() == 1));
}

/// T-6067: the shape of a room refusal's kind, which the app reads (`parseRoom` in app/src/map/stationSnap.ts; the
/// same two strings are checked there in checks/t671-station-snap-check.mjs).
#[test]
fn a_room_refusal_kind_has_the_shape_the_app_reads() {
    use crate::track::net::{Issue, Meets};
    let net = &api().w.net;
    let kind = |i: Issue| crate::track::wasm::issue_kind(net, &i);
    assert_eq!(kind(Issue::PlatformRoom { node: 0, meets: Meets::Family, at: 3, room: 148.0 }), "PlatformRoom:Family:3:148.0");
    assert_eq!(kind(Issue::room(0, Meets::End)), "PlatformRoom:End:-1:-1.0");
}

#[test]
fn a_platform_with_no_spot_that_fits_says_how_long_one_fits() {
    use crate::track::wasm::test_util::scenes::{piece_near, straight};
    let mut a = straight(2, 3000.0, &[]).a;
    use crate::track::wasm::test_util::{at_node, ends, free, node_near};
    for (x, to) in [(1400.0, 400.0), (1550.0, 2550.0)] {
        let e = piece_near(&a, x, 0.0);
        assert_eq!(a.add_point(e, x, 0.0), 0, "{}", a.issues());
        let n = node_near(&a, x, 0.0);
        assert_eq!(a.add_route(&ends(at_node(&a, n), free(to, 300.0)), &[], 1, false), 0, "{}", a.issues());
    }
    let e = piece_near(&a, 1475.0, 0.0);
    assert_ne!(a.add_station(2, e, 1475.0, 0.0, 200, "S".into()), 0);
    let (meets, _, room) = room_kind(&a.issue_kinds()).unwrap_or_else(|| panic!("{}", a.issue_kinds()));
    assert_eq!((meets.as_str(), a.issue_kinds().lines().count()), ("Junction", 1), "{}", a.issue_kinds());
    assert!((room - 148.0).abs() <= 1.0, "room {room}");
}

/// T-624: built double track in two pieces with a running line over both, a station placed
/// across the joint. The pieces become one edge (then split at the station); the line's
/// path, its trains, the money and the track's cost are as they were, and undo restores
/// the two pieces.
#[test]
fn a_station_across_a_built_joint_keeps_the_line_its_trains_and_the_money() {
    for levels in [[0, 0, 0], [0, 0, -1], [-1, 0, 0]] {
        let mut a = api();
        a.set_auto_crossovers(false);
        a.set_cash(1e9);
        let mut ends = free_at(0.0, 0.0, levels[0]);
        ends.extend(free_at(1000.0, 0.0, levels[1]));
        assert_eq!(a.add_route(&ends, &[], 2, false), 0, "{}", a.issues());
        let joint = a.route_end();
        let mut ends = vec![1.0, joint as f64, 0.0, 0.0, 0.0];
        ends.extend(free_at(2000.0, 0.0, levels[2]));
        assert_eq!(a.add_route(&ends, &[], 2, false), 0, "{}", a.issues());
        let end = |t: &TrackApi, x: f64| t.nodes_info().chunks(10).find(|c| (c[1] - x).abs() < 1e-6).unwrap()[0] as u32;
        let (w, east) = (end(&a, 0.0), end(&a, 2000.0));
        for (n, x) in [(w, 0.0), (east, 2000.0)] {
            assert_eq!(a.add_station(1, n, x, 0.0, 200, "S".into()), 0, "{}", a.issues());
        }
        let pieces = live_edges(&a);
        assert_eq!(pieces.len(), 2);
        assert_eq!(a.construct(&pieces, &[w, east]), 0, "{}", a.issues());
        let id = a.new_line_id();
        assert_eq!(a.set_line_with_trains(id, &[w, east], 6, 4, 2, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        assert!(a.w.svc.lines[id as usize].running, "{levels:?}: the line runs");
        a.set_now(40_000.0);
        let snap = |t: &TrackApi| {
            let trips = t.trips(40_000.0 - 1800.0);
            let at: Vec<Vec<f64>> = (0..8).map(|k| t.train_at(id, 0, 0, 40_000.0 - 600.0, 40_000.0 + 90.0 * k as f64)).collect();
            (t.cash, t.built_cost(), t.total_cost(), t.stop_times(id, 0, 0), t.stop_times(id, 1, 0), trips, at, t.line_summary(id))
        };
        let before = snap(&a);
        let before_heights = heights(&a);
        assert!(!before.5.is_empty(), "trains are running");
        let pieces_before = live_edges(&a);
        let len: f64 = pieces_before.iter().map(|&e| a.w.net.edge_len[e as usize]).sum();

        let e = edge_under(&a, 960.0, 0.0);
        assert_eq!(a.preview_station(2, e, 960.0, 0.0, 200), 0, "{levels:?}: {}", a.issues());
        assert_eq!(a.add_station(2, e, 960.0, 0.0, 200, "Middle".into()), 0, "{levels:?}: {}", a.issues());
        // (its services worked out after its answer, as the clock worker does before its state: T-4272)
        a.settle_owed();
        assert!(a.w.net.node_ok(joint), "{levels:?}: R1: the joint stays");
        let now = live_edges(&a);
        assert_eq!(now.len(), pieces_before.len(), "R1: pieces stay separate under the platform");
        assert!(now.iter().all(|&e| a.w.net.edge_built[e as usize]), "still constructed");
        assert!((now.iter().map(|&e| a.w.net.edge_len[e as usize]).sum::<f64>() - len).abs() < 1e-6);
        let l = a.w.net.line_path(id).to_vec();
        assert!(l.iter().all(|&p| a.w.net.edge_ok(crate::track::net::path_edge(p))), "the path uses live edges");
        assert!(!a.w.net.line_broken[id as usize] && a.w.svc.lines[id as usize].running);
        assert_eq!(a.w.net.line_stops(id), &[w, east], "stops unchanged");
        let after = snap(&a);
        assert_eq!(before.0, after.0, "{levels:?}: cash");
        assert!((before.1 - after.1).abs() < 1e-9, "{levels:?}: built cost {} {}", before.1, after.1);
        assert_eq!(before.3.len(), after.3.len(), "{levels:?}: stop_times 0 len");
        assert!(before.3.iter().zip(&after.3).all(|(x, y)| (x - y).abs() < 1e-9), "{levels:?}: stop_times 0: {:?} {:?}", before.3, after.3);
        assert_eq!(before.4.len(), after.4.len(), "{levels:?}: stop_times 1 len");
        assert!(before.4.iter().zip(&after.4).all(|(x, y)| (x - y).abs() < 1e-9), "{levels:?}: stop_times 1: {:?} {:?}", before.4, after.4);
        assert_eq!((&before.5, &before.7), (&after.5, &after.7), "{levels:?}: timetable");
        for (p, q) in before.6.iter().zip(&after.6) {
            assert!((p[0] - q[0]).hypot(p[1] - q[1]) < 1e-3, "{levels:?}: a train moved: {p:?} {q:?}");
        }
        assert!(a.w.svc.eras_of(id as usize).is_empty() && a.w.svc.shifts[id as usize].is_empty(), "no train was moved or re-timed");
        same_heights(&before_heights, &heights(&a), &format!("{levels:?}"));

        assert_eq!(a.undo(), 0);
        assert_eq!(live_edges(&a), pieces_before, "{levels:?}: the pieces are back");
        assert!(a.w.net.node_ok(joint) && pieces_before.iter().all(|&e| a.w.net.edge_built[e as usize]));
        let undone = snap(&a);
        assert_eq!(before.0, undone.0);
        assert!((before.1 - undone.1).abs() < 1e-9);
        assert_eq!((&before.3, &before.5), (&undone.3, &undone.5));
        same_heights(&before_heights, &heights(&a), &format!("{levels:?} undone"));
    }
}

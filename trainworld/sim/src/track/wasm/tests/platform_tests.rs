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
    let place = |a: &mut TrackApi, joint: u32, y| {
        let x = a.w.net.node_x[joint as usize] + 40.0;
        let e = piece_near(a, x, 0.0);
        a.add_station_as(3, e, x, 0.0, 200, "P".into(), TEMPLATE_SINGLE, 1, x, y)
    };
    let mut fan = eased_joint();
    assert_ne!(place(&mut fan.a, fan.single_joint, 0.0), 0);
    assert!(fan.a.issue_kinds().contains(&format!("PlatformRoom:Junction:{}:", fan.single_joint)), "{}", fan.a.issues());

    let picked = eased_joint_with_pick(true);
    let mut a = picked.a;
    assert_eq!(place(&mut a, picked.single_joint, 3.0), 0, "{}", a.issues());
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

fn crossing_single_ends(a: &TrackApi, xc: f64, deg: f64) -> Vec<f64> {
    let k = a.w.net.k_at(0.0);
    let dx = 600.0 * k;
    let dy = dx * deg.to_radians().tan();
    vec![0.0, 0.0, xc - dx, -dy, 0.0, 0.0, 0.0, xc + dx, dy, 0.0]
}

#[test]
fn t6945_track_across_a_platform_is_refused() {
    use crate::track::wasm::test_util::scenes::{node_station, piece_near, straight};

    // Anchor station on a double at x = 2000 (200 m platform: 1900..2100).
    let mut a = straight(2, 4000.0, &[]).a;
    let e = piece_near(&a, 2000.0, 0.0);
    assert_eq!(a.add_station(2, e, 2000.0, 0.0, 200, "S".into()), 0, "{}", a.issues());

    // Crossing through the platform at x = 2000: refused in preview and real edit with TrackPlatformBlock.
    let at_plat = crossing_single_ends(&a, 2000.0, 20.0);
    assert_eq!(a.preview_route(&at_plat, &[], 1, false)[0], 0.0, "preview at 2000 should refuse");
    assert!(a.issue_kinds().contains("TrackPlatformBlock"), "preview at 2000: {}", a.issue_kinds());
    assert_ne!(a.add_route(&at_plat, &[], 1, false), 0, "add_route at 2000 should refuse");
    assert!(a.issue_kinds().contains("TrackPlatformBlock"), "add_route at 2000: {}", a.issue_kinds());

    // Same single at x = 2300 (past the platform cover): accepted.
    let clear = crossing_single_ends(&a, 2300.0, 20.0);
    assert_eq!(a.add_route(&clear, &[], 1, false), 0, "at 2300: {}", a.issues());

    // Ported node station on a joint (`mid` at x = 4000, 200 m platform -> 100 m reach each way).
    let mut ns = node_station();
    let mid_x = ns.a.w.net.node_x[ns.mid as usize];
    let hit_node = crossing_single_ends(&ns.a, mid_x + 50.0, 45.0);
    assert_ne!(ns.a.add_route(&hit_node, &[], 1, false), 0, "crossing node station at {} should refuse", mid_x + 50.0);
    assert!(ns.a.issue_kinds().contains("TrackPlatformBlock"), "node station at {}: {}", mid_x + 50.0, ns.a.issue_kinds());

    let clear_node = crossing_single_ends(&ns.a, mid_x + 250.0, 45.0);
    assert_eq!(ns.a.add_route(&clear_node, &[], 1, false), 0, "node station at {}: {}", mid_x + 250.0, ns.a.issues());
}

#[test]
fn t6945_an_old_crossing_under_a_platform_blocks_nothing() {
    use crate::track::net::{Bundle, CrossKind, EdgeData, NodeData, Tracks};
    use crate::track::params::TrackKind;
    use crate::track::wasm::Lv;
    use crate::track::wasm::test_util::scenes::{piece_near, straight};
    use crate::track::wasm::test_util::{at_node, ends, free, from_old_save};
    use crate::track::world::Op;

    let mut a = straight(2, 4000.0, &[]).a;
    let e = piece_near(&a, 2000.0, 0.0);
    assert_eq!(a.add_station(2, e, 2000.0, 0.0, 200, "S".into()), 0, "{}", a.issues());

    // Lay a flat crossing under the platform via a raw op (an old save's shape).
    let k = a.w.net.k_at(0.0);
    let dx = 600.0 * k;
    let dy = dx * 20.0f64.to_radians().tan();
    let na = a.w.net.node_count() as u32;
    let nb = na + 1;
    let ec = a.w.net.edge_count() as u32;
    let raw = Op::Batch(vec![
        Op::Node { id: na, data: Some(NodeData { x: 2000.0 - dx, y: -dy, level: Lv::GROUND, flying: false }) },
        Op::Node { id: nb, data: Some(NodeData { x: 2000.0 + dx, y: dy, level: Lv::GROUND, flying: false }) },
        from_old_save(ec, EdgeData {
            a: na,
            b: nb,
            tracks: Tracks::new(1),
            pis: vec![],
            built: false,
            off: false,
            thru: vec![],
            kind: TrackKind::Regular,
            sep: false,
            day: 0,
            limit: 0,
            ramp: 0,
            bundle: Bundle::default(),
        }),
    ]);
    a.unchecked(|a| { a.w.apply_and_derive(raw).unwrap(); });
    assert!(
        a.w.net.crossings.iter().any(|c| matches!(c.kind, CrossKind::Flat(_)) && ((c.e1 == e && c.e2 == ec) || (c.e2 == e && c.e1 == ec))),
        "old crossing under platform should exist"
    );

    // A second single crossing the same piece at x = 3000 is accepted.
    let at_3000 = crossing_single_ends(&a, 3000.0, 20.0);
    assert_eq!(a.add_route(&at_3000, &[], 1, false), 0, "crossing at 3000: {}", a.issues());

    // Drawing off the old crossing single's end is accepted in both preview and real edit.
    let ext = ends(at_node(&a, nb), free(2000.0 + 2.0 * dx, 2.0 * dy));
    assert_eq!(a.preview_route(&ext, &[], 1, false)[0], 1.0, "preview off old crossing: {}", a.issue_kinds());
    assert_eq!(a.add_route(&ext, &[], 1, false), 0, "add_route off old crossing: {}", a.issues());
}

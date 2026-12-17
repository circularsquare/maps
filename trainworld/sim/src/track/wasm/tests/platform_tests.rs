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

//! T-3976: platforms take room (`Network::station_spread`): the station tool's templates give platforms faces, and a face
//! between two tracks pushes the tracks side by side apart.

use crate::track::wasm::test_util::lay_piece;
use super::draw::{TEMPLATE_ISLAND, TEMPLATE_SIDE, TEMPLATE_SINGLE};
use super::platpic::PICTURE_ROW;
use super::*;
use crate::track::geom;
use crate::track::wasm::test_util::api_rich as api;

/// A straight piece of `tracks` along y = 0 from x = 0 to 4,000 (sim frame), its id.
fn route(a: &mut TrackApi, tracks: u8) -> u32 {
    let e = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 4000.0, 0.0, 0.0];
    assert_eq!(a.add_route(&e, &[], tracks, false), 0, "{}", a.issues());
    (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e)).unwrap()
}
fn place(a: &mut TrackApi, e: u32, x: f64, template: u8, count: u8, left: f64) -> u32 {
    let k = a.w.net.k_at(0.0);
    a.add_station_as(3, e, x, 0.0, 200, "S".into(), template, count, x, left * k)
}
/// The anchor on piece `e`.
fn station_on(a: &TrackApi, e: u32) -> u32 {
    let n = &a.w.net;
    (0..n.node_count() as u32).find(|&m| n.node_ok(m) && n.anchor_of(m).is_some_and(|x| x.0 == e)).expect("a station on the piece")
}
fn station(a: &TrackApi) -> u32 {
    let n = &a.w.net;
    (0..n.node_count() as u32).find(|&m| n.node_ok(m) && n.anchor_of(m).is_some()).expect("a station")
}
/// Each moved track as (its slot on its piece, how far it moves, its S's length), left to right.
fn moves(a: &TrackApi) -> Vec<(usize, f64, f64)> {
    let net = &a.w.net;
    let mut v: Vec<(usize, f64, f64)> = net.station_spread(station(a)).unwrap().iter().map(|p| (net.edge_recs[p.piece as usize].slot_of(p.key).unwrap() as usize, p.d, p.l[0])).collect();
    v.sort_by(|a, b| b.1.total_cmp(&a.1));
    v
}
fn near(a: f64, b: f64) -> bool {
    (a - b).abs() < 1e-6
}
/// An S laid for 160 km/h moving a track `d` m.
fn s160(d: f64) -> f64 {
    geom::s_len(d, 160.0 / 3.6)
}

#[test]
fn t6661_count_joint_matches_track_beside() {
    use super::test_util::{ends, free, scenes::piece_near};
    use crate::track::params::TRACK_PITCH_M;

    fn scene(bundled: bool) -> TrackApi {
        let mut a = api();
        let e = route(&mut a, 2);
        if bundled {
            assert_eq!(a.add_point(e, 1500.0, 0.0), 0, "{}", a.issues());
            let east = piece_near(&a, 2000.0, 0.0);
            // A temporary change of kind limits Add a track to the eastern segment.
            assert_eq!(a.set_edges_kind(&[east], 2), 0, "{}", a.issues());
            assert_eq!(a.add_track(&[east], 1), 0, "{}", a.issues());
            assert_eq!(a.set_edges_kind(&[east], 1), 0, "{}", a.issues());
            assert_eq!(a.w.net.edge_tracks[east as usize], 3);
            assert!(a.w.net.tracks_into(east, 0, 0).is_empty());
        } else {
            let y = 1.5 * TRACK_PITCH_M * a.w.net.k_at(0.0);
            assert_eq!(a.add_route(&ends(free(1500.0, y), free(4000.0, y)), &[], 1, false), 0, "{}", a.issues());
        }
        a
    }

    fn pushes(a: &mut TrackApi, x: f64, template: u8) -> Option<[f64; 2]> {
        let e = piece_near(a, x, 0.0);
        if place(a, e, x, template, 2, 0.0) != 0 {
            return None;
        }
        let net = &a.w.net;
        let rails = net.edge_recs[e as usize].recs();
        let spread = net.station_spread(station(a)).unwrap();
        let pair = std::array::from_fn(|i| {
            let key = rails[rails.len() - 2 + i].key;
            spread.iter().find(|p| p.piece == e && p.key == key).map_or(0.0, |p| p.d)
        });
        assert_eq!(a.undo(), 0);
        Some(pair)
    }

    let (mut bundled, mut beside) = (scene(true), scene(false));
    for template in [TEMPLATE_ISLAND, TEMPLATE_SIDE] {
        for x in (1300..=1700).step_by(20) {
            let a = pushes(&mut bundled, x as f64, template);
            let b = pushes(&mut beside, x as f64, template);
            assert_eq!(a.is_some(), b.is_some(), "template {template} at {x}: {a:?} vs {b:?}");
            if template == TEMPLATE_SIDE && (1420..=1580).contains(&x) {
                assert!(a.is_none(), "north strip covers the loose track at {x}");
                for scene in [&bundled, &beside] {
                    assert_eq!(scene.issue_kinds().trim(), "NoRoomToSpread", "at {x}");
                }
            }
            if let (Some(p), Some(q)) = (a, b) {
                assert!((0..2).all(|i| (p[i] - q[i]).abs() < 0.01), "template {template} at {x}: {p:?} vs {q:?}");
            }
        }
    }
}

#[test]
fn t6661_island_keeps_room_along_the_whole_taper() {
    use crate::track::params::{PLATFORM_STRIP_M, TRACK_PITCH_M};
    use super::test_util::{at_node, ends, free, node_near};

    // Reverse eased_joint's build order so the wide piece takes the taper.
    let mut a = api();
    a.set_track_spacing(4.0);
    assert_eq!(a.add_route(&ends(free(1500.0, 0.0), free(3000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    let taper = node_near(&a, 1500.0, 0.0);
    a.set_track_spacing(12.0);
    assert_eq!(a.add_route(&ends(at_node(&a, taper), free(0.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    let e = a.route_pieces[0];
    let (x, _, _) = geom::pos_at(a.w.net.edge_pieces(e), 110.0);
    let gap = |a: &TrackApi, s| {
        let net = &a.w.net;
        let rails = net.edge_recs[e as usize].recs();
        let y = |i: usize| net.track_pos_at(e, rails[i].key, s).1;
        (y(0) - y(1)).abs() / net.k_at(0.0)
    };
    let need = TRACK_PITCH_M + PLATFORM_STRIP_M;
    assert!(gap(&a, 10.0) < need && gap(&a, 210.0) > need);
    assert_eq!(place(&mut a, e, x, TEMPLATE_ISLAND, 2, 0.0), 0, "{}", a.issues());
    for s in (10..=210).step_by(5) {
        let width = gap(&a, s as f64);
        assert!(width >= need - 1e-6, "gap {width} m at {s} m needs {need} m");
    }
}

#[test]
fn t6661_lengthening_an_island_across_a_joint_counts_the_old_push_once() {
    use crate::track::net::SpreadAsk;
    use crate::track::world::Op;

    let mut a = api();
    let e = route(&mut a, 2);
    assert_eq!(place(&mut a, e, 2000.0, TEMPLATE_ISLAND, 2, 0.0), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let n = station(&a);
    let mid = a.w.net.anchor_of(n).unwrap().1;
    let split = |a: &mut TrackApi, s| {
        let node = a.w.net.node_count() as u32;
        let new_edge = a.w.net.edge_count() as u32;
        assert_eq!(a.run(Op::Split { edge: e, s, node, new_edge }), 0, "{}", a.issues());
        new_edge
    };
    split(&mut a, mid + 40.0);
    assert_eq!(a.w.net.platform_cover(n).len(), 2);
    let before = a.w.net.spread_before(n, n);
    // Splitting behind the anchor puts its middle on a piece absent from the old cover.
    let home = split(&mut a, mid - 40.0);
    assert_eq!(a.set_station_props(n, 220, "S".into()), 0, "{}", a.issues());
    let net = &a.w.net;
    assert_eq!(net.anchor_of(n).unwrap().0, home);
    assert_eq!(net.platform_cover(n).len(), 3);
    let ask = SpreadAsk { before: Some(&before), ..Default::default() };
    let pushes = net.compute_station_spread(n, ask).1.unwrap();
    assert_eq!(pushes.len(), 6);
    for p in pushes {
        let old = before.pushes.iter().find(|q| q.key == p.key).unwrap();
        assert!(near(p.d, old.d), "{old:?} became {p:?}");
    }
}

mod placed_rails {
    use super::*;
    use crate::track::invariants::{take_noted, EditProbe};
    use crate::track::world::Op;

    fn island() -> (TrackApi, u32, u32) {
        let mut a = api();
        let e = route(&mut a, 4);
        assert_eq!(place(&mut a, e, 2000.0, TEMPLATE_ISLAND, 2, 0.0), 0, "{}", a.issues());
        let n = station(&a);
        (a, e, n)
    }

    fn second(a: &mut TrackApi, e: u32, first: u32) -> u32 {
        assert_eq!(place(a, e, 3500.0, TEMPLATE_ISLAND, 2, 0.0), 0, "{}", a.issues());
        (0..a.w.net.node_count() as u32).find(|&n| n != first && a.w.net.node_ok(n) && a.w.net.anchor_of(n).is_some()).unwrap()
    }

    fn shift(a: &TrackApi, node: u32, e: u32) -> Op {
        let mut pushes = a.w.net.stored_spread(node).to_vec();
        pushes.iter_mut().find(|p| p.piece == e).unwrap().d += 1.0;
        Op::Spread { node, pushes }
    }

    fn props(a: &TrackApi, node: u32, platform: u16) -> Op {
        let mut d = a.w.net.station_data(node).unwrap();
        d.platform = platform;
        d.name = "Renamed".into();
        Op::Station { node, data: Some(d) }
    }

    fn check(a: &mut TrackApi, e: u32, owner: u32, probe: &Op, raw: Op) {
        let p = EditProbe::before(&a.w.net, probe, false, (0, 0), 0).unwrap();
        a.unchecked(|a| a.w.apply(raw).unwrap());
        p.after(&a.w.net, &Ok(()), &super::super::test_util::live(a));
        let (b, dropped) = take_noted();
        assert_eq!((b.len(), dropped), (1, 0), "{b:?}");
        assert_eq!(b[0].inv, "I3");
        assert!(b[0].detail.contains(&format!("piece {e} track ")) && b[0].detail.contains(&format!("station {owner} at ")), "{b:?}");
    }

    #[test]
    fn t6519_a_curve_change_outside_a_station_edit_is_noted() {
        let (mut a, e, n) = island();
        let op = shift(&a, n, e);
        check(&mut a, e, n, &op, op.clone());
    }

    #[test]
    fn t6519_a_rename_forgives_nothing() {
        let (mut a, e, n) = island();
        let op = Op::Batch(vec![props(&a, n, 200), shift(&a, n, e)]);
        check(&mut a, e, n, &op, op.clone());
    }

    #[test]
    fn t6634_join_carries_both_stations_without_owning_their_rails() {
        let mut a = api();
        let e = route(&mut a, 6);
        let stations = [1000.0, 3000.0].map(|x| {
            assert_eq!(place(&mut a, e, x, TEMPLATE_ISLAND, 6, 0.0), 0, "{}", a.issues());
            a.last_stations()[0]
        });
        // A fresh solve would close the missing track's gap.
        assert_eq!(a.delete_pick(&[e], &[1], &[]), 0, "{}", a.issues());
        let right = a.w.net.edge_count() as u32;
        let node = a.w.net.node_count() as u32;
        assert_eq!(a.run(Op::Split { edge: e, s: 2000.0, node, new_edge: right }), 0, "{}", a.issues());
        assert_eq!(stations.map(|n| a.w.net.home_of(n).unwrap().0), [e, right]);
        let (ops, offset) = a.w.unjoin_near(right, 0.0, 20.0).unwrap();
        let before = stations.map(|n| a.w.net.stored_spread(n).to_vec());
        let join = Op::Batch(ops);
        let probe = EditProbe::before(&a.w.net, &join, false, (0, 0), 0).unwrap();
        assert_eq!(a.run(join), 0, "{}", a.issues());
        let net = &a.w.net;
        assert_eq!(stations.map(|n| net.home_of(n).unwrap().0), [right, right]);
        assert!(probe.station_owners(net, &net.spread_all()).0.is_empty());
        for (n, mut expected) in stations.into_iter().zip(before) {
            for p in &mut expected {
                if p.piece == right {
                    p.s = p.s.map(|s| s + offset);
                }
                p.piece = right;
            }
            assert_eq!(net.stored_spread(n), expected);
        }
    }

    #[test]
    fn t6634_a_key_kept_only_beyond_the_split_does_not_own_rails() {
        let mut a = api();
        let e = route(&mut a, 4);
        assert_eq!(place(&mut a, e, 2000.0, TEMPLATE_ISLAND, 4, 0.0), 0, "{}", a.issues());
        let n = station(&a);
        let right = a.w.net.edge_count() as u32;
        let split = Op::Split { edge: e, s: 1000.0, node: a.w.net.node_count() as u32, new_edge: right };
        assert_eq!(a.run(split.clone()), 0, "{}", a.issues());
        let key = a.w.net.edge_recs[right as usize].recs()[1].key;
        assert_eq!(a.delete_pick(&[right], &[1], &[]), 0, "{}", a.issues());
        let drop = Op::Station { node: n, data: a.w.net.station_data(n) };
        let edge = Op::Edge { id: right, data: a.w.net.edge_data(right) };
        let batch = Op::Batch(vec![split, drop, edge]);
        assert_eq!(a.undo(), 0);
        assert_eq!(a.undo(), 0);
        let probe = EditProbe::before(&a.w.net, &batch, false, (0, 0), 0).unwrap();
        assert_eq!(a.redo(), 0);
        assert_eq!(a.redo(), 0);
        let net = &a.w.net;
        assert_eq!(net.home_of(n).unwrap().0, right);
        assert!(net.live_track(e, key).is_some() && net.live_track(right, key).is_none());
        assert!(probe.station_owners(net, &net.spread_all()).0.is_empty());
    }

    #[test]
    fn t6634_held_sides_do_not_own_laid_rails() {
        let (mut a, e, n) = island();
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        let before = a.w.net.stored_spread(n).to_vec();
        drag(&mut a, n, false);
        assert!(a.w.net.station_planned(n));
        assert_eq!(a.w.net.stored_spread(n), before);
        let held = Op::Station { node: n, data: a.w.net.station_data(n) };
        assert_eq!(a.undo(), 0);
        assert_eq!(a.undo(), 0);
        assert!(!a.w.net.station_planned(n));
        let op = Op::Batch(vec![held, shift(&a, n, e)]);
        check(&mut a, e, n, &op, op.clone());
    }

    #[test]
    fn t6519_a_station_edit_moves_only_its_own_tracks() {
        let (mut a, e, n) = island();
        assert_eq!(a.set_station_props(n, 220, "S".into()), 0, "{}", a.issues());
        drag(&mut a, n, false);
        let m = second(&mut a, e, n);
        let op = Op::Batch(vec![props(&a, n, 240), shift(&a, m, e)]);
        check(&mut a, e, m, &op, op.clone());
    }

    #[test]
    fn t6519_the_probe_samples_every_piece_a_station_edit_names() {
        let (mut a, e, n) = island();
        let m = second(&mut a, e, n);
        let placement = Op::Station { node: m, data: a.w.net.station_data(m) };
        assert_eq!(a.undo(), 0);
        let raw = shift(&a, n, e);
        check(&mut a, e, n, &placement, raw);

        let mut a = api();
        let local = route(&mut a, 1);
        let y = 6.0 * a.w.net.k_at(0.0);
        assert_eq!(a.add_route(&[0.0, 0.0, 0.0, y, 0.0, 0.0, 0.0, 4000.0, y, 0.0], &[], 1, false), 0, "{}", a.issues());
        assert_eq!(place(&mut a, local, 2000.0, TEMPLATE_ISLAND, 2, 3.0), 0, "{}", a.issues());
        // An island across two pieces has one anchor on each, both in the same station.
        let n = a.w.net.spread_node(station(&a));
        let home = a.w.net.home_of(n).unwrap().0;
        let members = a.w.net.station_nodes(a.w.net.station_of(n).unwrap());
        let other = members.iter().filter_map(|&m| a.w.net.home_of(m)).map(|(e, _)| e).find(|&e| e != home).unwrap();
        let rename = props(&a, n, 200);
        let raw = shift(&a, n, other);
        check(&mut a, other, n, &rename, raw);
    }

    #[test]
    fn t6519_only_a_real_change_is_a_station_own_edit() {
        let (mut a, e, n) = island();
        let new_edge = a.w.net.alloc_edge();
        let split = Op::Split { edge: e, s: 1000.0, node: a.w.net.alloc_node(), new_edge };
        a.w.apply(split.clone()).unwrap();
        let op = Op::Batch(vec![split, props(&a, n, 200), shift(&a, n, new_edge)]);
        assert_eq!(a.undo(), 0);
        check(&mut a, e, n, &op, op.clone());

        let (mut a, e, n) = island();
        let op = Op::Batch(vec![props(&a, n, 220), props(&a, n, 200), shift(&a, n, e)]);
        check(&mut a, e, n, &op, op.clone());
    }
}

#[test]
fn t6314_station_spreads_over_tracks_drawn_beside() {
    use super::test_util::live;

    fn first_pair() -> (TrackApi, u32) {
        let mut a = api();
        a.set_route_tangent(true);
        let e = route(&mut a, 2);
        assert_eq!(place(&mut a, e, 2000.0, TEMPLATE_ISLAND, 2, 0.0), 0, "{}", a.issues());
        (a, e)
    }
    fn add_pair(a: &mut TrackApi, start: f64, y: f64) -> u32 {
        let before = live(a);
        let ends = [0.0, 0.0, start, y, 0.0, 0.0, 0.0, 4000.0 - start, y, 0.0];
        assert_eq!(a.add_route(&ends, &[], 2, false), 0, "{}", a.issues());
        live(a).into_iter().filter(|e| !before.contains(e)).min_by(|&p, &q| {
            a.w.net.project(p, 2000.0, y).1.total_cmp(&a.w.net.project(q, 2000.0, y).1)
        }).unwrap()
    }
    let count = |a: &TrackApi, e| a.w.net.lanes_around(e, a.w.net.project(e, 2000.0, 0.0).0, 200.0).0.len();
    let (mut a, e) = first_pair();
    a.set_route_beside(e, e);
    let f = add_pair(&mut a, 500.0, 10.0);
    let bundle = a.w.net.edge_bundle[e as usize];
    assert!(bundle.is_some());
    assert_eq!(a.w.net.edge_bundle[f as usize].id, bundle.id);
    assert_eq!([count(&a, e), count(&a, f)], [4, 4]);

    let drawn = |a: &TrackApi, p: u32| {
        let net = &a.w.net;
        let s = net.project(p, 2000.0, 0.0).0;
        let mut ys: Vec<_> = net.edge_recs[p as usize].recs().iter().map(|r| net.track_pos_at(p, r.key, s).1).collect();
        ys.sort_by(f64::total_cmp);
        ys
    };
    let m = station_on(&a, e);
    let before = drawn(&a, f);
    drag(&mut a, m, false);
    drag(&mut a, m, true);
    assert_eq!(drawn(&a, f), before, "the jog already leaves room for the first island");

    let y = (before[0] + before[1]) / 2.0;
    assert_eq!(a.add_station_as(3, f, 2000.0, y, 200, "S2".into(), TEMPLATE_ISLAND, 2, 2000.0, y), 0, "{}", a.issues());
    let id = a.w.net.station_of(m).unwrap();
    assert_eq!(a.w.net.station_of(station_on(&a, f)), Some(id));
    let (first, second) = (drawn(&a, e), drawn(&a, f));
    assert!(first[1] - first[0] >= 10.0 - 1e-6 && second[1] - second[0] >= 10.0 - 1e-6, "{first:?} {second:?}");
    assert!(second[0] - first[1] >= 4.0 - 1e-6, "{first:?} {second:?}");

    a.set_route_beside(f, f);
    let h = add_pair(&mut a, 800.0, 24.0);
    let row = edges_of(&a, m).into_iter().rfind(|r| r.1 != 0).unwrap().0;
    assert_eq!(a.set_platform_edges(m, row, 0.0, 0, 1), 0, "{}", a.issues());
    assert_eq!([count(&a, e), count(&a, f), count(&a, h)], [6, 6, 6]);

    let (mut separate, original) = first_pair();
    let other = add_pair(&mut separate, 0.0, -13.0);
    assert_eq!([count(&separate, original), count(&separate, other)], [2, 2]);
}

#[test]
fn t3976_island_on_a_double_spreads_both_tracks_3_m() {
    let mut a = api();
    let e = route(&mut a, 2);
    assert_eq!(place(&mut a, e, 2000.0, TEMPLATE_ISLAND, 2, 0.0), 0, "{}", a.issues());
    let m = moves(&a);
    assert_eq!(m.len(), 2, "{m:?}");
    assert!(m[0].0 == 0 && near(m[0].1, 3.0) && m[1].0 == 1 && near(m[1].1, -3.0), "{m:?}");
    assert!(near(m[0].2, s160(3.0)) && (140.0..150.0).contains(&m[0].2), "an S of {} m", m[0].2);
    // Side platforms face out: nothing moves
    let mut b = api();
    let e = route(&mut b, 2);
    assert_eq!(place(&mut b, e, 2000.0, TEMPLATE_SIDE, 2, 0.0), 0, "{}", b.issues());
    assert!(b.w.net.station_spread(station(&b)).unwrap().is_empty());
}

#[test]
fn t3976_side_on_a_quads_middle_two_pushes_the_outer_two_6_m() {
    let mut a = api();
    let e = route(&mut a, 4);
    assert_eq!(a.w.net.edge_recs[e as usize].n(), 4, "one piece of 4");
    assert_eq!(place(&mut a, e, 2000.0, TEMPLATE_SIDE, 2, 0.0), 0, "{}", a.issues());
    let m = moves(&a);
    assert!(m.len() == 2 && m[0].0 == 0 && near(m[0].1, 6.0) && m[1].0 == 3 && near(m[1].1, -6.0), "{m:?}");
    assert!(near(m[0].2, s160(6.0)));
    // Island on all four: two islands, the outer tracks 6 m out each, the middle two staying
    let mut b = api();
    let e = route(&mut b, 4);
    assert_eq!(place(&mut b, e, 2000.0, TEMPLATE_ISLAND, 4, 0.0), 0, "{}", b.issues());
    let m = moves(&b);
    assert!(m.len() == 2 && m[0].0 == 0 && near(m[0].1, 6.0) && m[1].0 == 3 && near(m[1].1, -6.0), "{m:?}");
}

/// g4a: Island on one pair of an old two-pair quad (the pieces 8 m apart, inner tracks 4 m) moves the same tracks as
/// Island on the same two tracks of a piece of 4: the express pair goes with the local's left track.
#[test]
fn t3976_island_on_a_pair_of_an_old_quad_moves_the_pair_beside() {
    let mut a = api();
    a.old_quads = true;
    a.set_route_tangent(true);
    let e = route(&mut a, 4);
    let live: Vec<u32> = (0..a.w.net.edge_count() as u32).filter(|&p| a.w.net.edge_ok(p)).collect();
    let local = *live.iter().min_by(|&&p, &&q| a.w.net.project(p, 2000.0, 0.0).1.total_cmp(&a.w.net.project(q, 2000.0, 0.0).1)).unwrap();
    let _ = e;
    assert_eq!(place(&mut a, local, 2000.0, TEMPLATE_ISLAND, 2, 0.0), 0, "{}", a.issues());
    let mut d: Vec<f64> = a.w.net.station_spread(station(&a)).unwrap().iter().map(|p| p.d * if crate::track::net::one_for_travel(geom::pos_at(a.w.net.edge_pieces(p.piece), 2000.0).2) == 1 { 1.0 } else { -1.0 }).collect();
    d.sort_by(|x, y| y.total_cmp(x));
    let mut b = api();
    let e = route(&mut b, 4);
    assert_eq!(place(&mut b, e, 2000.0, TEMPLATE_ISLAND, 2, -4.0), 0, "{}", b.issues());
    let want: Vec<f64> = moves(&b).iter().map(|m| m.1).collect();
    assert_eq!(want.len(), 4, "{want:?}");
    assert!(d.len() == 4 && d.iter().zip(&want).all(|(x, y)| near(*x, *y)), "{d:?} against {want:?}");
}

fn double_with_platform_ending_at_zero(a: &mut TrackApi) -> u32 {
    let e = route(a, 2);
    let j = a.w.net.edge_a[e as usize];
    assert_eq!(a.add_route(&[1.0, j as f64, 0.0, 0.0, 0.0, 0.0, 0.0, -2000.0, 0.0, 0.0], &[], 2, false), 0, "{}", a.issues());
    let west = a.route_pieces[0];
    assert_eq!(place(a, west, -100.0, TEMPLATE_SIDE, 2, 0.0), 0, "{}", a.issues());
    e
}

/// T-4940: short of room, an S is shorter and laid for the speed its length allows, down to the 40 km/h length; Side
/// platforms move nothing, so they need no room.
#[test]
fn t4940_short_of_room_the_s_is_shorter_and_slower() {
    let mut a = api();
    let e = route(&mut a, 2);
    // the platforms from 150 to 350: 150 m to the piece's end at x = 0, 130 of it for the S
    assert_eq!(place(&mut a, e, 250.0, TEMPLATE_ISLAND, 2, 0.0), 0, "{}", a.issues());
    let pushes = a.w.net.station_spread(station(&a)).unwrap();
    assert_eq!(pushes.len(), 2, "{pushes:?}");
    for p in &pushes {
        assert!(near(p.l[0], 130.0) && near(p.l[1], s160(3.0)), "{p:?}");
        assert!(near(p.v[0], geom::s_speed(130.0, 3.0)) && (139.0..143.0).contains(&(p.v[0] * 3.6)) && near(p.v[1], 160.0 / 3.6), "{p:?}");
    }
    // on that track only: the piece's limits there, held to the S's speed from 20 to 150
    let net = &a.w.net;
    let lims = net.track_limits(e, pushes[0].key, net.v_cap(e));
    let at = |s: f64| lims.iter().find(|l| l.s0 <= s && s < l.s1).unwrap().v;
    assert!(near(at(100.0), pushes[0].v[0]) && near(at(10.0), 160.0 / 3.6) && near(at(200.0), 160.0 / 3.6), "{lims:?}");
    // A 50 m platform gap leaves 30 m for the S, under the 37 m a 3 m S needs at 40 km/h.
    let mut b = api();
    let e = double_with_platform_ending_at_zero(&mut b);
    assert_ne!(place(&mut b, e, 150.0, TEMPLATE_ISLAND, 2, 0.0), 0);
    assert!(b.issues().contains("NoRoomToSpread"), "{}", b.issues());
    assert_eq!(place(&mut b, e, 150.0, TEMPLATE_SIDE, 2, 0.0), 0, "{}", b.issues());
    let mut c = api();
    let e = double_with_platform_ending_at_zero(&mut c);
    assert_eq!(place(&mut c, e, 170.0, TEMPLATE_ISLAND, 2, 0.0), 0, "{}", c.issues());
}

/// T-4940: a drawn route is a piece per segment; an S runs on past a plain joint into the next piece where its track carries
/// on, at full length, the part on that piece priced with it.
#[test]
fn t4940_an_s_runs_on_past_a_plain_joint() {
    let mut a = api();
    let free = |x: f64| [0.0, 0.0, x, 0.0, 0.0];
    let ends = |p: [f64; 5], q: [f64; 5]| -> Vec<f64> { p.iter().chain(q.iter()).copied().collect() };
    assert_eq!(a.add_route(&ends(free(0.0), free(2000.0)), &[], 2, false), 0, "{}", a.issues());
    let first = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e)).unwrap();
    let j = a.w.net.edge_b[first as usize];
    assert_eq!(a.add_route(&ends([1.0, j as f64, 2000.0, 0.0, 0.0], free(4000.0)), &[], 2, false), 0, "{}", a.issues());
    let second = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e) && e != first).unwrap();
    assert!(a.w.net.plain_joint_other(j, second).is_some(), "a plain joint at x = 2000");
    // the platforms from 2050 to 2250: the S toward x = 0 runs 96.8 m into the first piece
    assert_eq!(a.add_station_as(3, second, 2150.0, 0.0, 200, "S".into(), TEMPLATE_ISLAND, 2, 2150.0, 0.0), 0, "{}", a.issues());
    let m = station(&a);
    assert_eq!(a.w.net.anchor_of(m).unwrap().0, second, "the pieces stay apart");
    let pushes = a.w.net.station_spread(m).unwrap();
    assert!(pushes.iter().all(|p| near(p.l[0], s160(3.0)) && near(p.l[1], s160(3.0)) && near(p.v[0], 160.0 / 3.6)), "{pushes:?}");
    let on_first: Vec<&crate::track::net::Push> = pushes.iter().filter(|p| p.piece == first).collect();
    assert_eq!(on_first.len(), 2, "both tracks run on: {pushes:?}");
    assert!(on_first.iter().all(|p| near(p.s[0], 2050.0) && near(p.s[1], 2250.0)), "{on_first:?}");
    let net = &a.w.net;
    let per_m = |e: u32| net.edge_cost[e as usize] / net.edge_len[e as usize] / 2.0;
    let into = s160(3.0) - 50.0;
    let want = 2.0 * (200.0 + s160(3.0) + 50.0) * per_m(second) + 2.0 * into * per_m(first);
    assert!(near(net.spread_price(m), want), "{} against {want}", net.spread_price(m));
}

/// T-4940: an S slows only trains on its track, and a line on a moved track the edit did not touch (the pair beside an old
/// quad's) is timed again when the S comes and when it goes.
#[test]
fn t4940_a_line_on_the_pair_beside_is_timed_again() {
    let mut a = api();
    a.set_auto_crossovers(false);
    a.old_quads = true;
    a.set_route_tangent(true);
    let _ = route(&mut a, 4);
    let net = &a.w.net;
    let live: Vec<u32> = (0..net.edge_count() as u32).filter(|&p| net.edge_ok(p)).collect();
    let d = |p: u32| net.project(p, 2000.0, 0.0).1;
    let local = *live.iter().min_by(|&&p, &&q| d(p).total_cmp(&d(q))).unwrap();
    let express = *live.iter().find(|&&p| p != local).unwrap();
    let (w, e) = (net.edge_a[express as usize], net.edge_b[express as usize]);
    for n in [w, e] {
        let (x, y) = (a.w.net.node_x[n as usize], a.w.net.node_y[n as usize]);
        assert_eq!(a.add_station(1, n, x, y, 200, "E".into()), 0, "{}", a.issues());
    }
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &[w, e], 4, 2, 0, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
    // (the services an edit owes, worked out)
    let limits = |a: &mut TrackApi| {
        a.settle_owed();
        a.w.svc.lines[l as usize].runs.iter().map(|r| r.limits.clone()).collect::<Vec<_>>()
    };
    let before = limits(&mut a);
    assert!(before.iter().flatten().filter(|x| x[0] > 350.0 && x[0] < 3650.0).all(|x| x[1] > 160.0 / 3.6 - 0.01), "{before:?}");
    // an island on the local pair 430 m from its end: the express end station's platform leaves the express S 110 m
    assert_eq!(place(&mut a, local, 430.0, TEMPLATE_ISLAND, 2, 0.0), 0, "{}", a.issues());
    let slow = a.w.net.station_spread(station_on(&a, local)).unwrap().iter().filter(|p| p.piece != local).map(|p| p.v[0].min(p.v[1])).fold(f64::INFINITY, f64::min);
    assert!(slow < 160.0 / 3.6 - 1.0, "a short S on the express pair: {slow}");
    let after = limits(&mut a);
    assert!(after.iter().flatten().any(|x| near(x[1], slow)), "the express line held to {slow}: {after:?}");
    assert_eq!(a.undo(), 0, "{}", a.issues());
    assert_eq!(limits(&mut a), before, "the undo takes the S away");
}

/// What an Island station on a straight double piece `e` adds over Side platforms: both tracks moved over the platforms
/// and both S's, priced as rebuilt.
fn island_spread(a: &TrackApi, e: u32) -> f64 {
    2.0 * (200.0 + 2.0 * s160(3.0)) * a.w.net.edge_cost[e as usize] / a.w.net.edge_len[e as usize] / 2.0
}
/// Station `m`'s two platforms dragged between its tracks (an island), or back out to Side platforms.
fn drag(a: &mut TrackApi, m: u32, island: bool) {
    // (a track with no platform has a row with none)
    let rows: Vec<(u32, u8)> = edges_of(a, m).into_iter().filter(|r| r.1 != 0).collect();
    let (x, y) = if island { (0, 1) } else { (1, 0) };
    assert_eq!(a.set_platform_edges(m, rows[0].0, 0.0, x, y), 0, "{}", a.issues());
    assert_eq!(a.set_platform_edges(m, rows[1].0, 0.0, y, x), 0, "{}", a.issues());
}
/// Construct all charges what it is quoted, and that is `want` when given.
fn charged_as_quoted(a: &mut TrackApi, want: Option<f64>, what: &str) {
    let (quote, charged) = paid(a);
    assert!((quote - charged).abs() < 1e-6, "{what}: charged {charged} against the quote {quote}");
    assert!(want.is_none_or(|w| (quote - w).abs() < 1e-6), "{what}: quoted {quote} for {want:?}");
}

/// T-3976, T-4829 (platforms dragged in the station panel's picture on a constructed station, `set_platform_edges`, are
/// held until Construct, `face_plan`): a spread is quoted as Construct charges it, and the kept money follows.
/// - On constructed track the spread waits for Construct with the station, priced as the moved tracks rebuilt over it;
///   Island's quote is Side's and the spread; a save keeps the faces. On blueprint track the quote, its rows and its
///   pieces say the same.
/// - A spread across pieces some constructed and some not, before, while the station is built with one, and after.
/// - A track added beside a built spread station is in the blueprint, and the spread is not paid again with it.
/// - Her 11-29: both platforms dragged between the tracks are an island at Construct, held (and saved) till then.
/// - An island taken back to Side platforms refunds nothing against another item: a new station, one at a joined
///   station's other stop node (its spread counted at the first), a track held running both ways (T-4520, nested in a
///   second Batch, `plan_ops`), or past a plain joint (T-4940); beside a planned track (T-4085) the quote leaves out the
///   spread Construct never lays.
/// - A side held where its spread has no room is refused, as placing it would be.
#[test]
fn t3976_spreads_are_charged_as_quoted() {
    let mut a = api();
    let e = route(&mut a, 2);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert_eq!(place(&mut a, e, 2000.0, TEMPLATE_ISLAND, 2, 0.0), 0, "{}", a.issues());
    let m = station(&a);
    assert!(!a.w.net.station_built(m));
    let want = island_spread(&a, e);
    assert!(want > 0.0 && near(a.w.net.spread_price(m), want), "{} against {want}", a.w.net.spread_price(m));
    let quote = a.blueprint_cost();
    let mut b = api();
    let e = route(&mut b, 2);
    assert_eq!(b.construct_all(), 0, "{}", b.issues());
    assert_eq!(place(&mut b, e, 2000.0, TEMPLATE_SIDE, 2, 0.0), 0, "{}", b.issues());
    assert!((quote - b.blueprint_cost() - want).abs() < 1e-6, "Island's quote is Side's and the spread");
    charged_as_quoted(&mut a, Some(quote), "built track");
    let before = moves(&a);
    let back = &crate::track::world::TrackWorld::new(crate::track::save::decode(&crate::track::save::encode(&a.w.net)).unwrap()).net;
    let n = (0..back.node_count() as u32).find(|&k| back.node_ok(k) && back.anchor_of(k).is_some()).unwrap();
    let mut after: Vec<(usize, f64, f64)> = back.station_spread(n).unwrap().iter().map(|p| (back.edge_recs[p.piece as usize].slot_of(p.key).unwrap() as usize, p.d, p.l[0])).collect();
    after.sort_by(|a, b| b.1.total_cmp(&a.1));
    assert_eq!(before, after, "the save keeps the faces");

    // blueprint track
    let mut a = api();
    let e = route(&mut a, 2);
    assert_eq!(place(&mut a, e, 2000.0, TEMPLATE_ISLAND, 2, 0.0), 0, "{}", a.issues());
    let want = island_spread(&a, e);
    assert!(want > 0.0 && near(a.w.net.spread_price(station(&a)), want), "{} against {want}", a.w.net.spread_price(station(&a)));
    let mut side = api();
    let e = route(&mut side, 2);
    assert_eq!(place(&mut side, e, 2000.0, TEMPLATE_SIDE, 2, 0.0), 0, "{}", side.issues());
    assert!((a.blueprint_cost() - side.blueprint_cost() - want).abs() < 1e-6, "Island's quote is Side's and the spread");
    let items: f64 = a.blueprint_cost_items().chunks_exact(7).map(|r| r[6]).sum();
    let rows: f64 = a.blueprint_piece_costs().chunks_exact(5).filter(|r| r[4] > 0.5).map(|r| r[3]).sum();
    assert!((items - a.blueprint_cost()).abs() < 1e-6 && (rows - a.blueprint_cost()).abs() < 1e-6, "{items} {rows} {}", a.blueprint_cost());
    charged_as_quoted(&mut a, None, "blueprint track");
    kept_same(&mut a, "built");

    // across built and blueprint pieces: the station still to build, on a constructed piece beside a blueprint one
    let mut a = api();
    let (local, _) = quad(&mut a);
    assert_eq!(a.construct(&[local], &[]), 0, "{}", a.issues());
    assert_eq!(place(&mut a, local, 2000.0, TEMPLATE_ISLAND, 2, 0.0), 0, "{}", a.issues());
    assert_eq!(a.w.net.station_spread(station(&a)).unwrap().len(), 4);
    kept_same(&mut a, "placed");
    charged_as_quoted(&mut a, None, "station to build");
    kept_same(&mut a, "built");
    // the station built with one piece, the other still in the blueprint, and then with Construct all
    for alone in [true, false] {
        let mut a = api();
        let (local, far) = quad(&mut a);
        assert_eq!(place(&mut a, local, 2000.0, TEMPLATE_ISLAND, 2, 0.0), 0, "{}", a.issues());
        let m = station(&a);
        assert_eq!(a.construct(&[local], &[m]), 0, "{}", a.issues());
        if !alone {
            charged_as_quoted(&mut a, None, "station built, far piece to build");
            kept_same(&mut a, "all built");
            continue;
        }
        let (all, built) = a.w.net.spread_split(m);
        assert!(built > 0.0 && all > built + 1e-9, "the far piece's tracks are still to lay: {all} {built}");
        kept_same(&mut a, "station built, far piece in the blueprint");
        let quote = a.blueprint_cost();
        let items: f64 = a.blueprint_cost_items().chunks_exact(7).map(|r| r[6]).sum();
        assert!((items - quote).abs() < 1e-6, "{items} against {quote}");
        // the piece beside gets built alone: the station's built cost follows it
        let (cash, was) = (a.cash(), a.costs()[1]);
        assert_eq!(a.construct(&[far], &[]), 0, "{}", a.issues());
        let piece = a.w.net.edge_cost[far as usize];
        assert!((cash - a.cash() - piece - (all - built)).abs() < 1e-6, "charged {} for the far piece {piece} and its spread {}", cash - a.cash(), all - built);
        assert!(a.costs()[1] > was, "the built cost takes the far track");
        kept_same(&mut a, "far piece built");
        assert!(a.blueprint_cost().abs() < 1e-6, "{}", a.blueprint_cost());
    }

    // a planned track beside a built spread station
    let mut a = api();
    let e = route(&mut a, 2);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert_eq!(place(&mut a, e, 2000.0, TEMPLATE_ISLAND, 2, 0.0), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let spread = a.w.net.spread_price(station(&a));
    assert!(spread > 0.0 && a.blueprint_cost().abs() < 1e-6);
    let (cash, built) = (a.cash(), a.costs()[1]);
    assert_eq!(a.add_track(&[e], 1), 0, "{}", a.issue_kinds());
    assert_eq!(a.cash(), cash, "nothing paid");
    assert!((a.costs()[1] - built).abs() < 1e-9, "the built value is unchanged: {} of {built}", a.costs()[1]);
    kept_same(&mut a, "track added");
    charged_as_quoted(&mut a, None, "track added");
    kept_same(&mut a, "track built");

    // her 11-29: the top platform dragged between the tracks, then the bottom one
    let mut a = api();
    let (m, rows) = built_side(&mut a, 2000.0);
    let want = island_spread(&a, a.w.net.anchor_of(m).unwrap().0);
    let cash = a.cash();
    // the top platform into the gap: drawn below its track, both its places marked held; trains still run the tracks as laid
    assert_eq!(a.set_platform_edges(m, rows[0].0, 0.0, 0, 1), 0, "{}", a.issues());
    assert_eq!(edges_of(&a, m).iter().map(|r| r.1).collect::<Vec<_>>(), vec![4 + 16 + 32, 4]);
    assert!(a.w.net.station_spread(m).unwrap().is_empty() && a.w.net.station_planned(m));
    assert!(near(a.cash(), cash), "nothing paid yet");
    assert!((a.blueprint_cost() - want).abs() < 1e-6, "quoted {} for {want}", a.blueprint_cost());
    kept_same(&mut a, "one platform held");
    assert_eq!(a.undo(), 0, "{}", a.issues());
    assert_eq!(edges_of(&a, m).iter().map(|r| r.1).collect::<Vec<_>>(), vec![1, 4]);
    assert!(!a.w.net.station_planned(m) && a.blueprint_cost() < 1e-9);
    assert_eq!(a.redo(), 0, "{}", a.issues());
    // and the bottom one: two edges in one gap share its strip, so the island costs what the one platform did
    assert_eq!(a.set_platform_edges(m, rows[1].0, 0.0, 1, 0), 0, "{}", a.issues());
    assert_eq!(edges_of(&a, m).iter().map(|r| r.1).collect::<Vec<_>>(), vec![4 + 16 + 32, 1 + 16 + 32]);
    assert!((a.blueprint_cost() - want).abs() < 1e-6);
    let back = &crate::track::world::TrackWorld::new(crate::track::save::decode(&crate::track::save::encode(&a.w.net)).unwrap()).net;
    let n = (0..back.node_count() as u32).find(|&k| back.node_ok(k) && back.anchor_of(k).is_some()).unwrap();
    assert!(back.station_planned(n) && back.station_spread(n).unwrap().is_empty() && back.station_spread_as(n, true).unwrap().len() == 2, "the save keeps what is held");
    // Construct lays it: the tracks 3 m apart each way
    charged_as_quoted(&mut a, Some(want), "the island");
    let mv = moves(&a);
    assert!(mv.len() == 2 && near(mv[0].1, 3.0) && near(mv[1].1, -3.0), "{mv:?}");
    assert_eq!(edges_of(&a, m).iter().map(|r| r.1).collect::<Vec<_>>(), vec![4, 1]);
    assert!(!a.w.net.station_planned(m));
    kept_same(&mut a, "the island built");
    // back out to Side platforms: held too, quoted nothing and refunding nothing, and Construct All still reaches it
    let cash = a.cash();
    drag(&mut a, m, false);
    assert_eq!(moves(&a).len(), 2, "still an island until Construct");
    assert!(a.blueprint_cost() < 1e-9 && !a.w.net.blueprint_cost_items().is_empty());
    kept_same(&mut a, "a held side");
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert!(near(a.cash(), cash) && a.w.net.station_spread(m).unwrap().is_empty());
    assert_eq!(edges_of(&a, m).iter().map(|r| r.1).collect::<Vec<_>>(), vec![1, 4]);
    // set back as laid, a held change is gone: Cancel
    assert_eq!(a.set_platform_edges(m, rows[0].0, 0.0, 0, 1), 0, "{}", a.issues());
    assert_eq!(a.set_platform_edges(m, rows[0].0, 0.0, 1, 0), 0, "{}", a.issues());
    assert!(!a.w.net.station_planned(m) && a.w.net.blueprint_cost_items().is_empty());

    // a held removal against a new station, and against a track held running both ways
    for beside_a_held_way in [false, true] {
        let mut a = api();
        let (m, _) = built_side(&mut a, 1000.0);
        drag(&mut a, m, true);
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        assert_eq!(moves(&a).len(), 2, "the island is laid");
        let single = if beside_a_held_way {
            // a constructed two-way single 2 km away given a second track: the old one held both ways until Construct
            let ends = [0.0, 0.0, 0.0, 2000.0, 0.0, 0.0, 0.0, 4000.0, 2000.0, 0.0];
            assert_eq!(a.add_route(&ends, &[], 1, false), 0, "{}", a.issues());
            assert_eq!(a.construct_all(), 0, "{}", a.issues());
            let single = (0..a.w.net.edge_count() as u32).find(|&p| a.w.net.edge_ok(p) && a.w.net.edge_recs[p as usize].n() == 1).expect("the single");
            assert_eq!(a.add_track(&[single], 0), 0, "{:?}", a.issue_kinds());
            test_util::legacy_held_single(&mut a, single);
            assert!(a.w.net.edge_recs[single as usize].any_held());
            Some(single)
        } else {
            let e = a.w.net.anchor_of(m).unwrap().0;
            assert_eq!(place(&mut a, e, 3000.0, TEMPLATE_SIDE, 2, 0.0), 0, "{}", a.issues());
            None
        };
        let other = a.blueprint_cost();
        assert!(other > 1e-3, "the other item costs something");
        drag(&mut a, m, false);
        charged_as_quoted(&mut a, Some(other), &format!("beside a held way {beside_a_held_way}"));
        assert!(a.w.net.station_spread(m).unwrap().is_empty());
        assert!(single.is_none_or(|s| !a.w.net.edge_recs[s as usize].any_held()));
    }

    // a joined station's other stop node: its platforms dragged into an island and constructed, the station's spread
    // counted at its first; a new station, and the island taken back at the other stop node alone
    let mut a = api();
    let e = route(&mut a, 2);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    for x in [1000.0, 1250.0] {
        assert_eq!(place(&mut a, e, x, TEMPLATE_SIDE, 2, 0.0), 0, "{}", a.issues());
    }
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let at = |a: &TrackApi, x: f64| {
        let n = &a.w.net;
        let off = |m: u32| (n.anchor_of(m).unwrap().1 - x).abs();
        (0..n.node_count() as u32).filter(|&m| n.node_ok(m) && n.anchor_of(m).is_some()).min_by(|&p, &q| off(p).total_cmp(&off(q))).unwrap()
    };
    let (p, q) = (at(&a, 1000.0), at(&a, 1250.0));
    assert_eq!(a.join_station(q, p), 0, "{:?}", a.issue_kinds());
    let nodes = a.w.net.station_nodes(a.w.net.station_of(p).unwrap()).to_vec();
    assert_eq!(nodes.len(), 2);
    let (first, other) = (nodes[0], nodes[1]);
    drag(&mut a, other, true);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let spread = a.w.net.spread_split(first).1;
    assert!(spread > 1e-3 && !a.w.net.station_planned(first), "a spread of {spread}");
    assert_eq!(place(&mut a, e, 3000.0, TEMPLATE_SIDE, 2, 0.0), 0, "{}", a.issues());
    let cost = a.blueprint_cost();
    assert!(cost > 1e-3, "a new station costs something");
    drag(&mut a, other, false);
    kept_same(&mut a, "held at the other stop node");
    charged_as_quoted(&mut a, Some(cost), "held at the other stop node");
    assert!(a.w.net.spread_split(first).1 < 1e-9, "the island is gone");

    // beside a planned track
    let mut a = api();
    let (m, _) = built_side(&mut a, 2000.0);
    let e = a.w.net.anchor_of(m).unwrap().0;
    drag(&mut a, m, true);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert_eq!(a.add_track(&[e], 1), 0, "{:?}", a.issue_kinds());
    let (all, built) = a.w.net.spread_split(m);
    assert!(built > 0.0 && all > built + 1e-3, "the island moves the planned track too: {all} {built}");
    let rows: Vec<(u32, u8)> = edges_of(&a, m).into_iter().filter(|r| r.1 != 0).collect();
    assert_eq!(rows.iter().map(|r| r.1).collect::<Vec<_>>(), vec![4, 1], "{rows:?}");
    drag(&mut a, m, false);
    kept_same(&mut a, "held beside a planned track");
    charged_as_quoted(&mut a, None, "held beside a planned track");
    kept_same(&mut a, "constructed");

    // The same 50 m gap rules out moving a built side platform inward.
    let mut a = api();
    let e = double_with_platform_ending_at_zero(&mut a);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert_eq!(place(&mut a, e, 150.0, TEMPLATE_SIDE, 2, 0.0), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let m = station_on(&a, e);
    let rows = edges_of(&a, m);
    assert_ne!(a.set_platform_edges(m, rows[0].0, 0.0, 0, 1), 0);
    assert!(a.issues().contains("NoRoomToSpread"), "{}", a.issues());
    assert!(!a.w.net.station_planned(m));

    // an island held at a Side station near a plain joint runs its S on into the piece past the joint, that part charged
    let mut a = api();
    let free = |x: f64| [0.0, 0.0, x, 0.0, 0.0];
    let ends = |p: [f64; 5], q: [f64; 5]| -> Vec<f64> { p.iter().chain(q.iter()).copied().collect() };
    assert_eq!(a.add_route(&ends(free(0.0), free(2000.0)), &[], 2, false), 0, "{}", a.issues());
    let first = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e)).unwrap();
    let j = a.w.net.edge_b[first as usize];
    assert_eq!(a.add_route(&ends([1.0, j as f64, 2000.0, 0.0, 0.0], free(4000.0)), &[], 2, false), 0, "{}", a.issues());
    let second = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e) && e != first).unwrap();
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    // Side platforms from 2050 to 2250, 50 m past the joint
    assert_eq!(a.add_station_as(3, second, 2150.0, 0.0, 200, "S".into(), TEMPLATE_SIDE, 2, 2150.0, 0.0), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let m = station(&a);
    assert_eq!(a.w.net.anchor_of(m).unwrap().0, second);
    assert_eq!(edges_of(&a, m).iter().map(|r| r.1).collect::<Vec<_>>(), vec![1, 4]);
    // dragged into an island: held, its S toward x = 0 to run 96.8 m into the first piece
    drag(&mut a, m, true);
    let want = {
        let net = &a.w.net;
        assert!(net.station_spread(m).unwrap().is_empty() && net.station_planned(m));
        assert_eq!(net.station_spread_as(m, true).unwrap().iter().filter(|p| p.piece == first).count(), 2);
        let per_m = |e: u32| net.edge_cost[e as usize] / net.edge_len[e as usize] / 2.0;
        2.0 * (200.0 + s160(3.0) + 50.0) * per_m(second) + 2.0 * (s160(3.0) - 50.0) * per_m(first)
    };
    kept_same(&mut a, "an island held by a joint");
    charged_as_quoted(&mut a, Some(want), "an island held by a joint");
    assert_eq!(a.w.net.station_spread(m).unwrap().iter().filter(|p| p.piece == first).count(), 2, "laid past the joint");
    assert!((a.w.net.spread_split(m).1 - want).abs() < 1e-6);
    // a new station on the first piece clear of the S, and the island taken back: Construct charges the new station alone
    assert_eq!(place(&mut a, first, 1000.0, TEMPLATE_SIDE, 2, 0.0), 0, "{}", a.issues());
    let other = a.blueprint_cost();
    assert!(other > 1e-3, "a new station costs something");
    assert_eq!(edges_of(&a, m).iter().map(|r| r.1).collect::<Vec<_>>(), vec![4, 1]);
    drag(&mut a, m, false);
    assert!((a.blueprint_cost() - other).abs() < 1e-6, "the held removal is quoted nothing");
    kept_same(&mut a, "an island by a joint held back to Side");
    charged_as_quoted(&mut a, Some(other), "an island by a joint held back to Side");
    assert!(a.w.net.station_spread(m).unwrap().is_empty());
}

#[test]
fn t6317_construct_charges_the_quote_when_the_new_track_is_not_moved() {
    let mut a = api();
    let e = route(&mut a, 2);
    assert_eq!(place(&mut a, e, 2000.0, TEMPLATE_ISLAND, 2, 0.0), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let m = station(&a);
    let laid = a.w.net.stored_spread(m).to_vec();
    assert_eq!(laid.len(), 2);
    let double = island_spread(&a, e);
    a.w.net.set_station_spread(m, vec![laid[0]]);
    assert!((a.w.net.spread_price(m) - 0.6 * double).abs() < 1e-6);
    a.w.net.set_station_spread(m, laid.clone());

    let built = a.w.net.total_and_built_cost().1;
    assert_eq!(a.add_track(&[e], 1), 0, "{}", a.issues());
    // A stored spread can still end at the original pair, leaving the new track straight.
    a.w.net.set_station_spread(m, laid);
    assert!((a.w.net.total_and_built_cost().1 - built).abs() < 1e-9);
    let quote = a.blueprint_cost_items().chunks_exact(7).map(|row| row[6]).sum::<f64>();
    assert!(quote > 0.0);
    charged_as_quoted(&mut a, Some(quote), "third track outside the spread");
    assert!((a.w.net.spread_price(m) - double).abs() < 1e-6);
}

const HOURS: [f64; 5] = [4.0, 6.0, 4.0, 4.0, 6.0];

fn kept_same(a: &mut TrackApi, what: &str) {
    let d = a.kept_check(&HOURS);
    assert!(d.is_empty(), "{what}: {d}");
}

fn t6557_double(a: &mut TrackApi, x: f64, end: f64, y: f64) -> u32 {
    assert_eq!(a.add_route(&[0.0, 0.0, x, y, 0.0, 0.0, 0.0, end, y, 0.0], &[], 2, false), 0, "{}", a.issues());
    a.route_pieces[0]
}

fn t6557_undo(a: &mut TrackApi, what: &str) {
    assert_eq!(a.undo(), 0, "{what}: {}", a.issues());
    kept_same(a, what);
}

// Construct clears history. Record its batch to check the inverse against a whole build too.
fn t6557_record_construction(a: &mut TrackApi) {
    let batch = a.construct_batch(a.construct_all_ops()).unwrap();
    assert_eq!(a.run(batch), 0, "{}", a.issues());
}

#[test]
fn t6557_open_ground_click_names_the_same_nodes() {
    use crate::track::scans;
    let click = |more: bool, x, end, y| {
        let mut a = api();
        let e = route(&mut a, 2);
        assert_eq!(place(&mut a, e, 2000.0, TEMPLATE_ISLAND, 2, 0.0), 0, "{}", a.issues());
        for i in 0..8 {
            let y = 5000.0 + i as f64 * 100.0;
            let p = t6557_double(&mut a, 0.0, 4000.0, y);
            if more {
                assert_eq!(a.add_station_as(3, p, 2000.0, y, 200, "Far".into(), TEMPLATE_ISLAND, 2, 2000.0, y), 0, "{}", a.issues());
            }
        }
        a.settle_owed();
        kept_same(&mut a, "before click");
        scans::take_steps();
        t6557_double(&mut a, x, end, y);
        kept_same(&mut a, "open ground");
        let count = scans::take_steps().into_iter().find(|s| s.name == "kept.nodes").unwrap().count;
        t6557_undo(&mut a, "undo open ground");
        count
    };
    for (x, end, y) in [(1200.0, 1800.0, -4500.0), (0.0, 12000.0, -4000.0)] {
        let one = click(false, x, end, y);
        assert_eq!(one, 2);
        assert_eq!(one, click(true, x, end, y));
    }
}

#[test]
fn t6557_faced_prices_follow_their_reach() {
    let (mut a, e, _, st) = island_across_joint();
    kept_same(&mut a, "island");
    let push = a.w.net.stored_spread(st).iter().find(|p| p.piece != e).unwrap().piece;
    t6557_record_construction(&mut a);
    kept_same(&mut a, "built push");
    assert_eq!(a.set_edges_limit(&[push], 80), 0, "{}", a.issues());
    kept_same(&mut a, "push speed");
    t6557_undo(&mut a, "undo speed");
    t6557_undo(&mut a, "undo construction");
    assert_eq!(a.set_station_props(st, 400, "Mid".into()), 0, "{}", a.issues());
    assert!(a.w.net.platform_cover(st).iter().any(|c| c.piece == push));
    kept_same(&mut a, "platform over joint");
    let beside = t6557_double(&mut a, 1085.0, 2000.0, -12.0);
    kept_same(&mut a, "track beside platform beyond anchor piece");
    assert_eq!(a.delete_edge(beside), 0, "{}", a.issues());
    kept_same(&mut a, "deleted beside track");
    t6557_undo(&mut a, "undo deletion");
    t6557_undo(&mut a, "undo beside track");

    let mut a = api();
    let e = route(&mut a, 2);
    let other = parallel_south(&mut a, 0.0);
    kept_same(&mut a, "parallel doubles");
    assert_eq!(place(&mut a, e, 2000.0, TEMPLATE_SIDE, 2, 0.0), 0, "{}", a.issues());
    let owner = station_on(&a, e);
    assert!(a.w.net.stored_spread(owner).iter().any(|p| p.piece == other));
    kept_same(&mut a, "push on the other double");
    assert_eq!(a.remove_station(owner), 0, "{}", a.issues());
    kept_same(&mut a, "removed owner");
    t6557_undo(&mut a, "undo removal");
    t6557_undo(&mut a, "undo placement");

    let mut a = api();
    let (e, other) = quad(&mut a);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert_eq!(place_on(&mut a, e, 2000.0, TEMPLATE_SIDE), 0, "{}", a.issues());
    let owner = station_on(&a, e);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert_eq!(place_on(&mut a, other, 2030.0, TEMPLATE_SIDE), 0, "{}", a.issues());
    let member = station_on(&a, other);
    assert_eq!(a.w.net.stored_spread_group(member).0, owner);
    kept_same(&mut a, "mixed group");
    assert_eq!(a.set_blueprint_off(&[], &[member], true), 0, "{}", a.issues());
    kept_same(&mut a, "member off");
    t6557_undo(&mut a, "undo off");
    t6557_record_construction(&mut a);
    kept_same(&mut a, "member built");
    t6557_undo(&mut a, "undo member construction");

    // A joined member's far stop lies outside the owner's padded box.
    for i in 1..=6 {
        let y = -250.0 * i as f64;
        let p = t6557_double(&mut a, 0.0, 4000.0, y);
        assert_eq!(place_on(&mut a, p, 2030.0, TEMPLATE_SIDE), 0, "{}", a.issues());
        let stop = station_on(&a, p);
        assert_eq!(a.join_station(stop, member), 0, "{}", a.issues());
    }
    assert_eq!(a.w.net.stored_spread_group(member).0, owner);
    kept_same(&mut a, "joined group");
    parallel_south(&mut a, -1500.0);
    kept_same(&mut a, "lane beside far stop");
    t6557_undo(&mut a, "undo far lane");

    let mut a = api();
    let (m, _) = built_side(&mut a, 2000.0);
    kept_same(&mut a, "built sides");
    drag(&mut a, m, true);
    assert!(a.w.net.station_planned(m));
    kept_same(&mut a, "held island");
    t6557_double(&mut a, 2160.0, 3000.0, -12.0);
    kept_same(&mut a, "track near held curve");
    t6557_undo(&mut a, "undo near curve");
    parallel_south(&mut a, 0.0);
    kept_same(&mut a, "track beside held platform");
    t6557_undo(&mut a, "undo parallel");
    Network::omit_spread_readers(true);
    parallel_south(&mut a, 0.0);
    let diff = a.kept_check(&HOURS);
    Network::omit_spread_readers(false);
    assert!(diff.contains("costs kept"), "missing spread readers should leave a stale price: {diff}");
}

/// What Construct all is quoted and what it charges, US$M.
fn paid(a: &mut TrackApi) -> (f64, f64) {
    let (quote, cash) = (a.blueprint_cost(), a.cash());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    (quote, cash - a.cash())
}
/// An old quad (two doubles drawn 8 m apart): the piece nearest (2000, 0) and the other.
fn quad(a: &mut TrackApi) -> (u32, u32) {
    a.old_quads = true;
    a.set_route_tangent(true);
    route(a, 4);
    let mut live: Vec<u32> = (0..a.w.net.edge_count() as u32).filter(|&p| a.w.net.edge_ok(p)).collect();
    assert_eq!(live.len(), 2, "two pieces");
    live.sort_by(|&p, &q| a.w.net.project(p, 2000.0, 0.0).1.total_cmp(&a.w.net.project(q, 2000.0, 0.0).1));
    (live[0], live[1])
}

/// T-3976 (Gemini's review): two pieces beside each other running either side of due north, so their faces are stored
/// against different axes, spread as the same two beside each other on one side of it.
#[test]
fn t3976_a_spread_across_pieces_straddling_due_north_reads_each_pieces_faces() {
    // y is north: e from (0, 0) to (3, 3000); f 8 m east of it at y = 1500, drawn `dx` m north to south apart (headings either side of due north when dx < 0)
    let pair = |f_top: f64| {
        let mut a = api();
        let ends = |x0: f64, x1: f64| [0.0, 0.0, x0, 0.0, 0.0, 0.0, 0.0, x1, 3000.0, 0.0];
        assert_eq!(a.add_route(&ends(0.0, 3.0), &[], 2, false), 0, "{}", a.issues());
        let e = (0..a.w.net.edge_count() as u32).find(|&p| a.w.net.edge_ok(p)).unwrap();
        assert_eq!(a.add_route(&ends(8.0 + 3.0, f_top), &[], 2, false), 0, "{}", a.issues());
        let f = (0..a.w.net.edge_count() as u32).find(|&p| a.w.net.edge_ok(p) && p != e).unwrap();
        let k = a.w.net.k_at(1500.0);
        assert_eq!(a.add_station_as(3, e, 1.5, 1500.0, 200, "S".into(), TEMPLATE_ISLAND, 4, 1.5 + 4.0 * k, 1500.0), 0, "{}", a.issues());
        let m = station(&a);
        let th = |p: u32| geom::pos_at(a.w.net.edge_pieces(p), a.w.net.anchor_of(m).map_or(1500.0, |x| x.1).min(a.w.net.edge_len[p as usize])).2;
        let axes = (crate::track::net::one_for_travel(th(e)), crate::track::net::one_for_travel(th(f)));
        let mut d: Vec<(f64, f64)> = a.w.net.station_spread(m).unwrap().iter().map(|p| (p.d, p.l[0])).collect();
        d.sort_by(|x, y| y.0.total_cmp(&x.0));
        (axes, d)
    };
    let (same, beside) = pair(3.0 + 8.0);
    let (straddle, across) = pair(8.0);
    assert_eq!(same.0, same.1, "side by side on one axis");
    assert_ne!(straddle.0, straddle.1, "either side of due north");
    assert_eq!(beside.len(), 2, "{beside:?}");
    assert_eq!(across.len(), beside.len(), "{across:?} against {beside:?}");
    assert!(across.iter().zip(&beside).all(|(x, y)| (x.0 - y.0).abs() < 1e-3 && (x.1 - y.1).abs() < 0.5), "{across:?} against {beside:?}");
}

/// T-3977 (Gemini's review): the picture reads each platform's edges on its own piece, so the same station drawn across two
/// pieces either side of due north shows the edges where the same station on two pieces beside each other does.
#[test]
fn t3977_edges_are_read_on_each_platforms_own_piece() {
    let pair = |f_top: f64| {
        let mut a = api();
        let ends = |x0: f64, x1: f64| [0.0, 0.0, x0, 0.0, 0.0, 0.0, 0.0, x1, 3000.0, 0.0];
        assert_eq!(a.add_route(&ends(0.0, 3.0), &[], 2, false), 0, "{}", a.issues());
        let e = (0..a.w.net.edge_count() as u32).find(|&p| a.w.net.edge_ok(p)).unwrap();
        assert_eq!(a.add_route(&ends(8.0 + 3.0, f_top), &[], 2, false), 0, "{}", a.issues());
        let k = a.w.net.k_at(1500.0);
        assert_eq!(a.add_station_as(3, e, 1.5, 1500.0, 200, "S".into(), TEMPLATE_ISLAND, 4, 1.5 + 4.0 * k, 1500.0), 0, "{}", a.issues());
        let m = station(&a);
        let rows = edges_of(&a, m);
        // changing the first row's platform to disembarking only on its edge above, and reading it back
        let up = a.station_picture(m)[0];
        let first = rows.iter().find(|r| r.1 & 3 != 0).expect("an edge above").0;
        assert_eq!(a.set_platform_edges(m, first, up, 3, rows.iter().find(|r| r.0 == first).unwrap().1 as u8 >> 2), 0, "{}", a.issues());
        edges_of(&a, m)
    };
    let (beside, across) = (pair(3.0 + 8.0), pair(8.0));
    assert!(beside.iter().any(|r| r.1 != 0), "{beside:?}");
    assert_eq!(beside.iter().map(|r| r.1).collect::<Vec<_>>(), across.iter().map(|r| r.1).collect::<Vec<_>>(), "{across:?} against {beside:?}");
}

/// T-3976 (second review): a platform of another station in a spread station's S zone is refused, not left to take the
/// spread's room (which would drop its price and its tracks' move without a word); the kept money agrees after a node-only edit.
#[test]
fn t3976_a_station_in_anothers_s_zone_is_refused() {
    let mut a = api();
    let e = route(&mut a, 2);
    assert_eq!(place(&mut a, e, 2000.0, TEMPLATE_ISLAND, 2, 0.0), 0, "{}", a.issues());
    let m = station(&a);
    let (before, price) = (a.w.net.station_spread(m).unwrap(), a.w.net.spread_price(m));
    assert_eq!(before.len(), 2);
    kept_same(&mut a, "island");
    // 250 m on: inside the S (147 m past a 100 m half platform is 247 m) and its 20 m
    let err = place(&mut a, e, 2250.0, TEMPLATE_SIDE, 2, 0.0);
    assert_ne!(err, 0, "refused");
    assert!(a.issues().contains("NoRoomToSpread"), "{}", a.issues());
    assert_eq!(a.w.net.station_spread(m).unwrap(), before);
    assert!(near(a.w.net.spread_price(m), price));
    kept_same(&mut a, "after the refusal");
    // clear of it, past the S and its 20 m, it goes in and the spread stays
    assert_eq!(place(&mut a, e, 2600.0, TEMPLATE_SIDE, 2, 0.0), 0, "{}", a.issues());
    assert_eq!(a.w.net.station_spread(m).unwrap(), before);
    kept_same(&mut a, "a station clear of it");
}

// T-3977: what each platform edge is for, and a second edge on one track (the Spanish solution).

/// A bundle's upper group can be a placeholder or another stop, so only the stop ID identifies its rows.
fn picture_rows<T>(a: &TrackApi, n: u32, read: impl Fn(&[f64]) -> T) -> Vec<T> {
    let v = a.station_picture(n);
    let mut k = 2;
    let mut out = vec![];
    for _ in 0..v[1] as usize {
        let (stop, rows) = (v[k], v[k + 4] as usize);
        k += 5;
        for _ in 0..rows {
            if stop == f64::from(n) {
                out.push(read(&v[k..k + PICTURE_ROW]));
            }
            k += PICTURE_ROW + v[k + 7] as usize;
        }
    }
    out
}

fn edges_of(a: &TrackApi, n: u32) -> Vec<(u32, u8)> {
    picture_rows(a, n, |r| (r[3] as u32, r[8] as u8))
}

#[test]
fn t3977_a_second_edge_on_a_track_is_the_spanish_solution_and_spreads_like_any_face() {
    use crate::track::net::{face_use, spread_face_swap as swap_face, ALIGHT_ONLY, BOARD_ONLY, FACE_LEFT, FACE_RIGHT, FACE_SIDES};
    let mut a = api();
    let e = route(&mut a, 2);
    assert_eq!(place(&mut a, e, 2000.0, TEMPLATE_SIDE, 2, 0.0), 0, "{}", a.issues());
    let m = station(&a);
    // Side: the upper track's edge above it (1), the lower's below it (4 in its place)
    let rows = edges_of(&a, m);
    assert_eq!(rows.iter().map(|r| r.1).collect::<Vec<_>>(), vec![1, 4], "{rows:?}");
    assert!(a.w.net.station_spread(m).unwrap().is_empty());
    // a use on the one edge: boarding only above the upper track
    assert_eq!(a.set_platform_edges(m, rows[0].0, 0.0, 2, 0), 0, "{}", a.issues());
    assert_eq!(edges_of(&a, m).iter().map(|r| r.1).collect::<Vec<_>>(), vec![2, 4]);
    assert!(a.w.net.station_spread(m).unwrap().is_empty(), "a use takes no room");
    // the Spanish solution on the upper track: boarding above, disembarking below, which stands the gap's strip between the tracks
    assert_eq!(a.set_platform_edges(m, rows[0].0, 0.0, 2, 3), 0, "{}", a.issues());
    assert_eq!(edges_of(&a, m).iter().map(|r| r.1).collect::<Vec<_>>(), vec![2 + 4 * 3, 4]);
    let mv = moves(&a);
    assert!(mv.len() == 2 && near(mv[0].1, 3.0) && near(mv[1].1, -3.0), "{mv:?}");
    // the save keeps what each edge is for
    let back = &crate::track::world::TrackWorld::new(crate::track::save::decode(&crate::track::save::encode(&a.w.net)).unwrap()).net;
    let n = (0..back.node_count() as u32).find(|&k| back.node_ok(k) && back.anchor_of(k).is_some()).unwrap();
    let faces: Vec<u16> = back.node_platforms(n).filter_map(|p| match p.1.at() { Some(crate::track::net::PlatformAt::On { face, .. }) => Some(face), _ => None }).collect();
    let spanish = faces.iter().copied().find(|f| f & FACE_SIDES == FACE_LEFT | FACE_RIGHT).expect("a platform with both edges");
    assert_eq!((face_use(spanish, false), face_use(spanish, true)), (BOARD_ONLY, ALIGHT_ONLY));
    // a piece running the other way reads each edge with its use
    let turned = swap_face(spanish);
    assert_eq!((face_use(turned, false), face_use(turned, true)), (ALIGHT_ONLY, BOARD_ONLY));
    // unknown platform id is refused
    assert_ne!(a.set_platform_edges(m, 999, 0.0, 1, 0), 0);
    // back to the one edge: the strip goes and so does the spread
    assert_eq!(a.set_platform_edges(m, rows[0].0, 0.0, 1, 0), 0, "{}", a.issues());
    assert!(a.w.net.station_spread(m).unwrap().is_empty());
    assert_eq!(a.set_platform_edges(m, rows[0].0, 0.0, 1, 0), 0, "no change is no edit");
    // T-5295: (0, 0) removes a platform when another remains, and is refused on the last platform
    assert_eq!(a.set_platform_edges(m, rows[0].0, 0.0, 0, 0), 0, "{}", a.issues());
    assert_eq!(a.w.net.node_platforms(m).count(), 1);
    assert_eq!(edges_of(&a, m).iter().filter(|r| r.1 != 0).count(), 1);
    assert_ne!(a.set_platform_edges(m, rows[1].0, 0.0, 0, 0), 0, "last platform cannot be removed");
    assert_eq!(a.undo(), 0, "{}", a.issues());
    assert_eq!(a.w.net.node_platforms(m).count(), 2);
}

/// The picture's up is the piece's left where it runs the picture's way, and the other way where it does not (a track
/// running north-west), so what is drawn above a track is above it.
#[test]
fn t3977_a_use_goes_to_the_edge_drawn_where_it_is_set() {
    use crate::track::net::{face_use, PlatformAt, ALIGHT_ONLY};
    let mut a = api();
    // a double running 112 degrees (a picture whose right is not the fixed axis's)
    let h = 112.0f64.to_radians();
    let ends = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 4000.0 * h.cos(), 4000.0 * h.sin(), 0.0];
    assert_eq!(a.add_route(&ends, &[], 2, false), 0, "{}", a.issues());
    let e = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e)).unwrap();
    let k = a.w.net.k_at(0.0);
    let (x, y) = (2000.0 * h.cos(), 2000.0 * h.sin());
    assert_eq!(a.add_station_as(3, e, x, y, 200, "S".into(), TEMPLATE_SIDE, 2, x, y + 0.0 * k), 0, "{}", a.issues());
    let m = station(&a);
    let before = edges_of(&a, m);
    assert!(before.iter().all(|r| r.1 == 1 || r.1 == 4), "{before:?}");
    // disembarking only at the edge the picture draws above the first row
    assert_eq!(a.set_platform_edges(m, before[0].0, a.station_picture(m)[0], 3, 0), 0, "{}", a.issues());
    let after = edges_of(&a, m);
    assert_eq!(after[0].1, 3, "{after:?}");
    // (T-5656: stored as the piece's own left, which looks a to b at 112 degrees)
    let used = a.w.net.node_platforms(m).filter_map(|p| match p.1.at() { Some(PlatformAt::On { face, .. }) => Some((p.0 .0, face)), _ => None }).find(|p| p.0 == before[0].0).unwrap().1;
    assert_eq!(face_use(used, false), ALIGHT_ONLY, "{used}");
}

/// T-4829 (was T-3977's paid at once): on a built station an edge added to a track waits for Construct, which pays the spread
/// it makes, as the quote says; a use costs nothing and undo and redo take it back and make it again.
#[test]
fn t3977_an_edge_added_at_a_built_station_pays_the_spread_at_construct() {
    let mut a = api();
    let e = route(&mut a, 2);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert_eq!(place(&mut a, e, 2000.0, TEMPLATE_SIDE, 2, 0.0), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let m = station(&a);
    assert!(a.w.net.station_built(m));
    let per_m = a.w.net.edge_cost[e as usize] / a.w.net.edge_len[e as usize] / 2.0;
    let want = 2.0 * (200.0 + 2.0 * s160(3.0)) * per_m;
    let rows = edges_of(&a, m);
    let cash = a.cash();
    // a use costs nothing
    assert_eq!(a.set_platform_edges(m, rows[0].0, 0.0, 3, 0), 0, "{}", a.issues());
    assert!(near(a.cash(), cash));
    assert_eq!(edges_of(&a, m)[0].1, 3);
    assert_eq!(a.undo(), 0, "{}", a.issues());
    assert_eq!(edges_of(&a, m)[0].1, 1, "undone");
    assert_eq!(a.redo(), 0, "{}", a.issues());
    assert_eq!(edges_of(&a, m)[0].1, 3, "made again");
    assert!(near(a.cash(), cash));
    // the second edge is held: drawn (below, 2 + 32 held) and quoted, nothing moved or paid yet
    assert_eq!(a.set_platform_edges(m, rows[0].0, 0.0, 3, 2), 0, "{}", a.issues());
    assert_eq!(edges_of(&a, m)[0].1, 3 + 4 * 2 + 32);
    assert!(near(a.cash(), cash) && a.w.net.station_spread(m).unwrap().is_empty());
    kept_same(&mut a, "an edge held at a built station");
    let (quote, charged) = paid(&mut a);
    assert!((quote - want).abs() < 1e-6 && (charged - want).abs() < 1e-6, "quoted {quote}, charged {charged} for a spread of {want}");
    assert_eq!(moves(&a).len(), 2);
    assert_eq!(edges_of(&a, m)[0].1, 3 + 4 * 2, "laid");
    kept_same(&mut a, "an edge added at a built station");
}

/// T-4991, T-5090: the station tool's pick gives post-spread offsets (last of a row, for the ghost box: a double's 2 m
/// about the centre line becomes 5 m), while the platform ends (for the track arrows) stay at each track's current
/// pre-spread drawn position.
#[test]
fn t4991_the_pick_of_an_island_on_a_double_shows_its_spread() {
    let mut a = api();
    let e = route(&mut a, 2);
    let k = a.w.net.k_at(0.0);
    let pick = a.station_pick(e, 2000.0, 0.0, 200, TEMPLATE_ISLAND, 2, 2000.0, 0.0);
    let h = super::super::stations::STATION_PICK_HEADER;
    let s = super::super::stations::STATION_PICK_STRIDE;
    let off = |v: &[f64]| (0..v[1] as usize).map(|i| v[h + i * s + 6]).collect::<Vec<_>>();
    assert!(off(&pick).iter().zip([5.0, -5.0]).all(|(x, y)| near(*x, y)), "{pick:?}");
    // T-5090: platform ends lie on the current (pre-spread) tracks (2 m about the centre line, not 5 m)
    assert!(near(pick[h + 1].abs(), 2.0 * k) && near(pick[h + s + 1].abs(), 2.0 * k), "{pick:?}");
    // Side platforms face out: nothing moves
    let side = a.station_pick(e, 2000.0, 0.0, 200, TEMPLATE_SIDE, 2, 2000.0, 0.0);
    assert!(off(&side).iter().zip([2.0, -2.0]).all(|(x, y)| near(*x, y)), "{side:?}");
    // placed, the tracks lie where the pick's box offsets showed
    assert_eq!(place(&mut a, e, 2000.0, TEMPLATE_ISLAND, 2, 0.0), 0, "{}", a.issues());
    let m = moves(&a);
    assert!(m.len() == 2 && near(m[0].1, 3.0) && near(m[1].1, -3.0), "{m:?}");
}

/// T-5090: when merging onto a 4-track bundle that already has a spread station on its left pair, `station_pick`'s
/// arrow ends follow every track's current drawn position (already-spread existing tracks + unspread new tracks),
/// while the 7th offset keeps the post-spread box positions.
#[test]
fn t5090_merge_pick_ends_follow_current_drawn_positions() {
    let mut a = api();
    let e = route(&mut a, 4);
    let k = a.w.net.k_at(0.0);
    // Place an Island on the left pair (tracks 0 and 1, initially at +6 and +2 m)
    assert_eq!(place(&mut a, e, 2000.0, TEMPLATE_ISLAND, 2, 4.0 * k), 0, "{}", a.issues());
    let cur_offs: Vec<f64> = a.w.net.edge_recs[e as usize]
        .recs()
        .iter()
        .enumerate()
        .map(|(i, r)| ((3 - i) as f64 - 1.5) * 4.0 + a.pushed_at(e, r.key, 2000.0))
        .collect();
    // Hover the midpoint of the right pair (tracks 2 and 3) at their current drawn positions with Island to merge
    let hover_y = (cur_offs[2] + cur_offs[3]) / 2.0 * k;
    let pick = a.station_pick(e, 2000.0, 0.0, 200, TEMPLATE_ISLAND, 2, 2000.0, hover_y);
    let h = super::super::stations::STATION_PICK_HEADER;
    let states: Vec<f64> = pick[h..].chunks(super::super::stations::STATION_PICK_STRIDE).map(|r| r[5]).collect();
    assert_eq!(states, vec![2.0, 2.0, 1.0, 1.0], "existing left pair (2), new right pair (1)");
    // Arrow ends match current drawn positions (pre-new-spread)
    let end_ys: Vec<f64> = pick[h..].chunks(super::super::stations::STATION_PICK_STRIDE).map(|r| r[1] / k).collect();
    for (got, want) in end_ys.iter().zip(&cur_offs) {
        assert!(near(*got, *want), "end y {got} != current {want} (cur={cur_offs:?}, pick={pick:?})");
    }
    // Box offsets (7th element) reflect post-spread positions (different from current on the newly spread right pair)
    let box_offs: Vec<f64> = pick[h..].chunks(super::super::stations::STATION_PICK_STRIDE).map(|r| r[6]).collect();
    assert!(box_offs.iter().zip(&cur_offs).any(|(b, c)| (b - c).abs() > 1.0), "box offsets should reflect new spread: box={box_offs:?}, cur={cur_offs:?}");
}

/// T-5126: hovering tracks next to an already-spread station without joining it (`joined == -1`, e.g. outside the 12%
/// merge window or beside a constructed station) still preserves the existing spread in `station_pick`'s box offsets.
#[test]
fn t5126_unjoined_pick_preserves_existing_spread() {
    let mut a = api();
    let e = route(&mut a, 4);
    let k = a.w.net.k_at(0.0);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    // Constructed Island on the left pair (tracks 0 and 1) spreads tracks 2 and 3 rightwards
    assert_eq!(place(&mut a, e, 2000.0, TEMPLATE_ISLAND, 2, 4.0 * k), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    // Hover tracks 2 and 3 just outside the 12% merge window (30 m > 24 m) with Side platforms, still inside the existing spread span
    let x = 2000.0 + 30.0 * k;
    let cur_offs: Vec<f64> = a.w.net.edge_recs[e as usize]
        .recs()
        .iter()
        .enumerate()
        .map(|(i, r)| ((3 - i) as f64 - 1.5) * 4.0 + a.pushed_at(e, r.key, x))
        .collect();
    let hover_y = (cur_offs[2] + cur_offs[3]) / 2.0 * k;
    let pick = a.station_pick(e, x, 0.0, 200, TEMPLATE_SIDE, 2, x, hover_y);
    assert_eq!(pick[0], -1.0, "outside merge window should not join");
    let box_offs: Vec<f64> = pick[super::super::stations::STATION_PICK_HEADER..].chunks(super::super::stations::STATION_PICK_STRIDE).map(|r| r[6]).collect();
    assert!((box_offs[2] - cur_offs[2]).abs() < 0.01 && (box_offs[3] - cur_offs[3]).abs() < 0.01,
        "box offsets on tracks 2-3 should preserve existing spread: box={box_offs:?}, cur={cur_offs:?}");
}

// T-4829: platforms dragged in the station panel's picture (a change of sides, `set_platform_edges`) on a constructed station
// are held until Construct (`face_plan`).

/// A constructed Side station on a straight double, its id and the picture's rows.
fn built_side(a: &mut TrackApi, x: f64) -> (u32, Vec<(u32, u8)>) {
    let e = route(a, 2);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert_eq!(place(a, e, x, TEMPLATE_SIDE, 2, 0.0), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let m = station(a);
    let rows = edges_of(a, m);
    assert_eq!(rows.iter().map(|r| r.1).collect::<Vec<_>>(), vec![1, 4], "{rows:?}");
    (m, rows)
}

// T-5024: stations from before faces (`face == 0`) get their drawn side in the picture and can be edited like new ones.

/// Strip every platform face on station `m` to 0 (as a save from before T-3976 loads it).
fn strip_faces(a: &mut TrackApi, m: u32) {
    let mut d = a.w.net.station_data(m).unwrap();
    for p in d.at.all_mut() {
        let crate::track::net::PlatformAt::On { face, .. } = p;
        *face = 0;
    }
    assert_eq!(a.run(crate::track::world::Op::Station { node: m, data: Some(d) }), 0, "{}", a.issues());
    assert!(!a.w.net.station_faced(m));
    a.w.net.mark_legacy_stations();
}

#[test]
fn t6363_new_stations_never_legacy() {
    use super::test_util::scenes::{piece_near, single_loop, station_named};
    let scene = single_loop();
    let mut a = scene.a;
    assert!(a.w.net.is_unfaced_station(scene.loop_station));
    assert!(!a.station_legacy(scene.loop_station));
    assert_eq!(a.legacy_station_count(), 0);

    let west = piece_near(&a, 1500.0, 0.0);
    assert_eq!(a.add_station(3, west, 1500.0, 0.0, 60, "No room without pointer".into()), 0, "{}", a.issues());
    let east = piece_near(&a, 4500.0, 0.0);
    a.set_station_one(&[4500.0, -10.0]);
    assert_eq!(a.add_station(3, east, 4500.0, 0.0, 60, "No room with pointer".into()), 0, "{}", a.issues());
    for name in ["No room without pointer", "No room with pointer"] {
        let n = station_named(&a, name);
        assert!(a.w.net.is_unfaced_station(n));
        assert!(!a.station_legacy(n));
    }
    assert_eq!(a.legacy_station_count(), 0);
}

#[test]
fn t6363_bulk_redraw_counts_only_legacy_neighbours() {
    let mut a = api();
    let y = -12.0 * a.w.net.k_at(0.0);
    let p1 = route(&mut a, 2);
    assert_eq!(a.add_route(&[0.0, 0.0, 0.0, y, 0.0, 0.0, 0.0, 4000.0, y, 0.0], &[], 2, false), 0, "{}", a.issues());
    let p2 = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e) && e != p1).unwrap();
    assert_eq!(place(&mut a, p1, 2000.0, TEMPLATE_SIDE, 2, 0.0), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let old = station_on(&a, p1);
    strip_faces(&mut a, old);
    assert_eq!(a.add_station(3, p2, 2000.0, y, 200, "Pair2".into()), 0, "{}", a.issues());
    let new = station_on(&a, p2);
    assert!(a.station_legacy(old) && !a.station_legacy(new) && a.w.net.is_unfaced_station(new));
    assert_eq!(a.upgrade_all_legacy_stations(), vec![1, 0]);
    assert!(a.w.net.station_faced(old) && a.w.net.station_faced(new));
}

#[test]
fn t5024_older_built_side_station_drags_to_island_and_adds_removes_edge() {
    let mut a = api();
    let (m, _) = built_side(&mut a, 2000.0);
    strip_faces(&mut a, m);
    let e = a.w.net.anchor_of(m).unwrap().0;
    let per_m = a.w.net.edge_cost[e as usize] / a.w.net.edge_len[e as usize] / 2.0;
    let want = 2.0 * (200.0 + 2.0 * s160(3.0)) * per_m;
    // picture gives the older Side station its drawn sides [1, 4]
    let rows = edges_of(&a, m);
    assert_eq!(rows.iter().map(|r| r.1).collect::<Vec<_>>(), vec![1, 4], "{rows:?}");
    // no-op on drawn side is no edit
    assert_eq!(a.set_platform_edges(m, rows[0].0, 0.0, 1, 0), 0, "{}", a.issues());
    assert!(!a.w.net.station_faced(m));
    // use-only change on drawn side is free, undoable, and needs no Construct
    let cash = a.cash();
    assert_eq!(a.set_platform_edges(m, rows[0].0, 0.0, 2, 0), 0, "{}", a.issues());
    assert_eq!(edges_of(&a, m).iter().map(|r| r.1).collect::<Vec<_>>(), vec![2, 4]);
    assert!(!a.w.net.station_planned(m) && near(a.cash(), cash));
    assert_eq!(a.undo(), 0, "{}", a.issues());
    assert!(!a.w.net.station_faced(m));
    // drag both platforms into the gap: held with laid = 0, quoted as spread, survives save/load, Construct lays and charges
    assert_eq!(a.set_platform_edges(m, rows[0].0, 0.0, 0, 1), 0, "{}", a.issues());
    assert_eq!(edges_of(&a, m).iter().map(|r| r.1).collect::<Vec<_>>(), vec![4 + 16 + 32, 4]);
    assert!(a.w.net.station_spread(m).unwrap().is_empty() && a.w.net.station_planned(m));
    // dragging back to drawn side before Construct cancels back to face 0
    assert_eq!(a.set_platform_edges(m, rows[0].0, 0.0, 1, 0), 0, "{}", a.issues());
    assert!(!a.w.net.station_faced(m) && !a.w.net.station_planned(m));
    // drag both in
    assert_eq!(a.set_platform_edges(m, rows[0].0, 0.0, 0, 1), 0, "{}", a.issues());
    assert_eq!(a.set_platform_edges(m, rows[1].0, 0.0, 1, 0), 0, "{}", a.issues());
    assert_eq!(edges_of(&a, m).iter().map(|r| r.1).collect::<Vec<_>>(), vec![4 + 16 + 32, 1 + 16 + 32]);
    assert!((a.blueprint_cost() - want).abs() < 1e-6);
    kept_same(&mut a, "older Side held as island");
    // save round-trip keeps the held plan with laid = 0
    let back = &crate::track::world::TrackWorld::new(crate::track::save::decode(&crate::track::save::encode(&a.w.net)).unwrap()).net;
    let n = (0..back.node_count() as u32).find(|&k| back.node_ok(k) && back.anchor_of(k).is_some()).unwrap();
    assert!(back.station_planned(n) && back.station_spread(n).unwrap().is_empty() && back.station_spread_as(n, true).unwrap().len() == 2);
    // Construct lays the island and charges as quoted
    let (quote, charged) = paid(&mut a);
    assert!((quote - want).abs() < 1e-6 && (charged - want).abs() < 1e-6, "quoted {quote}, charged {charged} for {want}");
    assert_eq!(moves(&a).len(), 2);
    assert_eq!(edges_of(&a, m).iter().map(|r| r.1).collect::<Vec<_>>(), vec![4, 1]);
    // Spanish solution on an older station: add a second edge, construct, remove one edge, add it back
    strip_faces(&mut a, m);
    let rows = edges_of(&a, m);
    assert_eq!(a.set_platform_edges(m, rows[0].0, 0.0, 1, 1), 0, "{}", a.issues());
    assert_eq!(edges_of(&a, m)[0].1, 1 + 4 + 32, "second edge held below");
    let (quote, charged) = paid(&mut a);
    assert!((quote - want).abs() < 1e-6 && (charged - want).abs() < 1e-6);
    assert_eq!(edges_of(&a, m)[0].1, 1 + 4);
    assert_eq!(a.set_platform_edges(m, rows[0].0, 0.0, 0, 1), 0, "{}", a.issues());
    assert_eq!(edges_of(&a, m)[0].1, 4 + 16, "top edge held removed");
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert_eq!(edges_of(&a, m)[0].1, 4);
    assert_eq!(a.set_platform_edges(m, rows[0].0, 0.0, 1, 1), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert_eq!(edges_of(&a, m)[0].1, 1 + 4);
}

/// T-5024: on an older built station on one pair of an old two-pair quad (the pieces 8 m apart), dragging a platform
/// keeps 0 spread as laid until Construct, so built track never shifts early.
#[test]
fn t5024_older_built_old_quad_keeps_zero_spread_until_construct() {
    let mut a = api();
    a.old_quads = true;
    a.set_route_tangent(true);
    let _ = route(&mut a, 4);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let live: Vec<u32> = (0..a.w.net.edge_count() as u32).filter(|&p| a.w.net.edge_ok(p)).collect();
    let local = *live.iter().min_by(|&&p, &&q| a.w.net.project(p, 2000.0, 0.0).1.total_cmp(&a.w.net.project(q, 2000.0, 0.0).1)).unwrap();
    assert_eq!(place(&mut a, local, 2000.0, TEMPLATE_SIDE, 2, 0.0), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let m = station(&a);
    strip_faces(&mut a, m);
    assert!(a.w.net.station_spread(m).unwrap().is_empty());
    let rows = edges_of(&a, m);
    assert_eq!(rows.iter().map(|r| r.1).collect::<Vec<_>>(), vec![1, 4], "{rows:?}");
    // drag the inner track's platform into the gap: laid stays 0 (no spread yet), planned spreads at Construct
    assert_eq!(a.set_platform_edges(m, rows[0].0, 0.0, 0, 1), 0, "{}", a.issues());
    assert!(a.w.net.station_spread(m).unwrap().is_empty(), "built track does not shift before Construct");
    assert!(!a.w.net.station_spread_as(m, true).unwrap().is_empty());
    kept_same(&mut a, "older quad station held");
    let (quote, charged) = paid(&mut a);
    assert!(quote > 0.0 && (quote - charged).abs() < 1e-6, "quoted {quote}, charged {charged}");
}

/// T-5024: an older blueprint Side station spreads immediately when dragged; a pre-T-3971 drawn single-track passing
/// loop (two platforms sharing one track) stays un-edged.
#[test]
fn t5024_older_blueprint_drags_at_once_and_passing_loop_stays_refused() {
    let mut a = api();
    let e = route(&mut a, 2);
    assert_eq!(place(&mut a, e, 2000.0, TEMPLATE_SIDE, 2, 0.0), 0, "{}", a.issues());
    let m = station(&a);
    strip_faces(&mut a, m);
    let rows = edges_of(&a, m);
    assert_eq!(rows.iter().map(|r| r.1).collect::<Vec<_>>(), vec![1, 4]);
    assert_eq!(a.set_platform_edges(m, rows[0].0, 0.0, 0, 1), 0, "{}", a.issues());
    assert_eq!(moves(&a).len(), 2, "blueprint spreads at once");
    // drawn single-track passing loop (2 platforms on 1 track): picture has edges 0 and set_platform_edges refuses
    let mut b = api();
    let e = route(&mut b, 1);
    let id = b.w.net.node_count() as u32;
    let nd = crate::track::net::NodeData { x: 2000.0, y: 0.0, level: Default::default(), flying: false };
    let st = crate::track::net::StationData {
        platform: 200, name: "L".into(), named: false, built: false, off: false, upgrades: 0, berth: None, day: 0,
        one: 0, fare: 0, own: String::new(), road: None, at: b.w.net.anchor_at(e, 2000.0, 0).into(), id: None,
    };
    assert_eq!(b.run(crate::track::world::Op::Batch(vec![
        crate::track::world::Op::Node { id, data: Some(nd) },
        crate::track::world::Op::Station { node: id, data: Some(st) },
    ])), 0, "{}", b.issues());
    let rows = edges_of(&b, id);
    assert_eq!(rows.iter().map(|r| r.1).collect::<Vec<_>>(), vec![0, 0], "{rows:?}");
    assert_ne!(b.set_platform_edges(id, rows[0].0, 0.0, 0, 1), 0);
}

/// T-5024 (review finding 2): a use-only click on an older platform whose drawn side faces another track (an old
/// two-pair quad, built with or without room to spread, and blueprint) stays free, unspread, unheld, undoable and
/// survives save/load.
#[test]
fn t5024_older_use_only_beside_other_track_is_free_and_unspread() {
    let setup = |x: f64, built: bool| {
        let mut a = api();
        a.old_quads = true;
        a.set_route_tangent(true);
        let _ = route(&mut a, 4);
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        let live: Vec<u32> = (0..a.w.net.edge_count() as u32).filter(|&p| a.w.net.edge_ok(p)).collect();
        let local = *live.iter().min_by(|&&p, &&q| a.w.net.project(p, x, 0.0).1.total_cmp(&a.w.net.project(q, x, 0.0).1)).unwrap();
        let id = a.w.net.node_count() as u32;
        let (px, py, _) = crate::track::geom::pos_at(a.w.net.edge_pieces(local), x);
        let nd = crate::track::net::NodeData { x: px, y: py, level: Default::default(), flying: false };
        let st = crate::track::net::StationData {
            platform: 200, name: "S".into(), named: false, built: false, off: false, upgrades: 0, berth: None, day: 0,
            one: 0, fare: 0, own: String::new(), road: None, at: a.w.net.anchor_at(local, x, 0).into(), id: None,
        };
        assert_eq!(a.run(crate::track::world::Op::Batch(vec![
            crate::track::world::Op::Node { id, data: Some(nd) },
            crate::track::world::Op::Station { node: id, data: Some(st) },
        ])), 0, "{}", a.issues());
        if built {
            assert_eq!(a.construct_all(), 0, "{}", a.issues());
        }
        assert!(!a.w.net.station_faced(id));
        (a, id)
    };
    // 1. Built on an old two-pair quad: use-only on the inner platform (facing the other pair) costs nothing, moves nothing, needs no Construct, survives save/load, and undoes
    let (mut a, m) = setup(2000.0, true);
    let rows = edges_of(&a, m);
    assert_eq!(rows.iter().map(|r| r.1).collect::<Vec<_>>(), vec![1, 4], "{rows:?}");
    let cash = a.cash();
    assert_eq!(a.set_platform_edges(m, rows[0].0, 0.0, 2, 0), 0, "{}", a.issues());
    assert_eq!(edges_of(&a, m).iter().map(|r| r.1).collect::<Vec<_>>(), vec![2, 4]);
    assert!(!a.w.net.station_planned(m) && !a.w.net.station_faced(m) && a.w.net.station_spread(m).unwrap().is_empty());
    assert!(near(a.cash(), cash) && a.blueprint_cost() < 1e-9);
    assert_eq!(a.set_platform_edges(m, rows[0].0, 0.0, 3, 0), 0, "{}", a.issues());
    assert_eq!(edges_of(&a, m).iter().map(|r| r.1).collect::<Vec<_>>(), vec![3, 4]);
    let back = &crate::track::world::TrackWorld::new(crate::track::save::decode(&crate::track::save::encode(&a.w.net)).unwrap()).net;
    let n = (0..back.node_count() as u32).find(|&k| back.node_ok(k) && back.anchor_of(k).is_some()).unwrap();
    assert!(!back.station_planned(n) && !back.station_faced(n) && back.station_spread(n).unwrap().is_empty());
    let uses: Vec<u16> = back.node_platforms(n).filter_map(|p| match p.1.at() { Some(crate::track::net::PlatformAt::On { face, .. }) => Some(face), _ => None }).collect();
    assert!(uses.iter().any(|&f| f != 0 && f & crate::track::net::FACE_SIDES == 0), "saved use with laid=0: {uses:?}");
    assert_eq!(a.undo(), 0, "{}", a.issues());
    assert_eq!(edges_of(&a, m).iter().map(|r| r.1).collect::<Vec<_>>(), vec![2, 4]);
    assert_eq!(a.undo(), 0, "{}", a.issues());
    assert_eq!(edges_of(&a, m).iter().map(|r| r.1).collect::<Vec<_>>(), vec![1, 4]);
    // 2. Built near piece end (no room to spread): use-only still succeeds, never refused with NoRoomToSpread
    let (mut b, mb) = setup(150.0, true);
    let rows = edges_of(&b, mb);
    assert_eq!(b.set_platform_edges(mb, rows[0].0, 0.0, 2, 0), 0, "{}", b.issues());
    assert_eq!(edges_of(&b, mb).iter().map(|r| r.1).collect::<Vec<_>>(), vec![2, 4]);
    assert!(!b.w.net.station_planned(mb) && b.blueprint_cost() < 1e-9);
    // 3. Blueprint on an old two-pair quad: use-only spreads nothing and adds no cost
    let (mut c, mc) = setup(2000.0, false);
    let cost_before = c.blueprint_cost();
    let rows = edges_of(&c, mc);
    assert_eq!(c.set_platform_edges(mc, rows[0].0, 0.0, 2, 0), 0, "{}", c.issues());
    assert_eq!(edges_of(&c, mc).iter().map(|r| r.1).collect::<Vec<_>>(), vec![2, 4]);
    assert!(c.w.net.station_spread(mc).unwrap().is_empty());
    assert!((c.blueprint_cost() - cost_before).abs() < 1e-9, "blueprint cost moved: {cost_before} -> {}", c.blueprint_cost());
}

/// T-5088: a station ahead on an outer pushed track shortens that track's S; inner tracks pushed the same way shorten
/// theirs to match so they never cross the outer track (and are refused where the shortened S falls below 40 km/h).
#[test]
fn t5088_shortened_outer_s_pulls_inner_s_in_so_tracks_never_cross() {
    let line_at = |a: &mut TrackApi, y_m: f64| -> u32 {
        let k = a.w.net.k_at(0.0);
        let before: std::collections::HashSet<u32> = (0..a.w.net.edge_count() as u32).filter(|&e| a.w.net.edge_ok(e)).collect();
        let e = [0.0, 0.0, 0.0, y_m * k, 0.0, 0.0, 0.0, 4000.0, y_m * k, 0.0];
        assert_eq!(a.add_route(&e, &[], 2, false), 0, "{}", a.issues());
        (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e) && !before.contains(&e)).unwrap()
    };
    let mut a = api();
    let _top = line_at(&mut a, 8.0);
    let mid = line_at(&mut a, 0.0);
    let bot = line_at(&mut a, -8.0);
    // Silde on the bottom pair at x = 2280 (platforms 2180..2380); Sõjamäe on the middle pair at x = 2000 (1900..2100)
    // leaves 60 m for the right S on the bottom pair (2180 - 2100 - 20)
    let k = a.w.net.k_at(0.0);
    assert_eq!(a.add_station_as(3, bot, 2280.0, -8.0 * k, 200, "Silde".into(), TEMPLATE_SIDE, 2, 2280.0, -8.0 * k), 0, "{}", a.issues());
    assert_eq!(a.add_station_as(3, mid, 2000.0, 0.0, 200, "S".into(), TEMPLATE_ISLAND, 2, 2000.0, 0.0), 0, "{}", a.issues());
    let pushes = a.w.net.station_spread(station_on(&a, mid)).unwrap();
    let mid_south = pushes.iter().find(|p| p.piece == mid && p.d < 0.0).expect("middle south track pushed");
    let bot_north = pushes.iter().find(|p| p.piece == bot && p.d < 0.0).expect("bottom north track pushed");
    assert!(near(bot_north.l[1], 60.0), "bottom right S shortened to 60 m: {bot_north:?}");
    assert!(mid_south.l[1] <= bot_north.l[1] + 1e-6, "inner S shortened to match outer S: {mid_south:?} vs {bot_north:?}");
    // even closer (20 m left < 40 km/h S): refused in both placement orders
    let mut b = api();
    let _top = line_at(&mut b, 8.0);
    let mid = line_at(&mut b, 0.0);
    let bot = line_at(&mut b, -8.0);
    assert_eq!(b.add_station_as(3, bot, 2240.0, -8.0 * k, 200, "Silde".into(), TEMPLATE_SIDE, 2, 2240.0, -8.0 * k), 0, "{}", b.issues());
    assert_ne!(b.add_station_as(3, mid, 2000.0, 0.0, 200, "S".into(), TEMPLATE_ISLAND, 2, 2000.0, 0.0), 0);
    assert!(b.issues().contains("NoRoomToSpread"), "{}", b.issues());
    let mut c = api();
    let _top = line_at(&mut c, 8.0);
    let mid = line_at(&mut c, 0.0);
    let bot = line_at(&mut c, -8.0);
    assert_eq!(c.add_station_as(3, mid, 2000.0, 0.0, 200, "S".into(), TEMPLATE_ISLAND, 2, 2000.0, 0.0), 0, "{}", c.issues());
    assert_ne!(c.add_station_as(3, bot, 2240.0, -8.0 * k, 200, "Silde".into(), TEMPLATE_SIDE, 2, 2240.0, -8.0 * k), 0);
    assert!(c.issues().contains("NoRoomToSpread"), "{}", c.issues());
}

/// T-5088: a spread cannot push a track into a neighbour excluded from `lanes_around` (another track family such as
/// tram beside heavy rail), while a viaduct at another level clears. T-5418: a neighbour split by a joint inside the
/// platform span is the same track as one that is not (T-5410), so placing beside it goes as it does beside its twin.
#[test]
fn t5088_spread_refused_against_unjoined_or_other_family_neighbour() {
    // 1. Parallel heavy rail double with a plain joint at x = 2000, and its unsplit twin
    let mut a = api();
    let k = a.w.net.k_at(0.0);
    let e = route(&mut a, 2);
    let y = -8.0 * k;
    assert_eq!(a.add_route(&[0.0, 0.0, 0.0, y, 0.0, 0.0, 0.0, 2000.0, y, 0.0], &[], 2, false), 0, "{}", a.issues());
    let j = (0..a.w.net.node_count() as u32).find(|&n| a.w.net.node_ok(n) && (a.w.net.node_x[n as usize] - 2000.0).abs() < 1.0).unwrap();
    assert_eq!(a.add_route(&[1.0, j as f64, 2000.0, y, 0.0, 0.0, 0.0, 4000.0, y, 0.0], &[], 2, false), 0, "{}", a.issues());
    let mut twin = api();
    let te = route(&mut twin, 2);
    assert_eq!(twin.add_route(&[0.0, 0.0, 0.0, y, 0.0, 0.0, 0.0, 4000.0, y, 0.0], &[], 2, false), 0, "{}", twin.issues());
    for template in [TEMPLATE_ISLAND, TEMPLATE_SIDE] {
        let (got, want) = (place(&mut a, e, 2000.0, template, 2, 0.0), place(&mut twin, te, 2000.0, template, 2, 0.0));
        assert_eq!((got == 0, a.issue_kinds()), (want == 0, twin.issue_kinds()), "template {template}");
        if got == 0 {
            assert_eq!(a.undo(), 0);
        }
        if want == 0 {
            assert_eq!(twin.undo(), 0);
        }
    }

    // 2. Parallel tram double at y = -8 m (different track family)
    let mut b = api();
    let e = route(&mut b, 2);
    b.set_route_kind(3);
    assert_eq!(b.add_route(&[0.0, 0.0, 0.0, y, 0.0, 0.0, 0.0, 4000.0, y, 0.0], &[], 2, false), 0, "{}", b.issues());
    b.set_route_kind(0);
    assert_ne!(place(&mut b, e, 2000.0, TEMPLATE_ISLAND, 2, 0.0), 0);
    assert!(b.issues().contains("NoRoomToSpread"), "{}", b.issues());

    // 3. Parallel heavy rail double at level +1 (overpass, 8 m higher): clears vertically
    let mut c = api();
    let e = route(&mut c, 2);
    assert_eq!(c.add_route(&[0.0, 0.0, 0.0, y, 1.0, 0.0, 0.0, 4000.0, y, 1.0], &[], 2, false), 0, "{}", c.issues());
    assert_eq!(place(&mut c, e, 2000.0, TEMPLATE_ISLAND, 2, 0.0), 0, "{}", c.issues());
}

#[test]
fn t6447_a_spread_never_runs_into_wide_spaced_track() {
    // The island moves the outer rail from -2 to -5 m, leaving 3 or 7 m to the nearer tram track.
    for (centre, clear) in [(-18.0, false), (-22.0, true)] {
        let mut a = api();
        let e = route(&mut a, 2);
        let y = centre * a.w.net.k_at(0.0);
        a.set_route_kind(3);
        a.set_track_spacing(20.0);
        assert_eq!(a.add_route(&[0.0, 0.0, 0.0, y, 0.0, 0.0, 0.0, 4000.0, y, 0.0], &[], 2, false), 0, "{}", a.issues());
        let tram = (0..a.w.net.edge_count() as u32).find(|&f| a.w.net.edge_ok(f) && f != e).unwrap();
        assert_eq!(a.w.net.edge_recs[tram as usize].outer_off_m(), 10.0);
        a.set_route_kind(0);
        let placed = place(&mut a, e, 2000.0, TEMPLATE_ISLAND, 2, 0.0) == 0;
        assert_eq!(placed, clear, "tram at {centre} m: {}", a.issues());
        if !clear {
            assert!(a.issues().contains("NoRoomToSpread"), "{}", a.issues());
        }
    }
}

/// T-5088: two stations on parallel pieces past `LANE_GAP_M` (9 m inner gap) cannot both push toward each other and
/// squeeze the gap below `TRACK_PITCH_M`.
#[test]
fn t5088_two_spreads_past_lane_gap_cannot_squeeze_gap_below_pitch() {
    let mut a = api();
    let k = a.w.net.k_at(0.0);
    let e1 = route(&mut a, 2);
    let y = -13.0 * k; // inner tracks 9 m apart (> LANE_GAP_M = 8.5 m)
    assert_eq!(a.add_route(&[0.0, 0.0, 0.0, y, 0.0, 0.0, 0.0, 4000.0, y, 0.0], &[], 2, false), 0, "{}", a.issues());
    let e2 = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e) && e != e1).unwrap();
    assert_eq!(a.add_station_as(3, e1, 2000.0, 0.0, 200, "A".into(), TEMPLATE_ISLAND, 2, 2000.0, 0.0), 0, "{}", a.issues());
    // B opposite A pushes +3 m toward A's -3 m -> 3 m gap < 4 m: refused
    assert_ne!(a.add_station_as(3, e2, 2000.0, y, 200, "B".into(), TEMPLATE_ISLAND, 2, 2000.0, y), 0);
    assert!(a.issues().contains("NoRoomToSpread"), "{}", a.issues());
    // B clear of A's S-curve: succeeds
    assert_eq!(a.add_station_as(3, e2, 2600.0, y, 200, "B".into(), TEMPLATE_ISLAND, 2, 2600.0, y), 0, "{}", a.issues());
}

/// T-5089: a spread near a dead end (loose end) stays pushed out to the loose end without requiring a rejoin S-curve
/// on that side, including on 4-track bundles, short standalone pieces (both ends loose), and loose ends past a plain
/// joint; clearance against neighbouring tracks is still enforced.
#[test]
fn t5089_spread_near_loose_end_stays_open_and_keeps_clearance() {
    use crate::track::net::push_at;
    // 1. 4-track bundle with station 10 m from dead end at x = 0 (platforms 10..210)
    let mut a = api();
    let e = route(&mut a, 4);
    assert_eq!(place(&mut a, e, 110.0, TEMPLATE_ISLAND, 4, 0.0), 0, "{}", a.issues());
    let pushes = a.w.net.station_spread(station(&a)).unwrap();
    assert_eq!(pushes.len(), 2, "{pushes:?}");
    let len = a.w.net.edge_len[e as usize];
    for p in &pushes {
        assert!(near(p.s[0], 0.0) && near(p.s[1], 210.0), "span extended to loose end: {p:?}");
        assert!(near(p.l[0], 0.0) && near(p.l[1], s160(6.0)), "no rejoin S on dead-end side: {p:?}");
        assert!(near(push_at(p, 0.0, len), p.d) && near(push_at(p, 110.0, len), p.d), "{p:?}");
    }
    // no slow zone on the dead-end side (only on the right S)
    let lims = a.w.net.track_limits(e, pushes[0].key, a.w.net.v_cap(e));
    assert!(lims.iter().all(|l| l.s1 <= 210.0 || l.v >= 160.0 / 3.6 - 0.01), "{lims:?}");

    // 2. Short standalone piece (230 m) with loose ends at BOTH ends: l = [0, 0], push_at returns d everywhere
    let mut b = api();
    assert_eq!(b.add_route(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 230.0, 0.0, 0.0], &[], 2, false), 0, "{}", b.issues());
    let eb = (0..b.w.net.edge_count() as u32).find(|&e| b.w.net.edge_ok(e)).unwrap();
    assert_eq!(place(&mut b, eb, 115.0, TEMPLATE_ISLAND, 2, 0.0), 0, "{}", b.issues());
    let pb = b.w.net.station_spread(station(&b)).unwrap();
    let lb = b.w.net.edge_len[eb as usize];
    assert_eq!(pb.len(), 2, "{pb:?}");
    for p in &pb {
        assert!(near(p.l[0], 0.0) && near(p.l[1], 0.0), "{p:?}");
        for s in [0.0, 50.0, 115.0, 200.0, lb] {
            assert!(near(push_at(p, s, lb), p.d), "s={s} got {} want {}", push_at(p, s, lb), p.d);
        }
    }

    // 3. Loose end past a plain joint: 15 m stub piece + 2000 m piece, station 10 m past joint stays spread across both
    let mut c = api();
    assert_eq!(c.add_route(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 15.0, 0.0, 0.0], &[], 2, false), 0, "{}", c.issues());
    let stub = (0..c.w.net.edge_count() as u32).find(|&e| c.w.net.edge_ok(e)).unwrap();
    let j = c.w.net.edge_b[stub as usize];
    assert_eq!(c.add_route(&[1.0, j as f64, 15.0, 0.0, 0.0, 0.0, 0.0, 2015.0, 0.0, 0.0], &[], 2, false), 0, "{}", c.issues());
    let main = (0..c.w.net.edge_count() as u32).find(|&e| c.w.net.edge_ok(e) && e != stub).unwrap();
    assert_eq!(c.add_station_as(3, main, 125.0, 0.0, 200, "S".into(), TEMPLATE_ISLAND, 2, 125.0, 0.0), 0, "{}", c.issues());
    let pc = c.w.net.station_spread(station(&c)).unwrap();
    assert_eq!(pc.iter().filter(|p| p.piece == stub).count(), 2, "spread extends onto stub: {pc:?}");
    for p in pc.iter().filter(|p| p.piece == stub) {
        let ls = c.w.net.edge_len[stub as usize];
        assert!(near(push_at(p, 0.0, ls), p.d) && near(push_at(p, ls, ls), p.d), "{p:?}");
    }

    // 4. Clearance still enforced on the open dead-end stretch (parallel tram double at y = -8 m refuses)
    let mut d = api();
    let k = d.w.net.k_at(0.0);
    let ed = route(&mut d, 2);
    d.set_route_kind(3);
    assert_eq!(d.add_route(&[0.0, 0.0, 0.0, -8.0 * k, 0.0, 0.0, 0.0, 4000.0, -8.0 * k, 0.0], &[], 2, false), 0, "{}", d.issues());
    d.set_route_kind(0);
    assert_ne!(place(&mut d, ed, 110.0, TEMPLATE_ISLAND, 2, 0.0), 0);
    assert!(d.issues().contains("NoRoomToSpread"), "{}", d.issues());
}

/// T-5089: adjacent stations can spread cleanly:
/// (1) two adjacent Island stations on the same double track 50 m apart stay spread across the gap without double-counting at their seam;
/// (2) an Island station beside an offset Side station on a parallel double extends the pushed neighbour's span across the overlapping platform.
#[test]
fn t5089_spread_near_adjacent_stations_preserves_clearance() {
    use crate::track::net::push_at;
    // 1. Two adjacent Island stations on the same double track (platforms 1900..2100 and 2150..2350, 50 m gap)
    let mut a = api();
    let e = route(&mut a, 2);
    assert_eq!(place(&mut a, e, 2000.0, TEMPLATE_ISLAND, 2, 0.0), 0, "{}", a.issues());
    assert_eq!(place(&mut a, e, 2250.0, TEMPLATE_ISLAND, 2, 0.0), 0, "{}", a.issues());
    let len = a.w.net.edge_len[e as usize];
    let all = a.w.net.spread_all();
    let key0 = a.w.net.edge_recs[e as usize].recs()[0].key;
    let sum_at = |s: f64| all.pushes.iter().filter(|(_, p)| p.piece == e && p.key == key0).map(|(_, p)| push_at(p, s, len)).sum::<f64>();
    for s in [1950.0, 2100.0, 2124.9, 2125.0, 2125.1, 2150.0, 2300.0] {
        assert!(near(sum_at(s), 3.0), "seam at s={s}: got {}", sum_at(s));
    }
    kept_same(&mut a, "two adjacent islands");
    let (quote, charge) = paid(&mut a);
    assert!((quote - charge).abs() < 1e-6, "quoted {quote}, charged {charge}");
    kept_same(&mut a, "two adjacent islands built");

    // 2. Offset side-by-side stations on parallel doubles (Single on bottom pair's outer track 1950..2150 facing out,
    // Island on top pair 1900..2100): bottom pair's pushed span extends across the overlapping platform
    let mut b = api();
    let k = b.w.net.k_at(0.0);
    let top = route(&mut b, 2);
    assert_eq!(b.add_route(&[0.0, 0.0, 0.0, -8.0 * k, 0.0, 0.0, 0.0, 4000.0, -8.0 * k, 0.0], &[], 2, false), 0, "{}", b.issues());
    let bot = (0..b.w.net.edge_count() as u32).find(|&p| b.w.net.edge_ok(p) && p != top).unwrap();
    assert_eq!(b.add_station_as(3, bot, 2050.0, -8.0 * k, 200, "B".into(), TEMPLATE_SINGLE, 1, 2050.0, -12.0 * k), 0, "{}", b.issues());
    assert!(b.w.net.station_spread(station_on(&b, bot)).unwrap().is_empty(), "outer single platform has no spread");
    assert_eq!(b.add_station_as(3, top, 2000.0, 0.0, 200, "A".into(), TEMPLATE_ISLAND, 2, 2000.0, 0.0), 0, "{}", b.issues());
    let pushes = b.w.net.station_spread(station_on(&b, top)).unwrap();
    let bot_south = pushes.iter().filter(|p| p.piece == bot).find(|p| near(p.s[1], 2150.0)).expect("bottom south pushed across overlapping platform");
    assert!(near(bot_south.s[0], 1900.0) && near(bot_south.s[1], 2150.0), "{bot_south:?}");
}

/// T-5127: placing an island platform station right at the dead end of a double track (clicking the dead-end node,
/// `kind == 1`, or within 5 m of it on the edge) places an anchor with island faces and parts the tracks all the way
/// to the dead end instead of falling back to an unspread end-node station.
#[test]
fn t5127_dead_end_double_track_island_station_spreads_tracks() {
    use crate::track::net::{push_at, FACE_LEFT, FACE_RIGHT};

    // 1. Clicking dead-end node a (kind = 1) and dead-end node b (kind = 1) on a 4 km double track
    let mut a = api();
    let e = route(&mut a, 2);
    let len = a.w.net.edge_len[e as usize];
    let (na, nb) = (a.w.net.edge_a[e as usize], a.w.net.edge_b[e as usize]);
    assert_eq!(a.add_station_as(1, na, 0.0, 0.0, 200, "West".into(), TEMPLATE_ISLAND, 2, 0.0, 0.0), 0, "{}", a.issues());
    assert_eq!(a.w.net.platform_len(na), 0, "dead-end node stays a plain loose end");
    let sw = a.last_stations()[0];
    assert!(a.w.net.anchor_of(sw).is_some(), "placed as an anchor");
    assert_eq!(a.station_faces(sw), vec![0, FACE_RIGHT as u8, 1, FACE_LEFT as u8], "island faces");
    assert_eq!(a.station_slots(sw), vec![0, 1], "spread slots");
    assert!(a.w.net.drawn_by_track(e), "piece drawn track by track");
    let pw = a.w.net.station_spread(sw).unwrap();
    assert_eq!(pw.len(), 2, "{pw:?}");
    for p in &pw {
        assert!(near(p.d.abs(), 3.0), "each track pushed 3 m: {p:?}");
        assert!(near(p.s[0], 0.0) && near(p.l[0], 0.0), "open to dead end a: {p:?}");
        assert!(p.l[1] > 50.0, "rejoin S on inner side: {p:?}");
        assert!(near(push_at(p, 0.0, len), p.d), "spread reaches s=0: {p:?}");
    }

    assert_eq!(a.add_station_as(1, nb, 0.0, 0.0, 200, "East".into(), TEMPLATE_ISLAND, 2, len, 0.0), 0, "{}", a.issues());
    assert_eq!(a.w.net.platform_len(nb), 0, "dead-end node b stays a plain loose end");
    let se = a.last_stations()[0];
    let pe = a.w.net.station_spread(se).unwrap();
    assert_eq!(pe.len(), 2, "{pe:?}");
    for p in &pe {
        assert!(near(p.d.abs(), 3.0), "each track pushed 3 m: {p:?}");
        assert!(near(p.s[1], len) && near(p.l[1], 0.0), "open to dead end b: {p:?}");
        assert!(p.l[0] > 50.0, "rejoin S on inner side: {p:?}");
        assert!(near(push_at(p, len, len), p.d), "spread reaches s=len: {p:?}");
    }
    assert_eq!(a.spreads().len(), 4 * 9, "all 4 pushes exported to map");

    // 2. Clicking on the edge within 5 m of the dead end (hits joint_at -> anchor_clear_of)
    let mut b = api();
    let eb = route(&mut b, 2);
    assert_eq!(b.add_station_as(3, eb, 2.0, 0.0, 200, "NearEnd".into(), TEMPLATE_ISLAND, 2, 2.0, 0.0), 0, "{}", b.issues());
    let sb = b.last_stations()[0];
    assert!(b.w.net.anchor_of(sb).is_some(), "near-end edge click placed as anchor");
    let pb = b.w.net.station_spread(sb).unwrap();
    assert_eq!(pb.len(), 2, "{pb:?}");
    assert!(pb.iter().all(|p| near(p.s[0], 0.0) && near(p.l[0], 0.0) && near(p.d.abs(), 3.0)), "{pb:?}");

    // 3. The same spread reaches the dead end on both sides of a plain joint (80 m + 1000 m).
    let mut c = api();
    assert_eq!(c.add_route(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 80.0, 0.0, 0.0], &[], 2, false), 0, "{}", c.issues());
    let e0 = (0..c.w.net.edge_count() as u32).find(|&e| c.w.net.edge_ok(e)).unwrap();
    let (end_a, mid_j) = (c.w.net.edge_a[e0 as usize], c.w.net.edge_b[e0 as usize]);
    assert_eq!(c.add_route(&[1.0, mid_j as f64, 80.0, 0.0, 0.0, 0.0, 0.0, 1080.0, 0.0, 0.0], &[], 2, false), 0, "{}", c.issues());
    let e1 = c.route_pieces[0];
    assert_eq!(c.add_station_as(1, end_a, 0.0, 0.0, 200, "Joined".into(), TEMPLATE_ISLAND, 2, 0.0, 0.0), 0, "{}", c.issues());
    let sc = c.last_stations()[0];
    let pc = c.w.net.station_spread(sc).unwrap();
    assert_eq!(pc.len(), 4, "{pc:?}");
    for (piece, start) in [(e0, 0.0), (e1, 80.0)] {
        let mut pushes = pc.iter().filter(|p| p.piece == piece);
        assert_eq!(pushes.clone().count(), 2, "{pc:?}");
        assert!(pushes.all(|p| near(start + p.s[0], 0.0) && near(p.l[0], 0.0) && near(p.d.abs(), 3.0)), "{pc:?}");
    }

    // 4. Dead-end island refused when a parallel track blocks the spread
    let mut d = api();
    let k = d.w.net.k_at(0.0);
    let ed = route(&mut d, 2);
    let nd = d.w.net.edge_a[ed as usize];
    d.set_route_kind(3);
    assert_eq!(d.add_route(&[0.0, 0.0, 0.0, -8.0 * k, 0.0, 0.0, 0.0, 4000.0, -8.0 * k, 0.0], &[], 2, false), 0, "{}", d.issues());
    d.set_route_kind(0);
    assert_ne!(d.preview_station_as(1, nd, 0.0, 0.0, 200, TEMPLATE_ISLAND, 2, 0.0, 0.0), 0);
    assert!(d.issues().contains("NoRoomToSpread"), "{}", d.issues());
    assert_ne!(d.add_station_as(1, nd, 0.0, 0.0, 200, "Blocked".into(), TEMPLATE_ISLAND, 2, 0.0, 0.0), 0);
    assert!(d.issues().contains("NoRoomToSpread"), "{}", d.issues());
}

#[test]
fn t5127_extending_past_dead_end_island_station_keeps_station_s() {
    let mut a = api();
    let e = route(&mut a, 2);
    let len = a.w.net.edge_len[e as usize];
    let nb = a.w.net.edge_b[e as usize];
    assert_eq!(a.add_station_as(1, nb, 0.0, 0.0, 200, "East".into(), TEMPLATE_ISLAND, 2, len, 0.0), 0, "{}", a.issues());
    let se = a.last_stations()[0];

    let (nx, ny) = (a.w.net.node_x[nb as usize], a.w.net.node_y[nb as usize]);
    assert_eq!(a.add_route(&[1.0, nb as f64, nx, ny, 0.0, 0.0, 0.0, nx + 600.0, ny, 0.0], &[], 2, false), 0, "{}", a.issues());
    let ext = a.route_pieces[0];
    let k0 = a.w.net.edge_recs[e as usize].recs()[0].key;
    let k1 = a.w.net.edge_recs[e as usize].recs()[1].key;
    let ek0 = a.w.net.edge_recs[ext as usize].recs()[0].key;
    let ek1 = a.w.net.edge_recs[ext as usize].recs()[1].key;

    // 1. ±5 m along the whole platform (read from anchor_of + platform_len)
    let (_, anchor_s) = a.w.net.anchor_of(se).unwrap();
    let half_p = a.w.net.platform_len(se) as f64 * 0.5;
    for step in 0..=20 {
        let s = anchor_s - half_p + step as f64 * (half_p * 2.0 / 20.0);
        assert!(near(a.w.net.track_off_at(e, k0, s), 5.0), "s={s}");
        assert!(near(a.w.net.track_off_at(e, k1, s), -5.0), "s={s}");
    }
    // 2. Rails meet at the joint within 1 mm
    assert!((a.w.net.track_off_at(e, k0, len) - a.w.net.track_off_at(ext, ek0, 0.0)).abs() < 1e-3);
    assert!((a.w.net.track_off_at(e, k1, len) - a.w.net.track_off_at(ext, ek1, 0.0)).abs() < 1e-3);
    let net = &a.w.net;
    let width = |s| net.track_off_at(ext, ek0, s) - net.track_off_at(ext, ek1, s);
    let mut last = width(0.0);
    assert!((last - 10.0).abs() < 1e-3);
    for i in 1..=600 {
        let now = width(i as f64);
        assert!(now <= last + 1e-3, "{i} m: {last} -> {now}");
        last = now;
    }
    assert!((last - 4.0).abs() < 1e-3);
    let least = net.edge_kind[ext as usize].spec().min_radius;
    for r in net.edge_recs[ext as usize].eases() {
        assert!(r.len_m()[0] + 1e-3 >= crate::track::lateral::min_ramp_len(r.d_m()[0].abs(), least));
    }
    let rebuilt = net.end_eases(&crate::track::ends::LaidEnds::of(&[ext]));
    assert!(rebuilt.is_empty(), "end_eases should give ext no ease: {rebuilt:?}");

    let mut b = api();
    let eb = route(&mut b, 2);
    let len_b = b.w.net.edge_len[eb as usize];
    let nbb = b.w.net.edge_b[eb as usize];
    assert_eq!(b.add_station_as(1, nbb, 0.0, 0.0, 200, "East".into(), TEMPLATE_ISLAND, 2, len_b, 0.0), 0, "{}", b.issues());
    let (bx, by) = (b.w.net.node_x[nbb as usize], b.w.net.node_y[nbb as usize]);
    assert_eq!(b.add_route(&[1.0, nbb as f64, bx, by, 0.0, 0.0, 0.0, bx + 80.0, by, 0.0], &[], 2, false), 0, "{}", b.issues());
    let short_ext = b.route_pieces[0];
    let short_len = b.w.net.edge_len[short_ext as usize];
    let ek0 = b.w.net.edge_recs[eb as usize].recs()[0].key;
    let ek1 = b.w.net.edge_recs[eb as usize].recs()[1].key;
    let sk0 = b.w.net.edge_recs[short_ext as usize].recs()[0].key;
    let sk1 = b.w.net.edge_recs[short_ext as usize].recs()[1].key;
    assert!((b.w.net.track_off_at(short_ext, sk0, 0.0) - b.w.net.track_off_at(eb, ek0, len_b)).abs() < 1e-3);
    assert!((b.w.net.track_off_at(short_ext, sk1, 0.0) - b.w.net.track_off_at(eb, ek1, len_b)).abs() < 1e-3);
    let end0 = b.w.net.track_off_at(short_ext, sk0, short_len);
    let end1 = b.w.net.track_off_at(short_ext, sk1, short_len);
    assert!((end0 - end1 - 4.0).abs() < 1e-3, "80 m stub: {end0}, {end1}");
    assert!((end0 + end1).abs() < 1e-3, "symmetric curve: end0={end0} end1={end1}");
}

#[test]
fn t5880_station_past_extension_keeps_rails_joined() {
    let mut a = api();
    let e = route(&mut a, 2);
    let len = a.w.net.edge_len[e as usize];
    let nb = a.w.net.edge_b[e as usize];
    assert_eq!(a.add_station_as(1, nb, 0.0, 0.0, 200, "East".into(), TEMPLATE_ISLAND, 2, len, 0.0), 0, "{}", a.issues());
    let se = a.last_stations()[0];

    let (nx, ny) = (a.w.net.node_x[nb as usize], a.w.net.node_y[nb as usize]);
    let snap_e = super::tests::offset_tests::snapshot_rails(&a.w.net, 2.0);
    let (k0, k1) = (a.w.net.edge_recs[e as usize].recs()[0].key, a.w.net.edge_recs[e as usize].recs()[1].key);
    let cap_e = a.w.net.v_cap(e);
    let min_v_before = [k0, k1].map(|k| a.w.net.track_limits(e, k, cap_e).iter().map(|l| l.v).fold(cap_e, f64::min));
    assert_eq!(a.add_route(&[1.0, nb as f64, nx, ny, 0.0, 0.0, 0.0, nx + 600.0, ny, 0.0], &[], 2, false), 0, "{}", a.issues());
    let ext = a.route_pieces[0];
    let (ek0, ek1) = (a.w.net.edge_recs[ext as usize].recs()[0].key, a.w.net.edge_recs[ext as usize].recs()[1].key);

    assert!(!a.w.net.edge_recs[ext as usize].eases().is_empty());
    assert!(a.w.net.stored_spread(se).iter().all(|p| p.piece != ext));
    assert!((a.w.net.track_off_at(e, k0, len) - a.w.net.track_off_at(ext, ek0, 0.0)).abs() < 1e-3);
    assert!((a.w.net.track_off_at(e, k1, len) - a.w.net.track_off_at(ext, ek1, 0.0)).abs() < 1e-3);
    let (_, anchor_s) = a.w.net.anchor_of(se).unwrap();
    let half_p = a.w.net.platform_len(se) as f64 * 0.5;
    for step in 0..=20 {
        let s = anchor_s - half_p + step as f64 * (half_p * 2.0 / 20.0);
        assert!(near(a.w.net.track_off_at(e, k0, s), 5.0), "s={s}");
        assert!(near(a.w.net.track_off_at(e, k1, s), -5.0), "s={s}");
    }

    // 2. Placed rails on `e` stay put, `ext` joins with no step or kink, and speed limits on `e` do not drop
    super::tests::offset_tests::assert_rails_kept("t5880", &a.w.net, &snap_e, 1.0);
    assert_branch_joined(&a, ext);
    for (slot, &k) in [k0, k1].iter().enumerate() {
        let min_v_after = a.w.net.track_limits(e, k, cap_e).iter().map(|l| l.v).fold(cap_e, f64::min);
        assert!(min_v_after >= min_v_before[slot] - 1e-6, "slot {slot} speed dropped: {min_v_after} < {}", min_v_before[slot]);
    }
    let ext_len = a.w.net.edge_len[ext as usize];

    // 3. remove_station: every rail of e and ext at ±2 m, rails meet at nb, end_eases empty; undo restores first state
    let snap_before: Vec<(f64, f64)> = (0..=60).map(|i| {
        let s = (i as f64 * 10.0).min(ext_len);
        (a.w.net.track_off_at(ext, ek0, s), a.w.net.track_off_at(ext, ek1, s))
    }).collect();
    assert_eq!(a.remove_station(se), 0, "{}", a.issues());
    for s in [0.0, len - 100.0, len] {
        assert!((a.w.net.track_off_at(e, k0, s) - 2.0).abs() < 1e-3, "e k0 s={s}");
        assert!((a.w.net.track_off_at(e, k1, s) - (-2.0)).abs() < 1e-3, "e k1 s={s}");
    }
    for s in [0.0, 50.0, 200.0, ext_len] {
        assert!((a.w.net.track_off_at(ext, ek0, s) - 2.0).abs() < 1e-3, "ext k0 s={s}");
        assert!((a.w.net.track_off_at(ext, ek1, s) - (-2.0)).abs() < 1e-3, "ext k1 s={s}");
    }
    assert!((a.w.net.track_off_at(e, k0, len) - a.w.net.track_off_at(ext, ek0, 0.0)).abs() < 1e-3);
    assert!((a.w.net.track_off_at(e, k1, len) - a.w.net.track_off_at(ext, ek1, 0.0)).abs() < 1e-3);
    let all: Vec<u32> = (0..a.w.net.edge_count() as u32).filter(|&x| a.w.net.edge_ok(x)).collect();
    assert!(a.w.net.end_eases(&crate::track::ends::LaidEnds::of(&all)).is_empty());
    assert_eq!(a.undo(), 0, "{}", a.issues());
    for (i, &(o0, o1)) in snap_before.iter().enumerate() {
        let s = (i as f64 * 10.0).min(ext_len);
        assert!((a.w.net.track_off_at(ext, ek0, s) - o0).abs() < 1e-3, "undo s={s}");
        assert!((a.w.net.track_off_at(ext, ek1, s) - o1).abs() < 1e-3, "undo s={s}");
    }

    // 4. set_station_props to a longer platform: rails meet at nb, no rail on ext beyond ±5 m + 1 mm
    assert_eq!(a.set_station_props(se, 300, "East".into()), 0, "{}", a.issues());
    assert!((a.w.net.track_off_at(e, k0, len) - a.w.net.track_off_at(ext, ek0, 0.0)).abs() < 1e-3);
    assert!((a.w.net.track_off_at(e, k1, len) - a.w.net.track_off_at(ext, ek1, 0.0)).abs() < 1e-3);
    for step in 0..=(ext_len / 10.0) as usize {
        let s = (step as f64 * 10.0).min(ext_len);
        assert!(a.w.net.track_off_at(ext, ek0, s).abs() <= 5.0 + 1e-3, "s={s}: {}", a.w.net.track_off_at(ext, ek0, s));
        assert!(a.w.net.track_off_at(ext, ek1, s).abs() <= 5.0 + 1e-3, "s={s}: {}", a.w.net.track_off_at(ext, ek1, s));
    }

    // 4b. Delete the station and place a new island at the same anchor: rails meet at nb within 1 mm
    assert_eq!(a.remove_station(se), 0, "{}", a.issues());
    let (ax, ay, _) = geom::pos_at(a.w.net.edge_pieces(e), anchor_s);
    assert_eq!(a.add_station_as(3, e, ax, ay, 200, "East".into(), TEMPLATE_ISLAND, 2, ax, ay), 0, "{}", a.issues());
    assert!(a.w.net.edge_recs[ext as usize].eases().is_empty(), "ext eases after re-add: {:?}", a.w.net.edge_recs[ext as usize].eases());
    assert!((a.w.net.track_off_at(e, k0, len) - a.w.net.track_off_at(ext, ek0, 0.0)).abs() < 1e-3);
    assert!((a.w.net.track_off_at(e, k1, len) - a.w.net.track_off_at(ext, ek1, 0.0)).abs() < 1e-3);

    // 5. Same delete check with ext drawn toward nb (its b end at nb)
    let mut b = api();
    let eb = route(&mut b, 2);
    let len_b = b.w.net.edge_len[eb as usize];
    let nbb = b.w.net.edge_b[eb as usize];
    assert_eq!(b.add_station_as(1, nbb, 0.0, 0.0, 200, "East".into(), TEMPLATE_ISLAND, 2, len_b, 0.0), 0, "{}", b.issues());
    let sb = b.last_stations()[0];
    let (bx, by) = (b.w.net.node_x[nbb as usize], b.w.net.node_y[nbb as usize]);
    assert_eq!(b.add_route(&[0.0, 0.0, bx + 600.0, by, 0.0, 1.0, nbb as f64, bx, by, 0.0], &[], 2, false), 0, "{}", b.issues());
    let ext_b = b.route_pieces[0];
    assert_eq!(b.w.net.edge_b[ext_b as usize], nbb);
    assert!(!b.w.net.edge_recs[ext_b as usize].eases().is_empty());
    assert_eq!(b.remove_station(sb), 0, "{}", b.issues());
    let ext_b_len = b.w.net.edge_len[ext_b as usize];
    let (bk0, bk1) = (b.w.net.edge_recs[ext_b as usize].recs()[0].key, b.w.net.edge_recs[ext_b as usize].recs()[1].key);
    for s in [0.0, ext_b_len * 0.5, ext_b_len] {
        assert!((b.w.net.track_off_at(ext_b, bk0, s) - 2.0).abs() < 1e-3, "rev ext bk0 s={s}");
        assert!((b.w.net.track_off_at(ext_b, bk1, s) - (-2.0)).abs() < 1e-3, "rev ext bk1 s={s}");
    }
    let all_b: Vec<u32> = (0..b.w.net.edge_count() as u32).filter(|&x| b.w.net.edge_ok(x)).collect();
    assert!(b.w.net.end_eases(&crate::track::ends::LaidEnds::of(&all_b)).is_empty());
}

#[test]
fn t6395_a_branch_on_a_station_curve_matches_a_fresh_spread() {
    let (mut a, e, _, _) = island_across_joint();
    let snap = super::tests::offset_tests::snapshot_rails(&a.w.net, 2.0);
    let branch = [2.0, e as f64, 1060.0, 0.0, 0.0, 0.0, 0.0, 1460.0, 120.0, 0.0];
    assert_eq!(a.add_route(&branch, &[], 2, false), 0, "{}", a.issues());
    assert_branch_joined(&a, a.route_pieces[0]);
    super::tests::offset_tests::assert_rails_kept("station branch", &a.w.net, &snap, 1.0);
}

#[test]
fn t6395_carrying_on_into_a_platform_just_past_a_station_says_why() {
    let mut a = api();
    let e = route(&mut a, 2);
    let n = a.w.net.edge_b[e as usize];
    let x = a.w.net.node_x[n as usize];
    assert_eq!(a.add_station_as(1, n, 0.0, 0.0, 200, "End".into(), TEMPLATE_ISLAND, 2, x, 0.0), 0, "{}", a.issues());
    let st = a.last_stations()[0];
    let before = a.w.net.station_spread(st).unwrap();
    let jx = x + 30.0;
    assert_eq!(a.add_route(&[0.0, 0.0, jx, 0.0, 0.0, 0.0, 0.0, jx + 2000.0, 0.0, 0.0], &[], 2, false), 0, "{}", a.issues());
    let next = a.route_pieces[0];
    let j = a.w.net.edge_a[next as usize];
    assert_eq!(place(&mut a, next, jx + 100.0, TEMPLATE_SIDE, 2, 0.0), 0, "{}", a.issues());
    let ext = [1.0, n as f64, x, 0.0, 0.0, 1.0, j as f64, jx, 0.0, 0.0];
    let _ = a.preview_route(&ext, &[], 2, false);
    assert!(a.issues().is_empty(), "preview refused: {}", a.issues());
    assert_eq!(a.add_route(&ext, &[], 2, false), 0, "edit refused: {}", a.issues());
    let bridge = a.route_pieces[0];
    let kept: Vec<_> = a.w.net.stored_spread(st).iter().filter(|p| p.piece == e).copied().collect();
    assert_eq!(kept, before);
    assert_branch_end_joined(&a, bridge, 0);
    assert_branch_end_joined(&a, bridge, 1);
}

fn island_across_joint() -> (TrackApi, u32, u32, u32) {
    // Double in two pieces: [0..1080] and [1080..2080], island at 900 (platform [800..1000]), joint at 1080 is 80 m past platform end (inside S)
    let mut a = api();
    assert_eq!(a.add_route(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1080.0, 0.0, 0.0], &[], 2, false), 0, "{}", a.issues());
    let e1 = a.route_pieces[0];
    let j = a.w.net.edge_b[e1 as usize];
    let (jx, jy) = (a.w.net.node_x[j as usize], a.w.net.node_y[j as usize]);
    assert_eq!(a.add_route(&[1.0, j as f64, jx, jy, 0.0, 0.0, 0.0, jx + 1000.0, jy, 0.0], &[], 2, false), 0, "{}", a.issues());
    assert_eq!(a.add_station_as(3, e1, 900.0, 0.0, 200, "Mid".into(), TEMPLATE_ISLAND, 2, 900.0, 0.0), 0, "{}", a.issues());
    let st = a.last_stations()[0];
    let k0 = a.w.net.edge_recs[e1 as usize].recs()[0].key;
    assert!(a.w.net.spread_push_at(e1, k0, a.w.net.edge_len[e1 as usize], &[]).abs() > 0.1, "joint must be inside S");
    assert!(a.w.net.spread_push_at(e1, k0, 1060.0, &[]).abs() > 0.1, "60 m past platform must be inside S");
    (a, e1, j, st)
}

fn assert_refresh_matches(a: &TrackApi, st: u32, width: u8, tracks: u8) {
    let net = &a.w.net;
    let mut stored = net.station_spread(st).unwrap();
    let mut refreshed = net.refresh_stored_spread_s(st, false).1.unwrap();
    for list in [&mut stored, &mut refreshed] {
        list.sort_by_key(|p| (p.piece, p.key));
    }
    let label = format!("({width}, {tracks}) stored {stored:?}, refreshed {refreshed:?}");
    assert_eq!(stored.len(), refreshed.len(), "{label}");
    for (p, q) in stored.iter().zip(&refreshed) {
        assert_eq!((p.piece, p.key), (q.piece, q.key), "{label}");
        assert!((p.d - q.d).abs() < 0.01, "{label}");
        for i in 0..2 {
            assert!((p.s[i] - q.s[i]).abs() < 0.01 && (p.l[i] - q.l[i]).abs() < 0.01, "{label}");
        }
    }
}

#[test]
fn t6121_branch_five_metres_past_curve_keeps_full_length() {
    let (mut a, e, joint, st) = island_across_joint();
    let net = &a.w.net;
    let east = net.node_ports[joint as usize].ends().iter().map(|c| c >> 1).find(|&p| p != e).unwrap();
    let stored = net.station_spread(st).unwrap();
    let key = net.edge_recs[east as usize].recs()[0].key;
    let p = stored.iter().find(|p| p.piece == east && p.key == key).unwrap();
    let s = p.s[1] + p.l[1] + 5.0;
    let x = net.node_x[joint as usize] + s;
    let branch = [2.0, east as f64, x, 0.0, 0.0, 0.0, 0.0, x + 400.0, 120.0, 0.0];
    a.set_route_pick(&[east as f64, 0.0, s, -1.0, -1.0, -1.0, f64::NAN, -1.0]);
    assert_eq!(a.add_route(&branch, &[], 1, false), 0, "{}", a.issues());
    assert!(a.issues().is_empty(), "{}", a.issues());
    let node = a.w.net.edge_a[a.route_pieces[0] as usize];
    assert!((a.w.net.node_x[node as usize] - x).abs() < 1e-3);
    assert_eq!(a.w.net.station_spread(st).unwrap(), stored);
    assert_refresh_matches(&a, st, 2, 1);
}

#[test]
fn t6121_a_station_curve_runs_on_through_a_branch() {
    for tracks in [1, 2] {
        let (mut a, e, joint, st) = island_across_joint();
        let net = &a.w.net;
        let east = net.node_ports[joint as usize].ends().iter().map(|c| c >> 1).find(|&p| p != e).unwrap();
        let push = net.station_spread(st).unwrap().into_iter().find(|p| p.piece == east).unwrap();
        let x = net.node_x[joint as usize] + push.throat().1 + 40.0;
        let branch = [2.0, east as f64, x, 0.0, 0.0, 0.0, 0.0, x + 400.0, 120.0, 0.0];
        assert_eq!(a.add_route(&branch, &[], tracks, false), 0, "{}", a.issues());
        let br = a.route_pieces[0];
        let node = a.w.net.edge_a[br as usize];
        let ends = a.w.net.node_ports[node as usize].ends();
        let main = ends.iter().find(|&&c| c & 1 == 1).unwrap() >> 1;
        let straight = ends.iter().map(|c| c >> 1).find(|&p| p != main && p != br).unwrap();
        let joined = |a: &TrackApi, outgoing: u32, pushed: bool| {
            let net = &a.w.net;
            let end = net.edge_len[main as usize];
            for (slot, r) in net.edge_recs[outgoing as usize].recs().iter().enumerate() {
                let key = net.edge_recs[main as usize].recs()[slot].key;
                let (x, y, _) = net.track_pos_at(main, key, end);
                let (bx, by, _) = net.track_pos_at(outgoing, r.key, 0.0);
                assert!((x - bx).hypot(y - by) < 1e-3 * net.k_at(y), "{tracks} tracks, slot {slot}");
                for (piece, key, s) in [(main, key, end), (outgoing, r.key, 0.0)] {
                    let d = net.spread_push_at(piece, key, s, &[]).abs();
                    assert!(if pushed { d > 0.1 } else { d == 0.0 }, "{tracks} tracks, piece {piece}, slot {slot}, push {d}");
                }
            }
        };
        assert_eq!(a.set_station_props(st, crate::track::params::PLATFORM_MAX, "Mid".into()), 0, "{}", a.issues());
        assert!(a.issues().is_empty(), "{}", a.issues());
        let check = |a: &TrackApi, pushed| {
            for p in [br, straight] {
                joined(a, p, pushed);
            }
        };
        check(&a, true);
        assert_refresh_matches(&a, st, 2, tracks);
        let stored = a.w.net.station_spread(st).unwrap();
        assert_eq!(a.remove_station(st), 0, "{}", a.issues());
        check(&a, false);
        assert_eq!(a.undo(), 0, "{}", a.issues());
        check(&a, true);
        assert_eq!(a.delete_edge(br), 0, "{}", a.issues());
        let fresh = a.w.net.compute_station_spread_full(st, false).1.unwrap();
        for p in stored.iter().filter(|p| p.piece == e) {
            let q = fresh.iter().find(|q| q.piece == e && q.key == p.key).unwrap();
            for side in 0..2 {
                assert!((p.l[side] - q.l[side]).abs() < 0.01, "stored {p:?}, fresh {q:?}");
            }
        }
    }
}

fn quad_island_end() -> (TrackApi, u32, u32, u32, f64, Vec<u8>) {
    let fixture = quad_end(TEMPLATE_ISLAND);
    let (a, e1, _, _, len, keys) = &fixture;
    assert!(a.w.net.spread_push_at(*e1, keys[0], *len, &[]).abs() > 0.1, "quad end j must be inside station curve");
    fixture
}

fn bare_quad(end: f64) -> (TrackApi, u32) {
    let mut a = api();
    assert_eq!(a.add_route(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, end, 0.0, 0.0], &[], 4, false), 0, "{}", a.issues());
    let e1 = a.route_pieces[0];
    (a, e1)
}

fn quad_end(template: u8) -> (TrackApi, u32, u32, u32, f64, Vec<u8>) {
    let (mut a, e1) = bare_quad(1040.0);
    let j = a.w.net.edge_b[e1 as usize];
    assert_eq!(a.add_station_as(3, e1, 900.0, 0.0, 200, "Mid".into(), template, 4, 900.0, 0.0), 0, "{}", a.issues());
    let st = a.last_stations()[0];
    let len = a.w.net.edge_len[e1 as usize];
    let keys: Vec<u8> = a.w.net.edge_recs[e1 as usize].recs().iter().map(|r| r.key).collect();
    (a, e1, j, st, len, keys)
}

fn assert_branch_joined(a: &TrackApi, br: u32) {
    let net = &a.w.net;
    let n = net.edge_a[br as usize];
    let pairs = net.node_at(n);
    for (slot, r) in net.edge_recs[br as usize].recs().iter().enumerate() {
        let i = pairs.ends.iter().position(|x| x.edge == br && x.slot == slot && x.w == 0).unwrap();
        assert_eq!(pairs.conn[i].len(), 1, "branch slot {slot}");
        let x = pairs.ends[pairs.conn[i][0]];
        let key = net.edge_recs[x.edge as usize].recs()[x.slot].key;
        let (mx, my, mh) = net.track_pos_at(x.edge, key, net.edge_len[x.edge as usize] * x.w as f64);
        let (bx, by, bh) = net.track_pos_at(br, r.key, 0.0);
        let gap = (mx - bx).hypot(my - by) / net.k_at(my);
        let delta = geom::wrap(bh - mh - if x.w == 0 { PI } else { 0.0 });
        assert!(gap < 1e-3, "branch {br} slot {slot} gap {gap} m, heading difference {delta} rad");
    }
}

#[test]
fn t6121_branch_at_a_kink_follows_the_joined_piece() {
    let (mut a, e, j, _) = island_across_joint();
    let net = &a.w.net;
    let east = net.node_ports[j as usize].ends().iter().map(|c| c >> 1).find(|&p| p != e).unwrap();
    let far = net.edge_b[east as usize];
    let x = net.node_x[j as usize];
    assert_eq!(a.set_node(far, x + 1000.0, 1.0, 0.0, false), 0, "{}", a.issues());
    let net = &a.w.net;
    let key = net.edge_recs[e as usize].recs()[0].key;
    let len = net.edge_len[e as usize];
    let (_, _, th) = net.track_pos_at(e, key, len);
    let offset = net.track_off_at(e, key, len);
    assert!(((net.node_heading[j as usize] - th).sin() * offset).abs() > 1e-3);
    a.set_route_pick(&[e as f64, key as f64, len, -1.0, -1.0, -1.0, f64::NAN, -1.0]);
    let branch = [1.0, j as f64, x, 0.0, 0.0, 0.0, 0.0, x + 400.0, 120.0, 0.0];
    assert_eq!(a.add_route(&branch, &[], 1, false), 0, "{}", a.issues());
    let br = a.route_pieces[0];
    assert_eq!(a.w.net.edge_a[br as usize], j);
    assert_branch_joined(&a, br);
}

#[test]
fn t6121_a_branch_starts_where_clicked_on_a_station_curve() {
    for (width, tracks) in [(2, 1), (2, 2), (4, 2)] {
        let (mut a, e, st, x) = if width == 4 {
            let (a, e, _, st, _, _) = quad_island_end();
            (a, e, st, 1020.0)
        } else {
            let (a, e, _, st) = island_across_joint();
            (a, e, st, 1060.0)
        };
        let snap = super::tests::offset_tests::snapshot_rails(&a.w.net, 2.0);
        let branch = [2.0, e as f64, x, 0.0, 0.0, 0.0, 0.0, x + 400.0, 120.0, 0.0];
        let pick = |a: &mut TrackApi| {
            if width == 4 {
                a.set_route_pick(&[e as f64, 0.0, x, 1.0, -1.0, -1.0, f64::NAN, -1.0]);
            }
        };
        pick(&mut a);
        let _ = a.preview_route(&branch, &[], tracks, false);
        assert!(a.issues().is_empty(), "{width} -> {tracks} preview: {}", a.issues());
        pick(&mut a);
        assert_eq!(a.add_route(&branch, &[], tracks, false), 0, "{}", a.issues());
        assert!(a.issues().is_empty(), "{}", a.issues());
        let br = a.route_pieces[0];
        let net = &a.w.net;
        let node = net.edge_a[br as usize];
        let actual = net.node_x[node as usize];
        assert!((actual - x).abs() < 1e-3, "{width} -> {tracks} clicked {x}, got {actual}");
        if width == 4 {
            for slot in 0..2 {
                assert!(net.linked_ends(br << 1, slot).iter().any(|&(_, s)| s == slot), "picked slot {slot}");
            }
        }
        assert_branch_joined(&a, br);
        if width == 4 {
            super::tests::offset_tests::assert_rails_kept("(4, 2)", &a.w.net, &snap, 1.0);
            let bytes = a.save();
            let mut b = api();
            assert!(b.load(&bytes), "(4, 2) reload");
            super::tests::offset_tests::assert_rails_kept("(4, 2) reload", &b.w.net, &snap, 1.0);
            assert_branch_joined(&b, br);
        } else {
            assert_refresh_matches(&a, st, width, tracks);
        }
        for length in [220, 180] {
            assert_eq!(a.set_station_props(st, length, "Mid".into()), 0, "{}", a.issues());
            assert_branch_joined(&a, br);
        }
        assert_eq!(a.remove_station(st), 0, "{}", a.issues());
        assert_branch_joined(&a, br);
        assert_eq!(a.undo(), 0, "{}", a.issues());
        assert_branch_joined(&a, br);
    }
}

#[test]
fn t5880_branch_on_station_s_stays_at_click() {
    for tracks in [1u8, 2u8] {
        for from_edge in [false, true] {
            let (mut a, e1, j, _) = island_across_joint();
            let (jx, jy) = (a.w.net.node_x[j as usize], a.w.net.node_y[j as usize]);
            let snap = super::tests::offset_tests::snapshot_rails(&a.w.net, 2.0);
            let label = format!("{tracks}-track {}", if from_edge { "edge-60m" } else { "joint" });
            let branch = if from_edge {
                [2.0, e1 as f64, 1060.0, 0.0, 0.0, 0.0, 0.0, 1460.0, 120.0, 0.0]
            } else {
                [1.0, j as f64, jx, jy, 0.0, 0.0, 0.0, jx + 400.0, jy + 120.0, 0.0]
            };
            let _ = a.preview_route(&branch, &[], tracks, false);
            assert!(a.issues().is_empty(), "{label} preview issues: {}", a.issues());
            super::tests::offset_tests::assert_rails_unchanged(&format!("{label} preview"), &a.w.net, &snap, 0.001);
            assert_eq!(a.add_route(&branch, &[], tracks, false), 0, "{label} edit issues: {}", a.issues());
            assert!(a.issues().is_empty(), "{label} edit issues: {}", a.issues());
            let br = a.route_pieces[0];
            let jn = a.w.net.edge_a[br as usize];
            assert!((a.w.net.node_x[jn as usize] - branch[2]).abs() < 1e-3, "{label}");
            assert_branch_joined(&a, br);
            super::tests::offset_tests::assert_rails_kept(&label, &a.w.net, &snap, 0.001);
        }
    }

    // Side station platform spanning a plain joint: clicking inside the platform on the far piece moves past the platform end
    let mut c = api();
    assert_eq!(c.add_route(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 950.0, 0.0, 0.0], &[], 2, false), 0, "{}", c.issues());
    let ce1 = c.route_pieces[0];
    let cj = c.w.net.edge_b[ce1 as usize];
    assert_eq!(c.add_route(&[1.0, cj as f64, 950.0, 0.0, 0.0, 0.0, 0.0, 2000.0, 0.0, 0.0], &[], 2, false), 0, "{}", c.issues());
    let ce2 = c.route_pieces[0];
    assert_eq!(c.add_station_as(3, ce1, 900.0, 0.0, 200, "Span".into(), TEMPLATE_SIDE, 2, 900.0, 0.0), 0, "{}", c.issues());
    let c_branch = [2.0, ce2 as f64, 980.0, 0.0, 0.0, 0.0, 0.0, 1400.0, 120.0, 0.0];
    assert_eq!(c.add_route(&c_branch, &[], 2, false), 0, "platform-spanning-joint branch: {}", c.issues());
    let c_jn = c.w.net.edge_a[c.route_pieces[0] as usize];
    assert!(
        c.w.net.node_x[c_jn as usize] >= 1000.0 + crate::track::wasm::draw::PLAT_TURNOUT_CLEAR - 1e-6,
        "platform-spanning-joint branch landed inside platform: x={}",
        c.w.net.node_x[c_jn as usize]
    );

    // A second fixture puts the joint near the end of the curve.
    let (probe, pe1, _, pst) = island_across_joint();
    let s_end = probe
        .w
        .net
        .station_spread(pst)
        .unwrap()
        .iter()
        .filter(|p| p.piece == pe1 && p.d.abs() > 1e-6)
        .map(|p| p.s[1] + p.l[1])
        .fold(0.0f64, f64::max);
    let joint_x = s_end - 2.0;
    let mut d = api();
    assert_eq!(d.add_route(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, joint_x, 0.0, 0.0], &[], 2, false), 0, "{}", d.issues());
    let de1 = d.route_pieces[0];
    let dj = d.w.net.edge_b[de1 as usize];
    let (djx, djy) = (d.w.net.node_x[dj as usize], d.w.net.node_y[dj as usize]);
    assert_eq!(d.add_route(&[1.0, dj as f64, djx, djy, 0.0, 0.0, 0.0, djx + 1000.0, djy, 0.0], &[], 2, false), 0, "{}", d.issues());
    assert_eq!(d.add_station_as(3, de1, 900.0, 0.0, 200, "NearJoint".into(), TEMPLATE_ISLAND, 2, 900.0, 0.0), 0, "{}", d.issues());
    let d_branch = [1.0, dj as f64, djx, djy, 0.0, 0.0, 0.0, djx + 400.0, 120.0, 0.0];
    assert_eq!(d.add_route(&d_branch, &[], 2, false), 0, "joint-near-S-end branch: {}", d.issues());
    let d_br = d.route_pieces[0];
    let d_jn = d.w.net.edge_a[d_br as usize];
    assert_eq!(d_jn, dj);
    assert_branch_joined(&d, d_br);

    let mut b = api();
    let eb = route(&mut b, 2);
    let len_b = b.w.net.edge_len[eb as usize];
    let nb = b.w.net.edge_b[eb as usize];
    assert_eq!(b.add_station_as(1, nb, 0.0, 0.0, 200, "End".into(), TEMPLATE_ISLAND, 2, len_b, 0.0), 0, "{}", b.issues());
    let st_b = b.last_stations()[0];
    let spread_b_before = b.w.net.station_spread(st_b).unwrap();
    let (bx, by) = (b.w.net.node_x[nb as usize], b.w.net.node_y[nb as usize]);
    let single_ext = [1.0, nb as f64, bx, by, 0.0, 0.0, 0.0, bx + 400.0, by, 0.0];
    let pv = b.preview_route(&single_ext, &[], 1, false);
    assert!(b.issues().is_empty(), "{}", b.issues());
    let ghost = super::tests::offset_tests::preview_polylines(&pv, &b.preview_speeds)[0][0];
    assert_eq!(b.add_route(&single_ext, &[], 1, false), 0, "{}", b.issues());
    let br = b.route_pieces[0];
    let p = b.w.net.rail(br, b.w.net.edge_recs[br as usize].recs()[0].key).point(0.0);
    assert!((p[0] - ghost[0]).hypot(p[1] - ghost[1]) / b.w.net.k_at(by) < 1e-3);
    assert!(b.w.net.edge_recs[eb as usize].recs().iter().any(|r| {
        let q = b.w.net.rail(eb, r.key).point(len_b);
        (p[0] - q[0]).hypot(p[1] - q[1]) / b.w.net.k_at(by) < 1e-3
    }));
    assert_eq!(b.w.net.station_spread(st_b).unwrap(), spread_b_before);
}

#[test]
fn t5880_crossover_in_station_s_allowed_and_meets_after_delete() {
    let mut a = api();
    assert_eq!(a.add_route(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 3000.0, 0.0, 0.0], &[], 2, false), 0, "{}", a.issues());
    let e = a.route_pieces[0];
    assert_eq!(place(&mut a, e, 1500.0, TEMPLATE_ISLAND, 2, 0.0), 0, "{}", a.issues());
    let st = station(&a);
    let recs = a.w.net.edge_recs[e as usize].recs();
    let (k0, k1) = (recs[0].key, recs[1].key);
    assert!(a.w.net.spread_push_at(e, k0, 1635.0, &[]).abs() > 0.1, "crossover start must be inside S");
    let (p0x, p0y, _) = a.w.net.track_pos_at(e, k0, 1635.0);
    let (p1x, p1y, _) = a.w.net.track_pos_at(e, k1, 1715.0);
    a.set_route_join(&[p0x, p0y, p1x, p1y]);
    assert_eq!(
        a.add_route(&[2.0, e as f64, 1635.0, 0.0, 0.0, 2.0, e as f64, 1715.0, 0.0, 0.0], &[], 1, false),
        0,
        "crossover inside S should be allowed: {}",
        a.issues()
    );
    let xo = a.route_pieces[0];
    assert!(a.w.net.is_crossover_single(xo));
    assert_eq!(a.remove_station(st), 0, "{}", a.issues());

    let xo_key = a.w.net.edge_recs[xo as usize].recs()[0].key;
    let xo_len = a.w.net.edge_len[xo as usize];
    for (w, s_xo) in [(0usize, 0.0), (1usize, xo_len)] {
        let (x, y, _) = a.w.net.track_pos_at(xo, xo_key, s_xo);
        let n = a.w.net.end_node(xo, w as u32);
        let mut best = f64::INFINITY;
        for &c in a.w.net.node_ports[n as usize].ends() {
            let (oe, ow) = (c >> 1, c & 1);
            if oe == xo {
                continue;
            }
            let os = if ow == 0 { 0.0 } else { a.w.net.edge_len[oe as usize] };
            for r in a.w.net.edge_recs[oe as usize].recs() {
                let (ox, oy, _) = a.w.net.track_pos_at(oe, r.key, os);
                best = best.min((x - ox).hypot(y - oy));
            }
        }
        assert!(best < 1e-3, "crossover end {w} missed host rail by {best:.4} m after remove_station");
    }
}

#[test]
fn t5880_mend_keeps_crossover_inside_station_s() {
    let mut a = api();
    a.set_auto_crossovers(false);
    assert_eq!(a.add_route(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2000.0, 0.0, 0.0], &[], 2, false), 0, "{}", a.issues());
    let e = a.route_pieces[0];
    assert_eq!(a.add_station_as(3, e, 300.0, 0.0, 200, "West".into(), TEMPLATE_ISLAND, 2, 300.0, 0.0), 0, "{}", a.issues());
    let s1 = a.last_stations()[0];
    assert_eq!(a.add_station_as(3, e, 1700.0, 0.0, 200, "East".into(), TEMPLATE_ISLAND, 2, 1700.0, 0.0), 0, "{}", a.issues());
    let s2 = a.last_stations()[0];
    assert_eq!(a.set_line_with_trains(0, &[s1, s2], 4, 2, 0, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());

    let mut b = api();
    b.set_load_level(crate::track::save::OLD_CYCLES);
    assert!(b.load(&a.save()));
    assert!(!b.line_broken(0) && b.runs_join(0), "mend should keep cycle crossovers inside S");
    let xos = b.line_crossovers(0);
    assert!(!xos.is_empty(), "mend should lay crossovers");
    let in_s = xos.iter().any(|&xo| {
        [0u32, 1].into_iter().any(|w| {
            let n = b.w.net.end_node(xo, w);
            b.w.net.node_ports[n as usize].ends().iter().any(|&c| {
                let (oe, ow) = (c >> 1, c & 1);
                if oe == xo {
                    return false;
                }
                let os = if ow == 0 { 0.0 } else { b.w.net.edge_len[oe as usize] };
                b.w.net.edge_recs[oe as usize].recs().iter().any(|r| b.w.net.spread_push_at(oe, r.key, os, &[]).abs() > 0.01)
            })
        })
    });
    assert!(in_s, "expected at least one mended crossover end inside a station S-curve");
}

#[test]
fn t5880_uneven_curve_facing_islands_seam() {
    let mut a = api();
    // Straight section [0..1200] meeting a tight curved section (curve speed < straight speed, so shorter full S).
    assert_eq!(
        a.add_route(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2200.0, 800.0, 0.0], &[1200.0, 0.0, 350.0, 0.0], 2, false),
        0,
        "{}",
        a.issues()
    );
    let e = a.route_pieces[0];
    let len = a.w.net.edge_len[e as usize];
    // Find a chainage on the straight (high speed) and a chainage on the curve (lower speed) separated by a gap
    // between 2 * full_short and full_short + full_long so asymmetric 2*full would fail to seam both.
    let v_straight = a.w.net.edge_limits(e, a.w.net.v_cap(e)).iter().find(|l| l.s0 < 500.0).map(|l| l.v).unwrap();
    let curve_lim = a.w.net.edge_limits(e, a.w.net.v_cap(e)).iter().min_by(|x, y| x.v.total_cmp(&y.v)).copied().unwrap();
    let full_long = geom::s_len(3.0, v_straight);
    let full_short = geom::s_len(3.0, curve_lim.v);
    assert!(full_short < full_long - 20.0, "need distinct S lengths: short={full_short:.1} long={full_long:.1}");
    let curve_mid = (curve_lim.s0 + curve_lim.s1) * 0.5;
    assert!(curve_mid + 120.0 < len && curve_mid > 600.0);
    // Gap between platform ends: midpoint of (2 * full_short, full_short + full_long).
    let gap = (2.0 * full_short + (full_short + full_long)) * 0.5;
    let straight_mid = curve_mid - 200.0 - gap;
    assert!(straight_mid > 300.0);

    let (sx, sy, _) = geom::pos_at(a.w.net.edge_pieces(e), straight_mid);
    let (cx, cy, _) = geom::pos_at(a.w.net.edge_pieces(e), curve_mid);
    assert_eq!(a.add_station_as(3, e, sx, sy, 200, "Straight".into(), TEMPLATE_ISLAND, 2, sx, sy), 0, "{}", a.issues());
    let s1 = a.last_stations()[0];
    assert_eq!(a.add_station_as(3, e, cx, cy, 200, "Curve".into(), TEMPLATE_ISLAND, 2, cx, cy), 0, "{}", a.issues());
    let s2 = a.last_stations()[0];

    let sp1 = a.w.net.station_spread(s1).unwrap();
    let sp2 = a.w.net.station_spread(s2).unwrap();
    assert!(sp1.iter().any(|p| p.l[1] == 0.0), "straight station should seam: {sp1:?}");
    assert!(sp2.iter().any(|p| p.l[0] == 0.0), "curved station should seam: {sp2:?}");

    let seam_s = (straight_mid + 100.0 + curve_mid - 100.0) * 0.5;
    let recs = a.w.net.edge_recs[e as usize].recs();
    for (r, want) in recs.iter().zip([5.0, -5.0]) {
        let lo = a.w.net.track_off_at(e, r.key, seam_s - 0.5);
        let hi = a.w.net.track_off_at(e, r.key, seam_s + 0.5);
        assert!((lo - want).abs() < 1e-3 && (hi - want).abs() < 1e-3, "seam jump: lo={lo:.4} hi={hi:.4} want={want}");
    }
}

/// T-4941 (g4d): Add a track, Remove track, rebuild and one-track switches preserve surviving tracks' platform faces so
/// spread stations keep their spread instead of silently dropping faces to 0.
#[test]
fn t4941_add_and_remove_track_preserve_island_faces_and_spread() {
    use super::tests::offset_tests::{assert_rails_kept, snapshot_rails};
    use crate::track::net::{PlatformAt, FACE_LEFT, FACE_RIGHT, FACE_SIDES};
    let faces_of = |a: &TrackApi, m: u32| -> Vec<(u8, u16)> {
        let mut v: Vec<(u8, u16)> = a.w.net.node_platforms(m).filter_map(|(_, p)| match p.at() {
            Some(PlatformAt::On { key, face, .. }) => Some((key, face & FACE_SIDES)),
            _ => None,
        }).collect();
        v.sort_by_key(|x| x.0);
        v
    };

    // 1. Add a track beside a built 2-track island station: faces and spread survive through Add a track and Construct
    let mut a = api();
    let e = route(&mut a, 2);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert_eq!(place(&mut a, e, 2000.0, TEMPLATE_ISLAND, 2, 0.0), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let m = station(&a);
    let was_faces = faces_of(&a, m);
    assert_eq!(was_faces.len(), 2);
    assert_eq!(a.add_track(&[e], 1), 0, "{}", a.issue_kinds());
    assert_eq!(faces_of(&a, m), was_faces, "add_track keeps faces");
    assert_eq!(a.w.net.station_spread(m).unwrap().len(), 3, "all 3 tracks spread after add_track");
    let (quote, charge) = paid(&mut a);
    assert!((quote - charge).abs() < 1e-6, "quoted {quote}, charged {charge}");
    assert_eq!(faces_of(&a, m), was_faces, "construct keeps faces");
    assert_eq!(a.w.net.station_spread(m).unwrap().len(), 3, "all 3 tracks stay spread after construct");

    // 2. Reduce 3-track island station piece 3 -> 2 (triggers anchor_followed -> anchor_laid): surviving 2 keep faces,
    //    exact rails, and their existing spread push without shifting (T-6554).
    let mut b = api();
    let eb = route(&mut b, 2);
    assert_eq!(b.add_track(&[eb], 1), 0, "{}", b.issue_kinds());
    assert_eq!(place(&mut b, eb, 2000.0, TEMPLATE_ISLAND, 3, 0.0), 0, "{}", b.issues());
    let mb = station(&b);
    let keys_b: Vec<u8> = b.w.net.edge_recs[eb as usize].recs().iter().map(|r| r.key).collect();
    let before_b_pushes: Vec<_> = b.w.net.station_spread(mb).unwrap().into_iter().filter(|p| p.key != keys_b[2]).collect();
    let before_b_rails: Vec<_> = super::tests::offset_tests::snapshot_rails(&b.w.net, 10.0)
        .into_iter()
        .filter(|&(pe, k, _)| !(pe == eb && k == keys_b[2]))
        .collect();
    {
        let mut d = b.w.net.edge_data(eb).unwrap();
        d.tracks = d.tracks.without(&[2], b.w.net.right_hand);
        assert_eq!(b.run(lay_piece(&b.w.net, eb, d)), 0, "{}", b.issues());
    }
    super::tests::offset_tests::assert_rails_kept("t4941 3->2 delete", &b.w.net, &before_b_rails, 1.0);
    let fb = faces_of(&b, mb);
    let mut want_b = vec![(keys_b[0], FACE_RIGHT), (keys_b[1], FACE_LEFT)];
    want_b.sort_by_key(|x| x.0);
    assert_eq!(fb, want_b, "surviving island pair keeps faces: {fb:?}");
    let pb = b.w.net.station_spread(mb).unwrap();
    assert_eq!(pb, before_b_pushes, "surviving track keeps its exact pre-delete +6 m push: {pb:?}");
    assert_eq!(pb.len(), 1);
    assert!(near(pb[0].d, 6.0), "{pb:?}");

    // 3. Reduce 2-track island piece 2 -> 1, then Add a track back on the right (1 -> 2, triggers doubled -> anchor_laid)
    let mut kept = snapshot_rails(&b.w.net, 10.0);
    kept.retain(|&(e, key, _)| e != eb || key == keys_b[0]);
    {
        let mut d = b.w.net.edge_data(eb).unwrap();
        d.tracks = d.tracks.keep_one(keys_b[0], 1).unwrap();
        assert_eq!(b.run(lay_piece(&b.w.net, eb, d)), 0, "{}", b.issues());
    }
    assert_rails_kept("t4941 2->1", &b.w.net, &kept, 1.0);
    let f1 = faces_of(&b, mb);
    assert!(f1.iter().all(|&(k, f)| k == keys_b[0] && f == FACE_RIGHT), "surviving single track keeps face: {f1:?}");
    let single = snapshot_rails(&b.w.net, 10.0);
    assert_eq!(b.add_track(&[eb], -1), 0, "{}", b.issue_kinds());
    assert_rails_kept("t4941 1->2", &b.w.net, &single, 1.0);
    let f2 = faces_of(&b, mb);
    assert!(f2.iter().any(|&(k, f)| k == keys_b[0] && f == FACE_RIGHT), "original track keeps face after 1 -> 2 add_track: {f2:?}");
    let p2 = b.w.net.station_spread(mb).unwrap();
    assert_eq!(p2.len(), 1, "only the kept track has a push: {p2:?}");
    assert_eq!(p2[0].key, keys_b[0]);
    assert!(near(p2[0].d, 6.0), "{p2:?}");
    assert_island_room(&b, eb);

    // 4. Switching a 2-track island station to one-track keeps its surviving track's face (and spread)
    let mut c = api();
    let ec = route(&mut c, 2);
    assert_eq!(place(&mut c, ec, 2000.0, TEMPLATE_ISLAND, 2, 0.0), 0, "{}", c.issues());
    let mc = station(&c);
    assert_eq!(c.set_station_tracks(mc, true), 0, "{}", c.issues());
    let fc = faces_of(&c, mc);
    assert_eq!(fc.len(), 1);
    assert_ne!(fc[0].1, 0, "one-track switch preserves surviving face: {fc:?}");
    let pc = c.w.net.station_spread(mc).unwrap();
    assert_eq!(pc.len(), 1, "inward face on one track pushes the other track 6 m: {pc:?}");
    assert!(near(pc[0].d.abs(), 6.0), "{pc:?}");
}

fn assert_island_room(a: &TrackApi, e: u32) {
    use crate::track::params::{PLATFORM_STRIP_M, TRACK_PITCH_M};
    let net = &a.w.net;
    let tracks = net.edge_recs[e as usize].recs();
    let gap = net.track_off_at(e, tracks[0].key, 2000.0) - net.track_off_at(e, tracks[1].key, 2000.0);
    assert!(near(gap, TRACK_PITCH_M + PLATFORM_STRIP_M), "the island has its room: {gap} m");
}

fn built_single_with_blueprint_track() -> (TrackApi, u32, u8) {
    let mut a = api();
    let e = route(&mut a, 2);
    assert_eq!(a.add_track(&[e], 1), 0, "{}", a.issue_kinds());
    assert_eq!(place(&mut a, e, 2000.0, TEMPLATE_ISLAND, 3, 0.0), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let mut d = a.w.net.edge_data(e).unwrap();
    let key = d.tracks.recs()[0].key;
    d.tracks = d.tracks.without(&[2], a.w.net.right_hand);
    assert_eq!(a.run(lay_piece(&a.w.net, e, d)), 0, "{}", a.issues());
    let mut d = a.w.net.edge_data(e).unwrap();
    d.tracks = d.tracks.keep_one(key, 1).unwrap();
    assert_eq!(a.run(lay_piece(&a.w.net, e, d)), 0, "{}", a.issues());
    assert_eq!(a.add_track(&[e], -1), 0, "{}", a.issue_kinds());
    (a, e, key)
}

#[test]
fn t6610_construct_keeps_the_built_single() {
    use super::tests::offset_tests::{assert_rails_kept, snapshot_rails};
    let (mut a, e, key) = built_single_with_blueprint_track();
    let pushes = a.w.net.station_spread(station(&a)).unwrap();
    assert_eq!(pushes.len(), 1, "only the built track has a push: {pushes:?}");
    assert_eq!(pushes[0].key, key);
    assert!(near(pushes[0].d, 6.0), "{pushes:?}");
    assert_island_room(&a, e);
    let kept = snapshot_rails(&a.w.net, 10.0);
    let (quote, charge) = paid(&mut a);
    assert!((quote - charge).abs() < 1e-6, "quoted {quote}, charged {charge}");
    assert_rails_kept("t6610 Construct", &a.w.net, &kept, 1.0);
    assert_island_room(&a, e);
}

#[test]
fn t6610_construct_lays_an_explicit_platform_edit_despite_the_relay() {
    let (mut a, e, _) = built_single_with_blueprint_track();
    let n = station(&a);
    let platform = a.w.net.node_platforms(n).next().unwrap().0;
    assert_eq!(a.set_platform_edges(n, platform.0, 0.0, 1, 0), 0, "{}", a.issues());
    assert!(a.w.net.station_planned(n));
    assert_island_room(&a, e);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let offsets = a.w.net.slot_offs_at(e, 2000.0);
    assert!(near(offsets[0] - offsets[1], crate::track::params::TRACK_PITCH_M), "{offsets:?}");
}

fn place_on(a: &mut TrackApi, e: u32, x: f64, tpl: u8) -> u32 {
    let y0 = a.w.net.node_y[a.w.net.edge_a[e as usize] as usize];
    let k = a.w.net.k_at(y0);
    // aim at e's current drawn centre (accounting for any spread already pushing e aside)
    let recs = a.w.net.edge_recs[e as usize].recs();
    let shift: f64 = recs.iter().map(|r| a.pushed_at(e, r.key, x)).sum::<f64>() / recs.len() as f64;
    let y = y0 + shift * k;
    a.add_station_as(3, e, x, y0, 200, "S".into(), tpl, 2, x, y)
}

/// T-4941: side-by-side stations on adjacent parallel pieces coordinate their spread together as one cluster instead of
/// each pushing the other's tracks and double-counting shared strips.
#[test]
fn t4941_side_by_side_stations_on_parallel_pieces_share_one_strip() {
    let top_bot = |a: &TrackApi, e1: u32, e2: u32| {
        let y1 = a.w.net.node_y[a.w.net.edge_a[e1 as usize] as usize];
        let y2 = a.w.net.node_y[a.w.net.edge_a[e2 as usize] as usize];
        if y1 >= y2 { (e1, e2) } else { (e2, e1) }
    };

    // 1. Old two-pair quad (4 m between inner tracks): Side platforms on each pair share ONE 6 m strip (+3 m / -3 m)
    let mut a = api();
    let (q1, q2) = quad(&mut a);
    let (e1, e2) = top_bot(&a, q1, q2);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert_eq!(place_on(&mut a, e1, 2000.0, TEMPLATE_SIDE), 0, "{}", a.issues());
    let s1 = station_on(&a, e1);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let built_before = a.costs()[1];
    // Place second Side station in blueprint on the pair beside (offset 30 m so it stays a separate station, not joined)
    assert_eq!(place_on(&mut a, e2, 2030.0, TEMPLATE_SIDE), 0, "{}", a.issues());
    let s2 = station_on(&a, e2);
    assert_ne!(a.w.net.station_of(s1), a.w.net.station_of(s2), "two separate side-by-side stations");
    assert!((a.costs()[1] - built_before).abs() < 1e-6, "blueprint partner must not change built cost: {} vs {built_before}", a.costs()[1]);
    let p1 = a.w.net.station_spread(s1).unwrap();
    let p2 = a.w.net.station_spread(s2).unwrap();
    assert_eq!(p1, p2, "both stations share one coordinated spread");
    assert_eq!(p1.len(), 4, "all 4 tracks move: {p1:?}");
    let d1: Vec<f64> = p1.iter().filter(|p| p.piece == e1).map(|p| p.d).collect();
    let d2: Vec<f64> = p1.iter().filter(|p| p.piece == e2).map(|p| p.d).collect();
    assert!(d1.iter().all(|&d| near(d, 3.0)), "e1 moves +3 m left: {d1:?}");
    assert!(d2.iter().all(|&d| near(d, -3.0)), "e2 moves -3 m right: {d2:?}");
    assert_eq!(a.w.net.spread_all().pushes.len(), 4, "cluster emitted once in spread_all");
    kept_same(&mut a, "side-by-side mixed built and blueprint");
    let (quote, charge) = paid(&mut a);
    assert!((quote - charge).abs() < 1e-6, "quoted {quote}, charged {charge}");
    kept_same(&mut a, "side-by-side both built");

    // Deleting the cluster leader updates the surviving partner's spread via spread_update
    assert_eq!(a.remove_station(s1), 0, "{}", a.issues());
    let solo = a.w.net.spread_all();
    assert_eq!(solo.pushes.len(), 2, "surviving station pushes e1 alone: {:?}", solo.pushes);
    assert!(solo.pushes.iter().all(|(_, p)| p.piece == e1 && near(p.d, 6.0)), "{:?}", solo.pushes);

    // 2. Two doubles drawn 8 m apart (12 m centre-to-centre): Side on each shares ONE strip (+1 m / -1 m -> 10 m gap)
    let mut b = api();
    let k = b.w.net.k_at(0.0);
    let b1 = route(&mut b, 2);
    assert_eq!(b.add_route(&[0.0, 0.0, 0.0, -12.0 * k, 0.0, 0.0, 0.0, 4000.0, -12.0 * k, 0.0], &[], 2, false), 0, "{}", b.issues());
    let b2 = (0..b.w.net.edge_count() as u32).find(|&p| b.w.net.edge_ok(p) && p != b1).unwrap();
    assert_eq!(place_on(&mut b, b1, 2000.0, TEMPLATE_SIDE), 0, "{}", b.issues());
    assert_eq!(place_on(&mut b, b2, 2030.0, TEMPLATE_SIDE), 0, "{}", b.issues());
    assert_ne!(b.w.net.station_of(station_on(&b, b1)), b.w.net.station_of(station_on(&b, b2)));
    let pb = b.w.net.spread_all();
    assert_eq!(pb.pushes.len(), 4, "8 m apart doubles emitted once: {:?}", pb.pushes);
    assert!(pb.pushes.iter().filter(|(_, p)| p.piece == b1).all(|(_, p)| near(p.d, 1.0)), "{:?}", pb.pushes);
    assert!(pb.pushes.iter().filter(|(_, p)| p.piece == b2).all(|(_, p)| near(p.d, -1.0)), "{:?}", pb.pushes);

    // 3. Island on each pair of an old two-pair quad matches Island on a 4-track piece (outer two move +-6 m, inner two 0 m)
    let mut c = api();
    let (cq1, cq2) = quad(&mut c);
    let (c1, c2) = top_bot(&c, cq1, cq2);
    assert_eq!(place_on(&mut c, c1, 2000.0, TEMPLATE_ISLAND), 0, "{}", c.issues());
    assert_eq!(place_on(&mut c, c2, 2030.0, TEMPLATE_ISLAND), 0, "{}", c.issues());
    assert_ne!(c.w.net.station_of(station_on(&c, c1)), c.w.net.station_of(station_on(&c, c2)));
    let pc = c.w.net.spread_all();
    assert_eq!(pc.pushes.len(), 2, "only outer two tracks move: {:?}", pc.pushes);
    assert!(pc.pushes.iter().any(|(_, p)| p.piece == c1 && near(p.d, 6.0)), "{:?}", pc.pushes);
    assert!(pc.pushes.iter().any(|(_, p)| p.piece == c2 && near(p.d, -6.0)), "{:?}", pc.pushes);
}

#[test]
fn t4998_edge_add_price_and_station_faces_uses() {
    use crate::track::net::{ALIGHT_ONLY, BOARD_ONLY, FACE_LEFT, FACE_RIGHT};
    let row_prices = |a: &TrackApi, m: u32| picture_rows(a, m, |r| r[9]);
    let mut a = api();
    let e = route(&mut a, 2);
    assert_eq!(place(&mut a, e, 2000.0, TEMPLATE_SIDE, 2, 0.0), 0, "{}", a.issues());
    let m = station(&a);
    // Blueprint station: edge_price is 0
    assert_eq!(row_prices(&a, m), vec![0.0, 0.0]);
    // Construct -> built Side station: adding an inner edge on either track shows the exact spread cost Construct will charge
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let p_side = row_prices(&a, m);
    assert!(p_side[0] > 0.0 && (p_side[0] - p_side[1]).abs() < 1e-6, "built Side edge prices: {p_side:?}");
    let rows = edges_of(&a, m);
    // Add inner edge on track 0 (held until Construct): quote matches hovered price, and track 1's inner edge now costs 0 (shared strip)
    assert_eq!(a.set_platform_edges(m, rows[0].0, 0.0, 2, 3), 0, "{}", a.issues());
    let quote = a.blueprint_cost();
    assert!((quote - p_side[0]).abs() < 1e-6, "hovered {p_side:?} vs quote {quote}");
    assert_eq!(row_prices(&a, m), vec![0.0, 0.0], "track 0 has both edges, track 1 shares strip");
    // Before Construct, station_faces carries only the laid outer edge with its BOARD_ONLY use (not the held inner edge)
    assert_eq!(
        a.station_faces(m),
        vec![0, (FACE_LEFT | (u16::from(BOARD_ONLY) << 2)) as u8, 1, FACE_RIGHT as u8],
        "held inner edge not laid yet"
    );
    // Construct: now both edges of track 0 are laid with BOARD_ONLY left and ALIGHT_ONLY right
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert_eq!(
        a.station_faces(m),
        vec![
            0,
            (FACE_LEFT | FACE_RIGHT | (u16::from(BOARD_ONLY) << 2) | (u16::from(ALIGHT_ONLY) << 4)) as u8,
            1,
            FACE_RIGHT as u8,
        ],
        "laid Spanish track uses in station_faces"
    );
}

/// T-5169: station spread traces each track individually across joints via saved track-to-track links:
/// 1. When a 4-track piece splits at M with slots 0-1 forking into a 2-track Y-junction while slots 2-3 carry 1-to-1
///    into a 2-track continuation, both outer tracks carry the full S onto every connected piece.
/// 2. A 4-track piece narrowing to a 2-track piece (slots 0-1 linked, slots 2-3 dead-end) carries slot 0's S onto the
///    2-track piece while slot 3 treats the dead-end node as loose and stays pushed open to it.
#[test]
fn t5169_spread_continues_per_track_past_branch_and_narrowing() {
    let free = |x: f64, y: f64| [0.0, 0.0, x, y, 0.0];
    let ends = |p: [f64; 5], q: [f64; 5]| -> Vec<f64> { p.iter().chain(q.iter()).copied().collect() };

    // 1. 4-track A (0..2000) -> M (2000): slots 0-1 fork onto two 2-track pieces (d1, d1_alt) while slots 2-3 carry
    // 1-to-1 onto 2-track d2. Side platforms on middle two tracks (slots 1-2) centred at x = 1800 (span 1700..1900,
    // 100 m to M): pushes slot 0 (+6 m) and slot 3 (-6 m). Full 160 km/h S for 6 m is ~208 m; 40 km/h least is ~52 m.
    let mut a = api();
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(2000.0, 0.0)), &[], 4, false), 0, "{}", a.issues());
    let p_a = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e)).unwrap();
    assert_eq!(a.set_tracks_way(&[p_a, p_a], &[1, 2], &[1, 2]), 0, "{}", a.issues());
    let m_node = a.w.net.edge_b[p_a as usize];
    a.set_route_join(&[2000.0, 4.0, f64::NAN, f64::NAN]);
    assert_eq!(a.add_route(&ends([1.0, m_node as f64, 2000.0, 0.0, 0.0], free(4000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    let p_d1 = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e) && e != p_a).unwrap();
    a.set_route_join(&[2000.0, -4.0, f64::NAN, f64::NAN]);
    assert_eq!(a.add_route(&ends([1.0, m_node as f64, 2000.0, 0.0, 0.0], free(4000.0, -600.0)), &[], 2, false), 0, "{}", a.issues());
    let p_d2 = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e) && e != p_a && e != p_d1).unwrap();
    a.set_route_join(&[2000.0, 4.0, f64::NAN, f64::NAN]);
    assert_eq!(a.add_route(&ends([1.0, m_node as f64, 2000.0, 0.0, 0.0], free(4000.0, 600.0)), &[], 2, false), 0, "{}", a.issues());
    let p_d1_alt = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e) && e != p_a && e != p_d1 && e != p_d2).unwrap();
    assert_eq!(place(&mut a, p_a, 1800.0, TEMPLATE_SIDE, 2, 0.0), 0, "{}", a.issues());
    let pushes = a.w.net.station_spread(station(&a)).unwrap();
    let key0 = a.w.net.edge_recs[p_a as usize].recs()[0].key;
    let key3 = a.w.net.edge_recs[p_a as usize].recs()[3].key;
    let p0 = pushes.iter().find(|p| p.piece == p_a && p.key == key0).expect("slot 0 pushed on A");
    let p3 = pushes.iter().find(|p| p.piece == p_a && p.key == key3).expect("slot 3 pushed on A");
    assert!(near(p0.l[1], s160(6.0)), "slot 0 S runs full length through the fork: {p0:?}");
    assert!(near(p3.l[1], s160(6.0)), "slot 3 S runs full length past Y-fork on slots 0-1: {p3:?}");
    assert!(pushes.iter().any(|p| p.piece == p_d2 && near(p.d, -6.0)), "slot 3 push carries onto d2: {pushes:?}");
    for piece in [p_d1, p_d1_alt] {
        assert!(pushes.iter().any(|p| p.piece == piece && near(p.d, 6.0)), "slot 0 push carries onto {piece}: {pushes:?}");
    }

    // 2. 4-track A (0..2000) narrowing to 2-track B (2000..4000, linked to slots 0-1; slots 2-3 dead-end at M).
    // Side platforms on middle two tracks centred at x = 1850 (span 1750..1950, 50 m to M < 52 m + 20 m):
    // slot 0 carries its full S onto 2-track B, while slot 3 sees M as a loose end and stays pushed open to M.
    let mut b = api();
    assert_eq!(b.add_route(&ends(free(0.0, 0.0), free(2000.0, 0.0)), &[], 4, false), 0, "{}", b.issues());
    let q_a = (0..b.w.net.edge_count() as u32).find(|&e| b.w.net.edge_ok(e)).unwrap();
    assert_eq!(b.set_tracks_way(&[q_a, q_a], &[1, 2], &[1, 2]), 0, "{}", b.issues());
    let m2 = b.w.net.edge_b[q_a as usize];
    b.set_route_join(&[2000.0, 4.0, f64::NAN, f64::NAN]);
    assert_eq!(b.add_route(&ends([1.0, m2 as f64, 2000.0, 0.0, 0.0], free(4000.0, 0.0)), &[], 2, false), 0, "{}", b.issues());
    let q_b = (0..b.w.net.edge_count() as u32).find(|&e| b.w.net.edge_ok(e) && e != q_a).unwrap();
    assert_eq!(place(&mut b, q_a, 1850.0, TEMPLATE_SIDE, 2, 0.0), 0, "{}", b.issues());
    let pb = b.w.net.station_spread(station(&b)).unwrap();
    let k0 = b.w.net.edge_recs[q_a as usize].recs()[0].key;
    let k3 = b.w.net.edge_recs[q_a as usize].recs()[3].key;
    let q0 = pb.iter().find(|p| p.piece == q_a && p.key == k0).expect("slot 0 pushed on A");
    let q3 = pb.iter().find(|p| p.piece == q_a && p.key == k3).expect("slot 3 pushed on A");
    assert!(near(q0.l[1], s160(6.0)), "slot 0 runs full S into 2-track B: {q0:?}");
    assert!(pb.iter().any(|p| p.piece == q_b && near(p.d, 6.0)), "slot 0 push emitted on 2-track B: {pb:?}");
    assert!(near(q3.l[1], 0.0) && near(q3.s[1], 2000.0), "dead-ended slot 3 stays open to M: {q3:?}");
}

/// T-5062: on a 5-track piece spread by an existing station on `[0, 1]`, hovering the drawn midpoints of every
/// 2-of-5 window (`[0,1]`, `[1,2]`, `[2,3]`, `[3,4]`) picks that exact window via `lane_window`, both when merging
/// within 12% and when placing a separate station past 12%.
#[test]
fn t5062_all_two_of_five_windows_with_spread() {
    let mut a = api();
    let e = route(&mut a, 5);
    let k = a.w.net.k_at(0.0);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    // Built Island on left pair [0, 1] spreads all 5 tracks: base [+8, +4, 0, -4, -8] -> [+11, +1, -3, -7, -11].
    assert_eq!(place(&mut a, e, 2000.0, TEMPLATE_ISLAND, 2, 6.0 * k), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let m = station(&a);

    // 1. Within 12% (x = 2000): states mark existing [0, 1] as 2.0 and newly covered tracks of [w, w+1] as 1.0.
    let cur0 = a.w.net.slot_offs_at(e, 2000.0);
    assert!((cur0[0] - cur0[1] - 10.0).abs() < 0.05, "island gap widened to 10 m: {cur0:?}");
    for w in 0..4usize {
        let hover_y = (cur0[w] + cur0[w + 1]) * 0.5 * k;
        let pick = a.station_pick(e, 2000.0, 0.0, 200, TEMPLATE_SIDE, 2, 2000.0, hover_y);
        assert_eq!(pick[0], m as f64, "window [{w},{}] merges with m", w + 1);
        let states: Vec<f64> = pick[super::super::stations::STATION_PICK_HEADER..].chunks(super::super::stations::STATION_PICK_STRIDE).map(|r| r[5]).collect();
        let want: Vec<f64> = (0..5)
            .map(|i| if i < 2 { 2.0 } else if i == w || i == w + 1 { 1.0 } else { 0.0 })
            .collect();
        assert_eq!(states, want, "merged window [{w},{}] with spread (cur={cur0:?})", w + 1);
    }

    // 2. Past 12% (x = 2030, still inside the existing spread span): every 2-of-5 window [0,1]..[3,4] is picked cleanly.
    let x_out = 2030.0 * k;
    let cur1 = a.w.net.slot_offs_at(e, 2030.0);
    for w in 0..4usize {
        let hover_y = (cur1[w] + cur1[w + 1]) * 0.5 * k;
        let pick = a.station_pick(e, x_out, 0.0, 200, TEMPLATE_SIDE, 2, x_out, hover_y);
        assert_eq!(pick[0], -1.0, "window [{w},{}] past 12% does not merge", w + 1);
        let states: Vec<f64> = pick[super::super::stations::STATION_PICK_HEADER..].chunks(super::super::stations::STATION_PICK_STRIDE).map(|r| r[5]).collect();
        let want: Vec<f64> = (0..5).map(|i| if i == w || i == w + 1 { 1.0 } else { 0.0 }).collect();
        assert_eq!(states, want, "separate window [{w},{}] with spread (cur={cur1:?})", w + 1);
    }

    // 3. Single template on a spread 2-track piece reads drawn (pushed) positions too: inner face on track 0
    // (+1.5 m -> FACE_RIGHT) pushes track 1 from -2 m to -8 m; Single hovering -8 m picks track 1 cleanly.
    let mut b = api();
    let e2 = route(&mut b, 2);
    assert_eq!(place(&mut b, e2, 2000.0, TEMPLATE_SINGLE, 1, 1.5 * k), 0, "{}", b.issues());
    let off1 = b.w.net.track_off_at(e2, b.w.net.edge_recs[e2 as usize].recs()[1].key, 2000.0);
    assert!((off1 + 8.0).abs() < 0.05, "inner single platform pushes track 1 to -8 m: {off1}");
    let pick = b.station_pick(e2, 2000.0, 0.0, 200, TEMPLATE_SINGLE, 1, 2000.0, off1 * k);
    assert_eq!(pick[super::super::stations::STATION_PICK_HEADER..].chunks(super::super::stations::STATION_PICK_STRIDE).map(|r| r[5]).collect::<Vec<_>>(), vec![2.0, 1.0]);
}

/// The piece a double drawn 8 m south of y = `y` along x = 0..4000 makes (4 m between inner tracks: it would spread
/// beside an island if spreads were derived again).
fn parallel_south(a: &mut TrackApi, y: f64) -> u32 {
    let before: Vec<u32> = (0..a.w.net.edge_count() as u32).filter(|&e| a.w.net.edge_ok(e)).collect();
    let y = y - 8.0 * a.w.net.k_at(y);
    assert_eq!(a.add_route(&[0.0, 0.0, 0.0, y, 0.0, 0.0, 0.0, 4000.0, y, 0.0], &[], 2, false), 0, "drawing beside must not spread or refuse: {}", a.issues());
    (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e) && !before.contains(&e)).unwrap()
}
/// The anchor that is not `s`.
fn other_anchor(a: &TrackApi, s: u32) -> u32 {
    (0..a.w.net.node_count() as u32).find(|&n| a.w.net.node_ok(n) && a.w.net.anchor_of(n).is_some() && n != s).unwrap()
}

/// T-5170 (Rules 1 & 4): station spreads are computed and stored once on platform edits; drawing, branching, deleting
/// or editing never spreads, shifts or refuses another station's:
/// 1. parallel track drawn beside a Side station never spreads it or refuses with NoRoomToSpread, even where spreading
///    would have no room, and it stays unspread across save/reload (and when another station on its piece goes);
/// 2. branching off a spread station's S-curve or deleting that branch never re-validates, shifts, or refuses its spread;
/// 3. deleting, editing, or placing one station never re-spreads its neighbours against parallel track drawn since:
///    unrelated neighbours stay untouched, while shortened/seamed neighbours and cluster survivors refresh S lengths on
///    existing pieces only.
#[test]
fn t5170_edits_never_respread_a_neighbour() {
    // 1. Side platform station near a junction (no room to spread if it tried) + parallel track drawn 8 m away
    let mut a = api();
    let e = route(&mut a, 2);
    let j = a.w.net.edge_a[e as usize];
    assert_eq!(a.add_route(&[1.0, j as f64, 0.0, 0.0, 0.0, 0.0, 0.0, -2000.0, 0.0, 0.0], &[], 2, false), 0, "{}", a.issues());
    assert_eq!(a.add_route(&[1.0, j as f64, 0.0, 0.0, 0.0, 0.0, 0.0, -2000.0, 600.0, 0.0], &[], 2, false), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert_eq!(place(&mut a, e, 150.0, TEMPLATE_SIDE, 2, 0.0), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let m = station(&a);
    assert!(a.w.net.station_spread(m).unwrap().is_empty());
    let built_before = a.costs()[1];
    parallel_south(&mut a, 0.0);
    assert!(a.w.net.station_spread(m).unwrap().is_empty(), "Side station stays unspread");
    assert!((a.costs()[1] - built_before).abs() < 1e-6, "built cost unchanged");
    // Reload keeps Side station unspread (LSS1 written with count 0)
    let saved = crate::track::save::encode(&a.w.net);
    assert!(saved.windows(4).any(|w| w == b"LSS1"), "LSS1 written for known empty spread");
    let reloaded = crate::track::world::TrackWorld::new(crate::track::save::decode(&saved).unwrap());
    let rm = (0..reloaded.net.node_count() as u32).find(|&n| reloaded.net.node_ok(n) && reloaded.net.anchor_of(n).is_some()).unwrap();
    assert!(reloaded.net.station_spread(rm).unwrap().is_empty(), "reloaded Side station stays unspread beside parallel track");

    // 1 (review Finding 6). A Side station and an island on one piece, parallel track drawn: deleting the island must
    // not silently spread the Side station into it
    let mut a = api();
    let e = route(&mut a, 2);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert_eq!(place(&mut a, e, 1000.0, TEMPLATE_SIDE, 2, 0.0), 0, "{}", a.issues());
    let s_side = station_on(&a, e);
    assert_eq!(place(&mut a, e, 2500.0, TEMPLATE_ISLAND, 2, 0.0), 0, "{}", a.issues());
    let s_isl = other_anchor(&a, s_side);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    parallel_south(&mut a, 0.0);
    assert!(a.w.net.station_spread(s_side).unwrap().is_empty());
    assert_eq!(a.remove_station(s_isl), 0, "{}", a.issues());
    assert!(a.w.net.station_spread(s_side).unwrap().is_empty(), "deleting s_isl must not silently spread unspread Side station s_side");

    // 3a. Two far islands A (x=1000) and B (x=3000) on one double, parallel double e2 drawn 8 m south.
    //    Editing B and deleting B must leave A's spread and price untouched, and e2 unpushed at A.
    let mut a = api();
    let e1 = route(&mut a, 2);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert_eq!(place(&mut a, e1, 1000.0, TEMPLATE_ISLAND, 2, 0.0), 0, "{}", a.issues());
    let sa = station_on(&a, e1);
    assert_eq!(place(&mut a, e1, 3000.0, TEMPLATE_ISLAND, 2, 0.0), 0, "{}", a.issues());
    let sb = other_anchor(&a, sa);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let (sa_orig, sa_price_orig) = (a.w.net.station_spread(sa).unwrap(), a.w.net.spread_split(sa));
    let e2 = parallel_south(&mut a, 0.0);
    assert_eq!(a.w.net.station_spread(sa).unwrap(), sa_orig);
    assert!(!a.w.net.spread_all().pieces.contains(&e2));
    assert_eq!(a.set_station_props(sb, 240, "B".into()), 0, "{}", a.issues());
    assert_eq!(a.w.net.station_spread(sa).unwrap(), sa_orig, "editing B must not touch A's spread");
    assert_eq!(a.w.net.spread_split(sa), sa_price_orig, "editing B must not change A's price");
    assert_eq!(a.remove_station(sb), 0, "{}", a.issues());
    assert_eq!(a.w.net.station_spread(sa).unwrap(), sa_orig, "deleting B must not re-spread A against e2");
    assert_eq!(a.w.net.spread_split(sa), sa_price_orig, "deleting B must not change A's price");
    assert!(!a.w.net.spread_all().pieces.contains(&e2), "e2 must stay completely unpushed after deleting B");

    // 3b/3c. A (x=1000) seamed to B (x=1250), or with its right S shortened to 80 m by non-matching B (x=1300), parallel double drawn:
    //    deleting B must give A back its full 160 km/h right S on its own piece ONLY, never pushing the parallel one
    for (bx, tpl_b, seamed) in [(1250.0, TEMPLATE_ISLAND, true), (1300.0, TEMPLATE_SIDE, false)] {
        let mut b = api();
        let be1 = route(&mut b, 2);
        assert_eq!(place(&mut b, be1, 1000.0, TEMPLATE_ISLAND, 2, 0.0), 0, "{}", b.issues());
        let bsa = station_on(&b, be1);
        assert_eq!(place(&mut b, be1, bx, tpl_b, 2, 0.0), 0, "{}", b.issues());
        let bsb = other_anchor(&b, bsa);
        let right_s = if seamed { 0.0 } else { 80.0 };
        assert!(b.w.net.station_spread(bsa).unwrap().iter().all(|p| near(p.l[1], right_s)), "seamed {seamed}: A's right S {right_s} m");
        let be2 = parallel_south(&mut b, 0.0);
        assert_eq!(b.remove_station(bsb), 0, "{}", b.issues());
        let bsa_after = b.w.net.station_spread(bsa).unwrap();
        assert_eq!(bsa_after.len(), 2, "seamed {seamed}: A pushes only its own piece: {bsa_after:?}");
        assert!(bsa_after.iter().all(|p| p.piece == be1 && near(p.l[1], s160(3.0))), "seamed {seamed}: A's right S restored: {bsa_after:?}");
        assert!(!b.w.net.spread_all().pieces.contains(&be2), "seamed {seamed}: the parallel piece stays unpushed");
    }

    // 3d. Side-by-side cluster (S1 on top, S2 on bot), then parallel double e3 drawn 8 m south of bot.
    //    Deleting S1 updates S2 on {top, bot} ONLY, never pushing e3!
    let mut d = api();
    let (q1, q2) = quad(&mut d);
    let (top, bot) = if d.w.net.node_y[d.w.net.edge_a[q1 as usize] as usize] >= d.w.net.node_y[d.w.net.edge_a[q2 as usize] as usize] {
        (q1, q2)
    } else {
        (q2, q1)
    };
    let place_on = |api: &mut TrackApi, e: u32, x: f64, tpl: u8| {
        let y0 = api.w.net.node_y[api.w.net.edge_a[e as usize] as usize];
        let ky = api.w.net.k_at(y0);
        let recs = api.w.net.edge_recs[e as usize].recs();
        let shift: f64 = recs.iter().map(|r| api.pushed_at(e, r.key, x)).sum::<f64>() / recs.len() as f64;
        api.add_station_as(3, e, x, y0, 200, "S".into(), tpl, 2, x, y0 + shift * ky)
    };
    assert_eq!(place_on(&mut d, top, 2000.0, TEMPLATE_SIDE), 0, "{}", d.issues());
    let s1 = station_on(&d, top);
    assert_eq!(place_on(&mut d, bot, 2030.0, TEMPLATE_SIDE), 0, "{}", d.issues());
    let y_bot = d.w.net.node_y[d.w.net.edge_a[bot as usize] as usize];
    let e3 = parallel_south(&mut d, y_bot);
    assert_eq!(d.remove_station(s1), 0, "{}", d.issues());
    let solo = d.w.net.spread_all();
    assert!(!solo.pieces.contains(&e3), "cluster survivor must not push newly drawn e3: {:?}", solo.pushes);
    assert!(solo.pushes.iter().all(|(_, p)| p.piece == top && near(p.d, 6.0)), "{:?}", solo.pushes);
}

/// T-5170: `Op::Split` and `unjoin_near` carry stored spread pushes continuously across a split inside the S-curve,
/// preserving exact `push_at`, exact `spread_price`, and exact undo.
#[test]
fn t5170_split_and_unjoin_carry_stored_spread_continuously() {
    use crate::track::net::push_at;
    let mut a = api();
    let e = route(&mut a, 2);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert_eq!(place(&mut a, e, 2000.0, TEMPLATE_ISLAND, 2, 0.0), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let m = station(&a);
    let orig = a.w.net.station_spread(m).unwrap();
    assert_eq!(orig.len(), 2);
    let orig_price = a.w.net.spread_price(m);
    let len0 = a.w.net.edge_len[e as usize];
    let key0 = a.w.net.edge_recs[e as usize].recs()[0].key;
    let orig_p0 = *orig.iter().find(|p| p.key == key0).unwrap();

    // Split inside the right S-curve at s = 2150
    let split_node = a.w.net.node_count() as u32;
    let new_edge = a.w.net.edge_count() as u32;
    assert_eq!(
        a.run(crate::track::world::Op::Split { edge: e, s: 2150.0, node: split_node, new_edge }),
        0,
        "{}",
        a.issues()
    );
    let split_pushes = a.w.net.station_spread(m).unwrap();
    assert_eq!(split_pushes.len(), 4, "both tracks carried onto both halves: {split_pushes:?}");
    let l1 = a.w.net.edge_len[e as usize];
    let l2 = a.w.net.edge_len[new_edge as usize];
    let p1 = split_pushes.iter().find(|p| p.piece == e && p.key == key0).unwrap();
    let p2 = split_pushes.iter().find(|p| p.piece == new_edge && p.key == key0).unwrap();
    assert!(near(push_at(p1, l1, l1), push_at(p2, 0.0, l2)), "continuous at split seam");
    assert!(near(push_at(p1, l1, l1), push_at(&orig_p0, l1, len0)), "seam matches original S");
    assert!((a.w.net.spread_price(m) - orig_price).abs() < 1e-4, "price preserved across split");

    // Rejoin via unjoin_near: collapses back to 2 continuous pushes on `e`
    let (ops, _) = a.w.unjoin_near(e, l1, 20.0).expect("unjoin_near dissolves split joint");
    assert_eq!(a.run(crate::track::world::Op::Batch(ops)), 0, "{}", a.issues());
    let joined = a.w.net.station_spread(m).unwrap();
    assert_eq!(joined.len(), 2, "deduplicated back to 2 pushes: {joined:?}");
    let pj = joined.iter().find(|p| p.piece == e && p.key == key0).unwrap();
    assert!(near(pj.s[0], orig_p0.s[0]) && near(pj.s[1], orig_p0.s[1]) && near(pj.l[0], orig_p0.l[0]) && near(pj.l[1], orig_p0.l[1]) && near(pj.d, orig_p0.d), "{pj:?} vs {orig_p0:?}");
    assert!((a.w.net.spread_price(m) - orig_price).abs() < 1e-4, "price preserved after unjoin");

    // Undo unjoin -> split pushes; undo split -> exact original pushes
    assert_eq!(a.undo(), 0, "{}", a.issues());
    assert_eq!(a.w.net.station_spread(m).unwrap(), split_pushes);
    assert_eq!(a.undo(), 0, "{}", a.issues());
    assert_eq!(a.w.net.station_spread(m).unwrap(), orig);
}

/// T-5170 review Finding 1: undo and redo restore exact stored spreads via recorded `Op::Spread` ops instead of
/// recalculating against track drawn in the meantime.
#[test]
fn t5170_undo_and_redo_restore_stored_spreads_without_recalculating() {
    let mut a = api();
    let e1 = route(&mut a, 2);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert_eq!(place(&mut a, e1, 2000.0, TEMPLATE_ISLAND, 2, 0.0), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let m = station(&a);
    let orig_spread = a.w.net.station_spread(m).unwrap();
    assert_eq!(orig_spread.len(), 2, "only e1's two tracks spread initially: {orig_spread:?}");
    let built_before = a.costs()[1];

    // Draw a parallel double track 8 m south of e1 (Rule 1: does not touch m's stored spread).
    let k = a.w.net.k_at(0.0);
    assert_eq!(
        a.add_route(&[0.0, 0.0, 0.0, -8.0 * k, 0.0, 0.0, 0.0, 4000.0, -8.0 * k, 0.0], &[], 2, false),
        0,
        "{}",
        a.issues()
    );
    let e2 = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e) && e != e1).unwrap();
    assert_eq!(a.w.net.station_spread(m).unwrap(), orig_spread);

    // Delete station m, then undo: must restore exact `orig_spread` (NOT push `e2` aside!).
    assert_eq!(a.remove_station(m), 0, "{}", a.issues());
    assert_eq!(a.undo(), 0, "{}", a.issues());
    assert_eq!(
        a.w.net.station_spread(m).unwrap(),
        orig_spread,
        "undo must restore exact stored spread without pushing new parallel track e2"
    );
    assert!(
        !a.w.net.spread_all().pieces.contains(&e2),
        "e2 must remain unpushed after undoing station delete"
    );
    assert!(
        (a.costs()[1] - built_before).abs() < 1e-6,
        "built cost restored on undo: {} vs {built_before}",
        a.costs()[1]
    );

    // Redo deletes m cleanly; undo again restores exact `orig_spread`.
    assert_eq!(a.redo(), 0, "{}", a.issues());
    assert!(!a.w.net.node_ok(m));
    assert_eq!(a.undo(), 0, "{}", a.issues());
    assert_eq!(a.w.net.station_spread(m).unwrap(), orig_spread);

    // Undo of a platform edit on a blueprint station made after nearby track was drawn restores exact pre-edit spread.
    let mut b = api();
    let be1 = route(&mut b, 2);
    assert_eq!(place(&mut b, be1, 2000.0, TEMPLATE_ISLAND, 2, 0.0), 0, "{}", b.issues());
    let bm = station(&b);
    let b_orig = b.w.net.station_spread(bm).unwrap();
    let bk = b.w.net.k_at(0.0);
    assert_eq!(
        b.add_route(&[0.0, 0.0, 0.0, -8.0 * bk, 0.0, 0.0, 0.0, 4000.0, -8.0 * bk, 0.0], &[], 2, false),
        0,
        "{}",
        b.issues()
    );
    let be2 = (0..b.w.net.edge_count() as u32).find(|&e| b.w.net.edge_ok(e) && e != be1).unwrap();
    assert_eq!(b.set_station_props(bm, 240, "S".into()), 0, "{}", b.issues());
    assert!(
        b.w.net.station_spread(bm).unwrap().iter().any(|p| p.piece == be2),
        "platform edit recomputes spread against be2"
    );
    assert_eq!(b.undo(), 0, "{}", b.issues());
    assert_eq!(
        b.w.net.station_spread(bm).unwrap(),
        b_orig,
        "undo of platform edit restores pre-edit stored spread"
    );
    assert!(
        !b.w.net.spread_all().pieces.contains(&be2),
        "be2 must remain unpushed after undoing platform edit"
    );
}

/// T-5170 / T-6554: passing tracks at a Side-platform station keep placed rails fixed, lay the new tracks 10 m clear
/// of the outward platforms without recomputing the station's spread, and no longer refuse a tight Side station near a
/// junction for `NoRoomToSpread`.
#[test]
fn t5170_passing_tracks_spread_room_computes_new_spread_and_skips_tight_station() {
    use super::tests::offset_tests::{assert_rails_kept, snapshot_rails};
    // 1. Side-platform station on double track: placed rails stay fixed, stored spread stays empty, and each new outer
    //    passing track sits 10 m clear of the outward side platform.
    let mut a = api();
    let e = route(&mut a, 2);
    assert_eq!(place(&mut a, e, 2000.0, TEMPLATE_SIDE, 2, 0.0), 0, "{}", a.issues());
    let m = station(&a);
    assert!(a.w.net.station_spread(m).unwrap().is_empty(), "Side station starts unspread");
    let before_a = snapshot_rails(&a.w.net, 10.0);
    assert_eq!(a.add_passing_tracks(&[m]), 0, "{}", a.issues());
    assert_rails_kept("t5170 side passing", &a.w.net, &before_a, 1.0);
    assert!(a.w.net.station_spread(m).unwrap().is_empty(), "Side station keeps empty spread on passing tracks");
    let (pe, mid) = a.w.net.anchor_of(m).unwrap();
    let recs = a.w.net.edge_recs[pe as usize].recs();
    assert_eq!(recs.len(), 4);
    let g_l = (a.w.net.rail(pe, recs[0].key).off_at(mid) - a.w.net.rail(pe, recs[1].key).off_at(mid)).abs();
    let g_r = (a.w.net.rail(pe, recs[2].key).off_at(mid) - a.w.net.rail(pe, recs[3].key).off_at(mid)).abs();
    assert!((g_l - 10.0).abs() < 0.05 && (g_r - 10.0).abs() < 0.05, "new tracks 10 m clear of side platforms: g_l={g_l:.3} g_r={g_r:.3}");

    // 2. Multi-station `add_passing_tracks` batch: a Side station close to a junction (50 m to junction j) now also
    //    succeeds without shifting placed rails (no spread recomputation, so no `NoRoomToSpread`).
    let mut b = api();
    let eb = route(&mut b, 2);
    let j = b.w.net.edge_a[eb as usize];
    assert_eq!(b.add_route(&[1.0, j as f64, 0.0, 0.0, 0.0, 0.0, 0.0, -2000.0, 0.0, 0.0], &[], 2, false), 0, "{}", b.issues());
    assert_eq!(b.add_route(&[1.0, j as f64, 0.0, 0.0, 0.0, 0.0, 0.0, -2000.0, 600.0, 0.0], &[], 2, false), 0, "{}", b.issues());
    assert_eq!(place(&mut b, eb, 150.0, TEMPLATE_SIDE, 2, 0.0), 0, "{}", b.issues());
    let tight = station_on(&b, eb);
    assert_eq!(place(&mut b, eb, 2500.0, TEMPLATE_SIDE, 2, 0.0), 0, "{}", b.issues());
    let roomy = (0..b.w.net.node_count() as u32)
        .find(|&n| b.w.net.node_ok(n) && b.w.net.anchor_of(n).is_some() && n != tight)
        .unwrap();
    let before_b = snapshot_rails(&b.w.net, 10.0);
    assert_eq!(
        b.add_passing_tracks(&[tight, roomy]),
        0,
        "passing tracks batch must succeed: {}",
        b.issues()
    );
    assert_rails_kept("t5170 batch passing", &b.w.net, &before_b, 1.0);
    assert_eq!(b.station_passing_state(tight), 0, "tight station skipped");
    assert_eq!(b.station_passing_state(roomy), 1, "roomy station got passing tracks");
}

/// T-5170 review Finding 3: `spread_split` prices each stored spread by its true owner (so independent stations
/// bridged into one live cluster keep their own spread costs) and excludes switched-off blueprint cluster partners.
#[test]
fn t5170_spread_pricing_uses_stored_owner_and_excludes_off_partners() {
    // 1. Two independent built Island stations on parallel doubles 16 m apart (> LANE_GAP_M). Drawing a bridging
    //    blueprint double midway between them puts both into one live `spread_cluster`, yet neither's stored spread
    //    may drop from built cost, and deleting the blueprint bridge may not charge money.
    let mut a = api();
    let k = a.w.net.k_at(0.0);
    let e1 = route(&mut a, 2);
    assert_eq!(
        a.add_route(&[0.0, 0.0, 0.0, -16.0 * k, 0.0, 0.0, 0.0, 4000.0, -16.0 * k, 0.0], &[], 2, false),
        0,
        "{}",
        a.issues()
    );
    let e3 = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e) && e != e1).unwrap();
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    // Place Island stations at x=2000 on both e1 and e3, plus another faced station on each piece so the multi-station
    // check runs.
    assert_eq!(place(&mut a, e1, 2000.0, TEMPLATE_ISLAND, 2, 0.0), 0, "{}", a.issues());
    assert_eq!(place(&mut a, e1, 3000.0, TEMPLATE_ISLAND, 2, 0.0), 0, "{}", a.issues());
    assert_eq!(
        a.add_station_as(3, e3, 2000.0, -16.0 * k, 200, "S3".into(), TEMPLATE_ISLAND, 2, 2000.0, -16.0 * k),
        0,
        "{}",
        a.issues()
    );
    assert_eq!(
        a.add_station_as(3, e3, 3000.0, -16.0 * k, 200, "S4".into(), TEMPLATE_ISLAND, 2, 3000.0, -16.0 * k),
        0,
        "{}",
        a.issues()
    );
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let built_before = a.costs()[1];
    let cash_before = a.cash();

    // Draw blueprint bridge midway at y = -8 m (4 m gaps on both sides -> live `spread_cluster` merges e1 & e3 stations).
    assert_eq!(
        a.add_route(&[0.0, 0.0, 0.0, -8.0 * k, 0.0, 0.0, 0.0, 4000.0, -8.0 * k, 0.0], &[], 2, false),
        0,
        "{}",
        a.issues()
    );
    let e2 = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e) && e != e1 && e != e3).unwrap();
    assert!(
        (a.costs()[1] - built_before).abs() < 1e-6,
        "bridging blueprint track must not drop built spread cost: {} vs {built_before}",
        a.costs()[1]
    );
    kept_same(&mut a, "bridged independent built islands");

    // Deleting the blueprint bridge must leave built cost and cash unchanged (no surprise charge!).
    assert_eq!(a.delete_edge(e2), 0, "{}", a.issues());
    assert!(
        (a.costs()[1] - built_before).abs() < 1e-6,
        "deleting bridge must keep built cost unchanged: {} vs {built_before}",
        a.costs()[1]
    );
    assert!((a.cash() - cash_before).abs() < 1e-6, "no charge on blueprint bridge draw/delete");
    kept_same(&mut a, "bridge removed");

    // 2. Mixed built + blueprint side-by-side cluster: switching the blueprint partner OFF must not increase built cost
    //    or charge for the OFF partner's spread.
    let mut b = api();
    let (q1, q2) = quad(&mut b);
    let (top, bot) = if b.w.net.node_y[b.w.net.edge_a[q1 as usize] as usize] >= b.w.net.node_y[b.w.net.edge_a[q2 as usize] as usize] {
        (q1, q2)
    } else {
        (q2, q1)
    };
    assert_eq!(b.construct_all(), 0, "{}", b.issues());
    let place_on = |api: &mut TrackApi, e: u32, x: f64, tpl: u8| {
        let y0 = api.w.net.node_y[api.w.net.edge_a[e as usize] as usize];
        let ky = api.w.net.k_at(y0);
        let recs = api.w.net.edge_recs[e as usize].recs();
        let shift: f64 = recs.iter().map(|r| api.pushed_at(e, r.key, x)).sum::<f64>() / recs.len() as f64;
        api.add_station_as(3, e, x, y0, 200, "S".into(), tpl, 2, x, y0 + shift * ky)
    };
    assert_eq!(place_on(&mut b, top, 2000.0, TEMPLATE_SIDE), 0, "{}", b.issues());
    let _s1 = station_on(&b, top);
    assert_eq!(b.construct_all(), 0, "{}", b.issues());
    let built_s1 = b.costs()[1];
    let cash_s1 = b.cash();
    // Place blueprint partner s2 beside s1 (cluster stored on s1).
    assert_eq!(place_on(&mut b, bot, 2030.0, TEMPLATE_SIDE), 0, "{}", b.issues());
    let s2 = station_on(&b, bot);
    assert!((b.costs()[1] - built_s1).abs() < 1e-6, "blueprint s2 must not change built cost");
    // Switch s2 OFF: built cost and cash must stay identical to s1 alone (must NOT charge for s2's spread!).
    assert_eq!(b.set_blueprint_off(&[], &[s2], true), 0, "{}", b.issues());
    assert!(
        (b.costs()[1] - built_s1).abs() < 1e-6,
        "switching blueprint partner off must not increase built cost: {} vs {built_s1}",
        b.costs()[1]
    );
    assert!((b.cash() - cash_s1).abs() < 1e-6, "switching partner off must not charge cash");
    let active_items: f64 = b.blueprint_cost_items().chunks_exact(7).map(|r| r[6]).sum();
    assert!(active_items.abs() < 1e-6, "nothing active in blueprint when s2 is off: {active_items}");
    kept_same(&mut b, "mixed cluster with off blueprint partner");
    // Switch s2 back ON and Construct All: quote == charge.
    assert_eq!(b.set_blueprint_off(&[], &[s2], false), 0, "{}", b.issues());
    let (quote, charge) = paid(&mut b);
    assert!((quote - charge).abs() < 1e-6, "quoted {quote}, charged {charge}");
    kept_same(&mut b, "both built after re-enabling");

    // 3. All-blueprint side-by-side cluster with one partner switched OFF: Construct All charges exact active quote
    //    for the ON station alone (excluding the OFF partner's spread).
    let mut c = api();
    let (cq1, cq2) = quad(&mut c);
    let (ctop, cbot) = if c.w.net.node_y[c.w.net.edge_a[cq1 as usize] as usize] >= c.w.net.node_y[c.w.net.edge_a[cq2 as usize] as usize] {
        (cq1, cq2)
    } else {
        (cq2, cq1)
    };
    assert_eq!(c.construct_all(), 0, "{}", c.issues());
    assert_eq!(place_on(&mut c, ctop, 2000.0, TEMPLATE_SIDE), 0, "{}", c.issues());
    let _cs1 = station_on(&c, ctop);
    assert_eq!(place_on(&mut c, cbot, 2030.0, TEMPLATE_SIDE), 0, "{}", c.issues());
    let cs2 = station_on(&c, cbot);
    assert_eq!(c.set_blueprint_off(&[], &[cs2], true), 0, "{}", c.issues());
    kept_same(&mut c, "all-blueprint cluster with off partner");
    let quote_c: f64 = c.blueprint_cost_items().chunks_exact(7).map(|r| r[6]).sum();
    let cash_c = c.cash();
    assert_eq!(c.construct_all(), 0, "{}", c.issues());
    let charge_c = cash_c - c.cash();
    assert!((quote_c - charge_c).abs() < 1e-6, "quoted {quote_c}, charged {charge_c}");
    kept_same(&mut c, "constructed on-partner only");
}

/// T-5170 review Finding 4: multiple `unjoin_near` joins in one batch compose sequentially at apply time instead of
/// overwriting each other's carried spread pushes.
#[test]
fn t5170_multiple_joins_in_one_batch_compose_carried_spreads() {
    use crate::track::net::push_at;
    let mut a = api();
    let e = route(&mut a, 2);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert_eq!(place(&mut a, e, 2000.0, TEMPLATE_ISLAND, 2, 0.0), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let m = station(&a);
    let key0 = a.w.net.edge_recs[e as usize].recs()[0].key;
    let len0 = a.w.net.edge_len[e as usize];
    let orig_p0 = *a.w.net.station_spread(m).unwrap().iter().find(|p| p.key == key0).unwrap();

    // Split inside BOTH the left S-curve (s = 1840) and the right S-curve (s = 2160) so m's spread spans 3 pieces:
    // left piece (e), middle piece (mid, holding m), and right piece (right).
    let n_l = a.w.net.node_count() as u32;
    let mid = a.w.net.edge_count() as u32;
    assert_eq!(a.run(crate::track::world::Op::Split { edge: e, s: 1840.0, node: n_l, new_edge: mid }), 0, "{}", a.issues());
    let len_l = a.w.net.edge_len[e as usize];
    let n_r = a.w.net.node_count() as u32;
    let right = a.w.net.edge_count() as u32;
    assert_eq!(
        a.run(crate::track::world::Op::Split { edge: mid, s: 2160.0 - len_l, node: n_r, new_edge: right }),
        0,
        "{}",
        a.issues()
    );
    // Split once more on the left piece (s = 1800) and on the right piece (s = 40) so two separate disjoint joins can
    // run in ONE batch — one on each side of `mid` — both touching `m`'s spread!
    let n_l2 = a.w.net.node_count() as u32;
    let e_l2 = a.w.net.edge_count() as u32;
    assert_eq!(a.run(crate::track::world::Op::Split { edge: e, s: 1800.0, node: n_l2, new_edge: e_l2 }), 0, "{}", a.issues());
    let len_l1 = a.w.net.edge_len[e as usize];
    let n_r2 = a.w.net.node_count() as u32;
    let e_r2 = a.w.net.edge_count() as u32;
    assert_eq!(a.run(crate::track::world::Op::Split { edge: right, s: 40.0, node: n_r2, new_edge: e_r2 }), 0, "{}", a.issues());
    let len_r1 = a.w.net.edge_len[right as usize];
    let before_joins = a.w.net.station_spread(m).unwrap();

    // Plan BOTH disjoint joins BEFORE applying either, then run them in ONE batch (exact `station_joins` pattern).
    let (mut ops, _) = a.w.unjoin_near(e, len_l1, 5.0).expect("left join");
    let (ops_r, _) = a.w.unjoin_near(right, len_r1, 5.0).expect("right join");
    ops.extend(ops_r);
    assert_eq!(a.run(crate::track::world::Op::Batch(ops)), 0, "{}", a.issues());

    let after = a.w.net.station_spread(m).unwrap();
    // Both left (`e`) and right (`right`) pieces must carry `m`'s pushes (neither overwritten or pointing at deleted e_l2/e_r2).
    assert!(!after.iter().any(|p| p.piece == e_l2 || p.piece == e_r2), "no stale deleted edge ids: {after:?}");
    let pl = after.iter().find(|p| p.piece == e && p.key == key0).expect("left joined piece carries push");
    let pr = after.iter().find(|p| p.piece == right && p.key == key0).expect("right joined piece carries push");
    let new_len_l = a.w.net.edge_len[e as usize];
    let new_len_r = a.w.net.edge_len[right as usize];
    let mid_len = a.w.net.edge_len[mid as usize];
    assert!(near(push_at(pl, 1820.0, new_len_l), push_at(&orig_p0, 1820.0, len0)), "left S preserved");
    assert!(
        near(push_at(pr, 2200.0 - new_len_l - mid_len, new_len_r), push_at(&orig_p0, 2200.0, len0)),
        "right S preserved"
    );
    // Undo restores exact pre-batch pushes.
    assert_eq!(a.undo(), 0, "{}", a.issues());
    assert_eq!(a.w.net.station_spread(m).unwrap(), before_joins);
}

/// T-5170 r2 fix 1: legacy saves written without `LSS1` that have a branch or manual crossover inside a station's
/// S-curve keep their spread, built cost, and S-curve speed caps on load.
#[test]
fn t5170_r2_legacy_save_keeps_spreads_across_branch_and_crossover_in_s() {
    use crate::track::world::TrackWorld;

    // (T-5880: old subcase 1 laid a branch inside S, which is now refused; subcase 2 covers crossover in S.)

    // 2. Manual crossover inside an island station's S-curve
    let mut b = api();
    assert_eq!(b.add_route(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 3000.0, 0.0, 0.0], &[], 2, false), 0, "{}", b.issues());
    let eb = (0..b.w.net.edge_count() as u32).find(|&e| b.w.net.edge_ok(e)).unwrap();
    assert_eq!(place(&mut b, eb, 1500.0, TEMPLATE_ISLAND, 2, 0.0), 0, "{}", b.issues());
    let stb = station(&b);
    let recs = b.w.net.edge_recs[eb as usize].recs();
    let (k0, k1) = (recs[0].key, recs[1].key);
    let (p0x, p0y, _) = b.w.net.track_pos_at(eb, k0, 1635.0);
    let (p1x, p1y, _) = b.w.net.track_pos_at(eb, k1, 1715.0);
    b.set_route_join(&[p0x, p0y, p1x, p1y]);
    assert_eq!(
        b.add_route(&[2.0, eb as f64, 1635.0, 0.0, 0.0, 2.0, eb as f64, 1715.0, 0.0, 0.0], &[], 1, false),
        0,
        "{}",
        b.issues()
    );
    assert_eq!(b.construct_all(), 0, "{}", b.issues());
    let built_b = b.costs()[1];
    let orig_b = b.w.net.station_spread(stb).unwrap();
    assert!(orig_b.len() >= 6, "crossover splits S into 3 pieces (6 pushes): {orig_b:?}");

    let bytes_b = crate::track::save::encode(&b.w.net);
    let lss_b = bytes_b.windows(4).position(|w| w == b"LSS1").expect("LSS1 written");
    let old_b = crate::track::save::decode(&bytes_b[..lss_b]).unwrap();
    assert!(!old_b.spreads_known);
    let wb = TrackWorld::new(old_b);
    assert!(wb.net.spreads_known);
    let st_wb = (0..wb.net.node_count() as u32)
        .find(|&n| wb.net.node_ok(n) && wb.net.anchor_of(n).is_some())
        .unwrap();
    let loaded_b = wb.net.station_spread(st_wb).unwrap();
    assert!(loaded_b.len() >= 6, "legacy crossover-in-S spread must survive load: {loaded_b:?}");
    assert!(
        (wb.net.total_and_built_cost().1 - built_b).abs() < 1e-4,
        "crossover-in-S built cost preserved: {} vs {built_b}",
        wb.net.total_and_built_cost().1
    );
}

/// T-5170 r2 fix 3: station placement and held platform edits check neighbours' held-until-Construct spreads so
/// Construct All is never refused later for a station the player didn't touch.
#[test]
fn t5170_r2_station_placement_and_edit_check_neighbors_held_spreads() {
    // 1. Built Side station A at x=1000 has a held change to Island.
    //    Placing blueprint station B inside A's future S zone (x=1220 -> 20 m gap < 37 m + 20 m) must be REFUSED.
    //    Placing B with enough room (x=1300 -> 80 m S) is ACCEPTED, and Construct All then succeeds cleanly.
    let mut a = api();
    let e = route(&mut a, 2);
    assert_eq!(place(&mut a, e, 1000.0, TEMPLATE_SIDE, 2, 0.0), 0, "{}", a.issues());
    let sa = station(&a);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let rows = edges_of(&a, sa);
    assert_eq!(a.set_platform_edges(sa, rows[0].0, 0.0, 0, 1), 0, "{}", a.issues());
    assert_eq!(a.set_platform_edges(sa, rows[1].0, 0.0, 1, 0), 0, "{}", a.issues());
    assert!(a.w.net.station_planned(sa), "A has held Island change waiting for Construct");

    // B inside A's future S zone: refused immediately!
    assert_ne!(
        place(&mut a, e, 1220.0, TEMPLATE_SIDE, 2, 0.0),
        0,
        "placing B inside A's held S zone must be refused"
    );
    assert!(a.issues().contains("NoRoomToSpread"), "expected NoRoomToSpread, got: {}", a.issues());

    // B at x=1300 (100 m gap -> 80 m S >= 37 m): accepted, and Construct All succeeds!
    assert_eq!(place(&mut a, e, 1300.0, TEMPLATE_SIDE, 2, 0.0), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "Construct All must succeed after accepted placement: {}", a.issues());
    assert!(
        a.w.net.station_spread(sa).unwrap().iter().all(|p| near(p.l[1], 80.0)),
        "A laid its held spread cleanly with shortened 80 m right S"
    );

    // 2. Parallel doubles 13 m apart (9 m gap between inner rails, > LANE_GAP_M = 8.5 m so separate runs):
    //    Built Side A on e1 (y=0) has held change to Island (will push e1 south rail -3 m from -2 to -5 m).
    //    Placing blueprint Island B on e2 (y=-13 m, pushes e2 north rail +3 m from -11 to -8 m -> 3 m < 3.9 m!) must be REFUSED.
    let mut b = api();
    let bk = b.w.net.k_at(0.0);
    let e1 = route(&mut b, 2);
    assert_eq!(
        b.add_route(&[0.0, 0.0, 0.0, -13.0 * bk, 0.0, 0.0, 0.0, 4000.0, -13.0 * bk, 0.0], &[], 2, false),
        0,
        "{}",
        b.issues()
    );
    let e2 = (0..b.w.net.edge_count() as u32).find(|&e| b.w.net.edge_ok(e) && e != e1).unwrap();
    assert_eq!(place(&mut b, e1, 1500.0, TEMPLATE_SIDE, 2, 0.0), 0, "{}", b.issues());
    let bsa = station_on(&b, e1);
    assert_eq!(b.construct_all(), 0, "{}", b.issues());
    let brows = edges_of(&b, bsa);
    assert_eq!(b.set_platform_edges(bsa, brows[0].0, 0.0, 0, 1), 0, "{}", b.issues());
    assert_eq!(b.set_platform_edges(bsa, brows[1].0, 0.0, 1, 0), 0, "{}", b.issues());
    assert_ne!(
        b.add_station_as(3, e2, 1500.0, -13.0 * bk, 200, "B".into(), TEMPLATE_ISLAND, 2, 1500.0, -13.0 * bk),
        0,
        "placing blueprint Island on parallel track colliding with A's held spread must be refused"
    );
    assert!(b.issues().contains("NoRoomToSpread"), "expected NoRoomToSpread, got: {}", b.issues());

    // 3. Two built Side stations on parallel doubles 13 m apart: A takes a held change to Island, then B trying to
    //    take a colliding held change to Island must also be REFUSED so Construct All cannot fail later.
    let mut c = api();
    let ck = c.w.net.k_at(0.0);
    let ce1 = route(&mut c, 2);
    assert_eq!(
        c.add_route(&[0.0, 0.0, 0.0, -13.0 * ck, 0.0, 0.0, 0.0, 4000.0, -13.0 * ck, 0.0], &[], 2, false),
        0,
        "{}",
        c.issues()
    );
    let ce2 = (0..c.w.net.edge_count() as u32).find(|&e| c.w.net.edge_ok(e) && e != ce1).unwrap();
    assert_eq!(place(&mut c, ce1, 1500.0, TEMPLATE_SIDE, 2, 0.0), 0, "{}", c.issues());
    assert_eq!(
        c.add_station_as(3, ce2, 1500.0, -13.0 * ck, 200, "B".into(), TEMPLATE_SIDE, 2, 1500.0, -13.0 * ck),
        0,
        "{}",
        c.issues()
    );
    assert_eq!(c.construct_all(), 0, "{}", c.issues());
    let csa = station_on(&c, ce1);
    let csb = station_on(&c, ce2);
    let crows_a = edges_of(&c, csa);
    assert_eq!(c.set_platform_edges(csa, crows_a[0].0, 0.0, 0, 1), 0, "{}", c.issues());
    let crows_b = edges_of(&c, csb);
    assert_ne!(
        c.set_platform_edges(csb, crows_b[0].0, 0.0, 0, 1),
        0,
        "held island on B colliding with A's held island must be refused"
    );
    assert!(c.issues().contains("NoRoomToSpread"), "expected NoRoomToSpread, got: {}", c.issues());
}

/// T-5170 r2 fix 4: mixed built/blueprint cluster pricing derives from stored spreads (cluster pieces only, never
/// recomputing against newly drawn parallel track or failing on later turnouts), so drawing/constructing parallel
/// track or branching in an S never drifts built cost or surprises Construct charges.
#[test]
fn t5170_r2_mixed_cluster_pricing_derives_from_stored_spread_without_drift() {
    let place_on = |api: &mut TrackApi, e: u32, x: f64, tpl: u8| {
        let y0 = api.w.net.node_y[api.w.net.edge_a[e as usize] as usize];
        let ky = api.w.net.k_at(y0);
        let recs = api.w.net.edge_recs[e as usize].recs();
        let shift: f64 = recs.iter().map(|r| api.pushed_at(e, r.key, x)).sum::<f64>() / recs.len() as f64;
        api.add_station_as(3, e, x, y0, 200, "S".into(), tpl, 2, x, y0 + shift * ky)
    };

    // 1. Mixed built + blueprint cluster (s1 built on top, s2 blueprint on bot).
    //    Draw parallel doubles e3 (8 m south of bot — where s1's solo -6 m push would cross e3!) and e4 (8 m north of top),
    //    then construct e3 and e4 while s2 stays blueprint: s1's built cost must stay exact (no drift, no drop to 0, no surprise charge).
    let mut a = api();
    let (q1, q2) = quad(&mut a);
    let (top, bot) = if a.w.net.node_y[a.w.net.edge_a[q1 as usize] as usize] >= a.w.net.node_y[a.w.net.edge_a[q2 as usize] as usize] {
        (q1, q2)
    } else {
        (q2, q1)
    };
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert_eq!(place_on(&mut a, top, 2000.0, TEMPLATE_SIDE), 0, "{}", a.issues());
    let s1 = station_on(&a, top);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let built_s1 = a.costs()[1];
    let s1_spread_built = a.w.net.spread_split(s1).1;
    assert!(s1_spread_built > 0.0);

    // Place blueprint partner s2 beside s1 (mixed cluster)
    assert_eq!(place_on(&mut a, bot, 2030.0, TEMPLATE_SIDE), 0, "{}", a.issues());
    let s2 = station_on(&a, bot);
    assert!((a.costs()[1] - built_s1).abs() < 1e-6);
    let s2_quote_before = a.w.net.spread_split(s2).0;

    // Draw parallel double e3 8 m south of bot AND e4 8 m north of top
    let y_bot = a.w.net.node_y[a.w.net.edge_a[bot as usize] as usize];
    let y_top = a.w.net.node_y[a.w.net.edge_a[top as usize] as usize];
    let k = a.w.net.k_at(y_bot);
    let y_e3 = y_bot - 8.0 * k;
    let y_e4 = y_top + 8.0 * k;
    assert_eq!(a.add_route(&[0.0, 0.0, 0.0, y_e3, 0.0, 0.0, 0.0, 4000.0, y_e3, 0.0], &[], 2, false), 0, "{}", a.issues());
    let e3 = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e) && e != top && e != bot).unwrap();
    assert_eq!(a.add_route(&[0.0, 0.0, 0.0, y_e4, 0.0, 0.0, 0.0, 4000.0, y_e4, 0.0], &[], 2, false), 0, "{}", a.issues());
    let e4 = (0..a.w.net.edge_count() as u32)
        .find(|&e| a.w.net.edge_ok(e) && e != top && e != bot && e != e3)
        .unwrap();

    assert!(
        (a.w.net.spread_split(s1).1 - s1_spread_built).abs() < 1e-6,
        "drawing e3/e4 must not drift s1 built spread: {} vs {s1_spread_built}",
        a.w.net.spread_split(s1).1
    );
    assert!(
        (a.w.net.spread_split(s2).0 - s2_quote_before).abs() < 1e-6,
        "drawing e3/e4 must not drift s2 quote: {} vs {s2_quote_before}",
        a.w.net.spread_split(s2).0
    );
    kept_same(&mut a, "mixed cluster with parallel blueprint e3/e4");

    // Construct e3 and e4 while s2 remains an active blueprint station in the mixed cluster!
    let e34_cost = a.w.net.edge_cost[e3 as usize] + a.w.net.edge_cost[e4 as usize];
    let cash_before = a.cash();
    assert_eq!(a.construct(&[e3, e4], &[]), 0, "{}", a.issues());
    let charge_e34 = cash_before - a.cash();
    assert!(
        (charge_e34 - e34_cost).abs() < 1e-6,
        "constructing e3/e4 beside mixed cluster must charge only e3/e4 ({e34_cost}), got {charge_e34}"
    );
    assert!(
        (a.w.net.spread_split(s1).1 - s1_spread_built).abs() < 1e-6,
        "s1 built spread unchanged after constructing e3/e4: {} vs {s1_spread_built}",
        a.w.net.spread_split(s1).1
    );
    kept_same(&mut a, "mixed cluster with constructed e3/e4");

    // Switch s2 OFF and verify s1 built spread STILL does not drift against constructed e3/e4
    assert_eq!(a.set_blueprint_off(&[], &[s2], true), 0, "{}", a.issues());
    assert!((a.w.net.spread_split(s1).1 - s1_spread_built).abs() < 1e-6);
    kept_same(&mut a, "mixed cluster with s2 off beside constructed e3/e4");

    // Switch s2 back ON and Construct All: quote == charge!
    assert_eq!(a.set_blueprint_off(&[], &[s2], false), 0, "{}", a.issues());
    let (quote, charge) = paid(&mut a);
    assert!((quote - charge).abs() < 1e-6, "quoted {quote}, charged {charge}");
    kept_same(&mut a, "mixed cluster fully built beside e3/e4");

    // 2. Branch drawn inside the S-curve of a mixed cluster (50 m past s2 on bot) must NOT drop s1's built price to 0.
    let mut b = api();
    let (bq1, bq2) = quad(&mut b);
    let (btop, bbot) = if b.w.net.node_y[b.w.net.edge_a[bq1 as usize] as usize] >= b.w.net.node_y[b.w.net.edge_a[bq2 as usize] as usize] {
        (bq1, bq2)
    } else {
        (bq2, bq1)
    };
    assert_eq!(b.construct_all(), 0, "{}", b.issues());
    assert_eq!(place_on(&mut b, btop, 2000.0, TEMPLATE_SIDE), 0, "{}", b.issues());
    let bs1 = station_on(&b, btop);
    assert_eq!(b.construct_all(), 0, "{}", b.issues());
    let bs1_spread_built = b.w.net.spread_split(bs1).1;
    assert_eq!(place_on(&mut b, bbot, 2030.0, TEMPLATE_SIDE), 0, "{}", b.issues());
    let bkey1 = b.w.net.edge_recs[bbot as usize].recs()[1].key;
    let (jx, jy, _) = b.w.net.track_pos_at(bbot, bkey1, 2350.0);
    b.set_route_join(&[jx, jy, f64::NAN, f64::NAN]);
    assert_eq!(
        b.add_route(&[2.0, bbot as f64, 2350.0, 0.0, 0.0, 0.0, 0.0, 2900.0, -400.0, 0.0], &[], 1, false),
        0,
        "{}",
        b.issues()
    );
    assert!(
        (b.w.net.spread_split(bs1).1 - bs1_spread_built).abs() < 1e-4,
        "branch in mixed-cluster S must not drop s1 built spread: {} vs {bs1_spread_built}",
        b.w.net.spread_split(bs1).1
    );
    kept_same(&mut b, "mixed cluster with branch in S");
    let (quote_b, charge_b) = paid(&mut b);
    assert!((quote_b - charge_b).abs() < 1e-6, "quoted {quote_b}, charged {charge_b}");
    kept_same(&mut b, "mixed cluster with branch in S constructed");
}

/// T-5170 r3 fix: lengthening or otherwise laid-editing a built station that has held platform sides (`face_plan`)
/// validates its own held spread (and pairwise against nearby neighbors' held spreads) so Construct All is never
/// refused later with `NoRoomToSpread`.
#[test]
fn t5170_r3_laid_edit_of_station_with_held_sides_checks_held_plan() {
    // 1. Built Side station A at x=1000 and built Side station B at x=1300 (100 m gap).
    //    A takes a held change to Island (needs >= 37 m S + 20 m clearance = 57 m gap, so 100 m passes).
    //    Lengthening A to 340 m (shrinks gap to 30 m < 57 m) must be REFUSED immediately with NoRoomToSpread,
    //    even though A's laid Side platforms have no spread.
    //    Lengthening A to 240 m (80 m gap -> 60 m S >= 37 m) is ACCEPTED, and Construct All then succeeds.
    let mut a = api();
    let e = route(&mut a, 2);
    assert_eq!(place(&mut a, e, 1000.0, TEMPLATE_SIDE, 2, 0.0), 0, "{}", a.issues());
    assert_eq!(place(&mut a, e, 1300.0, TEMPLATE_SIDE, 2, 0.0), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let mut nodes: Vec<u32> = (0..a.w.net.node_count() as u32)
        .filter(|&n| a.w.net.node_ok(n) && a.w.net.is_station(n))
        .collect();
    nodes.sort_by(|&u, &v| a.w.net.node_x[u as usize].total_cmp(&a.w.net.node_x[v as usize]));
    let sa = nodes[0];
    let rows = edges_of(&a, sa);
    assert_eq!(a.set_platform_edges(sa, rows[0].0, 0.0, 0, 1), 0, "{}", a.issues());
    assert_eq!(a.set_platform_edges(sa, rows[1].0, 0.0, 1, 0), 0, "{}", a.issues());
    assert!(a.w.net.station_planned(sa), "A has held Island change waiting for Construct");

    assert_ne!(
        a.set_station_props(sa, 340, "A".into()),
        0,
        "lengthening A into B's clearance zone must be refused because of A's held Island spread"
    );
    assert!(a.issues().contains("NoRoomToSpread"), "expected NoRoomToSpread, got: {}", a.issues());
    assert_eq!(a.w.net.platform_len(sa), 200, "refused lengthen leaves A at 200 m");

    assert_eq!(a.set_station_props(sa, 240, "A".into()), 0, "lengthening A to 240 m still leaves room: {}", a.issues());
    assert_eq!(a.construct_all(), 0, "Construct All must succeed after accepted lengthen: {}", a.issues());
    assert!(
        a.w.net.station_spread(sa).unwrap().iter().all(|p| near(p.l[1], 60.0)),
        "A laid its held Island spread with shortened 60 m right S: {:?}",
        a.w.net.station_spread(sa)
    );

    // 2. Pairwise held-against-held: two built Side stations on parallel doubles 13 m apart, staggered in x
    //    (A at x=1500, B at x=1830 -> 130 m gap). Both take a held change to Island (clear at 200 m).
    //    Lengthening A to 400 m ([1300, 1700]) shrinks the gap to 30 m, bringing A's held Island spread into
    //    collision with B's held Island spread on the parallel track (even though neither has a laid spread) ->
    //    must be REFUSED with NoRoomToSpread.
    //    Lengthening A to 240 m ([1380, 1620], 110 m gap) keeps them clear -> ACCEPTED, and Construct All succeeds.
    let mut b = api();
    let bk = b.w.net.k_at(0.0);
    let e1 = route(&mut b, 2);
    assert_eq!(
        b.add_route(&[0.0, 0.0, 0.0, -13.0 * bk, 0.0, 0.0, 0.0, 4000.0, -13.0 * bk, 0.0], &[], 2, false),
        0,
        "{}",
        b.issues()
    );
    let e2 = (0..b.w.net.edge_count() as u32).find(|&e| b.w.net.edge_ok(e) && e != e1).unwrap();
    assert_eq!(place(&mut b, e1, 1500.0, TEMPLATE_SIDE, 2, 0.0), 0, "{}", b.issues());
    assert_eq!(
        b.add_station_as(3, e2, 1830.0, -13.0 * bk, 200, "B".into(), TEMPLATE_SIDE, 2, 1830.0, -13.0 * bk),
        0,
        "{}",
        b.issues()
    );
    assert_eq!(b.construct_all(), 0, "{}", b.issues());
    let bsa = station_on(&b, e1);
    let bsb = station_on(&b, e2);
    let rows_a = edges_of(&b, bsa);
    assert_eq!(b.set_platform_edges(bsa, rows_a[0].0, 0.0, 0, 1), 0, "{}", b.issues());
    assert_eq!(b.set_platform_edges(bsa, rows_a[1].0, 0.0, 1, 0), 0, "{}", b.issues());
    let rows_b = edges_of(&b, bsb);
    assert_eq!(b.set_platform_edges(bsb, rows_b[0].0, 0.0, 0, 1), 0, "{}", b.issues());
    assert_eq!(b.set_platform_edges(bsb, rows_b[1].0, 0.0, 1, 0), 0, "{}", b.issues());

    assert_ne!(
        b.set_station_props(bsa, 400, "A".into()),
        0,
        "lengthening A so its held Island spread collides with B's held Island spread must be refused"
    );
    assert!(b.issues().contains("NoRoomToSpread"), "expected NoRoomToSpread, got: {}", b.issues());

    assert_eq!(b.set_station_props(bsa, 240, "A".into()), 0, "lengthening A to 240 m stays clear: {}", b.issues());
    assert_eq!(b.construct_all(), 0, "Construct All must succeed after accepted lengthen: {}", b.issues());
}

#[test]
fn t5226_beside_snap_auto_spreads_legacy_station() {
    let mut a = api();
    let k = a.w.net.k_at(0.0);
    let e1 = route(&mut a, 2);
    assert_eq!(
        a.add_route(&[0.0, 0.0, 0.0, -12.0 * k, 0.0, 0.0, 0.0, 4000.0, -12.0 * k, 0.0], &[], 2, false),
        0,
        "{}",
        a.issues()
    );
    let e2 = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e) && e != e1).unwrap();
    assert_eq!(place(&mut a, e1, 2000.0, TEMPLATE_SIDE, 2, 0.0), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let m = station_on(&a, e1);
    strip_faces(&mut a, m);
    assert!(a.station_legacy(m) && a.legacy_station_count() == 1);

    let cash_before = a.cash();
    // Preview beside the legacy station must succeed (not refuse NoRoomToSpread and slide away).
    let pick = a.preview_station_pick(e2, 2005.0, -12.0 * k, 200, TEMPLATE_SIDE, 2, 2005.0, -12.0 * k);
    assert!(!pick.is_empty(), "preview beside legacy station failed: {}", a.issues());

    // Placing beside the legacy station snaps level with m and auto-upgrades + spreads m with the new station.
    assert_eq!(
        a.add_station_as(3, e2, 2005.0, -12.0 * k, 200, "Orange".into(), TEMPLATE_SIDE, 2, 2005.0, -12.0 * k),
        0,
        "place beside legacy station failed: {}",
        a.issues()
    );
    let s2 = station_on(&a, e2);
    assert!((a.w.net.node_x[s2 as usize] - a.w.net.node_x[m as usize]).abs() < 1.0, "snapped level with m");
    assert!(a.w.net.station_faced(m) && !a.station_legacy(m), "legacy station auto-upgraded");
    assert_eq!(a.legacy_station_count(), 0);
    assert!(!a.w.net.station_spread(m).unwrap().is_empty(), "spread laid across parallel pairs");
    assert!(near(a.cash(), cash_before), "placing beside legacy station charges no cash");

    // Undo restores the legacy station to unfaced.
    assert_eq!(a.undo(), 0, "{}", a.issues());
    assert!(a.station_legacy(m) && !a.w.net.station_faced(m));
}

#[test]
fn t5226_free_legacy_station_upgrade_single_and_all() {
    // 1. Single built 4-track legacy station upgrades for free and spreads its tracks.
    let mut a = api();
    let e4 = route(&mut a, 4);
    assert_eq!(place(&mut a, e4, 2000.0, TEMPLATE_SIDE, 4, 0.0), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let m = station_on(&a, e4);
    strip_faces(&mut a, m);
    assert!(a.station_legacy(m) && a.legacy_station_count() == 1);
    let cash_before = a.cash();
    assert_eq!(a.upgrade_legacy_station(m), 0, "{}", a.issues());
    assert!(a.w.net.station_faced(m) && !a.station_legacy(m) && a.legacy_station_count() == 0);
    assert!(!a.w.net.station_spread(m).unwrap().is_empty(), "4-track legacy station now takes up space");
    assert!(near(a.cash(), cash_before), "upgrade is free");
    assert!(a.blueprint_cost() < 1e-6, "built station upgrade adds no blueprint cost");
    kept_same(&mut a, "after free single legacy upgrade");
    assert_eq!(a.undo(), 0, "{}", a.issues());
    assert!(a.station_legacy(m) && !a.w.net.station_faced(m));

    // 2. Bulk upgrade_all_legacy_stations: coordinated 2-pair quad cluster upgrades together,
    //    while a station with no room to spread is skipped without blocking the rest.
    let mut b = api();
    let k = b.w.net.k_at(0.0);
    let p1 = route(&mut b, 2);
    assert_eq!(
        b.add_route(&[0.0, 0.0, 0.0, -12.0 * k, 0.0, 0.0, 0.0, 4000.0, -12.0 * k, 0.0], &[], 2, false),
        0,
        "{}",
        b.issues()
    );
    let p2 = (0..b.w.net.edge_count() as u32).find(|&e| b.w.net.edge_ok(e) && e != p1).unwrap();
    assert_eq!(place(&mut b, p1, 2000.0, TEMPLATE_SIDE, 2, 0.0), 0, "{}", b.issues());
    assert_eq!(b.construct_all(), 0, "{}", b.issues());
    assert_eq!(
        b.add_station_as(3, p2, 2000.0, -12.0 * k, 200, "Pair2".into(), TEMPLATE_SIDE, 2, 2000.0, -12.0 * k),
        0,
        "{}",
        b.issues()
    );
    // A platform 10 m beyond Tight leaves no room to spread its outer track on upgrade.
    assert_eq!(
        b.add_route(&[0.0, 0.0, 0.0, 500.0 * k, 0.0, 0.0, 0.0, 1000.0, 500.0 * k, 0.0], &[], 4, false),
        0,
        "{}",
        b.issues()
    );
    let tight = (0..b.w.net.edge_count() as u32).find(|&e| b.w.net.edge_ok(e) && e != p1 && e != p2).unwrap();
    assert_eq!(b.add_station_as(3, tight, 300.0, 500.0 * k, 200, "Tight".into(), TEMPLATE_SIDE, 4, 300.0, 500.0 * k), 0, "{}", b.issues());
    let n_tight = station_on(&b, tight);
    strip_faces(&mut b, n_tight);
    assert_eq!(
        b.add_station_as(3, tight, 510.0, 500.0 * k, 200, "Next".into(), TEMPLATE_SINGLE, 1, 510.0, 506.0 * k),
        0,
        "{}",
        b.issues()
    );
    assert_eq!(b.construct_all(), 0, "{}", b.issues());
    let s1 = station_on(&b, p1);
    let s2 = station_on(&b, p2);
    strip_faces(&mut b, s1);
    strip_faces(&mut b, s2);
    assert_eq!(b.legacy_station_count(), 3);

    let cash_b = b.cash();
    let res = b.upgrade_all_legacy_stations();
    assert_eq!(res, vec![2, 1], "2-pair quad cluster upgrades (2), tight station fails (1): {res:?}");
    assert!(b.w.net.station_faced(s1) && b.w.net.station_faced(s2), "quad pair upgraded together");
    assert!(!b.w.net.station_spread(s1).unwrap().is_empty(), "quad pair spread laid");
    assert!(b.station_legacy(n_tight), "tight station stayed legacy");
    assert!(near(b.cash(), cash_b), "bulk upgrade is free");
    assert_eq!(b.undo(), 0, "{}", b.issues());
    assert_eq!(b.legacy_station_count(), 3, "undo restores all upgraded stations");
}

/// T-5295: 1) free stations use faced picks and are never flagged legacy; 2) `set_platform_edges(..., 0, 0)` removes
/// a platform (adjusting stopping lines with undo/redo) and refuses only on the last platform; 3) platform edits on a
/// built 4-track island station with a crossover inside its S-curve succeed instead of refusing `NoRoomToSpread`.
#[test]
fn t5295_free_stations_faced_platform_removal_and_crossover_edits() {
    // 1. Free stations (2-track, 4-track, 1-track single) are faced and never legacy.
    let mut a = api();
    let ends2 = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 220.0, 0.0, 0.0];
    assert_eq!(a.add_free_station(&ends2, 2, 200, "Free2".into()), 0, "{}", a.issues());
    let s2 = a.last_stations()[0];
    assert!(!a.station_legacy(s2) && a.w.net.station_faced(s2), "2-track free station must be faced");

    let ends4 = [0.0, 0.0, 0.0, 200.0, 0.0, 0.0, 0.0, 220.0, 200.0, 0.0];
    assert_eq!(a.add_free_station(&ends4, 4, 200, "Free4".into()), 0, "{}", a.issues());
    let s4 = a.last_stations()[0];
    assert!(!a.station_legacy(s4) && a.w.net.station_faced(s4), "4-track free station must be faced");
    assert!(!a.w.net.station_spread(s4).unwrap().is_empty(), "4-track free station spreads cleanly with loose ends");
    assert_eq!(a.legacy_station_count(), 0);

    // 2. Removing a single-edge anchor platform via `set_platform_edges(..., 0, 0)` adjusts stopping lines and undoes cleanly.
    let mut b = api();
    let e = route(&mut b, 2);
    assert_eq!(place(&mut b, e, 500.0, TEMPLATE_SIDE, 2, 0.0), 0, "{}", b.issues());
    let sa = b.last_stations()[0];
    assert_eq!(place(&mut b, e, 2000.0, TEMPLATE_SIDE, 2, 0.0), 0, "{}", b.issues());
    let sb = b.last_stations()[0];
    assert_eq!(b.construct_all(), 0, "{}", b.issues());
    let lid = b.new_line_id();
    assert_eq!(b.set_line_with_trains(lid, &[sa, sb], 4, 2, 0, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", b.issues());
    let rows_b = edges_of(&b, sb);
    assert_eq!(rows_b.len(), 2);
    let before_rm = b.save();
    assert_eq!(b.set_platform_edges(sb, rows_b[0].0, 0.0, 0, 0), 0, "{}", b.issues());
    assert_eq!(b.w.net.node_platforms(sb).count(), 1, "one platform removed");
    assert_ne!(b.set_platform_edges(sb, rows_b[1].0, 0.0, 0, 0), 0, "last platform refused");
    assert_eq!(b.undo(), 0, "{}", b.issues());
    assert_eq!(b.save(), before_rm, "undo restores removed platform and line stops");

    // 3. Built 4-track island station with a crossover inside its S-curve allows platform edits.
    let mut c = api();
    let q = route(&mut c, 4);
    assert_eq!(place(&mut c, q, 2000.0, TEMPLATE_ISLAND, 4, 0.0), 0, "{}", c.issues());
    let st = station(&c);
    let recs = c.w.net.edge_recs[q as usize].recs();
    let (k0, k1) = (recs[0].key, recs[1].key);
    let (p0x, p0y, _) = c.w.net.track_pos_at(q, k0, 2135.0);
    let (p1x, p1y, _) = c.w.net.track_pos_at(q, k1, 2215.0);
    c.set_route_join(&[p0x, p0y, p1x, p1y]);
    assert_eq!(
        c.add_route(&[2.0, q as f64, 2135.0, 0.0, 0.0, 2.0, q as f64, 2215.0, 0.0, 0.0], &[], 1, false),
        0,
        "{}",
        c.issues()
    );
    assert_eq!(c.construct_all(), 0, "{}", c.issues());
    let rows_c = edges_of(&c, st);
    assert_eq!(rows_c.len(), 4);
    // Add an outer side platform on track 0 (Spanish solution)
    assert_eq!(c.set_platform_edges(st, rows_c[0].0, 0.0, 1, 1), 0, "add outer edge near crossover: {}", c.issues());
    // Flip track 0's platform face to the outer side
    assert_eq!(c.set_platform_edges(st, rows_c[0].0, 0.0, 1, 0), 0, "flip edge near crossover: {}", c.issues());
    // Construct held changes
    assert_eq!(c.construct_all(), 0, "construct held platform edits near crossover: {}", c.issues());
    // Remove track 0's platform
    let rows_c2 = edges_of(&c, st);
    assert_eq!(c.set_platform_edges(st, rows_c2[0].0, 0.0, 0, 0), 0, "remove platform near crossover: {}", c.issues());
    assert_eq!(c.w.net.node_platforms(st).count(), 3);
}

/// T-5461: a platform added to a built station waits for Construct (`FACE_BLUEPRINT`), and Construct then refits the S
/// of a built neighbour whose spread zone it sits in. Adding it is refused where that refit has no room, instead of
/// Construct being refused later; with room, it and Construct (one station or all) succeed.
#[test]
fn t5461_held_platform_in_a_neighbours_s_is_refused_at_placement() {
    let setup = |bx: f64| {
        let mut a = api();
        let e = route(&mut a, 4);
        // A: Side on the middle two of four pushes the outer two 6 m, its S running ~207 m on past x = 1100
        assert_eq!(place(&mut a, e, 1000.0, TEMPLATE_SIDE, 2, 0.0), 0, "{}", a.issues());
        let sa = station(&a);
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        // B: one platform on an inner track A does not move, clear of A's S
        assert_eq!(place(&mut a, e, bx, TEMPLATE_SINGLE, 1, -2.0), 0, "{}", a.issues());
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        let sb = (0..a.w.net.node_count() as u32).find(|&m| m != sa && a.w.net.node_ok(m) && a.w.net.anchor_of(m).is_some()).unwrap();
        (a, e, sa, sb)
    };
    // B's added platform on A's outer pushed track sits in A's S with too little room to shorten it: refused now
    for bx in [1260.0, 1270.0] {
        let (mut a, e, sa, _) = setup(bx);
        let before = a.w.net.station_spread(sa).unwrap();
        assert_ne!(place(&mut a, e, bx, TEMPLATE_SINGLE, 1, 6.0), 0, "a held platform in A's S at {bx} must be refused");
        assert!(a.issues().contains("NoRoomToSpread"), "{}", a.issues());
        assert_eq!(a.w.net.station_spread(sa).unwrap(), before, "A's built spread is untouched");
        assert_eq!(a.construct_all(), 1, "nothing left to construct");
    }
    // With room the held platform is accepted, and Construct of B alone, then of all, succeeds
    for bx in [1280.0, 1350.0] {
        let (mut a, e, sa, sb) = setup(bx);
        assert_eq!(place(&mut a, e, bx, TEMPLATE_SINGLE, 1, 6.0), 0, "{}", a.issues());
        assert!(a.w.net.station_planned(sb), "the added platform waits for Construct");
        let before = a.w.net.station_spread(sa).unwrap();
        assert_eq!(a.construct(&[], &[sb]), 0, "Construct of the accepted held platform at {bx}: {}", a.issues());
        assert!(!a.w.net.station_planned(sb));
        let s_out = |v: &[crate::track::net::Push]| v.iter().filter(|p| p.d > 0.0).map(|p| p.l[1]).fold(f64::INFINITY, f64::min);
        let after = a.w.net.station_spread(sa).unwrap();
        assert!(s_out(&after) < s_out(&before) - 1.0, "A's S shortens for B's platform: {after:?}");
    }
}

/// T-5461 (Anita's report): a blueprint station beside a built station, on new double track drawn beside the line and
/// merging into it: wherever placing it is accepted, Construct accepts it too, all at once, track first or station first.
#[test]
fn t5461_station_beside_a_built_station_on_merging_double_constructs() {
    let free = |x: f64, y: f64| [0.0, 0.0, x, y, 0.0];
    for mode in 0..3 {
        for t1 in [TEMPLATE_SIDE, TEMPLATE_ISLAND] {
            for t2 in [TEMPLATE_SIDE, TEMPLATE_ISLAND] {
                for (gap, dx) in [(9.0, 0.0), (11.0, 40.0), (14.0, 150.0), (9.0, 260.0)] {
                    let mut a = api();
                    let k = a.w.net.k_at(0.0);
                    let e = route(&mut a, 2);
                    assert_eq!(place(&mut a, e, 2000.0, t1, 2, 0.0), 0, "{}", a.issues());
                    assert_eq!(a.construct_all(), 0, "{}", a.issues());
                    let net = &a.w.net;
                    let end = (0..net.node_count() as u32).filter(|&n| net.node_ok(n)).max_by(|&p, &q| net.node_x[p as usize].total_cmp(&net.node_x[q as usize])).unwrap();
                    let to = [1.0, end as f64, net.node_x[end as usize], net.node_y[end as usize], 0.0];
                    let ends: Vec<f64> = free(500.0, -gap * k).iter().chain(&to).copied().collect();
                    assert_eq!(a.add_route(&ends, &[3000.0, -gap * k, 300.0, 0.0], 2, false), 0, "{}", a.issues());
                    let bp = a.w.net.blueprint_edges();
                    let e2 = bp.iter().copied().min_by(|&p, &q| a.w.net.project(p, 2000.0, -gap * k).1.total_cmp(&a.w.net.project(q, 2000.0, -gap * k).1)).unwrap();
                    let x = 2000.0 + dx;
                    let tag = format!("mode {mode}, templates {t1}/{t2}, gap {gap}, dx {dx}");
                    if a.add_station_as(3, e2, x, -gap * k, 200, "B".into(), t2, 2, x, -gap * k) != 0 {
                        assert!(a.issues().contains("NoRoomToSpread"), "{tag}: {}", a.issues());
                        continue;
                    }
                    match mode {
                        1 => {
                            let edges = a.w.net.blueprint_edges();
                            assert_eq!(a.construct(&edges, &[]), 0, "{tag}, track first: {}", a.issues());
                        }
                        2 => {
                            let stations = a.w.net.blueprint_stations();
                            assert_eq!(a.construct(&[], &stations), 0, "{tag}, station first: {}", a.issues());
                        }
                        _ => {}
                    }
                    assert_eq!(a.construct_all(), 0, "{tag}: {}", a.issues());
                }
            }
        }
    }
}

#[test]
fn t6417_a_laid_ghost_from_a_spread_end_is_the_preview_or_is_not_shown() {
    use crate::track::ends::MEET_M;
    for spread in [false, true] {
        let mut a = api();
        let e = route(&mut a, 2);
        let len = a.w.net.edge_len[e as usize];
        let nb = a.w.net.edge_b[e as usize];
        if spread {
            assert_eq!(a.add_station_as(1, nb, 0.0, 0.0, 200, "East".into(), TEMPLATE_ISLAND, 2, len, 0.0), 0, "{}", a.issues());
        }
        let (x, y) = (a.w.net.node_x[nb as usize], a.w.net.node_y[nb as usize]);
        let tx = x + 600.0;
        a.set_route_pick(&[e as f64, 0.0, len, -1.0, -1.0, -1.0, f64::NAN, -1.0]);
        a.set_route_tangent(true);
        a.set_design_speed(160.0);
        let pv = a.preview_route(&[1.0, nb as f64, x, y, 0.0, 0.0, 0.0, tx, y, 0.0], &[], 1, false);
        assert_eq!(pv[0], 1.0, "{}", a.issues());
        let v = &pv[5..];
        let dir = (v[5] - v[1]).atan2(v[4] - v[0]);
        let g = stroke::ghost_tangent(v[0], v[1], dir, tx, y, 0.0, false, 160.0, 0, false, 1, TRACK_PITCH_M);
        let first = |block: &[f64]| {
            let i = 5 + 4 * block[3] as usize;
            (block[i], block[i + 1])
        };
        let (px, py) = first(&pv);
        let (gx, gy) = first(&g[5 + g[4] as usize..]);
        let gap = (px - gx).hypot(py - gy);
        assert!(gap <= MEET_M, "spread={spread}, gap={gap} m");
        assert!(!a.preview_off_line());
    }
}

#[test]
fn t6115_tracks_carry_on_one_to_one_from_a_station_curve() {
    let rail_gap_m = |net: &Network, e1: u32, k1: u8, s1: f64, e2: u32, k2: u8, s2: f64| -> f64 {
        let (x1, y1, _) = net.track_pos_at(e1, k1, s1);
        let (x2, y2, _) = net.track_pos_at(e2, k2, s2);
        (x1 - x2).hypot(y1 - y2) / net.k_at((y1 + y2) * 0.5)
    };
    for (n, k) in [(4u8, 2u8), (4, 1), (3, 2), (2, 1), (6, 3)] {
        let tag = format!("({n}->{k})");
        let mut a = api();
        let e = route(&mut a, n);
        let len = a.w.net.edge_len[e as usize];
        let nb = a.w.net.edge_b[e as usize];
        assert_eq!(a.add_station_as(1, nb, 0.0, 0.0, 200, "East".into(), TEMPLATE_ISLAND, n, len, 0.0), 0, "{tag} station: {}", a.issues());
        let se = a.last_stations()[0];

        let keys: Vec<u8> = a.w.net.edge_recs[e as usize].recs().iter().map(|r| r.key).collect();
        let sample_s: Vec<f64> = (0..=40).map(|i| (len - 400.0 + i as f64 * 10.0).max(0.0).min(len)).collect();
        let before_pushes: Vec<Vec<f64>> = keys
            .iter()
            .map(|&key| sample_s.iter().map(|&s| a.w.net.spread_push_at(e, key, s, &[])).collect())
            .collect();

        let (nx, ny) = (a.w.net.node_x[nb as usize], a.w.net.node_y[nb as usize]);
        if k == 1 {
            a.set_route_pick(&[e as f64, 0.0, len, -1.0, -1.0, -1.0, f64::NAN, -1.0]);
        } else {
            let (x0, y0, _) = a.w.net.track_pos_at(e, keys[0], len);
            let (x1, y1, _) = a.w.net.track_pos_at(e, keys[k as usize - 1], len);
            a.set_route_join(&[(x0 + x1) * 0.5, (y0 + y1) * 0.5, f64::NAN, f64::NAN]);
        }
        let snap = super::tests::offset_tests::snapshot_rails(&a.w.net, 2.0);
        assert_eq!(a.add_route(&[1.0, nb as f64, nx, ny, 0.0, 0.0, 0.0, nx + 600.0, ny, 0.0], &[], k, false), 0, "{tag} route: {}", a.issues());
        let ext = a.route_pieces[0];
        let ext_len = a.w.net.edge_len[ext as usize];
        let ext_w = if a.w.net.edge_a[ext as usize] == nb { 0usize } else { 1usize };
        let ext_s = if ext_w == 0 { 0.0 } else { ext_len };
        let ext_keys: Vec<u8> = a.w.net.edge_recs[ext as usize].recs().iter().map(|r| r.key).collect();

        super::tests::offset_tests::assert_rails_kept(&tag, &a.w.net, &snap, 1.0);
        let mut carried_slots: Vec<(usize, usize)> = vec![];
        for (eslot, &ekey) in ext_keys.iter().enumerate() {
            let partner = a.w.net.track_partner(ext, ext_w, eslot);
            let Some((pe, pw, pslot)) = partner else {
                panic!("{tag} ext slot {eslot} has no mutual partner at nb");
            };
            assert_eq!((pe, pw), (e, 1), "{tag} ext slot {eslot} partner unexpected: {partner:?}");
            let gap = rail_gap_m(&a.w.net, e, keys[pslot], len, ext, ekey, ext_s);
            assert!(gap < 1e-3, "{tag} carried rail gap {gap:.4} m (e slot {pslot} <-> ext slot {eslot})");
            carried_slots.push((pslot, eslot));
        }
        assert_eq!(carried_slots.len(), k as usize, "{tag}");
        assert!(
            carried_slots.iter().any(|&(ps, _)| before_pushes[ps].last().copied().unwrap_or(0.0).abs() > 0.1),
            "{tag}: at least one carried track must have been pushed at nb"
        );

        // 2. Uncarried tracks keep their pre-edit pushes within 1 mm
        for slot in 0..n as usize {
            if carried_slots.iter().any(|&(ps, _)| ps == slot) {
                continue;
            }
            for (i, &s) in sample_s.iter().enumerate() {
                let after = a.w.net.spread_push_at(e, keys[slot], s, &[]);
                let diff = (after - before_pushes[slot][i]).abs();
                assert!(diff < 1e-3, "{tag} uncarried slot {slot} s={s}: before={} after={}", before_pushes[slot][i], after);
            }
        }

        // 3. Remove station: carried rails meet at nb within 1 mm, end_eases empty; undo restores ext rails within 1 mm
        let snap_ext: Vec<Vec<f64>> = (0..=(ext_len / 10.0) as usize)
            .map(|step| {
                let s = (step as f64 * 10.0).min(ext_len);
                ext_keys.iter().map(|&ek| a.w.net.track_off_at(ext, ek, s)).collect()
            })
            .collect();
        assert_eq!(a.remove_station(se), 0, "{tag} remove_station: {}", a.issues());
        for &(pslot, eslot) in &carried_slots {
            let gap = rail_gap_m(&a.w.net, e, keys[pslot], len, ext, ext_keys[eslot], ext_s);
            assert!(gap < 1e-3, "{tag} after remove_station rail gap {gap:.4} m (e slot {pslot} <-> ext slot {eslot})");
        }
        let all: Vec<u32> = (0..a.w.net.edge_count() as u32).filter(|&x| a.w.net.edge_ok(x)).collect();
        assert!(a.w.net.end_eases(&crate::track::ends::LaidEnds::of(&all)).is_empty(), "{tag} end_eases not empty after remove_station");
        assert_eq!(a.undo(), 0, "{tag} undo: {}", a.issues());
        for (step, expected) in snap_ext.iter().enumerate() {
            let s = (step as f64 * 10.0).min(ext_len);
            for (eslot, &ek) in ext_keys.iter().enumerate() {
                let got = a.w.net.track_off_at(ext, ek, s);
                assert!((got - expected[eslot]).abs() < 1e-3, "{tag} undo s={s} slot={eslot}: expected={} got={got}", expected[eslot]);
            }
        }

        let pushed_slot = carried_slots
            .iter()
            .map(|&(ps, _)| ps)
            .find(|&ps| a.w.net.spread_push_at(e, keys[ps], len, &[]).abs() > 0.1)
            .expect("carried pushed slot");
        let clear = crate::track::wasm::draw::PLAT_TURNOUT_CLEAR;
        let branch = [1.0, nb as f64, nx, ny, 0.0, 0.0, 0.0, nx + 400.0, ny + 120.0, 0.0];
        a.set_route_pick(&[e as f64, pushed_slot as f64, len, -1.0, -1.0, -1.0, f64::NAN, -1.0]);
        let _ = a.preview_route(&branch, &[], 1, false);
        assert!(a.issues().is_empty(), "{tag} turnout preview issues: {}", a.issues());
        a.set_route_pick(&[e as f64, pushed_slot as f64, len, -1.0, -1.0, -1.0, f64::NAN, -1.0]);
        assert_eq!(a.add_route(&branch, &[], 1, false), 0, "{tag} turnout edit issues: {}", a.issues());
        assert!(a.issues().is_empty(), "{tag} turnout edit issues: {}", a.issues());
        let br = a.route_pieces[0];
        let jn = a.w.net.edge_a[br as usize] as usize;
        let dist = (a.w.net.node_x[jn] - nx).hypot(a.w.net.node_y[jn] - ny) / a.w.net.k_at(ny);
        // nb is the platform end. The minimum split distance can move the turnout out to 5.1 m.
        assert!(clear - 1e-3 <= dist && dist < clear + 1.0, "{tag} turnout {dist} m past platform, expected {clear} m clearance");
        assert_branch_joined(&a, br);
    }
}

fn parting_double() -> (TrackApi, u32) {
    let mut a = api();
    assert_eq!(a.add_route(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1040.0, 0.0, 0.0], &[], 2, false), 0, "{}", a.issues());
    let e = a.route_pieces[0];
    (a, e)
}

fn draw_single(a: &mut TrackApi, e: u32, slot: usize, far: f64) -> Vec<u32> {
    draw_single_ahead(a, e, slot, 600.0, far)
}

fn draw_single_ahead(a: &mut TrackApi, e: u32, slot: usize, ahead: f64, far: f64) -> Vec<u32> {
    let net = &a.w.net;
    let j = net.edge_b[e as usize] as usize;
    let (x, y, len) = (net.node_x[j], net.node_y[j], net.edge_len[e as usize]);
    let key = net.edge_recs[e as usize].recs()[slot].key;
    let dir = (net.track_pos_at(e, key, len).1 - y).signum();
    a.set_route_pick(&[e as f64, slot as f64, len, -1.0, -1.0, -1.0, f64::NAN, -1.0]);
    assert_eq!(a.add_route(&[1.0, j as f64, x, y, 0.0, 0.0, 0.0, x + ahead, y + dir * far, 0.0], &[], 1, false), 0, "{}", a.issues());
    a.route_pieces.to_vec()
}

fn six_island_shifts() -> [f64; 2] {
    let mut a = api();
    let e = route(&mut a, 6);
    assert_eq!(place(&mut a, e, 1000.0, TEMPLATE_ISLAND, 6, 0.0), 0, "{}", a.issues());
    let m = moves(&a);
    assert_eq!(m.len(), 6);
    assert!(m[0].1 > m[1].1 && near(m[1].1, m[2].1));
    [m[1].1, m[0].1]
}

fn seamed_pair() -> (TrackApi, u32, u32, u32, f64) {
    let [inner, outer] = six_island_shifts().map(s160);
    let spacing = 200.0 + inner + outer;
    let mut a = api();
    let e = route(&mut a, 6);
    for x in [1000.0, 1000.0 + spacing] {
        assert_eq!(place(&mut a, e, x, TEMPLATE_ISLAND, 6, 0.0), 0, "{}", a.issues());
    }
    let first = station(&a);
    let middle = other_anchor(&a, first);
    assert!(a.w.net.stored_spread(first).iter().all(|p| p.l[1] == 0.0));
    (a, e, first, middle, 1000.0 + 2.0 * spacing)
}

#[test]
fn t6577_a_station_two_along_keeps_its_curves() {
    let (mut a, e, first, _, x) = seamed_pair();
    assert_eq!(a.delete_pick(&[e], &[1], &[]), 0, "{}", a.issues());
    let saved = a.w.net.stored_spread(first).to_vec();
    assert_eq!(saved.len(), 5);
    assert_eq!(place(&mut a, e, x, TEMPLATE_ISLAND, 5, 0.0), 0, "{}", a.issues());
    assert_eq!(a.w.net.stored_spread(first), saved);

    // A seam needs matching shifts, which the five-track template and the gapped station lack.
    let (mut a, e, first, middle, x) = seamed_pair();
    let saved = a.w.net.stored_spread(first).to_vec();
    let check = |a: &TrackApi, closed: bool| {
        assert_eq!(a.w.net.stored_spread(first), saved);
        let curves = a.w.net.stored_spread(middle);
        assert!(!curves.is_empty());
        for p in curves {
            assert!(near(p.l[1], if closed { 0.0 } else { s160(p.d.abs()) }), "{p:?}");
        }
    };
    assert_eq!(place(&mut a, e, x, TEMPLATE_ISLAND, 6, 0.0), 0, "{}", a.issues());
    let last = a.last_stations()[0];
    check(&a, true);
    let mut placed = api();
    assert!(placed.load(&a.save()));
    charged_as_quoted(&mut placed, Some(a.blueprint_cost()), "place");
    assert_eq!(a.remove_station(last), 0, "{}", a.issues());
    check(&a, false);
    charged_as_quoted(&mut a, None, "delete");
    check(&a, false);
    // Only changes to an already built station's faces wait for Construct.
    // Each held step must fit beside B. Outer platforms move no track, and adding inner platforms on tracks 1 and 4,
    // then 2, reaches B's shifts in one step; turning a Side station's faces one by one passes through shifts that
    // match B's on only some tracks, which has no room.
    assert_eq!(place(&mut a, e, x, super::draw::TEMPLATE_OUTER, 6, 0.0), 0, "{}", a.issues());
    let last = a.last_stations()[0];
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let rows: Vec<(u8, f64)> = picture_rows(&a, last, |r| (r[1] as u8, r[3]));
    assert_eq!(rows.iter().map(|r| r.1 >= 0.0).collect::<Vec<_>>(), [true, false, false, false, false, true], "{rows:?}");
    for i in [1, 4, 2, 3, 0, 5] {
        let (up, down) = if i % 2 == 0 { (0, 1) } else { (1, 0) };
        let (key, platform) = rows[i];
        let r = if platform < 0.0 { a.add_station_platform(last, key, 0.0, up, down) } else { a.set_platform_edges(last, platform as u32, 0.0, up, down) };
        assert_eq!(r, 0, "row {i} of {rows:?}: {}", a.issues());
    }
    assert!(a.w.net.station_planned(last));
    check(&a, false);
    let unbuilt = a.blueprint_cost();
    let rows = a.blueprint_cost_items();
    let quote: f64 = rows.chunks_exact(7).map(|r| r[6]).sum();
    let moves: Vec<_> = rows.chunks_exact(7).filter(|r| r[0] == 18.0).collect();
    assert_eq!(moves.len(), 1, "{rows:?}");
    assert_eq!(moves[0][5], 1.0);
    assert!(moves[0][6] > 0.0 && (quote - moves[0][6] - unbuilt).abs() < 1e-6, "{rows:?}");
    let cash = a.cash();
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let charged = cash - a.cash();
    assert!((quote - charged).abs() < 1e-6, "Construct: charged {charged} against the quote {quote}");
    check(&a, true);
}

#[test]
fn t6577_a_rename_or_track_delete_moves_no_neighbour() {
    let (mut a, e, first, middle, x) = seamed_pair();
    assert_eq!(place(&mut a, e, x, TEMPLATE_ISLAND, 6, 0.0), 0, "{}", a.issues());
    let ends = [first, a.last_stations()[0]];
    let before = ends.map(|n| a.w.net.stored_spread(n).to_vec());
    assert_eq!(a.set_station_props(middle, 200, "Renamed".into()), 0, "{}", a.issues());
    assert_eq!(ends.map(|n| a.w.net.stored_spread(n).to_vec()), before);
    let key = a.w.net.edge_recs[e as usize].recs()[1].key;
    assert_eq!(a.delete_pick(&[e], &[1], &[]), 0, "{}", a.issues());
    for (n, mut kept) in ends.into_iter().zip(before) {
        kept.retain(|p| p.key != key);
        assert_eq!(a.w.net.stored_spread(n), kept);
    }
}

#[test]
fn t6577_the_game_and_the_check_name_the_same_neighbours() {
    use crate::track::invariants::EditProbe;
    let (mut a, e, first, middle, x) = seamed_pair();
    assert_eq!(place(&mut a, e, x, TEMPLATE_ISLAND, 6, 0.0), 0, "{}", a.issues());
    let last = a.last_stations()[0];
    let placement = Op::Station { node: last, data: a.w.net.station_data(last) };
    assert_eq!(a.undo(), 0);
    let probe = EditProbe::before(&a.w.net, &placement, false, (0, 0), 0).unwrap();
    assert_eq!(a.redo(), 0);
    let net = &a.w.net;
    let spreads = net.spread_all();
    assert!(spreads.owners_on(&[e]).contains(&first));
    let neighbours = net.edit_neighbours(&spreads, &net.platform_spans(last, false), &[], net.stored_spread(last), &Default::default(), &[]);
    let direct: Vec<_> = neighbours.into_iter().map(|(n, _)| n).filter(|&n| n != last).collect();
    assert_eq!(direct, [middle]);
    assert_eq!(probe.station_owners(net, &spreads).1, direct.into_iter().collect());
}

#[test]
fn t6443_tracks_between_two_stations_curve_in_all_or_none() {
    let [inner, outer] = six_island_shifts().map(s160);
    let mixed = inner + outer;
    assert!(mixed > 2.0 * inner && mixed < 2.0 * outer);
    let pair = |gap: f64, reverse: bool| {
        let mut a = api();
        let e = route(&mut a, 6);
        let mut xs = [1000.0, 1200.0 + gap];
        if reverse { xs.reverse(); }
        for x in xs {
            assert_eq!(place(&mut a, e, x, TEMPLATE_ISLAND, 6, 0.0), 0, "{}", a.issues());
        }
        let first = station(&a);
        let mut ids = [first, other_anchor(&a, first)];
        if reverse { ids.reverse(); }
        let pushes = ids.map(|n| a.w.net.stored_spread(n).to_vec());
        for (i, tracks) in pushes.iter().enumerate() {
            assert_eq!(tracks.len(), 6);
            for p in tracks {
                let want = if gap == mixed { 0.0 } else { s160(p.d.abs()) };
                assert!(near(p.l[1 - i], want), "gap {gap}, station {i}: {p:?}");
                if gap == mixed {
                    assert!(near(a.w.net.spread_push_at(e, p.key, 1100.0 + gap / 2.0, &[]), p.d), "{p:?}");
                }
            }
        }
        assert_eq!(a.remove_station(ids[1]), 0, "{}", a.issues());
        let left = a.w.net.stored_spread(ids[0]);
        assert_eq!(left.len(), 6);
        assert!(left.iter().all(|p| near(p.l[1], s160(p.d.abs()))), "{left:?}");
        pushes
    };
    assert_eq!(pair(mixed, false), pair(mixed, true));
    pair(2000.0, false);

    // A's second track absorbs the middle island's 3 m in the existing gap.
    // B's first platform faces out and its second faces in, moving all six.
    let uneven = |reverse: bool| {
        let mut a = api();
        let e = route(&mut a, 6);
        let mut d = a.w.net.edge_data(e).unwrap();
        for (r, off) in d.tracks.recs_mut().iter_mut().zip([1300, 900, 200, -200, -600, -1300]) {
            r.off = Some(off);
        }
        // T-6583: The spacing fixture sets explicit offsets.
        assert!(a.w.sketch(Op::Edge { id: e, data: Some(d) }, false).is_ok());
        let gap = s160(6.0) + s160(9.0);
        let mut ids = [0; 2];
        for i in if reverse { [1, 0] } else { [0, 1] } {
            let x = [1000.0, 1200.0 + gap][i];
            assert_eq!(place(&mut a, e, x, TEMPLATE_ISLAND, 6, 0.0), 0, "{}", a.issues());
            let n = a.last_stations()[0];
            ids[i] = n;
            let rows = edges_of(&a, n);
            assert_eq!(a.set_platform_edges(n, rows[3].0, 0.0, 1, 1), 0, "{}", a.issues());
            if i == 1 {
                assert_eq!(a.set_platform_edges(n, rows[0].0, 0.0, 1, 0), 0, "{}", a.issues());
                assert_eq!(a.set_platform_edges(n, rows[1].0, 0.0, 0, 1), 0, "{}", a.issues());
            }
        }
        let net = &a.w.net;
        let pushes = ids.map(|n| net.stored_spread(n).to_vec());
        assert_eq!((pushes[0].len(), pushes[1].len()), (5, 6));
        let mid = 1100.0 + gap / 2.0;
        for (slot, r) in net.edge_recs[e as usize].recs().iter().enumerate() {
            let at = |s| net.spread_push_at(e, r.key, s, &[]);
            assert!(near(at(mid - 1.0), at(mid + 1.0)), "slot {slot}: {pushes:?}");
            if slot == 0 { assert!(near(at(mid), 0.0)); }
            if slot == 5 { assert!(near(at(mid), -12.0)); }
        }
        pushes
    };
    assert_eq!(uneven(false), uneven(true));
}

#[test]
fn t6443_tracks_to_loose_ends_stay_wide_all_or_none() {
    use crate::track::params::{SPREAD_CLEAR_M, S_LEAST_V};
    let [inner, outer] = six_island_shifts().map(|d| geom::s_len(d, S_LEAST_V));
    let mixed = SPREAD_CLEAR_M + (inner + outer) / 2.0;
    for (gap, split) in [(mixed, false), (1500.0, false), (mixed, true)] {
        let mut a = api();
        let e = route(&mut a, 6);
        if split {
            for slot in [1, 4] { draw_single_ahead(&mut a, e, slot, 1500.0, 60.0); }
        }
        assert_eq!(place(&mut a, e, 3900.0 - gap, TEMPLATE_ISLAND, 6, 0.0), 0, "{}", a.issues());
        let net = &a.w.net;
        let end = net.edge_len[e as usize];
        let pushes = net.stored_spread(station(&a));
        for (slot, rec) in net.edge_recs[e as usize].recs().iter().enumerate() {
            let p = pushes.iter().find(|p| p.piece == e && p.key == rec.key).unwrap();
            if gap == mixed && (!split || matches!(slot, 0 | 5)) {
                assert!(near(p.s[1], end) && p.l[1] == 0.0, "slot {slot}: {p:?}");
                assert!(near(net.spread_push_at(e, p.key, end, &[]), p.d), "{p:?}");
            } else {
                assert!(p.l[1] > 0.0, "slot {slot}: {p:?}");
                if !split { assert!(near(p.l[1], s160(p.d.abs())), "{p:?}"); }
            }
        }
    }

    let mut a = api();
    let e = route(&mut a, 6);
    draw_single_ahead(&mut a, e, 0, 1500.0, 60.0);
    assert_eq!(place(&mut a, e, 3900.0 - mixed, TEMPLATE_ISLAND, 6, 0.0), 0, "{}", a.issues());
    let net = &a.w.net;
    let pushes = net.stored_spread(station(&a));
    let end = net.edge_len[e as usize];
    for (slot, rec) in net.edge_recs[e as usize].recs().iter().enumerate() {
        let p = pushes.iter().find(|p| p.piece == e && p.key == rec.key).unwrap();
        if slot == 0 {
            assert!(p.s[1] > end && near(p.l[1], s160(p.d.abs())), "{p:?}");
        } else if slot <= 2 {
            assert!(near(p.l[1], end - p.s[1] - SPREAD_CLEAR_M), "slot {slot}: {p:?}");
        } else {
            assert!(near(p.s[1], end) && p.l[1] == 0.0, "slot {slot}: {p:?}");
            assert!(near(net.spread_push_at(e, p.key, end, &[]), p.d), "{p:?}");
        }
    }
}

fn check_parting(net: &Network, e: u32, singles: &[Vec<u32>; 2]) {
    for (slot, pieces) in singles.iter().enumerate() {
        let single = pieces[0];
        assert_eq!(net.track_partner(single, 0, 0), Some((e, 1, slot)));
        let key = net.edge_recs[e as usize].recs()[slot].key;
        let (x, y, _) = net.track_pos_at(e, key, net.edge_len[e as usize]);
        let (sx, sy, _) = net.track_pos_at(single, net.edge_recs[single as usize].recs()[0].key, 0.0);
        assert!((sx - x).hypot(sy - y) / net.k_at(y) < 1e-3, "slot {slot}: ({x}, {y}) vs ({sx}, {sy})");
    }
}

fn straight_double(distance: f64, reverse: bool) -> (TrackApi, u32, u32, f64, f64) {
    let (mut a, e, j, st, len, keys) = quad_end(TEMPLATE_SIDE);
    let net = &a.w.net;
    let (x, y) = (net.node_x[j as usize], net.node_y[j as usize]);
    let (x0, y0, _) = net.track_pos_at(e, keys[0], len);
    let (x1, y1, _) = net.track_pos_at(e, keys[1], len);
    let (mx, my) = ((x0 + x1) * 0.5, (y0 + y1) * 0.5);
    let mut join = [mx, my, f64::NAN, f64::NAN];
    let mut ends = [1.0, j as f64, x, y, 0.0, 0.0, 0.0, mx + distance, my, 0.0];
    if reverse {
        join.rotate_left(2);
        ends.rotate_left(5);
    }
    a.set_route_join(&join);
    assert_eq!(a.add_route(&ends, &[], 2, false), 0, "{}", a.issues());
    let double = a.route_pieces[0];
    (a, double, st, mx, my)
}

#[test]
fn t6433_a_double_drawn_straight_ahead_off_a_station_keeps_its_offset() {
    let (mut a, double, st, mx, my) = straight_double(600.0, false);
    let net = &a.w.net;
    let end = net.edge_len[double as usize];
    let mut middle = (0.0, 0.0);
    let mut far = vec![];
    for r in net.edge_recs[double as usize].recs() {
        let start = net.track_off_at(double, r.key, 0.0);
        for i in 0..=(end / 5.0).ceil() as usize {
            let s = (i as f64 * 5.0).min(end);
            let drift = net.track_off_at(double, r.key, s) - start;
            assert!(drift.abs() < 0.02, "at {s} m: {drift} m");
        }
        let (fx, fy, _) = net.track_pos_at(double, r.key, end);
        middle.0 += fx * 0.5;
        middle.1 += fy * 0.5;
        far.push(fy);
    }
    assert!(net.stored_spread(st).iter().all(|p| p.piece != double));
    assert!((middle.0 - mx - 600.0).hypot(middle.1 - my) < 0.01, "{middle:?}");
    assert_branch_joined(&a, double);
    assert_eq!(a.remove_station(st), 0, "{}", a.issues());
    assert_branch_joined(&a, double);
    let net = &a.w.net;
    for (r, y) in net.edge_recs[double as usize].recs().iter().zip(far) {
        let (_, fy, heading) = net.track_pos_at(double, r.key, end);
        assert!((fy - y).abs() < 1e-3 && heading.abs() < 1e-6, "{y} -> {fy}, {heading}");
    }
}

#[test]
fn t6433_drawing_onto_the_station_keeps_the_free_click() {
    let (a, double, st, x, y) = straight_double(600.0, true);
    let net = &a.w.net;
    let len = net.edge_len[double as usize];
    let mut mid = (0.0, 0.0);
    assert!(net.stored_spread(st).iter().all(|p| p.piece != double));
    for r in net.edge_recs[double as usize].recs() {
        let (fx, fy, _) = net.track_pos_at(double, r.key, 0.0);
        mid.0 += fx * 0.5;
        mid.1 += fy * 0.5;
        for i in 0..=120 {
            let (_, sy, _) = net.track_pos_at(double, r.key, len * i as f64 / 120.0);
            assert!((sy - fy).abs() < 0.02, "{i}: {sy} vs {fy}");
        }
    }
    assert!((mid.0 - x - 600.0).hypot(mid.1 - y) < 0.01, "{mid:?}");
}

#[test]
fn t6433_a_later_station_keeps_the_hold_through_it() {
    use super::tests::offset_tests::{assert_rails_kept, snapshot_rails};
    let (mut a, double, st, x, y) = straight_double(2000.0, false);
    let before = snapshot_rails(&a.w.net, 5.0);
    assert_eq!(a.add_station_as(3, double, x + 1500.0, y, 200, "Next".into(), TEMPLATE_SIDE, 2, x + 1500.0, y), 0, "{}", a.issues());
    let net = &a.w.net;
    let next = station_on(&a, double);
    for station in [st, next] {
        assert_eq!(net.stored_spread_group(station), (station, vec![station]));
    }
    assert!(net.stored_spread(st).iter().all(|p| p.piece != double));
    assert_rails_kept("later station", net, &before, 1.0);
    assert_eq!(a.set_station_props(st, 220, "Mid".into()), 0, "{}", a.issues());
    assert_branch_joined(&a, double);

    let (mut a, double, st, x, _) = straight_double(2000.0, false);
    let before = snapshot_rails(&a.w.net, 5.0);
    let cut = x + 1000.0;
    let branch = [2.0, double as f64, cut, 0.0, 0.0, 0.0, 0.0, cut + 500.0, 120.0, 0.0];
    assert_eq!(a.add_route(&branch, &[], 2, false), 0, "{}", a.issues());
    let net = &a.w.net;
    assert_rails_kept("later branch", net, &before, 1.0);
    let br = *a.route_pieces.last().unwrap();
    let mut mid = (0.0, 0.0);
    assert!(net.stored_spread(st).iter().all(|p| p.piece != br));
    for r in net.edge_recs[br as usize].recs() {
        let end = net.edge_len[br as usize];
        let (x, y, _) = net.track_pos_at(br, r.key, end);
        mid.0 += x * 0.5;
        mid.1 += y * 0.5;
    }
    assert!((mid.0 - branch[7]).hypot(mid.1 - branch[8]) < 0.01, "{mid:?}");
}

#[test]
fn t6433_a_covered_ramp_keeps_the_hold_to_its_loose_end() {
    let (mut a, double, st, _, _) = straight_double(2000.0, false);
    let net = &a.w.net;
    let n = net.edge_b[double as usize];
    let (x, y) = (net.node_x[n as usize], net.node_y[n as usize]);
    assert_eq!(a.add_route(&[1.0, n as f64, x, y, 0.0, 0.0, 0.0, x + 1200.0, y, 1.0], &[], 2, false), 0, "{}", a.issues());
    let net = &a.w.net;
    let ramp = a.route_pieces[0];
    assert!(geom::ramp_spans(net.edge_vert(ramp)).next().is_some());
    assert_branch_joined(&a, ramp);
    assert!(net.stored_spread(st).iter().all(|p| p.piece != ramp));
    for r in net.edge_recs[ramp as usize].recs() {
        let start = net.track_off_at(ramp, r.key, 0.0);
        for i in 1..=240 {
            let s = net.edge_len[ramp as usize] * i as f64 / 240.0;
            assert!((net.track_off_at(ramp, r.key, s) - start).abs() < 1e-3);
        }
    }
}

#[test]
fn t6433_a_parallel_pair_carrying_on_at_full_width_ends_on_the_click() {
    let mut a = api();
    let main = route(&mut a, 2);
    let beside = parallel_south(&mut a, 0.0);
    let end = a.w.net.edge_b[main as usize];
    assert_eq!(a.add_route(&[1.0, end as f64, 4000.0, 0.0, 0.0, 0.0, 0.0, 4600.0, 0.0, 0.0], &[], 2, false), 0, "{}", a.issues());
    assert_eq!(place(&mut a, main, 3890.0, TEMPLATE_ISLAND, 2, 0.0), 0, "{}", a.issues());
    let net = &a.w.net;
    let j = net.edge_b[beside as usize];
    let (x, y) = (net.node_x[j as usize], net.node_y[j as usize]);
    let offsets: Vec<_> = net.edge_recs[beside as usize].recs().iter()
        .map(|r| net.rail(beside, r.key).push_at(net.edge_len[beside as usize])).collect();
    assert!(offsets[0].abs() > 1.0 && near(offsets[0], offsets[1]), "{offsets:?}");
    assert_eq!(a.add_route(&[1.0, j as f64, x, y, 0.0, 0.0, 0.0, x + 600.0, y, 0.0], &[], 2, false), 0, "{}", a.issues());
    let next = a.route_pieces[0];
    let net = &a.w.net;
    let mid: f64 = net.edge_recs[next as usize].recs().iter()
        .map(|r| net.track_pos_at(next, r.key, net.edge_len[next as usize]).1 * 0.5).sum();
    assert!((mid - y).abs() < 0.01, "{mid} vs {y}");
}

#[test]
fn t6414_a_double_off_a_quad_carries_straight_on() {
    let (mut a, e, j, st, len, keys) = quad_end(TEMPLATE_SIDE);
    let net = &a.w.net;
    let (x, y) = (net.node_x[j as usize], net.node_y[j as usize]);
    let (x0, y0, _) = net.track_pos_at(e, keys[0], len);
    let (x1, y1, _) = net.track_pos_at(e, keys[1], len);
    a.set_route_join(&[(x0 + x1) * 0.5, (y0 + y1) * 0.5, f64::NAN, f64::NAN]);
    assert_eq!(a.add_route(&[1.0, j as f64, x, y, 0.0, 0.0, 0.0, x + 600.0, y, 0.0], &[], 2, false), 0, "{}", a.issues());
    let double = a.route_pieces[0];
    let net = &a.w.net;
    let tracks = net.edge_recs[double as usize].recs();
    let cap = net.v_cap(double);
    for (slot, r) in tracks.iter().enumerate() {
        assert_eq!(net.track_partner(double, 0, slot), Some((e, 1, slot)));
        assert!(net.stored_spread(st).iter().all(|p| p.piece != double));
        assert_eq!(net.track_limits(double, r.key, cap), net.edge_limits(double, cap));
    }
    let expected = [0, 1].map(|slot| net.track_off_at(e, keys[slot], len));
    for i in 0..=(net.edge_len[double as usize] / 5.0) as usize {
        let offset = |slot: usize| net.track_off_at(double, tracks[slot].key, i as f64 * 5.0);
        for slot in 0..2 {
            assert!((offset(slot) - expected[slot]).abs() < 1e-3, "sample {i}, slot {slot}");
        }
        assert!(((offset(0) - offset(1)).abs() - 4.0).abs() < 1e-3, "sample {i}");
    }
    assert_branch_joined(&a, double);
    assert_eq!(a.set_station_props(st, 220, "S".into()), 0, "{}", a.issues());
    assert_branch_joined(&a, double);
    let check = |net: &Network, after_delete: bool| {
        let start = if after_delete {
            net.edge_recs[double as usize].eases().iter().map(|r| r.len_m()[0]).fold(0.0, f64::max)
        } else { 0.0 };
        for (slot, r) in net.edge_recs[double as usize].recs().iter().enumerate() {
            for i in (start / 5.0).ceil() as usize..=(net.edge_len[double as usize] / 5.0) as usize {
                assert!((net.track_off_at(double, r.key, i as f64 * 5.0) - expected[slot]).abs() < 1e-3);
            }
        }
    };
    check(&a.w.net, false);
    assert_eq!(a.remove_station(st), 0, "{}", a.issues());
    assert_branch_joined(&a, double);
    check(&a.w.net, true);
}

fn check_held_single(net: &Network, st: u32, e: u32, slot: usize, pieces: &[u32]) {
    let key = net.edge_recs[e as usize].recs()[slot].key;
    let pushes = net.stored_spread(st);
    let from = pushes.iter().find(|p| p.piece == e && p.key == key).unwrap();
    let onto = pushes.iter().find(|p| p.piece == pieces[0]).unwrap();
    let length: f64 = pieces.iter().map(|&piece| net.edge_len[piece as usize]).sum();
    let len_e = net.edge_len[e as usize];
    assert!(from.l[1] == 0.0 && from.s[1] >= len_e - 1e-3, "{from:?}");
    assert!((onto.d - from.d).abs() < 1e-3 && (onto.s[1] - length).abs() < 1e-3, "{onto:?}");
    assert_eq!(onto.l[1], 0.0, "{onto:?}");
    let (fx, fy, _) = net.track_pos_at(e, key, len_e);
    let (ox, oy, _) = net.track_pos_at(pieces[0], onto.key, 0.0);
    assert!((fx - ox).hypot(fy - oy) / net.k_at(fy) < 1e-3, "joint gap on piece {}", pieces[0]);
}

#[test]
fn t6414_an_outer_track_ending_leaves_the_inner_held() {
    use super::tests::offset_tests::{assert_rails_kept, snapshot_rails};
    for station_first in [false, true] {
        let (mut a, e) = bare_quad(1120.0);
        let add = |a: &mut TrackApi| assert_eq!(place(a, e, 900.0, TEMPLATE_SIDE, 4, 0.0), 0, "{}", a.issues());
        if station_first { add(&mut a); }
        let snap = snapshot_rails(&a.w.net, 2.0);
        let singles = [1, 2].map(|slot| draw_single(&mut a, e, slot, 60.0));
        if !station_first { add(&mut a); }
        let st = station(&a);
        let net = &a.w.net;
        let len = net.edge_len[e as usize];
        if station_first {
            assert_rails_kept("t6414 outer kept", net, &snap, 1.0);
            let k0 = net.edge_recs[e as usize].recs()[0].key;
            let k3 = net.edge_recs[e as usize].recs()[3].key;
            assert!((net.track_off_at(e, k0, 900.0) - net.track_off_at(e, k3, 900.0)).abs() > 17.5, "outer tracks stay apart at platform");
            for pieces in &singles {
                assert_branch_joined(&a, pieces[0]);
            }
            assert_eq!(a.set_station_props(st, 220, "S".into()), 0, "{}", a.issues());
        }
        let net = &a.w.net;
        for slot in [0, 3] {
            let key = net.edge_recs[e as usize].recs()[slot].key;
            let outer = net.stored_spread(st).iter().find(|p| p.piece == e && p.key == key).unwrap();
            assert!(outer.l[1] == 0.0 && (outer.s[1] - len).abs() < 1e-3, "station first {station_first}: {outer:?}");
        }
        for (slot, pieces) in [1, 2].into_iter().zip(singles) {
            check_held_single(net, st, e, slot, &pieces);
            assert_branch_joined(&a, pieces[0]);
        }
        if !station_first {
            assert_eq!(a.set_station_props(st, 220, "S".into()), 0, "{}", a.issues());
            for slot in [0, 3] {
                let key = a.w.net.edge_recs[e as usize].recs()[slot].key;
                let outer = a.w.net.stored_spread(st).iter().find(|p| p.piece == e && p.key == key).unwrap();
                assert!(outer.l[1] == 0.0 && (outer.s[1] - len).abs() < 1e-3, "after edit: {outer:?}");
            }
        }
    }
}

#[test]
fn t6414_a_station_holds_to_the_parting_without_slowing() {
    let (mut a, e) = parting_double();
    let mut singles = [0, 1].map(|slot| draw_single(&mut a, e, slot, 60.0));
    let len = a.w.net.edge_len[e as usize];
    assert_eq!(place(&mut a, e, len - 180.0, TEMPLATE_ISLAND, 2, 0.0), 0, "{}", a.issues());
    let check = |a: &TrackApi, singles: &[Vec<u32>; 2], redrawn: bool| {
        let net = &a.w.net;
        for (slot, pieces) in singles.iter().enumerate() {
            if redrawn && slot == 1 {
                assert!(net.stored_spread(station(a)).iter().all(|p| !pieces.contains(&p.piece)));
            } else {
                check_held_single(net, station(a), e, slot, pieces);
            }
            for &piece in pieces {
                let key = net.edge_recs[piece as usize].recs()[0].key;
                let cap = net.v_cap(piece);
                assert_eq!(net.track_limits(piece, key, cap), net.edge_limits(piece, cap));
            }
            let key = net.edge_recs[e as usize].recs()[slot].key;
            assert_eq!(net.track_limits(e, key, net.v_cap(e)), net.edge_limits(e, net.v_cap(e)));
        }
        check_parting(net, e, singles);
    };
    check(&a, &singles, false);
    assert_eq!(a.delete_pieces(&singles[1], &[]), 0, "{}", a.issues());
    singles[1] = draw_single(&mut a, e, 1, 60.0);
    check(&a, &singles, true);
    assert_eq!(a.set_station_props(station(&a), 220, "S".into()), 0, "{}", a.issues());
    check(&a, &singles, true);
}

#[test]
fn t6414_tracks_parting_right_past_platforms_stay_apart() {
    let (mut a, e) = parting_double();
    let mid = a.w.net.edge_len[e as usize] - 130.0;
    assert_eq!(place(&mut a, e, mid, TEMPLATE_ISLAND, 2, 0.0), 0, "{}", a.issues());
    let st = station(&a);
    let first = draw_single(&mut a, e, 0, 15.0);
    let laid = super::tests::offset_tests::snapshot_rails(&a.w.net, 5.0);
    let singles = [first, draw_single(&mut a, e, 1, 15.0)];
    super::tests::offset_tests::assert_rails_kept("second single", &a.w.net, &laid, 1.0);
    let check = |net: &Network| {
        check_parting(net, e, &singles);
        let rails = [0, 1].map(|slot| {
            assert!(net.stored_spread(st).iter().all(|p| !singles[slot].contains(&p.piece)));
            let mut points = vec![];
            let mut start = 0.0;
            for &p in &singles[slot] {
                let key = net.edge_recs[p as usize].recs()[0].key;
                let cap = net.v_cap(e);
                assert_eq!(net.track_limits(p, key, cap), net.edge_limits(p, cap));
                let len = net.edge_len[p as usize];
                while points.len() <= 80 && points.len() as f64 * 5.0 <= start + len {
                    points.push(net.track_pos_at(p, key, points.len() as f64 * 5.0 - start));
                }
                start += len;
            }
            assert_eq!(points.len(), 81);
            points
        });
        let mut previous = 0.0;
        for (&(x, y, _), &(u, v, _)) in rails[0].iter().zip(&rails[1]) {
            let gap = (x - u).hypot(y - v) / net.k_at((y + v) * 0.5);
            assert!(gap >= previous - 1e-3, "{previous} -> {gap}");
            previous = gap;
        }
    };
    check(&a.w.net);
    assert_eq!(a.set_station_props(st, 220, "S".into()), 0, "{}", a.issues());
    check(&a.w.net);
    assert_eq!(a.remove_station(st), 0, "{}", a.issues());
    check_parting(&a.w.net, e, &singles);
}

#[test]
fn t6183_fewer_tracks_carry_on_off_a_quad_end_past_a_station() {
    let make_fixture = quad_island_end;
    let sample_s = |len: f64| -> Vec<f64> { (0..=40).map(|i| (len - 400.0 + i as f64 * 10.0).max(0.0).min(len)).collect() };

    let sample_pushes = |a: &crate::track::wasm::TrackApi, e1: u32, len: f64, keys: &[u8]| -> Vec<Vec<f64>> {
        let ss = sample_s(len);
        keys.iter().map(|&key| ss.iter().map(|&s| a.w.net.spread_push_at(e1, key, s, &[])).collect()).collect()
    };

    let check_pushes_kept = |label: &str, a: &crate::track::wasm::TrackApi, e1: u32, len: f64, keys: &[u8], before: &[Vec<f64>], full_slots: &[usize], plat_end: f64| {
        let ss = sample_s(len);
        let after = sample_pushes(a, e1, len, keys);
        for slot in 0..keys.len() {
            let full = full_slots.contains(&slot);
            for (i, (&bv, &av)) in before[slot].iter().zip(after[slot].iter()).enumerate() {
                if full || ss[i] <= plat_end + 1e-6 {
                    assert!((av - bv).abs() < 1e-3, "{label} slot {slot} s={}: push before={bv} after={av}", ss[i]);
                }
            }
        }
    };

    let rail_gap_m = |net: &Network, e1: u32, k1: u8, s1: f64, e2: u32, k2: u8, s2: f64| -> f64 {
        let (x1, y1, _) = net.track_pos_at(e1, k1, s1);
        let (x2, y2, _) = net.track_pos_at(e2, k2, s2);
        (x1 - x2).hypot(y1 - y2) / net.k_at((y1 + y2) * 0.5)
    };

    let run_two_doubles = |label: &str, second_from_edge: bool, use_pick: bool| {
        let (mut a, e1, j, st, len, keys) = make_fixture();
        let before = sample_pushes(&a, e1, len, &keys);
        let (jx, jy) = (a.w.net.node_x[j as usize], a.w.net.node_y[j as usize]);
        let (x0, y0, _) = a.w.net.track_pos_at(e1, keys[0], len);
        let (x1, y1, _) = a.w.net.track_pos_at(e1, keys[1], len);
        let side01 = if (y0 + y1) * 0.5 >= jy { 1.0 } else { -1.0 };
        let side23 = -side01;

        if use_pick {
            a.set_route_pick(&[e1 as f64, 0.0, len, 1.0, -1.0, -1.0, f64::NAN, -1.0]);
        } else {
            a.set_route_join(&[(x0 + x1) * 0.5, (y0 + y1) * 0.5, f64::NAN, f64::NAN]);
        }
        assert_eq!(
            a.add_route(&[1.0, j as f64, jx, jy, 0.0, 0.0, 0.0, jx + 600.0, jy + side01 * 60.0, 0.0], &[], 2, false),
            0,
            "{label} first double: {}",
            a.issues()
        );
        assert!(a.issues().is_empty(), "{label} first double issues: {}", a.issues());
        let d1 = a.route_pieces[0];
        check_pushes_kept(&format!("{label} after d1"), &a, e1, len, &keys, &before, &[2, 3], 1000.0);
        let after_d1 = sample_pushes(&a, e1, len, &keys);

        let s2 = if second_from_edge { len - 3.0 } else { len };
        let start2 = if second_from_edge {
            [2.0, e1 as f64, jx - 3.0, jy, 0.0, 0.0, 0.0, jx + 600.0, jy + side23 * 60.0, 0.0]
        } else {
            [1.0, j as f64, jx, jy, 0.0, 0.0, 0.0, jx + 600.0, jy + side23 * 60.0, 0.0]
        };
        if use_pick {
            a.set_route_pick(&[e1 as f64, 2.0, s2, 3.0, -1.0, -1.0, f64::NAN, -1.0]);
        } else {
            let (ex, ey, _) = a.w.net.track_pos_at(e1, keys[2], s2);
            let (fx, fy, _) = a.w.net.track_pos_at(e1, keys[3], s2);
            a.set_route_join(&[(ex + fx) * 0.5, (ey + fy) * 0.5, f64::NAN, f64::NAN]);
        }
        assert_eq!(a.add_route(&start2, &[], 2, false), 0, "{label} second double: {}", a.issues());
        assert!(a.issues().is_empty(), "{label} second double issues: {}", a.issues());
        let d2 = a.route_pieces[0];
        let d2_w = if a.w.net.edge_a[d2 as usize] == j {
            0usize
        } else if a.w.net.edge_b[d2 as usize] == j {
            1usize
        } else {
            panic!("{label} second double did not start at j={j}: a={} b={}", a.w.net.edge_a[d2 as usize], a.w.net.edge_b[d2 as usize]);
        };
        let d2_s = if d2_w == 0 { 0.0 } else { a.w.net.edge_len[d2 as usize] };
        let d2_keys: Vec<u8> = a.w.net.edge_recs[d2 as usize].recs().iter().map(|r| r.key).collect();
        let mut partners: Vec<usize> = (0..2)
            .map(|slot| {
                let Some((pe, pw, pslot)) = a.w.net.track_partner(d2, d2_w, slot) else {
                    panic!("{label} second double slot {slot} has no partner at j");
                };
                assert_eq!((pe, pw), (e1, 1), "{label} second double slot {slot} partner unexpected");
                let gap = rail_gap_m(&a.w.net, e1, keys[pslot], len, d2, d2_keys[slot], d2_s);
                assert!(gap < 1e-3, "{label} rail gap {gap:.4} m at j (e1 slot {pslot} <-> d2 slot {slot})");
                pslot
            })
            .collect();
        partners.sort_unstable();
        assert_eq!(partners, vec![2, 3], "{label} second double must carry on quad slots 2 and 3");

        assert!(a.w.net.stored_spread(st).iter().all(|p| p.piece != d1 && p.piece != d2), "{label}");
        check_pushes_kept(&format!("{label} after d2"), &a, e1, len, &keys, &after_d1, &[0, 1], 1000.0);
    };

    // Case A: two doubles off j (both join-point and explicit track pick)
    run_two_doubles("case-A-join", false, false);
    run_two_doubles("case-A-pick", false, true);

    // Case B: four singles off j
    {
        let (mut a, e1, j, _st, len, keys) = make_fixture();
        let (jx, jy) = (a.w.net.node_x[j as usize], a.w.net.node_y[j as usize]);
        let y0 = a.w.net.track_pos_at(e1, keys[0], len).1;
        let dir = if y0 >= jy { 1.0 } else { -1.0 };
        let offsets = [90.0, 30.0, -30.0, -90.0];
        for slot in 0..4usize {
            a.set_route_pick(&[e1 as f64, slot as f64, len, -1.0, -1.0, -1.0, f64::NAN, -1.0]);
            assert_eq!(
                a.add_route(&[1.0, j as f64, jx, jy, 0.0, 0.0, 0.0, jx + 600.0, jy + dir * offsets[slot], 0.0], &[], 1, false),
                0,
                "case-B slot {slot}: {}",
                a.issues()
            );
            assert!(a.issues().is_empty(), "case-B slot {slot} issues: {}", a.issues());
            let s_edge = a.route_pieces[0];
            let sw = if a.w.net.edge_a[s_edge as usize] == j {
                0usize
            } else if a.w.net.edge_b[s_edge as usize] == j {
                1usize
            } else {
                panic!("case-B slot {slot} did not start at j={j}: a={} b={}", a.w.net.edge_a[s_edge as usize], a.w.net.edge_b[s_edge as usize]);
            };
            assert_eq!(a.w.net.track_partner(s_edge, sw, 0), Some((e1, 1, slot)), "case-B slot {slot} partner");
        }
    }

    // Case C: second double started on quad 3 m before j (inside SPLIT_ROOM)
    run_two_doubles("case-C-join", true, false);
    run_two_doubles("case-C-pick", true, true);

    {
        let (mut a, e1, j, _st, len, keys) = make_fixture();
        let (jx, jy) = (a.w.net.node_x[j as usize], a.w.net.node_y[j as usize]);
        let y0 = a.w.net.track_pos_at(e1, keys[0], len).1;
        let side01 = if y0 >= jy { 1.0 } else { -1.0 };
        let snap = super::tests::offset_tests::snapshot_rails(&a.w.net, 2.0);
        a.set_route_pick(&[e1 as f64, 0.0, len, 1.0, -1.0, -1.0, f64::NAN, -1.0]);
        assert_eq!(
            a.add_route(&[1.0, j as f64, jx, jy, 0.0, 0.0, 0.0, jx + 600.0, jy, 0.0], &[], 2, false),
            0,
            "case-D first double: {}",
            a.issues()
        );
        let d1 = a.route_pieces[0];
        let d1_s = if a.w.net.edge_a[d1 as usize] == j { 0.0 } else { a.w.net.edge_len[d1 as usize] };
        a.set_route_pick(&[d1 as f64, 0.0, d1_s, 1.0, -1.0, -1.0, f64::NAN, -1.0]);
        let res = a.add_route(&[1.0, j as f64, jx, jy, 0.0, 0.0, 0.0, jx + 500.0, jy + side01 * 160.0, 0.0], &[], 2, false);
        assert_eq!(res, 0, "case-D branch: {}", a.issues());
        let br = a.route_pieces[0];
        assert_eq!(a.w.net.edge_a[br as usize], j, "case-D branch must start at the picked joint");
        assert_branch_joined(&a, br);
        super::tests::offset_tests::assert_rails_kept("case-D", &a.w.net, &snap, 1.0);
    }
}

/// T-6206 (R87): a track crossing a station's moved tracks on one level never stops the spread; the moved tracks cross
/// it flat, while a crossing under the platforms still refuses with `PlatformCrossing` and parallel neighbours still
/// refuse with `NoRoomToSpread`.
#[test]
fn t6206_a_crossing_track_never_stops_a_spread() {
    use crate::track::net::CrossKind;
    let flat_of = |a: &TrackApi, e: u32| -> Vec<(u32, u32, CrossKind)> {
        a.w.net
            .crossings
            .iter()
            .filter(|c| (c.e1 == e || c.e2 == e) && matches!(c.kind, CrossKind::Flat(_)))
            .map(|c| (c.e1, c.e2, c.kind))
            .collect()
    };
    let add_crossing_single = |a: &mut TrackApi, xc: f64, deg: f64| {
        let k = a.w.net.k_at(0.0);
        let dx = 600.0 * k;
        let dy = dx * deg.to_radians().tan();
        assert_eq!(
            a.add_route(&[0.0, 0.0, xc - dx, -dy, 0.0, 0.0, 0.0, xc + dx, dy, 0.0], &[], 1, false),
            0,
            "crossing single at {xc} ({deg} deg): {}",
            a.issues()
        );
    };

    // 1. Quad along y = 0 with a single crossing at 20 deg at x = 2300; Island 4 at x = 2000 (platforms 1900..2100, S over crossing)
    let mut a = api();
    let e = route(&mut a, 4);
    add_crossing_single(&mut a, 2300.0, 20.0);
    let before = flat_of(&a, e);
    assert_eq!(before.len(), 1, "one flat crossing before: {before:?}");
    assert_eq!(place(&mut a, e, 2000.0, TEMPLATE_ISLAND, 4, 0.0), 0, "case 1: {}", a.issues());
    let m = moves(&a);
    assert!(m.len() == 2 && m[0].0 == 0 && near(m[0].1, 6.0) && m[1].0 == 3 && near(m[1].1, -6.0), "case 1 moves: {m:?}");
    assert!(near(m[0].2, s160(6.0)) && near(m[1].2, s160(6.0)), "case 1 S len: {m:?}");
    assert_eq!(flat_of(&a, e), before, "case 1 flat crossings unchanged");

    // 3. Crossing under the platforms at x = 2300: still refused with PlatformCrossing
    assert_eq!(a.undo(), 0);
    assert_ne!(place(&mut a, e, 2300.0, TEMPLATE_ISLAND, 4, 0.0), 0);
    assert!(a.issue_kinds().contains("PlatformCrossing"), "case 3: {}", a.issue_kinds());

    // 4. Shallow crossing: moved outer track comes within CLEAR_OTHER_M of the crossing single more than 56 m from the
    // centre-line crossing (outside the unbanded candidate box); the crossing band keeps it exempt.
    // 4a. 10 deg crossing across a plain joint at x = 2120 (crossing at x = 2185 is >56 m past the first piece's end)
    {
        let mut b = api();
        assert_eq!(b.add_route(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2120.0, 0.0, 0.0], &[], 4, false), 0, "{}", b.issues());
        let e1 = (0..b.w.net.edge_count() as u32).find(|&ep| b.w.net.edge_ok(ep)).unwrap();
        let j = b.w.net.edge_b[e1 as usize];
        assert_eq!(b.add_route(&[1.0, j as f64, 2120.0, 0.0, 0.0, 0.0, 0.0, 4000.0, 0.0, 0.0], &[], 4, false), 0, "{}", b.issues());
        add_crossing_single(&mut b, 2185.0, 10.0);
        assert_eq!(place(&mut b, e1, 2000.0, TEMPLATE_ISLAND, 4, 0.0), 0, "case 4a (10 deg): {}", b.issues());
    }
    // 4b. 5 deg crossing on a single-piece quad at x = 2370 (>56 m past the S's end at ~2303)
    {
        let mut b = api();
        let eb = route(&mut b, 4);
        add_crossing_single(&mut b, 2370.0, 5.0);
        assert_eq!(place(&mut b, eb, 2000.0, TEMPLATE_ISLAND, 4, 0.0), 0, "case 4b (5 deg): {}", b.issues());
    }

    // 5. Parallel double centred at y = -17 m (nearer track 9 m from quad's outer track, past LANE_GAP_M, 3 m after 6 m move): still NoRoomToSpread
    let k = a.w.net.k_at(0.0);
    let y = -17.0 * k;
    assert_eq!(a.add_route(&[0.0, 0.0, 0.0, y, 0.0, 0.0, 0.0, 4000.0, y, 0.0], &[], 2, false), 0, "{}", a.issues());
    assert_ne!(place(&mut a, e, 2000.0, TEMPLATE_ISLAND, 4, 0.0), 0);
    assert!(a.issue_kinds().contains("NoRoomToSpread"), "case 5: {}", a.issue_kinds());

    // 5b. A piece that crosses the quad inside an S and curves to run 9 m beside the platforms (y = -17 m) is only
    // exempt near the crossing, not along the platforms: still refused with NoRoomToSpread.
    {
        let mut b = api();
        let eb = route(&mut b, 4);
        let kb = b.w.net.k_at(0.0);
        let yb = -17.0 * kb;
        // Single piece with a curved bend: runs at y = -17 m past the platforms (1500..2204), then bends up with
        // R = 200 m to cross the quad at x ≈ 2285 inside the S and continues to (2900, +300).
        assert_eq!(
            b.add_route(&[0.0, 0.0, 1500.0, yb, 0.0, 0.0, 0.0, 2900.0, 300.0 * kb, 0.0], &[2250.0, yb, 200.0, 0.0], 2, false),
            0,
            "case 5b bent neighbour: {}",
            b.issues()
        );
        assert_eq!(flat_of(&b, eb).len(), 1, "case 5b: bent neighbour crosses the quad once");
        assert_ne!(place(&mut b, eb, 2000.0, TEMPLATE_ISLAND, 4, 0.0), 0, "case 5b should refuse");
        assert!(b.issue_kinds().contains("NoRoomToSpread"), "case 5b: {}", b.issue_kinds());
    }
}

#[test]
fn t6197_fewer_tracks_carry_on_off_a_station_end_either_way() {
    let fixture = |node_station: bool| {
        let mut a = api();
        let q = route(&mut a, 4);
        let n = a.w.net.edge_b[q as usize];
        let result = if node_station {
            a.add_station(1, n, 4000.0, 0.0, 200, "End".into())
        } else {
            a.add_station_as(1, n, 4000.0, 0.0, 200, "End".into(), TEMPLATE_ISLAND, 4, 4000.0, 0.0)
        };
        assert_eq!(result, 0, "{}", a.issues());
        assert_eq!(a.w.net.platform_len(n) > 0, node_station);
        if !node_station {
            assert_eq!(a.w.net.anchor_of(a.last_stations()[0]).unwrap().0, q);
        }
        (a, q, n)
    };

    for node_station in [false, true] {
        for offsets in [&[60.0, -60.0][..], &[0.0][..], &[90.0, 30.0, -30.0, -90.0][..]] {
            let (mut a, mut q, n) = fixture(node_station);
            let _st = a.last_stations()[0];
            let mut j = n;
            let width = if offsets.len() == 4 { 1 } else { 2 };
            let mut first = 0;
            for (i, offset) in offsets.iter().enumerate() {
                let net = &a.w.net;
                let x = net.node_x[j as usize];
                let len = net.edge_len[q as usize];
                let recs = net.edge_recs[q as usize].recs();
                let y0 = net.track_pos_at(q, recs[0].key, len).1;
                let y = if y0 >= 0.0 { *offset } else { -*offset };
                let slot = i * width;
                if i == 0 && width == 2 {
                    let y1 = net.track_pos_at(q, recs[1].key, len).1;
                    a.set_route_join(&[x, (y0 + y1) * 0.5, f64::NAN, f64::NAN]);
                } else {
                    let key = recs[slot].key as f64;
                    let key2 = if width == 2 { recs[slot + 1].key as f64 } else { -1.0 };
                    a.set_route_pick(&[q as f64, key, len, key2, -1.0, -1.0, f64::NAN, -1.0]);
                }
                let ends = [1.0, j as f64, x, 0.0, 0.0, 0.0, 0.0, x + 600.0, y, 0.0];
                assert_eq!(a.add_route(&ends, &[], width as u8, false), 0, "node={node_station} slot={slot}: {}", a.issues());
                assert!(a.issues().is_empty(), "{}", a.issues());
                let e = a.route_pieces[0];
                let net = &a.w.net;
                if i == 0 {
                    first = e;
                    if node_station {
                        assert!(net.node_x[n as usize] < x);
                        j = net.edge_a[e as usize];
                        assert_ne!(j, n);
                        q = net.node_ports[n as usize].ends().iter().map(|c| c >> 1).find(|&p| net.edge_b[p as usize] == j).unwrap();
                    }
                }
                assert_eq!(net.edge_a[e as usize], j);
                let mut partners: Vec<_> = (0..width).map(|s| net.track_partner(e, 0, s).unwrap()).collect();
                partners.sort_unstable();
                assert_eq!(partners, (slot..slot + width).map(|s| (q, 1, s)).collect::<Vec<_>>());
            }
            if offsets.len() == 1 {
                let snap = super::tests::offset_tests::snapshot_rails(&a.w.net, 2.0);
                let x = a.w.net.node_x[j as usize];
                a.set_route_pick(&[first as f64, 0.0, 0.0, 1.0, -1.0, -1.0, f64::NAN, -1.0]);
                let branch = [1.0, j as f64, x, 0.0, 0.0, 0.0, 0.0, x + 500.0, 160.0, 0.0];
                assert_eq!(a.add_route(&branch, &[], 2, false), 0, "branch at node={node_station}: {}", a.issues());
                assert_branch_joined(&a, a.route_pieces[0]);
                super::tests::offset_tests::assert_rails_kept("t6197 branch", &a.w.net, &snap, 1.0);
            }
        }
    }

    let (a, q, n) = fixture(true);
    let click = End::Edge { e: q, x: 3997.0, y: 0.0 };
    let pick = TrackPick { piece: q, key: 2, key2: Some(3), chainage: 3997.0 };
    let result = draw::branch_end(&a.w.net, click, (4600.0, -60.0), Some(pick), 2, false);
    assert!(matches!(result, Ok((End::Node(j), None, _)) if j == n));
}

#[test]
fn t6472_ghost_matches_built_beside_joint_crossing_station() {
    let mut a = api();
    let k = a.w.net.k_at(0.0);
    let e1 = route(&mut a, 2);
    assert_eq!(a.add_route(&[0.0, 0.0, 0.0, -12.0 * k, 0.0, 0.0, 0.0, 2050.0, -12.0 * k, 0.0], &[], 2, false), 0, "{}", a.issues());
    let e2a = a.route_pieces[0];
    let j = a.w.net.edge_b[e2a as usize];
    let (jx, jy) = (a.w.net.node_x[j as usize], a.w.net.node_y[j as usize]);
    assert_eq!(a.add_route(&[1.0, j as f64, jx, jy, 0.0, 0.0, 0.0, 4000.0, jy, 0.0], &[], 2, false), 0, "{}", a.issues());
    // Side station on the split double whose platform [1900..2100] crosses the joint at 2050.
    assert_eq!(a.add_station_as(3, e2a, 2000.0, jy, 200, "S2".into(), TEMPLATE_SIDE, 2, 2000.0, jy), 0, "{}", a.issues());

    // Hover a Side station on e1, 30 m along so it doesn't join S2 (aim at e1's current drawn centre).
    let recs1 = a.w.net.edge_recs[e1 as usize].recs();
    let shift1: f64 = recs1.iter().map(|r| a.pushed_at(e1, r.key, 2030.0)).sum::<f64>() / recs1.len() as f64;
    let py = shift1 * k;
    let pick = a.preview_station_pick(e1, 2030.0, 0.0, 200, TEMPLATE_SIDE, 2, 2030.0, py);
    assert!(!pick.is_empty() && pick[0] == 1.0, "preview failed: {} (pick {pick:?})", a.issues());
    let nrows = pick[2] as usize;
    assert_eq!(nrows, 2, "two tracks on e1");
    let hover_offs: Vec<f64> = (0..nrows).map(|i| pick[1 + super::stations::STATION_PICK_HEADER + i * super::stations::STATION_PICK_STRIDE + 6]).collect();

    assert_eq!(a.add_station_as(3, e1, 2030.0, 0.0, 200, "S1".into(), TEMPLATE_SIDE, 2, 2030.0, py), 0, "{}", a.issues());
    let built_offs: Vec<f64> = a.w.net.edge_recs[e1 as usize]
        .recs()
        .iter()
        .map(|r| a.w.net.rail(e1, r.key).unpushed_at(2030.0) + a.pushed_at(e1, r.key, 2030.0))
        .collect();
    for (i, (&h, &b)) in hover_offs.iter().zip(&built_offs).enumerate() {
        assert!((h - b).abs() < 1e-4, "row {i}: hover offset {h} != built offset {b} (hover {hover_offs:?}, built {built_offs:?})");
    }

    // Reverse: S1 on unsplit e1, hover a Side station on the split double's far piece past the joint.
    let mut b = api();
    let k = b.w.net.k_at(0.0);
    let be1 = route(&mut b, 2);
    assert_eq!(b.add_route(&[0.0, 0.0, 0.0, -12.0 * k, 0.0, 0.0, 0.0, 2000.0, -12.0 * k, 0.0], &[], 2, false), 0, "{}", b.issues());
    let be2a = b.route_pieces[0];
    let bj = b.w.net.edge_b[be2a as usize];
    let (bjx, bjy) = (b.w.net.node_x[bj as usize], b.w.net.node_y[bj as usize]);
    assert_eq!(b.add_route(&[1.0, bj as f64, bjx, bjy, 0.0, 0.0, 0.0, 4000.0, bjy, 0.0], &[], 2, false), 0, "{}", b.issues());
    let be2b = b.route_pieces[0];
    assert_eq!(b.add_station_as(3, be1, 2000.0, 0.0, 200, "S1".into(), TEMPLATE_SIDE, 2, 2000.0, 0.0), 0, "{}", b.issues());
    let recs2 = b.w.net.edge_recs[be2b as usize].recs();
    let shift2: f64 = recs2.iter().map(|r| b.pushed_at(be2b, r.key, 30.0)).sum::<f64>() / recs2.len() as f64;
    let py2 = bjy + shift2 * k;
    let pick2 = b.preview_station_pick(be2b, 2030.0, bjy, 200, TEMPLATE_SIDE, 2, 2030.0, py2);
    assert!(!pick2.is_empty() && pick2[0] == 1.0, "reverse preview failed: {} (pick {pick2:?})", b.issues());
    let nrows2 = pick2[2] as usize;
    assert_eq!(nrows2, 2, "two tracks on be2b");
    let hover2: Vec<f64> = (0..nrows2).map(|i| pick2[1 + super::stations::STATION_PICK_HEADER + i * super::stations::STATION_PICK_STRIDE + 6]).collect();
    assert_eq!(b.add_station_as(3, be2b, 2030.0, bjy, 200, "S2".into(), TEMPLATE_SIDE, 2, 2030.0, py2), 0, "{}", b.issues());
    let built2: Vec<f64> = b.w.net.edge_recs[be2b as usize]
        .recs()
        .iter()
        .map(|r| b.w.net.rail(be2b, r.key).unpushed_at(30.0) + b.pushed_at(be2b, r.key, 30.0))
        .collect();
    for (i, (&h, &bt)) in hover2.iter().zip(&built2).enumerate() {
        assert!((h - bt).abs() < 1e-4, "reverse row {i}: hover offset {h} != built offset {bt} (hover {hover2:?}, built {built2:?})");
    }
}

#[test]
fn t6472_held_edge_add_hover_quote_charge_agree() {
    let mut a = api();
    let (q1, q2) = quad(&mut a);
    let (e1, e2) = if a.w.net.node_y[a.w.net.edge_a[q1 as usize] as usize] >= a.w.net.node_y[a.w.net.edge_a[q2 as usize] as usize] {
        (q1, q2)
    } else {
        (q2, q1)
    };
    let y1 = a.w.net.node_y[a.w.net.edge_a[e1 as usize] as usize];
    let y2 = a.w.net.node_y[a.w.net.edge_a[e2 as usize] as usize];
    let k = a.w.net.k_at(y2);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());

    // P: built Side station on e1 (spreads e1 and e2).
    assert_eq!(a.add_station_as(3, e1, 2000.0, y1, 200, "P".into(), TEMPLATE_SIDE, 2, 2000.0, y1), 0, "{}", a.issues());
    let p = station_on(&a, e1);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());

    // Q: built Single on e2's outer (south) track, facing out, 30 m along so separate from P.
    let outer_key = a.w.net.edge_recs[e2 as usize].recs()[1].key;
    let outer_y = y2 + (a.w.net.rail(e2, outer_key).off_at(2030.0) + a.pushed_at(e2, outer_key, 2030.0)) * k;
    assert_eq!(a.add_station_as(3, e2, 2030.0, y2, 200, "Q".into(), TEMPLATE_SINGLE, 1, 2030.0, outer_y - 2.0 * k), 0, "{}", a.issues());
    let q = station_on(&a, e2);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert_ne!(a.w.net.station_of(p), a.w.net.station_of(q), "P and Q are separate stations");
    assert!(a.w.net.station_spread(q).unwrap().is_empty(), "Q has no spread yet");
    assert!(!a.w.net.stored_spread_group(p).1.contains(&q), "Q is not in P's stored group");

    let rows = picture_rows(&a, q, |r| (r[3] as u32, r[8] as u8, r[9]));
    let &(tk, cur_face, hover) = rows.iter().find(|r| r.1 != 0).expect("Q has a faced platform");
    assert!(hover > 0.0, "adding Q's inner edge should cost > 0, got {hover}");
    assert_ne!(cur_face, 3, "Q starts with one face");

    // Add Q's inner edge (both sides = 3).
    assert_eq!(a.set_platform_edges(q, tk, 0.0, 3, 0), 0, "{}", a.issues());
    let (quote, charge) = paid(&mut a);
    assert!((hover - quote).abs() < 1e-6, "hover {hover} != quote {quote} (charge {charge})");
    assert!((quote - charge).abs() < 1e-6, "quote {quote} != charge {charge} (hover {hover})");

    // Case 2: P still in the blueprint, Q built with held inner edge -> quote == Construct All charge.
    let mut b = api();
    let (bq1, bq2) = quad(&mut b);
    let (be1, be2) = if b.w.net.node_y[b.w.net.edge_a[bq1 as usize] as usize] >= b.w.net.node_y[b.w.net.edge_a[bq2 as usize] as usize] {
        (bq1, bq2)
    } else {
        (bq2, bq1)
    };
    let (by1, by2) = (b.w.net.node_y[b.w.net.edge_a[be1 as usize] as usize], b.w.net.node_y[b.w.net.edge_a[be2 as usize] as usize]);
    let bk = b.w.net.k_at(by2);
    assert_eq!(b.construct_all(), 0, "{}", b.issues());
    let b_outer = b.w.net.edge_recs[be2 as usize].recs()[1].key;
    let b_oy = by2 + b.w.net.rail(be2, b_outer).off_at(2030.0) * bk;
    assert_eq!(b.add_station_as(3, be2, 2030.0, by2, 200, "Q".into(), TEMPLATE_SINGLE, 1, 2030.0, b_oy - 2.0 * bk), 0, "{}", b.issues());
    let bq = station_on(&b, be2);
    assert_eq!(b.construct_all(), 0, "{}", b.issues());
    assert_eq!(b.add_station_as(3, be1, 2000.0, by1, 200, "P".into(), TEMPLATE_SIDE, 2, 2000.0, by1), 0, "{}", b.issues());
    let b_rows = picture_rows(&b, bq, |r| (r[3] as u32, r[8] as u8, r[9]));
    let &(btk, _, b_hover) = b_rows.iter().find(|r| r.1 != 0).unwrap();
    let quote_before = b.blueprint_cost();
    assert_eq!(b.set_platform_edges(bq, btk, 0.0, 3, 0), 0, "{}", b.issues());
    let quote_rise = b.blueprint_cost() - quote_before;
    assert!((b_hover - quote_rise).abs() < 1e-6, "blueprint P: hover {b_hover} != quote rise {quote_rise}");
    let (q_bp, c_bp) = paid(&mut b);
    assert!((q_bp - c_bp).abs() < 1e-6, "blueprint P: quote {q_bp} != charge {c_bp}");

    // Case 3: P built with its spread curve running onto blueprint track, Q built with held inner edge.
    let mut c = api();
    let ck = c.w.net.k_at(0.0);
    // ce1 built [0..4000]; ce2 in two pieces: [0..2150] (built) and [2150..4000] (blueprint, inside P's S-curve).
    let ce1 = route(&mut c, 2);
    assert_eq!(c.add_route(&[0.0, 0.0, 0.0, -8.0 * ck, 0.0, 0.0, 0.0, 2150.0, -8.0 * ck, 0.0], &[], 2, false), 0, "{}", c.issues());
    let ce2a = c.route_pieces[0];
    let cj = c.w.net.edge_b[ce2a as usize];
    assert_eq!(c.construct_all(), 0, "{}", c.issues());
    // Extend ce2a with blueprint track ce2b so P's S-curve on ce2 runs onto blueprint track.
    assert_eq!(c.add_route(&[1.0, cj as f64, 2150.0, -8.0 * ck, 0.0, 0.0, 0.0, 4000.0, -8.0 * ck, 0.0], &[], 2, false), 0, "{}", c.issues());
    let ce2b = c.route_pieces[0];
    assert!(!c.w.net.edge_built[ce2b as usize]);
    assert_eq!(c.add_station_as(3, ce1, 2000.0, 0.0, 200, "P".into(), TEMPLATE_SIDE, 2, 2000.0, 0.0), 0, "{}", c.issues());
    let cp = station_on(&c, ce1);
    let c_outer = c.w.net.edge_recs[ce2a as usize].recs()[1].key;
    let c_oy = -8.0 * ck + (c.w.net.rail(ce2a, c_outer).off_at(2030.0) + c.pushed_at(ce2a, c_outer, 2030.0)) * ck;
    assert_eq!(c.add_station_as(3, ce2a, 2030.0, -8.0 * ck, 200, "Q".into(), TEMPLATE_SINGLE, 1, 2030.0, c_oy - 2.0 * ck), 0, "{}", c.issues());
    let cq = station_on(&c, ce2a);
    // Construct P and Q only, leaving ce2b in blueprint.
    assert_eq!(c.construct(&[], &[cp, cq]), 0, "{}", c.issues());
    assert!(!c.w.net.edge_built[ce2b as usize], "ce2b stays blueprint");
    let (cp_all, cp_built) = c.w.net.spread_split(cp);
    assert!(cp_all > cp_built + 1e-6, "P's spread runs onto blueprint track: {cp_all} vs {cp_built}");
    let c_rows = picture_rows(&c, cq, |r| (r[3] as u32, r[8] as u8, r[9]));
    let &(ctk, _, _) = c_rows.iter().find(|r| r.1 != 0).unwrap();
    assert_eq!(c.set_platform_edges(cq, ctk, 0.0, 3, 0), 0, "{}", c.issues());
    let (q_unbuilt, c_unbuilt) = paid(&mut c);
    assert!((q_unbuilt - c_unbuilt).abs() < 1e-6, "P curve on blueprint: quote {q_unbuilt} != charge {c_unbuilt}");

    // Case 4: both P and Q built with held sides, once with P placed first and once with Q placed first.
    for p_first in [true, false] {
        let mut d = api();
        let (dq1, dq2) = quad(&mut d);
        let (de1, de2) = if d.w.net.node_y[d.w.net.edge_a[dq1 as usize] as usize] >= d.w.net.node_y[d.w.net.edge_a[dq2 as usize] as usize] {
            (dq1, dq2)
        } else {
            (dq2, dq1)
        };
        let (dy1, dy2) = (d.w.net.node_y[d.w.net.edge_a[de1 as usize] as usize], d.w.net.node_y[d.w.net.edge_a[de2 as usize] as usize]);
        let dk = d.w.net.k_at(dy2);
        assert_eq!(d.construct_all(), 0, "{}", d.issues());
        let place_p = |d: &mut TrackApi| {
            let k0 = d.w.net.edge_recs[de1 as usize].recs()[0].key;
            let oy = dy1 + (d.w.net.rail(de1, k0).off_at(2000.0) + d.pushed_at(de1, k0, 2000.0)) * dk;
            assert_eq!(d.add_station_as(3, de1, 2000.0, dy1, 200, "P".into(), TEMPLATE_SINGLE, 1, 2000.0, oy + 2.0 * dk), 0, "{}", d.issues());
        };
        let place_q = |d: &mut TrackApi| {
            let k1 = d.w.net.edge_recs[de2 as usize].recs()[1].key;
            let oy = dy2 + (d.w.net.rail(de2, k1).off_at(2030.0) + d.pushed_at(de2, k1, 2030.0)) * dk;
            assert_eq!(d.add_station_as(3, de2, 2030.0, dy2, 200, "Q".into(), TEMPLATE_SINGLE, 1, 2030.0, oy - 2.0 * dk), 0, "{}", d.issues());
        };
        if p_first {
            place_p(&mut d);
            place_q(&mut d);
        } else {
            place_q(&mut d);
            place_p(&mut d);
        }
        assert_eq!(d.construct_all(), 0, "{}", d.issues());
        let (dp, dq) = (station_on(&d, de1), station_on(&d, de2));
        for st in [dp, dq] {
            let rows = picture_rows(&d, st, |r| (r[3] as u32, r[8] as u8));
            let &(tk, _) = rows.iter().find(|r| r.1 != 0).unwrap();
            assert_eq!(d.set_platform_edges(st, tk, 0.0, 3, 0), 0, "{}", d.issues());
        }
        let (q_both, c_both) = paid(&mut d);
        assert!((q_both - c_both).abs() < 1e-6, "both held (p_first={p_first}): quote {q_both} != charge {c_both}");
    }

    // Case 5: switched-off blueprint partner P at 2000 beside built Q at 2030 -> hover == quote == charge.
    let mut e = api();
    let (eq1, eq2) = quad(&mut e);
    let (ee1, ee2) = if e.w.net.node_y[e.w.net.edge_a[eq1 as usize] as usize] >= e.w.net.node_y[e.w.net.edge_a[eq2 as usize] as usize] {
        (eq1, eq2)
    } else {
        (eq2, eq1)
    };
    let (ey1, ey2) = (e.w.net.node_y[e.w.net.edge_a[ee1 as usize] as usize], e.w.net.node_y[e.w.net.edge_a[ee2 as usize] as usize]);
    let ek = e.w.net.k_at(ey2);
    assert_eq!(e.construct_all(), 0, "{}", e.issues());
    let e_outer = e.w.net.edge_recs[ee2 as usize].recs()[1].key;
    let e_oy = ey2 + e.w.net.rail(ee2, e_outer).off_at(2030.0) * ek;
    assert_eq!(e.add_station_as(3, ee2, 2030.0, ey2, 200, "Q".into(), TEMPLATE_SINGLE, 1, 2030.0, e_oy - 2.0 * ek), 0, "{}", e.issues());
    let eq = station_on(&e, ee2);
    assert_eq!(e.construct_all(), 0, "{}", e.issues());
    assert_eq!(e.add_station_as(3, ee1, 2000.0, ey1, 200, "P".into(), TEMPLATE_SIDE, 2, 2000.0, ey1), 0, "{}", e.issues());
    let ep = station_on(&e, ee1);
    assert_eq!(e.set_blueprint_off(&[], &[ep], true), 0, "{}", e.issues());
    let e_rows = picture_rows(&e, eq, |r| (r[3] as u32, r[8] as u8, r[9]));
    let &(etk, _, e_hover) = e_rows.iter().find(|r| r.1 != 0).unwrap();
    assert!(e_hover > 0.0, "switched-off partner: hover should be > 0");
    assert_eq!(e.set_platform_edges(eq, etk, 0.0, 3, 0), 0, "{}", e.issues());
    let q_off: f64 = e.blueprint_cost_items().chunks_exact(7).map(|r| r[6]).sum();
    let cash_before = e.cash();
    assert_eq!(e.construct_all(), 0, "{}", e.issues());
    let c_off = cash_before - e.cash();
    assert!((e_hover - q_off).abs() < 1e-6, "switched-off partner: hover {e_hover} != quote {q_off} (charge {c_off})");
    assert!((q_off - c_off).abs() < 1e-6, "switched-off partner: quote {q_off} != charge {c_off} (hover {e_hover})");

    // Case 6: one member of a held group in a move plan while the other removes a held side -> lost spread is not refunded.
    let run_move_case = |shrink_a: bool| -> f64 {
        let mut f = api();
        let (fq1, fq2) = quad(&mut f);
        let (fe1, fe2) = if f.w.net.node_y[f.w.net.edge_a[fq1 as usize] as usize] >= f.w.net.node_y[f.w.net.edge_a[fq2 as usize] as usize] {
            (fq1, fq2)
        } else {
            (fq2, fq1)
        };
        let (fy1, fy2) = (f.w.net.node_y[f.w.net.edge_a[fe1 as usize] as usize], f.w.net.node_y[f.w.net.edge_a[fe2 as usize] as usize]);
        let fk = f.w.net.k_at(fy2);
        assert_eq!(f.construct_all(), 0, "{}", f.issues());
        // A (Island on fe1) owns the laid spread; B (Side on fe2) is in A's stored group.
        assert_eq!(f.add_station_as(3, fe1, 2000.0, fy1, 200, "A".into(), TEMPLATE_ISLAND, 2, 2000.0, fy1), 0, "{}", f.issues());
        let fa = station_on(&f, fe1);
        let recs2 = f.w.net.edge_recs[fe2 as usize].recs();
        let shift2: f64 = recs2.iter().map(|r| f.pushed_at(fe2, r.key, 2030.0)).sum::<f64>() / recs2.len() as f64;
        assert_eq!(f.add_station_as(3, fe2, 2030.0, fy2, 200, "B".into(), TEMPLATE_SIDE, 2, 2030.0, fy2 + shift2 * fk), 0, "{}", f.issues());
        let fb = station_on(&f, fe2);
        assert_eq!(f.construct_all(), 0, "{}", f.issues());
        assert!(f.w.net.stored_spread_group(fa).1.contains(&fb), "A and B share a stored group");
        assert!(f.w.net.spread_split(fa).1 > 0.0 && f.w.net.spread_split(fb).1 == 0.0, "A owns the laid spread");
        if shrink_a {
            // Shrink A from Island to Side (held removal of inner edges, reducing A's spread).
            for (tk, face) in picture_rows(&f, fa, |r| (r[3] as u32, r[8] as u8)) {
                let outer = if face == 1 { 2 } else { 1 };
                assert_eq!(f.set_platform_edges(fa, tk, 0.0, outer, 0), 0, "{}", f.issues());
            }
        }
        // Stage a move plan on B (slide B 300 m east along fe2).
        assert_eq!(f.move_node(fb, 2330.0, fy2), 0, "{}", f.issues());
        let cash_before = f.cash();
        assert_eq!(f.construct_all(), 0, "{}", f.issues());
        cash_before - f.cash()
    };
    let move_only = run_move_case(false);
    let move_and_shrink = run_move_case(true);
    assert!(
        move_and_shrink + 1e-6 >= move_only,
        "held side removal on A must not refund off B's move: shrink+move {move_and_shrink} < move_only {move_only}"
    );
}

fn assert_branch_end_joined(a: &TrackApi, br: u32, w: usize) {
    let net = &a.w.net;
    let n = net.end_node(br, w as u32);
    let pairs = net.node_at(n);
    let s_br = if w == 0 { 0.0 } else { net.edge_len[br as usize] };
    for (slot, r) in net.edge_recs[br as usize].recs().iter().enumerate() {
        let i = pairs.ends.iter().position(|x| x.edge == br && x.slot == slot && x.w == w).unwrap();
        assert_eq!(pairs.conn[i].len(), 1, "branch {br} end {w} slot {slot}");
        let x = pairs.ends[pairs.conn[i][0]];
        let key = net.edge_recs[x.edge as usize].recs()[x.slot].key;
        let (mx, my, _) = net.track_pos_at(x.edge, key, net.edge_len[x.edge as usize] * x.w as f64);
        let (bx, by, _) = net.track_pos_at(br, r.key, s_br);
        let gap = (mx - bx).hypot(my - by) / net.k_at(my);
        assert!(gap < 1e-3, "branch {br} end {w} slot {slot} gap {gap} m");
    }
}

#[test]
fn t6478_branch_off_single_past_closed_curve_keeps_placed_rails() {
    use super::tests::offset_tests::{assert_rails_kept, assert_rails_unchanged, snapshot_rails};
    // One long double with one track deleted past the station, so the double-to-single joint is one to one as at Nisu.
    let setup = || {
        let mut a = api();
        assert_eq!(a.add_route(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2080.0, 0.0, 0.0], &[], 2, false), 0, "{}", a.issues());
        let e = a.route_pieces[0];
        assert_eq!(a.add_station_as(3, e, 900.0, 0.0, 200, "Mid".into(), TEMPLATE_ISLAND, 2, 900.0, 0.0), 0, "{}", a.issues());
        let st = a.last_stations()[0];
        assert_eq!(a.delete_track_parts(&[e], &[0], &[1]), 0, "delete one track past station: {}", a.issues());
        let far = (0..a.w.net.edge_count() as u32)
            .find(|&p| a.w.net.edge_ok(p) && a.w.net.edge_tracks[p as usize] == 1)
            .expect("single piece past station");
        let far_len = a.w.net.edge_len[far as usize];
        let key = a.w.net.edge_recs[far as usize].recs()[0].key;
        let stored = a.w.net.stored_spread(st).to_vec();
        let p = stored.iter().find(|p| p.piece == far && p.key == key).expect("stored push on remaining single");
        let curve_end = p.s[1] + p.l[1];
        assert!(p.l[1] > 1.0 && curve_end > 20.0 && curve_end < far_len - 50.0,
            "stored curve must close on remaining single: {p:?}, len={far_len}");
        assert!(a.w.net.spread_push_at(far, key, curve_end + 1.0, &[]).abs() < 1e-6);
        assert_branch_joined(&a, far);
        (a, far, st, curve_end)
    };

    let (_, _, _, curve_end) = setup();
    let spots = [
        ("mid-curve", curve_end * 0.5),
        ("just-before-close", curve_end - 5.0),
        ("within-20m-past-close", curve_end + 10.0),
        ("beyond", curve_end + 40.0),
    ];

    for (name, dist) in spots {
        for tracks in [1u8, 2u8] {
            let (mut a, far, st, _) = setup();
            let j = a.w.net.edge_a[far as usize];
            let x = a.w.net.node_x[j as usize] + dist;
            let snap = snapshot_rails(&a.w.net, 2.0);
            let before_pushes = a.w.net.stored_spread(st).to_vec();
            let label = format!("{name} {tracks}-track");
            let branch = [2.0, far as f64, x, 0.0, 0.0, 0.0, 0.0, x + 300.0, 100.0, 0.0];

            let _ = a.preview_route(&branch, &[], tracks, false);
            assert!(a.issues().is_empty(), "{label} preview: {}", a.issues());
            assert_rails_unchanged(&format!("{label} preview"), &a.w.net, &snap, 1.0);

            assert_eq!(a.add_route(&branch, &[], tracks, false), 0, "{label} edit: {}", a.issues());
            let br = a.route_pieces[0];
            let st_half = a.w.net.node_ports[j as usize].ends().iter().map(|&c| c >> 1)
                .find(|&p| a.w.net.edge_tracks[p as usize] == 1).unwrap();
            assert_branch_joined(&a, st_half);
            assert_branch_joined(&a, br);
            assert_rails_kept(&label, &a.w.net, &snap, 1.0);

            // Stored pushes on placed track (all pieces other than the new branch) must be unchanged
            // aside from the split of `far` which preserves push_at everywhere.
            let after_pushes = a.w.net.stored_spread(st);
            for p in &before_pushes {
                if p.piece != far {
                    assert!(after_pushes.contains(p), "{label} changed push on placed piece {}: before={p:?} after={after_pushes:?}", p.piece);
                }
            }

            // Shorten, lengthen, remove, undo: both the double-to-single joint and the branch stay joined.
            assert_eq!(a.set_station_props(st, 180, "Mid".into()), 0, "{label} shorten: {}", a.issues());
            assert_branch_joined(&a, st_half);
            assert_branch_joined(&a, br);
            assert_eq!(a.set_station_props(st, 200, "Mid".into()), 0, "{label} lengthen: {}", a.issues());
            assert_branch_joined(&a, st_half);
            assert_branch_joined(&a, br);
            assert_eq!(a.remove_station(st), 0, "{label} remove: {}", a.issues());
            assert_branch_joined(&a, st_half);
            assert_branch_joined(&a, br);
            assert_eq!(a.undo(), 0, "{label} undo remove: {}", a.issues());
            assert_branch_joined(&a, st_half);
            assert_branch_joined(&a, br);
            assert_eq!(a.undo(), 0, "{label} undo lengthen: {}", a.issues());
            assert_branch_joined(&a, st_half);
            assert_branch_joined(&a, br);
            assert_eq!(a.undo(), 0, "{label} undo shorten: {}", a.issues());
            assert_branch_joined(&a, st_half);
            assert_branch_joined(&a, br);
        }
    }

    // Two doubles with both tracks merging into one single carries cancelling +3/-3 pushes:
    // a 1-track branch must carry both pushes so it stays joined on the unpushed rail.
    let (mut a, e1, j, st) = island_across_joint();
    let far = a.w.net.node_ports[j as usize].ends().iter().map(|&c| c >> 1).find(|&p| p != e1).unwrap();
    assert_eq!(a.delete_tracks(&[far], &[0]), 0, "{}", a.issues());
    assert_eq!(a.set_station_props(st, 200, "Mid".into()), 0, "{}", a.issues());
    let x = a.w.net.node_x[j as usize] + 30.0;
    let snap = snapshot_rails(&a.w.net, 2.0);
    let branch = [2.0, far as f64, x, 0.0, 0.0, 0.0, 0.0, x + 300.0, 100.0, 0.0];
    assert_eq!(a.add_route(&branch, &[], 1, false), 0, "cancelling pushes branch: {}", a.issues());
    let br = a.route_pieces[0];
    assert_branch_joined(&a, br);
    assert_rails_kept("cancelling pushes branch", &a.w.net, &snap, 1.0);
}

#[test]
fn t6478_branch_off_held_single_loose_and_onto_track() {
    use super::tests::offset_tests::{assert_rails_kept, snapshot_rails};
    let setup = || {
        let mut a = api();
        assert_eq!(a.add_route(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 400.0, 0.0, 0.0], &[], 2, false), 0, "{}", a.issues());
        let e1 = a.route_pieces[0];
        let j = a.w.net.edge_b[e1 as usize];
        let (jx, jy) = (a.w.net.node_x[j as usize], a.w.net.node_y[j as usize]);
        let k0 = a.w.net.edge_recs[e1 as usize].recs()[0].key;
        let e1_len = a.w.net.edge_len[e1 as usize];
        a.set_route_pick(&[e1 as f64, k0 as f64, e1_len, -1.0, -1.0, -1.0, f64::NAN, -1.0]);
        assert_eq!(a.add_route(&[1.0, j as f64, jx, jy, 0.0, 0.0, 0.0, jx + 300.0, jy, 0.0], &[], 1, false), 0, "{}", a.issues());
        let single = a.route_pieces[0];
        assert_eq!(a.add_station_as(3, e1, 280.0, 0.0, 200, "St".into(), TEMPLATE_ISLAND, 2, 280.0, 0.0), 0, "{}", a.issues());
        let st = a.last_stations()[0];
        let skey = a.w.net.edge_recs[single as usize].recs()[0].key;
        let slen = a.w.net.edge_len[single as usize];
        assert!(a.w.net.spread_push_at(single, skey, slen, &[]).abs() > 1.0, "single must be held to its loose end");
        (a, single, st)
    };

    // 1. Branch 1 and 2 tracks to open ground: ends within 1 cm of the click.
    for tracks in [1u8, 2u8] {
        let (mut a, single, st) = setup();
        let snap = snapshot_rails(&a.w.net, 2.0);
        let (tx, ty) = (850.0, 100.0);
        let branch = [2.0, single as f64, 520.0, 0.0, 0.0, 0.0, 0.0, tx, ty, 0.0];
        assert_eq!(a.add_route(&branch, &[], tracks, false), 0, "held open {tracks}-track: {}", a.issues());
        let br = a.route_pieces[0];
        assert_branch_joined(&a, br);
        assert_rails_kept(&format!("held open {tracks}-track"), &a.w.net, &snap, 1.0);
        let br_len = a.w.net.edge_len[br as usize];
        let recs = a.w.net.edge_recs[br as usize].recs();
        let (mut sx, mut sy) = (0.0, 0.0);
        for r in recs {
            let (rx, ry, _) = a.w.net.track_pos_at(br, r.key, br_len);
            sx += rx;
            sy += ry;
        }
        let n = recs.len() as f64;
        let err = (sx / n - tx).hypot(sy / n - ty) / a.w.net.k_at(ty);
        assert!(err < 0.01, "held open {tracks}-track end err {err:.4} m from click");

        assert_eq!(a.set_station_props(st, 220, "St".into()), 0, "{}", a.issues());
        assert_branch_joined(&a, br);
        assert_eq!(a.remove_station(st), 0, "{}", a.issues());
        assert_branch_joined(&a, br);
        assert_eq!(a.undo(), 0, "{}", a.issues());
        assert_branch_joined(&a, br);
    }

    // 2. Branch onto a placed single 40 m aside (including one short enough that the curve can't finish).
    for (label, dx) in [("normal-onto-track", 140.0), ("short-onto-track", 50.0)] {
        let (mut a, single, st) = setup();
        let k = a.w.net.k_at(0.0);
        let target_y = 40.0 * k;
        assert_eq!(a.add_route(&[0.0, 0.0, 400.0, target_y, 0.0, 0.0, 0.0, 1000.0, target_y, 0.0], &[], 1, false), 0, "{}", a.issues());
        let target = a.route_pieces[0];
        let snap = snapshot_rails(&a.w.net, 2.0);
        let branch = [2.0, single as f64, 520.0, 0.0, 0.0, 2.0, target as f64, 520.0 + dx, target_y, 0.0];
        assert_eq!(a.add_route(&branch, &[], 1, false), 0, "{label}: {}", a.issues());
        let br = a.route_pieces[0];
        assert_branch_end_joined(&a, br, 0);
        assert_branch_end_joined(&a, br, 1);
        assert_rails_kept(label, &a.w.net, &snap, 1.0);

        assert_eq!(a.set_station_props(st, 220, "St".into()), 0, "{label} lengthen: {}", a.issues());
        assert_branch_end_joined(&a, br, 0);
        assert_branch_end_joined(&a, br, 1);
        assert_eq!(a.remove_station(st), 0, "{label} remove: {}", a.issues());
        assert_branch_end_joined(&a, br, 0);
        assert_branch_end_joined(&a, br, 1);
        assert_eq!(a.undo(), 0, "{label} undo: {}", a.issues());
        assert_branch_end_joined(&a, br, 0);
        assert_branch_end_joined(&a, br, 1);
    }
}

#[test]
fn t6501_extending_from_station_keeps_placed_track() {
    use super::tests::offset_tests::{assert_rails_kept, assert_rails_unchanged, snapshot_rails};
    for tail in [10.0f64, 40.0, 100.0, 300.0] {
        for tracks in [1u8, 2u8] {
            for bent in [false, true] {
                for rev in [false, true] {
                    let label = format!("tail={tail} tracks={tracks} bent={bent} rev={rev}");
                    let mut a = api();
                    let len = 400.0 + tail;
                    assert_eq!(a.add_route(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, len, 0.0, 0.0], &[], 2, false), 0, "{label}: {}", a.issues());
                    let e1 = a.route_pieces[0];
                    // Platform 200 m centered at 300 -> spans 200..400, leaving `tail` m before loose end.
                    assert_eq!(a.add_station_as(3, e1, 300.0, 0.0, 200, "St".into(), TEMPLATE_ISLAND, 2, 300.0, 0.0), 0, "{label}: {}", a.issues());
                    let st = a.last_stations()[0];
                    let before_pushes = a.w.net.stored_spread(st).to_vec();
                    let snap = snapshot_rails(&a.w.net, 2.0);
                    let jb = a.w.net.edge_b[e1 as usize];
                    let (jx, jy) = (a.w.net.node_x[jb as usize], a.w.net.node_y[jb as usize]);
                    let (tx, ty) = (jx + 600.0, if bent { jy + 120.0 } else { jy });
                    let set_pick = |a: &mut TrackApi| {
                        if tracks == 1 {
                            let k0 = a.w.net.edge_recs[e1 as usize].recs()[0].key;
                            let e1_len = a.w.net.edge_len[e1 as usize];
                            if rev {
                                a.set_route_pick(&[-1.0, -1.0, f64::NAN, -1.0, e1 as f64, k0 as f64, e1_len, -1.0]);
                            } else {
                                a.set_route_pick(&[e1 as f64, k0 as f64, e1_len, -1.0, -1.0, -1.0, f64::NAN, -1.0]);
                            }
                        }
                    };
                    let ext = if rev {
                        [0.0, 0.0, tx, ty, 0.0, 1.0, jb as f64, jx, jy, 0.0]
                    } else {
                        [1.0, jb as f64, jx, jy, 0.0, 0.0, 0.0, tx, ty, 0.0]
                    };
                    set_pick(&mut a);
                    let _ = a.preview_route(&ext, &[], tracks, false);
                    assert!(a.issues().is_empty(), "{label} preview: {}", a.issues());
                    assert_rails_unchanged(&format!("{label} preview"), &a.w.net, &snap, 1.0);
                    set_pick(&mut a);
                    assert_eq!(a.add_route(&ext, &[], tracks, false), 0, "{label} edit: {}", a.issues());
                    let new_e = a.route_pieces[0];
                    let kept_pushes: Vec<_> = a.w.net.stored_spread(st).iter().filter(|p| p.piece == e1).copied().collect();
                    assert_eq!(kept_pushes, before_pushes, "{label}: stored pushes on placed piece changed");
                    assert_rails_kept(&label, &a.w.net, &snap, 1.0);
                    assert_branch_end_joined(&a, new_e, rev as usize);

                    // Resize (shorten when tail==10 & tracks==1 so platform stays clear of the 2->1 joint), remove, undo: still joined.
                    let new_len = if tail <= 10.0 && tracks == 1 { 180 } else { 220 };
                    assert_eq!(a.set_station_props(st, new_len, "St".into()), 0, "{label} resize: {}", a.issues());
                    assert_branch_end_joined(&a, new_e, rev as usize);
                    assert_eq!(a.remove_station(st), 0, "{label} remove: {}", a.issues());
                    assert_branch_end_joined(&a, new_e, rev as usize);
                    assert_eq!(a.undo(), 0, "{label} undo: {}", a.issues());
                    assert_branch_end_joined(&a, new_e, rev as usize);
                }
            }
        }
    }

    // Ramp case: extend a station's loose end (tracks still spread) straight and one level up (>= 120 m).
    let mut a = api();
    assert_eq!(a.add_route(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 410.0, 0.0, 0.0], &[], 2, false), 0, "{}", a.issues());
    let e1 = a.route_pieces[0];
    assert_eq!(a.add_station_as(3, e1, 300.0, 0.0, 200, "St".into(), TEMPLATE_ISLAND, 2, 300.0, 0.0), 0, "{}", a.issues());
    let st = a.last_stations()[0];
    let before_pushes = a.w.net.stored_spread(st).to_vec();
    let snap = snapshot_rails(&a.w.net, 2.0);
    let jb = a.w.net.edge_b[e1 as usize];
    let (jx, jy) = (a.w.net.node_x[jb as usize], a.w.net.node_y[jb as usize]);
    let ramp = [1.0, jb as f64, jx, jy, 0.0, 0.0, 0.0, jx + 300.0, jy, 1.0];
    let _ = a.preview_route(&ramp, &[], 2, false);
    assert!(a.issues().is_empty(), "ramp preview: {}", a.issues());
    assert_rails_unchanged("ramp preview", &a.w.net, &snap, 1.0);
    assert_eq!(a.add_route(&ramp, &[], 2, false), 0, "ramp edit: {}", a.issues());
    let new_e = a.route_pieces[0];
    let kept_pushes: Vec<_> = a.w.net.stored_spread(st).iter().filter(|p| p.piece == e1).copied().collect();
    assert_eq!(kept_pushes, before_pushes, "ramp: stored pushes on placed piece changed");
    assert_rails_kept("ramp", &a.w.net, &snap, 1.0);
    assert_branch_joined(&a, new_e);
}

#[test]
fn t6501_extending_in_short_pieces_matches_one_stroke() {
    let build = || {
        let mut a = api();
        assert_eq!(a.add_route(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 410.0, 0.0, 0.0], &[], 2, false), 0, "{}", a.issues());
        let e1 = a.route_pieces[0];
        assert_eq!(a.add_station_as(3, e1, 300.0, 0.0, 200, "St".into(), TEMPLATE_ISLAND, 2, 300.0, 0.0), 0, "{}", a.issues());
        let st = a.last_stations()[0];
        (a, e1, st)
    };
    let (mut one, e1_one, _) = build();
    let jb1 = one.w.net.edge_b[e1_one as usize];
    let (jx, jy) = (one.w.net.node_x[jb1 as usize], one.w.net.node_y[jb1 as usize]);
    assert_eq!(one.add_route(&[1.0, jb1 as f64, jx, jy, 0.0, 0.0, 0.0, jx + 600.0, jy, 0.0], &[], 2, false), 0, "{}", one.issues());
    let ext_one = one.route_pieces[0];

    let (mut two, e1_two, st_two) = build();
    let jb2 = two.w.net.edge_b[e1_two as usize];
    assert_eq!(two.add_route(&[1.0, jb2 as f64, jx, jy, 0.0, 0.0, 0.0, jx + 80.0, jy, 0.0], &[], 2, false), 0, "{}", two.issues());
    let ext_a = two.route_pieces[0];
    let jm = two.w.net.edge_b[ext_a as usize];
    let (mx, my) = (two.w.net.node_x[jm as usize], two.w.net.node_y[jm as usize]);
    assert_eq!(two.add_route(&[1.0, jm as f64, mx, my, 0.0, 0.0, 0.0, jx + 600.0, jy, 0.0], &[], 2, false), 0, "{}", two.issues());
    let ext_b = two.route_pieces[0];

    for slot in 0..2 {
        let k_one = one.w.net.edge_recs[ext_one as usize].recs()[slot].key;
        let k_a = two.w.net.edge_recs[ext_a as usize].recs()[slot].key;
        let k_b = two.w.net.edge_recs[ext_b as usize].recs()[slot].key;
        let len_a = two.w.net.edge_len[ext_a as usize];
        for i in 0..=300 {
            let s = (i as f64) * 2.0;
            let (ox, oy, _) = one.w.net.track_pos_at(ext_one, k_one, s.min(one.w.net.edge_len[ext_one as usize]));
            let (tx, ty, _) = if s <= len_a {
                two.w.net.track_pos_at(ext_a, k_a, s)
            } else {
                two.w.net.track_pos_at(ext_b, k_b, (s - len_a).min(two.w.net.edge_len[ext_b as usize]))
            };
            let d = (tx - ox).hypot(ty - oy) / one.w.net.k_at(oy);
            assert!(d < 1e-3, "slot {slot} at s={s}: diff {d:.6} m");
        }
    }
    assert_eq!(two.set_station_props(st_two, 220, "St".into()), 0, "{}", two.issues());
    assert_branch_joined(&two, ext_a);
    assert_branch_joined(&two, ext_b);
    assert_eq!(two.remove_station(st_two), 0, "{}", two.issues());
    assert_branch_joined(&two, ext_a);
    assert_branch_joined(&two, ext_b);
    assert_eq!(two.undo(), 0, "{}", two.issues());
    assert_branch_joined(&two, ext_a);
    assert_branch_joined(&two, ext_b);
}

#[test]
fn t6501_a_single_between_two_stations_is_pushed_once() {
    use super::tests::offset_tests::{assert_rails_kept, assert_rails_unchanged, snapshot_rails};
    let setup_pair = |x_b: f64, y_b: f64| {
        let mut a = api();
        // A: double 0..400, island at 280, single off north track 400..700
        assert_eq!(a.add_route(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 400.0, 0.0, 0.0], &[], 2, false), 0, "{}", a.issues());
        let e_a = a.route_pieces[0];
        let ja = a.w.net.edge_b[e_a as usize];
        let k0_a = a.w.net.edge_recs[e_a as usize].recs()[0].key;
        let len_a = a.w.net.edge_len[e_a as usize];
        a.set_route_pick(&[e_a as f64, k0_a as f64, len_a, -1.0, -1.0, -1.0, f64::NAN, -1.0]);
        assert_eq!(a.add_route(&[1.0, ja as f64, a.w.net.node_x[ja as usize], a.w.net.node_y[ja as usize], 0.0, 0.0, 0.0, 700.0, 0.0, 0.0], &[], 1, false), 0, "{}", a.issues());
        let s_a = a.route_pieces[0];
        assert_eq!(a.add_station_as(3, e_a, 280.0, 0.0, 200, "A".into(), TEMPLATE_ISLAND, 2, 280.0, 0.0), 0, "{}", a.issues());
        let st_a = a.last_stations()[0];

        // B: mirror image at (x_b, y_b) going west, single off north track (slot 1 of west-bound double)
        assert_eq!(a.add_route(&[0.0, 0.0, x_b, y_b, 0.0, 0.0, 0.0, x_b - 400.0, y_b, 0.0], &[], 2, false), 0, "{}", a.issues());
        let e_b = a.route_pieces[0];
        let jb = a.w.net.edge_b[e_b as usize];
        let k1_b = a.w.net.edge_recs[e_b as usize].recs()[1].key;
        let len_b = a.w.net.edge_len[e_b as usize];
        a.set_route_pick(&[e_b as f64, k1_b as f64, len_b, -1.0, -1.0, -1.0, f64::NAN, -1.0]);
        assert_eq!(a.add_route(&[1.0, jb as f64, a.w.net.node_x[jb as usize], a.w.net.node_y[jb as usize], 0.0, 0.0, 0.0, x_b - 700.0, y_b, 0.0], &[], 1, false), 0, "{}", a.issues());
        let s_b = a.route_pieces[0];
        assert_eq!(a.add_station_as(3, e_b, x_b - 280.0, y_b, 200, "B".into(), TEMPLATE_ISLAND, 2, 280.0, 0.0), 0, "{}", a.issues());

        let ka = a.w.net.edge_recs[s_a as usize].recs()[0].key;
        let kb = a.w.net.edge_recs[s_b as usize].recs()[0].key;
        let pa = a.w.net.spread_push_at(s_a, ka, a.w.net.edge_len[s_a as usize], &[]);
        let pb = a.w.net.spread_push_at(s_b, kb, a.w.net.edge_len[s_b as usize], &[]);
        assert!(pa > 1.0 && pb < -1.0, "both singles must be pushed > 1 m to the north: pa={pa} pb={pb}");
        (a, s_a, s_b, st_a)
    };

    let check_max_push = |a: &TrackApi, pieces: &[u32], label: &str| {
        for &p in pieces {
            let len = a.w.net.edge_len[p as usize];
            for r in a.w.net.edge_recs[p as usize].recs() {
                let mut s = 0.0;
                while s <= len {
                    let push = a.w.net.spread_push_at(p, r.key, s, &[]).abs();
                    assert!(push <= 3.001, "{label} piece {p} key {} at s={s:.1}: push={push:.4} > 3.001", r.key);
                    s += 5.0;
                }
            }
        }
    };

    let check_smooth = |a: &TrackApi, pieces: &[u32], label: &str| {
        for &p in pieces {
            let len = a.w.net.edge_len[p as usize];
            for r in a.w.net.edge_recs[p as usize].recs() {
                let mut prev = a.w.net.track_off_at(p, r.key, 0.0);
                let mut s = 2.0;
                while s <= len {
                    let cur = a.w.net.track_off_at(p, r.key, s);
                    assert!((cur - prev).abs() < 0.5, "{label} piece {p} key {} jump at s={s:.1}: {prev:.3} -> {cur:.3}", r.key);
                    prev = cur;
                    s += 2.0;
                }
                let end = a.w.net.track_off_at(p, r.key, len);
                assert!((end - prev).abs() < 0.5, "{label} piece {p} key {} jump at end: {prev:.3} -> {end:.3}", r.key);
            }
        }
    };

    // 1. Mid-single to mid-single (1 and 2 tracks), ghost, edit, and after lengthening A by 20 m.
    for tracks in [1u8, 2u8] {
        let label = format!("mid-to-mid {tracks}t");
        let (mut a, s_a, s_b, st_a) = setup_pair(2400.0, 100.0);
        let snap = snapshot_rails(&a.w.net, 2.0);
        let stroke = [2.0, s_a as f64, 520.0, 0.0, 0.0, 2.0, s_b as f64, 1880.0, 100.0, 0.0];
        let _ = a.preview_route(&stroke, &[], tracks, false);
        assert!(a.issues().is_empty(), "{label} preview: {}", a.issues());
        assert_rails_unchanged(&format!("{label} preview"), &a.w.net, &snap, 1.0);
        assert_eq!(a.add_route(&stroke, &[], tracks, false), 0, "{label} edit: {}", a.issues());
        let pieces = a.route_pieces.clone();
        check_max_push(&a, &pieces, &label);
        check_smooth(&a, &pieces, &label);
        assert_rails_kept(&label, &a.w.net, &snap, 1.0);
        assert_branch_end_joined(&a, *pieces.first().unwrap(), 0);
        assert_branch_end_joined(&a, *pieces.last().unwrap(), 1);

        assert_eq!(a.set_station_props(st_a, 220, "A".into()), 0, "{label} lengthen: {}", a.issues());
        check_max_push(&a, &pieces, &format!("{label} lengthened"));
        check_smooth(&a, &pieces, &format!("{label} lengthened"));
        assert_branch_end_joined(&a, *pieces.first().unwrap(), 0);
        assert_branch_end_joined(&a, *pieces.last().unwrap(), 1);
        assert_eq!(a.remove_station(st_a), 0, "{label} remove: {}", a.issues());
        check_smooth(&a, &pieces, &format!("{label} removed"));
        assert_branch_end_joined(&a, *pieces.first().unwrap(), 0);
        assert_branch_end_joined(&a, *pieces.last().unwrap(), 1);
        assert_eq!(a.undo(), 0, "{label} undo: {}", a.issues());
        check_smooth(&a, &pieces, &format!("{label} undone"));
        assert_branch_end_joined(&a, *pieces.first().unwrap(), 0);
        assert_branch_end_joined(&a, *pieces.last().unwrap(), 1);
    }

    // 2. Loose end to loose end at 60, 100, 200, and 1,000 m apart: straight, full speed, max push <= 3.001 m.
    for gap in [60.0f64, 100.0, 200.0, 1000.0] {
        let label = format!("loose-to-loose gap={gap}");
        let (mut a, s_a, s_b, st_a) = setup_pair(1400.0 + gap, 0.0);
        let snap = snapshot_rails(&a.w.net, 2.0);
        let na = a.w.net.edge_b[s_a as usize];
        let nb = a.w.net.edge_b[s_b as usize];
        let stroke = [
            1.0, na as f64, a.w.net.node_x[na as usize], a.w.net.node_y[na as usize], 0.0,
            1.0, nb as f64, a.w.net.node_x[nb as usize], a.w.net.node_y[nb as usize], 0.0,
        ];
        assert_eq!(a.add_route(&stroke, &[], 1, false), 0, "{label}: {}", a.issues());
        let mid = a.route_pieces[0];
        check_max_push(&a, &[mid], &label);
        check_smooth(&a, &[mid], &label);
        assert_rails_kept(&label, &a.w.net, &snap, 1.0);
        assert_branch_end_joined(&a, mid, 0);
        assert_branch_end_joined(&a, mid, 1);
        let cap = a.w.net.v_cap(mid);
        let key = a.w.net.edge_recs[mid as usize].recs()[0].key;
        assert_eq!(a.w.net.track_limits(mid, key, cap), a.w.net.edge_limits(mid, cap), "{label}: added spread speed limit");
        assert_eq!(a.set_station_props(st_a, 220, "A".into()), 0, "{label} lengthen: {}", a.issues());
        check_max_push(&a, &[mid], &format!("{label} lengthened"));
        check_smooth(&a, &[mid], &format!("{label} lengthened"));
    }
}

#[test]
fn t6501_extending_into_platform_just_past_loose_end_is_laid() {
    let mut a = api();
    assert_eq!(a.add_route(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 410.0, 0.0, 0.0], &[], 2, false), 0, "{}", a.issues());
    let e1 = a.route_pieces[0];
    assert_eq!(a.add_station_as(3, e1, 300.0, 0.0, 200, "A".into(), TEMPLATE_ISLAND, 2, 300.0, 0.0), 0, "{}", a.issues());
    let st_a = a.last_stations()[0];
    assert_eq!(a.add_route(&[0.0, 0.0, 450.0, 0.0, 0.0, 0.0, 0.0, 850.0, 0.0, 0.0], &[], 2, false), 0, "{}", a.issues());
    let e2 = a.route_pieces[0];
    assert_eq!(a.add_station_as(3, e2, 560.0, 0.0, 200, "B".into(), TEMPLATE_SIDE, 2, 560.0, 0.0), 0, "{}", a.issues());
    let n1 = a.w.net.edge_b[e1 as usize];
    let n2 = a.w.net.edge_a[e2 as usize];
    let ext = [
        1.0, n1 as f64, a.w.net.node_x[n1 as usize], a.w.net.node_y[n1 as usize], 0.0,
        1.0, n2 as f64, a.w.net.node_x[n2 as usize], a.w.net.node_y[n2 as usize], 0.0,
    ];
    let _ = a.preview_route(&ext, &[], 2, false);
    assert!(a.issues().is_empty(), "preview refused: {}", a.issues());
    assert_eq!(a.add_route(&ext, &[], 2, false), 0, "edit refused: {}", a.issues());
    let bridge = a.route_pieces[0];
    assert_branch_end_joined(&a, bridge, 0);
    assert_branch_end_joined(&a, bridge, 1);
    assert_eq!(a.remove_station(st_a), 0, "{}", a.issues());
    assert_branch_end_joined(&a, bridge, 0);
    assert_eq!(a.undo(), 0, "{}", a.issues());
    assert_branch_end_joined(&a, bridge, 0);
}

#[test]
fn t6501_full_width_even_bundle_closes_and_ends_on_click() {
    let mut a = api();
    let k = a.w.net.k_at(0.0);
    // Two parallel doubles 12 m apart, faced cluster pushes the north double's two tracks evenly (+1 m).
    assert_eq!(a.add_route(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1000.0, 0.0, 0.0], &[], 2, false), 0, "{}", a.issues());
    let e_south = a.route_pieces[0];
    assert_eq!(a.add_route(&[0.0, 0.0, 0.0, 12.0 * k, 0.0, 0.0, 0.0, 430.0, 12.0 * k, 0.0], &[], 2, false), 0, "{}", a.issues());
    let e_north = a.route_pieces[0];
    assert_eq!(a.add_station_as(3, e_south, 300.0, 0.0, 200, "S".into(), TEMPLATE_SIDE, 2, 300.0, 0.0), 0, "{}", a.issues());
    assert_eq!(a.add_station_as(3, e_north, 300.0, 12.0 * k, 200, "N".into(), TEMPLATE_SIDE, 2, 300.0, 14.0 * k), 0, "{}", a.issues());
    let st_n = a.last_stations()[0];
    let kn0 = a.w.net.edge_recs[e_north as usize].recs()[0].key;
    let kn1 = a.w.net.edge_recs[e_north as usize].recs()[1].key;
    let len_n = a.w.net.edge_len[e_north as usize];
    let p0 = a.w.net.spread_push_at(e_north, kn0, len_n, &[]);
    let p1 = a.w.net.spread_push_at(e_north, kn1, len_n, &[]);
    assert!(p0.abs() > 0.5 && (p0 - p1).abs() < 1e-3, "north double must be pushed evenly: p0={p0} p1={p1}");

    let jb = a.w.net.edge_b[e_north as usize];
    let (jx, jy) = (a.w.net.node_x[jb as usize], a.w.net.node_y[jb as usize]);
    let (tx, ty) = (jx + 400.0, jy);
    assert_eq!(a.add_route(&[1.0, jb as f64, jx, jy, 0.0, 0.0, 0.0, tx, ty, 0.0], &[], 2, false), 0, "{}", a.issues());
    let ext = a.route_pieces[0];
    assert_branch_joined(&a, ext);
    let ext_len = a.w.net.edge_len[ext as usize];
    let mid_end = |a: &TrackApi| {
        let recs = a.w.net.edge_recs[ext as usize].recs();
        let (mut sx, mut sy) = (0.0, 0.0);
        for r in recs {
            let (rx, ry, _) = a.w.net.track_pos_at(ext, r.key, ext_len);
            sx += rx;
            sy += ry;
        }
        (sx / recs.len() as f64, sy / recs.len() as f64)
    };
    let (ex0, ey0) = mid_end(&a);
    let err = (ex0 - tx).hypot(ey0 - ty) / a.w.net.k_at(ty);
    assert!(err < 0.01, "full-width even extension missed click by {err:.4} m");

    assert_eq!(a.set_station_props(st_n, 220, "N".into()), 0, "{}", a.issues());
    let (ex1, ey1) = mid_end(&a);
    let moved = (ex1 - ex0).hypot(ey1 - ey0) / a.w.net.k_at(ey0);
    assert!(moved < 1e-3, "lengthening station moved full-width extension far end by {moved:.4} m");
}

#[test]
fn t6501_even_pair_to_uneven_pair_keeps_track_spacing() {
    // 600 m double from left pair of a Side quad (pushes 3, 3) to left pair of an Island quad (6, 0).
    let (mut a, e_side, j_side, st_side, len_side, keys_side) = quad_end(TEMPLATE_SIDE);
    let (sx, sy) = (a.w.net.node_x[j_side as usize], a.w.net.node_y[j_side as usize]);
    let (sx0, sy0, _) = a.w.net.track_pos_at(e_side, keys_side[0], len_side);
    let (sx1, sy1, _) = a.w.net.track_pos_at(e_side, keys_side[1], len_side);

    // Island quad facing west, its loose end 600 m east of j_side.
    let far_x = sx + 600.0;
    assert_eq!(a.add_route(&[0.0, 0.0, far_x + 1040.0, sy, 0.0, 0.0, 0.0, far_x, sy, 0.0], &[], 4, false), 0, "{}", a.issues());
    let e_isl = a.route_pieces[0];
    let j_isl = a.w.net.edge_b[e_isl as usize];
    assert_eq!(a.add_station_as(3, e_isl, far_x + 140.0, sy, 200, "Isl".into(), TEMPLATE_ISLAND, 4, far_x + 140.0, sy), 0, "{}", a.issues());
    let len_isl = a.w.net.edge_len[e_isl as usize];
    // West-bound quad: slots 2 and 3 are the north (left of east-bound) pair.
    let keys_isl: Vec<u8> = a.w.net.edge_recs[e_isl as usize].recs().iter().map(|r| r.key).collect();
    let (ix0, iy0, _) = a.w.net.track_pos_at(e_isl, keys_isl[3], len_isl);
    let (ix1, iy1, _) = a.w.net.track_pos_at(e_isl, keys_isl[2], len_isl);
    let p_isl_outer = a.w.net.spread_push_at(e_isl, keys_isl[3], len_isl, &[]).abs();
    let p_isl_inner = a.w.net.spread_push_at(e_isl, keys_isl[2], len_isl, &[]).abs();
    assert!(p_isl_outer > 5.0 && p_isl_inner < 0.1, "expected (6, 0) on island pair: outer={p_isl_outer} inner={p_isl_inner}");

    a.set_route_join(&[(sx0 + sx1) * 0.5, (sy0 + sy1) * 0.5, (ix0 + ix1) * 0.5, (iy0 + iy1) * 0.5]);
    let stroke = [1.0, j_side as f64, sx, sy, 0.0, 1.0, j_isl as f64, far_x, sy, 0.0];
    assert_eq!(a.add_route(&stroke, &[], 2, false), 0, "{}", a.issues());
    let mid = a.route_pieces[0];
    assert_branch_end_joined(&a, mid, 0);
    assert_branch_end_joined(&a, mid, 1);

    let check_spacing = |a: &TrackApi, label: &str| {
        let net = &a.w.net;
        let len = net.edge_len[mid as usize];
        let recs = net.edge_recs[mid as usize].recs();
        for i in 0..=(len / 5.0) as usize {
            let s = (i as f64 * 5.0).min(len);
            let gap = (net.track_off_at(mid, recs[0].key, s) - net.track_off_at(mid, recs[1].key, s)).abs();
            assert!(gap >= 3.99, "{label} at s={s:.1}: track spacing squeezed to {gap:.3} m");
        }
    };
    check_spacing(&a, "laid");

    // Lengthening the Side quad afterwards must also keep spacing and not refuse.
    assert_eq!(a.set_station_props(st_side, 220, "Mid".into()), 0, "lengthen side quad: {}", a.issues());
    check_spacing(&a, "lengthened");
    assert_branch_end_joined(&a, mid, 0);
    assert_branch_end_joined(&a, mid, 1);
}

#[test]
fn t6501_island_on_held_double_before_parting_is_laid_and_joined() {
    // Side quad's held double (3, 3) parts into two held singles; placing an Island on the double
    // ending 100 m (and 40 m) before the parting must succeed and carry its pushes onto both singles.
    for dist_before_parting in [100.0f64, 40.0] {
        let label = format!("dist={dist_before_parting}");
        let (mut a, e_quad, j_quad, _st_quad, len_q, keys_q) = quad_end(TEMPLATE_SIDE);
        let (qx, qy) = (a.w.net.node_x[j_quad as usize], a.w.net.node_y[j_quad as usize]);
        let (x0, y0, _) = a.w.net.track_pos_at(e_quad, keys_q[0], len_q);
        let (x1, y1, _) = a.w.net.track_pos_at(e_quad, keys_q[1], len_q);
        a.set_route_join(&[(x0 + x1) * 0.5, (y0 + y1) * 0.5, f64::NAN, f64::NAN]);
        assert_eq!(a.add_route(&[1.0, j_quad as f64, qx, qy, 0.0, 0.0, 0.0, qx + 600.0, qy, 0.0], &[], 2, false), 0, "{label}: {}", a.issues());
        let dbl = a.route_pieces[0];
        let j_part = a.w.net.edge_b[dbl as usize];
        let (px, py) = (a.w.net.node_x[j_part as usize], a.w.net.node_y[j_part as usize]);
        let dbl_len = a.w.net.edge_len[dbl as usize];
        let mut singles = vec![];
        for (slot, dy) in [(0usize, 80.0f64), (1usize, -80.0f64)] {
            let k = a.w.net.edge_recs[dbl as usize].recs()[slot].key;
            a.set_route_pick(&[dbl as f64, k as f64, dbl_len, -1.0, -1.0, -1.0, f64::NAN, -1.0]);
            assert_eq!(a.add_route(&[1.0, j_part as f64, px, py, 0.0, 0.0, 0.0, px + 300.0, py + dy, 0.0], &[], 1, false), 0, "{label} single {slot}: {}", a.issues());
            singles.push(a.route_pieces[0]);
        }
        // Place Island (200 m) on `dbl` ending `dist_before_parting` m before `j_part`.
        let mid_s = dbl_len - dist_before_parting - 100.0;
        let k_scale = a.w.net.k_at(py);
        let (mx, my, _) = geom::pos_at(a.w.net.edge_pieces(dbl), mid_s);
        let push_y = a.w.net.spread_push_at(dbl, a.w.net.edge_recs[dbl as usize].recs()[0].key, mid_s, &[]);
        assert_eq!(
            a.add_station_as(3, dbl, mx, my, 200, "Isl".into(), TEMPLATE_ISLAND, 2, mx, my + push_y * k_scale),
            0,
            "{label} place island: {}",
            a.issues()
        );
        let st_isl = a.last_stations()[0];
        for &s_e in &singles {
            assert_branch_joined(&a, s_e);
            assert!(
                a.w.net.stored_spread(st_isl).iter().any(|p| p.piece == s_e),
                "{label}: island spread should continue onto single {s_e}"
            );
        }
    }
}

#[test]
fn t6501_seamed_facing_station_refreshes_when_partner_changes() {
    // A 1,200 m double joins the left pairs of two Side quads A and B (both hold 3 m to 600 m).
    // Placing a 200 m Island C centred 420 m from A refreshes A and must also refresh B so no 3 m jump remains at 600 m.
    let (mut a, e_a, j_a, _st_a, len_a, keys_a) = quad_end(TEMPLATE_SIDE);
    let (ax, ay) = (a.w.net.node_x[j_a as usize], a.w.net.node_y[j_a as usize]);
    let (ax0, ay0, _) = a.w.net.track_pos_at(e_a, keys_a[0], len_a);
    let (ax1, ay1, _) = a.w.net.track_pos_at(e_a, keys_a[1], len_a);

    let bx = ax + 1200.0;
    assert_eq!(a.add_route(&[0.0, 0.0, bx + 1040.0, ay, 0.0, 0.0, 0.0, bx, ay, 0.0], &[], 4, false), 0, "{}", a.issues());
    let e_b = a.route_pieces[0];
    let j_b = a.w.net.edge_b[e_b as usize];
    assert_eq!(a.add_station_as(3, e_b, bx + 140.0, ay, 200, "B".into(), TEMPLATE_SIDE, 4, bx + 140.0, ay), 0, "{}", a.issues());
    let len_b = a.w.net.edge_len[e_b as usize];
    let keys_b: Vec<u8> = a.w.net.edge_recs[e_b as usize].recs().iter().map(|r| r.key).collect();
    let (bx0, by0, _) = a.w.net.track_pos_at(e_b, keys_b[3], len_b);
    let (bx1, by1, _) = a.w.net.track_pos_at(e_b, keys_b[2], len_b);

    a.set_route_join(&[(ax0 + ax1) * 0.5, (ay0 + ay1) * 0.5, (bx0 + bx1) * 0.5, (by0 + by1) * 0.5]);
    assert_eq!(a.add_route(&[1.0, j_a as f64, ax, ay, 0.0, 1.0, j_b as f64, bx, ay, 0.0], &[], 2, false), 0, "{}", a.issues());
    let dbl = a.route_pieces[0];

    let k_scale = a.w.net.k_at(ay);
    let (cx, cy, _) = geom::pos_at(a.w.net.edge_pieces(dbl), 420.0);
    let push_y = a.w.net.spread_push_at(dbl, a.w.net.edge_recs[dbl as usize].recs()[0].key, 420.0, &[]);
    assert_eq!(
        a.add_station_as(3, dbl, cx, cy, 200, "C".into(), TEMPLATE_ISLAND, 2, cx, cy + push_y * k_scale),
        0,
        "place Island C: {}",
        a.issues()
    );
    assert_branch_end_joined(&a, dbl, 0);
    assert_branch_end_joined(&a, dbl, 1);
    let dbl_len = a.w.net.edge_len[dbl as usize];
    for r in a.w.net.edge_recs[dbl as usize].recs() {
        let mut prev = a.w.net.track_off_at(dbl, r.key, 0.0);
        let mut s = 2.0;
        while s <= dbl_len {
            let cur = a.w.net.track_off_at(dbl, r.key, s);
            assert!((cur - prev).abs() < 0.5, "slot key {} jump at s={s:.1}: {prev:.3} -> {cur:.3}", r.key);
            prev = cur;
            s += 2.0;
        }
    }
}

#[test]
fn t6501_push_ahead_without_full_curve_room_never_refuses_or_slows() {
    // Example 1: 600 m double from Side quad B's left pair onto a bare quad's left pair (B's curve ends 20 m before joint).
    // Placing a Side station on the bare quad ending 20 m or 40 m from the joint must succeed at full speed.
    for tail in [20.0f64, 40.0] {
        let (mut a, e_b, j_b, _st_b, len_b, keys_b) = quad_end(TEMPLATE_SIDE);
        let (bx, by) = (a.w.net.node_x[j_b as usize], a.w.net.node_y[j_b as usize]);
        let (bx0, by0, _) = a.w.net.track_pos_at(e_b, keys_b[0], len_b);
        let (bx1, by1, _) = a.w.net.track_pos_at(e_b, keys_b[1], len_b);

        let far_x = bx + 600.0;
        assert_eq!(a.add_route(&[0.0, 0.0, far_x + 1040.0, by, 0.0, 0.0, 0.0, far_x, by, 0.0], &[], 4, false), 0, "tail={tail}: {}", a.issues());
        let bare = a.route_pieces[0];
        let j_bare = a.w.net.edge_b[bare as usize];
        let len_bare = a.w.net.edge_len[bare as usize];
        let keys_bare: Vec<u8> = a.w.net.edge_recs[bare as usize].recs().iter().map(|r| r.key).collect();
        let (fx0, fy0, _) = a.w.net.track_pos_at(bare, keys_bare[3], len_bare);
        let (fx1, fy1, _) = a.w.net.track_pos_at(bare, keys_bare[2], len_bare);

        a.set_route_join(&[(bx0 + bx1) * 0.5, (by0 + by1) * 0.5, (fx0 + fx1) * 0.5, (fy0 + fy1) * 0.5]);
        assert_eq!(a.add_route(&[1.0, j_b as f64, bx, by, 0.0, 1.0, j_bare as f64, far_x, by, 0.0], &[], 2, false), 0, "tail={tail}: {}", a.issues());
        let mid = a.route_pieces[0];

        let st_x = far_x + tail + 100.0;
        assert_eq!(a.add_station_as(3, bare, st_x, by, 200, "Bare".into(), TEMPLATE_SIDE, 4, st_x, by), 0, "tail={tail} place: {}", a.issues());
        let cap = a.w.net.v_cap(bare);
        for &slot in &[2usize, 3usize] {
            let key = a.w.net.edge_recs[bare as usize].recs()[slot].key;
            assert_eq!(a.w.net.track_limits(bare, key, cap), a.w.net.edge_limits(bare, cap), "tail={tail} slot {slot} slowed");
        }
        assert_branch_end_joined(&a, mid, 0);
        assert_branch_end_joined(&a, mid, 1);
    }

    // Example 2: Side quad A's platform ends 40 m before a held double; placing an Island on the double
    // starting 155 m past the joint (its curve starts ~8 m past the joint) must succeed.
    let (mut a, e_a, j_a, _st_a, len_a, keys_a) = quad_end(TEMPLATE_SIDE);
    let (ax, ay) = (a.w.net.node_x[j_a as usize], a.w.net.node_y[j_a as usize]);
    let (ax0, ay0, _) = a.w.net.track_pos_at(e_a, keys_a[0], len_a);
    let (ax1, ay1, _) = a.w.net.track_pos_at(e_a, keys_a[1], len_a);
    a.set_route_join(&[(ax0 + ax1) * 0.5, (ay0 + ay1) * 0.5, f64::NAN, f64::NAN]);
    assert_eq!(a.add_route(&[1.0, j_a as f64, ax, ay, 0.0, 0.0, 0.0, ax + 600.0, ay, 0.0], &[], 2, false), 0, "{}", a.issues());
    let dbl = a.route_pieces[0];
    let k_scale = a.w.net.k_at(ay);
    let mid_s = 155.0 + 100.0; // platform [155..355]
    let (cx, cy, _) = geom::pos_at(a.w.net.edge_pieces(dbl), mid_s);
    let push_y = a.w.net.spread_push_at(dbl, a.w.net.edge_recs[dbl as usize].recs()[0].key, mid_s, &[]);
    assert_eq!(
        a.add_station_as(3, dbl, cx, cy, 200, "Isl".into(), TEMPLATE_ISLAND, 2, cx, cy + push_y * k_scale),
        0,
        "example 2 place Island: {}",
        a.issues()
    );
    assert_branch_joined(&a, dbl);
}

#[test]
fn t6501_even_stop_caps_hold_at_four_full_curves_on_one_long_piece() {
    // Held double is one 5 km piece off a Side quad's left pair, with another station 4 km along.
    // A platform edit on the Side quad must stop the hold at R85's four-curve reach (~610 m), not 4 km.
    let (mut a, e_a, j_a, st_a, len_a, keys_a) = quad_end(TEMPLATE_SIDE);
    let (ax, ay) = (a.w.net.node_x[j_a as usize], a.w.net.node_y[j_a as usize]);
    let (ax0, ay0, _) = a.w.net.track_pos_at(e_a, keys_a[0], len_a);
    let (ax1, ay1, _) = a.w.net.track_pos_at(e_a, keys_a[1], len_a);
    let pair_y = (ay0 + ay1) * 0.5;
    a.set_route_join(&[(ax0 + ax1) * 0.5, pair_y, f64::NAN, f64::NAN]);
    assert_eq!(a.add_route(&[1.0, j_a as f64, ax, ay, 0.0, 0.0, 0.0, ax + 5000.0, pair_y, 0.0], &[], 2, false), 0, "{}", a.issues());
    let long = a.route_pieces[0];
    let k_scale = a.w.net.k_at(ay);
    let (cx, cy, _) = geom::pos_at(a.w.net.edge_pieces(long), 4000.0);
    let push_y = a.w.net.spread_push_at(long, a.w.net.edge_recs[long as usize].recs()[0].key, 4000.0, &[]);
    assert_eq!(
        a.add_station_as(3, long, cx, cy, 200, "Far".into(), TEMPLATE_ISLAND, 2, cx, cy + push_y * k_scale),
        0,
        "place Far: {}",
        a.issues()
    );
    assert_eq!(a.set_station_props(st_a, 220, "Mid".into()), 0, "lengthen A: {}", a.issues());
    let long_pushes_a: Vec<_> = a.w.net.stored_spread(st_a).iter().filter(|p| p.piece == long).copied().collect();
    let max_end = long_pushes_a.iter().map(|p| p.s[1] + p.l[1]).fold(0.0f64, f64::max);
    assert!(max_end < 700.0, "hold ran past R85 four-curve cap: max_end={max_end:.1} m, pushes={long_pushes_a:?}");
    assert_branch_joined(&a, long);
}

#[test]
fn t6554_add_first_row_side_platform_keeps_old_rails() {
    use super::tests::offset_tests::{assert_rails_kept, snapshot_rails};
    for tracks in [4u8, 6u8] {
        for side in [1i32, -1i32] {
            let mut a = api();
            let e = route(&mut a, tracks);
            assert_eq!(place(&mut a, e, 2000.0, TEMPLATE_SIDE, tracks, 0.0), 0, "{}", a.issues());
            let before_bytes = a.save();
            let before_rails = snapshot_rails(&a.w.net, 10.0);
            assert_eq!(a.add_track(&[e], side), 0, "tracks={tracks} side={side}: {}", a.issues());
            assert_rails_kept(&format!("t6554 add tracks={tracks} side={side}"), &a.w.net, &before_rails, 1.0);
            let after_bytes = a.save();

            // New rail must be 10 m out beside the outer side platform.
            let recs = a.w.net.edge_recs[e as usize].recs();
            let (new_slot, adj_slot) = if side == 1 { (0, 1) } else { (recs.len() - 1, recs.len() - 2) };
            let (nk, ak) = (recs[new_slot].key, recs[adj_slot].key);
            let gap = (a.w.net.rail(e, nk).off_at(2000.0) - a.w.net.rail(e, ak).off_at(2000.0)).abs();
            assert!((gap - 10.0).abs() < 0.05, "tracks={tracks} side={side}: gap={gap:.3} m, want 10 m");

            assert_eq!(a.undo(), 0);
            assert_eq!(a.save(), before_bytes, "tracks={tracks} side={side}: undo bytes differ");
            assert_eq!(a.redo(), 0);
            assert_eq!(a.save(), after_bytes, "tracks={tracks} side={side}: redo bytes differ");
        }
    }
}

#[test]
fn t6554_delete_track_at_station_keeps_old_rails_and_pushes() {
    use super::tests::offset_tests::{assert_rails_kept, snapshot_rails};
    for (tracks, tmpl) in [(4u8, TEMPLATE_SIDE), (6u8, TEMPLATE_SIDE), (4u8, TEMPLATE_ISLAND), (6u8, TEMPLATE_ISLAND)] {
        for slot in [0usize, 1, (tracks as usize) - 1] {
            let mut a = api();
            let e = route(&mut a, tracks);
            assert_eq!(place(&mut a, e, 2000.0, tmpl, tracks, 0.0), 0, "{}", a.issues());
            let st = station(&a);
            let del_key = a.w.net.edge_recs[e as usize].recs()[slot].key;
            let before_bytes = a.save();
            let before_rails: Vec<_> = snapshot_rails(&a.w.net, 10.0)
                .into_iter()
                .filter(|&(pe, k, _)| !(pe == e && k == del_key))
                .collect();
            let before_pushes: Vec<_> = a.w.net.stored_spread(st).iter().copied().filter(|p| !(p.piece == e && p.key == del_key)).collect();

            assert_eq!(a.delete_station_track(&[e], &[slot as u8], &[], st), 0, "tracks={tracks} tmpl={tmpl} slot={slot}: {}", a.issues());
            assert_rails_kept(&format!("t6554 del tracks={tracks} tmpl={tmpl} slot={slot}"), &a.w.net, &before_rails, 1.0);
            let after_pushes: Vec<_> = a.w.net.stored_spread(st).to_vec();
            assert_eq!(after_pushes, before_pushes, "tracks={tracks} tmpl={tmpl} slot={slot}: staying pushes changed");
            let after_bytes = a.save();

            assert_eq!(a.undo(), 0);
            assert_eq!(a.save(), before_bytes, "tracks={tracks} tmpl={tmpl} slot={slot}: undo bytes differ");
            assert_eq!(a.redo(), 0);
            assert_eq!(a.save(), after_bytes, "tracks={tracks} tmpl={tmpl} slot={slot}: redo bytes differ");
        }
    }

    // Removing ONLY a platform on a staying track still recomputes the station's spread.
    let mut a = api();
    let e = route(&mut a, 4);
    assert_eq!(place(&mut a, e, 2000.0, TEMPLATE_SIDE, 4, 0.0), 0, "{}", a.issues());
    let st = station(&a);
    let before = a.w.net.stored_spread(st).to_vec();
    let rows = edges_of(&a, st);
    assert_eq!(a.set_platform_edges(st, rows[1].0, 0.0, 0, 0), 0, "{}", a.issues());
    assert_eq!(a.set_platform_edges(st, rows[2].0, 0.0, 0, 0), 0, "{}", a.issues());
    assert_ne!(a.w.net.stored_spread(st), before.as_slice(), "removing platforms on staying tracks must recompute spread");
}

fn middle_gap(template: u8) -> (TrackApi, u32, u32) {
    let mut a = api();
    let e = route(&mut a, 6);
    assert_eq!(place(&mut a, e, 2000.0, template, 6, 0.0), 0, "{}", a.issues());
    let st = station(&a);
    for _ in 0..2 {
        assert_eq!(a.delete_station_track(&[e], &[2], &[], st), 0, "{}", a.issues());
    }
    (a, e, st)
}

#[test]
fn t6578_a_lengthen_keeps_the_gap() {
    use super::tests::offset_tests::{assert_rails_kept, snapshot_rails};
    let (mut a, _, st) = middle_gap(TEMPLATE_ISLAND);
    let before = a.w.net.stored_spread(st).to_vec();
    assert_eq!(before.len(), 4);
    let mut rails = snapshot_rails(&a.w.net, 10.0);
    let k = a.w.net.k_at(0.0);
    for (_, _, points) in &mut rails {
        points.retain(|p| (p[0] - 2000.0).abs() <= 100.0 * k);
        assert!(!points.is_empty());
    }
    assert_eq!(a.set_station_props(st, 220, "S".into()), 0, "{}", a.issues());
    let after = a.w.net.stored_spread(st);
    assert_eq!(before.len(), after.len());
    for p in before {
        let q = after.iter().find(|q| q.key == p.key && q.piece == p.piece).unwrap();
        assert!((q.d - p.d).abs() <= 0.001, "{p:?} -> {q:?}");
        for i in 0..2 {
            assert!((q.l[i] - p.l[i]).abs() <= 0.001, "{p:?} -> {q:?}");
            assert!((q.s[i] - p.s[i] - [-10.0, 10.0][i]).abs() <= 0.001, "{p:?} -> {q:?}");
        }
    }
    assert_rails_kept("lengthen across a gap", &a.w.net, &rails, 1.0);
}

#[test]
fn t6578_a_lengthen_and_back_keeps_the_store() {
    let (mut a, _, st) = middle_gap(TEMPLATE_ISLAND);
    let before = a.w.net.stored_spread(st).to_vec();
    for len in [220, 200] {
        assert_eq!(a.set_station_props(st, len, "S".into()), 0, "{}", a.issues());
    }
    assert_eq!(before, a.w.net.stored_spread(st));
}

#[test]
fn t6578_outer_platform_changes_keep_the_gap() {
    let (mut a, e, st) = middle_gap(TEMPLATE_ISLAND);
    let keys: Vec<_> = a.w.net.edge_recs[e as usize].recs().iter().map(|r| r.key).collect();
    let shifts = |a: &TrackApi| keys.iter().map(|&k| a.w.net.spread_push_at(e, k, 2000.0, &[])).collect::<Vec<_>>();
    let before = shifts(&a);
    // The next track still faces the same strip when the outer platform goes.
    assert_eq!(a.set_platform_edges(st, edges_of(&a, st)[0].0, 0.0, 0, 0), 0, "{}", a.issues());
    let removed = shifts(&a);
    assert_eq!(a.add_station_platform(st, keys[0], 0.0, 0, 1), 0, "{}", a.issues());
    for (d, want) in shifts(&a).iter().zip(before) {
        assert!((d - want).abs() <= 0.001, "{removed:?} -> {d}, expected {want}");
    }
    let side = shifts(&a);
    assert_eq!(a.set_platform_edges(st, edges_of(&a, st)[0].0, 0.0, 1, 1), 0, "{}", a.issues());
    for (d, want) in shifts(&a).iter().zip(side) {
        assert!((d - want).abs() <= 0.001, "{want} -> {d}");
    }
}

#[test]
fn t6578_a_lost_curve_comes_back() {
    use crate::track::world::Op;
    let (mut a, _, st) = middle_gap(TEMPLATE_ISLAND);
    assert!(a.w.sketch(Op::Spread { node: st, pushes: vec![] }, false).is_ok());
    assert!(a.w.net.stored_spread(st).is_empty());
    assert_eq!(a.set_station_props(st, 220, "S".into()), 0, "{}", a.issues());
    let full = a.w.net.compute_station_spread_full(st, false).1.unwrap();
    assert!(!full.is_empty());
    assert_eq!(a.w.net.stored_spread(st), full);
}

#[test]
fn t6578_side_by_side_delete_takes_off_only_its_push() {
    use crate::track::world::Op;
    for (holder, offset, wide) in [(true, false, false), (false, false, false), (true, true, false), (true, false, true)] {
        let mut a = api();
        let (p, q) = if wide {
            let k = a.w.net.k_at(0.0);
            (route(&mut a, 2), t6557_double(&mut a, 0.0, 4000.0, -12.0 * k))
        } else {
            quad(&mut a)
        };
        let y = |e: u32| a.w.net.node_y[a.w.net.edge_a[e as usize] as usize];
        let (top, bottom) = if y(p) > y(q) { (p, q) } else { (q, p) };
        assert_eq!(place_on(&mut a, top, 2000.0, TEMPLATE_SIDE), 0, "{}", a.issues());
        assert_eq!(place_on(&mut a, bottom, 2030.0, TEMPLATE_SIDE), 0, "{}", a.issues());
        let (owner, member) = (station_on(&a, top), station_on(&a, bottom));
        assert_eq!(a.w.net.stored_spread_group(member).0, owner);
        let key = a.w.net.edge_recs[bottom as usize].recs()[1].key;
        if offset {
            let mut pushes = a.w.net.stored_spread(owner).to_vec();
            pushes.iter_mut().find(|p| p.piece == bottom && p.key == key).unwrap().d -= 1.0;
            assert!(a.w.sketch(Op::Spread { node: owner, pushes }, false).is_ok());
        }
        assert_eq!(a.remove_station(if holder { owner } else { member }), 0, "{}", a.issues());
        let pushes = a.w.net.stored_spread(if holder { member } else { owner });
        let (piece, d) = if holder { (top, if wide { 2.0 } else { 6.0 }) } else { (bottom, -6.0) };
        assert_eq!(pushes.iter().filter(|p| p.piece == piece && near(p.d, d)).count(), 2, "{pushes:?}");
        assert_eq!(pushes.len(), 2 + usize::from(offset), "{pushes:?}");
        if offset {
            assert!(pushes.iter().any(|p| p.piece == bottom && p.key == key && near(p.d, -1.0)), "{pushes:?}");
        }
    }
}

#[test]
fn t6578_partial_station_delete_keeps_the_other_node() {
    use crate::track::world::Op;
    let (mut a, e, st) = middle_gap(TEMPLATE_ISLAND);
    let other = t6557_double(&mut a, 0.0, 4000.0, -250.0);
    assert_eq!(place_on(&mut a, other, 2000.0, TEMPLATE_SIDE), 0, "{}", a.issues());
    let stop = station_on(&a, other);
    let before = a.w.net.stored_spread(st).to_vec();
    assert!(!before.is_empty());
    let check_gap = |a: &TrackApi| {
        for p in before.iter().filter(|p| p.piece == e) {
            assert!((a.w.net.spread_push_at(e, p.key, 2000.0, &[]) - p.d).abs() <= 0.001, "{p:?}");
        }
    };
    assert_eq!(a.join_station(stop, st), 0, "{}", a.issues());
    check_gap(&a);
    assert_eq!(a.run(Op::Station { node: stop, data: None }), 0, "{}", a.issues());
    assert_eq!(a.w.net.station_nodes(a.w.net.station_of(st).unwrap()), &[st]);
    check_gap(&a);
}

#[test]
fn t6578_held_quote_after_a_delete() {
    for neighbour in [false, true] {
        let (mut a, e, st, other, slot) = if neighbour {
            let (mut a, e, first, second, _) = seamed_pair();
            assert_eq!(a.delete_pick(&[e], &[2], &[]), 0, "{}", a.issues());
            // Add the strip on the right so the left pair still meets the held station.
            (a, e, first, Some(second), 3)
        } else {
            let (a, e, st) = middle_gap(TEMPLATE_SIDE);
            (a, e, st, None, 0)
        };
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        let key = a.w.net.edge_recs[e as usize].recs()[slot].key;
        let hover = a.w.net.edge_add_price(st, e, key);
        assert!(hover > 0.0);
        assert_eq!(a.set_platform_edges(st, edges_of(&a, st)[slot].0, 0.0, 1, 1), 0, "{}", a.issues());
        assert!(a.w.net.station_planned(st));
        if let Some(other) = other {
            let (_, pushes, seamed) = a.w.net.planned_spread(other);
            pushes.expect("walk to held station");
            assert!(seamed.contains(&st), "{seamed:?}");
        }
        let (all, built) = a.w.net.spread_split(st);
        assert!(near(all - built, hover), "{all} - {built} vs {hover}");
        let neighbour_before = other.map(|n| a.w.net.spread_split(n).1);
        let panel: f64 = a.blueprint_cost_items().chunks_exact(7).map(|row| row[6]).sum();
        let (quote, charge) = paid(&mut a);
        assert!(near(panel, charge), "Build panel {panel} vs {charge}");
        let neighbour_after = other.map(|n| a.w.net.spread_split(n).1);
        assert!(near(hover, quote) && near(quote, charge),
            "{hover} vs {quote} vs {charge}, station {built} -> {} (planned {all}), neighbour {neighbour_before:?} -> {neighbour_after:?}",
            a.w.net.spread_split(st).1);
    }
}

#[test]
fn t6554_platform_edit_after_add_or_middle_delete() {
    for tracks in [4u8, 6u8] {
        let mut a = api();
        let e = route(&mut a, tracks);
        assert_eq!(place(&mut a, e, 2000.0, TEMPLATE_SIDE, tracks, 0.0), 0, "{}", a.issues());
        let st = station(&a);
        assert_eq!(a.add_track(&[e], 1), 0, "{}", a.issues());
        let before_d: Vec<(u8, f64)> = a.w.net.edge_recs[e as usize]
            .recs()
            .iter()
            .map(|r| (r.key, a.w.net.spread_push_at(e, r.key, 2000.0, &[])))
            .collect();
        assert_eq!(a.set_station_props(st, 220, "S".into()), 0, "tracks={tracks}: {}", a.issues());
        let recs = a.w.net.edge_recs[e as usize].recs();
        assert!(!a.w.net.stored_spread(st).is_empty(), "tracks={tracks}: spread dropped on lengthen");
        for &(key, d0) in &before_d {
            let d1 = a.w.net.spread_push_at(e, key, 2000.0, &[]);
            assert!((d1 - d0).abs() < 0.01, "tracks={tracks} key={key}: push shifted {d0:.3} -> {d1:.3}");
        }
        let d_new = a.w.net.spread_push_at(e, recs[0].key, 2000.0, &[]);
        let d_adj = a.w.net.spread_push_at(e, recs[1].key, 2000.0, &[]);
        assert!((d_new - d_adj - 6.0).abs() < 0.01, "tracks={tracks}: new={d_new:.3} vs adj={d_adj:.3}");
    }

    // 2) After deleting the two middle tracks of 6 (island), lengthening 20 m still pushes both halves across the 12 m gap.
    let (mut a, e, st) = middle_gap(TEMPLATE_ISLAND);
    let before = a.w.net.stored_spread(st).to_vec();
    assert_eq!(a.set_station_props(st, 220, "S".into()), 0, "{}", a.issues());
    for p in before {
        assert!((a.w.net.spread_push_at(e, p.key, 2000.0, &[]) - p.d).abs() <= 0.001, "{p:?}");
    }
    let recs = a.w.net.edge_recs[e as usize].recs();
    assert_eq!(recs.len(), 4);
    let left_d = a.w.net.spread_push_at(e, recs[0].key, 2000.0, &[]);
    let right_d = a.w.net.spread_push_at(e, recs[3].key, 2000.0, &[]);
    assert!(left_d.abs() > 0.1 && right_d.abs() > 0.1, "both halves must stay pushed: left={left_d:.3} right={right_d:.3}");
}

#[test]
fn t6554_panel_widen_and_narrow_at_side_platform() {
    use super::tests::offset_tests::{assert_rails_kept, snapshot_rails};
    let mut a = api();
    let e = route(&mut a, 4);
    assert_eq!(place(&mut a, e, 2000.0, TEMPLATE_SIDE, 4, 0.0), 0, "{}", a.issues());
    let before_widen = snapshot_rails(&a.w.net, 10.0);
    assert_eq!(a.set_edges_tracks(&[e], 6), 0, "{}", a.issues());
    assert_rails_kept("t6554 panel 4->6", &a.w.net, &before_widen, 1.0);
    let recs = a.w.net.edge_recs[e as usize].recs();
    let gap_l = (a.w.net.rail(e, recs[0].key).off_at(2000.0) - a.w.net.rail(e, recs[1].key).off_at(2000.0)).abs();
    let gap_r = (a.w.net.rail(e, recs[4].key).off_at(2000.0) - a.w.net.rail(e, recs[5].key).off_at(2000.0)).abs();
    assert!((gap_l - 10.0).abs() < 0.05 && (gap_r - 10.0).abs() < 0.05, "gaps: left={gap_l:.3} right={gap_r:.3}");

    // Narrow 6 -> 4 via panel: staying tracks must not move.
    let kept_keys: Vec<u8> = recs[1..5].iter().map(|r| r.key).collect();
    let before_narrow: Vec<_> = snapshot_rails(&a.w.net, 10.0)
        .into_iter()
        .filter(|&(pe, k, _)| pe != e || kept_keys.contains(&k))
        .collect();
    assert_eq!(a.set_edges_tracks(&[e], 4), 0, "{}", a.issues());
    assert_rails_kept("t6554 panel 6->4", &a.w.net, &before_narrow, 1.0);
}

fn outer_gap(a: &TrackApi, e: u32, side: i32, s: f64) -> f64 {
    let net = &a.w.net;
    let recs = net.edge_recs[e as usize].recs();
    let i = if side == 1 { 0 } else { recs.len() - 2 };
    net.rail(e, recs[i].key).off_at(s) - net.rail(e, recs[i + 1].key).off_at(s)
}

fn add_quoted(a: &mut TrackApi, e: u32, side: i32) {
    let before = a.blueprint_cost();
    let quote = a.preview_add_track(&[e], side)[0];
    assert_eq!(a.add_track(&[e], side), 0, "{}", a.issues());
    let charge = a.blueprint_cost() - before;
    assert!(near(quote, charge), "{quote} vs {charge}");
}

#[test]
fn t6769_both_orders_give_the_same_gap() {
    use super::tests::offset_tests::{assert_rails_kept, snapshot_rails};
    for side in [-1, 1] {
        let mut a = api();
        let e = route(&mut a, 2);
        assert_eq!(place(&mut a, e, 2000.0, TEMPLATE_SIDE, 2, 0.0), 0, "{}", a.issues());
        let before = a.save();
        let rails = snapshot_rails(&a.w.net, 10.0);
        add_quoted(&mut a, e, side);
        assert_rails_kept("side platform", &a.w.net, &rails, 1.0);
        let after = a.save();
        assert_eq!(a.undo(), 0);
        assert_eq!(a.save(), before);
        assert_eq!(a.redo(), 0);
        assert_eq!(a.save(), after);

        let mut b = api();
        let f = route(&mut b, 3);
        assert_eq!(place(&mut b, f, 2000.0, TEMPLATE_SIDE, 2, -2.0 * f64::from(side)), 0, "{}", b.issues());
        let profile: Vec<_> = (1500..=2500).step_by(10).map(|x| {
            (x, outer_gap(&a, e, side, x as f64), outer_gap(&b, f, side, x as f64))
        }).collect();
        for &(x, gap, other) in &profile {
            assert!((gap - other).abs() <= 0.05, "side {side} at {x}: {profile:?}");
            if (1900..=2100).contains(&x) { assert!((gap - 10.0).abs() <= 0.05, "{x}: {gap}"); }
            if x == 1500 || x == 2500 { assert!((gap - 4.0).abs() <= 0.05, "{x}: {gap}"); }
        }
    }
}

#[test]
fn t6769_added_track_closes_before_existing_rail() {
    use super::tests::offset_tests::{assert_rails_kept, snapshot_rails};
    let scene = crate::track::wasm::test_util::scenes::chain_with_tracks(api(), [4, 2, 2, 4], None);
    let (mut a, e) = (scene.a, scene.xm);
    assert_eq!(place(&mut a, e, 2130.0, TEMPLATE_SIDE, 2, 0.0), 0, "{}", a.issues());
    let before = snapshot_rails(&a.w.net, 1.0);
    add_quoted(&mut a, e, 1);
    assert_rails_kept("joined existing track", &a.w.net, &before, 1.0);
    let net = &a.w.net;
    let (f, end, slot) = net.track_partner(e, 0, 0).unwrap();
    assert_eq!((net.edge_tracks[f as usize], end, slot), (4, 1, 0));
    assert!(near(outer_gap(&a, e, 1, 0.0), 4.0));
    assert!(near(outer_gap(&a, e, 1, 30.0), 10.0));
    assert!(net.stored_spread(station_on(&a, e)).iter().all(|p| p.piece != f));
}

#[test]
fn t6769_added_track_uses_own_piece_beside_parallel_rails() {
    let mut a = api();
    let e = route(&mut a, 2);
    let y = 16.0 * a.w.net.k_at(0.0);
    let f = t6557_double(&mut a, 0.0, 4000.0, y);
    assert_eq!(place(&mut a, e, 2000.0, TEMPLATE_SIDE, 2, 0.0), 0, "{}", a.issues());
    add_quoted(&mut a, e, 1);
    assert!(a.w.net.lanes_around(e, 2000.0, 200.0).0.iter().any(|l| l.piece == f));
    assert!(near(outer_gap(&a, e, 1, 2000.0), 10.0));
}

#[test]
fn t6769_added_track_stays_open_between_nearby_platforms() {
    let mut a = api();
    let e = route(&mut a, 2);
    for x in [1500.0, 1780.0] {
        assert_eq!(place(&mut a, e, x, TEMPLATE_SIDE, 2, 0.0), 0, "{}", a.issues());
    }
    add_quoted(&mut a, e, 1);
    for x in 1400..=1880 {
        let gap = outer_gap(&a, e, 1, x as f64);
        assert!(near(gap, 10.0), "{x}: {gap}");
    }
}

#[test]
fn t6769_station_edits_keep_or_take_the_room() {
    for tracks in [2, 4, 6] {
        let mut a = api();
        let e = route(&mut a, tracks);
        assert_eq!(place(&mut a, e, 2000.0, TEMPLATE_SIDE, tracks, 0.0), 0, "{}", a.issues());
        let st = station(&a);
        add_quoted(&mut a, e, 1);
        let net = &a.w.net;
        let recs = net.edge_recs[e as usize].recs();
        let pushes: Vec<_> = net.stored_spread(st).iter().copied().filter(|p| p.piece == e && p.key == recs[0].key).collect();
        assert_eq!(pushes.len(), if tracks == 2 { 1 } else { 2 });
        let longest = pushes.iter().max_by(|p, q| p.l[0].total_cmp(&q.l[0])).unwrap();
        assert_eq!(net.pushes_price(&pushes), net.pushes_price(std::slice::from_ref(longest)));
        let middle = |a: &TrackApi| a.w.net.edge_recs[e as usize].recs().iter()
            .map(|r| a.w.net.spread_push_at(e, r.key, 2000.0, &[])).collect::<Vec<_>>();
        let before = middle(&a);
        assert_eq!(a.set_station_props(st, 220, "S".into()), 0, "{}", a.issues());
        assert_eq!(middle(&a), before);
        for x in (1890..=2110).step_by(10) {
            assert!((outer_gap(&a, e, 1, x as f64) - 10.0).abs() < 0.05);
        }
        assert_eq!(a.remove_station(st), 0, "{}", a.issues());
        for x in (0..=4000).step_by(10) {
            assert!((outer_gap(&a, e, 1, x as f64) - 4.0).abs() < 0.05);
        }
    }
}

#[test]
fn t6769_added_track_bends_back_across_joints() {
    use super::tests::offset_tests::{assert_rails_kept, snapshot_rails};
    let mut a = api();
    // Piece 1: [0..430] with 200 m side-platform station at 300 (joint 30 m past platform).
    // Piece 2: [430..450] (20 m short piece). Piece 3: [450..850] (400 m plain piece).
    let (e1, n1) = {
        assert_eq!(a.add_route(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 430.0, 0.0, 0.0], &[], 2, false), 0, "{}", a.issues());
        let e = a.route_pieces[0];
        (e, a.w.net.edge_b[e as usize])
    };
    let (e2, n2) = {
        assert_eq!(a.add_route(&[1.0, n1 as f64, 430.0, 0.0, 0.0, 0.0, 0.0, 450.0, 0.0, 0.0], &[], 2, false), 0, "{}", a.issues());
        let e = a.route_pieces[0];
        (e, a.w.net.edge_b[e as usize])
    };
    let e3 = {
        assert_eq!(a.add_route(&[1.0, n2 as f64, 450.0, 0.0, 0.0, 0.0, 0.0, 850.0, 0.0, 0.0], &[], 2, false), 0, "{}", a.issues());
        a.route_pieces[0]
    };
    assert_eq!(place(&mut a, e1, 300.0, TEMPLATE_SIDE, 2, 0.0), 0, "{}", a.issues());
    let before = snapshot_rails(&a.w.net, 10.0);
    for panel in [false, true] {
        if panel {
            assert_eq!(a.set_edges_tracks(&[e1, e2, e3], 4), 0, "{}", a.issues());
        } else {
            assert_eq!(a.add_track(&[e1], 1), 0, "{}", a.issues());
        }
        assert_rails_kept("short piece", &a.w.net, &before, 1.0);
        for &side in if panel { &[1, -1][..] } else { &[1][..] } {
            let slot = if side == 1 { 0 } else { 3 };
            for (e, f) in [(e1, e2), (e2, e3)] {
                assert_eq!(a.w.net.joined_ends(e, 1, slot), vec![(f, 0, slot)]);
            }
            for (e, len) in [(e1, 430), (e2, 20), (e3, 400)] {
                for x in 0..=len {
                    let gap = outer_gap(&a, e, side, x as f64);
                    assert!(gap >= 4.0 - 1e-6, "{e} at {x}: {gap}");
                    if e == e1 && (200..=400).contains(&x) { assert!((gap - 10.0).abs() < 0.05); }
                }
            }
            assert!((outer_gap(&a, e3, side, 350.0) - 4.0).abs() < 0.05);
        }
        assert_eq!(a.undo(), 0);
    }
}

#[test]
fn t6554_passing_tracks_keep_old_rails_and_quote_equals_charge() {
    use super::tests::offset_tests::{assert_rails_kept, snapshot_rails};
    for tmpl in [TEMPLATE_ISLAND, TEMPLATE_SIDE] {
        let mut a = api();
        let e = route(&mut a, 2);
        assert_eq!(place(&mut a, e, 2000.0, tmpl, 2, 0.0), 0, "{}", a.issues());
        let st = station(&a);
        let before_cost = a.blueprint_cost();
        let quote = a.w.net.passing_quote(st);
        assert!(quote.is_finite() && quote > 0.0, "tmpl={tmpl}: quote={quote}");
        let before = snapshot_rails(&a.w.net, 10.0);
        assert_eq!(a.add_passing_tracks(&[st]), 0, "tmpl={tmpl}: {}", a.issues());
        let charge = a.blueprint_cost() - before_cost;
        assert!((charge - quote).abs() < 0.01, "tmpl={tmpl}: quote={quote:.3} charge={charge:.3}");
        let (pe, mid) = a.w.net.anchor_of(st).unwrap();
        // Check old tracks on the cut station piece kept their positions.
        let recs = a.w.net.edge_recs[pe as usize].recs();
        assert_eq!(recs.len(), 4);
        let want_gap = if tmpl == TEMPLATE_SIDE { 10.0 } else { 4.0 };
        let g_l = (a.w.net.rail(pe, recs[0].key).off_at(mid) - a.w.net.rail(pe, recs[1].key).off_at(mid)).abs();
        let g_r = (a.w.net.rail(pe, recs[2].key).off_at(mid) - a.w.net.rail(pe, recs[3].key).off_at(mid)).abs();
        assert!((g_l - want_gap).abs() < 0.05 && (g_r - want_gap).abs() < 0.05, "tmpl={tmpl}: g_l={g_l:.3} g_r={g_r:.3}");
        // Old rails (including the cut station piece's staying tracks) kept within 1 mm.
        assert_rails_kept(&format!("t6554 passing tmpl={tmpl}"), &a.w.net, &before, 1.0);
    }
}

#[test]
fn t6554_passing_tracks_side_platform_close_neighbor_accepted() {
    use super::tests::offset_tests::{assert_rails_kept, snapshot_rails};
    // A side-platform station with another station only 80 m past its platform (< 134 m wanted 10 m parting,
    // >= 60 m master run_out) must still be accepted, keeping placed rails fixed and quote == charge.
    let mut a = api();
    let e = route(&mut a, 2);
    assert_eq!(place(&mut a, e, 1500.0, TEMPLATE_SIDE, 2, 0.0), 0, "{}", a.issues());
    let st = station(&a);
    // Neighbor platform [1680..1880], 80 m past st's platform [1400..1600].
    assert_eq!(place(&mut a, e, 1780.0, TEMPLATE_SIDE, 2, 0.0), 0, "{}", a.issues());
    let before_cost = a.blueprint_cost();
    let quote = a.w.net.passing_quote(st);
    assert!(quote.is_finite() && quote > 0.0, "quote={quote}");
    let before = snapshot_rails(&a.w.net, 10.0);
    assert_eq!(a.add_passing_tracks(&[st]), 0, "close neighbor must not refuse passing tracks: {}", a.issues());
    let charge = a.blueprint_cost() - before_cost;
    assert!((charge - quote).abs() < 1e-4, "quote={quote:.6} charge={charge:.6}");
    assert_rails_kept("t6554 close neighbor passing", &a.w.net, &before, 1.0);
    let (pe, mid) = a.w.net.anchor_of(st).unwrap();
    let recs = a.w.net.edge_recs[pe as usize].recs();
    let g_l = (a.w.net.rail(pe, recs[0].key).off_at(mid) - a.w.net.rail(pe, recs[1].key).off_at(mid)).abs();
    let g_r = (a.w.net.rail(pe, recs[2].key).off_at(mid) - a.w.net.rail(pe, recs[3].key).off_at(mid)).abs();
    assert!((g_l - 10.0).abs() < 0.05 && (g_r - 10.0).abs() < 0.05, "g_l={g_l:.3} g_r={g_r:.3}");
}

#[test]
fn t6554_passing_window_half_m_from_neighbor_platform_accepted() {
    // Close-check rule: master's base passing length is judged against half the neighbor's platform (0 extra
    // clearance), so a passing window ending 0.5 m from a neighbor's platform end is accepted as on master.
    for tmpl in [TEMPLATE_SIDE, TEMPLATE_ISLAND] {
        let mut a = api();
        let e = route(&mut a, 2);
        assert_eq!(place(&mut a, e, 1500.0, tmpl, 2, 0.0), 0, "{}", a.issues());
        let st = station(&a);
        let run = crate::track::loops::run_out(&a.w.net, e, a.w.net.edge_kind[e as usize], 4, 2);
        let spread = a.w.net.station_spread(st).unwrap().iter().map(|p| p.l[0].max(p.l[1])).fold(0.0_f64, f64::max);
        let base = run.max(if spread > 0.0 { spread + crate::track::params::SPREAD_CLEAR_M + 1.0 } else { 0.0 });
        // Place neighbor's 200 m platform so its west end is 0.5 m east of `st`'s base window end (1500 + 100 + base).
        let base_end = (1600.0 + base).round();
        let neighbor_x = base_end + 0.5 + 100.0;
        assert_eq!(place(&mut a, e, neighbor_x, TEMPLATE_SIDE, 2, 0.0), 0, "tmpl={tmpl}: {}", a.issues());
        let quote = a.w.net.passing_quote(st);
        assert!(quote.is_finite() && quote > 0.0, "tmpl={tmpl}: base window 0.5 m from neighbor must be accepted, got quote={quote}");
        assert!(a.w.passing_ops(st, false).is_ok(), "tmpl={tmpl}: passing_ops must accept base window 0.5 m from neighbor");
    }
}

#[test]
fn t6554_wide_spaced_track_keeps_pitch_and_clears_platform() {
    // Finding 1: a 6 m-spaced double keeps 6 m spacing on plain track, and takes 10 m beside an outward platform.
    let mut a = api();
    let e = route(&mut a, 2);
    let mut d = a.w.net.edge_data(e).unwrap();
    d.tracks.recs_mut()[0].off = Some(300);
    d.tracks.recs_mut()[1].off = Some(-300);
    // T-6583: The spacing fixture sets explicit offsets.
    assert!(a.w.sketch(Op::Edge { id: e, data: Some(d) }, false).is_ok());
    assert_eq!(a.add_track(&[e], 1), 0, "plain 6 m add: {}", a.issues());
    assert_eq!(a.w.net.edge_recs[e as usize].recs()[0].off, Some(900), "6 m double + 1 must sit at +900 cm");
    assert_eq!(a.undo(), 0);
    assert_eq!(place(&mut a, e, 2000.0, TEMPLATE_SIDE, 2, 0.0), 0, "{}", a.issues());
    assert_eq!(a.add_track(&[e], 1), 0, "side-platform 6 m add: {}", a.issues());
    assert_eq!(a.w.net.edge_recs[e as usize].recs()[0].off, Some(900));
    assert!(outer_gap(&a, e, 1, 2000.0) >= 10.0 - 1e-6);
}

#[test]
fn t6554_e29_added_track_beside_merged_pushed_tracks_accepted() {
    // Two pushed tracks merging into one just past the platforms; adding a track beside that one must not raise E29.
    let mut a = api();
    assert_eq!(a.add_route(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 500.0, 0.0, 0.0], &[], 2, false), 0, "{}", a.issues());
    let e1 = a.route_pieces[0];
    let n1 = a.w.net.edge_b[e1 as usize];
    assert_eq!(a.add_route(&[1.0, n1 as f64, 500.0, 0.0, 0.0, 0.0, 0.0, 1000.0, 0.0, 0.0], &[], 1, false), 0, "{}", a.issues());
    let e2 = a.route_pieces[0];
    assert_eq!(place(&mut a, e1, 250.0, TEMPLATE_ISLAND, 2, 0.0), 0, "{}", a.issues());
    // Widen e2 to 2 tracks first (so e2 has 2 tracks and e1's two pushed tracks still meet e2's old track), or
    // add a track to e1 (the 2-track piece) — placed tracks must not raise E29.
    assert_eq!(a.add_track(&[e1], 1), 0, "add_track on e1 raised E29: {}", a.issues());
    assert_eq!(a.add_track(&[e2], 1), 0, "add_track on e2 raised E29: {}", a.issues());
}

#[test]
fn t6570_ground_island_keeps_a_through_tram_on_flat_and_ramped_approaches() {
    use super::tests::offset_tests::{assert_rails_kept, snapshot_rails};
    use crate::track::params::TrackKind;
    use crate::track::wasm::test_util::{at_node, edge_at, ends, free};

    for level in [0.0, 1.0] {
        let mut a = api();
        a.set_route_kind(TrackKind::Tram as u8);
        a.set_design_speed(75.0);
        a.set_auto_crossovers(true);
        let mut from = free(0.0, 0.0);
        for (x, z) in [(932.0, 0.0), (1085.0, 0.0), (1351.0, level), (2000.0, level)] {
            let to = [0.0, 0.0, x, 0.0, z];
            assert_eq!(a.add_route(&ends(from, to), &[], 2, false), 0, "{}", a.issues());
            from = at_node(&a, a.w.net.edge_b[a.route_pieces[0] as usize]);
        }
        let approach = edge_at(&a, 1100.0);
        assert_eq!(geom::on_ramp(a.w.net.edge_vert(approach), 89.7, 89.8), level == 1.0);
        let [west, st, east] = [(200.0, TEMPLATE_SIDE), (1000.0, TEMPLATE_ISLAND), (1800.0, TEMPLATE_SIDE)]
            .map(|(x, template)| {
                let e = edge_at(&a, x);
                assert_eq!(a.add_station_as(3, e, x, 0.0, 80, "S".into(), template, 2, x, 0.0), 0, "{}", a.issues());
                station_on(&a, e)
            });
        let line = a.new_line_id();
        assert_eq!(a.set_line_with_trains(line, &[west, east], 2, 2, 2, 20.0, 120.0, 2, 0, "Through".into()), 0, "{}", a.issues());
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        assert!(a.line_running(line));
        let before = snapshot_rails(&a.w.net, 2.0);
        assert_eq!(a.add_passing_tracks(&[st]), 0, "{}", a.issues());
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        assert!(a.line_running(line) && a.runs_join(line));
        let net = &a.w.net;
        let ctx = format!("ground island, east approach to level {level}");
        assert_rails_kept(&ctx, net, &before, 1.0);
        assert_all_joints_meet(&a, &ctx);
        assert_eq!(net.edge_tracks[edge_at(&a, 925.0) as usize], 4);
        assert_eq!(net.edge_tracks[edge_at(&a, 1090.0) as usize], if level == 0.0 { 4 } else { 2 });
        let (piece, mid) = net.anchor_of(st).unwrap();
        let tracks = net.edge_recs[piece as usize].recs();
        assert_eq!(tracks.len(), 4);
        for dx in -40..=40 {
            for pair in tracks.chunks_exact(2) {
                let y = |i: usize| net.track_pos_at(piece, pair[i].key, mid + dx as f64).1;
                let gap = (y(0) - y(1)).abs() / net.k_at(0.0);
                assert!((gap - 4.0).abs() <= 0.001, "{ctx} at {dx} m: {gap} m");
            }
        }
    }
}

#[test]
fn t6570_rebuilt_station_passing_tracks_run_straight_and_keep_line_joined() {
    use super::polylines::{RAIL_LEAD, RAIL_STRIDE};
    use crate::track::params::TrackKind;

    use crate::track::wasm::test_util::edge_at as piece_at_x;
    use super::tests::offset_tests::{assert_rails_kept, snapshot_rails};

    for (kind, plat_len) in [(TrackKind::Tram as u8, 80u16), (TrackKind::Regular as u8, 200u16)] {
        let half = plat_len as f64 / 2.0;
        for template in [TEMPLATE_ISLAND, TEMPLATE_SIDE] {
            for (gl, gr) in [(28.0, 45.0), (60.0, 60.0), (100.0, 100.0)] {
                let mut a = api();
                a.set_route_kind(kind);
                let e = route(&mut a, 2);
                let mid = 2000.0;
                assert_eq!(a.add_point(e, mid - half - gl, 0.0), 0, "{}", a.issues());
                let mid_e = piece_at_x(&a, mid);
                assert_eq!(a.add_point(mid_e, mid + half + gr, 0.0), 0, "{}", a.issues());
                let st_e = piece_at_x(&a, mid);
                assert_eq!(a.add_station_as(3, st_e, mid, 0.0, plat_len, "Paulstrasse".into(), template, 2, mid, 0.0), 0, "{}", a.issues());
                let st = station(&a);
                let before_save = a.save();
                let before = snapshot_rails(&a.w.net, 10.0);
                assert_eq!(a.add_passing_tracks(&[st]), 0, "kind={kind} tpl={template} ({gl},{gr}): {}", a.issues());
                let net = &a.w.net;
                let k = net.k_at(0.0);

                let ctx = format!("kind={kind} tpl={template} ({gl},{gr})");
                assert_rails_kept(&ctx, net, &before, 1.0);
                assert_one_push_per_track(&a, st, &ctx);
                assert_all_joints_meet(&a, &ctx);
                let poly = a.rail_polylines();
                let rows = poly[0] as usize;
                for r in 0..rows {
                    let row_kind = poly[1 + r * RAIL_STRIDE + 5];
                    assert_ne!(row_kind, RAIL_LEAD, "kind={kind} tpl={template} ({gl},{gr}) unexpected link");
                }

                let want_gap = if template == TEMPLATE_SIDE { 10.0 } else { 4.0 };
                let mut x = mid - half;
                while x <= mid + half + 1e-6 {
                    let e_at = piece_at_x(&a, x);
                    let s = net.project(e_at, x, 0.0).0;
                    let mut ys: Vec<f64> = net.edge_recs[e_at as usize].recs().iter().map(|r| net.track_pos_at(e_at, r.key, s).1).collect();
                    ys.sort_by(f64::total_cmp);
                    assert_eq!(ys.len(), 4, "kind={kind} tpl={template} ({gl},{gr}) x={x}");
                    let g0 = (ys[1] - ys[0]) / k;
                    let g1 = (ys[3] - ys[2]) / k;
                    assert!((g0 - want_gap).abs() < 0.05 && (g1 - want_gap).abs() < 0.05,
                        "kind={kind} tpl={template} ({gl},{gr}) x={x}: gaps ({g0:.3}, {g1:.3}) vs {want_gap}");
                    x += 5.0;
                }

                if kind == TrackKind::Regular as u8 && template == TEMPLATE_SIDE && gl == 100.0 && gr == 100.0 {
                    let e_at = piece_at_x(&a, mid);
                    let cap = net.v_cap(e_at);
                    for slot in [0usize, 3] {
                        let key = net.edge_recs[e_at as usize].recs()[slot].key;
                        assert_eq!(net.track_limits(e_at, key, cap), net.edge_limits(e_at, cap),
                            "rail side 100/100 outer slot {slot} should not be slowed");
                    }
                }

                assert_eq!(a.undo(), 0, "undo failed: {}", a.issues());
                assert_eq!(a.save(), before_save, "kind={kind} tpl={template} ({gl},{gr}) undo not byte-exact");
            }
        }
    }
}

fn assert_all_joints_meet(a: &TrackApi, ctx: &str) {
    assert_joint_gaps(a, ctx, |_, _| true);
}

fn assert_joint_gaps(a: &TrackApi, ctx: &str, include: impl Fn(usize, usize) -> bool) {
    let net = &a.w.net;
    for n in 0..net.node_count() as u32 {
        if !net.node_ok(n) || net.node_ports[n as usize].n < 2 { continue; }
        let pairs = net.node_at(n);
        for (i, &ea) in pairs.ends.iter().enumerate() {
            if !include(net.edge_recs[ea.edge as usize].recs().len(), ea.slot) { continue; }
            let ka = net.edge_recs[ea.edge as usize].recs()[ea.slot].key;
            let (ax, ay, _) = net.track_pos_at(ea.edge, ka, net.edge_len[ea.edge as usize] * ea.w as f64);
            for &j in &pairs.conn[i] {
                let eb = pairs.ends[j];
                if !include(net.edge_recs[eb.edge as usize].recs().len(), eb.slot) { continue; }
                let kb = net.edge_recs[eb.edge as usize].recs()[eb.slot].key;
                let (bx, by, _) = net.track_pos_at(eb.edge, kb, net.edge_len[eb.edge as usize] * eb.w as f64);
                let gap = (ax - bx).hypot(ay - by) / net.k_at(ay);
                assert!(gap < 1e-3, "{ctx}: node {n} gap {gap:.4} m");
            }
        }
    }
}

fn assert_one_push_per_track(a: &TrackApi, st: u32, ctx: &str) {
    let mut seen = std::collections::HashSet::new();
    for p in a.w.net.stored_spread(st) {
        assert!(seen.insert((p.piece, p.key)), "{ctx}: duplicate push on ({},{})", p.piece, p.key);
    }
}

#[test]
fn t6570_lengthening_with_passing_tracks_keeps_line_joined() {
    for template in [TEMPLATE_ISLAND, TEMPLATE_SIDE] {
        let mut a = api();
        let e = route(&mut a, 2);
        assert_eq!(place(&mut a, e, 2000.0, template, 2, 0.0), 0, "{}", a.issues());
        let st = station(&a);
        assert_eq!(a.add_passing_tracks(&[st]), 0, "{}", a.issues());
        for len in [240u16, 280, 320, 400] {
            assert_eq!(a.set_station_props(st, len, "S".into()), 0, "tpl={template} len={len}: {}", a.issues());
            assert_one_push_per_track(&a, st, &format!("tpl={template} len={len}"));
            assert_joint_gaps(&a, &format!("tpl={template} len={len}"), |count, slot| count != 4 || (1..=2).contains(&slot));
        }
    }
}

#[test]
fn t6570_narrowing_joints_without_passing_tracks_keep_one_push() {
    for (wide, narrow) in [(4u8, 2u8), (2, 1), (6, 4), (3, 2)] {
        for template in [TEMPLATE_ISLAND, TEMPLATE_SIDE] {
            for dist in [30.0f64, 60.0, 200.0] {
                let mut a = api();
                a.set_route_tangent(true);
                let jx = 1100.0 + dist;
                assert_eq!(a.add_route(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, jx, 0.0, 0.0], &[], wide, false), 0, "{}", a.issues());
                let e_wide = a.route_pieces[0];
                let j = a.w.net.edge_b[e_wide as usize];
                assert_eq!(a.add_route(&[1.0, j as f64, jx, 0.0, 0.0, 0.0, 0.0, jx + 1000.0, 0.0, 0.0], &[], narrow, false), 0, "{}", a.issues());
                let e_narrow = a.route_pieces[0];
                let ctx = format!("{wide}->{narrow} tpl={template} dist={dist}");
                assert_eq!(a.add_station_as(3, e_wide, 1000.0, 0.0, 200, "S".into(), template, wide, 1000.0, 0.0), 0, "{ctx}: {}", a.issues());
                let st = station(&a);
                assert_one_push_per_track(&a, st, &ctx);
                // Drawing 3 into 2 tilts the free end slightly, so compare sideways positions.
                let net = &a.w.net;
                let pairs = net.node_at(j);
                for slot in 0..narrow as usize {
                    let i = pairs.ends.iter().position(|x| x.edge == e_narrow && x.w == 0 && x.slot == slot).unwrap();
                    let kn = net.edge_recs[e_narrow as usize].recs()[slot].key;
                    let (_, ny, _) = net.track_pos_at(e_narrow, kn, 0.0);
                    let best_dy = pairs.conn[i].iter().map(|&c| {
                        let x = pairs.ends[c];
                        let kx = net.edge_recs[x.edge as usize].recs()[x.slot].key;
                        let (_, wy, _) = net.track_pos_at(x.edge, kx, net.edge_len[x.edge as usize] * x.w as f64);
                        (ny - wy).abs() / net.k_at(ny)
                    }).fold(f64::INFINITY, f64::min);
                    assert!(best_dy < 1e-3, "{ctx} narrow slot {slot} sideways gap {best_dy:.4} m");
                }
            }
        }
    }
}

#[test]
fn t6570_passing_tracks_continue_to_dead_end_beyond_plain_joint() {
    use crate::track::wasm::test_util::edge_at;
    for gap in [10.0, 30.0] {
        let mut a = api();
        let e = route(&mut a, 2);
        assert_eq!(a.add_point(e, 3925.0, 0.0), 0, "{}", a.issues());
        let x = 3925.0 - gap - 100.0;
        let home = edge_at(&a, x);
        assert_eq!(a.add_station(3, home, x, 0.0, 200, "End".into()), 0, "{}", a.issues());
        let st = station(&a);
        assert_eq!(a.add_passing_tracks(&[st]), 0, "gap {gap}: {}", a.issues());
        assert_eq!(a.w.net.edge_tracks[edge_at(&a, 3999.0) as usize], 4, "gap {gap}");
    }
}

#[test]
fn t6570_passing_cut_search_precedes_plain_joint_fallback() {
    use crate::track::wasm::test_util::edge_at;
    for (strip, gap, room) in [(true, 30.0, 90.0), (false, 28.0, 70.0)] {
        let mut a = api();
        let e = route(&mut a, 2);
        let joint = 2100.0 + gap;
        assert_eq!(a.add_point(e, joint, 0.0), 0, "{}", a.issues());
        let home = edge_at(&a, 2000.0);
        let x = joint + room + 100.0;
        let far = edge_at(&a, x);
        assert_eq!(place(&mut a, far, x, TEMPLATE_SIDE, 2, 0.0), 0, "{}", a.issues());
        if strip {
            assert_eq!(place(&mut a, home, 2000.0, TEMPLATE_SIDE, 2, 0.0), 0, "{}", a.issues());
        } else {
            assert_eq!(a.add_station(3, home, 2000.0, 0.0, 200, "S".into()), 0, "{}", a.issues());
        }
        let st = station_on(&a, home);
        let base = crate::track::loops::run_out(&a.w.net, home, a.w.net.edge_kind[home as usize], 4, 2);
        let expected = if strip { 89.0 } else { base };
        assert_eq!(a.add_passing_tracks(&[st]), 0, "strip {strip}: {}", a.issues());
        let last = edge_at(&a, joint + 5.0) as usize;
        assert_eq!(a.w.net.edge_tracks[last], 4);
        assert!((a.w.net.edge_len[last] - expected).abs() < 0.001, "strip {strip}: {} vs {expected}", a.w.net.edge_len[last]);
    }
}

#[test]
fn t6570_passing_tracks_uncrossable_joints_and_fallbacks() {
    use crate::track::params::TrackKind;

    use crate::track::wasm::test_util::edge_at as piece_at_x;

    for tpl in [TEMPLATE_SIDE, TEMPLATE_ISLAND] {
        for dist in [10.0f64, 30.0, 100.0] {
            let mut a = api();
            a.set_route_kind(TrackKind::Tram as u8);
            let e = route(&mut a, 2);
            let jx = 2000.0 + 40.0 + dist;
            assert_eq!(a.add_point(e, jx, 0.0), 0, "{}", a.issues());
            let j = (0..a.w.net.node_count() as u32).find(|&n| a.w.net.node_ok(n) && (a.w.net.node_x[n as usize] - jx).abs() < 1.0).unwrap();
            assert_eq!(a.add_route(&[1.0, j as f64, jx, 0.0, 0.0, 0.0, 0.0, jx + 350.0, 250.0, 0.0], &[], 1, false), 0, "{}", a.issues());
            let st_e = piece_at_x(&a, 2000.0);
            assert_eq!(a.add_station_as(3, st_e, 2000.0, 0.0, 80, "S".into(), tpl, 2, 2000.0, 0.0), 0, "{}", a.issues());
            let st = station(&a);
            let res = a.add_passing_tracks(&[st]);
            assert_eq!(res, 0, "tpl={tpl} branch at {dist} m: res={res} issues={}", a.issues());
            assert_all_joints_meet(&a, &format!("tpl={tpl} branch at {dist} m"));
        }
    }

    {
        let mut a = api();
        a.set_route_kind(TrackKind::Tram as u8);
        assert_eq!(a.add_route(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1050.0, 0.0, 0.0], &[], 2, false), 0, "{}", a.issues());
        let e = a.route_pieces[0];
        assert_eq!(a.add_station_as(3, e, 1000.0, 0.0, 80, "End".into(), TEMPLATE_ISLAND, 2, 1000.0, 0.0), 0, "{}", a.issues());
        let st = station(&a);
        assert_eq!(a.add_passing_tracks(&[st]), 0, "dead end 10 m: {}", a.issues());
    }

    for (kind, plat_len) in [(TrackKind::Tram as u8, 80u16), (TrackKind::Regular as u8, 200)] {
        let mut a = api();
        a.set_route_kind(kind);
        let e = route(&mut a, 2);
        let half = plat_len as f64 / 2.0;
        assert_eq!(a.add_point(e, 2000.0 + half + 30.0, 0.0), 0, "{}", a.issues());
        let st_e = piece_at_x(&a, 2000.0);
        assert_eq!(a.add_station_as(3, st_e, 2000.0, 0.0, plat_len, "Q".into(), TEMPLATE_ISLAND, 2, 2000.0, 0.0), 0, "{}", a.issues());
        let st = station(&a);
        let quote = a.passing_cost(&[st]);
        let before = a.blueprint_cost();
        assert_eq!(a.add_passing_tracks(&[st]), 0, "{}", a.issues());
        let charge = a.blueprint_cost() - before;
        assert!((quote - charge).abs() < 1e-3, "kind={kind}: quote={quote:.4} vs track charge={charge:.4}");
    }

    {
        let mut a = api();
        a.set_route_kind(TrackKind::Tram as u8);
        let e = route(&mut a, 2);
        let j1 = 2000.0 + 40.0 + 60.0;
        let j2 = j1 + 50.0;
        assert_eq!(a.add_point(e, j1, 0.0), 0, "{}", a.issues());
        let far = piece_at_x(&a, j2);
        assert_eq!(a.add_point(far, j2, 0.0), 0, "{}", a.issues());
        let j2_node = (0..a.w.net.node_count() as u32).find(|&n| a.w.net.node_ok(n) && (a.w.net.node_x[n as usize] - j2).abs() < 1.0).unwrap();
        assert_eq!(a.add_route(&[1.0, j2_node as f64, j2, 0.0, 0.0, 0.0, 0.0, j2 + 400.0, 150.0, 0.0], &[], 2, false), 0, "{}", a.issues());
        let st_e = piece_at_x(&a, 2000.0);
        assert_eq!(a.add_station_as(3, st_e, 2000.0, 0.0, 80, "S".into(), TEMPLATE_ISLAND, 2, 2000.0, 0.0), 0, "{}", a.issues());
        let st = station(&a);
        assert_eq!(a.add_passing_tracks(&[st]), 0, "short far piece fallback: {}", a.issues());
        assert_eq!(a.w.net.edge_recs[piece_at_x(&a, j1 + 25.0) as usize].n(), 2, "stopped at plain joint j1");
    }

    for tpl in [TEMPLATE_SIDE, TEMPLATE_ISLAND] {
        let mut a = api();
        a.set_route_kind(TrackKind::Tram as u8);
        let e = route(&mut a, 2);
        let j1 = 2000.0 + 40.0 + 28.0;
        assert_eq!(a.add_point(e, j1, 0.0), 0, "{}", a.issues());
        let far = piece_at_x(&a, j1 + 80.0);
        assert_eq!(a.add_station_as(3, far, 2138.0, 0.0, 80, "Nbr".into(), TEMPLATE_SIDE, 2, 2138.0, 0.0), 0, "{}", a.issues());
        let st_e = piece_at_x(&a, 2000.0);
        assert_eq!(a.add_station_as(3, st_e, 2000.0, 0.0, 80, "S".into(), tpl, 2, 2000.0, 0.0), 0, "{}", a.issues());
        let st = station_on(&a, st_e);
        assert_eq!(a.add_passing_tracks(&[st]), 0, "tpl={tpl} neighbour past joint fallback: {}", a.issues());
        assert_eq!(a.w.net.edge_recs[piece_at_x(&a, j1 + 10.0) as usize].n(), 2, "tpl={tpl} stopped at plain joint j1");
        assert_all_joints_meet(&a, &format!("tpl={tpl} neighbour past joint"));
        assert_one_push_per_track(&a, st, &format!("tpl={tpl} neighbour past joint"));
    }

    {
        let mut a = api();
        a.set_route_kind(TrackKind::Regular as u8);
        let e = route(&mut a, 2);
        assert_eq!(a.add_station(3, e, 2000.0, 0.0, 200, "S".into()), 0, "{}", a.issues());
        assert_eq!(a.add_station(3, e, 2260.0, 0.0, 200, "Nbr".into()), 0, "{}", a.issues());
        let st = (0..a.w.net.node_count() as u32).find(|&n| a.w.net.node_ok(n) && a.w.net.anchor_of(n).is_some_and(|(_, m)| (m - 2000.0).abs() < 1.0)).unwrap();
        assert_eq!(a.add_passing_tracks(&[st]), 0, "neighbour 60 m out on own piece: {}", a.issues());
        let net = &a.w.net;
        let (pe, mid) = net.anchor_of(st).unwrap();
        let base_run = crate::track::loops::run_out(net, pe, net.edge_kind[pe as usize], 4, 2);
        let right_ext = net.edge_len[pe as usize] - mid - 100.0;
        assert!((right_ext - base_run).abs() < crate::track::throat::SNAP_SLACK_M, "right side should use master's base_run {base_run}, got {right_ext}");
        let left_ext = mid - 100.0;
        assert!((left_ext - 80.0).abs() < crate::track::throat::SNAP_SLACK_M, "left side should keep 80 m parting, got {left_ext}");
    }

    {
        let mut a = api();
        a.set_route_kind(TrackKind::Tram as u8);
        let j1 = 2000.0 + 40.0 + 28.0;
        assert_eq!(a.add_route(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, j1, 0.0, 0.0], &[], 2, false), 0, "{}", a.issues());
        let st_e = a.route_pieces[0];
        let j1_node = a.w.net.edge_b[st_e as usize];
        // The slope must cover both cuts, with the dead end beyond the longer one.
        assert_eq!(a.add_route(&[1.0, j1_node as f64, j1, 0.0, 0.0, 0.0, 0.0, j1 + 180.0, 0.0, 2.0], &[], 2, false), 0, "{}", a.issues());
        let far = a.route_pieces[0];
        let base = crate::track::loops::run_out(&a.w.net, far, a.w.net.edge_kind[far as usize], 4, 2);
        let wanted = crate::track::lateral::ramp_lens([10.0, 0.0], f64::INFINITY, |_| false)[0].ceil();
        for cut in [base, wanted] {
            assert!(a.w.net.split_plan(far, cut).is_err(), "slope must block the cut at {cut}");
        }
        assert_eq!(a.add_station_as(3, st_e, 2000.0, 0.0, 80, "S".into(), TEMPLATE_SIDE, 2, 2000.0, 0.0), 0, "{}", a.issues());
        let st = station_on(&a, st_e);
        assert_eq!(a.add_passing_tracks(&[st]), 0, "ramp past joint fallback: {}", a.issues());
        assert_eq!(a.w.net.edge_recs[piece_at_x(&a, j1 + 10.0) as usize].n(), 2, "stopped at plain joint j1");
    }
}

#[test]
fn t6570_ring_close_stations_and_refresh_after_joint_clamp() {
    use crate::track::params::TrackKind;

    {
        let mut a = api();
        a.set_route_kind(TrackKind::Tram as u8);
        assert_eq!(a.add_route(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 160.0, 0.0, 0.0], &[], 2, false), 0, "{}", a.issues());
        let bot = a.route_pieces[0];
        let (na, nb) = (a.w.net.edge_a[bot as usize], a.w.net.edge_b[bot as usize]);
        let mids = [400.0, 0.0, 0.0, 0.0, 400.0, 400.0, 0.0, 0.0, -240.0, 400.0, 0.0, 0.0, -240.0, 0.0, 0.0, 0.0];
        assert_eq!(a.add_route(&[1.0, nb as f64, 160.0, 0.0, 0.0, 1.0, na as f64, 0.0, 0.0, 0.0], &mids, 2, false), 0, "{}", a.issues());
        let far = a.route_pieces[0];
        assert_eq!(a.add_station_as(3, far, 80.0, 400.0, 80, "Top".into(), TEMPLATE_ISLAND, 2, 80.0, 400.0), 0, "{}", a.issues());
        assert_eq!(a.add_station_as(3, bot, 80.0, 0.0, 80, "Bot".into(), TEMPLATE_ISLAND, 2, 80.0, 0.0), 0, "{}", a.issues());
        assert_all_joints_meet(&a, "ring two stations");
        let st_bot = station_on(&a, bot);
        assert_eq!(a.add_passing_tracks(&[st_bot]), 0, "ring passing tracks: {}", a.issues());
        assert_all_joints_meet(&a, "ring after passing tracks");
    }

    for gap in [60.0f64, 150.0] {
        let mut a = api();
        assert_eq!(a.add_route(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1350.0, 0.0, 0.0], &[], 4, false), 0, "{}", a.issues());
        let q = a.route_pieces[0];
        let j = a.w.net.edge_b[q as usize];
        assert_eq!(a.add_route(&[1.0, j as f64, 1350.0, 0.0, 0.0, 0.0, 0.0, 2350.0, 0.0, 0.0], &[], 2, false), 0, "{}", a.issues());
        assert_eq!(a.add_station_as(3, q, 1200.0, 0.0, 200, "B".into(), TEMPLATE_ISLAND, 4, 1200.0, 0.0), 0, "gap={gap} B: {}", a.issues());
        let ax = 1000.0 - gap;
        assert_eq!(a.add_station_as(3, q, ax, 0.0, 200, "A".into(), TEMPLATE_ISLAND, 4, ax, 0.0), 0, "gap={gap} A: {}", a.issues());
        let net = &a.w.net;
        let mid_x = (1100.0 - gap + 1100.0) * 0.5;
        let k0 = net.edge_recs[q as usize].recs()[0].key;
        let p_left = net.track_off_at(q, k0, mid_x - 0.5);
        let p_right = net.track_off_at(q, k0, mid_x + 0.5);
        assert!((p_left - p_right).abs() < 0.1, "gap={gap}: outer rail stepped at middle ({p_left:.3} vs {p_right:.3})");
    }

    {
        let mut a = api();
        assert_eq!(a.add_route(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1130.0, 0.0, 0.0], &[], 4, false), 0, "{}", a.issues());
        let q = a.route_pieces[0];
        let j = a.w.net.edge_b[q as usize];
        assert_eq!(a.add_route(&[1.0, j as f64, 1130.0, 0.0, 0.0, 0.0, 0.0, 2500.0, 0.0, 0.0], &[], 2, false), 0, "{}", a.issues());
        let far = a.route_pieces[0];
        assert_eq!(a.add_station_as(3, q, 1000.0, 0.0, 200, "A".into(), TEMPLATE_ISLAND, 4, 1000.0, 0.0), 0, "place A: {}", a.issues());
        let st_a = station_on(&a, q);
        assert!(a.w.net.refresh_stored_spread_s(st_a, false).1.is_ok(), "strict refresh after short joint clamp failed");
        assert_eq!(a.add_station_as(3, far, 1280.0, 0.0, 200, "Far".into(), TEMPLATE_SIDE, 2, 1280.0, 0.0), 0, "place Far: {}", a.issues());
    }

    {
        let mut a = api();
        a.set_track_spacing(12.0);
        assert_eq!(a.add_route(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1140.0, 0.0, 0.0], &[], 2, false), 0, "{}", a.issues());
        let e1 = a.route_pieces[0];
        let j = a.w.net.edge_b[e1 as usize];
        a.set_track_spacing(4.0);
        assert_eq!(a.add_route(&[1.0, j as f64, 1140.0, 0.0, 0.0, 0.0, 0.0, 2500.0, 0.0, 0.0], &[], 2, false), 0, "{}", a.issues());
        let e2 = a.route_pieces[0];
        assert_eq!(a.add_route(&[1.0, j as f64, 1140.0, 0.0, 0.0, 0.0, 0.0, 1500.0, 200.0, 0.0], &[], 1, false), 0, "{}", a.issues());
        assert_eq!(a.add_station_as(3, e1, 1000.0, 0.0, 200, "S1".into(), TEMPLATE_ISLAND, 2, 1000.0, 0.0), 0, "{}", a.issues());
        assert_eq!(a.add_station_as(3, e2, 1300.0, 0.0, 200, "S2".into(), TEMPLATE_ISLAND, 2, 1300.0, 0.0), 0, "{}", a.issues());
        a.w.net.spreads_known = false;
        a.w.net.init_legacy_spreads();
        assert!(a.w.net.spreads_known);
    }
}

#[test]
fn t6534_ramp_starts_while_station_tracks_are_spread() {
    use super::tests::offset_tests::{assert_rails_kept, snapshot_rails};

    let end_island = || {
        let mut a = api();
        let e = route(&mut a, 2);
        let len = a.w.net.edge_len[e as usize];
        let nb = a.w.net.edge_b[e as usize];
        assert_eq!(a.add_station_as(1, nb, 0.0, 0.0, 200, "East".into(), TEMPLATE_ISLAND, 2, len, 0.0), 0, "{}", a.issues());
        let st = a.last_stations()[0];
        let (x, y) = (a.w.net.node_x[nb as usize], a.w.net.node_y[nb as usize]);
        (a, nb, st, x, y)
    };

    for dist in [130.0, 300.0] {
        let (mut a, nb, st, x, y) = end_island();
        let snap = snapshot_rails(&a.w.net, 2.0);
        let ext = [1.0, nb as f64, x, y, 0.0, 0.0, 0.0, x + dist, y, 1.0];
        let pv = a.preview_route(&ext, &[], 2, false);
        assert_eq!(pv[0], 1.0, "{dist} m ghost: {}", a.issues());
        assert!(a.issues().is_empty(), "{dist} m ghost issues: {}", a.issues());
        assert_eq!(a.add_route(&ext, &[], 2, false), 0, "{dist} m placed: {}", a.issues());
        assert_rails_kept(&format!("{dist} m ramp"), &a.w.net, &snap, 1.0);
        let ramp = a.route_pieces[0];
        assert!(geom::ramp_spans(a.w.net.edge_vert(ramp)).next().is_some(), "{dist} m should ramp");
        assert_branch_joined(&a, ramp);

        // The extra 20 m reaches 17 m past the joint, level only on the longer approach.
        let lengthen = a.set_station_props(st, 240, "East".into());
        if dist == 130.0 {
            assert_ne!(lengthen, 0, "a platform cannot extend onto the ramp");
            assert!(a.issue_kinds().lines().any(|kind| kind == "PlatformNotLevel"), "{}", a.issues());
            assert_eq!(a.set_station_props(st, 160, "East".into()), 0, "{dist} m shorten: {}", a.issues());
        } else {
            assert_eq!(lengthen, 0, "{dist} m lengthen: {}", a.issues());
        }
        assert_branch_joined(&a, ramp);
        assert_eq!(a.remove_station(st), 0, "{dist} m remove: {}", a.issues());
        assert_branch_joined(&a, ramp);
        assert_eq!(a.undo(), 0, "{dist} m undo: {}", a.issues());
        assert_branch_joined(&a, ramp);
    }

    {
        let mut a = api();
        assert_eq!(a.add_route(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1200.0, 0.0, 1.0], &[600.0, 0.0, 0.0], 2, false), 0, "{}", a.issues());
        let e = a.route_pieces[0];
        let foot = geom::ramp_spans(a.w.net.edge_vert(e)).next().expect("a ramp").0;
        let mid_x = foot - 10.0 - 100.0;
        assert_eq!(place(&mut a, e, mid_x, TEMPLATE_ISLAND, 2, 0.0), 0, "beside ramp: {}", a.issues());
        assert!(a.issues().is_empty(), "beside ramp issues: {}", a.issues());
    }

    {
        let (mut a, nb, _st, x, y) = end_island();
        let ext = [1.0, nb as f64, x, y, 0.0, 0.0, 0.0, x + 110.0, y, 1.0];
        assert_ne!(a.add_route(&ext, &[], 2, false), 0, "110 m rise should be refused");
        let kinds = a.issue_kinds();
        let lines: Vec<_> = kinds.lines().filter(|l| !l.trim().is_empty()).collect();
        assert_eq!(lines, vec!["Geom:RampTooShort:120"], "expected RampTooShort alone: {kinds}");
    }
}

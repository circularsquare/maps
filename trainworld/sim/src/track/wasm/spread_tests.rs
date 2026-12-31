//! T-3976: platforms take room (`Network::station_spread`): the station tool's templates give platforms faces, and a face
//! between two tracks pushes the tracks side by side apart.

use crate::track::wasm::test_util::lay_piece;
use super::draw::{TEMPLATE_ISLAND, TEMPLATE_SIDE};
use super::platpic::PICTURE_ROW;
use super::*;
use crate::track::geom;
use crate::track::wasm::test_util::api_rich as api;

#[test]
fn t6566_island_on_built_double_holds_until_construct() {
    use super::tests::offset_tests::{assert_rails_kept, snapshot_rails};
    use crate::track::wasm::test_util::{edge_at, scenes::{straight, station_named}};
    let scene = || {
        let s = straight(2, 3000.0, &[(300.0, "West"), (2700.0, "East")]);
        let mut a = s.a;
        let e = edge_at(&a, 1500.0);
        assert_eq!(a.set_tracks_way(&[e, e], &[0, 1], &[3, 3]), 0, "{}", a.issues());
        let l = a.new_line_id();
        assert_eq!(a.set_line_with_trains(l, &s.stations, 4, 2, 0, 6, 0, "Local".into()), 0, "{}", a.issues());
        (a, l)
    };
    let add = |a: &mut TrackApi, template| {
        let e = edge_at(a, 1500.0);
        assert_eq!(a.add_station_as(3, e, 1500.0, 0.0, 120, "Middle".into(), template, 2, 1500.0, 0.0), 0, "{}", a.issues());
        station_named(a, "Middle")
    };
    let (mut a, l) = scene();
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert!(a.w.svc.lines[l as usize].running);
    let e = edge_at(&a, 1500.0);
    // The game finishes pending train work before saving the line rates.
    let save = |a: &mut TrackApi| {
        a.settle_owed();
        a.save()
    };
    let before = save(&mut a);
    let record = a.w.net.edge_data(e);
    let rails = snapshot_rails(&a.w.net, 2.0);
    let m = add(&mut a, TEMPLATE_ISLAND);
    assert_eq!(a.w.net.edge_data(e), record);
    assert_rails_kept("unbuilt island", &a.w.net, &rails, 1.0);
    assert!(a.w.net.station_planned(m));
    assert!(a.w.net.stored_spread(m).is_empty());
    let held = save(&mut a);
    assert_eq!(a.undo(), 0);
    assert_eq!(save(&mut a), before);
    assert_eq!(a.redo(), 0);
    assert_eq!(save(&mut a), held);
    let quote: f64 = a.blueprint_cost_items().chunks_exact(7).map(|r| r[6]).sum();
    assert!((quote - 72.50733828916515).abs() < 1e-6, "{quote}");

    let split = a.w.net.spread_split(m);
    assert!((split.0 - 15.507338289165155).abs() < 1e-6 && split.0 == split.1);
    let (mut twin, _) = scene();
    let t = add(&mut twin, TEMPLATE_ISLAND);
    assert!(!twin.w.net.station_planned(t));
    assert_eq!(a.station_faces(m), twin.station_faces(t));
    let (a_edges, twin_edges) = (edges_of(&a, m), edges_of(&twin, t));
    assert_eq!(
        a_edges.iter().map(|&(k, e)| (k, e & 15)).collect::<Vec<_>>(),
        twin_edges.iter().map(|&(k, e)| (k, e & 15)).collect::<Vec<_>>(),
    );
    assert!(a_edges.iter().all(|&(_, e)| e & 48 != 0), "held unbuilt station edges must carry held bits: {a_edges:?}");
    assert!(twin_edges.iter().all(|&(_, e)| e & 48 == 0), "unheld unbuilt station edges must not carry held bits: {twin_edges:?}");
    let pick = |a: &mut TrackApi| {
        let rows = crate::track::wasm::test_util::pick_rows(a, e, 1500.0, 0.0, 120, TEMPLATE_ISLAND, 2, 1500.0, 0.0);
        rows[super::stations::STATION_PICK_HEADER..].chunks_exact(super::stations::STATION_PICK_STRIDE)
            .map(|r| (r[5], r[7])).collect::<Vec<_>>()
    };
    assert_eq!(pick(&mut a), pick(&mut twin));
    let clip = a.clip(&[e], &[m]);
    let mut pasted = api();
    assert_eq!(pasted.paste(&clip, crate::track::save::LEVEL), 0, "{}", pasted.issues());
    let p = station(&pasted);
    assert!(!pasted.w.net.station_planned(p));
    assert!(!pasted.w.net.stored_spread(p).is_empty());
    assert_eq!(pasted.station_faces(p), a.station_faces(m));

    let stopping = |a: &mut TrackApi, middle| {
        let stops = [station_named(a, "West"), middle, station_named(a, "East")];
        let id = a.new_line_id();
        assert_eq!(a.set_line_with_trains(id, &stops, 4, 2, 0, 6, 0, "Stops".into()), 0, "{}", a.issues());
        let path = a.w.net.line_data(id).unwrap().path;
        assert_eq!(a.undo(), 0);
        path
    };
    assert_eq!(stopping(&mut a, m), stopping(&mut twin, t));
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert!(edges_of(&a, m).iter().all(|&(_, e)| e & 48 == 0), "constructed station edges must clear held bits");
    assert!((quote - a.last_charge()).abs() < 1e-6);
    assert_eq!(twin.construct_all(), 0, "{}", twin.issues());
    assert_rails_kept("built twin", &a.w.net, &snapshot_rails(&twin.w.net, 2.0), 1.0);

    let (mut side, _) = scene();
    assert_eq!(side.construct_all(), 0);
    let s = add(&mut side, TEMPLATE_SIDE);
    assert!(!side.w.net.station_planned(s));
    assert_eq!(side.station_faces(s), side.station_faces(station_named(&side, "West")));

    // Constructing the piece alone makes the first island's curve real before the station is built.
    let lengthened = |build_piece: bool| {
        let mut a = straight(2, 3000.0, &[]).a;
        let m = add(&mut a, TEMPLATE_ISLAND);
        if build_piece {
            let e = edge_at(&a, 1500.0);
            assert_eq!(a.construct(&[e], &[]), 0, "{}", a.issues());
            assert!(a.w.net.edge_built[e as usize] && !a.w.net.station_built(m));
        }
        let old = a.w.net.stored_spread(m).to_vec();
        assert!(!old.is_empty());
        let rails = snapshot_rails(&a.w.net, 2.0);
        assert_eq!(a.set_station_props(m, 200, "Middle".into()), 0, "{}", a.issues());
        assert_eq!(a.w.net.station_planned(m), build_piece);
        if build_piece {
            assert_eq!(a.w.net.stored_spread(m), old);
            assert_rails_kept("piece built alone", &a.w.net, &rails, 1.0);
        }
        let planned = if build_piece { a.w.net.planned_spread(m).1 } else { a.w.net.station_spread(m) }.unwrap();
        assert_ne!(planned, old);
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        assert_eq!(a.w.net.stored_spread(m), planned);
        a
    };
    let built = lengthened(true);
    assert_rails_kept("lengthened twin", &built.w.net, &snapshot_rails(&lengthened(false).w.net, 2.0), 1.0);

    // T-7878: same with only room for 4 m (20 m from a neighbouring side station's platform): held, quoted at Construct's charge.
    {
        let mut a = api();
        let e = double_with_platform_ending_at_zero(&mut a);
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        let rails = snapshot_rails(&a.w.net, 2.0);
        assert_eq!(place(&mut a, e, 120.0, TEMPLATE_ISLAND, 2, 0.0), 0, "{}", a.issues());
        let st = station_on(&a, e);
        assert!(a.w.net.station_planned(st), "narrow island on built track is held");
        assert!(a.w.net.stored_spread(st).is_empty(), "built track unmoved while held");
        assert_rails_kept("held narrow island", &a.w.net, &rails, 1.0);
        let quote: f64 = a.blueprint_cost_items().chunks_exact(7).map(|r| r[6]).sum();
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        assert!((quote - a.last_charge()).abs() < 1e-6, "quote {quote} != charge {}", a.last_charge());
        let pushes = a.w.net.station_spread(st).unwrap();
        assert_eq!(pushes.len(), 2, "{pushes:?}");
        for p in &pushes {
            assert!(near(p.d.own_line_m().abs(), 2.0), "4 m island push = 2 m: {p:?}");
        }
    }
}

#[test]
fn t6566_legacy_platform_drops_its_plan_on_the_drawn_side() {
    use crate::track::world::Op;
    let mut a = api();
    let e = route(&mut a, 2);
    assert_eq!(place(&mut a, e, 2000.0, TEMPLATE_SIDE, 2, 0.0), 0, "{}", a.issues());
    let m = station(&a);
    let mut d = a.w.net.station_data(m).unwrap();
    for PlatformAt::On { face, .. } in d.at.all_mut() {
        *face = 0;
    }
    assert_eq!(a.run(Op::Station { node: m, data: Some(d) }), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let before = edges_of(&a, m);
    drag(&mut a, m, true);
    assert!(a.w.net.station_planned(m));
    drag(&mut a, m, false);
    assert!(!a.w.net.station_planned(m));
    assert_eq!(edges_of(&a, m), before);
}

#[test]
fn t6566_holding_either_partner_preserves_the_shared_curve() {
    use super::tests::offset_tests::{assert_rails_kept, snapshot_rails};
    for first in [true, false] {
        let mut a = api();
        let (p, q) = quad(&mut a);
        assert_eq!(place_on(&mut a, p, 2000.0, TEMPLATE_SIDE), 0, "{}", a.issues());
        assert_eq!(place_on(&mut a, q, 2030.0, TEMPLATE_SIDE), 0, "{}", a.issues());
        let (owner, partner) = (station_on(&a, p), station_on(&a, q));
        assert_eq!(a.construct(&[p, q], &[]), 0, "{}", a.issues());
        assert_eq!(a.w.net.stored_spread_group(partner), (owner, vec![owner, partner]));
        let old = a.w.net.stored_spread(owner).to_vec();
        let rails = snapshot_rails(&a.w.net, 2.0);
        let m = if first { owner } else { partner };
        assert_eq!(a.set_station_props(m, 300, "S".into()), 0, "{}", a.issues());
        assert!(a.w.net.fully_held(m));
        assert_eq!(a.w.net.stored_spread(owner), old);
        assert!(a.w.net.stored_spread(partner).is_empty());
        assert_rails_kept("held shared curve", &a.w.net, &rails, 1.0);
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        assert_ne!(a.w.net.stored_spread(owner), old);
    }
}

#[test]
fn t6566_unbuilt_leader_cannot_discount_a_built_partner() {
    let mut a = api();
    let (p, q) = quad(&mut a);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert_eq!(place_on(&mut a, p, 2000.0, TEMPLATE_ISLAND), 0, "{}", a.issues());
    assert_eq!(place_on(&mut a, q, 2030.0, TEMPLATE_ISLAND), 0, "{}", a.issues());
    let (held, built) = (station_on(&a, p), station_on(&a, q));
    assert_eq!(a.construct(&[], &[built]), 0, "{}", a.issues());
    drag(&mut a, built, false);
    assert_eq!(a.w.net.held_members(built, None).0, [held, built]);
    assert!(a.w.net.station_planned(built) && a.w.net.fully_held(held));
    let (op, _, _) = a.construct_batch(a.construct_ops(&[], &[built], &[])).unwrap();
    let trial = a.w.trial(op).unwrap();
    assert!(trial.built_after < trial.built_before);
    assert!(trial.rise.abs() < 1e-6, "shrink credited {}", trial.rise);
    assert_eq!(a.construct(&[], &[built]), 0, "{}", a.issues());
    assert!(a.w.net.spread_split(held).1 > 0.0);
    assert_eq!(a.w.net.built_spread_price(held), 0.0);
}

#[test]
fn t6566_mixed_held_group_has_one_price() {
    let mut a = api();
    let (p, q) = quad(&mut a);
    assert_eq!(place_on(&mut a, p, 2000.0, TEMPLATE_SIDE), 0, "{}", a.issues());
    let built = station_on(&a, p);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let platform = edges_of(&a, built)[0].0;
    assert_eq!(a.set_platform_edges(built, platform, 0.0, 1, 1), 0, "{}", a.issues());
    assert_eq!(place_on(&mut a, q, 2030.0, TEMPLATE_ISLAND), 0, "{}", a.issues());
    let held = station_on(&a, q);
    assert!(a.w.net.station_planned(built) && a.w.net.station_planned(held));
    let (members, full) = a.w.net.held_group(built, None).unwrap();
    assert_eq!(members, [built, held]);
    let sum: f64 = members.iter().map(|&m| a.w.net.spread_price(m)).sum();
    assert!((sum - full).abs() < 1e-6);
    let quote: f64 = a.blueprint_cost_items().chunks_exact(7).map(|r| r[6]).sum();
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert!((quote - a.last_charge()).abs() < 1e-6);
}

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
    let mut v: Vec<(usize, f64, f64)> = net.station_spread(station(a)).unwrap().iter().map(|p| (net.edge_recs[p.piece as usize].slot_of(p.key).unwrap() as usize, p.d.own_line_m(), p.l[0])).collect();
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
        pushes.iter_mut().find(|p| p.piece == e).unwrap().d += crate::track::lateral::LineOff::left(1.0);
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
        let op = Op::Batch(vec![props(&a, n, 200), shift(&a, n, e)]);
        check(&mut a, e, n, &op, op.clone());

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
    // Tracks 8 m and 9 m apart stay put for both islands and side platforms (T-7878).
    for spacing in [8.0, 9.0] {
        for (tracks, template) in [(2, TEMPLATE_ISLAND), (4, TEMPLATE_ISLAND), (4, TEMPLATE_SIDE)] {
            let mut c = api();
            c.set_track_spacing(spacing);
            let e = route(&mut c, tracks);
            assert_eq!(place(&mut c, e, 2000.0, template, tracks, 0.0), 0, "spacing={spacing} tracks={tracks} tpl={template}: {}", c.issues());
            assert!(c.w.net.station_spread(station(&c)).unwrap().is_empty(), "spacing={spacing} tracks={tracks} tpl={template} should not move");
        }
    }
    // T-7878 Finding 4: on a 4 m retry, outer gaps >= 8 m (8.4 m, under LANE_GAP_M) with platforms stay 8.4 m (do not shrink to 8 m).
    {
        let mut c = api();
        let k = c.w.net.k_at(0.0);
        let ys = [20.8, 12.4, 8.4, 0.0]; // gaps 8.4, 4.0, 8.4 m (left to right, all in one lanes_around run)
        let mut west = [0u32; 4];
        let mut east = [0u32; 4];
        for (i, &ym) in ys.iter().enumerate() {
            let y = ym * k;
            assert_eq!(c.add_route(&[0.0, 0.0, 0.0, y, 0.0, 0.0, 0.0, 2000.0, y, 0.0], &[], 1, false), 0, "{}", c.issues());
            east[i] = c.route_pieces[0];
            let j = c.w.net.edge_a[east[i] as usize];
            assert_eq!(c.add_route(&[1.0, j as f64, 0.0, y, 0.0, 0.0, 0.0, -2000.0, y, 0.0], &[], 1, false), 0, "{}", c.issues());
            west[i] = c.route_pieces[0];
        }
        // Blocking stations ending at x = 0 with zero spread (outer faces on west[1]/west[2], outer faces on west[0]/west[3]).
        assert_eq!(c.add_station_as(3, west[0], -100.0, ys[0] * k, 200, "W0".into(), TEMPLATE_SINGLE, 1, -100.0, (ys[0] + 1.0) * k), 0, "{}", c.issues());
        assert_eq!(c.add_station_as(3, west[3], -100.0, ys[3] * k, 200, "W3".into(), TEMPLATE_SINGLE, 1, -100.0, (ys[3] - 1.0) * k), 0, "{}", c.issues());
        assert_eq!(c.add_station_as(3, west[1], -100.0, ys[1] * k, 200, "W12".into(), TEMPLATE_SIDE, 2, -100.0, 10.4 * k), 0, "{}", c.issues());
        // Place islands in the outer 8.4 m gaps (no movement), then add a right-side edge on east[1] (into the middle 4 m gap):
        // 20 m from x = 0 -> 6 m fails NoRoomToSpread, 4 m retry widens middle to 8 m while outer 8.4 m gaps stay 8.4 m.
        assert_eq!(c.add_station_as(3, east[0], 120.0, ys[0] * k, 200, "S".into(), TEMPLATE_ISLAND, 4, 120.0, 10.4 * k), 0, "{}", c.issues());
        let st1 = station_on(&c, east[1]);
        let row1 = edges_of(&c, st1)[0].0;
        assert_eq!(c.set_platform_edges(st1, row1, 0.0, 1, 1), 0, "{}", c.issues());
        let y_at = |e: u32| {
            let key = c.w.net.edge_recs[e as usize].recs()[0].key;
            c.w.net.track_pos_at(e, key, 120.0).1 / k
        };
        let (g0, g1, g2) = (y_at(east[0]) - y_at(east[1]), y_at(east[1]) - y_at(east[2]), y_at(east[2]) - y_at(east[3]));
        assert!(near(g0, 8.4) && near(g1, 8.0) && near(g2, 8.4), "expected (8.4, 8.0, 8.4), got ({g0:.3}, {g1:.3}, {g2:.3})");
    }
}

fn double_with_platform_ending_at_zero(a: &mut TrackApi) -> u32 {
    let e = route(a, 2);
    let j = a.w.net.edge_a[e as usize];
    assert_eq!(a.add_route(&[1.0, j as f64, 0.0, 0.0, 0.0, 0.0, 0.0, -2000.0, 0.0, 0.0], &[], 2, false), 0, "{}", a.issues());
    let west = a.route_pieces[0];
    assert_eq!(place(a, west, -100.0, TEMPLATE_SIDE, 2, 0.0), 0, "{}", a.issues());
    e
}

/// T-4940: short of room, an S is shorter and laid for the speed its length allows, down to the track's minimum-radius
/// length; Side platforms move nothing, so they need no room.
#[test]
fn t4940_short_of_room_the_s_is_shorter_and_slower() {
    let mut a = api();
    let e = route(&mut a, 2);
    // the platforms from 150 to 350: 150 m to the piece's end at x = 0, 130 of it for the S (20 m from loose end)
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
    // A 15 m platform gap leaves 10 m for the S, under the 14.0 m a 2 m S needs at rail's 25 m minimum radius.
    let mut b = api();
    let e = double_with_platform_ending_at_zero(&mut b);
    assert_ne!(place(&mut b, e, 115.0, TEMPLATE_ISLAND, 2, 0.0), 0);
    assert!(b.issues().contains("NoRoomToSpread"), "{}", b.issues());
    assert_eq!(place(&mut b, e, 115.0, TEMPLATE_SIDE, 2, 0.0), 0, "{}", b.issues());
    // T-7878: 20 m to the next station fits at 8 m (±2 m), 100 m fits at 10 m (±3 m), and hover shifts match click's.
    for (gap_m, want_push) in [(20.0, 2.0), (100.0, 3.0)] {
        let mut c = api();
        let e = double_with_platform_ending_at_zero(&mut c);
        let mid = 100.0 + gap_m;
        let pv = c.preview_station_pick(e, mid, 0.0, 200, TEMPLATE_ISLAND, 2, mid, 0.0);
        assert_eq!(pv[0], 1.0, "gap={gap_m}: {}", c.issues());
        let pv_offs: Vec<f64> = pv[4..].chunks_exact(8).map(|r| r[6]).collect();
        assert_eq!(place(&mut c, e, mid, TEMPLATE_ISLAND, 2, 0.0), 0, "gap={gap_m}: {}", c.issues());
        let st = station_on(&c, e);
        let pushes = c.w.net.station_spread(st).unwrap();
        assert_eq!(pushes.len(), 2, "gap={gap_m}: {pushes:?}");
        for p in &pushes {
            assert!(near(p.d.own_line_m().abs(), want_push), "gap={gap_m}: {p:?}");
        }
        let click_offs = c.station_slot_offs(st);
        assert_eq!(pv_offs.len(), click_offs.len(), "gap={gap_m}");
        for (h, cl) in pv_offs.iter().zip(&click_offs) {
            assert!((h - cl).abs() < 1e-3, "gap={gap_m}: hover {h} != click {cl}");
        }
    }
}

/// Station `m`'s two platforms dragged between its tracks (an island), or back out to Side platforms.
fn drag(a: &mut TrackApi, m: u32, island: bool) {
    // (a track with no platform has a row with none)
    let rows: Vec<(u32, u8)> = edges_of(a, m).into_iter().filter(|r| r.1 != 0).collect();
    let (x, y) = if island { (0, 1) } else { (1, 0) };
    assert_eq!(a.set_platform_edges(m, rows[0].0, 0.0, x, y), 0, "{}", a.issues());
    assert_eq!(a.set_platform_edges(m, rows[1].0, 0.0, y, x), 0, "{}", a.issues());
}

fn t6557_double(a: &mut TrackApi, x: f64, end: f64, y: f64) -> u32 {
    assert_eq!(a.add_route(&[0.0, 0.0, x, y, 0.0, 0.0, 0.0, end, y, 0.0], &[], 2, false), 0, "{}", a.issues());
    a.route_pieces[0]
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

// T-4829: platforms dragged in the station panel's picture (a change of sides, `set_platform_edges`) on a constructed station
// are held until Construct (`face_plan`).

// T-5024: stations from before faces (`face == 0`) get their drawn side in the picture and can be edited like new ones.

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

    // 2. Parallel busway at y = -8 m (busways never join spreads: still refused)
    let mut b = api();
    let e = route(&mut b, 2);
    b.set_route_kind(4);
    assert_eq!(b.add_route(&[0.0, 0.0, 0.0, y, 0.0, 0.0, 0.0, 4000.0, y, 0.0], &[], 2, false), 0, "{}", b.issues());
    b.set_route_kind(0);
    assert_ne!(place(&mut b, e, 2000.0, TEMPLATE_ISLAND, 2, 0.0), 0);
    assert!(b.issues().contains("NoRoomToSpread"), "{}", b.issues());

    // 2b. T-6318: parallel tram double at y = -8 m is now pushed aside by the train island
    let mut tr = api();
    let e = route(&mut tr, 2);
    tr.set_route_kind(3);
    assert_eq!(tr.add_route(&[0.0, 0.0, 0.0, y, 0.0, 0.0, 0.0, 4000.0, y, 0.0], &[], 2, false), 0, "{}", tr.issues());
    let tram = (0..tr.w.net.edge_count() as u32).find(|&f| tr.w.net.edge_ok(f) && f != e).unwrap();
    tr.set_route_kind(0);
    assert_eq!(place(&mut tr, e, 2000.0, TEMPLATE_ISLAND, 2, 0.0), 0, "{}", tr.issues());
    let st = station_on(&tr, e);
    let pushes = tr.w.net.station_spread(st).unwrap();
    assert!(pushes.iter().any(|p| p.piece == tram && p.d.out() > 0.5), "tram pushed: {pushes:?}");

    // 3. Parallel heavy rail double at level +1 (overpass, 8 m higher): clears vertically
    let mut c = api();
    let e = route(&mut c, 2);
    assert_eq!(c.add_route(&[0.0, 0.0, 0.0, y, 1.0, 0.0, 0.0, 4000.0, y, 1.0], &[], 2, false), 0, "{}", c.issues());
    assert_eq!(place(&mut c, e, 2000.0, TEMPLATE_ISLAND, 2, 0.0), 0, "{}", c.issues());
}

#[test]
fn t6447_a_spread_never_runs_into_wide_spaced_track() {
    // The island moves the outer rail from -2 to -4 m (4 m retry) or -5 m (6 m), leaving 3 m at -17 or 7 m at -22 to the nearer busway lane.
    for (centre, clear) in [(-17.0, false), (-22.0, true)] {
        let mut a = api();
        let e = route(&mut a, 2);
        let y = centre * a.w.net.k_at(0.0);
        a.set_route_kind(4);
        a.set_track_spacing(20.0);
        assert_eq!(a.add_route(&[0.0, 0.0, 0.0, y, 0.0, 0.0, 0.0, 4000.0, y, 0.0], &[], 2, false), 0, "{}", a.issues());
        let bus = (0..a.w.net.edge_count() as u32).find(|&f| a.w.net.edge_ok(f) && f != e).unwrap();
        assert_eq!(a.w.net.edge_recs[bus as usize].outer_off_m(), 10.0);
        a.set_route_kind(0);
        let placed = place(&mut a, e, 2000.0, TEMPLATE_ISLAND, 2, 0.0) == 0;
        assert_eq!(placed, clear, "busway at {centre} m: {}", a.issues());
        if !clear {
            assert!(a.issues().contains("NoRoomToSpread"), "{}", a.issues());
        }
    }
    // T-6318: wide-spaced tram at -18 m (nearer rail at -8 m, 6 m from train's -2 m) is now pushed aside instead of refused.
    let mut a = api();
    let e = route(&mut a, 2);
    let y = -18.0 * a.w.net.k_at(0.0);
    a.set_route_kind(3);
    a.set_track_spacing(20.0);
    assert_eq!(a.add_route(&[0.0, 0.0, 0.0, y, 0.0, 0.0, 0.0, 4000.0, y, 0.0], &[], 2, false), 0, "{}", a.issues());
    let tram = (0..a.w.net.edge_count() as u32).find(|&f| a.w.net.edge_ok(f) && f != e).unwrap();
    a.set_route_kind(0);
    assert_eq!(place(&mut a, e, 2000.0, TEMPLATE_ISLAND, 2, 0.0), 0, "{}", a.issues());
    let st = station_on(&a, e);
    assert!(a.w.net.station_spread(st).unwrap().iter().any(|p| p.piece == tram && p.d.out() > 0.5));
}

/// T-5088: two stations on parallel pieces past `LANE_GAP_M` (8.6 m inner gap) cannot both push toward each other and
/// squeeze the gap below `TRACK_PITCH_M`.
#[test]
fn t5088_two_spreads_past_lane_gap_cannot_squeeze_gap_below_pitch() {
    let mut a = api();
    let k = a.w.net.k_at(0.0);
    let e1 = route(&mut a, 2);
    let y = -12.6 * k; // inner tracks 8.6 m apart (> LANE_GAP_M = 8.5 m); A's -3 m + B's +2 m (even at 4 m) leaves 3.6 m < 4 m
    assert_eq!(a.add_route(&[0.0, 0.0, 0.0, y, 0.0, 0.0, 0.0, 4000.0, y, 0.0], &[], 2, false), 0, "{}", a.issues());
    let e2 = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e) && e != e1).unwrap();
    assert_eq!(a.add_station_as(3, e1, 2000.0, 0.0, 200, "A".into(), TEMPLATE_ISLAND, 2, 2000.0, 0.0), 0, "{}", a.issues());
    // B opposite A pushes +3 m (or +2 m on 4 m retry) toward A's -3 m -> 3.6 m gap < 4 m: refused
    assert_ne!(a.add_station_as(3, e2, 2000.0, y, 200, "B".into(), TEMPLATE_ISLAND, 2, 2000.0, y), 0);
    assert!(a.issues().contains("NoRoomToSpread"), "{}", a.issues());
    // B clear of A's S-curve: succeeds
    assert_eq!(a.add_station_as(3, e2, 2600.0, y, 200, "B".into(), TEMPLATE_ISLAND, 2, 2600.0, y), 0, "{}", a.issues());
}

#[test]
fn t6395_a_branch_on_a_station_curve_matches_a_fresh_spread() {
    let (mut a, e, _, _) = island_across_joint();
    let snap = super::tests::offset_tests::snapshot_rails(&a.w.net, 2.0);
    let branch = [2.0, e as f64, 1060.0, 0.0, 0.0, 0.0, 0.0, 1460.0, 120.0, 0.0];
    assert_eq!(a.add_route(&branch, &[], 2, false), 0, "{}", a.issues());
    assert_branch_joined(&a, a.route_pieces[0]);
    super::tests::offset_tests::assert_rails_kept("station branch", &a.w.net, &snap, 1.0);

    // Joined tracks of 2+ track pieces beside a station meet after each edit there, a branch still planned too.
    use crate::track::lateral::{ramp_lens, LineOff, Shape, TrackEase};
    let apart = |net: &Network| net.unmet_joins(&net.stored_joins(), 1e-3).into_iter().map(|(join, rails, _)| (join, net.rail_gap_at_join(join[0], rails))).collect::<Vec<_>>();
    for tracks in [1, 2] {
        for built in [true, false] {
            let mut a = api();
            let e = route(&mut a, 2);
            assert_eq!(a.construct_all(), 0, "{}", a.issues());
            assert_eq!(place_on(&mut a, e, 2000.0, TEMPLATE_ISLAND), 0, "{}", a.issues());
            let st = station(&a);
            if built {
                assert_eq!(a.construct(&[], &[st]), 0, "{}", a.issues());
            }
            let host = crate::track::wasm::test_util::edge_at(&a, 2150.0);
            assert_eq!(a.add_route(&[2.0, host as f64, 2150.0, 0.0, 0.0, 0.0, 0.0, 2650.0, 120.0, 0.0], &[], tracks, false), 0, "{}", a.issues());
            let check = |a: &TrackApi, step: &str| {
                assert_eq!(apart(&a.w.net), [], "{tracks} tracks, station built {built}: {step}");
                assert_eq!(a.w.net.in_construct_layout(apart), [], "{tracks} tracks, station built {built}: {step}, as Construct lays it");
            };
            check(&a, "both there");
            assert_eq!(a.remove_station(st), 0, "{}", a.issues());
            check(&a, "station gone");
            assert_eq!(a.construct_all(), 0, "{}", a.issues());
            check(&a, "branch built");
        }
    }

    // The station planned, then the branch, then each built: the push runs on into the branch as into one constructed first,
    // with no bend where it leaves.
    let branched = |a: &mut TrackApi| {
        let host = crate::track::wasm::test_util::edge_at(a, 2210.0);
        assert_eq!(a.add_route(&[2.0, host as f64, 2210.0, 0.0, 0.0, 0.0, 0.0, 2710.0, 120.0, 0.0], &[], 2, false), 0, "{}", a.issues());
        a.route_pieces[0]
    };
    let laid = |a: &TrackApi, branch: u32| {
        let net = &a.w.net;
        let host = crate::track::wasm::test_util::edge_at(a, 2200.0);
        let mut pushes: Vec<_> = a.last_stations().iter().flat_map(|&st| net.stored_spread(st).to_vec()).filter(|p| p.piece == branch).map(|p| format!("{:?}", (p.key, p.s, p.d, p.l, p.v))).collect();
        pushes.sort();
        let rail = |e: u32, key: u8, at: f64| { let (x, y, _) = net.track_pos_at(e, key, at); (x, y) };
        let rails: Vec<_> = net.edge_recs[branch as usize].recs().iter().map(|r| (0..=200).map(|i| rail(branch, r.key, net.edge_len[branch as usize] * i as f64 / 200.0)).collect::<Vec<_>>()).collect();
        // (the rails' own direction, over 10 cm each side: `track_pos_at` gives the middle's)
        let dir = |p: (f64, f64), q: (f64, f64)| (q.1 - p.1).atan2(q.0 - p.0);
        for r in net.edge_recs[branch as usize].recs() {
            let start = rail(branch, r.key, 0.0);
            let (gap, turn) = net.edge_recs[host as usize].recs().iter().map(|h| {
                let end = rail(host, h.key, 2210.0);
                let turn = dir(start, rail(branch, r.key, 0.1)) - dir(rail(host, h.key, 2209.9), end);
                ((end.0 - start.0).hypot(end.1 - start.1), turn.abs())
            }).min_by(|p, q| p.0.total_cmp(&q.0)).unwrap();
            assert!(gap < 1e-3 && turn < 1e-3, "track {} leaves {gap} m off, with a bend of {turn} rad", r.key);
        }
        (pushes, rails)
    };
    let off = |a: &[Vec<(f64, f64)>], b: &[Vec<(f64, f64)>]| a.iter().flatten().zip(b.iter().flatten()).map(|(p, q)| (p.0 - q.0).hypot(p.1 - q.1)).fold(0.0, f64::max);
    let mut first = api();
    route(&mut first, 2);
    let branch = branched(&mut first);
    assert_eq!(first.construct_all(), 0, "{}", first.issues());
    let own_line = laid(&first, branch).1;
    let e = crate::track::wasm::test_util::edge_at(&first, 2000.0);
    assert_eq!(place_on(&mut first, e, 2000.0, TEMPLATE_ISLAND), 0, "{}", first.issues());
    assert_eq!(first.construct_all(), 0, "{}", first.issues());
    let (pushes, rails) = laid(&first, branch);
    assert_eq!(pushes.len(), 2, "{pushes:?}");

    let mut a = api();
    let e = route(&mut a, 2);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert_eq!(place_on(&mut a, e, 2000.0, TEMPLATE_ISLAND), 0, "{}", a.issues());
    let st = station(&a);
    let branch = branched(&mut a);
    for (step, build) in [("station built", vec![st]), ("branch built", vec![])] {
        assert_eq!(if build.is_empty() { a.construct_all() } else { a.construct(&[], &build) }, 0, "{step}: {}", a.issues());
        assert_eq!(apart(&a.w.net), [], "{step}");
        let now = laid(&a, branch);
        assert_eq!(now.0, pushes, "{step}: the branch is pushed as one constructed first");
        assert!(off(&now.1, &rails) < 1e-3, "{step}: {} m from the rails of one constructed first", off(&now.1, &rails));
    }
    assert!(off(&rails, &own_line) > 0.3, "the station moves the branch");
    assert_eq!(a.remove_station(st), 0, "{}", a.issues());
    assert_eq!(apart(&a.w.net), [], "station gone");
    let now = laid(&a, branch).1;
    assert!(off(&now, &own_line) < 1e-3, "station gone: {} m from the branch's own line", off(&now, &own_line));

    // A planned branch too tight to follow keeps its gap, and the station's edit goes through: made longer, or moved toward it.
    for moved in [false, true] {
        let mut a = api();
        let e = route(&mut a, 2);
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        assert_eq!(place_on(&mut a, e, 2000.0, TEMPLATE_ISLAND), 0, "{}", a.issues());
        let st = station(&a);
        assert_eq!(a.construct(&[], &[st]), 0, "{}", a.issues());
        let host = crate::track::wasm::test_util::edge_at(&a, 2190.0);
        a.set_route_tangent(true);
        a.set_design_speed(20.0);
        let (r, (sin, cos)) = (design_radius(20.0), 60f64.to_radians().sin_cos());
        let to = [2190.0 + r * sin + 60.0 * cos, r * (1.0 - cos) + 60.0 * sin];
        assert_eq!(a.add_route(&[2.0, host as f64, 2190.0, 0.0, 0.0, 0.0, 0.0, to[0], to[1], 0.0], &[], 2, false), 0, "{}", a.issues());
        assert_eq!(a.set_station_props(st, 240, "S".into()), 0, "{}", a.issues());
        assert_eq!(apart(&a.w.net), [], "room to follow");
        let eases = a.w.net.edge_recs[a.route_pieces[0] as usize].eases().to_vec();
        let (r, breaks) = TrackApi::collect_breaks(|| if moved {
            let r = a.move_node(st, 2020.0, 0.0);
            if r != 0 { return r; }
            let root = a.move_plan_groups()[1] as u32;
            a.construct_move_group(root)
        } else {
            a.set_station_props(st, 280, "S".into())
        });
        assert_eq!(r, 0, "moved {moved}: {}", a.issues());
        let branch = a.w.net.edge_a[a.route_pieces[0] as usize];
        assert!((moved && !breaks.is_empty() || breaks.len() == 2) && breaks.iter().all(|b| b.inv == "I8" && b.node == branch), "only the two joins left apart: {breaks:?}");
        let left = apart(&a.w.net);
        assert!(left.len() == 2 && left.iter().all(|x| x.1 > 0.5), "too tight to follow: {left:?}");
        assert_eq!(a.w.net.edge_recs[a.route_pieces[0] as usize].eases(), eases, "the branch stays");
    }

    // Rails a save has 3 m apart there meet with the next edit of the station, where the end once eased off is laid again.
    // A single onto a double keeps its lead.
    for (tracks, onward) in [(2, false), (2, true), (1, false)] {
        let (mut a, e, _, st) = island_across_joint();
        let far = if onward {
            (0..a.w.net.edge_count() as u32).find(|&p| a.w.net.edge_ok(p) && a.w.net.edge_a[p as usize] == a.w.net.edge_b[e as usize]).unwrap()
        } else {
            assert_eq!(a.add_route(&[2.0, e as f64, 1060.0, 0.0, 0.0, 0.0, 0.0, 1460.0, 120.0, 0.0], &[], tracks, false), 0, "{}", a.issues());
            a.route_pieces[0]
        };
        let mut data = a.w.net.edge_data(far).unwrap();
        let len = a.w.net.edge_len[far as usize];
        let mut eases = data.tracks.eases().to_vec();
        let off = [3.0, 0.0];
        eases.extend(data.tracks.recs().iter().map(|r| TrackEase::slide_to_end(r.key, off.map(LineOff::left), [0.0, len], ramp_lens(off, len, |_| true), Shape::Smooth)));
        data.tracks.set_eases(eases);
        a.w.apply_and_derive(crate::track::wasm::test_util::from_old_save(far, data)).unwrap();
        let label = format!("{tracks} tracks, onward {onward}");
        let state = |a: &TrackApi| (apart(&a.w.net), a.w.net.edge_recs.iter().map(|t| t.eases().to_vec()).collect::<Vec<_>>());
        let was = state(&a);
        assert_eq!(was.0.len(), if tracks == 2 { 2 } else { 0 }, "{label}");
        assert!(was.0.iter().all(|x| (x.1 - 3.0).abs() < 0.01), "{label}: {:?}", was.0);
        assert_eq!(a.set_station_props(st, 180, "S".into()), 0, "{}", a.issues());
        let now = state(&a);
        assert_eq!(now.0, [], "{label}");
        let changed: Vec<usize> = (0..now.1.len()).filter(|&p| now.1[p] != was.1[p]).collect();
        assert_eq!(changed, if tracks == 2 { vec![far as usize] } else { vec![] }, "{label}: only the end once eased off moves");
        assert_eq!(a.undo(), 0, "{}", a.issues());
        assert_eq!(state(&a), was, "{label}: undone");
    }

    // At a fork whose station side was eased off and meets one leg there, the other leg is laid to it.
    let (mut a, e, j, st) = island_across_joint();
    let on = (0..a.w.net.edge_count() as u32).find(|&p| a.w.net.edge_ok(p) && a.w.net.edge_a[p as usize] == j).unwrap();
    assert_eq!(a.add_route(&[1.0, j as f64, 1080.0, 0.0, 0.0, 0.0, 0.0, 1480.0, 120.0, 0.0], &[], 2, false), 0, "{}", a.issues());
    for (p, off) in [(e, [0.0, 3.0]), (a.route_pieces[0], [3.0, 0.0])] {
        let mut data = a.w.net.edge_data(p).unwrap();
        let len = a.w.net.edge_len[p as usize];
        let mut eases = data.tracks.eases().to_vec();
        eases.extend(data.tracks.recs().iter().map(|r| TrackEase::slide_to_end(r.key, off.map(LineOff::left), [0.0, len], ramp_lens(off, len, |_| true), Shape::Smooth)));
        data.tracks.set_eases(eases);
        a.w.apply_and_derive(crate::track::wasm::test_util::from_old_save(p, data)).unwrap();
    }
    let was = apart(&a.w.net);
    assert!(was.len() == 2 && was.iter().all(|x| (x.1 - 3.0).abs() < 0.01), "fork: {was:?}");
    let eases = |a: &TrackApi, p: u32| a.w.net.edge_recs[p as usize].eases().to_vec();
    let kept = eases(&a, e);
    assert_eq!(a.set_station_props(st, 180, "S".into()), 0, "{}", a.issues());
    assert_eq!(apart(&a.w.net), [], "fork");
    assert_eq!(eases(&a, e), kept, "fork: the station's own piece stays");
    assert!(!eases(&a, on).is_empty(), "fork: the leg that was apart follows");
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
    assert!(a.w.net.spread_push_at(e1, k0, a.w.net.edge_len[e1 as usize], &[]).own_line_m().abs() > 0.1, "joint must be inside S");
    assert!(a.w.net.spread_push_at(e1, k0, 1060.0, &[]).own_line_m().abs() > 0.1, "60 m past platform must be inside S");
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
        assert!(p.d.gap(q.d).abs() < 0.01, "{label}");
        for i in 0..2 {
            assert!((p.s[i] - q.s[i]).abs() < 0.01 && (p.l[i] - q.l[i]).abs() < 0.01, "{label}");
        }
    }
}

fn quad_island_end() -> (TrackApi, u32, u32, u32, f64, Vec<u8>) {
    let fixture = quad_end(TEMPLATE_ISLAND);
    let (a, e1, _, _, len, keys) = &fixture;
    assert!(a.w.net.spread_push_at(*e1, keys[0], *len, &[]).own_line_m().abs() > 0.1, "quad end j must be inside station curve");
    fixture
}

fn bare_quad(end: f64) -> (TrackApi, u32) {
    let mut a = api();
    assert_eq!(a.add_route(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, end, 0.0, 0.0], &[], 4, false), 0, "{}", a.issues());
    let e1 = a.route_pieces[0];
    (a, e1)
}

fn quad_end(template: u8) -> (TrackApi, u32, u32, u32, f64, Vec<u8>) {
    let (mut a, e1) = bare_quad(1035.0);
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
        .filter(|p| p.piece == pe1 && p.d.out() > 1e-6)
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
    let pt = b.w.net.rail(eb, b.w.net.edge_recs[eb as usize].recs()[0].key).point(len_b);
    let pick = [pt[0], pt[1], f64::NAN, f64::NAN];
    b.set_route_join(&pick);
    let pv = b.preview_route(&single_ext, &[], 1, false);
    assert!(b.issues().is_empty(), "{}", b.issues());
    let ghost = super::tests::offset_tests::preview_polylines(&pv, &b.preview_speeds)[0][0];
    b.set_route_join(&pick);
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

fn assert_island_room(a: &TrackApi, e: u32) {
    use crate::track::params::{PLATFORM_STRIP_M, TRACK_PITCH_M};
    let net = &a.w.net;
    let tracks = net.edge_recs[e as usize].recs();
    let gap = net.track_off_at(e, tracks[0].key, 2000.0).own_line_m() - net.track_off_at(e, tracks[1].key, 2000.0).own_line_m();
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
    d.tracks = d.tracks.without(&[2], a.w.net.right_hand, a.w.net.side_near(e));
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
    assert!(near(pushes[0].d.own_line_m(), 6.0), "{pushes:?}");
    assert_island_room(&a, e);
    let kept = snapshot_rails(&a.w.net, 10.0);
    let (quote, charge) = paid(&mut a);
    assert!((quote - charge).abs() < 1e-6, "quoted {quote}, charged {charge}");
    assert_rails_kept("t6610 Construct", &a.w.net, &kept, 1.0);
    assert_island_room(&a, e);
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

/// The anchor that is not `s`.
fn other_anchor(a: &TrackApi, s: u32) -> u32 {
    (0..a.w.net.node_count() as u32).find(|&n| a.w.net.node_ok(n) && a.w.net.anchor_of(n).is_some() && n != s).unwrap()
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

#[test]
fn t6479_station_start() {
    use crate::track::ends::MEET_M;
    fn points(block: &[f64]) -> &[f64] {
        &block[5 + 4 * block[3] as usize..]
    }
    for n in [2, 4] {
        let mut a = if n == 4 {
            super::test_util::scenes::straight(4, 1000.0, &[(930.0, "East")]).a
        } else {
            let mut a = api();
            let e = route(&mut a, 2) as usize;
            assert_eq!(a.add_station_as(1, a.w.net.edge_b[e], 0.0, 0.0, 200, "East".into(), TEMPLATE_ISLAND, 2, a.w.net.edge_len[e], 0.0), 0, "{}", a.issues());
            a
        };
        let net = &a.w.net;
        let e = (0..net.edge_count() as u32).filter(|&e| net.edge_ok(e)).max_by_key(|&e| net.node_x[net.edge_b[e as usize] as usize] as i64).unwrap();
        let nb = net.edge_b[e as usize];
        let len = net.edge_len[e as usize];
        let (x, y) = (net.node_x[nb as usize], net.node_y[nb as usize]);
        assert!(net.piece_tracks(e).any(|t| {
            let r = net.track_rail(t);
            r.off_at(len).gap(r.own).abs() > crate::track::ends::MEET_M
        }));
        for tracks in (2..=n).step_by(2) {
            a.set_route_tangent(true);
            a.set_design_speed(160.0);
            let mut previous = vec![];
            for (distance, angle) in [(600.0, 0.0_f64), (400.0, 0.0), (600.0, 30.0), (30.0, 0.0)] {
                let (sin, cos) = angle.to_radians().sin_cos();
                let (tx, ty) = (x + distance * cos, y + distance * sin);
                a.set_route_pick(&[e as f64, 0.0, len, -1.0, -1.0, -1.0, f64::NAN, -1.0]);
                let pv = a.preview_route(&[1.0, nb as f64, x, y, 0.0, 0.0, 0.0, tx, ty, 0.0], &[], tracks, false);
                let case = format!("{n} -> {tracks}, {distance} m, {angle} degrees");
                let rows = a.preview_start_rows();
                assert_eq!(rows.len(), tracks as usize * draw::START_ROW, "{case}: {}", a.issues());
                if distance == 30.0 {
                    assert!(a.preview_off_line(), "{case}");
                    continue;
                }
                assert!(!a.preview_off_line(), "{case}: {rows:?}");
                let v = &pv[5..];
                let arc = a.route_arc();
                let dir = if arc.is_empty() {
                    (v[5] - v[1]).atan2(v[4] - v[0])
                } else {
                    let (rx, ry) = (v[0] - arc[0], v[1] - arc[1]);
                    let sign = if -ry * (v[4] - v[0]) + rx * (v[5] - v[1]) < 0.0 { -1.0 } else { 1.0 };
                    (sign * rx).atan2(-sign * ry)
                };
                let start = if distance == 400.0 { &previous } else { &rows };
                let g = stroke::ghost_tangent(v[0], v[1], dir, tx, ty, 0.0, false, 160.0, 0, false, tracks, TRACK_PITCH_M, start);
                assert!(!g.is_empty(), "{case}: heading {dir}, start {start:?}");
                assert_eq!(g[4] != 0.0, a.preview_member(), "{case}");
                let b = 6 + g[5] as usize;
                let breaks = |s: &[f64]| s.iter().enumerate().filter_map(|(i, &v)| (v < 0.0).then_some(i)).collect::<Vec<_>>();
                let speeds: Vec<_> = a.preview_render_speeds().into_iter().map(f64::from).collect();
                assert_eq!(breaks(&g[6..b]), breaks(&speeds), "{case}");
                let (p, q) = (points(&pv), points(&g[b..]));
                assert_eq!(p.len(), q.len(), "{case}");
                for (p, q) in p.chunks_exact(3).zip(q.chunks_exact(3)) {
                    assert!((p[0] - q[0]).hypot(p[1] - q[1]) <= MEET_M, "{case}: {p:?} vs {q:?}");
                }
                previous = rows;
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
        let g = stroke::ghost_tangent(v[0], v[1], dir, tx, y, 0.0, false, 160.0, 0, false, 1, TRACK_PITCH_M, &[]);
        assert!(a.preview_start_rows().is_empty());
        let first = |block: &[f64]| {
            let i = 5 + 4 * block[3] as usize;
            (block[i], block[i + 1])
        };
        let (px, py) = first(&pv);
        let (gx, gy) = first(&g[6 + g[5] as usize..]);
        let gap = (px - gx).hypot(py - gy);
        assert!(gap <= MEET_M, "spread={spread}, gap={gap} m");
        assert!(!a.preview_off_line());
    }
    assert_tightest_tangents_are_accepted();
    assert_first_curves_have_the_design_radius();
    assert_a_wider_first_curve_leaves_the_next_corner_its_own();
    assert_first_curves_stay_near_the_click_and_on_the_track();
    assert_a_moved_end_gets_a_curve_over_the_auto_limit();
    assert_clicks_inside_the_tightest_circle_are_refused();
    assert_ghost_tangent_uses_route_min_radius();
}

fn assert_ghost_tangent_uses_route_min_radius() {
    use crate::track::ends::MEET_M;
    let cases = [
        (TrackKind::Regular, 4, 4.0, 20.0, 80.0, 31.0),
        (TrackKind::Regular, 2, 12.0, 20.0, 80.0, 31.0),
        (TrackKind::Regular, 2, 4.0, 20.0, 80.0, 29.0),
        (TrackKind::Tram, 4, 10.0, 20.0, 80.0, 30.0),
        (TrackKind::Tram, 4, 4.0, 20.0, 80.0, 29.0),
        (TrackKind::Maglev, 4, 4.0, 20.0, 250.0, 106.0),
        (TrackKind::Maglev, 2, 8.0, 20.0, 250.0, 104.0),
        (TrackKind::Maglev, 2, 4.0, 20.0, 250.0, 100.0),
    ];
    for (kind, tracks, pitch, kmh, dist, expected_r) in cases {
        let mut a = api();
        a.set_route_kind(kind as u8);
        a.set_route_hsr(kind.is_hsr());
        a.set_track_spacing(pitch);
        a.set_route_tangent(true);
        a.set_design_speed(kmh);
        let e = route(&mut a, tracks);
        let nb = a.w.net.edge_b[e as usize];
        let (x, y) = (a.w.net.node_x[nb as usize], a.w.net.node_y[nb as usize]);
        let (tx, ty) = (x, y + dist);
        let pv = a.preview_route(&[1.0, nb as f64, x, y, 0.0, 0.0, 0.0, tx, ty, 0.0], &[], tracks, false);
        let case = format!("{kind:?} x{tracks} pitch={pitch} kmh={kmh} d={dist}");
        assert_eq!(pv[0], 1.0, "{case}: preview refused: {}", a.issues());
        let arc = a.route_arc();
        assert!((arc[2] - expected_r).abs() < 1e-6, "{case}: worker arc radius {} != {expected_r}", arc[2]);
        let g = stroke::ghost_tangent(x, y, 0.0, tx, ty, 0.0, false, kmh, kind as u8, kind.is_hsr(), tracks, pitch, &[]);
        assert!(!g.is_empty(), "{case}: empty ghost");
        assert!((g[3] - expected_r).abs() < 1e-6, "{case}: ghost arc radius {} != {expected_r}", g[3]);
        assert!((g[3] - arc[2]).abs() < 1e-6, "{case}: ghost {} != worker {}", g[3], arc[2]);
        let b = 6 + g[5] as usize;
        let nv = pv[3] as usize;
        assert_eq!(g[b + 3] as usize, nv, "{case}: vertex count");
        assert_eq!(g[4] != 0.0, a.preview_member(), "{case}: member flag");
        for i in 0..nv {
            let (px, py) = (pv[5 + 4 * i], pv[5 + 4 * i + 1]);
            let (gx, gy) = (g[b + 5 + 4 * i], g[b + 5 + 4 * i + 1]);
            assert!((px - gx).hypot(py - gy) < 1e-6, "{case}: vertex {i}: ({px},{py}) vs ({gx},{gy})");
        }
        let pp = &pv[5 + 4 * nv..];
        let gp = &g[b + 5 + 4 * nv..];
        assert_eq!(pp.len(), gp.len(), "{case}: point count");
        // `preview_route_pieces` emits tracks in `compile::layout` order; `ghost_tangent` emits slot order.
        fn split_tracks<'a>(pts: &'a [f64], speeds: &[f64]) -> Vec<&'a [f64]> {
            let mut out = vec![];
            let mut from = 0;
            for (k, &v) in speeds.iter().enumerate() {
                if v < 0.0 {
                    out.push(&pts[from * 3..(k + 1) * 3]);
                    from = k + 1;
                }
            }
            out.push(&pts[from * 3..]);
            out.sort_by(|a, b| a[0].total_cmp(&b[0]).then_with(|| a[1].total_cmp(&b[1])));
            out
        }
        let ps: Vec<f64> = a.preview_render_speeds().into_iter().map(f64::from).collect();
        let (pt, gt) = (split_tracks(pp, &ps), split_tracks(gp, &g[6..b]));
        assert_eq!(pt.len(), gt.len(), "{case}: track count");
        for (p_trk, g_trk) in pt.iter().zip(&gt) {
            assert_eq!(p_trk.len(), g_trk.len(), "{case}: track point count");
            for (p, q) in p_trk.chunks_exact(3).zip(g_trk.chunks_exact(3)) {
                assert!((p[0] - q[0]).hypot(p[1] - q[1]) <= MEET_M, "{case}: {p:?} vs {q:?}");
            }
        }
    }
    // Carried-on 4-track end with eases while requesting 2 tracks uses the carried-on width for min radius.
    let mut a = super::test_util::scenes::straight(4, 1000.0, &[(930.0, "East")]).a;
    let e = (0..a.w.net.edge_count() as u32).filter(|&e| a.w.net.edge_ok(e)).max_by_key(|&e| a.w.net.node_x[a.w.net.edge_b[e as usize] as usize] as i64).unwrap();
    let nb = a.w.net.edge_b[e as usize];
    let (x, y) = (a.w.net.node_x[nb as usize], a.w.net.node_y[nb as usize]);
    a.set_route_tangent(true);
    a.set_design_speed(20.0);
    let pv = a.preview_route(&[1.0, nb as f64, x, y, 0.0, 0.0, 0.0, x, y + 80.0, 0.0], &[], 2, false);
    let rows = a.preview_start_rows();
    assert_eq!(rows.len(), 4 * draw::START_ROW, "carried 4-track start_rows: {rows:?}");
    let arc = a.route_arc();
    assert!((arc[2] - 31.0).abs() < 1e-6, "carried 4-track worker arc radius {}", arc[2]);
    let v = &pv[5..];
    let g = stroke::ghost_tangent(v[0], v[1], 0.0, x, y + 80.0, 0.0, false, 20.0, 0, false, 2, TRACK_PITCH_M, &rows);
    assert!(!g.is_empty(), "carried 4-track empty ghost");
    assert!((g[3] - 31.0).abs() < 1e-6, "carried 4-track ghost arc radius {} != 31.0", g[3]);

    // T-8144: scaled (Mercator) frame at high latitude at the smallest radius is accepted and laid >= cap.
    {
        let mut a = api();
        a.w = TrackWorld::new(Network::new(10.0, 60.0, true));
        a.set_route_tangent(true);
        a.set_design_speed(20.0);
        let p = a.from_lonlat(10.0, 60.0);
        let k = a.w.net.k_at(p[1]);
        assert_eq!(a.add_route(&[0.0, 0.0, p[0], p[1], 0.0, 0.0, 0.0, p[0] + 200.0 * k, p[1], 0.0], &[], 4, false), 0, "{}", a.issues());
        let nb = a.route_end();
        let (x, y) = (a.w.net.node_x[nb as usize], a.w.net.node_y[nb as usize]);
        let ends = [1.0, nb as f64, x, y, 0.0, 0.0, 0.0, x, y + 80.0 * k, 0.0];
        let pv = a.preview_route(&ends, &[], 4, false);
        assert_eq!(pv[0], 1.0, "scaled 60N 4-track preview refused: {}", a.issues());
        assert_eq!(a.add_route(&ends, &[], 4, false), 0, "scaled 60N 4-track add_route: {}", a.issues());
        let ne = a.w.net.edge_count() as u32 - 1;
        let pis = a.edge_pis(ne);
        assert!(!pis.is_empty(), "scaled 60N 4-track has corners");
        for row in pis.chunks_exact(EDGE_PI_N) {
            assert!(row[3] >= 31.0 - 1e-6, "scaled 60N 4-track laid radius {} < 31 m", row[3]);
        }
    }
}

/// T-8189: where the design radius's curve fits off a track end, drawing in Corners mode and moving an end lay that curve.
fn assert_first_curves_have_the_design_radius() {
    use crate::track::wasm::test_util::{at_node, ends, free};
    let cases = [
        (TrackKind::Regular, 1, 20.0),
        (TrackKind::Regular, 2, 20.0),
        (TrackKind::Regular, 4, 20.0),
        (TrackKind::Maglev, 2, 20.0),
        (TrackKind::HighSpeed, 2, 20.0),
        (TrackKind::Regular, 2, 160.0),
        (TrackKind::Regular, 2, 200.0),
        (TrackKind::HighSpeed, 2, 320.0),
    ];
    let (mut tried, mut wrong) = (0, vec![]);
    for (kind, tracks, kmh) in cases {
        for scaled in [false, true] {
            for i in 0..24 {
                let mut a = api();
                if scaled {
                    a.w = TrackWorld::new(Network::new(10.0, 60.0, true));
                }
                a.set_route_kind(kind as u8);
                a.set_route_hsr(kind.is_hsr());
                a.set_route_tangent(false);
                a.set_design_speed(kmh);
                let cap = design_radius(kmh).max(draw::route_min_radius(kind, tracks, TRACK_PITCH_M));
                let o = if scaled { a.from_lonlat(10.0, 60.0) } else { vec![0.0, 0.0] };
                let k = a.w.net.k_at(o[1]);
                // Round the circle by `turn`, then straight on for 3 to 40 radii: the first curve fits, whatever lays it.
                let dir = 0.37 + i as f64 * 1.7;
                let turn = f64::to_radians(0.2 * 750f64.powf(i as f64 / 23.0)) * if i % 2 == 0 { 1.0 } else { -1.0 };
                let on = 3.0 * (40.0f64 / 3.0).powf((i * 7 % 24) as f64 / 23.0) * cap * k;
                let walk = |(x, y, th): (f64, f64, f64), turn: f64, on: f64| {
                    let (r, to) = (cap * k * turn.signum(), th + turn);
                    (x + r * (to.sin() - th.sin()) + on * to.cos(), y - r * (to.cos() - th.cos()) + on * to.sin(), to)
                };
                let from = (o[0], o[1], dir);
                let at = |p: (f64, f64, f64)| free(p.0, p.1);
                let lay = |a: &mut TrackApi, p, q| assert_eq!(a.add_route(&ends(p, q), &[], tracks, false), 0, "{kind:?} x{tracks} {kmh} km/h: {}", a.issues());
                lay(&mut a, at(walk(from, 0.0, -20.0 * cap * k)), at(from));
                let start = at_node(&a, a.route_end());
                let to = walk(from, turn, on);
                // Another curve onto track, the same way (U) or the other way (S).
                let beyond = walk(to, turn * if i % 4 < 2 { 0.8 } else { -0.8 }, 0.0);
                let mut check = |how: &str, radii: Vec<f64>, corners: usize, issues: String| {
                    tried += 1;
                    // (only the smallest radius is ever refused: a wide curve may lose a hair to the grid)
                    let least = if kmh == 20.0 { cap - 1e-6 } else { cap * 0.99999 };
                    if radii.len() != corners || radii.iter().any(|&r| r < least || r > cap + 1e-6) {
                        wrong.push(format!("{kind:?} x{tracks} {kmh} km/h scaled={scaled}, {how}, {:.2} degrees: {radii:?} of {cap}, {issues}", turn.to_degrees()));
                    }
                };
                let drawn = |a: &mut TrackApi, b| {
                    let pv = a.preview_route(&ends(start, b), &[], tracks, false);
                    let n = if pv[0] == 1.0 { pv[3] as usize } else { 0 };
                    (0..n).map(|j| pv[5 + 4 * j + 2]).filter(|&r| r > 0.0).collect::<Vec<_>>()
                };
                let radii = drawn(&mut a, at(to));
                check("open ground", radii, 1, a.issues());
                lay(&mut a, at(beyond), at(walk(beyond, 0.0, 20.0 * cap * k)));
                let far = a.w.net.edge_a[a.route_pieces[0] as usize];
                let onto = at_node(&a, far);
                let radii = drawn(&mut a, onto);
                check("onto track", radii, 2, a.issues());
                // A straight piece off the track, its free end then moved to the click.
                lay(&mut a, start, at(walk(from, 0.0, on)));
                let (e, n) = (a.route_pieces[0], a.route_end());
                let moved = a.move_node(n, to.0, to.1) == 0;
                let radii = if moved { a.w.net.fit_shape(&a.w.net.edge_line(e).v).radius } else { vec![] };
                check("an end moved", radii.into_iter().filter(|&r| r > 0.0).collect(), 1, a.issues());
            }
        }
    }
    assert!(wrong.is_empty(), "{} of {tried} refused or not the design radius:\n{}", wrong.len(), wrong[..wrong.len().min(25)].join("\n"));
}

/// T-8189: the first curve is no wider where that would make the next clicked corner's curve tighter.
fn assert_a_wider_first_curve_leaves_the_next_corner_its_own() {
    use crate::track::wasm::test_util::{at_node, ends, free};
    let mut a = api();
    a.set_route_tangent(false);
    a.set_design_speed(100.0);
    let dir = 0.915f64;
    assert_eq!(a.add_route(&ends(free(-900.0 * dir.cos(), -900.0 * dir.sin()), free(0.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    let start = at_node(&a, a.route_end());
    let pv = a.preview_route(&ends(start, free(1909.35, 1186.948)), &[261.262, 242.963, 0.0, 0.0, 1218.443, 468.195, 0.0, 0.0], 2, false);
    assert_eq!((pv[0], pv[3]), (1.0, 5.0), "{}", a.issues());
    // with the first curve at the 702 m asked for, 587 m
    assert!(pv[5 + 4 * 2 + 2] > 604.0, "the next corner's curve is {} m", pv[5 + 4 * 2 + 2]);
}

/// T-8189: a turn whose full curve would have its corner over 1.5 times the click's distance away stays as it was laid, and
/// in the far north a curve off track that runs on through the node starts at the node (else it lies on that track).
fn assert_first_curves_stay_near_the_click_and_on_the_track() {
    use crate::track::wasm::test_util::{at_node, ends, free};
    let mut a = api();
    a.set_route_tangent(false);
    a.set_design_speed(60.0);
    assert_eq!(a.add_route(&ends(free(-900.0, 0.0), free(0.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    let start = at_node(&a, a.route_end());
    let t = 135f64.to_radians();
    assert_eq!(a.add_route(&ends(start, free(800.0 * t.cos(), 800.0 * t.sin())), &[], 2, false), 0, "{}", a.issues());
    let line = a.w.net.edge_line(a.route_pieces[0]);
    let (corner, radius) = (line.v[1].corner().x, a.w.net.fit_shape(&line.v).radius[1]);
    assert!((corner - 240.0).abs() < 0.01 && (75.0..77.0).contains(&radius), "the corner is {corner} m out, its curve {radius} m");

    // (90 degrees off to a point 2.2 or 2.5 radii away: turns of 146 and 132 degrees)
    for (lat, radii) in [(60.0, 2.2), (70.0, 2.5)] {
        let mut a = api();
        a.w = TrackWorld::new(Network::new(10.0, lat, true));
        a.set_route_kind(TrackKind::HighSpeed as u8);
        a.set_route_hsr(true);
        a.set_route_tangent(false);
        a.set_design_speed(320.0);
        let o = a.from_lonlat(10.0, lat);
        let east = |m: f64| free(o[0] + m, o[1]);
        assert_eq!(a.add_route(&ends(east(-2000.0), east(0.0)), &[], 2, false), 0, "{}", a.issues());
        let start = at_node(&a, a.route_end());
        assert_eq!(a.add_route(&ends(start, east(2000.0)), &[], 2, false), 0, "{}", a.issues());
        let cap = design_radius(320.0);
        let south = free(o[0], o[1] - radii * cap * a.w.net.k_at(o[1]));
        assert_eq!(a.add_route(&ends(start, south), &[], 2, false), 0, "{lat} north, {radii} radii away: {}", a.issues());
        let radius = a.w.net.fit_shape(&a.w.net.edge_line(a.route_pieces[0]).v).radius[1];
        assert!(radius >= 0.99999 * cap, "{lat} north, {radii} radii away: {radius} of {cap} m");
    }
}

/// T-8189: a moved end's curve may be wider than the 1,796 m an auto corner takes, which the piece's other corner keeps.
fn assert_a_moved_end_gets_a_curve_over_the_auto_limit() {
    use crate::track::wasm::test_util::{at_node, ends, free};
    let mut a = api();
    a.set_route_kind(TrackKind::HighSpeed as u8);
    a.set_route_hsr(true);
    a.set_route_tangent(false);
    a.set_design_speed(160.0);
    let t = 80f64.to_radians();
    let on = |m: f64| (6000.0 + m * t.cos(), m * t.sin());
    let (b, c) = (on(4300.0), on(7000.0));
    assert_eq!(a.add_route(&ends(free(-900.0, 0.0), free(0.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    let start = at_node(&a, a.route_end());
    assert_eq!(a.add_route(&ends(free(b.0, b.1), free(c.0, c.1)), &[], 2, false), 0, "{}", a.issues());
    let joint = a.w.net.edge_a[a.route_pieces[0] as usize];
    let end = at_node(&a, joint);
    assert_eq!(a.add_route(&ends(start, end), &[6000.0, 0.0, 0.0, 0.0], 2, false), 0, "{}", a.issues());
    let e = a.route_pieces[0];
    a.set_design_speed(200.0);
    assert_eq!(a.move_node(joint, b.0 - 300.0, b.1), 0, "{}", a.issues());
    let radii = a.w.net.fit_shape(&a.w.net.edge_line(e).v).radius;
    assert!((radii[1] - R_CAP).abs() < 1e-6 && radii[2] >= 0.99999 * design_radius(200.0), "{radii:?}");
}

/// T-8144: a click that itself needs a circle tighter than the smallest radius is refused, from legs 5 mm too short for
/// that radius on; one with less missing is laid at the smallest radius itself.
fn assert_clicks_inside_the_tightest_circle_are_refused() {
    for (kind, tracks) in [(TrackKind::Regular, 4), (TrackKind::HighSpeed, 2), (TrackKind::Maglev, 2)] {
        let r = draw::route_min_radius(kind, tracks, TRACK_PITCH_M);
        for deg in [80f64, 8.0] {
            let mut a = api();
            a.set_route_kind(kind as u8);
            a.set_route_hsr(kind.is_hsr());
            a.set_route_tangent(true);
            a.set_design_speed(20.0);
            let e = route(&mut a, tracks);
            let n = a.w.net.edge_b[e as usize];
            let (x, turn) = (a.w.net.node_x[n as usize], deg.to_radians());
            let (mut laid, mut refused) = ((0.0, vec![]), f64::INFINITY);
            for i in 0..25 {
                let t = r * (turn / 2.0).tan() - 0.0005 * i as f64;
                let (dx, dy) = (quant(t + t * turn.cos()), quant(t * turn.sin()));
                // what the legs lack once the corner and the click are on the grid
                let first = quant(dx.hypot(dy) / (2.0 * dy.atan2(dx).cos()));
                let lacks = r * (dy.atan2(dx - first) / 2.0).tan() - first.min((dx - first).hypot(dy));
                let ends = vec![1.0, n as f64, x, 0.0, 0.0, 0.0, 0.0, x + dx, dy, 0.0];
                let pv = a.preview_route(&ends, &[], tracks, false);
                let case = format!("{kind:?} x{tracks}, {deg} degrees, {:.2} mm short", lacks * 1000.0);
                if lacks > 0.005 {
                    assert!(pv[0] != 1.0 && a.issues().contains("RadiusTooSmall"), "{case}: ok {}, {}", pv[0], a.issues());
                    refused = refused.min(lacks);
                } else {
                    assert_eq!(pv[0], 1.0, "{case}: {}", a.issues());
                    assert!((pv[5 + 4 + 2] - r).abs() < 1e-6, "{case}: radius {} of {r}", pv[5 + 4 + 2]);
                    if lacks > laid.0 {
                        laid = (lacks, ends);
                    }
                }
            }
            assert!(laid.0 > 0.003 && refused < 0.007, "{kind:?} {deg} degrees: laid up to {}, refused from {refused}", laid.0);
            assert_eq!(a.add_route(&laid.1, &[], tracks, false), 0, "{kind:?} {deg} degrees: {}", a.issues());
            let pis = a.edge_pis(a.route_pieces[0]);
            assert!(pis.len() == EDGE_PI_N && pis[3] >= r - 1e-6, "{kind:?} {deg} degrees laid at {pis:?}, not {r} m");
        }
    }
}

/// T-8144: every curve the tangent tool lays at the smallest radius it picks itself is accepted, and none is tighter than that.
fn assert_tightest_tangents_are_accepted() {
    use crate::track::wasm::test_util::{at_node, ends, free};
    let cases = [
        (TrackKind::Regular, 1, 20.0),
        (TrackKind::Regular, 2, 20.0),
        (TrackKind::Regular, 4, 20.0),
        (TrackKind::Maglev, 2, 20.0),
        (TrackKind::HighSpeed, 2, 20.0),
        (TrackKind::Regular, 2, 200.0),
    ];
    // x, y and heading (degrees) of the track end drawn from
    let from = [(0.0, 0.0, 0.0), (137.219, -58.447, 33.71), (-411.083, 902.366, 101.3), (73.914, 15.028, 197.77), (-8.651, -340.702, 288.05)];
    let (mut tried, mut wrong) = (0, vec![]);
    for (kind, tracks, kmh) in cases {
        for scaled in [false, true] {
            for (at, &(x, y, deg)) in from.iter().enumerate() {
                // from the whole end, then from the rails 4 m to either side of an end two tracks wider
                for (first, left) in [(None, 0.0), (Some(0), 4.0), (Some(2), -4.0)] {
                    let mut a = api();
                    if scaled {
                        a.w = TrackWorld::new(Network::new(10.0, 60.0, true));
                    }
                    a.set_route_kind(kind as u8);
                    a.set_route_hsr(kind.is_hsr());
                    a.set_route_tangent(true);
                    a.set_design_speed(kmh);
                    let o = if scaled { a.from_lonlat(10.0, 60.0) } else { vec![0.0, 0.0] };
                    let (x, y, dir) = (o[0] + x, o[1] + y, f64::to_radians(deg));
                    let k = a.w.net.k_at(y);
                    let base = if first.is_some() { tracks + 2 } else { tracks };
                    let back = free(x - 400.0 * k * dir.cos(), y - 400.0 * k * dir.sin());
                    assert_eq!(a.add_route(&ends(back, free(x, y)), &[], base, false), 0, "{kind:?} x{base}: {}", a.issues());
                    let (e, n) = (a.route_pieces[0], a.route_end());
                    let (len, start) = (a.w.net.edge_len[e as usize], at_node(&a, n));
                    let (sx, sy) = (start[2] - left * k * dir.sin(), start[3] + left * k * dir.cos());
                    let min_r = draw::route_min_radius(kind, tracks, TRACK_PITCH_M);
                    let cap = design_radius(kmh).max(min_r);
                    let least = if cap < R_CAP { cap } else { min_r };
                    // 40 turns of 0.2 to 170 degrees, half of them from each place
                    for i in (at % 2..40).step_by(2) {
                        let turn = f64::to_radians(0.2 * 850f64.powf(i as f64 / 39.0));
                        let side = if (i / 2 + at) % 2 == 0 { 1.0 } else { -1.0 };
                        // round the cap's circle, then on along its tangent for three times its width
                        let (r, on) = (cap * k, 6.0 * cap * k);
                        let (along, across) = (r * turn.sin() + on * turn.cos(), side * (r * (1.0 - turn.cos()) + on * turn.sin()));
                        let to = free(sx + along * dir.cos() - across * dir.sin(), sy + along * dir.sin() + across * dir.cos());
                        if let Some(s) = first {
                            let mid = s + tracks as usize / 2;
                            let (s0, s1) = if tracks == 1 { (s as f64, -1.0) } else { (mid as f64 - 1.0, mid as f64) };
                            a.set_route_pick(&[e as f64, s0, len, s1, -1.0, -1.0, f64::NAN, -1.0]);
                        }
                        let pv = a.preview_route(&ends(start, to), &[], tracks, false);
                        let case = format!("{kind:?} x{tracks} {kmh} km/h scaled={scaled} at={at} first={first:?} turn={:.3} side={side}", turn.to_degrees());
                        tried += 1;
                        let rows: Vec<&[f64]> = pv[5..].chunks_exact(4).take(pv[3] as usize).collect();
                        let tightest = rows.iter().map(|v| v[2]).filter(|&r| r > 0.0).fold(f64::INFINITY, f64::min);
                        if pv[0] != 1.0 || tightest < least - 1e-6 || !tightest.is_finite() {
                            wrong.push(format!("{case}: {tightest} of {least}, {}", a.issues()));
                            continue;
                        }
                        let off = (rows[0][0] - sx).hypot(rows[0][1] - sy);
                        assert!(off < 0.1, "{case}: starts {off} m from the rails it was to leave");
                    }
                }
            }
        }
    }
    assert!(wrong.is_empty(), "{} of {tried} refused or too tight:\n{}", wrong.len(), wrong[..wrong.len().min(25)].join("\n"));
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
            .map(|&key| sample_s.iter().map(|&s| a.w.net.spread_push_at(e, key, s, &[]).own_line_m()).collect())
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
                let after = a.w.net.spread_push_at(e, keys[slot], s, &[]).own_line_m();
                let diff = (after - before_pushes[slot][i]).abs();
                assert!(diff < 1e-3, "{tag} uncarried slot {slot} s={s}: before={} after={}", before_pushes[slot][i], after);
            }
        }

        // 3. Remove station: carried rails meet at nb within 1 mm, end_eases empty; undo restores ext rails within 1 mm
        let snap_ext: Vec<Vec<f64>> = (0..=(ext_len / 10.0) as usize)
            .map(|step| {
                let s = (step as f64 * 10.0).min(ext_len);
                ext_keys.iter().map(|&ek| a.w.net.track_off_at(ext, ek, s).own_line_m()).collect()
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
                let got = a.w.net.track_off_at(ext, ek, s).own_line_m();
                assert!((got - expected[eslot]).abs() < 1e-3, "{tag} undo s={s} slot={eslot}: expected={} got={got}", expected[eslot]);
            }
        }

        let pushed_slot = carried_slots
            .iter()
            .map(|&(ps, _)| ps)
            .find(|&ps| a.w.net.spread_push_at(e, keys[ps], len, &[]).own_line_m().abs() > 0.1)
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
        // (the extension's line starts beside nb, on the middle of the tracks it carries)
        let (lx, ly) = a.w.net.line_end(ext, ext_w);
        let dist = (a.w.net.node_x[jn] - lx).hypot(a.w.net.node_y[jn] - ly) / a.w.net.k_at(ny);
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
                let want = if gap == mixed { 0.0 } else { s160(p.d.out()) };
                assert!(near(p.l[1 - i], want), "gap {gap}, station {i}: {p:?}");
                if gap == mixed {
                    assert!(near(a.w.net.spread_push_at(e, p.key, 1100.0 + gap / 2.0, &[]).own_line_m(), p.d.own_line_m()), "{p:?}");
                }
            }
        }
        assert_eq!(a.remove_station(ids[1]), 0, "{}", a.issues());
        let left = a.w.net.stored_spread(ids[0]);
        assert_eq!(left.len(), 6);
        assert!(left.iter().all(|p| near(p.l[1], s160(p.d.out()))), "{left:?}");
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
            r.off = Some(crate::track::lateral::LineOff::from_cm(off));
        }
        // T-6583: The spacing fixture sets explicit offsets.
        assert!(a.w.apply_and_derive_trial(Op::Edge { id: e, data: Some(d) }).is_ok());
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
            let at = |s| net.spread_push_at(e, r.key, s, &[]).own_line_m();
            assert!(near(at(mid - 1.0), at(mid + 1.0)), "slot {slot}: {pushes:?}");
            if slot == 0 { assert!(near(at(mid), 0.0)); }
            if slot == 5 { assert!(near(at(mid), -12.0)); }
        }
        pushes
    };
    assert_eq!(uneven(false), uneven(true));

    // T-8179: planned on built track and constructed together, two stations are laid as one by one, a built one first.
    use super::tests::offset_tests::constructs_as_drawn;
    use crate::track::net::Push;
    type Plan<'p> = &'p dyn Fn(&mut TrackApi) -> u32;
    type Laid = (TrackApi, [u32; 2], Vec<Push>);
    let build = |a: &mut TrackApi| assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let island = |a: &mut TrackApi, e: u32, x: f64, count: u8| {
        assert_eq!(place(a, e, x, TEMPLATE_ISLAND, count, 0.0), 0, "{}", a.issues());
        a.last_stations()[0]
    };
    let faces = |a: &mut TrackApi, n: u32, sides: [(u8, u8); 4]| for (row, (up, down)) in edges_of(a, n).into_iter().zip(sides) {
        assert_eq!(a.set_platform_edges(n, row.0, 0.0, up, down), 0, "{}", a.issues());
    };
    let in_turn = |mut a: TrackApi, plans: [Plan<'_>; 2], one_by_one: bool| -> Laid {
        build(&mut a);
        let mut first = vec![];
        let ids = plans.map(|plan| {
            let n = plan(&mut a);
            assert!(a.w.net.station_planned(n));
            if one_by_one {
                build(&mut a);
                if first.is_empty() { first = a.w.net.stored_spread(n).to_vec(); }
            }
            n
        });
        (a, ids, first)
    };
    let straight = |tracks: u8, count: u8, xs: [f64; 2]| move |one_by_one: bool| {
        let mut a = api();
        let e = route(&mut a, tracks);
        in_turn(a, [&|a| island(a, e, xs[0], count), &|a| island(a, e, xs[1], count)], one_by_one)
    };
    // the second one's platform reaches back over the joint
    let over_a_joint = |one_by_one: bool| {
        let mut a = api();
        assert_eq!(a.add_route(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1400.0, 0.0, 0.0], &[], 2, false), 0, "{}", a.issues());
        let west = a.route_pieces[0];
        let j = a.w.net.edge_b[west as usize];
        assert_eq!(a.add_route(&[1.0, j as f64, 1400.0, 0.0, 0.0, 0.0, 0.0, 4000.0, 0.0, 0.0], &[], 2, false), 0, "{}", a.issues());
        let east = a.route_pieces[0];
        in_turn(a, [&|a| island(a, west, 1000.0, 2), &|a| island(a, east, 1450.0, 2)], one_by_one)
    };
    // the second one has room for a 4 m platform only
    let narrow = |one_by_one: bool| {
        let mut a = api();
        let e = double_with_platform_ending_at_zero(&mut a);
        let laid = in_turn(a, [&|a| island(a, e, 570.0, 2), &|a| island(a, e, 120.0, 2)], one_by_one);
        assert!(!one_by_one || laid.0.w.net.stored_spread(laid.1[1]).iter().all(|p| near(p.d.out(), 2.0)));
        laid
    };
    // a built station gets platforms between its outer tracks, as the second one has
    let widened = |one_by_one: bool| {
        let mut a = api();
        let e = route(&mut a, 4);
        let n = island(&mut a, e, 1000.0, 4);
        faces(&mut a, n, [(1, 0), (0, 1), (1, 0), (0, 1)]);
        let all = [(0, 1), (1, 1), (1, 1), (1, 0)];
        in_turn(a, [&|a| { faces(a, n, all); n }, &|a| { let m = island(a, e, 1500.0, 4); faces(a, m, all); m }], one_by_one)
    };
    let (short, wide) = (0.8 * s160(3.0), 1.5 * s160(3.0));
    let scenes: [(&str, Option<f64>, &dyn Fn(bool) -> Laid); 8] = [
        ("six tracks", Some(mixed), &straight(6, 6, [1000.0, 1200.0 + mixed])),
        ("six tracks, far one first", Some(mixed), &straight(6, 6, [1200.0 + mixed, 1000.0])),
        // only the middle two have platforms
        ("four tracks", Some(wide), &straight(4, 2, [1000.0, 1200.0 + wide])),
        ("four tracks, far one first", Some(wide), &straight(4, 2, [1200.0 + wide, 1000.0])),
        ("shorter than a curve", Some(short), &straight(2, 2, [1000.0, 1200.0 + short])),
        ("over a joint", None, &over_a_joint),
        ("narrow", None, &narrow),
        ("widened", None, &widened),
    ];
    for (tag, held, lay) in scenes {
        // the drawing and the price before Construct are what it lays and takes
        let construct = |a: &mut TrackApi, what: &str| {
            let quote: f64 = a.blueprint_cost_items().chunks_exact(7).map(|r| r[6]).sum();
            constructs_as_drawn(&format!("{tag}, {what}"), a);
            assert!((quote - a.last_charge()).abs() < 1e-6, "{tag}, {what}: quote {quote}, charge {}", a.last_charge());
        };
        let same = |p: &[Push], q: &[Push], what: &str| {
            assert!(!p.is_empty() && !Network::pushes_differ(p, q), "{tag}, {what}: {p:?}\n{q:?}");
        };
        let (one, was, first) = lay(true);
        if let Some(gap) = held {
            for p in one.w.net.stored_spread(was[0]) {
                assert!(near(one.w.net.spread_push_at(p.piece, p.key, 1100.0 + gap / 2.0, &[]).own_line_m(), p.d.own_line_m()), "{tag}: {p:?}");
            }
        }
        let as_one_by_one = |a: &TrackApi, ids: [u32; 2], what: &str| for (n, m) in ids.into_iter().zip(was) {
            same(a.w.net.stored_spread(n), one.w.net.stored_spread(m), what);
        };
        let (mut both, ids, _) = lay(false);
        construct(&mut both, "together");
        as_one_by_one(&both, ids, "together");

        let (mut a, ids, _) = lay(false);
        assert_eq!(a.set_blueprint_off(&[], &[ids[1]], true), 0, "{tag}: {}", a.issues());
        construct(&mut a, "one off");
        assert!(!a.w.net.station_built(ids[1]));
        same(a.w.net.stored_spread(ids[0]), &first, "one off");
        assert_eq!(a.set_blueprint_off(&[], &[ids[1]], false), 0, "{tag}: {}", a.issues());
        construct(&mut a, "the other after it");
        as_one_by_one(&a, ids, "the other after it");
    }

    // three in a row, the middle one built first
    let three = |one_by_one: bool| {
        let mut a = api();
        let e = route(&mut a, 2);
        build(&mut a);
        let ids = [1200.0 + short, 1000.0, 1400.0 + 2.0 * short].map(|x| {
            let n = island(&mut a, e, x, 2);
            if one_by_one { build(&mut a); }
            n
        });
        (a, ids)
    };
    let (one, was) = three(true);
    let (mut a, ids) = three(false);
    assert_eq!(a.set_blueprint_off(&[], &ids[1..], true), 0, "{}", a.issues());
    constructs_as_drawn("the middle one", &mut a);
    assert_eq!(a.set_blueprint_off(&[], &ids[1..], false), 0, "{}", a.issues());
    constructs_as_drawn("those beside it", &mut a);
    for (n, m) in ids.into_iter().zip(was) {
        assert!(!Network::pushes_differ(a.w.net.stored_spread(n), one.w.net.stored_spread(m)), "three in a row");
    }

    // tracks run on from the platforms, and their ends follow the wider push
    let mut a = api();
    let e = route(&mut a, 4);
    let (len, end) = (a.w.net.edge_len[e as usize], a.w.net.edge_b[e as usize]);
    assert_eq!(a.add_station_as(1, end, 0.0, 0.0, 200, "End".into(), TEMPLATE_ISLAND, 2, len, 0.0), 0, "{}", a.issues());
    let n = a.last_stations()[0];
    let (x, y) = (a.w.net.node_x[end as usize], a.w.net.node_y[end as usize]);
    assert_eq!(a.add_route(&[1.0, end as f64, x, y, 0.0, 0.0, 0.0, x + 600.0, y, 0.0], &[], 4, false), 0, "{}", a.issues());
    build(&mut a);
    faces(&mut a, n, [(0, 1), (1, 1), (1, 1), (1, 0)]);
    assert!(a.w.net.station_planned(n));
    constructs_as_drawn("tracks run on", &mut a);

    // a switched-off station on a blueprint double beside stays out of the group
    for apart in [12.0, 10.0] {
        let mut a = api();
        let e = route(&mut a, 2);
        build(&mut a);
        let y = apart * a.w.net.k_at(0.0);
        assert_eq!(a.add_route(&[0.0, 0.0, 0.0, y, 0.0, 0.0, 0.0, 4000.0, y, 0.0], &[], 2, false), 0, "{}", a.issues());
        let beside = a.route_pieces[0];
        let [off, n] = [(beside, 1000.0, y), (e, 1030.0, 0.0)].map(|(e, x, y)| {
            assert_eq!(a.add_station_as(3, e, x, y, 200, "S".into(), TEMPLATE_ISLAND, 2, x, y), 0, "{}", a.issues());
            a.last_stations()[0]
        });
        // (nearer, the other's pushes reach over these tracks)
        assert!(apart < 12.0 || !a.w.net.fully_held(off) && a.w.net.fully_held(n));
        assert_eq!(a.set_blueprint_off(&[], &[off], true), 0, "{}", a.issues());
        constructs_as_drawn(&format!("beside one switched off, {apart} m"), &mut a);
        let laid = a.w.net.stored_spread(n);
        assert!(apart < 12.0 || !laid.is_empty() && laid.iter().all(|p| near(p.d.out(), 3.0)), "{apart} m: {laid:?}");
    }

    let beside = |apart: f64| {
        let mut a = api();
        let e = route(&mut a, 2);
        build(&mut a);
        let y = apart * a.w.net.k_at(0.0);
        assert_eq!(a.add_route(&[0.0, 0.0, 0.0, y, 0.0, 0.0, 0.0, 4000.0, y, 0.0], &[], 2, false), 0, "{}", a.issues());
        let other = a.route_pieces[0];
        (a, e, other, y)
    };
    let on = |a: &mut TrackApi, e: u32, x: f64, y: f64| {
        assert_eq!(a.add_station_as(3, e, x, y, 200, "S".into(), TEMPLATE_ISLAND, 2, x, y), 0, "{}", a.issues());
        a.last_stations()[0]
    };
    // it stays out when a later station's curves are laid again
    for one_by_one in [false, true] {
        let (mut a, e, other, y) = beside(12.0);
        let off = on(&mut a, other, 1000.0, y);
        assert_eq!(a.set_blueprint_off(&[], &[off], true), 0, "{}", a.issues());
        let ids = [1030.0, 1480.0].map(|x| {
            let n = on(&mut a, e, x, 0.0);
            if one_by_one { constructs_as_drawn("the first beside one switched off", &mut a); }
            n
        });
        if !one_by_one { constructs_as_drawn("two beside one switched off", &mut a); }
        for (n, i) in ids.into_iter().zip([1, 0]) {
            let laid = a.w.net.stored_spread(n);
            assert!(!laid.is_empty() && laid.iter().all(|p| p.l[i] == 0.0), "held open to each other, one by one {one_by_one}: {laid:?}");
        }
    }
    // switched on after the other is built, it is laid as one placed then
    let after = |placed_then: bool| {
        let (mut a, e, other, y) = beside(12.0);
        let mut first = None;
        if !placed_then {
            let off = on(&mut a, other, 1000.0, y);
            assert_eq!(a.set_blueprint_off(&[], &[off], true), 0, "{}", a.issues());
            first = Some(off);
        }
        let n = on(&mut a, e, 1030.0, 0.0);
        build(&mut a);
        let off = match first {
            Some(off) => { assert_eq!(a.set_blueprint_off(&[], &[off], false), 0, "{}", a.issues()); off }
            None => on(&mut a, other, 1000.0, y),
        };
        assert!(a.w.net.fully_held(off), "built track has to move");
        constructs_as_drawn("switched on again", &mut a);
        let mut all: Vec<Push> = [off, n].into_iter().flat_map(|m| a.w.net.stored_spread(m).to_vec()).collect();
        all.sort_by_key(|p| (p.piece, p.key));
        all
    };
    let (then, back) = (after(true), after(false));
    assert!(!Network::pushes_differ(&then, &back), "{then:?}\n{back:?}");

    // a planned station placed before the built one beside it, which gets the platform between them
    let (mut a, e, other, y) = beside(8.0);
    build(&mut a);
    let first = on(&mut a, other, 1000.0, y);
    let n = on(&mut a, e, 1030.0, 0.0);
    assert!(first < n && a.w.net.station_of(first) != a.w.net.station_of(n));
    assert_eq!(a.set_blueprint_off(&[], &[first], true), 0, "{}", a.issues());
    build(&mut a);
    assert!(a.w.net.station_built(n) && !a.w.net.station_built(first));
    assert_eq!(a.set_blueprint_off(&[], &[first], false), 0, "{}", a.issues());
    for (row, (up, down)) in edges_of(&a, n).into_iter().zip([(1, 1), (1, 1)]) {
        assert_eq!(a.set_platform_edges(n, row.0, 0.0, up, down), 0, "{}", a.issues());
    }
    assert!(a.w.net.station_planned(n) && a.w.net.held_members(n, None).0 == [first, n]);
    let quote: f64 = a.blueprint_cost_items().chunks_exact(7).map(|r| r[6]).sum();
    constructs_as_drawn("the planned one placed first", &mut a);
    assert!((quote - a.last_charge()).abs() < 1e-6, "quote {quote}, charge {}", a.last_charge());

    // a switched-off station sharing pushes with a built one is solved with it, and isn't in its price
    let (mut a, [n, off]) = built_beside_one_off();
    let side = a.w.net.edge_add_price(n, a.w.net.anchor_of(n).unwrap().0, 0);
    assert_eq!(a.set_platform_edges(n, 0, 0.0, 1, 1), 0, "{}", a.issues());
    assert!(a.w.net.station_planned(n) && a.w.net.held_members(n, None).0 == [n, off]);
    let quote: f64 = a.blueprint_cost_items().chunks_exact(7).map(|r| r[6]).sum();
    let (all, built) = a.w.net.spread_split(n);
    constructs_as_drawn("beside one that shares its pushes", &mut a);
    let charge = a.last_charge();
    assert!(charge > 0.0);
    for (price, what) in [(quote, "quote"), (all - built, "still to pay"), (side, "the side")] {
        assert!((price - charge).abs() < 1e-6, "{what} {price}, charge {charge}");
    }
}

/// Two islands laid together on doubles 12 m apart, the first one then built with the second switched off.
fn built_beside_one_off() -> (TrackApi, [u32; 2]) {
    let mut a = api();
    let y = 12.0 * a.w.net.k_at(0.0);
    let on = [(1000.0, 0.0), (1030.0, y)].map(|(x, y)| {
        assert_eq!(a.add_route(&[0.0, 0.0, 0.0, y, 0.0, 0.0, 0.0, 4000.0, y, 0.0], &[], 2, false), 0, "{}", a.issues());
        (a.route_pieces[0], x, y)
    });
    let ids = on.map(|(e, x, y)| {
        assert_eq!(a.add_station_as(3, e, x, y, 200, "S".into(), TEMPLATE_ISLAND, 2, x, y), 0, "{}", a.issues());
        a.last_stations()[0]
    });
    assert_eq!(a.set_blueprint_off(&[], &ids[1..], true), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert_eq!(ids.map(|n| a.w.net.station_built(n)), [true, false]);
    assert_eq!(a.w.net.stored_spread_group(ids[0]).1, ids);
    (a, ids)
}

#[test]
fn t6443_tracks_to_loose_ends_stay_wide_all_or_none() {
    use crate::track::net::SPREAD_OPEN_CLEAR_M;
    use crate::track::params::TrackKind;
    let r_min = TrackKind::Regular.spec().min_radius;
    let [inner, outer] = six_island_shifts().map(|d| crate::track::throat::min_radius_s_len(d, r_min));
    let mixed = SPREAD_OPEN_CLEAR_M + (inner + outer) / 2.0;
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
                assert!(near(net.spread_push_at(e, p.key, end, &[]).own_line_m(), p.d.own_line_m()), "{p:?}");
            } else {
                assert!(p.l[1] > 0.0, "slot {slot}: {p:?}");
                if !split { assert!(near(p.l[1], s160(p.d.out())), "{p:?}"); }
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
            assert!(p.s[1] > end && near(p.l[1], s160(p.d.out())), "{p:?}");
        } else if slot <= 2 {
            assert!(near(p.l[1], end - p.s[1] - SPREAD_OPEN_CLEAR_M), "slot {slot}: {p:?}");
        } else {
            assert!(near(p.s[1], end) && p.l[1] == 0.0, "slot {slot}: {p:?}");
            assert!(near(net.spread_push_at(e, p.key, end, &[]).own_line_m(), p.d.own_line_m()), "{p:?}");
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
        let start = net.track_off_at(double, r.key, 0.0).own_line_m();
        for i in 0..=(end / 5.0).ceil() as usize {
            let s = (i as f64 * 5.0).min(end);
            let drift = net.track_off_at(double, r.key, s).own_line_m() - start;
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
    // From the quad's own rails, 4 m apart all along, to either side of the click.
    let k = net.k_at(y);
    let at = |net: &Network, slot: usize, s: f64| net.track_pos_at(double, net.edge_recs[double as usize].recs()[slot].key, s);
    let apart = |p: (f64, f64, f64), q: (f64, f64, f64)| (p.0 - q.0).hypot(p.1 - q.1) / k;
    let end = net.edge_len[double as usize];
    let samples = (end / 5.0) as usize;
    let placed = [0, 1].map(|slot| (0..=samples).map(|i| at(net, slot, i as f64 * 5.0)).collect::<Vec<_>>());
    for slot in 0..2 {
        assert!(apart(placed[slot][0], net.track_pos_at(e, keys[slot], len)) < 1e-3, "slot {slot} starts on the quad");
        assert!((apart(at(net, slot, end), (x + 600.0, y, 0.0)) - 2.0).abs() < 1e-3, "slot {slot} ends 2 m from the click");
    }
    for (i, (p, q)) in placed[0].iter().zip(&placed[1]).enumerate() {
        assert!((apart(*p, *q) - 4.0).abs() < 1e-3, "sample {i}");
    }
    assert_branch_joined(&a, double);
    assert_eq!(a.set_station_props(st, 220, "S".into()), 0, "{}", a.issues());
    assert_branch_joined(&a, double);
    let check = |net: &Network, after_delete: bool| {
        let start = if after_delete {
            net.edge_recs[double as usize].eases().iter().map(|r| r.len_m()[0]).fold(0.0, f64::max)
        } else { 0.0 };
        for slot in 0..2 {
            for i in (start / 5.0).ceil() as usize..=samples {
                assert!(apart(at(net, slot, i as f64 * 5.0), placed[slot][i]) < 1e-3, "slot {slot}, sample {i} moved");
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
    assert!(onto.d.gap(from.d).abs() < 1e-3 && (onto.s[1] - length).abs() < 1e-3, "{onto:?}");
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
            assert!((net.track_off_at(e, k0, 900.0).own_line_m() - net.track_off_at(e, k3, 900.0).own_line_m()).abs() > 17.5, "outer tracks stay apart at platform");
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
        keys.iter().map(|&key| ss.iter().map(|&s| a.w.net.spread_push_at(e1, key, s, &[]).own_line_m()).collect()).collect()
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

    // 5. Parallel double centred at y = -21 m beside a 6-track piece (nearer track 9 m from outer track at -10 m, past LANE_GAP_M; even 4 m islands move outer -6 m -> 3 m < 4 m): still NoRoomToSpread
    {
        let mut b = api();
        let eb = route(&mut b, 6);
        let kb = b.w.net.k_at(0.0);
        let yb = -21.0 * kb;
        assert_eq!(b.add_route(&[0.0, 0.0, 0.0, yb, 0.0, 0.0, 0.0, 4000.0, yb, 0.0], &[], 2, false), 0, "{}", b.issues());
        assert_ne!(place(&mut b, eb, 2000.0, TEMPLATE_ISLAND, 6, 0.0), 0);
        assert!(b.issue_kinds().contains("NoRoomToSpread"), "case 5: {}", b.issue_kinds());
    }

    // 5b. A piece that crosses the 6-track piece inside an S and curves to run 9 m beside the platforms (y = -21 m) is only
    // exempt near the crossing, not along the platforms: still refused with NoRoomToSpread.
    {
        let mut b = api();
        let eb = route(&mut b, 6);
        let kb = b.w.net.k_at(0.0);
        let yb = -21.0 * kb;
        // Single piece with a curved bend: runs at y = -21 m past the platforms (1500..2204), then bends up with
        // R = 200 m to cross the 6-track piece inside the S and continues to (2900, +300).
        assert_eq!(
            b.add_route(&[0.0, 0.0, 1500.0, yb, 0.0, 0.0, 0.0, 2900.0, 300.0 * kb, 0.0], &[2250.0, yb, 200.0, 0.0], 2, false),
            0,
            "case 5b bent neighbour: {}",
            b.issues()
        );
        assert_eq!(flat_of(&b, eb).len(), 1, "case 5b: bent neighbour crosses the piece once");
        assert_ne!(place(&mut b, eb, 2000.0, TEMPLATE_ISLAND, 6, 0.0), 0, "case 5b should refuse");
        assert!(b.issue_kinds().contains("NoRoomToSpread"), "case 5b: {}", b.issue_kinds());
    }
}

#[test]
fn t6197_fewer_tracks_carry_on_off_a_station_end_either_way() {
    let fixture = |node_station: bool| {
        let mut a = api();
        let q = route(&mut a, 4);
        let n = a.w.net.edge_b[q as usize];
        if node_station {
            crate::track::wasm::test_util::old_node_station(&mut a, n, 200, "End");
        } else {
            assert_eq!(a.add_station_as(1, n, 4000.0, 0.0, 200, "End".into(), TEMPLATE_ISLAND, 4, 4000.0, 0.0), 0, "{}", a.issues());
        }
        assert_eq!(a.w.net.platform_len(n) > 0, node_station);
        if !node_station {
            assert_eq!(a.w.net.anchor_of(a.last_stations()[0]).unwrap().0, q);
        }
        (a, q, n)
    };

    for node_station in [false, true] {
        for offsets in [&[60.0, -60.0][..], &[0.0][..], &[90.0, 30.0, -30.0, -90.0][..]] {
            let (mut a, mut q, n) = fixture(node_station);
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
    let result = draw::branch_end(&a.w.net, click, (4600.0, -60.0), Some(pick), 2);
    assert!(matches!(result, Ok((End::Node(j), None, _)) if j == n));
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
        assert_eq!(a.delete_station_track(&[e], &[0], &[1], u32::MAX), 0, "delete one track past station: {}", a.issues());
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
        assert!(a.w.net.spread_push_at(far, key, curve_end + 1.0, &[]).own_line_m().abs() < 1e-6);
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
    assert_eq!(a.delete_station_track(&[far], &[0], &[], u32::MAX), 0, "{}", a.issues());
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
    assert_eq!(a.set_platform_edges(st, rows[2].0, 0.0, 0, 0), 0, "{}", a.issues());
    assert_eq!(a.set_platform_edges(st, rows[1].0, 0.0, 0, 0), 0, "{}", a.issues());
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
        assert!(q.d.gap(p.d).abs() <= 0.001, "{p:?} -> {q:?}");
        for i in 0..2 {
            assert!((q.l[i] - p.l[i]).abs() <= 0.001, "{p:?} -> {q:?}");
            assert!((q.s[i] - p.s[i] - [-10.0, 10.0][i]).abs() <= 0.001, "{p:?} -> {q:?}");
        }
    }
    assert_rails_kept("lengthen across a gap", &a.w.net, &rails, 1.0);
}

#[test]
fn t6578_a_lost_curve_comes_back() {
    use crate::track::world::Op;
    let (mut a, _, st) = middle_gap(TEMPLATE_ISLAND);
    assert!(a.w.apply_and_derive_trial(Op::Spread { node: st, pushes: vec![] }).is_ok());
    assert!(a.w.net.stored_spread(st).is_empty());
    assert_eq!(a.set_station_props(st, 220, "S".into()), 0, "{}", a.issues());
    let full = a.w.net.compute_station_spread(st, crate::track::net::SpreadAsk::default()).1.unwrap();
    assert!(!full.is_empty());
    assert_eq!(a.w.net.stored_spread(st), full);
}

/// Deleting one side-by-side station takes off only the room its own platform needed; the room a remaining platform faces stays.
#[test]
fn t6578_side_by_side_delete_takes_off_only_its_push() {
    use super::tests::offset_tests::{assert_rails_kept, snapshot_rails};
    use crate::track::world::Op;
    for (holder, offset, wide) in [(true, false, 0u8), (false, false, 0), (true, true, 0), (true, false, 1), (true, false, 2)] {
        let mut a = api();
        let (p, q) = match wide {
            1 => {
                let k = a.w.net.k_at(0.0);
                (route(&mut a, 2), t6557_double(&mut a, 0.0, 4000.0, -11.0 * k))
            }
            2 => {
                let k = a.w.net.k_at(0.0);
                (route(&mut a, 2), t6557_double(&mut a, 0.0, 4000.0, -12.0 * k))
            }
            _ => quad(&mut a),
        };
        let y = |e: u32| a.w.net.node_y[a.w.net.edge_a[e as usize] as usize];
        let (top, bottom) = if y(p) > y(q) { (p, q) } else { (q, p) };
        if wide == 2 {
            a.w.net.spreads_known = false;
        }
        assert_eq!(place_on(&mut a, top, 2000.0, TEMPLATE_SIDE), 0, "{}", a.issues());
        assert_eq!(place_on(&mut a, bottom, 2030.0, TEMPLATE_SIDE), 0, "{}", a.issues());
        if wide == 2 {
            a.w.net.init_legacy_spreads();
        }
        let (owner, member) = (station_on(&a, top), station_on(&a, bottom));
        assert_eq!(a.w.net.stored_spread_group(member).0, owner);
        let key = a.w.net.edge_recs[bottom as usize].recs()[1].key;
        if offset {
            let mut pushes = a.w.net.stored_spread(owner).to_vec();
            let p = pushes.iter_mut().find(|p| p.piece == bottom && p.key == key).unwrap();
            p.d += crate::track::lateral::LineOff::left(-1.0);
            p.l = [s160(p.d.out()); 2];
            assert!(a.w.apply_and_derive_trial(Op::Spread { node: owner, pushes }).is_ok());
        }
        let (lo, hi) = if holder { (1930.0, 2130.0) } else { (1900.0, 2100.0) };
        let mut rails = snapshot_rails(&a.w.net, 10.0);
        for (_, _, points) in &mut rails {
            points.retain(|p| if holder { p[0] >= lo } else { p[0] <= hi });
            assert!(!points.is_empty());
        }
        assert_eq!(a.remove_station(if holder { owner } else { member }), 0, "{}", a.issues());
        assert_rails_kept("side-by-side delete", &a.w.net, &rails, 1.0);
        let pushes = a.w.net.stored_spread(if holder { member } else { owner });
        let d = match wide { 1 => 1.5, 2 => 1.0, _ => 3.0 };
        assert_eq!(pushes.iter().filter(|p| p.piece == top && near(p.d.own_line_m(), d)).count(), 2, "{pushes:?}");
        assert_eq!(pushes.iter().filter(|p| p.piece == bottom && near(p.d.own_line_m(), -d)).count(), 2 - usize::from(offset), "{pushes:?}");
        assert_eq!(pushes.len(), 4, "{pushes:?}");
        for p in pushes {
            assert!((p.s[0] - lo).abs() <= 0.01 && (p.s[1] - hi).abs() <= 0.01, "{p:?} expected [{lo}, {hi}]");
        }
        if offset {
            assert!(pushes.iter().any(|p| p.piece == bottom && p.key == key && near(p.d.own_line_m(), -4.0)), "{pushes:?}");
        }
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
            .map(|r| (r.key, a.w.net.spread_push_at(e, r.key, 2000.0, &[]).own_line_m()))
            .collect();
        assert_eq!(a.set_station_props(st, 220, "S".into()), 0, "tracks={tracks}: {}", a.issues());
        let recs = a.w.net.edge_recs[e as usize].recs();
        assert!(!a.w.net.stored_spread(st).is_empty(), "tracks={tracks}: spread dropped on lengthen");
        for &(key, d0) in &before_d {
            let d1 = a.w.net.spread_push_at(e, key, 2000.0, &[]).own_line_m();
            assert!((d1 - d0).abs() < 0.01, "tracks={tracks} key={key}: push shifted {d0:.3} -> {d1:.3}");
        }
        let d_new = a.w.net.spread_push_at(e, recs[0].key, 2000.0, &[]).own_line_m();
        let d_adj = a.w.net.spread_push_at(e, recs[1].key, 2000.0, &[]).own_line_m();
        assert!((d_new - d_adj - 6.0).abs() < 0.01, "tracks={tracks}: new={d_new:.3} vs adj={d_adj:.3}");
    }

    // 2) After deleting the two middle tracks of 6 (island), lengthening 20 m still pushes both halves across the 12 m gap.
    let (mut a, e, st) = middle_gap(TEMPLATE_ISLAND);
    let before = a.w.net.stored_spread(st).to_vec();
    assert_eq!(a.set_station_props(st, 220, "S".into()), 0, "{}", a.issues());
    for p in before {
        assert!((a.w.net.spread_push_at(e, p.key, 2000.0, &[]).gap(p.d)).abs() <= 0.001, "{p:?}");
    }
    let recs = a.w.net.edge_recs[e as usize].recs();
    assert_eq!(recs.len(), 4);
    let left_d = a.w.net.spread_push_at(e, recs[0].key, 2000.0, &[]).own_line_m();
    let right_d = a.w.net.spread_push_at(e, recs[3].key, 2000.0, &[]).own_line_m();
    assert!(left_d.abs() > 0.1 && right_d.abs() > 0.1, "both halves must stay pushed: left={left_d:.3} right={right_d:.3}");
}

#[test]
fn t6554_widen_and_narrow_at_side_platform() {
    use super::tests::offset_tests::{assert_rails_kept, snapshot_rails};
    let mut a = api();
    let e = route(&mut a, 4);
    assert_eq!(place(&mut a, e, 2000.0, TEMPLATE_SIDE, 4, 0.0), 0, "{}", a.issues());
    let before_widen = snapshot_rails(&a.w.net, 10.0);
    for side in [1, -1] {
        assert_eq!(a.add_track(&[e], side), 0, "{}", a.issues());
    }
    assert_rails_kept("t6554 4->6", &a.w.net, &before_widen, 1.0);
    let recs = a.w.net.edge_recs[e as usize].recs();
    let gap_l = (a.w.net.rail(e, recs[0].key).off_at(2000.0).own_line_m() - a.w.net.rail(e, recs[1].key).off_at(2000.0).own_line_m()).abs();
    let gap_r = (a.w.net.rail(e, recs[4].key).off_at(2000.0).own_line_m() - a.w.net.rail(e, recs[5].key).off_at(2000.0).own_line_m()).abs();
    assert!((gap_l - 10.0).abs() < 0.05 && (gap_r - 10.0).abs() < 0.05, "gaps: left={gap_l:.3} right={gap_r:.3}");

    // Narrow 6 -> 4: staying tracks must not move.
    let kept_keys: Vec<u8> = recs[1..5].iter().map(|r| r.key).collect();
    let before_narrow: Vec<_> = snapshot_rails(&a.w.net, 10.0)
        .into_iter()
        .filter(|&(pe, k, _)| pe != e || kept_keys.contains(&k))
        .collect();
    assert_eq!(a.delete_station_track(&[e, e], &[0, 5], &[], u32::MAX), 0, "{}", a.issues());
    assert_rails_kept("t6554 6->4", &a.w.net, &before_narrow, 1.0);
}

fn outer_gap(a: &TrackApi, e: u32, side: i32, s: f64) -> f64 {
    let net = &a.w.net;
    let recs = net.edge_recs[e as usize].recs();
    let i = if side == 1 { 0 } else { recs.len() - 2 };
    net.rail(e, recs[i].key).off_at(s).own_line_m() - net.rail(e, recs[i + 1].key).off_at(s).own_line_m()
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

        let mut c = api();
        let g = route(&mut c, 2);
        assert_eq!(place(&mut c, g, 2000.0, TEMPLATE_SIDE, 2, 0.0), 0, "{}", c.issues());
        let rails_c = snapshot_rails(&c.w.net, 10.0);
        let k = c.w.net.k_at(0.0);
        let y = 10.0 * f64::from(side) * k;
        let (tot_before, _) = c.w.net.total_and_built_cost();
        crate::track::scans::take();
        c.set_route_beside(g, g);
        let pv = c.preview_route(&[0.0, 0.0, 0.0, y, 0.0, 0.0, 0.0, 4000.0, y, 0.0], &[], 1, false);
        assert_eq!(pv[0], 1.0, "{}", c.issues());
        assert_eq!(crate::track::scans::take()[crate::track::scans::Scan::TotalCost as usize], 0, "beside preview past station uses partial_cost");
        c.set_route_beside(g, g);
        assert_eq!(c.add_route(&[0.0, 0.0, 0.0, y, 0.0, 0.0, 0.0, 4000.0, y, 0.0], &[], 1, false), 0, "{}", c.issues());
        c.set_route_beside(u32::MAX, u32::MAX);
        let (tot_after, _) = c.w.net.total_and_built_cost();
        assert!((pv[1] - (tot_after - tot_before)).abs() < 1e-6, "partial quote {} != total diff {}", pv[1], tot_after - tot_before);
        assert_rails_kept("beside side platform", &c.w.net, &rails_c, 1.0);
        let h = (0..c.w.net.edge_count() as u32).find(|&e| e != g && c.w.net.edge_ok(e)).unwrap();
        let g_key = c.w.net.edge_recs[g as usize].recs()[if side == 1 { 0 } else { 1 }].key;
        let h_key = c.w.net.edge_recs[h as usize].recs()[0].key;
        let beside_gap_at = |x: f64| {
            let (_, py, _) = c.w.net.track_pos_at(g, g_key, x);
            let (_, hy, _) = c.w.net.track_pos_at(h, h_key, x);
            (hy - py).abs() / k
        };

        let profile: Vec<_> = (1500..=2500).step_by(10).map(|x| {
            (x, outer_gap(&a, e, side, x as f64), outer_gap(&b, f, side, x as f64), beside_gap_at(x as f64))
        }).collect();
        for &(x, gap, other, drawn) in &profile {
            assert!((gap - other).abs() <= 0.05, "side {side} at {x}: {profile:?}");
            assert!((gap - drawn).abs() <= 0.05, "beside side {side} at {x}: {profile:?}");
            if (1900..=2100).contains(&x) { assert!((gap - 10.0).abs() <= 0.05, "{x}: {gap}"); }
            if x == 1500 || x == 2500 { assert!((gap - 4.0).abs() <= 0.05, "{x}: {gap}"); }
        }
    }

    // T-6905: Track spacing 4 m, a single drawn beside a single ending 50 m into a side platform facing it
    // clears the platform by at least TRACK_PITCH_M + PLATFORM_STRIP_M and leaves kept rails unmoved.
    {
        use super::draw::TEMPLATE_SINGLE;
        use crate::track::wasm::test_util::live;
        let mut a = api();
        a.set_track_spacing(4.0);
        let e = route(&mut a, 1);
        assert_eq!(place(&mut a, e, 2000.0, TEMPLATE_SINGLE, 1, 2.0), 0, "{}", a.issues());
        let rails = snapshot_rails(&a.w.net, 10.0);
        let k = a.w.net.k_at(0.0);
        let before = live(&a);
        let (st_e, _) = a.w.net.anchor_of(station(&a)).unwrap();
        a.set_route_beside(st_e, st_e);
        assert_eq!(a.add_route(&[0.0, 0.0, 0.0, 4.0 * k, 0.0, 0.0, 0.0, 1950.0, 4.0 * k, 0.0], &[], 1, false), 0, "{}", a.issues());
        a.set_route_beside(u32::MAX, u32::MAX);
        assert_rails_kept("beside ending inside platform", &a.w.net, &rails, 1.0);
        let h = live(&a).into_iter().find(|id| !before.contains(id)).unwrap();
        let e_key = a.w.net.edge_recs[st_e as usize].recs()[0].key;
        let h_key = a.w.net.edge_recs[h as usize].recs()[0].key;
        for x in (1900..=1950).step_by(10) {
            let (se, _) = a.w.net.project(st_e, x as f64, 0.0);
            let (_, py, _) = a.w.net.track_pos_at(st_e, e_key, se);
            let (_, hy, _) = a.w.net.track_pos_at(h, h_key, x as f64);
            let gap = (hy - py).abs() / k;
            assert!(gap >= TRACK_PITCH_M + PLATFORM_STRIP_M - 0.05, "x={x}: gap={gap:.3}");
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
            .map(|r| a.w.net.spread_push_at(e, r.key, 2000.0, &[]).own_line_m()).collect::<Vec<_>>();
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
    // T-7878: removing a platform from an 8 m island returns tracks to 4 m; changing another platform keeps 8 m.
    {
        let mut a = api();
        let e = double_with_platform_ending_at_zero(&mut a);
        assert_eq!(place(&mut a, e, 120.0, TEMPLATE_ISLAND, 2, 0.0), 0, "{}", a.issues());
        let st = station_on(&a, e);
        assert!(a.w.net.station_spread(st).unwrap().iter().all(|p| near(p.d.own_line_m().abs(), 2.0)));
        // Shortening to 180 m leaves 30 m to West (enough for 6 m), yet spread_delta keeps the laid 4 m width (±2 m).
        assert_eq!(a.set_station_props(st, 180, "S".into()), 0, "{}", a.issues());
        assert!(a.w.net.station_spread(st).unwrap().iter().all(|p| near(p.d.own_line_m().abs(), 2.0)));
        drag(&mut a, st, false);
        assert!(a.w.net.station_spread(st).unwrap().is_empty(), "tracks back to drawn spacing");
    }
    // T-7878: a pre-T-7878 station laid at 10 m on 9 m tracks (stored ±0.5 m push) returns to 9 m when dragged out.
    {
        let mut a = api();
        a.set_track_spacing(9.0);
        let e = route(&mut a, 2);
        a.w.net.spreads_known = false;
        assert_eq!(place(&mut a, e, 2000.0, TEMPLATE_ISLAND, 2, 0.0), 0, "{}", a.issues());
        let st = station(&a);
        a.w.net.init_legacy_spreads();
        assert!(a.w.net.station_spread(st).unwrap().iter().all(|p| near(p.d.own_line_m().abs(), 0.5)));
        drag(&mut a, st, false);
        assert!(a.w.net.station_spread(st).unwrap().is_empty(), "9 m tracks return to 0 push");
    }
    // T-7878 Finding 1: two separately-stored islands bridged into one cluster by a midway single still edit cleanly.
    {
        let mut a = api();
        let k = a.w.net.k_at(0.0);
        assert_eq!(a.add_route(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 4000.0, 0.0, 0.0], &[], 2, false), 0, "{}", a.issues());
        let ea = a.route_pieces[0];
        assert_eq!(a.add_route(&[0.0, 0.0, 0.0, 19.0 * k, 0.0, 0.0, 0.0, 4000.0, 19.0 * k, 0.0], &[], 2, false), 0, "{}", a.issues());
        let eb = a.route_pieces[0];
        assert_eq!(a.add_station_as(3, ea, 2000.0, 0.0, 200, "A".into(), TEMPLATE_ISLAND, 2, 2000.0, 0.0), 0, "{}", a.issues());
        let sta = station_on(&a, ea);
        assert_eq!(a.add_station_as(3, eb, 2000.0, 19.0 * k, 200, "B".into(), TEMPLATE_ISLAND, 2, 2000.0, 19.0 * k), 0, "{}", a.issues());
        // Single midway (7.5 m from each inner track, under LANE_GAP_M = 8.5 m) joins both into one lanes_around run.
        assert_eq!(a.add_route(&[0.0, 0.0, 0.0, 9.5 * k, 0.0, 0.0, 0.0, 4000.0, 9.5 * k, 0.0], &[], 1, false), 0, "{}", a.issues());
        assert_eq!(a.set_station_props(sta, 220, "A".into()), 0, "Finding 1 lengthen bridged cluster: {}", a.issues());
    }
    // T-7878 Finding 2: a built station with stored pushes + a held side in a 4 m gap allows a neighbour edit under its bend.
    {
        let mut a = api();
        let k = a.w.net.k_at(0.0);
        let e = route(&mut a, 4);
        // Island on tracks 0-1 at x = 800, then construct so pushes are stored and track is built.
        assert_eq!(a.add_station_as(3, e, 800.0, 0.0, 200, "A".into(), TEMPLATE_ISLAND, 2, 800.0, 4.0 * k), 0, "{}", a.issues());
        let sta = station_on(&a, e);
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        // Add a held island on tracks 2-3 (a 4 m gap with no stored push yet).
        assert_eq!(a.add_station_as(3, e, 800.0, 0.0, 200, "A".into(), TEMPLATE_ISLAND, 2, 800.0, -4.0 * k), 0, "{}", a.issues());
        assert!(a.w.net.station_planned(sta), "tracks 2-3 island should be held");
        // Place a neighbouring station under A's bend (A ends at 900, bend runs to ~1047; B at 1100 starts at 1000).
        assert_eq!(a.add_station_as(3, e, 1100.0, 0.0, 200, "B".into(), TEMPLATE_ISLAND, 2, 1100.0, 4.0 * k), 0, "Finding 2 neighbour under bend: {}", a.issues());
    }
    // T-7878 review 2 Finding 1: joining a 6-track station (with two identical +6 m pushes on an added outer track)
    // to a second station outside its side-by-side group keeps both +6 m pushes in Before::combined.
    {
        let mut a = api();
        let k = a.w.net.k_at(0.0);
        let e = route(&mut a, 6);
        assert_eq!(place(&mut a, e, 2000.0, TEMPLATE_SIDE, 6, 0.0), 0, "{}", a.issues());
        let s = station_on(&a, e);
        add_quoted(&mut a, e, 1);
        assert_eq!(a.add_route(&[0.0, 0.0, 0.0, 40.0 * k, 0.0, 0.0, 0.0, 4000.0, 40.0 * k, 0.0], &[], 2, false), 0, "{}", a.issues());
        let e2 = a.route_pieces[0];
        assert_eq!(a.add_station_as(3, e2, 2000.0, 40.0 * k, 200, "T".into(), TEMPLATE_ISLAND, 2, 2000.0, 40.0 * k), 0, "{}", a.issues());
        let t = station_on(&a, e2);
        assert_eq!(a.join_station(s, t), 0, "join 6-track added station to T: {}", a.issues());
    }
    // T-7894: a station keeps the next track beside it (11 m left of its centre line, 9 m past its outer track, or none).
    {
        let double = |a: &mut TrackApi, y: f64| {
            let y = y * a.w.net.k_at(0.0);
            assert_eq!(a.add_route(&[0.0, 0.0, 0.0, y, 0.0, 0.0, 0.0, 4000.0, y, 0.0], &[], 2, false), 0, "{}", a.issues());
            a.route_pieces[0]
        };
        let beside = |a: &mut TrackApi, st: u32, what: &str| {
            assert_eq!(a.kept_check(&[4.0, 6.0, 4.0, 4.0, 6.0]), "", "{what}");
            let v = a.node_flags_of(&[st]);
            assert_eq!(v.len(), 13);
            [v[11], v[12]]
        };
        let left_11 = |b: [f64; 2], what: &str| assert!((b[0] - 11.0).abs() < 0.011 && b[1].is_nan(), "{what}: {b:?}");
        let none = |b: [f64; 2], what: &str| assert!(b[0].is_nan() && b[1].is_nan(), "{what}: {b:?}");
        for second_node in [false, true] {
            let mut a = api();
            let k = a.w.net.k_at(0.0);
            let e = double(&mut a, 0.0);
            let next = double(&mut a, 13.0);
            a.preview_station_pick(e, 2000.0, 0.0, 200, TEMPLATE_SIDE, 2, 2000.0, 0.0);
            let hover = crate::track::wasm::test_util::preview_boxes_of(&a)[0].1;
            assert_eq!(place(&mut a, e, 2000.0, TEMPLATE_SIDE, 2, 0.0), 0, "{}", a.issues());
            let st = station_on(&a, e);
            left_11(hover, "hover");
            if second_node {
                let far = double(&mut a, -40.0);
                assert_eq!(a.add_station_as(3, far, 2000.0, -40.0 * k, 200, "T".into(), TEMPLATE_SIDE, 2, 2000.0, -40.0 * k), 0, "{}", a.issues());
                let t = station_on(&a, far);
                assert_eq!(a.join_station(st, t), 0, "{}", a.issues());
                assert_eq!(a.w.net.spread_node(st), t.min(st));
            }
            left_11(beside(&mut a, st, "placed"), "placed");
            assert!(a.station_besides().chunks_exact(3).any(|r| r[0] == f64::from(st) && r[1] == hover[0] && r[2].is_nan()));
            a.take_flag_changes();
            assert_eq!(a.delete_edge(next), 0, "{}", a.issues());
            assert!(a.peek_flag_nodes().contains(&st));
            none(beside(&mut a, st, "deleted"), "deleted");
            a.take_flag_changes();
            assert_eq!(a.undo(), 0);
            assert!(a.peek_flag_nodes().contains(&st));
            left_11(beside(&mut a, st, "undone"), "undone");
        }
        // a track forking off before one platform end, and one ending 20 m short of it
        for forks in [true, false] {
            let mut a = api();
            let k = a.w.net.k_at(0.0);
            let e = double(&mut a, 0.0);
            assert_eq!(place(&mut a, e, 2000.0, TEMPLATE_SIDE, 2, 0.0), 0, "{}", a.issues());
            let y = 11.0 * k;
            let (end, pis) = if forks { ([4000.0, y + 400.0], vec![2050.0, y, 0.0, 0.0]) } else { ([2080.0, y], vec![]) };
            assert_eq!(a.add_route(&[0.0, 0.0, 0.0, y, 0.0, 0.0, 0.0, end[0], end[1], 0.0], &pis, 1, false), 0, "{}", a.issues());
            let st = station_on(&a, e);
            none(beside(&mut a, st, "partway"), "partway");
        }
        // the next piece in line past both ends of a 20 m tram stop is the stop's own track
        let mut a = api();
        a.set_route_kind(crate::track::params::TrackKind::Tram as u8);
        assert_eq!(a.add_route(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1000.0, 0.0, 0.0], &[], 2, false), 0, "{}", a.issues());
        let mut on = |to: f64| {
            let n = a.route_end() as f64;
            let x = a.w.net.node_x[n as usize];
            assert_eq!(a.add_route(&[1.0, n, x, 0.0, 0.0, 0.0, 0.0, to, 0.0, 0.0], &[], 2, false), 0, "{}", a.issues());
            a.route_pieces[0]
        };
        let (stop, _) = (on(1030.0), on(2000.0));
        assert_eq!(a.add_station_as(3, stop, 1015.0, 0.0, 20, "S".into(), TEMPLATE_SIDE, 2, 1015.0, 0.0), 0, "{}", a.issues());
        let st = station_on(&a, stop);
        none(beside(&mut a, st, "tram stop"), "tram stop");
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
    for sides in [&[1][..], &[1, -1]] {
        for &side in sides {
            assert_eq!(a.add_track(&[e1], side), 0, "{}", a.issues());
        }
        assert_rails_kept("short piece", &a.w.net, &before, 1.0);
        for &side in sides {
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
        for _ in sides {
            assert_eq!(a.undo(), 0);
        }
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
        let g_l = (a.w.net.rail(pe, recs[0].key).off_at(mid).own_line_m() - a.w.net.rail(pe, recs[1].key).off_at(mid).own_line_m()).abs();
        let g_r = (a.w.net.rail(pe, recs[2].key).off_at(mid).own_line_m() - a.w.net.rail(pe, recs[3].key).off_at(mid).own_line_m()).abs();
        assert!((g_l - want_gap).abs() < 0.05 && (g_r - want_gap).abs() < 0.05, "tmpl={tmpl}: g_l={g_l:.3} g_r={g_r:.3}");
        // Old rails (including the cut station piece's staying tracks) kept within 1 mm.
        assert_rails_kept(&format!("t6554 passing tmpl={tmpl}"), &a.w.net, &before, 1.0);
    }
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
    d.tracks.recs_mut()[0].off = Some(crate::track::lateral::LineOff::from_cm(300));
    d.tracks.recs_mut()[1].off = Some(crate::track::lateral::LineOff::from_cm(-300));
    // T-6583: The spacing fixture sets explicit offsets.
    assert!(a.w.apply_and_derive_trial(Op::Edge { id: e, data: Some(d) }).is_ok());
    assert_eq!(a.add_track(&[e], 1), 0, "plain 6 m add: {}", a.issues());
    assert_eq!(a.w.net.edge_recs[e as usize].recs()[0].off, Some(crate::track::lateral::LineOff::from_cm(900)), "6 m double + 1 must sit at +900 cm");
    assert_eq!(a.undo(), 0);
    assert_eq!(place(&mut a, e, 2000.0, TEMPLATE_SIDE, 2, 0.0), 0, "{}", a.issues());
    assert_eq!(a.add_track(&[e], 1), 0, "side-platform 6 m add: {}", a.issues());
    assert_eq!(a.w.net.edge_recs[e as usize].recs()[0].off, Some(crate::track::lateral::LineOff::from_cm(900)));
    assert!(outer_gap(&a, e, 1, 2000.0) >= 10.0 - 1e-6);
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
fn t6570_passing_tracks_uncrossable_joints_and_fallbacks() {
    use crate::track::params::TrackKind;

    use crate::track::wasm::test_util::edge_at as piece_at_x;

    for tpl in [TEMPLATE_SIDE, TEMPLATE_ISLAND] {
        for dist in [10.0f64, 29.0, 100.0] {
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
            // At 29 m the bend fits from an island but falls short from side platforms even with 15 m curves.
            if dist < if tpl == TEMPLATE_SIDE { 33.0 } else { 21.0 } {
                super::tests::offset_tests::assert_passing_refused(a, st, true);
                continue;
            }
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
        let p_left = net.track_off_at(q, k0, mid_x - 0.5).own_line_m();
        let p_right = net.track_off_at(q, k0, mid_x + 0.5).own_line_m();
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

    // T-8179: a save from before stored pushes opens with a built station solved with the switched-off one beside it
    let opened = |off: bool, alone: bool| {
        let (mut a, ids) = built_beside_one_off();
        if !off { assert_eq!(a.set_blueprint_off(&[], &ids[1..], false), 0, "{}", a.issues()); }
        if alone { assert_eq!(a.remove_station(ids[1]), 0, "{}", a.issues()); }
        a.w.net.stations.iter_mut().flatten().for_each(|st| st.spread.clear());
        a.w.net.spreads_known = false;
        let bytes = a.save();
        let mut b = api();
        assert!(b.load(&bytes) && b.w.net.spreads_known);
        let net = &b.w.net;
        let n = (0..net.node_count() as u32).find(|&n| net.node_ok(n) && net.is_station(n) && net.station_built(n)).unwrap();
        net.stored_spread(n).to_vec()
    };
    let [off, on, alone] = [(true, false), (false, false), (false, true)].map(|(off, alone)| opened(off, alone));
    assert!(Network::pushes_differ(&on, &alone), "{on:?}\n{alone:?}");
    assert!(!Network::pushes_differ(&off, &on), "{off:?}\n{on:?}");
}

#[test]
fn t7114_a_station_too_near_a_branch_is_refused() {
    use crate::track::params::TrackKind;

    let mut a = api();
    assert_eq!(a.add_route(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1000.0, 0.0, 0.0], &[], 2, false), 0, "{}", a.issues());
    let d = a.route_pieces[0];
    let j = a.w.net.edge_b[d as usize];
    assert_eq!(a.add_route(&[1.0, j as f64, 1000.0, 0.0, 0.0, 0.0, 0.0, 2130.0, 0.0, 0.0], &[], 4, false), 0, "{}", a.issues());
    let q = a.route_pieces[0];

    let live = |a: &TrackApi| (
        (0..a.w.net.node_count() as u32).filter(|&n| a.w.net.node_ok(n)).count(),
        (0..a.w.net.edge_count() as u32).filter(|&e| a.w.net.edge_ok(e)).count(),
    );
    let before = live(&a);
    // 80 m platform centred at 1046 ends 6 m from the branch at 1000; outer 6 m push needs 23.75 m.
    let preview = a.preview_station_pick(q, 1046.0, 0.0, 80, TEMPLATE_ISLAND, 4, 1046.0, 0.0);
    assert_eq!(preview[0], 0.0, "{}", a.issue_kinds());
    assert_eq!(a.issue_kinds(), "NoRoomToSpread:Split");
    assert_ne!(a.add_station_as(3, q, 1046.0, 0.0, 80, "TooClose".into(), TEMPLATE_ISLAND, 4, 1046.0, 0.0), 0);
    assert_eq!(a.issue_kinds(), "NoRoomToSpread:Split");
    assert_eq!(live(&a), before);

    // Centred at 1070 ends 30 m from the branch: past the 23.75 m minimum-radius floor, short of the full S.
    let preview = a.preview_station_pick(q, 1070.0, 0.0, 80, TEMPLATE_ISLAND, 4, 1070.0, 0.0);
    assert_eq!(preview[0], 1.0, "{}", a.issue_kinds());
    assert_eq!(a.add_station_as(3, q, 1070.0, 0.0, 80, "Clear".into(), TEMPLATE_ISLAND, 4, 1070.0, 0.0), 0, "{}", a.issues());
    let st = station_on(&a, q);
    let pushes = a.w.net.stored_spread(st);
    assert!(!pushes.is_empty());
    let r_min = TrackKind::Regular.spec().min_radius;
    assert!(pushes.iter().any(|p| p.piece == q && p.d.out() > 1e-6 && near(p.l[0], 30.0)), "{pushes:?}");
    for p in pushes {
        for len in p.l {
            if len > 0.0 && p.d.out() > 1e-6 {
                let r = geom::s_radius(len, p.d.out());
                assert!(r >= r_min - 1e-6, "radius {r:.3} < {r_min} for {p:?}");
            }
        }
    }
}

#[test]
fn t7114_station_on_slow_track_builds() {
    use crate::track::params::TrackKind;
    let mut a = api();
    let e = route(&mut a, 2);
    // 15 km/h is slower than Regular rail's 25 m minimum curve (~19 km/h), so full < min_radius_s_len.
    a.w.net.edge_limit[e as usize] = 15;
    let vt = 15.0 / 3.6;
    let full = geom::s_len(3.0, vt);
    let r_floor = crate::track::throat::min_radius_s_len(3.0, TrackKind::Regular.spec().min_radius);
    assert!(full < r_floor, "expected full {full} < r_floor {r_floor}");
    assert_eq!(place(&mut a, e, 2000.0, TEMPLATE_ISLAND, 2, 0.0), 0, "{}", a.issues());
    let pushes = a.w.net.stored_spread(station(&a));
    assert_eq!(pushes.len(), 2, "{pushes:?}");
    for p in pushes {
        assert!(near(p.l[0], full) && near(p.l[1], full), "{p:?}");
    }
}

/// T-6318: two level stations of different lengths beside tracks that part 60 m out never put any track in the stored
/// spread twice (both tram 40 m beside train 200 m, and rail 60 m beside rail 200 m).
#[test]
fn t6318_parting_tracks_no_duplicate_spread() {
    for (kind, short_len) in [(3u8, 40u16), (0u8, 60u16)] {
        let mut a = api();
        let k = a.w.net.k_at(0.0);
        let main = route(&mut a, 2);
        // Second double runs parallel at y = -12 m up to x = 2060 m (tangent starts 80 m before PI at 2140), then curves away.
        a.set_route_kind(kind);
        let y = -12.0 * k;
        assert_eq!(
            a.add_route(
                &[0.0, 0.0, 0.0, y, 0.0, 0.0, 0.0, 2600.0, -300.0 * k, 0.0],
                &[2140.0, y, 300.0, 0.0],
                2,
                false,
            ),
            0,
            "kind {kind}: {}",
            a.issues(),
        );
        let side = (0..a.w.net.edge_count() as u32).find(|&f| a.w.net.edge_ok(f) && f != main).unwrap();
        a.set_route_kind(0);
        assert_eq!(
            a.add_station_as(3, main, 2000.0, 0.0, 200, "Main".into(), TEMPLATE_ISLAND, 2, 2000.0, 0.0),
            0,
            "kind {kind} main: {}",
            a.issues(),
        );
        assert_eq!(
            a.add_station_as(3, side, 2000.0, y, short_len, "Side".into(), TEMPLATE_SINGLE, 1, 2000.0, y - 4.0 * k),
            0,
            "kind {kind} side: {}",
            a.issues(),
        );
        let mut seen: Vec<(u32, u8)> = vec![];
        for n in 0..a.w.net.node_count() as u32 {
            if !a.w.net.node_ok(n) || !a.w.net.is_station(n) {
                continue;
            }
            if let Ok(pushes) = a.w.net.station_spread(n) {
                let mut local: Vec<(u32, u8)> = vec![];
                for p in pushes {
                    let key = (p.piece, p.key);
                    assert!(!local.contains(&key), "kind {kind}: duplicate push for {key:?} in node {n}");
                    local.push(key);
                }
                seen.extend(local);
            }
        }
        assert!(!seen.is_empty(), "kind {kind}: expected spreads");
    }
    assert_short_piece_beside_long_no_duplicate_group();
}

/// T-6318: a 40 m tram stop on a 100 m piece between junctions beside a 200 m train station never puts the train track
/// into two spread groups.
fn assert_short_piece_beside_long_no_duplicate_group() {
    let mut a = api();
    let k = a.w.net.k_at(0.0);
    let main = route(&mut a, 2);
    let y = -12.0 * k;
    // Build a 100 m tram piece from x = 1950 to 2050 with branches at both ends (junctions, so its corridor stops there).
    a.set_route_kind(3);
    assert_eq!(a.add_route(&[0.0, 0.0, 1950.0, y, 0.0, 0.0, 0.0, 2050.0, y, 0.0], &[], 2, false), 0, "{}", a.issues());
    let tram = (0..a.w.net.edge_count() as u32).find(|&f| a.w.net.edge_ok(f) && f != main).unwrap();
    let (na, nb) = (a.w.net.edge_a[tram as usize], a.w.net.edge_b[tram as usize]);
    assert_eq!(a.add_route(&[1.0, na as f64, 1950.0, y, 0.0, 0.0, 0.0, 1400.0, y, 0.0], &[], 2, false), 0, "{}", a.issues());
    assert_eq!(a.add_route(&[1.0, na as f64, 1950.0, y, 0.0, 0.0, 0.0, 1400.0, -300.0 * k, 0.0], &[], 2, false), 0, "{}", a.issues());
    assert_eq!(a.add_route(&[1.0, nb as f64, 2050.0, y, 0.0, 0.0, 0.0, 2600.0, y, 0.0], &[], 2, false), 0, "{}", a.issues());
    assert_eq!(a.add_route(&[1.0, nb as f64, 2050.0, y, 0.0, 0.0, 0.0, 2600.0, -300.0 * k, 0.0], &[], 2, false), 0, "{}", a.issues());
    a.set_route_kind(0);
    assert_eq!(a.add_station_as(3, main, 2000.0, 0.0, 200, "Main".into(), TEMPLATE_SIDE, 2, 2000.0, 0.0), 0, "{}", a.issues());
    assert_eq!(a.add_station_as(3, tram, 2000.0, y, 40, "Tram".into(), TEMPLATE_SIDE, 2, 2000.0, y), 0, "{}", a.issues());
    let st_main = station_on(&a, main);
    let st_tram = station_on(&a, tram);
    assert_eq!(a.w.net.station_of(st_main), a.w.net.station_of(st_tram), "joined into one station");
    let pushes = a.w.net.station_spread(st_main).unwrap();
    let mut keys: Vec<(u32, u8)> = vec![];
    for p in &pushes {
        assert!(!keys.contains(&(p.piece, p.key)), "duplicate push for ({}, {}) in {pushes:?}", p.piece, p.key);
        keys.push((p.piece, p.key));
    }
}

#[test]
fn t7207_a_platform_facing_a_beside_track_moves_nothing() {
    use super::draw::TEMPLATE_SINGLE;
    use super::tests::offset_tests::{assert_rails_kept, snapshot_rails};
    use crate::track::params::{PLATFORM_STRIP_M, TRACK_PITCH_M};
    use crate::track::wasm::test_util::live;

    // 1. Beside single, whole length (0 to 4000 at y = 4 m).
    {
        let mut a = api();
        a.set_track_spacing(4.0);
        let e = route(&mut a, 1);
        assert_eq!(place(&mut a, e, 2000.0, TEMPLATE_SINGLE, 1, 2.0), 0, "{}", a.issues());
        let st = station(&a);
        let (st_e, _) = a.w.net.anchor_of(st).unwrap();
        let k = a.w.net.k_at(0.0);
        let before_edges = live(&a);
        a.set_route_beside(st_e, st_e);
        assert_eq!(a.add_route(&[0.0, 0.0, 0.0, 4.0 * k, 0.0, 0.0, 0.0, 4000.0, 4.0 * k, 0.0], &[], 1, false), 0, "{}", a.issues());
        a.set_route_beside(u32::MAX, u32::MAX);
        let h = live(&a).into_iter().find(|id| !before_edges.contains(id)).unwrap();
        let rails = snapshot_rails(&a.w.net, 10.0);
        let before_save = a.save();

        let h_key = a.w.net.edge_recs[h as usize].recs()[0].key;
        let hs = a.w.net.project(h, 2000.0, 4.0 * k).0;
        let (_, hy, _) = a.w.net.track_pos_at(h, h_key, hs);
        let new = [crate::track::net::PlatformAt::On {
            piece: h,
            key: h_key,
            along: crate::track::net::Where::Mid(hs),
            face: 2,
        }];
        let (ghost_pushes, _) = a.pick_pushes(Some(st), &new, 200);

        let pv = a.preview_station_pick(h, 2000.0, hy, 200, TEMPLATE_SINGLE, 1, 2000.0, hy - 2.0 * k);
        assert_eq!(pv[0], 1.0, "block 1 preview: {}", a.issues());
        assert_eq!(a.add_station_as(3, h, 2000.0, hy, 200, "S2".into(), TEMPLATE_SINGLE, 1, 2000.0, hy - 2.0 * k), 0, "block 1 click: {}", a.issues());

        let st_h = station_on(&a, h);
        assert_eq!(a.w.net.station_of(st), a.w.net.station_of(st_h), "one joined station");
        assert!(a.w.net.node_platforms(st).next().is_some() && a.w.net.node_platforms(st_h).next().is_some(), "platforms on both tracks");
        assert_rails_kept("block 1 beside single", &a.w.net, &rails, 1.0);

        let e_key = a.w.net.edge_recs[st_e as usize].recs()[0].key;
        let gap_at = |x: f64| {
            let (se, _) = a.w.net.project(st_e, x, 0.0);
            let (_, py, _) = a.w.net.track_pos_at(st_e, e_key, se);
            let (sh, _) = a.w.net.project(h, x, 4.0 * k);
            let (_, hy, _) = a.w.net.track_pos_at(h, h_key, sh);
            (hy - py).abs() / k
        };
        for x in (1900..=2100).step_by(10) {
            let gap = gap_at(x as f64);
            assert!((gap - (TRACK_PITCH_M + PLATFORM_STRIP_M)).abs() <= 0.05, "x={x}: gap={gap:.3}");
        }
        for x in [1500.0, 2500.0] {
            let gap = gap_at(x);
            assert!((gap - 4.0).abs() <= 0.05, "x={x}: gap={gap:.3}");
        }

        let placed_pushes = a.w.net.station_spread(st).unwrap();
        assert_eq!(ghost_pushes.len(), placed_pushes.len(), "ghost {ghost_pushes:?} != placed {placed_pushes:?}");
        for (g, p) in ghost_pushes.iter().zip(&placed_pushes) {
            assert_eq!((g.piece, g.key), (p.piece, p.key));
            assert!(g.d.gap(p.d).abs() < 1e-6 && (g.s[0] - p.s[0]).abs() < 1e-6 && (g.s[1] - p.s[1]).abs() < 1e-6, "ghost {g:?} != placed {p:?}");
        }

        let after_save = a.save();
        assert_eq!(a.undo(), 0);
        assert_eq!(a.save(), before_save);
        assert_eq!(a.redo(), 0);
        assert_eq!(a.save(), after_save);
    }

    // 2. Same with a junction on the station track about 10 m past the platform's end.
    {
        let mut a = api();
        a.set_track_spacing(4.0);
        let k = a.w.net.k_at(0.0);
        assert_eq!(a.add_route(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2110.0, 0.0, 0.0], &[], 1, false), 0, "{}", a.issues());
        let e1 = a.route_pieces[0];
        let j = a.w.net.edge_b[e1 as usize];
        assert_eq!(a.add_route(&[1.0, j as f64, 2110.0, 0.0, 0.0, 0.0, 0.0, 4000.0, 0.0, 0.0], &[], 1, false), 0, "{}", a.issues());
        assert_eq!(a.add_route(&[1.0, j as f64, 2110.0, 0.0, 0.0, 0.0, 0.0, 2600.0, -200.0 * k, 0.0], &[], 1, false), 0, "{}", a.issues());
        assert_eq!(place(&mut a, e1, 2000.0, TEMPLATE_SINGLE, 1, 2.0), 0, "{}", a.issues());
        let st = station(&a);
        let (st_e, _) = a.w.net.anchor_of(st).unwrap();
        let before_edges = live(&a);
        a.set_route_beside(st_e, st_e);
        assert_eq!(a.add_route(&[0.0, 0.0, 0.0, 4.0 * k, 0.0, 0.0, 0.0, 4000.0, 4.0 * k, 0.0], &[], 1, false), 0, "{}", a.issues());
        a.set_route_beside(u32::MAX, u32::MAX);
        let h = live(&a).into_iter().find(|id| !before_edges.contains(id)).unwrap();
        let rails = snapshot_rails(&a.w.net, 10.0);
        let h_key = a.w.net.edge_recs[h as usize].recs()[0].key;
        let hs = a.w.net.project(h, 2000.0, 4.0 * k).0;
        let (_, hy, _) = a.w.net.track_pos_at(h, h_key, hs);
        let pv = a.preview_station_pick(h, 2000.0, hy, 200, TEMPLATE_SINGLE, 1, 2000.0, hy - 2.0 * k);
        assert_eq!(pv[0], 1.0, "block 2 preview: {}", a.issues());
        assert_eq!(a.add_station_as(3, h, 2000.0, hy, 200, "S2".into(), TEMPLATE_SINGLE, 1, 2000.0, hy - 2.0 * k), 0, "block 2 click: {}", a.issues());
        assert_rails_kept("block 2 near junction", &a.w.net, &rails, 1.0);
    }

    // 3. Add a track order: add_quoted beside the single side station, then platform on the added track facing the station.
    {
        let mut a = api();
        a.set_track_spacing(4.0);
        let k = a.w.net.k_at(0.0);
        let e = route(&mut a, 1);
        assert_eq!(place(&mut a, e, 2000.0, TEMPLATE_SINGLE, 1, 2.0), 0, "{}", a.issues());
        add_quoted(&mut a, e, 1);
        let rails = snapshot_rails(&a.w.net, 10.0);
        let added_key = a.w.net.edge_recs[e as usize].recs()[0].key;
        let es = a.w.net.project(e, 2000.0, 0.0).0;
        let (_, ay, _) = a.w.net.track_pos_at(e, added_key, es);
        let pv = a.preview_station_pick(e, 2000.0, ay, 200, TEMPLATE_SINGLE, 1, 2000.0, ay - 2.0 * k);
        assert_eq!(pv[0], 1.0, "block 3 preview: {}", a.issues());
        assert_eq!(a.add_station_as(3, e, 2000.0, ay, 200, "S2".into(), TEMPLATE_SINGLE, 1, 2000.0, ay - 2.0 * k), 0, "block 3 click: {}", a.issues());
        assert_rails_kept("block 3 add_track", &a.w.net, &rails, 1.0);
    }

    // 4. Short passing loop: beside track joined back to the station track ~40 m past each platform end.
    {
        let mut a = api();
        a.set_track_spacing(4.0);
        let k = a.w.net.k_at(0.0);
        assert_eq!(a.add_route(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1860.0, 0.0, 0.0], &[], 1, false), 0, "{}", a.issues());
        let e0 = a.route_pieces[0];
        let na = a.w.net.edge_b[e0 as usize];
        assert_eq!(a.add_route(&[1.0, na as f64, 1860.0, 0.0, 0.0, 0.0, 0.0, 2140.0, 0.0, 0.0], &[], 1, false), 0, "{}", a.issues());
        let e_mid = a.route_pieces[0];
        let nb = a.w.net.edge_b[e_mid as usize];
        assert_eq!(a.add_route(&[1.0, nb as f64, 2140.0, 0.0, 0.0, 0.0, 0.0, 4000.0, 0.0, 0.0], &[], 1, false), 0, "{}", a.issues());
        assert_eq!(place(&mut a, e_mid, 2000.0, TEMPLATE_SINGLE, 1, 2.0), 0, "{}", a.issues());
        let before_edges = live(&a);
        a.set_route_beside(e_mid, e_mid);
        assert_eq!(a.add_route(&[0.0, 0.0, 1900.0, 4.0 * k, 0.0, 0.0, 0.0, 2100.0, 4.0 * k, 0.0], &[], 1, false), 0, "{}", a.issues());
        a.set_route_beside(u32::MAX, u32::MAX);
        let h = live(&a).into_iter().find(|id| !before_edges.contains(id)).unwrap();
        let (ha, hb) = (a.w.net.edge_a[h as usize], a.w.net.edge_b[h as usize]);
        let (hax, hay) = (a.w.net.node_x[ha as usize], a.w.net.node_y[ha as usize]);
        let (hbx, hby) = (a.w.net.node_x[hb as usize], a.w.net.node_y[hb as usize]);
        assert_eq!(a.add_route(&[1.0, na as f64, 1860.0, 0.0, 0.0, 1.0, ha as f64, hax, hay, 0.0], &[], 1, false), 0, "loop join a: {}", a.issues());
        assert_eq!(a.add_route(&[1.0, hb as f64, hbx, hby, 0.0, 1.0, nb as f64, 2140.0, 0.0, 0.0], &[], 1, false), 0, "loop join b: {}", a.issues());
        let h_key = a.w.net.edge_recs[h as usize].recs()[0].key;
        let hs = a.w.net.project(h, 2000.0, 4.0 * k).0;
        let (_, hy, _) = a.w.net.track_pos_at(h, h_key, hs);
        let rc = a.add_station_as(3, h, 2000.0, hy, 200, "S2".into(), TEMPLATE_SINGLE, 1, 2000.0, hy - 2.0 * k);
        assert_eq!(rc, 0, "block 4 short passing loop: {}", a.issues());
        assert!(a.issues().is_empty(), "block 4 issues: {}", a.issues());
    }
}

#[test]
fn t7197_a_blueprint_platform_between_new_tracks_pushes_the_outer_one() {
    use super::draw::TEMPLATE_SINGLE;
    use super::tests::offset_tests::{assert_rails_kept, snapshot_rails};
    use crate::track::params::{PLATFORM_STRIP_M, TRACK_PITCH_M};

    let picture_rows = |a: &TrackApi, n: u32| -> (f64, Vec<(u8, f64, u8)>) {
        let v = a.station_picture(n);
        let mut k = 7;
        let mut out = vec![];
        for _ in 0..v[6] as usize {
            out.push((v[k + 1] as u8, v[k + 3], v[k + 8] as u8));
            k += PICTURE_ROW + v[k + 7] as usize;
        }
        (v[0], out)
    };
    let built_rails = |a: &TrackApi| -> Vec<(u32, u8, Vec<[f64; 2]>)> {
        snapshot_rails(&a.w.net, 10.0)
            .into_iter()
            .filter(|&(pe, key, _)| {
                a.w.net.edge_built[pe as usize] && a.w.net.edge_recs[pe as usize].recs().iter().any(|r| r.key == key && !r.planned)
            })
            .collect()
    };
    let setup = || -> (TrackApi, u32, u32) {
        let mut a = api();
        let e = route(&mut a, 2);
        assert_eq!(place(&mut a, e, 2000.0, TEMPLATE_SIDE, 2, 0.0), 0, "{}", a.issues());
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        let m = station(&a);
        add_quoted(&mut a, e, -1);
        add_quoted(&mut a, e, -1);
        (a, e, m)
    };

    const MASTER_QUOTE: f64 = 146.925914633230;

    // 1. Both new tracks blueprint: platform between them pushes the outer one out at once.
    {
        let (mut a, e, m) = setup();
        let (right, rows) = picture_rows(&a, m);
        assert_eq!(rows.len(), 4);
        let (k_inner, k_outer) = (rows[2].0, rows[3].0);
        let before_save = a.save();
        let cash_before = a.cash();
        let built_before = built_rails(&a);

        assert_eq!(a.add_station_platform(m, k_inner, right, 0, 1), 0, "{}", a.issues());
        assert!((a.cash() - cash_before).abs() < 1e-9, "adding blueprint platform charges nothing");
        assert_rails_kept("block 1 built tracks", &a.w.net, &built_before, 1.0);
        let quote = a.blueprint_cost();
        assert!((quote - MASTER_QUOTE).abs() < 1e-6, "block 1 quote {quote} vs master {MASTER_QUOTE}");
        for s in [1910.0, 2000.0, 2090.0] {
            let gap = (a.w.net.rail(e, k_inner).off_at(s).own_line_m() - a.w.net.rail(e, k_outer).off_at(s).own_line_m()).abs();
            assert!((gap - (TRACK_PITCH_M + PLATFORM_STRIP_M)).abs() < 1e-3, "block 1 gap at {s}: {gap}");
        }
        assert!(a.w.net.station_planned(m) && a.w.net.has_blueprint_platforms(m));
        assert_eq!(a.station_planned_slots(m), vec![2]);
        let (_, rows_after) = picture_rows(&a, m);
        assert_ne!(rows_after[2].2 >> 4, 0, "picture must still mark laid blueprint platform held");

        let after_save = a.save();
        assert_eq!(a.undo(), 0);
        assert_eq!(a.save(), before_save);
        assert_eq!(a.redo(), 0);
        assert_eq!(a.save(), after_save);

        let all_before_construct = snapshot_rails(&a.w.net, 10.0);
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        let charged = cash_before - a.cash();
        assert!((charged - quote).abs() < 1e-6, "charged {charged} vs quote {quote}");
        assert_rails_kept("block 1 across construct", &a.w.net, &all_before_construct, 1.0);
    }

    // 2. Built track would move: stays held until Construct.
    {
        let (mut a, _e, m) = setup();
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        let (right, rows) = picture_rows(&a, m);
        let k_inner = rows[2].0;
        let spread_before = a.w.net.station_spread(m).unwrap();
        let rails_before = snapshot_rails(&a.w.net, 10.0);

        assert_eq!(a.add_station_platform(m, k_inner, right, 0, 1), 0, "{}", a.issues());
        assert_eq!(a.w.net.station_spread(m).unwrap(), spread_before, "built track must stay unmoved until Construct");
        assert_rails_kept("block 2 built track", &a.w.net, &rails_before, 1.0);
    }

    // 3. Station tool click joining the station on the inner new track.
    {
        let (mut a, e, m) = setup();
        let k = a.w.net.k_at(0.0);
        let (_, rows) = picture_rows(&a, m);
        let (k_inner, k_outer) = (rows[2].0, rows[3].0);
        let before_save = a.save();
        let cash_before = a.cash();
        let built_before = built_rails(&a);

        let es = a.w.net.project(e, 2000.0, 0.0).0;
        let (_, iy, _) = a.w.net.track_pos_at(e, k_inner, es);
        assert_eq!(a.add_station_as(3, e, 2000.0, iy, 200, "S2".into(), TEMPLATE_SINGLE, 1, 2000.0, iy - 1.0 * k), 0, "{}", a.issues());
        let station_count = (0..a.w.net.node_count() as u32).filter(|&n| a.w.net.node_ok(n) && a.w.net.anchor_of(n).is_some()).count();
        assert_eq!(station_count, 1, "station tool click must join existing station");
        assert!((a.cash() - cash_before).abs() < 1e-9, "joining blueprint platform charges nothing");
        assert_rails_kept("block 3 built tracks", &a.w.net, &built_before, 1.0);
        let quote = a.blueprint_cost();
        assert!((quote - MASTER_QUOTE).abs() < 1e-6, "block 3 quote {quote} vs master {MASTER_QUOTE}");
        for s in [1910.0, 2000.0, 2090.0] {
            let gap = (a.w.net.rail(e, k_inner).off_at(s).own_line_m() - a.w.net.rail(e, k_outer).off_at(s).own_line_m()).abs();
            assert!((gap - (TRACK_PITCH_M + PLATFORM_STRIP_M)).abs() < 1e-3, "block 3 gap at {s}: {gap}");
        }
        assert!(a.w.net.station_planned(m) && a.w.net.has_blueprint_platforms(m));
        assert_eq!(a.station_planned_slots(m), vec![2]);
        let (_, rows_after) = picture_rows(&a, m);
        assert_ne!(rows_after[2].2 >> 4, 0, "picture must still mark joined laid blueprint platform held");

        let after_save = a.save();
        assert_eq!(a.undo(), 0);
        assert_eq!(a.save(), before_save);
        assert_eq!(a.redo(), 0);
        assert_eq!(a.save(), after_save);

        let all_before_construct = snapshot_rails(&a.w.net, 10.0);
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        let charged = cash_before - a.cash();
        assert!((charged - quote).abs() < 1e-6, "charged {charged} vs quote {quote}");
        assert_rails_kept("block 3 across construct", &a.w.net, &all_before_construct, 1.0);
    }

    // 4. Editing a laid blueprint platform: use-only edit, no-op check, piece-only Construct, and failed re-lay.
    {
        use crate::track::net::{face_blueprint, face_plan, face_use, BOARD_ONLY, FACE_LEFT, FACE_RIGHT, FACE_SIDES};
        let (mut a, e, m) = setup();
        let (right, rows) = picture_rows(&a, m);
        let k_inner = rows[2].0;
        let cash_before = a.cash();
        assert_eq!(a.add_station_platform(m, k_inner, right, 0, 1), 0, "{}", a.issues());
        let quote_all = a.blueprint_cost();
        assert!((quote_all - MASTER_QUOTE).abs() < 1e-6);

        let (_, rows_added) = picture_rows(&a, m);
        let pid = rows_added[2].1 as u32;
        let face_of = |a: &TrackApi| -> u16 {
            match a.w.net.platform(crate::track::net::PlatformId(pid)).unwrap().at().unwrap() {
                crate::track::net::PlatformAt::On { face, .. } => face,
            }
        };
        assert!(face_blueprint(face_of(&a)));
        assert_eq!(face_of(&a) & FACE_SIDES, FACE_RIGHT);
        assert_eq!(face_plan(face_of(&a)), FACE_RIGHT);

        // Use-only edit on a laid blueprint: keeps laid sides and rails, updates use, free.
        let before_use = a.save();
        let rails_before_use = snapshot_rails(&a.w.net, 10.0);
        assert_eq!(a.set_platform_edges(m, pid, right, 0, 2), 0, "{}", a.issues());
        assert!((a.cash() - cash_before).abs() < 1e-9);
        assert_eq!(face_of(&a) & FACE_SIDES, FACE_RIGHT);
        assert_eq!(face_plan(face_of(&a)), FACE_RIGHT);
        assert_eq!(face_use(face_of(&a), true), BOARD_ONLY);
        assert_rails_kept("block 4 use-only edit", &a.w.net, &rails_before_use, 1.0);
        let after_use = a.save();

        // No-op edit on a laid blueprint pushes nothing to the undo stack.
        assert_eq!(a.set_platform_edges(m, pid, right, 0, 2), 0, "{}", a.issues());
        assert_eq!(a.save(), after_use);
        assert_eq!(a.undo(), 0);
        assert_eq!(a.save(), before_use, "no-op must not have pushed an undo entry");
        assert_eq!(a.redo(), 0);
        assert_eq!(a.save(), after_use);

        // Piece-only Construct while the laid blueprint holds a push: rails stay put; the push's price is charged
        // with the piece because the outer track is now built with its stored push, leaving 0 for the platform later.
        let rails_before_piece = snapshot_rails(&a.w.net, 10.0);
        assert_eq!(a.construct(&[e], &[]), 0, "{}", a.issues());
        let piece_charged = cash_before - a.cash();
        assert_rails_kept("block 4 piece-only construct", &a.w.net, &rails_before_piece, 1.0);
        assert!(a.w.net.station_planned(m) && a.w.net.has_blueprint_platforms(m));
        assert!((piece_charged - quote_all).abs() < 1e-6, "piece_charged {piece_charged} vs quote_all {quote_all}");
        assert!(a.blueprint_cost() < 1e-9, "remaining blueprint cost after piece construct: {}", a.blueprint_cost());

        // Failed re-lay after piece Construct: flipping the blueprint platform's edge toward the built track is held,
        // keeps the old laid sides (FACE_RIGHT) while updating face_plan (FACE_LEFT), and moves no now-built rail.
        let cash_after_piece = a.cash();
        let rails_before_flip = snapshot_rails(&a.w.net, 10.0);
        assert_eq!(a.set_platform_edges(m, pid, right, 1, 0), 0, "{}", a.issues());
        assert!((a.cash() - cash_after_piece).abs() < 1e-9);
        assert!(face_blueprint(face_of(&a)));
        assert_eq!(face_of(&a) & FACE_SIDES, FACE_RIGHT, "held edit must keep old laid sides");
        assert_eq!(face_plan(face_of(&a)), FACE_LEFT, "held edit updates plan");
        assert_rails_kept("block 4 failed re-lay", &a.w.net, &rails_before_flip, 1.0);
        let (_, rows_flipped) = picture_rows(&a, m);
        assert_ne!(rows_flipped[2].2 >> 4, 0, "picture must mark held planned edge");

        // Constructing the station afterwards builds the platform with its new plan.
        assert_eq!(a.construct(&[], &[m]), 0, "{}", a.issues());
        assert!(!face_blueprint(face_of(&a)));
        assert_eq!(face_of(&a) & FACE_SIDES, FACE_LEFT);
        assert_eq!(face_plan(face_of(&a)), 0);
    }
}

#[test]
fn t7261_inside_track_curve_is_refused() {
    let (mut a, e, j, _st, len, _keys) = quad_end(TEMPLATE_SIDE);
    let (x, y) = (a.w.net.node_x[j as usize], a.w.net.node_y[j as usize]);
    let k = a.w.net.k_at(y);
    let dx = 30.0 * k;
    let ends_in = [1.0, j as f64, x, y, 0.0, 0.0, 0.0, x + dx, y + 80.0 * k, 0.0];
    let pis = [x + dx, y, 0.0, 0.0];
    a.set_route_pick(&[e as f64, 0.0, len, -1.0, -1.0, -1.0, f64::NAN, -1.0]);
    let pv = a.preview_route(&ends_in, &pis, 1, false);
    assert_eq!(pv[0], 0.0, "preview should refuse tight inside track");
    assert!(a.issue_kinds().contains("Geom:RadiusTooSmall"), "{}", a.issue_kinds());

    a.set_route_pick(&[e as f64, 0.0, len, -1.0, -1.0, -1.0, f64::NAN, -1.0]);
    assert_ne!(a.add_route(&ends_in, &pis, 1, false), 0, "add_route should refuse tight inside track");
    assert!(a.issue_kinds().contains("Geom:RadiusTooSmall"), "{}", a.issue_kinds());

    // Turning outward with rail radius >= 31 m keeps both rail and shifted centre line >= 25 m and is laid.
    let dx_out = 120.0 * k;
    let ends_out = [1.0, j as f64, x, y, 0.0, 0.0, 0.0, x + dx_out, y - 120.0 * k, 0.0];
    let pis_out = [x + dx_out, y, 36.0, 0.0];
    a.set_route_pick(&[e as f64, 0.0, len, -1.0, -1.0, -1.0, f64::NAN, -1.0]);
    assert_eq!(a.add_route(&ends_out, &pis_out, 1, false), 0, "{}", a.issues());

    // A standard double at 25 m is still laid.
    let mut b = api();
    let kb = b.w.net.k_at(0.0);
    assert_eq!(b.add_route(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 80.0 * kb, 120.0 * kb, 0.0], &[80.0 * kb, 0.0, 25.0, 0.0], 2, false), 0, "{}", b.issues());
}

fn tight_blueprint() -> (TrackApi, u32) {
    let (mut a, e, j, _st, len, _keys) = quad_end(TEMPLATE_SIDE);
    let (x, y) = (a.w.net.node_x[j as usize], a.w.net.node_y[j as usize]);
    let k = a.w.net.k_at(y);
    let dx = 30.0 * k;
    let ends_in = [1.0, j as f64, x, y, 0.0, 0.0, 0.0, x + dx, y + 80.0 * k, 0.0];
    let pis_in = [x + dx, y, 0.0, 0.0];
    a.set_route_pick(&[e as f64, 0.0, len, -1.0, -1.0, -1.0, f64::NAN, -1.0]);
    let (op, _, _, _) = a.route_op(&ends_in, &pis_in, 1, false).unwrap();
    let tight = a.route_pieces[0];
    assert!(a.w.apply_and_derive_trial(op).is_ok());
    assert_eq!(a.w.net.built_tracks(tight), 0);

    (a, tight)
}

#[test]
fn t7261_construct_refuses_a_tight_blueprint() {
    let (mut a, tight) = tight_blueprint();
    let before_save = a.save();
    assert_ne!(a.construct(&[tight], &[]), 0, "construct must refuse tight blueprint");
    assert!(a.issue_kinds().contains("Geom:RadiusTooSmall"), "{}", a.issue_kinds());
    assert_eq!(a.issue_nodes(), [a.w.net.end_node(tight, 0), a.w.net.end_node(tight, 1)]);
    assert_eq!(a.w.net.built_tracks(tight), 0);
    assert_eq!(a.save(), before_save, "refused construct must change nothing");

    // An unrelated edit beside it is still accepted.
    assert_eq!(a.add_route(&[0.0, 0.0, 0.0, 300.0, 0.0, 0.0, 0.0, 400.0, 300.0, 0.0], &[], 2, false), 0, "{}", a.issues());

    let with_bus = || {
        let (mut a, _) = tight_blueprint();
        crate::track::wasm::test_util::planned_brt(&mut a);
        a
    };
    let before = with_bus().save();
    let mut price = with_bus();
    assert!(price.blueprint_quote().len() > 1);
    let mut build = with_bus();
    assert_ne!(build.construct_all(), 0);
    assert!(build.issue_kinds().contains("Geom:RadiusTooSmall"), "{}", build.issue_kinds());
    assert_eq!((price.save() == before, build.save() == before), (true, true), "refused price and Construct all");
}

/// T-8103: a crossover cuts the piece it is on twice, and the curve past it was too tight before.
#[test]
fn t8103_a_cut_keeps_an_old_tight_curve() {
    use crate::track::wasm::test_util::{edge_at, from_old_save, scenes::straight};
    let mut a = straight(2, 3000.0, &[(300.0, "West")]).a;
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let e = edge_at(&a, 2000.0);
    let mut d = a.w.net.edge_data(e).unwrap();
    let end = d.b;
    let node = a.w.net.node_data(end).unwrap();
    let (x, y) = (node.x, node.y);
    let k = a.w.net.k_at(y);
    d.pis = vec![Corner { x, y, radius: 0.0 }];
    let moved = Op::Batch(vec![Op::Node { id: end, data: Some(NodeData { x: x + 5.0 * k, y: y + 14.0 * k, ..node }) }, from_old_save(e, d)]);
    a.w.apply_and_derive_trial(moved).unwrap();
    let faults = |a: &TrackApi| {
        let all: Vec<u32> = (0..a.w.net.edge_count() as u32).collect();
        a.w.net.validate(&all, &[], &[])
    };
    assert!(matches!(faults(&a)[..], [Issue::Geom { edge, .. }] if edge == e), "{:?}", faults(&a));
    let split = Op::Split { edge: e, s: 1000.0, node: a.w.net.alloc_node(), new_edge: a.w.net.alloc_edge() };
    a.w.apply(split).unwrap();
    assert!(matches!(faults(&a)[..], [Issue::Geom { edge, .. }] if edge != e), "{:?}", faults(&a));
    a.w.undo().unwrap().unwrap();
    a.set_route_join(&[1500.0, 2.0, 1650.0, -2.0]);
    let ends = [[2.0, e as f64, 1500.0, 2.0, 0.0], [2.0, e as f64, 1650.0, -2.0, 0.0]].concat();
    assert_eq!(a.add_route(&ends, &[], 1, false), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert!(matches!(faults(&a)[..], [Issue::Geom { edge, .. }] if edge != e), "{:?}", faults(&a));
}

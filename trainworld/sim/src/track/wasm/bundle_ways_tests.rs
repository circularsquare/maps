use super::connect_tests::{connect, new_key, scene, Scene};
use super::*;
use crate::track::compile::{default_way, WAY_AB, WAY_BA};
use crate::track::net::PlatformAt;
use crate::track::tracks::Tracks;
use crate::track::wasm::test_util::{api_rich_side as api, at_node, ends, free, node_near};

use crate::track::wasm::test_util::scenes::{chain, piece_between as piece, Chain};
use super::trackpaths_tests::{add_outer_tracks, lay};

/// Doubles W (0, 0) - X - M - Y - E (8000, 0), drawn one by one (plain joints), stations at W and E, and X - M laid
/// again as one piece of 4 tracks the player gave no way, its outer two loose at both ends: the doubles carry on into
/// its middle two.
fn quad(rh: bool) -> (TrackApi, [u32; 5], u32) {
    let Chain { mut a, nodes: ns, xm: q, my, .. } = chain(api(rh), None);
    a.set_quad_by_direction(true);
    add_outer_tracks(&mut a, q);
    // Reverse the feeding doubles so their ways differ from the 4-track default (A A B B -> voted A B A B).
    let (w0, w1) = if rh { (WAY_AB, WAY_BA) } else { (WAY_BA, WAY_AB) };
    let wx = piece(&a, ns[0], ns[1]);
    lay(&mut a, &[(wx, &[w0, w1]), (my, &[w0, w1]), (q, &[0; 4])]);
    (a, ns, q)
}

/// T-6108: wide track keeps its stored ways after later edits (linking a single, reversing or deleting a neighbouring double).
#[test]
fn t6108_wide_track_keeps_its_way_after_edits() {
    for rh in [true, false] {
        let (mut a, [w, x, ..], q) = quad(rh);
        let laid = Tracks::new(4).ways(rh);
        assert_eq!(a.w.net.slot_ways(q), laid, "rh {rh}: starts as laid");
        let d = piece(&a, w, x);
        let (d0, d1) = (default_way(2, 0, rh), default_way(2, 1, rh));
        assert_eq!(a.set_tracks_way(&[d, d], &[0, 1], &[d0, d1]), 0, "{}", a.issues());
        assert_eq!(a.w.net.slot_ways(q), laid, "rh {rh}: reversing neighbouring double changes nothing");
        assert_eq!(a.delete_edge(d), 0, "{}", a.issues());
        assert_eq!(a.w.net.slot_ways(q), laid, "rh {rh}: deleting neighbouring double changes nothing");

        // Linking a single into an unset 4-track piece leaves its way unchanged
        let (Scene { mut a, nodes, xm, my, .. }, _) = scene(rh);
        let [_, x, ..] = nodes;
        let west = new_key(&a, xm, WAY_BA);
        let slots = [xm, my].map(|p| a.w.net.edge_recs[p as usize].slot_of(west).unwrap() as usize);
        let k = kk(a.w.net.frame().scaled(), a.w.net.node_y[x as usize]);
        let ow = {
            let net = &a.w.net;
            net.piece_tracks(xm).map(|t| net.track(t)).find(|t| t.key == west).unwrap().off.own_line_m() * k
        };
        let south = if rh { -2.0 } else { 2.0 };
        let _single = connect(&mut a, x, ow, 1300.0, south, 1700.0, 60.0);
        for (i, p) in [xm, my].into_iter().enumerate() {
            assert_eq!(a.w.net.slot_ways(p)[slots[i]], WAY_BA, "rh {rh}: linked single leaves {p} westbound");
        }
    }

    // T-7054: `Tracks::new` derives default partners from `compile::default_way` via `Tracks::pairs` for every count.
    for n in 1u8..=16 {
        let t = Tracks::new(n);
        assert!(t.valid(), "n={n}: valid");
        let partners: Vec<Option<u8>> = t.recs().iter().map(|r| r.partner).collect();
        for rh in [true, false] {
            let mut repaired = t.clone();
            repaired.repair(rh);
            let rep_partners: Vec<Option<u8>> = repaired.recs().iter().map(|r| r.partner).collect();
            assert_eq!(partners, rep_partners, "n={n} rh={rh}: Tracks::new matches repair");
        }
    }
    let p = |n: u8| Tracks::new(n).recs().iter().map(|r| r.partner).collect::<Vec<_>>();
    assert_eq!(p(1), vec![None]);
    assert_eq!(p(2), vec![Some(1), Some(0)]);
    assert_eq!(p(3), vec![Some(2), Some(1), Some(0)]);
    assert_eq!(p(4), vec![Some(3), Some(2), Some(1), Some(0)]);
    assert_eq!(p(5), vec![Some(1), Some(0), Some(2), Some(4), Some(3)]);
    assert_eq!(p(6), vec![Some(1), Some(0), Some(3), Some(2), Some(5), Some(4)]);
}

/// T-4980, T-5062: on a 4-track piece, placing one platform by pointer picks the track under the pointer directly
/// (`lane_window`) and derives `station_one` from its slot way.
#[test]
fn t4980_one_platform_pick_on_quad_reads_slot_way() {
    for rh in [true, false] {
        for slot in [1usize, 2] {
            let (mut a, _, q) = quad(rh);
            let ways = a.w.net.slot_ways(q);
            let mid = a.w.net.edge_len[q as usize] * 0.5;
            let (x, y, _) = crate::track::geom::pos_at(a.w.net.edge_pieces(q), mid);
            let k = kk(a.w.net.frame().scaled(), y);
            let off_y = a.w.net.edge_recs[q as usize].slot_off_m(slot).own_line_m() * k;
            let key = a.w.net.edge_recs[q as usize].recs()[slot].key;
            let along = crate::track::net::one_for_travel(0.0);
            let before = a.w.net.node_count() as u32;
            assert_eq!(a.add_station_as(3, q, x, y, 200, format!("P{slot}"), super::stations::TEMPLATE_SINGLE, 1, x, y + off_y), 0, "rh {rh} slot {slot}: {}", a.issues());
            let st = (before..a.w.net.node_count() as u32).find(|&n| a.w.net.node_ok(n) && a.w.net.is_station(n)).unwrap();
            let sd = a.w.net.station_data(st).unwrap();
            let plats: Vec<_> = sd.at.all().collect();
            assert_eq!(plats.len(), 1, "rh {rh} slot {slot}: single platform only");
            assert!(matches!(plats[0], PlatformAt::On { piece, key: k, .. } if *piece == q && *k == key), "rh {rh} slot {slot}: picked track {key}, got {:?}", plats[0]);
            assert_ne!(sd.one, 0, "rh {rh} slot {slot}: derived one-track way");
            assert_ne!(ways[slot] & Network::platform_way(along, (sd.one - 1) as usize), 0, "rh {rh} slot {slot}: derived way {} matches slot way {}", sd.one, ways[slot]);
        }
    }
}

/// T-7054: a single platform on a held track (loop widened before Construct) keeps its track's laid way across
/// blueprint, save/load, and Construct; a 3-track middle (laid two-way) keeps master's four pinned directions.
#[test]
fn t7054_held_track_platform_keeps_its_way() {
    let setup = |rh: bool, sides: &[i32]| -> (TrackApi, u32, usize, u8) {
        let mut a = api(rh);
        assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(4000.0, 0.0)), &[], 1, false), 0, "{}", a.issues());
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        let s0 = piece(&a, node_near(&a, 0.0, 0.0), node_near(&a, 4000.0, 0.0));
        assert_eq!(a.add_station(2, s0, 2000.0, 0.0, 300, "Loop".into()), 0, "{}", a.issues());
        let loop_st = (0..a.w.net.node_count() as u32).find(|&n| a.w.net.node_ok(n) && a.w.net.is_station(n)).unwrap();
        let (e, _) = a.w.net.anchor_of(loop_st).unwrap();
        assert_eq!(a.remove_station(loop_st), 0, "{}", a.issues());
        let key = a.w.net.edge_recs[e as usize].recs().iter().find(|r| !r.planned).unwrap().key;
        for &side in sides {
            assert_eq!(a.add_track(&[e], side), 0, "rh={rh} side={side}: {}", a.issues());
        }
        let slot = a.w.net.edge_recs[e as usize].slot_of(key).unwrap() as usize;
        assert!(a.w.net.edge_recs[e as usize].holds(slot), "rh={rh} sides={sides:?}: old track stays held");
        let want_way = if rh { WAY_AB } else { WAY_BA };
        (a, e, slot, want_way)
    };

    for rh in [true, false] {
        // 1. Widened to 3 tracks (held at slot 1, own laid way != default_way(3, 1)), 6 tracks (held at slot 1,
        //    old half-split wrong), and 6 tracks with a left track added (held at slot 2, own laid way != default_way(6, 2)).
        for sides in [&[1][..], &[1, 1, 1, 1][..], &[-1, 1, 1, 1][..]] {
            let (mut a, e, slot, want_way) = setup(rh, sides);
            let want_one = if want_way == WAY_AB { 1 } else { 2 };
            let mid = a.w.net.edge_len[e as usize] * 0.5;
            let (x, y, _) = crate::track::geom::pos_at(a.w.net.edge_pieces(e), mid);
            let k = kk(a.w.net.frame().scaled(), y);
            let off_y = a.w.net.edge_recs[e as usize].slot_off_m(slot).own_line_m() * k;
            assert_eq!(a.add_station_as(3, e, x, y, 100, "Held".into(), super::stations::TEMPLATE_SINGLE, 1, x, y + off_y), 0, "rh={rh} sides={sides:?}: {}", a.issues());
            let st = (0..a.w.net.node_count() as u32).find(|&n| a.w.net.node_ok(n) && a.w.net.is_station(n)).unwrap();
            let bp_one = a.w.net.station_one(st);
            assert_eq!(bp_one, want_one, "rh={rh} sides={sides:?}: blueprint station_one matches laid way");

            // Save & load while still held preserves station_one.
            let mut b = api(rh);
            assert!(b.load(&a.save()), "rh={rh} sides={sides:?}: load");
            assert!(b.w.net.edge_recs[e as usize].holds(slot), "rh={rh} sides={sides:?}: loaded still held");
            assert_eq!(b.w.net.station_one(st), bp_one, "rh={rh} sides={sides:?}: loaded station_one unchanged");

            // Construct keeps station_one and matches the constructed slot's running way.
            assert_eq!(a.construct_all(), 0, "rh={rh} sides={sides:?}: {}", a.issues());
            assert_eq!(a.w.net.station_one(st), bp_one, "rh={rh} sides={sides:?}: constructed station_one unchanged");
            assert_eq!(a.w.net.slot_ways(e)[slot], want_way, "rh={rh} sides={sides:?}: constructed slot_way");
        }
    }

    // 2. 3-track middle (laid two-way): pinned master values for (east/west, rh true/false) stay unchanged on saves.
    for (x0, x1, rh, pinned) in [
        (0.0, 3000.0, true, 2u8),
        (0.0, 3000.0, false, 1u8),
        (3000.0, 0.0, true, 1u8),
        (3000.0, 0.0, false, 2u8),
    ] {
        let mut a = api(rh);
        assert_eq!(a.add_route(&ends(free(x0, 0.0), free(x1, 0.0)), &[], 3, false), 0, "{}", a.issues());
        let e = piece(&a, node_near(&a, x0, 0.0), node_near(&a, x1, 0.0));
        let mid = a.w.net.edge_len[e as usize] * 0.5;
        let (x, y, _) = crate::track::geom::pos_at(a.w.net.edge_pieces(e), mid);
        assert_eq!(a.add_station_as(3, e, x, y, 100, "Mid".into(), super::stations::TEMPLATE_SINGLE, 1, x, y), 0, "{}", a.issues());
        let st = (0..a.w.net.node_count() as u32).find(|&n| a.w.net.node_ok(n) && a.w.net.is_station(n)).unwrap();
        assert_eq!(a.w.net.station_one(st), pinned, "x0={x0} x1={x1} rh={rh}: 3-track middle keeps master direction");
    }
}

/// T-6080 (Landing B, Shape 2): widening off a reversed double (t4993's shape) copies pair by pair with no crossing
/// and nothing set (quad -> [right, right, left, left], triple likewise); an A A double widens to A A A A.
#[test]
fn t6080_t6108_wider_off_reversed_and_same_way_double() {
    for rh in [true, false] {
        let (left_w, right_w) = if rh { (WAY_BA, WAY_AB) } else { (WAY_AB, WAY_BA) };

        // 1. Quad off reversed double -> [right_w, right_w, left_w, left_w], q0/q1 to d0, q2/q3 to d1, no crossing
        let mut a = api(rh);
        assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(3000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
        let end = node_near(&a, 3000.0, 0.0);
        let d = piece(&a, node_near(&a, 0.0, 0.0), end);
        assert_eq!(a.set_tracks_way(&[d, d], &[0, 1], &[right_w, left_w]), 0, "{}", a.issues());
        let stroke = ends(at_node(&a, end), free(5000.0, 0.0));
        let pv = a.preview_route(&stroke, &[], 4, false);
        assert_eq!(pv[0], 1.0, "rh {rh}: quad preview ok");
        let pv_ways = a.route_slot_ways();
        assert_eq!(a.add_route(&stroke, &[], 4, false), 0, "{}", a.issues());
        let q = piece(&a, end, node_near(&a, 5000.0, 0.0));
        let want_q = vec![right_w, right_w, left_w, left_w];
        assert_eq!(a.w.net.slot_ways(q), want_q, "rh {rh}: quad off reversed double lays E E W W / W W E E");
        assert_eq!(pv_ways, want_q, "rh {rh}: preview equals laid");
        assert!(a.w.net.edge_recs[q as usize].recs().iter().all(|r| !r.set), "rh {rh}: nothing set");
        assert!(!crate::track::capacity::junction_crosses(&a.w.net, end), "rh {rh}: no crossing at widen node");
        let conns = a.w.net.conns_at(end);
        let d_id = |s: usize| a.w.net.edge_recs[d as usize].recs()[s].end[1];
        let q_id = |s: usize| a.w.net.edge_recs[q as usize].recs()[s].end[0];
        let has = |x: u32, y: u32| conns.contains(&(x.min(y), x.max(y)));
        assert!(has(q_id(0), d_id(0)) && has(q_id(1), d_id(0)) && has(q_id(2), d_id(1)) && has(q_id(3), d_id(1)), "rh {rh}: q0/q1 to d0, q2/q3 to d1");

        // 2. Triple off reversed double: no crossing, nothing set, copies each paired track's way
        let mut b = api(rh);
        assert_eq!(b.add_route(&ends(free(0.0, 0.0), free(3000.0, 0.0)), &[], 2, false), 0, "{}", b.issues());
        let end_b = node_near(&b, 3000.0, 0.0);
        let d_b = piece(&b, node_near(&b, 0.0, 0.0), end_b);
        assert_eq!(b.set_tracks_way(&[d_b, d_b], &[0, 1], &[right_w, left_w]), 0, "{}", b.issues());
        assert_eq!(b.add_route(&ends(at_node(&b, end_b), free(5000.0, 0.0)), &[], 3, false), 0, "{}", b.issues());
        let t3 = piece(&b, end_b, node_near(&b, 5000.0, 0.0));
        let want_t3 = if rh { vec![right_w, right_w, left_w] } else { vec![right_w, left_w, left_w] };
        assert_eq!(b.w.net.slot_ways(t3), want_t3, "rh {rh}: triple off reversed double");
        assert!(b.w.net.edge_recs[t3 as usize].recs().iter().all(|r| !r.set), "rh {rh}: triple nothing set");
        assert!(!crate::track::capacity::junction_crosses(&b.w.net, end_b), "rh {rh}: triple no crossing");

        // 3. Quad off A A double -> A A A A, no crossing, nothing set
        let mut c = api(rh);
        assert_eq!(c.add_route(&ends(free(0.0, 0.0), free(3000.0, 0.0)), &[], 2, false), 0, "{}", c.issues());
        let end_c = node_near(&c, 3000.0, 0.0);
        let d_c = piece(&c, node_near(&c, 0.0, 0.0), end_c);
        assert_eq!(c.set_tracks_way(&[d_c, d_c], &[0, 1], &[WAY_AB, WAY_AB]), 0, "{}", c.issues());
        assert_eq!(c.add_route(&ends(at_node(&c, end_c), free(5000.0, 0.0)), &[], 4, false), 0, "{}", c.issues());
        let q_c = piece(&c, end_c, node_near(&c, 5000.0, 0.0));
        assert_eq!(c.w.net.slot_ways(q_c), vec![WAY_AB, WAY_AB, WAY_AB, WAY_AB], "rh {rh}: A A double -> A A A A");
        assert!(c.w.net.edge_recs[q_c as usize].recs().iter().all(|r| !r.set), "rh {rh}: A A A A nothing set");
        assert!(!crate::track::capacity::junction_crosses(&c.w.net, end_c), "rh {rh}: A A A A no crossing");
    }
}

/// T-6080 (Landing B): lay-time copying across continuations (b end, a end, drawn onto bare end, Shift-right-click
/// reset), A A B B split by picks, mid-piece branch and fork (no copy), and one-way single continued as double (A A).
#[test]
fn t6080_carried_ways_continuations_splits_branches_and_single() {
    for rh in [true, false] {
        let (left_w, right_w) = if rh { (WAY_BA, WAY_AB) } else { (WAY_AB, WAY_BA) };

        // 1. A A double continued from b end, a end, and drawn onto bare end -> A A, unset; Shift-right-click -> default
        let mut a = api(rh);
        a.set_route_ways(&[WAY_AB, WAY_AB]);
        assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(2000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
        a.set_route_ways(&[]);
        let (n0, n1) = (node_near(&a, 0.0, 0.0), node_near(&a, 2000.0, 0.0));
        // Continue from b end (n1 -> east)
        assert_eq!(a.add_route(&ends(at_node(&a, n1), free(4000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
        let d_b = piece(&a, n1, node_near(&a, 4000.0, 0.0));
        assert_eq!(a.w.net.slot_ways(d_b), vec![WAY_AB, WAY_AB], "rh {rh}: continued from b end");
        assert!(a.w.net.edge_recs[d_b as usize].recs().iter().all(|r| !r.set), "rh {rh}: b-end copy unset");
        // Drawn onto bare a end (west -> n0)
        assert_eq!(a.add_route(&ends(free(-2000.0, 0.0), at_node(&a, n0)), &[], 2, false), 0, "{}", a.issues());
        let n_w = node_near(&a, -2000.0, 0.0);
        let d_to = piece(&a, n_w, n0);
        assert_eq!(a.w.net.slot_ways(d_to), vec![WAY_AB, WAY_AB], "rh {rh}: drawn onto bare a end");
        assert!(a.w.net.edge_recs[d_to as usize].recs().iter().all(|r| !r.set), "rh {rh}: drawn-onto copy unset");
        // Continue from a end going west (n_w -> far west): flipped sense -> WAY_BA, WAY_BA
        assert_eq!(a.add_route(&ends(at_node(&a, n_w), free(-4000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
        let d_a = piece(&a, n_w, node_near(&a, -4000.0, 0.0));
        assert_eq!(a.w.net.slot_ways(d_a), vec![WAY_BA, WAY_BA], "rh {rh}: continued from a end (reversed sense)");
        assert!(a.w.net.edge_recs[d_a as usize].recs().iter().all(|r| !r.set), "rh {rh}: a-end copy unset");
        // Shift-right-click (way 0) on the copied slot resets to default one each way
        let non_def = usize::from(left_w == WAY_AB);
        assert_eq!(a.set_tracks_way(&[d_b], &[non_def as u8], &[0]), 0, "{}", a.issues());
        assert_eq!(a.w.net.slot_ways(d_b), vec![left_w, right_w], "rh {rh}: Shift-right-click resets to one each way");

        // 2. Branch mid-piece and at a fork -> copies A A (R68, unset)
        let mut b = api(rh);
        b.set_route_ways(&[WAY_AB, WAY_AB]);
        assert_eq!(b.add_route(&ends(free(0.0, 0.0), free(3000.0, 0.0)), &[], 2, false), 0, "{}", b.issues());
        let n_mid = node_near(&b, 3000.0, 0.0);
        assert_eq!(b.add_route(&ends(at_node(&b, n_mid), free(6000.0, 0.0)), &[], 2, false), 0, "{}", b.issues());
        b.set_route_ways(&[]);
        let d_first = piece(&b, node_near(&b, 0.0, 0.0), n_mid);
        // Branch mid-piece
        assert_eq!(b.add_route(&ends([2.0, d_first as f64, 1500.0, 0.0, 0.0], free(2500.0, 1200.0)), &[], 2, false), 0, "{}", b.issues());
        let br_mid = piece(&b, node_near(&b, 1500.0, 0.0), node_near(&b, 2500.0, 1200.0));
        assert_eq!(b.w.net.slot_ways(br_mid), vec![WAY_AB, WAY_AB], "rh {rh}: mid-piece branch copies A A");
        assert!(b.w.net.edge_recs[br_mid as usize].recs().iter().all(|r| !r.set), "rh {rh}: mid-piece branch copy unset");
        // Branch at an existing joint (fork)
        assert_eq!(b.add_route(&ends(at_node(&b, n_mid), free(4500.0, -1200.0)), &[], 2, false), 0, "{}", b.issues());
        let br_fork = piece(&b, n_mid, node_near(&b, 4500.0, -1200.0));
        assert_eq!(b.w.net.slot_ways(br_fork), vec![WAY_AB, WAY_AB], "rh {rh}: fork branch copies A A");
        assert!(b.w.net.edge_recs[br_fork as usize].recs().iter().all(|r| !r.set), "rh {rh}: fork branch copy unset");

        // 3. A A B B split by picks -> left pair A A, right pair B B, unset
        let mut c = api(rh);
        c.set_quad_by_direction(true);
        assert_eq!(c.add_route(&ends(free(0.0, 0.0), free(3000.0, 0.0)), &[], 4, false), 0, "{}", c.issues());
        let q_end = node_near(&c, 3000.0, 0.0);
        let q_e = piece(&c, node_near(&c, 0.0, 0.0), q_end);
        let q_len = c.w.net.edge_len[q_e as usize];
        c.set_route_pick(&[q_e as f64, 0.0, q_len, 1.0, -1.0, -1.0, -1.0, -1.0]);
        assert_eq!(c.add_route(&ends(at_node(&c, q_end), free(5500.0, 900.0)), &[], 2, false), 0, "{}", c.issues());
        let d_left = piece(&c, q_end, node_near(&c, 5500.0, 900.0));
        assert_eq!(c.w.net.slot_ways(d_left), vec![left_w, left_w], "rh {rh}: left pick copies A A");
        assert!(c.w.net.edge_recs[d_left as usize].recs().iter().all(|r| !r.set), "rh {rh}: left pick unset");
        c.set_route_pick(&[q_e as f64, 2.0, q_len, 3.0, -1.0, -1.0, -1.0, -1.0]);
        assert_eq!(c.add_route(&ends(at_node(&c, q_end), free(5500.0, -900.0)), &[], 2, false), 0, "{}", c.issues());
        let d_right = piece(&c, q_end, node_near(&c, 5500.0, -900.0));
        assert_eq!(c.w.net.slot_ways(d_right), vec![right_w, right_w], "rh {rh}: right pick copies B B");
        assert!(c.w.net.edge_recs[d_right as usize].recs().iter().all(|r| !r.set), "rh {rh}: right pick unset");
        c.set_route_pick(&[]);

        // 4. Lone one-way single continued as double -> A A, unset, preview == laid, undo restores;
        //    two one-way singles meeting a double side by side at a loose node also copy A A, unset.
        let mut d = api(rh);
        d.set_route_ways(&[WAY_AB]);
        assert_eq!(d.add_route(&ends(free(0.0, 0.0), free(2000.0, 0.0)), &[], 1, false), 0, "{}", d.issues());
        d.set_route_ways(&[]);
        let s_end = node_near(&d, 2000.0, 0.0);
        let stroke = ends(at_node(&d, s_end), free(4000.0, 0.0));
        let pv = d.preview_route(&stroke, &[], 2, false);
        assert_eq!(pv[0], 1.0, "rh {rh}: double off one-way single preview ok");
        assert_eq!(d.route_slot_ways(), vec![WAY_AB, WAY_AB], "rh {rh}: preview copies A A from lone one-way single");
        let before = d.save();
        assert_eq!(d.add_route(&stroke, &[], 2, false), 0, "{}", d.issues());
        let dbl = piece(&d, s_end, node_near(&d, 4000.0, 0.0));
        assert_eq!(d.w.net.slot_ways(dbl), vec![WAY_AB, WAY_AB], "rh {rh}: lone one-way single continued as double -> A A");
        assert!(d.w.net.edge_recs[dbl as usize].recs().iter().all(|r| !r.set), "rh {rh}: lone single->double copy unset");
        assert_eq!(d.undo(), 0, "{}", d.issues());
        assert_eq!(d.save(), before, "rh {rh}: lone single->double undo restores");

        // Two one-way singles at a loose node meeting a double -> copies both (WAY_AB, WAY_AB), unset
        let mut d2 = api(rh);
        assert_eq!(d2.add_route(&ends(free(0.0, 0.0), free(2000.0, 0.0)), &[], 1, false), 0, "{}", d2.issues());
        let ln = node_near(&d2, 2000.0, 0.0);
        let s_west = piece(&d2, node_near(&d2, 0.0, 0.0), ln);
        assert_eq!(d2.add_route(&ends(at_node(&d2, ln), free(4000.0, 0.0)), &[], 1, false), 0, "{}", d2.issues());
        assert_eq!(d2.add_route(&ends(at_node(&d2, ln), free(4000.0, 800.0)), &[], 1, false), 0, "{}", d2.issues());
        assert_eq!(d2.delete_edge(s_west), 0, "{}", d2.issues());
        let s_e1 = piece(&d2, ln, node_near(&d2, 4000.0, 0.0));
        let s_e2 = piece(&d2, ln, node_near(&d2, 4000.0, 800.0));
        assert_eq!(d2.set_edges_oneway(&[s_e1, s_e2], &[WAY_AB, WAY_AB]), 0, "{}", d2.issues());
        let stroke2 = ends(free(0.0, 0.0), at_node(&d2, ln));
        let pv2 = d2.preview_route(&stroke2, &[], 2, false);
        assert_eq!(pv2[0], 1.0, "rh {rh}: double onto two one-way singles preview ok");
        assert_eq!(d2.route_slot_ways(), vec![WAY_AB, WAY_AB], "rh {rh}: preview copies A A from two one-way singles");
        let before2 = d2.save();
        assert_eq!(d2.add_route(&stroke2, &[], 2, false), 0, "{}", d2.issues());
        let dbl_s = piece(&d2, node_near(&d2, 0.0, 0.0), ln);
        assert_eq!(d2.w.net.slot_ways(dbl_s), vec![WAY_AB, WAY_AB], "rh {rh}: laid copies A A from two one-way singles");
        assert!(d2.w.net.edge_recs[dbl_s as usize].recs().iter().all(|r| !r.set), "rh {rh}: copied double unset");
        assert_eq!(d2.undo(), 0, "{}", d2.issues());
        assert_eq!(d2.save(), before2, "rh {rh}: undo restores");

        // 5. Finding 2: a single stored as two-way (way 3) continued as double lays default one each way (not two-way)
        let mut e = api(rh);
        e.set_route_ways(&[WAY_AB | WAY_BA]);
        assert_eq!(e.add_route(&ends(free(0.0, 0.0), free(2000.0, 0.0)), &[], 1, false), 0, "{}", e.issues());
        e.set_route_ways(&[]);
        let s2_end = node_near(&e, 2000.0, 0.0);
        assert_eq!(e.add_route(&ends(at_node(&e, s2_end), free(4000.0, 0.0)), &[], 2, false), 0, "{}", e.issues());
        let dbl2 = piece(&e, s2_end, node_near(&e, 4000.0, 0.0));
        assert_eq!(e.w.net.slot_ways(dbl2), vec![left_w, right_w], "rh {rh}: two-way single does not copy two-way onto double");

        // 6. R68 (T-6188): reversed double [right_w, left_w] ends at n where a single already branches off slot 0;
        //    a quad drawn east out of n copies [right_w, right_w, left_w, left_w], unset (branches copy too).
        let mut f = api(rh);
        assert_eq!(f.add_route(&ends(free(0.0, 0.0), free(3000.0, 0.0)), &[], 2, false), 0, "{}", f.issues());
        let fn_end = node_near(&f, 3000.0, 0.0);
        let fd = piece(&f, node_near(&f, 0.0, 0.0), fn_end);
        assert_eq!(f.set_tracks_way(&[fd, fd], &[0, 1], &[right_w, left_w]), 0, "{}", f.issues());
        let flen = f.w.net.edge_len[fd as usize];
        f.set_route_pick(&[fd as f64, 0.0, flen, -1.0, -1.0, -1.0, -1.0, -1.0]);
        assert_eq!(f.add_route(&ends(at_node(&f, fn_end), free(4500.0, 800.0)), &[], 1, false), 0, "{}", f.issues());
        f.set_route_pick(&[]);
        assert_eq!(f.add_route(&ends(at_node(&f, fn_end), free(5000.0, 0.0)), &[], 4, false), 0, "{}", f.issues());
        let fq = piece(&f, fn_end, node_near(&f, 5000.0, 0.0));
        assert_eq!(f.w.net.slot_ways(fq), vec![right_w, right_w, left_w, left_w], "rh {rh}: forked double copies onto quad (R68)");
        assert!(f.w.net.edge_recs[fq as usize].recs().iter().all(|r| !r.set), "rh {rh}: forked double copy unset");
    }
}

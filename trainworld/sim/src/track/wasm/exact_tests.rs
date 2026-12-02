//! T-3980 (stage 11a of notes/T-3444-design/04-stops.md): exact stops. A line switched to exact changes no run, path or
//! figure; it keeps the order it has; it lists its stop points in running order; the save carries it.

use super::*;
use crate::track::tests::{edge, node, station, world};

fn api() -> TrackApi {
    TrackApi::new(-73.985, 40.758, true)
}

/// `stop_order_tests::detour`: A - JA, a direct stretch to JB (10 km) and a long way round through X1 and X2, JB - B.
fn detour() -> (TrackApi, [u32; 4]) {
    let mut w = world();
    let a = node(&mut w, 0.0, 0.0, 0);
    let ja = node(&mut w, 1000.0, 0.0, 0);
    let jb = node(&mut w, 11000.0, 0.0, 0);
    let b = node(&mut w, 12000.0, 0.0, 0);
    let x1 = node(&mut w, 4000.0, 15000.0, 0);
    let x2 = node(&mut w, 8000.0, 15000.0, 0);
    let ea = edge(&mut w, a, ja, &[], 0).unwrap();
    edge(&mut w, ja, jb, &[], 0).unwrap();
    let eb = edge(&mut w, jb, b, &[], 0).unwrap();
    edge(&mut w, ja, x1, &[(2500.0, 0.0), (2500.0, 15000.0)], 0).unwrap();
    edge(&mut w, x1, x2, &[], 0).unwrap();
    edge(&mut w, x2, jb, &[(9500.0, 15000.0), (9500.0, 0.0)], 0).unwrap();
    for n in [a, b, x1, x2] {
        station(&mut w, n, 200);
    }
    for n in [a, b] {
        let mut sd = w.net.station_data(n).unwrap();
        sd.at = crate::track::net::PlatformsAt::from([
            Some(crate::track::net::PlatformAt::Slot(0)),
            Some(crate::track::net::PlatformAt::Slot(1)),
        ]);
        w.apply(Op::Station { node: n, data: Some(sd) }).unwrap();
    }
    let rh = w.net.right_hand;
    for e in [ea, eb] {
        let mut d = w.net.edge_data(e).unwrap();
        d.tracks.set_slot_way(0, 3, rh);
        d.tracks.set_slot_way(1, 3, rh);
        w.apply(Op::Edge { id: e, data: Some(d) }).unwrap();
    }
    let mut t = api();
    t.set_cash(1e9);
    t.w = w;
    (t, [a, x1, x2, b])
}

/// Everything the app reads of a line to draw it, list it and give demand its stops and times (workers/stateRows.ts,
/// clockDemand.ts), but its exact flag: equal reads are equal runs and equal demand arrays.
fn reads(a: &mut TrackApi, l: u32) -> String {
    let mut s = format!(
        "{:?} {:?} {:?} {:?} {:?} {:?} {:?} {:?} {:?} {:?} {:?}",
        a.w.net.line_stops(l), a.w.net.line_path(l), a.line_back_path(l), a.line_back_stops(l), a.line_fwd_stops(l), a.line_run_stops(l),
        a.line_reversals(l), a.line_stop_ways(l), a.line_one_stops(l), a.line_stop_picks(l), a.line_visits(l)
    );
    for run in 0..2 {
        s += &format!(" {:?}", a.line_stop_s(l, run));
        for q in 0..3 {
            s += &format!(" {:?} {:?}", a.stop_times_in(l, run, q), a.stop_departures_in(l, run, q));
        }
    }
    s += &format!(" {:?} {:?}", a.line_span(l), a.line_demand_tph(l));
    s
}

/// Switching a line to exact and back changes no run, no stop time and no demand array, and the line's data is as it was.
#[test]
fn switching_to_exact_and_back_changes_nothing() {
    let (mut a, [sa, _, _, sb]) = detour();
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &[sa, sb], 6, 4, 2, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
    // a one-way station served once and the other leg's station its way back stops at (T-3565, T-3960)
    let (mut p, [e0, e1, n, _]) = super::oneleg_tests::pair(true, 40.0);
    let m = super::oneleg_tests::new_line(&mut p, &[e0, n, e1]);
    for (api, l) in [(&mut a, l), (&mut p, m)] {
        let (before, data) = (reads(api, l), api.w.net.line_data(l).unwrap());
        assert!(!api.line_exact(l));
        assert_eq!(api.set_line_exact(l, true), 0, "{}", api.issues());
        assert_eq!(api.set_line_exact(l, true), 1, "already");
        assert!(api.line_exact(l));
        assert_eq!(reads(api, l), before, "exact: same runs and arrays");
        assert_eq!(api.w.net.line_data(l).unwrap(), LineData { exact: true, ..data.clone() });
        assert!(api.w.net.line_data(l).unwrap().same_service(&data), "the switch owes no rates");
        assert_eq!(api.set_line_exact(l, false), 0, "{}", api.issues());
        assert_eq!(reads(api, l), before, "simple again: same runs and arrays");
        assert_eq!(api.w.net.line_data(l).unwrap(), data);
        assert_eq!(api.set_line_exact(l, false), 1, "already");
        // one undo each way
        assert_eq!(api.set_line_exact(l, true), 0);
        assert_eq!(api.undo(), 0);
        assert!(!api.line_exact(l));
    }
}

/// The stop points in running order: out, then back, the end stops in both runs, a station run 1 stops beside at the one
/// run 0 stops at.
#[test]
fn the_visits_list_the_stop_points_out_and_back() {
    let (mut a, [sa, x1, _, sb]) = detour();
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &[sa, x1, sb], 6, 4, 2, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
    let v = a.line_visits(l);
    let rows: Vec<(u32, i32, u32, u32)> = v.chunks(4).map(|c| (c[0] as u32, c[1] as i32, c[2] as u32, c[3] as u32)).collect();
    assert_eq!(rows, [(0, 0, sa, 1), (0, 1, x1, 1), (0, 2, sb, 1), (1, 2, sb, 1), (1, 1, x1, 1), (1, 0, sa, 1)]);
    // one way stop: the way back goes by
    let (mut p, [e0, e1, n, s]) = super::oneleg_tests::pair(true, 40.0);
    let m = super::oneleg_tests::new_line(&mut p, &[e0, n, e1]);
    let rows: Vec<(u32, u32, u32)> = p.line_visits(m).chunks(4).map(|c| (c[0] as u32, c[2] as u32, c[3] as u32)).collect();
    assert_eq!(rows.iter().filter(|r| r.0 == 0).map(|r| r.1).collect::<Vec<_>>(), [e0, n, e1], "out stops at the clicked station");
    let back: Vec<u32> = rows.iter().filter(|r| r.0 == 1).map(|r| r.1).collect();
    assert_eq!(back, [e1, s, e0], "back stops at the station on its own leg");
}

/// An exact line keeps the order it has: a stop edit that straightens a simple line leaves it. Switched off, it is a simple
/// line again.
#[test]
fn an_exact_line_keeps_its_order() {
    let (mut a, [sa, x1, _, sb]) = detour();
    let (simple, exact) = (a.new_line_id(), a.new_line_id());
    for l in [simple, exact] {
        assert_eq!(a.set_line_with_trains(l, &[sa, sb], 6, 4, 2, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
    }
    assert_eq!(a.set_line_exact(exact, true), 0);
    // set_stops straightens this order (stop_order_tests); an exact line's stays
    assert_eq!(a.set_stops(simple, &[x1, sa, sb]), 0, "{}", a.issues());
    assert_eq!(a.set_stops(exact, &[x1, sa, sb]), 0, "{}", a.issues());
    assert_ne!(a.w.net.line_stops(simple), &[x1, sa, sb][..], "a simple line is straightened");
    assert_eq!(a.w.net.line_stops(exact), &[x1, sa, sb]);
    assert_eq!(a.line_reversals(exact), [1.0], "trains reverse at A");
    assert!(!a.line_hand(exact), "no hand order: Sort stops stays the player's");
    assert_eq!(a.set_line_exact(exact, false), 0);
    assert_eq!(a.set_stops(exact, &[sa, x1, sb]), 0, "{}", a.issues());
    assert!(a.line_reversals(exact).is_empty());
}

/// The save carries it (a block of its own, none where no line is exact), a copy keeps it, a bus line has none.
#[test]
fn the_save_and_a_copy_carry_exact_stops() {
    let (mut a, [sa, _, _, sb]) = detour();
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &[sa, sb], 6, 4, 2, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
    assert!(!a.save().windows(4).any(|w| w == b"LXS1"), "none exact: no block");
    assert_eq!(a.set_line_exact(l, true), 0);
    let copy = a.new_line_id();
    assert_eq!(a.copy_line(l, copy, "L copy".into()), 0, "{}", a.issues());
    assert!(a.line_exact(copy));
    let bytes = a.save();
    let at = bytes.windows(4).rposition(|w| w == b"LXS1").expect("LXS1 written");
    assert_eq!(at, bytes.windows(4).rposition(|w| w == b"LPF1" || w == b"LXS1").unwrap(), "the last block");
    let mut b = api();
    assert!(b.load(&bytes));
    assert!(b.line_exact(0) && b.line_exact(1));
    assert!(save::decode(&bytes[..at]).map(|n| n.line_exact.iter().all(|&e| !e)).unwrap(), "without the block every line is simple");
    assert_eq!(b.save(), bytes, "and writes it back");
    assert_ne!(b.set_line_exact(7, true), 0, "no such line");
}

/// A line edited while exact (its stops left in an order a simple line is not left in) and switched back is saved and
/// loaded as it is: a load rewrites a line that is not hand-ordered to the order `legs::ordered` gives (one-way legs
/// ends go where the track puts them), so the switch back keeps the player's order as hand-ordered.
#[test]
fn a_line_edited_while_exact_and_switched_back_survives_a_save() {
    let (mut p, [e0, e1, n, _]) = super::oneleg_tests::pair(true, 40.0);
    p.auto_turnbacks = true;
    let l = super::oneleg_tests::new_line(&mut p, &[e0, n, e1]);
    let straight = p.w.net.line_stops(l).to_vec();
    assert_eq!(p.set_line_exact(l, true), 0);
    // an order the simple line would be given the straight one for
    let order = [[n, e0, e1], [e0, e1, n], [n, e1, e0]].into_iter().find(|o| {
        p.set_stops(l, o) == 0 && p.w.net.line_stops(l) == o && super::legs::straightened(&p.w.net, l).is_some()
    });
    let order = order.expect("some order of the three is kept as given and is not the straight one");
    assert_ne!(p.w.net.line_stops(l), &straight[..]);
    assert!(!p.line_hand(l), "exact alone is not a hand order");
    assert_eq!(p.set_line_exact(l, false), 0);
    assert!(p.line_hand(l), "its order is the player's now");
    let (stops, path) = (p.w.net.line_stops(l).to_vec(), p.w.net.line_path(l).to_vec());
    assert_eq!(stops, order);
    let bytes = p.save();
    let mut b = api();
    assert!(b.load(&bytes));
    assert_eq!((b.w.net.line_stops(l), b.w.net.line_path(l)), (&stops[..], &path[..]), "the load changes nothing");
    assert_eq!(b.save(), bytes);
    // a line switched back with its order straight stays a simple line, not a hand-ordered one
    let (mut a, [sa, _, _, sb]) = detour();
    let m = a.new_line_id();
    assert_eq!(a.set_line_with_trains(m, &[sa, sb], 6, 4, 2, 30.0, 180.0, 0, 0, "M".into()), 0, "{}", a.issues());
    assert_eq!((a.set_line_exact(m, true), a.set_line_exact(m, false)), (0, 0));
    assert!(!a.line_hand(m));
}

/// An LXS1 entry that is no rail line, or is a hidden twin, is read as unknown and leaves the line simple.
#[test]
fn exact_entries_that_name_no_rail_line_are_unread() {
    use super::twin_tests::{quad_line, station};
    let (mut a, l, _) = quad_line();
    for x in [500.0, 2000.0, 3500.0] {
        station(&mut a, x, QUAD_SPACING, "x");
    }
    assert_eq!(a.set_line_pairs(l, true), 0, "{}", a.issues());
    let t = a.line_twin(l) as u32;
    assert!(a.w.net.is_twin(t));
    let base = save::encode(&a.w.net);
    assert!(!base.windows(4).any(|w| w == b"LXS1"));
    let with = |ids: &[u8]| {
        let mut v = base.clone();
        v.extend_from_slice(b"LXS1");
        v.push(ids.len() as u8);
        v.extend_from_slice(ids);
        v
    };
    let (net, unread) = save::decode_read(&with(&[l as u8])).unwrap();
    assert_eq!((unread, net.line_exact[l as usize]), (0, true));
    let (net, unread) = save::decode_read(&with(&[t as u8])).unwrap();
    assert_eq!((unread, net.line_exact[t as usize]), (1, false), "a hidden twin is never exact");
    let (net, unread) = save::decode_read(&with(&[l as u8, 99])).unwrap();
    assert_eq!((unread, net.line_exact[l as usize]), (1, true), "a line that is not there");
    assert_eq!(TrackApi::save_unread(&with(&[99])), 1);
    // and an edit that names it
    let mut d = a.w.net.line_data(t).unwrap();
    d.exact = true;
    a.w.net.set_line(t, Some(d)).unwrap();
    assert!(!a.w.net.line_exact[t as usize] && !a.line_exact(t));
    assert_ne!(a.set_line_exact(t, true), 0, "refused");
}

/// T-5122: on an exact line, a simple 2-track terminus lights only its 1 active platform (both only with a Terminal
/// upgrade), extending past a terminus keeps only its 1 platform (no implicit opposite-direction stop), and clicking
/// a one-way leg station adds no implicit pick on the other leg.
#[test]
fn t5122_exact_manual_rules_and_simple_termini() {
    let mut w = world();
    let e0 = node(&mut w, 0.0, 0.0, 0);
    let a_n = node(&mut w, 1000.0, 0.0, 0);
    let b_n = node(&mut w, 2000.0, 0.0, 0);
    let c_n = node(&mut w, 3000.0, 0.0, 0);
    let e1 = node(&mut w, 4000.0, 0.0, 0);
    for (u, v) in [(e0, a_n), (a_n, b_n), (b_n, c_n), (c_n, e1)] {
        edge(&mut w, u, v, &[], 0).unwrap();
    }
    for s in [a_n, b_n, c_n] {
        station(&mut w, s, 200);
    }
    let mut t = api();
    t.set_cash(1e9);
    t.w = w;
    let l = t.new_line_id();
    assert_eq!(t.set_line_with_trains(l, &[a_n, b_n], 6, 4, 2, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", t.issues());
    assert_eq!(t.set_line_exact(l, true), 0);

    let on_sides = |api: &TrackApi, line: u32, s: u32| -> Vec<u8> {
        api.line_platforms(line).chunks(6).filter(|c| c[0] as u32 == s && c[3] == 1.0).map(|c| c[1] as u8).collect()
    };
    // simple 2-track termini without Terminal upgrade: 1 lit platform each
    assert_eq!(on_sides(&t, l, a_n).len(), 1, "start terminus lights 1 platform");
    assert_eq!(on_sides(&t, l, b_n).len(), 1, "far terminus lights 1 platform");

    // extending past B by clicking C's eastbound platform (side 0) must not implicitly add B's westbound platform
    let c_side = on_sides(&t, l, b_n)[0];
    assert_eq!(t.platform_stop(l, c_n, c_side as u32, 255), 0, "{}", t.issues());
    assert_eq!(on_sides(&t, l, b_n), vec![c_side], "former terminus B keeps only 1 platform");
    assert_eq!(on_sides(&t, l, c_n), vec![c_side], "new terminus C lights 1 platform");
    // manual click on B's opposite platform adds it
    assert_eq!(t.platform_stop(l, b_n, (1 - c_side) as u32, 255), 0, "{}", t.issues());
    assert_eq!(on_sides(&t, l, b_n).len(), 2, "B now serves both ways after manual click");

    // stale one-way entry at a terminus: click off B's eastbound platform (leaving westbound in ones),
    // remove C so B becomes terminus lighting eastbound, then extend to C again -> B keeps lit eastbound
    assert_eq!(t.platform_stop(l, b_n, c_side as u32, 255), 0, "{}", t.issues());
    assert_eq!(on_sides(&t, l, b_n), vec![1 - c_side], "B now serves westbound only");
    assert_eq!(t.take_stop(l, c_n), 0, "{}", t.issues());
    assert_eq!(on_sides(&t, l, b_n), vec![c_side], "B as terminus lights eastbound despite stale ones");
    assert_eq!(t.platform_stop(l, c_n, c_side as u32, 255), 0, "{}", t.issues());
    assert_eq!(on_sides(&t, l, b_n), vec![c_side], "extending past B keeps lit eastbound, not stale westbound");

    // with Terminal upgrade at C, both platforms of the wide terminus are lit
    assert_eq!(t.set_station_upgrade(&[c_n], crate::track::upgrades::TERMINAL, true), 0, "{}", t.issues());
    assert_eq!(on_sides(&t, l, c_n).len(), 2, "Terminal upgrade lights both platforms");

    // one-way leg pair: clicking one leg on an exact line adds no implicit pick on the other leg,
    // while an explicit shift-click (one_way_stop) still adds the opposite-leg pick
    let (mut p, [p0, p1, n, s]) = super::oneleg_tests::pair(true, 40.0);
    let m = super::oneleg_tests::new_line(&mut p, &[p0, p1]);
    assert_eq!(p.set_line_exact(m, true), 0);
    assert_eq!(p.add_stop(m, n), 0, "{}", p.issues());
    assert!(p.w.net.line_picks(m).is_empty(), "no implicit pick on the opposite leg");
    assert_eq!(p.one_way_stop(m, n), 0, "{}", p.issues());
    assert_eq!(p.w.net.line_picks(m), &[(n, s)], "explicit shift-click adds the opposite-leg pick");
}

/// T-5140: unassigned tracks stay flexible with 2n exact-stop buttons; occupied platforms report other lines + direction;
/// clicking an opposite-direction flexible track flips it when unoccupied (or upgrades to two-way when occupied) in one
/// undoable edit; default 3-track puts the two-way track in the middle slot.
#[test]
fn t5140_flexible_2n_exact_buttons_and_occupied_hints() {
    use super::draw::TEMPLATE_SIDE;
    use crate::track::compile::{WAY_AB, WAY_BA};
    let mut a = api();
    a.set_cash(1e9);
    // 3-track default: [Westbound, Two-way, Eastbound] and turning the middle track one-way works
    assert_eq!(a.add_route(&[0.0, 0.0, 0.0, 2000.0, 0.0, 0.0, 0.0, 2000.0, 2000.0, 0.0], &[], 3, false), 0, "{}", a.issues());
    let e3 = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e) && a.w.net.edge_recs[e as usize].n() == 3).unwrap();
    assert_eq!(a.w.net.slot_ways(e3), vec![WAY_BA, WAY_AB | WAY_BA, WAY_AB], "3-track default puts two-way in middle");
    assert_eq!(a.set_tracks_way(&[e3], &[1], &[1]), 0, "{}", a.issues());
    assert_eq!(a.w.net.slot_ways(e3), vec![WAY_BA, WAY_AB, WAY_AB], "middle two-way track can be set one-way");

    // 4-track corridor with 3 full-width anchor stations A, B, C
    let mut b = api();
    b.set_cash(1e9);
    assert_eq!(b.add_route(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 4000.0, 0.0, 0.0], &[], 4, false), 0, "{}", b.issues());
    let e4 = (0..b.w.net.edge_count() as u32).find(|&e| b.w.net.edge_ok(e)).unwrap();
    for (x, name) in [(600.0, "A"), (2000.0, "B"), (3400.0, "C")] {
        assert_eq!(b.add_station_as(3, e4, x, 0.0, 120, name.into(), TEMPLATE_SIDE, 4, x, 0.0), 0, "{}", b.issues());
    }
    let st_near = |api: &TrackApi, x: f64| {
        let net = &api.w.net;
        (0..net.node_count() as u32)
            .filter(|&n| net.node_ok(n) && net.is_station(n))
            .min_by(|&p, &q| (net.node_x[p as usize] - x).abs().total_cmp(&(net.node_x[q as usize] - x).abs()))
            .unwrap()
    };
    let (sa, sb, sc) = (st_near(&b, 600.0), st_near(&b, 2000.0), st_near(&b, 3400.0));

    // Line 1 (Local) occupies outer tracks (Westbound slot 0, Eastbound slot 3)
    let l1 = b.new_line_id();
    assert_eq!(b.set_line_with_trains(l1, &[sa, sb, sc], 4, 2, 0, 30.0, 180.0, 0, 0, "Local".into()), 0, "{}", b.issues());
    assert!(!b.line_broken(l1));

    // Line 2 (Express) on exact stops: sees all 2n = 8 buttons at each 4-track station
    let l2 = b.new_line_id();
    assert_eq!(b.set_line_with_trains(l2, &[], 4, 2, 0, 30.0, 180.0, 0, 0, "Express".into()), 0, "{}", b.issues());
    assert_eq!(b.set_line_exact(l2, true), 0, "{}", b.issues());
    for s in [sa, sb, sc] {
        let count = b.line_platforms(l2).chunks_exact(6).filter(|c| c[0] as u32 == s).count();
        assert_eq!(count, 8, "2n = 8 exact-stop buttons at 4-track station {s}");
    }

    // Occupied-platform hints report l1 (and never l2 itself)
    let users: Vec<(u32, u8, u8, u32)> = b
        .line_platform_users(l2)
        .chunks_exact(4)
        .map(|c| (c[0] as u32, c[1] as u8, c[2] as u8, c[3] as u32))
        .collect();
    assert!(users.iter().all(|u| u.3 == l1), "only other line l1 reported: {users:?}");
    let l1_east_place = users.iter().find(|u| u.0 == sb && u.1 == 0).expect("l1 eastbound at B").2;
    let l1_west_place = users.iter().find(|u| u.0 == sb && u.1 == 1).expect("l1 westbound at B").2;

    // Pick unoccupied tracks (slots 0 & 1; l1 uses the right-hand pair slots 2 & 3) in opposite directions for l2
    let key0 = b.w.net.edge_recs[e4 as usize].recs()[0].key;
    let key1 = b.w.net.edge_recs[e4 as usize].recs()[1].key;
    assert_eq!(b.w.net.slot_ways(e4)[0], WAY_BA, "slot 0 starts Westbound");
    assert_eq!(b.w.net.slot_ways(e4)[1], WAY_AB, "slot 1 starts Eastbound");
    assert_eq!(b.platform_stop(l2, sa, 1, key1 as u32), 0, "{}", b.issues());
    assert_eq!(b.w.net.slot_ways(e4)[1], WAY_BA, "unoccupied slot 1 flipped cleanly to Westbound");
    assert!(!b.w.net.edge_recs[e4 as usize].recs()[1].set, "auto-flipped slot 1 stays unassigned/flexible");
    assert_eq!(b.platform_stop(l2, sc, 0, key0 as u32), 0, "{}", b.issues());
    // Main corridor through interior station B flipped unoccupied slot 0 to Eastbound; one undo restores it
    let e_mid = b.w.net.anchor_of(sb).unwrap().0;
    assert_eq!(b.w.net.slot_ways(e_mid)[0], WAY_AB, "unoccupied slot 0 flipped cleanly to Eastbound");
    assert_eq!(b.w.net.slot_ways(e_mid)[1], WAY_BA, "unoccupied slot 1 stays Westbound");
    assert_eq!(b.undo(), 0, "{}", b.issues());
    let e_after_undo = b.w.net.anchor_of(sb).unwrap().0;
    assert_eq!(b.w.net.slot_ways(e_after_undo)[0], WAY_BA, "one undo restores slot 0 way");

    // Clicking the grayed-out opposite-direction bubble on l1's occupied Eastbound platform upgrades it to two-way without breaking l1
    let l3 = b.new_line_id();
    assert_eq!(b.set_line_with_trains(l3, &[], 4, 2, 0, 30.0, 180.0, 0, 0, "Counter".into()), 0, "{}", b.issues());
    assert_eq!(b.set_line_exact(l3, true), 0, "{}", b.issues());
    let e_now = b.w.net.anchor_of(sb).unwrap().0;
    let opp_slot = b.w.net.edge_recs[e_now as usize].slot_of(l1_east_place).unwrap() as usize;
    assert_ne!(l1_east_place, l1_west_place);
    assert_eq!(b.platform_stop(l3, sc, 1, l1_east_place as u32), 0, "{}", b.issues());
    assert_eq!(b.platform_stop(l3, sb, 1, l1_east_place as u32), 0, "{}", b.issues());
    let e_opp = b.w.net.anchor_of(sb).unwrap().0;
    assert_eq!(b.w.net.slot_ways(e_opp)[opp_slot], WAY_AB | WAY_BA, "occupied platform upgraded to two-way");
    assert!(!b.line_broken(l1), "existing line l1 stays unbroken");
    assert!(!b.line_broken(l3), "new line l3 runs in opposite direction on occupied platform");

    // Unreached anchor on the same corridor is not falsely reported as occupied
    let mut c = api();
    c.set_cash(1e9);
    assert_eq!(c.add_route(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 4000.0, 0.0, 0.0], &[], 4, false), 0, "{}", c.issues());
    let ec = (0..c.w.net.edge_count() as u32).find(|&e| c.w.net.edge_ok(e)).unwrap();
    for (x, name) in [(600.0, "A"), (2000.0, "B"), (3400.0, "C")] {
        assert_eq!(c.add_station_as(3, ec, x, 0.0, 120, name.into(), TEMPLATE_SIDE, 4, x, 0.0), 0, "{}", c.issues());
    }
    let (ca, cb, cc) = (st_near(&c, 600.0), st_near(&c, 2000.0), st_near(&c, 3400.0));
    let lshort = c.new_line_id();
    assert_eq!(c.set_line_with_trains(lshort, &[ca, cb], 4, 2, 0, 30.0, 180.0, 0, 0, "Short".into()), 0, "{}", c.issues());
    let lexact = c.new_line_id();
    assert_eq!(c.set_line_with_trains(lexact, &[], 4, 2, 0, 30.0, 180.0, 0, 0, "Exact".into()), 0, "{}", c.issues());
    assert_eq!(c.set_line_exact(lexact, true), 0, "{}", c.issues());
    let c_users: Vec<u32> = c.line_platform_users(lexact).chunks_exact(4).map(|r| r[0] as u32).collect();
    assert!(c_users.contains(&ca) && c_users.contains(&cb), "reached stations A and B reported");
    assert!(!c_users.contains(&cc), "unreached anchor station C on same piece not falsely reported");
}

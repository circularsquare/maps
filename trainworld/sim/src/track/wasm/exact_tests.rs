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
        sd.at = crate::track::net::PlatformsAt(vec![
            crate::track::net::PlatformAt::Slot(0),
            crate::track::net::PlatformAt::Slot(1),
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
    let t = a.w.net.line_shares(l)[1];
    assert!(a.w.net.is_share(t));
    let base = save::encode(&a.w.net);
    assert!(!base.windows(4).any(|w| w == b"LXS1"));
    let split = base.windows(4).position(|w| w == b"LTW2").unwrap_or(base.len());
    let with = |ids: &[u8]| {
        let mut v = base[..split].to_vec();
        v.extend_from_slice(b"LXS1");
        v.push(ids.len() as u8);
        v.extend_from_slice(ids);
        v.extend_from_slice(&base[split..]);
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

    // Pick unoccupied tracks (one Westbound, one Eastbound under W,W,E,E default) in opposite directions for l2
    let free_w = [0usize, 1].into_iter().find(|&s| b.w.net.edge_recs[e4 as usize].recs()[s].key != l1_west_place).unwrap();
    let free_e = [2usize, 3].into_iter().find(|&s| b.w.net.edge_recs[e4 as usize].recs()[s].key != l1_east_place).unwrap();
    let key_w = b.w.net.edge_recs[e4 as usize].recs()[free_w].key;
    let key_e = b.w.net.edge_recs[e4 as usize].recs()[free_e].key;
    assert_eq!(b.w.net.slot_ways(e4)[free_w], WAY_BA, "unoccupied west track starts Westbound");
    assert_eq!(b.w.net.slot_ways(e4)[free_e], WAY_AB, "unoccupied east track starts Eastbound");
    assert_eq!(b.platform_stop(l2, sa, 1, key_e as u32), 0, "{}", b.issues());
    assert_eq!(b.w.net.slot_ways(e4)[free_e], WAY_BA, "unoccupied east slot flipped cleanly to Westbound");
    assert!(!b.w.net.edge_recs[e4 as usize].recs()[free_e].set, "auto-flipped slot stays unassigned/flexible");
    assert_eq!(b.platform_stop(l2, sc, 0, key_w as u32), 0, "{}", b.issues());
    // Main corridor through interior station B flipped unoccupied west slot to Eastbound; one undo restores it
    let e_mid = b.w.net.anchor_of(sb).unwrap().0;
    assert_eq!(b.w.net.slot_ways(e_mid)[free_w], WAY_AB, "unoccupied west slot flipped cleanly to Eastbound");
    assert_eq!(b.w.net.slot_ways(e_mid)[free_e], WAY_BA, "unoccupied east slot stays Westbound");
    assert_eq!(b.undo(), 0, "{}", b.issues());
    let e_after_undo = b.w.net.anchor_of(sb).unwrap().0;
    assert_eq!(b.w.net.slot_ways(e_after_undo)[free_w], WAY_BA, "one undo restores slot way");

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

/// Diamond corridor for T-4897: A - JA, north branch JA - N1 - N2 - JB, south branch JA - S1 - S2 - JB, JB - B.
/// All double track, constructed.
fn diamond() -> (TrackApi, [u32; 6]) {
    let mut w = world();
    let a = node(&mut w, 0.0, 0.0, 0);
    let ja = node(&mut w, 1000.0, 0.0, 0);
    let n1 = node(&mut w, 2500.0, 1200.0, 0);
    let n2 = node(&mut w, 4500.0, 1200.0, 0);
    let s1 = node(&mut w, 2500.0, -1200.0, 0);
    let s2 = node(&mut w, 4500.0, -1200.0, 0);
    let jb = node(&mut w, 6000.0, 0.0, 0);
    let b = node(&mut w, 7000.0, 0.0, 0);
    let ea = edge(&mut w, a, ja, &[], 0).unwrap();
    let eb = edge(&mut w, jb, b, &[], 0).unwrap();
    edge(&mut w, ja, n1, &[(1500.0, 0.0), (1500.0, 1200.0)], 0).unwrap();
    edge(&mut w, n1, n2, &[], 0).unwrap();
    edge(&mut w, n2, jb, &[(5500.0, 1200.0), (5500.0, 0.0)], 0).unwrap();
    edge(&mut w, ja, s1, &[(1500.0, 0.0), (1500.0, -1200.0)], 0).unwrap();
    edge(&mut w, s1, s2, &[], 0).unwrap();
    edge(&mut w, s2, jb, &[(5500.0, -1200.0), (5500.0, 0.0)], 0).unwrap();
    for st in [a, n1, n2, s1, s2, b] {
        station(&mut w, st, 200);
    }
    for st in [a, b] {
        let mut sd = w.net.station_data(st).unwrap();
        sd.at = crate::track::net::PlatformsAt::from(vec![
            crate::track::net::PlatformAt::Slot(0),
            crate::track::net::PlatformAt::Slot(1),
        ]);
        w.apply(Op::Station { node: st, data: Some(sd) }).unwrap();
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
    (t, [a, n1, n2, s1, s2, b])
}

/// T-4897: an exact line out by one route and back by another (different stop counts, different stations, or
/// non-reversed order) runs, lists visits on both runs, builds spans for both, round-trips through save/load and
/// copy_line, refuses deleting a return-only station, and switches cleanly back to simple with undo.
#[test]
fn t4897_asymmetric_exact_runs_save_copy_and_switch() {
    let (mut t, [a, n1, n2, s1, s2, b]) = diamond();
    let l = t.new_line_id();
    assert_eq!(t.set_line_with_trains(l, &[a, n1, n2, b], 6, 4, 2, 30.0, 180.0, 0, 0, "Asym".into()), 0, "{}", t.issues());
    // Refused while still simple
    assert_ne!(t.set_exact_back_stops(l, &[b, s1, a]), 0, "simple line refuses asymmetric back stops");
    assert_eq!(t.set_line_exact(l, true), 0, "{}", t.issues());
    assert!(!t.line_exact_asymmetric(l));

    // Different stop count: out [A, N1, N2, B] (4), back [B, S1, A] (3)
    assert_eq!(t.set_exact_back_stops(l, &[b, s1, a]), 0, "{}", t.issues());
    assert!(t.line_exact_asymmetric(l));
    assert!(!t.line_broken(l));
    assert!(t.w.net.line_constructed(l));
    assert_eq!(t.line_run_stops(l), vec![a, n1, n2, b]);
    assert_eq!(t.line_back_run_stops(l), vec![b, s1, a]);
    assert!(t.line_back_stops(l).is_empty(), "asymmetric line uses back_run_stops, not parallel back_stops");

    let visits: Vec<(u32, i32, u32, u32)> = t.line_visits(l).chunks_exact(4).map(|c| (c[0] as u32, c[1] as i32, c[2] as u32, c[3] as u32)).collect();
    assert_eq!(visits, vec![(0, 0, a, 1), (0, 1, n1, 1), (0, 2, n2, 1), (0, 3, b, 1), (1, -1, b, 1), (1, -1, s1, 1), (1, -1, a, 1)]);

    let span = t.line_span(l);
    assert_eq!(span.len(), crate::track::params::PERIOD_HOURS.len() * (4 + 3), "span carries n0 + n1 per period");
    assert!(span.iter().all(|&v| v > 0.0), "all stops served on both runs: {span:?}");

    // T-5249: removing return-only station S1 succeeds and drops S1 from the return run; undo restores it.
    let before_rm = t.save();
    assert_eq!(t.remove_station(s1), 0, "removing return-only station succeeds: {}", t.issue_kinds());
    t.settle_owed();
    assert_eq!(t.line_run_stops(l), vec![a, n1, n2, b]);
    assert_eq!(t.line_back_run_stops(l), vec![b, a]);
    assert!(!t.line_broken(l));
    assert_eq!(t.undo(), 0);
    assert_eq!(t.save(), before_rm, "undo restores return-only station and asymmetric back run");

    // Save / load round-trip preserves exact asymmetric runs
    let bytes = t.save();
    let mut loaded = api();
    assert!(loaded.load(&bytes));
    assert!(loaded.line_exact(l) && loaded.line_exact_asymmetric(l));
    assert_eq!(loaded.line_run_stops(l), vec![a, n1, n2, b]);
    assert_eq!(loaded.line_back_run_stops(l), vec![b, s1, a]);
    assert_eq!(loaded.line_visits(l), t.line_visits(l));

    // Copy preserves both runs
    let copy = t.new_line_id();
    assert_eq!(t.copy_line(l, copy, "Asym copy".into()), 0, "{}", t.issues());
    assert!(t.line_exact(copy) && t.line_exact_asymmetric(copy));
    assert_eq!(t.line_back_run_stops(copy), vec![b, s1, a]);

    // Switching back to simple drops the asymmetric return; one undo restores both exact and asymmetric return
    assert_eq!(t.set_line_exact(l, false), 0, "{}", t.issues());
    assert!(!t.line_exact(l) && !t.line_exact_asymmetric(l));
    assert_eq!(t.line_back_run_stops(l), vec![b, n2, n1, a]);
    assert_eq!(t.undo(), 0, "{}", t.issues());
    assert!(t.line_exact(l) && t.line_exact_asymmetric(l));
    assert_eq!(t.line_back_run_stops(l), vec![b, s1, a]);

    // Same count (4 vs 4), completely different intermediate stations: out [A, N1, N2, B], back [B, S2, S1, A]
    assert_eq!(t.set_exact_runs(l, &[a, n1, n2, b], &[b, s2, s1, a]), 0, "{}", t.issues());
    assert!(t.line_exact_asymmetric(l));
    assert_eq!(t.line_back_run_stops(l), vec![b, s2, s1, a]);
    let visits4: Vec<(u32, i32, u32)> = t.line_visits(l).chunks_exact(4).map(|c| (c[0] as u32, c[1] as i32, c[2] as u32)).collect();
    assert!(visits4.iter().filter(|v| v.0 == 1).all(|v| v.1 == -1), "same-count asymmetric back visits have place -1");

    // Same stations in non-reversed order: out [A, N1, N2, B], back [B, N1, N2, A] (no common order!)
    // (reachable via reversals at N1/N2 or direct loop)
    assert_eq!(t.set_exact_runs(l, &[a, n1, n2, b], &[b, n1, n2, a]), 0, "{}", t.issues());
    assert!(t.line_exact_asymmetric(l), "non-reversed same stations share no common order");
    assert_eq!(t.line_back_run_stops(l), vec![b, n1, n2, a]);
}

/// T-4897: an asymmetric exact line packs for demand as two one-way lines (dir 1 marked `SPAN_PASS`) so trips are
/// counted on both the outward route and the return route, while a symmetric exact line packs as one line.
#[cfg(feature = "demand")]
#[test]
fn t4897_asymmetric_exact_line_packs_as_two_one_way_lines_for_demand() {
    use crate::demand::api::DemandApi;
    use crate::demand::network::{pack_track_for_demand, PERIODS};
    use crate::demand::pack::{write, City};
    use crate::track::span::SPAN_PASS;

    let (mut t, [a, n1, n2, s1, _s2, b]) = diamond();
    let l = t.new_line_id();
    assert_eq!(t.set_line_with_trains(l, &[a, n1, n2, b], 10, 8, 6, 30.0, 180.0, 6, 0xff0000, "Asym".into()), 0, "{}", t.issues());
    assert_eq!(t.set_line_exact(l, true), 0, "{}", t.issues());

    // While symmetric: packs as ONE line, identical to simple
    let sym = pack_track_for_demand(&t.w.net, &t.w.svc);
    assert_eq!(sym.owners, vec![(l, 0)], "symmetric exact line packs as one line");
    assert_eq!(sym.line_n, vec![4]);

    // Switch to asymmetric: out [A, N1, N2, B] (4 stops), back [B, S1, A] (3 stops)
    assert_eq!(t.set_exact_back_stops(l, &[b, s1, a]), 0, "{}", t.issues());
    assert!(t.line_exact_asymmetric(l));

    let packed = pack_track_for_demand(&t.w.net, &t.w.svc);
    assert_eq!(packed.owners, vec![(l, 1), (l, 2)], "asymmetric exact line packs as two one-way lines");
    assert_eq!(packed.line_n, vec![4, 3]);
    assert_eq!(packed.stops.len(), 7);
    assert_eq!(packed.tph.len(), 2 * PERIODS);
    assert_eq!(packed.cars.len(), 2);

    // Check span: dir 0 active (> 0), dir 1 disabled (SPAN_PASS) on BOTH one-way lines in every period
    let nr = 2 * packed.stops.len(); // 2 * (4 + 3) = 14
    assert_eq!(packed.span.len(), PERIODS * nr);
    for q in 0..PERIODS {
        let base = q * nr;
        // Line 0 (4 stops): dir 0 = [0..4], dir 1 = [4..8]
        assert!(packed.span[base..base + 4].iter().all(|&v| v > 0.0), "line 0 dir 0 active");
        assert!(packed.span[base + 4..base + 8].iter().all(|&v| v == SPAN_PASS), "line 0 dir 1 disabled");
        // Line 1 (3 stops): dir 0 = [8..11], dir 1 = [11..14]
        assert!(packed.span[base + 8..base + 11].iter().all(|&v| v > 0.0), "line 1 dir 0 active");
        assert!(packed.span[base + 11..base + 14].iter().all(|&v| v == SPAN_PASS), "line 1 dir 1 disabled");
    }

    // Build a small synthetic city with homes and jobs right at A, N1, N2, S1, B and solve commutes in DemandApi
    let pts = [a, n1, n2, s1, b];
    let city = City {
        name: "diamond".into(),
        h3: (0..pts.len() as u64).map(|i| 0x892a10000000000 + i).collect(),
        x: pts.iter().map(|&st| t.w.net.node_x[st as usize] as f32).collect(),
        y: pts.iter().map(|&st| t.w.net.node_y[st as usize] as f32).collect(),
        pop: vec![40_000.0; pts.len()],
        jobs: vec![40_000.0; pts.len()],
        region: vec![],
        gravity: None,
    };
    let (h, bin) = write(&city);
    let mut d = DemandApi::new(&h, &bin).unwrap();
    d.set_span(&packed.span);
    d.set_network(&packed.st_xy, &packed.line_n, &packed.stops, &packed.times, &packed.tph, &packed.cars).unwrap();
    assert!(d.solve(0), "demand solve succeeded");
    let board = d.board(0);
    let alight = d.alight(0);
    assert_eq!(board.len(), nr);
    assert_eq!(alight.len(), nr);

    // Line 0 (outward A -> N1 -> N2 -> B): dir 0 carries riders; dir 1 carries NONE
    let fwd_board: f32 = board[0..4].iter().sum();
    let fwd_rev_board: f32 = board[4..8].iter().sum();
    let fwd_rev_alight: f32 = alight[4..8].iter().sum();
    assert!(fwd_board > 0.0, "outward run counts trips: {board:?}");
    assert!(board[1] > 0.0 && alight[1] > 0.0, "north intermediate stop N1 has boardings & alightings: b={board:?} a={alight:?}");
    assert!(board[2] > 0.0 && alight[2] > 0.0, "north intermediate stop N2 has boardings & alightings: b={board:?} a={alight:?}");
    assert_eq!((fwd_rev_board, fwd_rev_alight), (0.0, 0.0), "outward one-way line's reverse dir carries zero riders");

    // Line 1 (return B -> S1 -> A): dir 0 carries riders; dir 1 carries NONE
    let back_board: f32 = board[8..11].iter().sum();
    let back_rev_board: f32 = board[11..14].iter().sum();
    let back_rev_alight: f32 = alight[11..14].iter().sum();
    assert!(back_board > 0.0, "return run counts trips: {board:?}");
    assert!(board[9] > 0.0 && alight[9] > 0.0, "south intermediate stop S1 has boardings & alightings: b={board:?} a={alight:?}");
    assert_eq!((back_rev_board, back_rev_alight), (0.0, 0.0), "return one-way line's reverse dir carries zero riders");
}

/// T-4897: track and station edits refuse (`ExactStopInUse`) to drop or move an exact line's stored stop points
/// (platform picks on 4-track, stand-in picks on split legs, and 2-track stations switched to 1-track), while simple
/// lines re-pick as before and unrelated track edits still succeed.
#[test]
fn t4897_track_edits_refuse_to_move_exact_stored_stop_points() {
    use super::draw::TEMPLATE_SIDE;
    use crate::track::compile::{WAY_AB, WAY_BA};

    // Helper: 4-track corridor with 3 anchor stations A, B, C and a line stopping on inner eastbound track.
    let make_quad = |exact: bool| -> (TrackApi, u32, u32, u32, u8) {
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
        // Add crossovers on both sides of B so a simple line CAN reroute to the other eastbound track
        let e_mid = b.w.net.anchor_of(sb).unwrap().0;
        let east_slots: Vec<u8> = b.w.net.slot_ways(e_mid).iter().enumerate().filter(|(_, &w)| w & WAY_AB != 0).map(|(s, _)| s as u8).collect();
        assert_eq!(east_slots.len(), 2);
        let l = b.new_line_id();
        assert_eq!(b.set_line_with_trains(l, &[sa, sb, sc], 6, 4, 2, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", b.issues());
        let picked_place = b.w.net.line_plats(l).iter().find(|x| x.0 == sb && x.1 == 0).expect("stored eastbound pick at B").2;
        let picked_slot = b.w.net.edge_recs[e_mid as usize].slot_of(picked_place).unwrap();
        if exact {
            assert_eq!(b.set_line_exact(l, true), 0, "{}", b.issues());
        }
        (b, l, sb, e_mid, picked_slot)
    };

    // 1. Flipping the exact line's picked track on 4-track refuses with ExactStopInUse
    let (mut ex, l, _sb, e_mid, picked_slot) = make_quad(true);
    let before = ex.save();
    assert_ne!(ex.set_tracks_way(&[e_mid], &[picked_slot], &[2]), 0, "flipping exact line's track refused");
    assert_eq!(ex.issue_kinds(), format!("ExactStopInUse:{l}"), "{}", ex.issue_kinds());
    assert_eq!(ex.save(), before, "state unchanged after refusal");

    // 2. Restricting the exact line's picked track's purpose away from it refuses with ExactStopInUse
    let other = ex.new_line_id();
    assert_eq!(ex.set_line_with_trains(other, &[], 4, 2, 0, 30.0, 180.0, 0, 0, "Other".into()), 0, "{}", ex.issues());
    let before_p = ex.save();
    assert_ne!(ex.set_tracks_purpose(&[e_mid], &[picked_slot], &[other], false), 0, "purpose barring exact line's platform refused");
    assert_eq!(ex.issue_kinds(), format!("ExactStopInUse:{l}"), "{}", ex.issue_kinds());
    assert_eq!(ex.save(), before_p, "state unchanged after purpose refusal");

    // 3. Deleting the exact line's picked track refuses with ExactStopInUse
    let before_d = ex.save();
    assert_ne!(ex.delete_tracks(&[e_mid], &[picked_slot]), 0, "deleting exact line's picked track refused");
    assert_eq!(ex.issue_kinds(), format!("ExactStopInUse:{l}"), "{}", ex.issue_kinds());
    assert_eq!(ex.save(), before_d, "state unchanged after delete refusal");

    // 4. Making an unused track two-way and deleting an unused track both SUCCEED without moving `l`'s stop points
    let used_keys: Vec<u8> = ex.w.net.line_plats(l).iter().map(|x| x.2).collect();
    let unused_slot = ex.w.net.edge_recs[e_mid as usize]
        .recs()
        .iter()
        .enumerate()
        .find(|(_, r)| !used_keys.contains(&r.key))
        .expect("unused slot")
        .0 as u8;
    let plats_before = ex.w.net.line_plats(l).to_vec();
    assert_eq!(ex.set_tracks_way(&[e_mid], &[unused_slot], &[3]), 0, "editing unrelated track way succeeds: {}", ex.issues());
    assert_eq!(ex.w.net.line_plats(l), plats_before.as_slice(), "exact line's stored stop points unchanged");
    assert_eq!(ex.delete_tracks(&[e_mid], &[unused_slot]), 0, "deleting unrelated track succeeds: {}", ex.issues());
    assert!(!ex.line_broken(l));
    assert_eq!(ex.w.net.line_plats(l), plats_before.as_slice(), "exact line's stored stop points still unchanged");

    // Contrast: on a simple line, flipping its track moves it onto the other eastbound track instead of refusing
    let (mut sm, ls, _, e_mid_s, slot_s) = make_quad(false);
    assert_eq!(sm.set_tracks_way(&[e_mid_s], &[slot_s], &[2]), 0, "simple line reroutes to other eastbound track: {}", sm.issues());
    assert!(!sm.line_broken(ls));

    // 6. Split one-way legs with stored stand-in pick (N -> S): exact line refuses flipping S's leg or removing S,
    // while a simple line lets remove_station(S) drop the pick via pick_ops.
    let (mut pe, [e0, e1, n, s]) = super::oneleg_tests::pair(true, 40.0);
    let me = super::oneleg_tests::new_line(&mut pe, &[e0, n, e1]);
    assert_eq!(pe.w.net.line_picks(me), &[(n, s)], "stand-in pick stored");
    assert_eq!(pe.set_line_exact(me, true), 0, "{}", pe.issues());
    let s_edge = pe.w.net.anchor_of(s).map(|a| a.0).unwrap_or_else(|| pe.w.net.node_ports[s as usize].end[0] >> 1);
    let cur_way = pe.edge_way(s_edge);
    let flip_way = if cur_way == 1 { 2 } else { 1 };
    let before_s = pe.save();
    assert_ne!(pe.set_edge_oneway(s_edge, flip_way), 0, "flipping stand-in leg refused on exact line");
    assert_eq!(pe.issue_kinds(), format!("ExactStopInUse:{me}"), "{}", pe.issue_kinds());
    assert_eq!(pe.save(), before_s);
    // T-5249: removing stand-in station succeeds on exact line, dropping the pick cleanly with undo intact.
    assert_eq!(pe.remove_station(s), 0, "removing stand-in station succeeds on exact line: {}", pe.issue_kinds());
    assert!(pe.w.net.line_picks(me).is_empty(), "stand-in pick dropped");
    assert!(!pe.line_broken(me));
    assert_eq!(pe.undo(), 0);
    assert_eq!(pe.save(), before_s, "undo restores stand-in station and pick");

    let (mut ps, [e0s, e1s, ns, ss]) = super::oneleg_tests::pair(true, 40.0);
    let ms = super::oneleg_tests::new_line(&mut ps, &[e0s, ns, e1s]);
    assert_eq!(ps.w.net.line_picks(ms), &[(ns, ss)]);
    assert_eq!(ps.remove_station(ss), 0, "simple line drops stand-in pick when station removed: {}", ps.issues());
    assert!(ps.w.net.line_picks(ms).is_empty());

    // 7. T-5249: 2-track station switched to 1-track succeeds on both exact and simple lines, with undo intact.
    let make_two = |exact: bool| -> (TrackApi, u32, u32) {
        let mut w = world();
        let a_n = node(&mut w, 0.0, 0.0, 0);
        let m_n = node(&mut w, 1500.0, 0.0, 0);
        let b_n = node(&mut w, 3000.0, 0.0, 0);
        edge(&mut w, a_n, m_n, &[], 0).unwrap();
        edge(&mut w, m_n, b_n, &[], 0).unwrap();
        for st in [a_n, m_n, b_n] {
            station(&mut w, st, 200);
        }
        let mut t = api();
        t.set_cash(1e9);
        t.w = w;
        let l = t.new_line_id();
        assert_eq!(t.set_line_with_trains(l, &[a_n, m_n, b_n], 6, 4, 2, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", t.issues());
        if exact {
            assert_eq!(t.set_line_exact(l, true), 0, "{}", t.issues());
        }
        (t, l, m_n)
    };
    let (mut te, le, me_node) = make_two(true);
    let before_2 = te.save();
    assert_eq!(te.set_station_tracks(me_node, true), 0, "switching 2-track station to 1-track succeeds on exact line: {}", te.issue_kinds());
    assert!(!te.line_broken(le));
    assert_eq!(te.station_one(me_node), 1);
    assert_eq!(te.undo(), 0);
    assert_eq!(te.save(), before_2, "undo restores 2-track station and exact line");

    let (mut ts, _ls, ms_node) = make_two(false);
    assert_eq!(ts.set_station_tracks(ms_node, true), 0, "simple line allows switching station to 1-track: {}", ts.issues());
    let _ = WAY_BA;
}

/// T-5249: removing or moving a station platform with stopping lines (simple, exact, one-way stop, terminus,
/// and asymmetric exact return) succeeds without refusing, drops or re-assigns affected stops cleanly, leaves
/// unroutable lines broken instead of refusing, and preserves undo/redo.
#[test]
fn t5249_remove_platform_with_stopping_lines() {
    // 1. One-way stop on the removed platform (both exact and simple): drops the stop and reroutes [A, C].
    for exact in [false, true] {
        let mut w = world();
        let a = node(&mut w, 0.0, 0.0, 0);
        let m = node(&mut w, 1500.0, 0.0, 0);
        let b = node(&mut w, 3000.0, 0.0, 0);
        edge(&mut w, a, m, &[], 0).unwrap();
        edge(&mut w, m, b, &[], 0).unwrap();
        for st in [a, m, b] {
            station(&mut w, st, 200);
        }
        let mut t = api();
        t.set_cash(1e9);
        t.w = w;
        let l = t.new_line_id();
        assert_eq!(t.set_line_with_trains(l, &[a, m, b], 6, 4, 2, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", t.issues());
        if exact {
            assert_eq!(t.set_line_exact(l, true), 0, "{}", t.issues());
        }
        // Make M a one-way stop (click side 0 off, leaving side 1), then remove side 1's platform.
        assert_eq!(t.platform_stop(l, m, 0, 255), 0, "{}", t.issue_kinds());
        let kept_side = t.w.net.line_ones(l).iter().find(|x| x.0 == m).expect("one-way stop on M").1;
        let remove_heading = t.w.net.node_heading[m as usize] + if kept_side == 0 { std::f64::consts::PI } else { 0.0 };
        let before = t.save();
        // Keep the opposite platform (removing `kept_side`): M must drop from line L.
        assert_eq!(t.set_station_way(m, remove_heading), 0, "exact={exact}: {}", t.issue_kinds());
        assert_eq!(t.line_stops(l), vec![a, b], "exact={exact}: one-way stop on removed platform dropped");
        assert!(!t.line_broken(l), "exact={exact}: rerouted cleanly");
        assert_eq!(t.undo(), 0);
        assert_eq!(t.save(), before, "exact={exact}: undo restores platform and one-way stop");
        assert_eq!(t.redo(), 0);
        assert_eq!(t.line_stops(l), vec![a, b], "exact={exact}: redo drops stop again");
    }

    // 2. Exact terminus ending at M westbound: removing westbound platform drops M, leaving [B] with undo/redo.
    {
        let mut w = world();
        let a = node(&mut w, 0.0, 0.0, 0);
        let m = node(&mut w, 1500.0, 0.0, 0);
        let b = node(&mut w, 3000.0, 0.0, 0);
        edge(&mut w, a, m, &[], 0).unwrap();
        edge(&mut w, m, b, &[], 0).unwrap();
        for st in [a, m, b] {
            station(&mut w, st, 200);
        }
        let mut t = api();
        t.set_cash(1e9);
        t.w = w;
        let l = t.new_line_id();
        assert_eq!(t.set_line_with_trains(l, &[b, m], 6, 4, 2, 30.0, 180.0, 0, 0, "End".into()), 0, "{}", t.issues());
        assert_eq!(t.set_line_exact(l, true), 0, "{}", t.issues());
        let before = t.save();
        assert_eq!(t.set_station_way(m, 0.0), 0, "{}", t.issue_kinds());
        assert_eq!(t.line_stops(l), vec![b]);
        assert_eq!(t.undo(), 0);
        assert_eq!(t.save(), before);
        assert_eq!(t.redo(), 0);
        assert_eq!(t.line_stops(l), vec![b]);
    }

    // 3. Asymmetric exact line on 2-track corridor: forward [A, M, B], back [B, M, A] with different stops;
    //    removing westbound platform keeps M on forward run and drops M from return run.
    {
        let mut w = world();
        let a = node(&mut w, 0.0, 0.0, 0);
        let m = node(&mut w, 1500.0, 0.0, 0);
        let c = node(&mut w, 2200.0, 0.0, 0);
        let b = node(&mut w, 3000.0, 0.0, 0);
        edge(&mut w, a, m, &[], 0).unwrap();
        edge(&mut w, m, c, &[], 0).unwrap();
        edge(&mut w, c, b, &[], 0).unwrap();
        for st in [a, m, c, b] {
            station(&mut w, st, 200);
        }
        let mut t = api();
        t.set_cash(1e9);
        t.w = w;
        let l = t.new_line_id();
        assert_eq!(t.set_line_with_trains(l, &[a, m, c, b], 6, 4, 2, 30.0, 180.0, 0, 0, "Asym".into()), 0, "{}", t.issues());
        assert_eq!(t.set_line_exact(l, true), 0, "{}", t.issues());
        assert_eq!(t.set_exact_back_stops(l, &[b, m, a]), 0, "{}", t.issues());
        let before = t.save();
        // Keep eastbound platform at M (remove westbound): forward keeps M, return drops M -> [B, A].
        assert_eq!(t.set_station_way(m, 0.0), 0, "{}", t.issue_kinds());
        assert_eq!(t.line_run_stops(l), vec![a, m, c, b]);
        assert_eq!(t.line_back_run_stops(l), vec![b, a]);
        assert!(!t.line_broken(l));
        assert_eq!(t.undo(), 0);
        assert_eq!(t.save(), before);
    }

    // 4. Moving a platform (`move_platform`) off an exact line's track on a 4-track station succeeds,
    //    re-assigning or dropping cleanly, and undo restores it.
    {
        use super::draw::TEMPLATE_SIDE;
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
        // Place a 2-platform station at B? Actually sb has 4 platforms; test a 2-platform anchor on 4-track:
        assert_eq!(b.remove_station(sb), 0, "{}", b.issues());
        let e4 = b.w.net.anchor_of(sa).unwrap().0;
        assert_eq!(b.add_station_as(3, e4, 2000.0, 0.0, 120, "B".into(), TEMPLATE_SIDE, 2, 2000.0, 0.0), 0, "{}", b.issues());
        let sb = st_near(&b, 2000.0);
        let l = b.new_line_id();
        assert_eq!(b.set_line_with_trains(l, &[sa, sb, sc], 6, 4, 2, 30.0, 180.0, 0, 0, "Q".into()), 0, "{}", b.issues());
        assert_eq!(b.set_line_exact(l, true), 0, "{}", b.issues());
        // Find an occupied platform at sb and an empty track key on the same piece
        let pic = b.station_picture(sb);
        let right = pic[0];
        let mut plat_id = None;
        let mut empty_key = None;
        let mut k = 2;
        for _ in 0..pic[1] as usize {
            let st = pic[k] as u32;
            let rows = pic[k + 4] as usize;
            k += 5;
            for _ in 0..rows {
                let key = pic[k + 1] as u8;
                let pid = pic[k + 3];
                let nl = pic[k + 7] as usize;
                if st == sb {
                    if pid >= 0.0 && nl > 0 && plat_id.is_none() {
                        plat_id = Some(pid as u32);
                    }
                    if pid < 0.0 && empty_key.is_none() {
                        empty_key = Some(key);
                    }
                }
                k += 10 + nl;
            }
        }
        let (pid, ek) = (plat_id.expect("platform with stopping line"), empty_key.expect("empty track at 4-track station"));
        let before = b.save();
        assert_eq!(b.move_platform(sb, pid, ek, right, 1, 0), 0, "moving platform with exact line succeeds: {}", b.issue_kinds());
        assert_eq!(b.undo(), 0);
        assert_eq!(b.save(), before, "undo restores moved platform and exact line");
    }

    // 5. Unroutable/broken line after dropping stop: A and B branch into J -> M -> C (with J-M two-way so
    //    [A, M, B] reverses at M, and M -> C one-way eastbound so trains cannot turn past M). Removing M's
    //    eastbound platform drops M, leaving [A, B] unroutable (broken) instead of refusing; undo restores it.
    {
        let mut w = world();
        let a = node(&mut w, 0.0, 0.0, 0);
        let j = node(&mut w, 1500.0, 0.0, 0);
        let b = node(&mut w, 0.0, 1200.0, 0);
        let m = node(&mut w, 2500.0, 0.0, 0);
        let c = node(&mut w, 3500.0, 0.0, 0);
        edge(&mut w, a, j, &[], 0).unwrap();
        edge(&mut w, b, j, &[(800.0, 1200.0), (800.0, 0.0)], 0).unwrap();
        let ejm = edge(&mut w, j, m, &[], 0).unwrap();
        let emc = edge(&mut w, m, c, &[], 0).unwrap();
        for st in [a, b, m] {
            station(&mut w, st, 200);
        }
        let mut sm = w.net.station_data(m).unwrap();
        sm.at = crate::track::net::PlatformsAt::from(vec![
            crate::track::net::PlatformAt::Slot(0),
            crate::track::net::PlatformAt::Slot(1),
        ]);
        w.apply(Op::Station { node: m, data: Some(sm) }).unwrap();
        let rh = w.net.right_hand;
        let mut djm = w.net.edge_data(ejm).unwrap();
        djm.tracks.set_slot_way(0, 2, rh);
        djm.tracks.set_slot_way(1, 3, rh);
        w.apply(Op::Edge { id: ejm, data: Some(djm) }).unwrap();
        let mut dmc = w.net.edge_data(emc).unwrap();
        dmc.tracks.set_slot_way(0, 1, rh);
        dmc.tracks.set_slot_way(1, 1, rh);
        w.apply(Op::Edge { id: emc, data: Some(dmc) }).unwrap();
        let mut t = api();
        t.set_cash(1e9);
        t.w = w;
        let l = t.new_line_id();
        assert_eq!(t.set_line_with_trains(l, &[a, m, b], 6, 4, 2, 30.0, 180.0, 0, 0, "Rev".into()), 0, "{}", t.issues());
        assert_eq!(t.set_line_exact(l, true), 0, "{}", t.issues());
        let before = t.save();
        // M is a reversal stop arriving eastbound: keep westbound platform (PI), removing eastbound platform.
        assert_eq!(t.set_station_way(m, std::f64::consts::PI), 0, "platform removal succeeds even if line becomes broken: {}", t.issue_kinds());
        assert_eq!(t.line_stops(l), vec![a, b], "M dropped from stops");
        assert!(t.line_broken(l), "no route A->B without reversing at M: line left broken");
        assert_eq!(t.undo(), 0);
        assert_eq!(t.save(), before, "undo restores platform and unbroken line");
        assert!(!t.line_broken(l));
    }
}

/// T-5197: splitting bare track (`Op::Split` via branching or crossovers) and cutting/uncutting anchors
/// preserve `line_back` for exact-stop and asymmetric-return lines — whether the split edge is on the forward
/// run only, both runs, or the return run only — with exact undo/redo symmetry.
#[test]
fn t5197_split_and_anchor_preserve_line_back() {
    use super::draw::TEMPLATE_SIDE;

    // 1. Diamond: exact asymmetric line out [A, N1, N2, B], back [B, S2, S1, A].
    //    - N1-N2 is forward-only (line_back does not use it, but Op::Line would clear line_back)
    //    - S1-S2 is return-only (only line_back uses it; lines_using does not even see the line)
    //    - A-JA is shared by both forward and return runs
    let (mut t, [a, n1, n2, s1, s2, b]) = diamond();
    let l = t.new_line_id();
    assert_eq!(t.set_line_with_trains(l, &[a, n1, n2, b], 6, 4, 2, 30.0, 180.0, 0, 0, "Asym".into()), 0, "{}", t.issues());
    assert_eq!(t.set_line_exact(l, true), 0, "{}", t.issues());
    assert_eq!(t.set_exact_back_stops(l, &[b, s2, s1, a]), 0, "{}", t.issues());
    assert!(t.line_exact_asymmetric(l));
    assert!(!t.line_broken(l));

    let edge_between = |api: &TrackApi, u: u32, v: u32| -> u32 {
        (0..api.w.net.edge_count() as u32)
            .find(|&e| api.w.net.edge_ok(e) && ((api.w.net.edge_a[e as usize] == u && api.w.net.edge_b[e as usize] == v) || (api.w.net.edge_a[e as usize] == v && api.w.net.edge_b[e as usize] == u)))
            .expect("edge between nodes")
    };

    // 1a. Branch off forward-only edge N1-N2 (midpoint x=3500, y=1200) -> Op::Split must keep line_back intact
    let e_fwd = edge_between(&t, n1, n2);
    let snap0 = t.save();
    assert_eq!(t.add_route(&[2.0, e_fwd as f64, 3500.0, 1200.0, 0.0, 0.0, 0.0, 4500.0, 2200.0, 0.0], &[], 2, false), 0, "branch off fwd-only edge: {}", t.issues());
    assert!(!t.line_broken(l), "line unbroken after splitting fwd-only edge");
    assert!(t.line_exact_asymmetric(l), "still asymmetric after splitting fwd-only edge");
    assert_eq!(t.line_back_run_stops(l), vec![b, s2, s1, a]);
    let snap1 = t.save();
    assert_eq!(t.undo(), 0, "{}", t.issues());
    assert_eq!(t.save(), snap0, "undo restores pre-split state (fwd-only)");
    assert_eq!(t.redo(), 0, "{}", t.issues());
    assert_eq!(t.save(), snap1, "redo restores post-split state (fwd-only)");

    // 1b. Branch off return-only edge S1-S2 (midpoint x=3500, y=-1200) -> Op::Split must split line_back
    let e_back = edge_between(&t, s1, s2);
    let back_len_before = t.w.net.line_back[l as usize].as_ref().unwrap().path.len();
    assert_eq!(t.add_route(&[2.0, e_back as f64, 3500.0, -1200.0, 0.0, 0.0, 0.0, 4500.0, -2200.0, 0.0], &[], 2, false), 0, "branch off back-only edge: {}", t.issues());
    assert!(!t.line_broken(l), "line unbroken after splitting back-only edge");
    assert!(t.line_exact_asymmetric(l), "still asymmetric after splitting back-only edge");
    assert_eq!(t.line_back_run_stops(l), vec![b, s2, s1, a]);
    assert!(t.w.net.line_back[l as usize].as_ref().unwrap().path.len() > back_len_before, "return path split across new edge");
    let snap2 = t.save();
    assert_eq!(t.undo(), 0, "{}", t.issues());
    assert_eq!(t.save(), snap1, "undo restores pre-split state (back-only)");
    assert_eq!(t.redo(), 0, "{}", t.issues());
    assert_eq!(t.save(), snap2, "redo restores post-split state (back-only)");

    // 1c. Place and remove an anchor station on return-only edge & forward-only edge (anchor_plan + links.rs uncut)
    let e_back_half = (0..t.w.net.edge_count() as u32)
        .find(|&e| t.w.net.edge_ok(e) && (t.w.net.edge_a[e as usize] == s1 || t.w.net.edge_b[e as usize] == s1) && t.w.net.edge_len[e as usize] > 600.0)
        .expect("south leg half");
    let (mx, my, _) = crate::track::geom::pos_at(t.w.net.edge_pieces(e_back_half), t.w.net.edge_len[e_back_half as usize] * 0.5);
    assert_eq!(t.add_station_as(3, e_back_half, mx, my, 120, "MidS".into(), TEMPLATE_SIDE, 2, mx, my), 0, "anchor on back-only edge: {}", t.issues());
    assert!(!t.line_broken(l), "line unbroken after placing anchor on back-only edge");
    assert!(t.line_exact_asymmetric(l));
    assert_eq!(t.line_back_run_stops(l), vec![b, s2, s1, a]);
    let mid_s = (0..t.w.net.node_count() as u32)
        .find(|&n| t.w.net.node_ok(n) && t.w.net.is_station(n) && t.w.net.station_name(n) == "MidS")
        .expect("MidS anchor");
    assert_eq!(t.remove_station(mid_s), 0, "removing anchor on back-only edge: {}", t.issues());
    assert!(!t.line_broken(l), "line unbroken after removing anchor on back-only edge");
    assert!(t.line_exact_asymmetric(l));
    assert_eq!(t.line_back_run_stops(l), vec![b, s2, s1, a]);

    // 2. Shared-corridor exact asymmetric line: 2-track corridor with anchor stations A, B, C,
    //    out [A, B, C], back [C, A] (skips B on return). Branch AND crossover outside station boxes succeed.
    let mut c = api();
    c.set_cash(1e9);
    assert_eq!(c.add_route(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 4000.0, 0.0, 0.0], &[], 2, false), 0, "{}", c.issues());
    let e2 = (0..c.w.net.edge_count() as u32).find(|&e| c.w.net.edge_ok(e)).unwrap();
    for (x, name) in [(400.0, "A"), (2000.0, "B"), (3600.0, "C")] {
        assert_eq!(c.add_station_as(3, e2, x, 0.0, 120, name.into(), TEMPLATE_SIDE, 2, x, 0.0), 0, "{}", c.issues());
    }
    let st_near = |api: &TrackApi, x: f64| {
        let net = &api.w.net;
        (0..net.node_count() as u32)
            .filter(|&n| net.node_ok(n) && net.is_station(n))
            .min_by(|&p, &q| (net.node_x[p as usize] - x).abs().total_cmp(&(net.node_x[q as usize] - x).abs()))
            .unwrap()
    };
    let (sa, sb, sc) = (st_near(&c, 400.0), st_near(&c, 2000.0), st_near(&c, 3600.0));
    let lc = c.new_line_id();
    assert_eq!(c.set_line_with_trains(lc, &[sa, sb, sc], 6, 4, 2, 30.0, 180.0, 0, 0, "SkipB".into()), 0, "{}", c.issues());
    assert_eq!(c.set_line_exact(lc, true), 0, "{}", c.issues());
    assert_eq!(c.set_exact_back_stops(lc, &[sc, sa]), 0, "{}", c.issues());
    assert!(c.line_exact_asymmetric(lc));

    // Branch off bare track at x=1200 (between A and B, outside both station boxes)
    let e_cor = c.w.net.anchor_of(sa).unwrap().0;
    let c_before = c.save();
    assert_eq!(c.add_route(&[2.0, e_cor as f64, 1200.0, 0.0, 0.0, 0.0, 0.0, 1800.0, 1000.0, 0.0], &[], 2, false), 0, "branch on shared corridor: {}", c.issues());
    assert!(!c.line_broken(lc), "shared-corridor exact line unbroken after branch");
    assert!(c.line_exact_asymmetric(lc));
    assert_eq!(c.line_back_run_stops(lc), vec![sc, sa]);
    let c_after_branch = c.save();
    assert_eq!(c.undo(), 0, "{}", c.issues());
    assert_eq!(c.save(), c_before, "undo branch restores exact bytes");
    assert_eq!(c.redo(), 0, "{}", c.issues());
    assert_eq!(c.save(), c_after_branch, "redo branch restores exact bytes");

    // Crossover outside station box at x=2800 (between B and C)
    let e_right = c.w.net.anchor_of(sc).unwrap().0;
    let s_xo = c.w.net.project(e_right, 2800.0, 0.0).0;
    let c_before_xo = c.save();
    let plan = c.plan_crossover(e_right, [s_xo - 40.0, s_xo + 40.0], [0, 1], 3, false).expect("crossover planned");
    assert_eq!(c.run(Op::Batch(plan.ops)), 0, "crossover outside station box: {}", c.issues());
    assert!(!c.line_broken(lc), "shared-corridor exact line unbroken after crossover");
    assert!(c.line_exact_asymmetric(lc));
    assert_eq!(c.line_back_run_stops(lc), vec![sc, sa]);
    let c_after_xo = c.save();
    assert_eq!(c.undo(), 0, "{}", c.issues());
    assert_eq!(c.save(), c_before_xo, "undo crossover restores exact bytes");
    assert_eq!(c.redo(), 0, "{}", c.issues());
    assert_eq!(c.save(), c_after_xo, "redo crossover restores exact bytes");
}

/// T-5202: exact-stop protection is scoped to lines affected by the edit and newly broken stop points.
/// An unrelated exact line with pre-existing stale `line_plats` or `line_picks` must never block a track split
/// or crossover on another corridor, while real exact-stop lines on the edited track remain protected.
#[test]
fn t5202_exact_stop_check_scoped_to_affected_lines() {
    use super::draw::TEMPLATE_SIDE;

    let mut t = api();
    t.set_cash(1e9);

    // Corridor 1 (y = 0): 4-track with anchor stations A1, B1, C1 and exact line l1
    assert_eq!(t.add_route(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 4000.0, 0.0, 0.0], &[], 4, false), 0, "{}", t.issues());
    let e1 = (0..t.w.net.edge_count() as u32).find(|&e| t.w.net.edge_ok(e)).unwrap();
    for (x, name) in [(500.0, "A1"), (2000.0, "B1"), (3500.0, "C1")] {
        assert_eq!(t.add_station_as(3, e1, x, 0.0, 120, name.into(), TEMPLATE_SIDE, 4, x, 0.0), 0, "{}", t.issues());
    }

    // Corridor 2 (y = 2000): completely separate 4-track with anchor stations A2, B2, C2 and exact line l2
    assert_eq!(t.add_route(&[0.0, 0.0, 0.0, 2000.0, 0.0, 0.0, 0.0, 4000.0, 2000.0, 0.0], &[], 4, false), 0, "{}", t.issues());
    let e2 = (0..t.w.net.edge_count() as u32)
        .find(|&e| t.w.net.edge_ok(e) && (t.w.net.node_y[t.w.net.edge_a[e as usize] as usize] - 2000.0).abs() < 10.0)
        .unwrap();
    for (x, name) in [(500.0, "A2"), (2000.0, "B2"), (3500.0, "C2")] {
        assert_eq!(t.add_station_as(3, e2, x, 2000.0, 120, name.into(), TEMPLATE_SIDE, 4, x, 2000.0), 0, "{}", t.issues());
    }

    let st_by_name = |api: &TrackApi, name: &str| {
        (0..api.w.net.node_count() as u32)
            .find(|&n| api.w.net.node_ok(n) && api.w.net.is_station(n) && api.w.net.station_name(n) == name)
            .unwrap()
    };
    let (a1, b1, c1) = (st_by_name(&t, "A1"), st_by_name(&t, "B1"), st_by_name(&t, "C1"));
    let (a2, b2, c2) = (st_by_name(&t, "A2"), st_by_name(&t, "B2"), st_by_name(&t, "C2"));

    let l1 = t.new_line_id();
    assert_eq!(t.set_line_with_trains(l1, &[a1, b1, c1], 6, 4, 2, 30.0, 180.0, 0, 0, "L1".into()), 0, "{}", t.issues());
    assert_eq!(t.set_line_exact(l1, true), 0, "{}", t.issues());

    let l2 = t.new_line_id();
    assert_eq!(t.set_line_with_trains(l2, &[a2, b2, c2], 6, 4, 2, 30.0, 180.0, 0, 0, "L2".into()), 0, "{}", t.issues());
    assert_eq!(t.set_line_exact(l2, true), 0, "{}", t.issues());

    // Inject pre-existing stale/mismatched exact stop data on unrelated Line l1:
    // a bogus platform key at B1 and a stale stand-in pick referencing a dead node.
    t.w.net.line_plats[l1 as usize].push((b1, 0, 99));
    t.w.net.line_picks[l1 as usize].push((a1, 9999));

    // 1. Placing a crossover on Corridor 2 (between B2 and C2) MUST succeed despite l1's stale stop points.
    let e2_cor = t.w.net.anchor_of(c2).unwrap().0;
    let s_xo2 = t.w.net.project(e2_cor, 2800.0, 2000.0).0;
    let plan2 = t.plan_crossover(e2_cor, [s_xo2 - 40.0, s_xo2 + 40.0], [0, 1], 3, false).expect("crossover planned on corridor 2");
    assert_eq!(t.run(Op::Batch(plan2.ops)), 0, "crossover on unrelated corridor must not be blocked by l1: {}", t.issues());
    assert!(!t.line_broken(l2));

    // 2. Branching off bare track on Corridor 2 (between A2 and B2) MUST also succeed.
    let e2_left = t.w.net.anchor_of(a2).unwrap().0;
    assert_eq!(
        t.add_route(&[2.0, e2_left as f64, 1200.0, 2000.0, 0.0, 0.0, 0.0, 1200.0, 2800.0, 0.0], &[], 2, false),
        0,
        "branch on unrelated corridor must not be blocked by l1: {}",
        t.issues()
    );

    // 3. Even on Corridor 1 itself, placing a crossover on bare track (between B1 and C1) succeeds:
    // pre-existing stale entries on l1 are not blamed on this edit.
    let e1_cor = t.w.net.anchor_of(c1).unwrap().0;
    let s_xo1 = t.w.net.project(e1_cor, 2800.0, 0.0).0;
    let plan1 = t.plan_crossover(e1_cor, [s_xo1 - 40.0, s_xo1 + 40.0], [0, 1], 3, false).expect("crossover planned on corridor 1");
    assert_eq!(t.run(Op::Batch(plan1.ops)), 0, "bare-track crossover on l1 must not be blocked by pre-existing stale plat: {}", t.issues());

    // 4. Real exact-stop protection on Corridor 2 is still intact: flipping l2's active track at B2 refuses with ExactStopInUse:l2.
    let e2_b2 = t.w.net.anchor_of(b2).unwrap().0;
    let picked_place2 = t.w.net.line_plats(l2).iter().find(|x| x.0 == b2 && x.1 == 0).expect("l2 eastbound plat at B2").2;
    let picked_slot2 = t.w.net.edge_recs[e2_b2 as usize].slot_of(picked_place2).unwrap();
    let before_refuse = t.save();
    assert_ne!(t.set_tracks_way(&[e2_b2], &[picked_slot2], &[2]), 0, "flipping l2's active platform track must still refuse");
    assert_eq!(t.issue_kinds(), format!("ExactStopInUse:{l2}"), "{}", t.issue_kinds());
    assert_eq!(t.save(), before_refuse, "state unchanged after refusal");

    // 5. Real exact-stop protection on Corridor 1 is also still intact for l1's valid platform at B1.
    let e1_b1 = t.w.net.anchor_of(b1).unwrap().0;
    let picked_place1 = t.w.net.line_plats(l1).iter().find(|x| x.0 == b1 && x.1 == 0 && x.2 != 99).expect("l1 valid eastbound plat at B1").2;
    let picked_slot1 = t.w.net.edge_recs[e1_b1 as usize].slot_of(picked_place1).unwrap();
    let before_refuse1 = t.save();
    assert_ne!(t.set_tracks_way(&[e1_b1], &[picked_slot1], &[2]), 0, "flipping l1's valid active platform track must still refuse");
    assert_eq!(t.issue_kinds(), format!("ExactStopInUse:{l1}"), "{}", t.issue_kinds());
    assert_eq!(t.save(), before_refuse1, "state unchanged after refusal");
}

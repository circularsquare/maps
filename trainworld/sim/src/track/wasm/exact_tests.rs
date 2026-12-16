//! T-3980 (stage 11a of notes/T-3444-design/04-stops.md): exact stops. A line switched to exact changes no run, path or
//! figure; it keeps the order it has; it lists its stop points in running order; the save carries it.

use crate::track::wasm::test_util::lay_piece;
use super::platpic::PICTURE_ROW;
use super::*;
use crate::track::tests::{edge, node, single, station, world};
use crate::track::wasm::test_util::{api_bare as api, older_save, ones_at, plat_of, stand_in_of};

#[test]
fn t6486_exact_picks_survive_stop_list_edits() {
    use crate::track::compile::{WAY_AB, WAY_BA};
    use crate::track::runs::RunStop;
    use crate::track::wasm::test_util::{live, scenes};

    let ring = scenes::double_ring();
    let (mut t, a, c, d) = (ring.a, ring.st_a, ring.st_b, ring.st_c);
    for e in live(&t) {
        assert_eq!(t.set_tracks_way(&[e, e], &[0, 1], &[WAY_AB | WAY_BA; 2]), 0, "{}", t.issues());
    }
    // Both A and C need a way onto their other platform and back without moving B's pick.
    let edge = scenes::piece_near(&t, -180.0, 1500.0);
    assert_eq!(t.add_station_as(3, edge, -180.0, 1500.0, 120, "Passed".into(), scenes::TEMPLATE_SIDE, 2, -180.0, 1500.0), 0, "{}", t.issues());
    let b = scenes::station_named(&t, "Passed");
    for (x, dy) in [(-1450.0, 2.0), (-1200.0, -2.0), (-650.0, 2.0), (-430.0, -2.0),
                    (150.0, 2.0), (400.0, -2.0), (1000.0, 2.0), (1250.0, -2.0)] {
        let e = scenes::piece_near(&t, x, 1500.0) as f64;
        t.set_route_join(&[x, 1500.0 + dy, x + 100.0, 1500.0 - dy]);
        assert_eq!(t.add_route(&[2.0, e, x, 1500.0, 0.0, 2.0, e, x + 100.0, 1500.0, 0.0], &[], 1, false), 0, "{}", t.issues());
    }
    t.set_route_join(&[]);
    assert_eq!(t.construct_all(), 0, "{}", t.issues());
    let l = t.new_line_id();
    assert_eq!(t.set_line_with_trains(l, &[a, c, d], 4, 2, 0, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", t.issues());
    assert_eq!(t.set_line_exact(l, true), 0, "{}", t.issues());
    let passed = t.passed_stations(l);
    assert!(passed.chunks_exact(2).any(|pair| pair == [0.0, b as f64]), "{passed:?}, B={b}");
    assert_eq!(t.one_way_stop(l, c), 0, "{}", t.issues());
    let at_c = *t.w.net.line_runs(l).iter().flatten().find(|s| s.node == c && s.one).expect("C is one-way");
    t.set_auto_crossovers(true);
    let pick_other = |t: &mut TrackApi, stop: RunStop| {
        let other = t.w.net.side_places(stop.node, stop.side).into_iter().find(|&p| Some(p) != stop.place).expect("second platform");
        let result = t.platform_stop(l, stop.node, stop.side as u32, other as u32);
        if t.crossover_offer_info().is_empty() {
            assert_eq!(result, 0, "{}", t.issues());
        } else {
            assert_eq!(t.accept_crossover_offer(), 0, "{}", t.issues());
        }
        if t.blueprint_cost() > 0.0 {
            assert_eq!(t.construct_all(), 0, "{}", t.issues());
        }
        let picked = RunStop { place: Some(other), ..stop };
        assert!(t.w.net.line_runs(l).iter().any(|run| run[1..].contains(&picked)));
        picked
    };
    let picked = pick_other(&mut t, at_c);
    let edit = |t: &mut TrackApi, stops: &[u32]| {
        let before = t.w.net.line_runs(l).clone();
        assert_eq!(t.set_stops(l, stops), 0, "{stops:?}: {}", t.issues());
        assert!(t.line_running(l), "{stops:?}");
        assert_eq!(t.line_stops(l), stops);
        let after = t.w.net.line_runs(l);
        let visits: Vec<_> = after.iter().flatten().filter(|s| s.node == c).copied().collect();
        assert_eq!(visits, [picked], "{stops:?}");
        for (r, (old, run)) in before.iter().zip(after).enumerate() {
            assert!(run.iter().any(|s| s.node == b));
            let open = stops.first() != stops.last();
            if open {
                let arriving = after[1 - r].last().unwrap();
                assert_eq!(run[0], RunStop { pin: crate::track::runs::Pin::Auto, ..*arriving });
            }
            for (i, s) in old.iter().enumerate().filter(|(_, s)| s.is_pinned()) {
                // R22 gives a new departing end the arriving run's platform.
                if super::platforms::leave_copy(old, i, false) || (open && run[0].node == s.node) {
                    continue;
                }
                assert!(run[1..].contains(s), "{stops:?} lost {s:?} going from {before:?} to {after:?}");
            }
            assert!(run.iter().skip(usize::from(open)).all(|s| s.is_pinned()), "{run:?}");
        }
    };
    let open = [a, b, c, d];
    let circle = [a, b, c, d, a];
    edit(&mut t, &open);
    let at_a = *t.w.net.line_runs(l)[1].last().unwrap();
    assert_eq!(at_a.node, a);
    let picked_a = pick_other(&mut t, at_a);
    for stops in [&circle[..], &open, &circle] {
        edit(&mut t, stops);
        assert_eq!(t.w.net.line_runs(l)[1].last(), Some(&picked_a));
    }
    edit(&mut t, &[b, c, d, a]);
    let reopened = t.w.net.line_runs(l);
    let arrival = reopened[0].last().unwrap();
    assert_eq!((arrival.node, arrival.side, arrival.is_pinned()), (a, 0, true));
    assert!(reopened[1][0].same_plat(arrival));
}

/// Test helper replacing the deleted `TrackApi::set_exact_back_stops`.
fn set_exact_back_stops(t: &mut TrackApi, id: u32, back_stops: &[u32]) -> u32 {
    let net = &t.w.net;
    let Some(mut d) = net.line_data(id) else { return 1 };
    if !d.exact || d.bus.is_some() || d.ferry.is_some() || net.line_runs_once(id) || back_stops.len() < 2 {
        return 1;
    }
    d.runs[1] = back_stops.iter().map(|&s| crate::track::runs::RunStop::auto(s)).collect();
    if !crate::track::net::CycleInput::on_track(net, id, &mut d) { return 1; }
    for rs in &mut d.runs[1] {
        rs.pin = crate::track::runs::Pin::Pinned;
    }
    t.run(Op::Line { id, data: Some(d) })
}

/// Test helper replacing the deleted `TrackApi::set_exact_runs`.
pub(in crate::track::wasm) fn set_exact_runs(t: &mut TrackApi, id: u32, fwd_stops: &[u32], back_stops: &[u32]) -> u32 {
    let net = &t.w.net;
    let Some(mut d) = net.line_data(id) else { return 1 };
    if !d.exact || d.bus.is_some() || d.ferry.is_some() || fwd_stops.len() < 2 || back_stops.len() < 2 {
        return 1;
    }
    d.runs[0] = fwd_stops.iter().map(|&s| crate::track::runs::RunStop::auto(s)).collect();
    d.runs[1] = back_stops.iter().map(|&s| crate::track::runs::RunStop::auto(s)).collect();
    if !crate::track::net::CycleInput::on_track(net, id, &mut d) { return 1; }
    for run in &mut d.runs {
        for rs in run {
            rs.pin = crate::track::runs::Pin::Pinned;
        }
    }
    t.run(Op::Line { id, data: Some(d) })
}

/// `stop_edit_tests::detour_fixture`: A - JA, a direct stretch to JB (10 km) and a long way round through X1 and X2, JB - B.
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
    for (n, e, end) in [(a, ea, 0u8), (b, eb, 1u8)] {
        let mut sd = w.net.station_data(n).unwrap();
        sd.at = crate::track::net::PlatformsAt(vec![
            crate::track::net::PlatformAt::On { piece: e, key: 0, along: crate::track::net::Where::End(end), face: 0 },
            crate::track::net::PlatformAt::On { piece: e, key: 1, along: crate::track::net::Where::End(end), face: 0 },
        ]);
        w.apply(Op::Station { node: n, data: Some(sd) }).unwrap();
    }
    let rh = w.net.right_hand;
    for e in [ea, eb] {
        let mut d = w.net.edge_data(e).unwrap();
        d.tracks.set_slot_way(0, 3, rh);
        d.tracks.set_slot_way(1, 3, rh);
        w.apply(lay_piece(&w.net, e, d)).unwrap();
    }
    let mut t = api();
    t.set_cash(1e9);
    t.w = w;
    (t, [a, x1, x2, b])
}

/// Everything the app reads of a line to draw it, list it and give demand its stops and times (workers/stateRows.ts,
/// clockDemand.ts), but its exact flag: equal reads are equal runs and equal demand arrays.
fn reads(a: &mut TrackApi, l: u32) -> String {
    let visits4: Vec<(f64, f64, f64, f64)> = a.line_visits(l).chunks_exact(7).map(|c| (c[0], c[1], c[2], c[3])).collect();
    let mut s = format!(
        "{:?} {:?} {:?} {:?} {:?} {:?} {:?} {:?} {:?} {:?}",
        a.w.net.line_stops(l), a.w.net.line_path(l), a.line_back_path(l), a.line_back_stops(l), a.line_fwd_stops(l),
        a.line_reversals(l), a.line_stop_ways(l), a.line_one_stops(l), a.line_stop_picks(l), visits4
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
        let got = api.w.net.line_data(l).unwrap();
        assert!(!got.runs[0].is_empty(), "exact_stops derived on set_line_exact(true)");
        assert_eq!(got, LineData { exact: true, runs: got.runs.clone(), ..data.clone() });
        assert!(got.same_service(&data), "the switch owes no rates");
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
    assert_eq!(a.line_stops(l), [x1, sa, sb]);
    let v = a.line_visits(l);
    let rows: Vec<(u32, i32, u32, u32)> = v.chunks_exact(7).map(|c| (c[0] as u32, c[1] as i32, c[2] as u32, c[3] as u32)).collect();
    assert_eq!(rows, [(0, 0, x1, 1), (0, 1, sa, 1), (0, 2, sb, 1), (1, 2, sb, 1), (1, 1, sa, 1), (1, 0, x1, 1)]);
    // one way stop: the way back goes by
    let (mut p, [e0, e1, n, s]) = super::oneleg_tests::pair(true, 40.0);
    let m = super::oneleg_tests::new_line(&mut p, &[e0, n, e1]);
    let rows: Vec<(u32, u32, u32)> = p.line_visits(m).chunks_exact(7).map(|c| (c[0] as u32, c[2] as u32, c[3] as u32)).collect();
    assert_eq!(rows.iter().filter(|r| r.0 == 0).map(|r| r.1).collect::<Vec<_>>(), [e0, n, e1], "out stops at the clicked station");
    let back: Vec<u32> = rows.iter().filter(|r| r.0 == 1).map(|r| r.1).collect();
    assert_eq!(back, [e1, s, e0], "back stops at the station on its own leg");
}

/// An exact line keeps the order it has, as a simple one does (T-5684); switched off, it is a simple line again.
#[test]
fn an_exact_line_keeps_its_order() {
    let (mut a, [sa, x1, _, sb]) = detour();
    let (simple, exact) = (a.new_line_id(), a.new_line_id());
    for l in [simple, exact] {
        assert_eq!(a.set_line_with_trains(l, &[sa, sb], 6, 4, 2, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
    }
    assert_eq!(a.set_line_exact(exact, true), 0);
    assert_eq!(a.set_stops(simple, &[x1, sa, sb]), 0, "{}", a.issues());
    assert_eq!(a.set_stops(exact, &[x1, sa, sb]), 0, "{}", a.issues());
    if a.blueprint_cost() > 0.0 {
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
    }
    assert_eq!(a.w.net.line_stops(simple), &[x1, sa, sb][..], "a simple line keeps it too");
    assert_eq!(a.w.net.line_stops(exact), &[x1, sa, sb]);
    assert_eq!(a.line_reversals(exact), [1.0], "trains reverse at A");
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

/// A line edited while exact and switched back is saved and loaded as it is: no load reorders a line (T-5684).
#[test]
fn a_line_edited_while_exact_and_switched_back_survives_a_save() {
    let (mut p, [e0, e1, n, _]) = super::oneleg_tests::pair(true, 40.0);
    let l = super::oneleg_tests::new_line(&mut p, &[e0, n, e1]);
    let straight = p.w.net.line_stops(l).to_vec();
    assert_eq!(p.set_line_exact(l, true), 0);
    let order = [[n, e0, e1], [e0, e1, n], [n, e1, e0]].into_iter().find(|o| {
        o.as_slice() != straight.as_slice() && p.set_stops(l, o) == 0 && p.w.net.line_stops(l) == o
    });
    let order = order.expect("some order of the three is kept as given and is not the straight one");
    assert_ne!(p.w.net.line_stops(l), &straight[..]);
    assert_eq!(p.set_line_exact(l, false), 0);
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
}

/// An LXS1 entry that is no rail line is read as unknown and leaves the line simple.
#[test]
fn exact_entries_that_name_no_rail_line_are_unread() {
    let mut a = api();
    let ends = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 4000.0, 0.0, 0.0];
    assert_eq!(a.add_route(&ends, &[], 2, false), 0, "{}", a.issues());
    let e = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e)).unwrap();
    let mut stops = vec![];
    for (x, name) in [(500.0, "A"), (3500.0, "B")] {
        let e = (0..a.w.net.edge_count() as u32).filter(|&e| a.w.net.edge_ok(e)).min_by(|&p, &q| a.w.net.project(p, x, 0.0).1.total_cmp(&a.w.net.project(q, x, 0.0).1)).unwrap();
        assert_eq!(a.add_station(2, e, x, 0.0, 200, name.into()), 0, "{}", a.issues());
        let n = (0..a.w.net.node_count() as u32).filter(|&n| a.w.net.is_station(n)).min_by(|&p, &q| {
            let d = |k: u32| (a.w.net.node_x[k as usize] - x).hypot(a.w.net.node_y[k as usize]);
            d(p).total_cmp(&d(q))
        }).unwrap();
        stops.push(n);
    }
    let _ = e;
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &stops, 6, 4, 2, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
    let base = save::encode(&a.w.net);
    assert!(!base.windows(4).any(|w| w == b"LXS1"));
    let post = save::BLOCKS.iter().position(|b| b.tag == b"LXS1").unwrap() + 1;
    let split = save::BLOCKS[post..].iter().filter_map(|b| base.windows(4).position(|w| w == b.tag)).min().unwrap_or(base.len());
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
    let (net, unread) = save::decode_read(&with(&[l as u8, 99])).unwrap();
    assert_eq!((unread, net.line_exact[l as usize]), (1, true), "a line that is not there");
    assert_eq!(TrackApi::save_unread(&with(&[99])), 1);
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
    for (u, v) in [(e0, a_n), (a_n, b_n), (b_n, c_n)] {
        edge(&mut w, u, v, &[], 0).unwrap();
    }
    let e_tail = edge(&mut w, c_n, e1, &[], 0).unwrap();
    for s in [a_n, b_n, c_n] {
        station(&mut w, s, 200);
    }
    TrackApi::lay_test_turnback(&mut w, e_tail, false);
    let mut t = api();
    t.set_auto_crossovers(true);
    t.set_cash(1e9);
    t.w = w;
    let l = t.new_line_id();
    assert_eq!(t.set_line_with_trains(l, &[a_n, b_n], 6, 4, 2, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", t.issues());
    assert_eq!(t.set_line_exact(l, true), 0);

    let on_sides = |api: &TrackApi, line: u32, s: u32| -> Vec<u8> {
        api.line_platforms(line).chunks(7).filter(|c| c[0] as u32 == s && c[3] == 1.0).map(|c| c[1] as u8).collect()
    };
    // simple 2-track termini without Terminal upgrade: 1 lit platform each
    assert_eq!(on_sides(&t, l, a_n).len(), 1, "start terminus lights 1 platform");
    assert_eq!(on_sides(&t, l, b_n).len(), 1, "far terminus lights 1 platform");

    // T-5971 / E21: extending past B by clicking C's eastbound platform keeps B served both ways (run 0 keeps its
    // pinned eastbound platform, run 1 settles on westbound).
    let c_side = on_sides(&t, l, b_n)[0];
    assert_eq!(t.platform_stop(l, c_n, c_side as u32, 255), 0, "{}", t.issues());
    assert_eq!(on_sides(&t, l, b_n).len(), 2, "former terminus B stays served both ways via E21");
    assert!(on_sides(&t, l, b_n).contains(&c_side), "former terminus B keeps its pinned eastbound platform");
    assert_eq!(on_sides(&t, l, c_n), vec![c_side], "new terminus C lights 1 platform");
    // manual click on B's opposite platform toggles it off, and clicking again adds it back
    assert_eq!(t.platform_stop(l, b_n, (1 - c_side) as u32, 255), 0, "{}", t.issues());
    assert_eq!(on_sides(&t, l, b_n), vec![c_side], "manual click removes B's westbound platform");
    assert_eq!(t.platform_stop(l, b_n, (1 - c_side) as u32, 255), 0, "{}", t.issues());
    assert_eq!(on_sides(&t, l, b_n).len(), 2, "B serves both ways again after manual click");

    // stale one-way entry at a terminus: click off B's eastbound platform (leaving westbound in ones),
    // remove C so B becomes terminus lighting eastbound, then extend to C again -> B keeps lit eastbound (both ways)
    assert_eq!(t.platform_stop(l, b_n, c_side as u32, 255), 0, "{}", t.issues());
    assert_eq!(on_sides(&t, l, b_n), vec![1 - c_side], "B now serves westbound only");
    assert_eq!(t.take_stop(l, c_n), 0, "{}", t.issues());
    assert_eq!(on_sides(&t, l, b_n), vec![c_side], "B as terminus lights eastbound despite stale ones");
    assert_eq!(t.platform_stop(l, c_n, c_side as u32, 255), 0, "{}", t.issues());
    assert_eq!(on_sides(&t, l, b_n).len(), 2, "extending past B serves B both ways");
    assert!(on_sides(&t, l, b_n).contains(&c_side), "extending past B keeps lit eastbound, not stale westbound");

    // T-5244 Stage 3 / T-5263: even with Terminal upgrade at C, exact-mode line_platforms lights only stored exact stops
    // (1 platform for a single visit, never duplicating a stop number across an unused platform).
    assert_eq!(t.set_station_upgrade(&[c_n], crate::track::upgrades::TERMINAL, true), 0, "{}", t.issues());
    assert_eq!(on_sides(&t, l, c_n).len(), 1, "Terminal upgrade lights only stored exact stop platform");

    // one-way leg pair: clicking one leg on an exact line adds no implicit pick on the other leg,
    // while an explicit shift-click (one_way_stop) still adds the opposite-leg pick
    let (mut p, [p0, p1, n, s]) = super::oneleg_tests::pair(true, 40.0);
    let m = super::oneleg_tests::new_line(&mut p, &[p0, p1]);
    assert_eq!(p.set_line_exact(m, true), 0);
    assert_eq!(p.add_stop(m, n), 0, "{}", p.issues());
    assert!(stand_in_of(&p.w.net,m).is_empty(), "no implicit pick on the opposite leg");
    assert_eq!(p.one_way_stop(m, n), 0, "{}", p.issues());
    assert_eq!(stand_in_of(&p.w.net,m), &[(n, s)], "explicit shift-click adds the opposite-leg pick");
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
        let count = b.line_platforms(l2).chunks_exact(7).filter(|c| c[0] as u32 == s).count();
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
    assert_eq!(b.w.net.slot_ways(e4)[free_e], WAY_AB | WAY_BA, "unoccupied east slot opened both ways");
    assert!(!b.w.net.edge_recs[e4 as usize].recs()[free_e].set, "exact-opened slot stays automatic (D5)");
    assert_eq!(b.platform_stop(l2, sc, 0, key_w as u32), 0, "{}", b.issues());
    // Main corridor through interior station B opened unoccupied west slot both ways; one undo restores it
    let e_mid = b.w.net.anchor_of(sb).unwrap().0;
    assert_eq!(b.w.net.slot_ways(e_mid)[free_w], WAY_AB | WAY_BA, "unoccupied west slot opened both ways");
    assert_eq!(b.w.net.slot_ways(e_mid)[free_e], WAY_AB | WAY_BA, "unoccupied east slot stays open both ways");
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
    for (st, e, end) in [(a, ea, 0u8), (b, eb, 1u8)] {
        let mut sd = w.net.station_data(st).unwrap();
        sd.at = crate::track::net::PlatformsAt::from(vec![
            crate::track::net::PlatformAt::On { piece: e, key: 0, along: crate::track::net::Where::End(end), face: 0 },
            crate::track::net::PlatformAt::On { piece: e, key: 1, along: crate::track::net::Where::End(end), face: 0 },
        ]);
        w.apply(Op::Station { node: st, data: Some(sd) }).unwrap();
    }
    let rh = w.net.right_hand;
    for e in [ea, eb] {
        let mut d = w.net.edge_data(e).unwrap();
        d.tracks.set_slot_way(0, 3, rh);
        d.tracks.set_slot_way(1, 3, rh);
        w.apply(lay_piece(&w.net, e, d)).unwrap();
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
    assert_ne!(set_exact_back_stops(&mut t, l, &[b, s1, a]), 0, "simple line refuses asymmetric back stops");
    assert_eq!(t.set_line_exact(l, true), 0, "{}", t.issues());
    assert!(!t.line_exact_asymmetric(l));

    // Different stop count: out [A, N1, N2, B] (4), back [B, S1, A] (3)
    assert_eq!(set_exact_back_stops(&mut t, l, &[b, s1, a]), 0, "{}", t.issues());
    // T-6111: no track change without a crossover — construct any crossover auto-laid for the asymmetric return.
    if t.blueprint_cost() > 0.0 {
        assert_eq!(t.construct_all(), 0, "{}", t.issues());
    }
    assert!(t.line_exact_asymmetric(l));
    assert!(!t.line_broken(l));
    assert!(t.w.net.line_constructed(l));
    assert_eq!(t.line_stops(l), vec![a, n1, n2, b]);
    assert_eq!(t.line_back_run_stops(l), vec![b, s1, a]);
    assert!(t.line_back_stops(l).is_empty(), "asymmetric line uses back_run_stops, not parallel back_stops");

    let visits: Vec<(u32, i32, u32, u32)> = t.line_visits(l).chunks_exact(7).map(|c| (c[0] as u32, c[1] as i32, c[2] as u32, c[3] as u32)).collect();
    assert_eq!(visits, vec![(0, 0, a, 1), (0, 1, n1, 1), (0, 2, n2, 1), (0, 3, b, 1), (1, -1, b, 1), (1, -1, s1, 1), (1, -1, a, 1)]);

    let span = t.line_span(l);
    assert_eq!(span.len(), crate::track::params::PERIOD_HOURS.len() * (4 + 3), "span carries n0 + n1 per period");
    assert!(span.iter().all(|&v| v > 0.0), "all stops served on both runs: {span:?}");

    // T-5249: removing return-only station S1 succeeds and drops S1 from the return run; undo restores it.
    let before_rm = t.save();
    assert_eq!(t.remove_station(s1), 0, "removing return-only station succeeds: {}", t.issue_kinds());
    t.settle_owed();
    assert_eq!(t.line_stops(l), vec![a, n1, n2, b]);
    assert_eq!(t.line_back_run_stops(l), vec![b, a]);
    assert!(!t.line_broken(l));
    assert_eq!(t.undo(), 0);
    assert_eq!(t.save(), before_rm, "undo restores return-only station and asymmetric back run");

    // Save / load round-trip preserves exact asymmetric runs
    let bytes = t.save();
    let mut loaded = api();
    assert!(loaded.load(&bytes));
    assert!(loaded.line_exact(l) && loaded.line_exact_asymmetric(l));
    assert_eq!(loaded.line_stops(l), vec![a, n1, n2, b]);
    assert_eq!(loaded.line_back_run_stops(l), vec![b, s1, a]);
    assert_eq!(loaded.line_visits(l), t.line_visits(l));

    // Copy preserves both runs
    let copy = t.new_line_id();
    assert_eq!(t.copy_line(l, copy, "Asym copy".into()), 0, "{}", t.issues());
    assert!(t.line_exact(copy) && t.line_exact_asymmetric(copy));
    assert_eq!(t.line_back_run_stops(copy), vec![b, s1, a]);

    // T-5416 Q2: switching back to simple makes all stops Auto and keeps the asymmetric return; undo restores exact + Pinned.
    assert_eq!(t.set_line_exact(l, false), 0, "{}", t.issues());
    assert!(!t.line_exact(l));
    assert!(t.w.net.line_runs(l).iter().flatten().all(|s| !s.is_pinned()));
    assert_eq!(t.line_back_run_stops(l), vec![b, s1, a]);
    assert_eq!(t.undo(), 0, "{}", t.issues());
    assert!(t.line_exact(l) && t.line_exact_asymmetric(l));
    let runs = t.w.net.line_runs(l);
    assert!((0..2).all(|r| (0..runs[r].len()).all(|i| runs[r][i].is_pinned() == !crate::track::runs::departing(runs, r, i))));
    assert_eq!(t.line_back_run_stops(l), vec![b, s1, a]);

    // Same count (4 vs 4), completely different intermediate stations: out [A, N1, N2, B], back [B, S2, S1, A]
    assert_eq!(set_exact_runs(&mut t, l, &[a, n1, n2, b], &[b, s2, s1, a]), 0, "{}", t.issues());
    assert!(t.line_exact_asymmetric(l));
    assert_eq!(t.line_back_run_stops(l), vec![b, s2, s1, a]);
    let visits4: Vec<(u32, i32, u32)> = t.line_visits(l).chunks_exact(7).map(|c| (c[0] as u32, c[1] as i32, c[2] as u32)).collect();
    assert!(visits4.iter().filter(|v| v.0 == 1).all(|v| v.1 == -1), "same-count asymmetric back visits have place -1");

    // Same stations in non-reversed order: out [A, N1, N2, B], back [B, N1, N2, A] (no common order!)
    // (reachable via reversals at N1/N2 or direct loop)
    assert_eq!(set_exact_runs(&mut t, l, &[a, n1, n2, b], &[b, n1, n2, a]), 0, "{}", t.issues());
    assert!(t.line_exact_asymmetric(l), "non-reversed same stations share no common order");
    assert_eq!(t.line_back_run_stops(l), vec![b, n1, n2, a]);
}

/// T-4897: running rail lines of a `track::Network` + `track::Service` packed for `DemandApi::set_network`
/// (`set_span`, `set_back_stops`). Symmetric lines pack as one line; an asymmetric exact line (`LineSvc::asymmetric`,
/// whose two runs share no common stop order) packs as two one-way lines (dir 1 marked `SPAN_PASS`) so demand counts
/// trips on both runs.
#[cfg(feature = "demand")]
#[derive(Clone, Debug, Default)]
struct PackedTrack {
    st_xy: Vec<f32>,
    st_nodes: Vec<u32>,
    line_n: Vec<u32>,
    stops: Vec<u32>,
    back: Vec<u32>,
    times: Vec<f32>,
    tph: Vec<f32>,
    cars: Vec<f32>,
    span: Vec<f32>,
    /// Per packed demand line: `(track_line_id, kind)` where 0 = symmetric, 1 = asymmetric run 0, 2 = asymmetric run 1.
    owners: Vec<(u32, u8)>,
}

/// Pack running rail lines of `(net, svc)` for `DemandApi`.
#[cfg(feature = "demand")]
fn pack_track_for_demand(net: &crate::track::net::Network, svc: &crate::track::service::Service) -> PackedTrack {
    use crate::demand::network::PERIODS;
    use crate::track::span::{line_span, SPAN_PASS};
    let slot = net.period_slot();
    let mut node_st: std::collections::HashMap<u32, u32> = std::collections::HashMap::new();
    let mut out = PackedTrack::default();
    let mut back_raw: Vec<u32> = vec![];
    let mut any_back = false;
    // Per packed demand line: (n, span_per_period: Vec<Vec<f32>> of length PERIODS, each 2*n).
    let mut line_spans: Vec<(usize, Vec<Vec<f32>>)> = vec![];
    let mut st_idx = |node: u32, st_xy: &mut Vec<f32>, st_nodes: &mut Vec<u32>| -> u32 {
        *node_st.entry(node).or_insert_with(|| {
            let idx = st_nodes.len() as u32;
            st_nodes.push(node);
            st_xy.push(net.node_x[node as usize] as f32);
            st_xy.push(net.node_y[node as usize] as f32);
            idx
        })
    };
    for l in 0..svc.lines.len() {
        let ls = &svc.lines[l];
        if !ls.running || ls.is_bus() || ls.ferry || !net.line_ok(l as u32) || ls.stops.len() < 2 {
            continue;
        }
        let raw_span = svc.lattice(net, l).map(|lat| line_span(ls, &lat, &svc.moves_of(l)));
        let dtph = svc.demand_tph(net, l);
        let cars = ls.cars as f32;
        if ls.asymmetric {
            for r in 0..2usize {
                let nr = ls.run_stop_count(r);
                if nr < 2 {
                    continue;
                }
                let run_nodes: Vec<u32> = (0..nr).filter_map(|k| ls.stop_node(r, k)).collect();
                if run_nodes.len() != nr {
                    continue;
                }
                for &s in &run_nodes {
                    let idx = st_idx(s, &mut out.st_xy, &mut out.st_nodes);
                    out.stops.push(idx);
                    back_raw.push(idx);
                }
                let mut t = vec![0.0f32; 2 * PERIODS * nr];
                for q in 0..PERIODS {
                    let p = &ls.runs[r].prof[slot[q]];
                    for j in 0..nr.min(p.arr.len()).saturating_sub(1) {
                        let dwell = if j == 0 { 0.0 } else { p.dep[j] - p.arr[j] };
                        t[q * nr + j] = (p.arr[j + 1] - p.dep[j] + dwell) as f32;
                    }
                }
                out.times.extend(t);
                out.tph.extend(dtph);
                out.cars.push(cars);
                out.line_n.push(nr as u32);
                out.owners.push((l as u32, (r + 1) as u8));
                let mut per_q = Vec::with_capacity(PERIODS);
                for q in 0..PERIODS {
                    let mut row = vec![SPAN_PASS; 2 * nr];
                    for k in 0..nr {
                        row[k] = raw_span.as_ref().map_or(1.0, |sp| sp[ls.span_slot(q, r, k)]);
                    }
                    per_q.push(row);
                }
                line_spans.push((nr, per_q));
            }
            continue;
        }
        let n = ls.stops.len();
        let fwd_nodes: Vec<u32> = (0..n).map(|k| ls.stop_node(0, k).unwrap_or(ls.stops[k])).collect();
        let back_nodes: Vec<u32> = if !ls.one_way && ls.runs[1].stop_idx.len() == n {
            (0..n).rev().map(|k| ls.stop_node(1, k).unwrap_or(ls.stops[n - 1 - k])).collect()
        } else {
            fwd_nodes.clone()
        };
        if back_nodes != fwd_nodes {
            any_back = true;
        }
        for (&fs, &bs) in fwd_nodes.iter().zip(&back_nodes) {
            let fi = st_idx(fs, &mut out.st_xy, &mut out.st_nodes);
            let bi = st_idx(bs, &mut out.st_xy, &mut out.st_nodes);
            out.stops.push(fi);
            back_raw.push(bi);
        }
        let mut t = vec![0.0f32; 2 * PERIODS * n];
        let wrap = ls.kind == crate::track::net::LoopKind::Circle;
        let wrap_s = (net.line_dwell[l] as f32).max(1.0);
        for r in 0..2 {
            for q in 0..PERIODS {
                let p = &ls.runs[r].prof[slot[q]];
                for j in 0..n.min(p.arr.len()).saturating_sub(1) {
                    let dwell = if j == 0 { 0.0 } else { p.dep[j] - p.arr[j] };
                    let k = if r == 0 { j } else { n - 1 - j };
                    t[(r * PERIODS + q) * n + k] = (p.arr[j + 1] - p.dep[j] + dwell) as f32;
                }
                if wrap {
                    t[q * n + n - 1] = wrap_s;
                    t[(PERIODS + q) * n] = wrap_s;
                }
            }
        }
        out.times.extend(t);
        out.tph.extend(dtph);
        out.cars.push(cars);
        out.line_n.push(n as u32);
        out.owners.push((l as u32, 0));
        let mut per_q = Vec::with_capacity(PERIODS);
        for q in 0..PERIODS {
            let mut row = vec![1.0f32; 2 * n];
            if let Some(sp) = &raw_span {
                for r in 0..2 {
                    for k in 0..n {
                        row[r * n + k] = sp[ls.span_slot(q, r, k)];
                    }
                }
            }
            per_q.push(row);
        }
        line_spans.push((n, per_q));
    }
    if any_back {
        out.back = back_raw;
    }
    let total_stops = out.stops.len();
    let mut flat_span = Vec::with_capacity(PERIODS * 2 * total_stops);
    for q in 0..PERIODS {
        for (_, per_q) in &line_spans {
            flat_span.extend_from_slice(&per_q[q]);
        }
    }
    if flat_span.iter().any(|&v| v != 1.0) {
        out.span = flat_span;
    }
    out
}

/// T-4897: an asymmetric exact line packs for demand as two one-way lines (dir 1 marked `SPAN_PASS`) so trips are
/// counted on both the outward route and the return route, while a symmetric exact line packs as one line.
#[cfg(feature = "demand")]
#[test]
fn t4897_asymmetric_exact_line_packs_as_two_one_way_lines_for_demand() {
    use crate::demand::api::DemandApi;
    use crate::demand::network::PERIODS;
    use crate::demand::pack::{write, City};
    use crate::track::span::SPAN_PASS;

    let (mut t, [a, n1, n2, s1, _s2, b]) = diamond();
    let l = t.new_line_id();
    assert_eq!(t.set_line_with_trains(l, &[a, n1, n2, b], 10, 8, 6, 30.0, 180.0, 6, 0xff0000, "Asym".into()), 0, "{}", t.issues());
    assert_eq!(t.set_line_exact(l, true), 0, "{}", t.issues());
    if t.blueprint_cost() > 0.0 {
        assert_eq!(t.construct_all(), 0, "{}", t.issues());
    }

    // While symmetric: packs as ONE line, identical to simple
    let sym = pack_track_for_demand(&t.w.net, &t.w.svc);
    assert_eq!(sym.owners, vec![(l, 0)], "symmetric exact line packs as one line");
    assert_eq!(sym.line_n, vec![4]);
    assert!(sym.back.is_empty());

    // Switch to asymmetric: out [A, N1, N2, B] (4 stops), back [B, S1, A] (3 stops)
    assert_eq!(set_exact_back_stops(&mut t, l, &[b, s1, a]), 0, "{}", t.issues());
    if t.blueprint_cost() > 0.0 {
        assert_eq!(t.construct_all(), 0, "{}", t.issues());
    }
    assert!(t.line_exact_asymmetric(l));

    let packed = pack_track_for_demand(&t.w.net, &t.w.svc);
    assert_eq!(packed.owners, vec![(l, 1), (l, 2)], "asymmetric exact line packs as two one-way lines");
    assert_eq!(packed.line_n, vec![4, 3]);
    assert_eq!(packed.stops.len(), 7);
    assert_eq!(packed.tph.len(), 2 * PERIODS);
    assert_eq!(packed.cars.len(), 2);
    assert!(packed.back.is_empty(), "asymmetric lines pack as two one-way lines, not back_stops");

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

#[test]
fn t4897_track_edits_with_exact_and_simple_stop_points() {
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
        // Add turnback crossovers for both pairs (1 <-> 2 and 0 <-> 3) near A and C so a simple line can reroute onto either eastbound track.
        if !exact {
            let y_of = |s: u8| (4.0 - 1.0 - 2.0 * s as f64) * 2.0;
            for (sa_s, sb_s, x1, x2) in [(1u8, 2u8, 800.0, 1000.0), (0, 3, 1100.0, 1300.0), (2, 1, 3000.0, 3200.0), (3, 0, 2700.0, 2900.0)] {
                let (ya, yb) = (y_of(sa_s), y_of(sb_s));
                let e_mid = b.w.net.anchor_of(sb).unwrap().0;
                b.set_route_join(&[x1, ya, x2, yb]);
                assert_eq!(b.add_route(&[2.0, e_mid as f64, x1, ya, 0.0, 2.0, e_mid as f64, x2, yb, 0.0], &[], 1, false), 0, "{}", b.issues());
            }
            b.set_route_join(&[]);
        }
        let e_mid = b.w.net.anchor_of(sb).unwrap().0;
        let east_slots: Vec<u8> = b.w.net.slot_ways(e_mid).iter().enumerate().filter(|(_, &w)| w & WAY_AB != 0).map(|(s, _)| s as u8).collect();
        assert_eq!(east_slots.len(), 2);
        let l = b.new_line_id();
        assert_eq!(b.set_line_with_trains(l, &[sa, sb, sc], 6, 4, 2, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", b.issues());
        let e_mid = b.w.net.anchor_of(sb).unwrap().0;
        let picked_place = plat_of(&b.w.net,l).iter().find(|x| x.0 == sb && x.1 == 0).expect("stored eastbound pick at B").2;
        let picked_slot = b.w.net.edge_recs[e_mid as usize].slot_of(picked_place).unwrap();
        if exact {
            assert_eq!(b.set_line_exact(l, true), 0, "{}", b.issues());
        }
        (b, l, sb, e_mid, picked_slot)
    };

    // 1. T-5417: Flipping the exact line's picked track succeeds and reports Broken (undo restores exact state)
    let (mut ex, l, _sb, e_mid, picked_slot) = make_quad(true);
    let before = ex.save();
    assert_eq!(ex.set_tracks_way(&[e_mid], &[picked_slot], &[2]), 0, "flipping exact line's track succeeds: {}", ex.issues());
    assert!(ex.line_broken(l), "exact line broken when its pinned track flips");
    assert_eq!(ex.edit_impact(), vec![l as f64, 1.0, 0.0], "reports Broken");
    assert_eq!(ex.undo(), 0);
    assert_eq!(ex.save(), before, "state restored after undo");

    // 2. T-5417: Deleting the exact line's picked mid-line track succeeds and reports Broken
    let before_d = ex.save();
    assert_eq!(ex.delete_tracks(&[e_mid], &[picked_slot]), 0, "deleting exact line's mid-line track succeeds: {}", ex.issues());
    assert!(ex.line_broken(l));
    assert_eq!(ex.edit_impact(), vec![l as f64, 1.0, 0.0], "reports Broken");
    assert_eq!(ex.undo(), 0);
    assert_eq!(ex.save(), before_d, "state restored after undo");

    // 3. Making an unused track two-way and deleting an unused track both SUCCEED without moving `l`'s stop points
    let used_keys: Vec<u8> = plat_of(&ex.w.net,l).iter().map(|x| x.2).collect();
    let unused_slot = ex.w.net.edge_recs[e_mid as usize]
        .recs()
        .iter()
        .enumerate()
        .find(|(_, r)| !used_keys.contains(&r.key))
        .expect("unused slot")
        .0 as u8;
    let plats_before = plat_of(&ex.w.net,l).to_vec();
    assert_eq!(ex.set_tracks_way(&[e_mid], &[unused_slot], &[3]), 0, "editing unrelated track way succeeds: {}", ex.issues());
    assert_eq!(plat_of(&ex.w.net,l), plats_before.as_slice(), "exact line's stored stop points unchanged");
    assert_eq!(ex.delete_tracks(&[e_mid], &[unused_slot]), 0, "deleting unrelated track succeeds: {}", ex.issues());
    assert!(!ex.line_broken(l));
    assert_eq!(plat_of(&ex.w.net,l), plats_before.as_slice(), "exact line's stored stop points still unchanged");

    // Contrast: on a simple line, flipping its track moves it onto the other eastbound track instead of refusing
    let (mut sm, ls, _, e_mid_s, slot_s) = make_quad(false);
    assert_eq!(sm.set_tracks_way(&[e_mid_s], &[slot_s], &[2]), 0, "simple line reroutes to other eastbound track: {}", sm.issues());
    assert!(!sm.line_broken(ls));

    // 4. Split one-way legs with stored stand-in pick (N -> S).
    let (mut pe, [e0, e1, n, s]) = super::oneleg_tests::pair(true, 40.0);
    let me = super::oneleg_tests::new_line(&mut pe, &[e0, n, e1]);
    assert_eq!(stand_in_of(&pe.w.net,me), &[(n, s)], "stand-in pick stored");
    assert_eq!(pe.set_line_exact(me, true), 0, "{}", pe.issues());
    let s_edge = pe.w.net.anchor_of(s).map(|a| a.0).unwrap_or_else(|| pe.w.net.node_ports[s as usize].end[0] >> 1);
    let cur_way = pe.edge_way(s_edge);
    let flip_way = if cur_way == 1 { 2 } else { 1 };
    let before_s = pe.save();
    assert_eq!(pe.set_edge_oneway(s_edge, flip_way), 0, "T-5417: flipping stand-in leg succeeds and reports Broken: {}", pe.issues());
    assert!(pe.line_broken(me));
    assert_eq!(pe.edit_impact(), vec![me as f64, 1.0, 0.0]);
    assert_eq!(pe.undo(), 0);
    assert_eq!(pe.save(), before_s);
    // T-5249: removing stand-in station succeeds on exact line, dropping the pick cleanly with undo intact.
    assert_eq!(pe.remove_station(s), 0, "removing stand-in station succeeds on exact line: {}", pe.issue_kinds());
    assert!(stand_in_of(&pe.w.net,me).is_empty(), "stand-in pick dropped");
    assert!(!pe.line_broken(me));
    assert_eq!(pe.undo(), 0);
    assert_eq!(pe.save(), before_s, "undo restores stand-in station and pick");

    let (mut ps, [e0s, e1s, ns, ss]) = super::oneleg_tests::pair(true, 40.0);
    let ms = super::oneleg_tests::new_line(&mut ps, &[e0s, ns, e1s]);
    assert_eq!(stand_in_of(&ps.w.net,ms), &[(ns, ss)]);
    assert_eq!(ps.remove_station(ss), 0, "simple line drops stand-in pick when station removed: {}", ps.issues());
    assert!(stand_in_of(&ps.w.net,ms).is_empty());

    // 5. T-5249: 2-track station switched to 1-track succeeds on both exact and simple lines, with undo intact.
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
        t.settle_owed();
        let kept_side = ones_at(&t.w.net,l).iter().find(|x| x.0 == m).unwrap_or_else(|| panic!("one-way stop on M: exact={exact} ones={:?} runs={:?} path_len={}", ones_at(&t.w.net,l), t.w.net.line_runs(l), t.w.net.line_path(l).len())).1;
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
        assert_eq!(t.construct_all(), 0, "{}", t.issues());
        assert_eq!(t.set_line_exact(l, true), 0, "{}", t.issues());
        assert_eq!(set_exact_back_stops(&mut t, l, &[b, m, a]), 0, "{}", t.issues());
        let before = t.save();
        // Keep eastbound platform at M (remove westbound): forward keeps M, return drops M -> [B, A].
        assert_eq!(t.set_station_way(m, 0.0), 0, "{}", t.issue_kinds());
        assert_eq!(t.line_stops(l), vec![a, m, c, b]);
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
                k += PICTURE_ROW + nl;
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
    //    (J - M is shorter than a shunt's reach, so [A, B] cannot reverse right past J either: T-5543.)
    {
        let mut w = world();
        let a = node(&mut w, 0.0, 0.0, 0);
        let j = node(&mut w, 1500.0, 0.0, 0);
        let b = node(&mut w, 0.0, 1200.0, 0);
        let m = node(&mut w, 1700.0, 0.0, 0);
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
            crate::track::net::PlatformAt::On { piece: ejm, key: 0, along: crate::track::net::Where::End(1), face: 0 },
            crate::track::net::PlatformAt::On { piece: ejm, key: 1, along: crate::track::net::Where::End(1), face: 0 },
        ]);
        w.apply(Op::Station { node: m, data: Some(sm) }).unwrap();
        let rh = w.net.right_hand;
        let mut djm = w.net.edge_data(ejm).unwrap();
        djm.tracks.set_slot_way(0, 2, rh);
        djm.tracks.set_slot_way(1, 3, rh);
        w.apply(lay_piece(&w.net, ejm, djm)).unwrap();
        let mut dmc = w.net.edge_data(emc).unwrap();
        dmc.tracks.set_slot_way(0, 1, rh);
        dmc.tracks.set_slot_way(1, 1, rh);
        w.apply(lay_piece(&w.net, emc, dmc)).unwrap();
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
    assert_eq!(set_exact_back_stops(&mut t, l, &[b, s2, s1, a]), 0, "{}", t.issues());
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
    assert_eq!(t.built_branch(&[2.0, e_fwd as f64, 3500.0, 1200.0, 0.0, 0.0, 0.0, 4500.0, 2200.0, 0.0], false), 0, "branch off fwd-only edge: {}", t.issues());
    t.settle_owed();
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
    assert_eq!(t.built_branch(&[2.0, e_back as f64, 3500.0, -1200.0, 0.0, 0.0, 0.0, 4500.0, -2200.0, 0.0], false), 0, "branch off back-only edge: {}", t.issues());
    t.settle_owed();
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
    t.settle_owed();
    assert!(!t.line_broken(l), "line unbroken after placing anchor on back-only edge");
    assert!(t.line_exact_asymmetric(l));
    assert_eq!(t.line_back_run_stops(l), vec![b, s2, s1, a]);
    let mid_s = (0..t.w.net.node_count() as u32)
        .find(|&n| t.w.net.node_ok(n) && t.w.net.is_station(n) && t.w.net.station_name(n) == "MidS")
        .expect("MidS anchor");
    assert_eq!(t.remove_station(mid_s), 0, "removing anchor on back-only edge: {}", t.issues());
    t.settle_owed();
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
    assert_eq!(set_exact_back_stops(&mut c, lc, &[sc, sa]), 0, "{}", c.issues());
    assert!(c.line_exact_asymmetric(lc));

    // Branch off bare track at x=1200 (between A and B, outside both station boxes)
    let edge_near = |api: &TrackApi, x: f64| {
        let net = &api.w.net;
        (0..net.edge_count() as u32).filter(|&e| net.edge_ok(e)).min_by(|&p, &q| net.project(p, x, 0.0).1.total_cmp(&net.project(q, x, 0.0).1)).unwrap()
    };
    let e_cor = edge_near(&c, 1200.0);
    let c_before = c.save();
    assert_eq!(c.add_route(&[2.0, e_cor as f64, 1200.0, 0.0, 0.0, 0.0, 0.0, 1800.0, 1000.0, 0.0], &[], 2, false), 0, "branch on shared corridor: {}", c.issues());
    c.settle_owed();
    assert!(!c.line_broken(lc), "shared-corridor exact line unbroken after branch");
    assert!(c.line_exact_asymmetric(lc));
    assert_eq!(c.line_back_run_stops(lc), vec![sc, sa]);
    let c_after_branch = c.save();
    assert_eq!(c.undo(), 0, "{}", c.issues());
    assert_eq!(c.save(), c_before, "undo branch restores exact bytes");
    assert_eq!(c.redo(), 0, "{}", c.issues());
    assert_eq!(c.save(), c_after_branch, "redo branch restores exact bytes");

    // Crossover outside station box at x=2800 (between B and C)
    let e_right = edge_near(&c, 2800.0);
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
/// An exact line with an unreachable pinned platform must never block a track split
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

    let eastbound = |api: &TrackApi, line, station| {
        let place = plat_of(&api.w.net, line).iter().find(|x| x.0 == station && x.1 == 0).expect("eastbound platform").2;
        let edge = api.w.net.anchor_of(station).unwrap().0;
        let slot = api.w.net.edge_recs[edge as usize].slot_of(place).unwrap();
        (edge, slot)
    };
    let (host, slot) = eastbound(&t, l1, b1);
    assert_eq!(t.set_tracks_way(&[host], &[slot], &[2]), 0, "{}", t.issues());
    assert!(t.line_broken(l1));

    // 1. Placing a crossover on Corridor 2 (between B2 and C2) MUST succeed despite l1's stale stop points.
    let edge_near = |api: &TrackApi, x: f64, y: f64| {
        let net = &api.w.net;
        (0..net.edge_count() as u32).filter(|&e| net.edge_ok(e)).min_by(|&p, &q| net.project(p, x, y).1.total_cmp(&net.project(q, x, y).1)).unwrap()
    };
    let e2_cor = edge_near(&t, 2800.0, 2000.0);
    let s_xo2 = t.w.net.project(e2_cor, 2800.0, 2000.0).0;
    let plan2 = t.plan_crossover(e2_cor, [s_xo2 - 40.0, s_xo2 + 40.0], [0, 1], 3, false).expect("crossover planned on corridor 2");
    assert_eq!(t.run(Op::Batch(plan2.ops)), 0, "crossover on unrelated corridor must not be blocked by l1: {}", t.issues());
    assert!(!t.line_broken(l2));

    // 2. Branching off bare track on Corridor 2 (between A2 and B2) MUST also succeed.
    let e2_left = edge_near(&t, 1200.0, 2000.0);
    assert_eq!(
        t.add_route(&[2.0, e2_left as f64, 1200.0, 2000.0, 0.0, 0.0, 0.0, 1200.0, 2800.0, 0.0], &[], 2, false),
        0,
        "branch on unrelated corridor must not be blocked by l1: {}",
        t.issues()
    );

    // 3. Even on Corridor 1 itself, placing a crossover on bare track (between B1 and C1) succeeds:
    // pre-existing stale entries on l1 are not blamed on this edit.
    let e1_cor = edge_near(&t, 2800.0, 0.0);
    let s_xo1 = t.w.net.project(e1_cor, 2800.0, 0.0).0;
    let plan1 = t.plan_crossover(e1_cor, [s_xo1 - 40.0, s_xo1 + 40.0], [0, 1], 3, false).expect("crossover planned on corridor 1");
    assert_eq!(t.run(Op::Batch(plan1.ops)), 0, "bare-track crossover on l1 must not be blocked by pre-existing stale plat: {}", t.issues());

    assert!(t.line_broken(l1));
    // Direction changes stop at junctions, so restore the original track across both crossover splits.
    assert_eq!(t.set_tracks_way(&plan1.halves, &[slot; 3], &[1; 3]), 0, "{}", t.issues());
    assert!(!t.line_broken(l1));

    // 4. T-5417: Flipping l2's active track at B2 succeeds and reports Broken for l2 (not l1).
    let (e2_b2, picked_slot2) = eastbound(&t, l2, b2);
    let before_refuse = t.save();
    assert_eq!(t.set_tracks_way(&[e2_b2], &[picked_slot2], &[2]), 0, "{}", t.issues());
    assert!(t.line_broken(l2));
    assert_eq!(t.edit_impact(), vec![l2 as f64, 1.0, 0.0]);
    assert_eq!(t.undo(), 0);
    assert_eq!(t.save(), before_refuse, "state restored after undo");

    // 5. T-5417: Flipping l1's valid active platform track at B1 succeeds and reports Broken for l1.
    let (e1_b1, picked_slot1) = eastbound(&t, l1, b1);
    let before_refuse1 = t.save();
    assert_eq!(t.set_tracks_way(&[e1_b1], &[picked_slot1], &[2]), 0, "{}", t.issues());
    assert!(t.line_broken(l1));
    assert_eq!(t.edit_impact(), vec![l1 as f64, 1.0, 0.0]);
    assert_eq!(t.undo(), 0);
    assert_eq!(t.save(), before_refuse1, "state restored after undo");
}

/// T-5244 Stage 2: `LXS2` save chunk after `LPF2` round-trips `exact_stops` byte-for-byte, legacy `LXS1`-only saves
/// derive `exact_stops` once on load (`keep_exact_stops`), and malformed `LXS2` entries count as unread.
#[test]
fn t5244_stage2_lxs2_roundtrip_legacy_derivation_and_malformed() {
    use super::draw::TEMPLATE_SIDE;
    use crate::track::net::{RunStop, EXACT_ONLY};

    let mut t = api();
    t.set_cash(1e9);
    assert_eq!(t.add_route(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 3000.0, 0.0, 0.0], &[], 4, false), 0, "{}", t.issues());
    let e = (0..t.w.net.edge_count() as u32).find(|&e| t.w.net.edge_ok(e)).unwrap();
    for (x, name) in [(500.0, "A"), (1500.0, "B"), (2500.0, "C")] {
        assert_eq!(t.add_station_as(3, e, x, 0.0, 120, name.into(), TEMPLATE_SIDE, 4, x, 0.0), 0, "{}", t.issues());
    }
    let st = |api: &TrackApi, name: &str| {
        (0..api.w.net.node_count() as u32)
            .find(|&n| api.w.net.node_ok(n) && api.w.net.is_station(n) && api.w.net.station_name(n) == name)
            .unwrap()
    };
    let (a, b, c) = (st(&t, "A"), st(&t, "B"), st(&t, "C"));
    let l = t.new_line_id();
    assert_eq!(t.set_line_with_trains(l, &[a, b, c], 6, 4, 2, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", t.issues());

    // Non-exact line writes LRS1 (with Auto stops) and no legacy LXS2 block.
    assert!(!t.save().windows(4).any(|w| w == b"LXS2"), "non-exact line writes no LXS2");
    assert!(t.save().windows(4).any(|w| w == b"LRS1"), "rail line writes LRS1");

    // Switching to exact pins runs and writes LRS1 (and no LPF2).
    assert_eq!(t.set_line_exact(l, true), 0, "{}", t.issues());
    let expected = t.w.net.line_runs(l).clone();
    assert_eq!(expected[0].len(), 3, "run 0 has 3 exact stops");
    assert_eq!(expected[1].len(), 3, "run 1 has 3 exact stops");
    assert!(expected[0][0].same_plat(&expected[1][2]) && !expected[0][0].is_pinned() && expected[1][2].is_pinned(), "start terminus shared (pin stored on arriving copy)");
    assert!(expected[0][2].same_plat(&expected[1][0]) && expected[0][2].is_pinned() && !expected[1][0].is_pinned(), "end terminus shared (pin stored on arriving copy)");

    let bytes = t.save();
    assert!(!bytes.windows(4).any(|w| w == b"LPF2"), "LPF2 not written");
    assert!(bytes.windows(4).any(|w| w == b"LRS1"), "LRS1 written");

    let mut reloaded = api();
    assert!(reloaded.load(&bytes));
    assert_eq!(TrackApi::save_unread(&bytes), 0, "0 unread on valid LRS1 save");
    assert_eq!(reloaded.w.net.line_runs(l), &expected, "runs preserved on reload");
    assert_eq!(reloaded.save(), bytes, "LRS1 round-trips byte-for-byte");

    // Legacy LXS1-only save (LRS1 stripped) derives runs once on load via migrate_runs.
    let legacy = older_save(&mut t);
    assert!(legacy.windows(4).any(|w| w == b"LXS1") && !legacy.windows(4).any(|w| w == b"LRS1"));
    let mut from_legacy = api();
    assert!(from_legacy.load(&legacy));
    assert!(from_legacy.line_exact(l));
    assert_eq!(from_legacy.w.net.line_runs(l), &expected, "LXS1-only save derives runs on load");
    assert_eq!(from_legacy.save(), bytes, "re-encodes identically to LRS1");

    // Malformed legacy LXS2 entries are counted as unread without corrupting valid lines.
    // (LXS2 is read before the eases of the line's turnback crossovers, LTE2)
    let mut bad = legacy[..legacy.windows(4).rposition(|w| w == b"LTE2").unwrap_or(legacy.len())].to_vec();
    bad.extend_from_slice(b"LXS2");
    bad.push(1); // 1 line entry
    bad.push(l as u8); // valid line 0
    bad.push(3); // 3 entries in run 0: 1 valid, 2 malformed (bad side 3, bad slot 99)
    // valid entry (a, EXACT_ONLY, 255)
    bad.push(a as u8);
    bad.push(EXACT_ONLY);
    bad.extend_from_slice(&[255, 1]); // varint 255 = 0xff, 0x01
    // bad side = 3
    bad.push(b as u8);
    bad.push(3);
    bad.extend_from_slice(&[255, 1]);
    // bad slot = 99
    bad.push(c as u8);
    bad.push(0);
    bad.push(99);
    bad.push(0); // 0 entries in run 1
    let (net, unread) = save::decode_read(&bad).expect("malformed LXS2 decodes with unread count");
    assert_eq!(unread, 2, "two malformed LXS2 entries counted unread");
    assert_eq!(net.line_runs(l)[0], vec![RunStop::pinned(a, EXACT_ONLY, None)]);
}

/// T-5244 Stage 2: `Op::Line` undo/redo restores `exact_stops` for free.
#[test]
fn t5244_stage2_strict_exact_aim_and_undo() {
    use super::draw::TEMPLATE_SIDE;

    let mut t = api();
    t.set_cash(1e9);
    assert_eq!(t.add_route(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 3000.0, 0.0, 0.0], &[], 4, false), 0, "{}", t.issues());
    let e = (0..t.w.net.edge_count() as u32).find(|&e| t.w.net.edge_ok(e)).unwrap();
    for (x, name) in [(500.0, "A"), (1500.0, "B"), (2500.0, "C")] {
        assert_eq!(t.add_station_as(3, e, x, 0.0, 120, name.into(), TEMPLATE_SIDE, 4, x, 0.0), 0, "{}", t.issues());
    }
    let st = |api: &TrackApi, name: &str| {
        (0..api.w.net.node_count() as u32)
            .find(|&n| api.w.net.node_ok(n) && api.w.net.is_station(n) && api.w.net.station_name(n) == name)
            .unwrap()
    };
    let (a, b, c) = (st(&t, "A"), st(&t, "B"), st(&t, "C"));
    let l = t.new_line_id();
    assert_eq!(t.set_line_with_trains(l, &[a, b, c], 6, 4, 2, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", t.issues());
    assert_eq!(t.set_line_exact(l, true), 0, "{}", t.issues());

    let orig = t.w.net.line_runs(l).clone();

    // Op::Line undo/redo carries exact_stops for free, and plat_ops never rewrites an exact line's plats.
    let mut d = t.w.net.line_data(l).unwrap();
    d.runs[0].remove(1);
    d.runs[1].remove(1);
    assert!(crate::track::net::CycleInput::on_track(&t.w.net, l, &mut d), "cycle on track");
    assert_eq!(t.run(Op::Line { id: l, data: Some(d) }), 0, "{}", t.issues());
    assert_eq!(t.w.net.line_stops(l), &[a, c], "d.stops synced to exact_stops[0]");
    assert_eq!(t.w.net.line_runs(l)[0].len(), 2);
    assert_eq!(t.undo(), 0, "{}", t.issues());
    assert_eq!(t.w.net.line_runs(l), &orig, "undo restores exact_stops");
    assert_eq!(t.redo(), 0, "{}", t.issues());
    assert_eq!(t.w.net.line_stops(l), &[a, c], "redo restores edited exact_stops");
}

/// T-5244 Stage 2: single no-duplicate-platform funnel (`run_line_turnbacks_inner`) refuses duplicate same-platform
/// stops unless `allow_dup` is true, while allowing same-station different-platform stops and shared termini.
#[test]
fn t5244_stage2_no_duplicate_platform_funnel() {
    use crate::track::net::{exact_stops_has_new_dup, RunStop};
    use crate::track::tests::{edge, node, station, terminals_at_dead_ends, world};

    let mut w = world();
    let na = node(&mut w, 0.0, 0.0, 0);
    let nb = node(&mut w, 1000.0, 0.0, 0);
    let nc = node(&mut w, 2000.0, 0.0, 0);
    edge(&mut w, na, nb, &[], 0).unwrap();
    edge(&mut w, nb, nc, &[], 0).unwrap();
    for s in [na, nb, nc] {
        station(&mut w, s, 200);
    }
    terminals_at_dead_ends(&mut w);
    let mut a = api();
    a.set_cash(1e9);
    a.w = w;
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &[na, nb, nc], 6, 4, 2, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
    assert_eq!(a.set_line_exact(l, true), 0, "{}", a.issues());

    let base = a.w.net.line_runs(l).clone();
    assert!(!exact_stops_has_new_dup(&a.w.net, &[vec![], vec![]], &base), "normal 2-way line with shared termini + opposite interior sides is valid");

    // Duplicate same platform within run 0 (e.g. double Kaubamaja) is refused by default, allowed with allow_dup=true.
    let mut dup_r0 = base.clone();
    dup_r0[0].insert(2, base[0][1]);
    assert!(exact_stops_has_new_dup(&a.w.net, &base, &dup_r0), "duplicate platform in run 0 detected");
    let mut d_dup = a.w.net.line_data(l).unwrap();
    d_dup.runs = dup_r0;
    assert_ne!(a.run_line_turnbacks_inner(l, d_dup, vec![], false), 0, "funnel refuses duplicate same-platform stop");

    // Duplicate same platform across run 0 and run 1 at an interior through station is also refused.
    let mut dup_across = base.clone();
    dup_across[1][1] = base[0][1];
    assert!(exact_stops_has_new_dup(&a.w.net, &base, &dup_across), "same interior through-station platform on both runs detected");

    let mut laps = dup_across;
    laps[0].push(base[0][0]);
    laps[1].push(base[1][0]);
    assert!(!exact_stops_has_new_dup(&a.w.net, &base, &laps), "different laps can use the same platform");
    laps[1].insert(2, base[0][1]);
    assert!(exact_stops_has_new_dup(&a.w.net, &base, &laps), "a duplicate within lap 1 is refused");

    // Same station on DIFFERENT platforms (different place or different side) is allowed.
    let mut diff_plat = base.clone();
    diff_plat[0].insert(2, RunStop::pinned(nb, base[0][1].side, Some(9)));
    assert!(!exact_stops_has_new_dup(&a.w.net, &base, &diff_plat), "same station on a different platform is allowed");
}

/// T-5244 Stage 2 + T-5249: removing a platform at a station an exact line stops at drops the matching `ExactStop`
/// entry, and Ctrl+Z restores it cleanly.
#[test]
fn t5244_stage2_platform_delete_drops_exact_stop() {
    use crate::track::tests::{edge, node, station, terminals_at_dead_ends, world};

    let mut w = world();
    let na = node(&mut w, 0.0, 0.0, 0);
    let nb = node(&mut w, 1000.0, 0.0, 0);
    let nc = node(&mut w, 2000.0, 0.0, 0);
    edge(&mut w, na, nb, &[], 0).unwrap();
    edge(&mut w, nb, nc, &[], 0).unwrap();
    for s in [na, nb, nc] {
        station(&mut w, s, 200);
    }
    terminals_at_dead_ends(&mut w);
    let mut a = api();
    a.set_cash(1e9);
    a.w = w;
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &[na, nb, nc], 6, 4, 2, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
    assert_eq!(a.set_line_exact(l, true), 0, "{}", a.issues());
    let before = a.w.net.line_runs(l).clone();
    assert_eq!(before[0].len(), 3);
    assert_eq!(before[1].len(), 3);

    // Switch interior station B to one-track (dropping one platform): must succeed
    // and drop only the removed platform's ExactStop entry.
    assert_eq!(a.set_station_tracks(nb, true), 0, "removing one platform at B must succeed: {}", a.issues());
    let after = a.w.net.line_runs(l).clone();
    assert_eq!(after[0].len() + after[1].len(), 5, "only the removed side's ExactStop dropped at B");
    assert!(!a.line_broken(l), "line stays running on remaining stops");

    // Undo restores both the station platform and the line's ExactStop entry atomically.
    assert_eq!(a.undo(), 0, "{}", a.issues());
    assert_eq!(a.w.net.line_runs(l), &before, "undo restores dropped ExactStop");
}

/// T-5244 Stage 2 review Finding 1: clip/paste of an exact line remaps `exact_stops` (and `stops`/`picks`/`plats`)
/// to the pasted network's node IDs rather than leaking source node IDs.
#[test]
fn t5244_review_copy_paste_remaps_exact_stops() {
    let mut src = api();
    src.set_cash(1e9);
    // Add a dummy corridor first so the exact line's stations have shifted node IDs (> 3).
    assert_eq!(src.add_route(&[0.0, 0.0, 0.0, -2000.0, -1.0, 0.0, 0.0, 2000.0, -2000.0, -1.0], &[], 2, false), 0, "{}", src.issues());
    assert_eq!(src.add_route(&[0.0, 0.0, 2000.0, -2000.0, -1.0, 0.0, 0.0, 4000.0, -2000.0, -1.0], &[], 2, false), 0, "{}", src.issues());

    // Build a 3-station corridor on y = 0 with endpoint stations so clip/paste copies the whole corridor and line.
    let mut st: Vec<u32> = vec![];
    for i in 0..2 {
        let from = if i == 0 { [0.0, 0.0, 0.0, 0.0, -1.0] } else { [1.0, st[i] as f64, 0.0, 0.0, 0.0] };
        let ends: Vec<f64> = from.iter().chain([0.0, 0.0, (i + 1) as f64 * 1500.0, 0.0, -1.0].iter()).copied().collect();
        assert_eq!(src.add_route(&ends, &[], 2, false), 0, "{}", src.issues());
        if i == 0 {
            let ni = src.nodes_info();
            let first = ni.chunks_exact(10).find(|c| c[1].abs() < 1.0 && c[2].abs() < 1.0).unwrap()[0] as u32;
            st.push(first);
        }
        st.push(src.route_end());
    }
    for (i, &s) in st.iter().enumerate() {
        assert_eq!(src.add_station(1, s, 0.0, 0.0, 120, format!("S{i}")), 0, "{}", src.issues());
    }
    assert!(st.iter().all(|&n| n >= 4), "source station ids must be shifted past dummy nodes: {st:?}");
    let l = src.new_line_id();
    assert_eq!(src.set_line_with_trains(l, &st, 6, 4, 2, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", src.issues());
    assert_eq!(src.set_line_exact(l, true), 0, "{}", src.issues());

    let clip_edges: Vec<u32> = (0..src.w.net.edge_count() as u32)
        .filter(|&id| src.w.net.edge_ok(id) && src.w.net.node_y[src.w.net.edge_a[id as usize] as usize].abs() < 10.0)
        .collect();
    let clip_bytes = src.clip(&clip_edges, &st);
    assert!(!clip_bytes.is_empty(), "clip must succeed");
    assert_eq!(src.clip_left_out(), 0, "no piece or station left out");

    // In the clip scratch network, node IDs start from 0 and all exact_stops must point at valid clip stations.
    let clip_net = save::decode(&clip_bytes).expect("clip decodes");
    let clip_l = (0..clip_net.line_count() as u32).find(|&id| clip_net.line_ok(id)).expect("clipped line present");
    assert!(clip_net.line_exact[clip_l as usize]);
    for run in clip_net.line_runs(clip_l) {
        assert_eq!(run.len(), 3);
        for es in run {
            assert!(clip_net.node_ok(es.node) && clip_net.is_station(es.node), "remapped node {} must be a station in clip", es.node);
        }
    }
    assert_eq!(
        clip_net.line_stops(clip_l),
        clip_net.line_runs(clip_l)[0].iter().map(|s| s.node).collect::<Vec<_>>().as_slice()
    );

    // Pasting into a destination game with existing unrelated stations maps exact_stops to the newly pasted stations.
    let mut dst = api();
    dst.set_cash(1e9);
    assert_eq!(dst.add_route(&[0.0, 0.0, 0.0, 5000.0, -1.0, 0.0, 0.0, 2000.0, 5000.0, -1.0], &[], 2, false), 0, "{}", dst.issues());
    let pre_nodes: std::collections::HashSet<u32> = (0..dst.w.net.node_count() as u32).filter(|&n| dst.w.net.node_ok(n)).collect();
    assert_eq!(dst.paste(&clip_bytes, save::LEVEL), 0, "paste failed: {}", dst.issues());
    let pasted_l = (0..dst.w.net.line_count() as u32).find(|&id| dst.w.net.line_ok(id)).expect("pasted line present");
    assert!(dst.line_exact(pasted_l));
    assert!(!dst.line_broken(pasted_l), "pasted exact line must be unbroken");
    for run in dst.w.net.line_runs(pasted_l) {
        assert_eq!(run.len(), 3);
        for es in run {
            assert!(!pre_nodes.contains(&es.node), "pasted exact_stop {} must not point at pre-existing dst node", es.node);
            assert!(dst.w.net.is_station(es.node));
        }
    }
}

/// T-5244 Stage 2 review Finding 2: `Op::Line` (e.g. a plain rename via `set_line_look`) must not silently drop stops
/// from `line_stops` when `exact_stops[0]` is shorter than `stops`.
#[test]
fn t5244_review_rename_preserves_stops_when_exact_stops_shorter() {
    use crate::track::tests::terminals_at_dead_ends;

    let mut w = world();
    let na = node(&mut w, 0.0, 0.0, 0);
    let nb = node(&mut w, 1000.0, 0.0, 0);
    let nc = node(&mut w, 2000.0, 0.0, 0);
    // single track so the direct `Op::Line` rename with manually shortened `runs` closes without turnbacks
    single(&mut w, na, nb, &[], 0).unwrap();
    single(&mut w, nb, nc, &[], 0).unwrap();
    for s in [na, nb, nc] {
        station(&mut w, s, 200);
    }
    terminals_at_dead_ends(&mut w);
    let mut a = api();
    a.set_cash(1e9);
    a.w = w;
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &[na, nb, nc], 6, 4, 2, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
    assert_eq!(a.set_line_exact(l, true), 0, "{}", a.issues());

    // T-5416 §1.3: `runs` is the single source of truth; `set_line` derives `stops` from `runs[0]` via `sync_stops`.
    a.w.net.line_runs[l as usize][0].retain(|s| s.node != nb);
    a.w.net.line_runs[l as usize][1].retain(|s| s.node != nb);
    if let Some(b) = &mut a.w.net.line_back[l as usize] {
        b.stops.retain(|&s| s != nb);
    }

    assert_eq!(a.set_line_look(l, "Renamed".into(), 0xff0000), 0, "{}", a.issues());
    assert_eq!(a.w.net.line_stops(l), &[na, nc], "set_line derives stops from runs[0]");
}

/// T-5244 Stage 2 review Finding 3: `CycleInput::route` refuses a start on the wrong terminus platform
/// when a by-track terminus has a one-way inbound track (place 1) and a two-way track (place 0) and `runs[0][0]`
/// asks for place 1 (R24).
#[test]
fn t5244_review_hop0_refuses_wrong_terminus_platform() {
    use super::draw::TEMPLATE_SIDE;
    use crate::track::net::{CycleInput, RunStop};

    let mut t = api();
    t.set_cash(1e9);
    assert_eq!(t.add_route(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2000.0, 0.0, 0.0], &[], 2, false), 0, "{}", t.issues());
    let e = (0..t.w.net.edge_count() as u32).find(|&e| t.w.net.edge_ok(e)).unwrap();
    for (x, name) in [(500.0, "A"), (1500.0, "B")] {
        assert_eq!(t.add_station_as(3, e, x, 0.0, 120, name.into(), TEMPLATE_SIDE, 2, x, 0.0), 0, "{}", t.issues());
    }
    let st = |api: &TrackApi, name: &str| {
        (0..api.w.net.node_count() as u32)
            .find(|&n| api.w.net.node_ok(n) && api.w.net.is_station(n) && api.w.net.station_name(n) == name)
            .unwrap()
    };
    let (a, b) = (st(&t, "A"), st(&t, "B"));
    let ea = t.w.net.anchor_of(a).unwrap().0;
    // Track 0 = two-way (WAY_BOTH = 3), Track 1 = one-way inbound into A (WAY_BA = 2).
    assert_eq!(t.set_tracks_way(&[ea, ea], &[0, 1], &[3, 2]), 0, "{}", t.issues());

    let p0 = t.w.net.edge_recs[ea as usize].recs()[0].key;
    let p1 = t.w.net.edge_recs[ea as usize].recs()[1].key;
    let places_a1 = t.w.net.side_places(a, 1);
    assert!(places_a1.contains(&p0) && places_a1.contains(&p1), "both tracks have platforms on side 1 at A");

    let l = t.new_line_id();
    assert_eq!(t.set_line_with_trains(l, &[a, b], 4, 2, 0, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", t.issues());
    assert_eq!(t.set_line_exact(l, true), 0, "{}", t.issues());
    let mut d = t.w.net.line_data(l).unwrap();

    // Asking to start/turn at place p1 (one-way inbound) must be refused instead of silently starting at p0 (two-way).
    d.runs[0] = vec![
        RunStop::pinned(a, 1, Some(p1)),
        RunStop::pinned(b, 0, Some(p0)),
    ];
    d.runs[1] = vec![
        RunStop::pinned(b, 0, Some(p0)),
        RunStop::pinned(a, 1, Some(p1)),
    ];
    assert!(
        CycleInput::route(&t.w.net, l, &d).is_none(),
        "router must refuse wrong terminus platform p1 when only two-way track p0 leaves"
    );

    // Asking to start/turn at place p0 (two-way) succeeds.
    d.runs[0] = vec![
        RunStop::pinned(a, 1, Some(p0)),
        RunStop::pinned(b, 0, Some(p0)),
    ];
    d.runs[1] = vec![
        RunStop::pinned(b, 0, Some(p0)),
        RunStop::pinned(a, 1, Some(p0)),
    ];
    assert!(
        CycleInput::route(&t.w.net, l, &d).is_some(),
        "router must accept matching two-way terminus platform p0"
    );
}

/// T-5244 Stage 2 review Finding 5: switching a closed exact loop to one-way clears `exact_stops[1]` and `back_run`
/// returns `None` for one-way exact loops.
#[test]
fn t5244_review_one_way_exact_loop_clears_return_run() {
    let mut a = api();
    a.set_cash(1e9);
    // Smooth stadium loop: (0,0)-(1000,0) -> (1000,2000) via (2000,1000) -> (0,2000) -> (0,0) via (-1000,1000).
    assert_eq!(a.add_route(&[0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 1000.0, 0.0, -1.0], &[], 2, false), 0, "{}", a.issues());
    let nb = a.route_end();
    let na = (0..a.w.net.node_count() as u32).find(|&n| a.w.net.node_ok(n) && n != nb).unwrap();
    assert_eq!(a.add_route(&[1.0, nb as f64, 0.0, 0.0, 0.0, 0.0, 0.0, 1000.0, 2000.0, -1.0], &[2000.0, 1000.0], 2, false), 0, "{}", a.issues());
    let nc = a.route_end();
    assert_eq!(a.add_route(&[1.0, nc as f64, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2000.0, -1.0], &[], 2, false), 0, "{}", a.issues());
    let nd = a.route_end();
    assert_eq!(a.add_route(&[1.0, nd as f64, 0.0, 0.0, 0.0, 1.0, na as f64, 0.0, 0.0, 0.0], &[-1000.0, 1000.0], 2, false), 0, "{}", a.issues());
    for (i, s) in [na, nb, nc, nd].into_iter().enumerate() {
        assert_eq!(a.add_station(1, s, 0.0, 0.0, 120, format!("L{i}")), 0, "{}", a.issues());
    }
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &[na, nb, nc, nd, na], 6, 4, 2, 30.0, 180.0, 0, 0, "Loop".into()), 0, "{}", a.issues());
    assert_eq!(a.set_line_exact(l, true), 0, "{}", a.issues());
    let ret_before = a.w.net.line_runs(l)[1].clone();
    assert!(!ret_before.is_empty(), "two-way loop has return exact_stops");

    assert_eq!(a.set_line_one_way(l, true), 0, "{}", a.issues());
    assert!(a.w.net.line_runs(l)[1].is_empty(), "one-way exact loop clears exact_stops[1]");
    assert!(a.w.net.line_runs_once(l), "one-way exact loop runs once");
    assert!(a.w.net.back_run(l).is_none(), "one-way exact loop has no back_run");

    // Even if stale exact_stops[1] remained on a one-way exact loop, back_run guards with runs_once.
    a.w.net.line_runs[l as usize][1] = ret_before;
    assert!(a.w.net.back_run(l).is_none(), "back_run returns None for one-way exact loop even with stale exact_stops[1]");
}

/// T-5263 / T-5244 Stage 3: `line_visits` and `line_platforms` emit directly from `exact_stops` (including when not
/// running), every lit platform has a matching visit `(node, side, place)`, `remove_exact_stop` / `platform_stop`
/// always remove any exact stop without refusing or auto-adding/auto-removing, and `add_exact_stop_after` preserves
/// clicked `(side, place)` and allows explicit duplicates.
#[test]
fn t5263_stage3_visits_platforms_remove_and_add_after() {
    use super::draw::TEMPLATE_SIDE;

    let mut t = api();
    t.set_cash(1e9);
    assert_eq!(t.add_route(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 3000.0, 0.0, 0.0], &[], 2, false), 0, "{}", t.issues());
    let e = (0..t.w.net.edge_count() as u32).find(|&e| t.w.net.edge_ok(e)).unwrap();
    for (x, name) in [(500.0, "A"), (1500.0, "B"), (2500.0, "C")] {
        assert_eq!(t.add_station_as(3, e, x, 0.0, 120, name.into(), TEMPLATE_SIDE, 2, x, 0.0), 0, "{}", t.issues());
    }
    let st = |api: &TrackApi, name: &str| {
        (0..api.w.net.node_count() as u32)
            .find(|&n| api.w.net.node_ok(n) && api.w.net.is_station(n) && api.w.net.station_name(n) == name)
            .unwrap()
    };
    let (a, b, c) = (st(&t, "A"), st(&t, "B"), st(&t, "C"));
    let l = t.new_line_id();
    assert_eq!(t.set_line_with_trains(l, &[a, b, c], 6, 4, 2, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", t.issues());
    assert_eq!(t.set_line_exact(l, true), 0, "{}", t.issues());

    // 1. Every lit platform in `line_platforms` matches a visit's (node, side, place) in `line_visits` (no numberless bubbles).
    let visits: Vec<(u32, u32, u8, u8)> = t.line_visits(l).chunks_exact(7).map(|r| (r[0] as u32, r[2] as u32, r[4] as u8, r[5] as u8)).collect();
    let lit: Vec<(u32, u8, u8)> = t.line_platforms(l).chunks_exact(7).filter(|r| r[3] == 1.0).map(|r| (r[0] as u32, r[1] as u8, r[4] as u8)).collect();
    assert_eq!(lit.len(), 4, "A(1), B(2), C(1) lit platforms: {lit:?}");
    for &(node, side, place) in &lit {
        assert!(visits.iter().any(|v| v.1 == node && v.2 == side && v.3 == place), "lit platform ({node},{side},{place}) has matching visit");
    }

    // 2. Removing B on run 0 via `remove_exact_stop` removes ONLY run 0's B (never auto-removes run 1's B).
    let b_run1_before = t.w.net.line_runs(l)[1][1];
    assert_eq!(t.remove_exact_stop(l, 0, 1), 0, "{}", t.issues());
    assert_eq!(t.w.net.line_runs(l)[0].len(), 2, "run 0 has [A, C]");
    assert_eq!(t.w.net.line_runs(l)[1].len(), 3, "run 1 still has [C, B, A]");
    assert_eq!(t.w.net.line_runs(l)[1][1], b_run1_before, "run 1's B untouched");
    assert!(!t.line_broken(l), "line still runs after removing B one way: check={:?} path_len={} back={:?} runs={:?}", t.w.net.check_line(l), t.w.net.line_path(l).len(), t.w.net.line_back[l as usize].as_ref().map(|b| (&b.stops, b.path.len())), t.w.net.line_runs(l));

    // 3. `add_exact_stop_after` re-inserts B into run 0 with exact (side, place) preserved.
    let b_side0 = t.w.net.side_places(b, 0)[0];
    assert_eq!(t.add_exact_stop_after(l, 0, 0, b, 0, b_side0 as u32, None), 0, "{}", t.issues());
    assert_eq!(t.w.net.line_runs(l)[0].len(), 3);
    assert_eq!(t.w.net.line_runs(l)[0][1], crate::track::net::RunStop::pinned(b, 0, Some(b_side0)));

    // 4. Removing stops down to 1 stop (or unroutable) NEVER refuses, leaves line not running, and `line_visits`/`line_platforms` still reflect remaining exact_stops.
    let c_es = *t.w.net.line_runs(l)[0].last().unwrap();
    assert_eq!(t.platform_stop(l, c_es.node, c_es.side as u32, c_es.place.map_or(255, |p| p as u32)), 0, "clicking lit C removes C without refusing");
    // Remove B (now the shared end, one stop across both runs), leaving only A:
    let b0 = t.w.net.line_runs(l)[0][1];
    assert_eq!(t.platform_stop(l, b0.node, b0.side as u32, b0.place.map_or(255, |p| p as u32)), 0);
    assert_eq!(t.w.net.line_runs(l)[0].len(), 1, "only A remains in run 0");
    assert!(t.w.net.line_path(l).is_empty(), "1-stop line is not running");
    assert!(!t.line_visits(l).is_empty(), "line_visits still emits stored exact_stops when not running");
    let lit_one: Vec<u32> = t.line_platforms(l).chunks_exact(7).filter(|r| r[3] == 1.0).map(|r| r[0] as u32).collect();
    assert_eq!(lit_one, vec![a], "line_platforms still lights remaining stop A");

    // Undo restores both removals cleanly.
    for _ in 0..2 {
        assert_eq!(t.undo(), 0, "{}", t.issues());
    }
    assert_eq!(t.w.net.line_runs(l)[0].len(), 3);
    assert!(!t.line_broken(l));
}

/// T-5342: adding an unroutable stop to an exact-mode line (via `platform_stop`, `add_stop`, `set_stops`, or
/// `add_exact_stop_after`) must be rejected with a no-path refusal rather than committing a 0 km broken line,
/// while removing an exact stop may still leave the line not running.
#[test]
fn t5342_reject_unroutable_exact_stop_adds() {
    use super::draw::TEMPLATE_SIDE;

    let mut t = api();
    t.set_cash(1e9);
    // Two disconnected 2-track segments: A on segment 1, B on segment 2.
    assert_eq!(t.add_route(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2000.0, 0.0, 0.0], &[], 2, false), 0, "{}", t.issues());
    let e1 = (0..t.w.net.edge_count() as u32).find(|&e| t.w.net.edge_ok(e)).unwrap();
    assert_eq!(t.add_station_as(3, e1, 1000.0, 0.0, 120, "A".into(), TEMPLATE_SIDE, 2, 1000.0, 0.0), 0, "{}", t.issues());
    assert_eq!(t.add_route(&[0.0, 0.0, 0.0, 500.0, 0.0, 0.0, 0.0, 2000.0, 500.0, 0.0], &[], 2, false), 0, "{}", t.issues());
    let e2 = (0..t.w.net.edge_count() as u32).rev().find(|&e| t.w.net.edge_ok(e) && e != e1).unwrap();
    assert_eq!(t.add_station_as(3, e2, 1000.0, 500.0, 120, "B".into(), TEMPLATE_SIDE, 2, 1000.0, 500.0), 0, "{}", t.issues());

    // One-way single-track segment C -> D (forward path exists, no way back).
    assert_eq!(t.add_route(&[0.0, 0.0, 0.0, 1000.0, 0.0, 0.0, 0.0, 2000.0, 1000.0, 0.0], &[], 1, false), 0, "{}", t.issues());
    let e3 = (0..t.w.net.edge_count() as u32).rev().find(|&e| t.w.net.edge_ok(e) && t.w.net.edge_tracks[e as usize] == 1).unwrap();
    assert_eq!(t.add_station(3, e3, 500.0, 1000.0, 120, "C".into()), 0, "{}", t.issues());
    let e3b = (0..t.w.net.edge_count() as u32)
        .rev()
        .find(|&e| t.w.net.edge_ok(e) && t.w.net.edge_tracks[e as usize] == 1 && e != e3)
        .unwrap_or(e3);
    assert_eq!(t.add_station(3, e3b, 1500.0, 1000.0, 120, "D".into()), 0, "{}", t.issues());
    // Set all single-track pieces on y=1000 to one-way eastbound.
    let ow_edges: Vec<u32> = (0..t.w.net.edge_count() as u32)
        .filter(|&e| t.w.net.edge_ok(e) && t.w.net.edge_tracks[e as usize] == 1)
        .collect();
    for e in ow_edges {
        assert_eq!(t.set_edge_oneway(e, 1), 0, "{}", t.issues());
    }

    let st = |api: &TrackApi, name: &str| {
        (0..api.w.net.node_count() as u32)
            .find(|&n| api.w.net.node_ok(n) && api.w.net.is_station(n) && api.w.net.station_name(n) == name)
            .unwrap()
    };
    let (a, b, c, d) = (st(&t, "A"), st(&t, "B"), st(&t, "C"), st(&t, "D"));

    // 1. Disconnected stations: adding 2nd stop in exact mode must be rejected, leaving 1 stop and unbroken.
    let l = t.new_line_id();
    assert_eq!(t.set_line_with_trains(l, &[], 6, 4, 2, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", t.issues());
    assert_eq!(t.set_line_exact(l, true), 0, "{}", t.issues());
    let a_p0 = t.w.net.side_places(a, 0)[0] as u32;
    let b_p0 = t.w.net.side_places(b, 0)[0] as u32;
    assert_eq!(t.platform_stop(l, a, 0, a_p0), 0, "1st exact stop accepted: {}", t.issues());
    assert_eq!(t.w.net.line_stops(l), &[a]);
    assert!(!t.line_broken(l));

    assert_ne!(t.platform_stop(l, b, 0, b_p0), 0, "unroutable 2nd platform_stop rejected");
    assert_eq!(t.w.net.line_stops(l), &[a]);
    assert!(!t.line_broken(l));

    assert_ne!(t.add_stop(l, b), 0, "unroutable 2nd add_stop rejected");
    assert_eq!(t.w.net.line_stops(l), &[a]);
    assert!(!t.line_broken(l));

    assert_ne!(t.add_exact_stop_after(l, 0, 0, b, 0, b_p0, None), 0, "unroutable 2nd add_exact_stop_after rejected");
    assert_eq!(t.w.net.line_stops(l), &[a]);
    assert!(!t.line_broken(l));

    assert_ne!(t.set_stops(l, &[a, b]), 0, "unroutable set_stops rejected");
    assert_eq!(t.w.net.line_stops(l), &[a]);
    assert!(!t.line_broken(l));

    // 2. One-way track (forward path exists, no way back): adding 2nd stop in exact mode must be rejected.
    let m = t.new_line_id();
    assert_eq!(t.set_line_with_trains(m, &[], 6, 4, 2, 30.0, 180.0, 0, 0, "M".into()), 0, "{}", t.issues());
    assert_eq!(t.set_line_exact(m, true), 0, "{}", t.issues());
    assert_eq!(t.add_stop(m, c), 0, "1st stop on one-way track accepted: {}", t.issues());
    assert_ne!(t.add_stop(m, d), 0, "one-way 2nd add_stop with no way back rejected");
    assert_eq!(t.w.net.line_stops(m), &[c]);
    assert!(!t.line_broken(m));
    assert_ne!(t.platform_stop(m, d, 2, 255), 0, "one-way 2nd platform_stop with no way back rejected");
    assert_eq!(t.w.net.line_stops(m), &[c]);
    assert!(!t.line_broken(m));
    assert_ne!(t.add_exact_stop_after(m, 0, 0, d, 2, 255, None), 0, "one-way 2nd add_exact_stop_after rejected");
    assert_eq!(t.w.net.line_stops(m), &[c]);
    assert!(!t.line_broken(m));

    // 3. Removing an exact stop may still leave a line not running, and adding to run 1 while run 0 has < 2 stops is rejected.
    assert_eq!(t.add_route(&[0.0, 0.0, 0.0, -500.0, 0.0, 0.0, 0.0, 3000.0, -500.0, 0.0], &[], 2, false), 0, "{}", t.issues());
    let e4 = (0..t.w.net.edge_count() as u32).rev().find(|&e| t.w.net.edge_ok(e)).unwrap();
    for (x, name) in [(500.0, "X"), (1500.0, "Y"), (2500.0, "Z")] {
        assert_eq!(t.add_station_as(3, e4, x, -500.0, 120, name.into(), TEMPLATE_SIDE, 2, x, -500.0), 0, "{}", t.issues());
    }
    let (x, y, z) = (st(&t, "X"), st(&t, "Y"), st(&t, "Z"));
    let k = t.new_line_id();
    assert_eq!(t.set_line_with_trains(k, &[x, y, z], 6, 4, 2, 30.0, 180.0, 0, 0, "K".into()), 0, "{}", t.issues());
    assert_eq!(t.set_line_exact(k, true), 0, "{}", t.issues());
    assert_eq!(t.remove_exact_stop(k, 0, 1), 0, "removing Y from run 0 succeeds");
    assert_eq!(t.remove_exact_stop(k, 0, 1), 0, "removing Z from run 0 leaves run 0 with 1 stop (not running)");
    assert!(t.w.net.line_path(k).is_empty(), "line not running after removal");
    assert_eq!(t.w.net.line_runs(k)[0].len(), 1);
    assert_eq!(t.w.net.line_runs(k)[1].len(), 2);
    let y_p1 = t.w.net.side_places(y, 1)[0] as u32;
    assert_ne!(t.add_exact_stop_after(k, 1, 0, y, 1, y_p1, None), 0, "adding to run 1 while run 0 has < 2 stops rejected");
    assert_eq!(t.w.net.line_runs(k)[1].len(), 2, "run 1 unchanged after refusal");
}

/// T-5393 #2: a not-running exact line (empty path with 2+ stops) is a lasting valid state exempted by `check()`,
/// so subsequent line edits (cars, Fast, look, copy) succeed.
#[test]
fn t5393_not_running_exact_line_allows_edits() {
    use super::draw::TEMPLATE_SIDE;
    let mut t = api();
    t.set_cash(1e9);
    assert_eq!(t.add_route(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 3000.0, 0.0, 0.0], &[], 2, false), 0, "{}", t.issues());
    let e = (0..t.w.net.edge_count() as u32).find(|&e| t.w.net.edge_ok(e)).unwrap();
    for (x, name) in [(500.0, "A"), (1500.0, "B"), (2500.0, "C")] {
        assert_eq!(t.add_station_as(3, e, x, 0.0, 120, name.into(), TEMPLATE_SIDE, 2, x, 0.0), 0, "{}", t.issues());
    }
    let st = |api: &TrackApi, name: &str| {
        (0..api.w.net.node_count() as u32)
            .find(|&n| api.w.net.node_ok(n) && api.w.net.is_station(n) && api.w.net.station_name(n) == name)
            .unwrap()
    };
    let (a, b, c) = (st(&t, "A"), st(&t, "B"), st(&t, "C"));
    let l = t.new_line_id();
    assert_eq!(t.set_line_with_trains(l, &[a, b, c], 6, 4, 2, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", t.issues());
    assert_eq!(t.set_line_exact(l, true), 0, "{}", t.issues());
    // Remove B from run 0, then C from run 0 so run 0 has 1 stop while run 1 still has 2 stops -> d.stops has 2+
    // stations (`keeps_r1_only`) and d.path is empty.
    assert_eq!(t.remove_exact_stop(l, 0, 1), 0, "{}", t.issues());
    assert_eq!(t.remove_exact_stop(l, 0, 1), 0, "{}", t.issues());
    assert!(t.w.net.line_path(l).is_empty(), "line is not running");
    assert!(t.w.net.line_runs(l)[0].len() + t.w.net.line_runs(l)[1].len() >= 2, "not-running exact line still has 2+ run stops: {:?}", t.w.net.line_runs(l));

    assert_eq!(t.set_line_cars(l, 6), 0, "set_line_cars on not-running exact line: {}", t.issues());
    assert_eq!(t.set_line_fast(l, true), 0, "set_line_fast on not-running exact line: {}", t.issues());
    assert_eq!(t.set_line_look(l, "Renamed".into(), 0x112233), 0, "set_line_look on not-running exact line: {}", t.issues());
    let l2 = t.new_line_id();
    assert_eq!(t.copy_line(l, l2, "Copy".into()), 0, "copy_line on not-running exact line: {}", t.issues());
    assert!(t.w.net.line_ok(l2) && t.w.net.line_exact[l2 as usize] && t.w.net.line_path(l2).is_empty());
}

/// T-5393 #3: `remove_exact_stop` never refuses even when the new terminus has no room for a turnback crossover
/// (`NoRoomForCrossovers` in `run_line_turnbacks_inner`); it falls back cleanly to a not-running commit.
#[test]
fn t5393_exact_remove_stop_never_refuses_when_turnbacks_blocked() {
    let mut w = world();
    let e0 = node(&mut w, 0.0, 0.0, 0);
    let na = node(&mut w, 600.0, 0.0, 0);
    // Tight pieces around B (110 m each, with 100 m station platforms -> zero room for a turnback crossover at B).
    let j1 = node(&mut w, 1100.0, 0.0, 0);
    let nb = node(&mut w, 1210.0, 0.0, 0);
    let j2 = node(&mut w, 1320.0, 0.0, 0);
    let nc = node(&mut w, 1900.0, 0.0, 0);
    let e1 = node(&mut w, 2500.0, 0.0, 0);
    for (u, v) in [(e0, na), (na, j1), (j1, nb), (nb, j2), (j2, nc), (nc, e1)] {
        edge(&mut w, u, v, &[], 0).unwrap();
    }
    for s in [na, nb, nc] {
        station(&mut w, s, 100);
    }
    let mut t = api();
    t.set_cash(1e9);
    t.w = w;
    let l = t.new_line_id();
    assert_eq!(t.set_line_with_trains(l, &[na, nb, nc], 6, 4, 2, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", t.issues());
    assert_eq!(t.set_line_exact(l, true), 0, "{}", t.issues());

    // Removing C makes B the new terminus, where there is no room for a turnback crossover.
    // Exact removal must still succeed (falling back to not-running if turnback placement refuses).
    assert_eq!(t.remove_exact_stop(l, 0, 2), 0, "exact remove stop must never refuse: {}", t.issues());
    assert!(!t.w.net.line_runs(l)[0].iter().any(|s| s.node == nc), "C removed from run 0");
    assert!(!t.w.net.line_runs(l)[1].iter().any(|s| s.node == nc), "C removed from run 1");
    assert_eq!(t.set_line_cars(l, 4), 0, "line remains editable after fallback: {}", t.issues());
}

/// T-5393 #5: loop closure is decided by node only (`exact_closed`), never by `ExactStop` equality (whose first
/// stop has leave side L and closing stop has arrive side 1-L on a through-running loop).
#[test]
fn t5393_exact_loop_closure_by_node_only() {
    let build_loop = || {
        let mut t = api();
        t.set_cash(1e9);
        // Smooth stadium loop: (0,0)-(1000,0) -> (1000,2000) via (2000,1000) -> (0,2000) -> (0,0) via (-1000,1000).
        assert_eq!(t.add_route(&[0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 1000.0, 0.0, -1.0], &[], 2, false), 0, "{}", t.issues());
        let n1 = t.route_end();
        let n0 = (0..t.w.net.node_count() as u32).find(|&n| t.w.net.node_ok(n) && n != n1).unwrap();
        assert_eq!(t.add_route(&[1.0, n1 as f64, 0.0, 0.0, 0.0, 0.0, 0.0, 1000.0, 2000.0, -1.0], &[2000.0, 1000.0], 2, false), 0, "{}", t.issues());
        let n2 = t.route_end();
        assert_eq!(t.add_route(&[1.0, n2 as f64, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2000.0, -1.0], &[], 2, false), 0, "{}", t.issues());
        let n3 = t.route_end();
        assert_eq!(t.add_route(&[1.0, n3 as f64, 0.0, 0.0, 0.0, 1.0, n0 as f64, 0.0, 0.0, 0.0], &[-1000.0, 1000.0], 2, false), 0, "{}", t.issues());
        for (i, s) in [n0, n1, n2, n3].into_iter().enumerate() {
            assert_eq!(t.add_station(1, s, 0.0, 0.0, 120, format!("L{i}")), 0, "{}", t.issues());
        }
        let l = t.new_line_id();
        assert_eq!(t.set_line_with_trains(l, &[n0, n1, n2, n3, n0], 6, 4, 2, 30.0, 180.0, 0, 0, "Loop".into()), 0, "{}", t.issues());
        assert_eq!(t.set_line_exact(l, true), 0, "{}", t.issues());
        (t, l, [n0, n1, n2, n3])
    };

    // 1. Through-running exact loop has first.node == last.node with opposite sides; exact_closed, CycleInput::route
    //    (same-track closure), and exact_stops_has_new_dup all recognize it as closed.
    let (mut t, l, [_n0, n1, n2, n3]) = build_loop();
    let d = t.w.net.line_data(l).unwrap();
    let ex0 = &d.runs[0];
    assert!(crate::track::net::exact_closed(ex0), "exact_closed recognizes through-running loop");
    assert_ne!(ex0.first(), ex0.last(), "through-running loop first (leave side) != last (arrive side)");
    assert!(!crate::track::net::exact_stops_has_new_dup(&t.w.net, &[vec![], vec![]], &d.runs), "closed loop is not a dup");
    let [rerouted, _] = crate::track::net::CycleInput::route(&t.w.net, l, &d).unwrap();
    assert!(
        t.w.net.closes_on_track(rerouted[0], *rerouted.last().unwrap()),
        "CycleInput::route preserves same-track loop closure"
    );

    // 2. Removing the first station via remove_exact_stop on a one-way loop keeps the loop closed on [n1, n2, n3, n1].
    assert_eq!(t.set_line_one_way(l, true), 0, "{}", t.issues());
    assert_eq!(t.remove_exact_stop(l, 0, 0), 0, "remove first stop of exact loop: {}", t.issues());
    assert!(crate::track::net::exact_closed(&t.w.net.line_runs(l)[0]), "loop stays closed after remove_exact_stop(0, 0)");
    assert_eq!(t.w.net.line_stops(l), &[n1, n2, n3, n1]);
    assert!(!t.w.net.line_path(l).is_empty(), "re-closed loop still routes");

    // 3. Deleting the loop's first station via remove_station (links.rs) keeps the loop closed too.
    let (mut t2, l2, [m0, m1, m2, m3]) = build_loop();
    assert_eq!(t2.remove_station(m0), 0, "remove_station on exact loop first stop: {}", t2.issues());
    assert!(crate::track::net::exact_closed(&t2.w.net.line_runs(l2)[0]), "loop stays closed after remove_station");
    assert_eq!(t2.w.net.line_stops(l2), &[m1, m2, m3, m1]);
    assert!(!t2.w.net.line_path(l2).is_empty(), "re-closed loop still routes after remove_station");
}

pub(super) fn t5348_corridor(exact: bool) -> (TrackApi, u32, [u32; 5]) {
    use super::draw::TEMPLATE_SIDE;
    let mut t = api();
    t.set_auto_crossovers(true);
    t.set_cash(1e9);
    assert_eq!(t.add_route(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 3200.0, 0.0, 0.0], &[], 2, false), 0, "exact={exact}: {}", t.issues());
    let e = (0..t.w.net.edge_count() as u32).find(|&e| t.w.net.edge_ok(e)).unwrap();
    // A at 400, B at 1000, C at 1130 (10 m gap from B), D at 1260 (10 m gap from C), E at 2500.
    // L1 turns back at E; L2 stops at [A, C] and turns back via distant E (so L2's return run passes D on the return track).
    for (x, name) in [(400.0, "A"), (1000.0, "B"), (1130.0, "C"), (1260.0, "D"), (2500.0, "E")] {
        assert_eq!(t.add_station_as(3, e, x, 0.0, 120, name.into(), TEMPLATE_SIDE, 2, x, 0.0), 0, "exact={exact} {name}: {}", t.issues());
    }
    let st = |api: &TrackApi, name: &str| {
        (0..api.w.net.node_count() as u32)
            .find(|&n| api.w.net.node_ok(n) && api.w.net.is_station(n) && api.w.net.station_name(n) == name)
            .unwrap()
    };
    let (na, nb, nc, nd, ne) = (st(&t, "A"), st(&t, "B"), st(&t, "C"), st(&t, "D"), st(&t, "E"));
    let l1 = t.new_line_id();
    assert_eq!(t.set_line_with_trains(l1, &[na, ne], 4, 2, 0, 30.0, 180.0, 0, 0, "L1".into()), 0, "exact={exact}: {}", t.issues());
    let l2 = t.new_line_id();
    assert_eq!(t.set_line_with_trains(l2, &[na, nc], 4, 2, 0, 30.0, 180.0, 0, 0, "L2".into()), 0, "exact={exact}: {}", t.issues());
    if exact {
        assert_eq!(t.set_line_exact(l2, true), 0, "{}", t.issues());
    }
    (t, l2, [na, nb, nc, nd, ne])
}

/// T-5348: (1) adding a platform that an open line's return run (`back_run`) already traverses succeeds in both
/// non-exact and exact modes without returning `LinePath` ("No route to this platform");
/// (2) `platform_reach` (`can_platform_stop`) matches `platform_stop` across all unstopped platforms of a corridor,
/// never lighting a circle as clickable (`Ok`) that then refuses on click.
#[test]
fn t5348_passed_through_return_platform_and_reach_parity() {
    for exact in [false, true] {
        let (mut t, l2, [_, nb, _, nd, ne]) = t5348_corridor(exact);
        let (_, ret_path) = t.w.net.back_run(l2).expect("L2 has a return run");
        // Find the return-direction platform (side, place) at D that `ret_path` literally passes through.
        let mut d_ret_plat: Option<(u8, u8)> = None;
        for &pe in &ret_path {
            let (_, to) = t.w.net.path_nodes(pe);
            if to == nd {
                if let (Some(side), Some(tr)) = (t.w.net.arrive_side(pe), t.w.net.track_of(pe)) {
                    if let Some(place) = t.w.net.arrive_place(nd, side, tr) {
                        // Prefer the return-bound pass (side heading back toward A, i.e., side == 1 on eastbound->westbound).
                        d_ret_plat = Some((side, place));
                    }
                }
            }
        }
        let (ret_side, ret_place) = d_ret_plat.expect("L2 return run must pass through D");

        // 1. Hover/click parity across all unstopped platforms of B, D, E before mutating (`why == 1` is `PlatReach::Ok`).
        for &station in &[nb, nd, ne] {
            let reach = t.platform_reach(l2, station);
            let rows: Vec<(u8, u32, u32)> = reach.chunks_exact(REACH_STRIDE).map(|r| (r[0] as u8, r[1] as u32, r[2] as u32)).collect();
            for (side, place, why) in rows {
                let res = t.platform_stop(l2, station, side as u32, place);
                if why == 1 {
                    assert_eq!(res, 0, "exact={exact} st={station} side={side} place={place}: platform_reach said Ok, but platform_stop failed: {}", t.issues());
                    assert_eq!(t.undo(), 0, "undo after parity check");
                } else {
                    assert_ne!(res, 0, "exact={exact} st={station} side={side} place={place}: platform_reach said {why}, but platform_stop succeeded");
                }
            }
        }

        // 2. Clicking the passed-through return platform at D must be reported Ok (`1`) and succeed!
        let reach_d = t.platform_reach(l2, nd);
        let d_why = reach_d
            .chunks_exact(REACH_STRIDE)
            .find(|r| r[0] as u8 == ret_side && r[1] as u8 == ret_place)
            .map(|r| r[2] as u32);
        assert_eq!(d_why, Some(1), "exact={exact}: passed-through return platform at D must report Ok (1) in platform_reach");
        assert_eq!(t.platform_stop(l2, nd, ret_side as u32, ret_place as u32), 0, "exact={exact}: {}", t.issues());
        assert!(!t.line_broken(l2), "exact={exact}: line runs after adding passed-through return platform at D");
        let (ret_stops, _) = t.w.net.back_run(l2).unwrap_or_else(|| {
            panic!(
                "exact={exact}: return run after adding D (stops={:?}, path_len={}, ex={:?}, line_back={}, check_line={:?})",
                t.w.net.line_stops(l2),
                t.w.net.line_path(l2).len(),
                t.w.net.line_runs(l2),
                t.w.net.line_back[l2 as usize].is_some(),
                t.w.net.check_line(l2).is_ok(),
            )
        });
        assert!(ret_stops.contains(&nd), "exact={exact}: return run now stops at D: {ret_stops:?}");
    }
}

#[test]
fn t5348_return_platform_gets_its_dwell() {
    let (mut t, l, [a, _, c, d, _]) = t5348_corridor(true);
    let net = &t.w.net;
    let (_, path) = net.back_run(l).unwrap();
    let arrival = path.into_iter().rev().find(|&p| net.path_nodes(p).1 == d).unwrap();
    let side = net.arrive_side(arrival).unwrap();
    let place = net.arrive_place(d, side, net.track_of(arrival).unwrap()).unwrap();
    // A platform click can extend the line to D, where turnaround replaces dwell.
    assert_eq!(t.add_exact_stop_after(l, 1, 0, d, side.into(), place.into(), None), 0, "{}", t.issues());
    t.settle_owed();
    assert_eq!(t.w.net.back_run(l).unwrap().0, [c, d, a]);
    let run = &t.w.svc.lines[l as usize].runs[1];
    assert!(!run.passes(1), "D is served on the return pass");
    assert!((run.free.dep[1] - run.free.arr[1] - 30.0).abs() < 1e-6, "dwell at D");
}

/// Deleting one mid-line track between stations (where platform stubs remain
/// intact) with no alternate route reports `Broken`, across 2-track and 4-track corridors.
#[test]
fn t5409_exact_midline_track_delete_reports_broken() {
    use super::draw::TEMPLATE_SIDE;

    // 1. 2-track corridor with anchor stations A and B, exact line with auto-crossovers:
    //    hovering/deleting one mid-line track between A and B must report `Broken`.
    let mut a = api();
    a.set_auto_crossovers(true);
    a.set_cash(1e9);
    assert_eq!(a.add_route(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 3000.0, 0.0, 0.0], &[], 2, false), 0, "{}", a.issues());
    let e0 = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e)).unwrap();
    assert_eq!(a.add_station_as(3, e0, 700.0, 0.0, 120, "A".into(), TEMPLATE_SIDE, 2, 700.0, 0.0), 0, "{}", a.issues());
    assert_eq!(a.add_station_as(3, e0, 2300.0, 0.0, 120, "B".into(), TEMPLATE_SIDE, 2, 2300.0, 0.0), 0, "{}", a.issues());
    let st_near = |api: &TrackApi, x: f64| {
        let net = &api.w.net;
        (0..net.node_count() as u32)
            .filter(|&n| net.node_ok(n) && net.is_station(n))
            .min_by(|&p, &q| (net.node_x[p as usize] - x).abs().total_cmp(&(net.node_x[q as usize] - x).abs()))
            .unwrap()
    };
    let (sa, sb) = (st_near(&a, 700.0), st_near(&a, 2300.0));
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &[sa, sb], 4, 2, 0, 30.0, 180.0, 0, 0, "A".into()), 0, "{}", a.issues());
    assert_eq!(a.set_line_exact(l, true), 0, "{}", a.issues());
    assert!(!a.line_broken(l));

    // Find the plain 2-track mid-line piece between A and B (longest 2-track piece).
    let mid = (0..a.w.net.edge_count() as u32)
        .filter(|&e| a.w.net.edge_ok(e) && a.w.net.edge_tracks[e as usize] == 2)
        .max_by(|&p, &q| a.w.net.edge_len[p as usize].total_cmp(&a.w.net.edge_len[q as usize]))
        .expect("mid-line 2-track piece");
    for slot in 0..2u8 {
        let rows = a.track_removal_lines(&[mid], &[slot], &[]);
        assert_eq!(rows, vec![l as f64, 0.0, 1.0, 0.0], "T-5417: mid-line slot {slot} reports Broken");
        assert_eq!(a.delete_track_parts(&[mid], &[slot], &[]), 0, "{}", a.issues());
        assert!(a.line_broken(l));
        assert_eq!(a.edit_impact(), vec![l as f64, 1.0, 0.0]);
        assert_eq!(a.undo(), 0);
    }

    // 2. 4-track corridor with anchor stations A, B, C:
    //    - deleting used mid-line track between A and B reports Broken (platforms kept as stubs);
    //    - deleting an unused parallel track succeeds.
    let mut b = api();
    b.set_cash(1e9);
    assert_eq!(b.add_route(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 4000.0, 0.0, 0.0], &[], 4, false), 0, "{}", b.issues());
    let e4 = (0..b.w.net.edge_count() as u32).find(|&e| b.w.net.edge_ok(e)).unwrap();
    for (x, name) in [(600.0, "A"), (2000.0, "B"), (3400.0, "C")] {
        assert_eq!(b.add_station_as(3, e4, x, 0.0, 120, name.into(), TEMPLATE_SIDE, 4, x, 0.0), 0, "{}", b.issues());
    }
    let (sa4, sb4, sc4) = (st_near(&b, 600.0), st_near(&b, 2000.0), st_near(&b, 3400.0));
    let l4 = b.new_line_id();
    assert_eq!(b.set_line_with_trains(l4, &[sa4, sb4, sc4], 6, 4, 2, 30.0, 180.0, 0, 0, "Q".into()), 0, "{}", b.issues());
    assert_eq!(b.set_line_exact(l4, true), 0, "{}", b.issues());
    let e_mid4 = b.w.net.anchor_of(sb4).unwrap().0;
    let used_keys: Vec<u8> = plat_of(&b.w.net,l4).iter().map(|x| x.2).collect();
    for slot in 0..4u8 {
        let key = b.w.net.edge_recs[e_mid4 as usize].recs()[slot as usize].key;
        let used = used_keys.contains(&key);
        let spans = b.track_removal_spans(&[e_mid4], &[slot], &[1]);
        if used {
            let rows = b.track_removal_lines(&[e_mid4], &[slot], &[1]);
            assert_eq!(rows, vec![l4 as f64, 0.0, 1.0, 0.0], "T-5417: used mid-line slot {slot} reports Broken");
            assert_eq!(b.set_tracks_way(&[e_mid4], &[slot], &[if b.w.net.slot_ways(e_mid4)[slot as usize] == 1 { 2 } else { 1 }]), 0, "{}", b.issues());
            assert!(b.line_broken(l4));
            assert_eq!(b.edit_impact(), vec![l4 as f64, 1.0, 0.0]);
            assert_eq!(b.undo(), 0);
        } else {
            assert!(!spans.is_empty(), "unused slot {slot} mid-line part 1 must be removable: {}", b.issues());
        }
    }
}

/// T-5407: invariant test for broken exact-line removal, `platform_reach` parity, and stop recovery across shapes
/// (including the Tallinn Line 4 shape: 5-stop exact line `[A, B, C_0]` / `[C_1, B_1, A]` where removing `C_0` breaks
/// the line, and clicking unlit `C_0` must recover the 5-stop line instead of dropping `B_1`).
#[test]
fn t5407_broken_exact_stop_removal_recovery_and_reach_invariant() {
    use super::draw::TEMPLATE_SIDE;

    let build_line = |xs: &[f64], far_loop: bool| -> (TrackApi, u32, Vec<u32>) {
        let mut t = api();
        t.set_cash(1e9);
        t.set_auto_crossovers(true);
        let x_last = *xs.last().unwrap();
        let x_end = x_last + 200.0;
        assert_eq!(t.add_route(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, x_end, 0.0, 0.0], &[], 2, false), 0, "{}", t.issues());
        let e = (0..t.w.net.edge_count() as u32).find(|&e| t.w.net.edge_ok(e)).unwrap();
        let mut nodes = Vec::with_capacity(xs.len());
        for (i, &x) in xs.iter().enumerate() {
            let name = format!("S{i}");
            assert_eq!(t.add_station_as(3, e, x, 0.0, 120, name.clone(), TEMPLATE_SIDE, 2, x, 0.0), 0, "station {i}: {}", t.issues());
            let n = (0..t.w.net.node_count() as u32)
                .find(|&n| t.w.net.node_ok(n) && t.w.net.is_station(n) && t.w.net.station_name(n) == name)
                .unwrap();
            nodes.push(n);
        }
        if far_loop {
            // Place a far-side crossover past the last station within the tie-break budget so trains use it to turn around and stop on both sides.
            let plan = t.plan_crossover(e, [x_last + 80.0, x_last + 150.0], [0, 1], 3, false).expect("far-side crossover");
            assert_eq!(t.run(Op::Batch(plan.ops)), 0, "{}", t.issues());
        }
        let l = t.new_line_id();
        assert_eq!(t.set_line_with_trains(l, &nodes, 4, 2, 1, 30.0, 180.0, 0, 0, "L4".into()), 0, "{}", t.issues());
        assert_eq!(t.set_line_exact(l, true), 0, "{}", t.issues());
        assert!(!t.line_broken(l), "initial exact line runs");
        (t, l, nodes)
    };

    // 1. Tallinn Line 4 shape: 3 stations with a far crossover past C. The train stands at C where it arrives and runs
    //    on to turn (T-5467), so C is one shared end stop of both runs, never a second stop on the other track.
    {
        let (mut t, l, nodes) = build_line(&[500.0, 1500.0, 2500.0], true);
        let ex_before = t.w.net.line_runs(l).clone();
        assert_eq!(ex_before[0].len(), 3, "run 0 has [A, B, C]");
        assert_eq!(ex_before[1].len(), 3, "run 1 has [C, B, A]");
        let c0 = ex_before[0][2];
        let c1 = ex_before[1][0];
        assert_eq!(c0.node, nodes[2]);
        assert!(c0.same_plat(&c1), "shared end C is one stop: {c0:?} vs {c1:?}");

        // Removing C by its lit platform drops both copies and the line turns at B.
        let c0_pl = c0.place.map_or(255, |p| p as u32);
        assert_eq!(t.platform_stop(l, c0.node, c0.side as u32, c0_pl), 0, "removal never refuses: {}", t.issues());
        assert!(t.w.net.line_runs(l).iter().flatten().all(|s| s.node != nodes[2]), "C gone from both runs: {:?}", t.w.net.line_runs(l));

        assert_eq!(t.undo(), 0, "undo after removal: {}", t.issues());
        assert!(!t.line_broken(l), "undo restores running line");
        assert_eq!(t.w.net.line_runs(l), &ex_before);
    }

    // 2. General property sweep across shapes: for every removable stop that breaks an exact line,
    // (a) `line_path` is empty, (b) `platform_reach` matches `platform_stop` on every unlit platform,
    // (c) clicking the removed platform recovers a running line without dropping any kept stop, and
    // (d) `undo` restores the exact pre-removal state.
    for (name, xs, term_far) in [
        ("3-stop-terminal", &[500.0, 1500.0, 2500.0][..], true),
        ("4-stop-terminal", &[500.0, 1300.0, 2100.0, 2900.0][..], true),
        ("3-stop-simple", &[500.0, 1500.0, 2500.0][..], false),
    ] {
        let (mut t, l, nodes) = build_line(xs, term_far);
        let orig_exact = t.w.net.line_runs(l).clone();
        let all_stops: Vec<crate::track::net::RunStop> = orig_exact[0].iter().chain(&orig_exact[1]).copied().collect();
        let mut tested = Vec::new();
        for es in all_stops {
            if tested.contains(&es) {
                continue;
            }
            tested.push(es);
            let pl = es.place.map_or(255, |p| p as u32);
            assert_eq!(t.platform_stop(l, es.node, es.side as u32, pl), 0, "{name}: removing {es:?} must never refuse");
            if t.line_broken(l) {
                assert!(t.w.net.line_path(l).is_empty(), "{name}: broken-by-edit must have empty path");
                let kept_r0 = t.w.net.line_runs(l)[0].clone();
                let kept_r1 = t.w.net.line_runs(l)[1].clone();

                // platform_reach parity on every unlit platform of every station on this broken exact line.
                for &st in &nodes {
                    let reach_rows = t.platform_reach(l, st);
                    for r in reach_rows.chunks_exact(REACH_STRIDE) {
                        let (rs, rp, why) = (r[0] as u32, r[1] as u32, r[2]);
                        let already_on = t.line_platforms(l)
                            .chunks_exact(7)
                            .any(|p| p[0] as u32 == st && p[1] as u32 == rs && p[4] as u32 == rp && p[3] == 1.0);
                        if already_on {
                            continue;
                        }
                        let rc = t.platform_stop(l, st, rs, rp);
                        let got_offer = rc != 0 && !t.crossover_offer_info().is_empty();
                        let accepted = rc == 0 || got_offer;
                        assert_eq!(
                            why == 1.0,
                            accepted,
                            "{name} broken after {es:?}: reach why={why} disagreed with platform_stop({st},{rs},{rp})={rc} offer={got_offer}"
                        );
                        if rc == 0 {
                            assert_eq!(t.undo(), 0, "{name}: undo trial add");
                        } else {
                            // Refused add must never drop or mutate any kept stop.
                            assert_eq!(t.w.net.line_runs(l)[0], kept_r0, "{name}: refused click must keep r0");
                            assert_eq!(t.w.net.line_runs(l)[1], kept_r1, "{name}: refused click must keep r1");
                        }
                    }
                }

                // Recover by clicking the removed platform: line must run again and keep all remaining stops.
                assert_eq!(t.platform_stop(l, es.node, es.side as u32, pl), 0, "{name}: recover {es:?}: {}", t.issues());
                assert!(!t.line_broken(l), "{name}: recovered line must run after re-adding {es:?}");
                let rec = t.w.net.line_runs(l);
                for k in &kept_r0 {
                    assert!(rec[0].contains(k), "{name}: kept r0 stop {k:?} preserved on recovery");
                }
                for k in &kept_r1 {
                    assert!(rec[1].contains(k), "{name}: kept r1 stop {k:?} preserved on recovery");
                }
                assert_eq!(t.undo(), 0, "{name}: undo recovery");
            }
            assert_eq!(t.undo(), 0, "{name}: undo removal of {es:?}");
            assert!(!t.line_broken(l), "{name}: undo removal restores running line");
            assert_eq!(t.w.net.line_runs(l), &orig_exact, "{name}: undo restores original exact_stops");
        }
    }
}

/// T-5669: a part-built asymmetric exact line stays Planned until constructed, then runs its stored asymmetric return.
#[test]
fn a_part_built_asymmetric_exact_line_waits_for_construct() {
    use crate::track::wasm::test_util::{
        at_node, ends, free,
        scenes::{double_line, piece_near, station_named, TEMPLATE_SIDE},
    };
    let mut s = double_line();
    // Extend double track past East as blueprint track and add a planned station Far.
    assert_eq!(s.a.add_route(&ends(at_node(&s.a, s.east_end), free(4500.0, 0.0)), &[], 2, false), 0, "{}", s.a.issues());
    let ext = piece_near(&s.a, 4200.0, 0.0);
    assert_eq!(s.a.add_station_as(3, ext, 4200.0, 0.0, 120, "Far".into(), TEMPLATE_SIDE, 2, 4200.0, 0.0), 0, "{}", s.a.issues());
    let far = station_named(&s.a, "Far");
    let l = s.line;
    assert_eq!(s.a.set_line_with_trains(l, &[s.west, s.mid, s.east, far], 4, 2, 1, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", s.a.issues());
    assert_eq!(s.a.set_line_exact(l, true), 0, "{}", s.a.issues());
    assert_eq!(set_exact_back_stops(&mut s.a, l, &[far, s.east, s.west]), 0, "{}", s.a.issues());

    // Premise: part-built asymmetric exact line whose stored return skips Mid; not wholly built so Planned until Construct.
    assert!(!s.a.line_broken(l), "premise: line is not broken");
    assert!(!s.a.w.net.line_constructed(l), "premise: line has unbuilt Far extension");
    assert!(s.a.w.net.exact_asymmetric(l), "premise: line is exact asymmetric");
    let (stored_stops, stored_path) = s.a.w.net.back_run(l).expect("premise: stored return exists");
    assert_eq!(stored_stops, vec![far, s.east, s.west], "premise: stored return skips Mid");

    let ls = &s.a.w.svc.lines[l as usize];
    assert!(ls.ok && !ls.running, "partly built line previews as Planned until Construct");
    assert!(ls.asymmetric, "planned service stays asymmetric");
    assert_eq!(ls.stops, vec![s.west, s.mid, s.east, far]);

    assert_eq!(s.a.construct_all(), 0, "{}", s.a.issues());
    let ls = &s.a.w.svc.lines[l as usize];
    assert!(ls.ok && ls.running, "runs whole asymmetric plan once constructed");
    assert!(ls.asymmetric, "constructed service stays asymmetric");
    assert_eq!(ls.stops, vec![s.west, s.mid, s.east, far]);
    let run1_stops: Vec<u32> = (0..ls.run_stop_count(1)).filter_map(|k| ls.stop_node(1, k)).collect();
    assert_eq!(run1_stops, vec![far, s.east, s.west], "return run follows stored return (Far, East, West), skipping Mid");
    let run1_path = ls.runs[1].piece_path(&s.a.w.net);
    assert_eq!(run1_path, stored_path, "return path matches stored return");
}

/// T-5665: asymmetry is read from `line_runs` alone, not `line_back`: clearing `line_back` on an
/// asymmetric exact or simple line leaves `exact_asymmetric` true (and `line_constructed` false).
#[test]
fn t5665_asymmetric_reads_stored_runs_without_line_back() {
    let (mut t, [a, n1, n2, s1, _s2, b]) = diamond();
    let l = t.new_line_id();
    assert_eq!(t.set_line_with_trains(l, &[a, n1, n2, b], 6, 4, 2, 30.0, 180.0, 0, 0, "Asym".into()), 0, "{}", t.issues());
    assert_eq!(t.set_line_exact(l, true), 0, "{}", t.issues());
    assert_eq!(set_exact_back_stops(&mut t, l, &[b, s1, a]), 0, "{}", t.issues());
    // T-6111: no track change without a crossover — construct any crossover auto-laid for the asymmetric return.
    if t.blueprint_cost() > 0.0 {
        assert_eq!(t.construct_all(), 0, "{}", t.issues());
    }

    // Premise: asymmetric exact line has stored return and is constructed.
    assert!(t.w.net.exact_asymmetric(l), "premise: exact line is asymmetric");
    assert!(t.w.net.line_back[l as usize].is_some(), "premise: line_back stored");
    assert!(t.w.net.line_constructed(l), "premise: line is constructed");

    // Exact line with line_back cleared stays asymmetric and is no longer constructed.
    let saved_back = t.w.net.line_back[l as usize].take();
    assert!(t.w.net.exact_asymmetric(l), "exact line stays asymmetric without line_back");
    assert!(!t.w.net.line_constructed(l), "back_built requires stored return when not runs_once");
    t.w.net.line_back[l as usize] = saved_back;

    // Switch to simple (keeps asymmetric runs): clearing line_back also leaves exact_asymmetric true.
    assert_eq!(t.set_line_exact(l, false), 0, "{}", t.issues());
    assert!(!t.line_exact(l), "premise: line is now simple");
    assert!(t.w.net.exact_asymmetric(l), "premise: simple line is asymmetric");
    assert!(t.w.net.line_back[l as usize].is_some(), "premise: simple line has line_back stored");
    let saved_simple_back = t.w.net.line_back[l as usize].take();
    assert!(t.w.net.exact_asymmetric(l), "simple line stays asymmetric without line_back");
    assert!(!t.w.net.line_constructed(l), "simple line without line_back is not constructed");
    t.w.net.line_back[l as usize] = saved_simple_back;
}

/// T-5971: clicking a platform past a shared end on an exact line prices on `choose_runs` with E21 freeing the old
/// end's departing copy, so:
/// 1. When candidate 1 routes (same outbound track at Far), the old end stays served both ways (run 0 keeps its pinned
///    platform, run 1 takes the return side) with no partway reversals.
/// 2. When the former terminus has only one platform (`OnePlat`), it keeps a stop in both runs (run 0 keeping its side
///    and platform), whether the click is refused, offers crossovers, or puts Far in one run.
#[test]
fn t5971_platform_click_past_end_keeps_old_end_both_ways() {
    use crate::track::wasm::test_util::{
        at_node, ends, free,
        scenes::{double_line, piece_near, station_named, TEMPLATE_SIDE},
    };
    let setup = || {
        let mut s = double_line();
        assert_eq!(s.a.add_route(&ends(at_node(&s.a, s.east_end), free(4500.0, 0.0)), &[], 2, false), 0, "{}", s.a.issues());
        let ext = piece_near(&s.a, 4200.0, 0.0);
        assert_eq!(s.a.add_station_as(3, ext, 4200.0, 0.0, 120, "Far".into(), TEMPLATE_SIDE, 2, 4200.0, 0.0), 0, "{}", s.a.issues());
        let far = station_named(&s.a, "Far");
        let l = s.line;
        assert_eq!(s.a.set_line_exact(l, true), 0, "{}", s.a.issues());
        let east_r0 = *s.a.w.net.line_runs(l)[0].last().expect("premise: East is run 0's end");
        assert_eq!(east_r0.node, s.east);
        (s, l, far, east_r0)
    };

    // Case 1: outbound track at Far (same side & track as East's arrival) -> Candidate 1 wins, East served both ways.
    {
        let (mut s, l, far, east_r0) = setup();
        let plats = s.a.line_platforms(l);
        let (far_side, far_place) = plats
            .chunks_exact(7)
            .find(|p| p[0] as u32 == far && p[1] as u8 == east_r0.side && Some(p[4] as u8) == east_r0.place)
            .map(|p| (p[1] as u32, p[4] as u32))
            .expect("Far has an outbound platform on the same track");

        assert_eq!(s.a.platform_stop(l, far, far_side, far_place), 0, "{}", s.a.issues());
        assert!(!s.a.line_broken(l), "line runs after extending past East by platform click");
        assert_eq!(
            s.a.line_stops(l),
            vec![s.west, s.mid, s.east, far],
            "runs={:?} offer={:?}",
            s.a.w.net.line_runs(l),
            s.a.crossover_offer_info()
        );

        let runs = s.a.w.net.line_runs(l);
        let r0_east = runs[0].iter().find(|st| st.node == s.east).expect("East stays in run 0");
        let r1_east = runs[1].iter().find(|st| st.node == s.east).expect("East stays in run 1 (served both ways)");
        assert_eq!(r0_east.side, east_r0.side, "run 0's East keeps its pinned side");
        assert_eq!(r0_east.place, east_r0.place, "run 0's East keeps its pinned place");
        assert_ne!(r1_east.side, east_r0.side, "run 1's East settles on the return side");
        let back = s.a.w.net.back_path(l).unwrap_or_default();
        assert_eq!(
            s.a.w.net.runs_partway_reversals(runs, [s.a.w.net.line_path(l), &back], false),
            0,
            "no partway reversals"
        );
    }

    // Case 2: former terminus has only ONE platform (outbound track only) -> OnePlat is never dropped from run 1;
    // it keeps a stop in both runs (run 0 keeping its side and platform), whether the click is refused, offers
    // crossovers, or puts Far in one run.
    {
        let mut a = api();
        a.set_cash(1e9);
        assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(4500.0, 0.0)), &[], 2, true), 0, "{}", a.issues());
        let e = piece_near(&a, 1500.0, 0.0);
        assert_eq!(a.add_station_as(3, e, 300.0, 0.0, 120, "West".into(), TEMPLATE_SIDE, 2, 300.0, 0.0), 0, "{}", a.issues());
        assert_eq!(a.add_station_as(3, e, 1500.0, 0.0, 120, "Mid".into(), TEMPLATE_SIDE, 2, 1500.0, 0.0), 0, "{}", a.issues());
        let e2 = piece_near(&a, 2700.0, 0.0);
        // Single platform on the south (outbound, y < 0) track only.
        assert_eq!(
            a.add_station_as(3, e2, 2700.0, 0.0, 120, "OnePlat".into(), crate::track::wasm::stations::TEMPLATE_SINGLE, 1, 2700.0, -6.0),
            0,
            "{}",
            a.issues()
        );
        let e3 = piece_near(&a, 4200.0, 0.0);
        assert_eq!(a.add_station_as(3, e3, 4200.0, 0.0, 120, "Far".into(), TEMPLATE_SIDE, 2, 4200.0, 0.0), 0, "{}", a.issues());
        let (west, mid, one_plat, far) = (
            station_named(&a, "West"),
            station_named(&a, "Mid"),
            station_named(&a, "OnePlat"),
            station_named(&a, "Far"),
        );
        let l = a.new_line_id();
        assert_eq!(a.set_line_with_trains(l, &[west, mid, one_plat], 4, 2, 1, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
        assert_eq!(a.set_line_exact(l, true), 0, "{}", a.issues());
        let end_r0 = *a.w.net.line_runs(l)[0].last().expect("premise: OnePlat is run 0's end");
        assert_eq!(end_r0.node, one_plat);

        let plats = a.line_platforms(l);
        let (far_side, far_place) = plats
            .chunks_exact(7)
            .find(|p| p[0] as u32 == far && p[1] as u8 == end_r0.side && Some(p[4] as u8) == end_r0.place)
            .map(|p| (p[1] as u32, p[4] as u32))
            .expect("Far has an outbound platform on the same track");

        let _code = a.platform_stop(l, far, far_side, far_place);
        let runs = a.w.net.line_runs(l);
        let r0_op = runs[0].iter().find(|st| st.node == one_plat).expect("OnePlat stays in run 0");
        assert!(runs[1].iter().any(|st| st.node == one_plat), "OnePlat stays in run 1: {runs:?}");
        assert_eq!((r0_op.side, r0_op.place), (end_r0.side, end_r0.place), "run 0's OnePlat keeps its side and platform");
    }
}

/// T-6017 (R22, R48): a station click (`add_stop`) on an exact line pins the new stop at the side and platform it
/// first runs at; making another platform cheaper moves a non-exact copy but keeps the exact stop fixed; removing the
/// way into that platform breaks the exact line instead of moving it.
#[test]
fn t6017_exact_station_click_pins_and_breaks() {
    let s = crate::track::wasm::test_util::scenes::straight(4, 3600.0, &[(600.0, "A"), (1800.0, "B"), (3000.0, "C")]);
    let (mut t, a, b, c) = (s.a, s.stations[0], s.stations[1], s.stations[2]);

    let exact_id = t.new_line_id();
    assert_eq!(t.set_line_with_trains(exact_id, &[a, c], 4, 2, 0, 30.0, 180.0, 0, 0, "E".into()), 0, "{}", t.issue_text());
    assert_eq!(t.set_line_exact(exact_id, true), 0, "{}", t.issue_text());
    assert_eq!(t.add_stop(exact_id, b), 0, "{}", t.issue_text());

    let ne_id = t.new_line_id();
    assert_eq!(t.set_line_with_trains(ne_id, &[a, c], 4, 2, 0, 30.0, 180.0, 0, 0, "N".into()), 0, "{}", t.issue_text());
    assert_eq!(t.add_stop(ne_id, b), 0, "{}", t.issue_text());

    // After add_stop on the exact line, B is pinned in both runs with side and platform set.
    let b0 = t.w.net.line_runs(exact_id)[0].iter().find(|rs| rs.node == b).copied().expect("B in exact run 0");
    let b1 = t.w.net.line_runs(exact_id)[1].iter().find(|rs| rs.node == b).copied().expect("B in exact run 1");
    assert!(b0.is_pinned() && b0.side < 2 && b0.place.is_some(), "exact B run 0 pinned: {b0:?}");
    assert!(b1.is_pinned() && b1.side < 2 && b1.place.is_some(), "exact B run 1 pinned: {b1:?}");

    // Move A and C on run 0 to the other eastbound platform so another platform at B is straight and cheaper.
    let pick_alt = |t: &mut TrackApi, l: u32, st: u32, side: u8, cur: Option<u8>| {
        let alt = t.w.net.side_places(st, side).into_iter().find(|&p| Some(p) != cur).expect("2+ platforms on side");
        let code = t.platform_stop(l, st, side as u32, alt as u32);
        if code != 0 && !t.crossover_offer_info().is_empty() {
            assert_eq!(t.accept_crossover_offer(), 0, "{}", t.issue_text());
        } else {
            assert_eq!(code, 0, "{}", t.issue_text());
        }
    };
    let ne_b0_before = t.w.net.line_runs(ne_id)[0].iter().find(|rs| rs.node == b).copied().unwrap();
    let ne_a0 = t.w.net.line_runs(ne_id)[0][0];
    let ne_c0 = *t.w.net.line_runs(ne_id)[0].last().unwrap();
    pick_alt(&mut t, ne_id, a, ne_a0.side, ne_a0.place);
    pick_alt(&mut t, ne_id, c, ne_c0.side, ne_c0.place);
    let ne_b0_after = t.w.net.line_runs(ne_id)[0].iter().find(|rs| rs.node == b).copied().unwrap();
    assert_ne!(ne_b0_after.place, ne_b0_before.place, "premise: non-exact copy moves B to the cheaper platform");

    let ex_a0 = t.w.net.line_runs(exact_id)[0][0];
    let ex_c0 = *t.w.net.line_runs(exact_id)[0].last().unwrap();
    pick_alt(&mut t, exact_id, a, ex_a0.side, ex_a0.place);
    pick_alt(&mut t, exact_id, c, ex_c0.side, ex_c0.place);
    let b0_after = t.w.net.line_runs(exact_id)[0].iter().find(|rs| rs.node == b).copied().unwrap();
    assert!(b0_after.is_pinned(), "exact B stays pinned");
    assert_eq!((b0_after.side, b0_after.place), (b0.side, b0.place), "exact B keeps its side and platform");

    // Flip the track serving B's pinned platform to the opposite one-way direction: exact line breaks instead of moving.
    let arr_p = t.w.net.line_path(exact_id).iter().copied().find(|&p| t.w.net.path_nodes(p).1 == b).expect("path arrives at B");
    let (e, key) = (crate::track::net::path_edge(arr_p), crate::track::net::path_key(arr_p));
    let slot = t.w.net.edge_recs[e as usize].recs().iter().position(|r| r.key == key).expect("slot of pinned track") as u8;
    let opp = if crate::track::net::path_dir(arr_p) == 0 { crate::track::compile::WAY_BA } else { crate::track::compile::WAY_AB };
    assert_eq!(t.set_tracks_way(&[e], &[slot], &[opp]), 0, "{}", t.issue_text());
    assert!(t.line_broken(exact_id), "exact line shows broken when its pinned platform loses its way in");
    assert!(t.w.net.check_line(exact_id).is_err(), "check_line errs on broken exact line");
}

/// Every stop of `before` at another station stays in `after`, in the same run and order, with the same node, serves,
/// side, platform and pin.
fn others_kept(before: &crate::track::runs::Runs, after: &crate::track::runs::Runs, station: u32) {
    for r in 0..2 {
        let want: Vec<crate::track::runs::RunStop> = before[r].iter().copied().filter(|s| s.node != station).collect();
        let got: Vec<crate::track::runs::RunStop> = after[r].iter().copied().filter(|s| s.node != station).collect();
        assert_eq!(got, want, "run {r} stops other than station {station} changed");
    }
}

/// T-6019 (R22, audit row 1): on an exact line on a double with no crossovers, clicking the other track's platform at
/// East never moves West; the click is either refused (runs unchanged) or offers crossovers whose acceptance keeps West
/// unchanged and moves East to the clicked platform.
#[test]
fn t6019_exact_end_click_keeps_far_end() {
    use crate::track::wasm::test_util::{api_no_auto, live, scenes::straight_on};
    let mut s = straight_on(api_no_auto(), 2, 3000.0, &[(300.0, "West"), (1500.0, "Mid"), (2700.0, "East")]);
    let (west, east) = (s.stations[0], s.stations[2]);
    for e in live(&s.a) {
        assert_eq!(s.a.set_tracks_way(&[e, e], &[0, 1], &[crate::track::compile::WAY_AB | crate::track::compile::WAY_BA; 2]), 0, "{}", s.a.issues());
    }
    let l = s.a.new_line_id();
    assert_eq!(s.a.set_line_with_trains(l, &[west, east], 4, 2, 1, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", s.a.issues());
    assert_eq!(s.a.set_line_exact(l, true), 0, "{}", s.a.issues());

    let before = s.a.w.net.line_runs(l).clone();
    let east_r0 = *before[0].last().expect("East is run 0's end");
    assert_eq!(east_r0.node, east);
    let other_place = s.a.w.net.side_places(east, east_r0.side).into_iter().find(|&p| Some(p) != east_r0.place).expect("East has 2 platforms on side");

    let code = s.a.platform_stop(l, east, east_r0.side as u32, other_place as u32);
    let offer = !s.a.crossover_offer_info().is_empty();
    assert!(code != 0 || offer, "without crossovers, East click must be refused or offer crossovers (runs={:?})", s.a.w.net.line_runs(l));
    others_kept(&before, s.a.w.net.line_runs(l), east);
    if !offer {
        assert_eq!(s.a.w.net.line_runs(l), &before, "refused click leaves runs unchanged");
    } else {
        assert_eq!(s.a.accept_crossover_offer(), 0, "{}", s.a.issues());
        assert!(!s.a.line_broken(l), "line runs after accepting crossover offer");
        let after = s.a.w.net.line_runs(l);
        others_kept(&before, after, east);
        let east_after = *after[0].last().expect("East stays run 0's end");
        assert_eq!((east_after.side, east_after.place), (east_r0.side, Some(other_place)), "East moved to clicked platform");
    }
}

/// T-6030 (R22): extending an exact line past a shared end turns the former end into a through stop;
/// run 0's Mid keeps its side, place and pin, run 1's Mid is Pinned on its arriving side from East,
/// and both shared ends store their departing copy as Auto.
#[test]
fn t6030_shared_end_pin_stored_once() {
    use crate::track::wasm::test_util::{api_no_auto, live, scenes::straight_on};
    let mut s = straight_on(api_no_auto(), 2, 3000.0, &[(300.0, "West"), (1500.0, "Mid"), (2700.0, "East")]);
    let (west, mid, east) = (s.stations[0], s.stations[1], s.stations[2]);
    for e in live(&s.a) {
        assert_eq!(s.a.set_tracks_way(&[e, e], &[0, 1], &[crate::track::compile::WAY_AB | crate::track::compile::WAY_BA; 2]), 0, "{}", s.a.issues());
    }
    let l = s.a.new_line_id();
    assert_eq!(s.a.set_line_with_trains(l, &[west, mid], 4, 2, 1, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", s.a.issues());
    assert_eq!(s.a.set_line_exact(l, true), 0, "{}", s.a.issues());

    let mid_before = *s.a.w.net.line_runs(l)[0].last().expect("Mid is run 0's end");
    assert_eq!(mid_before.node, mid);
    let east_side = mid_before.side;
    let east_place = mid_before.place.unwrap_or_else(|| s.a.w.net.side_places(east, east_side)[0]);
    assert_eq!(s.a.platform_stop(l, east, east_side as u32, east_place as u32), 0, "{}", s.a.issues());

    let runs = s.a.w.net.line_runs(l);
    let r0_mid = runs[0].iter().find(|rs| rs.node == mid).copied().expect("Mid in run 0");
    let r1_mid = runs[1].iter().find(|rs| rs.node == mid).copied().expect("Mid in run 1");
    assert_eq!((r0_mid.side, r0_mid.place, r0_mid.is_pinned()), (mid_before.side, mid_before.place, true), "run 0 Mid keeps its side, place and pin");
    assert!(r1_mid.is_pinned(), "run 1 Mid is Pinned");
    assert_eq!(r1_mid.side, 1 - mid_before.side, "run 1 Mid is on the side arriving from East");
    assert!(!runs[0][0].is_pinned(), "run 0's first (departing copy) is Auto");
    assert!(!runs[1][0].is_pinned(), "run 1's first (departing copy) is Auto");
}

/// T-6019 (R22, audit row 4): on an exact line, clicking a mid stop's other platform when existing track reaches it
/// only by reversing partway takes the click directly (no refusal or crossover offer), keeps all other stops fixed, and
/// increases partway reversals.
#[test]
fn t6019_exact_platform_click_allows_partway_reversal() {
    use crate::track::wasm::test_util::{api_no_auto, draw_xo, live, scenes::straight_on};
    let mut s = straight_on(api_no_auto(), 2, 3000.0, &[(300.0, "West"), (1500.0, "Mid"), (2700.0, "East")]);
    let (west, mid, east) = (s.stations[0], s.stations[1], s.stations[2]);
    for e in live(&s.a) {
        assert_eq!(s.a.set_tracks_way(&[e, e], &[0, 1], &[crate::track::compile::WAY_AB | crate::track::compile::WAY_BA; 2]), 0, "{}", s.a.issues());
    }
    // One crossover west of Mid and none east of Mid, so reaching Mid's other track from West and continuing to East
    // on the original track is possible on existing track only by reversing partway.
    draw_xo(&mut s.a, 900.0, -2.0, 1050.0, 2.0);

    let l = s.a.new_line_id();
    assert_eq!(s.a.set_line_with_trains(l, &[west, mid, east], 4, 2, 1, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", s.a.issues());
    assert_eq!(s.a.set_line_exact(l, true), 0, "{}", s.a.issues());

    let before = s.a.w.net.line_runs(l).clone();
    let back_before = s.a.w.net.back_path(l).unwrap_or_default();
    let rev_before = s.a.w.net.runs_partway_reversals(&before, [s.a.w.net.line_path(l), &back_before], false);
    let mid_r0 = before[0].iter().find(|st| st.node == mid).copied().expect("Mid in run 0");
    let other_place = s.a.w.net.side_places(mid, mid_r0.side).into_iter().find(|&p| Some(p) != mid_r0.place).expect("Mid has 2 platforms on side");

    let code = s.a.platform_stop(l, mid, mid_r0.side as u32, other_place as u32);
    assert_eq!(code, 0, "click should succeed on existing track (offer={:?}, issues={})", s.a.crossover_offer_info(), s.a.issues());
    assert!(!s.a.line_broken(l), "line runs after click");
    let after = s.a.w.net.line_runs(l);
    others_kept(&before, after, mid);
    let mid_after = after[0].iter().find(|st| st.node == mid).copied().expect("Mid stays in run 0");
    assert_eq!((mid_after.side, mid_after.place), (mid_r0.side, Some(other_place)), "Mid moved to clicked platform");
    let back_after = s.a.w.net.back_path(l).unwrap_or_default();
    let rev_after = s.a.w.net.runs_partway_reversals(after, [s.a.w.net.line_path(l), &back_after], false);
    assert!(rev_after > rev_before, "partway reversals increased ({rev_before} -> {rev_after})");
}

/// T-6013: for every row of `line_platforms(l)`, `platform_reach` says Ok (1) iff a click on a loaded copy succeeds
/// or leaves a crossover offer.
fn rows_match_clicks(t: &mut TrackApi, l: u32, label: &str) {
    let rows = t.line_platforms(l);
    assert!(!rows.is_empty(), "{label}: line_platforms must be non-empty");
    let snap = t.save();
    let mut stations: Vec<u32> = rows.chunks_exact(7).map(|c| c[0] as u32).collect();
    stations.sort_unstable();
    stations.dedup();
    let mut reach_map = std::collections::HashMap::new();
    for s in stations {
        for r in t.platform_reach(l, s).chunks_exact(REACH_STRIDE) {
            reach_map.insert((s, r[0] as u8, r[1] as u32), r[2] as u8);
        }
    }
    for c in rows.chunks_exact(7) {
        let (s, side, on, place) = (c[0] as u32, c[1] as u8, c[3] == 1.0, c[4] as u32);
        let why = *reach_map.get(&(s, side, place)).unwrap_or_else(|| panic!("{label}: missing reach for ({s}, {side}, {place})"));
        let mut probe = api();
        assert!(probe.load(&snap));
        probe.set_cash(1e9);
        let code = probe.platform_stop(l, s, side as u32, place);
        let offer = !probe.crossover_offer_info().is_empty();
        assert_eq!(
            why == 1,
            code == 0 || offer,
            "{label}: s={s} side={side} place={place} on={on}: reach={why} code={code} offer={offer} issues={}",
            probe.issues()
        );
    }
}

/// T-6013 Test A: on a turned exact line (balloon), platform circles show and match clicks; each heading circle at
/// a stem station puts it on the leg arriving that way; clicking Tail past the stem end grows the stem and settles
/// First's way-out stop while keeping First's way-back pin.
#[test]
fn t6013_circle_on_turned_exact_line_picks_its_leg() {
    use crate::track::runs::{Pin, exact_closed};
    use crate::track::wasm::test_util::{ends, free, scenes};

    let (mut s, b) = super::turn_tests::teardrop();
    s.a.set_auto_crossovers(true);
    let stem = scenes::piece_near(&s.a, 1100.0, 0.0);
    assert_eq!(s.a.add_route(&ends([2.0, stem as f64, 1100.0, 0.0, 0.0], free(1700.0, 1800.0)), &[], 2, false), 0, "{}", s.a.issues());
    let branch_piece = scenes::piece_near(&s.a, 1450.0, 1050.0);
    assert_eq!(
        s.a.add_station_as(3, branch_piece, 1450.0, 1050.0, 120, "Branch".into(), scenes::TEMPLATE_SIDE, 2, 1450.0, 1050.0),
        0,
        "{}",
        s.a.issues()
    );
    let branch = scenes::station_named(&s.a, "Branch");
    let stem_mid_piece = scenes::piece_near(&s.a, 1900.0, 0.0);
    assert_eq!(
        s.a.add_station_as(3, stem_mid_piece, 1900.0, 0.0, 120, "Stem".into(), scenes::TEMPLATE_SIDE, 2, 1900.0, 0.0),
        0,
        "{}",
        s.a.issues()
    );
    let stem_st = scenes::station_named(&s.a, "Stem");
    let tail_piece = scenes::piece_near(&s.a, 200.0, 0.0);
    assert_eq!(
        s.a.add_station_as(3, tail_piece, 200.0, 0.0, 120, "Tail".into(), scenes::TEMPLATE_SINGLE, 1, 200.0, 0.0),
        0,
        "{}",
        s.a.issues()
    );
    let tail = scenes::station_named(&s.a, "Tail");

    let bl = s.a.new_line_id();
    assert_eq!(s.a.set_line_with_trains(bl, &[s.first, branch], 6, 4, 2, 30.0, 180.0, 0, 0, "B".into()), 0, "{}", s.a.issues());
    assert_eq!(s.a.construct_all(), 0, "{}", s.a.issues());

    let id = s.a.new_line_id();
    assert_eq!(s.a.set_line_with_trains(id, &[s.first, b, s.mid, s.k], 6, 4, 2, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", s.a.issues());
    if s.a.blueprint_cost() > 0.0 {
        assert_eq!(s.a.construct_all(), 0, "{}", s.a.issues());
    }
    assert_eq!(s.a.turn_end(id, s.mid), 0, "{}", s.a.issues());
    assert_eq!(s.a.set_line_one_way(id, true), 0, "{}", s.a.issues());
    assert_eq!(s.a.w.net.line_stops(id), &[s.first, b, s.mid, s.k, s.mid, b, s.first]);
    assert_eq!(s.a.set_line_exact(id, true), 0, "{}", s.a.issues());

    rows_match_clicks(&mut s.a, id, "balloon exact");

    let before = s.a.w.net.line_runs(id).clone();
    let stem_rows: Vec<(u8, u32)> = [0u8, 1]
        .into_iter()
        .map(|side| {
            let place = s.a.w.net.side_places(stem_st, side).first().copied().map_or(255u32, |p| p as u32);
            assert!(
                s.a.line_platforms(id)
                    .chunks_exact(7)
                    .any(|c| c[0] as u32 == stem_st && c[1] as u8 == side && c[4] as u32 == place),
                "Stem emits row for side={side} place={place}"
            );
            (side, place)
        })
        .collect();

    let snap = s.a.save();
    let mut removed = api();
    assert!(removed.load(&snap));
    removed.set_cash(1e9);
    assert_eq!(removed.remove_exact_stop(id, 0, 3), 0, "{}", removed.issues());
    removed.settle_owed();
    let net = &removed.w.net;
    let line = &removed.w.svc.lines[id as usize];
    assert_eq!(line.stops, net.line_stops(id));
    assert_eq!(line.stops, [s.first, b, s.mid, b, s.first]);
    assert_eq!(net.line_runs(id)[0].len(), 6);
    let run = &line.runs[0];
    let visits: Vec<_> = run.visits().filter(|v| v.row == 2).collect();
    assert_eq!(visits.len(), 2);
    assert!(visits[0].idx < visits[1].idx);
    for p in std::iter::once(&run.free).chain(run.prof.iter().filter(|p| !p.arr.is_empty())) {
        assert_eq!(p.arr.len(), line.stops.len());
        assert_eq!(p.dep.len(), line.stops.len());
        let first = visits[0].s + visits[0].jump;
        let last = visits[1].s + visits[1].jump;
        assert_eq!(p.arr[2], p.phases.iter().find(|phase| phase.s == first && phase.v == 0.0).unwrap().t);
        assert_eq!(p.dep[2], crate::track::profile::time_at(&p.phases, last));
    }
    let mut halves = vec![];
    for &(side, place) in &stem_rows {
        let mut a = api();
        assert!(a.load(&snap));
        a.set_cash(1e9);
        let edges_before = a.w.net.edge_count();
        assert_eq!(a.platform_stop(id, stem_st, side as u32, place), 0, "side={side}: {}", a.issues());
        assert_eq!(a.w.net.edge_count(), edges_before, "side={side}: lays no edge");
        let after = a.w.net.line_runs(id);
        assert!(after[1].is_empty(), "side={side}: run 1 stays empty");
        assert!(exact_closed(&after[0]), "side={side}: line stays closed");
        others_kept(&before, after, stem_st);
        let pos = after[0].iter().position(|rs| rs.node == stem_st).expect("Stem added to run 0");
        let k_pos = after[0].iter().position(|rs| rs.node == s.k).expect("K stays in run 0");
        let rs = after[0][pos];
        assert_eq!(rs.pin, Pin::Pinned, "side={side}: Stem pinned");
        assert_eq!(rs.side, side, "side={side}: Stem pinned at clicked side");
        assert_eq!(rs.place, (place < 255).then_some(place as u8), "side={side}: Stem pinned at clicked place");
        halves.push(pos < k_pos);
    }
    assert_ne!(halves[0], halves[1], "Stem's two heading circles land in opposite halves of run 0");

    // Tail stem growth: click Tail's westbound circle (arriving from First).
    let first_back_before = *before[0].last().expect("First closing copy");
    let tail_row = s.a.line_platforms(id)
        .chunks_exact(7)
        .find(|c| c[0] as u32 == tail && c[1] as u8 == first_back_before.side)
        .map(|c| (c[1] as u8, c[4] as u32))
        .expect("Tail has a platform circle arriving from First");
    let tail_code = s.a.platform_stop(id, tail, tail_row.0 as u32, tail_row.1);
    assert_eq!(tail_code, 0, "Tail click taken: {}", s.a.issues());
    let after_tail = s.a.w.net.line_runs(id);
    assert!(exact_closed(&after_tail[0]), "stem-grown balloon stays closed");
    assert!(s.a.w.net.line_data(id).unwrap().balloon(), "stem-grown line stays a balloon");
    assert_eq!(after_tail[0].first().map(|x| x.node), Some(tail), "Tail is first stop");
    assert_eq!(after_tail[0].last().map(|x| x.node), Some(tail), "Tail is closing stop");
    let first_out = after_tail[0][1];
    let first_back = after_tail[0][after_tail[0].len() - 2];
    assert_eq!(first_back, first_back_before, "First's way-back visit keeps its pin and platform");
    assert_eq!(first_out.node, s.first, "First is second stop on way out");
    assert_eq!(first_out.pin, Pin::Pinned, "First's way-out visit is settled and pinned");
    assert_ne!(first_out.side, first_back.side, "First's way-out visit serves the way out");
}

/// T-6013 Test B: on a two-way ring (exact and normal), the start station lights one circle per lap (and 1 on a
/// one-way ring), a new station's circles add it into the lap arriving that way with accurate `pin`, clicking a lit
/// start-station circle removes it from that lap only keeping the lap closed, and a normal ring keeps a one-way
/// platform choice across later edits.
#[test]
fn t6013_circle_on_ring() {
    use crate::track::runs::exact_closed;

    for exact in [true, false] {
        let mut a = api();
        a.set_cash(1e9);
        assert_eq!(a.add_route(&[0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 1000.0, 0.0, -1.0], &[], 2, false), 0, "{}", a.issues());
        let nb = a.route_end();
        let na = (0..a.w.net.node_count() as u32).find(|&n| a.w.net.node_ok(n) && n != nb).unwrap();
        assert_eq!(a.add_route(&[1.0, nb as f64, 0.0, 0.0, 0.0, 0.0, 0.0, 1000.0, 2000.0, -1.0], &[2000.0, 1000.0], 2, false), 0, "{}", a.issues());
        let nc = a.route_end();
        assert_eq!(a.add_route(&[1.0, nc as f64, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2000.0, -1.0], &[], 2, false), 0, "{}", a.issues());
        let nd = a.route_end();
        assert_eq!(a.add_route(&[1.0, nd as f64, 0.0, 0.0, 0.0, 1.0, na as f64, 0.0, 0.0, 0.0], &[-1000.0, 1000.0], 2, false), 0, "{}", a.issues());
        for (i, s) in [na, nb, nc, nd].into_iter().enumerate() {
            assert_eq!(a.add_station(1, s, 0.0, 0.0, 120, format!("L{i}")), 0, "{}", a.issues());
        }
        let bottom = crate::track::wasm::test_util::scenes::piece_near(&a, 500.0, 0.0);
        assert_eq!(a.add_station(3, bottom, 500.0, 0.0, 120, "Mid1".into()), 0, "{}", a.issues());
        let ne = crate::track::wasm::test_util::scenes::station_named(&a, "Mid1");
        let top = crate::track::wasm::test_util::scenes::piece_near(&a, 500.0, 2000.0);
        assert_eq!(a.add_station(3, top, 500.0, 2000.0, 120, "Mid2".into()), 0, "{}", a.issues());
        let nf = crate::track::wasm::test_util::scenes::station_named(&a, "Mid2");

        let l = a.new_line_id();
        assert_eq!(a.set_line_with_trains(l, &[na, nb, nc, nd, na], 6, 4, 2, 30.0, 180.0, 0, 0, "Loop".into()), 0, "{}", a.issues());
        if exact {
            assert_eq!(a.set_line_exact(l, true), 0, "{}", a.issues());
        }

        // Start station lights one circle per lap (2 on two-way ring, 1 on one-way ring).
        let lit_at = |api: &TrackApi, st: u32| -> Vec<(u8, u32, f64)> {
            api.line_platforms(l)
                .chunks_exact(7)
                .filter(|c| c[0] as u32 == st && c[3] == 1.0)
                .map(|c| (c[1] as u8, c[4] as u32, c[6]))
                .collect()
        };
        assert_eq!(lit_at(&a, na).len(), 2, "exact={exact}: start station lights 1 circle per lap");
        let visits_both: Vec<(u8, u32)> = a.line_visits(l).chunks_exact(7).map(|c| (c[0] as u8, c[2] as u32)).collect();
        assert!(visits_both.iter().any(|&(r, _)| r == 0) && visits_both.iter().any(|&(r, _)| r == 1), "exact={exact}: two-way ring line_visits holds both laps");
        {
            let mut ow = api();
            assert!(ow.load(&a.save()));
            ow.set_cash(1e9);
            assert_eq!(ow.set_line_one_way(l, true), 0, "{}", ow.issues());
            assert_eq!(lit_at(&ow, na).len(), 1, "exact={exact}: one-way ring start station lights 1 circle");
            let visits_one: Vec<u8> = ow.line_visits(l).chunks_exact(7).map(|c| c[0] as u8).collect();
            assert!(!visits_one.is_empty() && visits_one.iter().all(|&r| r == 0), "exact={exact}: one-way ring line_visits holds run 0 only");
        }

        rows_match_clicks(&mut a, l, if exact { "ring exact" } else { "ring normal" });

        // Each heading circle of `ne` adds it into the lap arriving that way.
        let before = a.w.net.line_runs(l).clone();
        let ne_rows: Vec<(u8, u32)> = [0u8, 1]
            .into_iter()
            .map(|side| {
                let place = a.w.net.side_places(ne, side).first().copied().map_or(255u32, |p| p as u32);
                (side, place)
            })
            .collect();
        let snap = a.save();
        let mut added_runs = vec![];
        for &(side, place) in &ne_rows {
            let mut p = api();
            assert!(p.load(&snap));
            p.set_cash(1e9);
            assert_eq!(p.platform_stop(l, ne, side as u32, place), 0, "exact={exact} side={side}: {}", p.issues());
            let after = p.w.net.line_runs(l);
            assert!(exact_closed(&after[0]) && exact_closed(&after[1]), "exact={exact}: both laps stay closed");
            let in0 = after[0].iter().any(|s| s.node == ne);
            let in1 = after[1].iter().any(|s| s.node == ne);
            assert_ne!(in0, in1, "exact={exact} side={side}: ne added to one lap only (in0={in0}, in1={in1})");
            assert_eq!(lit_at(&p, ne), vec![(side, place, 1.0)], "exact={exact} side={side}: ne row reports Pinned (1.0)");
            if exact {
                others_kept(&before, after, ne);
            }
            added_runs.push(if in0 { 0usize } else { 1usize });
            if !exact {
                // One more station click elsewhere leaves `ne` in that lap only (`one` kept).
                assert_eq!(p.add_stop(l, nf), 0, "add nf on normal ring: {}", p.issues());
                let after2 = p.w.net.line_runs(l);
                assert_eq!(after2[0].iter().any(|s| s.node == ne), in0, "normal ring keeps ne in its lap (r0)");
                assert_eq!(after2[1].iter().any(|s| s.node == ne), in1, "normal ring keeps ne in its lap (r1)");
            }
        }
        assert_ne!(added_runs[0], added_runs[1], "exact={exact}: ne's two circles land in opposite laps");

        // Clicking the lit run-1 circle at start station `na` takes it off run 1 only, keeping run 1 closed,
        // and leaves `na` with only 1 lit circle.
        let r1_na = *before[1].last().expect("na closes run 1");
        let r1_place = r1_na.place.map_or(255u32, |p| p as u32);
        assert_eq!(a.platform_stop(l, na, r1_na.side as u32, r1_place), 0, "exact={exact}: off r1 na: {}", a.issues());
        let after_off = a.w.net.line_runs(l);
        assert!(after_off[0].iter().any(|s| s.node == na), "exact={exact}: na stays on run 0");
        assert!(!after_off[1].iter().any(|s| s.node == na), "exact={exact}: na removed from run 1");
        assert!(exact_closed(&after_off[0]) && exact_closed(&after_off[1]), "exact={exact}: both laps stay closed");
        assert_eq!(lit_at(&a, na).len(), 1, "exact={exact}: start station lights 1 circle after run-1 removal");
    }
}

/// T-6013 review fix 1: moving a ring's start station to another track serving its arrival direction succeeds,
/// pins the closing copy at the new place, and refills the first copy to leave from that same track.
#[test]
fn t6013_ring_start_station_move() {
    use crate::track::compile::{WAY_AB, WAY_BA};
    use crate::track::runs::Pin;
    use crate::track::wasm::test_util::live;

    let mut a = api();
    a.set_cash(1e9);
    a.set_auto_crossovers(true);
    assert_eq!(a.add_route(&[0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 1000.0, 0.0, -1.0], &[], 2, false), 0, "{}", a.issues());
    let nb = a.route_end();
    let na = (0..a.w.net.node_count() as u32).find(|&n| a.w.net.node_ok(n) && n != nb).unwrap();
    assert_eq!(a.add_route(&[1.0, nb as f64, 0.0, 0.0, 0.0, 0.0, 0.0, 1000.0, 2000.0, -1.0], &[2000.0, 1000.0], 2, false), 0, "{}", a.issues());
    let nc = a.route_end();
    assert_eq!(a.add_route(&[1.0, nc as f64, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2000.0, -1.0], &[], 2, false), 0, "{}", a.issues());
    let nd = a.route_end();
    assert_eq!(a.add_route(&[1.0, nd as f64, 0.0, 0.0, 0.0, 1.0, na as f64, 0.0, 0.0, 0.0], &[-1000.0, 1000.0], 2, false), 0, "{}", a.issues());
    for (i, s) in [na, nb, nc, nd].into_iter().enumerate() {
        assert_eq!(a.add_station(1, s, 0.0, 0.0, 120, format!("L{i}")), 0, "{}", a.issues());
    }
    for e in live(&a) {
        assert_eq!(a.set_tracks_way(&[e, e], &[0, 1], &[WAY_AB | WAY_BA; 2]), 0, "{}", a.issues());
    }
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &[na, nb, nc, nd, na], 6, 4, 2, 30.0, 180.0, 0, 0, "Loop".into()), 0, "{}", a.issues());
    assert_eq!(a.set_line_one_way(l, true), 0, "{}", a.issues());
    assert_eq!(a.set_line_exact(l, true), 0, "{}", a.issues());

    let closing_before = *a.w.net.line_runs(l)[0].last().expect("closing stop");
    let other_place = a
        .w
        .net
        .side_places(na, closing_before.side)
        .into_iter()
        .find(|&p| Some(p) != closing_before.place)
        .expect("na has 2 platforms on closing side");

    assert_eq!(a.platform_stop(l, na, closing_before.side as u32, other_place as u32), 0, "move ring start: {}", a.issues());
    let runs = a.w.net.line_runs(l);
    let first = runs[0][0];
    let last = *runs[0].last().unwrap();
    assert_eq!((last.pin, last.side, last.place), (Pin::Pinned, closing_before.side, Some(other_place)), "closing copy pinned at new place");
    assert_eq!(first.place, Some(other_place), "first copy refilled to leave from the same track");
    assert_ne!(first.side, last.side, "first copy holds leave side");
}

/// T-6082 (R55): reversing both tracks of a double marks them set, so Mid keeps both sides while an exact line is
/// offered no opposite-direction circle on slot 0 (which was offered while automatic) and clicking the other track's
/// circle leaves both tracks' ways unchanged.
#[test]
fn t6080_reversed_double_keeps_its_way() {
    use crate::track::compile::WAY_AB;

    let mut s = crate::track::wasm::test_util::scenes::double_line();
    assert_eq!(s.a.remove_line(s.line), 0, "{}", s.a.issues());
    let orig = s.a.w.net.slot_ways(s.main);
    assert_ne!(orig[0], orig[1], "double starts with opposite ways");

    let l = s.a.new_line_id();
    assert_eq!(s.a.set_line_with_trains(l, &[], 4, 2, 0, 30.0, 180.0, 0, 0, "Exact".into()), 0, "{}", s.a.issues());
    assert_eq!(s.a.set_line_exact(l, true), 0, "{}", s.a.issues());

    let k0 = s.a.w.net.edge_recs[s.main as usize].recs()[0].key;
    let k1 = s.a.w.net.edge_recs[s.main as usize].recs()[1].key;
    let mid_places = |api: &TrackApi, side: u8| -> Vec<u8> {
        api.line_platforms(l)
            .chunks_exact(7)
            .filter(|c| c[0] as u32 == s.mid && c[1] as u8 == side)
            .map(|c| c[4] as u8)
            .collect()
    };

    // Before reversing, Mid offers the opposite circle on slot 0 of the automatic double.
    let orig_opp0: u8 = if orig[0] == WAY_AB { 1 } else { 0 };
    assert!(mid_places(&s.a, orig_opp0).contains(&k0), "automatic double offers opposite circle on slot 0");

    // Reverse both tracks so Mid keeps a platform on each side and both tracks are set.
    assert_eq!(s.a.set_tracks_way(&[s.main, s.main], &[0, 1], &[orig[1], orig[0]]), 0, "{}", s.a.issues());
    assert!(s.a.w.net.edge_recs[s.main as usize].recs().iter().all(|r| r.set), "both reversed tracks are set");

    let opp_of_slot0: u8 = if orig[1] == WAY_AB { 1 } else { 0 };
    let offered = mid_places(&s.a, opp_of_slot0);
    assert!(!offered.contains(&k0), "no opposite circle offered on reversed set slot 0: {offered:?}");
    assert!(offered.contains(&k1), "circle offered on slot 1 carrying that direction: {offered:?}");

    assert_eq!(s.a.platform_stop(l, s.mid, opp_of_slot0 as u32, k1 as u32), 0, "{}", s.a.issues());
    assert_eq!(s.a.w.net.slot_ways(s.main), vec![orig[1], orig[0]], "swapped ways stay unchanged");
    assert!(s.a.w.net.edge_recs[s.main as usize].recs().iter().all(|r| r.set), "both tracks stay set");
}

/// T-6119 (D5): an exact-stop click against an automatic track opens that direction without setting it.
#[test]
fn t6119_exact_stop_opens_without_setting() {
    use crate::track::compile::{WAY_AB, WAY_BA};

    for rh in [true, false] {
        let mut s = crate::track::wasm::test_util::scenes::double_line();
        assert_eq!(s.a.remove_line(s.line), 0, "{}", s.a.issues());
        if !rh {
            s.a.w.net.right_hand = false;
            s.a.w.reload();
        }
        let orig = s.a.w.net.slot_ways(s.main);
        let want_side: u8 = if orig[0] == WAY_AB { 1 } else { 0 };
        let want_bit = if want_side == 0 { WAY_AB } else { WAY_BA };
        let k0 = s.a.w.net.edge_recs[s.main as usize].recs()[0].key;

        let l = s.a.new_line_id();
        assert_eq!(s.a.set_line_with_trains(l, &[], 4, 2, 0, 30.0, 180.0, 0, 0, "Exact".into()), 0, "{}", s.a.issues());
        assert_eq!(s.a.set_line_exact(l, true), 0, "{}", s.a.issues());
        assert_eq!(s.a.platform_stop(l, s.mid, want_side as u32, k0 as u32), 0, "{}", s.a.issues());

        let r0 = s.a.w.net.edge_recs[s.main as usize].recs()[0];
        let r1 = s.a.w.net.edge_recs[s.main as usize].recs()[1];
        assert_eq!(s.a.w.net.slot_ways(s.main)[0], WAY_AB | WAY_BA, "rh={rh}: slot 0 runs both ways");
        assert!(!r0.set, "rh={rh}: slot 0 stays unset");
        assert_eq!(s.a.w.net.edge_recs[s.main as usize].ways(rh)[0], orig[0], "rh={rh}: laid way unchanged");
        assert_eq!(r0.opened, want_bit, "rh={rh}: opened holds the clicked bit");
        assert_eq!(s.a.w.net.slot_ways(s.main)[1], orig[1], "rh={rh}: slot 1 unchanged");
        assert!(!r1.set && r1.opened == 0, "rh={rh}: slot 1 record unchanged");
    }
}

/// T-6119 (D5): moving stops off an opened track closes it once no line uses it; undo reopens, redo closes;
/// deleting the sole using line closes it too.
#[test]
fn t6119_corrected_stop_closes_it() {
    use crate::track::compile::{WAY_AB, WAY_BA};

    for rh in [true, false] {
        let mut s = crate::track::wasm::test_util::scenes::double_line();
        assert_eq!(s.a.remove_line(s.line), 0, "{}", s.a.issues());
        if !rh {
            s.a.w.net.right_hand = false;
            s.a.w.reload();
        }
        let orig = s.a.w.net.slot_ways(s.main);
        let want_side: u8 = if orig[0] == WAY_AB { 1 } else { 0 };
        let (k0, k1) = (
            s.a.w.net.edge_recs[s.main as usize].recs()[0].key,
            s.a.w.net.edge_recs[s.main as usize].recs()[1].key,
        );

        let own_side = 1 - want_side;
        let (own_term, opp_term) = if want_side == 0 { (s.west, s.east) } else { (s.east, s.west) };

        let make_exact = |api: &mut TrackApi, name: &str| {
            let l = api.new_line_id();
            assert_eq!(api.set_line_with_trains(l, &[], 4, 2, 0, 30.0, 180.0, 0, 0, name.into()), 0, "{}", api.issues());
            assert_eq!(api.set_line_exact(l, true), 0, "{}", api.issues());
            assert_eq!(api.platform_stop(l, own_term, own_side as u32, k0 as u32), 0, "{}", api.issues());
            assert_eq!(api.platform_stop(l, s.mid, want_side as u32, k0 as u32), 0, "{}", api.issues());
            assert_eq!(api.platform_stop(l, opp_term, want_side as u32, k0 as u32), 0, "{}", api.issues());
            l
        };
        let l49 = make_exact(&mut s.a, "49");
        let l50 = make_exact(&mut s.a, "50");
        assert_eq!(s.a.w.net.slot_ways(s.main)[0], WAY_AB | WAY_BA, "rh={rh}: slot 0 opened");

        // Move line 49's wrong-way stops to slot 1: line 50 still runs slot 0, so slot 0 stays open.
        for st in [s.mid, opp_term] {
            assert_eq!(s.a.platform_stop(l49, st, want_side as u32, k1 as u32), 0, "{}", s.a.issues());
        }
        assert_eq!(s.a.w.net.slot_ways(s.main)[0], WAY_AB | WAY_BA, "rh={rh}: stays open while line 50 uses it");
        assert!(!s.a.line_broken(l49) && !s.a.line_broken(l50), "rh={rh}: both lines run before closing");

        // Move line 50's wrong-way stops to slot 1: nobody uses slot 0's opened direction anymore -> closes back to laid way.
        for st in [s.mid, opp_term] {
            assert_eq!(s.a.platform_stop(l50, st, want_side as u32, k1 as u32), 0, "{}", s.a.issues());
        }
        let r0 = s.a.w.net.edge_recs[s.main as usize].recs()[0];
        assert_eq!(s.a.w.net.slot_ways(s.main)[0], orig[0], "rh={rh}: closed back to laid way");
        assert!(!r0.set && r0.opened == 0, "rh={rh}: unset and opened == 0");
        assert!(!s.a.line_broken(l49) && !s.a.line_broken(l50), "rh={rh}: both lines still run via stub turn after close");

        // Undo reopens it, redo closes it again.
        assert_eq!(s.a.undo(), 0, "{}", s.a.issues());
        assert_eq!(s.a.w.net.slot_ways(s.main)[0], WAY_AB | WAY_BA, "rh={rh}: undo reopens");
        assert!(!s.a.line_broken(l49) && !s.a.line_broken(l50), "rh={rh}: both lines run after undo");
        assert_eq!(s.a.redo(), 0, "{}", s.a.issues());
        assert_eq!(s.a.w.net.slot_ways(s.main)[0], orig[0], "rh={rh}: redo closes");
        assert!(!s.a.line_broken(l49) && !s.a.line_broken(l50), "rh={rh}: both lines still run after redo");

        // Deleting a line that alone used an opening closes it.
        let l_solo = make_exact(&mut s.a, "Solo");
        assert_eq!(s.a.w.net.slot_ways(s.main)[0], WAY_AB | WAY_BA, "rh={rh}: solo opens slot 0");
        assert_eq!(s.a.remove_line(l_solo), 0, "{}", s.a.issues());
        let r0 = s.a.w.net.edge_recs[s.main as usize].recs()[0];
        assert_eq!(s.a.w.net.slot_ways(s.main)[0], orig[0], "rh={rh}: deleting solo closes slot 0");
        assert!(!r0.set && r0.opened == 0, "rh={rh}: solo delete leaves unset and opened == 0");
    }
}

/// T-6119 (D5): a fresh exact line's first click (one stop, no route yet) keeps its opening after its own edit.
#[test]
fn t6119_one_stop_line_keeps_its_opening() {
    use crate::track::compile::{WAY_AB, WAY_BA};

    for rh in [true, false] {
        let mut s = crate::track::wasm::test_util::scenes::double_line();
        assert_eq!(s.a.remove_line(s.line), 0, "{}", s.a.issues());
        if !rh {
            s.a.w.net.right_hand = false;
            s.a.w.reload();
        }
        let orig0 = s.a.w.net.slot_ways(s.main)[0];
        let want_side: u8 = if orig0 == WAY_AB { 1 } else { 0 };
        let want_bit = if want_side == 0 { WAY_AB } else { WAY_BA };
        let k0 = s.a.w.net.edge_recs[s.main as usize].recs()[0].key;

        let l = s.a.new_line_id();
        assert_eq!(s.a.set_line_with_trains(l, &[], 4, 2, 0, 30.0, 180.0, 0, 0, "OneStop".into()), 0, "{}", s.a.issues());
        assert_eq!(s.a.set_line_exact(l, true), 0, "{}", s.a.issues());
        assert_eq!(s.a.platform_stop(l, s.mid, want_side as u32, k0 as u32), 0, "{}", s.a.issues());
        assert!(s.a.w.net.line_path(l).is_empty(), "rh={rh}: one-stop line has no path yet");
        assert_eq!(s.a.w.net.edge_recs[s.main as usize].recs()[0].opened, want_bit, "rh={rh}: opening kept by pinned stop");

        // Deleting that one-stop line closes the opening.
        assert_eq!(s.a.remove_line(l), 0, "{}", s.a.issues());
        assert_eq!(s.a.w.net.edge_recs[s.main as usize].recs()[0].opened, 0, "rh={rh}: deleting one-stop line closes it");
    }
}

/// T-6119 (D5): another line riding the opened track keeps it open when the exact line that opened it moves its stop.
#[test]
fn t6119_rider_keeps_it_open() {
    use crate::track::compile::{WAY_AB, WAY_BA};

    let mut s = crate::track::wasm::test_util::scenes::double_line();
    assert_eq!(s.a.remove_line(s.line), 0, "{}", s.a.issues());
    let orig = s.a.w.net.slot_ways(s.main);
    let want_side: u8 = if orig[0] == WAY_AB { 1 } else { 0 };
    let (k0, k1) = (
        s.a.w.net.edge_recs[s.main as usize].recs()[0].key,
        s.a.w.net.edge_recs[s.main as usize].recs()[1].key,
    );

    // Line A (exact) opens slot 0 at Mid.
    let la = s.a.new_line_id();
    assert_eq!(s.a.set_line_with_trains(la, &[], 4, 2, 0, 30.0, 180.0, 0, 0, "A".into()), 0, "{}", s.a.issues());
    assert_eq!(s.a.set_line_exact(la, true), 0, "{}", s.a.issues());
    assert_eq!(s.a.platform_stop(la, s.mid, want_side as u32, k0 as u32), 0, "{}", s.a.issues());
    assert_eq!(s.a.w.net.slot_ways(s.main)[0], WAY_AB | WAY_BA);

    // Line B runs East <-> West (no stop at Mid), so its return path runs West -> East (the opened direction) on slot 0.
    let lb = s.a.new_line_id();
    assert_eq!(s.a.set_line_with_trains(lb, &[s.east, s.west], 4, 2, 0, 30.0, 180.0, 0, 0, "B".into()), 0, "{}", s.a.issues());
    let mut ld = s.a.w.net.line_data(lb).unwrap();
    let back = ld.back.as_mut().expect("B has a return path");
    let opened_dir = if want_side == 0 { 0u32 } else { 1u32 };
    let mut rode = false;
    for pe in &mut back.path {
        if crate::track::net::path_edge(*pe) == s.main && crate::track::net::path_dir(*pe) == opened_dir {
            *pe = crate::track::net::with_part(crate::track::net::entry(s.main, k0, opened_dir), crate::track::net::path_part(*pe));
            rode = true;
        }
    }
    assert!(rode, "B's return path crosses main in the opened direction");
    assert_eq!(s.a.w.net.set_line(lb, Some(ld)), Ok(s.a.w.net.line_data(lb)));

    // A moves its stop to slot 1: B still rides slot 0 the opened way, so slot 0 stays open (two-batch clear + re-open).
    assert_eq!(s.a.platform_stop(la, s.mid, want_side as u32, k1 as u32), 0, "{}", s.a.issues());
    assert_eq!(s.a.w.net.slot_ways(s.main)[0], WAY_AB | WAY_BA, "B riding slot 0 keeps it open");
    assert_ne!(s.a.w.net.edge_recs[s.main as usize].recs()[0].opened, 0, "opened bit restored by re-open batch");
    assert!(!s.a.line_broken(lb), "B stays unbroken");

    // Undo and redo of the two-batch undo record keep slot 0 open and B unbroken.
    assert_eq!(s.a.undo(), 0, "{}", s.a.issues());
    assert_eq!(s.a.w.net.slot_ways(s.main)[0], WAY_AB | WAY_BA, "undo keeps slot 0 open (A back on slot 0)");
    assert_ne!(s.a.w.net.edge_recs[s.main as usize].recs()[0].opened, 0, "undo restores opened bit");
    assert!(!s.a.line_broken(lb), "B stays unbroken after undo");
    assert_eq!(s.a.redo(), 0, "{}", s.a.issues());
    assert_eq!(s.a.w.net.slot_ways(s.main)[0], WAY_AB | WAY_BA, "redo keeps slot 0 open (B still rides it)");
    assert_ne!(s.a.w.net.edge_recs[s.main as usize].recs()[0].opened, 0, "redo preserves opened bit");
    assert!(!s.a.line_broken(lb), "B stays unbroken after redo");
}

/// T-6119 (D5): a line reversing by a shunt (T-5348) on an opened slot does not hold the opening open once the pinned
/// exact stop moves off, and the shunting line still runs after closing (and across undo/redo).
#[test]
fn t6119_shunt_reversal_closes_it() {
    use crate::track::compile::{WAY_AB, WAY_BA};
    use crate::track::wasm::test_util::{api_rich as api, draw_xo, free, node_near, scenes};

    let mut a = api();
    a.set_auto_crossovers(true);
    assert_eq!(a.add_route(&[free(0.0, 0.0), free(6000.0, 0.0)].concat(), &[], 2, false), 0, "{}", a.issues());
    for (x, name) in [(400.0, "PW"), (2100.0, "W"), (3900.0, "E"), (5600.0, "PE")] {
        let e = scenes::piece_near(&a, x, 0.0);
        assert_eq!(a.add_station(3, e, x, 0.0, 120, name.into()), 0, "{name}: {}", a.issues());
    }
    // Trailing crossovers 100 m past W and E, as in her_t5348_turn_past_crossover.
    draw_xo(&mut a, 1830.0, 2.0, 1940.0, -2.0);
    draw_xo(&mut a, 4170.0, -2.0, 4060.0, 2.0);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());

    let (pw, w, es) = (node_near(&a, 400.0, 0.0), node_near(&a, 2100.0, 0.0), node_near(&a, 3900.0, 0.0));
    let tail = scenes::piece_near(&a, 1000.0, 0.0);
    let orig = a.w.net.slot_ways(tail);
    let want_side: u8 = if orig[0] == WAY_AB { 1 } else { 0 };
    let (k0, k1) = (
        a.w.net.edge_recs[tail as usize].recs()[0].key,
        a.w.net.edge_recs[tail as usize].recs()[1].key,
    );

    // Line L runs W <-> E on one-way double track and reverses by a shunt past the crossovers onto slot 0.
    let l_shunt = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l_shunt, &[w, es], 4, 2, 0, 30.0, 180.0, 0, 0, "Shunt".into()), 0, "{}", a.issues());
    assert!(!a.line_broken(l_shunt), "shunting line runs before opening");
    {
        let net = &a.w.net;
        let back = net.line_back[l_shunt as usize].as_ref().expect("return run");
        let has_shunt = [
            (net.line_stops(l_shunt), net.line_path(l_shunt)),
            (back.stops.as_slice(), back.path.as_slice()),
        ]
        .iter()
        .any(|&(stops, path)| net.path_reversals(path).into_iter().any(|k| net.shunt_at(stops, path, k)));
        assert!(has_shunt, "line reverses by a shunt on the corridor");
    }

    // Exact line opens slot 0 along the corridor via a wrong-way stop at PW; the shunting line still runs on it.
    let l_open = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l_open, &[], 4, 2, 0, 30.0, 180.0, 0, 0, "Open".into()), 0, "{}", a.issues());
    assert_eq!(a.set_line_exact(l_open, true), 0, "{}", a.issues());
    assert_eq!(a.platform_stop(l_open, pw, want_side as u32, k0 as u32), 0, "{}", a.issues());
    assert_eq!(a.w.net.slot_ways(tail)[0], WAY_AB | WAY_BA, "slot 0 opened");
    assert!(!a.line_broken(l_shunt), "shunting line runs while slot 0 is open");

    // Move the exact stop off slot 0 to slot 1: slot 0 closes back to its laid way and the shunting line still runs.
    assert_eq!(a.platform_stop(l_open, pw, want_side as u32, k1 as u32), 0, "{}", a.issues());
    let r0 = a.w.net.edge_recs[tail as usize].recs()[0];
    assert_eq!(a.w.net.slot_ways(tail)[0], orig[0], "slot 0 closes despite shunt reversal");
    assert!(!r0.set && r0.opened == 0, "slot 0 unset and opened == 0");
    assert!(!a.line_broken(l_shunt), "shunting line still runs after close");

    // Undo reopens, redo closes again while keeping the shunting line running.
    assert_eq!(a.undo(), 0, "{}", a.issues());
    assert_eq!(a.w.net.slot_ways(tail)[0], WAY_AB | WAY_BA, "undo reopens slot 0");
    assert!(!a.line_broken(l_shunt), "shunting line runs after undo");
    assert_eq!(a.redo(), 0, "{}", a.issues());
    assert_eq!(a.w.net.slot_ways(tail)[0], orig[0], "redo closes slot 0");
    assert!(!a.line_broken(l_shunt), "shunting line still runs after redo");
}

/// T-6119 (D5): cutting an opened corridor closes the unused side while keeping the used side open.
#[test]
fn t6119_cut_corridor_closes_the_unused_side() {
    use crate::track::compile::{WAY_AB, WAY_BA};
    use crate::track::wasm::test_util::{api_rich as api, at_node, ends, free, node_near};
    use super::draw::TEMPLATE_SIDE;

    let mut a = api();
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(1000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    let n1 = node_near(&a, 1000.0, 0.0);
    assert_eq!(a.add_route(&ends(at_node(&a, n1), free(2000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    let n2 = node_near(&a, 2000.0, 0.0);
    assert_eq!(a.add_route(&ends(at_node(&a, n2), free(3000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    let piece_at = |api: &TrackApi, x: f64| {
        (0..api.w.net.edge_count() as u32)
            .filter(|&e| api.w.net.edge_ok(e))
            .min_by(|&p, &q| {
                let mp = 0.5 * (api.w.net.node_x[api.w.net.edge_a[p as usize] as usize] + api.w.net.node_x[api.w.net.edge_b[p as usize] as usize]);
                let mq = 0.5 * (api.w.net.node_x[api.w.net.edge_a[q as usize] as usize] + api.w.net.node_x[api.w.net.edge_b[q as usize] as usize]);
                (mp - x).abs().total_cmp(&(mq - x).abs())
            })
            .unwrap()
    };
    let (e0, e1, e2) = (piece_at(&a, 500.0), piece_at(&a, 1500.0), piece_at(&a, 2500.0));
    assert_eq!(a.add_station_as(3, e0, 500.0, 0.0, 120, "S0".into(), TEMPLATE_SIDE, 2, 500.0, 0.0), 0, "{}", a.issues());
    let st0 = node_near(&a, 500.0, 0.0);
    let orig0 = a.w.net.slot_ways(e0)[0];
    let want_side: u8 = if orig0 == WAY_AB { 1 } else { 0 };
    let k0 = a.w.net.edge_recs[e0 as usize].recs()[0].key;

    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &[], 4, 2, 0, 30.0, 180.0, 0, 0, "Cut".into()), 0, "{}", a.issues());
    assert_eq!(a.set_line_exact(l, true), 0, "{}", a.issues());
    assert_eq!(a.platform_stop(l, st0, want_side as u32, k0 as u32), 0, "{}", a.issues());
    assert_eq!(a.w.net.slot_ways(e0)[0], WAY_AB | WAY_BA);
    assert_eq!(a.w.net.slot_ways(e2)[0], WAY_AB | WAY_BA);

    // Delete the middle piece e1: e2's corridor has no user and closes, e0 keeps its opening.
    assert_eq!(a.delete_edge(e1), 0, "{}", a.issues());
    assert_ne!(a.w.net.edge_recs[e0 as usize].recs()[0].opened, 0, "used side e0 keeps its opening");
    assert_eq!(a.w.net.edge_recs[e2 as usize].recs()[0].opened, 0, "unused side e2 closed");
    assert_eq!(a.w.net.slot_ways(e2)[0], orig0, "e2 runs its laid way again");
}

/// T-6119 (D5): an opened track round-trips through save/load with laid way and `opened` intact,
/// and a save at the body level below loads with `opened == 0`.
#[test]
fn t6119_opened_track_saves_and_loads() {
    use crate::track::compile::{WAY_AB, WAY_BA};
    use crate::track::save::{OPEN_BODY_LEVEL, decode, encode_at};

    let mut s = crate::track::wasm::test_util::scenes::double_line();
    assert_eq!(s.a.remove_line(s.line), 0, "{}", s.a.issues());
    let orig0 = s.a.w.net.slot_ways(s.main)[0];
    let want_side: u8 = if orig0 == WAY_AB { 1 } else { 0 };
    let want_bit = if want_side == 0 { WAY_AB } else { WAY_BA };
    let k0 = s.a.w.net.edge_recs[s.main as usize].recs()[0].key;

    let l = s.a.new_line_id();
    assert_eq!(s.a.set_line_with_trains(l, &[], 4, 2, 0, 30.0, 180.0, 0, 0, "Save".into()), 0, "{}", s.a.issues());
    assert_eq!(s.a.set_line_exact(l, true), 0, "{}", s.a.issues());
    assert_eq!(s.a.platform_stop(l, s.mid, want_side as u32, k0 as u32), 0, "{}", s.a.issues());
    assert_eq!(s.a.w.net.edge_recs[s.main as usize].recs()[0].opened, want_bit);

    let bytes = s.a.save();
    let mut loaded = crate::track::wasm::test_util::api_rich();
    assert!(loaded.load(&bytes), "loads current save");
    assert_eq!(loaded.save(), bytes, "round-trips byte-identical");
    let main_id = (0..loaded.w.net.edge_count() as u32)
        .find(|&e| loaded.w.net.edge_ok(e) && loaded.w.net.edge_recs[e as usize].recs()[0].opened != 0)
        .expect("an opened track after load");
    let r0 = loaded.w.net.edge_recs[main_id as usize].recs()[0];
    assert!(!r0.set, "stays unset after load");
    assert_eq!(r0.opened, want_bit, "opened bit preserved");
    assert_eq!(loaded.w.net.slot_ways(main_id)[0], WAY_AB | WAY_BA, "runs both ways after load");

    // A save at the body level below loads with opened == 0.
    let old_bytes = encode_at(&s.a.w.net, OPEN_BODY_LEVEL as u32 - 1);
    let old_net = decode(&old_bytes).expect("decodes level below");
    assert!(
        (0..old_net.edge_count() as u32)
            .filter(|&e| old_net.edge_ok(e))
            .all(|e| old_net.edge_recs[e as usize].recs().iter().all(|r| r.opened == 0)),
        "body level below loads with opened == 0"
    );
}

/// T-6080 (I-R55b): an exact-stops station on an automatic double continuing a player-set double does not offer the
/// opposite-direction circle and never half-flips the corridor at the set/automatic joint.
#[test]
fn t6080_exact_flip_does_not_cross_into_set_track() {
    use crate::track::compile::{WAY_AB, WAY_BA};
    use crate::track::wasm::test_util::{api_rich as api, at_node, ends, free, node_near};

    let mut a = api();
    // Lay d0 set to [WAY_BA, WAY_AB], then continue with automatic d1 (default [WAY_BA, WAY_AB], unset).
    a.set_route_ways(&[WAY_BA, WAY_AB]);
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(2000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    let (n0, n1) = (node_near(&a, 0.0, 0.0), node_near(&a, 2000.0, 0.0));
    a.set_route_ways(&[]);
    assert_eq!(a.add_route(&ends(at_node(&a, n1), free(4000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    let n2 = node_near(&a, 4000.0, 0.0);
    let edge_between = |api: &TrackApi, u: u32, v: u32| -> u32 {
        (0..api.w.net.edge_count() as u32)
            .find(|&e| api.w.net.edge_ok(e) && api.w.net.edge_a[e as usize] == u && api.w.net.edge_b[e as usize] == v)
            .unwrap()
    };
    let (d0, d1) = (edge_between(&a, n0, n1), edge_between(&a, n1, n2));
    assert!(a.w.net.edge_recs[d0 as usize].recs()[0].set, "d0 slot 0 is set");
    assert!(!a.w.net.edge_recs[d1 as usize].recs()[0].set, "d1 slot 0 is automatic");

    // Put a through station anchored on d1 (kind 2 = inside edge, middle at x = 3000).
    assert_eq!(a.add_station(2, d1, 3000.0, 0.0, 200, "Mid".into()), 0, "{}", a.issues());
    let mid = node_near(&a, 3000.0, 0.0);
    assert_eq!(a.w.net.anchor_of(mid).map(|x| x.0), Some(d1), "Mid is anchored on d1");
    assert_eq!(a.w.net.slot_ways(d1), vec![WAY_BA, WAY_AB], "d1 starts [WAY_BA, WAY_AB]");
    assert!(!a.w.net.edge_recs[d1 as usize].recs()[0].set, "d1 slot 0 starts automatic");
    let k0 = a.w.net.edge_recs[d1 as usize].recs()[0].key;
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &[], 4, 2, 0, 30.0, 180.0, 0, 0, "Exact".into()), 0, "{}", a.issues());
    assert_eq!(a.set_line_exact(l, true), 0, "{}", a.issues());
    let want_side: u8 = if a.w.net.place_track(mid, 0, k0).unwrap().2 == WAY_BA { 1 } else { 0 };
    let offered: Vec<u8> = a
        .line_platforms(l)
        .chunks_exact(7)
        .filter(|c| c[0] as u32 == mid && c[1] as u8 == want_side)
        .map(|c| c[4] as u8)
        .collect();
    assert!(!offered.contains(&k0), "no opposite circle offered on d1 when corridor meets set d0: {offered:?}");
    assert_eq!(a.platform_stop(l, mid, want_side as u32, k0 as u32), 0, "{}", a.issues());

    assert_eq!(a.w.net.slot_ways(d0), vec![WAY_BA, WAY_AB], "d0 player-set ways unchanged");
    assert!(a.w.net.edge_recs[d0 as usize].recs()[0].set, "d0 slot 0 stays set");
    assert_eq!(a.w.net.slot_ways(d1), vec![WAY_BA, WAY_AB], "d1 does not half-flip at set/automatic joint");
    assert!(!a.w.net.edge_recs[d1 as usize].recs()[0].set, "d1 slot 0 stays automatic");
}

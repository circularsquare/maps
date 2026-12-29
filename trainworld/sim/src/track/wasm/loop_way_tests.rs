//! T-6122 (E26): a loop set both ways whose track takes it round only one way shows broken with
//! `NoLapBack`, keeping its setting; closing a loop on such track sets it One way.

use super::*;
use crate::track::capacity::ResKind;
use crate::track::net::LoopKind;
use crate::track::tests::line;
use crate::track::wasm::test_util::api_rich as api;

/// Single track round a triangle A, B, C (edges AB, BC, CA, a to b as named), a station at each corner.
fn triangle() -> (TrackApi, [u32; 3], [u32; 3]) {
    let (w, n, e) = crate::track::tests::single_triangle();
    let mut a = api();
    a.w = w;
    (a, n, e)
}

fn termini(a: &TrackApi) -> Vec<u32> {
    let cap = &a.w.svc.cap;
    (0..cap.res.len()).filter(|&r| cap.res[r].kind == ResKind::Terminus).map(|r| cap.res[r].node).collect()
}

/// Nodes run 1 of line `l` passes, first stop to first stop.
fn back_nodes(a: &TrackApi, l: u32) -> Vec<u32> {
    a.w.svc.lines[l as usize].runs[1].nodes.clone()
}

#[test]
fn t6668_old_ring_on_one_way_track_loads_broken() {
    use crate::track::save::{LEVEL, OLD_CYCLES};
    let (mut a, n, e) = triangle();
    let l = line(&mut a.w, &[n[0], n[1], n[2], n[0]], [8.0, 4.0, 2.0]);
    assert_eq!(a.set_train_counts(l, 4, 2, 2), 0, "{}", a.issues());
    assert_eq!(a.set_edge_oneway(e[0], 1), 0, "{}", a.issues());
    // Without the stored return, which runs against the one-way track, each load looks for one itself.
    a.w.net.line_back[l as usize] = None;
    let bytes = a.save();
    let load = |level| {
        let mut b = api();
        b.set_load_level(level);
        assert!(b.load(&bytes));
        assert!(!b.line_one_way(l) && b.line_broken(l));
        assert_eq!(b.w.net.check_line(l), Err(crate::track::net::Issue::NoLapBack { line: l }));
        assert!(!b.w.svc.lines[l as usize].running);
        assert!(b.load_mended().is_empty());
        b
    };
    let current = load(LEVEL);
    assert!(current.load_changes(&[]).is_empty());

    let overlap = load(crate::track::save::LOOPS_LEVEL - 1);
    assert!(overlap.load_changes(&[]).is_empty());

    load(OLD_CYCLES);
}

/// T-7553: 0.4 ran such a loop one lap, so its save loads it One way, on the saved lap, with its trains, and the update
/// card lists it. A loop with a return lap stays Both ways.
#[test]
fn t7553_a_04_loop_on_one_way_track_loads_one_way() {
    let load = |a: &TrackApi| {
        let mut b = api();
        b.set_load_level(crate::track::save::LEGACY_04_LEVEL);
        assert!(b.load(&a.save()));
        b
    };
    let (mut a, n, e) = triangle();
    let l = line(&mut a.w, &[n[0], n[1], n[2], n[0]], [8.0, 4.0, 2.0]);
    assert_eq!(a.set_train_counts(l, 4, 2, 2), 0, "{}", a.issues());
    let two_way = load(&a);
    assert!(!two_way.line_one_way(l) && !two_way.line_broken(l));
    assert!(two_way.load_changes(&[l]).is_empty());

    assert_eq!(a.set_edge_oneway(e[0], 1), 0, "{}", a.issues());
    a.w.net.line_back[l as usize] = None;
    let (lap, trains) = (a.w.net.line_path(l).to_vec(), a.w.net.line_trains[l as usize]);
    let b = load(&a);
    assert!(b.line_one_way(l) && !b.line_broken(l) && b.w.svc.lines[l as usize].running, "{}", b.line_issue(l));
    assert_eq!(b.w.net.line_path(l), lap);
    assert!(b.w.net.line_back[l as usize].is_none() && b.w.net.line_runs(l)[1].is_empty());
    assert!(trains.is_some() && b.w.net.line_trains[l as usize] == trains);
    assert_eq!(b.load_changes(&[l]), [3, l, 0]);

    // A join stored late in the load gave the loop its second lap: it still has neither the lap nor stops on it.
    let mut c = two_way;
    let both = c.w.net.line_runs(l).clone();
    c.w.net.update_line_runs(l, |runs| runs[1].clear());
    c.w.net.line_back[l as usize] = None;
    assert_eq!(c.w.net.check_line(l), Err(crate::track::net::Issue::NoLapBack { line: l }));
    c.one_way_old_loops();
    assert!(!c.line_one_way(l) && c.w.net.check_line(l).is_ok() && c.load_changes(&[]).is_empty());
    let serves = |runs: &crate::track::net::Runs| [0, 1].map(|r| runs[r].iter().map(|s| s.serves).collect::<Vec<_>>());
    assert_eq!(serves(c.w.net.line_runs(l)), serves(&both));

    // Three rows of its own in a game of five: the slots its first row covers keep rates of their own. Called on its
    // own, as a whole load works the rates out again.
    assert_eq!(a.set_game_periods(5), 0, "{}", a.issues());
    let i = l as usize;
    a.w.net.line_rows[i] = 3;
    let high = a.w.net.line_tph[i][0];
    assert!(high > 0.0);
    a.w.net.line_tph[i][1] = high * 0.5;
    a.w.net.line_tph[i][2] = high * 0.75;
    let rates = a.w.net.line_tph[i].map(f32::to_bits);
    assert_eq!(a.w.net.check_line(l), Err(crate::track::net::Issue::NoLapBack { line: l }));
    a.one_way_old_loops();
    assert!(a.w.net.line_one_way[i]);
    assert_eq!(a.w.net.line_tph[i].map(f32::to_bits), rates);
}

#[test]
fn t6122_both_ways_ring_on_one_way_track_is_broken() {
    let (mut a, n, e) = triangle();
    let l = line(&mut a.w, &[n[0], n[1], n[2], n[0]], [8.0, 4.0, 2.0]);
    assert!(!a.line_one_way(l) && back_nodes(&a, l) == vec![n[0], n[2], n[1], n[0]], "two-way track: both ways round");
    // its count set first, as a save loads: kept across the change
    assert_eq!(a.set_train_counts(l, 2, 2, 2), 0, "{}", a.issues());
    let back_before = a.w.net.line_back[l as usize].clone();
    // AB one way: both-ways ring has no return lap -> broken with NoLapBack, setting and stored lap 1 kept
    assert_eq!(a.set_edge_oneway(e[0], 1), 0, "{}", a.issues());
    assert!(a.w.net.line_broken[l as usize] && !a.w.svc.lines[l as usize].running);
    assert_eq!(a.w.net.check_line(l), Err(crate::track::net::Issue::NoLapBack { line: l }));
    assert!(!a.w.net.line_one_way[l as usize], "setting stays Both ways");
    assert_eq!(a.w.net.line_back[l as usize], back_before, "stored lap 1 kept");
    let ld = a.w.net.line_data(l).unwrap();
    assert!(crate::track::net::CycleInput::route(&a.w.net, l, &ld, crate::track::net::View::Planned).is_none(), "no two-lap cycle exists");
    // set One way by the player: runs one lap, no termini, counts kept
    assert_eq!(a.set_line_one_way(l, true), 0, "{}", a.issues());
    assert_eq!(a.w.svc.lines[l as usize].kind, LoopKind::Circle);
    assert!(a.line_one_way(l));
    assert!(termini(&a).is_empty(), "no turn anywhere: {:?}", termini(&a));
    assert!(a.w.svc.lines[l as usize].running && !a.w.net.line_broken[l as usize]);
    let one_lap = |a: &TrackApi| {
        let ls = &a.w.svc.lines[l as usize];
        let lev = ROW_SLOT[0];
        (ls.round_trip[lev] - (ls.runs[0].prof[lev].duration + a.w.net.line_stand_s(l).0 as f64)).abs() < 1e-6
    };
    assert!(one_lap(&a));
    assert_eq!(a.w.net.line_trains[l as usize], Some([2, 2, 2]), "the count stays");
    assert!(ROW_SLOT.iter().all(|&lev| a.w.net.line_tph[l as usize][lev] > 0.0));
    // one way, an odd count is kept
    assert_eq!(a.set_train_counts(l, 3, 2, 1), 0, "{}", a.issues());
    assert_eq!(a.w.net.line_trains[l as usize], Some([3, 2, 1]));
    // Both ways while AB is one way: refused with NoLapBack, still One way
    assert_ne!(a.set_line_one_way(l, false), 0);
    assert_eq!(a.issue_kinds(), "NoLapBack");
    assert!(a.w.net.line_one_way[l as usize] && a.line_one_way(l));
    // AB two-way again: still One way (nothing repairs her setting)
    assert_eq!(a.set_edge_oneway(e[0], 0), 0, "{}", a.issues());
    assert!(a.w.net.line_one_way[l as usize] && a.line_one_way(l) && one_lap(&a));
    assert_eq!(a.w.net.line_trains[l as usize], Some([3, 2, 1]));
}

/// A ring of double track whose bottom side splits into two singles 150 m apart and joins again (a pair
/// of one-way streets), the legs one way each, opposite: a loop over it runs both ways, each way on
/// its own leg. With both legs set east it runs one way.
#[test]
fn a_loop_with_a_way_back_of_its_own_runs_both_ways() {
    let mut a = api();
    let free = |x: f64, y: f64| [0.0, 0.0, x, y, 0.0];
    let ends = |p: [f64; 5], q: [f64; 5]| p.iter().chain(q.iter()).copied().collect::<Vec<f64>>();
    let near = |a: &TrackApi, x: f64, y: f64| {
        let n = &a.w.net;
        let d = |k: u32| (n.node_x[k as usize] - x).hypot(n.node_y[k as usize] - y);
        (0..n.node_count() as u32).filter(|&k| n.node_ok(k)).min_by(|&p, &q| d(p).total_cmp(&d(q))).unwrap()
    };
    let at = |a: &TrackApi, n: u32| [1.0, n as f64, a.w.net.node_x[n as usize], a.w.net.node_y[n as usize], 0.0];
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(2000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    assert_eq!(a.add_route(&ends(free(4000.0, 0.0), free(6000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    let (j0, j1) = (near(&a, 2000.0, 0.0), near(&a, 4000.0, 0.0));
    crate::track::wasm::test_util::scenes::one_way_legs(&mut a, j0, j1, 3000.0, 75.0);
    let (w0, e0) = (near(&a, 0.0, 0.0), near(&a, 6000.0, 0.0));
    let round = [7500.0, 0.0, 0.0, 0.0, 7500.0, 3000.0, 0.0, 0.0, -1500.0, 3000.0, 0.0, 0.0, -1500.0, 0.0, 0.0, 0.0];
    assert_eq!(a.add_route(&ends(at(&a, e0), at(&a, w0)), &round, 2, false), 0, "{}", a.issues());
    let net = &a.w.net;
    let legs: Vec<u32> = (0..net.edge_count() as u32).filter(|&e| net.edge_ok(e) && net.edge_tracks[e as usize] == 1).collect();
    assert_eq!(legs.len(), 2);
    // each leg one way, east along one and west along the other (set, as a player sets an inferred way)
    let east = |net: &crate::track::net::Network, e: u32, w: u8| (net.node_x[net.edge_a[e as usize] as usize] < net.node_x[net.edge_b[e as usize] as usize]) == (w == 1);
    let way = |net: &crate::track::net::Network, e: u32, want_east: bool| if east(net, e, 1) == want_east { 1u8 } else { 2 };
    let (w_a, w_b) = (way(net, legs[0], true), way(net, legs[1], false));
    assert_eq!(a.set_edge_oneway(legs[0], w_a), 0, "{}", a.issues());
    assert_eq!(a.set_edge_oneway(legs[1], w_b), 0, "{}", a.issues());
    let mut st = vec![];
    for (x, y) in [(1000.0, 0.0), (5000.0, 0.0), (3000.0, 3000.0), (3000.0, -75.0)] {
        let n = &a.w.net;
        let e = (0..n.edge_count() as u32).filter(|&e| n.edge_ok(e)).min_by(|&p, &q| n.project(p, x, y).1.total_cmp(&n.project(q, x, y).1)).unwrap();
        let (px, py, _) = crate::track::geom::pos_at(n.edge_pieces(e), n.project(e, x, y).0);
        assert_eq!(a.add_station(2, e, px, py, 120, "S".into()), 0, "{}", a.issues());
        let st_node = (0..a.w.net.node_count() as u32)
            .filter(|&k| a.w.net.node_ok(k) && a.w.net.platform_len(k) > 0)
            .min_by(|&p, &q| {
                (a.w.net.node_x[p as usize] - px)
                    .hypot(a.w.net.node_y[p as usize] - py)
                    .total_cmp(&(a.w.net.node_x[q as usize] - px).hypot(a.w.net.node_y[q as usize] - py))
            })
            .unwrap();
        st.push(st_node);
    }
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &[st[0], st[1], st[2], st[0]], 4, 2, 0, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issue_kinds());
    assert_eq!(a.w.svc.lines[l as usize].kind, LoopKind::Circle);
    assert!(!a.line_one_way(l), "run 1 goes round by its own leg");
    assert!(termini(&a).is_empty(), "{:?}", termini(&a));
    // its first station off: both ways start at the next one, and nothing but the station goes
    for exact in [false, true] {
        if exact { assert_eq!(a.set_line_exact(l, true), 0, "{}", a.issues()); }
        let mut d = a.w.net.line_data(l).unwrap();
        d.circuit.each_stop(|s| if s.node == st[1] { s.pin = crate::track::runs::Pin::Pinned });
        a.w.net.set_line(l, Some(d)).unwrap();
        assert_eq!(a.put_via(l, legs[1], 0, 0.5, None, None, false), 0, "{}", a.issues());
        let was = a.w.net.line_runs(l).clone();
        let via = a.w.net.line_vias(l)[0].clone();
        assert_eq!((via.run, via.hop), (1, (st[1], st[0])), "on the last hop of the way back");
        assert_eq!(a.take_stop(l, st[0]), 0, "{}", a.issues());
        assert!(!a.w.net.line_broken[l as usize], "exact {exact}: {}", a.issues());
        let runs = a.w.net.line_runs(l).clone();
        assert_eq!(runs.each_ref().map(|r| r.iter().map(|s| s.node).collect::<Vec<_>>()), [vec![st[1], st[2], st[1]], vec![st[1], st[2], st[1]]], "exact {exact}");
        for r in 0..2 {
            assert!(runs[r].iter().all(|s| was[r].iter().any(|w| (w.node, w.side, w.place, w.pin) == (s.node, s.side, s.place, s.pin))), "exact {exact}: platforms and picks stay: {:?} was {:?}", runs[r], was[r]);
        }
        let now = &a.w.net.line_vias(l)[0];
        assert_eq!((now.run, now.hop, now.piece), (1, (st[1], st[2]), via.piece), "between the stops left on each side of it");
        assert_eq!((a.undo(), a.undo()), (0, 0));
    }
    assert_eq!(a.set_line_exact(l, false), 0, "{}", a.issues());
    // a stop on the westbound leg too (a tram stop on one of a pair of one-way streets)
    let k = a.new_line_id();
    assert_eq!(a.set_line_with_trains(k, &[st[0], st[1], st[2], st[0]], 4, 2, 0, 30.0, 180.0, 0, 0, "K".into()), 0, "{}", a.issue_kinds());
    // the station only run 1's leg passes: the circle goes round that way, one lap
    assert_eq!(a.add_stop(k, st[3]), 0, "{}", a.issues());
    assert_eq!(a.w.net.line_stops(k).len(), 5, "one lap, not three: {:?}", a.w.net.line_stops(k));
    assert!(termini(&a).is_empty(), "{:?}", termini(&a));
    assert_eq!(a.remove_line(k), 0, "{}", a.issues());
    let w_b2 = way(&a.w.net, legs[1], true);
    assert_eq!(a.set_edge_oneway(legs[1], w_b2), 0, "{}", a.issues());
    assert!(a.w.net.line_broken[l as usize] && !a.w.net.line_one_way[l as usize], "both legs east: broken, setting stays both ways");
    assert_eq!(a.w.net.check_line(l), Err(crate::track::net::Issue::NoLapBack { line: l }));
    a_loops_ways_start_at_one_station();
}

/// A circle with one-way stops: without its first station both ways start at the next one both serve, so that the list still
/// holds every stop. Without any such station the two ways share no list, and the line runs.
fn a_loops_ways_start_at_one_station() {
    use crate::track::wasm::test_util::scenes;
    // beside the first station A, on both sides of it and both after it
    for back_x in [-1200.0, 200.0] {
        let mut r = scenes::double_ring();
        let a = &mut r.a;
        let ones = [(0.0, -10.0, "Out"), (400.0, -10.0, "Out 2"), (back_x, 10.0, "Back"), (-1450.0, 10.0, "Back 2")].map(|(x, dy, name)| {
            let e = scenes::piece_near(a, x, 1500.0);
            a.set_station_one(&[x, 1500.0 + dy]);
            assert_eq!(a.add_station(2, e, x, 1500.0, 60, name.into()), 0, "{}", a.issues());
            a.set_station_one(&[]);
            scenes::station_named(a, name)
        });
        for exact in [false, true] {
            let case = format!("Back at {back_x}, exact {exact}");
            let l = a.new_line_id();
            assert_eq!(a.set_line_with_trains(l, &[r.st_a, r.st_b, r.st_c, r.st_d, r.st_a], 4, 2, 2, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
            for s in ones { assert_eq!(a.toggle_stop(l, s), 0, "{}", a.issues()); }
            if exact { assert_eq!(a.set_line_exact(l, true), 0, "{}", a.issues()); }
            assert_eq!(a.take_stop(l, r.st_a), 0, "{}", a.issues());
            let runs = |a: &TrackApi| a.w.net.line_runs(l).each_ref().map(|run| run.iter().map(|s| s.node).collect::<Vec<_>>());
            assert_eq!(runs(a), [vec![r.st_b, r.st_c, r.st_d, ones[0], ones[1], r.st_b], vec![r.st_b, ones[2], ones[3], r.st_d, r.st_c, r.st_b]], "{case}");
            assert!(!a.line_broken(l), "{case}: {}", a.issues());
            // T-8232: a click on a station adds that stop alone, each way where its platforms serve both, else the way they serve
            if exact {
                let [_, back] = runs(a);
                assert_eq!(a.toggle_stop(l, r.st_a), 0, "{}", a.issues());
                let mut with_a = back.clone();
                with_a.insert(if back_x < 0.0 { 1 } else { 2 }, r.st_a);
                assert_eq!(runs(a), [vec![r.st_b, r.st_c, r.st_d, r.st_a, ones[0], ones[1], r.st_b], with_a], "{case}: A clicked");
                assert!(!a.line_broken(l), "{case}, A clicked: {}", a.issues());
                assert_eq!(a.undo(), 0);
                for (way, gone) in [(0, ones[1]), (1, ones[3]), (1, ones[2])] {
                    let was = runs(a);
                    assert_eq!(a.toggle_stop(l, gone), 0, "{}", a.issues());
                    assert!(!runs(a)[way].contains(&gone) && runs(a)[1 - way] == was[1 - way], "{case}: {:?}", runs(a));
                    assert_eq!(a.toggle_stop(l, gone), 0, "{}", a.issues());
                    assert_eq!(runs(a), was, "{case}: taken off and clicked again");
                }
            }
            // (an exact line lists each way's stops in rows of its own)
            assert!(exact || ones.iter().all(|s| a.w.net.line_stops(l).contains(s)), "{case}: {:?}", a.w.net.line_stops(l));
            for s in [r.st_b, r.st_c, r.st_d] { assert_eq!(a.take_stop(l, s), 0, "{}", a.issues()); }
            assert_eq!(runs(a), [vec![ones[0], ones[1], ones[0]], vec![ones[2], ones[3], ones[2]]], "{case}: no station in common");
            assert!(!a.line_broken(l), "{case}, no station in common: {}", a.issues());
            assert_eq!(a.remove_line(l), 0, "{}", a.issues());
        }
    }
}

/// T-6122 (E26): flipping a piece of a both-ways ring one-way breaks it; flipping it back two-way mends it
/// through the existing broken/mend path (`Impact::Mended`), restoring lap 1 and two-lap service.
#[test]
fn t6122_broken_ring_mends_when_track_allows() {
    let (mut a, n, e) = triangle();
    let l = line(&mut a.w, &[n[0], n[1], n[2], n[0]], [8.0, 4.0, 2.0]);
    let one_lap = |a: &TrackApi| {
        let ls = &a.w.svc.lines[l as usize];
        let lev = ROW_SLOT[0];
        (ls.round_trip[lev] - (ls.runs[0].prof[lev].duration + a.w.net.line_stand_s(l).0 as f64)).abs() < 1e-6
    };
    assert!(!a.w.svc.lines[l as usize].one_way && !one_lap(&a), "starts running two laps");
    assert_eq!(back_nodes(&a, l), vec![n[0], n[2], n[1], n[0]]);
    assert_eq!(a.set_edge_oneway(e[0], 1), 0, "{}", a.issues());
    assert!(a.w.net.line_broken[l as usize] && !a.w.svc.lines[l as usize].running, "one-way track breaks it");
    assert_eq!(a.w.net.check_line(l), Err(crate::track::net::Issue::NoLapBack { line: l }));
    assert_eq!(a.set_edge_oneway(e[0], 0), 0, "{}", a.issues());
    let impact = a.edit_impact();
    let mended = impact.chunks_exact(3).any(|c| c[0] as u32 == l && c[1] as u8 == crate::track::world::Impact::Mended as u8);
    assert!(mended, "two-way again mends the broken ring: {impact:?}");
    assert!(!a.w.net.line_broken[l as usize] && a.w.net.line_back[l as usize].is_some() && !a.w.svc.lines[l as usize].one_way && !one_lap(&a), "two-way again runs two laps");
    assert_eq!(back_nodes(&a, l), vec![n[0], n[2], n[1], n[0]]);
}

/// T-6122: closing an open line on track that only goes around one way offers the close (tier 5) and closes it
/// set to One way; on two-way track the same close stays Both ways with two laps.
#[test]
fn t6122_loop_closed_on_one_way_track_is_set_one_way() {
    let (mut a, n, e) = triangle();
    assert_eq!(a.set_edge_oneway(e[0], 1), 0, "{}", a.issues());
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &[n[0], n[1]], 4, 2, 2, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
    let tiers = a.loop_tiers(l);
    let close_offered = tiers.chunks_exact(2).any(|c| c[0] as u32 == n[0] && c[1] as u32 == 5);
    assert!(close_offered, "loop_tiers offers close at A (tier 5): {tiers:?}");
    // T-8006: called off at any moment the question leaves the game as it was, and asked again it gives the same.
    crate::track::net::with_bound(crate::track::net::Bound::On, || {
        let before = a.save();
        for looks in 0.. {
            a.begin_question();
            let out = crate::track::hover::with_looks(looks, || a.loop_tiers(l));
            let off = a.end_question();
            assert_eq!(a.save(), before, "called off after {looks} looks");
            if !off {
                assert_eq!((out, looks > 0), (tiers.clone(), true));
                break;
            }
            assert_eq!(a.loop_tiers(l), tiers, "asked again after {looks} looks");
        }
    });
    assert_eq!(a.set_stops(l, &[n[0], n[1], n[2], n[0]]), 0, "{}", a.issues());
    a.settle_owed();
    assert!(a.w.svc.lines[l as usize].running && !a.w.net.line_broken[l as usize]);
    assert!(a.w.net.line_one_way[l as usize] && a.line_one_way(l), "closed set to One way");

    // Creating a closed loop directly on one-way track also sets it One way.
    let l_dir = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l_dir, &[n[0], n[1], n[2], n[0]], 4, 2, 2, 30.0, 180.0, 0, 0, "LD".into()), 0, "{}", a.issues());
    assert!(a.w.svc.lines[l_dir as usize].running && !a.w.net.line_broken[l_dir as usize]);
    assert!(a.w.net.line_one_way[l_dir as usize] && a.line_one_way(l_dir), "created closed on one-way track is set One way");

    // Two-way triangle: the same close stays Both ways with two laps.
    let (mut b, n2, _) = triangle();
    let l2 = b.new_line_id();
    assert_eq!(b.set_line_with_trains(l2, &[n2[0], n2[1], n2[2]], 4, 2, 2, 30.0, 180.0, 0, 0, "L2".into()), 0, "{}", b.issues());
    assert_eq!(b.set_stops(l2, &[n2[0], n2[1], n2[2], n2[0]]), 0, "{}", b.issues());
    b.settle_owed();
    assert!(b.w.svc.lines[l2 as usize].running && !b.w.net.line_broken[l2 as usize]);
    assert!(!b.w.net.line_one_way[l2 as usize] && !b.line_one_way(l2), "stays Both ways");
    assert_eq!(back_nodes(&b, l2), vec![n2[0], n2[2], n2[1], n2[0]]);
}

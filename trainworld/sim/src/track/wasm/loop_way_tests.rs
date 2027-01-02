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
    assert_eq!(a.set_edges_oneway(&[e[0]], &[1]), 0, "{}", a.issues());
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

    assert_eq!(a.set_edges_oneway(&[e[0]], &[1]), 0, "{}", a.issues());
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
    assert_eq!(a.set_edges_oneway(&[e[0]], &[1]), 0, "{}", a.issues());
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
    assert_eq!(a.set_edges_oneway(&[e[0]], &[0]), 0, "{}", a.issues());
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
    assert_eq!(a.set_edges_oneway(&[legs[0]], &[w_a]), 0, "{}", a.issues());
    assert_eq!(a.set_edges_oneway(&[legs[1]], &[w_b]), 0, "{}", a.issues());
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
    assert_eq!(a.set_line_with_trains(l, &[st[0], st[1], st[2], st[0]], 4, 2, 0, 0, 0, "L".into()), 0, "{}", a.issue_kinds());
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
    assert_eq!(a.set_line_with_trains(k, &[st[0], st[1], st[2], st[0]], 4, 2, 0, 0, 0, "K".into()), 0, "{}", a.issue_kinds());
    // the station only run 1's leg passes: the circle goes round that way, one lap
    assert_eq!(a.add_stop(k, st[3]), 0, "{}", a.issues());
    assert_eq!(a.w.net.line_stops(k).len(), 5, "one lap, not three: {:?}", a.w.net.line_stops(k));
    assert!(termini(&a).is_empty(), "{:?}", termini(&a));
    assert_eq!(a.remove_line(k), 0, "{}", a.issues());
    let w_b2 = way(&a.w.net, legs[1], true);
    assert_eq!(a.set_edges_oneway(&[legs[1]], &[w_b2]), 0, "{}", a.issues());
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
            assert_eq!(a.set_line_with_trains(l, &[r.st_a, r.st_b, r.st_c, r.st_d, r.st_a], 4, 2, 2, 0, 0, "L".into()), 0, "{}", a.issues());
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
    assert_eq!(a.set_edges_oneway(&[e[0]], &[1]), 0, "{}", a.issues());
    assert!(a.w.net.line_broken[l as usize] && !a.w.svc.lines[l as usize].running, "one-way track breaks it");
    assert_eq!(a.w.net.check_line(l), Err(crate::track::net::Issue::NoLapBack { line: l }));
    assert_eq!(a.set_edges_oneway(&[e[0]], &[0]), 0, "{}", a.issues());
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
    assert_eq!(a.set_edges_oneway(&[e[0]], &[1]), 0, "{}", a.issues());
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &[n[0], n[1]], 4, 2, 2, 0, 0, "L".into()), 0, "{}", a.issues());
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
    assert_eq!(a.set_line_with_trains(l_dir, &[n[0], n[1], n[2], n[0]], 4, 2, 2, 0, 0, "LD".into()), 0, "{}", a.issues());
    assert!(a.w.svc.lines[l_dir as usize].running && !a.w.net.line_broken[l_dir as usize]);
    assert!(a.w.net.line_one_way[l_dir as usize] && a.line_one_way(l_dir), "created closed on one-way track is set One way");

    // Two-way triangle: the same close stays Both ways with two laps.
    let (mut b, n2, _) = triangle();
    let l2 = b.new_line_id();
    assert_eq!(b.set_line_with_trains(l2, &[n2[0], n2[1], n2[2]], 4, 2, 2, 0, 0, "L2".into()), 0, "{}", b.issues());
    assert_eq!(b.set_stops(l2, &[n2[0], n2[1], n2[2], n2[0]]), 0, "{}", b.issues());
    b.settle_owed();
    assert!(b.w.svc.lines[l2 as usize].running && !b.w.net.line_broken[l2 as usize]);
    assert!(!b.w.net.line_one_way[l2 as usize] && !b.line_one_way(l2), "stays Both ways");
    assert_eq!(back_nodes(&b, l2), vec![n2[0], n2[2], n2[1], n2[0]]);
    a_ring_with_one_way_stops_closes();
    a_ring_with_a_terminus_closes();
    a_ring_with_a_shortcut_past_a_one_way_stop_closes();
    a_figure_eight_closes_and_opens();
    a_way_that_goes_round_again_closes_once_round();
}

/// T-8165: a line whose way out or way back stops at a one-way stop out of order, so it goes round the ring again for it, drawn
/// from either end: closed, both laps go round once and the stop is where its lap passes it.
fn a_way_that_goes_round_again_closes_once_round() {
    use crate::track::wasm::test_util::scenes;
    for (from_d, twice) in [(false, 0), (false, 1), (true, 0), (true, 1)] {
        let case = format!("drawn from {}, way {twice} twice", if from_d { "D" } else { "A" });
        let mut r = scenes::double_ring();
        let a = &mut r.a;
        // (trains run east past X on the lower track)
        let dy = if (twice == 0) != from_d { -10.0 } else { 10.0 };
        a.set_station_one(&[0.0, 1500.0 + dy]);
        assert_eq!(a.add_station(2, scenes::piece_near(a, 0.0, 1500.0), 0.0, 1500.0, 60, "X".into()), 0, "{case}: {}", a.issues());
        a.set_station_one(&[]);
        let x = scenes::station_named(a, "X");
        assert_eq!(a.construct_all(), 0, "{case}: {}", a.issues());

        let mut list = vec![r.st_a, r.st_b, r.st_c, r.st_d];
        if from_d { list.reverse(); }
        let l = a.new_line_id();
        assert_eq!(a.set_line_with_trains(l, &list, 4, 2, 2, 0, 0, "L".into()), 0, "{case}: {}", a.issues());
        assert_eq!(a.set_line_exact(l, true), 0, "{case}: {}", a.issues());
        let with_x = |between: [u32; 2]| {
            let mut ways = [list.clone(), list.iter().rev().copied().collect::<Vec<_>>()];
            let k = ways[twice].iter().position(|n| between.contains(n)).unwrap();
            ways[twice].insert(k + 1, x);
            ways
        };
        let [out, back] = with_x([r.st_c, r.st_d]);
        assert_eq!(super::exact_tests::set_exact_runs(a, l, &out, &back), 0, "{case}: {}", a.issues());
        a.settle_owed();
        let lengths = |a: &TrackApi| {
            let (net, d) = (&a.w.net, a.w.net.line_data(l).unwrap());
            [d.path.clone(), crate::track::wasm::route_search::line_back(net, &d)].map(|path| path.iter().map(|&p| net.entry_len(p)).sum::<f64>())
        };
        let open = lengths(a);
        assert!(open[twice] > 1.5 * open[1 - twice], "{case}: premise: that way goes round again: {open:?}");

        let first = list[0];
        assert!(a.loop_tiers(l).chunks_exact(3).any(|c| c[0] as u32 == first && c[1] as u32 == 5), "{case}: closing is offered");
        let listed = a.w.net.line_stops(l).to_vec();
        assert_eq!(a.set_stops(l, &[&listed[..], &[first]].concat()), 0, "{case}: {}", a.issues());
        a.settle_owed();
        assert!(!a.line_broken(l) && !a.line_one_way(l), "{case}: {}", a.line_issue(l));
        let made = a.w.net.line_runs(l).each_ref().map(|run| run.iter().map(|s| s.node).collect::<Vec<_>>());
        let [out, back] = with_x([r.st_a, r.st_b]);
        assert_eq!(made, [[&out[..], &[first]].concat(), [&[first], &back[..]].concat()], "{case}, closed");
        // (the two tracks differ by a little in the curves)
        let laps = lengths(a);
        assert!((laps[0] - laps[1]).abs() < 50.0 && laps[twice] < open[twice], "{case}: both laps go round once: {laps:?}, open {open:?}");
    }
}

/// T-8165: a one-way stop on the long way round a shortcut: the lap of the way that made it still goes by it.
fn a_ring_with_a_shortcut_past_a_one_way_stop_closes() {
    use crate::track::wasm::test_util::{at_node, ends, free, node_near, scenes};
    for (way, dx) in [(0, -10.0), (1, 10.0)] {
        let mut r = scenes::double_ring();
        let a = &mut r.a;
        assert_eq!(a.add_route(&ends(free(1500.0, 800.0), free(1500.0, -800.0)), &[], 2, false), 0, "{}", a.issues());
        for y in [1500.0, -1500.0f64] {
            let on = [2.0, scenes::piece_near(a, 1000.0, y) as f64, 1000.0, y, 0.0];
            let leg = ends(on, at_node(a, node_near(a, 1500.0, 800.0 * y.signum())));
            assert_eq!(a.add_route(&leg, &[], 2, false), 0, "{}", a.issues());
        }
        a.set_station_one(&[2000.0 + dx, 0.0]);
        assert_eq!(a.add_station(2, scenes::piece_near(a, 2000.0, 0.0), 2000.0, 0.0, 60, "X".into()), 0, "{}", a.issues());
        a.set_station_one(&[]);
        let x = scenes::station_named(a, "X");
        assert_eq!(a.construct_all(), 0, "{}", a.issues());

        let l = a.new_line_id();
        assert_eq!(a.set_line_with_trains(l, &[r.st_a, r.st_b, r.st_c], 4, 2, 2, 0, 0, "L".into()), 0, "{}", a.issues());
        assert_eq!(a.toggle_stop(l, x), 0, "{}", a.issues());
        a.settle_owed();
        let made = |a: &TrackApi| a.w.net.line_runs(l).each_ref().map(|run| run.iter().map(|s| s.node).collect::<Vec<_>>());
        let mut want = [vec![r.st_a, r.st_b, r.st_c, r.st_a], vec![r.st_a, r.st_c, r.st_b, r.st_a]];
        want[way].insert(2, x);
        assert_eq!(made(a), [want[0][..want[0].len() - 1].to_vec(), want[1][1..].to_vec()], "way {way}: premise: only it stops at X");
        assert!(a.loop_tiers(l).chunks_exact(3).any(|c| c[0] as u32 == r.st_a && c[1] as u32 == 5), "way {way}: closing is offered");
        assert_eq!(a.set_stops(l, &[r.st_a, r.st_b, x, r.st_c, r.st_a]), 0, "way {way}: {}", a.issues());
        a.settle_owed();
        assert!(!a.line_broken(l) && !a.line_one_way(l), "way {way}: {}", a.line_issue(l));
        assert_eq!(made(a), want, "way {way}, closed");
    }
}

/// T-8165: two rings through one station, where the line starts: closed and opened again, it keeps the stops of both.
fn a_figure_eight_closes_and_opens() {
    use crate::track::wasm::test_util::{at_node, ends, free, node_near, scenes};
    let mut r = scenes::double_ring();
    let a = &mut r.a;
    let top = [700.0, 3500.0, 300.0, 0.0, -2300.0, 3500.0, 300.0, 0.0];
    assert_eq!(a.add_route(&ends(free(700.0, 2200.0), free(-2300.0, 2200.0)), &top, 2, false), 0, "{}", a.issues());
    for (x, to) in [(100.0, 700.0), (-1500.0, -2300.0)] {
        let on = [2.0, scenes::piece_near(a, x, 1500.0) as f64, x, 1500.0, 0.0];
        assert_eq!(a.add_route(&ends(on, at_node(a, node_near(a, to, 2200.0))), &[], 2, false), 0, "{}", a.issues());
    }
    let [east, west] = [("E", 700.0), ("W", -2300.0)].map(|(name, x)| {
        assert_eq!(a.add_station(2, scenes::piece_near(a, x, 2700.0), x, 2700.0, 120, name.into()), 0, "{}", a.issues());
        scenes::station_named(a, name)
    });
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let (l, open) = (a.new_line_id(), [r.st_a, r.st_b, r.st_c, r.st_a, east, west]);
    assert_eq!(a.set_line_with_trains(l, &open, 4, 2, 2, 0, 0, "L".into()), 0, "{}", a.issues());
    let ring = [&open[..], &open[..1]].concat();
    assert_eq!(a.set_stops(l, &ring), 0, "{}", a.issues());
    a.settle_owed();
    assert!(!a.line_broken(l) && !a.line_one_way(l), "{}", a.line_issue(l));
    let made = |a: &TrackApi| a.w.net.line_runs(l).each_ref().map(|run| run.iter().map(|s| s.node).collect::<Vec<_>>());
    let both_ways = |stops: &[u32]| [stops.to_vec(), stops.iter().rev().copied().collect()];
    assert_eq!(made(a), both_ways(&ring), "closed");
    assert_eq!(a.open_loop(l), 0, "{}", a.issues());
    a.settle_owed();
    assert!(!a.line_broken(l), "opened: {}", a.line_issue(l));
    assert_eq!(made(a), both_ways(&open), "opened");
}

/// T-8165: closing a line keeps every stop each way makes and adds only the one that closes it: stops with a platform for
/// one way only, on either track or both, with exact stops, and with a waypoint, which stays where it was.
fn a_ring_with_one_way_stops_closes() {
    use crate::track::wasm::test_util::scenes;
    // (closer on the other track, the second would be the first one's other platform)
    let (out, back) = ((0.0, -10.0), (-300.0, 10.0));
    let length = |a: &TrackApi, l: u32| a.w.net.line_path(l).iter().map(|&p| a.w.net.entry_len(p)).sum::<f64>();
    let round = {
        let mut r = scenes::double_ring();
        let l = r.a.new_line_id();
        assert_eq!(r.a.set_line_with_trains(l, &[r.st_a, r.st_b, r.st_c, r.st_d, r.st_a], 4, 2, 2, 0, 0, "P".into()), 0, "{}", r.a.issues());
        length(&r.a, l)
    };
    for (sides, exact, via) in [
        (vec![out], false, false),
        (vec![back], false, false),
        (vec![out, back], false, false),
        (vec![out, back], true, false),
        (vec![out, back], false, true),
    ] {
        let case = format!("{sides:?}, exact {exact}, waypoint {via}");
        let mut r = scenes::double_ring();
        let a = &mut r.a;
        let ones: Vec<u32> = sides.iter().enumerate().map(|(i, &(x, dy))| {
            let (e, name) = (scenes::piece_near(a, x, 1500.0), format!("X{i}"));
            a.set_station_one(&[x, 1500.0 + dy]);
            assert_eq!(a.add_station(2, e, x, 1500.0, 60, name.clone()), 0, "{case}: {}", a.issues());
            a.set_station_one(&[]);
            scenes::station_named(a, &name)
        }).collect();
        assert_eq!(a.construct_all(), 0, "{case}: {}", a.issues());
        let l = a.new_line_id();
        // The one-way stops are clicked on last: drawn with them, the crossover at A can come past one, which trains then pass
        // on the wrong track.
        assert_eq!(a.set_line_with_trains(l, &[r.st_a, r.st_b, r.st_c, r.st_d], 4, 2, 2, 0, 0, "L".into()), 0, "{case}: {}", a.issues());
        for &x in &ones { assert_eq!(a.toggle_stop(l, x), 0, "{case}: {}", a.issues()); }
        if exact { assert_eq!(a.set_line_exact(l, true), 0, "{case}: {}", a.issues()); }
        if via {
            let e = scenes::piece_near(a, -400.0, -1500.0);
            assert_eq!(a.add_line_via(l, e, 0, 0.5), 0, "{case}: {}", a.issues());
        }
        let made = |a: &TrackApi| a.w.net.line_runs(l).each_ref().map(|run| run.iter().map(|s| s.node).collect::<Vec<_>>());
        // (by its place on the map: the crossovers at the ends go as the line closes, which renumbers pieces)
        let vias = |a: &TrackApi| a.w.net.line_vias(l).iter().map(|v| {
            let (x, y, _) = crate::track::geom::pos_at(a.w.net.edge_pieces(v.piece), v.s as f64);
            (v.run, v.hop, v.key, x.round() as i32, y.round() as i32)
        }).collect::<Vec<_>>();
        let (was, spots) = (made(a), vias(a));
        assert_eq!(spots.len(), usize::from(via), "{case}");
        for (x, &(_, dy)) in ones.iter().zip(&sides) {
            assert_eq!(was.each_ref().map(|run| run.contains(x)), [dy < 0.0, dy > 0.0], "{case}: premise: each one-way stop is made one way: {was:?}");
        }

        let mut list = a.w.net.line_stops(l).to_vec();
        let first = list[0];
        let tiers = a.loop_tiers(l);
        assert!(tiers.chunks_exact(3).any(|c| c[0] as u32 == first&& c[1] as u32 == 5), "{case}: closing is offered at the first stop: {tiers:?}");
        list.push(first);
        assert_eq!(a.set_stops(l, &list), 0, "{case}: {}", a.issues());
        a.settle_owed();
        let want = [[was[0].clone(), vec![first]].concat(), [vec![first], was[1].clone()].concat()];
        let closed = |a: &TrackApi, when: &str| {
            assert!(!a.line_broken(l) && !a.line_one_way(l) && a.w.svc.lines[l as usize].kind == LoopKind::Circle, "{case}, {when}: {}", a.line_issue(l));
            assert_eq!(made(a), want, "{case}, {when}");
            assert_eq!(vias(a), spots, "{case}, {when}: the waypoint stays");
            assert!((length(a, l) - round).abs() < 1.0, "{case}, {when}: once round is {round} m, lap 0 {} m", length(a, l));
        };
        closed(a, "closed");
        let mut again = api();
        assert!(again.load(&a.save()), "{case}");
        closed(&again, "loaded");

        // Opened at a one-way stop, which both ways then end at, and closed again: only the lap passing its platform makes it,
        // and the exact line's list, which leaves out the way back's own stop, doesn't lose it.
        if let (&[x0, x1], false) = (&ones[..], exact || via) {
            assert_eq!(a.set_stops(l, &[r.st_b, r.st_c, r.st_d, r.st_a, x1, x0]), 0, "{case}: {}", a.issues());
            assert_eq!(a.set_line_exact(l, true), 0, "{case}: {}", a.issues());
            a.settle_owed();
            let open = a.w.net.line_stops(l).to_vec();
            assert_eq!(open, [r.st_b, r.st_c, r.st_d, r.st_a, x0], "{case}: premise: the exact list leaves out X1");
            assert!(a.loop_tiers(l).chunks_exact(3).any(|c| c[0] as u32 == r.st_b && c[1] as u32 == 5), "{case}: closing is offered at B");
            assert_eq!(a.set_stops(l, &[&open[..], &open[..1]].concat()), 0, "{case}: {}", a.issues());
            a.settle_owed();
            let from_b = |lap: &[u32]| {
                let k = lap.iter().position(|&n| n == r.st_b).unwrap();
                [&lap[k..], &lap[1..=k]].concat()
            };
            assert_eq!(made(a), want.each_ref().map(|lap| from_b(lap)), "{case}, opened at a one-way stop and closed");
        }
    }
}

/// T-8165: a ring by way of a terminus on a stub, which both laps run in and out of, and a stop only the way back makes:
/// closed, each lap makes the stops its way made.
fn a_ring_with_a_terminus_closes() {
    use crate::track::wasm::test_util::{at_node, ends, free, node_near, scenes, tool_station};
    for exact in [false, true] {
        let mut r = scenes::double_ring();
        let a = &mut r.a;
        assert_eq!(a.add_route(&ends(free(0.0, -2400.0), free(0.0, -3000.0)), &[], 2, false), 0, "{}", a.issues());
        let head = node_near(a, 0.0, -2400.0);
        for x in [650.0, -650.0] {
            let on = [2.0, scenes::piece_near(a, x, -1500.0) as f64, x, -1500.0, 0.0];
            assert_eq!(a.add_route(&ends(on, at_node(a, head)), &[], 2, false), 0, "{}", a.issues());
        }
        let end = node_near(a, 0.0, -3000.0);
        let t = tool_station(a, end, 120, "T");
        a.set_station_one(&[-300.0, 1510.0]);
        assert_eq!(a.add_station(2, scenes::piece_near(a, -300.0, 1500.0), -300.0, 1500.0, 60, "X".into()), 0, "{}", a.issues());
        a.set_station_one(&[]);
        let x = scenes::station_named(a, "X");
        assert_eq!(a.construct_all(), 0, "{}", a.issues());

        let l = a.new_line_id();
        assert_eq!(a.set_line_with_trains(l, &[r.st_a, r.st_b, r.st_c, r.st_d, r.st_a], 4, 2, 2, 0, 0, "L".into()), 0, "{}", a.issues());
        for st in [t, x] { assert_eq!(a.toggle_stop(l, st), 0, "{}", a.issues()); }
        a.settle_owed();
        let made = |a: &TrackApi| a.w.net.line_runs(l).each_ref().map(|run| run.iter().map(|s| s.node).collect::<Vec<_>>());
        let ring = [vec![r.st_a, r.st_b, r.st_c, t, r.st_d, r.st_a], vec![r.st_a, r.st_d, t, r.st_c, r.st_b, x, r.st_a]];
        assert_eq!(made(a), ring, "exact {exact}: premise: only the way back stops at X");

        assert_eq!(a.open_loop(l), 0, "exact {exact}: {}", a.issues());
        if exact { assert_eq!(a.set_line_exact(l, true), 0, "{}", a.issues()); }
        a.settle_owed();
        assert_eq!(made(a), [ring[0][..5].to_vec(), ring[1][1..].to_vec()], "exact {exact}, opened");
        let mut list = a.w.net.line_stops(l).to_vec();
        list.push(list[0]);
        assert!(a.loop_tiers(l).chunks_exact(3).any(|c| c[0] as u32 == list[0] && c[1] as u32 == 5), "exact {exact}: closing is offered");
        assert_eq!(a.set_stops(l, &list), 0, "exact {exact}: {}", a.issues());
        a.settle_owed();
        assert!(!a.line_broken(l) && !a.line_one_way(l), "exact {exact}: {}", a.line_issue(l));
        assert_eq!(made(a), ring, "exact {exact}, closed");
    }
}

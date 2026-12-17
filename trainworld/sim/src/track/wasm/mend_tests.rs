//! T-5414 Option A: the one-time cycle mend of a save from before full cycles (notes/T-5414-option-a.md section 4).

use super::*;
use crate::track::save::{LEVEL, LOOPS_LEVEL, OLD_CYCLES};
use crate::track::wasm::test_util::{api_rich as api, auto_off, free, node_near, ones_at, plat_of};

#[test]
#[ignore]
fn t6299_old_save_end_without_room_runs() {
    let path = std::env::var("T6179_SAVE").expect("pass the Korea day-1737 save with --save");
    std::thread::Builder::new()
        .stack_size(256 << 20)
        .spawn(move || {
            TrackApi::disable_reuse_check_for_timing();
            let (level, raw) = save_net(&path).unwrap();
            let converted = TrackApi::convert_save_frame(&raw, 2);
            let bytes = if converted.is_empty() { raw } else { converted };
            let saved = crate::track::save::decode_at(super::super::saves::split_eras(&bytes).0, level).unwrap();
            let l = 24;
            let trains = saved.line_trains[l as usize];
            // Both real turns now run out past the junctions, changing round-trip time and capacity at fixed train counts.
            let tph = [10.589409, 5.570639, 10.565547, 5.600255, 2.8055484];
            drop(saved);
            let a = load_real_bytes(&path, level, &bytes);
            assert!(a.load_mended().contains(&l) && !a.line_broken(l));
            assert!(a.line_legacy_ends(l).is_empty(), "line 24 legacy ends {:?}", a.line_legacy_ends(l));
            let changes = a.load_changes();
            for line in a.load_mended() {
                assert_eq!(changes.chunks_exact(3).any(|row| row == [2, line, 0]), !a.line_legacy_ends(line).is_empty());
            }
            let net = &a.w.net;
            let back = net.back_path(l).unwrap();
            let cycle: Vec<_> = net.line_path(l).iter().chain(back.iter()).copied().collect();
            for s in [1998, 2435] {
                let mut moves = cycle.iter().copied().zip(cycle.iter().copied().cycle().skip(1));
                let (p, q) = moves.find(|&(p, q)| net.stub_w(p, q).is_some_and(|w| w.r == s && w.slow_s == 0.0))
                    .unwrap_or_else(|| panic!("line {l} has no short stub turn at {s}"));
                eprintln!("line {l} end {s}: crossover move {p:?} -> {q:?}");
            }
            assert_eq!(a.w.net.line_trains[l as usize], trains);
            assert_eq!(a.w.net.line_tph[l as usize], tph);
            assert_eq!(a.slow_end(l), None);
            assert!(a.w.net.line_breaks(l).is_empty());
        })
        .unwrap()
        .join()
        .unwrap();
}

fn edges(a: &TrackApi) -> usize {
    (0..a.w.net.edge_count() as u32).filter(|&e| a.w.net.edge_ok(e)).count()
}

const OLD_TRAINS: [u32; 3] = [4, 2, 0];

fn assert_mended_trains(a: &TrackApi) {
    use crate::track::wasm::service::{HELD_CAP, HELD_STRIDE};
    let held = a.line_held(0);
    let expected = std::array::from_fn(|row| {
        let cap = held[row * HELD_STRIDE + HELD_CAP] as u32;
        if cap == 0 { OLD_TRAINS[row] } else { OLD_TRAINS[row].min(cap) }
    });
    assert_eq!(a.w.net.line_trains[0], Some(expected), "saved trains up to the repaired line's cap");
}

/// Line `l` along `stops` as a save from before full cycles holds it: on the track as drawn, no crossover laid for it.
pub(crate) fn old_line(a: &mut TrackApi, l: u32, stops: &[u32]) {
    let d = crate::track::tests::line_data(&a.w, stops, l, Some(OLD_TRAINS));
    assert!(a.w.sketch(Op::Line { id: l, data: Some(d) }, false).is_ok());
    a.w.reload();
}

/// Double track at `y` from 0 to 4000 with stations at 800 and 3200 (auto-crossovers off: nothing laid).
fn double_at(a: &mut TrackApi, y: f64) -> [u32; 2] {
    assert_eq!(a.add_route(&[free(0.0, y), free(4000.0, y)].concat(), &[], 2, false), 0, "{}", a.issues());
    let e = (0..a.w.net.edge_count() as u32).filter(|&e| a.w.net.edge_ok(e)).find(|&e| (a.w.net.node_y[a.w.net.edge_a[e as usize] as usize] - y).abs() < 1.0).unwrap();
    assert_eq!(a.add_station(3, e, 800.0, y, 120, "W".into()), 0, "{}", a.issues());
    assert_eq!(a.add_station(3, e, 3200.0, y, 120, "E".into()), 0, "{}", a.issues());
    [node_near(a, 800.0, y), node_near(a, 3200.0, y)]
}

/// An old line `0` with no way to turn, and line 1, a running line built as today's game builds it, saved.
fn old_save() -> (Vec<u8>, TrackApi) {
    let mut a = api();
    a.set_auto_crossovers(false);
    let m = double_at(&mut a, 0.0);
    old_line(&mut a, 0, &m);
    a.set_auto_crossovers(true);
    let v = double_at(&mut a, 20_000.0);
    assert_eq!(a.set_line_with_trains(1, &v, 4, 2, 0, 30.0, 180.0, 0, 0, "V".into()), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert!(a.line_broken(0) && !a.line_broken(1), "line 0 has no turn, line 1 runs");
    (a.save(), a)
}

fn old_partway_turn() -> TrackApi {
    let (_, mut a) = old_save();
    let mut d = a.w.net.line_data(0).unwrap();
    let from_end = crate::track::net::with_part(d.path[0], 0);
    d.path.splice(..0, [a.w.net.partner_entry(from_end).unwrap(), from_end]);
    a.w.net.set_line(0, Some(d)).unwrap();
    a
}

#[test]
fn t6603_join_mend_builds_service_once() {
    use crate::track::wasm::test_util::{at_node, edge_at, ends};
    let mut a = api();
    let mut from = free(0.0, 0.0);
    for x in [2000.0, 4000.0, 6000.0] {
        assert_eq!(a.add_route(&ends(from, free(x, 0.0)), &[], 2, false), 0, "{}", a.issues());
        from = at_node(&a, node_near(&a, x, 0.0));
    }
    let stops = [0.0, 6000.0].map(|x| {
        let n = node_near(&a, x, 0.0);
        assert_eq!(a.add_station(1, n, x, 0.0, 200, "S".into()), 0, "{}", a.issues());
        n
    });
    assert_eq!(a.set_line_with_trains(0, &stops, 4, 2, 0, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());

    let mid = edge_at(&a, 3000.0);
    // The old 2-4-2 fan let the saved line use the outer tracks. Settling leaves only the inner pair.
    let net = &mut a.w.net;
    let mut d = net.edge_data(mid).unwrap();
    for node in [d.a, d.b] {
        for end in net.node_ends(node) {
            net.edge_recs[end.edge as usize].recs_mut()[end.slot].end[end.w as usize] = 0;
        }
        net.set_conns(node, vec![]);
    }
    d.tracks = Tracks::new(4);
    for (r, key) in d.tracks.recs_mut().iter_mut().zip([0, 2, 3, 1]) {
        r.key = key;
    }
    net.set_edge(mid, Some(d)).unwrap();
    let bytes = a.save();
    let level = crate::track::save::STORED_JOINS_LEVEL - 1;
    let before = load_fill(&bytes, level);
    assert!(before.svc.lines[0].running);
    let mut b = api();
    b.set_load_level(level);
    assert!(b.load(&bytes));
    assert_eq!(b.load_mended(), [0]);
    assert!(b.w.svc.lines[0].running);
    let log = crate::progress::take_log();
    assert_eq!(log.iter().filter(|(step, _)| step == "service").count(), 1, "{log:?}");
}

#[test]
#[ignore]
fn t6722_world_sandbox_day73_line_22() {
    let path = std::env::var("T6179_SAVE").expect("pass World Sandbox day 73 with --save");
    std::thread::Builder::new()
        .stack_size(256 << 20)
        .spawn(move || {
            TrackApi::disable_reuse_check_for_timing();
            let a = load_real(&path).expect("loads");
            // Settling before the join repairs cuts the saved 9/10/11 to 2/2/2.
            assert_eq!(a.w.net.line_trains[22], Some([8, 8, 9]));
        })
        .unwrap()
        .join()
        .unwrap();
}

#[test]
fn t6305_partway_turn_that_loses_service_is_reported() {
    let mut a = old_partway_turn();
    let mut b = api();
    b.w = load_fill(&a.save(), OLD_CYCLES);
    assert!(matches!(b.w.net.check_line(0), Err(Issue::LinePath { .. })));
    let ran = b.running_before_repairs();
    assert!(ran.contains(&0), "the saved turn reached both stops under the old rules");

    // Lose access to the second stop during conversion so the partway repair cannot succeed.
    let mut d = a.w.net.line_data(0).unwrap();
    d.stops[1] = a.w.net.line_stops(1)[1];
    a.w.net.set_line(0, Some(d)).unwrap();
    b.w = load_fill(&a.save(), OLD_CYCLES);
    b.mend_old_cycles(true, &[], &[]);
    b.w.rebuild_service();
    b.record_stopped(ran, &[]);
    assert!(b.line_broken(0) && b.load_mended().is_empty());
    assert_eq!(b.load_changes(), [0, 0, 0]);
}

#[test]
fn t6336_old_line_reversing_onto_the_other_track_is_mended() {
    let mut a = old_partway_turn();
    let bytes = a.save();

    let mut current = api();
    current.set_load_level(LEVEL);
    assert!(current.load(&bytes));
    assert!(matches!(current.w.net.check_line(0), Err(Issue::LinePath { .. })));
    assert!(current.load_mended().is_empty());

    for (level, older) in [(OLD_CYCLES, false), (LEVEL, true)] {
        let mut b = api();
        b.set_load_level(level);
        b.set_load_older_update(older);
        assert!(b.load(&bytes));
        assert_eq!(b.load_mended(), [0]);
        assert!(b.load_stopped().is_empty());
        assert!(!b.line_broken(0) && b.w.net.check_line(0).is_ok());
        assert_eq!(b.w.net.line_stops(0), a.w.net.line_stops(0));
        assert_mended_trains(&b);
        assert_eq!(b.w.net.line_path(1), a.w.net.line_path(1));
        assert_eq!(b.w.net.line_back[1], a.w.net.line_back[1]);
        assert_eq!(b.w.net.line_runs(1), a.w.net.line_runs(1));
        assert!(!b.line_broken(1));
    }

    // A crossover cannot reach a stop on the disconnected line.
    let mut d = a.w.net.line_data(0).unwrap();
    d.stops[1] = a.w.net.line_stops(1)[1];
    a.w.net.set_line(0, Some(d)).unwrap();
    let mut b = api();
    b.set_load_level(OLD_CYCLES);
    assert!(b.load(&a.save()));
    assert!(b.line_broken(0) && b.load_mended().is_empty());
    assert!(b.mend.stopped.is_empty());
    assert!(b.load_stopped().is_empty());
    assert!(b.load_changes().is_empty(), "the disconnected line was already broken");
    b.set_load_older_update(true);
    assert!(b.load(&a.save()));
    assert!(b.line_broken(0) && b.load_changes().is_empty(), "a failed update retry is silent");
}

// Inspect the fill before TrackApi takes its list for the relay.
fn load_fill(bytes: &[u8], level: u32) -> TrackWorld {
    let mut net = crate::track::save::decode_at(super::super::saves::split_eras(bytes).0, level).unwrap();
    net.cycle_lenient = level <= OLD_CYCLES;
    TrackWorld::loaded(net, false)
}

#[test]
#[ignore]
fn t6400_current_nyc_keeps_returns() {
    let bytes = load_real(&city_saves()[0].1).unwrap().save();
    let world = load_fill(&bytes, LEVEL);
    assert!(world.load_routed.is_empty(), "current NYC {:?}", world.load_routed);
}

fn assert_no_more_turns(net: &Network, l: u32) {
    let inp = crate::track::net::CycleInput::line(net, l).unwrap();
    let mut turns = crate::track::net::Candidates::turnbacks();
    let proposal = net.propose_cycle(&inp.runs(), &mut turns).unwrap();
    assert!(proposal.laid.is_empty(), "line {l} still wants {:?}", proposal.laid);
}

#[test]
fn t6400_load_routed_line_gets_the_edit_crossovers() {
    use crate::track::wasm::stubturn_tests::{double, draw_xo, station};
    let track = || {
        let mut a = double(8000.0, false);
        let stops = [station(&mut a, 2500.0, "W"), station(&mut a, 5500.0, "E")];
        draw_xo(&mut a, 500.0, 2.0, 350.0, -2.0);
        draw_xo(&mut a, 7500.0, -2.0, 7650.0, 2.0);
        (a, stops)
    };
    let (mut a, stops) = track();
    old_line(&mut a, 0, &stops);
    a.set_auto_crossovers(true);
    a.auto_turnbacks = true;
    let v = double_at(&mut a, 20_000.0);
    assert_eq!(a.set_line_with_trains(1, &v, 4, 2, 0, 30.0, 180.0, 0, 0, "V".into()), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let cost = |net: &Network| {
        let inp = crate::track::net::CycleInput::line(net, 0).unwrap();
        net.route_cycle(&inp.runs()).unwrap().cost_s
    };
    a.w.net.line_runs[0][0].last_mut().unwrap().pin = crate::track::runs::Pin::Pinned;
    let pinned = pins(&a.w.net.line_data(0).unwrap());
    assert!(!pinned.is_empty());
    let far = cost(&a.w.net);
    // old_line reloads the fixture, so omit the return at the save boundary.
    let back = a.w.net.line_back[0].take();
    let bytes = a.save();
    a.w.net.line_back[0] = back;
    let fill = load_fill(&bytes, OLD_CYCLES);
    assert_eq!(fill.load_routed, [0]);
    let saved = fill.net.line_data(1).unwrap();
    assert!(saved.back.is_some());

    let mut off = api();
    auto_off(&mut off);
    off.set_load_level(OLD_CYCLES);
    assert!(off.load(&bytes));
    assert_eq!(edges(&off), edges(&a));
    assert!(!off.line_broken(0));
    assert_eq!(pins(&off.w.net.line_data(0).unwrap()), pinned);
    assert_eq!(cost(&off.w.net), far);

    let mut b = api();
    b.set_load_level(OLD_CYCLES);
    assert!(b.load(&bytes));
    assert!(b.load_mended().is_empty());
    assert!(b.load_changes().is_empty(), "the relay is not an old-save mend");
    let net = &b.w.net;
    assert!(!b.line_broken(0) && net.check_line(0).is_ok());
    assert_eq!(pins(&net.line_data(0).unwrap()), pinned);
    assert_eq!(net.line_data(1).unwrap(), saved);
    let crossings = |n: &Network| {
        let mut pairs = Vec::new();
        for e in (0..n.edge_count() as u32).filter(|&e| n.is_crossover_single(e)) {
            let mut ends = [n.edge_a[e as usize], n.edge_b[e as usize]].map(|k| (n.node_x[k as usize], n.node_y[k as usize]));
            if ends.iter().all(|&(_, y)| y.abs() < 5.0) {
                ends.sort_by(|a, b| a.0.total_cmp(&b.0));
                pairs.push(ends);
            }
        }
        pairs.sort_by(|a, b| a[0].0.total_cmp(&b[0].0));
        pairs
    };
    let loaded = crossings(net);
    let (mut edit, stops) = track();
    edit.set_auto_crossovers(true);
    assert_eq!(edit.set_line_with_trains(0, &stops, 4, 2, 0, 30.0, 180.0, 0, 0, "L0".into()), 0, "{}", edit.issues());
    let fresh = crossings(&edit.w.net);
    assert_eq!(loaded.len(), fresh.len(), "{loaded:?} vs {fresh:?}");
    for (&(x, y), &(u, v)) in loaded.iter().flatten().zip(fresh.iter().flatten()) {
        assert!((x - u).hypot(y - v) <= 5.0, "{loaded:?} vs {fresh:?}");
    }
    assert!(cost(net) < far);
    assert_no_more_turns(net, 0);
    assert_settled("relayed", &mut b);
}

#[test]
fn t6705_old_save_line_gets_its_own_far_crossover() {
    use crate::track::wasm::stubturn_tests::{double, draw_xo, edge_at, station};
    for main in [0, 1] {
        let mut a = double(9000.0, false);
        let fork = [2.0, edge_at(&a, 2920.0) as f64, 2920.0, 0.0, 0.0];
        assert_eq!(a.add_route(&[fork, free(0.0, 1000.0)].concat(), &[], 2, false), 0, "{}", a.issues());
        let branch = a.route_pieces[0];
        assert_eq!(a.add_station(3, branch, 1460.0, 500.0, 120, "B".into()), 0, "{}", a.issues());
        let b = node_near(&a, 1460.0, 500.0);
        // Leave the branch's crossover visibly clear of the main at the junction.
        let mut e = branch;
        for _ in 0..10 {
            let net = &a.w.net;
            let (x, y, _) = crate::track::geom::pos_at(net.edge_pieces(e), 20.0);
            let far = net.edge_b[e as usize];
            assert_eq!(a.add_point(e, x, y), 0, "{}", a.issues());
            e = (0..a.w.net.edge_count() as u32).find(|&p| a.w.net.edge_ok(p) && a.w.net.edge_b[p as usize] == far).unwrap();
        }
        let w = station(&mut a, 1500.0, "W");
        let e = station(&mut a, 3000.0, "E");
        // Only the branch has a clear approach inside the throat.
        for x in [2420.0, 2560.0, 2700.0, 2840.0, 3140.0, 3280.0, 3420.0, 3560.0, 3700.0, 3840.0] {
            station(&mut a, x, "C");
        }
        draw_xo(&mut a, 1300.0, 2.0, 1150.0, -2.0);
        draw_xo(&mut a, 8500.0, -2.0, 8650.0, 2.0);
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        for l in 0..2 {
            old_line(&mut a, l, &[if l == main { w } else { b }, e]);
        }
        let back = std::mem::replace(&mut a.w.net.line_back, vec![None, None]);
        let bytes = a.save();
        a.w.net.line_back = back;
        let mut loaded = api();
        loaded.set_load_level(OLD_CYCLES);
        loaded.set_load_older_update(true);
        assert!(loaded.load(&bytes));
        let net = &loaded.w.net;
        for l in 0..2 {
            assert!(!loaded.line_broken(l) && loaded.runs_join(l));
            if l == main {
                assert!(loaded.line_crossovers(l).iter().any(|&s| {
                    let x = net.node_x[net.edge_a[s as usize] as usize];
                    (3900.0..8500.0).contains(&x)
                }));
            }
            assert!(loaded.line_crossovers(l).iter().any(|&s| {
                let n = net.edge_a[s as usize] as usize;
                let x = net.node_x[n];
                if l == main { (1560.0..2360.0).contains(&x) && net.node_y[n].abs() < 5.0 }
                else { x > 2400.0 && net.node_y[n] > 5.0 }
            }), "line {l}, main {main}");
        }
    }
}

fn rolled_back_save() -> TrackApi {
    let (_, mut a) = old_save();
    let trials = a.legacy_trials(0).unwrap();
    // After a rejected split the route-only pass has no crossover at either end.
    assert!(a.try_turns(0, &trials, None, &mut Laid::default(), |api, plan| api.keeps_mend(0, plan, &[])));
    a.w.reload();
    a
}

#[test]
fn t6299_mend_rollback_keeps_the_turnback() {
    let a = rolled_back_save();
    let stops = a.line_stops(0);
    assert_eq!(a.line_legacy_ends(0), [stops[1], stops[0]]);
    assert!(!a.line_broken(0) && a.w.net.check_line(0).is_ok());
    assert!(a.w.net.line_breaks(0).is_empty());
    assert_eq!(a.slow_end(0), None);
    assert_mended_trains(&a);
    let mut b = api();
    assert!(b.load(&a.save()));
    assert!(b.load_retries().is_empty());
    assert_eq!(b.line_legacy_ends(0), a.line_legacy_ends(0));
    assert_eq!(b.w.net.line_path(0), a.w.net.line_path(0));
    assert!(!b.line_broken(0) && !b.line_broken(1));
    assert!(b.load_mended().is_empty());
    assert_ne!(b.retry_legacy(0), 0);
    assert_eq!(b.line_legacy_ends(0), a.line_legacy_ends(0));
}

#[test]
fn t6353_stopped_line_retried_once_per_update() {
    let (bytes, _) = old_save();
    let mut a = api();
    assert!(a.load(&bytes));
    assert!(a.line_broken(0));
    assert!(a.load_mended().is_empty());

    a.set_load_older_update(true);
    assert!(a.load(&bytes));
    assert!(a.load_stopped().is_empty());
    assert_eq!(a.load_mended(), [0]);
    assert!(!a.line_broken(0));
    assert_mended_trains(&a);
    let mut b = api();
    assert!(b.load(&a.save()));
    assert!(b.load_mended().is_empty());
    assert!(!b.line_broken(0));
}

#[test]
fn t6299_retry_lays_the_crossover_once_room_is_made() {
    let mut a = older_placer_save();
    let cash = a.cash();
    let before = edges(&a);
    assert_eq!(a.retry_legacy(0), 0, "{}", a.issues());
    assert!(a.line_legacy_ends(0).is_empty());
    assert!(a.load_retries().is_empty());
    assert!(edges(&a) > before && !a.line_broken(0));
    assert_eq!(a.cash(), cash);
    assert!(!a.w.can_undo());
}

fn older_placer_save() -> TrackApi {
    let bytes = rolled_back_save().save();
    let mut a = api();
    a.set_load_older_update(true);
    assert!(a.load(&bytes));
    assert_eq!(a.load_retries(), [0]);
    a
}

#[test]
fn t6299_retry_keeps_history_and_never_charges_for_auto_trains() {
    let mut a = older_placer_save();
    assert_eq!(a.set_auto_headway(0, 180, 450, 900), 0, "{}", a.issues());
    assert_eq!(a.set_line_look(1, "First".into(), 1), 0);
    assert_eq!(a.set_line_look(1, "Second".into(), 2), 0);
    assert_eq!(a.undo(), 0);
    assert!(a.can_undo() && a.can_redo());
    let available = a.cash();
    a.set_unlimited(false);
    a.set_cash(0.0);
    a.set_fleet(0);
    let cash = a.cash();
    assert_eq!(a.retry_legacy(0), 0, "{}", a.issues());
    assert_eq!(a.cash(), cash);
    assert_eq!(a.fleet(), 0);
    assert!(a.can_undo() && a.can_redo());
    // A player's redo still pays for any fleet shortfall.
    a.set_cash(available);
    assert_eq!(a.redo(), 0);
    assert_eq!(a.line_name(1), "Second");
    assert_eq!(a.undo(), 0);
    assert_eq!(a.line_name(1), "First");
    assert!(a.line_legacy_ends(0).is_empty());
}

#[test]
fn t6332_old_line_without_return_is_mended() {
    let (_, mut a) = old_save();
    a.w.net.line_runs[0][1].clear();
    a.w.net.line_back[0] = None;
    let mut b = api();
    b.set_load_level(OLD_CYCLES);
    assert!(b.load(&a.save()));
    assert_eq!(b.load_mended(), vec![0]);
    assert!(b.load_stopped().is_empty());
    assert!(!b.line_broken(0) && b.w.net.check_line(0).is_ok());
    assert_mended_trains(&b);
    let net = &b.w.net;
    let new: Vec<_> = (0..net.edge_count()).filter(|&e| net.edge_ok(e as u32) && net.edge_tracks[e] == 1).collect();
    assert!(!new.is_empty() && new.iter().all(|&e| net.edge_built[e]));
}

#[test]
fn t6305_load_changes_name_what_the_mend_did() {
    let (bytes, _) = old_save();
    let mut first = api();
    first.set_load_level(OLD_CYCLES);
    assert!(first.load(&bytes));
    assert_eq!(first.load_changes(), [4, 0, 0]);
    let mut again = api();
    assert!(again.load(&first.save()));
    assert!(again.load_changes().is_empty());
}

/// Test 1: at `OLD_CYCLES`, the line with no full cycle is mended free with built crossovers and keeps the trains that fit; the
/// valid line is left exactly as it was.
#[test]
fn t5414_old_save_mends_failing_only() {
    let (bytes, made) = old_save();
    let mut b = api();
    b.set_cash(0.0);
    b.set_load_level(OLD_CYCLES);
    assert!(b.load(&bytes));
    assert_eq!(b.cash(), 0.0, "free");
    assert_eq!(b.mend.mended, vec![0]);
    assert!(b.mend.stopped.is_empty());
    assert!(!b.line_broken(0) && b.w.net.check_line(0).is_ok(), "mended and running");
    assert_mended_trains(&b);
    let new: Vec<u32> = (0..b.w.net.edge_count() as u32).filter(|&e| b.w.net.edge_ok(e) && b.w.net.edge_tracks[e as usize] == 1).collect();
    assert!(!new.is_empty() && new.iter().all(|&e| b.w.net.edge_built[e as usize]), "built crossovers: {new:?}");
    assert_eq!(b.w.net.line_path(1), made.w.net.line_path(1), "the valid line untouched");
    assert_eq!(b.w.net.line_back[1], made.w.net.line_back[1]);
    assert_eq!(b.w.net.line_runs(1), made.w.net.line_runs(1));
    assert_eq!(b.w.net.line_trains[1], made.w.net.line_trains[1]);
    assert!(!b.w.can_undo(), "no undo");
    // (T-5531, R4/I5: the crossovers the mend keeps store their ends as an edit's do, so every line is drawn joined)
    let i5 = super::polylines::polylines_tests::check_i5;
    assert!(new.iter().all(|&e| !b.w.net.edge_recs[e as usize].eases().is_empty()), "ends stored on {new:?}");
    i5(&b, "mended");
    // (Invariant 4: saved again, it loads at today's level as it stands)
    let mut c = api();
    assert!(c.load(&b.save()));
    assert!(c.mend.mended.is_empty() && !c.line_broken(0));
    assert_eq!(c.w.net.line_path(0), b.w.net.line_path(0));
    i5(&c, "mended, saved and loaded");
}

/// T-5533 (R23, I2): whatever side and platform a running line's Auto stops were stored with, a load (`reload`) stands
/// each where its path and return run stop; each stop in turn, flipped on both side and place.
#[test]
fn t5533_auto_stops_settle_on_load() {
    let (_, mut a) = old_save();
    let runs = a.w.net.line_runs(1).clone();
    assert!(runs.iter().flatten().all(|s| !s.is_pinned()) && a.w.net.line_breaks(1).is_empty(), "{runs:?}");
    for r in 0..2 {
        for k in 0..runs[r].len() {
            let s = &mut a.w.net.line_runs[1][r][k];
            s.side = 1 - s.side.min(1);
            s.place = Some(s.place.map_or(1, |p| 1 - p.min(1)));
            a.w.reload();
            assert!(a.w.net.line_breaks(1).is_empty(), "run {r} stop {k}: {:?}", a.w.net.line_breaks(1));
            assert!(a.w.net.line_runs(1).iter().flatten().all(|s| !s.is_pinned()), "still Auto");
        }
    }
}

/// T-5533 (R22, I2): on a legacy load (`OLD_CYCLES` -> `cycle_lenient`), an exact line with an off-path stop is
/// re-derived to 0 I2 breaks with stale `line_ones` cleared.
#[test]
fn t5533_migrate_runs_exact_off_path() {
    let (_, mut a) = old_save();
    a.allow_invariant_breaks();
    a.w.net.line_exact[1] = true;
    for s in a.w.net.line_runs[1].iter_mut().flatten() {
        s.pin = crate::track::runs::Pin::Pinned;
    }
    let bad = &mut a.w.net.line_runs[1][0][0];
    bad.side = 1 - bad.side.min(1);
    bad.place = Some(bad.place.map_or(1, |p| 1 - p.min(1)));
    let st = a.w.net.line_stops(1)[0];
    a.w.net.line_ones[1] = vec![(st, 0)];
    assert!(a.w.net.stops_off_path(1), "setup has an I2 break");
    let bytes = a.save();

    let mut legacy = api();
    legacy.set_load_level(OLD_CYCLES);
    assert!(legacy.load(&bytes));
    assert!(!legacy.w.net.stops_off_path(1) && legacy.w.net.line_breaks(1).is_empty(), "{:?}", legacy.w.net.line_breaks(1));
    assert!(legacy.w.net.line_ones(1).is_empty(), "stale line_ones cleared: {:?}", legacy.w.net.line_ones(1));
    let runs = legacy.w.net.line_runs(1);
    assert!((0..2).all(|r| (0..runs[r].len()).all(|i| runs[r][i].is_pinned() == !crate::track::runs::departing(runs, r, i))), "re-derived stops stay Pinned (departing copies Auto)");
}

/// Test 4: the same bytes at today's level are not mended: the line stays broken and nothing is laid.
#[test]
fn t5414_current_level_no_mend() {
    let (bytes, made) = old_save();
    let mut b = api();
    b.set_load_level(LEVEL);
    assert!(b.load(&bytes));
    assert!(b.line_broken(0), "broken by the strict rule");
    assert_eq!(b.w.net.check_line(0), Err(Issue::NoWayBack { line: 0 }));
    assert!(b.mend.mended.is_empty() && b.mend.stopped.is_empty());
    assert_eq!(edges(&b), edges(&made), "nothing laid");
}

/// Stage 2's invariants: a line with no crossover on one-way double track has no way back; with its turns it runs.
#[test]
fn t5414_cycle_invariants() {
    let mut a = api();
    auto_off(&mut a);
    let m = double_at(&mut a, 0.0);
    assert_ne!(a.set_line_with_trains(0, &m, 4, 2, 0, 30.0, 180.0, 0, 0, "L".into()), 0, "refused: no turn");
    assert!(a.issues().contains("NeedCrossovers"), "{}", a.issues());
    a.set_auto_crossovers(true);
    assert_eq!(a.set_line_with_trains(0, &m, 4, 2, 0, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
    assert!(!a.line_broken(0) && a.w.net.check_line(0).is_ok());
}

/// T-5875 (R36): when a click lays crossovers (`auto_crossovers` on), `click_path` sends its tier and the existing
/// edges of its committed path; with `auto_off` the click refuses with `NeedCrossovers` and `click_path` returns `[-1, -1]`.
#[test]
fn t5875_hover_of_a_click_that_lays_crossovers() {
    // Auto crossovers on: click lays turnback crossovers and adds E; hover matches tier and existing committed edges.
    {
        let mut a = api();
        a.set_auto_crossovers(true);
        let [w, e] = double_at(&mut a, 0.0);
        assert_eq!(a.set_line_with_trains(0, &[w], 4, 2, 0, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
        let edges_before = a.w.net.edge_count();
        let hover = a.click_path(0, e);
        assert!(matches!(hover[0] as i32, 1 | 2 | 4), "expected insert tier, got {hover:?}");
        assert_eq!(a.toggle_stop(0, e), 0, "{}", a.issues());
        assert!(a.w.net.edge_count() > edges_before, "click laid crossovers");
        let committed: std::collections::BTreeSet<u32> = a
            .line_path(0)
            .into_iter()
            .chain(a.line_back_path(0))
            .map(|p| p >> 1)
            .collect();
        for &edge in &hover[2..] {
            assert!(committed.contains(&(edge as u32)), "hover edge {edge} not in committed {committed:?}");
        }
    }
    // Auto crossovers off: click refuses with NeedCrossovers and hover returns [-1, -1].
    {
        let mut a = api();
        auto_off(&mut a);
        let [w, e] = double_at(&mut a, 0.0);
        assert_eq!(a.set_line_with_trains(0, &[w], 4, 2, 0, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
        assert_eq!(a.click_path(0, e), vec![-1.0, -1.0]);
        assert_ne!(a.toggle_stop(0, e), 0, "refused: no turn");
        assert!(a.issues().contains("NeedCrossovers"), "{}", a.issues());
    }
}

fn open_balloon() -> TrackApi {
    let (w, [s, m, _, k]) = crate::track::tests::balloon_fixture();
    let mut a = api();
    a.w = w;
    a.set_auto_crossovers(false);
    old_line(&mut a, 0, &[s, m, k, m, s]);
    assert!(a.line_broken(0));
    assert_eq!(a.w.net.check_line(0), Err(Issue::NoWayBack { line: 0 }));
    a
}

#[test]
fn t6270_a_balloon_that_cannot_turn_at_its_first_stop_is_broken() {
    let a = open_balloon();
    let net = &a.w.net;
    let path = net.line_path(0);
    assert_eq!(net.runs_gap(true, [path, &[]], &[]), Some((0, path.len() - 1)));
    assert_eq!(net.line_gap(net.line_runs(0), path, &[], &[]), Some((0, path.len() - 1)));
}

#[test]
fn t6270_mend_rewrites_a_ring_whose_second_lap_cannot_close() {
    let (w, [s, b, c], [sb, bc, _]) = crate::track::tests::triangle_ab(Tracks::new(2));
    let mut a = api();
    a.w = w;
    let l = crate::track::tests::line(&mut a.w, &[s, b, c, s], [8.0, 4.0, 2.0]);
    let net = &mut a.w.net;
    // The return visits C via B and reverses on single track at C. At S it needs to cross tracks.
    let path = [(sb, 0), (bc, 0), (bc, 1), (sb, 1)].map(|(e, d)| net.entry_for(e, d));
    net.line_back[l as usize].as_mut().unwrap().path = path.to_vec();
    assert_eq!(net.line_gap(net.line_runs(l), net.line_path(l), &path, &[]), Some((1, 3)));
    assert_eq!(net.check_line(l), Err(Issue::NoLapBack { line: l }));
    net.touch_all();
    let touched = net.take_touch();
    net.derive(&touched);
    assert!(a.line_broken(l));
    a.mend_old_cycles(true, &[], &[]);
    assert_eq!(a.load_mended(), vec![l]);
    assert!(a.w.net.check_line(l).is_ok() && a.runs_join(l));
}

/// T-5668: a save below `LOOPS_LEVEL` (79) with a loop whose lap does not close (I1) is mended free and off the undo
/// history on load; at `LEVEL` (80) it is not mended.
#[test]
fn t5668_old_loops_mends_open_lap() {
    let a = open_balloon();
    assert!(!a.runs_join(0));
    let bytes = a.save();

    let mut b = api();
    b.set_cash(0.0);
    b.set_load_level(LOOPS_LEVEL - 1);
    assert!(b.load(&bytes));
    assert_eq!(b.cash(), 0.0, "free");
    assert_eq!(b.load_mended(), vec![0]);
    assert!(!b.line_broken(0) && b.runs_join(0), "lap now closes");
    assert!(!b.w.can_undo(), "off the undo history");

    let mut c = api();
    c.set_load_level(LEVEL);
    assert!(c.load(&bytes));
    assert!(c.line_broken(0));
    assert!(c.load_mended().is_empty(), "current level does not mend");
    assert!(!c.runs_join(0), "left unmended at current level");
}

// ---- the real saves (notes/T-5414-option-a.md section 4.1-4.2) ----

/// A gzip stream's data (RFC 1952 around RFC 1951), for reading game saves in tests.
fn gunzip(b: &[u8]) -> Vec<u8> {
    assert_eq!(&b[..3], &[0x1f, 0x8b, 8], "not gzip");
    let flags = b[3];
    let mut pos = 10;
    if flags & 4 != 0 {
        pos += 2 + u16::from_le_bytes([b[pos], b[pos + 1]]) as usize;
    }
    for f in [8, 16] {
        if flags & f != 0 {
            while b[pos] != 0 {
                pos += 1;
            }
            pos += 1;
        }
    }
    if flags & 2 != 0 {
        pos += 2;
    }
    inflate(&b[pos..])
}

struct Bits<'a> {
    d: &'a [u8],
    pos: usize,
    buf: u32,
    cnt: u32,
}

impl Bits<'_> {
    fn get(&mut self, n: u32) -> u32 {
        while self.cnt < n {
            self.buf |= (self.d[self.pos] as u32) << self.cnt;
            self.pos += 1;
            self.cnt += 8;
        }
        let v = self.buf & ((1u32 << n) - 1);
        (self.buf, self.cnt) = (if n == 32 { 0 } else { self.buf >> n }, self.cnt - n);
        v
    }

    fn sym(&mut self, h: &(Vec<i32>, Vec<i32>)) -> usize {
        let (mut code, mut first, mut index) = (0i32, 0i32, 0i32);
        for len in 1..16 {
            code |= self.get(1) as i32;
            let count = h.0[len];
            if code - first < count {
                return h.1[(index + code - first) as usize] as usize;
            }
            index += count;
            first = (first + count) << 1;
            code <<= 1;
        }
        panic!("bad code")
    }
}

/// Canonical Huffman code (counts per length, symbols by code) from code lengths.
fn huff(lens: &[u8]) -> (Vec<i32>, Vec<i32>) {
    let mut count = vec![0i32; 16];
    for &l in lens {
        count[l as usize] += 1;
    }
    count[0] = 0;
    let mut offs = vec![0i32; 16];
    for l in 1..15 {
        offs[l + 1] = offs[l] + count[l];
    }
    let mut sym = vec![0i32; lens.len()];
    for (s, &l) in lens.iter().enumerate() {
        if l != 0 {
            sym[offs[l as usize] as usize] = s as i32;
            offs[l as usize] += 1;
        }
    }
    (count, sym)
}

fn inflate(d: &[u8]) -> Vec<u8> {
    const LB: [usize; 29] = [3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258];
    const LE: [u32; 29] = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0];
    const DB: [usize; 30] = [1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577];
    const DE: [u32; 30] = [0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13];
    const ORDER: [usize; 19] = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];
    let (mut s, mut out) = (Bits { d, pos: 0, buf: 0, cnt: 0 }, Vec::new());
    loop {
        let last = s.get(1);
        let kind = s.get(2);
        if kind == 0 {
            (s.buf, s.cnt) = (0, 0);
            let n = u16::from_le_bytes([d[s.pos], d[s.pos + 1]]) as usize;
            out.extend_from_slice(&d[s.pos + 4..s.pos + 4 + n]);
            s.pos += 4 + n;
        } else {
            let (lit, dist) = if kind == 1 {
                let mut l = [8u8; 288];
                l[144..256].fill(9);
                l[256..280].fill(7);
                (huff(&l), huff(&[5u8; 30]))
            } else {
                let (nlen, ndist, ncode) = (s.get(5) as usize + 257, s.get(5) as usize + 1, s.get(4) as usize + 4);
                let mut cl = [0u8; 19];
                for &o in &ORDER[..ncode] {
                    cl[o] = s.get(3) as u8;
                }
                let ch = huff(&cl);
                let mut lens = vec![];
                while lens.len() < nlen + ndist {
                    match s.sym(&ch) {
                        x @ 0..=15 => lens.push(x as u8),
                        16 => {
                            let p = *lens.last().unwrap();
                            lens.extend(std::iter::repeat(p).take(3 + s.get(2) as usize));
                        }
                        17 => lens.extend(std::iter::repeat(0).take(3 + s.get(3) as usize)),
                        _ => lens.extend(std::iter::repeat(0).take(11 + s.get(7) as usize)),
                    }
                }
                (huff(&lens[..nlen]), huff(&lens[nlen..]))
            };
            loop {
                let x = s.sym(&lit);
                if x < 256 {
                    out.push(x as u8);
                } else if x == 256 {
                    break;
                } else {
                    let len = LB[x - 257] + s.get(LE[x - 257]) as usize;
                    let ds = s.sym(&dist);
                    let back = DB[ds] + s.get(DE[ds]) as usize;
                    let at = out.len() - back;
                    for i in 0..len {
                        out.push(out[at + i]);
                    }
                }
            }
        }
        if last == 1 {
            return out;
        }
    }
}

/// A game save's level and network bytes (`checks/save_net.py`).
pub(crate) fn save_net(path: &str) -> Option<(u32, Vec<u8>)> {
    let b = gunzip(&std::fs::read(path).ok()?);
    assert_eq!(&b[..4], b"TWG1");
    let n = u32::from_le_bytes(b[4..8].try_into().unwrap()) as usize;
    let head = std::str::from_utf8(&b[8..8 + n]).unwrap();
    let level = head.split("\"level\":").nth(1).map_or(0, |t| t.trim_start().chars().take_while(|c| c.is_ascii_digit()).collect::<String>().parse().unwrap_or(0));
    Some((level, b[8 + n..].to_vec()))
}

#[test]
#[ignore]
fn t6604_day212_turn_past_branches() {
    let path = std::env::var("T6179_SAVE").expect("pass trainsworld-game-day-212.save with --save");
    let a = load_real(&path).unwrap();
    let net = &a.w.net;
    // The old load's e135 (n798 to n797) lies just beyond the two single branches at n22.
    // Splits allocate fresh ids, so identify it by the tracks the train takes through it.
    let out = net.line_path(7);
    assert!(a.w.svc.lines[7].running && !a.line_broken(7));
    assert_eq!(net.path_nodes(out[0]).1, 22);
    let xo = path_edge(out[2]);
    assert!(a.is_auto_turnback(xo) && net.is_crossover_single(xo));
    assert_eq!(path_edge(out[3]), 21);
    let len = a.w.svc.lines[7].runs[0].len;
    let baseline = 62159.4;
    assert!((len - baseline).abs() <= baseline * 0.01, "{len} m");
}

#[test]
#[ignore]
fn t6580_held_saves_keep_linked_ends() {
    use crate::track::drawn::end_ramp;
    use crate::track::save::{decode_at, LINKED_ENDS_LEVEL};
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/../../../../artifacts/trainworld/held-saves/saves");
    let mut checked = 0;
    for file in std::fs::read_dir(root).unwrap() {
        let path = file.unwrap().path();
        let (level, raw) = save_net(path.to_str().unwrap()).unwrap();
        if level >= LINKED_ENDS_LEVEL {
            continue;
        }
        let converted = TrackApi::convert_save_frame(&raw, 2);
        let bytes = if converted.is_empty() { &raw } else { &converted };
        // Both sides need the earlier migrations, including missing ends on pre-profile saves.
        let mut net = decode_at(super::super::saves::split_eras(bytes).0, level).unwrap();
        net.cycle_lenient = level <= OLD_CYCLES;
        net.links_old = false;
        let baseline = TrackWorld::loaded(net, false);
        let saved = &baseline.net;
        let world = load_fill(bytes, level);
        let net = &world.net;
        assert!(!net.links_old);
        let mut written = 0;
        for i in (0..saved.edge_count()).filter(|&i| saved.edge_ok(i as u32)) {
            let e = i as u32;
            assert!(net.edge_ok(e), "{path:?} missing piece {e}");
            let targets = saved.old_link_targets(e);
            if saved.edge_tracks[i] == 1 && net.edge_recs[i].eases().len() > saved.edge_recs[i].eases().len() {
                written += 1;
            }
            for r in saved.edge_recs[i].recs() {
                let old = saved.rail(e, r.key);
                let new = net.rail(e, r.key);
                let len = old.len();
                let steps = (len / 5.0).ceil().max(1.0) as usize;
                for j in 0..=steps {
                    let s = len * j as f64 / steps as f64;
                    let want = old.stored_at(s) + end_ramp(1, len, targets, |k| old.stored_at(k as f64 * len), s);
                    let got = new.off_at(s);
                    assert!((want - got).abs() <= 1e-3, "{path:?} piece {e} key {} at {s} m: {want} -> {got}", r.key);
                }
            }
        }
        eprintln!("{path:?} level {level}: {written} singles written");
        checked += 1;
    }
    assert!(checked > 0);
}

fn assert_pushes_kept(name: &str, saved: &Network, net: &Network, n: u32) {
    use crate::track::ends::MEET_M;
    let mut remaining = net.stored_spread(n).to_vec();
    for p in saved.stored_spread(n) {
        // A turnback repair can split the host repeatedly. Each overlapping part must carry the
        // same push, with both platform bounds expressed from that part's start.
        let end = saved.edge_b[p.piece as usize];
        let mut part = p.piece;
        let mut start = 0.0;
        loop {
            let b = net.edge_b[part as usize];
            let stop = if b == end {
                saved.edge_len[p.piece as usize]
            } else {
                saved.project(p.piece, net.node_x[b as usize], net.node_y[b as usize]).0
            };
            assert!(stop > start, "{name} station {n} piece {part} does not advance on {}", p.piece);
            if start < p.s[1] + p.l[1] && stop > p.s[0] - p.l[0] {
                let i = remaining.iter().position(|q| {
                    q.piece == part && q.key == p.key && q.d == p.d && q.l == p.l && q.v == p.v
                        && if part == p.piece { q.s == p.s } else {
                            (0..2).all(|k| (q.s[k] + start - p.s[k]).abs() <= MEET_M)
                        }
                }).unwrap_or_else(|| panic!("{name} station {n} missing {p:?} on {part} at {start} m, remaining {remaining:?}"));
                remaining.swap_remove(i);
            }
            if b == end {
                break;
            }
            let slot = net.edge_recs[part as usize].slot_of(p.key).unwrap();
            let (next, w, _) = net.track_partner_past_crossover(part, 1, slot as usize)
                .unwrap_or_else(|| panic!("{name} station {n} lost continuation of {part} at {b}"));
            assert_eq!(w, 0, "{name} station {n} reversed continuation of {part}");
            part = next;
            start = stop;
        }
    }
    assert!(remaining.is_empty(), "{name} station {n} unexpected pushes {remaining:?}");
}

fn assert_load_rails(name: &str, stage: &str, before: &Network, after: &Network) {
    use crate::track::ends::MEET_M;
    use crate::track::invariants::RAIL_KEPT_M;
    use crate::track::wasm::tests::offset_tests::snapshot_rails;
    let rails: std::collections::HashMap<_, _> = snapshot_rails(after, 5.0).into_iter()
        .map(|(e, k, pts)| ((e, k), pts)).collect();
    for (e, k, pts) in snapshot_rails(before, 5.0) {
        let i = e as usize;
        let rail = rails.get(&(e, k)).unwrap_or_else(|| panic!("{name} {stage} missing piece {e} key {k}"));
        if &pts == rail {
            continue;
        }
        // A crossover repair can leave the host id on just the first part of the original rail.
        let span = |net: &Network| (net.edge_a[i], net.edge_b[i], net.edge_len[i]);
        let split = stage == "repaired" && span(before) != span(after);
        let mut parts = vec![e];
        if split {
            parts.extend(rails.keys().filter_map(|&(p, key)| (key == k && !before.edge_ok(p)).then_some(p)));
        }
        // A split re-fits corners within FIT_TOL (10 mm = RAIL_KEPT_M), which can shift an endpoint along its tangent.
        let limit = if split { RAIL_KEPT_M } else { MEET_M };
        // Splitting shifts the sample grid, so a chord between samples can miss the unchanged curve by over 1 mm.
        for p in pts {
            let m = parts.iter().map(|&part| {
                let (s, _) = after.project(part, p[0], p[1]);
                let (x, y, _) = after.track_pos_at(part, k, s);
                (x - p[0]).hypot(y - p[1])
            }).fold(f64::INFINITY, f64::min) / after.k_at(p[1]);
            assert!(m < limit, "{name} {stage} piece {e} key {k} moved {m} m at {p:?}, span {:?} -> {:?}, eases {:?} -> {:?}",
                span(before), span(after), before.edge_recs[i].eases(), after.edge_recs[i].eases());
        }
    }
}

#[test]
#[ignore]
fn t6518_held_saves_keep_station_pushes() {
    use crate::track::save::{decode_at, ENDS_LEVEL, OLD_NODE_STATIONS, STORED_JOINS_LEVEL};
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/../../../../artifacts/trainworld/held-saves/saves");
    let mut helsinki = false;
    let mut checked = 0;
    for file in std::fs::read_dir(root).unwrap() {
        let path = file.unwrap().path();
        let (level, raw) = save_net(path.to_str().unwrap()).unwrap();
        let name = &format!("{} level {level}", path.file_name().unwrap().to_str().unwrap());
        if level <= OLD_NODE_STATIONS || level >= STORED_JOINS_LEVEL {
            continue;
        }
        let c = TrackApi::convert_save_frame(&raw, 2);
        let bytes = if c.is_empty() { &raw } else { &c };
        let mut saved = decode_at(bytes, level).unwrap();
        saved.touch_all();
        let t = saved.take_touch();
        saved.derive(&t);
        let world = load_fill(bytes, level);
        if path.ends_with("trainsworld-helsinki-day-75.save") {
            // The extension must take the ramp even when the station piece comes first.
            for key in [0, 1] {
                let station = saved.rail(441, key);
                let want = station.stored_at(station.len());
                for (e, s) in [(441, world.net.edge_len[441]), (442, 0.0)] {
                    let got = world.net.track_off_at(e, key, s);
                    assert!((got - want).abs() < 1e-3, "{name} piece {e} key {key}: {got} m instead of {want} m");
                }
            }
            helsinki = true;
        }
        let api = load_real_bytes(name, level, bytes);
        let net = &api.w.net;
        if level >= ENDS_LEVEL {
            saved.store_linked_ends();
            for n in (0..saved.node_count() as u32).filter(|&n| saved.node_ok(n) && saved.is_station(n)) {
                assert_eq!(world.net.stored_spread(n), saved.stored_spread(n), "{name} station {n}");
                assert_pushes_kept(name, &saved, net, n);
            }
            for e in (0..saved.edge_count()).filter(|&e| saved.edge_ok(e as u32)) {
                assert!(net.edge_ok(e as u32), "{name} missing piece {e}");
                assert_eq!(net.edge_recs[e].eases(), saved.edge_recs[e].eases(), "{name} piece {e}");
            }
            assert_load_rails(name, "stored", &saved, &world.net);
            checked += 1;
        }
        assert_load_rails(name, "repaired", &world.net, net);
    }
    assert!(helsinki, "missing Helsinki day 75 before stored ends");
    assert!(checked > 0, "no held saves with old stored ramps");
}

/// A game save at `path` loaded at its header level as the game loads it, None where there is no such file.
pub(crate) fn load_real(path: &str) -> Option<TrackApi> {
    load_real_at(path, None)
}

pub(crate) fn load_real_at(path: &str, override_level: Option<u32>) -> Option<TrackApi> {
    let (level, raw) = save_net(path)?;
    let c = TrackApi::convert_save_frame(&raw, 2);
    let bytes = if c.is_empty() { raw } else { c };
    Some(load_real_bytes(path, override_level.unwrap_or(level), &bytes))
}

fn load_real_bytes(path: &str, level: u32, bytes: &[u8]) -> TrackApi {
    let mut a = TrackApi::new(-73.985, 40.758, true);
    a.set_load_level(level);
    a.set_load_older_update(true);
    assert!(a.load(bytes), "{path} loads");
    a
}

#[test]
#[ignore]
fn t6332_korea_old_lines() {
    let path = std::env::var("T6179_SAVE").expect("pass Korea day 1737 with --save");
    let (level, raw) = save_net(&path).expect("read Korea save");
    let converted = TrackApi::convert_save_frame(&raw, 2);
    let bytes = if converted.is_empty() { raw } else { converted };
    let mut saved = crate::track::save::decode_at(super::super::saves::split_eras(&bytes).0, level).unwrap();
    saved.touch_all();
    let touch = saved.take_touch();
    saved.derive(&touch);
    saved.migrate_runs();
    let outward_stops = |runs: &crate::track::runs::Runs| runs[0].iter().map(|s| (s.node, s.serves)).collect::<Vec<_>>();
    let outward = outward_stops(saved.line_runs(23));
    let stops = saved.line_stops(23).to_vec();
    drop(saved);
    let start = std::time::Instant::now();
    let a = load_real_bytes(&path, level, &bytes);
    eprintln!("load {:?}, mended {:?}, stopped {:?}, links {:?}", start.elapsed(), a.load_mended(), a.load_stopped(), a.load_stopped_links());
    assert!(!a.line_broken(23) && a.w.net.check_line(23).is_ok());
    assert!(!a.line_broken(105) && a.w.net.check_line(105).is_ok());
    assert_no_more_turns(&a.w.net, 105);
    let runs = a.w.net.line_runs(23);
    assert_eq!(outward_stops(runs), outward);
    for stop in stops {
        assert!(runs.iter().flatten().any(|s| s.serves == stop), "line 23 misses stop {stop}");
    }
    for l in [9, 23, 76, 78, 79, 117] {
        assert!(crate::track::net::CycleInput::line(&a.w.net, l).is_some(), "line {l}");
    }
    for l in [125, 151, 152] {
        assert!(!a.line_one_way(l) && a.line_broken(l), "ring {l}");
        assert_eq!(a.w.net.check_line(l), Err(crate::track::net::Issue::NoLapBack { line: l }));
    }
}

/// Every I1, I2 and I5 break of a loaded network, as text.
pub(crate) fn load_breaks(a: &TrackApi) -> Vec<String> {
    let mut out: Vec<String> = a.invariant_lines().into_iter().flat_map(|l| a.w.net.line_breaks(l)).map(|b| format!("{} line {} node {}: {}", b.inv, b.line, b.node, b.detail)).collect();
    out.extend(super::polylines::polylines_tests::i5_breaks(a).1.into_iter().map(|g| format!("I5 {g}")));
    out
}

fn city_saves() -> [(&'static str, String); 2] {
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/..");
    let tallinn = std::env::var("T5531_TALLINN").unwrap_or_else(|_| format!("{root}/../../../artifacts/trainworld/tallinn-repro-day77.save"));
    [("NYC", format!("{root}/T-007-real-nyc.save")), ("Tallinn", tallinn)]
}

#[test]
#[ignore]
fn t6431_boblovespi_joins_meet() {
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/..");
    let path = std::env::var("T6431_SAVE").unwrap_or_else(|_| format!("{root}/../../../artifacts/trainworld/scratch/t6238/fetched/trainsworld-new-york-boblovespi-day-511.save"));
    let a = load_real(&path).unwrap_or_else(|| panic!("missing {path}"));
    super::polylines::polylines_tests::check_drawn_joins(&a, &[(1, 1, 4108, 4109), (21, 0, 4128, 2589), (21, 1, 2589, 4128), (21, 0, 4127, 2578), (21, 1, 2578, 4127)]);
}

#[test]
#[ignore]
fn t6443_her_niigata_pair_runs_straight_whole() {
    use super::test_util::scenes::station_named;
    let path = std::env::var("T6179_SAVE").unwrap_or_else(|_| {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        root.ancestors().map(|p| p.join("artifacts/trainworld/scratch/orchestrator/fetched/niigata-day-26.save"))
            .find(|p| p.is_file()).expect("pass Niigata day 26 with --save").display().to_string()
    });
    let a = load_real(&path).unwrap_or_else(|| panic!("missing {path}"));
    let net = &a.w.net;
    let [left, right] = ["Kameda-suidocho 1-chome", "Sunayama 2-chome"].map(|name| {
        let id = station_named(&a, name);
        eprintln!("{name} {id}");
        id
    });
    let piece = net.anchor_of(left).unwrap().0;
    for (id, other, side) in [(left, right, 1), (right, left, 0)] {
        let (_, pushes, seamed) = net.compute_station_spread_full(id, false);
        let pushes = pushes.unwrap();
        assert!(seamed.contains(&net.spread_node(other)), "{id}: {seamed:?}");
        let across: Vec<_> = pushes.iter().filter(|p| p.piece == piece).collect();
        assert_eq!(across.len(), 14, "{id}: {across:?}");
        assert!(across.iter().all(|p| p.l[side] == 0.0), "{id}: {across:?}");
    }
}

#[test]
#[ignore]
fn t6416_her_niigata_parallel_tracks_cross_nothing() {
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/..");
    let path = std::env::var("T6416_SAVE").unwrap_or_else(|_| format!("{root}/../../../artifacts/trainworld/scratch/t6416/fetched/trainsworld-niigata-day-5.save"));
    for (name, path) in [("Niigata", path)].into_iter().chain(city_saves()) {
        let start = std::time::Instant::now();
        let a = load_real(&path).unwrap_or_else(|| panic!("missing {path}"));
        let n = &a.w.net;
        eprintln!("{name} loaded in {:?}, {} crossings", start.elapsed(), n.crossings.len());
        let crosses = |v| crate::track::capacity::junction_crosses(n, v);
        let marks: Vec<_> = (0..n.node_count() as u32).filter(|&v| n.node_ok(v) && crosses(v)).collect();
        eprintln!("{name} {} junctions {marks:?}", marks.len());
        if name == "Tallinn" {
            for v in [623, 560] {
                assert!(!crosses(v), "false junction at {v}");
            }
            for v in [433, 561] {
                assert!(crosses(v), "missing junction at {v}");
            }
        }
        if name == "Niigata" {
            for v in [407, 408, 400] {
                assert!(!crosses(v), "false junction at {v}");
            }
        }
        for c in &n.crossings {
            eprintln!("{name} {} {} {} {}", c.e1, c.e2, c.x, c.y);
        }
        let inspect = |[e, f]: [u32; 2]| {
            let [left, right] = [e, f].map(|edge| {
                n.edge_recs[edge as usize].recs().iter().map(|r| {
                    let rail = n.rail(edge, r.key);
                    rail.chainages(0.0, rail.len()).into_iter().map(|s| {
                        let [x, y, _] = rail.point(s);
                        [x, y]
                    }).collect::<Vec<_>>()
                }).collect::<Vec<_>>()
            });
            let mut gap = f64::INFINITY;
            for p in left.iter().flat_map(|r| r.windows(2)) {
                for q in right.iter().flat_map(|r| r.windows(2)) {
                    let d = crate::track::building::seg_gap(p[0], p[1], q[0], q[1]) / n.k_at(p[0][1]);
                    gap = gap.min(d);
                }
            }
            let ends = |edge: u32| [n.edge_a[edge as usize], n.edge_b[edge as usize]];
            let shared: Vec<_> = ends(e).into_iter().filter(|v| ends(f).contains(v)).collect();
            let hits = n.rail_hits(e, f);
            eprintln!("{name} {e}/{f} closest gap {gap} m, hits {hits:?}, shared {shared:?}, heights {:?} {:?}", n.edge_vert(e), n.edge_vert(f));
            for (s, t, _, x, y) in hits {
                let distances: Vec<_> = shared.iter().map(|&v| (x - n.node_x[v as usize]).hypot(y - n.node_y[v as usize]) / n.k_at(y)).collect();
                eprintln!("hit heights {} {}, distances {distances:?}", geom::height_at(n.edge_vert(e), s), geom::height_at(n.edge_vert(f), t));
            }
        };
        if name == "Tallinn" {
            inspect([430, 433]);
            inspect([530, 533]);
        }
        if name != "Niigata" {
            continue;
        }
        let between = |u, v| (0..n.edge_count()).filter(|&i| {
            let ends = [n.edge_a[i], n.edge_b[i]];
            n.edge_ok(i as u32) && (ends == [u, v] || ends == [v, u])
        }).map(|i| i as u32).collect::<Vec<_>>();
        let quads = between(407, 408);
        let island = [404, 405].map(|v| between(400, v)[0]);
        eprintln!("quad gap {quads:?}, island {island:?}");
        assert_eq!(quads.len(), 2);
        inspect(island);
        for pair in [&quads[..], &island[..]] {
            assert!(n.rail_hits(pair[0], pair[1]).is_empty(), "{pair:?}");
            assert!(!n.crossings.iter().any(|c| pair.contains(&c.e1) && pair.contains(&c.e2)), "{pair:?}");
        }
        for c in &n.crossings {
            assert!(n.rail_hits(c.e1, c.e2).iter().any(|&(s, _, _, _, _)| {
                n.crossings.iter().filter(|other| (other.e1, other.e2) == (c.e1, c.e2))
                    .all(|other| (c.s1 - s).abs() <= (other.s1 - s).abs())
            }), "unconfirmed {c:?}");
        }
    }
}

fn assert_settled(name: &str, a: &mut TrackApi) {
    let snapshot = |a: &TrackApi, l| (a.w.net.line_data(l), a.line_broken(l), a.line_run_rows(l));
    let before: Vec<_> = (0..a.w.net.line_count() as u32).map(|l| snapshot(a, l)).collect();
    let broken: Vec<_> = a.rail_lines().filter(|&l| a.line_broken(l)).collect();
    eprintln!("T6209 {name} mended {:?} broken {broken:?}", a.load_mended());
    assert!(a.w.net.touch.is_empty(), "{name}: {:?}", a.w.net.touch);
    a.w.reload();
    assert_eq!(a.w.net.line_count(), before.len(), "{name}");
    for (l, saved) in before.into_iter().enumerate() {
        assert_eq!(snapshot(a, l as u32), saved, "{name} line {l}");
    }
}

#[test]
fn t6209_mixed_lines_end_settled() {
    let (bytes, _) = old_save();
    let mut a = api();
    a.set_load_level(OLD_CYCLES);
    assert!(a.load(&bytes));
    assert_eq!(a.mend.mended, vec![0]);
    assert_settled("mixed", &mut a);
}

#[test]
#[ignore]
fn t6209_load_ends_settled() {
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/..");
    let day324 = std::env::var("T6179_SAVE").unwrap_or_else(|_| format!("{root}/../../../artifacts/trainworld/scratch/t6179/fetched/trainsworld-game-day-324.save"));
    for (name, path) in city_saves().into_iter().chain([("day-324", day324)]) {
        let Some(mut a) = load_real(&path) else {
            eprintln!("T6209 {name}: no save at {path}");
            continue;
        };
        assert_settled(name, &mut a);
    }
}

/// T-5531 / T-5533: the real NYC and Tallinn saves load with no I1, I2 or I5 break, and again after a round trip, byte
/// for byte (the lines the mend could not give a cycle, which stop, are listed).
/// `T5531_TALLINN` names the Tallinn save (default: the main tree's `artifacts/trainworld/tallinn-repro-day77.save`).
/// `python trainworld/tools/agent_cargo.py test t5531_real_saves_hold_invariants -- --ignored --nocapture`
#[test]
#[ignore]
fn t5531_real_saves_hold_invariants() {
    let mut bad = vec![];
    for (name, path) in city_saves() {
        let Some(a) = load_real(&path) else {
            eprintln!("T5531 {name}: no save at {path}");
            continue;
        };
        let breaks = load_breaks(&a);
        let s1 = a.save();
        let mut b = TrackApi::new(-73.985, 40.758, true);
        assert!(b.load(&s1));
        let s2 = b.save();
        let same = s1 == s2;
        let diff_at = (!same).then(|| s1.iter().zip(s2.iter()).position(|(x, y)| x != y).unwrap_or(s1.len().min(s2.len())));
        let copies = crate::track::save::decode(&s1).unwrap().load_table.lines.iter().any(|r| *r != Default::default());
        let cache_drift: Vec<u32> = a
            .rail_lines()
            .filter(|&l| a.w.net.line_ones(l) != ones_at(&a.w.net, l).as_slice() || a.w.net.line_plats(l) != plat_of(&a.w.net, l).as_slice())
            .collect();
        let again = load_breaks(&b);
        let running = a.rail_lines().filter(|&l| !a.w.net.line_broken[l as usize]).count();
        eprintln!("T5531 {name}: {} breaks on load, {} after a round trip; {running} running, mended {}, stopped {:?}; save {} bytes, same={same}, diff_at={diff_at:?}, copies={copies}, cache_drift={cache_drift:?}", breaks.len(), again.len(), a.mend.mended.len(), a.mend.stopped, s1.len());
        // T-5861: every station with one or two track ends is on its home piece once loaded
        let net = &a.w.net;
        let on_track: Vec<u32> = (0..net.node_count() as u32).filter(|&n| net.node_ok(n) && net.is_station(n) && !net.trackless(n) && matches!(net.node_ports[n as usize].n, 1 | 2)).collect();
        let unhomed: Vec<u32> = on_track.iter().copied().filter(|&n| net.home_end(n).is_none()).collect();
        let exact_broken: Vec<u32> = a.rail_lines().filter(|&l| net.line_exact[l as usize] && net.line_broken[l as usize]).collect();
        eprintln!("T5531 {name}: {} stations on track, unhomed {unhomed:?}; exact lines broken {exact_broken:?}", on_track.len());
        // T-5861: the one-way stops the load starts from (the stored runs as decoded, an older save's rows migrated
        // into runs) all survive it, stations going onto their home pieces included
        let ones = |net: &crate::track::net::Network| (0..net.line_count() as u32).filter(|&l| net.line_ok(l)).flat_map(|l| net.line_runs(l).iter().flatten()).filter(|s| s.one).count();
        let (saved, rows, ease_diffs, spread_diffs, hdr_level) = {
            let (hdr_level, raw) = save_net(&path).unwrap();
            let c = TrackApi::convert_save_frame(&raw, 2);
            let mut dec = crate::track::save::decode_at(if c.is_empty() { &raw } else { &c }, hdr_level).unwrap();
            let ease_diffs: Vec<u32> = (0..dec.edge_count().min(net.edge_count()) as u32)
                .filter(|&e| dec.edge_ok(e) && net.edge_ok(e) && dec.edge_recs[e as usize].eases() != net.edge_recs[e as usize].eases())
                .collect();
            let spread_diffs: Vec<u32> = (0..dec.node_count().min(net.node_count()) as u32)
                .filter(|&n| dec.node_ok(n) && net.node_ok(n) && dec.stored_spread(n) != net.stored_spread(n))
                .collect();
            let rows: usize = dec.load_table.lines.iter().map(|r| r.ones.len()).sum();
            dec.touch_all();
            let t = dec.take_touch();
            dec.derive(&t);
            dec.migrate_runs();
            (ones(&dec), rows, ease_diffs, spread_diffs, hdr_level)
        };
        let loaded = ones(net);
        eprintln!("T5531 {name}: one-way stops {saved} before the load's home step, {loaded} loaded ({rows} in the save's older one-way rows)");
        let below_ends = if hdr_level < crate::track::save::ENDS_LEVEL { " (below ENDS_LEVEL: every stored end)" } else { "" };
        eprintln!("T5531 {name} (level {hdr_level}): {} pieces with changed eases{below_ends}: {ease_diffs:?}; {} stations with changed spread: {spread_diffs:?}", ease_diffs.len(), spread_diffs.len());
        // T-6004: the stroke rows over both tracks of a double, and the routed rows strokes draw
        let lv = a.line_polylines();
        let (n, stride) = (lv[0] as usize, super::polylines::LINE_STRIDE);
        let rows: Vec<&[f64]> = lv[1..1 + n * stride].chunks(stride).collect();
        let flag = |r: &&[f64], f: u32| r[8] as u32 & f != 0;
        let strokes = rows.iter().filter(|r| flag(r, super::polylines::LINE_STROKE)).count();
        let pairs = rows.iter().filter(|r| flag(r, super::polylines::LINE_STROKE) && flag(r, super::polylines::LINE_PAIR)).count();
        let members = rows.iter().filter(|r| r[14] >= 0.0).count();
        eprintln!("T5531 {name}: {strokes} stroke rows ({pairs} over both tracks of a double) drawing {members} of {} routed rows", n - strokes);
        // T-6114: leads and any with ends under 0.5 m apart
        let all_edges: Vec<u32> = (0..net.edge_count() as u32).filter(|&e| net.edge_ok(e)).collect();
        let leads = net.leads_at(&all_edges);
        let short_leads: Vec<(u32, f32)> = leads.iter().filter(|l| (l.to - l.from).abs() < 0.5).map(|l| (l.node, (l.to - l.from).abs())).collect();
        eprintln!("T5531 {name}: {} leads ({} under 0.5 m: {short_leads:?})", leads.len(), short_leads.len());
        for x in breaks.iter().take(40) {
            eprintln!("  {x}");
        }
        if !breaks.is_empty() || !again.is_empty() || !same || copies || !cache_drift.is_empty() || !unhomed.is_empty() || saved != loaded {
            bad.push(name);
        }
    }
    assert!(bad.is_empty(), "breaks on {bad:?}");
}

/// T-5414 section 4.1-4.2: NYC and Tallinn under Option A, each at its own header level: how many lines ran but close
/// no full cycle (M), how many the load mended, which stop and why, and the load time. `T5414_TALLINN` names the Tallinn
/// save (default: the main tree's `artifacts/trainworld/tallinn-repro.save`).
/// `python trainworld/tools/agent_cargo.py test t5414_option_a_real_saves -- --ignored --nocapture`
#[test]
#[ignore]
fn t5414_option_a_real_saves() {
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/..");
    let tallinn = std::env::var("T5414_TALLINN").unwrap_or_else(|_| format!("{root}/../../../artifacts/trainworld/tallinn-repro.save"));
    for (name, path) in [("NYC", format!("{root}/T-007-real-nyc.save")), ("Tallinn", tallinn)] {
        let t = std::time::Instant::now();
        let Some(a) = load_real(&path) else {
            eprintln!("T5414 {name}: no save at {path}");
            continue;
        };
        let secs = t.elapsed().as_secs_f64();
        let level = save_net(&path).unwrap().0;
        let net = &a.w.net;
        let rail: Vec<u32> = a.rail_lines().collect();
        let running = rail.iter().filter(|&&l| !net.line_broken[l as usize]).count();
        let named = |l: u32| format!("{l} {}", net.line_name[l as usize]);
        eprintln!("T5414 {name}: level {level}, {} rail lines, {running} running; load {secs:.2} s", rail.len());
        eprintln!("T5414 {name}: M = {}, mended {} {:?}", a.mend.mended.len() + a.mend.stopped.len(), a.mend.mended.len(), a.mend.mended.iter().map(|&l| named(l)).collect::<Vec<_>>());
        eprintln!("T5414 {name}: stopped {} {:?}", a.mend.stopped.len(), a.mend.stopped.iter().map(|(l, i)| format!("{} {i:?}", named(*l))).collect::<Vec<_>>());
        let broken: Vec<String> = rail.iter().filter(|&&l| net.line_broken[l as usize]).map(|&l| format!("{} {:?}", named(l), net.check_line(l).err())).collect();
        eprintln!("T5414 {name}: not running {broken:?}");
        // (Invariant 4: saved again and loaded at today's level, the same lines run and nothing is mended)
        let mut b = TrackApi::new(-73.985, 40.758, true);
        assert!(b.load(&a.save()));
        assert!(b.mend.mended.is_empty());
        let again: Vec<u32> = rail.iter().copied().filter(|&l| !b.w.net.line_broken[l as usize]).collect();
        assert_eq!(again.len(), running, "{name}: the same lines run after a round trip");
    }
}

/// T-6098: her Bastioni save holds I5 on load and after dropping and restoring the last stop of its three longest
/// running lines (copying `artifacts/trainworld/scratch/t6077/probe.js`).
/// `T6098_BASTIONI` names the save (default: `artifacts/trainworld/scratch/bastioni/fetched/bastioni-helsinki-day-97.save`).
/// `python trainworld/tools/agent_cargo.py test t6098_bastioni_last_stop_round_trips -- --ignored --nocapture`
#[test]
#[ignore]
fn t6098_bastioni_last_stop_round_trips() {
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/..");
    let path = std::env::var("T6098_BASTIONI").unwrap_or_else(|_| format!("{root}/../../../artifacts/trainworld/scratch/bastioni/fetched/bastioni-helsinki-day-97.save"));
    let mut a = load_real(&path).unwrap_or_else(|| panic!("T6098: no save at {path}"));
    let dump_gaps = |a: &TrackApi, label: &str| {
        let lv = a.line_polylines();
        let n = lv[0] as usize;
        let stride = super::polylines::LINE_STRIDE;
        let rows: Vec<&[f64]> = lv[1..1 + n * stride].chunks(stride).filter(|r| r[8] as u32 & super::polylines::LINE_STROKE == 0).collect();
        let pts: Vec<[f64; 2]> = lv[1 + n * stride..].chunks(super::polylines::LINE_PT_STRIDE).map(|p| [p[0], p[1]]).collect();
        let rpts = |r: &[f64]| &pts[r[15] as usize..r[15] as usize + r[16] as usize];
        let net = &a.w.net;
        for k in 1..rows.len() {
            let (p, q) = (rows[k - 1], rows[k]);
            if p[0] != q[0] || p[1] != q[1] || p[13] != q[13] {
                continue;
            }
            let (end, start) = (*rpts(p).last().unwrap(), rpts(q)[0]);
            let gap = (end[0] - start[0]).hypot(end[1] - start[1]);
            if gap > 0.5 {
                let (pe, qe, node) = (p[3] as u32, q[3] as u32, p[12] as u32);
                let row_desc = |r: &[f64], tag: &str| {
                    let (e, key) = (r[3] as u32, r[4] as u8);
                    let len = net.edge_len[e as usize];
                    let end_s = if tag == "p" { if r[5] == 0.0 { r[7] } else { r[6] } } else { if r[5] == 0.0 { r[6] } else { r[7] } };
                    let t = net.piece_tracks(e).find(|&t| net.track(t).key == key);
                    let own = t.map(|t| net.track(t).off);
                    let drawn = net.track_off_at(e, key, end_s);
                    format!("{tag}: run={} br={} entry={} piece={e} (a={},b={},len={len:.1},tracks={}) key={key} dir={} win=[{:.2},{:.2}] moved={} t={t:?} own={own:?} track_off_at({end_s:.2})={drawn:.2} eases={:?}", r[1], r[13], r[2], net.edge_a[e as usize], net.edge_b[e as usize], net.edge_tracks[e as usize], r[5], r[6], r[7], r[8] as u32 & 3, net.edge_recs[e as usize].eases())
                };
                eprintln!("T6098 {label} GAP {gap:.3} m at line {} node {node}:", p[0]);
                eprintln!("  {}", row_desc(p, "p"));
                eprintln!("  {}", row_desc(q, "q"));
                let leads = net.leads_at(&[pe, qe]);
                eprintln!("  leads_at([{pe}, {qe}]): {leads:?}");
            }
        }
    };
    let on_load = super::polylines::polylines_tests::i5_breaks(&a).1;
    eprintln!("T6098 on load: {} I5 breaks", on_load.len());
    for b in &on_load {
        eprintln!("  {b}");
    }
    if !on_load.is_empty() {
        dump_gaps(&a, "load");
    }
    let mut lines: Vec<(u32, Vec<u32>)> = (0..a.w.net.line_count() as u32)
        .filter(|&l| a.w.net.line_ok(l) && !a.w.net.line_broken[l as usize] && a.w.net.line_stops(l).len() >= 3)
        .map(|l| (l, a.w.net.line_stops(l).to_vec()))
        .collect();
    lines.sort_by(|x, y| y.1.len().cmp(&x.1.len()));
    lines.truncate(3);
    eprintln!("T6098 editing lines: {:?}", lines.iter().map(|(l, s)| (*l, a.w.net.line_name[*l as usize].as_str(), s.len())).collect::<Vec<_>>());
    for (l, stops) in &lines {
        let rc = a.set_stops(*l, &stops[..stops.len() - 1]);
        assert_eq!(rc, 0, "drop last stop of line {l}: {}", a.issues());
    }
    for (l, stops) in &lines {
        let rc = a.set_stops(*l, stops);
        assert_eq!(rc, 0, "restore last stop of line {l}: {}", a.issues());
    }
    let after = super::polylines::polylines_tests::i5_breaks(&a).1;
    eprintln!("T6098 after round trips: {} I5 breaks", after.len());
    for b in &after {
        eprintln!("  {b}");
    }
    if !after.is_empty() {
        dump_gaps(&a, "after");
    }
    assert!(on_load.is_empty() && after.is_empty(), "T6098 I5 breaks: load={on_load:?} after={after:?}");
}

/// T-6118: single track that every running train uses one way is held per direction (`Section`), not shared
/// (`SingleTrack`), on Anita's 12-10 Helsinki/Tallinn day-106 save (lines 49 and 50 at Toompuiestee, pieces 859-861).
/// `T6118_SAVE` names the save (default: `artifacts/trainworld/scratch/t6118/fetched/trainsworld-helsinki-day-106.save`).
/// `python trainworld/tools/agent_cargo.py test t6118_her_single_used_one_way -- --ignored --nocapture`
#[test]
#[ignore]
fn t6118_her_single_used_one_way() {
    use crate::track::capacity::ResKind;
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/..");
    let path = std::env::var("T6118_SAVE").unwrap_or_else(|_| format!("{root}/../../../artifacts/trainworld/scratch/t6118/fetched/trainsworld-helsinki-day-106.save"));
    let a = load_real(&path).unwrap_or_else(|| panic!("T6118: no save at {path}"));
    let cap = &a.w.svc.cap;
    let net = &a.w.net;
    let target = [859u32, 860, 861];
    let mut hits = vec![];
    let mut busy_singles = vec![];
    for r in 0..cap.res.len() {
        let edges = cap.track_edges(net, r);
        if edges.iter().any(|e| target.contains(e)) {
            hits.push((r, cap.res[r].kind, edges.clone(), cap.rho[r]));
        }
        if cap.res[r].kind == ResKind::SingleTrack && cap.rho[r].iter().copied().fold(0.0f64, f64::max) >= 0.8 {
            busy_singles.push((r, edges, cap.rho[r]));
        }
    }
    for (r, kind, edges, rho) in &hits {
        eprintln!("T6118 res {r} {kind:?} pieces={edges:?} rho={rho:.3?}");
    }
    for (r, edges, rho) in &busy_singles {
        eprintln!("T6118 busy SingleTrack res {r} pieces={edges:?} rho={rho:.3?}");
    }
    assert!(!hits.is_empty(), "T6118: no track resource covers pieces {target:?}");
    assert!(hits.iter().all(|h| h.1 != ResKind::SingleTrack), "T6118: single used one way charged as SingleTrack: {hits:?}");
    assert!(hits.iter().any(|h| h.1 == ResKind::Section), "T6118: expected Section covering {target:?}: {hits:?}");
    // Every remaining SingleTrack resource on the save (including the 90.5% alert on pieces 60/341/343/395)
    // must have at least one key genuinely used both ways or shunted.
    let key_dirs = |k: u32| -> u8 {
        let mut d = 0u8;
        for ls in a.w.svc.lines.iter().filter(|ls| ls.running && !ls.is_bus()) {
            for run in ls.runs.iter().take(ls.live_runs()) {
                for (i, &p) in run.segs.iter().enumerate() {
                    if p.edge() == k && !crate::track::throat::turn_holds(net, p) {
                        d |= 1 << crate::track::throat::use_dir(run, i);
                    }
                }
            }
        }
        d
    };
    for r in 0..cap.res.len() {
        if cap.res[r].kind != ResKind::SingleTrack {
            continue;
        }
        let edges = cap.track_edges(net, r);
        let shared = edges.iter().flat_map(|&e| net.d_of_piece(e)).any(|k| {
            let d = key_dirs(k);
            d & 3 == 3 || d & crate::track::throat::SHUNT != 0
        });
        assert!(shared, "T6118: SingleTrack res {r} pieces={edges:?} rho={:.3?} has no both-ways or shunt key", cap.rho[r]);
    }
}

/// T-6111: her Helsinki day-105 save drops `off_track_pairs` on load (including at node 449, without cutting any
/// through track), mends lines that used hidden cross-track links with crossovers, leaves lines 2, 4 and 17 running,
/// leaves no same-count multi-track crossing leads or I1/I2/I5 breaks, and drops nothing on reload of its own save.
/// `T6111_SAVE` names the save (default: `trainworld/T-6111-helsinki-day105.save`).
#[test]
fn t6111_her_day105_crossover_nodes() {
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/..");
    let path = std::env::var("T6111_SAVE").unwrap_or_else(|_| format!("{root}/T-6111-helsinki-day105.save"));
    let (level, raw) = save_net(&path).unwrap_or_else(|| panic!("T6111: no save at {path}"));
    let c = TrackApi::convert_save_frame(&raw, 2);
    let bytes = if c.is_empty() { raw } else { c };
    let (raw_net_bytes, _) = super::saves::split_eras(&bytes);
    let mut before_net = crate::track::save::decode_at(raw_net_bytes, level).expect("decode before load");
    before_net.touch_all();
    let t = before_net.take_touch();
    before_net.derive(&t);
    let before_conns: Vec<Vec<(u32, u32)>> = (0..before_net.node_count() as u32).map(|n| before_net.conns_at(n).to_vec()).collect();
    let before_off: Vec<Vec<(u32, u32)>> = (0..before_net.node_count() as u32).map(|n| before_net.off_track_pairs(n)).collect();
    let before_paths: Vec<(u32, String, Vec<u32>, Vec<u32>)> = (0..before_net.line_count() as u32)
        .filter(|&l| before_net.line_ok(l) && before_net.line_bus[l as usize].is_none() && before_net.line_ferry[l as usize].is_none())
        .map(|l| {
            let fwd: Vec<u32> = before_net.line_path(l).iter().map(|&p| crate::track::net::path_edge(p)).collect();
            let back: Vec<u32> = before_net.line_back.get(l as usize).and_then(|b| b.as_ref()).map_or(vec![], |b| b.path.iter().map(|&p| crate::track::net::path_edge(p)).collect());
            (l, before_net.line_name[l as usize].clone(), fwd, back)
        })
        .collect();

    let mut a = TrackApi::new(-73.985, 40.758, true);
    a.set_load_level(level);
    assert!(a.load(&bytes), "{path} loads");
    let net = &a.w.net;

    // Pairs dropped per node, and check every dropped pair was in `before_net.off_track_pairs(n)`.
    let mut dropped_449 = 0usize;
    let mut total_dropped = 0usize;
    for (n, was) in before_conns.iter().enumerate() {
        let n = n as u32;
        if !net.node_ok(n) {
            continue;
        }
        let now = net.conns_at(n);
        let gone: Vec<(u32, u32)> = was.iter().copied().filter(|p| !now.contains(p)).collect();
        if !gone.is_empty() {
            eprintln!("T6111 node {n}: dropped {} pairs {gone:?} (kept {})", gone.len(), now.len());
            if n == 449 {
                dropped_449 = gone.len();
            }
            total_dropped += gone.len();
            for pr in &gone {
                assert!(
                    before_off[n as usize].contains(pr) || is_non_meeting_2plus(&before_net, n, *pr),
                    "T6111 node {n}: dropped pair {pr:?} not in off_track_pairs {:?} or non-meeting 2+ join",
                    before_off[n as usize]
                );
            }
        }
    }
    eprintln!("T6111 total dropped pairs: {total_dropped} (node 449: {dropped_449})");
    assert!(dropped_449 >= 1, "T6111: expected at least one cross pair dropped at node 449");

    // Lines mended / rerouted and lines left broken.
    let watch = [300u32, 303, 450, 454];
    let near = |edges: &[u32]| -> Vec<(u32, Vec<u32>)> {
        watch.iter().filter_map(|&wn| {
            let hit: Vec<u32> = edges.iter().copied().filter(|&e| net.edge_ok(e) && (net.edge_a[e as usize] == wn || net.edge_b[e as usize] == wn)).collect();
            (!hit.is_empty()).then_some((wn, hit))
        }).collect()
    };
    let mut broken = vec![];
    for (l, name, old_fwd, old_back) in &before_paths {
        let new_fwd: Vec<u32> = net.line_path(*l).iter().map(|&p| crate::track::net::path_edge(p)).collect();
        let new_back: Vec<u32> = net.line_back.get(*l as usize).and_then(|b| b.as_ref()).map_or(vec![], |b| b.path.iter().map(|&p| crate::track::net::path_edge(p)).collect());
        if new_fwd != *old_fwd || new_back != *old_back {
            eprintln!(
                "T6111 rerouted line {l} ({name}): broken={} old_fwd_near={:?} new_fwd_near={:?} old_back_near={:?} new_back_near={:?}",
                net.line_broken[*l as usize],
                near(old_fwd),
                near(&new_fwd),
                near(old_back),
                near(&new_back),
            );
        }
        if net.line_broken[*l as usize] {
            broken.push((*l, name.clone()));
        }
    }
    let stopped_links = a.load_stopped_links();
    eprintln!("T6111 mended={:?} stopped_links={stopped_links:?} broken_rail({}): {broken:?}", a.load_mended(), broken.len());
    for wanted in ["Line 2", "Line 4", "Line 17"] {
        let found: Vec<(u32, bool)> = before_paths
            .iter()
            .filter(|(_, name, _, _)| name == wanted)
            .map(|(l, _, _, _)| (*l, net.line_broken[*l as usize]))
            .collect();
        assert!(!found.is_empty(), "T6111: expected rail line named {wanted}");
        for (l, is_broken) in found {
            assert!(!is_broken, "T6111: line {l} ({wanted}) ended broken after load");
        }
    }
    assert!(stopped_links.is_empty(), "T6111: load_stopped_links non-empty: {stopped_links:?}");

    // No `Lead` whose `piece` and `single` both have the same track count of 2+.
    let all_edges: Vec<u32> = (0..net.edge_count() as u32).filter(|&e| net.edge_ok(e)).collect();
    let cross_leads: Vec<_> = net
        .leads_at(&all_edges)
        .into_iter()
        .filter(|lead| {
            let np = net.edge_tracks[lead.piece as usize];
            let ns = net.edge_tracks[lead.single as usize];
            np >= 2 && np == ns
        })
        .collect();
    eprintln!("T6111 same-count 2+ leads: {}", cross_leads.len());
    assert!(cross_leads.is_empty(), "T6111: found same-count multi-track leads: {cross_leads:?}");

    let breaks = load_breaks(&a);
    eprintln!("T6111 I1/I2/I5 breaks: {}", breaks.len());
    for b in &breaks {
        eprintln!("  {b}");
    }
    assert!(breaks.is_empty(), "T6111: breaks on her day-105 save: {breaks:?}");

    // Reloading its own save drops nothing.
    let saved = a.save();
    let mut b = TrackApi::new(-73.985, 40.758, true);
    assert!(b.load(&saved), "reloaded save loads");
    // Trial crossovers can release trailing ids that the dense save omits.
    let live = |api: &TrackApi| (0..api.w.net.node_count() as u32).filter(|&n| api.w.net.node_ok(n)).collect::<Vec<_>>();
    let before_re = live(&a);
    assert_eq!(live(&b), before_re);
    for n in before_re {
        assert_eq!(b.w.net.conns_at(n), a.w.net.conns_at(n), "T6111 reload changed conns at node {n}");
    }
    for _ in 0..2 {
        let id = a.w.net.alloc_node();
        assert_eq!(id, b.w.net.alloc_node(), "a trial must release its node ids");
    }
}

/// T-6141: Anita's 12-11 Tallinn/Helsinki day-106 save shows the unusable badge only where a one-way track has no move
/// (3 real unfed lanes; no two-way end and no crossover single).
/// `T6141_SAVE` names the save (default: `artifacts/trainworld/scratch/t6141/fetched/her-helsinki-day-106.save`).
/// `python trainworld/tools/agent_cargo.py test t6141_her_tallinn_badges -- --ignored --nocapture`
#[test]
#[ignore]
fn t6141_her_tallinn_badges() {
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/..");
    let path = std::env::var("T6141_SAVE").unwrap_or_else(|_| format!("{root}/../../../artifacts/trainworld/scratch/t6141/fetched/her-helsinki-day-106.save"));
    let a = load_real(&path).unwrap_or_else(|| panic!("T6141: no save at {path}"));
    let net = &a.w.net;
    let mut badged = vec![];
    let mut two_way_unused = vec![];
    let mut crossover_nodes = vec![];
    for n in 0..net.node_count() as u32 {
        if !net.node_ok(n) {
            continue;
        }
        let bits = net.node_unusable(n);
        if bits == 0 {
            continue;
        }
        badged.push(n);
        let p = &net.node_ports[n as usize];
        let nt = net.node_compiled(n);
        let mut unused = vec![];
        for (k, x) in nt.ends.iter().enumerate() {
            let e = p.end[x.port.real(p).unwrap()] >> 1;
            if net.crossover(e).is_some() {
                crossover_nodes.push((n, e));
            }
            if net.end_unusable(n, k) != 0 {
                let way = net.track(x.track).way;
                let tracks = net.edge_tracks[e as usize];
                unused.push(format!("e{e}({tracks}t,way={way},in={},out={})", x.arrive as u8, x.leave as u8));
                if x.arrive && x.leave {
                    two_way_unused.push((n, e, way));
                }
            }
        }
        eprintln!("T6141 n{n} ({:.1}, {:.1}) bits={bits} unused=[{}]", net.node_x[n as usize], net.node_y[n as usize], unused.join(", "));
    }
    eprintln!("T6141 total badged: {} (two_way_unused={two_way_unused:?}, crossover_nodes={crossover_nodes:?})", badged.len());
    assert!(two_way_unused.is_empty(), "T6141: badged node has unused two-way end: {two_way_unused:?}");
    assert!(crossover_nodes.is_empty(), "T6141: badged node holds a crossover single's end: {crossover_nodes:?}");
    assert_eq!(badged.len(), 3, "T6141: expected 3 badged nodes, got {}: {badged:?}", badged.len());
}

/// T-6145: Anita's 12-11 Tallinn/Helsinki day-107 save (Mõigu, Line 51, 4-track curved quad `e882`):
/// splitting `e882` by a 58.1 m crossover moves no rail over 1 cm and notes no I3 break.
/// `T6145_SAVE` names the save (default: `artifacts/trainworld/scratch/t6145/fetched/trainsworld-helsinki-day-107.save`).
/// `python trainworld/tools/agent_cargo.py test t6145_her_moigu_curve_split -- --ignored --nocapture`
#[test]
#[ignore]
fn t6145_her_moigu_curve_split() {
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/..");
    let path = std::env::var("T6145_SAVE").unwrap_or_else(|_| format!("{root}/../../../artifacts/trainworld/scratch/t6145/fetched/trainsworld-helsinki-day-107.save"));
    let mut a = load_real(&path).unwrap_or_else(|| panic!("T6145: no save at {path}"));
    let host = 882u32;
    assert!(a.w.net.edge_ok(host) && a.w.net.edge_tracks[host as usize] == 4, "T6145: expected 4t host e882");
    let len_before = a.w.net.edge_len[host as usize];
    let pts: Vec<(f64, f64)> = (0..=60)
        .map(|j| {
            let (x, y, _) = crate::track::geom::pos_at(a.w.net.edge_pieces(host), len_before * j as f64 / 60.0);
            (x, y)
        })
        .collect();
    let (n1, e1) = (a.w.net.alloc_node(), a.w.net.alloc_edge());
    let (n2, e2) = (a.w.net.alloc_node(), a.w.net.alloc_edge());
    let s1 = Op::Split { edge: host, s: 240.0, node: n1, new_edge: e1 };
    let s2 = Op::Split { edge: e1, s: 58.1, node: n2, new_edge: e2 };
    let batch = Op::Batch(vec![s1.clone(), s2.clone()]);
    let _ = crate::track::invariants::take_noted();
    let probe = crate::track::invariants::EditProbe::before(&a.w.net, &batch, false, (0, 0), 0).unwrap();
    a.unchecked(|t| {
        t.w.apply(s1).unwrap();
        t.w.apply(s2).unwrap();
    });
    let live: Vec<u32> = (0..a.w.net.edge_count() as u32).filter(|&e| a.w.net.edge_ok(e)).collect();
    probe.after(&a.w.net, &Ok::<(), Vec<Issue>>(()), &live);
    let (breaks, _) = crate::track::invariants::take_noted();
    let i3: Vec<_> = breaks.into_iter().filter(|b| b.inv == "I3").collect();
    assert!(i3.is_empty(), "T6145: I3 breaks on Moigu curve split: {i3:?}");

    let parts = [host, e1, e2];
    let mut worst_move = 0.0f64;
    for (j, &(x, y)) in pts.iter().enumerate() {
        let mut rem = len_before * j as f64 / 60.0;
        let mut at = (parts[parts.len() - 1], 0.0);
        for (idx, &pe) in parts.iter().enumerate() {
            let l = a.w.net.edge_len[pe as usize];
            if rem <= l || idx + 1 == parts.len() {
                at = (pe, rem.min(l));
                break;
            }
            rem -= l;
        }
        let (px, py, _) = crate::track::geom::pos_at(a.w.net.edge_pieces(at.0), at.1);
        worst_move = worst_move.max((px - x).hypot(py - y));
    }
    eprintln!("T6145 e{host} split worst_move={worst_move:.5} m, i3=0");
    assert!(worst_move < 0.01, "T6145: centre-line moved {worst_move:.5} m");
}

/// T-6146: Anita's 12-11 Helsinki day-107 save drops hidden single-to-double far-track pairs on load (nodes 402, 458,
/// 460, 623), keeps passing-loop ends (404, 408, 417, 419) paired with both tracks, mends any line that stepped over
/// a dropped pair (none stopped), leaves no I1/I2/I5/I6 breaks, and drops nothing on reload of its own save.
/// `T6146_SAVE` names the save (default: `artifacts/trainworld/scratch/t6146/fetched/her-helsinki-day-107.save`,
/// falling back to `C:/Users/anita/Downloads/trainsworld-helsinki-day-107.save`).
/// `python trainworld/tools/agent_cargo.py test t6146_her_day107_branch_singles -- --ignored --nocapture`
#[test]
#[ignore]
fn t6146_her_day107_branch_singles() {
    use crate::track::tracks::Side;
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/..");
    let path = std::env::var("T6146_SAVE").unwrap_or_else(|_| {
        let fetched = format!("{root}/../../../artifacts/trainworld/scratch/t6146/fetched/her-helsinki-day-107.save");
        if std::path::Path::new(&fetched).exists() {
            fetched
        } else {
            "C:/Users/anita/Downloads/trainsworld-helsinki-day-107.save".into()
        }
    });
    let (level, raw) = save_net(&path).unwrap_or_else(|| panic!("T6146: no save at {path}"));
    let c = TrackApi::convert_save_frame(&raw, 2);
    let bytes = if c.is_empty() { raw } else { c };
    let (raw_net_bytes, _) = super::saves::split_eras(&bytes);
    let mut before_net = crate::track::save::decode_at(raw_net_bytes, level).expect("decode before load");
    before_net.touch_all();
    let t = before_net.take_touch();
    before_net.derive(&t);
    let before_conns: Vec<Vec<(u32, u32)>> = (0..before_net.node_count() as u32).map(|n| before_net.conns_at(n).to_vec()).collect();
    let before_off: Vec<Vec<(u32, u32)>> = (0..before_net.node_count() as u32).map(|n| before_net.off_track_pairs(n)).collect();
    let before_edges = before_net.edge_count();
    let before_paths: Vec<(u32, String, Vec<crate::track::net::PathEntry>, Vec<crate::track::net::PathEntry>)> = (0..before_net.line_count() as u32)
        .filter(|&l| before_net.line_ok(l) && before_net.line_bus[l as usize].is_none() && before_net.line_ferry[l as usize].is_none())
        .map(|l| {
            let fwd = before_net.line_path(l).to_vec();
            let back = before_net.line_back.get(l as usize).and_then(|b| b.as_ref()).map_or(vec![], |b| b.path.clone());
            (l, before_net.line_name[l as usize].clone(), fwd, back)
        })
        .collect();

    let mut a = TrackApi::new(-73.985, 40.758, true);
    a.set_load_level(level);
    assert!(a.load(&bytes), "{path} loads");
    let net = &a.w.net;

    // Every dropped pair was in `before_net.off_track_pairs(n)`.
    let mut dropped_nodes = vec![];
    for (n, was) in before_conns.iter().enumerate() {
        let n = n as u32;
        if !net.node_ok(n) {
            continue;
        }
        let now = net.conns_at(n);
        let gone: Vec<(u32, u32)> = was.iter().copied().filter(|p| !now.contains(p)).collect();
        if !gone.is_empty() {
            eprintln!("T6146 node {n}: dropped {} pairs {gone:?} (kept {})", gone.len(), now.len());
            dropped_nodes.push((n, gone.clone()));
            for pr in &gone {
                assert!(
                    before_off[n as usize].contains(pr) || is_non_meeting_2plus(&before_net, n, *pr),
                    "T6146 node {n}: dropped pair {pr:?} not in off_track_pairs {:?} or non-meeting 2+ join",
                    before_off[n as usize]
                );
            }
        }
    }

    // Print which lines stepped over a dropped pair and what the mend laid.
    let mut dropped_set = std::collections::HashSet::new();
    for (n, gone) in &dropped_nodes {
        for &pr in gone {
            dropped_set.insert((*n, pr));
        }
    }
    let uses_dropped = |path: &[crate::track::net::PathEntry]| -> Vec<u32> {
        let mut hit = vec![];
        for w in path.windows(2) {
            let (e1, d1) = (crate::track::net::path_edge(w[0]), crate::track::net::path_dir(w[0]));
            let (e2, d2) = (crate::track::net::path_edge(w[1]), crate::track::net::path_dir(w[1]));
            if e1 == e2 || !before_net.edge_ok(e1) || !before_net.edge_ok(e2) {
                continue;
            }
            let n1 = if d1 == 0 { before_net.edge_b[e1 as usize] } else { before_net.edge_a[e1 as usize] };
            let n2 = if d2 == 0 { before_net.edge_a[e2 as usize] } else { before_net.edge_b[e2 as usize] };
            if n1 != n2 {
                continue;
            }
            let (Some(t1), Some(t2)) = (before_net.entry_track(w[0]), before_net.entry_track(w[1])) else { continue };
            let (w1, w2) = (if d1 == 0 { 1 } else { 0 }, if d2 == 0 { 0 } else { 1 });
            let (id1, id2) = (before_net.track(t1).end[w1], before_net.track(t2).end[w2]);
            if id1 != 0 && id2 != 0 && dropped_set.contains(&(n1, (id1.min(id2), id1.max(id2)))) {
                hit.push(n1);
            }
        }
        hit.sort_unstable();
        hit.dedup();
        hit
    };
    for (l, name, fwd, back) in &before_paths {
        let mut nodes = uses_dropped(fwd);
        nodes.extend(uses_dropped(back));
        nodes.sort_unstable();
        nodes.dedup();
        if !nodes.is_empty() {
            eprintln!("T6146 line {l} ({name}) stepped over dropped pair at nodes {nodes:?}, broken={}", net.line_broken[*l as usize]);
        }
    }
    let new_crossovers: Vec<u32> = (before_edges as u32..net.edge_count() as u32)
        .filter(|&e| net.edge_ok(e) && net.is_crossover_single(e))
        .collect();
    eprintln!("T6146 mended={:?} stopped_links={:?} new_crossovers={new_crossovers:?}", a.load_mended(), a.load_stopped_links());

    // Branch nodes 402, 458, 460, 623: each single keeps one pair onto the through double; at 402/458/460, the join's track.
    for n in [402u32, 458, 460, 623] {
        let p = &net.node_ports[n as usize];
        let ends = net.node_ends(n);
        let pairs = net.conns_at(n);
        for s in ends.iter().filter(|e| net.edge_tracks[e.edge as usize] == 1) {
            let ps = s.at.port as usize;
            for q in 0..p.n as usize {
                if p.side[q] == p.side[ps] {
                    continue;
                }
                let eq = p.end[q] >> 1;
                if net.edge_tracks[eq as usize] < 2 {
                    continue;
                }
                let carries_on = (0..p.n as usize).any(|r| r != ps && p.side[r] == p.side[ps] && net.edge_tracks[(p.end[r] >> 1) as usize] == net.edge_tracks[eq as usize]);
                if !carries_on {
                    continue;
                }
                let met: Vec<_> = ends
                    .iter()
                    .filter(|t| t.at.port as usize == q && pairs.contains(&(s.at.id.min(t.at.id), s.at.id.max(t.at.id))))
                    .collect();
                assert_eq!(met.len(), 1, "T6146 node {n} single e{} onto double e{eq}: expected 1 pair, got {}", s.edge, met.len());
                if matches!(n, 402 | 458 | 460) {
                    if let Some(side) = net.end_join(p.end[ps]).side() {
                        let o = p.end[q];
                        let m = net.edge_tracks[eq as usize] as usize;
                        let want_slot = if (side == Side::Left) == (o & 1 == 1) { 0 } else { m - 1 };
                        assert_eq!(met[0].slot, want_slot, "T6146 node {n} single e{} kept wrong slot on e{eq}", s.edge);
                    }
                    let leads: Vec<_> = net.leads_at(&[s.edge, eq]).into_iter().filter(|l| l.node == n && l.single == s.edge).collect();
                    assert!(leads.is_empty(), "T6146 node {n} single e{} still has drawn lead: {leads:?}", s.edge);
                }
            }
        }
    }

    // Passing-loop ends 404, 408, 417, 419 keep both pairs.
    for n in [404u32, 408, 417, 419] {
        let ends = net.node_ends(n);
        let pairs = net.conns_at(n);
        let single = ends.iter().find(|e| net.edge_tracks[e.edge as usize] == 1).unwrap();
        let met = ends
            .iter()
            .filter(|t| net.edge_tracks[t.edge as usize] >= 2 && pairs.contains(&(single.at.id.min(t.at.id), single.at.id.max(t.at.id))))
            .count();
        assert_eq!(met, 2, "T6146 passing-loop node {n} should keep both pairs, got {met}");
    }

    let stopped_links = a.load_stopped_links();
    assert!(stopped_links.is_empty(), "T6146: load_stopped_links non-empty: {stopped_links:?}");

    let breaks = load_breaks(&a);
    assert!(breaks.is_empty(), "T6146: I1/I2/I5 breaks on her day-107 save: {breaks:?}");
    let i6: Vec<(u32, Vec<(u32, u32)>)> = (0..net.node_count() as u32)
        .filter(|&n| net.node_ok(n))
        .map(|n| (n, net.off_track_pairs(n)))
        .filter(|(_, bad)| !bad.is_empty())
        .collect();
    assert!(i6.is_empty(), "T6146: I6 off_track_pairs after load: {i6:?}");

    // Reloading its own save drops nothing.
    let saved = a.save();
    let mut b = TrackApi::new(-73.985, 40.758, true);
    assert!(b.load(&saved), "T6146 reloaded save loads");
    assert_eq!(b.w.net.node_count(), a.w.net.node_count());
    for n in 0..a.w.net.node_count() as u32 {
        if a.w.net.node_ok(n) && b.w.net.node_ok(n) {
            assert_eq!(b.w.net.conns_at(n), a.w.net.conns_at(n), "T6146 reload changed conns at node {n}");
        }
    }
}

/// T-6150: Anita's 12-11 Helsinki day-107 save drops hidden crossing pairs at 504 (triple e400 x double e404 keeps 3
/// non-crossing pairs; e407's pair stays), turns plain-joint Auto tapers at 692 and 693 into Auto's fan (4 moves each),
/// leaves no crossover-like lead at 504/692/693, stops no lines, leaves no I1/I2/I5/I6 breaks, and drops nothing on reload.
/// `T6146_SAVE` names the save (default: `artifacts/trainworld/scratch/t6145/fetched/trainsworld-helsinki-day-107.save`,
/// falling back to `artifacts/trainworld/scratch/t6146/fetched/her-helsinki-day-107.save` and `Downloads`).
/// `python trainworld/tools/agent_cargo.py test t6150_her_day107_tapers -- --ignored --nocapture`
#[test]
#[ignore]
fn t6150_her_day107_tapers() {
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/..");
    let path = std::env::var("T6146_SAVE").unwrap_or_else(|_| {
        for cand in [
            format!("{root}/../../../artifacts/trainworld/scratch/t6145/fetched/trainsworld-helsinki-day-107.save"),
            format!("{root}/../../../artifacts/trainworld/scratch/t6146/fetched/her-helsinki-day-107.save"),
            "C:/Users/anita/Downloads/trainsworld-helsinki-day-107.save".into(),
        ] {
            if std::path::Path::new(&cand).exists() {
                return cand;
            }
        }
        "C:/Users/anita/Downloads/trainsworld-helsinki-day-107.save".into()
    });
    let (level, raw) = save_net(&path).unwrap_or_else(|| panic!("T6150: no save at {path}"));
    let c = TrackApi::convert_save_frame(&raw, 2);
    let bytes = if c.is_empty() { raw } else { c };
    let (raw_net_bytes, _) = super::saves::split_eras(&bytes);
    let mut before_net = crate::track::save::decode_at(raw_net_bytes, level).expect("decode before load");
    before_net.touch_all();
    let t = before_net.take_touch();
    before_net.derive(&t);
    let before_conns: Vec<Vec<(u32, u32)>> = (0..before_net.node_count() as u32).map(|n| before_net.conns_at(n).to_vec()).collect();
    let before_off: Vec<Vec<(u32, u32)>> = (0..before_net.node_count() as u32).map(|n| before_net.off_track_pairs(n)).collect();
    let before_edges = before_net.edge_count();
    let before_paths: Vec<(u32, String, Vec<crate::track::net::PathEntry>, Vec<crate::track::net::PathEntry>)> = (0..before_net.line_count() as u32)
        .filter(|&l| before_net.line_ok(l) && before_net.line_bus[l as usize].is_none() && before_net.line_ferry[l as usize].is_none())
        .map(|l| {
            let fwd = before_net.line_path(l).to_vec();
            let back = before_net.line_back.get(l as usize).and_then(|b| b.as_ref()).map_or(vec![], |b| b.path.clone());
            (l, before_net.line_name[l as usize].clone(), fwd, back)
        })
        .collect();

    let mut a = TrackApi::new(-73.985, 40.758, true);
    a.set_load_level(level);
    assert!(a.load(&bytes), "{path} loads");
    let net = &a.w.net;

    eprintln!("T6150 node 504 pairs: before={} after={}", before_conns[504].len(), net.conns_at(504).len());
    // Every dropped pair was in `before_net.off_track_pairs(n)`.
    let mut dropped_set = std::collections::HashSet::new();
    for (n, was) in before_conns.iter().enumerate() {
        let n = n as u32;
        if !net.node_ok(n) {
            continue;
        }
        let now = net.conns_at(n);
        let gone: Vec<(u32, u32)> = was.iter().copied().filter(|p| !now.contains(p)).collect();
        if !gone.is_empty() {
            eprintln!("T6150 node {n}: dropped {} pairs {gone:?} (kept {})", gone.len(), now.len());
            for pr in &gone {
                assert!(
                    before_off[n as usize].contains(pr) || is_non_meeting_2plus(&before_net, n, *pr),
                    "T6150 node {n}: dropped pair {pr:?} not in off_track_pairs {:?} or non-meeting 2+ join",
                    before_off[n as usize]
                );
                dropped_set.insert((n, *pr));
            }
        }
    }

    // Print lines that stepped over a dropped pair or refused Auto move, and what the mend laid.
    let uses_dropped_or_refused = |path: &[crate::track::net::PathEntry]| -> Vec<u32> {
        let mut hit = vec![];
        for w in path.windows(2) {
            let (e1, d1) = (crate::track::net::path_edge(w[0]), crate::track::net::path_dir(w[0]));
            let (e2, d2) = (crate::track::net::path_edge(w[1]), crate::track::net::path_dir(w[1]));
            if e1 == e2 || !before_net.edge_ok(e1) || !before_net.edge_ok(e2) {
                continue;
            }
            let n1 = if d1 == 0 { before_net.edge_b[e1 as usize] } else { before_net.edge_a[e1 as usize] };
            let n2 = if d2 == 0 { before_net.edge_a[e2 as usize] } else { before_net.edge_b[e2 as usize] };
            if n1 != n2 {
                continue;
            }
            let (Some(t1), Some(t2)) = (before_net.entry_track(w[0]), before_net.entry_track(w[1])) else { continue };
            let (w1, w2) = (if d1 == 0 { 1 } else { 0 }, if d2 == 0 { 0 } else { 1 });
            let (id1, id2) = (before_net.track(t1).end[w1], before_net.track(t2).end[w2]);
            if id1 != 0 && id2 != 0 && dropped_set.contains(&(n1, (id1.min(id2), id1.max(id2)))) {
                hit.push(n1);
            } else if before_net.conns_at(n1).is_empty() && !before_net.node_compiled(n1).moves.iter().any(|&(a, b)| {
                let nt = before_net.node_compiled(n1);
                (nt.ends[a as usize].track == t1 && nt.ends[b as usize].track == t2)
                    || (nt.ends[b as usize].track == t1 && nt.ends[a as usize].track == t2)
            }) {
                hit.push(n1);
            }
        }
        hit.sort_unstable();
        hit.dedup();
        hit
    };
    for (l, name, fwd, back) in &before_paths {
        let mut nodes = uses_dropped_or_refused(fwd);
        nodes.extend(uses_dropped_or_refused(back));
        nodes.sort_unstable();
        nodes.dedup();
        if !nodes.is_empty() {
            eprintln!("T6150 line {l} ({name}) stepped over dropped/refused move at nodes {nodes:?}, broken={}", net.line_broken[*l as usize]);
        }
    }
    let new_crossovers: Vec<u32> = (before_edges as u32..net.edge_count() as u32)
        .filter(|&e| net.edge_ok(e) && net.is_crossover_single(e))
        .collect();
    eprintln!("T6150 mended={:?} stopped_links={:?} new_crossovers={new_crossovers:?}", a.load_mended(), a.load_stopped_links());

    // Node 504: e400 (triple) and e404 (double) keep 3 pairs, each triple track 1 double track, none crossing; e407 stays.
    {
        let n = 504u32;
        let ends = net.node_ends(n);
        let pairs = net.conns_at(n);
        let rank_of = |id: u32| {
            let me = ends.iter().find(|x| x.at.id == id).unwrap();
            ends.iter().filter(|x| x.at.port == me.at.port && x.at.pos < me.at.pos).count()
        };
        let e400_ids: Vec<u32> = ends.iter().filter(|x| x.edge == 400).map(|x| x.at.id).collect();
        let e404_ids: Vec<u32> = ends.iter().filter(|x| x.edge == 404).map(|x| x.at.id).collect();
        let e407_ids: Vec<u32> = ends.iter().filter(|x| x.edge == 407).map(|x| x.at.id).collect();
        assert_eq!(e400_ids.len(), 3, "T6150 node 504: e400 is triple");
        assert_eq!(e404_ids.len(), 2, "T6150 node 504: e404 is double");
        let mut mapped = vec![];
        for &u in &e400_ids {
            let ms: Vec<u32> = pairs.iter().filter_map(|&(x, y)| {
                let o = if x == u { y } else if y == u { x } else { return None };
                e404_ids.contains(&o).then_some(o)
            }).collect();
            assert_eq!(ms.len(), 1, "T6150 node 504: e400 end {u} meets 1 e404 track, got {ms:?}");
            mapped.push((rank_of(u), rank_of(ms[0])));
        }
        mapped.sort_unstable();
        for w in mapped.windows(2) {
            assert!(w[0].1 <= w[1].1, "T6150 node 504: e400-e404 pairs cross: {mapped:?}");
        }
        assert!(e407_ids.iter().any(|&u| pairs.iter().any(|&(x, y)| x == u || y == u)), "T6150 node 504: e407 pair stays");
    }

    // Nodes 692 and 693: compiled moves between the quad and the triple or double are Auto's fan (4 each).
    for n in [692u32, 693] {
        let nt = net.node_compiled(n);
        let mut pairs_set = std::collections::HashSet::new();
        for &(a, b) in &nt.moves {
            let (ta, tb) = (nt.ends[a as usize].track, nt.ends[b as usize].track);
            pairs_set.insert((ta.min(tb), ta.max(tb)));
        }
        eprintln!("T6150 node {n}: compiled move pairs={}", pairs_set.len());
        assert_eq!(pairs_set.len(), 4, "T6150 node {n}: expected 4 fan move pairs, got {}", pairs_set.len());
    }

    // No lead at 504, 692, 693 joins two tracks that each meet another of the other piece.
    for n in [504u32, 692, 693] {
        let p = &net.node_ports[n as usize];
        let pieces: Vec<u32> = p.ends().iter().map(|&c| c >> 1).collect();
        let nt = net.node_compiled(n);
        let leads = net.leads_at(&pieces);
        for l in leads.iter().filter(|l| l.node == n) {
            let deg_between = |tr: crate::track::compile::TrackId, other_piece: u32| -> usize {
                let mut others = std::collections::HashSet::new();
                for &(a, b) in &nt.moves {
                    let (ta, tb) = (nt.ends[a as usize].track, nt.ends[b as usize].track);
                    if ta == tr && net.track(tb).piece == other_piece {
                        others.insert(tb);
                    } else if tb == tr && net.track(ta).piece == other_piece {
                        others.insert(ta);
                    }
                }
                others.len()
            };
            let d_piece = deg_between(l.track, l.single);
            if d_piece >= 2 {
                // Check if any track on `l.single` that meets `l.track` also meets another track of `l.piece`.
                let any_diag = nt.moves.iter().any(|&(a, b)| {
                    let (ta, tb) = (nt.ends[a as usize].track, nt.ends[b as usize].track);
                    let other = if ta == l.track && net.track(tb).piece == l.single { Some(tb) } else if tb == l.track && net.track(ta).piece == l.single { Some(ta) } else { None };
                    other.is_some_and(|o| deg_between(o, l.piece) >= 2)
                });
                assert!(!any_diag, "T6150 node {n}: crossover-like lead {l:?}");
            }
        }
    }

    let stopped_links = a.load_stopped_links();
    assert!(stopped_links.is_empty(), "T6150: load_stopped_links non-empty: {stopped_links:?}");

    let breaks = load_breaks(&a);
    assert!(breaks.is_empty(), "T6150: I1/I2/I5 breaks on her day-107 save: {breaks:?}");
    let i6: Vec<(u32, Vec<(u32, u32)>)> = (0..net.node_count() as u32)
        .filter(|&n| net.node_ok(n))
        .map(|n| (n, net.off_track_pairs(n)))
        .filter(|(_, bad)| !bad.is_empty())
        .collect();
    assert!(i6.is_empty(), "T6150: I6 off_track_pairs after load: {i6:?}");

    // Reloading its own save drops nothing.
    let saved = a.save();
    let mut b = TrackApi::new(-73.985, 40.758, true);
    assert!(b.load(&saved), "T6150 reloaded save loads");
    assert_eq!(b.w.net.node_count(), a.w.net.node_count());
    for n in 0..a.w.net.node_count() as u32 {
        if a.w.net.node_ok(n) && b.w.net.node_ok(n) {
            assert_eq!(b.w.net.conns_at(n), a.w.net.conns_at(n), "T6150 reload changed conns at node {n}");
        }
    }
}

/// T-6215: Anita's 12-11 Helsinki day-114 save (line 63 = id 71, Kesk-Sõjamäe = station 1170 on quad piece 1028):
/// on load, the old X on slots 0-1 (1034, 1035) stays live and is not drawn as line 71's alt platform; toggling
/// Terminal off then on lays scissors on the arrival track and its partner, drawing the alt platform on the partner.
/// `T6215_SAVE` names the save (default: `artifacts/trainworld/scratch/t6215/fetched/trainsworld-helsinki-day-114.save`).
/// `python trainworld/tools/agent_cargo.py test t6215_her_line63_terminal_x -- --ignored --nocapture`
#[test]
#[ignore]
fn t6215_her_line63_terminal_x() {
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/..");
    let path = std::env::var("T6215_SAVE").unwrap_or_else(|_| {
        format!("{root}/../../../artifacts/trainworld/scratch/t6215/fetched/trainsworld-helsinki-day-114.save")
    });
    let mut a = load_real(&path).unwrap_or_else(|| panic!("T6215: no save at {path}"));
    let (l, st, piece) = (71u32, 1170u32, 1028u32);
    let arr_key = crate::track::net::path_key(*a.w.net.line_path(l).last().expect("line 71 has a path"));
    let partner_key = {
        let recs = &a.w.net.edge_recs[piece as usize];
        let s_in = recs.slot_of(arr_key).expect("arrival key on piece 1028") as usize;
        recs.recs()[s_in].partner.expect("arrival track has a partner")
    };
    assert!(
        !a.terminal_alt_ends(l).iter().any(|t| t.station == st),
        "on load, old X on outer pair is not drawn as line 71's alt platform at {st}"
    );
    assert!(a.w.net.edge_ok(1034) && a.w.net.edge_ok(1035), "built X 1034/1035 stays live on load");

    a.set_cash(1e9);
    assert_eq!(a.set_station_upgrade(&[st], crate::track::upgrades::TERMINAL, false), 0, "{}", a.issues());
    assert_eq!(a.set_station_upgrade(&[st], crate::track::upgrades::TERMINAL, true), 0, "{}", a.issues());

    let need = a.line_turns(l).into_iter().find(|n| n.station == st).expect("turn need at 1170");
    assert!(a.throat_crossover(&need, Some(false)).is_some(), "trailing scissors leg laid on partner pair");
    assert!(a.throat_crossover(&need, Some(true)).is_some(), "facing scissors leg laid on partner pair");
    let alt = a.terminal_alt_ends(l).into_iter().find(|t| t.station == st).expect("alt end at 1170");
    assert_eq!(a.w.net.track(alt.alt_track).key, partner_key, "alt platform is on the arrival track's partner");
    assert!(!a.line_broken(l), "line 71 stays unbroken");
    assert!(a.w.net.edge_ok(1034) && a.w.net.edge_ok(1035), "built X 1034/1035 stays live after toggle");
}

fn day118_tram() -> TrackApi {
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/..");
    let path = std::env::var("T6088_SAVE").unwrap_or_else(|_| format!("{root}/../../../artifacts/trainworld/scratch/t6088c/fetched/trainsworld-helsinki-day-118.save"));
    let mut a = load_real(&path).unwrap_or_else(|| panic!("T6088: no save at {path}"));
    a.set_time_zones(&[-5.0, 120000.0]);
    a
}

#[test]
#[ignore]
fn t6088_her_day118_one_tram_drawn() {
    let mut a = day118_tram();
    let stale = a.w.stale_weekend_lines();
    eprintln!("after load: stale {stale:?}, line 67 weekend rates {:?}", a.w.net.line_tph_rest[67]);
    assert!(stale.is_empty());
    a.w.assert_weekend_fleet(67, 118, 1);
    let loaded = a.w.check_drawn_fleet(67, 117, 2, false);
    for share in [105, 100] {
        assert_eq!(a.set_line_weekend_share(67, share), 0, "{}", a.issues());
        a.settle_owed();
    }
    let w = &a.w;
    let edited = w.check_drawn_fleet(67, 117, 2, true);
    for (l, line) in w.svc.lines.iter().enumerate() {
        if l != 67 && line.running && w.net.trains_of(l).is_some() && w.net.auto_of(l).is_none() && w.net.daily_of(l).is_none() {
            w.check_drawn_fleet(l, 117, 1, true);
        }
    }
    assert_eq!((loaded, edited), ((1, 1), (1, 1)));
}

#[test]
#[ignore]
fn t6088_her_day118_one_tram() {
    use crate::track::params::{SLOTS, WEEKEND};
    let mut a = day118_tram();
    eprintln!("saved rates {:?}, shift {}", a.w.net.line_tph_rest[67], a.line_shift(67));
    for share in [105, 100] {
        assert_eq!(a.set_line_weekend_share(67, share), 0, "{}", a.issues());
        a.settle_owed();
    }
    let w = &a.w;
    let week = &w.svc.lines[67];
    let rest = &w.service_for(true).lines[67];
    for lev in 0..SLOTS {
        let rate = w.net.line_tph_on(67, WEEKEND, lev) as f64;
        eprintln!("slot {lev}: weekday trip {:.4} delay {:.4} tph {:.6}, weekend trip {:.4} delay {:.4} tph {rate:.6}, weekend product {:.6}",
            week.round_trip[lev], week.delay[lev], w.net.line_tph[67][lev], rest.round_trip[lev], rest.delay[lev], rate * rest.round_trip[lev] / 3600.0);
    }
    w.assert_weekend_fleet(67, 118, 1);
}

#[test]
fn t6451_a_built_real_network_line_turns_back_on_laid_crossovers() {
    use crate::track::frame::FrameKind;
    use crate::track::geom::Lv;
    use crate::track::net::{path_edge, EdgeData, LineData, LoopKind, Network, NodeData, StationData};
    use crate::track::params::{quant, TrackKind, CAR_LEN, PLATFORM_STEP};
    use crate::track::save;
    use crate::track::tracks::Tracks;
    use crate::track::upgrades;

    let mut net = Network::new(2.347, 48.8585, true);
    let add_line = |net: &mut Network, y: f64, kind: TrackKind, raw_cars: u64, name: &str| {
        let spec = kind.spec();
        let max_cars = (spec.platform.1 / CAR_LEN as u16) as u64;
        let cars = raw_cars.clamp(1, max_cars) as u8;
        let (pmin, pmax) = spec.platform;
        let platform = ((cars as u16 * CAR_LEN as u16).clamp(pmin, pmax) / PLATFORM_STEP) * PLATFORM_STEP;
        let mut nodes = vec![];
        for k in 0..3 {
            let n = net.alloc_node();
            net.set_node(n, Some(NodeData { x: quant(k as f64 * 600.0), y: quant(y), level: Lv::of(0), flying: false })).unwrap();
            net.set_station(n, Some(StationData { platform, name: format!("{name}-{k}"), named: false, built: true, off: false, upgrades: 0, berth: None, day: 0, one: 0, fare: 0, own: String::new(), road: None, at: Default::default(), id: None })).unwrap();
            nodes.push(n);
        }
        let mut path = vec![];
        for k in 0..2 {
            let e = net.alloc_edge();
            net.set_edge(e, Some(EdgeData { a: nodes[k], b: nodes[k + 1], tracks: Tracks::new(2), pis: vec![], built: true, off: false, thru: vec![], kind, sep: true, day: 0, limit: 0, ramp: 0, bundle: Default::default() })).unwrap();
            path.push(net.entry_for(e, 0));
        }
        let l = net.alloc_line();
        net.set_line(l, Some(LineData { rows: 0, x: Default::default(), symbol: String::new(), trains: None, auto: None, name: name.into(), colour: 0x1b998b, stops: nodes, path, tph: [10.0, 6.0, 3.0], dwell_s: spec.dwell_s, turnaround_s: spec.turnaround_s, cars, fast: false, bus: None, ferry: None, group: 0, group_name: String::new(), group_look: Default::default(), outer: vec![], day: 0, one_way: false, loop_kind: LoopKind::None, limit: 0, weekend: Default::default(), only: vec![], fare_dist: false, exact: false, runs: [vec![], vec![]], vias: vec![], legacy_ends: vec![], xo_drops: vec![], back: None })).unwrap();
        l
    };
    let rail_l = add_line(&mut net, 0.0, TrackKind::Regular, 6, "M1");
    let tram_l = add_line(&mut net, 200.0, TrackKind::Tram, 2, "T1");
    for n in 0..net.node_count() as u32 {
        if net.node_ok(n) && net.is_station(n) && net.built_ports(n) <= 1 {
            let mut d = net.station_data(n).unwrap();
            d.upgrades |= upgrades::TERMINAL;
            net.set_station(n, Some(d)).unwrap();
        }
    }
    let merc = save::decode(&save::convert_frame(&save::encode(&net), FrameKind::Merc).unwrap()).unwrap();
    let mut w = TrackWorld::new(merc);
    let (merged, _) = w.merge_old_stations();
    if merged > 0 {
        w.reload();
    }

    for l in [rail_l, tram_l] {
        assert!(!w.svc.lines[l as usize].running, "line {l} should not run before laying turnbacks");
        assert!(matches!(w.net.check_line(l), Err(Issue::NoWayBack { .. })), "line {l} check_line: {:?}", w.net.check_line(l));
        assert!(w.net.back_path(l).is_none(), "line {l} has no stored return before cycle_line");
    }

    for l in [rail_l, tram_l] {
        let d = w.net.line_data(l).unwrap();
        let op = cycle_line(&mut w, l, d);
        w.apply(op).unwrap_or_else(|issues| panic!("cycle_line apply failed for line {l}: {issues:?}"));
    }
    w.allocate_unallocated();

    let issues = w.net.validate(&(0..w.net.edge_count() as u32).collect::<Vec<_>>(), &(0..w.net.node_count() as u32).collect::<Vec<_>>(), &[]);
    assert!(issues.is_empty(), "validation issues: {issues:?}");
    assert!(!w.net.line_tram(rail_l) && w.net.line_tram(tram_l));
    for l in [rail_l, tram_l] {
        assert!(w.svc.lines[l as usize].running, "line {l} should run after cycle_line");
        let back = w.net.back_path(l).expect("return stored");
        assert!(w.net.line_legacy_ends(l).is_empty(), "line {l} has no legacy ends");
        let has_xo = w.net.line_path(l).iter().chain(back.iter()).any(|&p| w.net.edge_tracks[path_edge(p) as usize] == 1);
        assert!(has_xo, "line {l} uses a laid crossover single");
    }

    let bytes = save::encode(&w.net);
    let mut api = TrackApi::new(0.0, 0.0, true);
    assert!(api.load(&bytes));
    assert!(api.load_mended().is_empty(), "rebuilt pack loads without mending: {:?}", api.load_mended());
    assert!(!api.line_tram(rail_l) && api.line_tram(tram_l));
    assert!(api.w.svc.lines[rail_l as usize].running && api.w.svc.lines[tram_l as usize].running);
    assert!(api.cars_needed() > 0 && api.trams_needed() > 0);
}

fn is_non_meeting_2plus(net: &Network, n: u32, pr: (u32, u32)) -> bool {
    if !net.node_ok(n) {
        return false;
    }
    let ends = net.node_ends(n);
    let (Some(a), Some(b)) = (ends.iter().find(|e| e.at.id == pr.0), ends.iter().find(|e| e.at.id == pr.1)) else {
        return false;
    };
    if net.edge_tracks[a.edge as usize] < 2 || net.edge_tracks[b.edge as usize] < 2 {
        return false;
    }
    let off = |x: &crate::track::net::conns::NodeEnd| {
        let key = net.edge_recs[x.edge as usize].recs()[x.slot].key;
        let s = if x.w == 0 { 0.0 } else { net.edge_len[x.edge as usize] };
        let p = &net.node_ports[n as usize];
        let sign = if (p.end[x.at.port as usize] & 1 == 0) == (p.side[x.at.port as usize] == 1) { 1.0 } else { -1.0 };
        sign * net.track_off_at(x.edge, key, s)
    };
    (off(a) - off(b)).abs() > crate::track::ends::LEAD_M
}

#[test]
#[ignore = "Berlin day 2 save via --save"]
fn t6551_berlin_passing_tracks() {
    let path = std::env::var("T6179_SAVE").expect("Berlin day 2 save");
    let mut refused = vec![];
    for station in [37, 41] {
        let mut a = load_real(&path).unwrap();
        a.set_cash(1e12);
        a.set_invariants(true);
        if a.add_passing_tracks(&[station]) != 0 {
            refused.push((station, a.issues()));
        }
    }
    assert!(refused.is_empty(), "{refused:?}");
}

/// T-6551: her Berlin save settles node 1 on load (tracks 1..4 straight on, 5..6 into the double, no diagonal links,
/// no unusable badge, Line 2 runs straight on piece 45 without crossover 50, drawn forks at 36 and 40 kept, reload idempotent).
#[test]
#[ignore = "real save in artifacts/trainworld/scratch/orchestrator/berlin"]
fn t6551_her_berlin_save_node1() {
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/../../..");
    let path = std::env::var("T6551_SAVE")
        .or_else(|_| std::env::var("T6179_SAVE"))
        .unwrap_or_else(|_| format!("{root}/artifacts/trainworld/scratch/t6551/fetched/trainsworld-berlin-day-2.save"));
    let (level, raw) = save_net(&path).unwrap_or_else(|| panic!("T6551: no save at {path}"));
    let c = TrackApi::convert_save_frame(&raw, 2);
    let bytes = if c.is_empty() { raw } else { c };
    let (raw_net_bytes, _) = super::saves::split_eras(&bytes);
    let mut before_net = crate::track::save::decode_at(raw_net_bytes, level).expect("decode before load");
    before_net.touch_all();
    let t = before_net.take_touch();
    before_net.derive(&t);
    let before_36 = before_net.conns_at(36).to_vec();
    let before_40 = before_net.conns_at(40).to_vec();

    let mut a = TrackApi::new(13.4, 52.52, true);
    a.set_load_level(level);
    assert!(a.load(&bytes), "{path} loads");
    let net = &a.w.net;

    // Every joint of 2+ pieces has all end ids stored and no off-track pairs
    for n in 0..net.node_count() as u32 {
        if net.node_ok(n) && net.node_ports[n as usize].n >= 2 {
            assert!(net.node_ends(n).iter().all(|x| x.at.id != 0), "node {n} has unstored end id");
            assert!(net.off_track_pairs(n).is_empty(), "node {n} has off-track pairs: {:?}", net.off_track_pairs(n));
        }
    }
    // Node 1: no diagonal leads, no unusable badge
    let n1_edges: Vec<u32> = net.node_ports[1].ends().iter().map(|&c| c >> 1).collect();
    assert!(net.leads_at(&n1_edges).iter().all(|l| l.node != 1), "node 1 has leads: {:?}", net.leads_at(&n1_edges));
    assert_eq!(net.node_unusable(1), 0, "node 1 has no unusable badge");
    // Drawn forks at 36 and 40 keep their pairs
    assert_eq!(net.conns_at(36), &before_36[..], "node 36 keeps pairs");
    assert_eq!(net.conns_at(40), &before_40[..], "node 40 keeps pairs");
    // Line 2 runs, northbound uses piece 45 and not crossover 50
    let l2 = (0..net.line_count() as u32)
        .find(|&l| net.line_ok(l) && net.line_name[l as usize] == "Line 2")
        .expect("Line 2 exists");
    assert!(!net.line_broken[l2 as usize] && net.check_line(l2).is_ok(), "Line 2 runs");
    let fwd_edges: Vec<u32> = net.line_path(l2).iter().map(|&p| path_edge(p)).collect();
    let back_edges: Vec<u32> = net.line_back.get(l2 as usize).and_then(|b| b.as_ref()).map_or(vec![], |b| b.path.iter().map(|&p| path_edge(p)).collect());
    assert!(fwd_edges.contains(&45) || back_edges.contains(&45), "Line 2 uses piece 45: fwd={fwd_edges:?} back={back_edges:?}");
    assert!(!fwd_edges.contains(&50) && !back_edges.contains(&50), "Line 2 does not use crossover 50: fwd={fwd_edges:?} back={back_edges:?}");

    // Save and load again: nothing changes
    let saved = a.save();
    let mut b = TrackApi::new(13.4, 52.52, true);
    assert!(b.load(&saved), "reload succeeds");
    assert_eq!(b.w.net.conns_at(1), net.conns_at(1), "node 1 conns unchanged on reload");
    assert!(b.load_mended().is_empty(), "reload mends nothing: {:?}", b.load_mended());
}

#[test]
#[ignore]
fn t6544_korea_end_loop() {
    let path = std::env::var("T6179_SAVE").expect("pass Korea day 1737 with --save");
    let (level, raw) = save_net(&path).unwrap();
    assert_eq!(level, crate::track::save::LEGACY_04_LEVEL);
    let converted = TrackApi::convert_save_frame(&raw, 2);
    let a = load_real_bytes(&path, level, if converted.is_empty() { &raw } else { &converted });
    let net = &a.w.net;
    let id = a.rail_lines().find(|&l| net.line_balloon(l) && net.station_name(net.line_stops(l)[0]) == "홍성역").expect("ITX Maeum-Pyeongtaek");
    let ls = &a.w.svc.lines[id as usize];
    let counts = [0, 1].map(|r| ls.run_stop_count(r) - 1);
    eprintln!("line {id}, running {}, one way {}, stops {counts:?}, issue {:?}", ls.running, ls.one_way, net.check_line(id).err());
    assert!(ls.running && ls.paired());
    assert_eq!(counts, [11, 11]);
    let laps = [0, 1].map(|r| (0..=counts[r]).map(|k| ls.stop_node(r, k).unwrap()).collect::<Vec<_>>());
    assert_eq!(laps[0].first(), laps[0].last());
    assert!(laps[0].iter().rev().eq(&laps[1]), "{laps:?}");
    let back = net.line_back[id as usize].as_ref().unwrap();
    assert!(!back.path.is_empty());
    assert_eq!(back.stops, laps[1]);
    assert!(!a.load_changes().chunks_exact(3).any(|row| row[1] == id));
}

//! T-4299: the model's kept money (`wasm/kept.rs`) against the same worked out from nothing (and `costs` against
//! `total_and_built_cost`), after each kind of edit that moves it.

use super::*;
use crate::track::upgrades;
use crate::track::wasm::test_util::{meta_line, meta_phases, tool_station};

const HOURS: [f64; 5] = [4.0, 6.0, 4.0, 4.0, 6.0];

pub(super) fn same(a: &mut TrackApi, what: &str) {
    let d = a.kept_check(&HOURS);
    assert!(d.is_empty(), "{what}: {d}");
}

/// A line along y = `y` with a station every `step` m up to `km` km, constructed or not; the line and its stations.
fn rail(a: &mut TrackApi, km: usize, step: f64, y: f64, built: bool) -> (u32, Vec<u32>) {
    let n = (km as f64 * 1000.0 / step).round() as usize;
    let mut ns: Vec<u32> = vec![];
    for i in 0..n {
        let from = if i == 0 { [0.0, 0.0, 0.0, y, -1.0] } else { [1.0, ns[i] as f64, 0.0, 0.0, 0.0] };
        let ends: Vec<f64> = from.iter().chain([0.0, 0.0, (i + 1) as f64 * step, y, -1.0].iter()).copied().collect();
        assert_eq!(a.add_route(&ends, &[], 2, false), 0, "{}", a.issues());
        if i == 0 {
            let ni = a.nodes_info();
            let first = ni.chunks_exact(10).find(|c| c[1].abs() < 1.0 && (c[2] - y).abs() < 1.0).unwrap()[0] as u32;
            ns.push(first);
        }
        ns.push(a.route_end());
    }
    let st: Vec<u32> = ns.iter().enumerate().map(|(i, &s)| tool_station(a, s, 120, &format!("S{y}-{i}"))).collect();
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &st, 6, 4, 2, 0, 0xd7263d, format!("L{y}")), 0, "{}", a.issues());
    if built {
        assert_eq!(a.construct_line(l), 0, "{}", a.issues());
    }
    (l, st)
}

/// Every edit kind that moves the money, each followed by the kept money against the same from nothing.
#[test]
fn kept_money_is_what_a_whole_rebuild_gives_after_each_edit() {
    let mut a = TrackApi::new(-73.985, 40.758, true);
    a.set_cash(1e6);
    same(&mut a, "a new model");
    let (la, sa) = rail(&mut a, 10, 2500.0, 0.0, true);
    same(&mut a, "a constructed line");
    let (lb, sb) = rail(&mut a, 6, 2000.0, 3000.0, false);
    same(&mut a, "a planned line");
    // a second line on the first's track: the shares split by trains a day
    let lc = a.new_line_id();
    assert_eq!(a.set_line_with_trains(lc, &sa[1..4], 4, 2, 1, 0, 0x2d7dd2, "C".into()), 0, "{}", a.issues());
    same(&mut a, "a line sharing track");
    assert_eq!(a.set_station_upgrade(&[sa[1]], upgrades::WAITING_ROOM, true), 0, "{}", a.issues());
    same(&mut a, "an upgrade");
    let _ = a.link_stations(sa[0], sb[0]);
    same(&mut a, "a passage asked for");
    let _ = a.add_building(&[-60.0, -40.0, 60.0, -40.0, 60.0, 40.0, -60.0, 40.0], "Hall".into());
    same(&mut a, "a building");
    let bus = a.new_line_id();
    assert_eq!(a.set_bus_line(bus, &[5000.0, 6100.0, 1.0, 5000.0, 100.0, 1.0], 480, 600, 1200, 0x2d7dd2, "B1".into()), 0, "{}", a.issues());
    assert_eq!(a.construct_line(bus), 0, "{}", a.issues());
    same(&mut a, "a constructed bus line");
    assert_eq!(a.set_line_one_way(lc, true), 0, "{}", a.issues());
    same(&mut a, "one way");
    assert_eq!(a.set_line_cars(la, 4), 0, "{}", a.issues());
    same(&mut a, "cars");
    // a weekend by headway reads the track limits
    assert_eq!(a.set_line_row_weekend(la, vec![4, 3, 2], vec![900, 1200, 1800]), 0, "{}", a.issues());
    same(&mut a, "a weekend by headway");
    let e = (0..a.w.net.edge_count() as u32)
        .find(|&e| {
            a.w.net.edge_ok(e)
                && !a.w.net.edge_built[e as usize]
                && !a.w.net.is_station(a.w.net.edge_a[e as usize])
                && !a.w.net.is_station(a.w.net.edge_b[e as usize])
                && a.w.net.anchors_by_record(e).is_empty()
        })
        .unwrap();
    assert_eq!(a.delete_edge(e), 0, "{}", a.issues());
    same(&mut a, "planned track deleted");
    assert_eq!(a.undo(), 0);
    same(&mut a, "undone");
    assert_eq!(a.redo(), 0);
    same(&mut a, "redone");
    assert_eq!(a.construct_line(lb), 0, "{}", a.issues());
    same(&mut a, "the planned line constructed");
    assert_eq!(a.remove_station(sa[2]), 0, "{}", a.issues());
    same(&mut a, "a station removed");
    assert_eq!(a.undo(), 0);
    same(&mut a, "its removal undone");
    let saved = a.save();
    assert!(a.load(&saved));
    same(&mut a, "loaded");
    assert_eq!(a.set_line_cars(lb, 2), 0, "{}", a.issues());
    same(&mut a, "an edit after the load");
    kept_flags_match_join_and_one_track_getters();
    t6837_end_stop_drop_meta_matches_phases_while_owed();
    t7310_links_leave_dots_separate_and_flag_both_sides_of_a_split();
    t7310_distance_chain_and_edits();
    t7335_cut_drawn_join();
    t7310_reshape_and_building();
    t7348_port_bridges_complex_and_names();
    t7310_only_nearby_pairs_tested();
    t7310_line_turns_old_junction_platform_into_building();
    t7738_kept_pricing_and_money_refusal();
    t8362_price_questions();
}

/// T-7056: incremental edge join and one-track station flags match the WASM getters (`join_edges`,
/// `one_track_stations`, `station_one`) through edits, undo, and redo.
fn kept_flags_match_join_and_one_track_getters() {
    let mut a = TrackApi::new(-73.985, 40.758, true);
    a.set_auto_crossovers(false);
    a.set_cash(1e6);
    // Two contiguous double-track pieces, then remove one track from the east piece so it becomes a single-track
    // piece with a counted link join (`join_edges`) onto the west double-track piece.
    assert_eq!(a.add_route(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 4000.0, 0.0, 0.0], &[], 2, false), 0, "{}", a.issues());
    let join_node = a.route_end();
    assert_eq!(a.add_route(&[1.0, join_node as f64, 4000.0, 0.0, 0.0, 0.0, 0.0, 8000.0, 0.0, 0.0], &[], 2, false), 0, "{}", a.issues());
    let east_edge = (0..a.w.net.edge_count() as u32)
        .find(|&e| a.w.net.edge_ok(e) && a.w.net.node_x[a.w.net.edge_b[e as usize] as usize] > 4000.0)
        .unwrap();
    let slot = crate::track::wasm::test_util::slot(&a, east_edge, crate::track::compile::WAY_AB);
    assert_eq!(a.delete_station_track(&[east_edge], &[slot], &[], u32::MAX), 0, "{}", a.issues());
    let single_edge = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e) && a.w.net.edge_tracks[e as usize] == 1).unwrap();
    let double_edge = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e) && a.w.net.edge_tracks[e as usize] == 2).unwrap();

    // One-track station on double track (code 1) and one-track station on single track (code 2).
    a.set_station_one(&[2000.0, -10.0]);
    assert_eq!(a.add_station(2, double_edge, 2000.0, 0.0, 120, "D1".into()), 0, "{}", a.issues());
    let st_double = (0..a.w.net.node_count() as u32).find(|&n| a.w.net.platform_len(n) > 0 && (a.w.net.node_x[n as usize] - 2000.0).abs() < 1.0).unwrap();
    a.set_station_one(&[6000.0, 0.0]);
    assert_eq!(a.add_station(2, single_edge, 6000.0, 0.0, 120, "S1".into()), 0, "{}", a.issues());
    a.set_station_one(&[]);
    let st_single = (0..a.w.net.node_count() as u32).find(|&n| a.w.net.platform_len(n) > 0 && (a.w.net.node_x[n as usize] - 6000.0).abs() < 1.0).unwrap();

    let single_join_edge = (0..a.w.net.edge_count() as u32)
        .find(|&e| a.w.net.edge_ok(e) && a.w.net.edge_tracks[e as usize] == 1 && (a.w.net.edge_a[e as usize] == join_node || a.w.net.edge_b[e as usize] == join_node))
        .unwrap();

    let joins = a.join_edges();
    assert!(!joins.is_empty(), "expected counted single-track join");
    let ones = a.one_track_stations();
    assert_eq!(a.station_one(st_double), 1);
    assert_eq!(a.station_one(st_single), 2);
    assert!(ones.chunks_exact(2).any(|p| p[0] as u32 == st_double && p[1] as u32 == 1), "{ones:?}");
    assert!(ones.chunks_exact(2).any(|p| p[0] as u32 == st_single && p[1] as u32 == 2), "{ones:?}");

    let ef = a.edge_flags_of(&[single_join_edge]);
    assert_eq!(ef[4], a.w.net.edge_join_code(single_join_edge));
    let nf = a.node_flags_of(&[st_double, st_single]);
    assert_eq!(nf[4] as u32, 1);
    assert_eq!(nf[13 + 4] as u32, 2);
    same(&mut a, "initial join and one-track stations");

    // Incremental toggle -> undo -> redo reports dirty nodes and stays in sync with getters.
    let _ = a.take_flag_changes();
    assert_eq!(a.set_station_tracks(st_double, false), 0, "{}", a.issues());
    assert_eq!(a.station_one(st_double), 0);
    let ch = a.take_flag_changes();
    assert!(ch[1 + ch[0] as usize..].contains(&st_double), "dirty nodes missing {st_double}: {ch:?}");
    same(&mut a, "toggled to both tracks");

    assert_eq!(a.undo(), 0);
    assert_eq!(a.station_one(st_double), 1);
    same(&mut a, "undone back to one track");

    assert_eq!(a.redo(), 0);
    assert_eq!(a.station_one(st_double), 0);
    same(&mut a, "redone to both tracks");
}

/// T-6837: at every moment of an end stop drop (owed, during settle steps, and settled),
/// `profile_meta()`'s phase counts sum to `phases().len() / 4`, and untouched lines' phase slices
/// stay at their own keyframes.
fn t6837_end_stop_drop_meta_matches_phases_while_owed() {
    let mut a = TrackApi::new(-73.985, 40.758, true);
    a.set_cash(1e6);
    let (l0, _s0) = rail(&mut a, 6, 2000.0, 0.0, true);
    let (l1, _s1) = rail(&mut a, 4, 2000.0, 3000.0, true);
    a.settle_owed();
    assert!(!a.owes(), "setup starts settled");

    let slice_of = |meta: &[f32], phases: &[f32], l: u32| -> Vec<f32> {
        let mut out = vec![];
        for (j, row) in meta_line(meta, l as usize).enumerate() {
            let first = row[0] as usize * 4;
            let count = row[1] as usize * 4;
            assert!(first + count <= phases.len(), "line {l} profile {j}: [{first}..{}) exceeds phases len {}", first + count, phases.len());
            out.extend_from_slice(&phases[first..first + count]);
        }
        out
    };
    let check_step = |a: &mut TrackApi, l1_before: &[f32], l1_stamp_before: f64, what: &str| {
        let meta = a.profile_meta();
        let phases = a.phases();
        let counted = meta_phases(&meta);
        assert_eq!(phases.len() / 4, counted, "{what}: phases length ({}) != profile_meta count ({counted})", phases.len() / 4);
        assert_eq!(slice_of(&meta, &phases, l1), l1_before, "{what}: untouched line {l1} phases shifted");
        assert_eq!(a.line_phases(l1), l1_before, "{what}: untouched line {l1} line_phases moved");
        assert_eq!(a.line_phase_stamp(l1), l1_stamp_before, "{what}: untouched line {l1} phase stamp moved");
        same(a, what);
    };

    let meta0 = a.profile_meta();
    let phases0 = a.phases();
    let l1_before = slice_of(&meta0, &phases0, l1);
    let l0_stamp_before = a.line_phase_stamp(l0);
    let l1_stamp_before = a.line_phase_stamp(l1);
    let empty_stamp = a.line_phase_stamp(u32::MAX);
    assert!(!l1_before.is_empty(), "untouched line {l1} must have phases");
    assert_ne!(l0_stamp_before, empty_stamp, "line {l0} must have a non-empty phase stamp before drop");
    check_step(&mut a, &l1_before, l1_stamp_before, "before drop");

    a.set_answer_first(true);
    assert_eq!(a.take_stop(l0, a.w.net.line_stops(l0)[0]), 0, "{}", a.issues());
    assert!(a.owes(), "end stop drop leaves service work owed");
    assert!(a.svc_geom(l0).is_none(), "dropping end stop lays a crossover that makes old LineSvc stale while owed");
    assert_eq!(a.line_phase_stamp(l0), empty_stamp, "stale line {l0} phase stamp must match empty phases while owed");
    check_step(&mut a, &l1_before, l1_stamp_before, "while owed right after drop");

    let mut step = 0;
    while a.owes() {
        step += 1;
        a.settle_owed_step();
        check_step(&mut a, &l1_before, l1_stamp_before, &format!("after settle_owed_step {step}"));
        assert!(step < 64, "settle_owed_step did not finish");
    }
    assert!(a.svc_geom(l0).is_some(), "settled line {l0} regains service geometry");
    assert_ne!(a.line_phase_stamp(l0), empty_stamp, "settled line {l0} must regain a non-empty phase stamp");
    check_step(&mut a, &l1_before, l1_stamp_before, "settled after drop");
    t8373_trains_come_back_once_the_lines_crossover_is_built();
}

/// T-8373 (docs/track-and-service.md 6.3, "Trains join and leave at the ends"): a line that had trains and stopped only to
/// wait for its own crossovers has its timetable's trains out at once, as in the opened save; any other fills from its ends.
fn t8373_trains_come_back_once_the_lines_crossover_is_built() {
    const NOW: f64 = 86400.0 + 11.0 * 3600.0 + 7.0 * 60.0;
    // (a trip's 10 numbers, `line_trips`; NaN where it has none)
    let trips = |a: &TrackApi, l: u32, at: f64| a.line_trips(l, at, at + 0.001).into_iter().map(|v| if v.is_nan() { -1.0 } else { v }).collect::<Vec<f64>>();
    let out = |a: &TrackApi, l: u32| trips(a, l, NOW);
    let running = |a: &TrackApi, l: u32| a.w.svc.lines[l as usize].running;
    let opened = |a: &TrackApi, l: u32| {
        let mut b = TrackApi::new(-73.985, 40.758, true);
        assert!(b.load(&a.save()));
        b.set_now(NOW);
        out(&b, l)
    };
    let partway = |a: &TrackApi, trips: &[f64], at: f64| trips.chunks_exact(10).filter(|t| {
        let left = at - t[4];
        left > 120.0 && left < a.w.svc.lines.iter().flat_map(|ls| ls.round_trip).fold(0.0, f64::max) / 2.0 - 120.0
    }).count();
    let scene = |answer_first: bool, counts: u32| {
        let mut a = TrackApi::new(-73.985, 40.758, true);
        a.set_cash(1e9);
        let (l, st) = rail(&mut a, 12, 2000.0, 0.0, true);
        assert_eq!(a.set_train_counts(l, counts, counts, counts), 0, "{}", a.issues());
        a.settle_owed();
        a.set_now(NOW);
        a.set_answer_first(answer_first);
        (a, l, st)
    };
    let drop_first = |a: &mut TrackApi, l: u32| {
        assert_eq!(a.take_stop(l, a.w.net.line_stops(l)[0]), 0, "{}", a.issues());
        a.settle_owed();
        let from = a.w.net.edit_from(l);
        assert!(!running(a, l) && from.running && !from.own.is_empty(), "the line waits for its own crossover");
        assert!(out(a, l).is_empty());
    };
    let build = |a: &mut TrackApi, l: u32| {
        assert!(!a.finalize_line_crossovers(l).is_empty(), "{}", a.issues());
        a.settle_owed();
        assert!(running(a, l), "{}", a.issues());
    };
    let all_back = |a: &TrackApi, l: u32, what: &str| {
        let now = out(a, l);
        assert!(a.w.svc.eras_of(l as usize).is_empty(), "{what}: no era");
        assert_eq!(now, opened(a, l), "{what}: as the opened save");
        assert!(partway(a, &now, NOW) > 0, "{what}: some partway along: {now:?}");
    };
    for first in [true, false] {
        let what = format!("answer first {first}");
        let (mut a, l, _) = scene(first, 4);
        let had = out(&a, l);
        assert!(partway(&a, &had, NOW) > 0);
        drop_first(&mut a, l);
        assert_eq!(a.undo(), 0);
        a.settle_owed();
        assert_eq!(out(&a, l), had, "{what}: undone while it waits");
        drop_first(&mut a, l);
        build(&mut a, l);
        all_back(&a, l, &what);
        // two stops off, then the build
        let (mut a, l, _) = scene(first, 4);
        drop_first(&mut a, l);
        drop_first(&mut a, l);
        build(&mut a, l);
        all_back(&a, l, &format!("{what}, two off"));
        // more trains while it waits: the count set is what runs
        let (mut a, l, _) = scene(first, 4);
        drop_first(&mut a, l);
        assert_eq!(a.set_train_counts(l, 6, 6, 6), 0, "{}", a.issues());
        a.settle_owed();
        build(&mut a, l);
        all_back(&a, l, &format!("{what}, 6 trains"));
        assert!(out(&a, l).len() / 10 <= 6, "6 trains at most");
        // a line on the same track that kept running
        let (mut a, l, st) = scene(first, 4);
        let other = a.new_line_id();
        assert_eq!(a.set_line_with_trains(other, &st, 3, 3, 3, 0, 0x2d7dd2, "Other".into()), 0, "{}", a.issues());
        a.settle_owed();
        a.w.svc.eras.clear();
        let had = out(&a, other);
        assert!(!had.is_empty());
        drop_first(&mut a, l);
        build(&mut a, l);
        all_back(&a, l, &format!("{what}, beside another"));
        let deps = |t: &[f64]| t.chunks_exact(10).map(|t| (t[0], t[4])).collect::<Vec<_>>();
        assert_eq!(deps(&out(&a, other)), deps(&had), "{what}: the other line's trains run on");
        // no cash for the crossover at first, and the game's periods split meanwhile
        let (mut a, l, _) = scene(first, 4);
        drop_first(&mut a, l);
        a.set_cash(0.0);
        a.finalize_line_crossovers(l);
        assert!(!running(&a, l), "{what}: not paid for");
        a.set_cash(1e9);
        assert_eq!(a.set_game_periods(5), 0, "{}", a.issues());
        a.settle_owed();
        build(&mut a, l);
        all_back(&a, l, &format!("{what}, paid for later"));
        // trains at weekends only are trains (`NOW` is a weekday)
        let (mut a, l, _) = scene(first, 4);
        assert_eq!(a.set_line_row_weekend(l, vec![4, 4, 4], vec![]), 0, "{}", a.issues());
        assert_eq!(a.set_train_counts(l, 0, 0, 0), 0, "{}", a.issues());
        a.settle_owed();
        drop_first(&mut a, l);
        build(&mut a, l);
        assert!(out(&a, l).is_empty() && a.w.svc.eras_of(l as usize).is_empty(), "{what}: trains at weekends only");
        assert!((1..7).any(|d| partway(&a, &trips(&a, l, NOW + d as f64 * 86400.0), NOW + d as f64 * 86400.0) > 0), "{what}: out at the weekend");

        // trains set a moment before the stop goes have not run, or only for the minutes since: those that left are out
        for (minutes, weekend, before) in [(0, 0, 0), (0, 4, 0), (10, 0, 0), (10, 0, 4)] {
            let (mut a, l, _) = scene(first, before);
            assert_eq!(a.set_line_row_weekend(l, vec![weekend; 3], vec![]), 0, "{}", a.issues());
            a.settle_owed();
            a.w.svc.eras.clear();
            // (taken off ten minutes earlier, the trains of before still finish their runs)
            a.set_now(NOW - (minutes + 10) as f64 * 60.0);
            assert_eq!(a.set_train_counts(l, 0, 0, 0), 0, "{}", a.issues());
            a.settle_owed();
            a.set_now(NOW - minutes as f64 * 60.0);
            assert_eq!(a.set_train_counts(l, 4, 4, 4), 0, "{}", a.issues());
            a.settle_owed();
            a.set_now(NOW);
            let had = out(&a, l);
            let what = format!("{what}, set {minutes} minutes before, {weekend} at weekends, {before} before");
            drop_first(&mut a, l);
            assert_eq!(a.undo(), 0);
            a.settle_owed();
            assert_eq!(out(&a, l), had, "{what}: undone while it waits");
            drop_first(&mut a, l);
            build(&mut a, l);
            let now = out(&a, l);
            assert_eq!(now.is_empty(), minutes == 0, "{what}: {now:?}");
            assert!(now.chunks_exact(10).all(|t| t[4] >= NOW - minutes as f64 * 60.0 - 60.0), "{what}: none that left before: {now:?}");
            assert_eq!(now, opened(&a, l), "{what}: as the opened save");
        }

        // from the ends: no trains before, none until after the build
        let (mut a, l, _) = scene(first, 0);
        drop_first(&mut a, l);
        build(&mut a, l);
        assert_eq!(a.set_train_counts(l, 4, 4, 4), 0, "{}", a.issues());
        a.settle_owed();
        assert!(out(&a, l).is_empty(), "{what}: trains set once it runs enter at the ends");
        // its trains taken off while it waits; the mark is gone once it runs, so the next stop off is no return
        let (mut a, l, _) = scene(first, 4);
        drop_first(&mut a, l);
        assert_eq!(a.set_train_counts(l, 0, 0, 0), 0, "{}", a.issues());
        a.settle_owed();
        build(&mut a, l);
        assert!(out(&a, l).is_empty());
        drop_first(&mut a, l);
        assert_eq!(a.set_train_counts(l, 4, 4, 4), 0, "{}", a.issues());
        a.settle_owed();
        build(&mut a, l);
        assert!(out(&a, l).is_empty(), "{what}: trains enter at the ends");
        // it waits for a planned station too
        let (mut a, l, _) = scene(first, 4);
        let end = *a.w.net.line_stops(l).last().unwrap();
        let (x, y) = (a.w.net.node_x[end as usize], a.w.net.node_y[end as usize]);
        assert_eq!(a.add_route(&[1.0, end as f64, 0.0, 0.0, 0.0, 0.0, 0.0, x + 2000.0, y, -1.0], &[], 2, false), 0, "{}", a.issues());
        let far = a.route_end();
        let far = tool_station(&mut a, far, 120, "Far");
        drop_first(&mut a, l);
        assert_eq!(a.add_stop(l, far), 0, "{}", a.issues());
        a.settle_owed();
        assert!(!a.w.net.edit_from(l).running);
        assert_eq!(a.construct_line(l), 0, "{}", a.issues());
        a.settle_owed();
        assert!(running(&a, l) && out(&a, l).is_empty(), "{what}: from the ends after waiting for a station");
        // a new line that needs a turnback
        let (mut a, _, st) = scene(first, 4);
        let new = a.new_line_id();
        assert_eq!(a.set_line_with_trains(new, &st[1..5], 4, 4, 4, 0, 0x2d7dd2, "New".into()), 0, "{}", a.issues());
        a.settle_owed();
        let from = a.w.net.edit_from(new);
        assert!(!running(&a, new) && !from.own.is_empty(), "it waits for its crossovers");
        build(&mut a, new);
        assert!(out(&a, new).is_empty(), "{what}: a new line fills from its ends");
    }
}

fn t7310_links_leave_dots_separate_and_flag_both_sides_of_a_split() {
    let mut a = TrackApi::new(-73.985, 40.758, true);
    a.set_cash(1e9);
    let (_, x) = rail(&mut a, 2, 1000.0, 0.0, true);
    let (_, y) = rail(&mut a, 2, 1000.0, 400.0, true);
    let (p, q) = (x[1], y[1]);
    same(&mut a, "constructed");
    assert_eq!(a.link_stations(p, q), 0, "{}", a.issues());
    same(&mut a, "linked");
    assert_eq!(a.kept.groups[&q], [p, q]);
    a.take_flag_changes();
    assert_eq!(a.unlink_stations(p, q), 0);
    same(&mut a, "unlinked");
    let flags = a.peek_flag_nodes();
    assert!(flags.contains(&p) && flags.contains(&q));
    assert_eq!(a.kept.groups[&q], [q; 2]);
}

fn group_route(a: &mut TrackApi, y: f64) -> u32 {
    let ends = [0.0, 0.0, 0.0, y, 0.0, 0.0, 0.0, 4000.0, y, 0.0];
    assert_eq!(a.add_route(&ends, &[], 2, false), 0, "{}", a.issues());
    a.w.net.node_ports[a.route_end() as usize].ends()[0] >> 1
}

fn group_station(a: &mut TrackApi, e: u32, x: f64, y: f64) -> u32 {
    assert_eq!(a.add_station(2, e, x, y, 200, "S".into()), 0, "{}", a.issues());
    a.last_stations()[0]
}

fn t7310_distance_chain_and_edits() {
    let mut a = TrackApi::new(0.0, 0.0, true);
    a.set_cash(1e9);
    let e = group_route(&mut a, 0.0);
    let f = group_route(&mut a, 90.0);
    let p = group_station(&mut a, e, 500.0, 0.0);
    same(&mut a, "placed");
    let q = group_station(&mut a, e, 730.0, 0.0);
    let r = group_station(&mut a, e, 990.0, 0.0);
    let s = group_station(&mut a, f, 500.0, 90.0);
    same(&mut a, "chain");
    assert_eq!(a.kept.groups[&q], [p; 2], "30 m end gap");
    assert_eq!(a.kept.groups[&s], [p; 2], "90 m between centres");
    assert_eq!(a.kept.groups[&r], [r; 2], "60 m end gap");
    assert_eq!(a.move_node(r, 960.0, 0.0), 0, "{}", a.issues());
    same(&mut a, "moved");
    assert_eq!(a.kept.groups[&r], [p; 2]);
    assert_eq!(a.separate(p, q, &[p, q]), 0);
    same(&mut a, "separate");
    assert_eq!(a.kept.groups[&r], [q; 2]);
    assert_eq!(a.undo(), 0);
    same(&mut a, "undo");
    assert_eq!(a.kept.groups[&r], [p; 2]);
    assert_eq!(a.redo(), 0);
    same(&mut a, "redo");
    assert_eq!(a.remove_station(q), 0, "{}", a.issues());
    same(&mut a, "removed");
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    same(&mut a, "construct");
}

fn t7310_reshape_and_building() {
    let mut a = TrackApi::new(0.0, 0.0, true);
    a.set_cash(1e9);
    let e = group_route(&mut a, 0.0);
    let f = group_route(&mut a, 120.0);
    let p = group_station(&mut a, e, 1900.0, 0.0);
    let q = group_station(&mut a, f, 2050.0, 120.0);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    same(&mut a, "parallel");
    assert_eq!(a.kept.groups[&q], [q; 2]);
    let hall = |y| [1800.0, -30.0, 2200.0, -30.0, 2200.0, y, 1800.0, y];
    assert_eq!(a.add_building(&hall(150.0), String::new()), 0, "{}", a.issues());
    same(&mut a, "added hall");
    assert_eq!(a.kept.groups[&q], [p, q]);
    let b = a.last_building();
    assert_eq!(a.reshape_building(b, &hall(30.0)), 0);
    same(&mut a, "reshaped hall");
    assert_eq!(a.kept.groups[&q], [q; 2]);
    assert_eq!(a.remove_building(b), 0);
    same(&mut a, "removed hall");
    assert_eq!(a.set_edge_pis(e, &[2000.0, 90.0, 0.0]), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    same(&mut a, "reshaped track");
    assert_eq!(a.kept.groups[&q], [p; 2]);
}

fn t7348_port_bridges_complex_and_names() {
    let mut a = TrackApi::new(0.0, 0.0, true);
    a.set_cash(1e9);
    let e = group_route(&mut a, 0.0);
    let f = group_route(&mut a, 180.0);
    let p = group_station(&mut a, e, 500.0, 0.0);
    let q = group_station(&mut a, f, 500.0, 180.0);
    same(&mut a, "before port");
    assert_eq!(a.kept.groups[&q], [q; 2]);
    a.take_flag_changes();
    assert_eq!(a.add_port(500.0, 90.0, 600.0, 90.0, "Port".into()), 0, "{}", a.issues());
    let port = a.last_port();
    same(&mut a, "port");
    let flags = a.peek_flag_nodes();
    assert!(flags.contains(&p) && flags.contains(&q));
    assert_eq!(a.kept.groups[&q], [p; 2]);
    assert_eq!(a.complex_members(&[p, q]), [p, p, p, q, p, port]);
    a.take_flag_changes();
    assert_eq!(a.remove_station(port), 0, "{}", a.issues());
    same(&mut a, "port removed");
    let flags = a.peek_flag_nodes();
    assert!(flags.contains(&p) && flags.contains(&q));
    assert_eq!(a.kept.groups[&q], [q; 2]);
    assert_eq!(a.complex_members(&[p, q]), [p, p, q, q]);
    a.take_flag_changes();
    assert_eq!(a.undo(), 0);
    same(&mut a, "undo remove port");
    let flags = a.peek_flag_nodes();
    assert!(flags.contains(&p) && flags.contains(&q));
    assert_eq!(a.kept.groups[&q], [p; 2]);
    a.take_flag_changes();
    assert_eq!(a.redo(), 0);
    same(&mut a, "redo remove port");
    let flags = a.peek_flag_nodes();
    assert!(flags.contains(&p) && flags.contains(&q));
    assert_eq!(a.kept.groups[&q], [q; 2]);
}

fn t7310_only_nearby_pairs_tested() {
    use crate::track::scans::take_steps;
    let pairs = || take_steps().iter().filter(|s| s.name == "complex.pairs").map(|s| s.count).sum::<u64>();
    let place = |distant| {
        let mut a = TrackApi::new(0.0, 0.0, true);
        a.set_cash(1e9);
        if distant { rail(&mut a, 24, 1000.0, 10000.0, false); }
        let e = group_route(&mut a, 0.0);
        group_station(&mut a, e, 500.0, 0.0);
        a.kept_now();
        let epoch = a.complex_epoch();
        take_steps();
        group_route(&mut a, 5000.0);
        assert_eq!(a.complex_epoch(), epoch);
        assert_eq!(pairs(), 0);
        group_station(&mut a, e, 730.0, 0.0);
        a.kept_now();
        pairs()
    };
    let local = place(false);
    assert!(local > 0);
    assert_eq!(local, place(true));
}

fn t7310_line_turns_old_junction_platform_into_building() {
    use crate::track::tests::{edge, node, old_station, set_old_station, station};
    let mut a = TrackApi::new(0.0, 0.0, true);
    a.set_cash(1e9);
    a.set_auto_crossovers(false);
    let j = node(&mut a.w, 0.0, 0.0, 0);
    let [w, e, n] = [(-2000.0, 0.0), (2000.0, 0.0), (80.0, 2000.0)].map(|(x, y)| node(&mut a.w, x, y, 0));
    // The lowest edge id breaks ties, first among all three, then between the two the line uses.
    edge(&mut a.w, j, e, &[], 0).unwrap();
    edge(&mut a.w, j, n, &[(80.0, 0.0)], 0).unwrap();
    edge(&mut a.w, j, w, &[], 0).unwrap();
    let other = node(&mut a.w, 300.0, 90.0, 0);
    let end = node(&mut a.w, 2300.0, 90.0, 0);
    edge(&mut a.w, other, end, &[], 0).unwrap();
    for v in [w, n, other] { station(&mut a.w, v, 200); }
    // A station on a junction node can only predate the current placement rules.
    set_old_station(&mut a.w, j, old_station(200, "J", true, 0));
    assert_eq!(a.add_building(&[-30.0, 50.0, 330.0, 50.0, 330.0, 120.0, -30.0, 120.0], String::new()), 0);
    let b = a.last_building();
    assert_eq!(a.building_members(b), vec![other]);
    assert_eq!(a.building_first(b), Some(other));
    let upkeep = a.kept.up_of(other);
    assert!(upkeep > 0.0);
    let line = a.new_line_id();
    assert_eq!(a.set_line_with_trains(line, &[n, w], 6, 4, 2, 0, 0, "NW".into()), 0, "{}", a.issues());
    assert_eq!(a.building_members(b), vec![j, other]);
    assert_eq!(a.building_first(b), Some(j));
    assert_eq!(a.kept.up_of(other), upkeep / 2.0);
    assert_eq!(a.kept.up_of(j), upkeep / 2.0);
    same(&mut a, "line past junction");
}

fn t7335_cut_drawn_join() {
    assert_eq!(crate::track::complexes::PLATFORM_GAP_M, 50.0);
    let mut a = TrackApi::new(0.0, 0.0, true);
    a.set_cash(1e9);
    let [p, q, r] = [0.0, 40.0, 80.0].map(|y| {
        let e = group_route(&mut a, y);
        group_station(&mut a, e, 500.0, y)
    });
    assert_eq!(a.remove_join(p, q, &[q, p, q, r]), 0);
    assert_eq!(a.station_apart(), vec![p, q, p, r]);
    assert_eq!(a.undo(), 0);
    assert_eq!(a.link_stations(p, r), 0);
    assert_eq!(a.remove_join(p, q, &[p, q, q, r]), 0);
    assert_eq!(a.station_apart(), vec![p, q], "another path remains");
    assert_eq!(a.remove_join(p, r, &[q, r]), 0);
    assert!(a.station_links().is_empty());
    assert_eq!(a.station_apart(), vec![p, q, p, r]);
}

fn t8362_price_questions() {
    use crate::track::scans::{self, Scan};
    use crate::track::wasm::test_util::{at_node, draw_xo, edge_at, ends, free, scenes::piece_near};

    fn ask<T>(a: &mut TrackApi, tag: &str, question: impl FnOnce(&mut TrackApi) -> T) -> (T, u64) {
        a.kept_now();
        scans::take();
        scans::take_steps();
        let answer = question(a);
        assert_eq!(scans::take()[Scan::TotalCost as usize], 0, "{tag}");
        let nodes = scans::take_steps().iter().filter(|s| s.name == "kept.nodes").map(|s| s.count).sum();
        same(a, tag);
        (answer, nodes)
    }

    let mut a = TrackApi::new(-73.985, 40.758, true);
    a.set_cash(1e6);
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(2000.0, 0.0)), &[], 2, false), 0);
    let joint = a.route_end();
    assert_eq!(a.add_route(&ends(at_node(&a, joint), free(4000.0, 0.0)), &[], 2, false), 0);
    let hover = |a: &mut TrackApi| {
        assert_eq!(a.preview_station(1, joint, 2000.0, 0.0, 120), 0, "{}", a.issues());
        a.station_cost().to_bits()
    };
    let near = ask(&mut a, "joint", hover);
    assert!(near.1 > 0);
    let (line, far) = rail(&mut a, 10, 2000.0, 8000.0, true);
    let far_hover = ask(&mut a, "joint with distant stations", hover);
    assert_eq!(far_hover.1, near.1);
    assert_eq!(ask(&mut a, "same joint again", hover), far_hover);
    let open = ends(free(0.0, 4000.0), free(300.0, 4000.0));
    assert_eq!(ask(&mut a, "open ground", |a| a.preview_free_station(&open, 4, 120)).0, 0);
    assert_ne!(ask(&mut a, "occupied station", |a| a.preview_station(1, far[1], 2000.0, 8000.0, 120)).0, 0);
    let piece = edge_at(&a, 1000.0);
    assert!(ask(&mut a, "add track", |a| a.preview_add_track(&[piece], 1)).0[0] > 0.0);
    let xo = draw_xo(&mut a, 620.0, -2.0, 700.0, 2.0);
    assert_eq!(ask(&mut a, "add track to crossover", |a| a.preview_add_track(&[xo], 0)).0[0], -1.0);

    let p = a.w.net.node_platforms(far[1]).next().unwrap().0 .0;
    assert_eq!(a.set_platform_edges(far[1], p, 0.0, 1, 1), 0);
    assert_eq!(a.add_route(&ends(free(0.0, 12000.0), free(2000.0, 12000.0)), &[], 2, false), 0);
    let moved = piece_near(&a, 1000.0, 12000.0);
    assert_eq!(a.construct(&[moved], &[]), 0);
    assert_eq!(a.set_edge_pis(moved, &[1000.0, 12200.0, 0.0]), 0, "{}", a.issues());
    assert!(a.has_move_plan());
    let drawing = ends(free(0.0, 14000.0), free(2000.0, 14000.0));
    let expected = a.preview_route(&drawing, &[], 2, false);
    assert_eq!(expected[0], 1.0, "{}", a.issues());
    let before = a.save();
    let click = a.dry_click(line, false, super::click_path::Adds::Nothing, |api| {
        assert_eq!(api.set_line_cars(line, 3), 0);
        api.take_back();
        0
    });
    assert_eq!(click.code, 0);
    assert_eq!(a.preview_route(&drawing, &[], 2, false), expected);
    assert_eq!(a.save(), before);
    same(&mut a, "planned drawing after a hover took back its trial");
    let quote = ask(&mut a, "move, held side and crossover", TrackApi::blueprint_quote).0;
    let again = ask(&mut a, "same quote", TrackApi::blueprint_quote).0;
    assert_eq!(quote.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), again.into_iter().map(f64::to_bits).collect::<Vec<_>>());
    let price: f64 = quote[1..].chunks_exact(7).map(|r| r[6]).sum();
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert!((price - a.last_charge()).abs() < 1e-8);
    same(&mut a, "constructed");

    let mut a = super::passloop_tests::single_run(false, true).0;
    let e = piece_near(&a, 2500.0, 0.0);
    assert_eq!(ask(&mut a, "beside passing loop", |a| a.preview_station(2, e, 2500.0, 0.0, 200)).0, 0);

    let (mut a, st, e, pieces) = super::offset_tests::connector_scene(super::stations::TEMPLATE_ISLAND, 2, None);
    assert_eq!(a.construct(&[e, pieces[0]], &[]), 0);
    assert_eq!(a.set_station_props(st, 280, "S".into()), 0);
    assert!(a.w.net.fully_held(st));
    a.kept_now();
    assert_eq!(a.add_route(&open, &[], 2, false), 0);
    assert!(ask(&mut a, "unbuilt held island after distant track", TrackApi::blueprint_quote).0.len() > 1);
    mixed_prices();
}

fn mixed_prices() {
    use super::stroke_direct_tests::next;
    use crate::track::wasm::test_util::{ends, free};
    let mut seed = 8362;
    let mut a = TrackApi::new(-73.985, 40.758, true);
    a.set_cash(1e6);
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(6000.0, 0.0)), &[], 2, false), 0);
    let e = a.route_pieces[0];
    assert_eq!(a.construct_all(), 0);
    let mut succeeded = 0;
    for step in 0..200 {
        let x = 500.0 + next(&mut seed, 6) as f64 * 1000.0;
        let len = [120, 200, 280][next(&mut seed, 3) as usize];
        let st = (0..a.w.net.node_count() as u32).find(|&n| a.w.net.is_station(n) && (a.w.net.node_x[n as usize] - x).abs() < 1.0);
        let column = step as f64 * 30.0;
        let track = ends(free(column, 1000.0), free(column, 3000.0));
        let edited = match (next(&mut seed, 12), st) {
            (1, _) => { a.preview_station(2, e, x, 0.0, len); false }
            (2, _) => a.add_route(&track, &[], 2, false) == 0,
            (3, _) => { a.preview_route(&track, &[], 2, false); false }
            (4, _) => a.undo() == 0,
            (5, _) => { a.blueprint_quote(); false }
            (6, _) => {
                assert_ne!(a.add_route(&ends(free(x, 0.0), free(x, 0.0)), &[], 2, false), 0);
                false
            }
            (8, _) if a.can_redo() => a.redo() == 0,
            (_, None) => a.add_station(2, e, x, 0.0, len, "S".into()) == 0,
            (7, Some(n)) => a.remove_station(n) == 0,
            (_, Some(n)) if a.w.net.platform_len(n) != len => a.set_station_props(n, len, "S".into()) == 0,
            (_, Some(n)) => a.remove_station(n) == 0,
        };
        succeeded += usize::from(edited);
        same(&mut a, &format!("seed 8362 step {step}"));
        // In tests trial_tally compares both sums bit for bit with a fresh pass.
        a.with_trial_reader(|w, reader| w.net.trial_tally(None, false, Some(reader.unwrap())));
    }
    eprintln!("{succeeded} successful edits in 200 steps");
    assert!(succeeded >= 130, "only {succeeded} successful edits in 200 steps");
}

/// T-7738: paid edits price from the kept figures with no whole-network cost sum; an edit refused
/// for money leaves `kept_check` empty and `costs()` unchanged, as do later undo and redo;
/// platform side and blueprint level edits charge what they did.
fn t7738_kept_pricing_and_money_refusal() {
    use crate::track::scans::{self, Scan};
    let mut a = TrackApi::new(-73.985, 40.758, true);
    a.set_cash(1e6);
    let (_la, sa) = rail(&mut a, 6, 2000.0, 0.0, true);
    let (lb, sb) = rail(&mut a, 4, 2000.0, 3000.0, false);
    same(&mut a, "t7738 setup");

    // Paid edit uses no whole-network cost sum.
    let _ = scans::take();
    assert_eq!(a.set_station_upgrade(&[sa[1]], upgrades::WAITING_ROOM, true), 0, "{}", a.issues());
    assert_eq!(scans::take()[Scan::TotalCost as usize], 0, "paid upgrade uses kept figures");
    assert!(a.last_charge() > 0.0, "upgrade charges");
    same(&mut a, "t7738 paid upgrade");

    // Platform side change on a constructed station (held until Construct) and on a blueprint station.
    let p_built = a.w.net.node_platforms(sa[1]).next().unwrap().0 .0;
    let _ = scans::take();
    assert_eq!(a.set_platform_edges(sa[1], p_built, 0.0, 1, 1), 0, "{}", a.issues());
    assert_eq!(scans::take()[Scan::TotalCost as usize], 0, "held platform sides uses kept figures");
    assert_eq!(a.last_charge(), 0.0, "held platform sides is uncharged until Construct");
    same(&mut a, "t7738 held platform sides");

    let p_bp = a.w.net.node_platforms(sb[1]).next().unwrap().0 .0;
    let _ = scans::take();
    assert_eq!(a.set_platform_edges(sb[1], p_bp, 0.0, 1, 1), 0, "{}", a.issues());
    assert_eq!(scans::take()[Scan::TotalCost as usize], 0, "blueprint platform sides uses kept figures");
    assert_eq!(a.last_charge(), 0.0, "blueprint platform sides is free");
    same(&mut a, "t7738 blueprint platform sides");

    // Blueprint level change on a plain blueprint piece laid at level 0, moved to level -1.
    let bp_before = a.w.net.edge_count() as u32;
    assert_eq!(a.add_route(&[0.0, 0.0, 0.0, 5000.0, 0.0, 0.0, 0.0, 2000.0, 5000.0, 0.0], &[], 2, false), 0, "{}", a.issues());
    let bp_e = (bp_before..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e)).unwrap();
    let _ = scans::take();
    assert_eq!(a.set_edges_level(&[bp_e], -1.0), 0, "{}", a.issues());
    assert_eq!(scans::take()[Scan::TotalCost as usize], 0, "blueprint level uses kept figures");
    assert_eq!(a.last_charge(), 0.0, "blueprint level is free");
    same(&mut a, "t7738 blueprint level");

    // Money refusal leaves kept_check empty and costs() unchanged, and so do later undo and redo.
    let costs_before = a.costs();
    let cash_before = a.cash();
    a.set_cash(0.0);
    let _ = scans::take();
    assert_ne!(a.construct_line(lb), 0, "construct_line with 0 cash must be refused");
    assert!(a.money_short.is_some(), "refused for money");
    assert_eq!(scans::take()[Scan::TotalCost as usize], 0, "refused construct uses kept figures");
    assert_eq!(a.costs(), costs_before, "costs() unchanged after money refusal");
    same(&mut a, "t7738 after money refusal");

    a.set_cash(cash_before);
    assert_eq!(a.undo(), 0);
    same(&mut a, "t7738 undo after money refusal");
    assert_eq!(a.redo(), 0);
    assert_eq!(a.costs(), costs_before, "costs() restored after redo");
    same(&mut a, "t7738 redo after money refusal");

    // Constructing the planned line now succeeds with no whole-network cost sum.
    let _ = scans::take();
    assert_eq!(a.construct_line(lb), 0, "{}", a.issues());
    assert_eq!(scans::take()[Scan::TotalCost as usize], 0, "construct_line uses kept figures");
    assert!(a.last_charge() > 0.0, "construct_line charges");
    same(&mut a, "t7738 construct after refusal");
}

use super::*;

// docs/ui-panels.md "Save update card"
#[test]
fn t7493_a_load_reports_longer_routes_and_big_train_losses() {
    let len = |out, back| LineNote { len: [out, back], ..Default::default() };
    let longer = |was: [Option<f64>; 2], now: [Option<f64>; 2]| len(was[0], was[1]).longer(&len(now[0], now[1]));
    assert!(!longer([Some(1000.0); 2], [Some(1050.0); 2]), "exactly 5%");
    assert!(longer([Some(1000.0); 2], [Some(1051.0), Some(1000.0)]));
    assert!(longer([Some(1000.0); 2], [Some(1000.0), Some(1051.0)]), "the return alone");
    assert!(!longer([Some(1000.0), None], [Some(1000.0), Some(2000.0)]), "the save had no return to compare");

    let rows = |rows: &[(u32, f32)]| LineNote { rows: rows.to_vec(), ..Default::default() };
    let lost = |was, now| rows(&[(2, 1.0), was]).lost_trains(&rows(&[(2, 1.0), now]));
    assert!(lost((4, 12.0), (1, 3.0)));
    assert!(!lost((3, 12.0), (1, 4.0)), "only 2 lost");
    assert!(!lost((10, 12.0), (5, 6.0)), "exactly half");
    assert!(!lost((10, 12.0), (4, 12.0)), "the same service with fewer trains");
}

// docs/ui-panels.md "Save update card": 0.4 ran back along its way out (C19 L19) unless a one-way piece or stop, or a way out
// against its track, sent it another way, whose length the save doesn't hold (S23 L15).
#[test]
fn t7558_a_missing_return_counts_as_the_way_out_run_back() {
    use crate::track::{net::{entry, path_key, with_part}, wasm::test_util::{api_rich, scenes}};
    // (tracks, the side a one-way stop at Mid is served from, whether the way out runs against its track)
    for (what, tracks, one, against, ran_back) in [
        ("two-way track", 2, None, false, true),
        ("a one-way stop on the way out", 2, Some(0), false, true),
        ("a one-way stop off the way out", 2, Some(1), false, false),
        ("against its track", 2, None, true, false),
        ("one-way track", 1, None, false, false),
    ] {
        let mut a = api_rich();
        a.set_route_ways(if tracks == 1 { &[1] } else { &[] });
        let scenes::Straight { mut a, stations } = scenes::straight_on(a, tracks, 4000.0, &[(500.0, "West"), (2000.0, "Mid"), (3500.0, "East")]);
        let mid = stations[1];
        let (piece, cut) = a.w.net.cut_at(mid).unwrap();
        assert_eq!(a.w.net.one_way_piece(piece), tracks == 1);
        // A line as a 0.4 save holds it: its stops, a straight way out and its one-way stops.
        let l = a.w.net.alloc_line();
        let i = l as usize;
        let mut line = crate::track::tests::line_data(&a.w, &[], l, None);
        let mut net = std::mem::replace(&mut a.w.net, Network::new(0.0, 0.0, true));
        let outward = entry(piece, path_key(net.entry_for(piece, against as u32)), 0);
        line.path = vec![with_part(outward, cut), with_part(outward, cut + 1)];
        line.stops = stations;
        net.set_line(l, Some(line)).unwrap();
        net.load_table.lines.resize_with(i + 1, Default::default);
        net.load_table.lines[i].ones.extend(one.map(|side| (mid, side)));
        net.line_back[i] = None;
        net.set_line_runs(i as u32, [vec![], vec![]]);
        net.cycle_lenient = true;
        // With no partner track, the load can't fill the return from the way out.
        for track in net.edge_recs[piece as usize].recs_mut() {
            track.partner = None;
        }
        let was = &TrackWorld::opened(net, false).load_lines.take().unwrap()[i];
        assert!(was.len[0].is_some(), "{what}");
        assert_eq!(was.len[1], was.len[0].filter(|_| ran_back), "{what}");
    }
}

#[test]
fn restoring_a_stop_edit_skips_construction_pricing() {
    use crate::track::{overtake::tests::shinkansen, scans};
    let (mut w, _, id, _) = shinkansen();
    let state = |w: &TrackWorld| {
        let mut rates = w.line_rates_all();
        // T-6816 tracks departure phases that can move independently of pricing on undo.
        for line in rates.iter_mut().flatten() {
            line.phases = Default::default();
        }
        (w.net.line_data(id).unwrap(), rates, w.undo.len())
    };
    let before = state(&w);
    let mut line = before.0.clone();
    line.stops.remove(2);
    let op = Op::Line { id, data: Some(line) };
    let tallies = || scans::take()[scans::Scan::TotalCost as usize];
    tallies();
    let full = |w: &TrackWorld| (state(w), w.line_rates_all(), w.svc.spans.clone(), w.redo.len());
    let initial = full(&w);
    let next = |w: &mut TrackWorld| {
        let r = w.apply(op.clone()).unwrap();
        (full(w), r.charge)
    };
    let expected = next(&mut shinkansen().0);
    for looks in 0.. {
        let mut trial = shinkansen().0;
        scans::take_steps();
        trial.net.hover.begin_question();
        let result = crate::track::hover::with_looks(looks, || trial.trial_with(op.clone(), |_| ()));
        let steps = scans::take_steps();
        if !trial.net.hover.end_question() {
            assert!(result.is_ok() && looks > 2);
            break;
        }
        assert!(result.is_err());
        if looks == 2 {
            assert!(steps.iter().all(|s| s.name != "tw.services_begin"), "{steps:?}");
        }
        assert_eq!(full(&trial), initial, "after {looks} looks");
        assert_eq!(next(&mut trial), expected, "next edit after {looks} looks");
    }
    tallies();
    let (quote, stops) = w.trial_with(op.clone(), |w| w.net.line_data(id).unwrap().stops).unwrap();
    assert_eq!(tallies(), 2, "only the forward quote");
    assert!(quote.cost_before > 0.0);
    assert_eq!(state(&w), before);
    assert!(!w.can_redo());

    w.apply(op).unwrap();
    let after = state(&w);
    assert_eq!(after.0.stops, stops);
    assert_ne!(stops, before.0.stops);
    tallies();
    w.undo().unwrap().unwrap();
    assert_eq!(tallies(), 0);
    assert_eq!(state(&w), before);
    w.redo().unwrap().unwrap();
    assert_eq!(tallies(), 0);
    assert_eq!(state(&w), after);
    assert!(!w.can_redo());
}

#[test]
fn t6723_nearly_full_trunk_settles_in_few_rounds() {
    use crate::track::wasm::test_util::scenes;
    let mut y = scenes::y_junction();
    let a = &mut y.a;
    assert_eq!(a.set_train_counts(y.main_line, 3, 1, 1), 0);
    assert_eq!(a.set_auto_headway(y.branch_line, 585, 1200, 1200), 0);
    a.settle_owed();
    assert_eq!(a.add_station_as(3, y.main_piece, 4100.0, 0.0, 120, "Middle".into(), scenes::TEMPLATE_SIDE, 2, 4100.0, 0.0), 0);
    a.settle_owed();
    assert_eq!(a.construct_all(), 0);
    a.settle_owed();
    assert_eq!(a.stop_passed(y.main_line, scenes::station_named(a, "Middle")), 0);
    a.settle_owed();

    let lines = [y.main_line as usize, y.branch_line as usize];
    let worst = a.w.svc.cap.bottlenecks(a.w.net.line_count());
    let [(rho, trunk), (_, branch)] = lines.map(|l| worst[l][HIGH]);
    assert_eq!(trunk, branch);
    assert!((0.99..FULL_RHO).contains(&rho), "shared load {rho}");

    // (the bound guards against a small headway change that crawls, not the choice of probe)
    SETTLE_UPDATES.set(0);
    for headway in [580, 575, 570, 565] {
        assert_eq!(a.set_auto_headway(y.branch_line, headway, 1200, 1200), 0);
        a.settle_owed();
        for l in lines {
            for lev in a.w.net.slots() {
                let trip = a.w.svc.lines[l].round_trip[lev];
                let used = a.w.net.line_tph[l][lev] as f64 * trip / 3600.0;
                assert!((used - a.w.net.running_trains(l, lev, trip)).abs() < SETTLED, "{headway} s, line {l}, level {lev}, used {used}");
            }
        }
        assert!(a.w.svc.cap.rho.iter().flatten().all(|&r| r <= 1.0), "{headway} s");
    }
    let updates = SETTLE_UPDATES.get();
    assert!(updates <= 28, "{updates} updates");
}

impl TrackWorld {
    pub(crate) fn assert_weekend_fleet(&self, l: usize, day: i64, count: usize) {
        let line = &self.svc.lines[l];
        let start = day as f64 * 86400.0 - line.shift;
        let lat = self.svc.lattice(&self.net, l).unwrap();
        assert_eq!(lat.row_at(start), WEEKEND);
        // Tomorrow's first departures can start before local midnight.
        let windows: Vec<_> = (day..=day + 1).flat_map(|d| lat.stretch_starts(d))
            .map(|(at, lev)| at..at + line.round_trip[lev]).collect();
        let trips = self.svc.line_trips(&self.net, l, start, start + 86400.0);
        assert!(!trips.is_empty());
        let mut transient = 0;
        for second in 0..86400 {
            let t = start + second as f64;
            let active = trips.iter().filter(|x| x.draw <= t && t < x.end).count();
            if active > count {
                assert!(windows.iter().any(|w| w.contains(&t)),
                    "line {l} has {active} trips at second {second}, fleet {count}, start {start}, windows {windows:?}");
                transient += 1;
            }
        }
        eprintln!("line {l}: {transient} seconds above fleet within one round trip of a stretch start");
        for lev in 0..SLOTS {
            let rate = self.net.line_tph_on(l, WEEKEND, lev) as f64;
            let fleet = rate * line.round_trip[lev] / 3600.0;
            assert!(fleet <= count as f64 + 1e-4, "line {l} slot {lev} needs {fleet} trains for {count}");
        }
    }
}

mod settle_repeat_tests {
    use super::{repeat_period, CYCLE_MAX};
    use std::collections::VecDeque;

    /// T-4194: a circle that comes back every 5 rounds is caught (the window was 4 rounds once).
    #[test]
    fn a_circle_of_period_five_is_seen() {
        assert!(CYCLE_MAX >= 5);
        let mut seen: VecDeque<u32> = VecDeque::new();
        let mut found = None;
        for round in 0..40usize {
            let state = (round % 5) as u32;
            if let Some(p) = repeat_period(&seen, &state) { found = Some((round, p)); break; }
            if seen.len() == CYCLE_MAX { seen.pop_front(); }
            seen.push_back(state);
        }
        assert_eq!(found, Some((5, 5)));
        // the old window of 4 never sees it
        let mut old: VecDeque<u32> = VecDeque::new();
        for round in 0..40usize {
            let state = (round % 5) as u32;
            assert_eq!(repeat_period(&old, &state), None);
            if old.len() == 4 { old.pop_front(); }
            old.push_back(state);
        }
    }

    /// the nearest repeat wins when a state has come round at several distances
    #[test]
    fn the_nearest_repeat_is_the_period() {
        let seen: VecDeque<u32> = [7, 1, 7, 2, 3].into_iter().collect();
        assert_eq!(repeat_period(&seen, &7), Some(3));
        assert_eq!(repeat_period(&seen, &9), None);
    }
}

/// T-4239: a local whose round trip steps as its rate passes a threshold (its waits at the passing
/// stations) has no rate its fleet fits: the settle circled with its express for 35 rounds, to land
/// where the 80-round cap would.
mod circle_tests {
    use super::*;
    use crate::track::overtake::tests::{set_passing, shinkansen};

    /// The world, its local and its express.
    fn weekend_express() -> (TrackWorld, u32, u32) {
        let (mut w, _, local, express) = shinkansen();
        for (id, count) in [(local, 10), (express, 12)] {
            w.apply(Op::AutoTrains { id, auto: None, trains: Some([count; 3]) }).unwrap();
        }
        w.apply(Op::Weekend { id: local, weekend: Weekend { share: 50, ..Weekend::default() } }).unwrap();
        (w, local, express)
    }

    /// T-7517: a split and a join only renumber the lines through them; a line the same edit changes is rerouted.
    #[test]
    fn a_renumbered_line_is_not_rerouted() {
        let (mut w, local, express) = weekend_express();
        let edge = w.net.line_path(express).iter().map(|&p| crate::track::net::path_edge(p)).max_by(|&a, &b| w.net.edge_len[a as usize].total_cmp(&w.net.edge_len[b as usize])).unwrap();
        let s = w.net.edge_len[edge as usize] / 2.0;
        let (_, new_edge, split) = w.net.split_op(edge, s);
        let mut cut = weekend_express().0;
        let two_way = cut.net.alloc_line();
        let mut data = cut.net.line_data(express).unwrap();
        let path = cut.net.return_path(&data.stops, &data.path, data.back.as_ref().map(|b| b.path.as_slice()));
        data.back = Some(crate::track::net::RoutedBack { path });
        cut.apply(Op::Line { id: two_way, data: Some(data) }).unwrap();
        // (applied raw to read what it marks, so left underived; the split below is checked as an edit)
        cut.allow_invariant_breaks();
        cut.net.touch.route_lines.clear();
        cut.net.touch.backs.clear();
        cut.net.touch.built_edges.clear();
        cut.apply_raw(split.clone()).unwrap();
        assert_eq!(cut.net.touch.built_edges, [0; 0], "a cut alone changes no track");
        assert_eq!(cut.net.touch.route_lines, [0; 0]);
        assert!(cut.net.back_path(two_way).unwrap().iter().any(|&p| crate::track::net::path_edge(p) == new_edge));
        assert!(cut.net.touch.backs.is_empty());
        w.apply(split.clone()).unwrap();
        assert!(w.net.line_path(express).iter().any(|&p| crate::track::net::path_edge(p) == new_edge));
        let (mut ops, _) = w.unjoin_near(edge, s - 1.0, 2.0).expect("the halves join");
        let mut slower = crate::track::world::ops::last_line(&ops, local).cloned().flatten().expect("the join carries both lines");
        slower.limit = 100;
        ops.push(Op::Line { id: local, data: Some(slower) });
        w.allow_invariant_breaks();
        w.net.touch.route_lines.clear();
        w.net.touch.built_edges.clear();
        w.apply_raw(Op::Batch(ops)).unwrap();
        assert!(!w.net.edge_ok(new_edge));
        assert_eq!(w.net.touch.route_lines, [local]);
        assert!(w.net.edge_built[edge as usize] && !w.net.touch.built_edges.contains(&edge), "a join alone changes no track");

        let limit = |w: &TrackWorld, id: u32| Op::Edge { id, data: w.net.edge_data(id).map(|d| crate::track::net::EdgeData { limit: 100, ..d }) };
        let mut limited = weekend_express().0;
        limited.allow_invariant_breaks();
        limited.net.touch.built_edges.clear();
        limited.apply_raw(Op::Batch(vec![limit(&limited, edge), split.clone()])).unwrap();
        assert_eq!(limited.net.touch.built_edges, [edge, new_edge], "a piece changed before it is cut in the same edit");

        let mut limited = weekend_express().0;
        limited.apply(split).unwrap();
        limited.allow_invariant_breaks();
        limited.net.touch.built_edges.clear();
        for id in [edge, new_edge] {
            limited.apply_raw(limit(&limited, id)).unwrap();
        }
        let (ops, _) = limited.unjoin_near(edge, s - 1.0, 2.0).expect("the halves join");
        limited.apply_raw(Op::Batch(ops)).unwrap();
        assert!(limited.net.touch.built_edges.contains(&edge), "a part changed in the same edit");
    }

    fn old_manual_weekend(neighbor: bool) {
        let (mut w, local, express) = weekend_express();
        let l = express as usize;
        for _ in 0..2 {
            w.apply(Op::AutoTrains { id: express, auto: Some([900; 3]), trains: Some([12; 3]) }).unwrap();
        }
        let weekdays = w.net.line_tph.clone();
        w.net.end_k_old = true;
        w.net.line_weekend[l] = Weekend { counts: Some([1; 3]), headways: [if neighbor { 1200 } else { 900 }; 3], ..Weekend::default() };
        w.net.line_tph_rest[l] = w.svc.lines[l].round_trip.map(|t| (3600.0 / t) as f32);
        if neighbor {
            w.net.held_rest_old.insert(local);
            w.settle_weekend_for(&[local]);
            assert_eq!(w.net.line_weekend[l].counts, Some([1; 3]), "a neighbor's repair precedes end waits");
        } else {
            w.net.line_weekend[local as usize] = Weekend::default();
            w.weekend_as_saved = true;
            w.settle_weekend(false);
            assert!(w.net.rest_solved, "matching headways still have distinct saved weekend rates");
        }
        assert_eq!(w.net.line_tph, weekdays);
    }

    #[test]
    fn a_stale_saved_weekend_rate_is_settled_at_load_t8484() {
        use crate::track::save::{decode, encode};
        old_manual_weekend(true);
        old_manual_weekend(false);
        let reload = |w: &TrackWorld| TrackWorld::new(decode(&encode(&w.net)).unwrap());
        let (mut w, local, express) = weekend_express();
        w.apply(Op::AutoTrains { id: express, auto: None, trains: Some([16; 3]) }).unwrap();
        let back = reload(&w);
        assert!(back.svc_rest.is_none());
        assert!(back.stale_weekend_lines().is_empty());
        for (saved, loaded) in w.net.line_tph_rest.iter().zip(&back.net.line_tph_rest) {
            for lev in w.net.slots() {
                assert_eq!(saved[lev].to_bits(), loaded[lev].to_bits());
            }
        }
        let l = express as usize;
        for rate in &mut w.net.line_tph_rest[l] { *rate *= 2.0; }
        // the local shares the track the express now overfills
        assert_eq!(w.stale_weekend_lines(), [local, express]);
        let back = reload(&w);
        back.assert_weekend_fleet(l, back.svc.ref_day_row(l, WEEKEND), 16);
        assert!(reload(&back).svc_rest.is_none(), "a repaired save settles only once");
        // a headway line whose weekends run a count set by hand, off full track, its saved rate worked out on a
        // longer round trip: checked by its trains
        let (mut w, _, express) = weekend_express();
        w.apply(Op::AutoTrains { id: express, auto: Some([900; 3]), trains: Some([12; 3]) }).unwrap();
        w.apply(Op::Weekend { id: express, weekend: Weekend { counts: Some([3; 3]), ..Weekend::default() } }).unwrap();
        assert!(w.stale_weekend_lines().is_empty());
        for rate in &mut w.net.line_tph_rest[l] { *rate *= 0.6; }
        assert_eq!(w.stale_weekend_lines(), [express]);
        let back = reload(&w);
        back.assert_weekend_fleet(l, back.svc.ref_day_row(l, WEEKEND), 3);
        assert!(reload(&back).svc_rest.is_none(), "a repaired save settles only once");
        // in a save from before `END_GAPS_LEVEL`, a weekend headway set by hand that runs slower is mended after its end waits
        let (mut w, _, express) = weekend_express();
        for _ in 0..2 {
            w.apply(Op::AutoTrains { id: express, auto: Some([900; 3]), trains: Some([12; 3]) }).unwrap();
        }
        w.apply(Op::Weekend { id: express, weekend: Weekend { counts: Some([12; 3]), headways: [1200; 3], ..Weekend::default() } }).unwrap();
        w.net.line_weekend[l].counts = Some([1; 3]);
        w.net.line_tph_rest[l] = w.svc.lines[l].round_trip.map(|t| (3600.0 / t) as f32);
        let mut old = decode(&encode(&w.net)).unwrap();
        old.end_k_old = true;
        let back = TrackWorld::new(old);
        for lev in back.net.slots() {
            let run_s = 3600.0 / back.net.line_tph_rest[l][lev] as f64;
            assert!((run_s - 1200.0).abs() <= 0.005 * 1200.0, "every {run_s} s on weekends in slot {lev}");
        }
        assert!(back.stale_weekend_lines().is_empty());
    }

    #[test]
    fn saved_weekend_holds_and_swings_load_without_a_weekend_settle() {
        use crate::track::save::{decode, encode};
        let (mut w, local, express) = weekend_express();
        let l = express as usize;
        let trip = w.svc.lines[l].round_trip;
        // A cycle stopped outside the swing bounds with a different end wait.
        let held = (13.0 * 3600.0 / trip[HIGH]) as f32;
        w.net.line_tph_rest[l][HIGH] = held;
        w.net.settle_kept_rest.push((express, HIGH, held.to_bits(), (trip[HIGH] + 1.0).to_bits(), 12));
        w.net.line_tph_rest[l][MEDIUM] = (12.2 * 3600.0 / trip[MEDIUM]) as f32;
        let back = TrackWorld::new(decode(&encode(&w.net)).unwrap());
        assert!(back.svc_rest.is_none(), "a valid save leaves the weekend service unbuilt");
        assert_eq!(back.net.settle_kept_rest, w.net.settle_kept_rest);
        for lev in w.net.slots() {
            assert_eq!(back.net.line_tph_rest[l][lev].to_bits(), w.net.line_tph_rest[l][lev].to_bits());
        }
        w.net.line_tph_rest[l][HIGH] *= 2.0;
        assert_eq!(w.stale_weekend_lines(), [local, express], "a hold covers only its saved rate");
    }

    #[test]
    fn a_count_line_runs_its_trains_on_weekends() {
        let (w, _, express) = weekend_express();
        let l = express as usize;
        let week = &w.svc.lines[l];
        let rest = &w.service_for(true).lines[l];
        eprintln!("express delays {} / {}, rates {} / {}", week.delay[HIGH], rest.delay[HIGH], w.net.line_tph[l][HIGH], w.net.line_tph_on(l, WEEKEND, HIGH));
        assert!(rest.delay[HIGH] < week.delay[HIGH]);
        w.assert_weekend_fleet(l, w.svc.ref_day_row(l, WEEKEND), 12);
    }

    #[test]
    fn a_local_circling_at_its_passing_waits_settles_where_its_fleet_falls_short() {
        let (mut w, n, local, express) = shinkansen();
        for (id, k) in [(local, 10u32), (express, 12)] {
            w.apply(Op::AutoTrains { id, auto: None, trains: Some([k, k, 0]) }).unwrap();
        }
        let rounds = || SETTLE_UPDATES.with(|c| c.get());
        let r0 = rounds();
        set_passing(&mut w, &n[1..6], true);
        let ran = rounds() - r0;
        let l = local as usize;
        let trip = w.svc.lines[l].round_trip[HIGH];
        let runs = w.net.running_trains(l, HIGH, trip);
        let short = runs - w.net.line_tph[l][HIGH] as f64 * trip / 3600.0;
        let x = express as usize;
        let t = w.svc.lines[x].round_trip[HIGH];
        eprintln!("{ran} settle rounds; local {} tph, round trip {trip:.0} s, {short:.3} of {runs} trains; express {} tph, round trip {t:.0} s", w.net.line_tph[l][HIGH], w.net.line_tph[x][HIGH]);
        assert!(w.net.settle_kept.iter().any(|e| e.0 == local && e.1 == HIGH), "the local is held");
        assert!(short < SWING_NEAR && short > -SWING_SHARE * runs, "the local settles within its circle band: {short}");
        assert!(ran <= 20, "{ran} settle rounds");
        // the express circled with it, and settles within its swing band once the local is held
        let off = w.net.running_trains(x, HIGH, t) - w.net.line_tph[x][HIGH] as f64 * t / 3600.0;
        assert!(off.abs() < SWING_NEAR, "the express settles within its swing band: {off}");
    }

    /// T-4239: a save of a line held on its circle loads with the rates, round trips and trains
    /// it was saved with, the hold included
    #[test]
    fn a_saved_line_held_on_its_circle_loads_as_it_was() {
        let (mut w, n, local, express) = shinkansen();
        for (id, k) in [(local, 10u32), (express, 12)] {
            w.apply(Op::AutoTrains { id, auto: None, trains: Some([k, k, 0]) }).unwrap();
        }
        set_passing(&mut w, &n[1..6], true);
        assert!(w.net.settle_kept.iter().any(|e| e.0 == local && e.1 == HIGH), "the local is held");
        let back = TrackWorld::new(crate::track::save::decode(&crate::track::save::encode(&w.net)).unwrap());
        for l in [local, express] {
            let l = l as usize;
            assert_eq!(back.net.line_trains[l], w.net.line_trains[l], "line {l} trains");
            for lev in w.net.slots() {
                assert_eq!(back.net.line_tph[l][lev].to_bits(), w.net.line_tph[l][lev].to_bits(), "line {l} level {lev} rate");
                assert_eq!(back.svc.lines[l].round_trip[lev].to_bits(), w.svc.lines[l].round_trip[lev].to_bits(), "line {l} level {lev} round trip");
            }
        }
        assert_eq!(back.net.settle_kept, w.net.settle_kept);
    }

    /// T-4239: a line a settle kept off its fleet, given another headway with the same trains, runs
    /// the new headway: what kept it held the old one
    #[test]
    fn a_kept_line_given_another_headway_runs_it() {
        let (mut w, _, local, _) = shinkansen();
        let l = local as usize;
        let trip = w.svc.lines[l].round_trip[HIGH];
        assert_eq!(w.net.line_tph[l][HIGH], 6.0);
        w.net.settle_kept.push((local, HIGH, w.net.line_tph[l][HIGH].to_bits(), trip.to_bits(), w.net.kept_key(l, HIGH)));
        let trains = w.net.line_trains[l];
        let mut auto = w.net.line_auto[l].unwrap();
        auto[0] = 620;
        w.apply(Op::AutoTrains { id: local, auto: Some(auto), trains }).unwrap();
        assert_eq!(w.net.line_trains[l], trains, "the same trains");
        assert!((w.net.line_tph[l][HIGH] - 3600.0 / 620.0).abs() < 1e-3, "{} tph", w.net.line_tph[l][HIGH]);
    }

    /// T-4283: a line a weekend settle kept off its fleet, given another weekend headway with the
    /// same weekend trains, drops its weekend kept entry and runs the new weekend headway
    #[test]
    fn a_kept_weekend_line_given_another_headway_runs_it() {
        let (mut w, _, local, _) = shinkansen();
        let l = local as usize;
        let trains = w.net.line_trains[l].unwrap();
        let auto = w.net.line_auto[l].unwrap();
        w.apply(Op::Weekend { id: local, weekend: Weekend { share: 100, counts: Some(trains), headways: [620, auto[1], auto[2]] } }).unwrap();
        let tph = w.net.line_tph_rest[l][HIGH];
        let trip = w.svc.lines[l].round_trip[HIGH];
        assert!((tph - 3600.0 / 620.0).abs() < 1e-3, "{tph} tph");
        w.net.settle_kept_rest.push((local, HIGH, tph.to_bits(), trip.to_bits(), trains[0]));
        w.apply(Op::Weekend { id: local, weekend: Weekend { share: 100, counts: Some(trains), headways: [640, auto[1], auto[2]] } }).unwrap();
        assert!(!w.net.settle_kept_rest.iter().any(|e| e.0 == local && e.1 == HIGH), "weekend kept entry dropped");
        assert!((w.net.line_tph_rest[l][HIGH] - 3600.0 / 640.0).abs() < 1e-3, "{} tph", w.net.line_tph_rest[l][HIGH]);
        assert_eq!(w.net.line_tph[l][HIGH], 6.0);
    }

    /// T-4297: a row with no slot of its own (midday 12-14, inside the 10-16 period, whose main row is the morning) given
    /// another headway with the same trains: what a settle kept that slot by no longer holds, weekdays and weekends, and the
    /// line runs that slot as a settle without the hold has it.
    #[test]
    fn t4297_a_shared_slots_other_row_given_another_headway_drops_its_hold() {
        let world = || {
            let (mut w, l, _) = crate::track::hours_tests::corridor(5);
            w.apply(Op::Hours { line: None, cuts: [6, 12, 14, 20, 24] }).unwrap();
            let m = w.net.mix(l).unwrap();
            assert!(m.mixed[1] && m.main[1] == 0 && m.w[1][3] > 0.0, "the midday row runs inside slot 1 only, the morning its main row");
            (w, l)
        };
        // the midday row's headway (place 3) on weekdays, or on weekends with the weekday trains
        let midday = |w: &mut TrackWorld, l: usize, h: u32, weekend: bool| {
            let d = w.net.line_data(l as u32).unwrap();
            let op = if weekend {
                Op::Batch(vec![Op::Weekend { id: l as u32, weekend: Weekend { share: 100, counts: d.trains, headways: d.auto.unwrap() } }, Op::Extra { id: l as u32, x: Extra { weekend_counts: d.x.trains, weekend_headways: [h, d.x.auto[1]], ..d.x } }])
            } else {
                Op::Extra { id: l as u32, x: Extra { auto: [h, d.x.auto[1]], ..d.x } }
            };
            w.apply(op).unwrap();
        };
        // weekdays: the edit keeps the trains, which a headway line's settle then sizes to the new headway
        let (mut fresh, l) = world();
        midday(&mut fresh, l, 330, false);
        let (mut w, _) = world();
        let (tph, trip) = (w.net.line_tph[l][1], w.svc.lines[l].round_trip[1]);
        w.net.settle_kept.push((l as u32, 1, tph.to_bits(), trip.to_bits(), w.net.kept_key(l, 1)));
        midday(&mut w, l, 330, false);
        eprintln!("weekdays: slot 1 {tph} tph, then {} (without the hold {})", w.net.line_tph[l][1], fresh.net.line_tph[l][1]);
        assert!(!w.net.settle_kept.iter().any(|e| e.0 == l as u32 && e.1 == 1), "the weekday hold went");
        assert_ne!(fresh.net.line_tph[l][1], tph, "the midday's headway moves slot 1");
        assert_eq!(w.net.line_tph[l][1].to_bits(), fresh.net.line_tph[l][1].to_bits());
        assert_eq!(w.net.trains_of(l), fresh.net.trains_of(l));
        // weekends: a weekend of their own first, then its midday headway again
        let (mut fresh, _) = world();
        midday(&mut fresh, l, 600, true);
        midday(&mut fresh, l, 900, true);
        let (mut w, _) = world();
        midday(&mut w, l, 600, true);
        let (tph, trip) = (w.net.line_tph_rest[l][1], w.svc.lines[l].round_trip[1]);
        // (the key as the weekend settle reads it: its rates in `line_tph`, its trains the weekdays')
        std::mem::swap(&mut w.net.line_tph, &mut w.net.line_tph_rest);
        let key = w.net.kept_key(l, 1);
        std::mem::swap(&mut w.net.line_tph, &mut w.net.line_tph_rest);
        w.net.settle_kept_rest.push((l as u32, 1, tph.to_bits(), trip.to_bits(), key));
        midday(&mut w, l, 900, true);
        eprintln!("weekends: slot 1 {tph} tph, then {} (without the hold {})", w.net.line_tph_rest[l][1], fresh.net.line_tph_rest[l][1]);
        assert!(!w.net.settle_kept_rest.iter().any(|e| e.0 == l as u32 && e.1 == 1), "the weekend hold went");
        assert_ne!(fresh.net.line_tph_rest[l][1], tph, "the weekend midday's headway moves slot 1");
        assert_eq!(w.net.line_tph_rest[l][1].to_bits(), fresh.net.line_tph_rest[l][1].to_bits());
    }

    /// T-4431: an edit's weekend copy shares the overtake plans the weekdays' update just built (one plan, its outcomes
    /// kept by rates), so placing the weekend departures on the weekdays' service finds what the weekend settle worked out
    #[test]
    fn the_weekend_service_shares_the_weekdays_plans() {
        let (mut w, n, _, express) = shinkansen();
        set_passing(&mut w, &n[1..6], true);
        w.apply(Op::Weekend { id: express, weekend: Weekend { share: 50, ..Weekend::default() } }).unwrap();
        assert!(w.svc_rest.is_some(), "a weekend service of its own");
        // passing tracks off at one station: both lines' plans built again
        set_passing(&mut w, &n[3..4], false);
        let plans = |c: &crate::track::capacity::Capacity| -> Vec<std::sync::Arc<crate::track::overtake::Plan>> { (0..c.res.len()).flat_map(|r| c.plans_of(r).iter().cloned()).collect() };
        let (week, rest) = (plans(&w.svc.cap), plans(&w.svc_rest.as_ref().unwrap().cap));
        assert!(!rest.is_empty(), "plans on the weekends");
        for p in &rest {
            let same = week.iter().find(|q| q.same_as(p)).expect("the weekdays have the same plan");
            assert!(std::sync::Arc::ptr_eq(same, p), "one plan for both services");
        }
        // what the weekdays' settle and placing read is a whole build's
        let mut g = crate::track::service::Service::default();
        g.update_all(&w.net);
        assert_eq!(w.svc.cap.canonical(), g.cap.canonical());
    }

    /// T-4431: an edit's weekend copy takes the weekdays' builds of the lines it rebuilt, with their profiles in the slots
    /// whose holds come out the same (a line on track of its own, run alike on weekends); every weekend line is laid as a
    /// build of it would be
    #[test]
    fn the_weekend_service_takes_the_weekdays_rebuilt_lines() {
        use crate::track::tests::{edge, headway_line, node, station, terminals_at_dead_ends};
        let (mut w, n, _, express) = shinkansen();
        set_passing(&mut w, &n[1..6], true);
        let m: Vec<u32> = (0..4).map(|k| node(&mut w, k as f64 * 5_000.0, 50_000.0, 0)).collect();
        for k in 0..3 {
            edge(&mut w, m[k], m[k + 1], &[], 0).unwrap();
        }
        for &x in &m {
            station(&mut w, x, 200);
        }
        terminals_at_dead_ends(&mut w);
        let alone = headway_line(&mut w, &m, [6.0, 3.0, 0.0]);
        // and an express over it, stopping at its ends: not rebuilt by the edit below, held otherwise after it
        let over = headway_line(&mut w, &[m[0], m[3]], [6.0, 3.0, 0.0]);
        w.apply(Op::Weekend { id: express, weekend: Weekend { share: 50, ..Weekend::default() } }).unwrap();
        assert!(w.svc_rest.is_some(), "a weekend service of its own");
        // one edit rebuilding all three: passing tracks off at D, where both trunk lines stop, and on at the other line's
        // second station
        let taken = || crate::track::service::PROFILES_TAKEN.with(|c| c.get());
        let held = |w: &TrackWorld| w.svc.lines[over as usize].runs.clone().map(|r| r.holds);
        let was = held(&w);
        let t0 = taken();
        let mut ops = crate::track::overtake::tests::passing_off(&w, n[3]);
        ops.extend(crate::track::overtake::tests::passing_on(&mut w, &[m[1]]));
        w.apply(Op::Batch(ops)).unwrap();
        let slots = w.net.slots().count() as u32;
        let now = held(&w);
        let moved = (0..2).map(|r| w.net.slots().filter(|&lev| now[r][lev] != was[r][lev]).count() as u32).sum::<u32>();
        let rest = w.svc_rest.as_ref().unwrap();
        eprintln!("{} slot profiles taken from the weekdays; the express held otherwise in {moved}", taken() - t0);
        assert!(moved > 0, "the express over the other line is held otherwise");
        assert!(taken() - t0 >= 2 * slots + moved, "the other line's both runs in each of {slots} slots, the express's {moved}: {}", taken() - t0);
        for l in [alone, over] {
            for r in 0..2 {
                assert_eq!(rest.lines[l as usize].runs[r].prof, w.svc.lines[l as usize].runs[r].prof, "line {l} run {r}");
            }
        }
        for l in 0..w.net.line_count() as u32 {
            if rest.lines.get(l as usize).is_some_and(|ls| ls.ok) {
                assert!(crate::track::service::laid_afresh(&w.net, l, &rest.lines[l as usize]), "line {l} on weekends");
            }
        }
    }
}

/// T-4239: the wider catch on shortfalls, round by round (`Swing::turn`), and its holds
/// (`hold_circles`)
mod swing_tests {
    use super::*;

    /// the round a line's shortfalls (`(round, trains)`, none for a round within `SETTLED`)
    /// first come back to `side` for the wider catch
    fn back_at(short: &[(usize, f64)], near: f64, wide: f64, side: usize) -> Option<usize> {
        let mut sw = Swing::default();
        (0..SETTLE_ROUNDS).find(|&round| sw.turn(short.iter().find(|e| e.0 == round).map_or(0.0, |e| e.1), near, wide) == Some(side))
    }

    /// a swing about the fit of 14 trains, short of it by `a` and over by `b` at first, each
    /// side shrinking by `k` a turn there
    fn swing(a: f64, b: f64, k: f64) -> Vec<(usize, f64)> {
        (0..SETTLE_ROUNDS).map(|r| (r, if r % 2 == 0 { -a } else { b } * k.powi((r / 2) as i32))).collect()
    }

    #[test]
    fn a_swing_that_converges_is_not_held() {
        let s = swing(0.3, 0.25, 0.85);
        assert_eq!(back_at(&s, SWING_NEAR, SWING_SHARE * 14.0, 0), None);
        assert_eq!(back_at(&s, SWING_NEAR, SWING_SHARE * 14.0, 1), None);
    }

    #[test]
    fn a_steady_circle_is_held_on_its_third_return() {
        let s = swing(0.2, 0.2, 1.0);
        assert_eq!(back_at(&s, SWING_NEAR, SWING_SHARE * 14.0, 0), Some(6));
        // wider than the catch: never
        assert_eq!(back_at(&s, SWING_NEAR, 0.2, 0), None);
    }

    /// the load of the community save jwxidghd (Tokyo) on the settle before T-4239 (T-4194's trace)
    #[test]
    fn the_circles_of_a_tokyo_save_are_held() {
        let wide = SWING_SHARE * 14.0;
        // line 16, a local, and line 19, Toyoko Line F Liner: 14 trains each, a circle of period 5
        let l16 = [(0, -0.029138416016822433), (1, 0.13767238641842638), (2, -0.0591691093401856), (3, -0.058514943417209864), (4, 0.13642487968159323), (5, -0.04774635764796287), (6, 0.1191283560058718), (7, -0.06453085224600308)];
        let l19 = [(0, -0.03656131388962791), (1, 0.17039711142815506), (2, -0.08981431755659841), (3, -0.02126123002555147), (4, 0.16225166942267322), (5, -0.10116887156207888), (6, 0.1621730521332001), (7, -0.1052717453564469)];
        assert_eq!(back_at(&l16, SWING_NEAR, wide, 0), Some(7));
        assert_eq!(back_at(&l19, SWING_NEAR, wide, 0), Some(7));
        // line 7, 14 trains, circling with line 198 and never repeating
        let l7 = [(1, 0.0014640157338892124), (2, 0.04007258572628558), (3, -0.011588226628260756), (4, -0.019740295916053086), (5, -0.003236105774320208), (6, 0.022008339341581973), (7, 0.0025542623688163957), (8, -0.05743129737185093), (9, 0.004932342161446002), (10, 0.04546251128869727), (11, 0.07165340778283458), (12, -0.03873270828916198), (13, -0.061135596421451055), (14, 0.015395969046331004), (15, 0.06714894461918419), (16, -0.10622837994728407), (17, 0.07169872852496084), (18, 0.03361923774602893), (19, 0.031286575230014435), (20, -0.0033203874800040722), (21, -0.025899082963684705), (22, 0.027173859730579508), (23, 0.016380441226010234), (24, -0.13580057578977645), (25, 0.045773309792661365), (26, 0.07043510843807432), (27, 0.0866191795252167), (28, 0.030459111128827487), (29, 0.010789906565502605), (30, -0.1232272238980947)];
        assert_eq!(back_at(&l7, SWING_NEAR, wide, 0), Some(30));
        // line 0, 22 trains: short of its fleet less each time, within T-1283's bound, until held
        // on full track with trains to spare
        let l0 = [(0, 0.017467063294340335), (1, 0.012842944666321188), (2, -0.030169990804218116), (3, 0.01842577020852687), (4, 0.006675251658059267), (5, -0.013056160043266374), (6, 0.016134822429485496), (7, -0.008478655816908542), (8, 0.023704356933350823), (9, -0.0015511771042753253), (10, 0.03226904160472088), (11, 0.048813478593753956), (12, 0.009332955940934085), (13, 0.018962253908529902), (14, -0.007263355423244633), (15, 0.01722203854406601), (16, -0.0061977241980528675), (17, 0.019521647598509162), (18, 0.02929297086178906), (19, 0.002389198185458241), (20, 0.02281706315120502), (21, -0.0006079569355996739), (22, 0.019980123459284016), (23, 0.029757487961205698), (24, 0.002861900217933311), (25, 0.02329063114626706), (26, -0.00013188418588327977), (27, 0.020071599207316382), (28, 0.02985831424243557), (29, 0.002964167673834339), (30, 0.023393037963874264)];
        assert_eq!(back_at(&l0, SWING_NEAR, SWING_SHARE * 22.0, 0), None);
    }

    /// lines 0 and 1 share track; line 2 shares none with them
    #[test]
    fn two_lines_circling_each_other_are_held_one_at_a_time() {
        let mates = |j: usize| match j { 0 => vec![1], 1 => vec![0], _ => vec![] };
        let mut sw = vec![[Swing::default(); SLOTS]; 3];
        let held = |sw: &[[Swing; SLOTS]]| [0, 1, 2].map(|j| sw[j][HIGH].held);
        // all come back at once: the wider of the two, and the third
        hold_circles(&mut sw, vec![(0, HIGH, 0.01), (1, HIGH, 0.02), (2, HIGH, 0.01)], mates);
        assert_eq!(held(&sw), [false, true, true]);
        // the other comes back still circling: held, and the first freed to show whether it does
        hold_circles(&mut sw, vec![(0, HIGH, 0.01)], mates);
        assert_eq!(held(&sw), [true, false, true]);
        // it does: held, freeing the second, once each
        hold_circles(&mut sw, vec![(1, HIGH, 0.02)], mates);
        assert_eq!(held(&sw), [false, true, true]);
        hold_circles(&mut sw, vec![(0, HIGH, 0.01)], mates);
        assert_eq!(held(&sw), [true, true, true]);
        // another level is another track's
        hold_circles(&mut sw, vec![(0, LOW, 0.01)], mates);
        assert_eq!(held(&sw), [true, true, true]);
    }
}

mod scope_tests {
    use super::*;
    use crate::track::overtake::tests::{set_passing, shinkansen};

    /// T-4785: a settle's rounds update the service only for the lines whose rates they moved; the service it leaves is
    /// the one a full update of every line at its rates gives, to the bit (on the circling trunk of `circle_tests`).
    #[test]
    fn a_settle_leaves_the_service_a_full_update_gives() {
        let (mut w, n, local, express) = shinkansen();
        for (id, k) in [(local, 10u32), (express, 12)] {
            w.apply(Op::AutoTrains { id, auto: None, trains: Some([k, k, 0]) }).unwrap();
        }
        let r0 = SETTLE_UPDATES.with(|c| c.get());
        set_passing(&mut w, &n[1..6], true);
        assert!(SETTLE_UPDATES.with(|c| c.get()) - r0 > 1, "the settle stepped");
        let all: Vec<u32> = (0..w.net.line_count() as u32).collect();
        let mut full = w.svc.clone();
        full.update_scoped(&w.net, &[], &all, true, Some((&[], &[], &[])));
        let lines = |s: &crate::track::service::Service| s.lines.iter().map(|l| format!("{:?}", (&l.runs[0].prof, &l.runs[1].prof, &l.runs[0].holds, &l.runs[1].holds, l.round_trip))).collect::<Vec<_>>();
        assert_eq!(lines(&w.svc), lines(&full));
        assert_eq!(format!("{:?}", w.svc.cap.canonical()), format!("{:?}", full.cap.canonical()));
    }
}

mod run_tests {
    use super::*;
    use crate::track::overtake::tests::{set_passing, shinkansen};

    fn passing_off(w: &TrackWorld, x: u32) -> Op {
        Op::Batch(crate::track::overtake::tests::passing_off(w, x))
    }

    type Settled = (Vec<Option<LineRates>>, String, Vec<String>, Option<String>);

    /// What the train work leaves: every line's rates, the capacity, each line's profiles, holds and timetables, the
    /// weekend service's capacity and profiles.
    fn settled(w: &TrackWorld) -> Settled {
        let lines = |s: &crate::track::service::Service| s.lines.iter().map(|l| format!("{:?}", (&l.runs[0].prof, &l.runs[1].prof, &l.runs[0].holds, &l.runs[1].holds, l.round_trip, &l.trains))).collect::<Vec<_>>();
        let timed = w.svc.lines.iter().map(|l| format!("{:?}", (&l.runs[0].vars, &l.runs[1].vars)));
        (w.line_rates_all(), format!("{:?}", w.svc.cap.canonical()), lines(&w.svc).into_iter().chain(timed).collect(), w.svc_rest.as_ref().map(|s| format!("{:?} {:?}", s.cap.canonical(), lines(s))))
    }

    /// T-4442: two clicks on a trunk two lines share (passing tracks taken off at two stations, which moves both lines'
    /// trains), owed together: worked out as the whole path's one edit making both, also when the second came between the
    /// train work's pieces (begun again, after the settle with the rates put back); and undoing both puts back the rates
    /// and services before them to the bit, the weekend's too. T-7966: a click undone before its train work ends leaves everything as before it, and
    /// redone as the click does, also where the settle was called off.
    #[test]
    fn a_run_owed_together_ends_as_one_edit_making_all_of_it() {
        let make = || {
            let (mut w, n, local, express) = shinkansen();
            set_passing(&mut w, &n[1..6], true);
            // (a train count, so its rate follows its round trip and a settle takes more than one round)
            w.apply(Op::AutoTrains { id: express, auto: None, trains: Some([16; 3]) }).unwrap();
            w.apply(Op::Weekend { id: express, weekend: Weekend { share: 50, ..Weekend::default() } }).unwrap();
            let _ = local;
            (w, n)
        };
        let (mut a, n) = make();
        let start = settled(&a);
        let ops = |w: &TrackWorld| (passing_off(w, n[2]), passing_off(w, n[4]));
        // the whole path, as one edit
        let (mut b, _) = make();
        let (x, y) = ops(&b);
        b.apply(Op::Batch(vec![x, y])).unwrap();
        // the whole path, edit for edit
        let (mut s, _) = make();
        let (x, y) = ops(&s);
        s.apply(x).unwrap();
        s.apply(y).unwrap();
        // owed together, both before the train work
        let (x, y) = ops(&a);
        assert!(matches!(a.commit_local(x), Ok(Local::Answered(_))));
        assert!(a.owes_trains(), "taking passing tracks off moves the lines' trains");
        assert!(matches!(a.commit_local(y), Ok(Local::Answered(_))));
        assert!(a.settle_owed());
        assert_eq!(settled(&a), settled(&b), "a run owed together is the whole path's one edit");
        assert!(settled(&a) != start, "the run moved something");
        eprintln!("edit for edit as the run: {}", settled(&s) == settled(&a));
        // the second click after one piece, after two, and after the settle (three)
        for k in 1..=RATES_SET {
            let (mut c, _) = make();
            let x = passing_off(&c, n[2]);
            assert!(matches!(c.commit_local(x), Ok(Local::Answered(_))));
            for _ in 0..k {
                assert!(c.settle_owed_step(), "more to come");
            }
            if k == RATES_SET {
                assert!(c.line_rates_all() != start.0, "the settle set rates before the second click");
            }
            let y = passing_off(&c, n[4]);
            assert!(matches!(c.commit_local(y), Ok(Local::Answered(_))));
            assert!(c.settle_owed());
            assert_eq!(settled(&c), settled(&a), "the second click after {k} pieces");
            for _ in 0..2 {
                assert!(c.step_paid(false, f64::INFINITY, &|_| 0.0).is_some_and(|r| r.is_ok()));
            }
            assert_eq!(settled(&c), start, "both undone after {k} pieces: all as before the run");
        }
        for _ in 0..2 {
            assert!(a.step_paid(false, f64::INFINITY, &|_| 0.0).is_some_and(|r| r.is_ok()));
        }
        assert_eq!(settled(&a), start, "both undone: all as before the run");

        let click = |w: &mut TrackWorld, k: usize| {
            let op = passing_off(w, n[k]);
            assert!(matches!(w.commit_local(op), Ok(Local::Answered(_))));
        };
        let (mut one, _) = make();
        click(&mut one, 2);
        assert!(one.settle_owed());
        let (one, both) = (settled(&one), settled(&b));
        // how often a settle of the clicks owed looks at the sign
        let looks_of = |clicks: &[usize]| {
            let (mut c, _) = make();
            clicks.iter().for_each(|&k| click(&mut c, k));
            for _ in 0..2 {
                assert!(c.settle_owed_step(), "more to come");
            }
            crate::track::hover::with_looks(1000, || {
                c.net.hover.begin_question();
                c.settle_owed_step();
                assert!(!c.net.hover.end_question(), "a settle of 1000 rounds");
                1000 - crate::track::hover::looks_left()
            })
        };
        let (looks_one, looks_both) = (looks_of(&[2]), looks_of(&[2, 4]));
        assert!(looks_one > 1 && looks_both > 1, "a settle called off after a round of its own: {looks_one}, {looks_both} looks");
        // a click, then `pieces` of its train work, or two and the settle called off after `looks`
        let begun = |pieces: usize, looks: Option<usize>| {
            let (mut c, _) = make();
            click(&mut c, 2);
            for _ in 0..pieces {
                assert!(c.settle_owed_step(), "more to come");
            }
            if let Some(looks) = looks {
                call_off(&mut c, looks);
                assert_eq!(c.line_rates_all(), start.0, "the rates go back in the call that stops");
            }
            c
        };
        let cases = (0..=3).map(|pieces| (pieces, None)).chain((0..looks_one).map(|looks| (2, Some(looks))));
        for (pieces, looks) in cases {
            let tag = format!("{pieces} pieces, called off after {looks:?} looks");
            let mut c = begun(pieces, looks);
            // (set by the settle, the headway line's trains are not those the click's undo holds: that one goes the whole way)
            let taken = c.take_back_local(true).is_some();
            assert_eq!(taken, pieces < RATES_SET as usize, "{tag}: the click leaves the run");
            assert!(!taken || c.take_back_local(true).is_none(), "{tag}: the edit before the run stays");
            c.settle_owed();
            if !taken {
                assert!(c.step_paid(false, f64::INFINITY, &|_| 0.0).is_some_and(|r| r.is_ok()));
            }
            assert_eq!(settled(&c), start, "{tag}: undone");
            if taken {
                assert!(matches!(c.redo_click(), Some(Ok(_))), "{tag}: redone as a click");
            } else {
                assert!(c.redo_click().is_none() && c.step_paid(true, f64::INFINITY, &|_| 0.0).is_some_and(|r| r.is_ok()));
            }
            c.settle_owed();
            assert_eq!(settled(&c), one, "{tag}: redone");

            let mut c = begun(pieces, looks);
            click(&mut c, 4);
            c.settle_owed();
            assert_eq!(settled(&c), both, "{tag}: a second click");
        }
        for looks in 0..looks_both {
            let mut c = begun(0, None);
            click(&mut c, 4);
            for _ in 0..2 {
                assert!(c.settle_owed_step(), "more to come");
            }
            call_off(&mut c, looks);
            assert!(c.take_back_local(true).is_some());
            let mut pieces = 1;
            while c.settle_owed_step() {
                pieces += 1;
            }
            assert!(pieces <= 4, "{pieces} pieces");
            assert_eq!(settled(&c), one, "the second of two undone, called off after {looks} looks");
        }
    }

    /// The settle piece, called off after `looks` looks at the sign.
    fn call_off(w: &mut TrackWorld, looks: usize) {
        assert_eq!(w.owed_piece(), 2);
        crate::track::hover::with_looks(looks, || {
            w.net.hover.begin_question();
            assert!(w.settle_owed_step(), "it begins again");
            assert!(w.net.hover.end_question(), "called off after {looks} looks");
        });
        assert_eq!(w.owed_piece(), 0);
    }
}

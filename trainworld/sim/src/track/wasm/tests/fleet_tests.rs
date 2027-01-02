use super::*;

#[test]
fn t7299_owned_fleets_replace_all_counts() {
    let mut a = api();
    a.set_fleets(&[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13]);
    assert_eq!(a.fleets(), [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13]);
    a.set_fleets(&[12, 11]);
    assert_eq!(a.fleets(), [12, 11, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
    a.set_fleets(&[9, 8, 7, 6, 5, 4, 3, 2, 1, 10, 11, 12, 13, 14]);
    assert_eq!(a.fleets(), [9, 8, 7, 6, 5, 4, 3, 2, 1, 10, 11, 12, 13]);
    a.set_fleets(&[]);
    assert_eq!(a.fleets(), [0; FLEETS]);
}

#[test]
fn auto_trains_is_the_fewest_that_hold_the_headway() {
    assert_eq!(auto_trains(900.0, 300), 3);
    assert_eq!(auto_trains(901.0, 300), 3, "half a percent over is the same headway");
    assert_eq!(auto_trains(905.0, 300), 4);
    assert_eq!(auto_trains(900.0, 0), 0);
    assert_eq!(auto_trains(0.0, 300), 0);
}

/// T-5702: a headway under what the most vehicles give (a line that grew under it, a weekend share
/// over 100%) runs as the floor, a loop's two ways together.
#[test]
fn auto_trains_never_pass_the_vehicle_cap() {
    use crate::track::world::{fleet_for, AUTO_SLACK};
    assert_eq!(auto_trains(1563.0, 1), auto_trains(1563.0, 2), "the floor is 2 s here");
    assert!(auto_trains(5_000_000.0, 1) <= 1000);
    assert!(fleet_for(5_000_000.0, 2, 1, AUTO_SLACK) <= 1000);
    assert!(fleet_for(2000.0005, 1, 1, 1.0) <= 1000, "just over a whole floor, timed");
    assert_eq!(fleet_for(1563.0, 1, 1, AUTO_SLACK), auto_trains(1563.0, 2));
}

/// T-7137: shorter headways never take fewer trains, for any round trip, loop pairing, or slack.
#[test]
fn fleet_never_drops_as_headway_shortens() {
    use crate::track::world::{fleet_for, AUTO_SLACK};
    // Adapazari Line 5 rush (2795.17 s round trip, two-way lasso, 8 min headway)
    assert_eq!(fleet_for(2795.17, 2, 480, AUTO_SLACK), 6);
    // Former at-limit cases: unclamped
    assert_eq!(fleet_for(2000.0, 1, 240, AUTO_SLACK), 9);
    assert_eq!(fleet_for(2000.0, 1, 239, AUTO_SLACK), 9);
    assert_eq!(fleet_for(300.0, 1, 240, AUTO_SLACK), 2);
    for trip_i in (300..=6000).step_by(300) {
        let trip = trip_i as f64;
        for each in [1, 2] {
            for slack in [AUTO_SLACK, 1.0] {
                let mut prev = u32::MAX;
                for h in 1..=14400 {
                    let n = fleet_for(trip, each, h, slack);
                    assert!(n <= prev, "trip={trip} each={each} slack={slack} h={h}: {n} > {prev}");
                    prev = n;
                }
            }
        }
    }
}

/// A 6 km double-track line between two dead-end termini with terminals, turning in 420 s: each terminus
/// pools its two platform tracks, (420 + 60) / 2 = 240 s a train, so the line's limit is 4:00.
fn four_minute_line() -> (TrackApi, u32) {
    let mut a = api();
    a.set_cash(6000.0);
    let ends: Vec<f64> = free(0.0, 0.0).iter().chain(free(6000.0, 0.0).iter()).copied().collect();
    assert_eq!(a.add_route(&ends, &[], 2, false), 0, "{}", a.issues());
    let nodes = a.nodes_info();
    let (n0, n1) = (nodes[0] as u32, nodes[10] as u32);
    let s0 = tool_station(&mut a, n0, 200, "West");
    let s1 = tool_station(&mut a, n1, 200, "East");
    crate::track::tests::terminals_at_dead_ends(&mut a.w); // both platforms at each end (T-2986)
    let id = a.new_line_id();
    assert_eq!(a.set_line_timed(id, &[s0, s1], 2, 2, 2, (30.0, 420.0), 0, 0xd7263d, "Line".into()), 0, "{}", a.issues());
    crate::track::wasm::test_util::light_all_ends(&mut a);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    (a, id)
}

#[test]
fn full_track_lists_the_edges_of_full_sections() {
    // T-819: the open track is what fills first
    let mut a = api();
    a.set_auto_crossovers(false);
    a.set_cash(6000.0);
    let ends: Vec<f64> = free(0.0, 0.0).iter().chain(free(6000.0, 0.0).iter()).copied().collect();
    assert_eq!(a.add_route(&ends, &[], 2, false), 0, "{}", a.issues());
    let nodes = a.nodes_info();
    let (n0, n1) = (nodes[0] as u32, nodes[10] as u32);
    let s0 = tool_station(&mut a, n0, 200, "West");
    let s1 = tool_station(&mut a, n1, 200, "East");
    crate::track::tests::terminals_at_dead_ends(&mut a.w); // both platforms at each end (T-2986)
    let id = a.new_line_id();
    assert_eq!(a.set_line_with_trains(id, &[s0, s1], 60, 2, 2, 0, 0xd7263d, "Line".into()), 0, "{}", a.issues());
    crate::track::wasm::test_util::light_all_ends(&mut a);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let full = a.full_track(0);
    assert!(!full.is_empty() && full.chunks(3).all(|c| c[1] >= FULL_RHO && c[2] > 20.0), "{full:?}");
    assert!(a.full_track(1).is_empty(), "two trains leave room: {:?}", a.full_track(1));
}

#[test]
fn a_headway_at_the_track_limit_holds_no_train_out() {
    let (mut a, id) = four_minute_line();
    let limit = &a.line_held(id)[service::HELD_LIMIT..service::HELD_LIMIT + 5];
    assert!((limit[0] - 240.0).abs() < 0.01, "the terminus limits the line to 4:00: {limit:?}");
    assert_eq!(limit[1], 3.0, "named as a terminus");
    let trip = a.w.svc.lines[id as usize].round_trip[0];
    let up = auto_trains(trip, 240);
    assert!(trip / (up as f64) < 240.0 && trip / (up - 1) as f64 >= 240.0, "the fixture rounds up across the limit: {trip}");

    // the cause: the rounded up count by hand holds part of a train out at the terminus
    assert_eq!(a.set_train_counts(id, up, 1, 1), 0, "{}", a.issues());
    assert!(a.line_held(id)[0] > 0.0, "rounding up crosses the limit");

    // a headway typed at the limit takes its headway's count, runs the typed headway, and holds no
    // whole train out (the switch to headways first, which keeps the trains, T-752)
    assert_eq!(a.set_auto_headway(id, 300, 480, 0), 0, "{}", a.issues());
    assert_eq!(a.w.svc.lines[id as usize].trains[0], up, "the switch keeps the trains");
    assert_eq!(a.set_auto_headway(id, 240, 480, 0), 0, "{}", a.issues());
    let s = &a.w.svc.lines[id as usize];
    assert_eq!(s.trains[0], up, "at the limit, the headway's count");
    let run_h = 3600.0 / a.w.net.line_tph[id as usize][0] as f64;
    assert!((run_h - 240.0).abs() < 0.01, "the real headway is the typed 240 s: {run_h}");
    assert_eq!(s.trains[1], auto_trains(s.round_trip[1], 480), "a headway over the limit is untouched");
    let held = a.line_held(id);
    assert!(held.chunks(service::HELD_STRIDE).all(|r| r[0] < 1.0), "no whole train held out: {held:?}");
    assert!(240.0 * crate::track::world::AUTO_SLACK >= limit[0], "row is not red at the limit");
    assert_eq!(held[service::HELD_CAP] as u32, up, "manual cap equals count at the limit (rowLimit applies cap only to manual rows)");
    assert_eq!(a.line_auto(id), vec![240.0, 480.0, 0.0], "the typed headway stays");

    // fine-stepped sweep below the limit (every second from 240 s down 70 s) never drops trains
    let mut prev = s.trains[0];
    for h in (170..=240).rev() {
        assert_eq!(a.set_auto_headway(id, h, 480, 0), 0, "{}", a.issues());
        let n = a.w.svc.lines[id as usize].trains[0];
        assert!(n >= prev, "four_minute_line dropped at h={h}: {n} < {prev}");
        prev = n;
    }

    // well under the limit the box takes the headway that runs
    assert_eq!(a.set_auto_headway(id, 120, 480, 0), 0, "{}", a.issues());
    assert_eq!(a.w.svc.lines[id as usize].trains[0], up, "the whole trains that wait are dropped, the last part train is not");
    assert_eq!(a.line_auto(id), vec![240.0, 480.0, 0.0]);
    assert!(a.line_held(id)[0] < 1.0, "no whole train held out: {:?}", a.line_held(id));
}

/// T-7137: on a two-way balloon like Adapazari Line 5, stepping every row's headway down through
/// its track limit (including every second for 60 s below it) never drops settled trains on
/// weekdays or weekends.
#[test]
fn a_balloon_never_drops_trains_as_headway_shortens() {
    let (w, [s, m, _, k]) = crate::track::tests::balloon_fixture();
    let mut a = api();
    a.w = w;
    a.set_cash(6000.0);
    let id = a.new_line_id();
    assert_eq!(a.set_line_with_trains(id, &[s, m, k, m, s], 2, 2, 2, 0, 0xd7263d, "Balloon".into()), 0, "{}", a.issues());
    assert_eq!(a.set_line_one_way(id, false), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let l = id as usize;
    assert!(a.w.svc.lines[l].paired(), "two-way balloon pairs its trains");
    let lim = a.line_held(id)[service::HELD_LIMIT];
    assert!(lim > 60.0 && lim.is_finite(), "balloon has a finite limit: {lim}");

    let lim_s = lim.round() as u32;
    let mut steps = vec![lim_s + 240, lim_s + 120, lim_s + 60, lim_s + 10];
    steps.extend((lim_s.saturating_sub(60)..=lim_s).rev());
    // First call switches to headways (T-752 keeps trains); at a 150% weekend share the weekend
    // headway also crosses the track limit.
    assert_eq!(a.set_auto_headway(id, steps[0], steps[0], steps[0]), 0, "{}", a.issues());
    assert_eq!(a.set_line_weekend_share(id, 150), 0, "{}", a.issues());
    let mut prev_wk = [0u32; SLOTS];
    let mut prev_we = [0u32; 5];
    for h in steps {
        assert_eq!(a.set_auto_headway(id, h, h, h), 0, "{}", a.issues());
        let wk = a.w.svc.lines[l].trains;
        // (weekends that fit no more than the weekdays run the same)
        let we = a.w.weekend_places(l).or(a.w.net.trains_of(l)).unwrap();
        for s in 0..SLOTS {
            assert!(wk[s] >= prev_wk[s], "weekday slot {s} dropped at h={h} (lim={lim:.1}): {} < {}", wk[s], prev_wk[s]);
        }
        for p in 0..5 {
            assert!(we[p] >= prev_we[p], "weekend place {p} dropped at h={h} (lim={lim:.1}): {} < {}", we[p], prev_we[p]);
        }
        prev_wk = wk;
        prev_we = we;
    }
}

/// T-2935: the dot marks trains held back only when a whole train is out of service.
#[test]
fn a_part_train_is_not_marked_as_held() {
    let (mut a, id) = four_minute_line();
    let trip = a.w.svc.lines[id as usize].round_trip[0];
    let up = auto_trains(trip, 240);
    let marked = |a: &TrackApi| a.markers(0).chunks(service::MARKER_STRIDE).any(|m| m[6] > 0.0);
    assert_eq!(a.set_train_counts(id, up, 1, 1), 0, "{}", a.issues());
    assert!(a.line_held(id)[0] > 0.0 && a.line_held(id)[0] < 0.99, "part of a train past the limit: {}", a.line_held(id)[0]);
    assert!(!marked(&a));
    // Switching to a headway keeps the supplied fleet, but its box takes the headway that runs, so its whole trains to
    // spare are not held back by the track.
    assert_eq!(a.run(Op::AutoTrains { id, auto: Some([120, 480, 480]), trains: Some([up + 2, 1, 1]) }), 0, "{}", a.issues());
    assert_eq!(a.w.svc.lines[id as usize].trains[0], up + 2);
    assert_eq!(a.line_auto(id)[0], 240.0);
    assert!(a.line_held(id)[0] < 1.0);
    assert!(!marked(&a));
}

#[test]
fn headway_lines_follow_their_round_trip() {
    let mut a = api();
    a.set_cash(6000.0);
    let ends: Vec<f64> = free(0.0, 0.0).iter().chain(free(6000.0, 0.0).iter()).copied().collect();
    assert_eq!(a.add_route(&ends, &[], 2, false), 0, "{}", a.issues());
    let nodes = a.nodes_info();
    let (n0, n1) = (nodes[0] as u32, nodes[10] as u32);
    let e = a.edges_info()[0] as u32;
    let s0 = tool_station(&mut a, n0, 200, "West");
    let s1 = tool_station(&mut a, n1, 200, "East");
    crate::track::tests::terminals_at_dead_ends(&mut a.w); // both platforms at each end (T-2986)
    assert_eq!(a.add_station(2, e, 3000.0, 30.0, 200, "Middle".into()), 0, "{}", a.issues());
    let mid = a.nodes_info().chunks(10).find(|c| (c[1] - 3000.0).abs() < 1.0).unwrap()[0] as u32;
    let id = a.new_line_id();
    assert_eq!(a.set_line_with_trains(id, &[s0, s1], 2, 2, 2, 0, 0xd7263d, "Line".into()), 0, "{}", a.issues());
    crate::track::wasm::test_util::light_all_ends(&mut a);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert!(a.line_auto(id).is_empty());
    let manual = slots_to_rows(a.w.svc.lines[id as usize].trains);

    // a headway that takes three trains over the round trip as it is now
    let rt0 = a.w.svc.lines[id as usize].round_trip[0];
    let h = (rt0 / 3.0).ceil() as u32;
    assert_eq!(a.set_auto_headway(id, 2 * h, 2 * h, 2 * h), 0, "{}", a.issues());
    assert_eq!(slots_to_rows(a.w.svc.lines[id as usize].trains), manual, "the switch to headways keeps the trains (T-752)");
    assert_eq!(a.set_auto_headway(id, h, 0, 2 * h), 0, "{}", a.issues());
    let s = &a.w.svc.lines[id as usize];
    assert_eq!(s.trains[0], 3);
    assert_eq!(s.trains[1], 0, "0 seconds is no service");
    assert!(s.round_trip[0] / s.trains[0] as f64 <= h as f64 * 1.005 + 1e-6, "headway held");
    assert!(s.round_trip[0] / (s.trains[0] - 1) as f64 > h as f64 * 1.005, "and with the fewest trains");
    assert_eq!(a.line_auto(id), vec![h as f64, 0.0, 2.0 * h as f64]);
    assert_eq!(a.fleet(), cars_needed(&a.w)[0], "growing the fleet bought the cars");

    // a stop in the middle lengthens the round trip, and the count follows it
    let cash = a.cash();
    let cars = a.w.svc.lines[id as usize].cars;
    assert_eq!(a.set_stops(id, &[s0, mid, s1]), 0, "{}", a.issues());
    a.settle_owed();
    let s = &a.w.svc.lines[id as usize];
    assert!(s.round_trip[0] > rt0);
    assert_eq!(s.trains[0], 4);
    assert!(s.round_trip[0] / s.trains[0] as f64 <= h as f64 * 1.005 + 1e-6);
    assert_eq!(a.line_auto(id).len(), 3, "an edit to the stops keeps the headways");
    assert!((cash - a.cash() - cars as f64 * CAR_PRICE).abs() < 1e-6, "one more train, bought with the edit");

    // short of money the edit is refused and nothing moves
    let (fleet, trains) = (a.fleet(), a.w.svc.lines[id as usize].trains);
    a.set_cash(1.0);
    assert_eq!(a.set_auto_headway(id, h / 2, 0, 2 * h), 1, "{}", a.issues());
    assert!(a.issue_kinds().starts_with("Money:"), "{}", a.issue_kinds());
    assert_eq!((a.fleet(), a.w.svc.lines[id as usize].trains), (fleet, trains));
    assert_eq!(a.line_auto(id)[0], h as f64, "the old headways stay");
    // a longer headway needs fewer trains; the cars it frees stay owned
    assert_eq!(a.set_auto_headway(id, 2 * h, 0, 2 * h), 0, "{}", a.issues());
    assert!(a.w.svc.lines[id as usize].trains[0] < trains[0]);
    assert_eq!(a.fleet(), fleet, "cars already owned are kept");

    // the headways are saved; a manual line is saved as before
    a.set_cash(6000.0);
    let snapshot = a.save();
    let mut b = api();
    assert!(b.load(&snapshot));
    assert_eq!(b.line_auto(0), vec![2.0 * h as f64, 0.0, 2.0 * h as f64]);
    assert_eq!(b.w.svc.lines[0].trains, a.w.svc.lines[id as usize].trains);

    // by hand again: the counts stay as they were, and undo goes back to headways
    assert_eq!(a.clear_auto_headway(id), 0);
    assert!(a.line_auto(id).is_empty());
    assert!(!a.save().windows(4).any(|w| w == b"LAU1"));
    assert_eq!(a.undo(), 0);
    assert_eq!(a.line_auto(id).len(), 3);
    assert_eq!(a.set_train_counts(id, 5, 5, 5), 0);
    assert!(a.line_auto(id).is_empty(), "a hand-set count ends the headways");
    assert_eq!(slots_to_rows(a.w.svc.lines[id as usize].trains), [5, 5, 5]);
    assert_ne!(manual, [5, 5, 5]);
    assert_eq!(a.undo(), 0);
    assert_eq!(a.line_auto(id).len(), 3, "undo brings the headways back");
}

/// T-817: high-speed trains per line, their own fleet, prices, running costs and saves.
#[test]
fn high_speed_trains_are_a_fleet_of_their_own() {
    let mut a = api();
    a.set_cash(1e6);
    a.set_route_hsr(true);
    let ends: Vec<f64> = free(0.0, 0.0).iter().chain(free(30000.0, 0.0).iter()).copied().collect();
    assert_eq!(a.add_route(&ends, &[], 2, false), 0, "{}", a.issues());
    let nodes = a.nodes_info();
    let (n0, n1) = (nodes[0] as u32, nodes[10] as u32);
    let s0 = tool_station(&mut a, n0, 200, "West");
    let s1 = tool_station(&mut a, n1, 200, "East");
    let id = a.new_line_id();
    assert_eq!(a.set_line_with_trains(id, &[s0, s1], 4, 4, 2, 0, 0xd7263d, "Line 1".into()), 0, "{}", a.issues());
    assert_eq!(a.line_type(id), TrainType::Train as u8);
    // a planned line's train quote follows its kind
    let ordinary_quote = a.line_train_cost(id);
    assert_eq!(a.set_line_type(id, TrainType::HighSpeed as u8), 0, "{}", a.issues());
    assert!((a.line_train_cost(id) - ordinary_quote * 1.5).abs() < 1e-9);
    assert_eq!(a.set_line_type(id, TrainType::Train as u8), 0);
    assert_eq!(a.construct_line(id), 0, "{}", a.issues());
    let need = cars_needed(&a.w)[0];
    assert!(need > 0);
    assert_eq!((a.fleet(), a.fleets()[1], cars_needed(&a.w)[1]), (need, 0, 0));
    let slow = a.stop_times(id, 0, 0)[1];
    let speeds = a.line_stretch_speeds(id);
    assert!((speeds[0] - 140.0).abs() < 1e-6 && (speeds[1] - 140.0).abs() < 1e-6 && speeds[2] == 0.0, "{speeds:?}");
    // choosing high-speed trains buys the cars at 3.75 each; the ordinary ones stay as spares
    let cash = a.cash();
    assert_eq!(a.set_line_type(id, TrainType::HighSpeed as u8), 0, "{}", a.issues());
    assert_eq!(a.line_type(id), TrainType::HighSpeed as u8);
    let hs = cars_needed(&a.w)[1];
    assert_eq!((cars_needed(&a.w)[0], a.fleet(), a.fleets()[1]), (0, need, hs));
    assert!((cash - a.cash() - hs as f64 * HS_CAR_PRICE).abs() < 1e-6, "paid {}", cash - a.cash());
    assert!(a.stop_times(id, 0, 0)[1] < slow * 0.75, "{} against {slow}", a.stop_times(id, 0, 0)[1]);
    let speeds = a.line_stretch_speeds(id);
    assert!((speeds[0] - 320.0).abs() < 1e-6 && (speeds[1] - 320.0).abs() < 1e-6 && speeds[2] == 0.0, "{speeds:?}");
    // running costs 5 a train-km plus 3.50 a car-km
    let info = a.lines_info();
    let (len_km, tph, cars) = (info[9] / 1000.0, info[5], info[21]);
    let tk = tph * 2.0 * len_km;
    assert!((run_hour(&a, 0) - (5.0 * tk + 3.5 * tk * cars) * ECONOMY / 1e6).abs() < 1e-9);
    // back to ordinary trains and forward again: both kinds are owned, nothing is paid
    let cash = a.cash();
    assert_eq!(a.set_line_type(id, TrainType::Train as u8), 0);
    assert_eq!((a.fleet(), a.fleets()[1], a.cash()), (need, hs, cash));
    let tk = a.lines_info()[5] * 2.0 * len_km;
    assert!((run_hour(&a, 0) - (4.0 * tk + 2.5 * tk * cars) * ECONOMY / 1e6).abs() < 1e-9);
    // the spare high-speed cars never serve an ordinary line that grows
    assert_eq!(a.set_train_counts(id, 6, 4, 2), 0, "{}", a.issues());
    assert!((cash - a.cash() - (cars_needed(&a.w)[0] - need) as f64 * CAR_PRICE).abs() < 1e-6);
    assert_eq!(a.fleets()[1], hs);
    assert_eq!(a.set_line_type(id, TrainType::HighSpeed as u8), 0);
    // saves keep the kind; a save without the block loads as ordinary
    let bytes = a.save();
    let at = bytes.windows(4).rposition(|w| w == b"LHS1").expect("LHS1 written");
    let mut b = api();
    assert!(b.load(&bytes));
    assert_eq!(b.line_type(0), TrainType::HighSpeed as u8);
    assert_eq!(b.stop_times(0, 0, 0), a.stop_times(id, 0, 0));
    assert!(save::decode(&bytes[..at]).map(|n| n.line_pick[0] == TrainType::Train).unwrap());
    assert_eq!(a.set_line_type(id, TrainType::Train as u8), 0);
    assert!(!a.save().windows(4).any(|w| w == b"LHS1"));
    // docs/track-and-service.md, "Blueprint, trains and running costs" (T-8016): a game that opens short of cars buys
    // them then, below zero if need be; the spare high-speed cars stay
    let need = cars_needed(&a.w)[0];
    a.set_fleets(&[need - 3, hs]);
    a.set_cash(1.0);
    let bought = 3.0 * CAR_PRICE;
    a.buy_missing(true);
    assert_eq!((a.fleet(), a.fleets()[1], a.cash()), (need, hs, 1.0 - bought));
    assert_eq!(a.take_trains_bought(), [-1.0, bought]);
    a.buy_missing(true);
    assert_eq!((a.fleet(), a.fleets()[1], a.cash()), (need, hs, 1.0 - bought));
    assert!(a.take_trains_bought().is_empty());
    // only filled where nobody pays
    a.set_fleets(&[need - 3]);
    a.buy_missing(false);
    assert_eq!((a.fleet(), a.cash()), (need, 1.0 - bought));
    assert!(a.take_trains_bought().is_empty());
    // a purchase the last game never booked is not the next one's
    a.set_fleets(&[need - 3]);
    a.buy_missing(true);
    let bytes = a.save();
    assert!(a.load(&bytes));
    assert!(a.take_trains_bought().is_empty() && a.take_bought_vehicle() == 0);
}

/// T-4485: monorail cars as a fleet of their own at US$3M, quote rows, speed, running cost and save.
#[test]
fn t4485_monorail_cars_are_a_fleet_of_their_own() {
    let mut a = api();
    a.set_cash(1e6);
    a.set_route_kind(5);
    let ends: Vec<f64> = free(0.0, 0.0).iter().chain(free(30000.0, 0.0).iter()).copied().collect();
    assert_eq!(a.add_route(&ends, &[], 2, false), 0, "{}", a.issues());
    let nodes = a.nodes_info();
    let (n0, n1) = (nodes[0] as u32, nodes[10] as u32);
    let s0 = tool_station(&mut a, n0, 120, "West");
    let s1 = tool_station(&mut a, n1, 120, "East");
    let id = a.new_line_id();
    assert_eq!(a.set_line_with_trains(id, &[s0, s1], 4, 4, 2, 0, 0xd7263d, "Monorail 1".into()), 0, "{}", a.issues());
    assert_eq!(a.line_type(id), TrainType::Monorail as u8);
    // before construction: quote has kind-5 row of monorail cars at 3.0 and track rows with code 10 (none 1 or 2)
    let quote = a.blueprint_cost_items();
    let rows: Vec<&[f64]> = quote.chunks_exact(7).collect();
    let train_row = rows.iter().find(|r| r[0] == 5.0).expect("kind-5 train cars row");
    assert!(train_row[5] > 0.0);
    assert!((train_row[6] - train_row[5] * MONORAIL_CAR_PRICE).abs() < 1e-9, "{train_row:?}");
    assert!((a.line_train_cost(id) - train_row[6]).abs() < 1e-9);
    assert!(rows.iter().any(|r| r[0] == 0.0 && r[2] == MONORAIL_ROW as f64), "{rows:?}");
    assert!(rows.iter().all(|r| !(r[0] == 0.0 && (r[2] == 1.0 || r[2] == 2.0))), "{rows:?}");
    // constructing buys fleet 8 at 3.0 each and none of fleets 0 and 1
    assert_eq!(a.construct_line(id), 0, "{}", a.issues());
    let needed = a.fleet_needed();
    let need = needed[8];
    assert!(need > 0);
    assert_eq!(needed[0], 0);
    assert_eq!(needed[1], 0);
    assert_eq!((a.fleet(), a.fleets()[1], cars_needed(&a.w)[0], cars_needed(&a.w)[1]), (0, 0, 0, 0));
    assert!((a.last_train_charge() - need as f64 * MONORAIL_CAR_PRICE).abs() < 1e-9, "paid {}", a.last_train_charge());
    assert!((train_row[5] - need as f64).abs() < 1e-9);
    // stretch speeds 80 with reason 0
    let speeds = a.line_stretch_speeds(id);
    assert!((speeds[0] - 80.0).abs() < 1e-6 && (speeds[1] - 80.0).abs() < 1e-6 && speeds[2] == 0.0, "{speeds:?}");
    // running cost is 2 a train-km plus 2.50 a car-km
    let info = a.lines_info();
    let (len_km, tph, cars) = (info[9] / 1000.0, info[5], info[21]);
    let tk = tph * 2.0 * len_km;
    assert!((run_hour(&a, 0) - (2.0 * tk + 2.5 * tk * cars) * ECONOMY / 1e6).abs() < 1e-9);
    // high-speed option is refused and the line stays ordinary
    assert_ne!(a.set_line_type(id, TrainType::HighSpeed as u8), 0);
    assert_eq!(a.line_type(id), TrainType::Monorail as u8);
    // line speed limit clamps to 80
    assert_eq!(a.set_line_limit(id, 120), 0, "{}", a.issues());
    assert_eq!(a.line_limit(id), 80);
    // kept_check is empty
    assert_eq!(a.kept_check(&[4.0, 12.0, 8.0]), "");
    // saved and loaded copy needs the same fleet 8 and no fleet 0
    let bytes = a.save();
    let mut b = api();
    assert!(b.load(&bytes));
    let b_needed = b.fleet_needed();
    assert_eq!(b_needed[8], need);
    assert_eq!(b_needed[0], 0);
}

/// A cable's cabins turn onto the other track at both ends, need no crossover, and run as close as their gap allows.
#[test]
fn t7883_cabins_go_round_at_both_ends() {
    use crate::track::wasm::polylines::{LINE_PT_STRIDE, LINE_ROUND, LINE_STRIDE, PT_STRIDE, RAIL_ROUND, RAIL_STRIDE};
    use crate::track::wasm::service::{HELD_CAP, HELD_LIMIT};
    use crate::track::wasm::test_util::meta_phases;
    let up = |x: f64, y: f64| [0.0, 0.0, x, y, 1.0];
    for shape in ["inside the piece", "at the piece's ends", "at a joint"] {
        let mut a = api();
        a.set_cash(1e6);
        a.set_route_kind(TrackKind::Cable as u8);
        assert_eq!(a.add_route(&[up(0.0, 0.0), up(1800.0, 600.0)].concat(), &[1000.0, 0.0, 0.0, 1.0], 2, false), 0, "{shape}: {}", a.issues());
        let e = live_edges(&a)[0];
        let nodes = [a.w.net.edge_a[e as usize], a.w.net.edge_b[e as usize]];
        if shape == "at a joint" {
            let from = [1.0, nodes[1] as f64, 1800.0, 600.0, 1.0];
            assert_eq!(a.add_route(&[from, up(2600.0, 1200.0)].concat(), &[], 2, false), 0, "{shape}: {}", a.issues());
        }
        let stops = if shape == "inside the piece" {
            [(300.0, 0.0, "West"), (1480.0, 360.0, "East")].map(|(x, y, name)| {
                assert_eq!(a.add_station_as(2, e, x, y, 20, name.into(), crate::track::wasm::draw::TEMPLATE_SIDE, 2, x, y), 0, "{shape}: {}", a.issues());
                a.last_stations()[0]
            })
        } else {
            [(nodes[0], "West"), (nodes[1], "East")].map(|(n, name)| tool_station(&mut a, n, 20, name))
        };
        let id = a.new_line_id();
        assert_eq!(a.set_line_with_trains(id, &stops, 2, 2, 2, 0, 0xd7263d, "Cable".into()), 0, "{shape}: {}", a.issues());
        let quote = a.blueprint_quote();
        let rows: Vec<_> = quote[1..].chunks_exact(7).collect();
        assert!(rows.iter().any(|r| r[0] == 19.0 && r[5] == 2.0) && !rows.iter().any(|r| r[0] == 5.0), "{shape}: {rows:?}");
        assert_eq!(a.construct_all(), 0, "{shape}: {}", a.issues());
        a.fleet[10] -= 1;
        a.buy_missing(true);
        assert_eq!(a.take_bought_vehicle(), 5, "{shape}: cabins bought");
        // (the switch to headways keeps the trains it has, the next one sets its own)
        for h in [60, 12] {
            assert_eq!(a.set_auto_headway(id, h, h, h), 0, "{shape}: {}", a.issues());
        }

        let pieces = live_edges(&a).len();
        assert_eq!(pieces, if shape == "at a joint" { 2 } else { 1 }, "{shape}: a crossover was laid");
        assert_ne!(a.set_station_upgrade(&stops, crate::track::upgrades::TERMINAL, true), 0, "{shape}");
        assert!(matches!(a.issues[..], [Issue::OneTrackHere { .. }]), "{shape}: {:?}", a.issues);
        assert_eq!(live_edges(&a).len(), pieces, "{shape}: a Terminal laid a crossover");

        let runs = |a: &TrackApi| [0, 1].map(|r| a.w.svc.lines[id as usize].runs[r].piece_path(&a.w.net));
        let [out, back] = runs(&a);
        let partners: Vec<_> = out.iter().rev().map(|&p| a.w.net.partner_entry(p).unwrap()).collect();
        assert_eq!(back, partners, "{shape}");
        let ls = &a.w.svc.lines[id as usize];
        assert!(!a.w.net.line_broken[id as usize] && ls.ends.iter().all(|e| e.station.is_some() && e.alts.is_empty() && e.why.is_none()), "{shape}: {:?}", ls.ends);
        let run_s: f64 = ls.runs.iter().map(|r| r.free.arr.last().unwrap()).sum();
        assert!((ls.round_trip[0] - (run_s + 120.0)).abs() < 1e-6, "{shape}: {} against {run_s}", ls.round_trip[0]);
        let cabins = ls.trains;
        let gap = ls.round_trip[0] / cabins[0] as f64;
        assert_eq!(cabins[0], auto_trains(ls.round_trip[0], 12), "{shape}");
        assert!(gap <= 12.0 * crate::track::world::AUTO_SLACK, "{shape}: a cabin every {gap} s");
        assert!(a.w.svc.cap.resources_of_line(&a.w.net, id).is_empty(), "{shape}");
        assert_eq!(a.set_auto_headway(id, 5, 12, 12), 0, "{shape}: {}", a.issues());
        assert_eq!((a.w.svc.lines[id as usize].trains, a.line_row_headways(id)), (cabins, vec![12; 3]), "{shape}: 5 s runs as 12");
        assert!(a.w.net.line_tph[id as usize].iter().all(|&t| t <= 300.0), "{shape}: {:?}", a.w.net.line_tph[id as usize]);

        // the line's color goes round 5 m past the middle of each end station, half a circle from one wire to the other, and the
        // bare wire with it where nothing lies beyond
        let net = &a.w.net;
        let ground = |p: &[f64], q: &[f64]| (p[0] - q[0]).hypot(p[1] - q[1]) / crate::track::frame::merc_k(p[1]);
        let middle = |p: &[f64], q: &[f64]| [(p[0] + q[0]) / 2.0, (p[1] + q[1]) / 2.0];
        let ends = stops.map(|st| {
            let s = net.cuts_of(e).iter().find(|c| c.2 == st).unwrap().1;
            let rails: Vec<_> = net.piece_tracks(e).map(|t| net.track_rail(t).point(s)).collect();
            middle(&rails[0], &rails[1])
        });
        let round = |pts: &[f64], stride: usize| {
            let pts: Vec<_> = pts.chunks_exact(stride).collect();
            let (first, last, out) = (pts[0], pts[pts.len() - 1], pts[pts.len() / 2]);
            let at = ends.iter().position(|c| ground(out, c) < 50.0).unwrap();
            let near = |d: f64, want: f64, what: &str| assert!((d - want).abs() < 0.01, "{shape}: {what} {d} m and not {want}");
            for p in [first, last] {
                near(ground(p, &ends[at]), (CABIN_ROUND_M.powi(2) + 4.0).sqrt(), "from the stop to where it goes round");
            }
            near(ground(first, last), 4.0, "across");
            near(ground(out, &ends[at]), CABIN_ROUND_M + 2.0, "from the stop to its far point");
            pts.iter().for_each(|p| near(ground(p, &middle(first, last)), 2.0, "from its middle"));
            at
        };
        let rounds = |buf: &[f64], stride: usize, pt: usize, first: usize, is: &dyn Fn(&[f64]) -> bool| {
            let (rows, pts) = buf[1..].split_at(buf[0] as usize * stride);
            let mut at: Vec<_> = rows.chunks_exact(stride).filter(|r| is(r)).map(|r| round(&pts[r[first] as usize * pt..][..r[first + 1] as usize * pt], pt)).collect();
            at.sort_unstable();
            at
        };
        assert_eq!(rounds(&a.line_polylines(), LINE_STRIDE, LINE_PT_STRIDE, 15, &|r| r[8] as u32 & LINE_ROUND != 0), [0, 1], "{shape}");
        let bare = rounds(&a.rail_polylines(), RAIL_STRIDE, PT_STRIDE, 9, &|r| r[5] == RAIL_ROUND);
        assert_eq!(bare, match shape { "inside the piece" => vec![], "at a joint" => vec![0], _ => vec![0, 1] }, "{shape}");

        let mut b = api();
        assert!(b.load(&a.save()), "{shape}");
        for game in [&a, &b] {
            let ls = &game.w.svc.lines[id as usize];
            assert_eq!((ls.rated(), ls.crush()), (10.0, 10.0), "{shape}");
        }
        assert_eq!((runs(&b), b.w.svc.lines[id as usize].trains, b.line_type(id)), ([out, back], cabins, TrainType::Cabin as u8), "{shape}");
        assert_eq!((a.fleets()[10], b.fleet_needed()[10]), (cabins[0], cabins[0]), "{shape}");

        // (the switch to counts keeps the cabins it has too)
        for n in [cabins[0], 500] {
            assert_eq!(a.set_train_counts(id, n, n, n), 0, "{shape}: {}", a.issues());
        }
        let (ls, tph) = (&a.w.svc.lines[id as usize], a.w.net.line_tph[id as usize]);
        let (n, fit) = (ls.trains[0], ls.round_trip[0] / 12.0);
        assert!(tph.iter().all(|&t| t <= 300.0) && tph[0] > 299.0, "{shape}: {tph:?}");
        assert!((fit * 0.999..fit + 1.0).contains(&(n as f64)), "{shape}: 500 cabins set, {n} run where {fit} fit");
        assert_eq!(a.fleets()[10], n, "{shape}: cabins bought");
        let held = a.line_row_held(id);
        assert_eq!((held[HELD_LIMIT], held[HELD_CAP]), (12.0, n as f64), "{shape}: the panel's limits");
    }

    // what is drawn: the towers of a 1,000 m piece with a corner at 400 m and another joined to its end, and cabins that
    // creep through the station between and round both ends
    let mut a = api();
    a.set_cash(1e6);
    assert!(a.cable_towers().is_empty());
    a.set_route_kind(TrackKind::Cable as u8);
    let (c, s) = (40f64.to_radians().cos(), 40f64.to_radians().sin());
    let along = |m: f64| (400.0 + m * c, m * s);
    let ((bx, by), (ex, ey)) = (along(600.0), along(1300.0));
    assert_eq!(a.add_route(&[up(0.0, 0.0), up(bx, by)].concat(), &[400.0, 0.0, 50.0, 1.0], 2, false), 0, "{}", a.issues());
    let e = live_edges(&a)[0];
    let nodes = [a.w.net.edge_a[e as usize], a.w.net.edge_b[e as usize]];
    assert_eq!(a.add_route(&[[1.0, nodes[1] as f64, bx, by, 1.0], up(ex, ey)].concat(), &[], 2, false), 0, "{}", a.issues());
    let f = live_edges(&a).into_iter().find(|&f| f != e).unwrap();
    let len = a.w.net.edge_len[e as usize];
    let towers = |a: &TrackApi, built: f64| {
        let mut at: Vec<f64> = a
            .cable_towers()
            .chunks(7)
            .map(|t| {
                assert_eq!((t[3], t[4]), (built, 1.0));
                let (on, from) = if a.w.net.project(e, t[0], t[1]).1 < 0.1 { (e, 0.0) } else { (f, len) };
                from + a.w.net.project(on, t[0], t[1]).0
            })
            .collect();
        at.sort_by(f64::total_cmp);
        at
    };
    let planned = towers(&a, 0.0);
    let corner = a.w.net.fit_shape(&a.w.net.edge_vertices(e)).vert_s[1];
    assert!(planned.iter().any(|s| (s - corner).abs() < 0.1), "no tower at {corner} among {planned:?}");
    assert!(planned.windows(2).all(|w| w[1] - w[0] < TOWER_GAP_M + 0.1), "{planned:?}");
    assert!(planned[0] < 0.1 && (len + 700.0 - planned[planned.len() - 1]).abs() < 0.1 && planned.iter().any(|s| (s - len).abs() < 0.1), "{planned:?}");
    assert_eq!(planned.len(), 8, "{planned:?}");

    let (mx, my) = along(950.0);
    assert_eq!(a.add_station_as(2, f, mx, my, 20, "Mid".into(), crate::track::wasm::draw::TEMPLATE_SIDE, 2, mx, my), 0, "{}", a.issues());
    let mid = a.last_stations()[0];
    let end = [a.w.net.edge_a[f as usize], a.w.net.edge_b[f as usize]].into_iter().find(|&n| n != nodes[1]).unwrap();
    let stops = [tool_station(&mut a, nodes[0], 20, "West"), mid, tool_station(&mut a, end, 20, "East")];
    let id = a.new_line_id();
    assert_eq!(a.set_line_with_trains(id, &stops, 2, 2, 2, 0, 0xd7263d, "Cable".into()), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let left = &planned[1..planned.len() - 1];
    let built = towers(&a, 1.0);
    assert!(built.len() == 6 && built.iter().zip(left).all(|(x, y)| (x - y).abs() < 0.1), "a tower at the station: {built:?}, {left:?}");

    let ls = &a.w.svc.lines[id as usize];
    for r in 0..2 {
        let (run, p) = (&ls.runs[r], &ls.runs[r].prof[0]);
        let d = ls.drawn_phases(r, p);
        let at = |t: f64| {
            let x = d.iter().rev().find(|x| x.t <= t + 1e-6).unwrap();
            x.s + x.v * (t - x.t) + 0.5 * x.a * (t - x.t).powi(2)
        };
        let h = CABIN_CREEP_M;
        let near = |t: f64, s: f64| assert!((at(t) - s).abs() < 1e-3, "run {r}: at {t} s drawn at {} and not {s}", at(t));
        assert!(d.windows(2).all(|w| w[0].t <= w[1].t && w[0].s <= w[1].s + 1e-6), "run {r}: {d:?}");
        near(0.0, h);
        near(p.arr[1] - 1e-6, run.stop_s[1] - h);
        near(p.arr[1], run.stop_s[1] - h);
        near(p.dep[1] - 1e-6, run.stop_s[1] + h);
        near(p.dep[1], run.stop_s[1] + h);
        near(p.arr[2] - 1e-6, run.len - h);
        near(p.arr[2] + 60.0, run.len + CABIN_WAY_M + h);
        assert_eq!((d.last().unwrap().s, d.last().unwrap().v), (run.len + CABIN_WAY_M + h, 0.0));
    }
    assert_eq!(a.phases().len() / 4, meta_phases(&a.profile_meta()));

    // a line that ends where the cable turns: its color goes on the way its run came, as its cabins do, and not round the turn
    let mut a = api();
    a.set_cash(1e6);
    a.set_route_kind(TrackKind::Cable as u8);
    a.set_route_tangent(true);
    assert_eq!(a.add_route(&[up(0.0, 0.0), up(400.0, 0.0)].concat(), &[], 2, false), 0, "{}", a.issues());
    let n = a.route_end();
    assert_eq!(a.add_route(&[[1.0, n as f64, 400.0, 0.0, 1.0], up(700.0, 300.0)].concat(), &[], 2, false), 0, "{}", a.issues());
    let west = a.w.net.edge_a[live_edges(&a)[0] as usize];
    let stops = [(west, "West"), (n, "Bend")].map(|(n, name)| tool_station(&mut a, n, 20, name));
    let id = a.new_line_id();
    assert_eq!(a.set_line_with_trains(id, &stops, 2, 2, 2, 0, 0xd7263d, "Short".into()), 0, "{}", a.issues());
    let buf = a.line_polylines();
    let (rows, pts) = buf[1..].split_at(buf[0] as usize * LINE_STRIDE);
    let far: Vec<_> = rows.chunks_exact(LINE_STRIDE).filter(|r| r[8] as u32 & LINE_ROUND != 0)
        .map(|r| &pts[(r[15] + (r[16] - 1.0) / 2.0) as usize * LINE_PT_STRIDE..][..2]).collect();
    assert!(far.len() == 2 && far.iter().any(|p| (p[0] - 400.0 - CABIN_ROUND_M - 2.0).hypot(p[1]) < 0.5), "{far:?}");

    // it runs straight from one tower or station to the next: all its turns are on 3 m and right at them, and the tower
    // stands in the middle of the whole turn
    let turns_at_towers = |a: &TrackApi, what: &str| {
        let n = &a.w.net;
        for e in live_edges(a) {
            let fit = n.fit_shape(&n.edge_vertices(e));
            let ends = [n.edge_a[e as usize], n.edge_b[e as usize]].map(|n_| (n.node_x[n_ as usize], n.node_y[n_ as usize]));
            assert!(fit.radius.iter().all(|&r| r == 0.0 || (2.9..3.1).contains(&r)), "{what}: {:?}", fit.radius);
            let mut s = 0.0;
            for p in &fit.pieces {
                for at in [s, s + p.len].into_iter().filter(|_| p.k != 0.0) {
                    let (x, y, _) = crate::track::geom::pos_at(&fit.pieces, at);
                    assert!(ends.iter().any(|n| (x - n.0).hypot(y - n.1) < 7.0), "{what}: a turn {at} m along {}", fit.len);
                }
                s += p.len;
            }
        }
    };
    let tower_at = |a: &TrackApi, x: f64, y: f64, what: &str| -> [f64; 2] {
        let all = a.cable_towers();
        let near: Vec<_> = all.chunks(7).filter(|t| (t[0] - x).hypot(t[1] - y) < 6.0).collect();
        assert_eq!(near.len(), 1, "{what}: {near:?}");
        [near[0][5].to_degrees() * 2.0, near[0][6]]
    };
    for kmh in [21.6, 160.0] {
        for deg in [0.0f64, 0.2, 1.0, 3.0, 30.0, 90.0, 150.0, -90.0] {
            for north in [false, true] {
                let what = format!("{deg} degrees at {kmh} km/h, far north {north}");
                let mut a = api();
                if north {
                    a.w = crate::track::world::TrackWorld::new(Network::new_in(crate::track::frame::FrameKind::Merc, 10.0, 47.0, true));
                }
                a.set_cash(1e6);
                a.set_route_kind(TrackKind::Cable as u8);
                a.set_route_tangent(true);
                a.set_design_speed(kmh);
                assert_eq!(a.add_route(&[up(0.0, 0.0), up(280.0, 0.0)].concat(), &[], 2, false), 0, "{what}: {}", a.issues());
                let n = a.route_end();
                let (s, c) = deg.to_radians().sin_cos();
                assert_eq!(a.add_route(&[[1.0, n as f64, 280.0, 0.0, 1.0], up(280.0 + 280.0 * c, 280.0 * s)].concat(), &[], 2, false), 0, "{what}: {}", a.issues());
                turns_at_towers(&a, &what);
                let [turn, r] = tower_at(&a, 280.0, 0.0, &what);
                assert!((turn - deg).abs() < 2.0, "{what}: the tower's bend is {turn}");
                assert!(if deg == 0.0 { r == 0.0 } else { (2.9..3.1).contains(&r) }, "{what}: {r} m");
                assert_eq!(a.move_node(n, 260.0, 60.0), 0, "{what}: {}", a.issues());
                turns_at_towers(&a, &format!("{what}, dragged"));
                let way = |x: f64, y: f64| y.atan2(x).to_degrees();
                let bend = way(20.0 + 280.0 * c, 280.0 * s - 60.0) - way(260.0, 60.0);
                let [turn, _] = tower_at(&a, 260.0, 60.0, &what);
                assert!((turn - bend).abs() < 3.0, "{what}, dragged: the tower's bend is {turn} and not {bend}");
                // any corner of its turn is dragged for the tower, and taking one out leaves it there
                assert_eq!(a.undo(), 0);
                let e = live_edges(&a).into_iter().find(|&e| a.w.net.edge_a[e as usize] == n).unwrap();
                let pis: Vec<[f64; 3]> = a.w.net.edge_data(e).unwrap().pis.iter().map(|p| [p.x, p.y, p.radius]).collect();
                assert_eq!(pis.len(), if deg == 0.0 { 0 } else if deg.abs() > 45.0 { 2 } else { 1 }, "{what}");
                for k in 0..pis.len() {
                    let mut to = pis.clone();
                    (to[k][0], to[k][1]) = (to[k][0] + 15.0, to[k][1] + 40.0);
                    assert_eq!(a.set_edge_pis(e, &to.concat()), 0, "{what}, corner {k}: {}", a.issues());
                    turns_at_towers(&a, &format!("{what}, corner {k} dragged"));
                    tower_at(&a, 295.0, 40.0, &what);
                    assert_eq!(a.undo(), 0);
                    to = pis.clone();
                    to.remove(k);
                    assert_eq!(a.set_edge_pis(e, &to.concat()), 0, "{what}, corner {k} out: {}", a.issues());
                    tower_at(&a, 280.0, 0.0, &what);
                    assert_eq!(a.undo(), 0);
                }
                // two towers close together keep one each
                let tip = a.w.net.edge_b[e as usize];
                let turn = if deg > 0.0 { -200.0 } else { 200.0 };
                assert_eq!(a.add_route(&[[1.0, tip as f64, 280.0 + 280.0 * c, 280.0 * s, 1.0], up(280.0 + 280.0 * c - turn * s, 280.0 * s + turn * c)].concat(), &[], 2, false), 0, "{what}: {}", a.issues());
                assert_eq!(a.move_node(tip, 280.0 + 30.0 * c, 30.0 * s), 0, "{what}: {}", a.issues());
                turns_at_towers(&a, &format!("{what}, close"));
                for (x, y) in [(280.0, 0.0), (280.0 + 30.0 * c, 30.0 * s)] { tower_at(&a, x, y, &format!("{what}, close")); }
            }
        }
    }

    // at a constructed end no tower can move: the wire turns there to the dragged corner, whichever it was, and takes a tower there
    for deg in [90.0f64, 150.0] {
        for k in 0..2 {
            let mut a = api();
            a.set_cash(1e6);
            a.set_route_kind(TrackKind::Cable as u8);
            a.set_route_tangent(true);
            assert_eq!(a.add_route(&[up(0.0, 0.0), up(280.0, 0.0)].concat(), &[], 2, false), 0, "{}", a.issues());
            let n = a.route_end();
            assert_eq!(a.construct_all(), 0, "{}", a.issues());
            let (s, c) = deg.to_radians().sin_cos();
            assert_eq!(a.add_route(&[[1.0, n as f64, 280.0, 0.0, 1.0], up(280.0 + 280.0 * c, 280.0 * s)].concat(), &[], 2, false), 0, "{}", a.issues());
            let e = live_edges(&a).into_iter().find(|&e| a.w.net.edge_a[e as usize] == n).unwrap();
            // a wide curve of an old save has one tower, in its middle
            let new = a.w.net.edge_data(e).unwrap();
            let mut old = new.clone();
            let leg = 33.0 * (deg / 4.0).to_radians().tan();
            let (sh, ch) = (deg / 2.0).to_radians().sin_cos();
            let mid = (280.0 + leg + leg * ch, leg * sh);
            old.pis = vec![Corner::new(280.0 + leg, 0.0, 33.0), Corner::new(mid.0 + leg * ch, mid.1 + leg * sh, 33.0)];
            a.w.apply(crate::track::wasm::test_util::from_old_save(e, old)).unwrap();
            let [turn, r] = tower_at(&a, mid.0, mid.1, "wide");
            assert!(turn > deg - 1.0 && r > 20.0, "{deg}: {turn} on {r}");
            assert_eq!(a.cable_towers().chunks(7).filter(|t| t[5] != 0.0).count(), 1);
            a.w.apply(crate::track::wasm::test_util::from_old_save(e, new)).unwrap();

            let mut pis: Vec<[f64; 3]> = a.w.net.edge_data(e).unwrap().pis.iter().map(|p| [p.x, p.y, p.radius]).collect();
            assert_eq!(pis.len(), 2);
            (pis[k][0], pis[k][1]) = (pis[k][0] + 15.0, pis[k][1] + 40.0);
            assert_eq!(a.set_edge_pis(e, &pis.concat()), 0, "{deg}, corner {k}: {}", a.issues());
            let bends: Vec<_> = a.cable_towers().chunks(7).filter(|t| t[5] != 0.0).map(|t| (t[0], t[1])).collect();
            let at = |x: f64, y: f64| bends.iter().any(|b| (b.0 - x).hypot(b.1 - y) < 6.0);
            assert!(bends.len() == 2 && at(280.0, 0.0) && at(pis[k][0], pis[k][1]), "{deg}, corner {k}: {bends:?}");
        }
    }

    let (b, l) = four_minute_line();
    let ls = &b.w.svc.lines[l as usize];
    assert!(matches!(ls.drawn_phases(0, &ls.runs[0].prof[0]), std::borrow::Cow::Borrowed(p) if std::ptr::eq(p, &ls.runs[0].prof[0].phases[..])));
    assert!(b.cable_towers().is_empty());
}

/// T-7691, docs/track-and-service.md "Trains and lines": what each type of train has, in numbers.
#[test]
fn t7691_type_rows_hold_todays_values() {
    let rows = [
        (TrainType::Train, 140.0, 1.0, 0.9, 30.0, 180.0, 0.9375, 20, None, 4.0, 2.5, 0, 2.5, Some(TrackKind::Regular)),
        (TrainType::HighSpeed, 320.0, 0.8, 0.9, 60.0, 180.0, 0.875, 20, None, 5.0, 3.5, 1, 3.75, Some(TrackKind::HighSpeed)),
        (TrainType::Tram, 75.0, 1.0, 0.9, 30.0, 120.0, 0.75, 4, Some(2), 4.0, 2.5, 4, 2.0, Some(TrackKind::Tram)),
        (TrainType::Monorail, 80.0, 1.0, 0.9, 30.0, 180.0, 0.8125, 6, None, 2.0, 2.5, 8, 3.0, Some(TrackKind::Monorail)),
        // they run on train track with a top speed and longest train of their own
        (TrainType::Metro, 100.0, 1.2, 0.9, 25.0, 180.0, 1.0, 12, None, 4.0, 3.0, 0, 2.5, None),
        (TrainType::Intercity, 160.0, 0.9, 0.9, 60.0, 180.0, 0.875, 20, None, 4.0, 2.5, 0, 2.5, None),
        (TrainType::SmallBoat, 65.0, 0.25, 0.25, 60.0, 300.0, 1.0, 1, None, 30.0, 0.0, 5, 15.0, None),
        (TrainType::MediumBoat, 45.0, 0.2, 0.2, 60.0, 300.0, 2.0, 1, None, 30.0, 0.0, 3, 8.0, None),
        (TrainType::LargeBoat, 45.0, 0.15, 0.15, 300.0, 1200.0, 8.0, 1, None, 75.0, 0.0, 6, 50.0, None),
        (TrainType::RubberTyred, 80.0, 1.4, 0.9, 25.0, 180.0, 1.0, 10, None, 4.0, 4.0, 9, 2.5, Some(TrackKind::RubberTyred)),
        (TrainType::Cabin, 21.6, 1.0, 1.0, 30.0, 60.0, 10.0 / 240.0, 1, None, 0.3, 0.0, 10, 0.1, Some(TrackKind::Cable)),
        (TrainType::Maglev, 600.0, 1.4, 0.9, 90.0, 180.0, 0.625, 16, None, 10.0, 5.0, 11, 10.0, Some(TrackKind::Maglev)),
    ];
    assert_eq!(rows.map(|r| r.0), TrainType::ALL);
    for (t, top_kmh, accel, brake, dwell_s, turnaround_s, riders_scale, max_cars, new_cars, run_train_km, run_car_km, fleet, car_price, track) in rows {
        let s = t.spec();
        assert_eq!((s.accel, s.brake), (accel, brake), "{t:?}");
        assert_eq!((s.top_kmh, s.dwell_s, s.turnaround_s, s.riders_scale), (top_kmh, dwell_s, turnaround_s, riders_scale), "{t:?}");
        assert_eq!((s.max_cars, s.new_cars), (max_cars, new_cars), "{t:?}");
        assert_eq!((s.run_train_km, s.run_car_km), (run_train_km, run_car_km), "{t:?}");
        assert_eq!((s.fleet, FLEET_ROWS[s.fleet].price), (fleet, car_price), "{t:?}");
        if let Some(track) = track {
            let under = if t == TrainType::Train { 20.0 } else { 0.0 };
            assert_eq!(s.top_kmh + under, track.spec().v_cap_kmh, "{t:?} against its track's cap");
            assert_eq!(s.max_cars as u16 * CAR_LEN as u16, track.spec().platform.1, "{t:?} against its track's longest platform");
        }
    }
    // T-7997: what each pays the track per train-km, nothing by water or cable
    assert_eq!(TrainType::ALL.map(|t| t.spec().wear_train_km), [0.5, 0.5, 0.25, 0.5, 0.5, 0.5, 0.0, 0.0, 0.0, 0.5, 0.0, 0.1]);
}

/// T-7691, docs/track-and-service.md "Trains and lines": a line's stops give its type, and a pick counts at train stations alone.
#[test]
fn t7691_a_lines_type_follows_its_stops_and_pick() {
    use TrainType::{Cabin, Maglev, HighSpeed, Intercity, Metro, Monorail, RubberTyred, Train, Tram};
    assert_eq!([0, 1, 2, 3, 4, 5, 6].map(|family| TrainType::of_line(family, Train)), [Train, Tram, Train, Monorail, RubberTyred, Cabin, Maglev]);
    for pick in [Metro, Intercity, HighSpeed] {
        assert_eq!([0, 1, 2, 3, 4, 5, 6].map(|family| TrainType::of_line(family, pick)), [pick, Tram, pick, Monorail, RubberTyred, Cabin, Maglev]);
    }

    // T-7984: the type's longest train caps what a line runs, never what it was asked for
    let mut a = api();
    a.set_cash(1e6);
    let ends: Vec<f64> = free(0.0, 0.0).iter().chain(free(6000.0, 0.0).iter()).copied().collect();
    assert_eq!(a.add_route(&ends, &[], 2, false), 0, "{}", a.issues());
    let nodes = a.nodes_info();
    let stops = [tool_station(&mut a, nodes[0] as u32, 400, "West"), tool_station(&mut a, nodes[10] as u32, 400, "East")];
    let id = a.new_line_id();
    assert_eq!(a.set_line_with_trains(id, &stops, 2, 2, 2, 0, 0xd7263d, "Line".into()), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let runs = |a: &mut TrackApi, cap: u32, cars: u32| {
        assert_eq!((a.line_cars_cap(id)[0], a.w.svc.lines[id as usize].cars), (cap, cars));
        assert_eq!(a.fleet_needed()[0], 2 * cars);
    };
    for (asked, train) in [(16, 16), (0, 20)] {
        assert_eq!(a.set_line_cars(id, asked), 0, "{}", a.issues());
        assert_eq!(a.set_train_counts(id, 2, 2, 2), 0, "{}", a.issues());
        runs(&mut a, 20, train);
        assert_eq!(a.set_line_type(id, Metro as u8), 0, "{}", a.issues());
        runs(&mut a, 12, 12);
        assert_eq!(a.undo(), 0);
        runs(&mut a, 20, train);
    }

    types_off_the_rails();

    // T-7985: stop-to-stop type comparisons, car limits, batch switch undo and car quote.
    faster_lines_checks_stop_spacing_and_car_limit();
    set_line_types_batch_undo_and_cars_quote();
}

/// T-8203: a line of one train station given a stop of another mode, its first one taken off and a second one of that mode
/// added runs that mode. So does each line of a save from before a line's type was stored.
fn types_off_the_rails() {
    let mut a = api();
    a.set_cash(1e6);
    let mut ends_of = |a: &mut TrackApi, kind: TrackKind, y: f64| {
        a.set_route_kind(kind as u8);
        let ends = [0.0, 0.0, 0.0, y, 1.0, 0.0, 0.0, 2000.0, y, 1.0];
        assert_eq!(a.add_route(&ends, &[], 2, false), 0, "{kind:?}: {}", a.issues());
        let last = a.route_end();
        let n = &a.w.net;
        let first = (0..n.node_count() as u32).find(|&k| n.node_ok(k) && n.node_x[k as usize] == 0.0 && n.node_y[k as usize] == y).unwrap();
        let platform = kind.spec().platform.0.max(20);
        [tool_station(a, first, platform, &format!("{kind:?} West")), tool_station(a, last, platform, &format!("{kind:?} East"))]
    };
    let rail = ends_of(&mut a, TrackKind::Regular, 0.0);
    let kinds = [
        (TrackKind::Monorail, TrainType::Monorail), (TrackKind::RubberTyred, TrainType::RubberTyred), (TrackKind::Cable, TrainType::Cabin),
        (TrackKind::Maglev, TrainType::Maglev), (TrackKind::Tram, TrainType::Tram),
    ];
    let lines: Vec<(u32, TrainType)> = kinds.iter().enumerate().map(|(i, &(kind, want))| {
        let own = ends_of(&mut a, kind, 5000.0 * (i + 1) as f64);
        let l = a.new_line_id();
        assert_eq!(a.set_line_with_trains(l, &rail[..1], 2, 1, 1, 0, 0, format!("{kind:?}")), 0, "{}", a.issues());
        assert_eq!(a.add_stop(l, own[0]), 0, "{kind:?}: {}", a.issues());
        assert_eq!(a.line_type(l), TrainType::Train as u8, "{kind:?} out of reach");
        assert_eq!(a.take_stop(l, rail[0]), 0, "{kind:?}: {}", a.issues());
        assert_eq!(a.add_stop(l, own[1]), 0, "{kind:?}: {}", a.issues());
        assert_eq!((a.line_type(l), a.line_broken(l), a.line_stops(l)), (want as u8, false, own.to_vec()), "{kind:?}: {}", a.issues());
        (l, want)
    }).collect();
    let types = |x: &TrackApi| lines.iter().map(|&(l, _)| (x.line_type(l), x.line_broken(l), x.w.net.line_path(l).is_empty())).collect::<Vec<_>>();
    let want: Vec<_> = lines.iter().map(|&(_, t)| (t as u8, false, false)).collect();
    assert_eq!(types(&a), want);
    for old in [false, true] {
        let mut b = api();
        if old {
            // (`LTY1` had no number for these)
            for &(l, _) in &lines { a.w.net.line_pick[l as usize] = TrainType::Train; }
            b.set_load_level(crate::track::save::LINE_MODES_LEVEL - 1);
        }
        assert!(b.load(&a.save()));
        assert_eq!(types(&b), want, "old {old}");
    }
}

fn lay_corridor(a: &mut TrackApi, y: f64, xs: &[f64], kind: TrackKind, platform: u16) -> Vec<u32> {
    a.set_route_kind(kind as u8);
    a.set_design_speed(kind.spec().v_cap_kmh);
    let mut nodes = Vec::with_capacity(xs.len());
    for (i, &x) in xs.iter().enumerate() {
        if i == 0 { continue; }
        let from = if i == 1 { [0.0, 0.0, xs[0], y, -1.0] } else { [1.0, nodes[i - 1] as f64, 0.0, 0.0, 0.0] };
        let ends: Vec<f64> = from.iter().chain([0.0, 0.0, x, y, -1.0].iter()).copied().collect();
        let before = a.nodes_info().len() / 10;
        assert_eq!(a.add_route(&ends, &[], 2, false), 0, "y={y} x={x}: {}", a.issues());
        if i == 1 {
            let ni = a.nodes_info();
            nodes.push(ni[before * 10] as u32);
        }
        nodes.push(a.route_end());
    }
    nodes.into_iter().enumerate().map(|(i, n)| tool_station(a, n, platform, &format!("S{y}_{i}"))).collect()
}

fn faster_lines_checks_stop_spacing_and_car_limit() {
    let mut a = api();
    a.set_cash(1e8);
    let add = |a: &mut TrackApi, stops: &[u32], cars: u8, kind: TrainType, name: &str| -> u32 {
        let id = a.new_line_id();
        assert_eq!(a.set_line_with_trains(id, stops, 2, 2, 1, 0, 0, name.into()), 0, "{name}: {}", a.issues());
        if kind != TrainType::Train && kind != TrainType::Tram {
            assert_eq!(a.set_line_type(id, kind as u8), 0, "{name}: {}", a.issues());
        }
        if cars > 0 {
            assert_eq!(a.set_line_cars(id, cars), 0, "{name}: {}", a.issues());
        }
        id
    };

    let s_close = lay_corridor(&mut a, 0.0, &[0.0, 1000.0, 2000.0], TrackKind::Regular, 300);
    let train_close = add(&mut a, &s_close, 8, TrainType::Train, "TrainClose");
    let train_13cars = add(&mut a, &s_close, 13, TrainType::Train, "Train13");
    let train_one_stop = add(&mut a, &[s_close[0]], 4, TrainType::Train, "OneStop");

    let s_far = lay_corridor(&mut a, 2000.0, &[0.0, 4000.0, 8000.0], TrackKind::Regular, 200);
    let train_far = add(&mut a, &s_far, 8, TrainType::Train, "TrainFar");

    let mixed_xs = [0.0, 500.0, 1000.0, 1500.0, 2000.0, 2500.0, 3000.0, 3500.0, 4000.0, 4500.0, 19500.0];
    let s_mixed = lay_corridor(&mut a, 4000.0, &mixed_xs, TrackKind::Regular, 200);
    let train_mixed = add(&mut a, &s_mixed, 8, TrainType::Train, "TrainMixed");

    let s_hsr_close = lay_corridor(&mut a, 6000.0, &[0.0, 3000.0, 6000.0], TrackKind::HighSpeed, 200);
    let hsr_close = add(&mut a, &s_hsr_close, 8, TrainType::HighSpeed, "HsrClose");

    let s_hsr_far = lay_corridor(&mut a, 8000.0, &[0.0, 10000.0, 20000.0], TrackKind::HighSpeed, 200);
    let hsr_far = add(&mut a, &s_hsr_far, 8, TrainType::HighSpeed, "HsrFar");

    let s_tram = lay_corridor(&mut a, 10000.0, &[0.0, 1000.0, 2000.0], TrackKind::Tram, 80);
    let tram = add(&mut a, &s_tram, 2, TrainType::Tram, "Tram");

    assert_eq!(a.construct_all(), 0, "{}", a.issues());

    let metro = a.faster_lines(TrainType::Train as u8, TrainType::Metro as u8);
    assert!(metro.contains(&train_close), "1 km Train line should be listed: {metro:?}");
    assert!(!metro.contains(&train_13cars), "13-car Train line exceeds Metro limit: {metro:?}");
    assert!(!metro.contains(&train_far), "4 km Train line should not be listed: {metro:?}");
    assert!(!metro.contains(&train_mixed), "uneven line with 15 km hop should not be listed: {metro:?}");
    assert!(!metro.contains(&hsr_close), "HighSpeed line never listed in Train->Metro: {metro:?}");
    assert!(!metro.contains(&tram), "Tram line should not be listed: {metro:?}");
    assert!(!metro.contains(&train_one_stop), "one-stop line should not be listed: {metro:?}");

    let intercity = a.faster_lines(TrainType::HighSpeed as u8, TrainType::Intercity as u8);
    assert!(intercity.contains(&hsr_close), "3 km HighSpeed line should be listed against Intercity: {intercity:?}");
    assert!(!intercity.contains(&hsr_far), "10 km HighSpeed line should not be listed: {intercity:?}");
    assert!(!intercity.contains(&tram), "Tram line should not be listed: {intercity:?}");
    assert!(!intercity.contains(&train_one_stop), "one-stop line should not be listed: {intercity:?}");
}

fn set_line_types_batch_undo_and_cars_quote() {
    let mut a = api();
    a.set_cash(1e8);
    let s1 = lay_corridor(&mut a, 0.0, &[0.0, 1000.0, 2000.0], TrackKind::Regular, 200);
    let l1 = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l1, &s1, 2, 2, 1, 0, 0, "Close".into()), 0, "{}", a.issues());
    assert_eq!(a.set_line_cars(l1, 6), 0);

    let s2 = lay_corridor(&mut a, 3000.0, &[0.0, 8000.0], TrackKind::Regular, 200);
    let l2 = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l2, &s2, 2, 2, 1, 0, 0, "Long".into()), 0, "{}", a.issues());
    assert_eq!(a.set_line_cars(l2, 6), 0);
    assert_eq!(a.set_auto_headway(l2, 300, 300, 300), 0, "{}", a.issues());

    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let fleet_before = a.fleets();
    let cash_before = a.cash();

    let quote = a.line_types_cars(&[l1, l2], TrainType::Metro as u8);
    assert!(quote[0] > 0, "switching a long headway line to Metro should need extra cars: {quote:?}");
    assert_eq!(a.line_type(l1), TrainType::Train as u8);
    assert_eq!(a.line_type(l2), TrainType::Train as u8);
    assert_eq!(a.fleets(), fleet_before);
    assert_eq!(a.cash(), cash_before);

    assert_eq!(a.set_line_types(&[l1, l2], TrainType::Metro as u8), 0, "{}", a.issues());
    assert_eq!(a.line_type(l1), TrainType::Metro as u8);
    assert_eq!(a.line_type(l2), TrainType::Metro as u8);
    assert_eq!(a.fleets()[0], fleet_before[0] + quote[0]);
    assert!((a.last_train_charge() - quote[0] as f64 * CAR_PRICE).abs() < 1e-6);

    assert_eq!(a.undo(), 0, "{}", a.issues());
    assert_eq!(a.line_type(l1), TrainType::Train as u8);
    assert_eq!(a.line_type(l2), TrainType::Train as u8);
}

#[test]
fn t6512_line_held_and_running_on_dead_line_id() {
    let (mut a, id) = four_minute_line();
    let dead = a.new_line_id();
    assert!((dead as usize) < a.w.net.line_count() && (dead as usize) >= a.w.svc.lines.len());
    assert_eq!(a.line_held(dead), vec![0.0; ROWS * service::HELD_STRIDE]);
    assert!(a.line_row_held(dead).is_empty());
    assert!(!a.line_running(dead));

    // A refused line edit leaves its allocated id dead and past svc.lines.
    assert_ne!(a.set_line_with_trains(dead, &[9998, 9999], 2, 1, 1, 4, 0, "Bad".into()), 0);
    assert!(!a.w.net.line_ok(dead));
    assert_eq!(a.line_held(dead), vec![0.0; ROWS * service::HELD_STRIDE]);
    assert!(!a.line_running(dead));

    // A live line freed by remove_line also answers nothing.
    assert_eq!(a.remove_line(id), 0, "{}", a.issues());
    assert!(!a.w.net.line_ok(id));
    assert_eq!(a.line_held(id), vec![0.0; ROWS * service::HELD_STRIDE]);
    assert!(a.line_row_held(id).is_empty());
    assert!(!a.line_running(id));
}

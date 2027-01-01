use super::*;
use crate::track::wasm::test_util::via_at;

/// A built line between two stations 6 km apart with two trains at every level, its id.
fn line_api() -> (TrackApi, u32) {
    line_between(6000.0)
}

/// `line_api`'s line over 18 km, which has room for six trains.
fn six_train_line() -> (TrackApi, u32) {
    line_between(18000.0)
}

fn line_between(end: f64) -> (TrackApi, u32) {
    let mut a = TrackApi::new(-73.985, 40.758, true);
    a.set_cash(1e9);
    let ends = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, end, 0.0, 0.0];
    assert_eq!(a.add_route(&ends, &[], 2, false), 0, "{}", a.issues());
    let node = |t: &TrackApi, x: f64| t.nodes_info().chunks(10).find(|c| (c[1] - x).abs() < 1e-6).unwrap()[0] as u32;
    let (nw, ne) = (node(&a, 0.0), node(&a, end));
    let w = crate::track::wasm::test_util::tool_station(&mut a, nw, 200, "S");
    let e = crate::track::wasm::test_util::tool_station(&mut a, ne, 200, "S");
    let edges: Vec<u32> = (0..a.w.net.edge_count() as u32).filter(|&k| a.w.net.edge_ok(k)).collect();
    assert_eq!(a.construct(&edges, &[w, e]), 0, "{}", a.issues());
    let id = a.new_line_id();
    assert_eq!(a.set_line_with_trains(id, &[w, e], 6, 4, 2, 0, 0, "L".into()), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert_eq!(a.set_train_counts(id, 2, 2, 2), 0, "{}", a.issues());
    (a, id)
}

/// T-1071: an edit with a lead takes effect that much later: the trips drawn before then are
/// the old service's to the bit, and a save made before the change is over loads with it.
#[test]
fn a_count_change_with_a_lead_takes_effect_then_and_saves_with_its_eras() {
    let (mut a, id) = line_api();
    let now: f64 = 2.0 * 86400.0 + 11.0 * 3600.0 + 417.0;
    let epoch = (now / 3600.0).floor() * 3600.0;
    a.set_now(now);
    let old = a.trips(epoch);
    a.set_edit_lead(300.0);
    assert_eq!(a.set_train_counts(id, 3, 2, 2), 0, "{}", a.issues());
    assert_eq!(a.edit_time(), now + 300.0);
    // the lead is used once
    a.set_now(now + 1.0);
    assert_eq!(a.set_train_counts(id, 3, 2, 2), 0);
    assert_eq!(a.edit_time(), now + 1.0);
    let new = a.trips(epoch);
    // trips that left before the change are the same ones (draw, as the fourth number may
    // name a later departure), and none of the new pattern leaves before it
    let left = |v: &[f32]| v.chunks(4).filter(|t| (t[1] as f64) + epoch < now + 300.0 - 1.0).map(|t| (t[0], t[1])).collect::<Vec<_>>();
    assert_eq!(left(&old), left(&new));
    assert_ne!(old, new, "the change shows after the lead");
    // a save made now loads with the change still going on
    let bytes = a.save();
    assert_eq!(&bytes[bytes.len() - 4..], ERAS_TAG);
    let mut b = TrackApi::new(-73.985, 40.758, true);
    assert!(b.load(&bytes));
    b.set_now(now + 1.0);
    assert_eq!(b.w.svc.eras, a.w.svc.eras);
    let (x, y) = (a.trips(epoch), b.trips(epoch));
    assert_eq!(x.len(), y.len());
    assert!(x.iter().zip(&y).all(|(p, q)| (p - q).abs() < 0.01 || (p.is_nan() && q.is_nan())));
    // and a save with no change going on ends as before
    b.set_now(now + 6.0 * 3600.0);
    assert!(b.w.svc.eras.iter().all(|e| e.is_empty()));
    assert_eq!(b.save(), save::encode_with_auto(&b.w.net, &b.auto_xos()));
}

/// T-1073: an undo or redo of a train count says it is a service edit, and one of a track edit does not.
/// T-4185: edits made while `join_edit` is on are one undo with the edit before them, and one redo.
#[test]
fn count_undo_is_a_service_edit_and_joined_edits_undo_with_the_first() {
    let (mut a, id) = line_api();
    assert!(!a.step_is_service(true));
    assert_eq!(a.set_train_counts(id, 3, 2, 2), 0, "{}", a.issues());
    assert!(a.step_is_service(false));
    assert!(!a.step_is_service(true));
    assert_eq!(a.undo(), 0, "{}", a.issues());
    assert!(a.step_is_service(true));
    assert_eq!(a.redo(), 0, "{}", a.issues());
    assert!(a.step_is_service(false));

    let (mut a, id) = line_api();
    let first = a.new_line_id();
    let stops = a.line_stops(id);
    assert_eq!(a.set_line_with_trains(first, &stops, 6, 4, 2, 0, 0, "N".into()), 0, "{}", a.issues());
    a.join_edit(true);
    assert_eq!(a.set_line_badge(first, "N2".into(), 5, "Z".into()), 0, "{}", a.issues());
    assert_eq!(a.set_train_counts(first, 3, 3, 3), 0, "{}", a.issues());
    a.join_edit(false);
    assert!(a.w.net.line_ok(first));
    assert_eq!(a.undo(), 0, "{}", a.issues());
    assert!(!a.w.net.line_ok(first), "one undo takes back the line and its later edits");
    assert!(a.w.net.line_ok(id));
    assert_eq!(a.redo(), 0, "{}", a.issues());
    assert!(a.w.net.line_ok(first));
    assert_eq!(a.line_name(first), "N2");
    assert_eq!(a.undo(), 0, "{}", a.issues());
    assert!(!a.w.net.line_ok(first));
}

/// T-1072: a stop added past one end moves no train on the ground, the other direction's included.
#[test]
fn a_stop_added_at_an_end_moves_no_train() {
    let mut a = TrackApi::new(-73.985, 40.758, true);
    a.set_auto_crossovers(false);
    a.set_cash(1e9);
    let ends = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 12000.0, 0.0, 0.0];
    assert_eq!(a.add_route(&ends, &[], 2, false), 0, "{}", a.issues());
    let node = |t: &TrackApi, x: f64| t.nodes_info().chunks(10).find(|c| (c[1] - x).abs() < 1e-6).unwrap()[0] as u32;
    assert_eq!(a.add_station(2, 0, 6000.0, 0.0, 200, "S".into()), 0, "{}", a.issues());
    let m = a.last_stations()[0];
    let (nw, ne) = (node(&a, 0.0), node(&a, 12000.0));
    let w = crate::track::wasm::test_util::tool_station(&mut a, nw, 200, "S");
    let e = crate::track::wasm::test_util::tool_station(&mut a, ne, 200, "S");
    let ns = vec![w, m, e];
    let edges: Vec<u32> = (0..a.w.net.edge_count() as u32).filter(|&k| a.w.net.edge_ok(k)).collect();
    assert_eq!(a.construct(&edges, &ns), 0, "{}", a.issues());
    let id = a.new_line_id();
    // Pre-lay and construct the east terminus turnback so extending onto ns[2] stays wholly constructed.
    assert_eq!(a.set_line_with_trains(id, &ns, 6, 4, 2, 0, 0, "L".into()), 0, "{}", a.issues());
    if a.blueprint_cost() > 0.0 {
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
    }
    assert_eq!(a.set_line_with_trains(id, &ns[..2], 6, 4, 2, 0, 0, "L".into()), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert_eq!(a.set_train_counts(id, 4, 4, 4), 0, "{}", a.issues());
    let now = 2.0 * 86400.0 + 11.0 * 3600.0 + 417.0;
    a.set_now(now);
    let at_now = |a: &TrackApi| {
        let mut v: Vec<(u8, f64, f64)> = a.w.svc.trips(&a.w.net, now, now + 1e-3).iter().filter_map(|t| {
            let p = a.w.svc.lines[t.line as usize].prof_of(t.run as usize, t.level as usize, t.var);
            let tau = now - t.draw;
            (tau >= 0.0 && tau < p.duration).then(|| {
                let (s, _) = crate::track::profile::state_at(&p.phases, tau);
                let (x, _) = a.w.svc.position(&a.w.net, t.line, t.run as usize, s);
                (t.run, t.dep, x)
            })
        }).collect();
        v.sort_by(|p, q| p.1.total_cmp(&q.1).then(p.0.cmp(&q.0)));
        v
    };
    let before = at_now(&a);
    assert!(before.iter().any(|t| t.0 == 1), "a train on the way back: {before:?}");
    assert_eq!(a.set_line_with_trains(id, &ns, 6, 4, 2, 0, 0, "L".into()), 0, "{}", a.issues());
    if a.blueprint_cost() > 0.0 {
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
    }
    a.settle_owed();
    let after = at_now(&a);
    assert_eq!(before.len(), after.len(), "{before:?} {after:?}");
    for (p, q) in before.iter().zip(&after) {
        assert!((p.2 - q.2).abs() < 30.0, "{p:?} moved to {q:?}");
    }
}

/// T-3521: a line's weekend whole trains (`line_weekend`), high, medium, low.
fn weekend_of(a: &TrackApi, id: u32) -> Vec<f64> {
    a.line_weekend(id)[2..5].to_vec()
}

/// T-3521: a line follows its weekdays at its percent, so a weekday change moves the weekend
/// (counts rounded up); counts set by hand stay as set, keeping the percent for the panel.
#[test]
fn t3521_a_weekday_change_moves_a_weekend_at_its_percent() {
    let (mut a, id) = line_between(18000.0);
    assert_eq!(a.line_weekend(id), vec![100.0, 0.0, 2.0, 2.0, 2.0, 0.0, 0.0, 0.0], "a new line runs its weekday trains every day");
    assert_eq!(a.set_line_weekend_share(id, 50), 0, "{}", a.issues());
    assert_eq!(a.set_train_counts(id, 5, 3, 2), 0, "{}", a.issues());
    assert_eq!(weekend_of(&a, id), vec![3.0, 2.0, 1.0], "half, rounded up");
    assert_eq!(a.set_line_row_weekend(id, vec![1, 1, 0], vec![]), 0, "{}", a.issues());
    assert_eq!(a.set_train_counts(id, 6, 3, 2), 0, "{}", a.issues());
    assert_eq!(a.line_weekend(id), vec![50.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0], "counts of its own are left as set");
    assert_eq!(a.set_line_weekend_share(id, 50), 0, "{}", a.issues());
    assert_eq!(a.line_weekend(id), vec![50.0, 0.0, 3.0, 2.0, 1.0, 0.0, 0.0, 0.0], "the percent again");
}

/// T-3521: a headway line's weekend headway is its weekday headway over the percent, rounded down
/// to a whole minute: 5 min at 70% is 7 min; 2 min at 50% is 4 min, and under 100% never more
/// trains than the weekdays run.
#[test]
fn t3521_a_headway_weekend_rounds_down_to_a_minute() {
    assert_eq!(crate::track::net::weekend_headway(300, 70), 420);
    assert_eq!(crate::track::net::weekend_headway(300, 100), 300);
    assert_eq!(crate::track::net::weekend_headway(600, 150), 360);
    assert_eq!(crate::track::net::weekend_headway(0, 50), 0);
    // T-4238: a headway that is not a whole minute is never rounded to more trains than the weekdays run
    assert_eq!(crate::track::net::weekend_headway(90, 100), 90);
    assert_eq!(crate::track::net::weekend_headway(90, 90), 90);
    assert_eq!(crate::track::net::weekend_headway(90, 150), 60);
    let (mut a, id) = line_api();
    assert_eq!(a.set_auto_headway(id, 120, 120, 120), 0, "{}", a.issues());
    let week = a.w.net.line_trains[id as usize].unwrap();
    assert_eq!(a.set_line_weekend_share(id, 50), 0, "{}", a.issues());
    let trip = a.w.svc.lines[id as usize].round_trip;
    let want: Vec<f64> = (0..3).map(|row| auto_trains(trip[ROW_SLOT[row]], 240).min(week[row]) as f64).collect();
    assert_eq!(weekend_of(&a, id), want);
    assert!(want.iter().zip(week).all(|(w, k)| *w <= k as f64), "{want:?} on weekends, {week:?} on weekdays: never more under 100%");
}

/// T-3521: a headway line's weekends run the weekend headway, its trains standing at the ends for
/// the rest, as its weekdays keep theirs; the weekdays are left to the bit. Counts set by hand run
/// as a count line's. One whose weekend count is its weekday count (one train) still runs the
/// weekend headway: 15 minutes at 70% is 21 minutes.
#[test]
fn t3521_a_headway_weekend_runs_its_headway() {
    let (mut a, id) = line_api();
    let runs_every = |a: &TrackApi, what: &str, h: [f64; 3]| {
        let rest = a.line_tph_rest(id);
        for lev in 0..3 {
            let run = 3600.0 / rest[lev] as f64;
            assert!(run >= h[lev] - 0.5 && run <= h[lev] * 1.005 + 0.5, "{what}: every {run:.1} s at level {lev}, set {} s", h[lev]);
        }
    };
    // the first keeps the line's trains (T-752), the second takes the headway's
    assert_eq!(a.set_auto_headway(id, 480, 480, 480), 0, "{}", a.issues());
    assert_eq!(a.set_auto_headway(id, 480, 480, 480), 0, "{}", a.issues());
    let week = a.w.net.line_tph[id as usize].map(f32::to_bits);
    assert!(slots_to_rows(a.w.net.line_tph[id as usize]).iter().all(|&t| (3600.0 / t as f64 - 480.0).abs() < 2.0), "the weekdays every 8 minutes: {:?}", a.w.net.line_tph[id as usize]);
    let trip = a.w.svc.lines[id as usize].round_trip;
    assert!(slots_to_rows(trip).iter().all(|&t| t > 600.0), "a round trip of a few headways: {trip:?}");
    // 8 minutes at 70% is 11:26, down to 11 minutes; at 150%, 5:20, down to 5
    for (share, h) in [(70, 660.0), (50, 960.0), (150, 300.0)] {
        assert_eq!(a.set_line_weekend_share(id, share), 0, "{}", a.issues());
        runs_every(&a, &format!("{share}%"), [h; 3]);
        assert_eq!(a.w.net.line_tph[id as usize].map(f32::to_bits), week, "{share}%: the weekdays as they were");
    }
    // a weekday edit keeps the weekend service on the weekend headways (`mirror_weekend`)
    assert_eq!(a.set_auto_headway(id, 480, 480, 600), 0, "{}", a.issues());
    runs_every(&a, "150% after a weekday edit", [300.0, 300.0, 360.0]);
    let more = a.w.net.line_trains[id as usize].unwrap().map(|x| x + 2);
    assert_eq!(a.set_line_row_weekend(id, vec![more[0], more[1], more[2]], vec![]), 0, "{}", a.issues());
    let rest = a.line_tph_rest(id);
    assert!((0..3).all(|lev| rest[lev] > a.w.net.line_tph[id as usize][ROW_SLOT[lev]] * 1.2), "two trains more run more often: {rest:?}");

    let (mut a, id) = line_api();
    // the first keeps the line's trains (T-752), the second takes the headway's
    assert_eq!(a.set_auto_headway(id, 900, 900, 900), 0, "{}", a.issues());
    assert_eq!(a.set_auto_headway(id, 900, 900, 900), 0, "{}", a.issues());
    assert_eq!(a.w.net.line_trains[id as usize], Some([1, 1, 1]));
    let week = a.w.net.line_tph[id as usize].map(f32::to_bits);
    assert_eq!(a.set_line_weekend_share(id, 70), 0, "{}", a.issues());
    assert_eq!(a.line_weekend(id), vec![70.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0]);
    assert!(a.w.net.rest_solved);
    let rest = a.line_tph_rest(id);
    assert!(rest.iter().all(|&t| (3600.0 / t as f64 - 1260.0).abs() < 1.0), "{rest:?}");
    assert_eq!(a.w.net.line_tph[id as usize].map(f32::to_bits), week);
}

/// T-3557: a headway line's weekends stepped to a headway by hand run that headway, not the round
/// trip over the trains set (shorter than it by up to a train's share), and a count edit at another
/// level keeps it; a percent drops it; it saves and loads.
#[test]
fn t3557_a_stepped_weekend_headway_is_run_t8484_growth_and_mode_switches() {
    let (mut a, id) = line_api();
    assert_eq!(a.set_auto_headway(id, 480, 480, 480), 0, "{}", a.issues());
    assert_eq!(a.set_auto_headway(id, 480, 480, 480), 0, "{}", a.issues());
    let trip = a.w.svc.lines[id as usize].round_trip[0];
    // a headway the round trip does not divide: whole trains for it run it faster than it
    let h = (trip / 1.7).round() as u32;
    assert!(h > 300, "a headway the track allows: {h} s over a round trip of {trip} s");
    let n = (trip / h as f64).ceil() as u32;
    assert!(trip / n as f64 + 1.0 < h as f64, "the count alone runs faster than {h} s: {} s", trip / n as f64);
    // stepping the High level alone leaves the other two at the headway they ran (their trains
    // would otherwise run their own faster rate)
    let rest0 = a.line_tph_rest(id);
    let m = a.w.net.line_trains[id as usize].unwrap();
    assert_eq!(a.set_line_row_weekend(id, vec![n, m[1], m[2]], vec![h, 0, 0]), 0, "{}", a.issues());
    let rest1 = a.line_tph_rest(id);
    assert!((3600.0 / rest1[0] as f64 - h as f64).abs() <= 0.005 * h as f64 + 0.5, "High every {h} s: {}", 3600.0 / rest1[0] as f64);
    assert!((1..3).all(|lev| (rest1[lev] - rest0[lev]).abs() <= 0.005 * rest0[lev]), "the other levels as they ran: {rest0:?} then {rest1:?}");
    assert_eq!(a.set_line_row_weekend(id, vec![n, n, n], vec![h, h, h]), 0, "{}", a.issues());
    let run = |a: &TrackApi, lev: usize| 3600.0 / a.line_tph_rest(id)[lev] as f64;
    assert!((0..3).all(|lev| (run(&a, lev) - h as f64).abs() <= 0.005 * h as f64 + 0.5), "every {h} s: {} {} {}", run(&a, 0), run(&a, 1), run(&a, 2));
    assert_eq!(a.line_weekend(id)[5..], [h as f64; 3]);
    // a count edit at one level drops that level's headway only
    assert_eq!(a.set_line_row_weekend(id, vec![n + 1, n, n], vec![]), 0, "{}", a.issues());
    assert_eq!(a.line_weekend(id)[5..], [0.0, h as f64, h as f64]);
    assert!(run(&a, 0) < h as f64 - 1.0, "that level runs its trains' own rate");
    // the headways save and load
    assert_eq!(a.set_line_row_weekend(id, vec![n, n, n], vec![h, h, h]), 0, "{}", a.issues());
    let mut b = TrackApi::new(-73.985, 40.758, true);
    assert!(b.load(&a.save()));
    assert_eq!(b.line_weekend(id), a.line_weekend(id));
    // a percent drops them
    assert_eq!(a.set_line_weekend_share(id, 70), 0, "{}", a.issues());
    assert_eq!(a.line_weekend(id)[5..], [0.0; 3]);

    t8484_a_weekend_headway_set_by_hand_keeps_its_headway_when_the_line_grows();
    t8484_matching_weekend_headways_keep_their_trains_on_switch_to_counts();
    t8484_switching_back_to_headways_after_growing_on_counts_keeps_weekend_trains();
    t8484_stopped_line_keeps_its_manual_weekend_headways_and_trains();
    t8484_a_cut_row_remembers_and_goes_back();
    t8484_part_of_the_room();
    t8484_a_cut_weekend_gets_its_percent_back();
    t8484_the_memory_through_save_copy_and_delete();
}

/// The fleet is the most trains a line runs on either kind of day at any level, so more weekend
/// trains are bought, and a weekday count lowered below the weekend's frees no trains.
#[test]
fn the_fleet_is_the_most_of_either_kind_of_day() {
    let (mut a, id) = six_train_line();
    let cars = cars_needed(&a.w)[0];
    assert_eq!(a.set_line_row_weekend(id, vec![6, 2, 2], vec![]), 0, "{}", a.issues());
    assert_eq!(cars_needed(&a.w)[0], cars * 3, "six trains on a weekend, two on weekdays");
    assert_eq!(a.set_train_counts(id, 1, 1, 1), 0, "{}", a.issues());
    assert_eq!(cars_needed(&a.w)[0], cars * 3, "a weekday cut keeps the weekend's six trains");
    assert_eq!(a.set_line_row_weekend(id, vec![1, 1, 1], vec![]), 0, "{}", a.issues());
    assert_eq!(cars_needed(&a.w)[0], cars / 2, "one train every day");
    let (mut a, id) = line_api();
    assert_eq!(a.set_line_weekend_share(id, 200), 0, "{}", a.issues());
    assert_eq!(cars_needed(&a.w)[0], cars * 2, "twice the weekdays'");
    assert_eq!(a.set_line_row_weekend(id, vec![1, 1, 0], vec![]), 0, "{}", a.issues());
    assert_eq!(cars_needed(&a.w)[0], cars, "fewer at the weekend: the weekdays' fleet");
}

/// Trips over six of local day `day`'s busiest hours, as `trips` gives them, as bits (a trip that
/// leaves service has NaN for its next departure; the line's local time is New York's, a few hours
/// behind game time).
fn day_trips(a: &TrackApi, day: f64) -> Vec<u32> {
    (0..6).flat_map(|h| a.trips(day * 86400.0 + (14 + h) as f64 * 3600.0)).map(f32::to_bits).collect()
}

fn saturday_trips(a: &TrackApi) -> Vec<u32> {
    day_trips(a, 6.0)
}

fn tuesday_trips(a: &TrackApi) -> Vec<u32> {
    day_trips(a, 2.0)
}

/// Trips in a list from `trips` (four numbers each).
fn count(trips: &[u32]) -> usize {
    trips.len() / 4
}

/// Undo and redo of weekend counts move the weekend's rates and trips back and forth to the bit;
/// removing a line takes its weekend counts with it, and undo brings them back.
#[test]
fn weekend_counts_undo_and_redo_to_the_bit() {
    let (mut a, id) = six_train_line();
    let (w0, sat0, tue0) = (a.line_weekend(id), saturday_trips(&a), tuesday_trips(&a));
    assert_eq!(a.set_line_row_weekend(id, vec![6, 2, 2], vec![]), 0, "{}", a.issues());
    assert!(a.step_is_service(false), "a weekend edit is a service edit");
    let (rates, sat) = (a.line_tph_rest(id), saturday_trips(&a));
    assert!(count(&sat) > count(&sat0), "{} trips with six weekend trains, {} with two", count(&sat), count(&sat0));
    assert_eq!(tuesday_trips(&a), tue0, "Tuesday as it was");
    assert_eq!(a.undo(), 0);
    assert_eq!(a.line_weekend(id), w0);
    assert!(!a.w.net.rest_solved, "every day back on the weekdays'");
    assert_eq!(saturday_trips(&a), sat0);
    assert_eq!(a.redo(), 0);
    assert_eq!(a.line_weekend(id)[2..5], [6.0, 2.0, 2.0]);
    assert_eq!(a.line_tph_rest(id), rates);
    assert_eq!(saturday_trips(&a), sat);

    let (mut a, id) = six_train_line();
    assert_eq!(a.set_line_row_weekend(id, vec![6, 2, 2], vec![]), 0, "{}", a.issues());
    assert_eq!(a.remove_line(id), 0, "{}", a.issues());
    a.settle_owed();
    assert!(a.line_weekend(id).is_empty());
    assert!(!a.w.net.rest_solved, "no line left with weekends of its own");
    assert_eq!(a.undo(), 0);
    assert_eq!(a.line_weekend(id)[2..5], [6.0, 2.0, 2.0]);
    assert!(a.w.net.rest_solved);
}

/// A line's calendar (`set_line_rows`) makes a weekday a public holiday: that day runs the weekend
/// trains, and taking the holiday off puts the weekday's back. A save keeps the weekend counts and
/// their settled rates, so a reload runs the same trips on a Saturday and on the holiday (the
/// calendar is not saved: the clock worker sends it again).
#[test]
fn holidays_run_the_weekend_trains_and_load_as_they_ran() {
    let (mut a, id) = line_api();
    assert_eq!(a.set_line_row_weekend(id, vec![6, 2, 0], vec![]), 0, "{}", a.issues());
    // local Tuesday (day 2) a public holiday
    let rows = [id as f64, 3.0, 1.0, 0.0, 2.0, 1.0, 3.0, 0.0];
    a.set_line_rows(rows.to_vec());
    let (sat, hol) = (saturday_trips(&a), tuesday_trips(&a));
    assert_eq!(sat, hol, "the holiday runs the weekend's trains");
    let mut b = TrackApi::new(-73.985, 40.758, true);
    assert!(b.load(&a.save()));
    b.set_line_rows(rows.to_vec());
    assert_eq!(b.w.net.rest_solved, a.w.net.rest_solved);
    assert_eq!(b.line_tph_rest(id), a.line_tph_rest(id));
    assert_eq!(b.line_weekend(id), a.line_weekend(id));
    assert_eq!(saturday_trips(&b), sat, "Saturday");
    assert_eq!(tuesday_trips(&b), hol, "the holiday");

    // the holiday runs more trains than the weekday, and taken off it puts the weekday's back
    let (mut a, id) = line_api();
    assert_eq!(a.set_line_row_weekend(id, vec![8, 2, 2], vec![]), 0, "{}", a.issues());
    let week = tuesday_trips(&a);
    a.set_line_rows(vec![id as f64, 3.0, 1.0, 0.0, 2.0, 1.0, 3.0, 0.0]);
    let hol = tuesday_trips(&a);
    assert!(count(&hol) > count(&week), "{} trips on the holiday, {} on a Tuesday", count(&hol), count(&week));
    a.set_line_rows(vec![]);
    assert_eq!(tuesday_trips(&a), week);
}

/// A weekend-only line (no weekday trains) runs on Saturday alone, a weekday-only line (no weekend
/// trains) on Tuesday alone.
#[test]
fn weekend_only_and_weekday_only_lines_run_on_their_days() {
    let (mut a, id) = line_api();
    assert_eq!(a.set_line_row_weekend(id, vec![2, 2, 2], vec![]), 0, "{}", a.issues());
    assert_eq!(a.set_train_counts(id, 0, 0, 0), 0, "{}", a.issues());
    assert_eq!(count(&tuesday_trips(&a)), 0, "no trains on a Tuesday");
    assert!(count(&saturday_trips(&a)) > 0, "trains on a Saturday");
    let (mut b, id) = line_api();
    assert_eq!(b.set_line_row_weekend(id, vec![0, 0, 0], vec![]), 0, "{}", b.issues());
    assert!(count(&tuesday_trips(&b)) > 0, "trains on a Tuesday");
    assert_eq!(count(&saturday_trips(&b)), 0, "no trains on a Saturday");
}

/// Weekend counts equal to the weekdays' or a share of 100% cost no settle of their own, and give
/// every day the weekday pattern (`rest_solved` off).
#[test]
fn weekend_counts_equal_to_the_weekdays_settle_nothing_more() {
    let (mut a, id) = line_api();
    let sat = saturday_trips(&a);
    assert_eq!(a.set_line_row_weekend(id, vec![2, 2, 2], vec![]), 0, "{}", a.issues());
    assert!(!a.w.net.rest_solved);
    assert!(!a.w.svc.lattice(&a.w.net, id as usize).unwrap().rest_on);
    assert_eq!(saturday_trips(&a), sat);
    assert_eq!(a.set_line_weekend_share(id, 100), 0, "{}", a.issues());
    assert_eq!(a.w.net.line_weekend[id as usize], Default::default());
    assert_eq!(a.save(), save::encode_with_auto(&a.w.net, &a.auto_xos()));
    assert!(!a.save().windows(4).any(|x| x == b"LWE1"), "the default writes no block");
}

/// One edit sets every line's weekends to a percent, counts set by hand dropped; an undo puts each
/// line back as it was.
#[test]
fn a_percent_for_every_line_is_one_edit() {
    let (mut a, id) = six_train_line();
    assert_eq!(a.set_line_row_weekend(id, vec![6, 2, 2], vec![]), 0, "{}", a.issues());
    assert_eq!(a.set_weekend_share_all(50), 0, "{}", a.issues());
    assert_eq!(a.line_weekend(id), vec![50.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0]);
    assert!(a.step_is_service(false));
    assert_eq!(a.undo(), 0);
    assert_eq!(a.line_weekend(id), vec![100.0, 1.0, 6.0, 2.0, 2.0, 0.0, 0.0, 0.0]);
}

/// T-3521: each kind of day's boarding account runs its own trains: a Saturday's and a Sunday's (a
/// public holiday's too) the weekend's, a weekday's and a superholiday's the weekday's. A weekend's
/// running cost is its own trains': the weekdays' to the bit at 100%, about half at 50%, the
/// weekdays' left as they were.
#[test]
fn t3521_accounts_and_running_costs_per_kind_of_day() {
    use crate::track::boarding::Boarding;
    use crate::track::wasm::test_util::run_hour;
    assert_eq!([0, 1, 2, AWAY, 4, BACK].map(Boarding::kind_row), [WEEKDAYS, WEEKEND, WEEKEND, WEEKDAYS, WEEKDAYS, WEEKDAYS]);
    let (mut a, id) = line_api();
    let deps = |a: &TrackApi, row: usize| {
        let mut v = vec![];
        a.w.svc.run_deps_as(&a.w.net, id as usize, 0, 2.0 * 86400.0, 3.0 * 86400.0, Some(row), &mut v);
        v.len()
    };
    let (wk0, we0) = (deps(&a, WEEKDAYS), deps(&a, WEEKEND));
    assert_eq!(wk0, we0, "the same trains every day at 100%");
    assert_eq!(a.set_line_row_weekend(id, vec![6, 2, 2], vec![]), 0, "{}", a.issues());
    assert_eq!(deps(&a, WEEKDAYS), wk0, "the weekday account's trains as they were");
    assert!(deps(&a, WEEKEND) > we0, "{} weekend departures with six trains, {we0} with two", deps(&a, WEEKEND));

    // two trains at every level, well within what the track takes (more are held, at the same rate)
    let (mut a, id) = line_api();
    let periods = [0, 3, 4];
    let week = periods.map(|q| run_hour(&a, q));
    for (q, week) in periods.into_iter().zip(week) {
        assert_eq!(run_hour(&a, 5 + q).to_bits(), week.to_bits(), "period {q} at 100%");
    }
    assert_eq!(a.set_line_weekend_share(id, 50), 0, "{}", a.issues());
    for (q, week) in periods.into_iter().zip(week) {
        assert_eq!(run_hour(&a, q).to_bits(), week.to_bits(), "period {q}'s weekdays");
        let r = run_hour(&a, 5 + q) / week;
        assert!(r > 0.4 && r < 0.65, "period {q}: a weekend costs {r} of a weekday at 50%");
    }
}

/// Trains finishing after service ends are in the rate of the period before (docs/track-and-service.md "Fares and the
/// ledgers"), per kind of day.
#[test]
fn a_periods_run_rate_has_the_trains_finishing_after_service_ends() {
    let (evening, night) = (3, 4);
    let check = |a: &TrackApi, id: u32, dry: [bool; 2]| {
        let (n, l, slots, rates) = (&a.w.net, id as usize, a.w.net.period_slot(), a.line_run_rates(id));
        let s = &a.w.svc.lines[l];
        let train = TrainType::Train.spec();
        let trip = s.lap_m() / 1000.0 * (train.run_train_km + s.cars as f64 * train.run_car_km) * ECONOMY * (1.0 - s.saving());
        let half_run_h = (s.runs[0].prof[MEDIUM].duration + s.runs[1].prof[MEDIUM].duration) / 4.0 / 3600.0;
        assert!(half_run_h > 0.0);
        for (row, dry) in dry.into_iter().enumerate() {
            assert_eq!(n.line_tph_on(l, row, slots[night]) == 0.0, dry, "kind of day {row}'s night");
            for q in 0..5 {
                let plain = n.line_tph_on(l, row, slots[q]) as f64 * trip;
                assert!(q == night || plain > 0.0, "kind of day {row}, period {q} runs");
                let want = if dry && q == evening { plain * (1.0 + half_run_h / 4.0) } else { plain };
                let got = rates[row * 5 + q];
                assert!((got - want).abs() < 1e-9 * want.max(1.0), "kind of day {row}, period {q}: {got}, not {want}");
            }
        }
    };
    let (mut a, id) = line_api();
    check(&a, id, [false, false]);
    assert_eq!(a.set_line_row_weekend(id, vec![2, 2, 0], vec![]), 0, "{}", a.issues());
    check(&a, id, [false, true]);
    let (mut a, id) = line_api();
    assert_eq!(a.set_train_counts(id, 2, 2, 0), 0, "{}", a.issues());
    check(&a, id, [true, true]);
}

fn long_line() -> (TrackApi, u32, [u32; 3]) {
    use crate::track::wasm::test_util::{at_node, ends, free, node_near};
    // Build Mid's turnback before extending the line so cutting it back leaves a running service.
    let (mut a, id) = line_between(1500.0);
    let short = a.line_stops(id);
    let route = ends(at_node(&a, node_near(&a, 1500.0, 0.0)), free(18000.0, 0.0));
    assert_eq!(a.add_route(&route, &[], 2, false), 0, "{}", a.issues());
    let east_n = node_near(&a, 18000.0, 0.0);
    let east = crate::track::wasm::test_util::tool_station(&mut a, east_n, 200, "East");
    let stops = [short[0], short[1], east];
    assert_eq!(a.set_stops(id, &stops), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    (a, id, stops)
}

fn t8484_a_weekend_headway_set_by_hand_keeps_its_headway_when_the_line_grows() {
    let (mut a, id, stops) = long_line();
    assert_eq!(a.set_stops(id, &stops[..2]), 0, "{}", a.issues());
    run_every(&mut a, id, vec![900; 3]);
    assert_eq!(a.set_line_row_weekend(id, vec![1, 0, 0], vec![600, 0, 0]), 0, "{}", a.issues());
    assert_eq!(a.set_line_row_weekend(id, vec![1, 1, 0], vec![]), 0, "{}", a.issues());
    assert_eq!(first_row_tph(&a, id)[WEEKEND], 6.0);
    assert_eq!(a.set_stops(id, &stops), 0, "{}", a.issues());
    a.settle_owed();
    assert_eq!(first_row_tph(&a, id)[WEEKEND], 6.0);
    let trains = weekend_of(&a, id);
    assert!(trains[0] > 1.0);
    assert_eq!(trains[1..], [1.0, 0.0]);

    let good = runs_and_boxes(&a, id);
    let l = id as usize;
    a.w.net.line_tph_rest[l][ROW_SLOT[0]] = (3600.0 / a.w.svc.lines[l].round_trip[ROW_SLOT[0]]) as f32;
    for pass in 0..2 {
        assert_eq!(a.w.stale_weekend_lines(), if pass == 0 { vec![id] } else { vec![] });
        let bytes = a.save();
        assert!(a.load(&bytes));
        assert_eq!(runs_and_boxes(&a, id), good);
    }

    assert_eq!(a.set_line_row_trains(id, vec![2; 3]), 0, "{}", a.issues());
    a.w.net.line_weekend[l].counts = Some([1, 1, 0]);
    a.w.net.line_weekend[l].headways = [600; 3];
    assert_eq!(weekend_of(&a, id), vec![1.0, 1.0, 0.0]);
}

fn t8484_matching_weekend_headways_keep_their_trains_on_switch_to_counts() {
    let (mut a, id, stops) = long_line();
    assert_eq!(a.set_stops(id, &stops[..2]), 0, "{}", a.issues());
    run_every(&mut a, id, vec![600; 3]);
    assert_eq!(a.set_line_row_weekend(id, vec![1; 3], vec![600; 3]), 0, "{}", a.issues());
    assert_eq!(a.set_stops(id, &stops), 0, "{}", a.issues());
    a.settle_owed();
    let trains = a.line_row_trains(id);
    assert!(trains[0] > 1);
    let weekend: Vec<_> = trains.iter().map(|&n| n as f64).collect();
    assert_eq!(weekend_of(&a, id), weekend);
    let before = runs_and_boxes(&a, id);
    assert_eq!(a.clear_auto_headway(id), 0, "{}", a.issues());
    assert_eq!(a.line_row_trains(id), trains);
    assert_eq!(weekend_of(&a, id), weekend);
    assert_eq!(a.line_weekend(id)[5..], [0.0; 3]);
    assert_eq!(a.undo(), 0);
    assert_eq!(runs_and_boxes(&a, id), before);
    assert_eq!(a.set_stops(id, &stops[..1]), 0, "{}", a.issues());
    a.settle_owed();
    assert_eq!(weekend_of(&a, id), weekend);
    assert_eq!(a.clear_auto_headway(id), 0, "{}", a.issues());
    assert_eq!(a.set_stops(id, &stops), 0, "{}", a.issues());
    a.settle_owed();
    assert_eq!(weekend_of(&a, id), weekend);
}

fn t8484_switching_back_to_headways_after_growing_on_counts_keeps_weekend_trains() {
    let (mut a, id, stops) = long_line();
    assert_eq!(a.set_stops(id, &stops[..2]), 0, "{}", a.issues());
    run_every(&mut a, id, vec![900; 3]);
    assert_eq!(a.set_line_row_weekend(id, vec![1; 3], vec![600; 3]), 0, "{}", a.issues());
    assert_eq!(a.set_line_row_trains(id, a.line_row_trains(id)), 0, "{}", a.issues());
    assert_eq!(a.set_stops(id, &stops), 0, "{}", a.issues());
    a.settle_owed();
    assert_eq!(weekend_of(&a, id), vec![1.0; 3]);
    let trip = a.w.svc.lines[id as usize].round_trip[ROW_SLOT[0]];
    assert_eq!(a.set_line_row_headways(id, vec![trip.ceil() as u32; 3]), 0, "{}", a.issues());
    assert_eq!(weekend_of(&a, id), vec![1.0; 3]);
}

fn t8484_stopped_line_keeps_its_manual_weekend_headways_and_trains() {
    let (mut a, id) = six_train_line();
    let l = id as usize;
    let stops = a.line_stops(id);
    run_every(&mut a, id, vec![900; 3]);
    let n = auto_trains(a.w.svc.lines[l].round_trip[ROW_SLOT[0]], 600);
    assert!(n > 0);
    assert_eq!(a.set_line_row_weekend(id, vec![n; 3], vec![600; 3]), 0, "{}", a.issues());
    let schedule = |a: &TrackApi| (a.line_row_trains(id), a.line_row_headways(id), a.line_row_weekend(id));
    let before = schedule(&a);
    let stored = a.w.net.line_weekend[l];
    for reload in [false, true] {
        assert_eq!(a.set_stops(id, &stops[..1]), 0, "{}", a.issues());
        a.settle_owed();
        assert_eq!(a.w.svc.lines[l].round_trip[ROW_SLOT[0]], 0.0);
        if reload {
            let bytes = a.save();
            assert!(a.load(&bytes));
        }
        assert_eq!(a.w.net.line_weekend[l], stored, "stored while stopped, reload {reload}");
        assert_eq!(schedule(&a), before, "shown while stopped, reload {reload}");
        assert_eq!(a.set_stops(id, &stops), 0, "{}", a.issues());
        a.settle_owed();
        assert!(a.w.svc.lines[l].running);
        assert_eq!(schedule(&a), before, "repaired, reload {reload}");
        assert_eq!(first_row_tph(&a, id)[WEEKEND], 6.0);
    }
}

/// `long_line` every 300 s and a copy of it with 6 trains, both cut as the East terminal goes down to one track.
fn cut_lines(owed: bool) -> (TrackApi, [u32; 2], [u32; 3]) {
    let (mut a, x, stops) = long_line();
    crate::track::tests::terminals_at_dead_ends(&mut a.w);
    a.reset_kept();
    run_every(&mut a, x, vec![300; 3]);
    let b = second_line(&mut a, x);
    assert_eq!(a.set_line_row_trains(b, vec![6; 3]), 0, "{}", a.issues());
    assert_eq!((a.line_row_headways(x), a.line_row_trains(b)), (vec![300; 3], vec![6; 3]), "both fit");
    a.set_answer_first(owed);
    assert_eq!(a.set_station_tracks(stops[2], true), 0, "{}", a.issues());
    (a, [x, b], stops)
}

/// The East terminal as it was before `cut_lines`.
fn room_back(a: &mut TrackApi, stop: u32) {
    assert_eq!(a.set_station_tracks(stop, false), 0, "{}", a.issues());
    assert_eq!(a.set_station_upgrade(&[stop], crate::track::upgrades::TERMINAL, true), 0, "{}", a.issues());
    a.settle_owed();
}

type RowsAndLost = [(Vec<u32>, Vec<u32>, Vec<u64>, Vec<i32>); 2];
fn boxes_and_lost(a: &TrackApi, lines: [u32; 2]) -> RowsAndLost {
    lines.map(|l| {
        let (_, headways, trains, weekends) = runs_and_boxes(a, l);
        (headways, trains, weekends, a.line_rows_lost(l))
    })
}

/// Without a headway line's trains, which follow its round trip (shorter once a terminal is less busy).
fn boxes_only(rows: &RowsAndLost) -> RowsAndLost {
    rows.clone().map(|(headways, mut trains, mut weekends, lost)| {
        if !headways.is_empty() {
            trains.clear();
            weekends.drain(2..5);
        }
        (headways, trains, weekends, lost)
    })
}

fn t8484_a_cut_row_remembers_and_goes_back() {
    for owed in [false, true] {
        let (mut a, [x, b], stops) = cut_lines(owed);
        if owed {
            assert_eq!(a.undo(), 0);
            a.settle_owed();
            assert_eq!((a.line_row_headways(x), a.line_row_trains(b)), (vec![300; 3], vec![6; 3]));
            assert!(a.line_rows_lost(x).is_empty() && a.line_rows_lost(b).is_empty(), "undone while still calculating");
            assert_eq!(a.redo(), 0);
        }
        a.settle_owed();
        assert!(a.line_row_headways(x)[0] > 300 && a.line_row_trains(b)[0] < 6);
        assert_eq!(a.line_rows_lost(x), [-300, -300, -300, 0, 0, 0, 0]);
        assert_eq!(a.line_rows_lost(b), [6, 6, 6, 0, 0, 0, 0]);
        let full = boxes_and_lost(&a, [x, b]);
        room_back(&mut a, stops[2]);
        let cut = boxes_and_lost(&a, [x, b]);
        assert_eq!(boxes_only(&cut), boxes_only(&full), "nothing goes up by itself");
        assert_eq!(a.set_line_row_headways(x, vec![300; 3]), 0, "{}", a.issues());
        assert_eq!(a.set_line_row_trains(b, vec![6; 3]), 0, "{}", a.issues());
        let back = boxes_and_lost(&a, [x, b]);
        assert_eq!((&back[0].0, &back[1].1), (&vec![300; 3], &vec![6; 3]));
        assert!(back.iter().all(|l| l.3.is_empty()), "{back:?}");
        for _ in 0..2 { assert_eq!(a.undo(), 0); }
        assert_eq!(boxes_and_lost(&a, [x, b]), cut, "undone");
        for _ in 0..2 { assert_eq!(a.redo(), 0); }
        assert_eq!(boxes_and_lost(&a, [x, b]), back, "redone");
    }
}

fn t8484_part_of_the_room() {
    let (mut a, [x, b], _) = cut_lines(false);
    let cut = a.line_row_headways(x)[0];
    let lost = a.line_rows_lost(x);
    assert_eq!(a.set_line_row_headways(x, vec![300; 3]), 0, "{}", a.issues());
    assert_eq!((a.line_row_headways(x), a.line_rows_lost(x)), (vec![cut; 3], lost.clone()), "no room yet");
    let fewer = a.line_row_trains(b)[0] - 1;
    assert_eq!(a.set_line_row_trains(b, vec![fewer; 3]), 0, "{}", a.issues());
    assert!(a.line_rows_lost(b).is_empty(), "another number typed");
    assert_eq!(a.set_line_row_headways(x, vec![300; 3]), 0, "{}", a.issues());
    let some = a.line_row_headways(x)[0];
    assert!(some > 300 && some < cut, "{some} s, cut to {cut} s");
    assert_eq!(a.line_rows_lost(x), lost, "part of the way");
    assert_eq!(a.set_line_row_headways(x, vec![900, some, some]), 0, "{}", a.issues());
    assert_eq!(a.line_rows_lost(x), [0, -300, -300, 0, 0, 0, 0], "another number typed in one row");
    assert_eq!(a.set_line_row_headways(x, vec![60, some, some]), 0, "{}", a.issues());
    assert!(a.line_row_headways(x)[0] > 60);
    assert_eq!(a.line_rows_lost(x)[0], 0, "a number asked for and not reached was never the row's");
    assert_eq!(a.clear_auto_headway(x), 0, "{}", a.issues());
    assert!(a.line_rows_lost(x).is_empty(), "switched to train counts");
}

fn t8484_a_cut_weekend_gets_its_percent_back() {
    let (mut a, x, stops) = long_line();
    crate::track::tests::terminals_at_dead_ends(&mut a.w);
    a.reset_kept();
    run_every(&mut a, x, vec![360; 3]);
    assert_eq!(a.set_line_weekend_share(x, 200), 0, "{}", a.issues());
    let was = boxes_and_lost(&a, [x, x]);
    assert_eq!(was[0].2[..2], [200f64, 0.0].map(f64::to_bits), "the weekends follow the percent");
    assert_eq!(a.set_station_tracks(stops[2], true), 0, "{}", a.issues());
    a.settle_owed();
    let lost = [0, 0, 0, -180, -180, -180, 200];
    let full = boxes_and_lost(&a, [x, x]);
    assert_eq!((a.line_row_headways(x), a.line_row_weekend(x)[1]), (vec![360; 3], 1.0), "only the weekends are cut");
    assert_eq!(a.line_rows_lost(x), lost);
    assert_eq!(a.set_line_weekend_share(x, 200), 0, "{}", a.issues());
    assert_eq!(boxes_and_lost(&a, [x, x]), full, "no room yet");
    room_back(&mut a, stops[2]);
    let cut = boxes_and_lost(&a, [x, x]);
    assert_eq!(boxes_only(&cut), boxes_only(&full), "nothing goes up by itself");
    assert_eq!(a.set_line_weekend_share(x, 200), 0, "{}", a.issues());
    assert_eq!(boxes_and_lost(&a, [x, x]), was, "the percent again");
    assert_eq!(a.undo(), 0);
    assert_eq!(boxes_and_lost(&a, [x, x]), cut, "undone");
    let (n, h) = (a.line_row_weekend(x)[2] as u32, a.line_row_weekend(x)[5] as u32);
    assert_eq!(a.set_line_row_weekend(x, vec![n; 3], vec![900, h, h]), 0, "{}", a.issues());
    assert_eq!(a.line_rows_lost(x), [0, 0, 0, 0, -180, -180, 0], "a weekend row typed by hand leaves the percent");
}

fn t8484_the_memory_through_save_copy_and_delete() {
    for owed in [false, true] {
        let (mut a, [x, b], _) = cut_lines(false);
        let cut = boxes_and_lost(&a, [x, b]);
        let mut saves = vec![];
        for _ in 0..2 {
            let bytes = a.save();
            assert!(a.load(&bytes));
            assert_eq!(boxes_and_lost(&a, [x, b]), cut, "loaded");
            saves.push(bytes);
        }
        assert!(saves[0] == saves[1], "two loads leave the same save");
        let empty = second_line(&mut a, x);
        assert!(a.line_rows_lost(empty).is_empty(), "a copy has none of its source's");
        a.set_answer_first(owed);
        let c = a.new_line_id();
        assert_eq!(a.copy_line(x, c, "C".into(), None, Some(vec![300; 3]), None), 0, "{}", a.issues());
        a.settle_owed();
        assert_ne!(a.line_row_headways(c), [300; 3]);
        assert_eq!(a.line_rows_lost(c)[..3], [-300; 3], "a copy keeps the headway it asked for");
        let before = boxes_and_lost(&a, [x, b]);
        assert_eq!(a.remove_line(x), 0, "{}", a.issues());
        assert!(a.line_rows_lost(x).is_empty());
        if !owed { a.settle_owed(); }
        assert_eq!(a.undo(), 0);
        a.settle_owed();
        assert_eq!(boxes_and_lost(&a, [x, b]), before, "deleted and undone, owed {owed}");

        // a count line with headways left from before, running as many trains as it had on weekends and more on weekdays
        let net = &mut a.w.net;
        net.line_weekend[b as usize] = crate::track::net::Weekend { counts: Some([3; 3]), headways: [600; 3], ..Default::default() };
        let three = crate::track::params::places([3; 3], [0; 2]);
        net.put_lost(b, crate::track::net::LostRows { week: three, rest: three, ..Default::default() });
        let bytes = a.save();
        assert!(a.load(&bytes));
        assert!(a.line_row_trains(b)[0] > 3 && a.line_rows_lost(b).is_empty(), "{:?}", a.line_rows_lost(b));
    }
}

fn assert_cut_back(a: &TrackApi, id: u32, stops: [u32; 3], old: u32) {
    assert_eq!(a.line_stops(id), stops[..2]);
    assert!(!a.line_broken(id));
    assert!(!a.line_path(id).is_empty());
    assert!(old > 2, "count before cut: {old}");
}

fn row_caps(a: &TrackApi, id: u32) -> Vec<u32> {
    a.line_row_held(id).chunks(service::HELD_STRIDE).map(|row| row[service::HELD_CAP] as u32).collect()
}

/// Trains an hour line `id` runs in its first row, on weekdays and on weekends.
fn first_row_tph(a: &TrackApi, id: u32) -> [f64; 2] {
    [WEEKDAYS, WEEKEND].map(|row| a.w.net.line_tph_on(id as usize, row, ROW_SLOT[0]) as f64)
}

/// What line `id` runs and is set to: every rate, headway and count, weekends' too, to the bit.
fn runs_and_boxes(a: &TrackApi, id: u32) -> (Vec<u32>, Vec<u32>, Vec<u32>, Vec<u64>) {
    let rates = a.w.net.slots().flat_map(|s| [WEEKDAYS, WEEKEND].map(|row| a.w.net.line_tph_on(id as usize, row, s).to_bits())).collect();
    (rates, a.line_row_headways(id), a.line_row_trains(id), a.line_row_weekend(id).into_iter().map(f64::to_bits).collect())
}

/// Line `id`, on headways, keeps what it had (`was`): its boxes, and its rates within the slack a headway has. Its trains
/// follow its round trip, which other lines on its track lengthen.
fn assert_keeps(a: &TrackApi, id: u32, was: &([f64; 2], Vec<u32>), what: &str) {
    let now = (first_row_tph(a, id), a.line_row_headways(id));
    assert!(now.1 == was.1 && now.0.iter().zip(was.0).all(|(n, w)| (n - w).abs() <= 0.005 * w), "{what}: {now:?}, not {was:?}");
}

/// Line `id`'s first headway box is the headway it runs, rounded up to 5 s.
fn assert_box_runs(a: &TrackApi, id: u32, what: &str) {
    let (h, runs) = (a.line_row_headways(id)[0] as f64, 3600.0 / first_row_tph(a, id)[0]);
    assert!((runs - h).abs() <= 5.0 + 0.005 * h, "{what}: the box has {h} s, trains run every {runs} s");
}

/// Line `id` on `headways` with the trains they take: the first set only switches it from counts, keeping its trains.
fn run_every(a: &mut TrackApi, id: u32, headways: Vec<u32>) {
    for _ in 0..2 { assert_eq!(a.set_line_row_headways(id, headways.clone()), 0, "{}", a.issues()); }
}

/// An empty copy of line `id` on the same track.
fn second_line(a: &mut TrackApi, id: u32) -> u32 {
    let copy = a.new_line_id();
    assert_eq!(a.copy_line(id, copy, "B".into(), None, None, None), 0, "{}", a.issues());
    a.settle_owed();
    copy
}

/// A planned station halfway along `long_line`'s long stretch, which no line stops at.
fn station_midway(a: &mut TrackApi) -> u32 {
    let e = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e) && a.w.net.edge_len[e as usize] > 10000.0).unwrap();
    assert_eq!(a.add_station(2, e, 9000.0, 0.0, 200, "M".into()), 0, "{}", a.issues());
    a.last_stations()[0]
}

#[test]
fn t7517_a_second_line_on_full_track_gets_none() {
    let (mut a, x, _) = long_line();
    run_every(&mut a, x, vec![120; 3]);
    assert_box_runs(&a, x, "alone");
    assert!(a.line_row_headways(x)[0] >= 240, "{:?}", a.line_row_headways(x));
    let was = (first_row_tph(&a, x), a.line_row_headways(x));
    let b = second_line(&mut a, x);
    for _ in 0..2 {
        assert_eq!(a.set_line_row_headways(b, vec![300; 3]), 0, "{}", a.issues());
        assert_eq!((a.line_row_headways(b), a.line_row_trains(b)), (vec![0; 3], vec![0; 3]));
        assert_eq!(first_row_tph(&a, b), [0.0; 2]);
        assert_keeps(&a, x, &was, "the first line");
    }
}

#[test]
fn t7517_a_second_line_gets_the_room_left() {
    let (mut a, x, _) = long_line();
    run_every(&mut a, x, vec![240; 3]);
    let alone = first_row_tph(&a, x)[0];
    run_every(&mut a, x, vec![600; 3]);
    let was = (first_row_tph(&a, x), a.line_row_headways(x));
    let b = second_line(&mut a, x);
    run_every(&mut a, b, vec![240; 3]);
    assert_keeps(&a, x, &was, "the first line");
    let sum = first_row_tph(&a, x)[0] + first_row_tph(&a, b)[0];
    assert!(sum <= 1.001 * alone && sum > 0.97 * alone, "{sum} an hour together, {alone} alone");
    assert_box_runs(&a, b, "the second line");
    assert!(a.line_held(b)[0] < 1.0, "no whole train waits: {:?}", a.line_held(b));
}

#[test]
fn t7517_freed_room_goes_to_who_asks_for_it() {
    let (mut a, x, _) = long_line();
    run_every(&mut a, x, vec![480; 3]);
    let b = second_line(&mut a, x);
    run_every(&mut a, b, vec![480; 3]);
    let was = (first_row_tph(&a, b), a.line_row_headways(b));
    run_every(&mut a, x, vec![720; 3]);
    assert_keeps(&a, b, &was, "a line does not speed up by itself");
    run_every(&mut a, b, vec![240; 3]);
    let more = (first_row_tph(&a, b), a.line_row_headways(b));
    assert!(a.line_row_headways(b)[0] < 400, "it takes the room it asks for: {:?}", a.line_row_headways(b));
    assert_eq!(a.line_row_headways(x), [720; 3]);
    run_every(&mut a, x, vec![480; 3]);
    assert!(a.line_row_headways(x)[0] > 650, "that room is gone: {:?}", a.line_row_headways(x));
    assert_box_runs(&a, x, "the first line again");
    assert_keeps(&a, b, &more, "the second line");
}

#[test]
fn t7517_blueprints_constructed_together_share_alike_in_either_order() {
    let built = |mid_first: bool| {
        let (mut a, x, stops) = long_line();
        assert_eq!(a.set_line_row_trains(x, vec![0; 3]), 0, "{}", a.issues());
        let mid = station_midway(&mut a);
        let mut lines = [vec![stops[0], mid, stops[2]], vec![stops[0], stops[1], mid, stops[2]]];
        if mid_first { lines.reverse(); }
        let ids = lines.map(|s| {
            let l = a.new_line_id();
            assert_eq!(a.set_line_with_trains(l, &s, 1, 1, 1, 0, 0, "P".into()), 0, "{}", a.issues());
            run_every(&mut a, l, vec![240; 3]);
            l
        });
        for l in ids { assert_eq!(a.line_row_headways(l), [240; 3], "a blueprint keeps its headway"); }
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        let mut got = ids.map(|l| (first_row_tph(&a, l)[0], a.line_row_headways(l)));
        if mid_first { got.reverse(); }
        got
    };
    let (p, q) = (built(false), built(true));
    assert_eq!(p[0].1, p[1].1, "{p:?}");
    assert!((475..=490).contains(&p[0].1[0]), "{p:?}");
    for (p, q) in p.iter().zip(&q) {
        assert!((p.0 - q.0).abs() <= 0.001 * p.0 && p.1 == q.1, "{p:?} against {q:?}");
    }
}

#[test]
fn t7517_lost_room_cuts_every_line_alike_and_undo_puts_it_back() {
    for owed in [false, true] {
        let (mut a, x, stops) = long_line();
        crate::track::tests::terminals_at_dead_ends(&mut a.w); // both platforms at each end
        a.reset_kept();
        run_every(&mut a, x, vec![300; 3]);
        let b = second_line(&mut a, x);
        run_every(&mut a, b, vec![225; 3]);
        assert_eq!(a.set_line_weekend_share(b, 80), 0, "{}", a.issues());
        let state = |a: &TrackApi| [x, b].map(|l| runs_and_boxes(a, l));
        let (was, before) = (state(&a), [x, b].map(|l| first_row_tph(&a, l)[0]));
        a.set_answer_first(owed);
        assert_eq!(a.set_station_tracks(stops[2], true), 0, "{}", a.issues());
        if owed {
            assert_eq!(a.undo(), 0);
            a.settle_owed();
            assert_eq!(state(&a), was, "undone while still calculating");
            assert_eq!(a.redo(), 0);
        }
        a.settle_owed();
        let kept = [0, 1].map(|k| first_row_tph(&a, [x, b][k])[0] / before[k]);
        assert!(kept[0] < 0.9 && (kept[0] - kept[1]).abs() < 0.02 * kept[0], "cut to {kept:?} of what they ran");
        for l in [x, b] { assert_box_runs(&a, l, "cut"); }
        let cut = state(&a);
        assert_eq!(a.undo(), 0);
        a.settle_owed();
        assert_eq!(state(&a), was, "undone");
        assert_eq!(a.redo(), 0);
        a.settle_owed();
        assert_eq!(state(&a), cut, "redone");
    }
}

#[test]
fn t7517_a_line_rerouted_onto_full_track_takes_nothing() {
    let (mut a, x, stops) = long_line();
    // `b` runs on the short stretch only, and the first line fills the rest
    run_every(&mut a, x, vec![600; 3]);
    let b = a.new_line_id();
    assert_eq!(a.set_line_with_trains(b, &stops[..2], 1, 1, 1, 0, 0, "B".into()), 0, "{}", a.issues());
    run_every(&mut a, x, vec![120; 3]);
    let was = (first_row_tph(&a, x), a.line_row_headways(x));
    assert!(first_row_tph(&a, b)[0] > 0.0);
    assert_eq!(a.set_stops(b, &stops), 0, "{}", a.issues());
    a.settle_owed();
    let now = first_row_tph(&a, x);
    assert!((now[0] - was.0[0]).abs() < 0.001 * was.0[0], "{now:?}, not {:?}", was.0);
    assert_eq!(a.line_row_headways(x), was.1);

    // T-7877: a line keeps what it ran when a stop comes off: one waiting for room for its last train gets only what is over
    let (mut a, x, stops) = long_line();
    assert_eq!(a.set_line_row_trains(x, vec![4; 3]), 0, "{}", a.issues());
    let [b, c] = [0; 2].map(|_| second_line(&mut a, x));
    run_every(&mut a, b, vec![720; 3]);
    assert_eq!(a.set_line_weekend_share(b, 80), 0, "{}", a.issues());
    assert_eq!(a.set_line_row_trains(c, vec![40; 3]), 0, "{}", a.issues());
    assert_eq!(a.set_line_weekend_share(c, 200), 0, "{}", a.issues());
    assert!(a.line_held(c)[0] > 0.1, "part of a train waits: {:?}", a.line_held(c));
    let runs = |a: &TrackApi| [x, b, c].map(|l| first_row_tph(a, l));
    let (was, set) = (runs(&a), a.line_row_trains(x));
    assert_eq!(a.set_stops(x, &[stops[0], stops[2]]), 0, "{}", a.issues());
    a.settle_owed();
    let now = runs(&a);
    for (now, was) in now.iter().flatten().zip(was.iter().flatten()) {
        assert!((now - was).abs() <= 0.001 * was, "{now} trains an hour, not {was}");
    }
    assert_eq!(a.line_row_trains(x), set);
    assert_eq!(a.undo(), 0);
    a.settle_owed();

    // T-7859: the stop clicked back takes the click back: every line's rates, trains, route and platforms, as one more edit
    let whole = |a: &TrackApi| [x, b, c].map(|l| (runs_and_boxes(a, l), format!("{:?}", a.w.net.line_data(l))));
    let mid = stops[1];
    let click = |a: &mut TrackApi, settle: bool| {
        assert_eq!(a.toggle_stop(x, mid), 0, "{}", a.issues());
        if settle { a.settle_owed(); }
    };
    let was = whole(&a);
    for (owed, settled) in [(false, true), (true, true), (true, false)] {
        a.set_answer_first(owed);
        click(&mut a, settled);
        a.set_cash(0.0);
        click(&mut a, true);
        a.set_cash(1e9);
        assert_eq!(whole(&a), was, "clicked back, owed {owed}, settled between {settled}");
        assert_eq!(a.undo(), 0);
        a.settle_owed();
        let off = whole(&a);
        assert_eq!(a.line_stops(x), [stops[0], stops[2]]);
        assert_eq!(a.redo(), 0);
        a.settle_owed();
        assert_eq!(whole(&a), was, "redone");
        for _ in 0..2 { assert_eq!(a.undo(), 0); }
        a.settle_owed();
        assert_eq!(whole(&a), was, "both undone");
        assert_ne!(off, was);
    }

    // what the player did in between stays: another platform, a waypoint
    let pinned = |a: &TrackApi| a.line_platforms(x).chunks_exact(7).filter(|r| r[0] as u32 == stops[2] && r[6] == 1.0).map(|r| [r[1] as u32, r[4] as u32]).collect::<Vec<_>>();
    click(&mut a, true);
    let other = a.line_platforms(x).chunks_exact(7).find(|r| r[0] as u32 == stops[2] && r[3] == 0.0).map(|r| [r[1] as u32, r[4] as u32]).expect("another platform at the end");
    assert_eq!(a.platform_stop(x, stops[2], other[0], other[1]), 0, "{}", a.issues());
    assert_eq!(pinned(&a), [other]);
    // (T-8050: the end moves there, and each run still starts where the other one ends)
    let ends = a.w.net.line_runs(x).each_ref().map(|run| run.iter().map(|s| s.node).collect::<Vec<_>>());
    assert_eq!(ends, [[stops[0], stops[2]], [stops[2], stops[0]]]);
    click(&mut a, true);
    assert_eq!((a.line_stops(x), pinned(&a)), (stops.to_vec(), vec![other]));
    for _ in 0..3 { assert_eq!(a.undo(), 0); }
    a.settle_owed();
    click(&mut a, true);
    let long = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e) && a.w.net.edge_len[e as usize] > 10000.0).unwrap();
    assert_eq!(a.add_line_via(x, long, 0, 0.5), 0, "{}", a.issues());
    click(&mut a, true);
    assert_eq!((a.line_stops(x), a.line_vias(x).len()), (stops.to_vec(), 6));
    for _ in 0..3 { assert_eq!(a.undo(), 0); }
    a.settle_owed();
    assert_eq!(whole(&a), was);

    // a waypoint just added and taken out again
    assert_eq!(a.add_line_via(x, long, 0, 0.5), 0, "{}", a.issues());
    a.settle_owed();
    assert_eq!(a.take_place(x, via_at(&a, x, 0)), 0, "{}", a.issues());
    a.settle_owed();
    assert_eq!(whole(&a), was, "the waypoint out again");

    // a station placed and stopped at in one action stays when its stop is clicked off
    let new = station_midway(&mut a);
    a.join_edit(true);
    assert_eq!(a.toggle_stop(x, new), 0, "{}", a.issues());
    a.join_edit(false);
    a.settle_owed();
    assert_eq!(a.toggle_stop(x, new), 0, "{}", a.issues());
    assert!(a.w.net.is_station(new) && !a.line_stops(x).contains(&new));
}

#[test]
fn t7517_counts_stop_at_the_limit() {
    let (mut a, x, _) = long_line();
    // one more than fits is the same as what fits, and one fewer then one more comes back to it
    assert_eq!(a.set_line_row_trains(x, vec![40; 3]), 0, "{}", a.issues());
    let most = a.line_row_trains(x);
    assert!(most[0] > 2 && most[0] < 40, "{most:?}");
    let step = |a: &mut TrackApi, n: u32| {
        assert_eq!(a.set_line_row_trains(x, vec![n; 3]), 0, "{}", a.issues());
        a.line_row_trains(x)
    };
    for (n, want) in [(most[0] + 1, most[0]), (most[0] - 1, most[0] - 1), (most[0], most[0]), (most[0] + 1, most[0])] {
        assert_eq!(step(&mut a, n), [want; 3], "{n} trains");
    }
}

#[test]
fn t7517_headways_and_weekends_stop_at_the_limit() {
    let (mut a, x, _) = long_line();
    run_every(&mut a, x, vec![60; 3]);
    let least = a.line_row_headways(x);
    for (h, want) in [(least[0] - 5, least[0]), (least[0] + 5, least[0] + 5), (least[0], least[0]), (least[0] - 5, least[0])] {
        assert_eq!(a.set_line_row_headways(x, vec![h; 3]), 0, "{}", a.issues());
        assert_eq!(a.line_row_headways(x), [want; 3], "every {h} s");
    }
    // a weekend percent that doesn't fit runs what does, and the weekdays stay
    run_every(&mut a, x, vec![300; 3]);
    let week = (first_row_tph(&a, x)[0], a.line_row_headways(x));
    assert_eq!(a.set_line_weekend_share(x, 200), 0, "{}", a.issues());
    assert_eq!((first_row_tph(&a, x)[0], a.line_row_headways(x)), week);
    let wd = a.w.net.line_weekend[x as usize];
    let run_s = 3600.0 / first_row_tph(&a, x)[1];
    assert_eq!(wd.share, 200, "the percent is kept");
    assert!((wd.headways[0] as f64 - run_s).abs() <= 6.0 && wd.counts.is_some(), "{wd:?}, runs every {run_s} s");
}

#[test]
fn t7517_saving_and_loading_changes_nothing() {
    let (mut a, x, _) = long_line();
    run_every(&mut a, x, vec![450; 3]);
    let b = second_line(&mut a, x);
    run_every(&mut a, b, vec![240; 3]);
    let c = second_line(&mut a, x);
    assert_eq!(a.set_line_row_trains(c, vec![3; 3]), 0, "{}", a.issues());
    assert_eq!(a.set_line_weekend_share(x, 150), 0, "{}", a.issues());
    let set = |a: &TrackApi| [x, b, c].map(|l| (a.line_row_headways(l), a.line_row_trains(l), a.w.net.line_weekend[l as usize]));
    let (was, rates) = (set(&a), [x, b, c].map(|l| first_row_tph(&a, l)));
    for pass in 0..2 {
        let bytes = a.save();
        assert!(a.load(&bytes));
        assert_eq!(set(&a), was, "load {pass}");
        for (l, want) in [x, b, c].into_iter().zip(rates) {
            let got = first_row_tph(&a, l);
            assert!(got.iter().zip(want).all(|(g, w)| (g - w).abs() <= 1e-3 * w), "load {pass}: line {l} runs {got:?}, not {want:?}");
        }
    }
    assert!(!a.take_counts_lowered());
}

/// A save from before the boxes held what runs: each line's saved rates are its place, so a box asking more comes down to
/// them and no other line changes.
#[test]
fn t7517_a_save_asking_more_than_runs_loads_at_what_ran() {
    let (mut a, x, _) = long_line();
    run_every(&mut a, x, vec![600; 3]);
    let b = second_line(&mut a, x);
    run_every(&mut a, b, vec![240; 3]);
    let was = [x, b].map(|l| (first_row_tph(&a, l), a.line_row_headways(l)));
    a.w.net.line_auto[b as usize] = Some([120; 3]);
    a.w.net.line_trains[b as usize] = Some([40; 3]);
    let bytes = a.save();
    assert!(a.load(&bytes) && a.take_counts_lowered());
    for (l, was) in [x, b].into_iter().zip(&was) { assert_keeps(&a, l, was, "loaded"); }
}

/// A loaded save where one line fills the track but for the one train every 5 hours a second line runs, on headways or
/// counts. Returns the two lines and the far end.
fn load_slow_line(headways: bool) -> (TrackApi, [u32; 2], u32) {
    let (mut a, x, stops) = long_line();
    crate::track::tests::terminals_at_dead_ends(&mut a.w); // both platforms at each end
    run_every(&mut a, x, vec![300; 3]);
    let b = second_line(&mut a, x);
    run_every(&mut a, b, vec![60; 3]);
    let full = first_row_tph(&a, x)[0] + first_row_tph(&a, b)[0];
    let net = &mut a.w.net;
    for (l, tph, h, n) in [(x, full - 0.2, None, 40), (b, 0.2, headways.then_some(18000), 1)] {
        let l = l as usize;
        (net.line_auto[l], net.line_trains[l]) = (h.map(|h| [h; 3]), Some([n; 3]));
        for s in net.slots().collect::<Vec<_>>() { net.line_tph[l][s] = tph as f32; }
    }
    let bytes = a.save();
    assert!(a.load(&bytes));
    (a, [x, b], stops[2])
}

/// Line `id` runs one train, slower than any headway a player can set, and its headway box (if it has one) says how slow.
fn assert_one_slow_train(a: &TrackApi, id: u32, headways: bool, what: &str) {
    let tph = first_row_tph(a, id);
    assert_eq!(a.line_row_trains(id), [1; 3], "{what}");
    assert!(tph.iter().all(|&t| t > 0.0 && t < 0.25), "{what}: {tph:?} an hour");
    if headways { assert_box_runs(a, id, what); }
}

/// A line that ran keeps a train however slow: the longest headway a player can set is only for a line's first train.
#[test]
fn t7517_a_slow_line_on_full_track_loads_with_its_train() {
    for headways in [false, true] {
        let (mut a, [x, b], _) = load_slow_line(headways);
        assert_one_slow_train(&a, b, headways, "loaded");
        assert!(first_row_tph(&a, b)[0] > 0.199, "{:?}", first_row_tph(&a, b));
        let was = [x, b].map(|l| runs_and_boxes(&a, l));
        let bytes = a.save();
        assert!(a.load(&bytes) && !a.take_counts_lowered());
        assert_eq!([x, b].map(|l| runs_and_boxes(&a, l)), was, "loaded twice");
    }
}

#[test]
fn t7517_an_edit_that_cuts_a_slow_line_leaves_its_train() {
    for headways in [false, true] {
        let (mut a, [x, b], east) = load_slow_line(headways);
        let ran = [x, b].map(|l| first_row_tph(&a, l)[0]);
        assert_eq!(a.set_station_tracks(east, true), 0, "{}", a.issues());
        a.settle_owed();
        let kept = [0, 1].map(|k| first_row_tph(&a, [x, b][k])[0] / ran[k]);
        assert!(kept[1] < 0.95 && (kept[0] - kept[1]).abs() < 0.02 * kept[0], "cut to {kept:?} of what they ran");
        assert_one_slow_train(&a, b, headways, "cut");
    }
}

/// Rates saved past what the track carries are cut by the same percentage, whether a line is on counts, whose last train
/// may wait and so asks for more than it gets, or on headways. `retimed`: also where the timing, after the weekends have
/// settled, takes away a wait the save had at one line's end and settles both kinds of day again.
#[test]
fn t7517_a_load_cuts_counts_and_headways_alike() {
    for retimed in [false, true] {
        let (mut a, x, _) = long_line();
        run_every(&mut a, x, vec![300; 3]);
        let b = second_line(&mut a, x);
        run_every(&mut a, b, vec![60; 3]);
        let full = first_row_tph(&a, x)[0] + first_row_tph(&a, b)[0];
        let saved = [0.7 * full, 0.9 * full];
        for l in [x, b] { assert_eq!(a.set_line_weekend_share(l, 150), 0, "{}", a.issues()); }
        let net = &mut a.w.net;
        assert!(net.rest_solved);
        for (l, tph, h) in [(x, saved[0], None), (b, saved[1], Some([60; 3]))] {
            let l = l as usize;
            (net.line_auto[l], net.line_trains[l]) = (h, Some([40; 3]));
            (net.line_weekend[l].headways, net.line_weekend[l].counts) = (h.unwrap_or([0; 3]), Some([40; 3]));
            for s in net.slots().collect::<Vec<_>>() {
                net.line_tph[l][s] = tph as f32;
                net.line_tph_rest[l][s] = tph as f32;
            }
        }
        if retimed {
            net.line_end_k = vec![[None; SLOTS]; net.line_count()];
            net.line_end_k[b as usize] = [Some([1, 0]); SLOTS];
            a.set_load_level(save::END_GAPS_LEVEL - 1);
        }
        let bytes = a.save();
        let _ = crate::track::scans::take_steps();
        assert!(a.load(&bytes));
        let again = crate::track::scans::take_steps().iter().any(|s| s.name == "rt.own_end_rounds");
        assert_eq!(again, retimed, "the timing settles again");
        let [p, q] = [x, b].map(|l| first_row_tph(&a, l));
        for day in [WEEKDAYS, WEEKEND] {
            let kept = [p[day] / saved[0], q[day] / saved[1]];
            assert!((kept[0] - kept[1]).abs() < 0.03 * kept[0] && kept[0] < 0.65, "retimed {retimed}, day {day}: cut to {kept:?} of what they ran");
        }
    }
}

/// The same on weekends alone, for a line on headways and one on counts, also where the save says a settle left it there.
#[test]
fn t7517_a_saved_weekend_asking_more_than_runs_loads_at_what_ran() {
    for headways in [true, false] {
        let (mut a, x, _) = long_line();
        let i = x as usize;
        if headways { run_every(&mut a, x, vec![300; 3]) } else { assert_eq!(a.set_line_row_trains(x, vec![4; 3]), 0, "{}", a.issues()); }
        assert_eq!(a.set_line_weekend_share(x, 300), 0, "{}", a.issues());
        let (was, rates) = (a.w.net.line_weekend[i], first_row_tph(&a, x));
        assert!(rates[1] > rates[0] && was.counts.is_some(), "{was:?}, {rates:?}");
        let asked = &mut a.w.net.line_weekend[i];
        asked.counts = Some([40; 3]);
        if headways { asked.headways = [60; 3]; }
        let slots: Vec<usize> = a.w.net.slots().collect();
        a.w.net.settle_kept_rest = slots.iter().map(|&s| (x, s, a.w.net.line_tph_on(i, WEEKEND, s).to_bits(), 0, 40)).collect();
        for pass in 0..2 {
            assert_eq!(a.w.stale_weekend_lines(), if pass == 0 { vec![x] } else { vec![] }, "headways {headways}: only the first load has weekends to settle");
            let bytes = a.save();
            assert!(a.load(&bytes));
            assert_eq!(a.w.net.line_weekend[i], was, "headways {headways}, load {pass}");
            let now = first_row_tph(&a, x);
            assert!(now.iter().zip(rates).all(|(n, w)| (n - w).abs() <= 0.005 * w), "headways {headways}, load {pass}: {now:?}, not {rates:?}");
        }
    }
}

/// On a long line, where a share of its fleet is more than a train: one whole weekend train too many comes off on load.
#[test]
fn t7517_one_weekend_train_too_many_comes_off_a_big_fleet() {
    let (mut a, x) = line_between(200000.0);
    let i = x as usize;
    assert_eq!(a.set_line_row_trains(x, vec![30; 3]), 0, "{}", a.issues());
    assert_eq!(a.set_line_weekend_share(x, 200), 0, "{}", a.issues());
    let was = a.w.net.line_weekend[i];
    let most = was.counts.expect("full track cut the weekend trains")[0];
    assert!(most > 34, "{was:?}");
    assert!(a.w.stale_weekend_lines().is_empty(), "the last train only waits");
    a.w.net.line_weekend[i].counts = Some([most + 1; 3]);
    assert_eq!(a.w.stale_weekend_lines(), [x]);
    let bytes = a.save();
    assert!(a.load(&bytes));
    assert_eq!(a.w.net.line_weekend[i], was);
    assert!(a.w.stale_weekend_lines().is_empty());
}

/// Two pieces of full track become one: every line runs where it did, so nothing it runs or is set to changes, and an ask
/// in the same edit takes only the room left.
#[test]
fn t7517_joining_full_track_keeps_a_lines_trains() {
    let (mut a, x, _) = long_line();
    let edge = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e) && a.w.net.edge_len[e as usize] > 10000.0).unwrap();
    let (_, new_edge, cut) = a.w.net.split_op(edge, 8000.0);
    assert_eq!(a.run(cut), 0, "{}", a.issues());
    run_every(&mut a, x, vec![480; 3]);
    let b = second_line(&mut a, x);
    run_every(&mut a, b, vec![900; 3]);
    let (was, ran) = ((first_row_tph(&a, x), a.line_row_headways(x)), first_row_tph(&a, b)[0]);
    let trains = [x, b].map(|l| (a.line_row_headways(l), a.line_row_trains(l)));
    let (mut ops, _) = a.w.unjoin_near(edge, 7900.0, 1000.0).expect("the halves join");
    assert_eq!(a.run(Op::Batch(ops.clone())), 0, "{}", a.issues());
    a.settle_owed();
    assert_eq!([x, b].map(|l| (a.line_row_headways(l), a.line_row_trains(l))), trains, "joined");
    assert_keeps(&a, x, &was, "joined");
    assert_eq!(a.undo(), 0);
    ops.push(Op::AutoTrains { id: b, auto: Some([120; 3]), trains: Some([40; 3]) });
    assert_eq!(a.run(Op::Batch(ops)), 0, "{}", a.issues());
    a.settle_owed();
    assert!(!a.w.net.edge_ok(new_edge), "one piece");
    assert!(first_row_tph(&a, b)[0] > 1.05 * ran, "the other line took the room left");
    assert_keeps(&a, x, &was, "the first line");
}

/// T-6430, T-7203: a line asked to run more than the room left gets that room, and no other line changes.
#[test]
fn t7203_raising_a_line_takes_only_the_room_left() {
    let (mut a, id, _) = long_line();
    let b = second_line(&mut a, id);
    assert_eq!(a.set_line_row_trains(id, vec![1; 3]), 0, "{}", a.issues());
    assert_eq!(a.set_line_row_trains(b, vec![30; 3]), 0, "{}", a.issues());
    let (was, held) = (a.line_row_trains(b), first_row_tph(&a, b)[0]);
    assert!(was[0] > 2 && was[0] < 30, "{was:?}");
    let left = a.line_row_trains(id);
    for headways in [false, true] {
        for more in [1u32, 4] {
            let r = if headways { a.set_line_row_headways(id, vec![900 / more; 3]) } else { a.set_line_row_trains(id, vec![2 * more, 1, 1]) };
            assert_eq!(r, 0, "{}", a.issues());
            assert_eq!(a.line_row_trains(b), was, "headways {headways}, {more}");
            assert!(first_row_tph(&a, b)[0] >= 0.999 * held, "headways {headways}, {more}");
            assert!(a.line_row_trains(id)[0] <= left[0] + 1, "{:?} trains", a.line_row_trains(id));
        }
    }
}

/// A line's trains, length and copies leave its count as it is, though its round trip moves.
#[test]
fn t7203_copy_and_construct_on_full_track_keep_the_first_lines_trains() {
    let (mut a, x, stops) = long_line();
    assert_eq!(a.set_line_row_trains(x, vec![40; 3]), 0, "{}", a.issues());
    let count = a.line_row_trains(x);
    let (rate, cars) = (first_row_tph(&a, x)[0], cars_needed(&a.w)[0]);
    let mid = station_midway(&mut a);
    let p = a.new_line_id();
    assert_eq!(a.set_line_with_trains(p, &[stops[0], mid, stops[2]], count[0], count[1], count[2], 0, 0, "P".into()), 0, "{}", a.issues());
    a.settle_owed();
    assert_eq!((a.line_row_trains(p), cars_needed(&a.w)[0]), (count.clone(), cars), "planned: no trains yet");
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let d = a.new_line_id();
    assert_eq!(a.copy_line(x, d, "D".into(), None, Some(vec![300; 3]), None), 0, "{}", a.issues());
    a.settle_owed();
    assert_eq!(a.line_row_trains(x), count);
    assert!((first_row_tph(&a, x)[0] - rate).abs() < 0.001 * rate, "{:?}, not {rate}", first_row_tph(&a, x));
    let own = |l: u32| a.line_row_trains(l)[0] * a.w.svc.lines[l as usize].cars;
    assert_eq!(cars_needed(&a.w)[0], [x, p, d].map(own).iter().sum::<u32>(), "only trains that run are bought");
    assert!(first_row_tph(&a, p)[0] + first_row_tph(&a, d)[0] < 0.1 * rate, "the track is full");
    assert_eq!(a.set_line_daily_mode(x, true), 0);
    assert_eq!(a.set_stop_time(x, 0, 1, 240), 0);
    let copy = a.new_line_id();
    assert_eq!(a.copy_line(x, copy, "Copy".into(), None, None, None), 0);
    a.settle_owed();
    assert_eq!(a.w.net.line_runs(x)[0][1].stop_s, Some(240));
    assert_eq!(a.w.net.line_runs(copy)[0][1].stop_s, None);
    let mut pasted = crate::track::wasm::test_util::api_rich();
    assert_eq!(pasted.paste(&a.save(), TrackApi::save_level()), 0);
    assert!(pasted.rail_lines().any(|l| pasted.w.net.line_runs(l)[0].len() == 3));
    assert!(pasted.rail_lines().all(|l| pasted.w.net.line_runs(l).iter().flatten().all(|s| s.stop_s.is_none())));
}

/// Two planned lines on track that turns one train every 4 minutes, each set to run every 4 minutes.
#[test]
fn t7499_constructed_lines_buy_only_trains_that_fit() {
    let (mut a, x, stops) = long_line();
    let tph = |a: &TrackApi, l: u32| a.w.net.line_tph[l as usize][ROW_SLOT[0]] as f64;
    run_every(&mut a, x, vec![240; 3]);
    let alone = tph(&a, x);
    assert_eq!(a.set_line_row_trains(x, vec![0; 3]), 0, "{}", a.issues());
    let mid = station_midway(&mut a);
    let planned = ["P", "Q"].map(|name| {
        let l = a.new_line_id();
        assert_eq!(a.set_line_with_trains(l, &[stops[0], mid, stops[2]], 1, 1, 1, 0, 0, name.into()), 0, "{}", a.issues());
        run_every(&mut a, l, vec![240; 3]);
        l
    });
    let trains = |a: &TrackApi| planned.map(|l| a.line_row_trains(l));
    a.set_fleets(&[]);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let (built, charge, needed) = (trains(&a), a.last_train_charge(), cars_needed(&a.w)[0]);
    let rates = planned.map(|l| tph(&a, l));
    eprintln!("constructed: {built:?} trains, {rates:?} an hour, {alone} alone, {needed} cars for {charge}");
    for l in planned { run_every(&mut a, l, vec![120; 3]); }
    for l in planned { run_every(&mut a, l, vec![240; 3]); }
    eprintln!("set again: {:?} trains", trains(&a));
    assert_eq!(built, trains(&a), "constructed, and set again");
    assert_eq!(built, [vec![6; 3], vec![6; 3]]);
    assert!((rates[0] - rates[1]).abs() <= 0.01 * rates[0] && (rates[0] + rates[1] - alone).abs() <= 0.01 * alone, "{rates:?} share {alone}");
    let cars: u32 = planned.iter().map(|&l| 6 * a.w.svc.lines[l as usize].cars).sum();
    assert_eq!(needed, cars);
    assert!((charge - cars as f64 * FLEET_ROWS[0].price).abs() < 1e-9, "{charge} for {cars} cars");

    // A save from before counts were held to the track, on weekdays and on weekends of their own.
    for l in planned { assert_eq!(a.set_line_weekend_share(l, 150), 0, "{}", a.issues()); }
    let rest = |a: &TrackApi| planned.map(|l| first_row_tph(a, l)[1]);
    let weekend = rest(&a);
    assert!((weekend[0] + weekend[1] - alone).abs() <= 0.01 * alone, "{weekend:?} share {alone} on weekends");
    for l in planned.map(|l| l as usize) {
        a.w.net.line_trains[l] = Some([45; 3]);
        for lev in a.w.net.slots().collect::<Vec<_>>() {
            a.w.net.line_tph[l][lev] = 15.0;
            a.w.net.line_tph_rest[l][lev] = 12.0;
        }
    }
    let bytes = a.save();
    let owned = (a.cash(), a.fleets());
    assert!(a.load(&bytes));
    assert_eq!(trains(&a), built, "loaded");
    assert_eq!((a.cash(), a.fleets()), owned);
    for (got, want) in rest(&a).into_iter().zip(weekend) {
        assert!((got - want).abs() <= 0.01 * want, "{got} an hour on weekends, loaded, not {want}");
    }
}

#[test]
fn t6412_a_cut_back_line_lowers_its_count_in_the_edit() {
    let (mut a, id, stops) = long_line();
    let old = row_caps(&a, id);
    assert_eq!(a.set_line_row_trains(id, old.clone()), 0, "{}", a.issues());
    let bytes = a.save();
    assert!(a.load(&bytes));
    assert_eq!(a.line_row_trains(id), old);
    assert!(!a.can_undo());
    assert_eq!(a.take_stop(id, a.w.net.line_stops(id)[2]), 0, "{}", a.issues());
    a.settle_owed();
    assert_cut_back(&a, id, stops, old[0]);
    let new = a.line_row_trains(id);
    assert!(new[0] < old[0]);
    assert_eq!(new, row_caps(&a, id));
    assert_eq!(a.line_held(id)[service::HELD_CAP], new[0] as f64);
    assert_eq!(a.undo(), 0);
    assert_eq!(a.line_stops(id), stops);
    assert_eq!(a.line_row_trains(id), old);
    assert!(!a.can_undo());
    assert_eq!(a.redo(), 0);
    assert_eq!(a.line_stops(id), stops[..2]);
    assert_eq!(a.line_row_trains(id), new);
    assert!(!a.can_redo());
}

#[test]
fn t6412_an_answered_edit_lowers_after_its_owed_settle() {
    let (mut a, id, stops) = long_line();
    let b = a.new_line_id();
    assert_eq!(a.copy_line(id, b, "B".into(), None, None, None), 0, "{}", a.issues());
    a.settle_owed();
    // Trains on `id` would lengthen `b`'s round trip, and with it the count its own track takes.
    assert_eq!(a.set_line_row_trains(id, vec![0; 3]), 0, "{}", a.issues());
    let old = row_caps(&a, b);
    assert_eq!(a.set_line_row_trains(b, old.clone()), 0, "{}", a.issues());
    assert_eq!(a.line_row_trains(b), old);
    a.set_answer_first(true);
    assert_eq!(a.remove_station(stops[2]), 0, "{}", a.issues());
    assert!(a.settle_owed());
    assert_cut_back(&a, b, stops, old[0]);
    assert!(a.line_row_trains(b)[0] < old[0]);
    assert_eq!(a.undo(), 0);
    assert!(a.w.net.platform_len(stops[2]) > 0);
    assert_eq!(a.line_stops(b), stops);
    assert_eq!(a.line_row_trains(b), old);
}

#[test]
fn t6412_a_five_row_line_is_lowered() {
    let (mut a, id, stops) = long_line();
    assert_eq!(a.set_line_periods(id, 5), 0, "{}", a.issues());
    let midday = row_caps(&a, id)[1];
    assert_eq!(a.set_line_row_trains(id, vec![2, midday, 2, 2, 2]), 0, "{}", a.issues());
    assert_eq!(a.line_row_trains(id)[1], midday);
    assert_eq!(a.take_stop(id, a.w.net.line_stops(id)[2]), 0, "{}", a.issues());
    a.settle_owed();
    assert_cut_back(&a, id, stops, midday);
    let counts = a.line_row_trains(id);
    assert_eq!(counts.len(), 5);
    assert!(counts[1] < midday);
    assert!(counts.into_iter().zip(row_caps(&a, id)).all(|(n, cap)| n <= cap));
}

#[test]
fn load_lowers_two_lines_together_for_free_off_history() {
    let (mut a, id) = line_api();
    let copy = a.new_line_id();
    assert_eq!(a.copy_line(id, copy, "C".into(), None, None, None), 0, "{}", a.issues());
    a.settle_owed();
    assert_eq!(a.set_train_counts(copy, 2, 2, 2), 0, "{}", a.issues());
    // An older save can have counts that no edit would leave today.
    for l in [id, copy] { a.w.net.line_trains[l as usize] = Some([20; 3]); }
    let bytes = a.save();
    a.set_cash(1.0);
    a.set_fleets(&[]);
    a.set_load_level(save::END_GAPS_LEVEL - 1);
    assert!(a.load(&bytes));
    assert!(a.take_counts_lowered());
    assert!(!a.take_counts_lowered());
    for l in [id, copy] {
        assert!(a.line_held(l)[0] < 1.0, "no whole train waits: {:?}", a.line_held(l));
        assert!((1..20).contains(&a.line_row_trains(l)[0]));
    }
    assert!(!a.can_undo());
    assert_eq!((a.cash(), a.fleet()), (1.0, 0));
    let counts = [id, copy].map(|l| a.line_row_trains(l));
    assert_eq!(counts[0], counts[1], "both started level");
    let saved = a.save();
    assert!(a.load(&saved));
    assert!(!a.take_counts_lowered());
    assert_eq!([id, copy].map(|l| a.line_row_trains(l)), counts);
    // T-7852, T-8484: `saved` with the `LWT1` that builds of 2026-12-25 wrote last: each line's 20 trains, kept as its old number
    a.w.net.line_lost.clear();
    let saved = a.save();
    let runs = [id, copy].map(|l| runs_and_boxes(&a, l));
    let net_len = saves::split_eras(&saved).0.len();
    let targets = [0u8, 1].map(|line| [vec![line, 0], vec![20; 5], vec![0; 10]].concat()).concat();
    let waiting = [&saved[..net_len], b"LWT1\x02", &targets, &saved[net_len..]].concat();
    assert_eq!(TrackApi::save_unread(&waiting), 0);
    assert!(a.load(&waiting));
    assert!(!a.take_counts_lowered());
    assert_eq!([id, copy].map(|l| runs_and_boxes(&a, l)), runs);
    assert!(a.save().windows(4).any(|w| w == b"LWT1"));
    for l in [id, copy] { assert_eq!(a.line_rows_lost(l), [20, 20, 20, 0, 0, 0, 0]); }
}

/// T-4149: the weekend reads of many lines at once, the track limits worked out once, are each line's own reads, number
/// for number: a headway line at a weekend share (which reads the limits), a copy of it, a count line, a line gone.
#[test]
fn line_weekends_are_each_lines_own_reads() {
    let (mut a, id) = line_api();
    assert_eq!(a.set_auto_headway(id, 120, 120, 120), 0, "{}", a.issues());
    assert_eq!(a.set_line_weekend_share(id, 50), 0, "{}", a.issues());
    let copy = a.new_line_id();
    assert_eq!(a.copy_line(id, copy, "C".into(), None, None, None), 0, "{}", a.issues());
    a.settle_owed();
    assert_eq!(a.set_line_weekend_share(copy, 150), 0, "{}", a.issues());
    let count = a.new_line_id();
    assert_eq!(a.copy_line(id, count, "N".into(), None, None, None), 0, "{}", a.issues());
    a.settle_owed();
    assert_eq!(a.set_train_counts(count, 3, 2, 1), 0, "{}", a.issues());
    let ids = [id, copy, count, 9999];
    let mut want = vec![];
    for &l in &ids {
        for v in [a.line_weekend(l), a.line_row_weekend(l)] {
            want.push(v.len() as f64);
            want.extend(v);
        }
    }
    assert!(want.len() > 12, "the lines read something: {want:?}");
    let got = a.line_weekends(&ids);
    assert_eq!(got.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), want.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), "{got:?} against {want:?}");
}

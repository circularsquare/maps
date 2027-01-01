//! T-4597: moved trains in the timetable's readout (`line_trips`' wider rows) and the edit that moves one (`move_train`).

use super::*;
use crate::track::moves;

const DAY: f64 = 86400.0;

fn api_on(w: TrackWorld) -> TrackApi {
    let mut a = TrackApi::new(-73.985, 40.758, true);
    a.w = w;
    a.set_unlimited(true);
    a
}

/// `line_trips`' rows: profile, departure as drawn, end, next, departure in the pattern, seconds moved, who moved it,
/// other line (NaN for none), other departure time of day (NaN for none).
type Row = [f64; 9];

fn rows(a: &TrackApi, l: u32, t0: f64, t1: f64) -> Vec<Row> {
    let v = a.line_trips(l, t0, t1);
    assert_eq!(a.line_trip_stride(), 9);
    assert_eq!(v.len() % 9, 0);
    v.chunks(9).map(|c| c.try_into().unwrap()).collect()
}

fn bits(v: &[Row]) -> Vec<[u64; 9]> {
    v.iter().map(|r| r.map(f64::to_bits)).collect()
}

fn run_of(a: &TrackApi, r: &Row) -> u32 {
    (r[0] as u32 / (a.profile_slots() * a.profile_vars())) % 2
}

/// A mid-morning departure of run 0 of day 2 with neighbours both sides.
fn pick(a: &TrackApi, l: u32) -> Row {
    let v: Vec<Row> = rows(a, l, 2.0 * DAY + 8.0 * 3600.0, 2.0 * DAY + 11.0 * 3600.0).into_iter().filter(|r| run_of(a, r) == 0).collect();
    assert!(v.len() >= 3, "{} departures", v.len());
    v[v.len() / 2]
}

/// A count line's train moved 1 min reads as moved by the player, drawn that much later from the same departure in its
/// pattern; at its end the step is refused, and the refusal names the limit, its train's next departure and where. Undone,
/// the rows are as they were to the bit.
#[test]
fn a_moved_train_reads_its_move_and_a_step_past_its_end_says_why() {
    let (w, _, c) = crate::track::hours_tests::corridor(3);
    let (mut a, c) = (api_on(w), c as u32);
    let (t0, t1) = (2.0 * DAY + 6.0 * 3600.0, 2.0 * DAY + 13.0 * 3600.0);
    let base = rows(&a, c, t0, t1);
    assert!(base.iter().all(|r| r[5] == 0.0 && r[6] == 0.0 && r[4] == r[1]), "nothing moved, each drawn at its pattern's time");
    let t = pick(&a, c);
    let room = a.train_room(c, 0, t[4]);
    assert!(room.len() == 8 && (room[0] + 120.0).abs() < 1.0 && (room[1] - 120.0).abs() < 1.0, "{room:?}");
    assert_eq!(a.move_train(c, 0, t[4], 60.0), 0, "{}", a.issues());
    let room = a.train_room(c, 0, t[4]);
    assert!(room.len() == 8 && (room[0] + 180.0).abs() < 1.0 && (room[1] - 60.0).abs() < 1.0, "{room:?}");
    let now = rows(&a, c, t0, t1);
    assert_eq!(now.len(), base.len());
    let me = now.iter().find(|r| r[4] == t[4] && run_of(&a, r) == 0).unwrap();
    assert!(me[1] == t[1] + 60.0 && me[5] == 60.0 && me[6] == 1.0, "{me:?}");
    let board = a.station_timetable(&[a.w.net.line_stops(c)[0]], t0, t1);
    assert!(board[1..].chunks_exact(8).any(|d| d[1] == c as f64 && d[2] == 0.0 && d[6] == me[1] && d[7] == t[4]), "its station timetable row names both departures");
    // only it and the trip of the train that runs it (its next departure) change; rows found by run and pattern departure, since
    // the moved one may change places in the order drawn
    let same = |b: &Row| now.iter().any(|n| n.map(f64::to_bits) == b.map(f64::to_bits));
    let changed: Vec<Row> = base.iter().filter(|b| !same(b)).copied().collect();
    assert!(changed.len() <= 2 && changed.iter().all(|r| r[4] == t[4] || r[3] == t[1]), "{changed:?}");
    let mut steps = 1;
    while a.move_train(c, 0, t[4], 60.0) == 0 {
        steps += 1;
        assert!(steps < 10, "never refused");
    }
    assert_eq!(a.issues(), "", "a refusal at a limit is no edit's issue");
    let why = a.move_refusal(c, 0, t[4], 60.0);
    let f: Vec<&str> = why.split(':').collect();
    let moved = rows(&a, c, t0, t1).into_iter().find(|r| r[4] == t[4] && run_of(&a, r) == 0).unwrap()[5];
    let last = *a.w.net.line_stops(c).last().unwrap();
    assert!(f.len() == 5 && f[0] == "TrainMove" && f[1] == "Leaves" && f[3] == last.to_string(), "{why}");
    let limit: f64 = f[2].parse().unwrap();
    assert!((limit - moved).abs() < 1e-3 && (limit - 120.0).abs() < 1.0 && f[4].parse::<f64>().is_ok(), "{why} at {moved}");
    assert_eq!(a.move_refusal(c, 0, t[4], -60.0), "", "the other way is open");
    let room = a.train_room(c, 0, t[4]);
    let at: f64 = f[4].parse().unwrap();
    assert!(room[1].abs() < 1e-3 && schedule::WHYS[room[5] as usize] == "Leaves" && room[6] == f64::from(last) && room[7] == at, "{room:?} for {why}");
    let ts = include_str!("../../../../app/src/game/trainMove.ts");
    let list = schedule::WHYS.map(|w| format!("\"{w}\"")).join(", ");
    assert!(ts.contains(&format!("const WHY_LIST = [{list}] as const")), "the app reads a reason by its place in WHY_LIST");
    for _ in 0..steps {
        assert_eq!(a.undo(), 0);
    }
    assert_eq!(bits(&rows(&a, c, t0, t1)), bits(&base), "undone to the bit");
    assert_eq!(a.move_train(c, 0, t[4] + 77.0, 60.0), 1);
    assert_eq!(a.move_refusal(c, 0, t[4] + 77.0, 60.0), "TrainMove:NoTrain:0::");
    assert_eq!(a.move_train(c, 0, t[4], 0.0), 0, "no step");

    exact_refusals_name_the_problem_and_an_unchanged_time_is_a_noop();
}

/// The express timed behind a local moved by the player reads as moved with it, by the same seconds.
#[test]
fn a_train_timed_with_a_moved_one_reads_as_moved_with_it() {
    let (mut w, _, local, express) = crate::track::overtake::tests::shinkansen();
    for (id, h) in [(local, 45.0f32), (express, 30.0f32)] {
        crate::track::tests::set_headway(&mut w, id, [60.0 / h, 60.0 / h, 0.0]);
    }
    let a0 = api_on(w);
    let (t0, t1) = (2.0 * DAY + 6.0 * 3600.0, 2.0 * DAY + 14.0 * 3600.0);
    let svc = &a0.w.svc;
    let lat = svc.lattice(&a0.w.net, local as usize).unwrap();
    let (t, ps) = rows(&a0, local, t0, t1)
        .into_iter()
        .filter(|r| run_of(&a0, r) == 0)
        .find_map(|r| {
            let me = svc.train_at(&a0.w.net, local as usize, 0, moves::key_of(r[4], lat.shift + lat.lead))?;
            let ps = svc.partners(me);
            (!ps.is_empty() && a0.w.move_op(local, 0, r[4], 30.0).is_ok_and(|o| o.is_some())).then_some((r, ps))
        })
        .expect("a local with a train timed behind it");
    let mut a = a0;
    assert_eq!(a.move_train(local, 0, t[4], 30.0), 0, "{}", a.issues());
    let mine = rows(&a, local, t0, t1);
    assert!(mine.iter().any(|r| r[4] == t[4] && r[5] == 30.0 && r[6] == 1.0), "the local, by the player");
    assert_eq!(mine.iter().filter(|r| r[6] != 0.0).count(), 1);
    let theirs: Vec<Row> = rows(&a, express, t0 - 7200.0, t1 + 7200.0).into_iter().filter(|r| r[6] != 0.0).collect();
    assert!(theirs.len() == ps.len() && theirs.iter().all(|r| r[6] == 2.0 && r[5] == 30.0), "{theirs:?} for {ps:?}");
}

/// docs/ui-windows.md "Moving a train": the schedule window's trips are the timetable as it is set now, past hours too, and a
/// move takes any of them; a train that has left runs on as it did.
#[test]
fn a_train_that_left_reads_the_timetable_as_set_now() {
    let (w, _, c) = crate::track::hours_tests::corridor(3);
    let (mut a, c) = (api_on(w), c as u32);
    let t = pick(&a, c);
    let now = t[1] + 3600.0;
    a.w.apply(a.w.move_op(c, 0, t[4], 60.0).unwrap().unwrap()).unwrap();
    let before = a.w.svc.before_edit(&a.w.net, now, None);
    a.w.apply(a.w.move_op(c, 0, t[4], -60.0).unwrap().unwrap()).unwrap();
    a.w.svc.note_changes(&a.w.net, &before, now);
    assert!(a.w.svc.moves_of(c as usize).is_empty() && a.w.svc.eras_of(c as usize).len() == 1);
    let all = rows(&a, c, t[1] - 3600.0, now + 3600.0);
    let find = |a: &TrackApi, v: &[Row]| *v.iter().find(|r| r[4] == t[4] && run_of(a, r) == 0).unwrap();
    let me = find(&a, &all);
    assert!(me[1] == t[1] && me[5] == 0.0 && me[6] == 0.0, "{me:?}");
    assert!(all.iter().all(|r| r[5] == 0.0 && r[6] == 0.0), "no train is moved now");

    moving_a_train_that_left_moves_its_row_alone();
    a_panel_pick_of_a_train_that_left_names_its_moved_row();
    a_train_that_left_before_a_count_change_can_be_moved();
    exact_past_edits_show_the_stored_day();
}

fn moving_a_train_that_left_moves_its_row_alone() {
    let (w, _, c) = crate::track::hours_tests::corridor(3);
    let (mut a, c) = (api_on(w), c as u32);
    let t = pick(&a, c);
    let now = t[1] + 3600.0;
    let window = |a: &TrackApi| rows(a, c, t[1] - 3600.0, now + 3600.0);
    let base = window(&a);
    a.set_now(now);
    assert_eq!(a.move_train(c, 0, t[4], 60.0), 0, "{}", a.issues());
    assert_eq!(a.w.svc.eras_of(c as usize).len(), 1);
    let moved = window(&a);
    let me = moved.iter().find(|r| r[4] == t[4] && run_of(&a, r) == 0).unwrap();
    assert!(me[1] == t[1] + 60.0 && me[5] == 60.0 && me[6] == 1.0, "{me:?}");
    let others = |v: &[Row]| bits(&v.iter().filter(|r| r[4] != t[4] && run_of(&a, r) == 0).copied().collect::<Vec<_>>());
    assert_eq!(others(&moved), others(&base), "no other train of its run moves");
    let ran = a.w.svc.trips(&a.w.net, t[1] + 30.0, t[1] + 31.0);
    assert!(ran.iter().any(|x| x.line == c && x.run == 0 && x.dep == t[4] && x.draw == t[1]), "the train on the map left when it did");
}

fn a_panel_pick_of_a_train_that_left_names_its_moved_row() {
    // alone on its track, with enough trains that a train's turnaround slack is more than half the gap
    let (mut w, ns) = crate::track::tests::corridor(3);
    crate::track::tests::terminals_at_dead_ends(&mut w);
    let c = crate::track::tests::new_line(&mut w, &ns, [4; 3]);
    let mut a = api_on(w);
    let t = pick(&a, c);
    let run0: Vec<Row> = rows(&a, c, t[1] - 3600.0, t[1] + 3600.0).into_iter().filter(|r| run_of(&a, r) == 0).collect();
    let at = run0.iter().position(|r| r[4] == t[4]).unwrap();
    let (prev, next) = (run0[at - 1], run0[at + 1]);
    a.set_now(t[1] + 3600.0);
    // the last first, so that each has room behind the one after it
    for dep in [next[4], t[4], prev[4]] {
        assert_eq!(a.move_train(c, 0, dep, 120.0), 0, "{}", a.issues());
    }
    let now = rows(&a, c, t[1] - 3600.0, t[1] + 3600.0);
    let nearest = now.iter().filter(|r| run_of(&a, r) == 0).min_by(|x, y| (x[1] - t[1]).abs().total_cmp(&(y[1] - t[1]).abs())).unwrap();
    assert_eq!(nearest[4], prev[4], "by time alone the pick lands on the train ahead");
    assert_eq!(a.pattern_dep(c, 0, t[1]), [t[4]]);
}

fn a_train_that_left_before_a_count_change_can_be_moved() {
    let (w, _, c) = crate::track::hours_tests::corridor(3);
    let (mut a, c) = (api_on(w), c as u32);
    let now = pick(&a, c)[1] + 3600.0;
    a.set_now(now);
    assert_eq!(a.set_train_counts(c, 2, 2, 2), 0, "{}", a.issues());
    a.settle_owed();
    assert!(!a.w.svc.eras_of(c as usize).is_empty());
    let past: Vec<Row> = rows(&a, c, now - 5400.0, now).into_iter().filter(|r| r[1] >= now - 5400.0 && r[1] < now && run_of(&a, r) == 0).collect();
    let ran = a.w.svc.line_trips(&a.w.net, c as usize, now - 5400.0, now);
    let rooms: Vec<(Row, f64)> = past.into_iter().filter(|r| !ran.iter().any(|x| x.run == 0 && (x.dep - r[4]).abs() < 0.5)).map(|r| (r, a.train_room(c, 0, r[4])[1])).collect();
    let (t, _) = *rooms.iter().find(|r| r.1 >= 60.0).unwrap_or_else(|| panic!("a departure of the new pattern that no train ran, with room: {rooms:?}"));
    assert_eq!(a.move_train(c, 0, t[4], 60.0), 0, "{}", a.issues());
    let me = *rows(&a, c, now - 5400.0, now).iter().find(|r| r[4] == t[4] && run_of(&a, r) == 0).unwrap();
    assert!(me[1] == t[1] + 60.0 && me[5] == 60.0 && me[6] == 1.0, "{me:?}");
}

/// T-4558: auto-space is a flag per line, one undoable edit, that a line's own removal clears.
#[test]
fn auto_space_is_a_flag_with_undo() {
    let (w, _, c) = crate::track::hours_tests::corridor(3);
    let (mut a, c) = (api_on(w), c as u32);
    assert!(!a.line_autospace(c));
    assert_eq!(a.set_line_autospace(c, true), 0, "{}", a.issues());
    assert!(a.line_autospace(c));
    a.undo();
    assert!(!a.line_autospace(c), "undo puts it back");
    a.redo();
    assert!(a.line_autospace(c));
    assert_eq!(a.remove_line(c), 0, "{}", a.issues());
    assert!(!a.line_autospace(c), "a removed line holds no flag");
}

/// T-4612: three trains moved are counted and reset in one edit (one undo brings them back), and a train moved on a weekend
/// day is a weekend move: the weekday's departure at that time of day stays where it was (T-4557).
#[test]
fn moved_trains_reset_in_one_edit_and_a_weekend_move_is_the_weekends_only() {
    use crate::track::params::row_of_day;
    let (w, _, c) = crate::track::hours_tests::corridor(3);
    let (mut a, c) = (api_on(w), c as u32);
    let at = |day: i64| (day as f64 * DAY + 8.0 * 3600.0, day as f64 * DAY + 11.0 * 3600.0);
    let wk = (2..14i64).find(|&d| row_of_day(d) == 0).unwrap();
    let rest = (2..14i64).find(|&d| row_of_day(d) == 1).unwrap();
    let (t0, t1) = at(wk);
    let base = rows(&a, c, t0, t1);
    let v: Vec<Row> = base.iter().filter(|r| run_of(&a, r) == 0).copied().collect();
    assert!(v.len() >= 5, "{} departures", v.len());
    let picked = [v[0], v[2], v[4]];
    for t in picked {
        assert_eq!(a.move_train(c, 0, t[4], 60.0), 0, "{}", a.issues());
    }
    assert_eq!(a.line_move_count(c), 3);
    let moved = rows(&a, c, t0, t1);
    assert_ne!(bits(&moved), bits(&base));
    assert_eq!(a.reset_moves(c), 0, "{}", a.issues());
    assert_eq!(a.line_move_count(c), 0);
    assert_eq!(bits(&rows(&a, c, t0, t1)), bits(&base), "back to the pattern");
    a.undo();
    assert_eq!(a.line_move_count(c), 3, "one undo brings all three back");
    assert_eq!(bits(&rows(&a, c, t0, t1)), bits(&moved));
    assert_eq!(a.reset_moves(c), 0);
    // a weekend day's train
    let (r0, r1) = at(rest);
    let rbase = rows(&a, c, r0, r1);
    let rv: Vec<Row> = rbase.iter().filter(|r| run_of(&a, r) == 0).copied().collect();
    assert!(rv.len() >= 3, "{} weekend departures", rv.len());
    let t = rv[rv.len() / 2];
    assert_eq!(a.move_train(c, 0, t[4], 60.0), 0, "{}", a.issues());
    let me = rows(&a, c, r0, r1).into_iter().find(|r| r[4] == t[4] && run_of(&a, r) == 0).unwrap();
    assert!(me[5] == 60.0 && me[6] == 1.0, "{me:?}");
    assert_eq!(bits(&rows(&a, c, t0, t1)), bits(&base), "the weekdays are as they were");
    assert_eq!(a.line_move_count(c), 1);

    exact_friday_move_stays_on_friday_after_midnight();
}

/// T-4915: a train moved by the 90 s gap names the other line and its departure time at the shared stop in `line_trips`.
#[test]
fn gap_moved_trip_names_the_other_line_and_time() {
    use crate::track::tests::{edge, headway_line, node, station, terminals_at_dead_ends, world};
    let mut w = world();
    let n: Vec<u32> = (0..=4).map(|k| node(&mut w, k as f64 * 1500.0, 0.0, 0)).collect();
    for k in 0..4 {
        edge(&mut w, n[k], n[k + 1], &[], 0).unwrap();
    }
    for &x in &n {
        station(&mut w, x, 200);
    }
    terminals_at_dead_ends(&mut w);
    let fast = headway_line(&mut w, &n, [3600.0 / 660.0; 3]);
    let slow = headway_line(&mut w, &n, [3600.0 / 840.0; 3]);
    w.gap_on = true;
    w.retime();
    let a = api_on(w);
    let (t0, t1) = (2.0 * DAY, 3.0 * DAY);
    let slow_rows = rows(&a, slow, t0, t1);
    let gap: Vec<Row> = slow_rows.iter().copied().filter(|r| r[6] == 3.0).collect();
    assert!(!gap.is_empty(), "some trains of the slower line were moved by the 90 s gap");
    for r in &gap {
        assert_eq!(r[7], fast as f64, "other line is the faster line: {r:?}");
        assert!(r[8].is_finite() && (0.0..DAY).contains(&r[8]), "other departure time of day: {r:?}");
    }
    let plain: Vec<Row> = slow_rows.iter().copied().filter(|r| r[6] == 0.0).collect();
    assert!(plain.iter().all(|r| r[7].is_nan() && r[8].is_nan()), "unmoved trips have no other train");
}

/// T-4915: when a timed partner's neighbour stops a move (`Why::Close`), `move_refusal` names the partner's line;
/// when the train's own neighbour stops it, the line slot stays empty.
#[test]
fn close_refusal_names_partner_line_only_for_other_line() {
    let (mut w, _, local, express) = crate::track::overtake::tests::shinkansen();
    for (id, h) in [(local, 30.0f32), (express, 20.0f32)] {
        crate::track::tests::set_headway(&mut w, id, [60.0 / h, 60.0 / h, 0.0]);
    }
    // Give both lines plenty of spare turnaround time via auto-headway so Close (not Leaves) is the limit.
    let mut a = api_on(w);
    assert_eq!(a.set_auto_headway(local, 1800, 1800, 0), 0);
    assert_eq!(a.set_auto_headway(express, 1200, 1200, 0), 0);
    let (t0, t1) = (2.0 * DAY + 6.0 * 3600.0, 2.0 * DAY + 14.0 * 3600.0);
    let lat = a.w.svc.lattice(&a.w.net, local as usize).unwrap();
    let t = rows(&a, local, t0, t1)
        .into_iter()
        .filter(|r| run_of(&a, r) == 0)
        .find(|r| {
            a.w.svc
                .train_at(&a.w.net, local as usize, 0, moves::key_of(r[4], lat.shift + lat.lead))
                .is_some_and(|me| !a.w.svc.partners(me).is_empty())
        })
        .expect("a local with a train timed behind it");
    // Move the express train after our partner earlier so the partner's neighbour is the tightest upper limit.
    let exp_rows: Vec<Row> = rows(&a, express, t[1] - 3600.0, t[1] + 3600.0)
        .into_iter()
        .filter(|r| run_of(&a, r) == 0)
        .collect();
    let partner_idx = exp_rows
        .iter()
        .position(|r| a.w.move_room(express, 0, r[4]).unwrap().partner_lines().contains(&local))
        .expect("partner express row");
    if let Some(next_exp) = exp_rows.get(partner_idx + 1) {
        let _ = a.move_train(express, 0, next_exp[4], -1800.0);
    }
    let room = a.train_room(local, 0, t[4]);
    assert!(room[8..].contains(&(express as f64)), "{room:?}");
    let moved = a.w.move_range(local, 0, t[4]).unwrap().now;
    while a.move_train(local, 0, t[4], 60.0) == 0 {}
    let why = a.move_refusal(local, 0, t[4], 60.0);
    let f: Vec<&str> = why.split(':').collect();
    assert!(f.len() == 5 && f[0] == "TrainMove" && f[1] == "Close" && f[3] == express.to_string(), "expected Close on express ({express}): {why}");
    let limit: f64 = f[2].parse().unwrap();
    assert!((room[1] - (limit - moved)).abs() < 0.5, "{room:?} at {moved}, {why}");
    // Own-line Close refusal has an empty line slot (corridor's headway line `h`).
    let (w2, h, _) = crate::track::hours_tests::corridor(3);
    let mut a2 = api_on(w2);
    let t2 = pick(&a2, h as u32);
    while a2.move_train(h as u32, 0, t2[4], 60.0) == 0 {}
    let why2 = a2.move_refusal(h as u32, 0, t2[4], 60.0);
    let f2: Vec<&str> = why2.split(':').collect();
    assert!(f2.len() == 5 && f2[0] == "TrainMove" && f2[1] == "Close" && f2[3].is_empty(), "{why2}");
}

// docs/track-and-service.md "Exact daily trains", docs/ui-windows.md "Schedule panel".
fn exact_past_edits_show_the_stored_day() {
    const NOW: u32 = 12 * 3600 + 19 * 60;
    const PAST: u32 = NOW - 3600;
    for weekend in [false, true] {
        let (w, _, c) = crate::track::hours_tests::corridor(3);
        let (mut a, l) = (api_on(w), c as u32);
        assert_eq!(a.set_line_daily_count(l, 0, 2, false), 0);
        if weekend {
            assert_eq!(a.set_daily_weekend_same(l, false), 0);
        }
        let lat = a.w.svc.lattice(&a.w.net, c).unwrap();
        let day = (2..14).map(|d| d as f64 * DAY - lat.shift)
            .find(|&start| (lat.row_at(start) == crate::track::params::WEEKEND) == weekend).unwrap();
        let now = day + NOW as f64;
        assert_eq!(a.add_daily_train(l, 0, PAST, weekend), 0);
        assert_eq!(a.add_daily_train(l, 0, NOW - 30, weekend), 0);
        a.set_now(now);
        let check = |a: &TrackApi| {
            let deps = a.line_daily_deps(l, weekend);
            let trips = rows(a, l, day, day + DAY);
            let mut i = 3;
            for run in 0..2 {
                let n = deps[i] as usize;
                let shown: Vec<_> = trips.iter().filter(|t| run_of(a, t) == run && t[1] >= day).map(|t| t[1] - day).collect();
                assert_eq!(shown, deps[i + 1..i + 1 + n]);
                let node = a.w.svc.lines[c].stop_node(run as usize, 0).unwrap();
                let board: Vec<_> = a.station_departures(l, node, day, day + DAY).chunks_exact(3)
                    .filter(|d| d[0] == run as f64 && d[1] == 0.0).map(|d| d[2] - day).collect();
                assert_eq!(board, shown);
                i += n + 1;
            }
        };
        check(&a);
        for sec in [PAST, PAST + 60] {
            assert_eq!(a.move_train(l, 0, day + sec as f64, 60.0), 0);
            check(&a);
        }
        assert_eq!(a.remove_daily_train(l, 0, PAST + 120, weekend), 0);
        check(&a);
        assert_eq!(a.add_daily_train(l, 0, PAST, weekend), 0);
        check(&a);
        assert_eq!(a.move_daily_train(l, 0, PAST, PAST + 15, weekend), 0);
        check(&a);
        assert_eq!(a.remove_daily_train(l, 0, PAST + 15, weekend), 0);
        check(&a);

        assert_eq!(a.add_daily_train(l, 0, PAST, weekend), 0);
        assert_eq!(a.move_train(l, 0, day + PAST as f64, 60.0), 0);
        assert_eq!(a.remove_daily_train(l, 0, PAST + 60, weekend), 0);
        check(&a);

        let running = |a: &TrackApi| a.w.svc.trips(&a.w.net, now, now + 1.0).into_iter()
            .find(|t| t.line == l && t.run == 0 && t.draw == now - 30.0).unwrap();
        let was = running(&a);
        assert_eq!(a.move_train(l, 0, now - 30.0, 60.0), 0);
        check(&a);
        assert_eq!(running(&a), was);
    }
}

// docs/track-and-service.md "Exact daily trains", docs/ui-windows.md "Schedule panel".
fn exact_refusals_name_the_problem_and_an_unchanged_time_is_a_noop() {
    let (w, _, c) = crate::track::hours_tests::corridor(3);
    let (mut a, l) = (api_on(w), c as u32);
    let dep = 8 * 3600;
    assert_eq!(a.set_line_daily_count(l, 0, 2, false), 0);
    assert_eq!(a.move_daily_train(l, 0, dep, dep, false), 0);
    assert!(a.last_noop());
    assert_ne!(a.remove_daily_train(l, 0, dep + 1, false), 0);
    assert_eq!(a.issue_kinds(), "DailyGone");
    assert_ne!(a.move_daily_train(l, 0, 17 * 3600, dep, false), 0);
    assert_eq!(a.issue_kinds(), "DailyTaken:28800");
    assert_eq!(a.set_line_daily_count(l, 0, crate::track::daily::MAX_DAILY_DEPS as u32, false), 0);
    assert_ne!(a.add_daily_train(l, 0, dep, false), 0);
    assert_eq!(a.issue_kinds(), "DailyFull");
    assert_ne!(a.step_line_daily_count(l, 0, 1, false), 0);
    assert_eq!(a.issue_kinds(), "DailyFull");
}

// docs/track-and-service.md "Exact daily trains", docs/ui-windows.md "Schedule panel".
fn exact_friday_move_stays_on_friday_after_midnight() {
    let (w, _, c) = crate::track::hours_tests::corridor(3);
    let (mut a, l) = (api_on(w), c as u32);
    assert_eq!(a.set_line_daily_count(l, 0, 2, false), 0);
    assert_eq!(a.set_daily_weekend_same(l, false), 0);
    assert_eq!(a.add_daily_train(l, 0, 0, true), 0);
    assert_eq!(a.add_daily_train(l, 0, 86340, false), 0);
    let friday = 5.0 * DAY - a.w.svc.lines[c].shift;
    let weekend = a.line_daily_deps(l, true);
    assert_eq!(a.move_train(l, 0, friday + 86340.0, 60.0), 0);
    assert_eq!(a.line_daily_deps(l, false)[4], 0.0);
    assert_eq!(a.move_train(l, 0, friday, 60.0), 0);
    assert_eq!(a.line_daily_deps(l, false)[4], 60.0);
    assert_eq!(&a.line_daily_deps(l, true)[3..], &weekend[3..]);
}

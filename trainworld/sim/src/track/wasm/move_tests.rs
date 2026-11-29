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

/// `line_trips`' rows: profile, departure as drawn, end, next, departure in the pattern, seconds moved, who moved it.
fn rows(a: &TrackApi, l: u32, t0: f64, t1: f64) -> Vec<[f64; 7]> {
    let v = a.line_trips(l, t0, t1);
    assert_eq!(a.line_trip_stride(), 7);
    assert_eq!(v.len() % 7, 0);
    v.chunks(7).map(|c| c.try_into().unwrap()).collect()
}

fn bits(v: &[[f64; 7]]) -> Vec<[u64; 7]> {
    v.iter().map(|r| r.map(f64::to_bits)).collect()
}

fn run_of(a: &TrackApi, r: &[f64; 7]) -> u32 {
    (r[0] as u32 / (a.profile_slots() * a.profile_vars())) % 2
}

/// A mid-morning departure of run 0 of day 2 with neighbours both sides.
fn pick(a: &TrackApi, l: u32) -> [f64; 7] {
    let v: Vec<[f64; 7]> = rows(a, l, 2.0 * DAY + 8.0 * 3600.0, 2.0 * DAY + 11.0 * 3600.0).into_iter().filter(|r| run_of(a, r) == 0).collect();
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
    assert_eq!(a.move_train(c, 0, t[4], 60.0), 0, "{}", a.issues());
    let now = rows(&a, c, t0, t1);
    assert_eq!(now.len(), base.len());
    let me = now.iter().find(|r| r[4] == t[4] && run_of(&a, r) == 0).unwrap();
    assert!(me[1] == t[1] + 60.0 && me[5] == 60.0 && me[6] == 1.0, "{me:?}");
    // only it and the trip of the train that runs it (its next departure) change; rows found by run and pattern departure, since
    // the moved one may change places in the order drawn
    let same = |b: &[f64; 7]| now.iter().any(|n| n.map(f64::to_bits) == b.map(f64::to_bits));
    let changed: Vec<[f64; 7]> = base.iter().filter(|b| !same(b)).copied().collect();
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
    for _ in 0..steps {
        assert_eq!(a.undo(), 0);
    }
    assert_eq!(bits(&rows(&a, c, t0, t1)), bits(&base), "undone to the bit");
    assert_eq!(a.move_train(c, 0, t[4] + 77.0, 60.0), 1);
    assert_eq!(a.move_refusal(c, 0, t[4] + 77.0, 60.0), "TrainMove:NoTrain:0::");
    assert_eq!(a.move_train(c, 0, t[4], 0.0), 0, "no step");
}

/// The express timed behind a local moved by the player reads as moved with it, by the same seconds.
#[test]
fn a_train_timed_with_a_moved_one_reads_as_moved_with_it() {
    let (mut w, _, local, express) = crate::track::overtake::tests::shinkansen();
    for (id, h) in [(local, 30.0f32), (express, 20.0f32)] {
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
    let theirs: Vec<[f64; 7]> = rows(&a, express, t0 - 7200.0, t1 + 7200.0).into_iter().filter(|r| r[6] != 0.0).collect();
    assert!(theirs.len() == ps.len() && theirs.iter().all(|r| r[6] == 2.0 && r[5] == 30.0), "{theirs:?} for {ps:?}");
}

/// A train that ran moved, before an edit that took the move back, still reads as moved by the player: the move its era ran.
#[test]
fn a_train_that_ran_moved_reads_the_move_it_ran() {
    let (w, _, c) = crate::track::hours_tests::corridor(3);
    let (mut a, c) = (api_on(w), c as u32);
    let t = pick(&a, c);
    let now = t[1] + 3600.0;
    a.w.apply(a.w.move_op(c, 0, t[4], 60.0).unwrap().unwrap()).unwrap();
    let before = a.w.svc.before_edit(&a.w.net, now);
    a.w.apply(a.w.move_op(c, 0, t[4], -60.0).unwrap().unwrap()).unwrap();
    a.w.svc.note_changes(&a.w.net, &before, now);
    assert!(a.w.svc.moves_of(c as usize).is_empty() && a.w.svc.eras_of(c as usize).len() == 1);
    let all = rows(&a, c, t[1] - 3600.0, now + 3600.0);
    let me = all.iter().find(|r| r[4] == t[4] && run_of(&a, r) == 0).unwrap();
    assert!(me[5] == 60.0 && me[6] == 1.0, "{me:?}");
    assert!(all.iter().filter(|r| r[4] >= now).all(|r| r[5] == 0.0 && r[6] == 0.0), "the trains after it run unmoved");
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
    let v: Vec<[f64; 7]> = base.iter().filter(|r| run_of(&a, r) == 0).copied().collect();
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
    let rv: Vec<[f64; 7]> = rbase.iter().filter(|r| run_of(&a, r) == 0).copied().collect();
    assert!(rv.len() >= 3, "{} weekend departures", rv.len());
    let t = rv[rv.len() / 2];
    assert_eq!(a.move_train(c, 0, t[4], 60.0), 0, "{}", a.issues());
    let me = rows(&a, c, r0, r1).into_iter().find(|r| r[4] == t[4] && run_of(&a, r) == 0).unwrap();
    assert!(me[5] == 60.0 && me[6] == 1.0, "{me:?}");
    assert_eq!(bits(&rows(&a, c, t0, t1)), bits(&base), "the weekdays are as they were");
    assert_eq!(a.line_move_count(c), 1);
}

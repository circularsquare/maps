use super::super::hours_tests::corridor;
use super::super::params::HIGH;
use super::super::moves::{MoveKind, Train};
use super::super::net::Weekend;
use super::super::overtake::tests::{set_passing, shinkansen};
use super::super::service::{Cal, Trip};
use super::super::tests::{edge, edit_line, headway_line, node, set_headway, station, terminals_at_dead_ends, world};
use super::super::moves::{self, Move};
use super::super::params::{slots_to_rows, WEEKDAYS, WEEKEND};
use super::super::timing::DAY_REF;
use super::super::world::{Op, TrackWorld};
use super::Why;

const DAY: f64 = 86400.0;

fn trips(w: &TrackWorld, l: usize, a: f64, b: f64) -> Vec<Trip> {
    w.svc.line_trips(&w.net, l, a, b)
}

/// A mid-morning departure of run 0 of day 2 with neighbours on both sides.
fn pick(w: &TrackWorld, l: usize) -> Trip {
    let v: Vec<Trip> = trips(w, l, 2.0 * DAY + 8.0 * 3600.0, 2.0 * DAY + 11.0 * 3600.0).into_iter().filter(|t| t.run == 0).collect();
    assert!(v.len() >= 3, "{} departures", v.len());
    v[v.len() / 2]
}

/// What the day's trains are as far as their identity goes: each departure, whether its train goes on, and whether a
/// drawn train stands between: the shape a move must leave alone.
fn shape(w: &TrackWorld, l: usize) -> Vec<(u8, u64, bool)> {
    let mut v: Vec<(u8, u64, bool)> = trips(w, l, 2.0 * DAY, 3.0 * DAY).iter().map(|t| (t.run, t.dep.to_bits(), t.next.is_some())).collect();
    v.sort();
    v
}

/// Step a train by `by` until the step is refused; the total reached and the reason.
fn walk(w: &mut TrackWorld, l: u32, t: &Trip, by: f64, steps: &mut usize) -> (f64, Why) {
    for _ in 0..200 {
        match w.move_op(l, t.run, t.dep, by) {
            Ok(Some(op)) => {
                w.apply(op).unwrap();
                *steps += 1;
            }
            Ok(None) => panic!("no step"),
            Err(e) => return (w.move_range(l, t.run, t.dep).unwrap().now, e.why),
        }
    }
    panic!("never refused")
}


/// Line `id` at half its trains on weekends, on a weekend pattern of its own.
fn half_weekends(w: &mut TrackWorld, id: u32) {
    w.apply(Op::Weekend { id, weekend: Weekend { share: 50, ..Weekend::default() } }).unwrap();
    assert!(w.svc.lattice(&w.net, id as usize).unwrap().rest_on, "line {id} runs its own weekends");
}

/// An edit late in a game, and every line's calendar all public holidays from its day on.
const LATE: f64 = 3684.0 * DAY + 9.0 * 3600.0;
fn holidays_after(w: &mut TrackWorld) {
    let cal = Cal::from_days(&(3684..3696).map(|d| (d, WEEKEND as u8)).collect::<Vec<_>>());
    w.svc.set_cal(vec![cal; w.net.line_count()], true);
}

fn dump(w: &TrackWorld, l: usize) -> String {
    format!("{:?}", trips(w, l, 2.0 * DAY, 3.0 * DAY))
}

/// A count line's train moves as far as it still makes its next departure (its 3 min turnaround less the 1 min it
/// must stand), each end refusing with its reason; no train enters or leaves service on the way; undone to the bit.
#[test]
fn a_train_on_a_count_line_moves_two_minutes_either_way() {
    let (mut w, _, c) = corridor(3);
    let t = pick(&w, c);
    let r = w.move_range(c as u32, t.run, t.dep).unwrap();
    assert!((r.hi - 120.0).abs() < 1.0 && (r.lo + 120.0).abs() < 1.0, "{r:?}");
    let stops = w.net.line_stops(c as u32).to_vec();
    assert!(matches!(r.hi_why, Why::Leaves { node, .. } if node == *stops.last().unwrap()), "{:?}", r.hi_why);
    assert!(matches!(r.lo_why, Why::Arrives { node, .. } if node == stops[0]), "{:?}", r.lo_why);

    let (base, shape0) = (dump(&w, c), shape(&w, c));
    let mut steps = 0;
    let (up, why) = walk(&mut w, c as u32, &t, 60.0, &mut steps);
    assert!((up - r.hi).abs() < 1e-3 && matches!(why, Why::Leaves { .. }), "{up} {why:?}");
    assert_eq!(shape(&w, c), shape0, "no train enters or leaves service, every train takes its next departure");
    let moved = trips(&w, c, t.draw - 10.0, t.draw + 300.0).into_iter().find(|x| x.run == t.run && x.dep == t.dep).unwrap();
    assert_eq!((moved.draw - t.draw) as f32, up as f32, "drawn that much later");
    assert!(moved.end <= moved.next.unwrap() + 1e-6, "it makes its next departure");
    let (down, why) = walk(&mut w, c as u32, &t, -60.0, &mut steps);
    assert!((down - r.lo).abs() < 1e-3 && matches!(why, Why::Arrives { .. }), "{down} {why:?}");
    assert_eq!(shape(&w, c), shape0);
    let moved = trips(&w, c, t.draw - 400.0, t.draw + 300.0).into_iter().find(|x| x.run == t.run && x.dep == t.dep).unwrap();
    let prev = trips(&w, c, t.draw - 4000.0, t.draw).into_iter().find(|x| x.takes(&moved)).unwrap();
    assert_eq!(prev.end, moved.draw);
    assert!(moved.draw - (prev.draw + w.svc.lines[c].prof_of(prev.run as usize, prev.level as usize, 0).duration) >= 59.0, "its train stood a minute at the first stop");
    // a step past the end says why and by how much
    let e = w.move_op(c as u32, t.run, t.dep, -60.0).unwrap_err();
    assert!((e.limit - r.lo).abs() < 1e-3 && e.why == r.lo_why);
    // undone step by step to the bit
    for _ in 0..steps { w.undo().unwrap().unwrap(); }
    assert_eq!(dump(&w, c), base);
    assert!(w.svc.moves_of(c).is_empty());
    assert_eq!(w.move_op(c as u32, t.run, t.dep, 0.0), Ok(None));
    assert_eq!(w.move_op(c as u32, t.run, t.dep + 77.0, 60.0).unwrap_err().why, Why::NoTrain);
}

/// A train keeps clear of its own line's trains each side, and the line's order never changes.
#[test]
fn a_train_keeps_clear_of_its_lines_neighbours() {
    let (mut w, h, _) = corridor(3);
    let t = pick(&w, h);
    let r = w.move_range(h as u32, t.run, t.dep).unwrap();
    // (earlier it may meet its own arrival first, where the line stands its spare time at the other end)
    assert!(matches!(r.hi_why, Why::Close { .. }) && matches!(r.lo_why, Why::Close { .. } | Why::Arrives { .. }), "{r:?}");
    let (mut steps, shape0) = (0, shape(&w, h));
    let (up, why) = walk(&mut w, h as u32, &t, 45.0, &mut steps);
    assert_eq!(shape(&w, h), shape0, "no train enters or leaves service on a headway line either");
    assert!(matches!(why, Why::Close { .. }) && (up - r.hi).abs() < 1e-3 && up > 100.0 && up < t.hw - 60.0, "{up} {why:?}");
    let day: Vec<Trip> = trips(&w, h, 2.0 * DAY, 3.0 * DAY).into_iter().filter(|x| x.run == 0).collect();
    let mut by_dep = day.clone();
    by_dep.sort_by(|a, b| a.dep.total_cmp(&b.dep));
    assert!(by_dep.windows(2).all(|p| p[1].draw - p[0].draw >= 60.0), "the order and a minute between hold");
    let (down, why) = walk(&mut w, h as u32, &t, -45.0, &mut steps);
    assert!(std::mem::discriminant(&why) == std::mem::discriminant(&r.lo_why) && (down - r.lo).abs() < 1e-3, "{down} {why:?}");
    assert_eq!(shape(&w, h), shape0);
}

/// A moved train holds its row: the line's next edit leaves the row's times where they were.
#[test]
fn a_moved_train_holds_its_row() {
    let build = || {
        let mut w = world();
        let n: Vec<u32> = (0..=4).map(|k| node(&mut w, k as f64 * 1500.0, 0.0, 0)).collect();
        for k in 0..4 { edge(&mut w, n[k], n[k + 1], &[], 0).unwrap(); }
        for &x in &n { station(&mut w, x, 200); }
        terminals_at_dead_ends(&mut w);
        let a = headway_line(&mut w, &n, [6.0, 4.0, 2.0]);
        let b = headway_line(&mut w, &n, [6.0, 4.0, 2.0]);
        (w, a, b)
    };
    let (mut w, _, b) = build();
    let t = trips(&w, b as usize, DAY + 8.0 * 3600.0, DAY + 9.0 * 3600.0).into_iter().find(|x| x.run == 0).unwrap();
    assert!(!w.svc.move_holds(&w.net, b as usize)[HIGH]);
    let op = w.move_op(b, 0, t.dep, 60.0).unwrap().unwrap();
    w.apply(op).unwrap();
    assert!(w.svc.move_holds(&w.net, b as usize)[HIGH], "the row of the train moved is held");
    let held = w.net.line_phase_of(b)[HIGH];
    set_headway(&mut w, b, [6.0, 3.0, 2.0]);
    assert_eq!(w.net.line_phase_of(b)[HIGH], held, "not placed again");
}

/// A move is a service edit with the edit lead: a train that left before the edit runs as it did, one after it moves.
#[test]
fn a_move_leaves_an_era_at_the_edit() {
    let (mut w, _, c) = corridor(3);
    let now = 2.0 * DAY + 9.0 * 3600.0;
    let all = trips(&w, c, now - 3.0 * 3600.0, now + 3.0 * 3600.0);
    let early = all.iter().find(|t| t.run == 0 && t.dep < now - 3600.0).copied().unwrap();
    let late = all.iter().find(|t| t.run == 0 && t.dep > now + 3600.0).copied().unwrap();
    let before = w.svc.before_edit(&w.net, now, None);
    for t in [early, late] {
        let op = w.move_op(c as u32, 0, t.dep, 60.0).unwrap().unwrap();
        w.apply(op).unwrap();
    }
    w.svc.note_changes(&w.net, &before, now);
    assert_eq!(w.svc.eras_of(c).len(), 1, "an era at the edit");
    assert!(w.svc.eras_of(c)[0].moves.is_empty(), "the trains before it ran no move");
    let after = trips(&w, c, now - 3.0 * 3600.0, now + 3.0 * 3600.0);
    let get = |t: &Trip| *after.iter().find(|x| x.run == 0 && x.dep == t.dep).unwrap();
    assert_eq!(get(&early).draw, early.draw, "a train that has left stays");
    assert_eq!(get(&late).draw, late.draw + 60.0, "a later one moves");
    assert!(w.svc.moves_of(c).iter().all(|m| m.kind == MoveKind::Own) && w.svc.moves_of(c).len() == 2);
    // a second click on the train that has left counts from the first
    let op = w.move_op(c as u32, 0, early.dep, 60.0).unwrap().unwrap();
    w.apply(op).unwrap();
    assert_eq!(w.move_range(c as u32, 0, early.dep).unwrap().now, 120.0);
    assert!(w.svc.moves_of(c).iter().any(|m| m.secs == 120.0) && w.svc.moves_of(c).len() == 2);
    assert_eq!(trips(&w, c, early.draw - 10.0, early.draw + 10.0).iter().find(|x| x.run == 0 && x.dep == early.dep).unwrap().draw, early.draw);
}


/// The day's trains of run 0 that run moved, as (dep, seconds).
fn moved_trains(w: &TrackWorld, l: usize, run: u8) -> Vec<(f64, f32)> {
    let mut v: Vec<(f64, f32)> = trips(w, l, 2.0 * DAY, 3.0 * DAY).iter().filter(|t| t.run == run && t.moved != 0.0).map(|t| (t.dep, t.moved)).collect();
    v.sort_by(|a, b| a.0.total_cmp(&b.0));
    v
}

fn key_at(w: &TrackWorld, l: usize, dep: f64) -> f64 {
    let lat = w.svc.lattice(&w.net, l).unwrap();
    moves::key_of(dep, lat.shift + lat.lead)
}

/// A move is the train leaving at a time of day: it runs on every day, and a rate step (a train more on a count line) or a
/// stop added at the first end leaves it on the departure nearest that time; undone to the bit.
#[test]
fn a_moved_train_stays_the_one_at_its_time_through_a_count_step_and_a_new_first_stop() {
    let (mut w, h, c) = corridor(3);
    let t = pick(&w, c);
    let op = w.move_op(c as u32, t.run, t.dep, 60.0).unwrap().unwrap();
    w.apply(op).unwrap();
    let key = key_at(&w, c, t.dep);
    let stored = w.net.stored_moves(c).to_vec();
    assert_eq!(moved_trains(&w, c, t.run), vec![(t.dep, 60.0)]);
    // the same time of day on another day
    let other = trips(&w, c, 4.0 * DAY, 5.0 * DAY).into_iter().filter(|x| x.run == t.run && x.moved != 0.0).count();
    assert_eq!(other, 1, "the move runs every day");
    assert_eq!(w.svc.moves_waiting(&w.net, c), 0);

    // a count step
    let before = dump(&w, c);
    let n = w.net.trains_of(c).unwrap();
    let tph = slots_to_rows(w.net.line_tph[c]);
    w.apply(Op::TrainCounts { id: c as u32, trains: Some([n[0] + 1, n[1], n[2]]), tph }).unwrap();
    let got = moved_trains(&w, c, t.run);
    assert_eq!(got.len(), 1, "{got:?}");
    let hw = trips(&w, c, t.dep - 100.0, t.dep + 100.0)[0].hw;
    assert!(moves::apart(key_at(&w, c, got[0].0), key) < 0.5 * hw && got[0].1 > 0.0 && got[0].1 <= 60.0, "{got:?} {key} {hw}");
    w.undo().unwrap().unwrap();
    assert_eq!(dump(&w, c), before, "undone to the bit");
    assert_eq!(&*w.net.stored_moves(c), &stored[..]);

    // a stop added at the first end: the line starts a station earlier
    let stops = w.net.line_stops(c as u32).to_vec();
    let first = w.net.line_path(h as u32)[0];
    let mut d = w.net.line_data(c as u32).unwrap();
    d.stops.insert(0, w.net.line_stops(h as u32)[0]);
    d.path.insert(0, first);
    assert_ne!(d.stops, stops);
    edit_line(&mut w, c as u32, d).unwrap();
    let got = moved_trains(&w, c, t.run);
    assert_eq!(got.len(), 1, "{got:?}");
    assert!(got[0].1 > 0.0 && got[0].1 <= 60.0, "{got:?}");
    w.undo().unwrap().unwrap();
    assert_eq!(dump(&w, c), before);
    assert_eq!(&*w.net.stored_moves(c), &stored[..]);
}

/// An Offset step on the row moves the train's key with the row: the train that was moved is the same one, a half minute
/// later, with its seconds; undone to the bit.
#[test]
fn an_offset_step_keeps_the_moved_train() {
    let (mut w, _, c) = corridor(3);
    let t = pick(&w, c);
    let op = w.move_op(c as u32, t.run, t.dep, 60.0).unwrap().unwrap();
    w.apply(op).unwrap();
    let (before, stored) = (dump(&w, c), w.net.stored_moves(c).to_vec());
    let row = w.net.row_slots(c).iter().position(|&(k, _)| k == w.net.place(c, t.level as usize)).unwrap();
    let op = w.nudge_op(c as u32, row, 30.0, false).unwrap().unwrap();
    w.apply(op).unwrap();
    let got = moved_trains(&w, c, t.run);
    assert_eq!(got.len(), 1, "{got:?}");
    assert!((got[0].0 - (t.dep + 30.0)).abs() < 1e-3 && got[0].1 == 60.0, "{got:?} against {}", t.dep + 30.0);
    w.undo().unwrap().unwrap();
    assert_eq!(dump(&w, c), before, "undone to the bit");
    assert_eq!(&*w.net.stored_moves(c), &stored[..]);
}

/// A line turned round (its first and last stops swapped) keeps each moved train in the other direction; a line removed
/// takes them, and its undo gives them back.
#[test]
fn a_turned_round_or_removed_line_takes_its_moves_along() {
    let (mut w, _, c) = corridor(3);
    let t = pick(&w, c);
    let op = w.move_op(c as u32, t.run, t.dep, 60.0).unwrap().unwrap();
    w.apply(op).unwrap();
    let stored = w.net.stored_moves(c).to_vec();
    let mut d = w.net.line_data(c as u32).unwrap();
    d.stops.reverse();
    d.path = d.path.iter().rev().map(|&p| w.net.reverse_entry(p)).collect();
    edit_line(&mut w, c as u32, d).unwrap();
    let now = w.net.stored_moves(c);
    assert_eq!((now.len(), now[0].run, now[0].at, now[0].secs), (1, 1 - stored[0].run, stored[0].at, 60.0));
    w.undo().unwrap().unwrap();
    assert_eq!(&*w.net.stored_moves(c), &stored[..]);
    w.apply(Op::Line { id: c as u32, data: None }).unwrap();
    assert!(w.net.stored_moves(c).is_empty() && w.svc.moves_of(c).is_empty());
    w.undo().unwrap().unwrap();
    assert_eq!(&*w.net.stored_moves(c), &stored[..]);
}

/// Seconds stored beyond the room a train has run clamped to it, and the stored value stays; a move no departure is near
/// waits, counted, and runs nothing. The room is the one on the move's own kind of day: the same where the days after the
/// line's last edit are all holidays.
#[test]
fn stored_seconds_run_clamped_and_a_move_with_no_train_waits() {
    let (mut w, _, c) = corridor(3);
    let t = pick(&w, c);
    let r = w.move_range(c as u32, t.run, t.dep).unwrap();
    let key = key_at(&w, c, t.dep);
    w.set_moves(c, vec![Move::new(t.run, key, 500.0, moves::MoveKind::Own, 0)]);
    w.retime();
    assert_eq!(w.net.stored_moves(c)[0].secs, 500.0);
    assert!((w.svc.moves_of(c)[0].secs as f64 - r.hi).abs() < 1e-3, "{} against {}", w.svc.moves_of(c)[0].secs, r.hi);
    assert!((moved_trains(&w, c, t.run)[0].1 as f64 - r.hi).abs() < 1e-3);
    // a line with no trains has no departure for it: it waits, and runs again when the trains come back
    w.set_moves(c, vec![Move::new(t.run, key, 60.0, moves::MoveKind::Own, 0)]);
    let tph = slots_to_rows(w.net.line_tph[c]);
    w.apply(Op::TrainCounts { id: c as u32, trains: Some([0, 0, 0]), tph }).unwrap();
    assert!(moved_trains(&w, c, t.run).is_empty());
    assert_eq!(w.svc.moves_waiting(&w.net, c), 1);
    assert_eq!(w.net.stored_moves(c).len(), 1);
    w.undo().unwrap().unwrap();
    assert_eq!(w.svc.moves_waiting(&w.net, c), 0);
    assert_eq!(moved_trains(&w, c, t.run), vec![(t.dep, 60.0)]);
    // T-6613: edited late in a game, right before a stretch of holidays, on a line with its own weekend trains
    half_weekends(&mut w, c as u32);
    let before = w.svc.before_edit(&w.net, LATE, None);
    w.set_moves(c, vec![Move::new(t.run, key, 500.0, moves::MoveKind::Own, 0)]);
    w.retime();
    w.svc.note_changes(&w.net, &before, LATE);
    assert!(w.svc.ref_day_row(c, WEEKDAYS) >= 3685, "its reference day is after the edit");
    w.retime();
    let limit = w.svc.moves_of(c)[0].secs;
    assert!((limit as f64 - r.hi).abs() < 1.0, "no calendar: {limit} against {}", r.hi);
    holidays_after(&mut w);
    w.retime();
    assert_eq!(w.svc.moves_of(c)[0].secs, limit, "held at its limit over the holidays");

    // next to a holiday, a train goes as far as it is then held at: Monday's (day 8) late trains, 10 min apart, before a
    // Tuesday holiday's, 20 min apart
    let (mut w, h, _) = corridor(3);
    set_headway(&mut w, h as u32, [6.0; 3]);
    half_weekends(&mut w, h as u32);
    w.svc.set_cal(vec![Cal::from_days(&[(9, WEEKEND as u8)]); w.net.line_count()], true);
    // (weekend nights 5 minutes earlier, so the first train of Tuesday's timetable leaves before midnight)
    w.apply(w.nudge_op(h as u32, 2, -300.0, true).unwrap().unwrap()).unwrap();
    let (from, to) = (8.0 * DAY + 23.0 * 3600.0, 9.0 * DAY);
    let (monday, tuesday): (Vec<Trip>, Vec<Trip>) = trips(&w, h, from, to).into_iter().filter(|t| t.dep >= from && t.dep < to).partition(|t| t.day == 8);
    assert!(monday.len() > 5 && !tuesday.is_empty(), "{} trains of Monday's timetable, {} of Tuesday's", monday.len(), tuesday.len());
    // (a train of Tuesday's timetable leaving before midnight is on no Monday but this one: it moves all the same)
    for t in &tuesday {
        assert!(w.move_op(h as u32, t.run, t.dep, -60.0).is_ok_and(|op| op.is_some()), "{t:?}");
    }
    for t in &monday {
        let r = w.move_range(h as u32, t.run, t.dep).unwrap();
        for (far, end) in [(40_000.0, r.hi), (-40_000.0, r.lo)] {
            w.set_moves(h, vec![Move::new(t.run, key_at(&w, h, t.dep), far, MoveKind::Own, WEEKDAYS as u8)]);
            w.retime();
            let held = w.svc.moves_of(h)[0].secs as f64;
            assert!((held - end).abs() < 1e-3, "offered {end}, held at {held}: {t:?} {r:?}");
        }
        w.set_moves(h, vec![]);
        w.retime();
    }

    // the first move of a line with no weekend trains of its own, made on a public holiday (day 2), is the holiday's
    let (mut w, _, c) = corridor(3);
    let (t, before) = (pick(&w, c), w.svc.trips_key(&w.net, c));
    w.svc.set_cal(vec![Cal::from_days(&[(2, WEEKEND as u8)]); w.net.line_count()], true);
    assert_eq!(w.svc.trips_key(&w.net, c), before, "a calendar changes nothing for a line with no moves");
    let op = w.move_op(c as u32, t.run, t.dep, 60.0).unwrap().unwrap();
    w.apply(op).unwrap();
    assert_eq!(w.net.stored_moves(c)[0].row, WEEKEND as u8, "a move of the holiday's kind of day");
    assert_eq!(moved_trains(&w, c, t.run), vec![(t.dep, 60.0)], "it runs that day");
    let on = |day: f64| trips(&w, c, day * DAY, (day + 1.0) * DAY).iter().filter(|t| t.moved != 0.0).count();
    assert_eq!((on(3.0), on(6.0)), (0, 1), "no weekday has it, the next Saturday does");
}

/// Local and express headways (minutes) on the test line: far enough apart that a train has room to move.
// 36/24 min (was 30/20 min, same 3:2 ratio): HSR turnbacks pushed 20 min onto a 3600 s stand boundary so expresses had < 30 s of spare stand
const HL: f32 = 36.0;
const HX: f32 = 24.0;

/// Every mid-morning departure of run 0 of `line` with a train timed with it that the group can move 40 s either way, and its
/// partners (T-4548).
fn partnered(w: &TrackWorld, line: u32) -> Vec<(Trip, Vec<Train>)> {
    let (a, b) = (2.0 * DAY + 6.0 * 3600.0, 2.0 * DAY + 14.0 * 3600.0);
    trips(w, line as usize, a, b)
        .into_iter()
        .filter(|t| t.run == 0)
        .filter_map(|t| {
            let lat = w.svc.lattice(&w.net, line as usize)?;
            let me = w.svc.train_at(&w.net, line as usize, 0, moves::key_of(t.dep, lat.shift + lat.lead))?;
            let ps = w.svc.partners(me);
            (!ps.is_empty() && w.move_op(line, 0, t.dep, 40.0).is_ok() && w.move_op(line, 0, t.dep, -40.0).is_ok()).then_some((t, ps))
        })
        .collect()
}

/// A train's own timetable's length, by its place in the day.
fn run_secs(w: &TrackWorld, t: Train) -> f64 {
    let ls = &w.svc.lines[t.line as usize];
    ls.prof_of(t.run as usize, t.lev as usize, ls.runs[t.run as usize].var_at(t.lev as usize, t.place)).duration
}

/// An express with nowhere to pass follows its local: a step of the local moves its express by the same seconds, the express
/// keeps the waits it had behind it, the whole group stops at the tightest range, and a step back to 0 takes the express back.
/// Resetting the local's moved trains takes the express back too, on any date, and leaves the express's weekend moves.
#[test]
fn a_local_moves_the_express_timed_behind_it() {
    let _live = crate::track::params::live_rules_for_test();
    let (mut w, _, local, express) = shinkansen();
    for (id, h) in [(local, HL), (express, HX)] {
        set_headway(&mut w, id, [60.0 / h, 60.0 / h, 0.0]);
    }
    let all = partnered(&w, local);
    assert!(all.len() >= 5, "{} locals with a train timed behind them", all.len());
    let base = dump_both(&w, local, express);
    // a step of 30 s on each: the express goes the same seconds, and keeps its waits unless it has no room left for them (a
    // train moved later has that much less stand at its far end, and its waits are fitted into what is left)
    let (mut kept, mut cut) = (0, 0);
    let mut shown = None;
    for (t, ps) in &all {
        assert!(ps.iter().all(|p| p.line == express), "{ps:?}");
        let before: Vec<f64> = ps.iter().map(|p| run_secs(&w, *p)).collect();
        w.apply(w.move_op(local, t.run, t.dep, 30.0).unwrap().unwrap()).unwrap();
        let with = w.svc.moves_of(express as usize);
        assert!(with.len() == ps.len() && with.iter().all(|m| m.kind == MoveKind::With && (m.secs - 30.0).abs() < 1e-3), "the same seconds: {with:?}");
        let own = w.svc.moves_of(local as usize);
        assert!(own.len() == 1 && own[0].kind == MoveKind::Own && (own[0].secs - 30.0).abs() < 1e-3, "{own:?}");
        let after: Vec<f64> = ps.iter().map(|p| run_secs(&w, *p)).collect();
        if before.iter().zip(&after).all(|(b, a)| (a - b).abs() < 1.0) {
            kept += 1;
            shown.get_or_insert((*t, ps.clone()));
        } else {
            cut += 1;
        }
        w.undo().unwrap().unwrap();
        assert_eq!(dump_both(&w, local, express), base, "undone to the bit");
    }
    eprintln!("{kept} expresses keep their waits, {cut} have less room for them after the move");
    assert!(kept == all.len(), "{cut} expresses lose waits behind the local");
    let (t, _) = shown.unwrap();
    w.apply(w.move_op(local, t.run, t.dep, 30.0).unwrap().unwrap()).unwrap();
    assert!(w.svc.move_holds(&w.net, express as usize)[0], "the express's row is held with it");
    // walk to the end: the step stops at the tightest range of the group, the express always the local's seconds
    let mut steps = 1;
    let (up, _) = walk(&mut w, local, &t, 30.0, &mut steps);
    let top = w.svc.moves_of(express as usize).iter().map(|m| m.secs as f64).fold(f64::NEG_INFINITY, f64::max);
    assert!((top - up).abs() < 1e-3 && up > 30.0 && up <= 300.0 + 1e-3, "{up} {top}");
    // back to 0: the express is where it was
    let now = w.move_range(local, t.run, t.dep).unwrap().now;
    w.apply(w.move_op(local, t.run, t.dep, -now).unwrap().unwrap()).unwrap();
    assert!(w.svc.moves_of(local as usize).is_empty() && w.svc.moves_of(express as usize).is_empty());
    assert_eq!(dump_both(&w, local, express), base);
    // T-6613: both lines with weekend trains of their own, the local moved late in a game, right before a stretch of holidays
    for id in [local, express] {
        half_weekends(&mut w, id);
    }
    let (t, ps) = partnered(&w, local).into_iter().next().expect("still timed on weekdays");
    let before = w.svc.before_edit(&w.net, LATE, None);
    w.apply(w.move_op(local, t.run, t.dep, 30.0).unwrap().unwrap()).unwrap();
    w.svc.note_changes(&w.net, &before, LATE);
    let with = w.net.stored_moves(express as usize).to_vec();
    assert!(with.len() == ps.len() && with.iter().all(|m| m.kind == MoveKind::With), "{with:?}");
    // a weekend train of the express moved at the same time of day is no partner of the local's
    let rest = Move::new(with[0].run, with[0].at, 30.0, MoveKind::Own, WEEKEND as u8);
    w.apply(Op::MoveTrain { line: express, moves: with.iter().copied().chain([rest]).collect() }).unwrap();
    holidays_after(&mut w);
    w.retime();
    let stored = |w: &TrackWorld| [local, express].map(|l| w.net.stored_moves(l as usize).to_vec());
    let was = stored(&w);
    assert_eq!((was[0].len(), was[1].len()), (1, with.len() + 1));
    let op = w.reset_moves_op(local).unwrap();
    w.apply(op).unwrap();
    assert_eq!(stored(&w), [vec![], vec![rest]], "the express's trains go back with the local, its weekend move stays");
    w.undo().unwrap().unwrap();
    assert_eq!(stored(&w), was, "one undo brings both back");
}

fn dump_both(w: &TrackWorld, a: u32, b: u32) -> String {
    format!("{}{}", dump(w, a as usize), dump(w, b as usize))
}

/// An express every local waits for at a passing station moves with the one local moved, not with the other locals it passes:
/// one step, never through a partner.
#[test]
fn an_express_passing_two_locals_moves_only_with_the_one_moved() {
    let (mut w, n, local, express) = shinkansen();
    for (id, h) in [(local, 10.0f32), (express, 10.0f32)] {
        set_headway(&mut w, id, [60.0 / h, 60.0 / h, 0.0]);
    }
    set_passing(&mut w, &n[1..6], true);
    // the express's partners are the locals that wait for it: find one with several
    let express_train = trips(&w, express as usize, 2.0 * DAY + 8.0 * 3600.0, 2.0 * DAY + 12.0 * 3600.0).into_iter().filter(|t| t.run == 0).find_map(|t| {
        let lat = w.svc.lattice(&w.net, express as usize)?;
        let me = w.svc.train_at(&w.net, express as usize, 0, moves::key_of(t.dep, lat.shift + lat.lead))?;
        let ps = w.svc.partners(me);
        (ps.len() >= 2).then_some((t, ps))
    });
    let (_, ps) = express_train.expect("an express two locals wait for");
    assert!(ps.iter().all(|p| p.line == local), "{ps:?}");
    // move the first of the locals: its express moves, and so does no other local
    let first = ps[0];
    let (lat, k) = (w.svc.lattice(&w.net, local as usize).unwrap(), w.svc.place_key(&w.net, first).unwrap());
    let t = trips(&w, local as usize, 2.0 * DAY + 6.0 * 3600.0, 2.0 * DAY + 14.0 * 3600.0).into_iter().find(|x| x.run == first.run && moves::apart(moves::key_of(x.dep, lat.shift + lat.lead), k) < 1.0).unwrap();
    let op = w.move_op(local, t.run, t.dep, 30.0).unwrap().unwrap();
    w.apply(op).unwrap();
    let ours = w.svc.moves_of(local as usize);
    assert!(ours.len() == 1 && ours[0].kind == MoveKind::Own, "no other local moves: {ours:?}");
    assert!(ps[1..].iter().all(|p| w.svc.partners(*p).iter().all(|x| x.line != local)), "(a local's partners are expresses)");
    let theirs = w.svc.moves_of(express as usize);
    assert!(!theirs.is_empty() && theirs.iter().all(|m| m.kind == MoveKind::With && (m.secs - ours[0].secs).abs() < 1e-3), "{theirs:?}");
}

/// A train on a sparse line (1 train every 4 h, leaving service between trips) moves hours either way until it meets
/// its own line's neighbour, is found in its new hour by `line_trips` and `trips`, ends at its moved end when moved
/// earlier, and undoes to the bit.
#[test]
fn a_train_with_hours_of_slack_moves_hours() {
    let (mut w, ns) = super::super::tests::corridor(6);
    terminals_at_dead_ends(&mut w);
    let h = super::super::tests::new_line(&mut w, &ns, [8, 4, 2]) as usize;
    set_headway(&mut w, h as u32, [0.25, 0.25, 0.25]);
    let v: Vec<Trip> = trips(&w, h, 2.0 * DAY + 4.0 * 3600.0, 2.0 * DAY + 20.0 * 3600.0).into_iter().filter(|t| t.run == 0).collect();
    assert!(v.len() >= 3, "{} departures", v.len());
    let t = v[v.len() / 2];
    assert!(t.next.is_none(), "sparse line's trains leave service between trips: {t:?}");
    let r = w.move_range(h as u32, t.run, t.dep).unwrap();
    assert!(r.hi > 3600.0 && r.lo < -3600.0, "{r:?}");
    assert!(matches!(r.hi_why, Why::Close { .. }) && matches!(r.lo_why, Why::Close { .. }), "{r:?}");

    let (base, shape0) = (dump(&w, h), shape(&w, h));
    let mut steps = 0;
    let (up, why) = walk(&mut w, h as u32, &t, 600.0, &mut steps);
    assert!((up - r.hi).abs() < 1e-3 && matches!(why, Why::Close { .. }), "{up} {why:?}");
    assert_eq!(shape(&w, h), shape0);
    let from_line = trips(&w, h, t.dep + 2.0 * 3600.0, t.dep + r.hi + 3600.0)
        .into_iter()
        .find(|x| x.run == t.run && x.dep == t.dep)
        .expect("moved trip found in window starting 2 h after unmoved dep");
    let from_trips = w.svc.trips(&w.net, from_line.draw - 60.0, from_line.draw + 3600.0)
        .into_iter()
        .find(|x| x.line == h as u32 && x.run == t.run && x.dep == t.dep)
        .expect("moved trip found by svc.trips over its new hour");
    assert_eq!(from_line, from_trips);
    assert!((from_line.draw - (t.draw + up)).abs() < 1e-3, "{from_line:?}");

    let (down, why) = walk(&mut w, h as u32, &t, -600.0, &mut steps);
    assert!((down - r.lo).abs() < 1e-3 && matches!(why, Why::Close { .. }), "{down} {why:?}");
    assert_eq!(shape(&w, h), shape0);
    let early = trips(&w, h, t.dep + down - 60.0, t.dep + down + 3600.0)
        .into_iter()
        .find(|x| x.run == t.run && x.dep == t.dep)
        .expect("earlier-moved trip found in its new window");
    assert!(early.next.is_none(), "{early:?}");
    assert!((early.end - (early.ready + early.moved as f64)).abs() < 1e-3, "ends at moved end: {early:?}");
    assert!(
        w.svc.trips(&w.net, early.end + 60.0, t.ready).iter().all(|x| !(x.line == h as u32 && x.run == t.run && x.dep == t.dep)),
        "not drawn parked at far end after moved end"
    );

    for _ in 0..steps {
        w.undo().unwrap().unwrap();
    }
    assert_eq!(dump(&w, h), base);
    assert!(w.svc.moves_of(h).is_empty());
}

/// A headway line whose trains hand over and wait ~10 min at each end moves as far as each end's stand minus 60 s.
#[test]
fn a_train_moves_as_far_as_it_stands() {
    let (mut w, h, _) = corridor(3);
    let rt = w.svc.lines[h].round_trip[HIGH];
    let tph = (3600.0 / (rt + 1200.0)) as f32;
    set_headway(&mut w, h as u32, [tph, tph, tph]);
    let v: Vec<Trip> = trips(&w, h, 2.0 * DAY + 7.0 * 3600.0, 2.0 * DAY + 13.0 * 3600.0).into_iter().filter(|t| t.run == 0).collect();
    assert!(v.len() >= 3, "{} departures", v.len());
    let t = v[v.len() / 2];
    let next = t.next.expect("train hands over at far end");
    let prev = trips(&w, h, t.draw - 4000.0, t.draw).into_iter().find(|x| x.takes(&t)).expect("train handed over from prior trip");
    let ls = &w.svc.lines[h];
    let far_stand = next - (t.draw + ls.prof_of(t.run as usize, t.level as usize, 0).duration);
    let first_stand = t.draw - (prev.draw + ls.prof_of(prev.run as usize, prev.level as usize, 0).duration);
    let r = w.move_range(h as u32, t.run, t.dep).unwrap();
    assert!(r.hi > 120.0 && -r.lo > 120.0, "{r:?}");
    assert!((r.hi - (far_stand - 60.0)).abs() < 1.0 && matches!(r.hi_why, Why::Leaves { .. }), "{r:?} far_stand={far_stand}");
    assert!((r.lo + (first_stand - 60.0)).abs() < 1.0 && matches!(r.lo_why, Why::Arrives { .. }), "{r:?} first_stand={first_stand}");
}

/// T-7412: where both ends of a line leave together, how much earlier a train can go is set by the train that runs it: moving
/// the train that left together with that one's last trip, or the one leaving the other end with this train, changes nothing.
#[test]
fn t7412_earlier_limit_is_its_own_trains() {
    let (mut w, ns) = super::super::tests::corridor(6);
    terminals_at_dead_ends(&mut w);
    let h = headway_line(&mut w, &ns, [6.0; 3]);
    let l = h as usize;
    let morning = |w: &TrackWorld| trips(w, l, 2.0 * DAY + 8.0 * 3600.0, 2.0 * DAY + 11.0 * 3600.0);
    let facing = |v: &[Trip], t: &Trip| v.iter().find(|u| u.run != t.run && u.draw == t.draw).copied();
    let mut tried = vec![];
    let found = [10.0f32, 15.0, 20.0].into_iter().any(|min| {
        set_headway(&mut w, h, [60.0 / min; 3]);
        let v = morning(&w);
        tried.push((min, v.iter().take(4).map(|t| (t.run, t.draw)).collect::<Vec<_>>()));
        v.iter().filter(|t| t.run == 0).all(|t| facing(&v, t).is_some())
    });
    assert!(found, "both ends leave at exactly the same time: {tried:?}");

    let v = morning(&w);
    for run in [0, 1] {
        let mine: Vec<&Trip> = v.iter().filter(|t| t.run == run).collect();
        let (last, me) = (mine[mine.len() / 2 - 1], mine[mine.len() / 2]);
        let was = w.move_range(h, me.run, me.dep).unwrap();
        assert!(matches!(was.lo_why, Why::Arrives { .. }), "{was:?}");
        // `last` left as this train's own last trip did, from the other end
        for other in [*last, facing(&v, me).unwrap()] {
            let op = w.move_op(h, other.run, other.dep, -60.0).unwrap().unwrap();
            w.apply(op).unwrap();
            let now = w.move_range(h, me.run, me.dep).unwrap();
            assert!((now.lo - was.lo).abs() < 1e-3 && matches!(now.lo_why, Why::Arrives { .. }), "run {run}, other {other:?}: {was:?} then {now:?}");
            w.undo().unwrap().unwrap();
        }
    }
}

/// A moved train cannot cross local midnight either way: its range ends just before the next midnight (later) or at
/// its day's midnight (earlier), and walking later stops refused with `Why::Midnight`.
#[test]
fn a_train_stops_at_midnight() {
    let (mut w, h, c) = corridor(3);
    w.apply(Op::Line { id: c as u32, data: None }).unwrap();
    set_headway(&mut w, h as u32, [0.25, 0.25, 0.0]);
    let shift = w.svc.lines[h].shift;
    let (day2, day3, day4) = (2.0 * DAY - shift, 3.0 * DAY - shift, 4.0 * DAY - shift);
    let v2: Vec<Trip> = trips(&w, h, day2, day3).into_iter().filter(|t| t.run == 0 && ((t.dep + shift) / DAY).floor() as i64 == 2).collect();
    let last = *v2.last().expect("run 0 departure on local day 2");
    let v3: Vec<Trip> = trips(&w, h, day3, day4).into_iter().filter(|t| t.run == 0 && ((t.dep + shift) / DAY).floor() as i64 == 3).collect();
    let first = *v3.first().expect("run 0 departure on local day 3");

    let r = w.move_range(h as u32, last.run, last.dep).unwrap();
    assert_eq!(r.hi_why, Why::Midnight, "last={last:?} r={r:?} v2={v2:?}");
    assert_eq!(((r.base + r.hi + shift) / DAY).floor() as i64, 2, "r={r:?} day3={day3}");
    assert!(r.base + r.hi < day3 && day3 - (r.base + r.hi) <= moves::MIN_MOVE_S + 1e-6, "r={r:?} day3={day3}");

    let r3 = w.move_range(h as u32, first.run, first.dep).unwrap();
    assert_eq!(r3.lo_why, Why::Midnight, "first={first:?} r3={r3:?} v3={v3:?}");
    assert!((r3.base + r3.lo - day3).abs() < 1e-6, "r3={r3:?} day3={day3}");

    let (shape0, mut steps) = (shape(&w, h), 0);
    let (up, why) = walk(&mut w, h as u32, &last, 600.0, &mut steps);
    assert!((up - r.hi).abs() < 1e-3 && why == Why::Midnight, "up={up} why={why:?}");
    // Day 1 is also a weekday, so its copy of `last` now leaves at 23:59:59.5 and finishes after day 2's midnight.
    let mut expected_shape = shape0;
    expected_shape.push((last.run, (last.dep - DAY).to_bits(), false));
    expected_shape.sort();
    assert_eq!(shape(&w, h), expected_shape);
    let moved = trips(&w, h, last.dep - 60.0, day3 + 3600.0).into_iter().find(|x| x.run == last.run && x.dep == last.dep).expect("moved trip");
    assert!(moved.draw < day3, "moved={moved:?} day3={day3}");
}

/// A stored move reaching past midnight (e.g. from an older save) is clamped to run before midnight while keeping its
/// stored seconds in `Network::line_moves`.
#[test]
fn a_stored_move_past_midnight_runs_before_it() {
    let (mut w, h, c) = corridor(3);
    w.apply(Op::Line { id: c as u32, data: None }).unwrap();
    set_headway(&mut w, h as u32, [0.25, 0.25, 0.0]);
    let shift = w.svc.lines[h].shift;
    let (day2, day3) = (2.0 * DAY - shift, 3.0 * DAY - shift);
    let v2: Vec<Trip> = trips(&w, h, day2, day3).into_iter().filter(|t| t.run == 0 && ((t.dep + shift) / DAY).floor() as i64 == 2).collect();
    let last = *v2.last().expect("run 0 departure on local day 2");
    let lat = w.svc.lattice(&w.net, h).unwrap();
    let key = moves::key_of(last.dep, lat.shift + lat.lead);
    let row = lat.row_at(last.dep) as u8;
    let past = (day3 + 1800.0 - last.draw) as f32;
    w.apply(Op::MoveTrain { line: h as u32, moves: vec![Move::new(last.run, key, past, MoveKind::Own, row)] }).unwrap();

    let moved = trips(&w, h, last.dep - 60.0, day3 + 3600.0).into_iter().find(|x| x.run == last.run && x.dep == last.dep).expect("moved trip");
    assert!(moved.draw < day3, "moved={moved:?} day3={day3}");
    let stored = w.net.stored_moves(h);
    assert_eq!(stored.len(), 1);
    assert!((stored[0].secs - past).abs() < 1e-3, "stored={stored:?} past={past}");
}

/// T-7214: rule 1 and `timing::floor` share `LineSvc::stand_left` on the real stand.
/// 1. Where no step catches a new express (`30/30` later; `30/10`, `20/10`, `30/30` earlier), walking in 60 s steps
///    stops at rule 1 (`Why::Leaves` / `Why::Arrives`) with the trip's own variant still kept (`var > 0`).
/// 2. Gap 1 (T-7214-design.md): on `30/10` and `20/10`, a +60 s step later catches a new express (+428 s of waits)
///    whose own timetable no longer fits before the original next departure, so `floor` drops it to variant 0 without
///    jumping a headway in `hand_over`.
#[test]
fn a_moved_local_keeps_its_own_waits() {
    let _live = crate::track::params::live_rules_for_test();
    let setup = |hl: f32, hx: f32| {
        let (mut w, n, local, express) = shinkansen();
        for (id, h) in [(local, hl), (express, hx)] {
            set_headway(&mut w, id, [60.0 / h, 60.0 / h, 0.0]);
        }
        set_passing(&mut w, &n[1..6], true);
        (w, local)
    };
    let day = DAY_REF as f64 * DAY;
    let (a, b) = (day + 6.0 * 3600.0, day + 14.0 * 3600.0);

    // 1a. Later walk with no new express catch inside the walk (30/30): rule 1 stops where the train's own waits still
    // fit, and floor agrees (keeps var > 0) all the way to Why::Leaves.
    {
        let (mut w, local) = setup(30.0, 30.0);
        let ts = trips(&w, local as usize, a + 3.0 * 3600.0, a + 5.0 * 3600.0);
        let room = |w: &TrackWorld, t: &Trip| w.move_range(local, t.run, t.dep).map_or(0.0, |r| r.hi);
        let t = *ts.iter().filter(|t| t.run == 0 && t.var > 0).max_by(|x, y| room(&w, x).total_cmp(&room(&w, y))).expect("30/30 local with own timetable");
        let mut steps = 0;
        let (total, why) = walk(&mut w, local, &t, 60.0, &mut steps);
        let now = *trips(&w, local as usize, t.draw - 600.0, t.draw + 3.0 * 3600.0).iter().find(|x| x.run == t.run && x.dep == t.dep).expect("moved trip");
        assert!(matches!(why, Why::Leaves { .. }), "30/30 later: expected Why::Leaves, got {why:?}");
        assert!(now.var > 0, "30/30 later: moved local fell back to variant 0 after +{total:.0}s ({why:?})");
        assert_eq!(now.next, t.next, "30/30 later: next departure must not jump a headway");
        assert!(now.next.is_some_and(|nx| now.end <= nx + 1e-3), "30/30 later: end {:?} > next {:?}", now.end, now.next);
    }

    // 1b. Earlier walk (30/10, 20/10, 30/30): moving a train earlier behind a trip with its own waits stops where those
    // waits still fit (Why::Arrives), and floor keeps the previous trip's variant.
    for (hl, hx) in [(30.0f32, 10.0f32), (20.0, 10.0), (30.0, 30.0)] {
        let (mut w, local) = setup(hl, hx);
        let all = trips(&w, local as usize, a, b);
        let ts = trips(&w, local as usize, a + 3.0 * 3600.0, a + 5.0 * 3600.0);
        let pair = ts.iter().find_map(|t2| {
            all.iter().find(|p| p.takes(t2) && p.var > 0).map(|&p| (*t2, p))
        });
        let (t2, prev) = pair.unwrap_or_else(|| panic!("{hl}/{hx}: expected a train whose previous trip has a variant"));
        let mut steps = 0;
        let (total, why) = walk(&mut w, local, &t2, -60.0, &mut steps);
        let prev_now = *trips(&w, local as usize, prev.dep - 600.0, prev.dep + 3.0 * 3600.0).iter().find(|x| x.run == prev.run && x.dep == prev.dep).expect("prev trip");
        let t2_now = *trips(&w, local as usize, t2.dep - 3600.0, t2.dep + 3600.0).iter().find(|x| x.run == t2.run && x.dep == t2.dep).expect("moved t2 trip");
        let t2_ref = *w.svc.ref_trips(&w.net, local as usize).iter().find(|x| x.run == t2.run && (x.dep - t2.dep).abs() < 0.5).expect("ref t2 trip");
        assert!(matches!(why, Why::Arrives { .. }), "{hl}/{hx} earlier: expected Why::Arrives, got {why:?}");
        assert!(prev_now.var > 0, "{hl}/{hx} earlier: previous trip fell back to variant 0 after {total:.0}s ({why:?})");
        assert!(prev_now.next.is_some_and(|nx| prev_now.end <= nx + 1e-3), "{hl}/{hx} earlier: end {:?} > next {:?}", prev_now.end, prev_now.next);
        assert_eq!(t2_now.next, t2_ref.next, "{hl}/{hx} earlier: drawn pairing must match var-0 ref_trips pairing");
    }

    // 2. Gap 1 pinned: on 30/10 and 20/10, rule 1 tightens step 0's hi using me.var, but a +60 s step later catches a
    // new express whose waits exceed the remaining stand; floor drops it to variant 0 while keeping its original next
    // departure (no headway jump).
    for (hl, hx) in [(30.0f32, 10.0f32), (20.0, 10.0)] {
        let (mut w, local) = setup(hl, hx);
        let ts = trips(&w, local as usize, a + 3.0 * 3600.0, a + 5.0 * 3600.0);
        let room = |w: &TrackWorld, t: &Trip| w.move_range(local, t.run, t.dep).map_or(0.0, |r| r.hi);
        let t = *ts.iter().filter(|t| t.run == 0 && t.var > 0).max_by(|x, y| room(&w, x).total_cmp(&room(&w, y))).expect("a local with its own timetable");
        let r0 = w.move_range(local, t.run, t.dep).unwrap();
        let ls = &w.svc.lines[local as usize];
        let d0 = ls.prof_of(t.run as usize, t.level as usize, 0).duration;
        let dv = ls.prof_of(t.run as usize, t.level as usize, t.var).duration;
        assert!(dv > d0 && r0.hi < t.next.unwrap() - t.draw - d0 - 60.0, "{hl}/{hx}: rule 1 should tighten hi by own waits");
        assert!(r0.hi >= 60.0, "{hl}/{hx} gap 1: +60 s step must lie inside rule 1's range (hi={:.1})", r0.hi);
        let op = w.move_op(local, t.run, t.dep, 60.0).unwrap().expect("one 60 s step");
        w.apply(op).unwrap();
        let now = *trips(&w, local as usize, t.draw - 600.0, t.draw + 3.0 * 3600.0).iter().find(|x| x.run == t.run && x.dep == t.dep).expect("moved trip");
        assert_eq!(now.var, 0, "{hl}/{hx} gap 1: +60 s catch should drop to variant 0");
        assert_eq!(now.next, t.next, "{hl}/{hx} gap 1: must keep original next departure, not jump a headway");
    }
}



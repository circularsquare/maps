//! T-4552: the 90 s minimum gap between lines at shared stops.
use super::gap_pass::MIN_GAP_S;
use super::move_train::Why;
use super::moves::{self, MoveKind, Train};
use super::overtake::tests::shinkansen;
use super::tests::{edge, headway_line, node, set_headway, station, terminals_at_dead_ends, world};
use super::net::ALIGHT_ONLY;
use super::world::{Op, TrackWorld};

const DAY: f64 = 86400.0;

/// A track of five stops along y.
fn five_stops(w: &mut TrackWorld, y: f64) -> Vec<u32> {
    let n: Vec<u32> = (0..=4).map(|k| node(w, k as f64 * 1500.0, y, 0)).collect();
    for k in 0..4 {
        edge(w, n[k], n[k + 1], &[], 0).unwrap();
    }
    for &x in &n {
        station(w, x, 200);
    }
    n
}

/// Two Headway lines on one track and its five stops, every 11 and every 14 minutes all day.
fn eleven_and_fourteen() -> (TrackWorld, u32, u32) {
    let mut w = world();
    let n = five_stops(&mut w, 0.0);
    terminals_at_dead_ends(&mut w);
    let a = headway_line(&mut w, &n, [3600.0 / 660.0; 3]);
    let b = headway_line(&mut w, &n, [3600.0 / 840.0; 3]);
    (w, a, b)
}

/// Every stop's departures of the two lines on a weekday (day 2), as (stop, run, time, line).
fn stop_deps(w: &TrackWorld, lines: &[u32]) -> Vec<(usize, u8, f64, u32)> {
    let mut out = vec![];
    for &l in lines {
        let ls = &w.svc.lines[l as usize];
        for t in w.svc.line_trips(&w.net, l as usize, 2.0 * DAY, 3.0 * DAY) {
            let prof = ls.prof_of(t.run as usize, t.level as usize, 0);
            for k in 0..4 {
                out.push((k, t.run, t.draw + prof.dep[k], l));
            }
        }
    }
    out.sort_by(|a, b| (a.0, a.1).cmp(&(b.0, b.1)).then(a.2.total_cmp(&b.2)));
    out
}

/// The least gap between two lines' departures, per stop and run.
fn least_gap(v: &[(usize, u8, f64, u32)]) -> f64 {
    v.windows(2).filter(|p| (p[0].0, p[0].1) == (p[1].0, p[1].1) && p[0].3 != p[1].3).map(|p| p[1].2 - p[0].2).fold(f64::INFINITY, f64::min)
}

fn shape(w: &TrackWorld, l: u32) -> Vec<(u8, u64, bool)> {
    let mut v: Vec<(u8, u64, bool)> = w.svc.line_trips(&w.net, l as usize, 2.0 * DAY, 3.0 * DAY).iter().map(|t| (t.run, t.dep.to_bits(), t.next.is_some())).collect();
    v.sort();
    v
}

/// Lines every 11 and 14 minutes drift past each other: some pair leaves under 90 s apart. With the gap on, none does at any
/// stop, the trains moved are the 14's (the line that runs less often), no train enters or leaves service, and each is
/// moved within its range; with it off nothing moves.
#[test]
fn lines_at_eleven_and_fourteen_minutes_keep_ninety_seconds() {
    let (mut w, a, b) = eleven_and_fourteen();
    let before = stop_deps(&w, &[a, b]);
    assert!(least_gap(&before) < MIN_GAP_S, "the drift brings a pair close: {}", least_gap(&before));
    assert!(w.svc.moves_of(a as usize).is_empty() && w.svc.moves_of(b as usize).is_empty());
    let (sa, sb) = (shape(&w, a), shape(&w, b));
    w.gap_on = true;
    w.retime();
    let after = stop_deps(&w, &[a, b]);
    assert!(least_gap(&after) >= MIN_GAP_S - 1e-3, "{}", least_gap(&after));
    assert_eq!((shape(&w, a), shape(&w, b)), (sa, sb), "no train enters or leaves service");
    let (ma, mb) = (w.svc.moves_of(a as usize), w.svc.moves_of(b as usize));
    assert!(!mb.is_empty(), "some of the 14's trains move");
    assert!(ma.iter().all(|m| m.secs.abs() < 120.0) && mb.iter().all(|m| m.secs.abs() <= 360.0 && m.secs.abs() >= 0.5));
    assert!(mb.len() > ma.len(), "the less frequent line moves: {} against {}", mb.len(), ma.len());
    // worked out again from the player's moves alone: the same again, and off puts them back
    let again = (w.svc.moves_of(a as usize), w.svc.moves_of(b as usize));
    w.retime();
    assert_eq!((w.svc.moves_of(a as usize), w.svc.moves_of(b as usize)), again);
    w.gap_on = false;
    w.retime();
    assert!(w.svc.moves_of(a as usize).is_empty() && w.svc.moves_of(b as usize).is_empty());
    assert_eq!(stop_deps(&w, &[a, b]), before, "to the bit");
}

/// A player's step that would leave their train under 90 s from another line's train that cannot move aside is refused,
/// naming that train; one the others can move aside from goes ahead, and the gap moves they make are worked out from it.
#[test]
fn a_step_under_ninety_seconds_from_a_train_that_cannot_move_aside_is_refused() {
    let (mut w, a, b) = eleven_and_fourteen();
    w.gap_on = true;
    w.retime();
    // the 14's train and the 11's train that leave the first stop closest after the morning starts
    let day = 2.0 * DAY;
    let pick = |w: &TrackWorld, l: u32, from: f64| w.svc.line_trips(&w.net, l as usize, from, from + 3600.0).into_iter().find(|t| t.run == 0 && t.draw >= from).unwrap();
    let tb = pick(&w, b, day + 9.0 * 3600.0);
    let ta = pick(&w, a, tb.draw - 300.0);
    let (da, db) = (ta.draw - ta.moved as f64, tb.draw - tb.moved as f64);
    // the 14's train goes to 2 minutes from the 11's: the 11's train and the others move aside as they have room to
    let to = da + 120.0 - db;
    let op = w.move_op(b, tb.run, tb.dep, to - w.move_range(b, tb.run, tb.dep).unwrap().now).expect("goes ahead").expect("a step");
    w.apply(op).unwrap();
    let now = w.svc.line_trips(&w.net, b as usize, tb.dep - 600.0, tb.dep + 600.0).into_iter().find(|t| t.run == tb.run && (t.dep - tb.dep).abs() < 0.5).unwrap();
    assert!((now.moved as f64 - to).abs() < 1e-3 && now.draw - now.moved as f64 == db, "the step was made: {} against {to}", now.moved);
    // the 11's train to 30 s from it: it can't, the 14's train being the player's
    let r = w.move_range(a, ta.run, ta.dep).unwrap();
    let want = (now.draw + 30.0 - da).clamp(r.lo, r.hi);
    assert!((now.draw + 30.0 - da - want).abs() < 1.0, "inside the 11's range: {want} {r:?}");
    let e = w.move_op(a, ta.run, ta.dep, want - r.now).unwrap_err();
    assert!(matches!(e.why, Why::Gap { line, .. } if line == b), "{e:?}");
    // a move in the other line's direction is allowed again
    assert!(w.move_op(a, ta.run, ta.dep, (now.draw - 150.0 - da).clamp(r.lo, r.hi) - r.now).is_ok());
    // with the gap off nothing is refused
    w.gap_on = false;
    assert!(w.move_op(a, ta.run, ta.dep, want - r.now).is_ok());
}

/// Trains timed with each other (an express and the local it passes) move together under the gap: the same seconds.
#[test]
fn trains_timed_together_keep_moving_together_under_the_gap() {
    let (mut w, n, local, express) = shinkansen();
    for (id, h) in [(local, 30.0f32), (express, 20.0f32)] {
        set_headway(&mut w, id, [60.0 / h, 60.0 / h, 0.0]);
    }
    // a third line over the express's stops, running less often than it (so its trains and the locals timed with them move)
    let third = headway_line(&mut w, &[n[0], n[3], n[6]], [3600.0 / 1620.0; 3]);
    // the trains timed together as the game has them before the gap moves any
    let timed_with = |w: &TrackWorld, l: u32| -> Vec<(Train, Vec<Train>)> {
        let lat = w.svc.lattice(&w.net, l as usize).unwrap();
        w.svc.line_trips(&w.net, l as usize, 2.0 * DAY, 3.0 * DAY).iter().filter_map(|t| {
            let me = w.svc.train_at(&w.net, l as usize, t.run, moves::key_of(t.dep, lat.shift + lat.lead))?;
            let ps = w.svc.partners(me);
            (!ps.is_empty()).then_some((me, ps))
        }).collect()
    };
    let before: Vec<(Train, Vec<Train>)> = [local, express, third].into_iter().flat_map(|l| timed_with(&w, l)).collect();
    assert!(before.len() >= 20, "{} trains timed with another", before.len());
    // T-4820: the moves and pairs as a state of the world, to tell the first retime's from the ones after it
    let state = |w: &TrackWorld| {
        let mut ps: Vec<(Train, Train)> = w.svc.pairs.values().flatten().map(|p| (p.timed, p.other)).collect();
        ps.sort();
        let ms: Vec<Vec<(u8, u8, u64, u32)>> = (0..w.svc.lines.len()).map(|l| w.svc.moves_of(l).iter().map(|m| (m.run, m.row, m.at.to_bits(), m.secs.to_bits())).collect()).collect();
        (ps, ms)
    };
    let mut off_pairs: Vec<(Train, Train)> = w.svc.pairs.values().flatten().filter(|p| w.svc.runs_variant(p.timed)).map(|p| (p.timed, p.other)).collect();
    off_pairs.sort();
    w.gap_on = true;
    w.retime();
    let mut stored_spaced: Vec<(Train, Train)> = w.svc.spaced.values().flat_map(|(_, ps)| ps.iter()).map(|p| (p.timed, p.other)).collect();
    stored_spaced.sort();
    assert_eq!(stored_spaced, off_pairs, "stored spaced pairs should match the same world with the gap off");
    let first = state(&w);
    let mut together = 0;
    for (l, m) in [express, third].into_iter().flat_map(|l| w.svc.moves_of(l as usize).iter().filter(|m| m.kind == MoveKind::Gap).map(move |m| (l, *m)).collect::<Vec<_>>()) {
        let Some(me) = w.svc.train_at(&w.net, l as usize, m.run, m.at) else { continue };
        for p in before.iter().filter(|b| b.0 == me).flat_map(|b| b.1.iter()) {
            let k = w.svc.place_key(&w.net, *p).unwrap();
            let theirs = w.svc.moves_of(p.line as usize);
            let found = theirs.iter().find(|x| x.run == p.run && moves::apart(x.at, k) < 1.0);
            assert!(matches!(found, Some(x) if x.kind == MoveKind::Gap && (x.secs - m.secs).abs() < 1e-3), "partner {p:?} of a train of line {l} moved {} s: {found:?}", m.secs);
            together += 1;
        }
    }
    eprintln!("{} gap moves on the express, {} on the third line, {together} partners moved with them, {} pairs left", w.svc.moves_of(express as usize).len(), w.svc.moves_of(third as usize).len(), w.gap_left);
    assert!(together >= 1, "some train with a train timed to it was moved");
    // T-4791: with nothing changed, further edits give the same pairs and the same moves, and the pass is kept
    w.retime();
    let settled = state(&w);
    assert!(first == settled, "the first retime after the gap went on left trains for the next edit to move");
    for _ in 0..2 {
        let miss = w.gap_cache.miss;
        w.retime();
        assert!(state(&w) == settled, "an edit with nothing changed moved trains or changed the pairs");
        assert_eq!(w.gap_cache.miss, miss, "the pass was worked out again with nothing changed");
    }
    // T-6454: rebuilding the local with its own data, then undoing it, leaves the same moves and pairs, and works the
    // component out at most once a retime.
    let miss = w.gap_cache.miss;
    let data = w.net.line_data(local);
    w.apply(Op::Line { id: local, data }).unwrap();
    let rebuild_miss = w.gap_cache.miss - miss;
    assert!(rebuild_miss <= 1, "rebuilding the local worked the component out {rebuild_miss} times");
    let miss = w.gap_cache.miss;
    let _ = w.undo().unwrap();
    let undo_miss = w.gap_cache.miss - miss;
    assert!(state(&w) == settled, "rebuilding the local then undoing it moved trains or changed the pairs");
    assert!(undo_miss <= 1, "undoing the local rebuild worked the component out {undo_miss} times");
}

/// T-4553: the pass keeps each component's moves while nothing it reads changes, and works out only the components an edit
/// touches. Every pass here is compared with the whole pass over every line (`check_whole`, on in tests), so an edit of
/// any input that the kept moves would miss fails there: a headway, a player's move, a dwell, a speed limit, the stops, a
/// stop that takes no one on, and a line removed.
#[test]
fn an_edit_works_out_only_the_components_it_touches() {
    let mut w = world();
    let (na, nb) = (five_stops(&mut w, 0.0), five_stops(&mut w, 30_000.0));
    terminals_at_dead_ends(&mut w);
    let (a1, a2) = (headway_line(&mut w, &na, [3600.0 / 660.0; 3]), headway_line(&mut w, &na, [3600.0 / 840.0; 3]));
    let (b1, b2) = (headway_line(&mut w, &nb, [3600.0 / 600.0; 3]), headway_line(&mut w, &nb, [3600.0 / 780.0; 3]));
    w.gap_on = true;
    // the pass reads its own moves (the variants are timed with them), so it works its components out again once
    for _ in 0..3 {
        w.retime();
    }
    let stats = |w: &TrackWorld| (w.gap_cache.hit, w.gap_cache.miss);
    let s = stats(&w);
    w.retime();
    assert_eq!((stats(&w).0 - s.0, stats(&w).1 - s.1), (2, 0), "nothing changed, nothing worked out");
    assert!(!w.svc.moves_of(a2 as usize).is_empty() && !w.svc.moves_of(b2 as usize).is_empty(), "both corridors have gap moves");
    let data = |w: &TrackWorld, l: u32, f: &dyn Fn(&mut super::net::LineData)| {
        let mut d = w.net.line_data(l).unwrap();
        f(&mut d);
        Op::Line { id: l, data: Some(d) }
    };
    let moved = |w: &TrackWorld, l: u32| {
        let t = w.svc.line_trips(&w.net, l as usize, 2.0 * DAY + 9.0 * 3600.0, 2.0 * DAY + 11.0 * 3600.0).into_iter().find(|t| t.run == 0).unwrap();
        w.move_op(l, t.run, t.dep, 20.0).unwrap().unwrap()
    };
    // (a line cut short ends mid-double-track, so it is laid with its turnbacks as the game does)
    let shorter = {
        let mut d = w.net.line_data(b2).unwrap();
        let rev: Vec<u32> = nb[..4].iter().rev().copied().collect();
        let [path, _] = w.net.plain_cycle([&nb[..4], &rev], None, None, crate::track::net::View::Planned.with_pick(crate::track::params::TrainType::Train)).unwrap().runs;
        (d.stops, d.path) = (nb[..4].to_vec(), path);
        super::wasm::mend::cycle_line(&mut w, b2, d).0
    };
    let ops: Vec<(&str, Op, bool)> = vec![
        ("a headway", Op::AutoTrains { id: a2, auto: Some([780; 3]), trains: w.net.line_trains[a2 as usize] }, true),
        ("a player's move", moved(&w, b2), true),
        ("a dwell", data(&w, a1, &|d| d.pick = super::params::TrainType::Intercity), true),
        ("a speed limit", data(&w, b1, &|d| d.limit = 50), true),
        ("a stop that takes no one on", data(&w, a2, &|d| d.only = vec![(na[2], crate::track::net::pack_only(ALIGHT_ONLY, ALIGHT_ONLY))]), true),
        ("a shorter route", shorter, true),
    ];
    for (what, op, _) in ops {
        let s = stats(&w);
        w.apply(op).unwrap();
        for _ in 0..2 {
            w.retime();
        }
        let (hit, miss) = (stats(&w).0 - s.0, stats(&w).1 - s.1);
        eprintln!("{what}: {hit} components kept, {miss} worked out");
        assert!(miss >= 1 && hit >= 1, "{what}: the edited corridor is worked out, the other kept ({hit} kept, {miss} worked out)");
    }
    // a line removed: its corridor's pass is worked out again with the line gone
    w.apply(Op::Line { id: a1, data: None }).unwrap();
    for _ in 0..2 {
        w.retime();
    }
    assert!(w.svc.moves_of(a1 as usize).iter().all(|m| m.kind != MoveKind::Gap));
}

/// T-4554: how uneven the departures of `lines` leaving stop `k` running `run` on a weekday are, as the wait of someone arriving at
/// random over the evenly spaced one (T-4514's factor: the sum of the squared gaps over twice their sum, over half the mean gap).
fn unevenness(w: &TrackWorld, lines: &[u32], k: usize, run: u8) -> f64 {
    let t: Vec<f64> = stop_deps(w, lines).into_iter().filter(|d| (d.0, d.1) == (k, run)).map(|d| d.2).collect();
    let gaps: Vec<f64> = t.windows(2).map(|p| p[1] - p[0]).collect();
    let (sum, sq): (f64, f64) = (gaps.iter().sum(), gaps.iter().map(|g| g * g).sum());
    gaps.len() as f64 * sq / (sum * sum)
}

fn auto(w: &mut TrackWorld, id: u32, on: bool) {
    w.apply(Op::AutoSpace { id, on }).unwrap();
    w.retime();
}

/// Lines every 11 and every 14 minutes on one track: with auto-space on for the 14's, the two together leave at nearly even
/// gaps, within 15% of even waits, where without it they drift into and out of step. The trains moved are the 14's, none
/// enters or leaves service, the moves are the game's (never stored), and off puts every train back to the bit.
#[test]
fn auto_space_evens_out_lines_at_eleven_and_fourteen_minutes() {
    let (mut w, a, b) = eleven_and_fourteen();
    let before = stop_deps(&w, &[a, b]);
    w.gap_on = true;
    w.retime();
    let (plain, shapes) = (unevenness(&w, &[a, b], 0, 0), (shape(&w, a), shape(&w, b)));
    auto(&mut w, b, true);
    let spaced = unevenness(&w, &[a, b], 0, 0);
    eprintln!("unevenness {plain:.3} -> {spaced:.3}");
    assert!(spaced < 1.15 && spaced < plain, "{plain} -> {spaced}");
    assert!(least_gap(&stop_deps(&w, &[a, b])) >= MIN_GAP_S - 1e-3);
    assert_eq!((shape(&w, a), shape(&w, b)), shapes, "no train enters or leaves service");
    let mb = w.svc.moves_of(b as usize);
    assert!(mb.iter().any(|m| m.kind == MoveKind::Auto), "the 14's trains are auto-moved");
    assert!(mb.iter().all(|m| m.kind.derived()) && w.net.stored_moves(b as usize).is_empty(), "never stored");
    assert!(w.svc.moves_of(a as usize).iter().all(|m| m.secs.abs() < 1.0 || m.kind == MoveKind::Gap), "the 11's trains stay unless the gap needs it");
    // the same again from the player's moves alone, and off puts them back
    let mut counts = vec![w.svc.moves_of(b as usize).len()];
    // a pass reads the hand-overs of the timetables the last retime fitted to its moves, so the first trains of the day may
    // flip between two places from one pass to the next (2 of 410 here); the evenness holds
    for _ in 0..4 {
        w.retime();
        counts.push(w.svc.moves_of(b as usize).len());
        assert!(unevenness(&w, &[a, b], 0, 0) < 1.15);
    }
    assert!(counts.iter().all(|&c| c.abs_diff(counts[0]) <= 4), "{counts:?}");
    auto(&mut w, b, false);
    assert!(w.svc.moves_of(b as usize).iter().all(|m| m.kind != MoveKind::Auto));
    auto(&mut w, b, true);
    w.undo().unwrap();
    w.retime();
    assert!(w.svc.moves_of(b as usize).iter().all(|m| m.kind != MoveKind::Auto));
    // (T-7738: the edit alone, with no other timing after it)
    let auto_moves = |w: &TrackWorld| w.svc.moves_of(b as usize).iter().any(|m| m.kind == MoveKind::Auto);
    w.apply(Op::AutoSpace { id: b, on: true }).unwrap();
    assert!(auto_moves(&w), "on moves the trains");
    w.undo().unwrap();
    assert!(!auto_moves(&w), "undone puts them back");
    w.gap_on = false;
    w.retime();
    assert_eq!(stop_deps(&w, &[a, b]), before, "to the bit");
}

/// T-7212: Headway lines with long end waits (every 30 and 40 minutes) let auto-space move mid-day trains past the old
/// 360 s cap using their real end waits within `Model::range`, without any train entering or leaving service, while holding
/// service-period first and last trains so the service day never gets shorter or longer.
#[test]
fn auto_space_uses_a_trains_end_waits() {
    let mut w = world();
    let n = five_stops(&mut w, 0.0);
    terminals_at_dead_ends(&mut w);
    let a = headway_line(&mut w, &n, [3600.0 / 1800.0; 3]);
    let b = headway_line(&mut w, &n, [3600.0 / 2400.0; 3]);
    w.gap_on = true;
    w.retime();
    let (gap_only, plain, shapes) = (stop_deps(&w, &[a, b]), unevenness(&w, &[a, b], 0, 0), (shape(&w, a), shape(&w, b)));
    let b_run0 = |deps: &[(usize, u8, f64, u32)]| -> Vec<f64> {
        deps.iter().filter(|d| d.0 == 0 && d.1 == 0 && d.3 == b).map(|d| d.2).collect()
    };
    let before_b = b_run0(&gap_only);
    auto(&mut w, b, true);
    let spaced_deps = stop_deps(&w, &[a, b]);
    let after_b = b_run0(&spaced_deps);
    let spaced = unevenness(&w, &[a, b], 0, 0);
    let max_midday_auto = w
        .svc
        .moves_of(b as usize)
        .iter()
        .filter(|m| m.kind == MoveKind::Auto && m.row == 0 && m.at >= 6.0 * 3600.0 && m.at <= 20.0 * 3600.0)
        .map(|m| m.secs.abs())
        .fold(0.0f32, f32::max);
    eprintln!(
        "unevenness {plain:.3} -> {spaced:.3}, max midday auto move {max_midday_auto:.1} s; first {:.1} -> {:.1} ({:+.1} s), last {:.1} -> {:.1} ({:+.1} s)",
        before_b[0],
        after_b[0],
        after_b[0] - before_b[0],
        *before_b.last().unwrap(),
        *after_b.last().unwrap(),
        *after_b.last().unwrap() - *before_b.last().unwrap(),
    );
    assert!(max_midday_auto > 360.0, "expected a mid-day auto move over 360 s, got max {max_midday_auto:.1} s");
    assert_eq!((shape(&w, a), shape(&w, b)), shapes, "no train enters or leaves service");
    assert!(least_gap(&spaced_deps) >= MIN_GAP_S - 1e-3);
    assert!(spaced < plain, "{plain} -> {spaced}");
    auto(&mut w, b, false);
    assert!(w.svc.moves_of(b as usize).iter().all(|m| m.kind != MoveKind::Auto));
    assert_eq!(stop_deps(&w, &[a, b]), gap_only, "auto-space off puts every train back to the bit");

    // A line with a night pause (6-24 only, night off): its service period's first and last departures stay put while
    // mid-day trains still use their end waits past 360 s.
    let mut wd = world();
    let nd = five_stops(&mut wd, 0.0);
    terminals_at_dead_ends(&mut wd);
    let ad = headway_line(&mut wd, &nd, [3600.0 / 1800.0, 3600.0 / 1800.0, 0.0]);
    let bd = headway_line(&mut wd, &nd, [3600.0 / 2400.0, 3600.0 / 2400.0, 0.0]);
    wd.gap_on = true;
    wd.retime();
    let bd_before: Vec<f64> = stop_deps(&wd, &[ad, bd]).into_iter().filter(|d| d.0 == 0 && d.1 == 0 && d.3 == bd).map(|d| d.2).collect();
    auto(&mut wd, bd, true);
    let bd_after: Vec<f64> = stop_deps(&wd, &[ad, bd]).into_iter().filter(|d| d.0 == 0 && d.1 == 0 && d.3 == bd).map(|d| d.2).collect();
    let max_day_auto = wd
        .svc
        .moves_of(bd as usize)
        .iter()
        .filter(|m| m.kind == MoveKind::Auto && m.row == 0 && m.at >= 8.0 * 3600.0 && m.at <= 20.0 * 3600.0)
        .map(|m| m.secs.abs())
        .fold(0.0f32, f32::max);
    eprintln!(
        "daytime line: max midday auto move {max_day_auto:.1} s; first {:.1} -> {:.1} ({:+.1} s), last {:.1} -> {:.1} ({:+.1} s)",
        bd_before[0],
        bd_after[0],
        bd_after[0] - bd_before[0],
        *bd_before.last().unwrap(),
        *bd_after.last().unwrap(),
        *bd_after.last().unwrap() - *bd_before.last().unwrap(),
    );
    assert!(max_day_auto > 360.0, "daytime line: expected a mid-day auto move over 360 s, got {max_day_auto:.1} s");
    assert_eq!(bd_after[0], bd_before[0], "daytime line: first departure must not move");
    assert_eq!(bd_after.last(), bd_before.last(), "daytime line: last departure must not move");
}

/// T-7444: trains hours apart are no pause: auto-space moves a line every 2 hours beside one every 3, and holds only the first
/// and last trains of its service day.
#[test]
fn auto_space_moves_the_trains_of_a_line_that_rarely_runs() {
    let mut w = world();
    let n = five_stops(&mut w, 0.0);
    terminals_at_dead_ends(&mut w);
    let a = headway_line(&mut w, &n, [1.0 / 3.0, 1.0 / 3.0, 0.0]);
    let b = headway_line(&mut w, &n, [1.0 / 2.0, 1.0 / 2.0, 0.0]);
    w.gap_on = true;
    w.retime();
    let hours = |w: &TrackWorld, l: u32| -> Vec<String> { stop_deps(w, &[l]).into_iter().filter(|d| (d.0, d.1) == (0, 0)).map(|d| format!("{:.2}", d.2 / 3600.0 - 48.0)).collect() };
    eprintln!("first stop, hours: every 3 h {:?}, every 2 h {:?}", hours(&w, a), hours(&w, b));
    let leaves = |w: &TrackWorld, run: u8| -> Vec<f64> { stop_deps(w, &[b]).into_iter().filter(|d| (d.0, d.1) == (0, run) && d.2 >= 2.0 * DAY).map(|d| d.2).collect() };
    let (before, plain, shapes) = ([0, 1].map(|r| leaves(&w, r)), unevenness(&w, &[a, b], 0, 0), (shape(&w, a), shape(&w, b)));
    auto(&mut w, b, true);
    let (after, spaced) = ([0, 1].map(|r| leaves(&w, r)), unevenness(&w, &[a, b], 0, 0));
    eprintln!("unevenness {plain:.3} -> {spaced:.3}, every 2 h with auto-space {:?}", hours(&w, b));
    for (was, now) in before.iter().zip(&after) {
        assert!(was.len() >= 4, "trains between the first and the last: {was:?}");
        assert_eq!((was[0], was.last()), (now[0], now.last()), "the service day's first and last trains stay");
    }
    assert!(w.svc.moves_of(b as usize).iter().any(|m| m.kind == MoveKind::Auto && m.row == 0), "trains between them move");
    assert!(spaced < plain, "{plain} -> {spaced}");
    assert_eq!((shape(&w, a), shape(&w, b)), shapes, "no train enters or leaves service");
}

/// Sets line `l`, every `hw` seconds all day, to leave `t` seconds from midnight.
fn leave_at(w: &mut TrackWorld, l: u32, t: f64, hw: f64) {
    let lead = w.svc.lattice(&w.net, l as usize).unwrap().lead;
    let phase = (lead + t).rem_euclid(hw) as f32;
    let set = (0..super::params::SLOTS).map(|s| super::nudge::NudgeSet { line: l, slot: s as u8, weekend: false, offset: Some(Some(0.0)), phase: Some(phase) }).collect();
    w.apply(Op::Nudge(set)).unwrap();
}

/// T-7444: a line running all 24 hours keeps its first and last trains of the day too: its trains either side of midnight are not
/// in the day's model, so at a stop it takes far longer to reach than the other line does, the time since the other's train
/// reads as a long gap before its first.
#[test]
fn auto_space_holds_an_all_day_lines_trains_beside_midnight() {
    let mut w = world();
    let n = five_stops(&mut w, 0.0);
    let far = node(&mut w, -60_000.0, 0.0, 0);
    edge(&mut w, far, n[0], &[], 0).unwrap();
    station(&mut w, far, 200);
    terminals_at_dead_ends(&mut w);
    let long: Vec<u32> = std::iter::once(far).chain(n.iter().copied()).collect();
    let a = headway_line(&mut w, &long, [3.0; 3]);
    let b = headway_line(&mut w, &n, [1.0 / 2.0; 3]);
    leave_at(&mut w, a, 600.0, 1200.0);
    leave_at(&mut w, b, 300.0, 7200.0);
    w.gap_on = true;
    w.retime();
    // (departure in the pattern, seconds moved) of each of the long line's trains on day 2, by run
    let moved = |w: &TrackWorld| -> [Vec<(f64, f32)>; 2] {
        let from = 2.0 * DAY - w.svc.lines[a as usize].shift;
        let trips = w.svc.line_trips(&w.net, a as usize, from - 7200.0, from + DAY + 7200.0);
        [0, 1].map(|r| trips.iter().filter(|t| t.run == r && t.dep >= from && t.dep < from + DAY).map(|t| (t.dep - from, t.moved)).collect())
    };
    let before = moved(&w);
    auto(&mut w, a, true);
    let after = moved(&w);
    let reach = w.svc.lines[a as usize].runs[0].prof[0].dep[1];
    eprintln!("the first shared stop is {:.0} min in; first {:?} -> {:?}, last {:?} -> {:?}", reach / 60.0, before[0][0], after[0][0], before[0].last(), after[0].last());
    for (was, now) in before.iter().zip(&after) {
        assert_eq!((was[0], was.last()), (now[0], now.last()), "the day's first and last trains stay");
    }
    assert!(w.svc.moves_of(a as usize).iter().any(|m| m.kind == MoveKind::Auto && m.row == 0), "others move");
}

/// A line that shares 2 stops of 20 barely moves:its own gaps at the other 18 are worth more than the shared two.
#[test]
fn a_line_sharing_two_stops_of_twenty_moves_little() {
    let mut w = world();
    let n: Vec<u32> = (0..20).map(|k| node(&mut w, k as f64 * 1500.0, 0.0, 0)).collect();
    for k in 0..19 {
        edge(&mut w, n[k], n[k + 1], &[], 0).unwrap();
    }
    for &x in &n {
        station(&mut w, x, 200);
    }
    terminals_at_dead_ends(&mut w);
    let long = headway_line(&mut w, &n, [3600.0 / 660.0; 3]);
    let short = headway_line(&mut w, &n[8..=10], [3600.0 / 840.0; 3]);
    w.gap_on = true;
    w.retime();
    auto(&mut w, long, true);
    let mv: Vec<f32> = w.svc.moves_of(long as usize).iter().filter(|m| m.kind == MoveKind::Auto && m.row == 0).map(|m| m.secs).collect();
    let trains = w.svc.line_trips(&w.net, long as usize, 2.0 * DAY, 3.0 * DAY).len();
    let mean = mv.iter().map(|s| s.abs() as f64).sum::<f64>() / trains as f64;
    let mut hist = std::collections::BTreeMap::new();
    for s in &mv {
        *hist.entry(s.abs() as i32).or_insert(0) += 1;
    }
    eprintln!("{} of {trains} trains moved by auto-space, {mean:.1} s on average: {hist:?}", mv.len());
    // (35.6 s measured: the short line ends mid double track, so it reverses over turnback crossovers on the long line's
    // own running track at both ends, two single-track throats the long line's trains also wait for)
    assert!(mean < 40.0, "{mean}");
    let _ = short;
}

/// T-4728: one of two interlined lines runs other trains on weekends (the 11's at half the weekdays', 22 minutes). The gap
/// and auto-space work out Saturday against Saturday's trains: the other line runs its weekday trains then, so its moves
/// are the weekday row's alone and the player's weekend row holds the 11's. On a weekday holiday both lines run their weekend
/// moves, where only one has a weekend pattern of its own (an offset held on weekends).
#[test]
fn weekend_gaps_are_worked_out_against_the_weekends_trains() {
    use super::net::Weekend;
    use super::params::WEEKEND;
    use super::service::Cal;
    let (mut w, a, b) = eleven_and_fourteen();
    let on_day = |w: &TrackWorld, day: f64| {
        let mut out = vec![];
        for &l in &[a, b] {
            let ls = &w.svc.lines[l as usize];
            for t in w.svc.line_trips(&w.net, l as usize, day * DAY, (day + 1.0) * DAY) {
                let prof = ls.prof_of(t.run as usize, t.level as usize, 0);
                for k in 0..4 {
                    out.push((k, t.run, t.draw + prof.dep[k], l));
                }
            }
        }
        out.sort_by(|x, y| (x.0, x.1).cmp(&(y.0, y.1)).then(x.2.total_cmp(&y.2)));
        out
    };
    let rows = |w: &TrackWorld, l: u32| {
        let m = w.svc.moves_of(l as usize);
        (m.iter().filter(|m| m.row == 0).count(), m.iter().filter(|m| m.row == 1).count())
    };
    w.apply(Op::Weekend { id: a, weekend: Weekend { share: 50, counts: None, headways: [0; 3] } }).unwrap();
    assert!(w.net.runs_own_weekend(a as usize) && !w.net.runs_own_weekend(b as usize));
    let (tuesday, saturday) = (on_day(&w, 2.0), on_day(&w, 6.0));
    assert!(least_gap(&saturday) < MIN_GAP_S, "Saturday's 22 and 14 minutes drift close: {}", least_gap(&saturday));
    w.gap_on = true;
    w.retime();
    for day in [2.0, 6.0] {
        assert!(least_gap(&on_day(&w, day)) >= MIN_GAP_S - 1e-3, "day {day}: {}", least_gap(&on_day(&w, day)));
    }
    let (ma, mb) = (rows(&w, a), rows(&w, b));
    assert!(ma.1 > 0 && ma.0 == 0, "the 11's weekend trains move on weekends only: {ma:?}");
    assert!(mb.0 > 0 && mb.1 == 0, "the 14's weekday trains move on weekdays only: {mb:?}");
    // auto-space evens each kind of day by its own trains
    auto(&mut w, b, true);
    for day in [2.0, 6.0] {
        let gaps: Vec<f64> = on_day(&w, day).iter().filter(|d| (d.0, d.1) == (0, 0)).map(|d| d.2).collect::<Vec<_>>().windows(2).map(|p| p[1] - p[0]).collect();
        let (sum, sq): (f64, f64) = (gaps.iter().sum(), gaps.iter().map(|g| g * g).sum());
        assert!(gaps.len() as f64 * sq / (sum * sum) < 1.15, "day {day}");
    }
    let (mb2, _) = (rows(&w, b), ());
    assert!(mb2.0 > 0 && mb2.1 > 0, "auto-space moves the 14's trains on both kinds of day: {mb2:?}");
    w.gap_on = false;
    auto(&mut w, b, false);
    assert_eq!((on_day(&w, 2.0), on_day(&w, 6.0)), (tuesday, saturday), "off puts every train back to the bit");

    // T-6613: no line with weekend rates of its own, the 11's held 2 minutes later on weekends, and day 2 a holiday
    let (mut w, a, b) = eleven_and_fourteen();
    let op = w.nudge_op(a, 0, 120.0, true).unwrap().unwrap();
    w.apply(op).unwrap();
    assert!(!w.net.rest_solved && w.net.any_offset_rest(a) && !w.net.any_offset_rest(b));
    w.gap_on = true;
    w.retime();
    assert!(rows(&w, b).0 > 0 && rows(&w, b).1 > 0, "the 14's trains move on both kinds of day: {:?}", rows(&w, b));
    w.svc.set_cal(vec![Cal::from_days(&[(2, WEEKEND as u8)]); w.net.line_count()], true);
    let gap = least_gap(&stop_deps(&w, &[a, b]));
    assert!(gap >= MIN_GAP_S - 1e-3, "the holiday: {gap}");
    // a calendar sent as moving no weekend trains is still a change to a line with moves
    w.svc.take_changed();
    w.svc.set_cal(vec![], false);
    assert!(w.svc.take_changed().contains(&b), "the 14's departures are read again");
}

/// T-5223: turning auto-space on says why it moved nothing. "packed" and "allFixed" have no case here: a small world that
/// leaves every shared train under one 15 s step of room, with the window-edge trains not masking it, took longer to tune than
/// the branch is worth.
#[test]
fn autospace_noop_reason_reports_why_nothing_moved() {
    // 1. Succeeds when 11-min and 14-min lines share a corridor
    let (mut w, _a, b) = eleven_and_fourteen();
    w.gap_on = true;
    w.retime();
    auto(&mut w, b, true);
    assert_eq!(w.autospace_noop_reason(b), "");

    // 2. Two identical-headway lines already evenly spaced (half a headway apart, 5 min) -> "even"
    let mut w_even = world();
    let n: Vec<u32> = (0..2).map(|k| node(&mut w_even, k as f64 * 1500.0, 0.0, 0)).collect();
    edge(&mut w_even, n[0], n[1], &[], 0).unwrap();
    for &x in &n {
        station(&mut w_even, x, 200);
    }
    terminals_at_dead_ends(&mut w_even);
    let _l1 = headway_line(&mut w_even, &n, [6.0; 3]); // 10 min all day
    let l2 = headway_line(&mut w_even, &n, [6.0, 0.0, 0.0]); // 10 min rush only, already centred between l1's trains
    w_even.gap_on = true;
    w_even.retime();
    auto(&mut w_even, l2, true);
    assert_eq!(w_even.autospace_noop_reason(l2), "even", "moves={:?}", w_even.svc.moves_of(l2 as usize));

    // 3. No shared consecutive stops (two lines meet only at s1) -> "noShared"
    let mut w_solo = world();
    let s0 = node(&mut w_solo, 0.0, 0.0, 0);
    let s1 = node(&mut w_solo, 1500.0, 0.0, 0);
    let s2 = node(&mut w_solo, 3000.0, 0.0, 0);
    edge(&mut w_solo, s0, s1, &[], 0).unwrap();
    edge(&mut w_solo, s1, s2, &[], 0).unwrap();
    for x in [s0, s1, s2] {
        station(&mut w_solo, x, 200);
    }
    terminals_at_dead_ends(&mut w_solo);
    let solo = headway_line(&mut w_solo, &[s0, s1], [6.0; 3]);
    let _other = headway_line(&mut w_solo, &[s1, s2], [6.0; 3]);
    w_solo.gap_on = true;
    w_solo.retime();
    auto(&mut w_solo, solo, true);
    assert_eq!(w_solo.autospace_noop_reason(solo), "noShared");
}

/// T-6569: editing one line of a shared-track group late in a game mixes an edited line (era at day 3,684) with an
/// unedited neighbour (no eras). Reading every line on the same fixed plain-week day keeps `Seen`'s table to a day's
/// worth of minutes and still spaces both lines to 90 s.
#[test]
fn mixed_era_group_late_in_game_keeps_one_day_table() {
    let mut w = world();
    let n = five_stops(&mut w, 0.0);
    terminals_at_dead_ends(&mut w);
    let a = headway_line(&mut w, &n, [6.0; 3]); // 10 min all day
    let b = headway_line(&mut w, &n, [3600.0 / 1380.0; 3]); // 23 min all day: drifts within 90 s of 10 min
    w.gap_on = true;
    w.retime();
    let now = 3684.0 * DAY + 9.0 * 3600.0;
    let before = w.svc.before_edit(&w.net, now, None);
    // move one train of b well clear of a's departures (a service edit leaves a's lattice and moves untouched)
    let tb = w
        .svc
        .line_trips(&w.net, b as usize, now + 3600.0, now + 6.0 * 3600.0)
        .into_iter()
        .find(|t| t.run == 0 && t.moved == 0.0)
        .expect("an unmoved train of b");
    let op = w.move_op(b, tb.run, tb.dep, 10.0).expect("move allowed").expect("a step");
    w.apply(op).unwrap();
    w.svc.note_changes(&w.net, &before, now);
    assert!(w.svc.eras_of(a as usize).is_empty(), "untouched line has no eras");
    assert!(!w.svc.eras_of(b as usize).is_empty(), "edited line carries an era at day 3,684");
    assert!(w.svc.ref_day_row(b as usize, 0) >= 3685 && w.svc.ref_day_row(a as usize, 0) < 20);
    w.retime();
    let buckets = w.seen_buckets(0);
    assert!(buckets > 0 && buckets <= (2.0 * DAY / 60.0) as usize, "Seen table grew past a day's worth: {buckets} buckets");
    let ref_day = w.svc.ref_day_row(b as usize, 0) as f64;
    let mut deps = vec![];
    for &l in &[a, b] {
        let ls = &w.svc.lines[l as usize];
        for t in w.svc.line_trips(&w.net, l as usize, ref_day * DAY, (ref_day + 1.0) * DAY) {
            let prof = ls.prof_of(t.run as usize, t.level as usize, 0);
            for k in 0..4 {
                deps.push((k, t.run, t.draw + prof.dep[k], l));
            }
        }
    }
    deps.sort_by(|x, y| (x.0, x.1).cmp(&(y.0, y.1)).then(x.2.total_cmp(&y.2)));
    assert!(least_gap(&deps) >= MIN_GAP_S - 1e-3, "edited and untouched lines stay 90 s apart: {}", least_gap(&deps));
}

/// Move list normalised to bits so two passes can be compared for exact equality.
fn move_bits(w: &TrackWorld, l: u32) -> Vec<(u8, u64, u8, u32, u32, u32)> {
    let mut v: Vec<_> = w
        .svc
        .moves_of(l as usize)
        .iter()
        .map(|m| (m.row, m.at.to_bits(), m.run, m.secs.to_bits(), m.other_line, m.other_at.to_bits()))
        .collect();
    v.sort();
    v
}

/// T-6569: editing one corridor late in a game, then a second corridor ten minutes later, leaves the first corridor's
/// unedited line with bit-identical gap moves before and after the second edit and after eras are pruned, gives it no
/// era from the second edit, and never invalidates the gap cache when eras appear or expire.
#[test]
fn second_edit_late_in_game_leaves_unedited_corridor_bit_identical() {
    let mut w = world();
    let (na, nb) = (five_stops(&mut w, 0.0), five_stops(&mut w, 30_000.0));
    terminals_at_dead_ends(&mut w);
    let (a1, a2) = (headway_line(&mut w, &na, [3600.0 / 660.0; 3]), headway_line(&mut w, &na, [3600.0 / 840.0; 3]));
    let (b1, _b2) = (headway_line(&mut w, &nb, [3600.0 / 600.0; 3]), headway_line(&mut w, &nb, [3600.0 / 780.0; 3]));
    w.gap_on = true;
    for _ in 0..3 {
        w.retime();
    }
    let now = 3684.0 * DAY + 9.0 * 3600.0;
    let before1 = w.svc.before_edit(&w.net, now, None);
    let d = w.net.odd_stand(a1, |s| s.0 = 55.0);
    w.apply(Op::Line { id: a1, data: Some(d) }).unwrap();
    w.retime();
    w.svc.note_changes(&w.net, &before1, now);
    assert!(!w.svc.eras_of(a1 as usize).is_empty(), "first edit leaves an era on a1");

    // a retime after the first edit's era appears works nothing out again
    let miss = w.gap_cache.miss;
    w.retime();
    assert_eq!(w.gap_cache.miss, miss, "era appearing does not invalidate gap cache");

    let a2_moves = move_bits(&w, a2);
    assert!(!a2_moves.is_empty(), "first corridor's unedited line has gap moves");
    let a2_eras = w.svc.eras_of(a2 as usize).len();

    // second edit, ten minutes later, on the other corridor
    let now2 = now + 600.0;
    let before2 = w.svc.before_edit(&w.net, now2, None);
    let d = w.net.odd_stand(b1, |s| s.0 = 55.0);
    w.apply(Op::Line { id: b1, data: Some(d) }).unwrap();
    w.retime();
    w.svc.note_changes(&w.net, &before2, now2);
    assert_eq!(move_bits(&w, a2), a2_moves, "a2's gap moves bit-identical after second edit");
    assert_eq!(w.svc.eras_of(a2 as usize).len(), a2_eras, "a2 gains no era from second edit");

    // prune eras and retime once more
    w.svc.prune_eras(&w.net, now2 + DAY);
    assert!(w.svc.eras_of(a1 as usize).is_empty() && w.svc.eras_of(b1 as usize).is_empty(), "eras pruned");
    let miss = w.gap_cache.miss;
    w.retime();
    assert_eq!(w.gap_cache.miss, miss, "pruning eras does not invalidate gap cache");
    assert_eq!(move_bits(&w, a2), a2_moves, "a2's gap moves bit-identical after eras pruned");
}

/// T-6569: the 90 s pass reads fixed plain-week days (10 and 13) with no calendar, so moves are bit-identical with no
/// calendar, with the days after an edit all holidays, with days 10 and 13 swapped in kind, and with a Friday-Saturday
/// weekend.
#[test]
fn gap_moves_do_not_depend_on_calendar() {
    use super::net::Weekend;
    use super::params::{WEEKDAYS, WEEKEND};
    use super::service::Cal;

    let (mut w, a, b) = eleven_and_fourteen();
    w.apply(Op::Weekend { id: a, weekend: Weekend { share: 50, counts: None, headways: [0; 3] } }).unwrap();
    w.gap_on = true;
    w.retime();

    let now = 3684.0 * DAY + 9.0 * 3600.0;
    let before = w.svc.before_edit(&w.net, now, None);
    let d = w.net.odd_stand(b, |s| s.0 = 55.0);
    w.apply(Op::Line { id: b, data: Some(d) }).unwrap();
    w.retime();
    w.svc.note_changes(&w.net, &before, now);
    assert!(!w.svc.eras_of(b as usize).is_empty(), "edit leaves an era late in the game");

    let n = w.net.line_count();
    w.svc.set_cal(vec![Cal::NONE; n], true);
    w.gap_cache = Default::default();
    w.retime();
    let baseline = (move_bits(&w, a), move_bits(&w, b));
    assert!(
        w.svc.moves_of(a as usize).iter().chain(w.svc.moves_of(b as usize).iter()).any(|m| m.row == WEEKDAYS as u8),
        "weekday moves are never empty"
    );

    let fri_sat = |start: i64| -> Cal {
        let days: Vec<(i64, u8)> = (start..start + 12)
            .map(|d| (d, if matches!((d - 1).rem_euclid(7), 4 | 5) { WEEKEND as u8 } else { WEEKDAYS as u8 }))
            .collect();
        Cal::from_days(&days)
    };
    let cases: Vec<(&str, Cal)> = vec![
        ("no calendar", Cal::NONE),
        ("all holidays after edit", Cal::from_days(&(3684..3696).map(|d| (d, WEEKEND as u8)).collect::<Vec<_>>())),
        ("days 10 and 13 swapped", Cal::from_days(&[(10, WEEKEND as u8), (13, WEEKDAYS as u8)])),
        ("Fri-Sat weekend (days 10..22)", fri_sat(10)),
        ("Fri-Sat weekend (days 3684..3696)", fri_sat(3684)),
    ];
    for (name, cal) in cases {
        w.svc.set_cal(vec![cal; n], true);
        let miss = w.gap_cache.miss;
        w.retime();
        assert_eq!(w.gap_cache.miss, miss, "{name}: calendar change must not invalidate gap cache");
        // also force a fresh build_row under this calendar
        w.gap_cache = Default::default();
        w.retime();
        assert_eq!((move_bits(&w, a), move_bits(&w, b)), baseline, "{name}: moves must be bit-identical");
        assert!(
            w.svc.moves_of(a as usize).iter().chain(w.svc.moves_of(b as usize).iter()).any(|m| m.row == WEEKDAYS as u8),
            "{name}: weekday moves are never empty"
        );
    }
}

/// T-7412: on a line whose two ends leave together, the game's own shifts leave each train its minute before its own next trip
/// (or the stand it had, where that was shorter).
#[test]
fn t7412_a_shifted_train_keeps_its_stand() {
    let (mut w, n) = super::tests::corridor(6);
    terminals_at_dead_ends(&mut w);
    let b = headway_line(&mut w, &n, [4.0; 3]);
    // an exact daily line leaving both ends at the same times: its trains cost the other line the same wait each way, and never
    // move aside
    let a = headway_line(&mut w, &n, [3.0; 3]);
    let deps: Vec<u32> = (0..86400).step_by(1200).collect();
    let daily = super::daily::DailySchedule { deps: [deps.clone(), deps], ..Default::default() };
    w.apply(Op::DailySchedule { id: a, daily: Some(std::rc::Rc::new(daily)) }).unwrap();

    // (an hour in from each end of the day, where a train's opposite may be outside it)
    let (out, back): (Vec<_>, Vec<_>) = w.svc.line_trips(&w.net, b as usize, 2.0 * DAY + 3600.0, 3.0 * DAY - 3600.0).into_iter().partition(|t| t.run == 0);
    let apart = out.iter().map(|t| back.iter().map(|u| (u.draw - t.draw).abs()).fold(f64::INFINITY, f64::min)).fold(0.0, f64::max);
    assert!(!out.is_empty() && apart < 0.5, "both ends leave together: {apart} s apart");

    // each trip's stand before the departure its train really takes next
    let stands = |w: &TrackWorld| -> Vec<((u8, u64), f64)> {
        let ls = &w.svc.lines[b as usize];
        w.svc.line_trips(&w.net, b as usize, 2.0 * DAY, 3.0 * DAY).iter().filter_map(|t| Some(((t.run, t.dep.to_bits()), ls.stand_left(t)?))).collect()
    };
    let (before, shape0) = (stands(&w), shape(&w, b));
    w.gap_on = true;
    auto(&mut w, b, true);
    assert!(!w.svc.moves_of(b as usize).is_empty(), "some of its trains are moved");
    assert_eq!(shape(&w, b), shape0, "no train enters or leaves service");
    for ((run, dep), stand) in stands(&w) {
        let was = before.iter().find(|x| x.0 == (run, dep)).expect("the same trips before the pass").1;
        assert!(stand >= was.min(super::params::TURN_MIN_S) - 1e-3, "run {run} leaving at {}: stands {stand:.1} s, {was:.1} s before the pass", f64::from_bits(dep));
    }
}

/// T-7243: the 90 s gap pass and auto-space never move a train past its own local midnight, on weekdays or weekends.
#[test]
fn the_games_shifts_stop_at_midnight() {
    let setup = |ta: f64, tb: f64| {
        let mut w = world();
        let n = five_stops(&mut w, 0.0);
        terminals_at_dead_ends(&mut w);
        let a = headway_line(&mut w, &n, [3600.0 / 1800.0; 3]);
        let b = headway_line(&mut w, &n, [3600.0 / 2400.0; 3]);
        leave_at(&mut w, a, ta, 1800.0);
        leave_at(&mut w, b, tb, 2400.0);
        w.gap_on = true;
        w.retime();
        (w, a, b)
    };
    let day_of = |t: f64, shift: f64| ((t + shift) / DAY).floor() as i64;
    let stop_deps_day = |w: &TrackWorld, lines: &[u32], day_idx: i64| {
        let mut out = vec![];
        for &l in lines {
            let ls = &w.svc.lines[l as usize];
            let from = day_idx as f64 * DAY - ls.shift;
            for t in w.svc.line_trips(&w.net, l as usize, from, from + DAY) {
                let prof = ls.prof_of(t.run as usize, t.level as usize, 0);
                for k in 0..4 {
                    out.push((k, t.run, t.draw + prof.dep[k], l));
                }
            }
        }
        out.sort_by(|a, b| (a.0, a.1).cmp(&(b.0, b.1)).then(a.2.total_cmp(&b.2)));
        out
    };
    let check_all = |w: &TrackWorld, a: u32, b: u32, auto_on: bool, label: &str| {
        for day_idx in [2i64, 6] {
            for l in [a, b] {
                let shift = w.svc.lines[l as usize].shift;
                let from = day_idx as f64 * DAY - shift;
                for t in w.svc.line_trips(&w.net, l as usize, from, from + DAY) {
                    assert_eq!(
                        day_of(t.draw, shift),
                        day_of(t.dep, shift),
                        "{label} auto={auto_on} day={day_idx} line={l} run={} dep={} draw={}",
                        t.run,
                        t.dep,
                        t.draw
                    );
                }
            }
            if !auto_on {
                let g = least_gap(&stop_deps_day(w, &[a, b], day_idx));
                assert!(g >= MIN_GAP_S - 1e-3, "{label} day={day_idx} least_gap={g}");
            }
        }
    };
    let find_trip = |w: &TrackWorld, l: u32, target_dep: f64| {
        w.svc
            .line_trips(&w.net, l as usize, target_dep - 600.0, target_dep + 600.0)
            .into_iter()
            .find(|t| t.run == 0 && (t.dep - target_dep).abs() < 1.0)
            .unwrap_or_else(|| panic!("no run 0 trip near {target_dep}"))
    };

    // Late: a at -60 s, b at -20 s from midnight. b's 23:59:40 cannot move +50 s past midnight, so it goes -130 s to
    // 23:57:30; its train 2 h earlier still goes +50 s.
    let (mut w, a, b) = setup(-60.0, -20.0);
    let shift = w.svc.lines[b as usize].shift;
    let day3 = 3.0 * DAY - shift;
    check_all(&w, a, b, false, "late");
    let near_mid = find_trip(&w, b, day3 - 20.0);
    assert!((near_mid.draw - (day3 - 150.0)).abs() < 1.0, "late near midnight: dep={} draw={}", near_mid.dep, near_mid.draw);
    let earlier = find_trip(&w, b, day3 - 7200.0 - 20.0);
    assert!((earlier.draw - (day3 - 7200.0 + 30.0)).abs() < 1.0, "late 2 h before: dep={} draw={}", earlier.dep, earlier.draw);
    auto(&mut w, b, true);
    check_all(&w, a, b, true, "late");

    // Early: a at +80 s, b at +20 s from midnight. b's 0:00:20 cannot go -30 s past midnight and has only +90 s of later
    // room before its return trip, so b stays put and a's 0:01:20 moves +30 s to 0:01:50 (its nearest clear place on its
    // day); b's train 2 h later still goes -30 s.
    let (mut w, a, b) = setup(80.0, 20.0);
    let shift = w.svc.lines[b as usize].shift;
    let day2 = 2.0 * DAY - shift;
    check_all(&w, a, b, false, "early");
    let near_mid = find_trip(&w, b, day2 + 20.0);
    let a_near = find_trip(&w, a, day2 + 80.0);
    assert!((near_mid.draw - (day2 + 20.0)).abs() < 1.0, "early near midnight b: dep={} draw={}", near_mid.dep, near_mid.draw);
    assert!((a_near.draw - (day2 + 110.0)).abs() < 1.0, "early near midnight a: dep={} draw={}", a_near.dep, a_near.draw);
    let later = find_trip(&w, b, day2 + 7200.0 + 20.0);
    assert!((later.draw - (day2 + 7200.0 - 10.0)).abs() < 1.0, "early 2 h after: dep={} draw={}", later.dep, later.draw);
    auto(&mut w, b, true);
    check_all(&w, a, b, true, "early");
}

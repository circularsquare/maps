//! T-4552: the 90 s minimum gap between lines at shared stops.
use super::gap_pass::MIN_GAP_S;
use super::tests::{edge, headway_line, node, station, terminals_at_dead_ends, world};
use super::world::TrackWorld;

const DAY: f64 = 86400.0;

/// Two Headway lines on one track and its five stops, every 11 and every 14 minutes all day.
fn eleven_and_fourteen() -> (TrackWorld, u32, u32) {
    let mut w = world();
    let n: Vec<u32> = (0..=4).map(|k| node(&mut w, k as f64 * 1500.0, 0.0, 0)).collect();
    for k in 0..4 {
        edge(&mut w, n[k], n[k + 1], &[], 0).unwrap();
    }
    for &x in &n {
        station(&mut w, x, 200);
    }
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

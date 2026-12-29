use super::*;
use crate::track::tests::{balloon_fixture, edge, headway_line, node, ring_fixture, station, terminals_at_dead_ends, world};
use crate::track::timing::PROFILE_VARS;
use crate::track::wasm::TrackApi;

fn trip(run: u8, dep: f64, ready: f64, hw: f64) -> Trip {
    Trip { row: WEEKDAYS, day: 0, line: 0, run, level: 0, dep, draw: dep, end: ready, hw, next: None, next_prof: (0, 0, 0), var: 0, moved: 0.0, ready }
}

#[test]
fn a_stretch_change_uses_the_fleet_at_both_ends() {
    let fresh = || vec![
        trip(1, 0.0, 602.0, 1200.0),
        trip(0, 600.0, 1200.0, 1200.0),
        trip(1, 1200.0, 1800.0, 1200.0),
        trip(0, 1800.0, 2400.0, 1200.0),
        trip(1, 2400.0, 3000.0, 1200.0),
    ];
    let mut one = fresh();
    Service::hand_over(&mut one, &[], false, [1, 1], [HANDOVER_TOL_S; 2], Some([[1; SLOTS]; 2]), 0.0);
    assert_eq!(one.iter().map(|t| t.dep).collect::<Vec<_>>(), [0.0, 1800.0, 2400.0]);
    assert_eq!(one[0].next, Some(1800.0));
    let mut two = fresh();
    Service::hand_over(&mut two, &[], false, [1, 1], [HANDOVER_TOL_S; 2], Some([[2; SLOTS]; 2]), 0.0);
    assert_eq!(two[1].dep, 600.0);
    assert_eq!(two[1].next, Some(1200.0));
}

#[test]
fn earlier_departure_shortens_the_stand() {
    let mut trips = vec![trip(0, 0.0, 600.0, 1200.0), trip(1, 600.0, 1200.0, 1200.0)];
    trips[1].draw -= 120.0;
    trips[1].moved = -120.0;
    Service::hand_over(&mut trips, &[], false, [1, 1], [HANDOVER_TOL_S; 2], Some([[1; SLOTS]; 2]), 0.0);
    assert_eq!(trips[0].end, trips[1].draw);
}

/// T-5535: two trains standing at a 2-platform terminal across a change both take the new pattern's
/// next departures there, first come first; with one place the second leaves service at the change.
#[test]
fn two_trains_waiting_at_terminal_hand_over_in_fifo_order() {
    let (until, hw) = (1000.0, 600.0);
    let era = Era { until, lat: Lattice::NONE, moves: Moves::default(), drawn: vec![(0, 0.0), (0, 300.0)], vars: vec![] };
    let (pre, d0, d1) = (until - 0.5 * hw, until + 0.8 * hw, until + 1.8 * hw);
    let fresh = || vec![trip(0, 0.0, 900.0, hw), trip(0, 300.0, 950.0, hw), trip(1, pre, pre + 3000.0, hw), trip(1, d0, d0 + 3000.0, hw), trip(1, d1, d1 + 3000.0, hw)];
    let mut two = fresh();
    Service::hand_over(&mut two, std::slice::from_ref(&era), false, [2, 2], [HANDOVER_TOL_S; 2], None, 0.0);
    assert_eq!((two[0].next, two[1].next), (Some(d0), Some(d1)));
    assert_eq!((two[0].end, two[1].end), (d0, d1));
    let mut one = fresh();
    Service::hand_over(&mut one, std::slice::from_ref(&era), false, [1, 1], [HANDOVER_TOL_S; 2], None, 0.0);
    assert_eq!((one[0].next, one[1].next), (Some(d0), None));
    assert_eq!(one[1].end, until);
}

/// T-7412: each train takes one trip. Where one trip leaves at its next departure, that is the trip; where both ends leave
/// together, it is the one from the end the train stands at.
#[test]
fn t7412_one_trip_takes_each_train() {
    let (mut w, ns) = crate::track::tests::corridor(6);
    terminals_at_dead_ends(&mut w);
    let l = headway_line(&mut w, &ns, [6.0; 3]);
    let (mut alone, mut together) = (0, 0);
    for min in [10.0f32, 15.0] {
        crate::track::tests::set_headway(&mut w, l, [60.0 / min; 3]);
        let trips = w.svc.line_trips(&w.net, l as usize, 2.0 * DAY_S, 3.0 * DAY_S);
        for t in &trips {
            let Some(nx) = t.next.filter(|&nx| nx < 3.0 * DAY_S) else { continue };
            let at: Vec<&Trip> = trips.iter().filter(|u| u.draw == nx).collect();
            let taken: Vec<&Trip> = trips.iter().filter(|u| t.takes(u)).collect();
            assert_eq!(taken.len(), 1, "every {min} minutes: {t:?} takes {taken:?}");
            assert_eq!(taken[0].run, 1 - t.run, "every {min} minutes: {t:?}");
            if at.len() == 1 {
                alone += 1;
                assert_eq!(at[0], taken[0]);
            } else {
                together += 1;
            }
        }
    }
    assert!(alone > 0 && together > 0, "{alone} trips leave alone, {together} with another");
}

/// A row of `TrackApi::trips` in game time.
#[derive(Clone, Copy, Debug)]
struct Row { profile: u32, dep: f64, end: f64, next: Option<u32> }

/// The rows of hour `h` of day 2.
fn rows(a: &TrackApi, h: u32) -> Vec<Row> {
    let t0 = 2.0 * 86400.0 + h as f64 * 3600.0;
    let row = |r: &[f32]| Row { profile: r[0] as u32, dep: t0 + r[1] as f64, end: t0 + r[2] as f64, next: (!r[3].is_nan()).then_some(r[3] as u32) };
    a.trips(t0).chunks(4).map(row).collect()
}

fn run_of(profile: u32) -> u32 {
    profile / (SLOTS * PROFILE_VARS) as u32 % 2
}

/// The one trip `r` of hour `h` names, with the hour it was found in: this one or the next.
fn named(a: &TrackApi, h: u32, r: Row) -> (u32, Row) {
    let next = r.next.unwrap_or_else(|| panic!("a steady train goes on: {r:?}"));
    for h in [h, h + 1] {
        let hits: Vec<Row> = rows(a, h).into_iter().filter(|x| x.profile == next && (x.dep - r.end).abs() < 0.01).collect();
        assert!(hits.len() < 2, "{r:?} names {hits:?}");
        if let [x] = hits[..] {
            return (h, x);
        }
    }
    panic!("{r:?} names no trip");
}

/// T-7409, docs/track-and-service.md "Trains on a running line": each trip's row names the one trip its train runs next. On
/// a loop that is the same way around, though the other way's train leaves the first stop in the same second. T-8199: an
/// hour's rows keep the trips that ended up to `LATE_MAX_S` before it, whose trains may be running late.
#[test]
fn t7409_each_trip_names_its_next() {
    let ways = |a: &TrackApi| (0..2u32).filter(|&run| rows(a, 7).iter().any(|r| run_of(r.profile) == run)).collect::<Vec<_>>();
    // every trip of the hour names one; the first departure each way, followed for three trips
    let check = |a: &TrackApi, turns: bool, what: &str| {
        let seven = 2.0 * 86400.0 + 7.0 * 3600.0;
        let listed = |r: &Row| rows(a, 7).iter().any(|x| x.profile == r.profile && (x.dep - r.dep).abs() < 0.01);
        let (late, gone): (Vec<Row>, Vec<Row>) = rows(a, 6).into_iter().filter(|r| r.end <= seven).partition(|r| r.end > seven - LATE_MAX_S);
        assert!(!late.is_empty() && late.iter().all(listed), "{what}: ended within the limit, listed at 07:00: {late:?}");
        assert!(!gone.is_empty() && !gone.iter().any(listed), "{what}: ended before the limit, not listed at 07:00: {gone:?}");
        for r in rows(a, 7) {
            let (_, x) = named(a, 7, r);
            assert_eq!(run_of(x.profile) != run_of(r.profile), turns, "{what}: {r:?} then {x:?}");
        }
        for run in ways(a) {
            let (mut h, mut r) = (7, *rows(a, 7).iter().find(|r| run_of(r.profile) == run).unwrap());
            for k in 1..=3 {
                (h, r) = named(a, h, r);
                assert_eq!(run_of(r.profile), if turns { (run + k) % 2 } else { run }, "{what}: trip {k} after the first");
            }
        }
    };

    let (mut w, ns) = ring_fixture();
    let stops: Vec<u32> = ns.iter().chain(&ns[..1]).copied().collect();
    let ring = headway_line(&mut w, &stops, [12.0, 6.0, 3.0]);
    let mut a = TrackApi::of_world(w);
    let at = |run: u32| rows(&a, 7).iter().filter(|r| run_of(r.profile) == run).map(|r| r.dep).collect::<Vec<_>>();
    assert!(!at(0).is_empty() && at(0) == at(1), "both ways leave the first stop together: {:?} {:?}", at(0), at(1));
    check(&a, false, "two-way ring");
    assert_eq!(a.set_line_one_way(ring, true), 0, "{}", a.issue_text());
    assert_eq!(ways(&a), [0]);
    check(&a, false, "one-way ring");

    let (mut w, [s, m, _, k]) = balloon_fixture();
    headway_line(&mut w, &[s, m, k, m, s], [12.0, 6.0, 3.0]);
    check(&TrackApi::of_world(w), false, "balloon");

    let mut w = world();
    let ends = [node(&mut w, 0.0, 0.0, 0), node(&mut w, 6000.0, 0.0, 0)];
    edge(&mut w, ends[0], ends[1], &[], 0).unwrap();
    for n in ends {
        station(&mut w, n, 200);
    }
    terminals_at_dead_ends(&mut w);
    headway_line(&mut w, &ends, [12.0, 6.0, 3.0]);
    let a = TrackApi::of_world(w);
    assert_eq!(ways(&a), [0, 1]);
    check(&a, true, "line with ends");
}

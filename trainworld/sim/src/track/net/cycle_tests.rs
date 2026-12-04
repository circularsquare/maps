//! T-5415 Stage 1 (`T-5415a`): the full-cycle search (`cycle.rs`): costs in effective seconds, candidates laid only
//! where they pay more than the tie, the same cycle whichever stop it is read from.

use super::*;
use crate::track::wasm::stubturn_tests::{continuous, cycle, double, draw_xo, station};
use crate::track::wasm::TrackApi;

/// Where a terminus's turnback lies, drawn by hand (W's trains arrive westbound on the north track, E's eastbound on the
/// south one).
#[derive(Clone, Copy, Debug)]
enum Turnback {
    None,
    /// Behind the platform, back onto the other track (the arrival flavour).
    Arrival,
    /// Forward onto the other track against its way, then into the platform (a facing crossover).
    Facing,
    /// Past the platform with a bare tail beyond (the far flavour; E only).
    Far,
}

/// W at 800 and E at 3000 on a 4 km double, one way unless `two_way`, with the turnbacks given.
fn fixture(two_way: bool, at_w: Turnback, at_e: Turnback) -> (TrackApi, u32, u32) {
    let mut a = double(4000.0, two_way);
    let (w, e) = (station(&mut a, 800.0, "W"), station(&mut a, 3000.0, "E"));
    match at_w {
        Turnback::Arrival => {
            draw_xo(&mut a, 1000.0, 2.0, 1150.0, -2.0);
        }
        Turnback::Facing => {
            draw_xo(&mut a, 1150.0, 2.0, 1000.0, -2.0);
        }
        Turnback::None | Turnback::Far => {}
    }
    match at_e {
        Turnback::Arrival => {
            draw_xo(&mut a, 2800.0, -2.0, 2650.0, 2.0);
        }
        Turnback::Facing => {
            draw_xo(&mut a, 2650.0, -2.0, 2800.0, 2.0);
        }
        Turnback::Far => {
            draw_xo(&mut a, 3450.0, -2.0, 3600.0, 2.0);
        }
        Turnback::None => {}
    }
    (a, w, e)
}

/// Test 8 (each shape in turn rather than seeded at random): over every pairing of turnbacks, one way and two way,
/// - an existing-only cycle is continuous on real moves and lays nothing;
/// - with candidates the cycle is never dearer, lays something only where that beats existing track (the tie counted
///   once per crossover), and no two crossovers it lays collide;
/// - the cycle costs the same read from either terminus (the stops entered the other way round).
#[test]
fn t5415_cycle_min_over_candidates() {
    use Turnback::*;
    for two_way in [false, true] {
        for at_w in [None, Arrival, Facing] {
            for at_e in [None, Arrival, Facing, Far] {
                let label = format!("two_way {two_way}, W {at_w:?}, E {at_e:?}");
                let (a, w, e) = fixture(two_way, at_w, at_e);
                let plain = cycle(&a, &[w, e], false);
                if let Some(p) = &plain {
                    assert!(p.laid.is_empty() && continuous(&a.w.net, p), "{label}: {p:?}");
                    assert!(!p.capped, "{label}");
                }
                let best = cycle(&a, &[w, e], true).unwrap_or_else(|| panic!("{label}: a candidate turns any one-way terminus"));
                match &plain {
                    Some(p) if best.laid.is_empty() => assert!((best.cost_s - p.cost_s).abs() < 1e-6, "{label}"),
                    Some(p) => assert!(best.cost_s < p.cost_s, "{label}: laid {:?} at {} against {}", best.laid, best.cost_s, p.cost_s),
                    Option::None => assert!(!best.laid.is_empty(), "{label}"),
                }
                assert!(best.laid.iter().enumerate().all(|(i, x)| best.laid[i + 1..].iter().all(|y| !x.collides(y))), "{label}");
                let other = cycle(&a, &[e, w], true).expect("the same cycle from E");
                assert!((other.cost_s - best.cost_s).abs() < 1e-6, "{label}: {} from E, {} from W", other.cost_s, best.cost_s);
                if two_way {
                    assert!(plain.is_some(), "{label}: two-way track turns in place");
                }
            }
        }
    }
}

/// Test 9: a candidate is laid only where it beats existing track by more than `XO_TIE_S`. A turnback behind the
/// platform costs what a new one there would less the tie, so it is kept; one past the platform costs the run out and
/// back and a reversal at the track end, so a crossover behind the platform is laid instead.
#[test]
fn t5415_tie_break_20s() {
    for (at_e, laid) in [(Turnback::Arrival, false), (Turnback::Far, true)] {
        let (a, w, e) = fixture(false, Turnback::Arrival, at_e);
        let plain = cycle(&a, &[w, e], false).expect("existing track turns at both ends");
        let best = cycle(&a, &[w, e], true).expect("a cycle");
        assert_eq!(!best.laid.is_empty(), laid, "{at_e:?}: {best:?}");
        if laid {
            assert!(best.cost_s < plain.cost_s, "{at_e:?}: {} against {}", best.cost_s, plain.cost_s);
        } else {
            assert!((best.cost_s - plain.cost_s).abs() < 1e-6 && best.runs == plain.runs, "{at_e:?}");
        }
    }
}

/// A turnback candidate spans the end of its part the train turns at (where it leaves on the other track): E's at the
/// eastbound part's b end, W's at the westbound part's a end, never the far end of the part.
#[test]
fn t5415_candidate_at_its_turn_end() {
    for (at_w, at_e, x) in [(Turnback::Arrival, Turnback::None, 3000.0), (Turnback::None, Turnback::Arrival, 800.0)] {
        let (a, w, e) = fixture(false, at_w, at_e);
        let cy = cycle(&a, &[w, e], true).expect("a candidate turns the terminus with none");
        let [c] = cy.laid[..] else { panic!("one candidate: {cy:?}") };
        let s = a.w.net.project(c.piece, x, 0.0).0 * 10.0;
        let (s0, s1) = (c.s0_dm as f64, c.s1_dm as f64);
        assert!(s0 < s1 && (s1 - s).abs().min((s0 - s).abs()) < 10.0 && (s1 - s).abs().max((s0 - s).abs()) < 3000.0, "{x}: {c:?} against {s}");
    }
}

/// A two-way single-track triangle A, B, C with a station at each corner: its nodes.
fn triangle() -> (crate::track::world::TrackWorld, [u32; 3]) {
    use crate::track::tests::{edge, node, station, world};
    let mut w = world();
    let n = [node(&mut w, 0.0, 0.0, 0), node(&mut w, 3000.0, 0.0, 0), node(&mut w, 1500.0, 3000.0, 0)];
    for (p, q, via) in [(0, 1, vec![]), (1, 2, vec![(5000.0, 0.0), (5000.0, 3000.0)]), (2, 0, vec![(-2000.0, 3000.0), (-2000.0, 0.0)])] {
        let x = edge(&mut w, n[p], n[q], &via, 0).unwrap();
        let mut d = w.net.edge_data(x).unwrap();
        d.tracks = crate::track::tracks::Tracks::new(1);
        w.apply(crate::track::world::Op::Edge { id: x, data: Some(d) }).unwrap();
    }
    for &x in &n {
        station(&mut w, x, 200);
    }
    (w, n)
}

/// Section 1.1: a circle never turns. A one-way circle is one lap and a two-way circle one lap each way round, each
/// closing straight onto the entry it left on, and neither stands a turnaround: the cycle costs its running time alone.
#[test]
fn t5415_circles_carry_on() {
    let (w, [a, b, c]) = triangle();
    let net = &w.net;
    let (cw, ccw) = ([a, b, c, a], [a, c, b, a]);
    for one_way in [true, false] {
        let runs = CycleRuns { runs: [&cw, if one_way { &[] } else { &ccw }], vias: [&[], &[]], one_way, tram: false, line: None, turn_s: TurnCosts { terminus_s: 180.0, dwell_s: 30.0 } };
        let cy = net.route_cycle(&runs, None).unwrap_or_else(|| panic!("one_way {one_way}: a cycle"));
        assert_eq!(cy.runs[1].is_empty(), one_way, "{cy:?}");
        for r in cy.runs.iter().filter(|r| !r.is_empty()) {
            assert!(r.windows(2).all(|x| !net.turns_back(x[0], x[1])), "one_way {one_way}: no reversal in {r:?}");
            assert!(net.moves_from(*r.last().unwrap()).any(|(q, _)| q == r[0]), "one_way {one_way}: the lap closes straight on");
        }
        let run: f64 = cy.runs.iter().flatten().map(|&p| net.entry_time(p)).sum();
        assert!((cy.cost_s - run).abs() < 1e-6, "one_way {one_way}: {} against running {run}", cy.cost_s);
    }
}

/// `XO_TIE_S` is charged once per candidate however often the cycle crosses it (the audit's case: a cycle crossing X
/// twice, 75 s running, costs 95 s and beats a 100 s one), and a label is dropped only for one no dearer whatever the
/// rest of the cycle lays.
#[test]
fn t5415_tie_once_per_candidate() {
    let x = Candidate { piece: 1, part: 0, a_key: 0, b_key: 1, s0_dm: 0, s1_dm: 1500 };
    let first = tie(&[], Some(x));
    assert_eq!((first, tie(&[x], Some(x)), tie(&[x], None)), (XO_TIE_S, 0.0, 0.0));
    assert!(75.0 + first + tie(&[x], Some(x)) < 100.0);
    assert!(dominates(50.0, &[], 70.0, &[x]) && !dominates(50.0, &[], 69.0, &[x]), "a paid tie is worth at most XO_TIE_S");
    assert!(!dominates(61.0, &[x], 60.0, &[]) && dominates(60.0, &[x], 61.0, &[]) && dominates(60.0, &[x], 60.0, &[x]));
}

/// The settle cap is per search: one start settling up to it never starves the others, so a cap as large as the
/// busiest single search finds the uncapped cycle though all the searches together settle more.
#[test]
fn t5415_settle_cap_per_search() {
    let (a, w, e) = fixture(false, Turnback::Arrival, Turnback::Arrival);
    let net = &a.w.net;
    let back = [e, w];
    let c = CycleRuns { runs: [&[w, e], &back], vias: [&[], &[]], one_way: false, tram: false, line: None, turn_s: TurnCosts { terminus_s: 180.0, dwell_s: 30.0 } };
    let mut pass = Pass::new(net, &c, usize::MAX).unwrap();
    let settled: Vec<usize> = net.cycle_starts(w).iter().map(|&s| {
        pass.search(&[s], None, f64::INFINITY);
        pass.settled
    }).collect();
    let most = *settled.iter().max().unwrap();
    assert!(settled.iter().filter(|&&n| n > 0).count() >= 2 && settled.iter().sum::<usize>() > most, "{settled:?}");
    let full = net.route_cycle(&c, None).expect("a cycle");
    let capped = net.route_cycle_in(&c, None, most).expect("every start searched");
    assert!(!capped.capped && capped == full, "{capped:?}");
}

/// Section 1.4: a reversal at the terminus platform costs the line's turnaround, and one past it the turnaround and
/// `TURN_MIN_S` more, plus the run out and back, with no fixed penalty: the far cycle costs exactly that much more
/// than running the same track with no reversal beyond.
#[test]
fn t5415_costs_in_effective_seconds() {
    let (a, w, e) = fixture(false, Turnback::Arrival, Turnback::Far);
    let net = &a.w.net;
    let cy = cycle(&a, &[w, e], false).expect("a cycle");
    let run: f64 = cy.runs.iter().flatten().map(|&p| net.entry_time(p)).sum();
    let reversals = cy.runs.iter().flatten().zip(cy.runs.iter().flatten().skip(1)).filter(|(&p, &q)| net.turns_back(p, q)).count();
    assert!(reversals >= 1, "{cy:?}");
    // two run ends (180 s each), the bare end's reversal (60 s); W's reversal at its platform is in its turnaround
    let expect = run + 2.0 * 180.0 + TURN_MIN_S;
    assert!((cy.cost_s - expect).abs() < 1e-6, "{} against {expect}", cy.cost_s);
}

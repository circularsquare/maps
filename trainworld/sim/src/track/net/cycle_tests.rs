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

/// W at the west end of a 3 km one-way double with a turnback drawn behind it, E at the east end with a two-way
/// single-track tail `tail` m long beyond it (none at 0): the cheapest cycle on existing track only and with candidates.
fn tail_cycles(tail: f64) -> (Option<Cycle>, Cycle) {
    let mut a = double(3000.0, false);
    let e = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e)).unwrap();
    let (w, es) = (a.w.net.edge_a[e as usize], a.w.net.edge_b[e as usize]);
    assert_eq!(a.add_station(1, w, 0.0, 0.0, 120, "W".into()), 0);
    assert_eq!(a.add_station(1, es, 3000.0, 0.0, 120, "E".into()), 0);
    if tail > 0.0 {
        assert_eq!(a.add_route(&[[1.0, es as f64, 3000.0, 0.0, 0.0], [0.0, 0.0, 3000.0 + tail, 0.0, 0.0]].concat(), &[], 1, false), 0);
    }
    draw_xo(&mut a, 250.0, 2.0, 400.0, -2.0);
    (cycle(&a, &[w, es], false), cycle(&a, &[w, es], true).expect("a cycle"))
}

/// Test 9, exactly: E's existing turn runs out along its tail and back, so the tail's length sets how much dearer it is
/// than a new crossover behind E's platform. 15 s dearer, the tail is kept; 25 s dearer, the crossover is laid.
#[test]
fn t5415_tie_break_15s_25s() {
    let (_, far) = tail_cycles(1000.0);
    let [c] = far.laid[..] else { panic!("one crossover turns E short of a 1 km tail: {far:?}") };
    assert!(c.far.is_none(), "{c:?}");
    // (the candidate's cycle never runs the tail, so its cost less the tie is the same whatever the tail's length)
    let new_s = far.cost_s - XO_TIE_S;
    let plain = |tail: f64| tail_cycles(tail).0.expect("the tail turns E").cost_s;
    let (s200, s400) = (plain(200.0), plain(400.0));
    let per_m = (s400 - s200) / 200.0;
    for dearer in [15.0, 25.0] {
        let tail = 400.0 + (new_s + dearer - s400) / per_m;
        let (plain, best) = tail_cycles(tail);
        let plain = plain.expect("the tail turns E");
        assert!((plain.cost_s - new_s - dearer).abs() < 0.5, "{dearer}: tail {tail} m costs {} against {new_s}", plain.cost_s);
        assert_eq!(best.laid.is_empty(), dearer < XO_TIE_S, "{dearer} s dearer, tail {tail} m: {best:?}");
        if best.laid.is_empty() {
            assert!(best.runs == plain.runs && (best.cost_s - plain.cost_s).abs() < 1e-6);
        } else {
            assert!((best.cost_s - new_s - XO_TIE_S).abs() < 1e-6, "{best:?}");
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
        let runs = CycleRuns { runs: [&cw, if one_way { &[] } else { &ccw }], vias: [&[], &[]], one_way, tram: false, line: None, turn_s: TurnCosts { terminus_s: 180.0, dwell_s: 30.0 }, exact: [&[], &[]], fresh: &[] };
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
/// twice, 75 s running, costs 95 s and beats a 100 s one): a pass charges each use not prepaid, and the recount of the
/// cycle it finds puts the tie in once.
#[test]
fn t5415_tie_once_per_candidate() {
    let x = Candidate { piece: 1, part: 0, a_key: 0, b_key: 1, s0_dm: 0, s1_dm: 1500, far: None };
    for (prepaid, charged) in [(vec![], 75.0 + 2.0 * XO_TIE_S), (vec![x], 75.0)] {
        let (laid, more) = recount(&[x, x], &prepaid);
        assert_eq!((laid, charged + more), (vec![x], 75.0 + XO_TIE_S), "prepaid {prepaid:?}");
    }
    assert!(75.0 + XO_TIE_S < 100.0);
}

/// The settle cap bounds the whole call: one at least what every start's search settles alone finds the uncapped
/// cycle, and one cutting the first search short says so.
#[test]
fn t5415_settle_cap_per_call() {
    let (a, w, e) = fixture(false, Turnback::Arrival, Turnback::Arrival);
    let net = &a.w.net;
    let back = [e, w];
    let c = CycleRuns { runs: [&[w, e], &back], vias: [&[], &[]], one_way: false, tram: false, line: None, turn_s: TurnCosts { terminus_s: 180.0, dwell_s: 30.0 }, exact: [&[], &[]], fresh: &[] };
    let mut pass = Pass::new(net, &c, usize::MAX, false, true).unwrap();
    for s in net.cycle_starts(w) {
        pass.search(&[s], None, &[], f64::INFINITY);
    }
    let full = net.route_cycle(&c, None).expect("a cycle");
    let enough = net.route_cycle_in(&c, None, pass.settled, false).expect("every start searched");
    assert!(!enough.capped && enough == full, "{enough:?}");
    assert!(net.route_cycle_in(&c, None, 1, false).is_none_or(|cy| cy.capped));
}

/// T-5424 (notes/T-5424-T-5426.md section 2.6): a cycle costs its running, its turns, and each stub turn's `wrong_s`.
/// E's crossover is drawn 800 m behind it, so its stub turn pays about 15.6 s.
#[test]
fn t5424_cost_identity() {
    let mut a = double(4000.0, false);
    let (w, e) = (station(&mut a, 800.0, "W"), station(&mut a, 3000.0, "E"));
    draw_xo(&mut a, 1000.0, 2.0, 1150.0, -2.0);
    draw_xo(&mut a, 2200.0, -2.0, 2050.0, 2.0);
    let net = &a.w.net;
    let cy = cycle(&a, &[w, e], false).expect("a cycle");
    let all: Vec<PathEntry> = cy.runs.iter().flatten().copied().collect();
    let run: f64 = all.iter().map(|&p| net.entry_time(p)).sum();
    let wrong: f64 = all.iter().zip(all.iter().cycle().skip(1)).filter_map(|(&p, &q)| net.stub_w(p, q)).map(|x| crate::track::stubturn::wrong_s(x.len)).sum();
    assert!(wrong > 10.0, "E's stub turn pays wrong_s: {wrong}");
    let expect = run + 2.0 * 180.0 + wrong;
    assert!((cy.cost_s - expect).abs() < 1e-6, "{} against {expect}", cy.cost_s);
}

/// Section 1.4: a reversal at the terminus platform costs the line's turnaround, and one at a bare track end run on to
/// from a run's end the run out and back only (the train stood its turnaround at the platform), with no fixed penalty.
#[test]
fn t5415_costs_in_effective_seconds() {
    let (a, w, e) = fixture(false, Turnback::Arrival, Turnback::Far);
    let net = &a.w.net;
    let cy = cycle(&a, &[w, e], false).expect("a cycle");
    let run: f64 = cy.runs.iter().flatten().map(|&p| net.entry_time(p)).sum();
    let reversals = cy.runs.iter().flatten().zip(cy.runs.iter().flatten().skip(1)).filter(|(&p, &q)| net.turns_back(p, q)).count();
    assert!(reversals >= 1, "{cy:?}");
    // two run ends (180 s each); W's reversal at its platform and E's at the bare end are in those turnarounds
    let expect = run + 2.0 * 180.0;
    assert!((cy.cost_s - expect).abs() < 1e-6, "{} against {expect}", cy.cost_s);
}

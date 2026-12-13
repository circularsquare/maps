//! T-5415 Stage 1 (`T-5415a`): the full-cycle search (`cycle.rs`): costs in effective seconds, candidates laid only
//! where they pay more than the tie, the same cycle whichever stop it is read from.

use super::*;
use crate::track::wasm::stubturn_tests::{continuous, cycle, double, draw_xo, propose, station};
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
                let plain = cycle(&a, &[w, e]);
                if let Some(p) = &plain {
                    assert!(continuous(&a.w.net, p, &[]), "{label}: {p:?}");
                    assert!(!p.capped, "{label}");
                }
                let best = propose(&a, &[w, e]).unwrap_or_else(|| panic!("{label}: a candidate turns any one-way terminus"));
                match &plain {
                    Some(p) if best.laid.is_empty() => assert!((best.cycle.cost_s - p.cost_s).abs() < 1e-6, "{label}"),
                    Some(p) => assert!(best.cycle.cost_s < p.cost_s, "{label}: laid {:?} at {} against {}", best.laid, best.cycle.cost_s, p.cost_s),
                    Option::None => assert!(!best.laid.is_empty(), "{label}"),
                }
                assert!(best.laid.iter().enumerate().all(|(i, x)| best.laid[i + 1..].iter().all(|y| !x.collides(y))), "{label}");
                let other = propose(&a, &[e, w]).expect("the same cycle from E");
                assert!((other.cycle.cost_s - best.cycle.cost_s).abs() < 1e-6, "{label}: {} from E, {} from W", other.cycle.cost_s, best.cycle.cost_s);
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
        let plain = cycle(&a, &[w, e]).expect("existing track turns at both ends");
        let best = propose(&a, &[w, e]).expect("a cycle");
        assert_eq!(!best.laid.is_empty(), laid, "{at_e:?}: {best:?}");
        if laid {
            assert!(best.cycle.cost_s < plain.cost_s, "{at_e:?}: {} against {}", best.cycle.cost_s, plain.cost_s);
        } else {
            assert!((best.cycle.cost_s - plain.cost_s).abs() < 1e-6 && best.cycle.runs == plain.runs, "{at_e:?}");
        }
    }
}

/// W at the west end of a 3 km one-way double with a turnback drawn behind it, E at the east end with a two-way
/// single-track tail `tail` m long beyond it (none at 0): the cheapest cycle on existing track only and with candidates.
fn tail_cycles(tail: f64) -> (Option<Cycle>, Proposal) {
    let mut a = double(3000.0, false);
    let e = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e)).unwrap();
    let (w, es) = (a.w.net.edge_a[e as usize], a.w.net.edge_b[e as usize]);
    assert_eq!(a.add_station(1, w, 0.0, 0.0, 120, "W".into()), 0);
    assert_eq!(a.add_station(1, es, 3000.0, 0.0, 120, "E".into()), 0);
    if tail > 0.0 {
        assert_eq!(a.add_route(&[[1.0, es as f64, 3000.0, 0.0, 0.0], [0.0, 0.0, 3000.0 + tail, 0.0, 0.0]].concat(), &[], 1, false), 0);
    }
    draw_xo(&mut a, 250.0, 2.0, 400.0, -2.0);
    (cycle(&a, &[w, es]), propose(&a, &[w, es]).expect("a cycle"))
}

/// Test 9, exactly: E's existing turn runs out along its tail and back, so the tail's length sets how much dearer it is
/// than a new crossover behind E's platform. 15 s dearer, the tail is kept; 25 s dearer, the crossover is laid.
#[test]
fn t5415_tie_break_15s_25s() {
    let (_, far) = tail_cycles(1000.0);
    let [c] = far.laid[..] else { panic!("one crossover turns E short of a 1 km tail: {far:?}") };
    assert!(c.far.is_none(), "{c:?}");
    // (the candidate's cycle never runs the tail, so its cost less the tie is the same whatever the tail's length)
    let new_s = far.cycle.cost_s - XO_TIE_S;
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
            assert!(best.cycle.runs == plain.runs && (best.cycle.cost_s - plain.cost_s).abs() < 1e-6);
        } else {
            assert!((best.cycle.cost_s - new_s - XO_TIE_S).abs() < 1e-6, "{best:?}");
        }
    }
}

/// A turnback candidate spans the end of its part the train turns at (where it leaves on the other track): E's at the
/// eastbound part's b end, W's at the westbound part's a end, never the far end of the part.
#[test]
fn t5415_candidate_at_its_turn_end() {
    for (at_w, at_e, x) in [(Turnback::Arrival, Turnback::None, 3000.0), (Turnback::None, Turnback::Arrival, 800.0)] {
        let (a, w, e) = fixture(false, at_w, at_e);
        let cy = propose(&a, &[w, e]).expect("a candidate turns the terminus with none");
        let [c] = cy.laid[..] else { panic!("one candidate: {cy:?}") };
        let s = a.w.net.project(c.piece, x, 0.0).0 * 10.0;
        let (s0, s1) = (c.s0_dm as f64, c.s1_dm as f64);
        assert!(s0 < s1 && (s1 - s).abs().min((s0 - s).abs()) < 10.0 && (s1 - s).abs().max((s0 - s).abs()) < 3000.0, "{x}: {c:?} against {s}");
    }
}

/// A two-way single-track triangle A, B, C with a station at each corner: its nodes.
fn triangle() -> (crate::track::world::TrackWorld, [u32; 3]) {
    let (w, n, _) = crate::track::tests::single_triangle();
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
        let runs = CycleRuns { legacy: &[], runs: [&cw, if one_way { &[] } else { &ccw }], vias: [&[], &[]], one_way, tram: false, line: None, turn_s: TurnCosts { terminus_s: 180.0, dwell_s: 30.0 }, exact: [&[], &[]], lap: LapMode::default(), no_partway: false };
        let cy = net.route_cycle(&runs).unwrap_or_else(|| panic!("one_way {one_way}: a cycle"));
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
        let (laid, more) = propose::recount(&[x, x], &prepaid);
        assert_eq!((laid, charged + more), (vec![x], 75.0 + XO_TIE_S), "prepaid {prepaid:?}");
    }
    assert!(75.0 + XO_TIE_S < 100.0);
}

fn out_and_back<'a>(out: &'a [u32; 2], back: &'a [u32; 2], exact: &'a [RunStop]) -> CycleRuns<'a> {
    CycleRuns {
        legacy: &[], runs: [out, back], vias: [&[], &[]], one_way: false, tram: false, line: None,
        turn_s: TurnCosts { terminus_s: 180.0, dwell_s: 30.0 }, exact: [exact, &[]], lap: LapMode::default(), no_partway: false,
    }
}

#[test]
fn t6333_far_fast_track_leaves_the_bound() {
    use crate::track::wasm::test_util::free;
    let (mut a, w, e) = fixture(false, Turnback::Arrival, Turnback::Arrival);
    let (out, back) = ([w, e], [e, w]);
    let c = out_and_back(&out, &back, &[]);
    let at_e = |net: &Network| {
        let pass = Pass::new(net, &c, usize::MAX, net.shunt_m(c.runs[0]), true, false, &[], &[], &mut HopBounds::new(net)).unwrap();
        let p = *net.route_cycle(&c).unwrap().runs[0].last().unwrap();
        assert_eq!(net.path_nodes(p).1, e);
        let rest = pass.rest(&State { start: 0, p, k: 0, lend: TurnState::default() });
        let running = net.hop_time([e; 2], [w; 2], pass.v_top).unwrap();
        assert!((rest - running - 2.0 * c.turn_s.terminus_s).abs() < 1e-6);
        rest
    };
    let before = at_e(&a.w.net);
    a.set_cash(1e9);
    a.set_route_hsr(true);
    assert_eq!(a.add_route(&[free(0.0, 10000.0), free(4000.0, 10000.0)].concat(), &[], 2, false), 0);
    assert!(a.w.net.edge_kind.contains(&TrackKind::HighSpeed));
    assert_eq!(before, at_e(&a.w.net));
}

#[test]
fn t6333_bound_is_a_lower_bound() {
    use crate::track::wasm::stubturn_tests::edge_at;
    let check = |net: &Network, w, e, exact: &[RunStop]| {
        let (out, back) = ([w, e], [e, w]);
        let c = out_and_back(&out, &back, exact);
        let make_pass = || Pass::new(net, &c, usize::MAX, net.shunt_m(c.runs[0]), true, false, &[], &[], &mut HopBounds::new(net)).unwrap();
        let pass = make_pass();
        // Search each start without the estimate under test. A start that cannot close has infinite cost.
        let mut reference = make_pass();
        reference.aim.fill(([w; 2], 0.0));
        reference.v_top = f64::INFINITY;
        let mut cheapest = f64::INFINITY;
        for p in net.cycle_starts(w) {
            let cost = reference.search(&[p], None, &[], f64::INFINITY).map_or(f64::INFINITY, |f| f.cost);
            cheapest = cheapest.min(cost);
            let lend = TurnState::depart(net, w, p, true, None, [false; 2]);
            let rest = pass.rest(&State { start: 0, p, k: 0, lend });
            assert!(rest <= cost - net.entry_time(p), "{p:?}: {rest} against {}", cost - net.entry_time(p));
            if exact.get(1).is_some_and(|s| s.serves != s.node && s.serves == net.path_nodes(p).1) {
                assert_eq!(rest, pass.aim[0].1, "already at the served station");
            }
        }
        assert_eq!(cheapest, net.route_cycle(&c).unwrap().cost_s);
    };
    let (a, w, e) = fixture(false, Turnback::Arrival, Turnback::Arrival);
    check(&a.w.net, w, e, &[]);
    let (mut a, w, e) = fixture(true, Turnback::None, Turnback::None);
    let tail = [3250.0, 3500.0, 3750.0].map(|x| station(&mut a, x, "Tail"));
    let net = &a.w.net;
    let starts = net.cycle_starts(w);
    let direct = starts.iter().copied().find(|&p| path_key(p) != path_key(starts[0]) && net.path_nodes(p).1 == e).unwrap();
    let (_, side, place) = stand_at(net, &RunStop::auto(e).stand(), direct).unwrap();
    let pinned = [RunStop::auto(w), RunStop::pinned(e, side, place)];
    check(net, w, e, &pinned);
    let piece = edge_at(&a, 3000.0);
    assert_eq!(a.set_tracks_way(&[piece], &[path_key(starts[0]) as u8], &[1]), 0);
    check(&a.w.net, w, e, &pinned);
    check(&a.w.net, w, tail[0], &[RunStop::auto(w), RunStop { serves: e, ..RunStop::auto(tail[0]) }]);
}

#[test]
fn t5415_settle_cap_per_pass() {
    let (a, w, e) = fixture(false, Turnback::Arrival, Turnback::Arrival);
    let net = &a.w.net;
    let back = [e, w];
    let c = CycleRuns { legacy: &[], runs: [&[w, e], &back], vias: [&[], &[]], one_way: false, tram: false, line: None, turn_s: TurnCosts { terminus_s: 180.0, dwell_s: 30.0 }, exact: [&[], &[]], lap: LapMode::default(), no_partway: false };
    let mut pass = Pass::new(net, &c, usize::MAX, net.shunt_m(c.runs[0]), true, false, &[], &[], &mut HopBounds::new(net)).unwrap();
    let starts = net.cycle_starts(w);
    pass.search(&starts, None, &[], f64::INFINITY);
    let full = net.route_cycle(&c).expect("a cycle");
    let enough = net.route_cycle_in(&c, None, pass.settled, f64::INFINITY).map(|p| p.cycle).expect("every start searched");
    assert!(!enough.capped && enough == full, "{enough:?}");
    assert!(net.route_cycle_in(&c, None, 1, f64::INFINITY).map(|p| p.cycle).is_none_or(|cy| cy.capped));
    let enough = pass.settled;
    pass.cap = 1;
    pass.search(&starts, None, &[], f64::INFINITY);
    assert!(pass.capped);
    pass.cap = enough;
    assert_eq!(pass.search(&starts, None, &[], f64::INFINITY).unwrap().cost, full.cost_s);
    assert!(pass.capped && pass.settled == enough);
}

#[test]
fn t6253_one_pass_all_starts() {
    let (mut a, w, e) = fixture(true, Turnback::None, Turnback::None);
    // Without a crossover the first track can only run past E's pinned platform and explore the tail.
    for x in [3250.0, 3500.0, 3750.0] {
        station(&mut a, x, "Tail");
    }
    let net = &a.w.net;
    let starts = net.cycle_starts(w);
    let direct = starts.iter().copied().find(|&p| path_key(p) != path_key(starts[0]) && net.path_nodes(p).1 == e).unwrap();
    let (_, side, place) = stand_at(net, &RunStop::auto(e).stand(), direct).unwrap();
    let out = [RunStop::auto(w), RunStop::pinned(e, side, place)];
    let c = CycleRuns { legacy: &[], runs: [&[w, e], &[e, w]], vias: [&[], &[]], one_way: false, tram: false, line: None, turn_s: TurnCosts { terminus_s: 180.0, dwell_s: 30.0 }, exact: [&out, &[]], lap: LapMode::default(), no_partway: false };
    let mut pass = Pass::new(net, &c, usize::MAX, net.shunt_m(c.runs[0]), true, false, &[], &[], &mut HopBounds::new(net)).unwrap();
    let full = net.route_cycle(&c).expect("the second track closes");
    pass.search(&starts, None, &[], f64::INFINITY).unwrap();
    let cap = pass.settled;
    pass.cap = cap;
    for s in &starts {
        assert!(pass.search(std::slice::from_ref(s), None, &[], f64::INFINITY).is_none(), "serial starts exhausted the shared budget");
        pass.cap -= pass.settled;
    }
    let together = net.route_cycle_in(&c, None, cap, f64::INFINITY).unwrap();
    assert_eq!(together.cycle, full);
}

/// T-5424 / T-6124: a cycle costs its running, its turns, and each stub turn's `slow_s` (40 km/h past 450 m).
/// E's crossover is drawn 800 m behind it, so its stub turn pays about 23.6 s.
#[test]
fn t5424_cost_identity() {
    let mut a = double(4000.0, false);
    let (w, e) = (station(&mut a, 800.0, "W"), station(&mut a, 3000.0, "E"));
    draw_xo(&mut a, 1000.0, 2.0, 1150.0, -2.0);
    draw_xo(&mut a, 2200.0, -2.0, 2050.0, 2.0);
    let net = &a.w.net;
    let cy = cycle(&a, &[w, e]).expect("a cycle");
    let all: Vec<PathEntry> = cy.runs.iter().flatten().copied().collect();
    let run: f64 = all.iter().map(|&p| net.entry_time(p)).sum();
    let wrong: f64 = all.iter().zip(all.iter().cycle().skip(1)).filter_map(|(&p, &q)| net.stub_w(p, q)).map(|x| x.slow_s).sum();
    assert!(wrong > 20.0, "E's stub turn pays slow_s: {wrong}");
    let expect = run + 2.0 * 180.0 + wrong;
    assert!((cy.cost_s - expect).abs() < 1e-6, "{} against {expect}", cy.cost_s);
}

/// Section 1.4: a reversal at the terminus platform costs the line's turnaround, and one at a bare track end run on to
/// from a run's end the run out and back only (the train stood its turnaround at the platform), with no fixed penalty.
#[test]
fn t5415_costs_in_effective_seconds() {
    let (a, w, e) = fixture(false, Turnback::Arrival, Turnback::Far);
    let net = &a.w.net;
    let cy = cycle(&a, &[w, e]).expect("a cycle");
    let run: f64 = cy.runs.iter().flatten().map(|&p| net.entry_time(p)).sum();
    let reversals = cy.runs.iter().flatten().zip(cy.runs.iter().flatten().skip(1)).filter(|(&p, &q)| net.turns_back(p, q)).count();
    assert!(reversals >= 1, "{cy:?}");
    // two run ends (180 s each); W's reversal at its platform and E's at the bare end are in those turnarounds
    let expect = run + 2.0 * 180.0;
    assert!((cy.cost_s - expect).abs() < 1e-6, "{} against {expect}", cy.cost_s);
}

/// The teardrop's loop stops (First, Mid, K, Mid, First) as one lap, or one lap each way, in `mode`.
fn teardrop_cycle(s: &crate::track::wasm::test_util::scenes::TeardropTail, two_way: bool, mode: LapMode) -> Option<Cycle> {
    let lap = [s.first, s.mid, s.k, s.mid, s.first];
    let runs = CycleRuns { legacy: &[],
        runs: [&lap, if two_way { &lap } else { &[] }],
        vias: [&[], &[]],
        one_way: !two_way,
        tram: false,
        line: None,
        turn_s: TurnCosts { terminus_s: 180.0, dwell_s: 30.0 },
        exact: [&[], &[]],
        lap: mode,
        no_partway: false,
    };
    s.a.w.net.route_cycle(&runs).map(|cy| {
        assert!((s.a.w.net.cycle_cost(&runs, &cy.runs).unwrap() - cy.cost_s).abs() < 1e-6, "cycle_cost equals the router's cost: {cy:?}");
        cy
    })
}

/// Each step of lap `r` one a train makes, its last into its first too (I1 on the lap alone).
fn closes(net: &Network, r: &[PathEntry]) -> bool {
    !r.is_empty() && (1..r.len()).all(|k| net.steps_on_at(r, k)) && net.steps_on(r[r.len() - 1], r[0])
}

/// On the teardrop one way, balloon mode turns on the tail behind
/// First, a balloon by L2 though its last step into its first carries straight on, priced as an open line's run end
/// (running and one turnaround, no 60 s) and costed the same by `cycle_cost`. Circle mode, which every live caller
/// asks for for now, finds no lap there.
#[test]
fn t5666_teardrop_balloon_turns_on_its_tail() {
    let s = crate::track::wasm::test_util::scenes::teardrop_tail();
    let net = &s.a.w.net;
    let stops = [s.first, s.mid, s.k, s.mid, s.first];
    let cy = teardrop_cycle(&s, false, LapMode::Balloon).expect("a balloon lap");
    let lap = &cy.runs[0];
    assert!(cy.runs[1].is_empty() && closes(net, lap), "{cy:?}");
    assert_eq!(net.lap_kind(&stops, lap), LoopKind::Balloon);
    assert!(!net.turns_back(lap[lap.len() - 1], lap[0]), "it closes carrying straight on");
    assert!(lap.iter().any(|&p| net.path_nodes(p).1 == s.tail_end), "it turns on the tail");
    let run: f64 = lap.iter().map(|&p| net.entry_time(p)).sum();
    assert!((cy.cost_s - run - 180.0).abs() < 1e-6, "{} against running {run} and one turnaround", cy.cost_s);
    assert!(teardrop_cycle(&s, false, LapMode::Circle).is_none(), "circle mode never turns behind First");
    assert_eq!(teardrop_cycle(&s, false, LapMode::Either), Some(cy));
}

/// Rule L6: both ways, lap 1 is a balloon lap of its own: the same stem and tail, the loop the other
/// way around, and each lap closes on itself.
#[test]
fn t5666_teardrop_lap_one_goes_the_other_way_around() {
    let s = crate::track::wasm::test_util::scenes::teardrop_tail();
    let net = &s.a.w.net;
    let cy = teardrop_cycle(&s, true, LapMode::Balloon).expect("two laps");
    let [l0, l1] = &cy.runs;
    assert!(!l1.is_empty() && closes(net, l0) && closes(net, l1), "{cy:?}");
    let on = |r: &[PathEntry], e: u32| r.iter().filter(|&&p| path_edge(p) == e).map(|&p| net.path_nodes(p)).collect::<Vec<_>>();
    for e in [s.loop_out, s.loop_back] {
        let (a, b) = (on(l0, e), on(l1, e));
        assert!(a.len() == 1 && b.len() == 1 && a[0] == (b[0].1, b[0].0), "piece {e}: lap 0 {a:?}, lap 1 {b:?}");
    }
    assert!(l1.iter().any(|&p| net.path_nodes(p).1 == s.tail_end), "lap 1 turns on the same tail");
}

/// The teardrop with its tail deleted and a crossover drawn by hand behind First (on the side its trains arrive from,
/// as `Turnback::Arrival` lies at W): First's only turn is the stub turn over it.
fn teardrop_stub() -> crate::track::wasm::test_util::scenes::TeardropTail {
    let mut s = crate::track::wasm::test_util::scenes::teardrop_tail();
    let tail = crate::track::wasm::test_util::scenes::piece_near(&s.a, 200.0, 0.0);
    assert_eq!(s.a.delete_edge(tail), 0, "{}", s.a.issue_text());
    draw_xo(&mut s.a, 900.0, 2.0, 1050.0, -2.0);
    s
}

/// With no tail, the balloon lap starts on the stub turn's wrong-way leg at First and closes onto it.
#[test]
fn t5666_teardrop_balloon_turns_by_a_stub_turn() {
    let s = teardrop_stub();
    let net = &s.a.w.net;
    let cy = teardrop_cycle(&s, false, LapMode::Balloon).expect("a balloon lap");
    let lap = &cy.runs[0];
    assert!(net.stubs_turning_at(s.first).contains(&lap[0]), "it leaves First on the stub turn's first leg: {cy:?}");
    assert!(closes(net, lap) && net.turns_back(lap[lap.len() - 1], lap[0]));
    assert_eq!(net.lap_kind(&[s.first, s.mid, s.k, s.mid, s.first], lap), LoopKind::Balloon);
}

/// Rule L6's crossover exception: the no-tail layout both ways. Lap 1 turns over the same crossover by the
/// same wrong-way leg, and goes around the loop the other way.
#[test]
fn t5666_teardrop_laps_share_their_turnback() {
    let s = teardrop_stub();
    let net = &s.a.w.net;
    let cy = teardrop_cycle(&s, true, LapMode::Balloon).expect("two laps");
    let [l0, l1] = &cy.runs;
    assert!(!l1.is_empty() && closes(net, l0) && closes(net, l1), "{cy:?}");
    assert_eq!(l0[0], l1[0], "the same wrong-way leg");
    let xo: Vec<u32> = l0.iter().map(|&p| path_edge(p)).filter(|&e| net.is_crossover_single(e)).collect();
    assert!(!xo.is_empty() && xo.iter().all(|e| l1.iter().any(|&p| path_edge(p) == *e)), "the same crossover");
    let on = |r: &[PathEntry], e: u32| r.iter().filter(|&&p| path_edge(p) == e).map(|&p| net.path_nodes(p)).collect::<Vec<_>>();
    let (a, b) = (on(l0, s.loop_out), on(l1, s.loop_out));
    assert!(a.len() == 1 && b.len() == 1 && a[0] == (b[0].1, b[0].0), "the loop the other way: {a:?}, {b:?}");
}

/// T-6021: on a 12 km teardrop stem with stops [First, Mid, First] and a crossover on Mid's arrival side,
/// `CycleInput::route` given a stored lap that goes around the loop now reverses at Mid because that is cheaper.
#[test]
fn t6021_a_rerouted_balloon_reverses_at_mid_when_quicker() {
    let mut s = crate::track::wasm::test_util::scenes::teardrop_tail_len(12_000.0);
    let stops = vec![s.first, s.mid, s.first];
    let around = {
        let cr = CycleRuns { legacy: &[],
            runs: [&stops, &[]],
            vias: [&[], &[]],
            one_way: true,
            tram: false,
            line: None,
            turn_s: TurnCosts { terminus_s: 180.0, dwell_s: 30.0 },
            exact: [&[], &[]],
            lap: LapMode::Balloon,
            no_partway: false,
        };
        s.a.w.net.route_cycle(&cr).expect("a balloon lap around the loop")
    };
    let around_lap = &around.runs[0];
    assert!(closes(&s.a.w.net, around_lap), "{around:?}");
    assert!(around_lap.iter().any(|&p| [s.loop_out, s.loop_back].contains(&path_edge(p))), "initial lap goes around the loop: {around:?}");

    draw_xo(&mut s.a, 2200.0, -2.0, 2050.0, 2.0);
    let net = &s.a.w.net;
    let id = net.line_count() as u32;
    let runs_data = crate::track::runs::autofill(net, &[vec![], vec![]], &stops, true, Some(crate::track::runs::PathHint::Stops(around_lap)));
    let d = crate::track::net::LineData {
        rows: 0, x: Default::default(), symbol: String::new(), trains: None, auto: None, name: "B".into(), colour: 0,
        stops: stops.clone(), path: around_lap.clone(), tph: [6.0, 3.0, 1.0], dwell_s: 30.0, turnaround_s: 180.0,
        cars: 0, fast: false, bus: None, ferry: None, group: 0, group_name: String::new(), group_look: Default::default(),
        outer: vec![], day: 0, one_way: true, loop_kind: LoopKind::Balloon, limit: 0, weekend: Default::default(),
        only: vec![], fare_dist: false, exact: false, runs: runs_data, vias: vec![], legacy_ends: vec![], xo_drops: vec![], back: None,
    };
    let rerouted = CycleInput::route(net, id, &d).expect("rerouted balloon lap");
    let rev_lap = &rerouted[0];
    assert!(closes(net, rev_lap), "{rerouted:?}");
    assert!(rev_lap.windows(2).any(|w| net.turns_back(w[0], w[1]) && net.path_nodes(w[0]).1 == s.mid), "rerouted lap turns at Mid: {rerouted:?}");
    assert!(!rev_lap.iter().any(|&p| [s.loop_out, s.loop_back].contains(&path_edge(p))), "rerouted lap skips the far loop");
    let inp = CycleInput::of(net, id, &d, true).expect("cycle input");
    let rev_cost = net.cycle_cost(&inp.runs(), &rerouted).unwrap();
    assert!(rev_cost < around.cost_s, "turning at Mid ({rev_cost}) beats the 12 km loop ({})", around.cost_s);
}

/// T-6021 (E10): exact loop lines (both balloon and circle) keep no partway reversals when their handed lap had none,
/// while normal lines take the cheaper reversing lap.
#[test]
fn t6021_exact_loops_keep_no_partway() {
    // 1. Exact balloon on 12 km teardrop with crossover at Mid: keeps going around the loop.
    let mut s = crate::track::wasm::test_util::scenes::teardrop_tail_len(12_000.0);
    draw_xo(&mut s.a, 2200.0, -2.0, 2050.0, 2.0);
    let net = &s.a.w.net;
    let stops = vec![s.first, s.mid, s.first];
    let around = net
        .route_cycle(&CycleRuns { legacy: &[],
            runs: [&stops, &[]],
            vias: [&[], &[]],
            one_way: true,
            tram: false,
            line: None,
            turn_s: TurnCosts { terminus_s: 180.0, dwell_s: 30.0 },
            exact: [&[], &[]],
            lap: LapMode::Balloon,
            no_partway: true,
        })
        .expect("around-the-loop balloon lap");
    let around_lap = &around.runs[0];
    assert_eq!(net.partway(&[around_lap], 1), 0);
    let mut runs_data = crate::track::runs::autofill(net, &[vec![], vec![]], &stops, true, Some(crate::track::runs::PathHint::Stops(around_lap)));
    crate::track::runs::settle_auto(net, &mut runs_data, &[around_lap.clone(), vec![]], true, false, &[]);
    for rs in &mut runs_data[0] {
        rs.pin = crate::track::runs::Pin::Pinned;
    }
    let id = net.line_count() as u32;
    let d_exact = crate::track::net::LineData {
        rows: 0, x: Default::default(), symbol: String::new(), trains: None, auto: None, name: "EB".into(), colour: 0,
        stops: stops.clone(), path: around_lap.clone(), tph: [6.0, 3.0, 1.0], dwell_s: 30.0, turnaround_s: 180.0,
        cars: 0, fast: false, bus: None, ferry: None, group: 0, group_name: String::new(), group_look: Default::default(),
        outer: vec![], day: 0, one_way: true, loop_kind: LoopKind::Balloon, limit: 0, weekend: Default::default(),
        only: vec![], fare_dist: false, exact: true, runs: runs_data, vias: vec![], legacy_ends: vec![], xo_drops: vec![], back: None,
    };
    let exact_routed = CycleInput::route(net, id, &d_exact).expect("exact balloon routes");
    assert_eq!(
        net.partway(&[&exact_routed[0]], 1),
        0,
        "exact balloon keeps going around the loop without reversing at Mid"
    );
    assert!(
        exact_routed[0].iter().any(|&p| [s.loop_out, s.loop_back].contains(&path_edge(p))),
        "exact balloon still uses the loop"
    );

    // 2. Exact circle on a single-track triangle with a long B-C arc: normal circle reverses at B and C to skip the
    //    20 km arc, while an exact circle with a 0-reversal handed lap keeps going around the ring.
    let mut w = crate::track::tests::world();
    let na = crate::track::tests::node(&mut w, 0.0, 0.0, 0);
    let nb = crate::track::tests::node(&mut w, 1000.0, 0.0, 0);
    let nc = crate::track::tests::node(&mut w, 500.0, 1000.0, 0);
    crate::track::tests::single(&mut w, na, nb, &[], 0).unwrap();
    crate::track::tests::single(&mut w, nb, nc, &[(10_000.0, 0.0), (10_000.0, 1000.0)], 0).unwrap();
    crate::track::tests::single(&mut w, nc, na, &[(-500.0, 1000.0), (-500.0, 0.0)], 0).unwrap();
    for s in [na, nb, nc] {
        crate::track::tests::station(&mut w, s, 200);
    }
    let net = &w.net;
    let cstops = vec![na, nb, nc, na];
    let ring = net
        .route_cycle(&CycleRuns { legacy: &[],
            runs: [&cstops, &[]],
            vias: [&[], &[]],
            one_way: true,
            tram: false,
            line: None,
            turn_s: TurnCosts { terminus_s: 180.0, dwell_s: 30.0 },
            exact: [&[], &[]],
            lap: LapMode::Circle,
            no_partway: true,
        })
        .expect("full circle lap around triangle");
    let ring_lap = &ring.runs[0];
    assert_eq!(net.partway(&[ring_lap], 0), 0);
    let mut cruns = crate::track::runs::autofill(net, &[vec![], vec![]], &cstops, true, Some(crate::track::runs::PathHint::Stops(ring_lap)));
    crate::track::runs::settle_auto(net, &mut cruns, &[ring_lap.clone(), vec![]], false, false, &[]);
    for rs in &mut cruns[0] {
        rs.pin = crate::track::runs::Pin::Pinned;
    }
    let cid = net.line_count() as u32;
    let mut dc = crate::track::net::LineData {
        rows: 0, x: Default::default(), symbol: String::new(), trains: None, auto: None, name: "EC".into(), colour: 0,
        stops: cstops.clone(), path: ring_lap.clone(), tph: [6.0, 3.0, 1.0], dwell_s: 30.0, turnaround_s: 180.0,
        cars: 0, fast: false, bus: None, ferry: None, group: 0, group_name: String::new(), group_look: Default::default(),
        outer: vec![], day: 0, one_way: true, loop_kind: LoopKind::Circle, limit: 0, weekend: Default::default(),
        only: vec![], fare_dist: false, exact: true, runs: cruns, vias: vec![], legacy_ends: vec![], xo_drops: vec![], back: None,
    };
    let exact_circle = CycleInput::route(net, cid, &dc).expect("exact circle routes");
    assert_eq!(
        net.partway(&[&exact_circle[0]], 0),
        0,
        "exact circle keeps going around the ring"
    );
    dc.exact = false;
    for rs in &mut dc.runs[0] {
        rs.pin = crate::track::runs::Pin::Auto;
        rs.place = None;
        rs.side = crate::track::runs::EXACT_ONLY;
    }
    let normal_circle = CycleInput::route(net, cid, &dc).expect("normal circle routes");
    assert!(
        net.partway(&[&normal_circle[0]], 0) > 0,
        "normal circle reverses partway to skip the 20 km arc"
    );
}

/// T-5672: `stand_at` is the single R24 stop test shared by `Pass::stops` and `settle_auto`, and `cycle_cost` /
/// `lap_price` price a stand-in mid stop's reversal at its `serves` station the same way the router does.
#[test]
fn t5672_stand_at_unifies_router_settle_and_cost() {
    use crate::track::runs::{settle_auto, stand_at, Pin, RunStop, Stand, EXACT_ONLY};

    // 1. Open line with Auto and Pinned stops: `stand_at` matches `Pass::stops` and `settle_auto` without moving routes.
    let (mut a, w, e) = fixture(false, Turnback::Arrival, Turnback::Arrival);
    let mid = station(&mut a, 1900.0, "M");
    let net = &a.w.net;
    let out_stops = [w, mid, e];
    let back_stops = [e, mid, w];
    let mut exact = [
        vec![RunStop::auto(w), RunStop::auto(mid), RunStop::auto(e)],
        vec![RunStop::auto(e), RunStop::auto(mid), RunStop::auto(w)],
    ];
    let route = |ex: &[Vec<RunStop>; 2]| {
        let cr = CycleRuns { legacy: &[],
            runs: [&out_stops, &back_stops],
            vias: [&[], &[]],
            one_way: false,
            tram: false,
            line: None,
            turn_s: TurnCosts { terminus_s: 180.0, dwell_s: 30.0 },
            exact: [&ex[0], &ex[1]],
            lap: LapMode::default(),
            no_partway: false,
        };
        let cy = net.route_cycle(&cr).expect("open line routes");
        assert!((net.cycle_cost(&cr, &cy.runs).unwrap() - cy.cost_s).abs() < 1e-6, "open cycle_cost matches router");
        cy
    };
    let cy = route(&exact);
    settle_auto(net, &mut exact, &cy.runs, false, false, &[]);

    // Every settled stop after index 0 matches what `stand_at` answers on the routed path.
    let mid_entry = cy.runs[0].iter().copied().find(|&p| net.path_nodes(p).1 == mid).expect("run 0 passes M");
    let expected = stand_at(net, &RunStop::auto(mid).stand(), mid_entry).expect("Auto stop stands at M");
    assert_eq!(exact[0][1].plat_key(), expected);

    // Stand-in Auto stop accepts `serves`; Pinned stop accepts only its own `node` and `side`.
    let stand_in = Stand { side: None, node: e, serves: mid, pinned: None };
    assert_eq!(stand_at(net, &stand_in, mid_entry), Some(expected));
    let wrong_side = 1 - expected.1;
    assert_eq!(stand_at(net, &Stand { side: None, node: mid, serves: mid, pinned: Some((wrong_side, None)) }, mid_entry), None);
    assert_eq!(stand_at(net, &Stand { side: None, node: e, serves: mid, pinned: Some((expected.1, expected.2)) }, mid_entry), None);
    assert_eq!(stand_at(net, &Stand { side: None, node: mid, serves: mid, pinned: Some((expected.1, expected.2)) }, mid_entry), Some(expected));

    // Pinned stop is never rewritten by `settle_auto` and routes identically when pinned to its settled platform.
    exact[0][1].pin = Pin::Pinned;
    let cy_pin = route(&exact);
    assert_eq!(cy_pin.runs, cy.runs, "pinning to the settled platform moves no route");
    assert!((cy_pin.cost_s - cy.cost_s).abs() < 1e-6);

    // 2. Stand-in mid stop reversing at `serves` (`s.mid` served by stand-in `s.k`): router and `cycle_cost`/`lap_price`
    //    agree on `TurnCosts::change_ends(true)`, and `settle_auto` settles the Auto stop onto `s.mid`.
    let mut s = crate::track::wasm::test_util::scenes::teardrop_tail_len(12_000.0);
    draw_xo(&mut s.a, 2200.0, -2.0, 2050.0, 2.0);
    let tnet = &s.a.w.net;
    let lap_stops = [s.first, s.k, s.first];
    let mut lap_exact = [
        vec![
            RunStop::auto(s.first),
            RunStop { node: s.k, side: EXACT_ONLY, place: None, pin: Pin::Auto, one: false, serves: s.mid },
            RunStop::auto(s.first),
        ],
        vec![],
    ];
    let cy_lap = {
        let cr_lap = CycleRuns { legacy: &[],
            runs: [&lap_stops, &[]],
            vias: [&[], &[]],
            one_way: true,
            tram: false,
            line: None,
            turn_s: TurnCosts { terminus_s: 180.0, dwell_s: 30.0 },
            exact: [&lap_exact[0], &[]],
            lap: LapMode::Balloon,
            no_partway: false,
        };
        let cy_lap = tnet.route_cycle(&cr_lap).expect("stand-in balloon routes");
        assert!(
            cy_lap.runs[0].windows(2).any(|w| tnet.turns_back(w[0], w[1]) && tnet.path_nodes(w[0]).1 == s.mid),
            "balloon reverses at serves (Mid): {cy_lap:?}"
        );
        let priced = tnet.cycle_cost(&cr_lap, &cy_lap.runs).unwrap();
        assert!(
            (priced - cy_lap.cost_s).abs() < 1e-6,
            "cycle_cost ({priced}) matches router ({}) when stand-in mid stop reverses at serves: {cy_lap:?}",
            cy_lap.cost_s
        );
        cy_lap
    };
    settle_auto(tnet, &mut lap_exact, &cy_lap.runs, true, false, &[]);
    assert_eq!(lap_exact[0][1].node, s.mid, "settle_auto settles stand-in onto serves (Mid)");
    assert_eq!(lap_exact[0][1].serves, s.mid);
}

/// T-6120: `quicker` ranks round trips by seconds first (0.001 s tie window), with fewer reversals only breaking a tie.
#[test]
fn t6120_quicker_prefers_seconds_then_reversals() {
    // Quicker by more than 0.001 s beats fewer reversals.
    assert!(quicker((100.0, 2), (105.0, 0)));
    assert!(!quicker((105.0, 0), (100.0, 2)));
    assert!(quicker((100.0, 1), (100.002, 0)));
    assert!(!quicker((100.002, 0), (100.0, 1)));

    // Within the 0.001 s tie window, fewer reversals win.
    assert!(quicker((100.0, 0), (100.0, 1)));
    assert!(!quicker((100.0, 1), (100.0, 0)));
    assert!(quicker((100.0005, 0), (100.0, 1)));
    assert!(!quicker((100.0, 1), (100.0005, 0)));

    // Full tie beats neither way.
    assert!(!quicker((100.0, 1), (100.0, 1)));
    assert!(!quicker((100.0, 1), (100.0005, 1)));
    assert!(!quicker((100.0005, 1), (100.0, 1)));
}

use super::*;
use crate::track::wasm::stubturn_tests::{continuous, cycle, double, draw_xo, propose, propose_with, station};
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

/// Test 9, exactly: E's drawn crossover lies `d` m behind it, and past 450 m its trains run back to it at 40 km/h, so
/// `d` sets how much dearer it is than a new crossover at E's platform. 15 s dearer, the drawn one is kept; 25 s
/// dearer, a new one is laid.
#[test]
fn t5415_tie_break_15s_25s() {
    let cycles = |d: f64| {
        let (a, w, e, _) = crate::track::wasm::wrongway_tests::behind_e(d);
        (cycle(&a, &[w, e]).expect("the drawn crossover turns E"), propose(&a, &[w, e]).expect("a cycle"))
    };
    let (s1200, far) = cycles(1200.0);
    let [c] = far.laid[..] else { panic!("one crossover turns E short of one 1.2 km back: {far:?}") };
    assert_eq!(c.place, Place::OnPart, "{c:?}");
    // (the candidate's cycle never turns at the drawn one, so its cost less the tie is the same wherever that is)
    let new_s = far.cycle.cost_s - XO_TIE_S;
    let s600 = cycles(600.0).0.cost_s;
    let per_m = (s1200.cost_s - s600) / 600.0;
    for dearer in [15.0, 25.0] {
        let d = 600.0 + (new_s + dearer - s600) / per_m;
        let (plain, best) = cycles(d);
        assert!((plain.cost_s - new_s - dearer).abs() < 0.5, "{dearer}: {d} m back costs {} against {new_s}", plain.cost_s);
        assert_eq!(best.laid.is_empty(), dearer < XO_TIE_S, "{dearer} s dearer, {d} m back: {best:?}");
        if best.laid.is_empty() {
            assert!(best.cycle.runs == plain.runs && (best.cycle.cost_s - plain.cost_s).abs() < 1e-6);
        } else {
            assert!((best.cycle.cost_s - new_s - XO_TIE_S).abs() < 1e-6, "{best:?}");
        }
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
        let runs = CycleRuns { runs: [&cw, if one_way { &[] } else { &ccw }], vias: [&[], &[]], one_way, tram: false, motion: Default::default(), line: None, turn_s: TurnCosts { terminus_s: 180.0, dwell_s: 30.0 }, exact: [&[], &[]], lap: LapMode::default(), no_partway: false, is_exact: false, view: View::Planned, own: [&[], &[]] };
        let cy = net.route_cycle(&runs).unwrap_or_else(|| panic!("one_way {one_way}: a cycle"));
        assert_eq!(cy.runs[1].is_empty(), one_way, "{cy:?}");
        for r in cy.runs.iter().filter(|r| !r.is_empty()) {
            assert!(r.windows(2).all(|x| !net.turns_back(x[0], x[1])), "one_way {one_way}: no reversal in {r:?}");
            assert!(net.moves_from(*r.last().unwrap()).any(|(q, _)| q == r[0]), "one_way {one_way}: the lap closes straight on");
        }
        let run: f64 = cy.runs.iter().flatten().map(|&p| net.entry_time(p)).sum();
        assert!((cy.cost_s - run).abs() < 1e-6, "one_way {one_way}: {} against running {run}", cy.cost_s);
    }
    // Between two stops a lap may also turn, for less running: the loop runs round where that costs at most the one dwell more
    // that a circle stands, also where it runs both ways.
    let two = [a, b, a];
    let mut near = 0;
    for terminus_s in (100..200).step_by(5).map(f64::from) {
        let turn_s = TurnCosts { terminus_s, dwell_s: 30.0 };
        let lap = |lap: LapMode, one_way: bool| {
            let c = CycleRuns { runs: [&two, if one_way { &[] } else { &two }], vias: [&[], &[]], one_way, tram: false, motion: Default::default(), line: None, turn_s, exact: [&[], &[]], lap, no_partway: false, is_exact: false, view: View::Planned, own: [&[], &[]] };
            net.route_cycle(&c).map(|c| (c.cost_s, c.runs[0].clone()))
        };
        let [circle, turning] = [LapMode::Circle, LapMode::Balloon].map(|mode| lap(mode, true).unwrap());
        let more = turning.0 - circle.0;
        near += u32::from(turn_s.dwell_s < more && more < 2.0 * turn_s.dwell_s);
        // (turning at B both ways round is one and the same lap, so such a loop has no second one)
        let both_ways = lap(LapMode::Either, false).map(|x| x.1);
        assert_eq!((lap(LapMode::Either, true).unwrap().1, both_ways), if more < turn_s.dwell_s { (turning.1, None) } else { (circle.1.clone(), Some(circle.1)) }, "turning costs {more} s more");
    }
    assert!(near > 0, "premise: a lap that turns for one to two dwells more");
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
        .route_cycle(&CycleRuns {
            runs: [&stops, &[]],
            vias: [&[], &[]],
            one_way: true,
            tram: false, motion: Default::default(),
            line: None,
            turn_s: TurnCosts { terminus_s: 180.0, dwell_s: 30.0 },
            exact: [&[], &[]],
            lap: LapMode::Balloon,
            no_partway: true,
            is_exact: true,
            view: View::Planned, own: [&[], &[]],
        })
        .expect("around-the-loop balloon lap");
    let around_lap = &around.runs[0];
    assert_eq!(net.partway(&[around_lap], 1), 0);
    let mut runs_data = crate::track::runs::autofill(net, &[vec![], vec![]], &stops, true, crate::track::runs::PathHint::Stops(around_lap));
    crate::track::runs::settle_auto(net, &mut runs_data, &[around_lap.clone(), vec![]], true, false, &Default::default());
    for rs in &mut runs_data[0] {
        rs.pin = crate::track::runs::Pin::Pinned;
    }
    let id = net.line_count() as u32;
    let d_exact = crate::track::net::LineData {
        rows: 0, x: Default::default(), symbol: String::new(), trains: None, auto: None, name: "EB".into(), colour: 0,
        stops: stops.clone(), path: around_lap.clone(), tph: [6.0, 3.0, 1.0],        cars: 0, pick: Default::default(), bus: None, ferry: None, group: 0, group_name: String::new(), group_look: Default::default(),
        outer: vec![], day: 0, one_way: true, loop_kind: LoopKind::Balloon, limit: 0, weekend: Default::default(),
        only: vec![], fare_dist: false, exact: true, circuit: crate::track::net::Circuit::new(runs_data), xo_drops: vec![], xo_taken: vec![], back: None,
    };
    let exact_routed = CycleInput::route(net, id, &d_exact, View::Planned).expect("exact balloon routes");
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
        .route_cycle(&CycleRuns {
            runs: [&cstops, &[]],
            vias: [&[], &[]],
            one_way: true,
            tram: false, motion: Default::default(),
            line: None,
            turn_s: TurnCosts { terminus_s: 180.0, dwell_s: 30.0 },
            exact: [&[], &[]],
            lap: LapMode::Circle,
            no_partway: true,
            is_exact: true,
            view: View::Planned, own: [&[], &[]],
        })
        .expect("full circle lap around triangle");
    let ring_lap = &ring.runs[0];
    assert_eq!(net.partway(&[ring_lap], 0), 0);
    let mut cruns = crate::track::runs::autofill(net, &[vec![], vec![]], &cstops, true, crate::track::runs::PathHint::Stops(ring_lap));
    crate::track::runs::settle_auto(net, &mut cruns, &[ring_lap.clone(), vec![]], false, false, &Default::default());
    for rs in &mut cruns[0] {
        rs.pin = crate::track::runs::Pin::Pinned;
    }
    let cid = net.line_count() as u32;
    let mut dc = crate::track::net::LineData {
        rows: 0, x: Default::default(), symbol: String::new(), trains: None, auto: None, name: "EC".into(), colour: 0,
        stops: cstops.clone(), path: ring_lap.clone(), tph: [6.0, 3.0, 1.0],        cars: 0, pick: Default::default(), bus: None, ferry: None, group: 0, group_name: String::new(), group_look: Default::default(),
        outer: vec![], day: 0, one_way: true, loop_kind: LoopKind::Circle, limit: 0, weekend: Default::default(),
        only: vec![], fare_dist: false, exact: true, circuit: crate::track::net::Circuit::new(cruns), xo_drops: vec![], xo_taken: vec![], back: None,
    };
    let exact_circle = CycleInput::route(net, cid, &dc, View::Planned).expect("exact circle routes");
    assert_eq!(
        net.partway(&[&exact_circle[0]], 0),
        0,
        "exact circle keeps going around the ring"
    );
    dc.exact = false;
    dc.circuit.update_runs(net, |runs| for rs in &mut runs[0] {
        rs.pin = crate::track::runs::Pin::Auto;
        rs.place = None;
        rs.side = crate::track::runs::EXACT_ONLY;
    });
    let normal_circle = CycleInput::route(net, cid, &dc, View::Planned).expect("normal circle routes");
    assert!(
        net.partway(&[&normal_circle[0]], 0) > 0,
        "normal circle reverses partway to skip the 20 km arc"
    );
}

#[test]
fn t7199_last_stop_stays_in_bounds_on_loops_and_open_lines() {
    let (w, n, _) = crate::track::tests::single_triangle();
    let net = &w.net;
    let turn_s = TurnCosts { terminus_s: 180.0, dwell_s: 30.0 };

    let loop_stops = [n[0], n[1], n[2], n[0]];
    let loop_cr = CycleRuns {
        runs: [&loop_stops, &[]],
        vias: [&[], &[]],
        one_way: true,
        tram: false, motion: Default::default(),
        line: None,
        turn_s,
        exact: [&[], &[]],
        lap: LapMode::Circle,
        no_partway: false,
        is_exact: false,
        view: View::Planned, own: [&[], &[]],
    };
    HopBounds::with(net, |bounds| {
        let pass = Pass::new(net, &loop_cr, CYCLE_SETTLE_MAX, 0.0, true, false, true, &[], &[], bounds)
            .expect("loop pass");
        for served in 0..=pass.layers.len() {
            let (run, stop, next, turn) = pass.last_stop(served);
            assert_eq!(run, 0, "loop served={served}");
            assert!(stop < loop_stops.len() && next < loop_stops.len(), "loop served={served}: ({run}, {stop}, {next}, {turn})");
            assert!(!turn, "loop never sets turn (served={served})");
        }
        assert_eq!(pass.last_stop(pass.layers.len()), (0, 0, 1, false));
    });

    let open_r0 = [n[0], n[1], n[2]];
    let open_r1 = [n[2], n[1], n[0]];
    let open_cr = CycleRuns {
        runs: [&open_r0, &open_r1],
        vias: [&[], &[]],
        one_way: false,
        tram: false, motion: Default::default(),
        line: None,
        turn_s,
        exact: [&[], &[]],
        lap: LapMode::Either,
        no_partway: false,
        is_exact: false,
        view: View::Planned, own: [&[], &[]],
    };
    HopBounds::with(net, |bounds| {
        let pass = Pass::new(net, &open_cr, CYCLE_SETTLE_MAX, 0.0, true, false, false, &[], &[], bounds)
            .expect("open pass");
        for served in 0..=pass.layers.len() {
            let (run, stop, next, turn) = pass.last_stop(served);
            assert!(run < 2 && stop < open_cr.runs[run].len() && next < open_cr.runs[run].len(),
                "open served={served}: ({run}, {stop}, {next}, {turn})");
            if turn {
                assert_eq!(next, stop, "open turn sets next == stop (served={served})");
            }
        }
        assert_eq!(pass.last_stop(pass.k0 + 1), (1, 0, 0, true));
        assert_eq!(pass.last_stop(pass.layers.len()), (1, open_r1.len() - 1, open_r1.len() - 1, true));
    });
}

/// Where no round trip closes, the search is told so early; where a train only gets to its stop's platform by an odd way,
/// the trip stands however early it asks.
#[test]
fn t7618_no_way_is_proved() {
    let asked = |at: usize, f: &dyn Fn() -> Option<f64>| {
        let was = ASK_AT.replace(at);
        Network::take_search_counts();
        let found = f();
        ASK_AT.set(was);
        (found, Network::take_search_counts().0)
    };
    let (a, w, e) = fixture(false, Turnback::None, Turnback::None);
    let joined = || cycle(&a, &[w, e]).map(|c| c.cost_s);
    let ((early, few), (late, many)) = (asked(1, &joined), asked(usize::MAX, &joined));
    assert_eq!((early, late), (None, None), "one-way tracks and nowhere to turn");
    assert!(few < many, "{few} states with the test, {many} without");

    // One platform at `x`, on the track at `y`.
    let one_platform = |a: &mut TrackApi, x: f64, y: f64, name: &str| {
        a.set_station_one(&[x, y]);
        let s = station(a, x, name);
        a.set_station_one(&[]);
        s
    };
    for y in [-2.0, 2.0] {
        // Trains of one way pass M, turn and come back to stop at it. None can turn at E's end as it is drawn.
        let (mut a, w, e) = fixture(false, Turnback::Arrival, Turnback::None);
        let m = one_platform(&mut a, 2000.0, y, "M");
        // Trains cross in behind the platform of an end stop that has none on the track they come by.
        let mut b = double(4000.0, false);
        let ends = [station(&mut b, 800.0, "W"), one_platform(&mut b, 3000.0, y, "E")];
        // Trains turn at both ends and leave them against the track's way.
        let (c, w2, e2) = fixture(false, Turnback::Arrival, Turnback::Arrival);
        for (what, a, stops) in [("a pass and return", &a, &[w, m, e][..]), ("a platform on one track", &b, &ends[..]), ("a turn against the way", &c, &[w2, e2])] {
            let trip = || propose(a, stops).map(|p| p.cycle.cost_s);
            let (early, late) = (asked(1, &trip).0, asked(usize::MAX, &trip).0);
            assert!(late.is_some() && early == late, "{what}, platform at {y}: {early:?} asked early, {late:?} never asked");
        }
    }

    // A shift-click lays nothing where a train turns at a bare track end partway, but may on a run's first stretch,
    // which uses the turnaround the run's end stood. With the crossovers by the stops ruled out one after another, trains
    // leave P to turn at the end of the track.
    let mut a = double(4000.0, false);
    let q = one_platform(&mut a, 1000.0, 2.0, "Q");
    let p = one_platform(&mut a, 2000.0, -2.0, "P");
    let mut shift = Candidates { not_partway: true, ..Candidates::default() };
    let trip = |shift: &Candidates| propose_with(&a, &[p, q], &[q, p], shift.clone());
    let out_m = |x: &Proposal| x.cycle.runs[0].iter().map(|&e| a.w.net.entry_len(e)).sum::<f64>();
    let was = ASK_AT.replace(usize::MAX);
    for _ in 0..20 {
        let near = trip(&shift).filter(|x| out_m(x) < 4500.0);
        shift.disabled.extend(near.into_iter().flat_map(|x| x.laid));
    }
    ASK_AT.set(was);
    let first_run = || trip(&shift).map(|x| out_m(&x));
    let (early, late) = (asked(1, &first_run).0, asked(usize::MAX, &first_run).0);
    assert!(late.is_some_and(|m| m > 4500.0), "premise: out to the end of the track and back past P, {late:?} m");
    assert_eq!(early, late, "a shift-click's turn on the first stretch");
}

#[test]
fn t8418_hour_detour_between_stops() {
    use crate::track::compile::WAY_AB;
    use crate::track::tests::{edge_with, node, piece_data, single, station, world};
    use crate::track::tracks::Join;
    use crate::track::wasm::test_util::lay_piece;
    let ring = |shortcut: Option<(Tracks, TrackKind, bool)>| {
        let mut w = world();
        let mut long = 0;
        let around = [0.0, -500.0, -1000.0, -1500.0, 3500.0, 3000.0, 2500.0, 2000.0].map(|x| node(&mut w, x, 0.0, 0));
        for (i, p) in around.windows(2).enumerate() {
            let bends: &[(f64, f64)] = if i == 3 { &[(-4000.0, 0.0), (-4000.0, 120000.0), (6000.0, 120000.0), (6000.0, 0.0)] } else { &[] };
            let piece = single(&mut w, p[0], p[1], bends, 0).unwrap();
            if i == 3 { long = piece; }
        }
        let (a, b) = (around[0], around[7]);
        station(&mut w, a, 200);
        station(&mut w, b, 200);
        if let Some((tracks, kind, built)) = shortcut {
            // Rail and tram track can meet only away from station platforms.
            let (a, b) = if kind == TrackKind::Tram {
                let left = node(&mut w, 500.0, 0.0, 0);
                let right = node(&mut w, 1500.0, 0.0, 0);
                single(&mut w, a, left, &[], 0).unwrap();
                single(&mut w, right, b, &[], 0).unwrap();
                (left, right)
            } else {
                (a, b)
            };
            let id = w.net.alloc_edge();
            let mut data = piece_data(a, b, &[], tracks, built);
            data.kind = kind;
            w.apply(lay_piece(&w.net, id, data)).unwrap();
        }
        (w, a, b, long)
    };
    let search = |(w, a, b, long): &(crate::track::world::TrackWorld, u32, u32, u32), view: View, cap: usize, via: bool| {
        let (net, out, back) = (&w.net, [*a, *b], [*b, *a]);
        let waypoint = [(0, (*long, 0, 500_000))];
        Network::take_search_counts();
        let c = CycleRuns {
            runs: [&out, &back], vias: [&[], if via { &waypoint } else { &[] }], one_way: false, tram: false, motion: Default::default(), line: None, turn_s: TurnCosts { terminus_s: 180.0, dwell_s: 30.0 },
            exact: [&[], &[]], lap: LapMode::Either, no_partway: false, is_exact: false, view, own: [&[], &[]],
        };
        let found = net.route_cycle_in(&c, None, cap, f64::INFINITY).map(|p| p.cycle);
        let (_, stopped, _, labels) = Network::take_search_counts();
        let mut left = cap;
        (found, stopped, labels, net.route_reach(&c, &mut left))
    };
    let route = |r, view, cap| {
        let (found, stopped, labels, _) = search(r, view, cap, false);
        (found.map(|c| c.past), stopped, labels)
    };
    let all_built = ring(None);
    let drawn = ring(Some((Tracks::new(1), TrackKind::Regular, false)));
    let quickest = View { built_only: false, ..View::AsBuilt };
    let (found, _, labels) = route(&drawn, quickest, CYCLE_SETTLE_MAX);
    assert_eq!(found, Some(false), "the drawn way is a cycle");
    let cap = labels + 1;
    assert_eq!(route(&all_built, View::AsBuilt, CYCLE_SETTLE_MAX).0, Some(false), "so is the way around");
    let (found, stopped, _) = route(&all_built, View::AsBuilt, cap);
    assert_eq!((found, stopped), (None, 1), "all built: no way within the limit");
    let (found, stopped, _) = route(&drawn, View::AsBuilt, cap);
    assert_eq!((found, stopped), (Some(true), 1), "blueprint met: a second search, and the line waits");

    let built = |r: &_, via| search(r, View::AsBuilt, CYCLE_SETTLE_MAX, via).0;
    let tram = ring(Some((Tracks::new(1), TrackKind::Tram, true)));
    for r in [&drawn, &tram] {
        let cycle = built(r, false).unwrap();
        assert!(!cycle.past);
        assert!(cycle.runs.iter().all(|run| run.iter().any(|&p| path_edge(p) == r.3)));
    }
    let both = ring(Some((Tracks::new(1), TrackKind::Regular, true)));
    assert!(built(&both, false).unwrap().runs.iter().all(|run| run.len() == 1));
    let one = ring(Some((Tracks::single(WAY_AB, [Join::Auto; 2]), TrackKind::Regular, true)));
    assert!(built(&one, false).is_none());
    assert!(built(&one, true).unwrap().runs[1].iter().any(|&p| path_edge(p) == one.3));

    // With the long side in one piece, the departure label already holds the whole detour.
    let speed = TrackKind::Regular.v_cap();
    let width = 80.0 * 60.0 * speed;
    let oval = |height: f64| {
        let mut w = world();
        let [a, b, c] = [0.0, width / 2.0, width].map(|x| node(&mut w, x, 0.0, 0));
        for (from, to) in [(a, b), (b, c)] {
            edge_with(&mut w, from, to, &[], 0, Tracks::single(WAY_AB, [Join::Auto; 2]), true).unwrap();
        }
        let bends = [(width + 4000.0, 0.0), (width + 4000.0, height), (-4000.0, height), (-4000.0, 0.0)];
        let long = single(&mut w, c, a, &bends, 0).unwrap();
        for n in [a, b, c] {
            station(&mut w, n, 200);
        }
        ((w, a, c, long), b)
    };
    // Changing the two vertical straights leaves the four curves and their speeds alone.
    let height = 120_000.0;
    let ((w, _, _, long), _) = oval(height);
    let height_for = |seconds: f64| height + (seconds - w.net.edge_time[long as usize]) * speed / 2.0;
    for extra in [-60.0, 60.0] {
        let (mut r, _) = oval(height_for(width / speed + HOP_LATE_S + extra));
        let detour = r.0.net.edge_time[r.3 as usize] - width / speed;
        assert!((detour - HOP_LATE_S - extra).abs() < 20.0, "detour {detour}s, offset {extra}s");
        for run in [1, 0] {
            for ask in [1, usize::MAX] {
                let was = ASK_AT.replace(ask);
                let (found, _, _, reach) = search(&r, View::AsBuilt, CYCLE_SETTLE_MAX, false);
                ASK_AT.set(was);
                assert_eq!(found.is_some(), extra < 0.0, "from {}, extra {extra}, ask {ask}", r.1);
                if extra > 0.0 {
                    assert_eq!(reach, Some(Reach::Fails { run, stop: 0, next: 1, turn: false, late: true }));
                }
            }
            std::mem::swap(&mut r.1, &mut r.2);
        }
    }
    let ((w, a, c, long), b) = oval(height_for(3.0 * 3600.0));
    let lap = CycleRuns {
        runs: [&[a, b, c, a], &[]], vias: [&[], &[]], one_way: true, tram: false, motion: Default::default(), line: None,
        turn_s: TurnCosts { terminus_s: 180.0, dwell_s: 30.0 }, exact: [&[], &[]], lap: LapMode::Circle,
        no_partway: false, is_exact: false, view: View::AsBuilt, own: [&[], &[]],
    };
    assert!(w.net.route_cycle(&lap).unwrap().runs[0].iter().any(|&p| path_edge(p) == long));

    // East's north platform runs west only. A train from West can arrive on the south track alone.
    let (api, west, east) = fixture(false, Turnback::Arrival, Turnback::None);
    let net = &api.w.net;
    let edge = crate::track::wasm::test_util::edge_at(&api, 3000.0);
    let north = net.edge_recs[edge as usize].recs()[0].key;
    let pinned = [RunStop::auto(west), RunStop::pinned(east, 0, Some(north))];
    let trip = CycleRuns {
        runs: [&[west, east], &[east, west]], exact: [&pinned, &[]], one_way: false, is_exact: true, lap: LapMode::Either,
        ..lap
    };
    HopBounds::with(net, |bounds| {
        let pass = Pass::new(net, &trip, CYCLE_SETTLE_MAX, 0.0, true, false, false, &[], &[], bounds).unwrap();
        let arrivals = pass.into_node(east);
        assert!(arrivals.iter().any(|&p| stand_at(net, &RunStop::auto(east).stand(), p).is_some()));
        assert!(arrivals.iter().all(|&p| pass.stops(p, pass.layers[pass.k0]).is_none()));
    });
    for ask in [1, usize::MAX] {
        let was = ASK_AT.replace(ask);
        let mut left = CYCLE_SETTLE_MAX;
        let reach = net.route_reach(&trip, &mut left);
        ASK_AT.set(was);
        assert_eq!(reach, Some(Reach::Fails { run: 0, stop: 0, next: 1, turn: false, late: false }), "ask {ask}");
    }
}

//! T-5426 (notes/T-5424-T-5426.md section 3): balloon-loop lines whose run ends cannot turn a train, lending their
//! turnaround to a turn point next to them: the Tallinn tram loop and Heathrow T4.

use super::*;
use super::stubturn_tests::{api, continuous, cycle, propose, propose_back};
use crate::track::net::{Cycle, Network, PathEntry, RoutedBack, StopRules};
use crate::track::tests::{edge, node, single, station as node_station, world};

fn oval_line(closed: bool) -> (TrackApi, u32, [u32; 3]) {
    use super::test_util::{auto_off, scenes};
    let scenes::DoubleRing { mut a, st_a: first, st_c: third, .. } = scenes::double_ring();
    auto_off(&mut a);
    let e = scenes::piece_near(&a, -300.0, 1500.0);
    assert_eq!(a.add_station_as(3, e, -300.0, 1500.0, 120, "Second".into(), scenes::TEMPLATE_SIDE, 2, -300.0, 1500.0), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let second = scenes::station_named(&a, "Second");
    let l = a.new_line_id();
    let lap = [first, second, third, first];
    let stops = if closed { &lap[..] } else { &lap[..2] };
    assert_eq!(a.set_line_with_trains(l, stops, 4, 2, 2, 30.0, 180.0, 0, 0, "Oval".into()), 0, "{}", a.issues());
    if closed {
        assert_eq!(a.set_line_one_way(l, true), 0, "{}", a.issues());
    } else {
        assert_eq!(a.set_line_exact(l, true), 0, "{}", a.issues());
        assert_eq!(super::tests::exact_tests::set_exact_runs(&mut a, l, stops, &lap[1..]), 0, "{}", a.issues());
    }
    a.settle_owed();
    (a, l, [first, second, third])
}

#[test]
fn t6537_open_oval_runs_one_lap() {
    use crate::track::capacity::ResKind;
    let (a, l, [first, second, _]) = oval_line(false);
    let ls = &a.w.svc.lines[l as usize];
    assert!(ls.running && !ls.is_loop() && ls.asymmetric);
    assert_eq!(ls.carries_on, [true, true]);
    assert_eq!(a.line_dwell_split(l), [90.0, 0.0]);
    assert_eq!(a.lines_info()[24], 90.0);
    let [out, back] = &ls.runs;
    assert!(out.len < back.len);
    let moving = out.prof[0].duration + back.prof[0].duration - 30.0;
    assert!((ls.round_trip[0] - moving - 90.0).abs() < 1e-6);
    let cap = &a.w.svc.cap;
    assert!(cap.res.iter().all(|res| res.kind != ResKind::Terminus));
    for n in [first, second] {
        assert!(cap.res.iter().any(|res| res.kind == ResKind::Platform && res.node == n));
    }
    let (circle, c, _) = oval_line(true);
    let metres = circle.w.svc.lines[c as usize].runs[0].len;
    assert!((ls.lap_m() - metres).abs() < 1e-6);
    let per_trip = |api: &TrackApi| api.running_cost(0) / api.lines_info()[5];
    assert!(per_trip(&a) > 0.0);
    assert!((per_trip(&a) - per_trip(&circle)).abs() < 1e-9);
    assert!((per_trip(&a) / ls.lap_m() - per_trip(&circle) / metres).abs() < 1e-12);
}

#[test]
fn t6537_turn_again_and_undo() {
    let (mut a, l, [first, second, _]) = oval_line(false);
    a.set_auto_crossovers(true);
    a.auto_turnbacks = true;
    assert_eq!(a.set_line_with_trains(l, &[first, second], 4, 2, 2, 30.0, 180.0, 0, 0, "Oval".into()), 0, "{}", a.issues());
    a.settle_owed();
    let stands = |a: &TrackApi| a.w.svc.lines[l as usize].close_stands(&a.w.net, l);
    assert_eq!(stands(&a), [180.0, 180.0]);
    assert_eq!(a.undo(), 0, "{}", a.issues());
    a.settle_owed();
    assert_eq!(stands(&a), [30.0, 30.0]);
}

#[test]
fn t6537_only_the_tail_uses_a_turnaround() {
    let mut s = super::test_util::scenes::teardrop_tail();
    super::test_util::auto_off(&mut s.a);
    let l = s.a.new_line_id();
    assert_eq!(s.a.set_line_with_trains(l, &[s.first, s.mid], 4, 2, 2, 30.0, 180.0, 0, 0, "Tail".into()), 0, "{}", s.a.issues());
    let ls = &s.a.w.svc.lines[l as usize];
    assert_eq!(ls.close_stands(&s.a.w.net, l), [30.0, 180.0]);
    let plain = super::test_util::scenes::double_line();
    assert_eq!(plain.a.w.svc.lines[plain.line as usize].carries_on, [false; 2]);
}

/// Tallinn (section 3.0): a double from J (0, 0) east to a track end at `end_x`, through Suur-Paala at `s_x` where
/// given, one way each track (right-hand: the south one eastbound) unless `two_way`; at J a one-way single loop leaves
/// the westbound track and comes back onto the eastbound one through Peterburi tee P and Punane Pu. The api, and P,
/// Pu, Suur-Paala (`u32::MAX` where none) and the track end.
pub(crate) fn tallinn(two_way: bool, s_x: Option<f64>, end_x: f64) -> (TrackApi, [u32; 4]) {
    let mut w = world();
    let j = node(&mut w, 0.0, 0.0, 0);
    let (p, pu, end) = (node(&mut w, -600.0, 300.0, 0), node(&mut w, -600.0, -300.0, 0), node(&mut w, end_x, 0.0, 0));
    let (s, trunk) = match s_x {
        Some(x) => {
            let s = node(&mut w, x, 0.0, 0);
            (s, vec![edge(&mut w, j, s, &[], 0).unwrap(), edge(&mut w, s, end, &[], 0).unwrap()])
        }
        None => (u32::MAX, vec![edge(&mut w, j, end, &[], 0).unwrap()]),
    };
    // each loop piece leaves along J's / its tee's axis (`NodeHeading`)
    let lp = [
        single(&mut w, j, p, &[(-100.0, 0.0)], 0).unwrap(),
        single(&mut w, p, pu, &[(-1100.0, 600.0), (-2000.0, 600.0), (-2000.0, -600.0), (-1100.0, -600.0)], 0).unwrap(),
        single(&mut w, pu, j, &[(-100.0, 0.0)], 0).unwrap(),
    ];
    for n in [p, pu].into_iter().chain(s_x.map(|_| s)) {
        node_station(&mut w, n, 200);
    }
    let mut a = api();
    a.w = w;
    for &e in &lp {
        assert_eq!(a.set_edge_oneway(e, 1), 0, "{}", a.issues());
    }
    if two_way {
        for &e in &trunk {
            assert_eq!(a.set_tracks_way(&[e, e], &[0, 1], &[3, 3]), 0, "{}", a.issues());
        }
    }
    (a, [p, pu, s, end])
}

/// Heathrow T4 (section 3.0): a double from a track end at -1000 through Hatton Cross HC (0), J1 (1000), J2 (2500) and
/// Terminals 2 & 3 T23 (3000) to a track end at 6000, one way each track; a one-way single loop leaves the eastbound
/// track at J1 and comes back onto it at J2 through T4. The api, and HC, T4, T23. Without `hc_station` HC is a plain
/// node and the trunk west of J1 is a bare track end.
fn heathrow_with(hc_station: bool) -> (TrackApi, [u32; 3]) {
    let mut w = world();
    let xs = [-1000.0, 0.0, 1000.0, 2500.0, 3000.0, 6000.0];
    let n: Vec<u32> = xs.iter().map(|&x| node(&mut w, x, 0.0, 0)).collect();
    for k in 0..n.len() - 1 {
        edge(&mut w, n[k], n[k + 1], &[], 0).unwrap();
    }
    let t4 = node(&mut w, 1600.0, -300.0, 0);
    let lp = [
        single(&mut w, n[2], t4, &[(1100.0, 0.0)], 0).unwrap(),
        single(&mut w, t4, n[3], &[(2100.0, -600.0), (2400.0, 0.0)], 0).unwrap(),
    ];
    for s in [n[1], t4, n[4]].into_iter().filter(|&s| hc_station || s != n[1]) {
        node_station(&mut w, s, 200);
    }
    let mut a = api();
    a.w = w;
    for &e in &lp {
        assert_eq!(a.set_edge_oneway(e, 1), 0, "{}", a.issues());
    }
    (a, [n[1], t4, n[4]])
}

pub(crate) fn heathrow() -> (TrackApi, [u32; 3]) {
    heathrow_with(true)
}

/// Each reversal of cycle `cy` (closing back onto its first entry too): the node it turns at.
pub(crate) fn cycle_turns(net: &Network, cy: &Cycle) -> Vec<u32> {
    let all: Vec<PathEntry> = cy.runs.iter().flatten().copied().collect();
    (0..all.len()).filter(|&i| net.turns_back(all[i], all[(i + 1) % all.len()])).map(|i| net.path_nodes(all[i]).1).collect()
}

/// Tallinn: `[P, Pu]` on a one-way trunk has no way back on existing track; with candidates one crossover is laid and
/// the only reversal is at Suur-Paala, where the loop's turnless ends lend theirs.
#[test]
fn t5426_tallinn_balloon_first_two_stops() {
    let (a, [p, pu, s, end]) = tallinn(false, Some(1500.0), 5000.0);
    let net = &a.w.net;
    assert!(net.turnless(p) && net.turnless(pu) && !net.turnless(s) && net.turn_end(end));
    assert!(cycle(&a, &[p, pu]).is_none(), "no crossover drawn: no way back");
    let cy = propose(&a, &[p, pu]).expect("a candidate at Suur-Paala");
    assert_eq!(cy.laid.len(), 1);
    assert_eq!(cycle_turns(net, &cy.cycle), [s]);
    assert!(continuous(net, &cy.cycle, &cy.laid));
}

/// Tallinn with a two-way trunk: Suur-Paala's own turnback serves the loop (`match_lent`'s case), nothing laid.
#[test]
fn t5426_tallinn_two_way_trunk_lent_turn() {
    let (a, [p, pu, s, _]) = tallinn(true, Some(1500.0), 5000.0);
    let net = &a.w.net;
    let cy = cycle(&a, &[p, pu]).expect("lent turn at Suur-Paala");
    assert_eq!(cycle_turns(net, &cy), [s]);
    assert!(continuous(net, &cy, &[]));
}

/// A one-way trunk with no station before its track end: the candidate is laid, the cycle turns at the end.
#[test]
fn t5426_tallinn_dead_end_trunk() {
    let (a, [p, pu, _, end]) = tallinn(false, None, 1000.0);
    assert!(cycle(&a, &[p, pu]).is_none());
    let cy = propose(&a, &[p, pu]).expect("a candidate on the dead-end trunk");
    assert_eq!(cy.laid.len(), 1);
    assert!(a.w.net.turn_end(end));
}

/// Heathrow T4: `[T4, T23]` needs two laid crossovers and turns at T23 and Hatton Cross; with HC in the line there is
/// a way too, T4 served eastbound only (stops that can turn need no lending).
#[test]
fn t5426_heathrow_t4() {
    let (a, [hc, t4, t23]) = heathrow();
    let net = &a.w.net;
    assert!(net.turnless(t4) && !net.turnless(hc) && !net.turnless(t23));
    assert!(cycle(&a, &[t4, t23]).is_none());
    let cy = propose(&a, &[t4, t23]).expect("two laid crossovers");
    assert_eq!(cy.laid.len(), 2);
    assert_eq!(cycle_turns(net, &cy.cycle), [t23, hc]);
    assert!(continuous(net, &cy.cycle, &cy.laid));
    // (a line drops a one-way stop from the run that cannot serve it, `CycleInput::of`)
    assert!(propose(&a, &[hc, t4, t23]).is_none(), "T4 is never served westbound");
    let cy = propose_back(&a, &[hc, t4, t23], &[t23, hc]).expect("HC and T23 turn at their stops");
    assert_eq!(cycle_turns(net, &cy.cycle), [t23, hc]);
    assert!(continuous(net, &cy.cycle, &cy.laid));
}

/// Section 3.4 / 3.6: run 1 of `[T4, T23]` reverses at HC, no stop of it: matched only while T4 cannot turn a train and
/// so lends HC its turnaround. With T4's loop two-way, the same path is refused.
#[test]
fn t5426_lent_reversal_only_from_turnless_end() {
    let (mut a, [hc, t4, t23]) = heathrow();
    let cy = propose(&a, &[t4, t23]).expect("two laid crossovers");
    let back = &cy.cycle.runs[1];
    let matched = |a: &TrackApi| {
        let net = &a.w.net;
        let sn = net.stop_nodes_for(back, &[t23, t4]);
        net.match_run(&sn.nodes, &[t23, t4], &net.stop_turns(&sn, back), StopRules::NONE, back)
    };
    let reversals: Vec<u32> = a.w.net.path_reversals(back).into_iter().map(|k| a.w.net.path_nodes(back[k - 1]).1).collect();
    assert_eq!(reversals, [hc], "one reversal off the stops, at HC");
    let (at, stopped) = matched(&a).expect("T4 lends HC its turnaround");
    assert!(stopped.iter().all(|&s| s) && at[0] < at[1]);
    let loop_pieces: Vec<u32> = (0..a.w.net.edge_count() as u32).filter(|&e| a.w.net.edge_ok(e) && [a.w.net.edge_a[e as usize], a.w.net.edge_b[e as usize]].contains(&t4)).collect();
    for e in loop_pieces {
        assert_eq!(a.set_edge_oneway(e, 3), 0, "{}", a.issues());
    }
    assert!(!a.w.net.turnless(t4));
    assert!(matched(&a).is_none(), "neither end lends: a reversal off the stops is refused");
}

/// Heathrow without a Hatton Cross station: the trunk west of J1 ends bare, and run 1 (which reversed at T23, so is not
/// fresh) turns there on T4's lent turnaround: two candidates are laid and the turn is free.
#[test]
fn t5426_heathrow_bare_west_end_lent_turn() {
    let (a, [hc, t4, t23]) = heathrow_with(false);
    let net = &a.w.net;
    assert!(net.turnless(t4) && !net.is_station(hc));
    assert!(cycle(&a, &[t4, t23]).is_none(), "one-way trunk: no way back without crossovers");
    let cy = propose(&a, &[t4, t23]).expect("lent turn at the west end");
    assert_eq!(cy.laid.len(), 2);
    let turns = cycle_turns(net, &cy.cycle);
    assert_eq!(turns.len(), 2);
    assert_eq!(turns[0], t23);
    assert!(net.turn_end(turns[1]));
    assert!(continuous(net, &cy.cycle, &cy.laid));
}

/// Section 3.6 / 3.7: the line `[P, Pu]` on Tallinn with a two-way trunk is made whole, and kept on the cycle's return
/// (one reversal, lent at Suur-Paala) its check, one-track rules included, still passes.
#[test]
fn t5426_tallinn_line_runs() {
    let (mut a, [p, pu, s, _]) = tallinn(true, Some(1500.0), 5000.0);
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &[p, pu], 4, 2, 0, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
    assert!(!a.line_broken(l) && a.w.net.check_line(l).is_ok(), "{:?}", a.w.net.check_line(l));
    let cy = cycle(&a, &[p, pu]).expect("lent turn at Suur-Paala");
    assert_eq!(a.w.net.line_path(l), &cy.runs[0][..], "run 0 round the loop");
    let back = RoutedBack { stops: vec![pu, p], path: cy.runs[1].clone() };
    let mut d = a.w.net.line_data(l).unwrap();
    d.back = Some(back);
    a.w.apply(Op::Line { id: l, data: Some(d) }).unwrap();
    let net = &a.w.net;
    let kept = net.back_path(l).expect("the kept return");
    assert_eq!(net.path_reversals(&kept).into_iter().map(|k| net.path_nodes(kept[k - 1]).1).collect::<Vec<_>>(), [s]);
    assert!(net.check_line(l).is_ok(), "{:?}", net.check_line(l));
}

/// T-5695: a run end's turnaround (tail turn on `teardrop_tail`, or lent turn at Suur-Paala on `tallinn`) is
/// counted once across service stands, capacity termini, dwell split, `turn_count` and `cycle_cost`.
#[test]
fn t5695_run_end_turnaround_counted_once() {
    use crate::track::capacity::ResKind;
    use crate::track::net::{CycleInput, CycleRuns, LapMode, LineData, LoopKind, TurnCosts};
    // 1. Balloon turning on the tail behind First (`teardrop_tail`): one turnaround, not two.
    let s = super::test_util::scenes::teardrop_tail();
    let mut a = s.a;
    let id = a.w.net.alloc_line();
    let stops = vec![s.first, s.mid, s.k, s.mid, s.first];
    let cr = CycleRuns { legacy: &[],
        runs: [&stops, &[]],
        vias: [&[], &[]],
        one_way: true,
        tram: false,
        line: Some(id),
        turn_s: TurnCosts { terminus_s: 180.0, dwell_s: 30.0 },
        exact: [&[], &[]],
        lap: LapMode::Balloon,
        no_partway: false,
    };
    let cy = a.w.net.route_cycle(&cr).expect("tail-turning balloon lap");
    let lap = cy.runs[0].clone();
    let runs_data = crate::track::runs::autofill(&a.w.net, &[vec![], vec![]], &stops, true, Some(crate::track::runs::PathHint::Stops(&lap)));
    let mut d = LineData { rows: 0, x: Default::default(), symbol: String::new(), trains: None, auto: None, name: "B".into(), colour: 0, stops: stops.clone(), path: lap.clone(), tph: [6.0, 3.0, 1.0], dwell_s: 30.0, turnaround_s: 180.0, cars: 0, fast: false, bus: None, ferry: None, group: 0, group_name: String::new(), group_look: Default::default(), outer: vec![], day: 0, one_way: true, loop_kind: LoopKind::Balloon, limit: 0, weekend: Default::default(), only: vec![], fare_dist: false, exact: false, runs: runs_data, vias: vec![], legacy_ends: vec![], xo_drops: vec![], back: None };
    a.w.net.set_line(id, Some(d.clone())).unwrap();
    a.w.reload();
    assert_eq!(a.w.net.end_turns(&stops, &lap, LoopKind::Balloon, lap.last().copied()).len(), 1);
    assert_eq!(a.w.net.turn_count(id, &stops, &lap), 1, "tail turn counted once");
    let split = a.line_dwell_split(id);
    assert!((split[1] - 180.0).abs() < 1e-6, "one turnaround in dwell split: {split:?}");
    let terms: Vec<u32> = (0..a.w.svc.cap.res.len())
        .filter(|&r| a.w.svc.cap.res[r].kind == ResKind::Terminus && a.w.svc.cap.users_of(r).iter().any(|u| u.owner && u.line == id))
        .map(|r| a.w.svc.cap.res[r].node)
        .collect();
    assert_eq!(terms, vec![s.first], "one terminus at First, none at tail_end");
    assert!(a.turn_limits().is_empty(), "tail turn is not a partway turn limit");
    let rt_180 = a.w.svc.lines[id as usize].round_trip[0];
    let inp = CycleInput::line(&a.w.net, id).expect("cycle input");
    assert!((a.w.net.cycle_cost(&inp.runs(), &cy.runs).unwrap() - cy.cost_s).abs() < 1e-6);
    // Raising turnaround_s by 120 s lengthens the round trip by 120 s (1x, not 2x).
    d.turnaround_s = 300.0;
    a.w.net.set_line(id, Some(d)).unwrap();
    a.w.reload();
    let rt_300 = a.w.svc.lines[id as usize].round_trip[0];
    assert!((rt_300 - rt_180 - 120.0).abs() < 1e-6, "round trip grew by 1x turnaround delta: {rt_180} -> {rt_300}");

    // Punane lends its turnaround to Suur-Paala. Peterburi tee continues around the loop.
    let (mut a, [p, pu, sp, _]) = tallinn(true, Some(1500.0), 5000.0);
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &[p, pu], 4, 2, 0, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
    let cy = cycle(&a, &[p, pu]).expect("lent turn at Suur-Paala");
    let mut d = a.w.net.line_data(l).unwrap();
    d.back = Some(RoutedBack { stops: vec![pu, p], path: cy.runs[1].clone() });
    a.w.apply(Op::Line { id: l, data: Some(d.clone()) }).unwrap();
    let split = a.line_dwell_split(l);
    assert_eq!(split, [30.0, 180.0], "lent turn counted once");
    assert_eq!(a.w.svc.lines[l as usize].close_stands(&a.w.net, l), [180.0, 30.0]);
    let terms: Vec<u32> = (0..a.w.svc.cap.res.len())
        .filter(|&r| a.w.svc.cap.res[r].kind == ResKind::Terminus && a.w.svc.cap.users_of(r).iter().any(|u| u.owner && u.line == l))
        .map(|r| a.w.svc.cap.res[r].node)
        .collect();
    assert!(!terms.contains(&sp), "no terminus at lent turn Suur-Paala: {terms:?}");
    let inp = CycleInput::line(&a.w.net, l).expect("cycle input");
    assert!((a.w.net.cycle_cost(&inp.runs(), &cy.runs).unwrap() - cy.cost_s).abs() < 1e-6, "open cycle_cost matches router");
    let rt_180 = a.w.svc.lines[l as usize].round_trip[0];
    d.turnaround_s = 300.0;
    a.w.apply(Op::Line { id: l, data: Some(d) }).unwrap();
    let rt_300 = a.w.svc.lines[l as usize].round_trip[0];
    assert!((rt_300 - rt_180 - 120.0).abs() < 1e-6, "only the lent turn changed: {rt_180} -> {rt_300}");

    // 3. Open line [First, Mid] on `teardrop_tail` starting with a tail turn: one turnaround at First, `end_back` still dwells,
    //    `cycle_cost` matches `route_cycle`.
    let s = super::test_util::scenes::teardrop_tail();
    let mut a = s.a;
    let l = a.new_line_id();
    let cr_open = CycleRuns { legacy: &[],
        runs: [&[s.first, s.mid], &[s.mid, s.first]],
        vias: [&[], &[]],
        one_way: false,
        tram: false,
        line: Some(l),
        turn_s: TurnCosts { terminus_s: 180.0, dwell_s: 30.0 },
        exact: [&[], &[]],
        lap: LapMode::default(),
        no_partway: false,
    };
    let cy = a.w.net.route_cycle(&cr_open).expect("open cycle turning on tail behind First");
    assert!((a.w.net.cycle_cost(&cr_open, &cy.runs).unwrap() - cy.cost_s).abs() < 1e-6, "tail-turn open cycle_cost matches router");
    let runs_data = crate::track::runs::autofill(&a.w.net, &[vec![], vec![]], &[s.first, s.mid], false, Some(crate::track::runs::PathHint::Run0(&cy.runs[0])));
    let mut d = LineData {
        rows: 0, x: Default::default(), symbol: String::new(), trains: None, auto: None, name: "O".into(), colour: 0,
        stops: vec![s.first, s.mid], path: cy.runs[0].clone(), tph: [6.0, 3.0, 1.0], dwell_s: 30.0, turnaround_s: 180.0,
        cars: 0, fast: false, bus: None, ferry: None, group: 0, group_name: String::new(), group_look: Default::default(),
        outer: vec![], day: 0, one_way: false, loop_kind: LoopKind::None, limit: 0, weekend: Default::default(),
        only: vec![], fare_dist: false, exact: false, runs: runs_data,
        vias: vec![], legacy_ends: vec![], xo_drops: vec![], back: Some(RoutedBack { stops: vec![s.mid, s.first], path: cy.runs[1].clone() }),
    };
    a.w.net.set_line(l, Some(d.clone())).unwrap();
    a.w.reload();
    let r0 = &a.w.svc.lines[l as usize].runs[0];
    assert!(r0.ends.iter().any(|x| r0.nodes[x.0 as usize] == s.tail_end && x.3), "tail_end marked as run end's own turn: {:?}", r0.ends);
    assert!(r0.end_back.is_some(), "return pass through First still dwells (`end_back`)");
    assert_eq!(a.line_dwell_split(l), [30.0, 180.0], "only First uses its turnaround");
    assert_eq!(a.w.svc.lines[l as usize].close_stands(&a.w.net, l), [30.0, 180.0]);
    let terms: Vec<u32> = (0..a.w.svc.cap.res.len())
        .filter(|&r| a.w.svc.cap.res[r].kind == ResKind::Terminus && a.w.svc.cap.users_of(r).iter().any(|u| u.owner && u.line == l))
        .map(|r| a.w.svc.cap.res[r].node)
        .collect();
    assert!(!terms.contains(&s.tail_end), "no terminus at tail_end: {terms:?}");
    let rt_180 = a.w.svc.lines[l as usize].round_trip[0];
    d.turnaround_s = 300.0;
    a.w.net.set_line(l, Some(d)).unwrap();
    a.w.reload();
    let rt_300 = a.w.svc.lines[l as usize].round_trip[0];
    assert!((rt_300 - rt_180 - 120.0).abs() < 1e-6, "only the tail turn changed: {rt_180} -> {rt_300}");

    // 4. Negative case: a reversal after passing a stop in `stops` (`Mid -> First -> tail_end -> First -> Mid -> K`)
    //    must NOT be absorbed as the run end's turn.
    let s = super::test_util::scenes::teardrop_tail();
    let mut a = s.a;
    let l = a.new_line_id();
    let stops = [s.mid, s.first, s.k];
    let back_stops = [s.k, s.first, s.mid];
    let cr_neg = CycleRuns { legacy: &[],
        runs: [&stops, &back_stops],
        vias: [&[], &[]],
        one_way: false,
        tram: false,
        line: Some(l),
        turn_s: TurnCosts { terminus_s: 180.0, dwell_s: 30.0 },
        exact: [&[], &[]],
        lap: LapMode::default(),
        no_partway: false,
    };
    let cy = a.w.net.route_cycle(&cr_neg).expect("cycle reversing at tail_end after First");
    assert!(cy.runs[0].iter().any(|&p| a.w.net.path_nodes(p).1 == s.tail_end), "run 0 reverses at tail_end after First");
    assert!(a.w.net.end_turns(&stops, &cy.runs[0], LoopKind::None, None).is_empty(), "passing First clears fresh: tail_end is partway");
    assert!((a.w.net.cycle_cost(&cr_neg, &cy.runs).unwrap() - cy.cost_s).abs() < 1e-6, "negative-case cycle_cost matches router");
}

/// T-6027: every change of ends costs the line's turnaround in both the router and the sim: raising turnaround from
/// 180 s to 300 s on a balloon reversing partway at Mid raises `cycle_cost` and `round_trip[0]` by the same 240 s
/// (two changes of ends).
#[test]
fn t6027_a_change_of_ends_costs_what_the_train_stands() {
    use crate::track::net::{CycleInput, CycleRuns, LapMode, LineData, LoopKind, TurnCosts};
    let mut s = super::test_util::scenes::teardrop_tail_len(12_000.0);
    super::test_util::draw_xo(&mut s.a, 2200.0, -2.0, 2050.0, 2.0);
    assert_eq!(s.a.construct_all(), 0, "{}", s.a.issues());
    let mut a = s.a;
    let id = a.w.net.alloc_line();
    let stops = vec![s.first, s.mid, s.first];
    let make_cr = |turn_s: f64| CycleRuns { legacy: &[],
        runs: [&stops, &[]],
        vias: [&[], &[]],
        one_way: true,
        tram: false,
        line: Some(id),
        turn_s: TurnCosts { terminus_s: turn_s, dwell_s: 30.0 },
        exact: [&[], &[]],
        lap: LapMode::Balloon,
        no_partway: false,
    };
    let cr_180 = make_cr(180.0);
    let cy_180 = a.w.net.route_cycle(&cr_180).expect("balloon reversing at Mid");
    let lap = cy_180.runs[0].clone();
    assert!(
        lap.windows(2).any(|w| a.w.net.turns_back(w[0], w[1]) && a.w.net.path_nodes(w[0]).1 == s.mid),
        "lap reverses partway at Mid: {lap:?}"
    );
    let runs_data = crate::track::runs::autofill(&a.w.net, &[vec![], vec![]], &stops, true, Some(crate::track::runs::PathHint::Stops(&lap)));
    let mut d = LineData {
        rows: 0, x: Default::default(), symbol: String::new(), trains: None, auto: None, name: "B".into(), colour: 0,
        stops: stops.clone(), path: lap.clone(), tph: [6.0, 3.0, 1.0], dwell_s: 30.0, turnaround_s: 180.0,
        cars: 0, fast: false, bus: None, ferry: None, group: 0, group_name: String::new(), group_look: Default::default(),
        outer: vec![], day: 0, one_way: true, loop_kind: LoopKind::Balloon, limit: 0, weekend: Default::default(),
        only: vec![], fare_dist: false, exact: false, runs: runs_data, vias: vec![], legacy_ends: vec![], xo_drops: vec![], back: None,
    };
    a.w.net.set_line(id, Some(d.clone())).unwrap();
    a.w.reload();
    let inp_180 = CycleInput::line(&a.w.net, id).expect("cycle input 180");
    let cost_180 = a.w.net.cycle_cost(&inp_180.runs(), &cy_180.runs).unwrap();
    assert!((cost_180 - cy_180.cost_s).abs() < 1e-6, "cycle_cost ({cost_180}) matches router ({})", cy_180.cost_s);
    let rt_180 = a.w.svc.lines[id as usize].round_trip[0];

    d.turnaround_s = 300.0;
    a.w.net.set_line(id, Some(d)).unwrap();
    a.w.reload();
    let inp_300 = CycleInput::line(&a.w.net, id).expect("cycle input 300");
    let cost_300 = a.w.net.cycle_cost(&inp_300.runs(), &cy_180.runs).unwrap();
    let rt_300 = a.w.svc.lines[id as usize].round_trip[0];
    assert!((cost_300 - cost_180 - 240.0).abs() < 1e-6, "cycle_cost grew by 240 s: {cost_180} -> {cost_300}");
    assert!((rt_300 - rt_180 - 240.0).abs() < 1e-6, "round_trip grew by 240 s: {rt_180} -> {rt_300}");
}

/// T-5788 (stage B): a balloon's first stop stands where trains arrive (`run_ins` returns the lap's own last entry):
/// (1) on `teardrop_tail`, `settle_auto` settles First to the arrival side (opposite the leaving side), I2 holds with
/// First Pinned on the arrival side and catches First Pinned on the leaving side, and `pin_with_twin` moves First and
/// its closing twin together;
/// (2) on a node-station First between two pieces, `stop_stands_in` places First's stand point on the arriving piece
/// and track.
#[test]
fn t5788_balloon_first_stop_stands_at_arrival() {
    use crate::track::net::{path_edge, path_key, CycleRuns, LapMode, LineData, TurnCosts};
    use crate::track::runs::{Pin, RunStop};
    let make_balloon = |a: &mut TrackApi, stops: &[u32], name: &str| -> (u32, Vec<PathEntry>) {
        let id = a.w.net.alloc_line();
        let cr = CycleRuns { legacy: &[],
            runs: [stops, &[]],
            vias: [&[], &[]],
            one_way: true,
            tram: false,
            line: Some(id),
            turn_s: TurnCosts { terminus_s: 180.0, dwell_s: 30.0 },
            exact: [&[], &[]],
            lap: LapMode::Balloon,
            no_partway: false,
        };
        let cy = a.w.net.route_cycle(&cr).expect("balloon lap");
        let lap = cy.runs[0].clone();
        let mut runs_data = crate::track::runs::autofill(&a.w.net, &[vec![], vec![]], stops, true, Some(crate::track::runs::PathHint::Stops(&lap)));
        crate::track::runs::settle_auto(&a.w.net, &mut runs_data, &[lap.clone(), vec![]], true, false, &[]);
        let d = LineData {
            rows: 0, x: Default::default(), symbol: String::new(), trains: None, auto: None, name: name.into(), colour: 0,
            stops: stops.to_vec(), path: lap.clone(), tph: [6.0, 3.0, 1.0], dwell_s: 30.0, turnaround_s: 180.0,
            cars: 0, fast: false, bus: None, ferry: None, group: 0, group_name: String::new(), group_look: Default::default(),
            outer: vec![], day: 0, one_way: true, loop_kind: LoopKind::Balloon, limit: 0, weekend: Default::default(),
            only: vec![], fare_dist: false, exact: false, runs: runs_data,
            vias: vec![], legacy_ends: vec![], xo_drops: vec![], back: None,
        };
        a.w.net.set_line(id, Some(d)).unwrap();
        a.w.reload();
        (id, lap)
    };

    let mut s = super::test_util::scenes::teardrop_tail();
    let stops = [s.first, s.mid, s.k, s.mid, s.first];
    let (id, lap) = make_balloon(&mut s.a, &stops, "B");

    let last_p = *lap.last().unwrap();
    let arr_side = s.a.w.net.arrive_side(last_p).expect("arrival side");
    let leave_side = s.a.w.net.leave_side(lap[0]).expect("leave side");
    assert_ne!(arr_side, leave_side, "tail turn carries straight on: arrival side != leaving side");
    assert_eq!(s.a.w.net.line_runs(id)[0][0].side, arr_side, "Auto First settles to arrival side");
    assert!(s.a.w.net.line_breaks(id).is_empty(), "I2 holds on Auto First: {:?}", s.a.w.net.line_breaks(id));

    // `pin_with_twin` on a balloon lap pins First and its closing stop together (not index 0 alone).
    let mut tw = s.a.w.net.line_runs(id).clone();
    super::platforms::pin_with_twin(&mut tw, 0, 0, s.first, arr_side, Some(1), true);
    let last_i = tw[0].len() - 1;
    assert_eq!(tw[0][0], RunStop::pinned(s.first, arr_side, Some(1)));
    assert_eq!(tw[0][last_i], RunStop::pinned(s.first, arr_side, Some(1)), "closing stop moves with First on a balloon");

    // Pin First on the arrival side: I2 holds.
    let mut d = s.a.w.net.line_data(id).unwrap();
    d.runs[0][0] = RunStop { pin: Pin::Pinned, side: arr_side, ..d.runs[0][0] };
    s.a.w.net.set_line(id, Some(d.clone())).unwrap();
    assert!(!s.a.w.net.stops_off_path(id) && s.a.w.net.line_breaks(id).is_empty(), "I2 holds with First Pinned on arrival side");

    // Pin First on the leaving side: I2 catches it.
    s.a.allow_invariant_breaks();
    d.runs[0][0] = RunStop { pin: Pin::Pinned, side: leave_side, ..d.runs[0][0] };
    s.a.w.net.set_line(id, Some(d)).unwrap();
    assert!(s.a.w.net.stops_off_path(id), "I2 catches First Pinned on leaving side");
    let breaks = s.a.w.net.line_breaks(id);
    assert!(breaks.iter().any(|b| b.inv == "I2" && b.node == s.first), "expected I2 at First: {breaks:?}");

    // 2. Stand point for First is on the arriving piece/track when First sits on a node between two pieces.
    let mut a2 = super::test_util::api_rich();
    let at_n = |a: &TrackApi, n: u32| [1.0, n as f64, a.w.net.node_x[n as usize], a.w.net.node_y[n as usize], 0.0];
    let n_near = |a: &TrackApi, x: f64, y: f64| {
        (0..a.w.net.node_count() as u32)
            .filter(|&n| a.w.net.node_ok(n))
            .min_by(|&p, &q| (a.w.net.node_x[p as usize] - x).hypot(a.w.net.node_y[p as usize] - y).total_cmp(&(a.w.net.node_x[q as usize] - x).hypot(a.w.net.node_y[q as usize] - y)))
            .unwrap()
    };
    let free = super::test_util::free;
    assert_eq!(a2.add_route(&[free(0.0, 0.0), free(400.0, 0.0)].concat(), &[], 1, false), 0, "{}", a2.issue_text());
    let tj = n_near(&a2, 400.0, 0.0);
    assert_eq!(a2.add_route(&[at_n(&a2, tj), free(700.0, 0.0)].concat(), &[], 2, false), 0, "{}", a2.issue_text());
    let f2 = n_near(&a2, 700.0, 0.0);
    assert_eq!(a2.add_route(&[at_n(&a2, f2), free(4000.0, 0.0)].concat(), &[], 2, false), 0, "{}", a2.issue_text());
    let j2 = n_near(&a2, 4000.0, 0.0);
    assert_eq!(a2.add_route(&[at_n(&a2, j2), free(5000.0, 400.0)].concat(), &[], 2, false), 0, "{}", a2.issue_text());
    assert_eq!(a2.add_route(&[at_n(&a2, j2), free(5000.0, -400.0)].concat(), &[], 2, false), 0, "{}", a2.issue_text());
    let (north, south) = (n_near(&a2, 5000.0, 400.0), n_near(&a2, 5000.0, -400.0));
    assert_eq!(a2.add_route(&[at_n(&a2, north), at_n(&a2, south)].concat(), &[6000.0, 800.0, 400.0, 0.0, 6000.0, -800.0, 400.0, 0.0], 2, false), 0, "{}", a2.issue_text());
    assert_eq!(a2.add_station(1, f2, 700.0, 0.0, 120, "First".into()), 0, "{}", a2.issue_text());
    let stem_e = super::test_util::scenes::piece_near(&a2, 2400.0, 0.0);
    assert_eq!(a2.add_station(2, stem_e, 2400.0, 0.0, 120, "Mid".into()), 0, "{}", a2.issue_text());
    let mid2 = n_near(&a2, 2400.0, 0.0);
    let arc_e = super::test_util::scenes::piece_near(&a2, 6000.0, 0.0);
    assert_eq!(a2.add_station(2, arc_e, 6000.0, 0.0, 120, "K".into()), 0, "{}", a2.issue_text());
    let k2 = (0..a2.w.net.node_count() as u32)
        .find(|&n| a2.w.net.node_ok(n) && a2.w.net.platform_len(n) > 0 && a2.w.net.station_name(n) == "K")
        .unwrap();
    let stops2 = [f2, mid2, k2, mid2, f2];
    let (id2, lap2) = make_balloon(&mut a2, &stops2, "B2");
    let last2 = *lap2.last().unwrap();
    assert_ne!(a2.w.net.entry_track(last2), a2.w.net.entry_track(lap2[0]), "arrives on east piece, leaves on west piece");
    let stands = super::polylines::stop_stands_in(&a2, &[id2]);
    let row0 = stands.chunks(16).find(|r| r[0] as u32 == id2 && r[1] as usize == 0 && r[2] as usize == 0).expect("First stand row");
    assert_eq!(row0[10] as u32, path_edge(last2), "stand point is on the arriving piece");
    assert_eq!(row0[11] as u8, path_key(last2), "stand point is on the arrival track");
}

fn end_loop() -> (super::test_util::scenes::TeardropTail, u32) {
    use super::test_util::scenes::{teardrop, TeardropShape};
    let mut s = teardrop(TeardropShape::default());
    let id = s.a.new_line_id();
    let stops = [s.first, s.mid, s.k, s.mid, s.first];
    assert_eq!(
        s.a.set_line_with_trains(id, &stops, 6, 4, 2, 30.0, 180.0, 0, 0, "B".into()),
        0,
        "{}",
        s.a.issues()
    );
    if s.a.blueprint_cost() > 0.0 {
        assert_eq!(s.a.construct_all(), 0, "{}", s.a.issues());
    }
    assert!(s.a.w.net.line_balloon(id), "newly closed balloon labelled by apply_runs");
    assert_eq!(s.a.line_loop(id), 2, "service sees balloon");
    assert!(!s.a.line_one_way(id) && !s.a.w.net.line_one_way[id as usize]);
    assert!(s.a.w.net.line_back[id as usize].is_some());
    (s, id)
}

#[test]
fn t6544_end_loop_runs_both_ways() {
    use crate::track::capacity::ResKind;
    let (mut s, id) = end_loop();
    let turn = |a: &TrackApi| {
        let cap = &a.w.svc.cap;
        let r = cap.res.iter().position(|r| r.kind == ResKind::Terminus && r.node == s.first).unwrap();
        cap.users_of(r).iter().filter(|u| u.owner && u.line == id).map(|u| (u.run, u.occ)).collect::<Vec<_>>()
    };
    assert_eq!(s.a.set_line_one_way(id, true), 0, "{}", s.a.issues());
    let full = turn(&s.a)[0].1;
    assert_eq!(s.a.set_line_one_way(id, false), 0, "{}", s.a.issues());
    let net = &s.a.w.net;
    let ls = &s.a.w.svc.lines[id as usize];
    assert!(ls.running && ls.paired());
    let laps = [net.line_path(id), &net.line_back[id as usize].as_ref().unwrap().path[..]];
    for edge in [s.loop_out, s.loop_back] {
        let [a, b] = laps.map(|lap| lap.iter().filter(|&&p| path_edge(p) == edge).map(|&p| net.path_nodes(p)).collect::<Vec<_>>());
        assert_eq!((a.len(), b.len()), (1, 1));
        assert_eq!(a[0], (b[0].1, b[0].0));
    }
    for (r, lap) in laps.iter().enumerate() {
        assert!(lap.iter().any(|&p| path_edge(p) == s.stem));
        assert_eq!(ls.runs[r].nodes.last(), Some(&s.first));
        assert!(!ls.carries_on[r]);
        assert_eq!(net.line_runs(id)[r].first(), net.line_runs(id)[r].last());
    }
    assert_eq!(net.turn_count(id, net.line_stops(id), laps[0]), 2);
    assert_eq!(turn(&s.a), [(0, full), (1, full)]);
    assert_eq!(s.a.line_dwell_split(id)[1], 360.0);
    assert!(s.a.runs_join(id));
    assert!(net.line_breaks(id).is_empty(), "I1/I2: {:?}", net.line_breaks(id));
}

fn load_loop(bytes: &[u8], level: u32) -> TrackApi {
    let mut a = super::test_util::api_no_auto();
    a.set_load_level(level);
    assert!(a.load(bytes));
    a
}

#[test]
fn t6544_end_loop_save_direction() {
    use crate::track::save::{LEGACY_04_LEVEL, TWO_WAY_END_LEVEL};
    let (mut s, id) = end_loop();
    let i = id as usize;
    assert_eq!(s.a.set_line_one_way(id, true), 0, "{}", s.a.issues());
    let round = s.a.w.svc.lines[i].round_trip;
    let path = s.a.w.net.line_path(id).to_vec();
    let fleet = s.a.w.net.line_trains[i];
    assert_eq!(s.a.set_line_one_way(id, false), 0, "{}", s.a.issues());
    let bytes = s.a.save();
    for level in [LEGACY_04_LEVEL, TWO_WAY_END_LEVEL - 1, TWO_WAY_END_LEVEL] {
        let a = load_loop(&bytes, level);
        let ls = &a.w.svc.lines[i];
        assert!(ls.running && a.w.net.line_balloon(id));
        assert_eq!(a.w.net.line_trains[i], fleet);
        if level == TWO_WAY_END_LEVEL - 1 {
            assert!(ls.one_way && a.w.net.line_back[i].is_none());
            assert_eq!(a.w.net.line_path(id), path);
            assert_eq!(ls.round_trip, round);
        } else {
            assert!(ls.paired() && a.w.net.line_back[i].is_some());
        }
    }
}

#[test]
fn t6544_old_end_loop_without_stored_kind_or_return() {
    use crate::track::save::{decode_at, LEGACY_04_LEVEL};
    let (mut s, id) = end_loop();
    let i = id as usize;
    assert_eq!(s.a.set_line_one_way(id, true), 0, "{}", s.a.issues());
    s.a.w.net.line_one_way[i] = false;
    let bytes = s.a.save();
    let old = &bytes[..bytes.windows(4).rposition(|tag| tag == b"LRS1").unwrap()];
    let before = decode_at(old, LEGACY_04_LEVEL).unwrap();
    assert!(before.balloons_old && !before.line_balloon(id) && before.line_back[i].is_none());
    let a = load_loop(old, LEGACY_04_LEVEL);
    let ls = &a.w.svc.lines[i];
    assert!(a.w.net.line_balloon(id) && ls.running && ls.paired());
    assert!(a.w.net.line_back[i].is_some() && a.runs_join(id));
    assert_eq!(a.w.net.line_trains[i], s.a.w.net.line_trains[i]);
}

#[test]
fn t6544_end_loop_one_way_track() {
    use super::test_util::scenes::{teardrop, TeardropShape};
    let mut s = teardrop(TeardropShape { loop_tracks: 1, ..Default::default() });
    let a = &mut s.a;
    let stops = [s.first, s.mid, s.k, s.mid, s.first];
    assert_eq!(a.set_edge_oneway(s.loop_out, 1), 0, "{}", a.issues());
    let id = a.new_line_id();
    assert_eq!(a.set_line_with_trains(id, &stops, 6, 4, 2, 30.0, 180.0, 0, 0, "B".into()), 0, "{}", a.issues());
    if a.blueprint_cost() > 0.0 {
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
    }
    assert!(a.w.net.line_balloon(id) && a.line_one_way(id));
    assert!(a.w.net.line_back[id as usize].is_none());
    let saved = a.w.net.line_path(id).to_vec();
    a.w.net.line_one_way[id as usize] = false;
    let bytes = a.save();
    a.w.net.line_one_way[id as usize] = true;
    assert_ne!(a.set_line_one_way(id, false), 0);
    assert_eq!(a.issue_kinds(), "NoLapBack");
    assert!(a.line_one_way(id) && a.w.svc.lines[id as usize].running);
    let b = load_loop(&bytes, crate::track::save::LEGACY_04_LEVEL);
    assert!(!b.line_one_way(id) && b.line_broken(id));
    assert_eq!(b.w.net.check_line(id), Err(crate::track::net::Issue::NoLapBack { line: id }));
    assert_eq!(b.w.net.line_path(id), saved);
    assert_eq!(b.load_changes(), [0, id, 0]);
    assert_eq!(b.load_stopped(), [id]);
}

/// T-5667: cutting a piece of a settled ring (`LoopKind::Circle`, both ways or one way) keeps its stored kind
/// `Circle` (never flips to `Either` or relabels to `Balloon` when rerouted or broken by `rederive_ops`).
#[test]
fn t5667_cut_ring_stays_circle() {
    for one_way in [false, true] {
        let (w, ns) = crate::track::tests::ring_fixture();
        let mut a = super::test_util::api_no_auto();
        a.w = w;
        let id = a.new_line_id();
        let stops = [ns[0], ns[1], ns[2], ns[3], ns[0]];
        assert_eq!(a.set_line_with_trains(id, &stops, 6, 4, 2, 30.0, 180.0, 0, 0, "R".into()), 0, "{}", a.issues());
        if one_way {
            assert_eq!(a.set_line_one_way(id, true), 0, "{}", a.issues());
        }
        assert_eq!(a.w.net.line_kind[id as usize], LoopKind::Circle, "settled ring is Circle (one_way={one_way})");
        let cut_edge = path_edge(a.w.net.line_path(id)[0]);
        assert_eq!(a.delete_edge(cut_edge), 0, "{}", a.issues());
        assert_eq!(a.w.net.line_kind[id as usize], LoopKind::Circle, "cut ring stays Circle (one_way={one_way})");
        assert_eq!(crate::track::net::CycleInput::line(&a.w.net, id).unwrap().runs().lap, crate::track::net::LapMode::Circle);
    }
}

/// T-5683 (Finding 2): when an open line's run 0 starts with an end turn past its first stop (`end_back`),
/// the past-end walk starts where run 0 last leaves that stop (walking away from the line), not from `path[0]`
/// reversed (which would walk forward along the line into branches off the stem and falsely mark them tier 1).
#[test]
fn t5683_end_walk_after_tail_turn_walks_past_first_stop() {
    use crate::track::net::{CycleRuns, LapMode, RoutedBack, TurnCosts};
    let s = super::test_util::scenes::teardrop_tail();
    let mut a = s.a;
    // Branch off the stem between `first` and `mid` facing forward (east), with a station on the branch.
    let (fx, fy) = (a.w.net.node_x[s.first as usize], a.w.net.node_y[s.first as usize]);
    let (mx, my) = (a.w.net.node_x[s.mid as usize], a.w.net.node_y[s.mid as usize]);
    let (bx, by) = (0.5 * (fx + mx), 0.5 * (fy + my));
    let stem_e = (0..a.w.net.edge_count() as u32)
        .filter(|&e| a.w.net.edge_ok(e))
        .min_by(|&p, &q| a.w.net.project(p, bx, by).1.total_cmp(&a.w.net.project(q, bx, by).1))
        .unwrap();
    assert_eq!(a.add_route(&[2.0, stem_e as f64, bx, by, 0.0, 0.0, 0.0, bx + 1200.0, by + 1000.0, 0.0], &[], 2, false), 0, "{}", a.issues());
    let br_e = (0..a.w.net.edge_count() as u32)
        .filter(|&e| a.w.net.edge_ok(e))
        .min_by(|&p, &q| a.w.net.project(p, bx + 900.0, by + 750.0).1.total_cmp(&a.w.net.project(q, bx + 900.0, by + 750.0).1))
        .unwrap();
    assert_eq!(a.add_station(2, br_e, bx + 900.0, by + 750.0, 200, "Br".into()), 0, "{}", a.issues());
    let br = (0..a.w.net.node_count() as u32)
        .filter(|&n| a.w.net.node_ok(n) && a.w.net.platform_len(n) > 0)
        .min_by(|&p, &q| {
            let d = |k: u32| (a.w.net.node_x[k as usize] - (bx + 900.0)).hypot(a.w.net.node_y[k as usize] - (by + 750.0));
            d(p).total_cmp(&d(q))
        })
        .unwrap();

    let l = a.new_line_id();
    let cr = CycleRuns { legacy: &[],
        runs: [&[s.first, s.mid], &[s.mid, s.first]],
        vias: [&[], &[]],
        one_way: false,
        tram: false,
        line: Some(l),
        turn_s: TurnCosts { terminus_s: 180.0, dwell_s: 30.0 },
        exact: [&[], &[]],
        lap: LapMode::default(),
        no_partway: false,
    };
    let cy = a.w.net.route_cycle(&cr).expect("open cycle turning on tail behind First");
    let runs_data = crate::track::runs::autofill(&a.w.net, &[vec![], vec![]], &[s.first, s.mid], false, Some(crate::track::runs::PathHint::Run0(&cy.runs[0])));
    let d = LineData {
        rows: 0, x: Default::default(), symbol: String::new(), trains: None, auto: None, name: "O".into(), colour: 0,
        stops: vec![s.first, s.mid], path: cy.runs[0].clone(), tph: [6.0, 3.0, 1.0], dwell_s: 30.0, turnaround_s: 180.0,
        cars: 0, fast: false, bus: None, ferry: None, group: 0, group_name: String::new(), group_look: Default::default(),
        outer: vec![], day: 0, one_way: false, loop_kind: LoopKind::None, limit: 0, weekend: Default::default(),
        only: vec![], fare_dist: false, exact: false, runs: runs_data,
        vias: vec![], legacy_ends: vec![], xo_drops: vec![], back: Some(RoutedBack { stops: vec![s.mid, s.first], path: cy.runs[1].clone() }),
    };
    a.w.net.set_line(l, Some(d)).unwrap();
    a.w.reload();
    assert!(a.w.svc.lines[l as usize].runs[0].end_back.is_some(), "run 0 starts with an end turn past First");
    let tiers: std::collections::HashMap<u32, f64> = a.stop_tiers(l).chunks_exact(3).map(|c| (c[0] as u32, c[1])).collect();
    assert_eq!(tiers[&br], 2.0, "branch off the stem must be tier 2 (reroute), not tier 1 from reversed tail entry");
}

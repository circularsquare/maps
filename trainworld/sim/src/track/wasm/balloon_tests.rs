//! T-5426 (notes/T-5424-T-5426.md section 3): balloon-loop lines whose run ends cannot turn a train, lending their
//! turnaround to a turn point next to them: the Tallinn tram loop and Heathrow T4.

use super::*;
use super::stubturn_tests::{api, continuous, cycle, cycle_back};
use crate::track::net::{Cycle, Network, PathEntry, RoutedBack, StopRules};
use crate::track::tests::{edge, node, single, station as node_station, world};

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
    assert!(cycle(&a, &[p, pu], false).is_none(), "no crossover drawn: no way back");
    let cy = cycle(&a, &[p, pu], true).expect("a candidate at Suur-Paala");
    assert_eq!(cy.laid.len(), 1);
    assert_eq!(cycle_turns(net, &cy), [s]);
    assert!(continuous(net, &cy));
}

/// Tallinn with a two-way trunk: Suur-Paala's own turnback serves the loop (`match_lent`'s case), nothing laid.
#[test]
fn t5426_tallinn_two_way_trunk_lent_turn() {
    let (a, [p, pu, s, _]) = tallinn(true, Some(1500.0), 5000.0);
    let net = &a.w.net;
    let cy = cycle(&a, &[p, pu], false).expect("lent turn at Suur-Paala");
    assert!(cy.laid.is_empty());
    assert_eq!(cycle_turns(net, &cy), [s]);
    assert!(continuous(net, &cy));
}

/// A one-way trunk with no station before its track end: the candidate is laid, the cycle turns at the end.
#[test]
fn t5426_tallinn_dead_end_trunk() {
    let (a, [p, pu, _, end]) = tallinn(false, None, 1000.0);
    assert!(cycle(&a, &[p, pu], false).is_none());
    let cy = cycle(&a, &[p, pu], true).expect("a candidate on the dead-end trunk");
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
    assert!(cycle(&a, &[t4, t23], false).is_none());
    let cy = cycle(&a, &[t4, t23], true).expect("two laid crossovers");
    assert_eq!(cy.laid.len(), 2);
    assert_eq!(cycle_turns(net, &cy), [t23, hc]);
    assert!(continuous(net, &cy));
    // (a line drops a one-way stop from the run that cannot serve it, `CycleInput::of`)
    assert!(cycle(&a, &[hc, t4, t23], true).is_none(), "T4 is never served westbound");
    let cy = cycle_back(&a, &[hc, t4, t23], &[t23, hc], true).expect("HC and T23 turn at their stops");
    assert_eq!(cycle_turns(net, &cy), [t23, hc]);
    assert!(continuous(net, &cy));
}

/// Section 3.4 / 3.6: run 1 of `[T4, T23]` reverses at HC, no stop of it: matched only while T4 cannot turn a train and
/// so lends HC its turnaround. With T4's loop two-way, the same path is refused.
#[test]
fn t5426_lent_reversal_only_from_turnless_end() {
    let (mut a, [hc, t4, t23]) = heathrow();
    let cy = cycle(&a, &[t4, t23], true).expect("two laid crossovers");
    let back = &cy.runs[1];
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
    assert!(cycle(&a, &[t4, t23], false).is_none(), "one-way trunk: no way back without crossovers");
    let cy = cycle(&a, &[t4, t23], true).expect("lent turn at the west end");
    assert_eq!(cy.laid.len(), 2);
    let turns = cycle_turns(net, &cy);
    assert_eq!(turns.len(), 2);
    assert_eq!(turns[0], t23);
    assert!(net.turn_end(turns[1]));
    assert!(continuous(net, &cy));
}

/// Section 3.6 / 3.7: the line `[P, Pu]` on Tallinn with a two-way trunk is made whole, and kept on the cycle's return
/// (one reversal, lent at Suur-Paala) its check, one-track rules included, still passes.
#[test]
fn t5426_tallinn_line_runs() {
    let (mut a, [p, pu, s, _]) = tallinn(true, Some(1500.0), 5000.0);
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &[p, pu], 4, 2, 0, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
    assert!(!a.line_broken(l) && a.w.net.check_line(l).is_ok(), "{:?}", a.w.net.check_line(l));
    let cy = cycle(&a, &[p, pu], false).expect("lent turn at Suur-Paala");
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
    use crate::track::net::{CycleInput, CycleRuns, LapMode, LapRules, LineData, LoopKind, TurnCosts};
    // 1. Balloon turning on the tail behind First (`teardrop_tail`): one turnaround, not two.
    let s = super::test_util::scenes::teardrop_tail();
    let mut a = s.a;
    let id = a.w.net.alloc_line();
    let stops = vec![s.first, s.mid, s.k, s.mid, s.first];
    let cr = CycleRuns {
        runs: [&stops, &[]],
        vias: [&[], &[]],
        one_way: true,
        tram: false,
        line: Some(id),
        turn_s: TurnCosts { terminus_s: 180.0, dwell_s: 30.0 },
        exact: [&[], &[]],
        fresh: &[],
        lap: LapRules { mode: LapMode::Balloon, no_partway: false },
    };
    let cy = a.w.net.route_cycle(&cr, None).expect("tail-turning balloon lap");
    let lap = cy.runs[0].clone();
    let runs_data = crate::track::runs::autofill_with_path(&a.w.net, &[vec![], vec![]], &stops, true, Some(&lap));
    let mut d = LineData { rows: 0, x: Default::default(), symbol: String::new(), trains: None, auto: None, name: "B".into(), colour: 0, stops: stops.clone(), path: lap.clone(), tph: [6.0, 3.0, 1.0], dwell_s: 30.0, turnaround_s: 180.0, cars: 0, fast: false, bus: None, ferry: None, group: 0, group_name: String::new(), group_look: Default::default(), outer: vec![], day: 0, hand: false, one_way: true, balloon: true, limit: 0, weekend: Default::default(), ones: vec![], picks: vec![], plats: vec![], only: vec![], fare_dist: false, exact: false, runs: runs_data, vias: vec![], back: None };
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

    // 2. Open line with lent turnaround at Suur-Paala (`tallinn`): two turnarounds, none at Suur-Paala.
    let (mut a, [p, pu, sp, _]) = tallinn(true, Some(1500.0), 5000.0);
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &[p, pu], 4, 2, 0, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
    let cy = cycle(&a, &[p, pu], false).expect("lent turn at Suur-Paala");
    let mut d = a.w.net.line_data(l).unwrap();
    d.back = Some(RoutedBack { stops: vec![pu, p], path: cy.runs[1].clone() });
    a.w.apply(Op::Line { id: l, data: Some(d.clone()) }).unwrap();
    let split = a.line_dwell_split(l);
    assert!((split[1] - 360.0).abs() < 1e-6, "two end turnarounds, lent turn not double-counted: {split:?}");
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
    assert!((rt_300 - rt_180 - 240.0).abs() < 1e-6, "lent open round trip grew by 2x turnaround delta: {rt_180} -> {rt_300}");

    // 3. Open line [First, Mid] on `teardrop_tail` starting with a tail turn: one turnaround at First, `end_back` still dwells,
    //    `cycle_cost` matches `route_cycle`.
    let s = super::test_util::scenes::teardrop_tail();
    let mut a = s.a;
    let l = a.new_line_id();
    let cr_open = CycleRuns {
        runs: [&[s.first, s.mid], &[s.mid, s.first]],
        vias: [&[], &[]],
        one_way: false,
        tram: false,
        line: Some(l),
        turn_s: TurnCosts { terminus_s: 180.0, dwell_s: 30.0 },
        exact: [&[], &[]],
        fresh: &[],
        lap: LapRules::default(),
    };
    let cy = a.w.net.route_cycle(&cr_open, None).expect("open cycle turning on tail behind First");
    assert!((a.w.net.cycle_cost(&cr_open, &cy.runs).unwrap() - cy.cost_s).abs() < 1e-6, "tail-turn open cycle_cost matches router");
    let runs_data = crate::track::runs::autofill_with_path(&a.w.net, &[vec![], vec![]], &[s.first, s.mid], false, Some(&cy.runs[0]));
    let mut d = LineData {
        rows: 0, x: Default::default(), symbol: String::new(), trains: None, auto: None, name: "O".into(), colour: 0,
        stops: vec![s.first, s.mid], path: cy.runs[0].clone(), tph: [6.0, 3.0, 1.0], dwell_s: 30.0, turnaround_s: 180.0,
        cars: 0, fast: false, bus: None, ferry: None, group: 0, group_name: String::new(), group_look: Default::default(),
        outer: vec![], day: 0, hand: false, one_way: false, balloon: false, limit: 0, weekend: Default::default(),
        ones: vec![], picks: vec![], plats: vec![], only: vec![], fare_dist: false, exact: false, runs: runs_data,
        vias: vec![], back: Some(RoutedBack { stops: vec![s.mid, s.first], path: cy.runs[1].clone() }),
    };
    a.w.net.set_line(l, Some(d.clone())).unwrap();
    a.w.reload();
    let r0 = &a.w.svc.lines[l as usize].runs[0];
    assert!(r0.ends.iter().any(|x| r0.nodes[x.0 as usize] == s.tail_end && x.3), "tail_end marked as run end's own turn: {:?}", r0.ends);
    assert!(r0.end_back.is_some(), "return pass through First still dwells (`end_back`)");
    assert!((a.line_dwell_split(l)[1] - 360.0).abs() < 1e-6, "two end turnarounds in dwell split: {:?}", a.line_dwell_split(l));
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
    assert!((rt_300 - rt_180 - 240.0).abs() < 1e-6, "tail-turn open round trip grew by 2x turnaround delta: {rt_180} -> {rt_300}");

    // 4. Negative case: a reversal after passing a stop in `stops` (`Mid -> First -> tail_end -> First -> Mid -> K`)
    //    must NOT be absorbed as the run end's turn.
    let s = super::test_util::scenes::teardrop_tail();
    let mut a = s.a;
    let l = a.new_line_id();
    let stops = [s.mid, s.first, s.k];
    let back_stops = [s.k, s.first, s.mid];
    let cr_neg = CycleRuns {
        runs: [&stops, &back_stops],
        vias: [&[], &[]],
        one_way: false,
        tram: false,
        line: Some(l),
        turn_s: TurnCosts { terminus_s: 180.0, dwell_s: 30.0 },
        exact: [&[], &[]],
        fresh: &[],
        lap: LapRules::default(),
    };
    let cy = a.w.net.route_cycle(&cr_neg, None).expect("cycle reversing at tail_end after First");
    assert!(cy.runs[0].iter().any(|&p| a.w.net.path_nodes(p).1 == s.tail_end), "run 0 reverses at tail_end after First");
    assert!(a.w.net.end_turns(&stops, &cy.runs[0], LoopKind::None, None).is_empty(), "passing First clears fresh: tail_end is partway");
    assert!((a.w.net.cycle_cost(&cr_neg, &cy.runs).unwrap() - cy.cost_s).abs() < 1e-6, "negative-case cycle_cost matches router");
}

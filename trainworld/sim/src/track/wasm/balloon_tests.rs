//! T-5426 (notes/T-5424-T-5426.md section 3): balloon-loop lines whose run ends cannot turn a train, lending their
//! turnaround to a turn point next to them: the Tallinn tram loop and Heathrow T4.

use super::*;
use super::stubturn_tests::{api, cycle, propose};
use crate::track::net::{PathEntry, RoutedBack, StopRules};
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
    assert_eq!(a.set_line_with_trains(l, stops, 4, 2, 2, 0, 0, "Oval".into()), 0, "{}", a.issues());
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
fn t8314_continuing_end_and_platform() {
    use crate::track::capacity::ResKind;
    let (mut a, l, [_, second, _]) = oval_line(false);
    assert_eq!(a.set_line_daily_mode(l, true), 0);
    let before = a.line_daily_deps(l, false);
    assert_eq!(a.set_stop_time(l, 0, 1, 240), 0);
    let ls = &a.w.svc.lines[l as usize];
    assert_eq!(ls.min_stand(0), 240.0);
    assert_eq!(a.line_dwell_split(l), [300.0, 0.0]);
    assert_eq!(a.line_daily_deps(l, false)[3..], before[3..]);
    let cap = &a.w.svc.cap;
    assert!(cap.res.iter().enumerate().any(|(i, res)| res.kind == ResKind::Platform && res.node == second
        && cap.users_of(i).iter().any(|u| u.line == l && u.run == 0 && u.occ == 240.0 + a.w.net.node_margin_s(second))));
}

#[test]
fn t8314_two_closing_stands() {
    let (mut a, l, _) = oval_line(false);
    assert_eq!(a.set_line_daily_mode(l, true), 0);
    assert_eq!(a.set_stop_time(l, 0, 1, 120), 0);
    assert_eq!(a.set_stop_time(l, 1, 2, 240), 0);
    assert_eq!(a.line_closing_stands(l), [120.0, 240.0]);
    assert_eq!(a.undo(), 0);
    assert_eq!(a.line_closing_stands(l), [120.0, 30.0]);
    assert_eq!(a.redo(), 0);
    assert_eq!(a.line_closing_stands(l), [120.0, 240.0]);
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
    let per_trip = |api: &TrackApi| super::test_util::run_hour(api, 0) / api.lines_info()[5];
    assert!(per_trip(&a) > 0.0);
    assert!((per_trip(&a) - per_trip(&circle)).abs() < 1e-9);
    assert!((per_trip(&a) / ls.lap_m() - per_trip(&circle) / metres).abs() < 1e-12);
}

#[test]
fn t6537_turn_again_and_undo() {
    let (mut a, l, [first, second, _]) = oval_line(false);
    a.set_auto_crossovers(true);
    a.w.net.auto_turnbacks = true;
    assert_eq!(a.set_line_with_trains(l, &[first, second], 4, 2, 2, 0, 0, "Oval".into()), 0, "{}", a.issues());
    a.settle_owed();
    let stands = |a: &TrackApi| a.w.svc.lines[l as usize].close_stands();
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
    assert_eq!(s.a.set_line_with_trains(l, &[s.first, s.mid], 4, 2, 2, 0, 0, "Tail".into()), 0, "{}", s.a.issues());
    let ls = &s.a.w.svc.lines[l as usize];
    assert_eq!(ls.close_stands(), [30.0, 180.0]);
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
        assert_eq!(a.set_edges_oneway(&[e], &[1]), 0, "{}", a.issues());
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
        assert_eq!(a.set_edges_oneway(&[e], &[1]), 0, "{}", a.issues());
    }
    (a, [n[1], t4, n[4]])
}

pub(crate) fn heathrow() -> (TrackApi, [u32; 3]) {
    heathrow_with(true)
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
        net.match_run(&sn.nodes, &[t23, t4], &net.stop_turns(net.shunt_m(&[[t4, t23], [t23, t4]]), &sn, back), StopRules::NONE, back)
    };
    let reversals: Vec<u32> = a.w.net.path_reversals(back).into_iter().map(|k| a.w.net.path_nodes(back[k - 1]).1).collect();
    assert_eq!(reversals, [hc], "one reversal off the stops, at HC");
    let (at, stopped) = matched(&a).expect("T4 lends HC its turnaround");
    assert!(stopped.iter().all(|&s| s) && at[0] < at[1]);
    let loop_pieces: Vec<u32> = (0..a.w.net.edge_count() as u32).filter(|&e| a.w.net.edge_ok(e) && [a.w.net.edge_a[e as usize], a.w.net.edge_b[e as usize]].contains(&t4)).collect();
    for e in loop_pieces {
        assert_eq!(a.set_edges_oneway(&[e], &[3]), 0, "{}", a.issues());
    }
    assert!(!a.w.net.turnless(t4));
    assert!(matched(&a).is_none(), "neither end lends: a reversal off the stops is refused");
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
    let cr = CycleRuns {
        runs: [&stops, &[]],
        vias: [&[], &[]],
        one_way: true,
        tram: false, motion: Default::default(),
        line: Some(id),
        turn_s: TurnCosts { terminus_s: 180.0, dwell_s: 30.0 },
        exact: [&[], &[]],
        lap: LapMode::Balloon,
        no_partway: false,
        is_exact: false,
        view: crate::track::net::View::Planned, own: [&[], &[]],
    };
    let cy = a.w.net.route_cycle(&cr).expect("tail-turning balloon lap");
    let lap = cy.runs[0].clone();
    let runs_data = crate::track::runs::autofill(&a.w.net, &[vec![], vec![]], &stops, true, crate::track::runs::PathHint::Stops(&lap));
    let d = LineData { rows: 0, x: Default::default(), symbol: String::new(), trains: None, auto: None, name: "B".into(), colour: 0, stops: stops.clone(), path: lap.clone(), tph: [6.0, 3.0, 1.0], cars: 0, pick: Default::default(), bus: None, ferry: None, group: 0, group_name: String::new(), group_look: Default::default(), outer: vec![], day: 0, one_way: true, loop_kind: LoopKind::Balloon, limit: 0, weekend: Default::default(), only: vec![], fare_dist: false, exact: false, circuit: crate::track::net::Circuit::new(runs_data), xo_drops: vec![], xo_taken: vec![], back: None };
    a.w.net.set_line(id, Some(d)).unwrap();
    a.w.reload();
    assert_eq!(a.w.net.end_turns(a.w.net.shunt_m(&a.w.net.line_run_stops(id)), &stops, &lap, LoopKind::Balloon, lap.last().copied()).len(), 1);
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
    let inp = CycleInput::line(&a.w.net, id, crate::track::net::View::Planned).expect("cycle input");
    assert!((a.w.net.cycle_cost(&inp.runs(), &cy.runs).unwrap() - cy.cost_s).abs() < 1e-6);
    // Raising the turnaround by 120 s lengthens the round trip by 120 s (1x, not 2x).
    let d = a.w.net.odd_stand(id, |s| s.1 = 300.0);
    a.w.net.set_line(id, Some(d)).unwrap();
    a.w.reload();
    let rt_300 = a.w.svc.lines[id as usize].round_trip[0];
    assert!((rt_300 - rt_180 - 120.0).abs() < 1e-6, "round trip grew by 1x turnaround delta: {rt_180} -> {rt_300}");

    // Punane lends its turnaround to Suur-Paala. Peterburi tee continues around the loop.
    let (mut a, [p, pu, sp, _]) = tallinn(true, Some(1500.0), 5000.0);
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &[p, pu], 4, 2, 0, 0, 0, "L".into()), 0, "{}", a.issues());
    let cy = cycle(&a, &[p, pu]).expect("lent turn at Suur-Paala");
    let mut d = a.w.net.line_data(l).unwrap();
    d.back = Some(RoutedBack { path: cy.runs[1].clone() });
    a.w.apply(Op::Line { id: l, data: Some(d) }).unwrap();
    let split = a.line_dwell_split(l);
    assert_eq!(split, [30.0, 180.0], "lent turn counted once");
    assert_eq!(a.w.svc.lines[l as usize].close_stands(), [180.0, 30.0]);
    let terms: Vec<u32> = (0..a.w.svc.cap.res.len())
        .filter(|&r| a.w.svc.cap.res[r].kind == ResKind::Terminus && a.w.svc.cap.users_of(r).iter().any(|u| u.owner && u.line == l))
        .map(|r| a.w.svc.cap.res[r].node)
        .collect();
    assert!(!terms.contains(&sp), "no terminus at lent turn Suur-Paala: {terms:?}");
    let inp = CycleInput::line(&a.w.net, l, crate::track::net::View::Planned).expect("cycle input");
    assert!((a.w.net.cycle_cost(&inp.runs(), &cy.runs).unwrap() - cy.cost_s).abs() < 1e-6, "open cycle_cost matches router");
    let rt_180 = a.w.svc.lines[l as usize].round_trip[0];
    let d = a.w.net.odd_stand(l, |s| s.1 = 300.0);
    a.w.apply(Op::Line { id: l, data: Some(d) }).unwrap();
    let rt_300 = a.w.svc.lines[l as usize].round_trip[0];
    assert!((rt_300 - rt_180 - 120.0).abs() < 1e-6, "only the lent turn changed: {rt_180} -> {rt_300}");

    // 3. Open line [First, Mid] on `teardrop_tail` starting with a tail turn: one turnaround at First, `end_back` still dwells,
    //    `cycle_cost` matches `route_cycle`.
    let s = super::test_util::scenes::teardrop_tail();
    let mut a = s.a;
    let l = a.new_line_id();
    let cr_open = CycleRuns {
        runs: [&[s.first, s.mid], &[s.mid, s.first]],
        vias: [&[], &[]],
        one_way: false,
        tram: false, motion: Default::default(),
        line: Some(l),
        turn_s: TurnCosts { terminus_s: 180.0, dwell_s: 30.0 },
        exact: [&[], &[]],
        lap: LapMode::default(),
        no_partway: false,
        is_exact: false,
        view: crate::track::net::View::Planned, own: [&[], &[]],
    };
    let cy = a.w.net.route_cycle(&cr_open).expect("open cycle turning on tail behind First");
    assert!((a.w.net.cycle_cost(&cr_open, &cy.runs).unwrap() - cy.cost_s).abs() < 1e-6, "tail-turn open cycle_cost matches router");
    let runs_data = crate::track::runs::autofill(&a.w.net, &[vec![], vec![]], &[s.first, s.mid], false, crate::track::runs::PathHint::Run0(&cy.runs[0], Some(&cy.runs[1])));
    let d = LineData {
        rows: 0, x: Default::default(), symbol: String::new(), trains: None, auto: None, name: "O".into(), colour: 0,
        stops: vec![s.first, s.mid], path: cy.runs[0].clone(), tph: [6.0, 3.0, 1.0],        cars: 0, pick: Default::default(), bus: None, ferry: None, group: 0, group_name: String::new(), group_look: Default::default(),
        outer: vec![], day: 0, one_way: false, loop_kind: LoopKind::None, limit: 0, weekend: Default::default(),
        only: vec![], fare_dist: false, exact: false, circuit: crate::track::net::Circuit::new(runs_data), xo_drops: vec![], xo_taken: vec![], back: Some(RoutedBack { path: cy.runs[1].clone() }),
    };
    a.w.net.set_line(l, Some(d)).unwrap();
    a.w.reload();
    let r0 = &a.w.svc.lines[l as usize].runs[0];
    assert!(r0.ends.iter().any(|x| r0.nodes[x.0 as usize] == s.tail_end && x.3), "tail_end marked as run end's own turn: {:?}", r0.ends);
    assert!(r0.end_back.is_some(), "return pass through First still dwells (`end_back`)");
    assert_eq!(a.line_dwell_split(l), [30.0, 180.0], "only First uses its turnaround");
    assert_eq!(a.w.svc.lines[l as usize].close_stands(), [30.0, 180.0]);
    let terms: Vec<u32> = (0..a.w.svc.cap.res.len())
        .filter(|&r| a.w.svc.cap.res[r].kind == ResKind::Terminus && a.w.svc.cap.users_of(r).iter().any(|u| u.owner && u.line == l))
        .map(|r| a.w.svc.cap.res[r].node)
        .collect();
    assert!(!terms.contains(&s.tail_end), "no terminus at tail_end: {terms:?}");
    let rt_180 = a.w.svc.lines[l as usize].round_trip[0];
    let d = a.w.net.odd_stand(l, |s| s.1 = 300.0);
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
    let cr_neg = CycleRuns {
        runs: [&stops, &back_stops],
        vias: [&[], &[]],
        one_way: false,
        tram: false, motion: Default::default(),
        line: Some(l),
        turn_s: TurnCosts { terminus_s: 180.0, dwell_s: 30.0 },
        exact: [&[], &[]],
        lap: LapMode::default(),
        no_partway: false,
        is_exact: false,
        view: crate::track::net::View::Planned, own: [&[], &[]],
    };
    let cy = a.w.net.route_cycle(&cr_neg).expect("cycle reversing at tail_end after First");
    assert!(cy.runs[0].iter().any(|&p| a.w.net.path_nodes(p).1 == s.tail_end), "run 0 reverses at tail_end after First");
    assert!(a.w.net.end_turns(a.w.net.shunt_m(&cr_neg.runs), &stops, &cy.runs[0], LoopKind::None, None).is_empty(), "passing First clears fresh: tail_end is partway");
    assert!((a.w.net.cycle_cost(&cr_neg, &cy.runs).unwrap() - cy.cost_s).abs() < 1e-6, "negative-case cycle_cost matches router");
}

/// Line `l` with its run `r` ending on its last station's platform for the other way, as a pick there moves it, so
/// trains pass the station, turn beyond it and stop on the way back.
fn stop_after_turning(a: &mut TrackApi, l: u32, r: usize) {
    use crate::track::net::{CycleInput, View};
    let mut d = a.w.net.line_data(l).unwrap();
    let arriving = *[&d.path, &d.back.as_ref().expect("a routed way back").path][r].last().unwrap();
    let (last, side) = (d.circuit.runs()[r].len() - 1, a.w.net.arrive_side(arriving).unwrap());
    let node = d.circuit.runs()[r][last].node;
    super::platforms::move_visit(&mut d, (r, last), node, 1 - side, None);
    assert!(CycleInput::on_track(&a.w.net, l, &mut d, View::Planned), "trains reach the other platform: {:?}", d.circuit.runs());
    assert_eq!(a.run(Op::Line { id: l, data: Some(d) }), 0, "{}", a.issues());
    a.settle_owed();
}

/// T-7671: trains that pass First on the way in, turn on the tail behind it and stop on the way back use First's own
/// turnaround there, so everyone disembarks at First and the tail's end limits nothing.
#[test]
fn t7671_a_tail_turn_before_the_stop_is_the_ends_own() {
    use super::test_util::scenes::{teardrop, TeardropShape};
    use crate::track::capacity::ResKind;
    let mut s = teardrop(TeardropShape::default().short_tail());
    super::test_util::auto_off(&mut s.a);
    let l = s.a.new_line_id();
    assert_eq!(s.a.set_line_with_trains(l, &[s.first, s.mid], 4, 2, 2, 0, 0, "Tail".into()), 0, "{}", s.a.issues());
    let after_stop = s.a.w.svc.lines[l as usize].round_trip[0];
    stop_after_turning(&mut s.a, l, 1);
    let ls = &s.a.w.svc.lines[l as usize];
    let back = &ls.runs[1];
    assert_eq!(back.nodes.iter().filter(|&&n| n == s.first).count(), 2, "premise: trains pass First, then stop there: {:?} {:?}", ls.runs[0].nodes, back.nodes);
    assert_eq!(back.ends.iter().map(|x| (back.nodes[x.0 as usize], x.3)).collect::<Vec<_>>(), [(s.tail_end, true)]);
    assert!(ls.runs[0].ends.is_empty() && ls.runs_on(&s.a.w.net, 1), "premise: the turn is before the stop alone");
    assert_eq!(ls.carries_on, [true, false], "round the loop at Mid, everyone off at First");
    assert_eq!(s.a.line_dwell_split(l), [30.0, 180.0]);
    assert_eq!(ls.close_stands(), [30.0, 180.0]);
    let round_trip = ls.round_trip[0];
    assert!(round_trip < after_stop, "one stand at First, where stopping first and turning after stands there twice");
    let cap = &s.a.w.svc.cap;
    let turns: Vec<_> = (0..cap.res.len()).filter(|&r| cap.res[r].kind == ResKind::Terminus).map(|r| (cap.res[r].node, cap.wire_kind(r))).collect();
    assert_eq!(turns, [(s.first, 16)], "First alone is held, and a Terminal is no help to trains that leave it forward");
    let past = Some(crate::track::net::EndWhy::Past);
    assert_eq!((ls.ends[1].why, cap.end_why((0..cap.res.len()).find(|&r| cap.wire_kind(r) == 16).unwrap())), (past, past));
    let d = s.a.w.net.odd_stand(l, |s| s.1 = 300.0);
    s.a.w.apply(Op::Line { id: l, data: Some(d) }).unwrap();
    assert!((s.a.w.svc.lines[l as usize].round_trip[0] - round_trip - 120.0).abs() < 1e-6, "one turnaround at First");

    // A second line stops at First's other platform and turns on the tail after: the two share one turning place, and a
    // Terminal counts both platforms, so the station's limit asks for one until it is there.
    let l2 = s.a.new_line_id();
    assert_eq!(s.a.set_line_with_trains(l2, &[s.first, s.mid], 4, 2, 2, 0, 0, "Both".into()), 0, "{}", s.a.issues());
    s.a.settle_owed();
    let whole = |a: &TrackApi| {
        let cap = &a.w.svc.cap;
        let r = (0..cap.res.len()).find(|&r| cap.res[r].kind == ResKind::Terminus && cap.res[r].node == s.first && cap.users_of(r).len() == 2).expect("both lines turn at First");
        (cap.wire_kind(r), cap.users_of(r).iter().map(|u| u.occ).sum::<f64>())
    };
    let (kind, held) = whole(&s.a);
    assert_eq!(kind, 3, "a Terminal helps two platforms' trains");
    assert_eq!(s.a.set_station_upgrade(&[s.first], crate::track::upgrades::TERMINAL, true), 0, "{}", s.a.issue_text());
    let (kind, held_after) = whole(&s.a);
    assert!(kind == 16 && held_after < held - 200.0, "the Terminal took a place's worth off: {held} -> {held_after}, kind {kind}");
}

/// T-7671: A and C sit on two branches of a switch whose stem ends at X, so trains reverse at X between them both ways,
/// and turn at Y beyond C before stopping there. Y is C's own turn; X, the first reversal after C, isn't.
#[test]
fn t7671_a_switchback_before_an_end_keeps_its_turnaround() {
    use crate::track::capacity::ResKind;
    let mut w = world();
    let [j, x, a_st, c, y] = [(0.0, 0.0), (-100.0, 0.0), (2000.0, 900.0), (2000.0, -900.0), (2500.0, -1200.0)].map(|(x, y)| node(&mut w, x, y, 0));
    for (m, n, pis) in [(x, j, &[][..]), (j, a_st, &[(500.0, 0.0)]), (j, c, &[(500.0, 0.0)]), (c, y, &[])] {
        single(&mut w, m, n, pis, 0).unwrap();
    }
    for n in [a_st, c] {
        node_station(&mut w, n, 200);
    }
    let mut a = api();
    a.w = w;
    super::test_util::auto_off(&mut a);
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &[a_st, c], 4, 2, 2, 0, 0, "L".into()), 0, "{}", a.issues());
    stop_after_turning(&mut a, l, 0);
    let ls = &a.w.svc.lines[l as usize];
    let ends = [0, 1].map(|r| ls.runs[r].ends.iter().map(|e| (ls.runs[r].nodes[e.0 as usize], e.3)).collect::<Vec<_>>());
    assert_eq!(ends, [vec![(x, false), (y, true)], vec![(x, false)]], "{:?} {:?}", ls.runs[0].nodes, ls.runs[1].nodes);
    assert_eq!(ls.carries_on, [false; 2]);
    assert_eq!(ls.ends.each_ref().map(|e| e.why), [None; 2], "one-track stations have no second platform to give a reason for");
    assert_eq!(a.line_dwell_split(l), [0.0, 4.0 * 180.0], "A, C and X each way");
    let cap = &a.w.svc.cap;
    let mut turns: Vec<_> = (0..cap.res.len()).filter(|&r| cap.res[r].kind == ResKind::Terminus).map(|r| (cap.res[r].node, cap.wire_kind(r), cap.users_of(r).len())).collect();
    turns.sort_unstable();
    let mut want = [(x, 15, 2), (a_st, 3, 1), (c, 16, 1)];
    want.sort_unstable();
    assert_eq!(turns, want);
}

/// T-5788 (stage B): a balloon's first stop stands where trains arrive (`came_in` returns the lap's own last entry):
/// (1) on `teardrop_tail`, `settle_auto` settles First to the arrival side (opposite the leaving side), I2 holds with
/// First Pinned on the arrival side and catches First Pinned on the leaving side, and `move_visit` moves First and
/// its closing twin together;
/// (2) on a node-station First between two pieces, `stop_stands_in` places First's stand point on the arriving piece
/// and track.
#[test]
fn t5788_balloon_first_stop_stands_at_arrival() {
    use crate::track::net::{path_edge, path_key, CycleRuns, LapMode, LineData, TurnCosts};
    use crate::track::runs::{Pin, RunStop};
    let make_balloon = |a: &mut TrackApi, stops: &[u32], name: &str| -> (u32, Vec<PathEntry>) {
        let id = a.w.net.alloc_line();
        let cr = CycleRuns {
            runs: [stops, &[]],
            vias: [&[], &[]],
            one_way: true,
            tram: false, motion: Default::default(),
            line: Some(id),
            turn_s: TurnCosts { terminus_s: 180.0, dwell_s: 30.0 },
            exact: [&[], &[]],
            lap: LapMode::Balloon,
            no_partway: false,
            is_exact: false,
            view: crate::track::net::View::Planned, own: [&[], &[]],
        };
        let cy = a.w.net.route_cycle(&cr).expect("balloon lap");
        let lap = cy.runs[0].clone();
        let mut runs_data = crate::track::runs::autofill(&a.w.net, &[vec![], vec![]], stops, true, crate::track::runs::PathHint::Stops(&lap));
        crate::track::runs::settle_auto(&a.w.net, &mut runs_data, &[lap.clone(), vec![]], true, false, &Default::default());
        let d = LineData {
            rows: 0, x: Default::default(), symbol: String::new(), trains: None, auto: None, name: name.into(), colour: 0,
            stops: stops.to_vec(), path: lap.clone(), tph: [6.0, 3.0, 1.0],            cars: 0, pick: Default::default(), bus: None, ferry: None, group: 0, group_name: String::new(), group_look: Default::default(),
            outer: vec![], day: 0, one_way: true, loop_kind: LoopKind::Balloon, limit: 0, weekend: Default::default(),
            only: vec![], fare_dist: false, exact: false, circuit: crate::track::net::Circuit::new(runs_data), xo_drops: vec![], xo_taken: vec![], back: None,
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

    // A pick at First is a pick at its closing stop.
    let mut picked = s.a.w.net.line_data(id).unwrap();
    super::platforms::move_visit(&mut picked, (0, 0), s.first, arr_side, Some(1));
    let tw = picked.circuit.runs();
    let last_i = tw[0].len() - 1;
    assert_eq!(tw[0][0], RunStop::pinned(s.first, arr_side, Some(1)));
    assert_eq!(tw[0][last_i], RunStop::pinned(s.first, arr_side, Some(1)), "closing stop moves with First on a balloon");

    // Pin First on the arrival side: I2 holds.
    let mut d = s.a.w.net.line_data(id).unwrap();
    d.circuit.change_stop(0, 0, |s| (s.pin, s.side) = (Pin::Pinned, arr_side));
    s.a.w.net.set_line(id, Some(d.clone())).unwrap();
    assert!(!s.a.w.net.stops_off_path(id) && s.a.w.net.line_breaks(id).is_empty(), "I2 holds with First Pinned on arrival side");

    // Pin First on the leaving side: I2 catches it.
    s.a.allow_invariant_breaks();
    d.circuit.change_stop(0, 0, |s| (s.pin, s.side) = (Pin::Pinned, leave_side));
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
    let st = StationData { platform: 120, name: "First".into(), named: false, built: false, off: false, upgrades: 0, berth: None, day: 0, one: 0, fare: 0, own: String::new(), road: None, at: Default::default(), id: None };
    crate::track::tests::set_old_station(&mut a2.w, f2, st);
    a2.w.reload_with(false, true);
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

pub(crate) fn end_loop() -> (super::test_util::scenes::TeardropTail, u32) {
    use super::test_util::scenes::{teardrop, TeardropShape};
    let mut s = teardrop(TeardropShape::default());
    let id = s.a.new_line_id();
    let stops = [s.first, s.mid, s.k, s.mid, s.first];
    assert_eq!(
        s.a.set_line_with_trains(id, &stops, 6, 4, 2, 0, 0, "B".into()),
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
    assert_ne!(s.a.set_line_daily_count(id, 1, 2, false), 0);
    assert_ne!(s.a.step_line_daily_count(id, 1, 1, false), 0);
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
    // Without the loop's own station the track says what is left: trains that turn back at the last stop make an open line,
    // past a crossover too, and those that go round to turn are a loop still. The click and the list agree.
    for stem in ["short", "long", "stop out", "stop back"] {
        for picked in [false, true] {
            for crossover in [false, true] {
                for one_way in [false, true] {
                    end_loop_without_its_station(stem, picked, crossover, one_way);
                }
            }
        }
    }
    end_loop_with_stops_past_one_laps_end();
    an_exact_end_loop_without_its_first_station();
    clicks_on_an_exact_end_loop();
}

/// An exact end loop whose first station goes ends at the next one's platform for trains coming home, whichever of its two
/// the player picked: at the other, trains would pass it and turn round to stop (T-8239). The stops come off by the two
/// calls clicks make, not by a click: `only_clicked_changed` holds that no click drops another station's stop.
fn an_exact_end_loop_without_its_first_station() {
    use crate::track::runs::Pin;
    for (one_way, picked_out, by_visits) in (0..8).map(|k| (k & 1 > 0, k & 2 > 0, k & 4 > 0)) {
        let case = format!("one way {one_way}, picked out {picked_out}, by visits {by_visits}");
        let (mut s, l) = end_loop();
        let a = &mut s.a;
        if one_way { assert_eq!(a.set_line_one_way(l, true), 0, "{}", a.issues()); }
        assert_eq!(a.set_line_exact(l, true), 0, "{}", a.issues());
        let mut d = a.w.net.line_data(l).unwrap();
        let home = d.circuit.runs()[0][3];
        let laps = if one_way { 1 } else { 2 };
        for r in 0..laps {
            for (i, picked) in [(1, picked_out), (3, !picked_out)] {
                d.circuit.change_stop(r, i, |s| s.pin = if picked { Pin::Pinned } else { Pin::Auto });
            }
        }
        let ends: Vec<_> = (0..laps).flat_map(|r| [(r, 0), (r, 4)]).collect();
        assert!(if by_visits { d.drop_visits(&a.w.net, &ends) } else { d.drop_stops(&a.w.net, |_, _, x| x.serves != s.first) });
        assert_eq!(a.commit_line(l, d, vec![], super::crossovers::EditKind::Removal, true).unwrap_or(0), 0, "{case}: {}", a.issues());
        for run in &a.w.net.line_runs(l)[..laps] {
            assert_eq!(run.iter().map(|x| x.node).collect::<Vec<_>>(), [s.mid, s.k, s.mid], "{case}");
            assert!(run[0].same_plat(&home) && run[2].same_plat(&home), "{case}: {run:?}");
        }
        assert!(!a.w.net.line_path(l).is_empty() && !a.line_broken(l), "{case}: {}", a.issues());
        assert!(a.w.net.path_reversals(a.w.net.line_path(l)).is_empty(), "{case}: no turn on the way");
    }
}

/// `stem`: the stations before the loop, two or with one between, which on "stop out" and "stop back" has a platform for that
/// way alone. `picked`: the player chose the last one's platform on the way out. `one_way`: the loop is run one way.
fn end_loop_without_its_station(stem: &str, picked: bool, crossover: bool, one_way: bool) {
    use super::test_util::scenes::{piece_near, station_named, teardrop, TeardropShape, TEMPLATE_SIDE};
    let case = format!("{stem}, picked {picked}, crossover {crossover}, one way {one_way}");
    let mut s = teardrop(TeardropShape::default());
    let a = &mut s.a;
    let (mut out, mut back) = (vec![s.first, s.mid], vec![s.mid, s.first]);
    if stem != "short" {
        let e = piece_near(a, 1500.0, 0.0);
        let code = if stem == "long" {
            a.add_station_as(3, e, 1500.0, 0.0, 120, "Near".into(), TEMPLATE_SIDE, 2, 1500.0, 0.0)
        } else {
            a.set_station_one(&[1500.0, if stem == "stop out" { -10.0 } else { 10.0 }]);
            a.add_station(2, e, 1500.0, 0.0, 120, "Near".into())
        };
        a.set_station_one(&[]);
        assert_eq!(code, 0, "{}", a.issues());
        let near = station_named(a, "Near");
        if stem != "stop back" { out.insert(1, near); }
        if stem != "stop out" { back.insert(1, near); }
    }
    if crossover { crossover_before_the_loop(a); }
    if a.blueprint_cost() > 0.0 { assert_eq!(a.construct_all(), 0, "{}", a.issues()); }
    let l = a.new_line_id();
    let there_and_back: Vec<u32> = out.iter().copied().chain([s.k]).chain(back.iter().copied()).collect();
    let clicked = stem.starts_with("stop") && !one_way;
    let list = if clicked { vec![s.first, s.mid, s.k, s.mid, s.first] } else { there_and_back };
    assert_eq!(a.set_line_with_trains(l, &list, 6, 4, 2, 0, 0, "B".into()), 0, "{}", a.issues());
    if clicked { let near = station_named(a, "Near"); assert_eq!(a.add_stop(l, near), 0, "{}", a.issues()); }
    if one_way { assert_eq!(a.set_line_one_way(l, true), 0, "{}", a.issues()); }
    if picked {
        let mut d = a.w.net.line_data(l).unwrap();
        d.circuit.change_stop(0, out.len() - 1, |s| s.pin = crate::track::runs::Pin::Pinned);
        a.w.net.set_line(l, Some(d)).unwrap();
    }
    let opens = stem == "short" || crossover;
    let mut without = a.w.net.line_stops(l).to_vec();
    without.retain(|&x| x != s.k);
    without.dedup();
    for by_list in [false, true] {
        // (a list set by hand can't say which way makes a stop on one track)
        if by_list && stem.starts_with("stop") { continue; }
        let code = if by_list { a.set_stops(l, &without) } else { a.take_stop(l, s.k) };
        assert_eq!(code, 0, "{}", a.issues());
        assert!(!a.line_broken(l), "{case}, list {by_list}: {}", a.issues());
        let runs = a.w.net.line_runs(l).each_ref().map(|r| r.iter().map(|s| s.node).collect::<Vec<_>>());
        if opens {
            assert_eq!(runs, [out.clone(), back.clone()], "{case}, list {by_list}: out and back");
        } else {
            assert_eq!((runs[0].first() == runs[0].last(), runs[1].is_empty()), (true, one_way), "{case}, list {by_list}: a loop still");
            assert!(without.iter().all(|st| a.w.net.line_stops(l).contains(st)), "{case}, list {by_list}: every stop left");
        }
        assert_eq!(a.w.net.line_runs(l)[0].iter().any(|s| s.is_pinned()), picked, "{case}, list {by_list}: the platform picked");
        assert_eq!(a.undo(), 0);
    }
}

/// On `teardrop`, after its stem's last station.
fn crossover_before_the_loop(a: &mut TrackApi) {
    let [e0, e1] = [2050.0, 2250.0].map(|x| super::test_util::scenes::piece_near(a, x, 0.0));
    a.set_route_join(&[2050.0, 2.0, 2250.0, -2.0]);
    assert_eq!(a.add_route(&[2.0, e0 as f64, 2050.0, 0.0, 0.0, 2.0, e1 as f64, 2250.0, 0.0, 0.0], &[], 1, false), 0, "{}", a.issues());
    a.set_route_join(&[]);
}

/// T-8232: without its loop station a line ends where trains turn back on both laps, or on the lap that makes every stop;
/// where each lap has a stop the other one's end would lose, it stays a loop. `H` is first on the stem, then `G`.
fn end_loop_with_stops_past_one_laps_end() {
    use super::test_util::scenes::{piece_near, station_named, teardrop, TeardropShape, TEMPLATE_SIDE};
    let (out, back) = (-10.0, 10.0);
    // whether a station both ways serve comes before them, the way each of `F`, `H` and `G` is served, and the runs left
    let cases: [(bool, [Option<f64>; 3], [&str; 2]); 6] = [
        (false, [None, Some(back), Some(out)], ["A G A", "A H A"]),
        (false, [Some(out), None, Some(back)], ["A F A", "A G A"]),
        (true, [None, None, Some(back)], ["A B G", "G B A"]),
        (true, [None, None, Some(out)], ["A B G", "G B A"]),
        (true, [None, Some(out), Some(back)], ["A B H B A", "A B G B A"]),
        (true, [Some(back), None, None], ["A B", "B F A"]),
    ];
    // (trains keeping left, the platforms on the other side serve each way)
    for ((both, sides, left), right_hand) in cases.into_iter().flat_map(|case| [(case, true), (case, false)]) {
        let mut s = teardrop(TeardropShape::default());
        let a = &mut s.a;
        if !right_hand { let _ = a.flip_right_hand(); }
        let mut stops = vec![s.first];
        if both {
            let e = piece_near(a, 1300.0, 0.0);
            assert_eq!(a.add_station_as(3, e, 1300.0, 0.0, 60, "B".into(), TEMPLATE_SIDE, 2, 1300.0, 0.0), 0, "{}", a.issues());
            stops.push(station_named(a, "B"));
        }
        let mut ones = vec![];
        for ((x, name), side) in [(900.0, "F"), (1500.0, "H"), (1900.0, "G")].into_iter().zip(sides) {
            let Some(side) = side else { continue };
            let e = piece_near(a, x, 0.0);
            a.set_station_one(&[x, if right_hand { side } else { -side }]);
            assert_eq!(a.add_station(2, e, x, 0.0, 60, name.into()), 0, "{}", a.issues());
            a.set_station_one(&[]);
            ones.push(station_named(a, name));
        }
        crossover_before_the_loop(a);
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        let l = a.new_line_id();
        let list: Vec<u32> = stops.iter().copied().chain([s.k]).chain(stops.iter().rev().copied()).collect();
        assert_eq!(a.set_line_with_trains(l, &list, 6, 4, 2, 0, 0, "L".into()), 0, "{}", a.issues());
        for &one in &ones { assert_eq!(a.add_stop(l, one), 0, "{}", a.issues()); }
        let name = |a: &TrackApi, n: u32| if n == s.first { "A".to_string() } else { a.w.net.station_name(n).to_string() };
        let named = |a: &TrackApi| a.w.net.line_runs(l).each_ref().map(|r| r.iter().map(|s| name(a, s.node)).collect::<Vec<_>>().join(" "));
        // a platform the player picked at B, on each lap and each way over the stem, is still that way's
        let picks: Vec<(usize, usize)> = if both { (0..2).flat_map(|lap| [(lap, 0), (lap, 1)]).collect() } else { vec![] };
        for pick in std::iter::once(None).chain(picks.into_iter().map(Some)) {
            if let Some((lap, way)) = pick {
                let mut d = a.w.net.line_data(l).unwrap();
                d.circuit.each_stop(|s| s.pin = crate::track::runs::Pin::Auto);
                let at: Vec<usize> = d.circuit.runs()[lap].iter().enumerate().filter(|(_, x)| x.serves == stops[1]).map(|(i, _)| i).collect();
                d.circuit.change_stop(lap, at[way], |s| s.pin = crate::track::runs::Pin::Pinned);
                a.w.net.set_line(l, Some(d)).unwrap();
            }
            assert_eq!(a.take_stop(l, s.k), 0, "{}", a.issues());
            let runs = named(a);
            assert_eq!(runs, left, "{pick:?}, right hand {right_hand}");
            assert!(!a.line_broken(l), "{runs:?}: {}", a.issues());
            // (each stop of either way has its own place in the line's list)
            for r in 0..2 {
                let mut list = a.w.net.line_stops(l).to_vec();
                if r == 1 { list.reverse(); }
                let mut rows = list.iter();
                assert!(a.w.net.line_runs(l)[r].iter().all(|s| rows.any(|&x| x == s.serves)), "{runs:?}: way {r} in {:?}", a.w.net.line_stops(l).iter().map(|&n| name(a, n)).collect::<Vec<_>>());
            }
            if pick.is_none() && left == ["A B H B A", "A B G B A"] {
                let mut copy = api();
                assert!(copy.load(&a.save()));
                an_old_list_is_put_right_on_load(&mut copy, l, [stops[0], ones[1], stops[1], ones[0], stops[1], stops[0]]);
            }
            if let Some((lap, way)) = pick {
                let run = &a.w.net.line_runs(l)[if runs[0].ends_with('A') { lap } else { way }];
                let picked = run.iter().filter(|x| x.serves == stops[1] && x.is_pinned()).count();
                // (the station where trains turn back has the platform they come in at)
                assert_eq!(picked, usize::from(way == 0 || !runs[0].ends_with('B')), "{runs:?}, picked on lap {lap}, way {way}: {run:?}");
            }
            assert_eq!(a.undo(), 0);
        }
    }
}

/// T-8065: an older build stored line `l`'s stops in the order `old`, which is not its way back's. Loading puts the list
/// right, with the route and a waypoint on the way back where they were, and a rename then moves nothing.
fn an_old_list_is_put_right_on_load(a: &mut TrackApi, l: u32, old: [u32; 6]) {
    let state = |a: &TrackApi| {
        let d = a.w.net.line_data(l).unwrap();
        assert!(!a.line_broken(l) && a.w.svc.lines[l as usize].running, "{}", a.line_issue(l));
        let stops = d.circuit.runs().each_ref().map(|r| r.iter().map(|s| s.serves).collect::<Vec<_>>());
        (d.stops.clone(), stops, a.w.net.line_vias(l).to_vec(), d.path, d.back)
    };
    let e = super::test_util::scenes::piece_near(a, 1100.0, 0.0);
    let back = a.w.net.back_path(l).unwrap();
    let key = back.iter().rev().copied().find(|&p| path_edge(p) == e).map(crate::track::net::path_key).unwrap();
    let slot = a.w.net.edge_recs[e as usize].slot_of(key).unwrap() as u32;
    let last = a.w.net.line_runs(l)[1].len() as u32 - 2;
    assert_eq!(a.put_via(l, e, slot, 0.5, None, Some(super::test_util::place_of(a, l, 1, last)), false), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let right = state(a);
    assert_eq!(right.2.iter().map(|v| v.run).collect::<Vec<_>>(), [1], "premise: a waypoint on the way back");
    assert_ne!(right.0, old, "premise: another order");
    let mut d = a.w.net.line_data(l).unwrap();
    d.stops = old.to_vec();
    a.w.net.put_line_with_service(l, Some(d), false).unwrap();
    let mut b = api();
    assert!(b.load(&a.save()));
    assert_eq!(state(&b), right, "loaded");
    assert_eq!(b.set_line_look(l, "Renamed".into(), 1), 0, "{}", b.issues());
    assert_eq!(state(&b), right, "renamed");
}

/// T-8232: on an exact end loop a click puts the stop in each lap at that lap's own quickest place, and a shift-click takes
/// it off one lap: every other stop and waypoint stays where it is.
fn clicks_on_an_exact_end_loop() {
    use crate::track::runs::RunStop;
    use super::test_util::scenes::{piece_near, station_named, teardrop, TeardropShape, TEMPLATE_SIDE};
    let mut s = teardrop(TeardropShape::default());
    let a = &mut s.a;
    let [x, b, c] = [(1000.0, "X"), (1300.0, "B"), (1700.0, "C")].map(|(at, name)| {
        let e = piece_near(a, at, 0.0);
        assert_eq!(a.add_station_as(3, e, at, 0.0, 60, name.into(), TEMPLATE_SIDE, 2, at, 0.0), 0, "{}", a.issues());
        station_named(a, name)
    });
    a.set_station_one(&[1900.0, -10.0]);
    let e = piece_near(a, 1900.0, 0.0);
    assert_eq!(a.add_station(2, e, 1900.0, 0.0, 60, "W".into()), 0, "{}", a.issues());
    a.set_station_one(&[]);
    let w = station_named(a, "W");
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let exact_line = |a: &mut TrackApi, stops: &[u32]| {
        let l = a.new_line_id();
        assert_eq!(a.set_line_with_trains(l, stops, 6, 4, 2, 0, 0, "L".into()), 0, "{}", a.issues());
        assert_eq!(a.set_line_exact(l, true), 0, "{}", a.issues());
        l
    };
    let runs = |a: &TrackApi, l: u32| {
        assert!(!a.line_broken(l), "{}", a.issues());
        a.w.net.line_runs(l).each_ref().map(|r| r.iter().map(|s| s.node).collect::<Vec<_>>())
    };
    // the loop starts at X in both laps, with nothing between it and K on the way out
    let l = exact_line(a, &[s.first, s.k, s.first]);
    let mut d = a.w.net.line_data(l).unwrap();
    d.circuit.update_runs(&a.w.net, |laps| for lap in laps {
        let stop = RunStop::pinned(x, 0, a.w.net.side_places(x, 0).first().copied());
        *lap = vec![stop, lap[1], lap[0], stop];
    });
    assert_eq!(a.commit_line(l, d, vec![], super::crossovers::EditKind::Add, true).unwrap_or(0), 0, "{}", a.issues());
    assert_eq!(runs(a, l), [vec![x, s.k, s.first, x], vec![x, s.k, s.first, x]], "premise");
    assert_eq!(a.toggle_stop(l, b), 0, "{}", a.issues());
    assert_eq!(runs(a, l), [vec![x, b, s.k, s.first, x], vec![x, s.k, b, s.first, x]], "B clicked again");
    // a stop only one lap makes stays when another becomes one way
    let l = exact_line(a, &[s.first, b, c, s.k, c, b, s.first]);
    assert_eq!(a.toggle_stop(l, w), 0, "{}", a.issues());
    let was = runs(a, l);
    assert_eq!([0, 1].map(|r| was[r].contains(&w)), [false, true]);
    assert_eq!(a.one_way_stop(l, c), 0, "{}", a.issues());
    assert_eq!(runs(a, l), [vec![s.first, b, s.k, c, b, s.first], was[1].clone()], "C one way");
    // a waypoint on the way out is still on the way out when the stem grows
    let l = exact_line(a, &[b, s.k, b]);
    let e = piece_near(a, 600.0, 0.0);
    assert_eq!(a.add_line_via(l, e, 1, 0.5), 0, "{}", a.issues());
    let hop = |a: &TrackApi| a.w.net.line_vias(l).iter().map(|v| (v.run, v.hop)).collect::<Vec<_>>();
    assert_eq!(hop(a), [(0, (b, s.k))]);
    assert_eq!(a.toggle_stop(l, x), 0, "{}", a.issues());
    assert_eq!(runs(a, l), [vec![x, s.k, b, x], vec![x, s.k, b, x]], "X past the end");
    assert_eq!(hop(a), [(0, (x, s.k))]);
    // T-8498: so it does by the platform whose arrow points back to the loop, where the stem ends just past the station
    let mut t = teardrop(TeardropShape::default());
    let a = &mut t.a;
    let tail = piece_near(a, 200.0, 0.0);
    assert_eq!(a.delete_pieces(&[tail], &[]), 0, "{}", a.issues());
    let e = piece_near(a, 435.0, 0.0);
    assert_eq!(a.add_station_as(3, e, 435.0, 0.0, 60, "X".into(), TEMPLATE_SIDE, 2, 435.0, 0.0), 0, "{}", a.issues());
    let x = station_named(a, "X");
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let l = exact_line(a, &[t.first, t.k, t.first]);
    let side = (0..2u8).find(|&side| a.w.net.side_heading(x, side).is_some_and(|h| h.cos() > 0.0)).unwrap();
    let place = a.w.net.side_places(x, side)[0];
    super::tests::exact_tests::click_as_hovered(a, l, x, side, place);
    let placed = a.w.net.line_runs(l).each_ref().map(|r| r.iter().map(|s| (s.node, s.side, s.place)).collect::<Vec<_>>());
    assert!(!a.line_broken(l), "X is {x}, clicked at {side}, {place}: {placed:?}");
    assert_eq!(runs(a, l), [vec![x, t.k, t.first, x], vec![x, t.k, t.first, x]]);
    assert!(placed.iter().flatten().filter(|s| s.0 == x).all(|s| s.2 == Some(place)), "{placed:?}");
    // with the stem longer again, trains stop there on the way out, as the arrow says
    let joint = super::test_util::node_near(a, 400.0, 0.0);
    assert_eq!(a.add_route(&super::test_util::ends(super::test_util::at_node(a, joint), super::test_util::free(-1200.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    let e = piece_near(a, -600.0, 0.0);
    assert_eq!(a.add_station_as(3, e, -600.0, 0.0, 60, "Y".into(), TEMPLATE_SIDE, 2, -600.0, 0.0), 0, "{}", a.issues());
    let y = station_named(a, "Y");
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert_eq!(a.toggle_stop(l, y), 0, "{}", a.issues());
    assert_eq!(runs(a, l), [vec![y, x, t.k, t.first, y], vec![y, x, t.k, t.first, y]], "Y past X");
    assert!(a.w.net.line_runs(l).iter().all(|r| r[1].is_pinned() && r[1].same_plat(&RunStop::pinned(x, side, Some(place)))), "{:?}", a.w.net.line_runs(l));
    // a station on the stem gets a stop on the way out and one on the way home, one in each lap, and a click off takes both;
    // a platform of it gets the one stop
    let past_middle = TeardropShape { stem_len: 1200.0, loop_scale: 4.0, ..Default::default() };
    let short = TeardropShape { stem_len: 2100.0, ..Default::default() };
    for (shape, at) in [(TeardropShape::default(), 800.0), (TeardropShape::default(), 3000.0), (past_middle, 1200.0), (short, 1900.0)] {
        let mut t = teardrop(shape);
        let a = &mut t.a;
        let e = piece_near(a, at, 0.0);
        assert_eq!(a.add_station_as(3, e, at, 0.0, 60, "B".into(), TEMPLATE_SIDE, 2, at, 0.0), 0, "{}", a.issues());
        let b = station_named(a, "B");
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        let l = exact_line(a, &[t.first, t.k, t.first]);
        let was = runs(a, l);
        assert_eq!(was, [vec![t.first, t.k, t.first], vec![t.first, t.k, t.first]]);
        let case = format!("stem {}, B at {at}", shape.stem_len);
        assert_eq!(a.toggle_stop(l, b), 0, "{case}: {}", a.issues());
        assert_eq!(runs(a, l), [vec![t.first, b, t.k, t.first], vec![t.first, t.k, b, t.first]], "{case}");
        assert_eq!(a.toggle_stop(l, b), 0, "{case}: {}", a.issues());
        assert_eq!(runs(a, l), was, "{case}: off again");
        for side in [0, 1] {
            let place = a.w.net.side_places(b, side)[0];
            assert_eq!(a.platform_stop(l, b, side as u32, place as u32), 0, "{case}: {}", a.issues());
            let one = runs(a, l);
            assert_eq!(one.iter().flatten().filter(|&&n| n == b).count(), 1, "{case}, platform {side}: {one:?}");
            assert_eq!(a.platform_stop(l, b, side as u32, place as u32), 0, "{case}: {}", a.issues());
            assert_eq!(runs(a, l), was, "{case}, platform {side}: off again");
        }
    }
    // also past the last stop, where trains pass it out and home between the same two stops
    let mut t = teardrop(TeardropShape::default());
    let a = &mut t.a;
    let [c, x] = [(800.0, "C"), (2000.0, "D")].map(|(at, name)| {
        let e = piece_near(a, at, 0.0);
        assert_eq!(a.add_station_as(3, e, at, 0.0, 60, name.into(), TEMPLATE_SIDE, 2, at, 0.0), 0, "{}", a.issues());
        station_named(a, name)
    });
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let l = exact_line(a, &[t.first, t.k, t.first]);
    for stop in [c, t.k] { assert_eq!(a.toggle_stop(l, stop), 0, "{}", a.issues()); }
    let was = runs(a, l);
    assert_eq!(was, [vec![t.first, c, t.first], vec![t.first, c, t.first]], "premise: no stop on the loop itself");
    assert_eq!(a.toggle_stop(l, x), 0, "{}", a.issues());
    assert_eq!(runs(a, l), [vec![t.first, c, x, t.first], vec![t.first, x, c, t.first]]);
    let side = |r: usize, n: u32| a.w.net.line_runs(l)[r].iter().find(|s| s.node == n).unwrap().side;
    assert_eq!([0, 1].map(|r| side(r, x)), [0, 1].map(|r| side(r, c)), "D's platforms are C's: out in the first lap, home in the second");
    assert_ne!(side(0, x), side(1, x));
    assert_eq!(a.toggle_stop(l, x), 0, "{}", a.issues());
    assert_eq!(runs(a, l), was, "off again");
    // where the second lap stops at C on the way out too, D comes after a waypoint on the loop, as its trains pass them
    let mut d = a.w.net.line_data(l).unwrap();
    d.circuit.update_runs(&a.w.net, |laps| laps[1][1] = laps[0][1]);
    d.circuit.insert_via(1, 1, 0, crate::track::vias::TrackSpot { piece: t.loop_out, key: 1, s: 300.0 });
    assert_eq!(a.commit_line(l, d, vec![], super::crossovers::EditKind::Add, true).unwrap_or(0), 0, "{}", a.issues());
    let vias = |a: &TrackApi| a.w.net.line_vias(l).iter().map(|v| (v.run, v.hop)).collect::<Vec<_>>();
    assert_eq!((runs(a, l), vias(a)), (was.clone(), vec![(1, (c, t.first))]), "premise");
    assert_eq!(a.toggle_stop(l, x), 0, "{}", a.issues());
    assert_eq!((runs(a, l), vias(a)), ([vec![t.first, c, x, t.first], vec![t.first, c, x, t.first]], vec![(1, (c, x))]));
    let side = |r: usize, n: u32| a.w.net.line_runs(l)[r].iter().find(|s| s.node == n).unwrap().side;
    assert_eq!([side(1, c), side(0, x), side(1, x)], [side(0, c), side(0, c), 1 - side(0, c)]);
    // a waypoint past the end of the stem, a Terminal: the lap that has it turns past there
    let mut t = teardrop(TeardropShape::default());
    let a = &mut t.a;
    assert_eq!(a.set_station_upgrade(&[t.first], crate::track::upgrades::TERMINAL, true), 0, "{}", a.issues());
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &[t.first, t.k, t.first], 6, 4, 2, 0, 0, "L".into()), 0, "{}", a.issues());
    super::test_util::light_all_ends(a);
    assert_eq!(a.set_line_exact(l, true), 0, "{}", a.issues());
    a.settle_owed();
    let was = a.w.net.line_runs(l).clone();
    assert!(a.w.net.line_balloon(l), "premise: an end loop");
    assert!(was.iter().all(|r| r.last().is_some_and(|s| s.node == t.first && s.turns_here() && s.lit.count_ones() == 2)), "premise: both laps' signs lit, {was:?}");
    let net = &a.w.net;
    let off = |e: u32| net.project(e, 550.0, 0.0).1;
    let e = (0..net.edge_count() as u32).filter(|&e| net.edge_ok(e) && !net.is_crossover_single(e)).min_by(|&p, &q| off(p).total_cmp(&off(q))).unwrap();
    let at = net.project(e, 550.0, 0.0).0 / net.edge_len[e as usize];
    assert_eq!(a.add_line_via(l, e, 0, at), 0, "{}", a.issues());
    a.settle_owed();
    let (r, hop, _) = a.w.net.circuit(l).all_vias().next().unwrap();
    let now = runs(a, l);
    assert!([now[r][hop], now[r][hop + 1]].contains(&t.first), "beside the end: {now:?}");
    assert_eq!(a.w.net.line_runs(l)[r].last().unwrap().lit, 0);
    assert_eq!(a.undo(), 0);
    a.settle_owed();
    assert_eq!(*a.w.net.line_runs(l), was);
}

fn load_loop(bytes: &[u8], level: u32) -> TrackApi {
    let mut a = super::test_util::api_no_auto();
    a.set_load_level(level);
    assert!(a.load(bytes));
    a
}

#[test]
fn t6544_end_loop_one_way_track() {
    use super::test_util::scenes::{teardrop, TeardropShape};
    let mut s = teardrop(TeardropShape { loop_tracks: 1, ..Default::default() });
    let a = &mut s.a;
    let stops = [s.first, s.mid, s.k, s.mid, s.first];
    assert_eq!(a.set_edges_oneway(&[s.loop_out], &[1]), 0, "{}", a.issues());
    let id = a.new_line_id();
    assert_eq!(a.set_line_with_trains(id, &stops, 6, 4, 2, 0, 0, "B".into()), 0, "{}", a.issues());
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
    assert!(b.line_one_way(id) && !b.line_broken(id));
    assert_eq!(b.w.net.line_path(id), saved);
    assert_eq!(b.load_changes(&[]), [3, id, 0]);
}

#[test]
fn t6545_end_loop_even_spacing_periods_daily_weekend() {
    use crate::track::params::SLOTS;
    use crate::track::service::lattice_deps_local;

    let (mut s, id) = end_loop();
    // Different weekend trains so weekends exercise `rest_off` (weekdays already have 6/4/2).
    assert_eq!(s.a.set_line_row_weekend(id, vec![4, 2, 2], vec![]), 0, "{}", s.a.issues());
    let check_even = |a: &TrackApi, what: &str| {
        let ls = &a.w.svc.lines[id as usize];
        assert!(ls.loop_meet.is_some(), "{what}: expected loop_meet");
        assert!(a.line_loop_meet(id), "{what}: expected line_loop_meet");
        let lat = a.w.svc.lattice(&a.w.net, id as usize).unwrap();
        // Check every worked slot on weekdays and weekends.
        for (day_kind, tph, off) in [("weekday", lat.tph, lat.off), ("weekend", lat.rest_tph, lat.rest_off)] {
            for lev in 0..SLOTS {
                if !a.w.net.slot_worked(lev) || tph[lev] <= 0.0 {
                    continue;
                }
                let h = 3600.0 / tph[lev] as f64;
                // Stem stops going out: k = 0 (first) and k = 1 (mid).
                for k in [0usize, 1] {
                    let d0 = ls.runs[0].prof[lev].dep[k];
                    let d1 = off[lev] + ls.runs[1].prof[lev].dep[k];
                    let gap = (d1 - d0).rem_euclid(h);
                    assert!(
                        (gap - h / 2.0).abs() < 1.0,
                        "{what} {day_kind} slot {lev} stop {k}: gap={gap:.2}s vs h/2={:.2}s",
                        h / 2.0
                    );
                }
            }
        }
    };
    check_even(&s.a, "explicit fleet");

    // Default fleet (`line_trains == None`) must also space evenly.
    s.a.w.net.line_trains[id as usize] = None;
    check_even(&s.a, "default fleet");

    // Exact daily count (9/day -> 06:00..22:00 every 2 h; half-headway = 1 h = 3600 s), weekdays and weekends.
    for weekend in [false, true] {
        for run in 0..2 {
            assert_eq!(s.a.set_line_daily_count(id, run, 9, weekend), 0, "{}", s.a.issues());
        }
    }
    let lat = s.a.w.svc.lattice(&s.a.w.net, id as usize).unwrap();
    let ls = &s.a.w.svc.lines[id as usize];
    let (mut deps0, mut deps1) = (vec![], vec![]);
    lattice_deps_local(&lat, 0, 0.0, 86400.0, &mut deps0);
    lattice_deps_local(&lat, 1, 0.0, 86400.0, &mut deps1);
    assert_eq!((deps0.len(), deps1.len()), (9, 9));
    let lev0 = s.a.w.net.slots().next().unwrap();
    for k in [0usize, 1] {
        let t0 = ls.runs[0].prof[lev0].dep[k];
        let t1 = ls.runs[1].prof[lev0].dep[k];
        for i in 0..9 {
            let gap = (deps1[i].0 + t1) - (deps0[i].0 + t0);
            assert!((gap - 3600.0).abs() < 60.0, "daily stop {k} dep {i}: gap={gap:.1}s");
        }
    }
    assert_eq!(s.a.set_line_one_way(id, true), 0, "{}", s.a.issues());
    assert!(!s.a.line_loop_meet(id), "one-way end loop has only one set");
}

#[test]
fn t6545_double_ring_both_ways_keeps_zero_offset() {
    use crate::track::params::SLOTS;
    let mut s = super::test_util::scenes::double_ring();
    let id = s.a.new_line_id();
    assert_eq!(
        s.a.set_line_with_trains(id, &[s.st_a, s.st_b, s.st_c, s.st_d, s.st_a], 6, 4, 2, 0, 0, "C".into()),
        0,
        "{}",
        s.a.issues()
    );
    let ls = &s.a.w.svc.lines[id as usize];
    assert!(ls.running && ls.paired());
    assert_eq!(ls.loop_meet, None, "a circle has no shared same-direction track");
    assert!(!s.a.line_loop_meet(id), "a circle has no loop_meet");
    let lat = s.a.w.svc.lattice(&s.a.w.net, id as usize).unwrap();
    assert_eq!(lat.off, [0.0; SLOTS]);
    assert_eq!(lat.rest_off, [0.0; SLOTS]);
}

#[test]
fn t6545_barbell_both_ways_even_at_first_middle_stop() {
    use crate::track::tests::terminals_at_dead_ends;
    let mut w = world();
    let a0 = node(&mut w, -4000.0, 0.0, 0);
    let b = node(&mut w, -2000.0, 0.0, 0);
    let m = node(&mut w, 0.0, 0.0, 0);
    let j = node(&mut w, 250.0, 0.0, 0);
    let k = node(&mut w, 500.0, 180.0, 0);
    let jw = node(&mut w, -4250.0, 0.0, 0);
    let x = node(&mut w, -4500.0, 180.0, 0);
    edge(&mut w, a0, b, &[], 0).unwrap();
    edge(&mut w, b, m, &[], 0).unwrap();
    edge(&mut w, m, j, &[], 0).unwrap();
    edge(&mut w, j, k, &[(300.0, 0.0)], 0).unwrap();
    edge(&mut w, k, j, &[(700.0, 360.0), (875.0, -180.0), (350.0, 0.0)], 0).unwrap();
    edge(&mut w, jw, a0, &[], 0).unwrap();
    edge(&mut w, jw, x, &[(-4300.0, 0.0)], 0).unwrap();
    edge(&mut w, x, jw, &[(-4700.0, 360.0), (-4875.0, -180.0), (-4350.0, 0.0)], 0).unwrap();
    for n in [a0, b, m, k, x] {
        node_station(&mut w, n, 200);
    }
    terminals_at_dead_ends(&mut w);
    let mut a = crate::track::wasm::test_util::api_rich();
    a.w = w;
    let id = a.new_line_id();
    assert_eq!(a.set_line_with_trains(id, &[x], 8, 6, 4, 0, 0, "BB".into()), 0, "{}", a.issues());
    for st in [a0, b, m, k] {
        assert_eq!(a.add_stop(id, st), 0, "{}", a.issues());
    }
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    for _ in 0..2 {
        let Some(t) = turn_offers(&a.w.net, id).into_iter().next() else { break };
        assert_eq!(a.turn_end(id, t.branch), 0, "{}", a.issues());
        let _ = a.construct_all();
    }
    a.settle_owed();
    assert!(!a.line_one_way(id));
    let ls = &a.w.svc.lines[id as usize];
    assert!(ls.running && ls.paired(), "barbell must be a two-way loop");
    assert!(ls.loop_meet.is_some(), "barbell shares middle track in the same direction");
    assert!(a.line_loop_meet(id), "barbell exposes line_loop_meet");
    let lat = a.w.svc.lattice(&a.w.net, id as usize).unwrap();
    // First stop in the middle going east: a0 followed by b.
    let find_east = |r: usize| {
        (0..ls.run_stop_count(r).saturating_sub(1))
            .find(|&i| ls.stop_node(r, i) == Some(a0) && ls.stop_node(r, i + 1) == Some(b))
            .expect("eastbound a0->b stop")
    };
    let (k0, k1) = (find_east(0), find_east(1));
    for lev in a.w.net.slots() {
        if lat.tph[lev] <= 0.0 {
            continue;
        }
        let h = 3600.0 / lat.tph[lev] as f64;
        let d0 = ls.runs[0].prof[lev].dep[k0];
        let d1 = lat.off[lev] + ls.runs[1].prof[lev].dep[k1];
        let gap = (d1 - d0).rem_euclid(h);
        assert!((gap - h / 2.0).abs() < 2.0, "barbell middle stop slot {lev} gap={gap:.2}s vs h/2={:.2}s", h / 2.0);
    }
}

#[test]
fn t6545_end_loop_gaps_group_and_circle_gap_pass() {
    use crate::track::span::gaps::{groups, shared_hops, SHARED};

    let (s, id) = end_loop();
    let hops = shared_hops(&s.a.w.svc);
    assert_ne!(hops.get(&(s.first, s.mid)), Some(&SHARED), "same-line stem hop is not multi-line SHARED");
    let gs = groups(&s.a.w.net, &s.a.w.svc);
    let ls = &s.a.w.svc.lines[id as usize];
    let stem_g = gs
        .iter()
        .find(|g| g.q == 0 && g.members.iter().any(|m| m.line == id && m.run == 0 && ls.stop_node(0, m.k as usize) == Some(s.first)))
        .expect("stem hop should form a spacing group for both laps");
    assert!(stem_g.members.iter().any(|m| m.line == id && m.run == 1), "group includes both laps");
    assert!((stem_g.factor - 1.0).abs() < 0.05, "evenly spaced stem has factor ~1, got {}", stem_g.factor);

    // Two-way circle: `shared_hops` has no `SHARED` entry, loop stops form no group, and `gap_pass` produces no moves.
    let mut ring = super::test_util::scenes::double_ring();
    let cid = ring.a.new_line_id();
    assert_eq!(
        ring.a.set_line_with_trains(cid, &[ring.st_a, ring.st_b, ring.st_c, ring.st_d, ring.st_a], 6, 4, 2, 0, 0, "C".into()),
        0,
        "{}",
        ring.a.issues()
    );
    assert!(shared_hops(&ring.a.w.svc).values().all(|&v| v != SHARED));
    assert!(groups(&ring.a.w.net, &ring.a.w.svc).is_empty(), "circle loop stops are not shared between laps");
    assert!(ring.a.w.svc.moves_of(cid as usize).is_empty());
}

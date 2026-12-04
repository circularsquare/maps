//! T-5426 (notes/T-5424-T-5426.md section 3): balloon-loop lines whose run ends cannot turn a train, lending their
//! turnaround to a turn point next to them: the Tallinn tram loop and Heathrow T4.

use super::*;
use super::stubturn_tests::{api, continuous, cycle, cycle_back};
use crate::track::net::{Cycle, Network, PathEntry, RoutedBack, StopRules};
use crate::track::tests::{edge, node, station as node_station, world};

/// Make piece `e` single track.
fn single(w: &mut crate::track::world::TrackWorld, e: u32) {
    let mut d = w.net.edge_data(e).unwrap();
    d.tracks = crate::track::tracks::Tracks::new(1);
    w.apply(Op::Edge { id: e, data: Some(d) }).unwrap();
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
        edge(&mut w, j, p, &[(-100.0, 0.0)], 0).unwrap(),
        edge(&mut w, p, pu, &[(-1100.0, 600.0), (-2000.0, 600.0), (-2000.0, -600.0), (-1100.0, -600.0)], 0).unwrap(),
        edge(&mut w, pu, j, &[(-100.0, 0.0)], 0).unwrap(),
    ];
    for &e in &lp {
        single(&mut w, e);
    }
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
        edge(&mut w, n[2], t4, &[(1100.0, 0.0)], 0).unwrap(),
        edge(&mut w, t4, n[3], &[(2100.0, -600.0), (2400.0, 0.0)], 0).unwrap(),
    ];
    for &e in &lp {
        single(&mut w, e);
    }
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
    a.w.apply(Op::Back { id: l, back: Some(back) }).unwrap();
    let net = &a.w.net;
    let kept = net.back_path(l).expect("the kept return");
    assert_eq!(net.path_reversals(&kept).into_iter().map(|k| net.path_nodes(kept[k - 1]).1).collect::<Vec<_>>(), [s]);
    assert!(net.check_line(l).is_ok(), "{:?}", net.check_line(l));
}

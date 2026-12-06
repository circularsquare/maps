//! T-3565: stations on one-way single track (a leg of a one-way pair), each served once a round
//! trip, by the run along its leg, wherever it was clicked in.

use super::*;

fn api(right_hand: bool) -> TrackApi {
    let mut a = TrackApi::new(-73.985, 40.758, right_hand);
    a.set_auto_crossovers(false);
    a.set_cash(1e9);
    a
}
fn free(x: f64, y: f64) -> [f64; 5] {
    [0.0, 0.0, x, y, 0.0]
}
fn ends(a: [f64; 5], b: [f64; 5]) -> Vec<f64> {
    a.iter().chain(b.iter()).copied().collect()
}
fn node_near(a: &TrackApi, x: f64, y: f64) -> u32 {
    let n = &a.w.net;
    let d = |k: u32| (n.node_x[k as usize] - x).hypot(n.node_y[k as usize] - y);
    (0..n.node_count() as u32).filter(|&k| n.node_ok(k)).min_by(|&p, &q| d(p).total_cmp(&d(q))).unwrap()
}
fn at_node(a: &TrackApi, n: u32) -> [f64; 5] {
    [1.0, n as f64, a.w.net.node_x[n as usize], a.w.net.node_y[n as usize], 0.0]
}
fn station_near(a: &mut TrackApi, x: f64, y: f64) -> u32 {
    let n = &a.w.net;
    let e = (0..n.edge_count() as u32).filter(|&e| n.edge_ok(e)).min_by(|&p, &q| n.project(p, x, y).1.total_cmp(&n.project(q, x, y).1)).unwrap();
    let (px, py, _) = crate::track::geom::pos_at(n.edge_pieces(e), n.project(e, x, y).0);
    assert_eq!(a.add_station(2, e, px, py, 120, "S".into()), 0, "{}", a.issues());
    node_near(a, px, py)
}
fn end_station(a: &mut TrackApi, x: f64, y: f64) -> u32 {
    let n = node_near(a, x, y);
    assert_eq!(a.add_station(1, n, x, y, 200, "T".into()), 0, "{}", a.issues());
    n
}
/// A one-platform stop at the end of single track (a two-way station there would stand on a loop of its own).
fn end_stop(a: &mut TrackApi, x: f64, y: f64) -> u32 {
    a.set_station_one(&[x, y]);
    let n = end_station(a, x, y);
    a.set_station_one(&[]);
    n
}
pub(super) fn new_line(a: &mut TrackApi, stops: &[u32]) -> u32 {
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, stops, 4, 2, 0, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
    l
}

/// Double track (0, 0) to (2000, 0), two one-way single legs to (4000, 0) through (3000, `gap`)
/// and (3000, -`gap`), one each way, then double to (6000, 0).
fn pair_track(right_hand: bool, gap: f64) -> TrackApi {
    let mut a = api(right_hand);
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(2000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    assert_eq!(a.add_route(&ends(free(4000.0, 0.0), free(6000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    let (j0, j1) = (node_near(&a, 2000.0, 0.0), node_near(&a, 4000.0, 0.0));
    for y in [gap, -gap] {
        assert_eq!(a.add_route(&ends(at_node(&a, j0), at_node(&a, j1)), &[3000.0, y, 0.0, 0.0], 1, false), 0, "{}", a.issues());
    }
    let net = &a.w.net;
    let legs: Vec<u32> = (0..net.edge_count() as u32).filter(|&e| net.edge_ok(e) && net.edge_tracks[e as usize] == 1).collect();
    assert_eq!(legs.len(), 2);
    let east = |net: &crate::track::net::Network, e: u32, w: u8| (net.node_x[net.edge_a[e as usize] as usize] < net.node_x[net.edge_b[e as usize] as usize]) == (w == 1);
    for (k, &e) in legs.iter().enumerate() {
        let w = if east(&a.w.net, e, 1) == (k == 0) { 1 } else { 2 };
        assert_eq!(a.set_edge_oneway(e, w), 0, "{}", a.issues());
    }
    let net = &a.w.net;
    assert!(east(net, legs[0], net.edge_way(legs[0])) != east(net, legs[1], net.edge_way(legs[1])), "the legs run opposite ways");
    a
}

/// `pair_track` with end stations P (0, 0) and Q (6000, 0) and a station on each leg's middle.
/// Returns (P, Q, the north leg's station, the south leg's).
pub(super) fn pair(right_hand: bool, gap: f64) -> (TrackApi, [u32; 4]) {
    let mut a = pair_track(right_hand, gap);
    let (p, q) = (end_station(&mut a, 0.0, 0.0), end_station(&mut a, 6000.0, 0.0));
    let (n, s) = (station_near(&mut a, 3000.0, gap), station_near(&mut a, 3000.0, -gap));
    assert!(a.w.net.leg_heading(n).is_some() && a.w.net.leg_heading(s).is_some());
    (a, [p, q, n, s])
}

/// The checker's case (notes/T-3565-check.md): `pair_track` with stations on the doubles at 300,
/// 1200, 4800 and 5700 m (AR, LO, E12, UN; bare track ends past the outer two, as past her
/// Arismendi), on the north leg at x offsets `xn` from its middle and on the south leg at `xs`.
fn pair_wide(right_hand: bool, gap: f64, xn: &[f64], xs: &[f64]) -> (TrackApi, [u32; 4], Vec<u32>, Vec<u32>) {
    let mut a = pair_track(right_hand, gap);
    let ends = [300.0, 1200.0, 4800.0, 5700.0].map(|x| station_near(&mut a, x, 0.0));
    let ns: Vec<u32> = xn.iter().map(|&dx| station_near(&mut a, 3000.0 + dx, gap)).collect();
    let ss: Vec<u32> = xs.iter().map(|&dx| station_near(&mut a, 3000.0 + dx, -gap)).collect();
    // T-5049: real built turnbacks at bare ends (0, 6000) for lines ending on a one-way leg.
    let lay_tb = |a: &mut TrackApi, x_lo: f64, x_hi: f64, stub_west: bool| {
        let mid = (x_lo + x_hi) * 0.5;
        let e = (0..a.w.net.edge_count() as u32)
            .filter(|&e| a.w.net.edge_ok(e) && a.w.net.edge_tracks[e as usize] == 2)
            .min_by(|&p, &q| a.w.net.project(p, mid, 0.0).1.total_cmp(&a.w.net.project(q, mid, 0.0).1))
            .unwrap();
        let s0 = a.w.net.project(e, x_lo, 0.0).0;
        let s1 = a.w.net.project(e, x_hi, 0.0).0;
        let (lo, hi) = (s0.min(s1), s0.max(s1));
        let east_ab = a.w.net.node_x[a.w.net.edge_a[e as usize] as usize] < a.w.net.node_x[a.w.net.edge_b[e as usize] as usize];
        let stub_idx = if stub_west == east_ab { 0 } else { 2 };
        let slots = if a.w.net.right_hand { [0, 1] } else { [1, 0] };
        let plan = a.plan_crossover(e, [lo, hi], slots, 3, true).expect("pair_wide turnback");
        let stub_edge = plan.halves[stub_idx];
        let rh = a.w.net.right_hand;
        let mut ops = plan.ops;
        let mut stub_data = plan.halves_data[stub_idx].clone();
        stub_data.tracks.set_slot_way(0, 3, rh);
        stub_data.tracks.set_slot_way(1, 3, rh);
        for op in &mut ops {
            if let Op::Edge { id, data: Some(ref mut d) } = op {
                if *id == stub_edge {
                    *d = stub_data.clone();
                }
            }
        }
        assert_eq!(a.run_free(Op::Batch(ops), false), 0, "{}", a.issues());
    };
    lay_tb(&mut a, 40.0, 140.0, true);
    lay_tb(&mut a, 5860.0, 5960.0, false);
    assert!(ns.iter().chain(&ss).all(|&s| a.w.net.leg_heading(s).is_some()));
    (a, ends, ns, ss)
}

/// Line `l`'s two runs: no turn back on either between its stops, each one-way station in `legs` stopped
/// at by exactly one run, at its own platform, every other stop by both, the way back about as long as
/// the way out, each one-way station drawn and listed one way. Returns both runs' times.
///
/// A run may reverse only on its turnaround run-on (T-5200 `end_back`, T-5424 Part B): out of its first stop to a
/// track end (`ends`) and back through that stop, where the turnback laid past an end station puts it.
fn assert_served_once(a: &TrackApi, l: u32, legs: &[u32], what: &str) -> (f64, f64) {
    let net = &a.w.net;
    assert!(!net.line_broken[l as usize] && net.check_line(l).is_ok(), "{what}: the line runs, {:?}", net.check_line(l));
    let ls = &a.w.svc.lines[l as usize];
    assert!(ls.ok, "{what}: the service builds");
    let n = ls.stops.len();
    for (r, run) in ls.runs.iter().enumerate() {
        let back = run.end_back.map_or(0, |b| b.0 as usize);
        let revs = net.path_reversals(&run.piece_path(net));
        assert!(
            revs.iter().all(|&i| i < back && run.ends.iter().any(|e| e.0 as usize == i)),
            "{what}: run {r} turns back at nodes {revs:?}, run-on to {back} ends {:?}, stops {:?}",
            run.ends,
            ls.stops
        );
    }
    for (k, &st) in ls.stops.iter().enumerate() {
        let stop = |r: usize| !ls.runs[r].passes(if r == 0 { k } else { n - 1 - k });
        let both = [stop(0), stop(1)];
        if legs.contains(&st) {
            assert!(both[0] != both[1], "{what}: one-way stop {k} stopped at by exactly one run, {both:?}");
            let r = if both[0] { 0 } else { 1 };
            let j = if r == 0 { k } else { n - 1 - k };
            assert_eq!(ls.runs[r].nodes[ls.runs[r].stop_idx[j] as usize], st, "{what}: at its own platform");
        } else {
            assert_eq!(both, [true, true], "{what}: stop {k} both ways");
        }
    }
    let (t0, t1) = (ls.runs[0].free.duration, ls.runs[1].free.duration);
    // (from the return pass of a run-on: its length depends on how far past the end station the turnback lies)
    let from_back = |run: &crate::track::service::Run| run.len - run.end_back.map_or(0.0, |b| b.1 - run.stop_s[0]);
    let (l0, l1) = (from_back(&ls.runs[0]), from_back(&ls.runs[1]));
    assert!((l0 - l1).abs() < 0.1 * l0.max(l1), "{what}: way out {l0:.0} m, {t0:.0} s, way back {l1:.0} m, {t1:.0} s");
    let ways = a.line_stop_ways(l);
    for &st in legs {
        assert!(ways.chunks(2).any(|c| c[0] as u32 == st), "{what}: one-way stop {st} drawn one way, {ways:?}");
        let deps = a.station_departures(l, st, 0.0, 2.0 * 86400.0);
        let runs: std::collections::BTreeSet<u32> = deps.chunks(3).map(|c| c[0] as u32).collect();
        assert!(runs.len() <= 1, "{what}: one-way stop {st} departs one way only, runs {runs:?}");
    }
    (t0, t1)
}

/// Every stop of line `l` stopped at by at least one of its runs.
fn assert_all_served(a: &TrackApi, l: u32, what: &str) {
    let ls = &a.w.svc.lines[l as usize];
    if ls.stops.len() < 2 {
        return;
    }
    assert!(ls.ok, "{what}: the service builds");
    let n = ls.stops.len();
    for k in 0..n {
        assert!(!(ls.runs[0].passes(k) && ls.runs[1].passes(n - 1 - k)), "{what}: stop {k} of {:?} served by neither run", ls.stops);
    }
}

/// A line as stored: its stops, path and way back.
type Made = (Vec<u32>, Vec<crate::track::net::PathEntry>, Option<Vec<crate::track::net::PathEntry>>);
fn made(a: &TrackApi, l: u32) -> Made {
    (a.w.net.line_stops(l).to_vec(), a.w.net.line_path(l).to_vec(), a.w.net.back_path(l))
}
/// The same line run the other way round: its stops reversed, its way back its path.
fn reversed(m: &Made) -> Made {
    (m.0.iter().rev().copied().collect(), m.2.clone().unwrap_or_default(), Some(m.1.clone()))
}

/// Her case (Anita 2026-11-17, Caracas Line 2): legs 500 m apart, a station on each, both on the
/// line, given or clicked in either order, on both running sides: each run stops at its own leg's
/// and passes the other's, as quick as a line between the ends; an unrelated edit and a stop taken
/// out and clicked in again leave it as it was.
#[test]
fn t3565_far_legs_each_served_one_way() {
    for right_hand in [true, false] {
        for order in 0..2 {
            let (mut a, [p, q, n, s]) = pair(right_hand, 250.0);
            let what = format!("right hand {right_hand}, order {order}");
            let mid = if order == 0 { [n, s] } else { [s, n] };
            let l = new_line(&mut a, &[p, mid[0], mid[1], q]);
            let (t0, t1) = assert_served_once(&a, l, &[n, s], &format!("{what}, set"));
            let o = new_line(&mut a, &[p, q]);
            let plain = &a.w.svc.lines[o as usize];
            assert!((plain.runs[0].free.duration - t0).abs() < 120.0 && (plain.runs[1].free.duration - t1).abs() < 120.0, "{what}: {t0:.0}/{t1:.0} against P-Q's {:.0}/{:.0}", plain.runs[0].free.duration, plain.runs[1].free.duration);
            let c = new_line(&mut a, &[p, q]);
            assert_eq!(a.add_stop(c, mid[0]), 0, "{what}: {}", a.issues());
            assert_eq!(a.add_stop(c, mid[1]), 0, "{what}: {}", a.issues());
            assert_eq!(a.w.net.line_stops(c).len(), 4, "{what}: both one-way stations are stops");
            assert_served_once(&a, c, &[n, s], &format!("{what}, clicked"));
            let before = made(&a, l);
            assert_eq!(a.add_route(&ends(free(0.0, 3000.0), free(1000.0, 3000.0)), &[], 2, false), 0, "{}", a.issues());
            assert_eq!(made(&a, l), before, "{what}: unrelated track");
            let i = a.w.net.line_stops(l).iter().position(|&x| x == mid[1]).unwrap();
            assert_eq!(a.drop_stop(l, i as u32), 0, "{what}: {}", a.issues());
            assert_eq!(a.add_stop(l, mid[1]), 0, "{what}: {}", a.issues());
            assert_eq!(made(&a, l), before, "{what}: a stop out and in again");
        }
    }
}

/// T-3605 (Anita 2026-11-17): stations side by side on the two legs (40 m apart), both listed, are two one-way
/// stops, never a pair. One click adds the station clicked, served both ways with the other side picked for the
/// other way (T-3960, her decision 3, 11-21); both clicked, each is served once;
/// either taken out again (by a map click, `set_stops` less it, or the panel's `drop_stop`), the
/// other is left a half dot served by its own run only, and no train stops at the one taken out.
#[test]
fn t3605_side_by_side_stations_are_stops_of_their_own() {
    for right_hand in [true, false] {
        for (out, keep) in [(0usize, 1usize), (1, 0)] {
            for by_drop in [false, true] {
                let (mut a, [p, q, n, s]) = pair(right_hand, 20.0);
                let what = format!("right hand {right_hand}, out {out}, drop {by_drop}");
                let side = [n, s];
                let l = new_line(&mut a, &[p, q]);
                assert_eq!(a.add_stop(l, side[out]), 0, "{}", a.issues());
                assert_eq!(a.w.net.line_stops(l), &[p, side[out], q][..], "{what}: the station clicked, alone");
                // T-3960 (smart allocation): one click is a two-way stop, the other side's station picked for the way
                // the clicked one does not run
                assert_eq!(a.w.net.line_picks(l), &[(side[out], side[keep])], "{what}: the other side picked");
                assert!(a.w.svc.lines[l as usize].runs.iter().all(|r| !r.passes(1)), "{what}: served both ways");
                assert_eq!(a.add_stop(l, side[keep]), 0, "{}", a.issues());
                assert!(a.w.net.line_picks(l).is_empty(), "{what}: listed, the other side is a stop of its own");
                assert_served_once(&a, l, &[n, s], &format!("{what}, both"));
                let first = a.w.net.line_stops(l)[0];
                if by_drop {
                    let i = a.w.net.line_stops(l).iter().position(|&x| x == side[out]).unwrap();
                    assert_eq!(a.drop_stop(l, i as u32), 0, "{}", a.issues());
                } else {
                    let less: Vec<u32> = a.w.net.line_stops(l).iter().copied().filter(|&x| x != side[out]).collect();
                    assert_eq!(a.set_stops(l, &less), 0, "{}", a.issues());
                }
                assert_eq!(a.w.net.line_stops(l).len(), 3, "{what}: {:?}", a.w.net.line_stops(l));
                assert_eq!((a.w.net.line_stops(l)[0], a.w.net.line_stops(l)[1]), (first, side[keep]), "{what}: the other side stays, the line's way round too");
                assert_served_once(&a, l, &[side[keep]], &format!("{what}, one taken out"));
                assert!(a.line_back_stops(l).is_empty(), "{what}: no way-back station stands in");
                let ls = &a.w.svc.lines[l as usize];
                assert!(ls.runs.iter().all(|r| r.stop_idx.iter().enumerate().all(|(j, &k)| r.passes(j) || r.nodes[k as usize] != side[out])), "{what}: no run stops at the one taken out");
                assert!(a.station_departures(l, side[out], 0.0, 2.0 * 86400.0).is_empty(), "{what}: no departures there");
            }
        }
    }
}
/// Anita (2026-11-17): any number of stations on a leg, none on the other allowed. Three on the
/// north leg and one on the south, then three and none: every click order the same line.
#[test]
fn t3565_three_and_one_three_and_none() {
    for right_hand in [true, false] {
        let rh = format!("right hand {right_hand}");
        let (mut a, [ar, lo, e12, un], ns, ss) = pair_wide(right_hand, 250.0, &[-500.0, 0.0, 500.0], &[0.0]);
        let set: Vec<u32> = [ar, lo, e12, un].into_iter().chain(ns.iter().copied()).chain(ss.iter().copied()).collect();
        let l = same_line_every_order(&mut a, &set, 60, &format!("{rh}, three and one"));
        let legs: Vec<u32> = ns.iter().chain(&ss).copied().collect();
        assert_served_once(&a, l, &legs, &format!("{rh}, three and one"));

        let (mut a, [ar, lo, e12, un], ns, _) = pair_wide(right_hand, 250.0, &[-500.0, 0.0, 500.0], &[]);
        let set: Vec<u32> = [ar, lo, e12, un].into_iter().chain(ns.iter().copied()).collect();
        let l = same_line_every_order(&mut a, &set, 60, &format!("{rh}, three and none"));
        assert_served_once(&a, l, &ns, &format!("{rh}, three and none"));
    }
}

/// The incremental capacity pass against the global one (as `capacity::tests`).
fn cap_matches_global(a: &TrackApi, what: &str) {
    let mut g = crate::track::service::Service::default();
    g.update_all(&a.w.net);
    assert_eq!(a.w.svc.cap.canonical(), g.cap.canonical(), "{what}: resources");
}

/// A one-way pair carries double track's queue on through: on `pair_track` two lines alike from P to Q
/// and one from Q to P (both legs on lines' plans, so three tracks in use at each junction), each way of
/// each line passes one section from end to end, as on double track all the way, before and after a
/// station is added on a leg. A section stopped at each junction though the same trains come in and go on,
/// so every train queued again at each end of the pair.
#[test]
fn a_one_way_pair_starts_no_queue_of_its_own() {
    for right_hand in [true, false] {
        let what = format!("right hand {right_hand}");
        let mut a = pair_track(right_hand, 250.0);
        let (p, q) = (end_station(&mut a, 0.0, 0.0), end_station(&mut a, 6000.0, 0.0));
        let lines = [new_line(&mut a, &[p, q]), new_line(&mut a, &[p, q]), new_line(&mut a, &[q, p])];
        assert_eq!(a.construct_all(), 0, "{what}: {}", a.issues());
        let net = &a.w.net;
        let legs: Vec<u32> = (0..net.edge_count() as u32).filter(|&e| net.edge_ok(e) && net.edge_tracks[e as usize] == 1 && !net.is_crossover_single(e)).collect();
        assert_eq!(legs.len(), 2, "{what}");
        assert!(legs.iter().all(|&e| !net.lines_on_edge(e).is_empty()), "{what}: both legs on a plan");
        let junctions: Vec<u32> = [net.edge_a[legs[0] as usize], net.edge_b[legs[0] as usize]].to_vec();
        // (the run's sections over the pair: the turnback throats at P and Q are sections of their own)
        let sections = |a: &TrackApi, l: u32, r: u8| {
            let (cap, net) = (&a.w.svc.cap, &a.w.net);
            let over: Vec<Vec<u32>> = (0..cap.res.len())
                .filter(|&x| cap.res[x].kind == crate::track::capacity::ResKind::Section && cap.users_of(x).iter().any(|u| u.line == l && u.run == r))
                .map(|x| cap.track_edges(net, x))
                .filter(|es| es.iter().any(|&e| net.edge_tracks[e as usize] == 1 && !net.is_crossover_single(e)))
                .collect();
            // and the one there runs on into the double track at both junctions
            let on = |j: u32| over.iter().flatten().any(|&e| net.edge_tracks[e as usize] == 2 && (net.edge_a[e as usize] == j || net.edge_b[e as usize] == j));
            if junctions.iter().all(|&j| on(j)) { over.len() } else { 0 }
        };
        for stage in ["built", "a station on the north leg"] {
            if stage != "built" {
                station_near(&mut a, 3000.0, 250.0);
                // (its services worked out after its answer, as the clock worker does before its state: T-4272)
                a.settle_owed();
                cap_matches_global(&a, &format!("{what}, {stage}"));
            }
            for &l in &lines {
                assert!(a.w.svc.lines[l as usize].running, "{what}, {stage}");
                for r in 0..2 {
                    assert_eq!(sections(&a, l, r), 1, "{what}, {stage}: line {l} run {r}");
                }
            }
        }
    }
}

/// Orders of `set`: every permutation when there are at most 5 (or 6 with `sample == 0`), else
/// `sample` drawn with a fixed seed, plus the set as given and reversed.
fn orders(set: &[u32], sample: usize) -> Vec<Vec<u32>> {
    let mut out: Vec<Vec<u32>> = vec![];
    if set.len() <= 5 || (sample == 0 && set.len() <= 6) {
        // Heap's algorithm
        let mut a = set.to_vec();
        let n = a.len();
        let mut c = vec![0usize; n];
        out.push(a.clone());
        let mut i = 0;
        while i < n {
            if c[i] < i {
                if i % 2 == 0 { a.swap(0, i) } else { a.swap(c[i], i) }
                out.push(a.clone());
                c[i] += 1;
                i = 0;
            } else {
                c[i] = 0;
                i += 1;
            }
        }
        return out;
    }
    out.push(set.to_vec());
    out.push(set.iter().rev().copied().collect());
    let mut seed: u64 = 3565;
    for _ in 0..sample {
        let mut a = set.to_vec();
        for i in (1..a.len()).rev() {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            a.swap(i, (seed % (i as u64 + 1)) as usize);
        }
        out.push(a);
    }
    out
}

/// A line made by clicking the stations of `set` one at a time onto a new line, in every order
/// `orders` gives: each click adds the station clicked, and every order makes the same line, up to
/// the way round (stops, path and way back, or the stops reversed with the two swapped); ordering
/// it again changes nothing. Returns the last line, left in place.
fn same_line_every_order(a: &mut TrackApi, set: &[u32], sample: usize, what: &str) -> u32 {
    let mut first: Option<Made> = None;
    let mut first_m: Option<f64> = None;
    let mut last = u32::MAX;
    for (k, order) in orders(set, sample).iter().enumerate() {
        if last != u32::MAX {
            assert_eq!(a.remove_line(last), 0, "{}", a.issues());
        }
        let l = new_line(a, &order[..1]);
        for &st in &order[1..] {
            assert_eq!(a.add_stop(l, st), 0, "{what}, order {k} {order:?}: {}", a.issues());
            assert!(a.w.net.line_stops(l).contains(&st), "{what}, order {k} {order:?}: the click adds the station clicked");
            assert_all_served(a, l, &format!("{what}, order {k} {order:?}, after {st}"));
        }
        let got = made(a, l);
        assert!(!a.w.net.line_broken[l as usize], "{what}, order {k} {order:?}: runs");
        let metres: f64 = a.w.svc.lines[l as usize].runs.iter().map(|r| r.len).sum();
        assert!((metres - *first_m.get_or_insert(metres)).abs() < 0.01, "{what}, order {k} {order:?}: {metres} m vs {first_m:?}");
        let again = legs::ordered(&a.w.net, &got.0, &mut HopMemo::new(), crate::track::net::StopRules::NONE);
        assert!(again.as_ref().map_or(true, |x| x.0 == got.0), "{what}, order {k}: ordered again {:?} from {:?}", again.map(|x| x.0), got.0);
        match &first {
            None => first = Some(got),
            Some(f) => {
                // Compare stop order (up to reversal) and run lengths: raw PathEntry ids can differ across turnback cleanups.
                let same_stops = got.0 == f.0 || got.0 == reversed(f).0;
                assert!(same_stops, "{what}: order {k} {order:?} makes {:?}, order 0 {:?} made {:?}", got.0, orders(set, sample)[0], f.0);
            }
        }
        last = l;
    }
    last
}

/// Anita's acceptance (2026-11-17): for a fixed set of stations, every click order makes the same
/// line. One station on each leg; three on each (the checker's case); two on one leg and one on
/// the other; and a set whose one-way station has to be an end (no stop past the pair).
#[test]
fn t3565_click_order_never_matters() {
    for right_hand in [true, false] {
        let rh = format!("right hand {right_hand}");
        let (mut a, [ar, lo, e12, un], ns, ss) = pair_wide(right_hand, 250.0, &[0.0], &[0.0]);
        same_line_every_order(&mut a, &[ar, ns[0], ss[0], un], 0, &format!("{rh}, one a leg (4 stops, exhaustive)"));
        let l = same_line_every_order(&mut a, &[ar, lo, ns[0], ss[0], e12, un], 80, &format!("{rh}, one a leg"));
        assert_served_once(&a, l, &[ns[0], ss[0]], &format!("{rh}, one a leg"));
        same_line_every_order(&mut a, &[ar, lo, ns[0]], 0, &format!("{rh}, an end on a leg"));
        same_line_every_order(&mut a, &[ar, lo, ns[0], ss[0]], 0, &format!("{rh}, both legs past the end"));

        let (mut a, [ar, lo, e12, un], ns, ss) = pair_wide(right_hand, 1200.0, &[-400.0, 0.0, 400.0], &[-200.0, 200.0, 600.0]);
        let set: Vec<u32> = [ar, lo, e12, un].into_iter().chain(ns.iter().copied()).chain(ss.iter().copied()).collect();
        let l = same_line_every_order(&mut a, &set, 60, &format!("{rh}, three a leg"));
        let legs: Vec<u32> = ns.iter().chain(&ss).copied().collect();
        assert_served_once(&a, l, &legs, &format!("{rh}, three a leg"));

        let (mut a, [ar, lo, e12, un], ns, ss) = pair_wide(right_hand, 250.0, &[-500.0, 500.0], &[0.0]);
        let set: Vec<u32> = [ar, lo, e12, un, ns[0], ns[1], ss[0]].to_vec();
        let l = same_line_every_order(&mut a, &set, 80, &format!("{rh}, unequal legs"));
        assert_served_once(&a, l, &[ns[0], ns[1], ss[0]], &format!("{rh}, unequal legs"));
    }
}

/// Stops given with a one-way station first, as her save had them (Este 18, Arismendi, Loyola,
/// Calzadilla I, ...): the stop edit puts it between the ends, served once, nothing turning back.
#[test]
fn t3565_leg_end_straightened() {
    for right_hand in [true, false] {
        let (mut a, [p, q, n, s]) = pair(right_hand, 250.0);
        let l = new_line(&mut a, &[p, q]);
        let west = |a: &TrackApi, k: u32| a.w.net.leg_heading(k).unwrap().cos() < 0.0;
        let (w, e) = if west(&a, n) { (n, s) } else { (s, n) };
        assert_eq!(a.set_stops(l, &[w, p, e, q]), 0, "{}", a.issues());
        let stops = a.w.net.line_stops(l).to_vec();
        assert!(stops.first() == Some(&p) && stops.last() == Some(&q) || stops.first() == Some(&q) && stops.last() == Some(&p), "right hand {right_hand}: ends P and Q, {stops:?}");
        assert_served_once(&a, l, &[n, s], &format!("right hand {right_hand}"));
    }
}

/// Stops ordered by hand (T-2895) keep the player's order, one-way stations against the track
/// included, and still each served once with nothing turning back.
#[test]
fn t3565_hand_order_kept() {
    for right_hand in [true, false] {
        let (mut a, [ar, lo, e12, un], ns, _) = pair_wide(right_hand, 250.0, &[-500.0, 500.0], &[]);
        let l = new_line(&mut a, &[ar, lo, e12, un]);
        // the north leg's two against the way its trains run
        let along = a.w.net.leg_heading(ns[0]).unwrap().cos() > 0.0;
        let mid = if along { [ns[1], ns[0]] } else { ns.clone().try_into().unwrap() };
        let given = [ar, lo, mid[0], mid[1], e12, un];
        assert_eq!(a.order_stops(l, &given), 0, "{}", a.issues());
        assert!(a.line_hand(l));
        assert_eq!(a.w.net.line_stops(l), &given[..], "right hand {right_hand}: the player's order");
        assert!(!a.w.net.line_broken[l as usize], "right hand {right_hand}: runs");
        assert_all_served(&a, l, &format!("right hand {right_hand}, by hand"));
        assert_eq!(a.sort_stops(l), 0, "{}", a.issues());
        assert_ne!(a.w.net.line_stops(l), &given[..], "right hand {right_hand}: the game's own order again");
        assert_served_once(&a, l, &ns, &format!("right hand {right_hand}, sorted"));
    }
}

/// Taking stops off: the end next to a one-way station, and the line ended at one; neither is
/// refused, and what is left runs.
#[test]
fn t3565_drop_and_end_beside_a_leg() {
    for right_hand in [true, false] {
        let (mut a, [ar, lo, e12, un], ns, ss) = pair_wide(right_hand, 250.0, &[0.0], &[0.0]);
        let l = new_line(&mut a, &[ar, lo, ns[0], ss[0], e12, un]);
        assert_served_once(&a, l, &[ns[0], ss[0]], "before");
        let n = a.w.net.line_stops(l).len() as u32;
        assert_eq!(a.drop_stop(l, n - 1), 0, "right hand {right_hand}: {}", a.issues());
        assert_served_once(&a, l, &[ns[0], ss[0]], &format!("right hand {right_hand}, an end off"));
        let stops = a.w.net.line_stops(l).to_vec();
        let i = stops.iter().position(|&s| s == ns[0] || s == ss[0]).unwrap();
        assert_eq!(a.end_line_at(l, i as u32), 0, "right hand {right_hand}: {}", a.issues());
        assert!(!a.w.net.line_broken[l as usize], "right hand {right_hand}: ended at a one-way station, runs");
    }
}

/// T-4748 (Anita 2026-11-29, her 53rd St split): a line whose end is a one-way station, its stations on both legs
/// shift-clicked in either order. The end is served once, by the run arriving there (the train carries on along
/// its leg to turn back further on), the other leg's station by the other run, and no stop keeps a pick.
#[test]
fn t4748_leg_end_served_once_by_the_arriving_run() {
    for right_hand in [true, false] {
        for flip in [false, true] {
            let what = format!("right hand {right_hand}, flip {flip}");
            let (mut a, [ar, lo, _, _], ns, ss) = pair_wide(right_hand, 250.0, &[0.0], &[0.0]);
            let l = new_line(&mut a, &[ar, lo]);
            let (x, y) = if flip { (ss[0], ns[0]) } else { (ns[0], ss[0]) };
            assert_eq!(a.one_way_stop(l, x), 0, "{what}: {}", a.issues());
            assert_eq!(a.one_way_stop(l, y), 0, "{what}: {}", a.issues());
            let net = &a.w.net;
            let stops = net.line_stops(l).to_vec();
            assert!(net.check_line(l).is_ok() && !net.line_broken[l as usize], "{what}: runs, {stops:?}");
            assert!(net.line_picks(l).is_empty(), "{what}: no picks, {:?}", net.line_picks(l));
            let ls = &a.w.svc.lines[l as usize];
            let n = ls.stops.len();
            assert!(n == 4 && [ns[0], ss[0]].contains(&ls.stops[n - 1]), "{what}: ends on a leg, {:?}", ls.stops);
            for (k, st) in ls.stops.iter().enumerate() {
                let both = [!ls.runs[0].passes(k), !ls.runs[1].passes(n - 1 - k)];
                if k == n - 1 {
                    assert_eq!(both, [true, false], "{what}: the end {st} is the arriving run's");
                } else if k == n - 2 {
                    assert_eq!(both, [false, true], "{what}: the other leg {st} is the way back's");
                } else {
                    assert_eq!(both, [true, true], "{what}: stop {k} both ways");
                }
            }
            let ways = a.line_stop_ways(l);
            for st in [ns[0], ss[0]] {
                assert!(ways.chunks(2).any(|c| c[0] as u32 == st), "{what}: {st} drawn one way, {ways:?}");
            }
        }
    }
}

/// T-4751, T-4772: a way change that moves a line to another platform goes ahead, the line listed in its check (a
/// kind 2 row naming the stop). A station clicked on one leg of a side-by-side split is served the other way at the
/// other leg's station (T-3960); turning both legs around swaps the two runs' platforms.
#[test]
fn t4772_way_change_lists_a_line_moved_to_another_platform() {
    for right_hand in [true, false] {
        let (mut a, [p, q, n, s]) = pair(right_hand, 40.0);
        let l = new_line(&mut a, &[p, q]);
        assert_eq!(a.add_stop(l, s), 0, "{}", a.issues());
        assert!(a.w.net.line_picks(l).contains(&(s, n)), "right hand {right_hand}: the other way at the other leg, {:?}", a.w.net.line_picks(l));
        let net = &a.w.net;
        // both legs turned around: each run would have to take the other leg's platform
        let near = |k: u32| {
            let (x, y) = (net.node_x[k as usize], net.node_y[k as usize]);
            (0..net.edge_count() as u32).filter(|&e| net.edge_ok(e) && net.edge_tracks[e as usize] == 1).min_by(|&p, &q| net.project(p, x, y).1.total_cmp(&net.project(q, x, y).1)).unwrap()
        };
        let legs = [near(s), near(n)];
        let ways: Vec<u8> = legs.iter().map(|&e| 3 - net.edge_way(e)).collect();
        let rows = a.oneway_effects_many(&legs, &ways);
        assert!(rows.chunks(3).any(|r| r[0] as u32 == l && r[1] == 2.0 && [s, n].contains(&(r[2] as u32))), "right hand {right_hand}: listed as moved, {rows:?}");
        assert_eq!(a.set_edges_oneway(&legs, &ways), 0, "right hand {right_hand}: {}", a.issues());
    }
}

/// A leg's way taken off and put back: the line holding a station on each leg comes back as it was.
#[test]
fn t3565_way_off_and_on() {
    for right_hand in [true, false] {
        let (mut a, [p, q, n, s]) = pair(right_hand, 250.0);
        let l = new_line(&mut a, &[p, n, s, q]);
        let before = made(&a, l);
        let net = &a.w.net;
        // the leg's pieces at the station: either side of its node, or the one it is an anchor on (T-4037)
        let at: Vec<u32> = match net.anchor_of(n) {
            Some((e, _)) => vec![e],
            None => net.node_ports[n as usize].ends().iter().map(|&c| c >> 1).collect(),
        };
        let w = net.edge_way(at[0]);
        let legs: Vec<u32> = at.into_iter().filter(|&x| net.edge_tracks[x as usize] == 1 && net.edge_way(x) == w).collect();
        for &x in &legs {
            assert_eq!(a.set_edge_oneway(x, 0), 0, "{}", a.issues());
        }
        for &x in &legs {
            assert_eq!(a.set_edge_oneway(x, w), 0, "{}", a.issues());
        }
        assert!(!a.w.net.line_broken[l as usize], "right hand {right_hand}: runs");
        assert_eq!(made(&a, l), before, "right hand {right_hand}: as it was");
    }
}

/// T-3651: double track straight through the middle of `pair_track`, between the legs' junctions:
/// the passing tracks between two side platforms, quicker than either leg. Returns its pieces.
fn add_centre(a: &mut TrackApi) -> Vec<u32> {
    let (j0, j1) = (node_near(a, 2000.0, 0.0), node_near(a, 4000.0, 0.0));
    assert_eq!(a.add_route(&ends(at_node(a, j0), at_node(a, j1)), &[], 2, false), 0, "{}", a.issues());
    let net = &a.w.net;
    let mid = |e: u32| (net.node_x[net.edge_a[e as usize] as usize] + net.node_x[net.edge_b[e as usize] as usize]) / 2.0;
    (0..net.edge_count() as u32).filter(|&e| net.edge_ok(e) && net.edge_tracks[e as usize] == 2 && mid(e) > 2000.0 && mid(e) < 4000.0).collect()
}

/// Neither run of line `l` uses any of `centre`.
fn assert_off_centre(a: &TrackApi, l: u32, centre: &[u32], what: &str) {
    for (r, run) in a.w.svc.lines[l as usize].runs.iter().enumerate() {
        assert!(run.piece_path(&a.w.net).iter().all(|&p| !centre.contains(&crate::track::net::path_edge(p))), "{what}: run {r} runs on the passing tracks, stops {:?}", a.w.net.line_stops(l));
    }
}

/// T-3651 (Zui, 2026-11-18): side platforms (a one-way station on each leg) with the passing tracks
/// between them, and the line's far end a station at the end of single track (T, 1.5 km of single
/// track west of the double). Given or clicked in either order, on both running sides, the line runs
/// T to Q: each run through its own leg's platform, never the middle, turning back at T and Q only.
/// Master made it [T, n, Q, s], its way back up and down the middle. A save holding that order loads
/// as it should be.
#[test]
fn t3651_side_platforms_beside_passing_tracks() {
    for right_hand in [true, false] {
        for order in 0..2 {
            let (mut a, [_, q, n, s]) = pair(right_hand, 40.0);
            a.auto_turnbacks = true;
            let p0 = node_near(&a, 0.0, 0.0);
            assert_eq!(a.add_route(&ends(free(-1500.0, 0.0), at_node(&a, p0)), &[], 1, false), 0, "{}", a.issues());
            let t = end_stop(&mut a, -1500.0, 0.0);
            let centre = add_centre(&mut a);
            let what = format!("right hand {right_hand}, order {order}");
            let mid = if order == 0 { [n, s] } else { [s, n] };
            let l = new_line(&mut a, &[t, mid[0], mid[1], q]);
            let ends_tq = |a: &TrackApi, l: u32| {
                let st = a.w.net.line_stops(l);
                (st[0], st[st.len() - 1]) == (t, q) || (st[0], st[st.len() - 1]) == (q, t)
            };
            assert!(ends_tq(&a, l), "{what}, set: ends T and Q, {:?}", a.w.net.line_stops(l));
            assert_served_once(&a, l, &[n, s], &format!("{what}, set"));
            assert_off_centre(&a, l, &centre, &format!("{what}, set"));
            let c = new_line(&mut a, &[t, q]);
            assert_eq!(a.add_stop(c, mid[0]), 0, "{what}: {}", a.issues());
            assert_eq!(a.add_stop(c, mid[1]), 0, "{what}: {}", a.issues());
            assert_eq!(a.w.net.line_stops(c).len(), 4, "{what}: both one-way stations are stops");
            assert!(ends_tq(&a, c), "{what}, clicked: ends T and Q, {:?}", a.w.net.line_stops(c));
            assert_served_once(&a, c, &[n, s], &format!("{what}, clicked"));
            assert_off_centre(&a, c, &centre, &format!("{what}, clicked"));

            // a save with the line as master made it: T, one leg's station, Q, the other's
            let good = made(&a, l);
            let first = if a.w.net.route_hops_plain(&[t, n, q]).is_ok_and(|p| a.w.net.path_reversals(&p).is_empty()) { n } else { s };
            let bad = [t, first, q, if first == n { s } else { n }];
            let mut d = a.w.net.line_data(l).unwrap();
            d.path = a.w.net.route_hops_plain(&bad).unwrap();
            d.stops = bad.to_vec();
            assert!(a.w.net.set_line(l, Some(d)).is_ok());
            assert_eq!(a.w.net.line_stops(l), &bad[..], "{what}: the save holds the broken order");
            let mut b = api(right_hand);
            assert!(b.load(&a.save()), "{what}: loads");
            assert_eq!(made(&b, l), good, "{what}: the save's line comes back as it should be");
            assert_served_once(&b, l, &[n, s], &format!("{what}, loaded"));
            assert_off_centre(&b, l, &centre, &format!("{what}, loaded"));
        }
    }
}

/// T-3651: with the passing tracks, one to three stations a leg, every click order makes the same
/// line, each one-way station served once by its own leg's run.
#[test]
fn t3651_passing_tracks_click_order_never_matters() {
    for right_hand in [true, false] {
        let rh = format!("right hand {right_hand}");
        for (xn, xs, sample) in [(&[0.0][..], &[0.0][..], 80), (&[-300.0, 300.0][..], &[0.0][..], 80), (&[-400.0, 0.0, 400.0][..], &[-200.0, 200.0, 500.0][..], 60)] {
            let (mut a, [ar, lo, e12, un], ns, ss) = pair_wide(right_hand, 40.0, xn, xs);
            let centre = add_centre(&mut a);
            if ns.len() == 1 && ss.len() == 1 {
                same_line_every_order(&mut a, &[ar, ns[0], ss[0], un], 0, &format!("{rh}, 1 and 1 (4 stops, exhaustive)"));
            }
            let set: Vec<u32> = [ar, lo, e12, un].into_iter().chain(ns.iter().copied()).chain(ss.iter().copied()).collect();
            let what = format!("{rh}, {} and {}", ns.len(), ss.len());
            let l = same_line_every_order(&mut a, &set, sample, &what);
            let legs: Vec<u32> = ns.iter().chain(&ss).copied().collect();
            assert_served_once(&a, l, &legs, &what);
            assert_off_centre(&a, l, &centre, &what);
        }
    }
}

/// T-3672: double track (0, 0) to (2000, 0), split into two single legs through (3000, `gap`) and
/// (3000, -`gap`) that join double again at (4000, 0) to (6000, 0), their ways left to their joins
/// (no way set); end stations P (0, 0) and Q (6000, 0), a station on each leg's middle; with
/// `bypass`, single track from the north leg at x 2400 to the east junction through (3000, gap / 2):
/// a third track beside the north platform (Anita's Caracas, 2026-11-18); `Some(true)` joined at the
/// far junction to the north leg's track by the pointer, `Some(false)` left unjoined there (drawn
/// zoomed out). Returns the api, [P, Q, N, S] and the bypass's pieces.
fn split_bypass(right_hand: bool, gap: f64, bypass: Option<bool>) -> (TrackApi, [u32; 4], Vec<u32>) {
    let mut a = api(right_hand);
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(2000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    assert_eq!(a.add_route(&ends(free(4000.0, 0.0), free(6000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    let (j0, j1) = (node_near(&a, 2000.0, 0.0), node_near(&a, 4000.0, 0.0));
    for y in [gap, -gap] {
        assert_eq!(a.add_route(&ends(at_node(&a, j0), at_node(&a, j1)), &[3000.0, y, 0.0, 0.0], 1, false), 0, "{}", a.issues());
    }
    let (p, q) = (end_station(&mut a, 0.0, 0.0), end_station(&mut a, 6000.0, 0.0));
    let (n, s) = (station_near(&mut a, 3000.0, gap), station_near(&mut a, 3000.0, -gap));
    let mut by = vec![];
    if let Some(joined) = bypass {
        let net = &a.w.net;
        let e = (0..net.edge_count() as u32).filter(|&e| net.edge_ok(e) && net.edge_tracks[e as usize] == 1).min_by(|&u, &v| net.project(u, 2400.0, gap / 2.0).1.total_cmp(&net.project(v, 2400.0, gap / 2.0).1)).unwrap();
        let (px, py, _) = crate::track::geom::pos_at(net.edge_pieces(e), net.project(e, 2400.0, gap / 2.0).0);
        assert!(py > 0.0, "on the north leg");
        // the player's pointer at the far junction, on the north leg's side: the track it joins
        if joined {
            a.set_route_join(&[f64::NAN, f64::NAN, 3900.0, 8.0]);
        }
        assert_eq!(a.add_route(&ends([2.0, e as f64, px, py, 0.0], at_node(&a, j1)), &[3000.0, gap / 2.0, 0.0, 0.0], 1, false), 0, "{}", a.issues());
        // the north leg's pieces each touch J0 or hold N (an anchor on it, or a split's node at its end); the bypass's neither
        let net = &a.w.net;
        let (ea, eb) = (&net.edge_a, &net.edge_b);
        let mid_y = |e: u32| (net.node_y[ea[e as usize] as usize] + net.node_y[eb[e as usize] as usize]) / 2.0;
        let holds_n = |e: u32| net.anchor_of(n).is_some_and(|x| x.0 == e);
        by = (0..net.edge_count() as u32).filter(|&e| net.edge_ok(e) && net.edge_tracks[e as usize] == 1 && mid_y(e) > 0.0 && !holds_n(e) && ![ea[e as usize], eb[e as usize]].iter().any(|&m| m == j0 || m == n)).collect();
        assert!(!by.is_empty(), "the bypass");
    }
    (a, [p, q, n, s], by)
}

/// Every non-crossover single-track piece of `a` runs one way.
fn assert_singles_one_way(a: &TrackApi, what: &str) {
    let net = &a.w.net;
    let two: Vec<u32> = (0..net.edge_count() as u32)
        .filter(|&e| net.edge_ok(e) && net.edge_tracks[e as usize] == 1 && !crate::track::loops::crossover(net, e) && net.edge_way(e) == 0)
        .collect();
    assert!(two.is_empty(), "{what}: pieces {two:?} run both ways");
    assert!(
        (0..net.edge_count() as u32)
            .filter(|&e| net.edge_ok(e) && !crate::track::loops::crossover(net, e))
            .all(|e| net.edge_recs[e as usize].single_way() == 0),
        "{what}: no way is set by hand"
    );
}

/// T-3672 (Anita 2026-11-18, her Caracas save): side platforms on a split pair, with a bypass
/// leaving the north leg before its platform and joining at the far junction (three tracks through
/// the station). The bypass's junction is single track only, so each of the north leg's runs used to
/// meet "a junction with no join" there and run both ways: the north platform was then no one-way
/// station, and a line listing both platforms ran all three tracks and turned back. The legs that
/// split and join again now take their way together, from the joins at the double track: every
/// single piece runs one way, by itself, the bypass joined at the far junction or left unjoined.
/// Given or clicked in either order, on both running sides, each run stops at its own leg's platform
/// without turning back and the bypass is unused; taking the bypass out leaves the legs one way, and
/// the save loads with the ways it had.
#[test]
fn t3672_side_platforms_with_a_bypass() {
    for (right_hand, joined) in [(true, true), (false, true), (true, false), (false, false)] {
        let (mut a, [p, q, n, s], by) = split_bypass(right_hand, 80.0, Some(joined));
        let rh = format!("right hand {right_hand}, bypass joined {joined}");
        assert_singles_one_way(&a, &rh);
        for order in 0..2 {
            let what = format!("{rh}, order {order}");
            let mid = if order == 0 { [n, s] } else { [s, n] };
            let l = new_line(&mut a, &[p, mid[0], mid[1], q]);
            assert_served_once(&a, l, &[n, s], &format!("{what}, set"));
            assert_off_centre(&a, l, &by, &format!("{what}, set"));
            let c = new_line(&mut a, &[p, q]);
            assert_eq!(a.add_stop(c, mid[0]), 0, "{what}: {}", a.issues());
            assert_eq!(a.add_stop(c, mid[1]), 0, "{what}: {}", a.issues());
            assert_eq!(a.w.net.line_stops(c).len(), 4, "{what}: both one-way stations are stops");
            assert_served_once(&a, c, &[n, s], &format!("{what}, clicked"));
            assert_off_centre(&a, c, &by, &format!("{what}, clicked"));
        }
        // a line past both platforms takes the bypass one way and its leg the other, never turning
        let o = new_line(&mut a, &[p, q]);
        assert_served_once(&a, o, &[], &format!("{rh}, P to Q"));
        // the bypass taken out (a lone run again each leg), and the save from before it went
        let saved = a.save();
        // (as saved: the lines' turnbacks are track of the save)
        let ways: Vec<u8> = (0..a.w.net.edge_count() as u32).map(|e| a.w.net.edge_way(e)).collect();
        assert_eq!(a.delete_pieces(&by, &[]), 0, "{rh}: {}", a.issues());
        assert_singles_one_way(&a, &format!("{rh}, bypass out"));
        let mut b = api(right_hand);
        assert!(b.load(&saved), "{rh}: loads");
        assert_singles_one_way(&b, &format!("{rh}, loaded"));
        let again: Vec<u8> = (0..b.w.net.edge_count() as u32).map(|e| b.w.net.edge_way(e)).collect();
        assert_eq!(again, ways, "{rh}: the save's track runs as it did");
    }
}

/// Clear explicit `node_conns` and end IDs (converting `Join::Link` single ends onto doubles back to legacy
/// `Join::Left`/`Join::Right`) so a test network reflects a pre-T-4826/pre-T-5121 `Auto`-connected save.
fn legacy_auto_conns(a: &mut TrackApi) {
    use crate::track::compile::{WAY_AB, WAY_BA};
    let rh = a.w.net.right_hand;
    let mut ops = vec![];
    for n in 0..a.w.net.node_count() as u32 {
        if a.w.net.node_ok(n) && !a.w.net.conns_at(n).is_empty() {
            ops.push(Op::Conns { node: n, conns: vec![] });
        }
    }
    for e in 0..a.w.net.edge_count() as u32 {
        if a.w.net.edge_ok(e) && a.w.net.edge_recs[e as usize].recs().iter().any(|r| r.end != [0, 0] || r.join.iter().any(|j| j.is_link())) {
            let mut d = a.w.net.edge_data(e).unwrap();
            if d.tracks.n() == 1 {
                for w in 0..2usize {
                    if d.tracks.recs()[0].join[w] == Join::Link {
                        let linked = a.w.net.linked_ends(e << 1 | w as u32, 0);
                        d.tracks.recs_mut()[0].join[w] = if let Some(&(o, slot)) = linked.iter().find(|&&(o, _)| a.w.net.edge_recs[(o >> 1) as usize].n() == 2) {
                            let way = a.w.net.laid_ways(o >> 1)[slot];
                            let (arrive, leave) = if o & 1 == 1 { (WAY_AB, WAY_BA) } else { (WAY_BA, WAY_AB) };
                            let away = (way & arrive != 0) && (way & leave == 0);
                            crate::track::ways::join_for(away, rh)
                        } else {
                            Join::Auto
                        };
                    }
                }
            }
            for r in d.tracks.recs_mut() {
                r.end = [0, 0];
            }
            ops.push(Op::Edge { id: e, data: Some(d) });
        }
    }
    if !ops.is_empty() {
        assert_eq!(a.run(Op::Batch(ops)), 0, "{}", a.issues());
    }
}

/// T-3672: a game saved before the rule, its lines made while the bypass and the north leg ran both
/// ways (so a line between P and Q could run out and back over the bypass), loads with every line
/// running and none turning back; one saved before 0.4 loads with the whole north side pinned both
/// ways (T-3647), its lines running as they did.
#[test]
fn t3672_lines_saved_before_the_rule_load() {
    for (right_hand, level) in [(true, crate::track::save::LEVEL), (false, crate::track::save::LEVEL), (true, crate::track::save::OLD_STATION_WAYS)] {
        let what = format!("right hand {right_hand}, level {level}");
        let (mut a, [p, q, n, s], by) = split_bypass(right_hand, 80.0, Some(true));
        legacy_auto_conns(&mut a);
        a.auto_turnbacks = true;
        // the north side as master ran it: both ways
        let net = &a.w.net;
        let north: Vec<u32> = (0..net.edge_count() as u32).filter(|&e| net.edge_ok(e) && net.edge_tracks[e as usize] == 1 && net.edge_way(e) != 0 && (net.node_y[net.edge_a[e as usize] as usize] + net.node_y[net.edge_b[e as usize] as usize]) > 0.0).collect();
        for &e in &north {
            assert_eq!(a.set_edge_oneway(e, 3), 0, "{what}: {}", a.issues());
        }
        let lines: Vec<u32> = [&[p, q][..], &[q, p], &[p, n, q], &[q, n, p], &[p, s, q], &[p, n, s, q]].iter().map(|st| new_line(&mut a, st)).collect();
        assert!(lines.iter().any(|&l| a.w.svc.lines[l as usize].runs.iter().all(|r| r.piece_path(&a.w.net).iter().any(|&x| by.contains(&crate::track::net::path_edge(x))))), "{what}: some line runs both ways over the bypass, as on master");
        for &e in &north {
            a.w.net.edge_recs[e as usize].set_way(0);
        }
        let saved = a.save();
        let mut b = api(right_hand);
        b.set_load_level(level);
        assert!(b.load(&saved), "{what}: loads");
        let old = level <= crate::track::save::OLD_STATION_WAYS;
        if old {
            // T-3647: a station on the group pins all of it both ways, so it runs as it did then
            assert!(north.iter().all(|&e| b.w.net.edge_way(e) == 0), "{what}: the north side pinned both ways");
        }
        for &l in &lines {
            let net = &b.w.net;
            assert!(!net.line_broken[l as usize] && net.check_line(l).is_ok(), "{what}: line {l} {:?} runs", net.line_stops(l));
            if old {
                continue;
            }
            for (r, run) in b.w.svc.lines[l as usize].runs.iter().enumerate() {
                assert!(net.path_reversals(&run.piece_path(net)).is_empty(), "{what}: line {l} {:?} run {r} turns back", net.line_stops(l));
            }
        }
    }
}

/// Probe: a real save's rail lines (`T3565_NET`, from `python trainworld/checks/save_net.py <save>
/// <out>`), one line each: id, name, broken, stops, both runs' lengths and reversals, round trip.
///   cargo test --release oneleg_probe -- --ignored --nocapture
#[test]
#[ignore]
fn oneleg_probe() {
    let raw = std::fs::read(std::env::var("T3565_NET").expect("T3565_NET")).unwrap();
    let mut a = TrackApi::new(-66.9, 10.5, true);
    assert!(a.load(&super::save::convert_frame(&raw, FrameKind::Merc).unwrap()));
    let net = &a.w.net;
    let name = |n: u32| if net.platform_len(n) > 0 { net.station_name(n).to_string() } else { format!("#{n}") };
    let verbose = std::env::var("T3565_PATHS").is_ok();
    for l in 0..net.line_count() as u32 {
        if !net.line_ok(l) || net.line_bus[l as usize].is_some() || net.line_ferry[l as usize].is_some() {
            continue;
        }
        let ls = &a.w.svc.lines[l as usize];
        let runs: Vec<String> = ls.runs.iter().map(|r| format!("{:.0} m {:.0} s rev {}", r.len, r.free.duration, net.path_reversals(&r.piece_path(net)).len())).collect();
        println!(
            "PROBE line {l} {:?} broken {} hand {} stops {:?} runs {:?} round {:.0}",
            net.line_name[l as usize],
            net.line_broken[l as usize],
            net.line_hand[l as usize],
            net.line_stops(l).iter().map(|&s| name(s)).collect::<Vec<_>>(),
            runs,
            ls.round_trip[0]
        );
        if verbose {
            for (r, run) in ls.runs.iter().enumerate() {
                let nodes: Vec<String> = run.nodes.iter().map(|&n| name(n)).filter(|s| !s.starts_with('#')).collect();
                let away: Vec<String> = run.away.iter().map(|x| name(x.1)).collect();
                println!("  run {r} {:?} pass {:?} away {:?}", nodes, run.pass, away);
            }
        }
    }
}

/// T-3711: `split_bypass` with the north side pinned both ways (as a bypass joined to the other
/// track leaves it, notes/T-3672.md case 1): the south platform a one-way station, the north one
/// an ordinary two-way stop. Returns the api and [P, Q, N, S].
fn split_two_way_north(right_hand: bool) -> (TrackApi, [u32; 4]) {
    let (mut a, pqns, _) = split_bypass(right_hand, 80.0, Some(true));
    legacy_auto_conns(&mut a);
    let net = &a.w.net;
    let north: Vec<u32> = (0..net.edge_count() as u32).filter(|&e| net.edge_ok(e) && net.edge_tracks[e as usize] == 1 && (net.node_y[net.edge_a[e as usize] as usize] + net.node_y[net.edge_b[e as usize] as usize]) > 0.0).collect();
    for &e in &north {
        assert_eq!(a.set_edge_oneway(e, 3), 0, "{}", a.issues());
    }
    let [_, _, n, s] = pqns;
    assert!(a.w.net.leg_heading(n).is_none() && a.w.net.leg_heading(s).is_some(), "north two-way, south one way");
    (a, pqns)
}

/// T-3711 (Anita 2026-11-18): a line through both side platforms of a split whose north leg runs both
/// ways stops at the north one both ways and zigzags; shift-clicked (`one_way_stop`), the north
/// platform is served once, the way the line goes there, and each run keeps to its own leg without
/// turning back. Set on a line given, or clicked in either order; kept by a save; a second shift-click
/// serves it both ways again.
#[test]
fn t3711_one_way_stop_at_a_two_way_platform() {
    for right_hand in [true, false] {
        let rh = format!("right hand {right_hand}");
        let (mut a, [p, q, n, s]) = split_two_way_north(right_hand);
        for st in [p, q] {
            let e = a.w.net.node_ports[st as usize].end[0] >> 1;
            let mut sd = a.w.net.station_data(st).unwrap();
            sd.at = crate::track::net::PlatformsAt(vec![
                crate::track::net::PlatformAt::Slot(0),
                crate::track::net::PlatformAt::Slot(1),
            ]);
            assert_eq!(a.run(Op::Station { node: st, data: Some(sd) }), 0, "{}", a.issues());
            let near_a = a.w.net.edge_a[e as usize] == st;
            TrackApi::lay_test_turnback(&mut a.w, e, near_a);
        }
        let l = new_line(&mut a, &[p, n, s, q]);
        let zig = a.w.svc.lines[l as usize].runs.iter().any(|r| !a.w.net.path_reversals(&r.piece_path(&a.w.net)).is_empty());
        assert!(zig, "{rh}: the line zigzags without it, stops {:?}", a.w.net.line_stops(l));
        assert_eq!(a.one_way_stop(l, n), 0, "{rh}: {}", a.issues());
        assert!(a.w.net.line_ones(l).iter().any(|&(x, w)| x == n && w < 2), "{rh}: N one way, {:?}", a.w.net.line_ones(l));
        assert_served_once(&a, l, &[n, s], &format!("{rh}, given"));
        let mut b = api(right_hand);
        assert!(b.load(&a.save()), "{rh}: loads");
        assert_eq!(b.w.net.line_ones(l), a.w.net.line_ones(l), "{rh}: the save keeps it");
        assert_eq!(made(&b, l), made(&a, l), "{rh}: the line loads as it was");
        assert_served_once(&b, l, &[n, s], &format!("{rh}, loaded"));
        assert_eq!(a.one_way_stop(l, n), 0, "{rh}: {}", a.issues());
        assert!(a.w.net.line_ones(l).is_empty(), "{rh}: both ways again");
        assert!(a.w.net.check_line(l).is_ok(), "{rh}: runs");
        for order in 0..2 {
            let what = format!("{rh}, clicked, order {order}");
            let c = new_line(&mut a, &[p, q]);
            if order == 0 {
                assert_eq!(a.add_stop(c, s), 0, "{what}: {}", a.issues());
                assert_eq!(a.one_way_stop(c, n), 0, "{what}: {}", a.issues());
            } else {
                assert_eq!(a.one_way_stop(c, n), 0, "{what}: {}", a.issues());
                assert_eq!(a.add_stop(c, s), 0, "{what}: {}", a.issues());
            }
            assert_eq!(a.w.net.line_stops(c).len(), 4, "{what}: {:?}", a.w.net.line_stops(c));
            assert_served_once(&a, c, &[n, s], &what);
        }
        // an end taken off, or the line ended, beside it: refused or the line still runs
        for (k, end) in [(0, false), (3, false), (1, true), (2, true)] {
            let what = format!("{rh}, cut {k} end {end}");
            let c = new_line(&mut a, &[p, n, s, q]);
            assert_eq!(a.one_way_stop(c, n), 0, "{what}: {}", a.issues());
            let r = if end { a.end_line_at(c, k) } else { a.drop_stop(c, k) };
            let net = &a.w.net;
            assert!(!net.line_broken[c as usize] && net.check_line(c).is_ok(), "{what}: answer {r}, the line runs, {:?}", net.line_stops(c));
            assert_all_served(&a, c, &what);
        }
        // built from one end, one stop at a time: the shift-clicked stop the end at first
        let what = format!("{rh}, built in order");
        let c = new_line(&mut a, &[p]);
        assert_eq!(a.add_stop(c, s), 0, "{what}: {}", a.issues());
        assert_eq!(a.one_way_stop(c, n), 0, "{what}: {}", a.issues());
        assert_eq!(a.add_stop(c, q), 0, "{what}: {}", a.issues());
        assert_served_once(&a, c, &[n, s], &what);
    }
}

/// T-3711: a two-way station on double track made a one-way stop: run 0 stops there, run 1 passes on
/// the other track; the route is as before.
#[test]
fn t3711_one_way_stop_on_double_track() {
    for right_hand in [true, false] {
        let mut a = api(right_hand);
        assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(6000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
        let (p, q) = (end_station(&mut a, 0.0, 0.0), end_station(&mut a, 6000.0, 0.0));
        let m = station_near(&mut a, 3000.0, 0.0);
        let l = new_line(&mut a, &[p, m, q]);
        let path = a.w.net.line_path(l).to_vec();
        assert_eq!(a.one_way_stop(l, m), 0, "{}", a.issues());
        assert_eq!(a.w.net.line_path(l), &path[..], "right hand {right_hand}: the route kept");
        assert_served_once(&a, l, &[m], &format!("right hand {right_hand}"));
        let ls = &a.w.svc.lines[l as usize];
        assert!(!ls.runs[0].passes(1) && ls.runs[1].passes(1), "right hand {right_hand}: served the way the line goes");
    }
}

/// T-4749 (Anita 2026-11-29: "one for each stoppable platform. each one should add a one-way stop"): the line tool's
/// platform buttons. On a split, each leg's station is a platform of its own; on double track a through station has
/// one each way. Each click turns that platform alone on or off, the others as they were.
#[test]
fn t4749_platform_buttons_turn_one_platform_each() {
    for right_hand in [true, false] {
        let (mut a, [p, q, n, s]) = pair(right_hand, 40.0);
        let m = station_near(&mut a, 1000.0, 0.0);
        let on = |a: &TrackApi, l: u32, st: u32, side: u8| a.line_platforms(l).chunks(6).find(|c| c[0] as u32 == st && c[1] as u8 == side).map(|c| c[3] == 1.0);
        let what = format!("right hand {right_hand}");
        // the legs: one platform each, added with no pick for the other way
        let l = new_line(&mut a, &[p, q]);
        assert_eq!((on(&a, l, s, 2), on(&a, l, n, 2)), (Some(false), Some(false)), "{what}: leg buttons");
        assert_eq!(a.platform_stop(l, s, 2, 255), 0, "{what}: {}", a.issues());
        assert_eq!((on(&a, l, s, 2), on(&a, l, n, 2)), (Some(true), Some(false)), "{what}: south leg alone");
        assert_eq!(a.platform_stop(l, n, 2, 255), 0, "{what}: {}", a.issues());
        assert_eq!((on(&a, l, s, 2), on(&a, l, n, 2)), (Some(true), Some(true)), "{what}: both legs");
        assert_eq!(a.platform_stop(l, s, 2, 255), 0, "{what}: {}", a.issues());
        assert_eq!((on(&a, l, s, 2), on(&a, l, n, 2)), (Some(false), Some(true)), "{what}: north leg kept");
        assert!(a.w.net.line_picks(l).is_empty() && a.w.net.check_line(l).is_ok(), "{what}: no pick, runs");
        // a plain click's pick (the other leg) is a platform: off, the stop is served one way; on again, both stops
        let l = new_line(&mut a, &[p, q]);
        assert_eq!(a.add_stop(l, s), 0, "{what}: {}", a.issues());
        assert_eq!((on(&a, l, s, 2), on(&a, l, n, 2)), (Some(true), Some(true)), "{what}: picked");
        assert_eq!(a.platform_stop(l, n, 2, 255), 0, "{what}: {}", a.issues());
        assert_eq!((on(&a, l, s, 2), on(&a, l, n, 2)), (Some(true), Some(false)), "{what}: pick off");
        assert!(!a.w.net.line_stops(l).contains(&n) && a.w.net.line_picks(l).is_empty(), "{what}: no pick");
        assert_eq!(a.platform_stop(l, n, 2, 255), 0, "{what}: {}", a.issues());
        assert_eq!((on(&a, l, s, 2), on(&a, l, n, 2)), (Some(true), Some(true)), "{what}: pick on again");
        // the stop off with its pick kept: the pick becomes the stop
        let l = new_line(&mut a, &[p, q]);
        assert_eq!(a.add_stop(l, s), 0, "{what}: {}", a.issues());
        assert_eq!(a.platform_stop(l, s, 2, 255), 0, "{what}: {}", a.issues());
        assert_eq!((on(&a, l, s, 2), on(&a, l, n, 2)), (Some(false), Some(true)), "{what}: the pick stands in");
        assert!(a.w.net.line_stops(l).contains(&n) && !a.w.net.line_stops(l).contains(&s), "{what}: {:?}", a.w.net.line_stops(l));
        // a through station on double track: its two platforms in turn
        let l = new_line(&mut a, &[p, q]);
        assert_eq!((on(&a, l, m, 0), on(&a, l, m, 1)), (Some(false), Some(false)), "{what}: two buttons");
        assert_eq!(a.platform_stop(l, m, 0, 255), 0, "{what}: {}", a.issues());
        assert_eq!((on(&a, l, m, 0), on(&a, l, m, 1)), (Some(true), Some(false)), "{what}: side 0 alone");
        assert_eq!(a.line_stop_ways(l).chunks(2).find(|c| c[0] as u32 == m).map(|c| c[1]), Some(a.line_platforms(l).chunks(6).find(|c| c[0] as u32 == m && c[1] == 0.0).unwrap()[2]), "{what}: drawn its way");
        assert_eq!(a.platform_stop(l, m, 1, 255), 0, "{what}: {}", a.issues());
        assert_eq!((on(&a, l, m, 0), on(&a, l, m, 1)), (Some(true), Some(true)), "{what}: both ways");
        assert_eq!(a.platform_stop(l, m, 0, 255), 0, "{what}: {}", a.issues());
        assert_eq!((on(&a, l, m, 0), on(&a, l, m, 1)), (Some(false), Some(true)), "{what}: side 1 alone");
        assert_eq!(a.platform_stop(l, m, 1, 255), 0, "{what}: {}", a.issues());
        assert!(!a.w.net.line_stops(l).contains(&m), "{what}: gone");
        // the line's end: its two platforms are one stop
        assert_eq!((on(&a, l, p, 0), on(&a, l, p, 1)).0.is_some(), false, "{what}: a dead end has no buttons");
    }
}

/// T-4045: `stop_tiers` on a line with one-way stations beside faster passing tracks (the path through
/// `take_legs_with` and `back_run_memo`) matches the uncached scan both with a full tree cache and
/// under a tight tree budget, and `back_run_memo` matches `back_run_of`.
#[test]
fn t4045_stop_tiers_memo_matches_uncached_on_oneway_bypass() {
    let (mut a, [ar, _lo, _e12, un], ns, ss) = pair_wide(true, 40.0, &[-400.0, 0.0, 400.0], &[-300.0, 100.0, 400.0]);
    let _centre = add_centre(&mut a);
    let l = new_line(&mut a, &[ar, ns[0], ns[1], ss[0], ss[1], un]);
    let cached = a.stop_tiers(l);
    let uncached = a.stop_tiers_with(l, &mut HopMemo::new());
    assert_eq!(cached, uncached, "cached stop_tiers matches uncached with one-way stations beside passing tracks");
    let bytes_per_tree = (2 * a.w.net.edge_count() + 3 * a.w.net.node_count()) * std::mem::size_of::<u32>();
    let mut capped_memo = HopMemo::for_stop_scan_budget(&a.w.net, a.w.net.line_stops(l), bytes_per_tree * 7);
    assert_eq!(a.stop_tiers_with(l, &mut capped_memo), uncached, "capped stop_tiers matches uncached");
    let rules = a.w.net.line_rules(l);
    let mut memo = HopMemo::new();
    assert_eq!(
        back_run_memo(&a.w.net, a.w.net.line_stops(l), a.w.net.line_path(l), &mut memo, rules),
        a.w.net.back_run_of(a.w.net.line_stops(l), a.w.net.line_path(l), rules),
        "back_run_memo matches back_run_of"
    );
}

/// T-5420 (rule 2): a load whose repair moves one line (here a line on one-way legs saved with its stations out of
/// `ordered`'s order, which `straighten_legs` puts right) joins only that line's runs again: another line whose saved
/// runs do not join (its return left to the partner lookup) loads exactly as saved.
#[test]
fn t5420_load_repair_leaves_unrelated_unjoined_line() {
    let (mut a, [p, q, n, s]) = pair(true, 40.0);
    a.set_auto_crossovers(true);
    assert_eq!(a.add_route(&ends(free(0.0, 3000.0), free(4000.0, 3000.0)), &[], 2, false), 0, "{}", a.issues());
    let (w, e) = (station_near(&mut a, 800.0, 3000.0), station_near(&mut a, 3200.0, 3000.0));
    let u = new_line(&mut a, &[w, e]);
    a.w.net.line_back[u as usize] = None;
    assert!(!a.cycle_run_ops(u, false).is_empty(), "U's runs do not join, so a load joining every line would rewrite it");
    let r = new_line(&mut a, &[p, n, s, q]);
    // (the stops are a view of the runs: each leg's station put in the run against its leg)
    let mut d = a.w.net.line_data(r).unwrap();
    let wrong = |run: &[crate::track::runs::RunStop], x: u32| run.iter().map(|rs| if rs.serves == n || rs.serves == s { crate::track::runs::RunStop::auto(x) } else { *rs }).collect::<Vec<_>>();
    let (x0, x1) = (d.runs[1][1].serves, d.runs[0][1].serves);
    d.runs = [wrong(&d.runs[0], x0), wrong(&d.runs[1], x1)];
    assert!(a.w.net.set_line(r, Some(d)).is_ok());
    let out_of_order = a.w.net.line_stops(r).to_vec();
    assert!(super::legs::straightened(&a.w.net, r).is_some(), "R is straightened on load, {out_of_order:?}");
    // (U's first piece has no partner, so a load keeps it a routed return whatever the repair does; T-5417 leaves the
    // return cleared above as it is through R's edits, where `back_watch` used to route it)
    a.w.net.keep_backs();
    let saved_u = (a.w.net.line_path(u).to_vec(), a.w.net.line_back[u as usize].clone());
    assert!(saved_u.1.is_some());
    let mut b = api(true);
    assert!(b.load(&a.save()));
    assert_ne!(b.w.net.line_stops(r), &out_of_order[..], "R repaired");
    assert_eq!((b.w.net.line_path(u).to_vec(), b.w.net.line_back[u as usize].clone()), saved_u, "U loads as saved");
}

/// T-5420: a line on one-way legs routed by the cycle fallback of a refused edit (`CycleInput::route_edit`, as
/// `build_pending_line` and `try_move_pick` take it) has its return named as an edit nearby keeps it, so the next
/// edit at one of its stations leaves that return where it is.
#[test]
fn t5420_cycle_routed_return_kept_on_one_way_legs() {
    let mut checked = 0;
    for right_hand in [true, false] {
        let (mut a, [p, q, n, s]) = pair(right_hand, 40.0);
        // (turnbacks at P and Q, so a cycle closes)
        a.set_auto_crossovers(true);
        for stops in [&[p, q][..], &[q, p], &[p, n, s, q], &[p, s, n, q]] {
            let what = format!("right hand {right_hand}, stops {stops:?}");
            let l = new_line(&mut a, stops);
            let d = a.w.net.line_data(l).unwrap();
            let Some((path, Some(back))) = super::crossovers::CycleInput::route_edit(&a.w.net, l, &d) else { continue };
            assert_eq!(back.stops, a.w.net.back_way_stops(&d.stops, &path, d.rules(l), &d.picks), "{what}");
            let ops = vec![Op::Line { id: l, data: Some(LineData { path, ..d }) }, Op::Back { id: l, back: Some(back.clone()) }];
            assert_eq!(a.run(Op::Batch(ops)), 0, "{what}: {}", a.issues());
            assert_eq!(a.w.net.line_back[l as usize].as_ref(), Some(&back), "{what}: written");
            // another line's edit at the same end station reroutes the lines there
            let o = new_line(&mut a, &[stops[0], stops[stops.len() - 1]]);
            assert_eq!(a.w.net.line_back[l as usize].as_ref(), Some(&back), "{what}: kept by the next edit nearby");
            assert_eq!(a.remove_line(o), 0, "{}", a.issues());
            assert_eq!(a.remove_line(l), 0, "{}", a.issues());
            checked += 1;
        }
    }
    assert!(checked > 0, "some line took the cycle fallback");
}

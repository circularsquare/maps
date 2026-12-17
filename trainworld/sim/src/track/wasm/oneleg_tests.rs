use super::*;
use crate::track::wasm::test_util::{api_rich_side as api, at_node, ends, free, node_near};

fn station_near(a: &mut TrackApi, x: f64, y: f64) -> u32 {
    let n = &a.w.net;
    let e = (0..n.edge_count() as u32).filter(|&e| n.edge_ok(e)).min_by(|&p, &q| n.project(p, x, y).1.total_cmp(&n.project(q, x, y).1)).unwrap();
    let (px, py, _) = crate::track::geom::pos_at(n.edge_pieces(e), n.project(e, x, y).0);
    assert_eq!(a.add_station(2, e, px, py, 120, "S".into()), 0, "{}", a.issues());
    node_near(a, px, py)
}

fn new_line(a: &mut TrackApi, stops: &[u32]) -> u32 {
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
    crate::track::wasm::test_util::scenes::one_way_legs(&mut a, j0, j1, 3000.0, gap);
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
        assert_eq!(a.commit(Op::Batch(ops), EditMode::free(false)), 0, "{}", a.issues());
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
fn assert_served_once(a: &mut TrackApi, l: u32, legs: &[u32], what: &str) -> (f64, f64) {
    a.settle_owed();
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
/// `orders` gives: each click adds the station clicked, and every click order makes a line of the
/// same length, each one-way station served once by its own leg's run. Returns the last line, left in place.
fn same_line_every_order(a: &mut TrackApi, set: &[u32], legs: &[u32], sample: usize, what: &str) -> u32 {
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
        assert!(!a.w.net.line_broken[l as usize], "{what}, order {k} {order:?}: runs");
        a.settle_owed();
        let metres: f64 = a.w.svc.lines[l as usize].runs.iter().map(|r| r.len).sum();
        assert!((metres - *first_m.get_or_insert(metres)).abs() < 0.01, "{what}, order {k} {order:?}: {metres} m vs {first_m:?}");
        if !legs.is_empty() {
            assert_served_once(a, l, legs, &format!("{what}, order {k} {order:?}"));
        }
        last = l;
    }
    last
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
                same_line_every_order(&mut a, &[ar, ns[0], ss[0], un], &[ns[0], ss[0]], 0, &format!("{rh}, 1 and 1 (4 stops, exhaustive)"));
            }
            let set: Vec<u32> = [ar, lo, e12, un].into_iter().chain(ns.iter().copied()).chain(ss.iter().copied()).collect();
            let legs: Vec<u32> = ns.iter().chain(&ss).copied().collect();
            let what = format!("{rh}, {} and {}", ns.len(), ss.len());
            let l = same_line_every_order(&mut a, &set, &legs, sample, &what);
            assert_off_centre(&a, l, &centre, &what);
        }
    }
}

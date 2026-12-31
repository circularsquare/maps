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
    assert_eq!(a.set_line_with_trains(l, stops, 4, 2, 0, 0, 0, "L".into()), 0, "{}", a.issues());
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
        assert_eq!(a.set_edges_oneway(&[e], &[w]), 0, "{}", a.issues());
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
        let slots = if a.w.net.right_hand { [0, 1] } else { [1, 0] };
        let plan = a.plan_crossover(e, [lo, hi], slots, 3, true, Fit::Normal).expect("pair_wide turnback");
        let ops = plan.ops_with_two_way_stub(e, stub_west != east_ab, a.w.net.right_hand);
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

#[test]
fn t7193_passing_stations_on_separate_one_way_legs() {
    for reverse in [false, true] {
        let (mut a, [west, x, y, east], north, south) = pair_wide(true, 200.0, &[0.0], &[0.0]);
        let legs = [north[0], south[0]];
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        let inner = legs.map(|n| a.w.net.station_data(n).unwrap().at[0].place());
        for n in legs {
            assert_eq!(a.set_station_upgrade(&[n], crate::track::upgrades::PASSING, true), 0, "{}", a.issues());
        }
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        let express = new_line(&mut a, &[west, north[0], south[0], east]);
        super::passloop_tests::construct_if_planned(&mut a, express);
        let mut stops = [west, x, north[0], south[0], y, east];
        if reverse { stops.reverse(); }
        let local = new_line(&mut a, &stops);
        let net = &a.w.net;
        assert_eq!(net.line_stops(local)[0], stops[0]);
        for (n, key) in legs.into_iter().zip(inner) {
            let place = |l| net.line_runs(l).iter().flatten().find(|s| s.node == n).unwrap().place.unwrap();
            assert_eq!(place(express), key, "reverse={reverse} at {n}");
            assert_ne!(place(local), key, "reverse={reverse} at {n}");
        }
        // A line that stops at neither leg counts as running through both, the one on its way back too.
        let mut stops = [west, east];
        if reverse { stops.reverse(); }
        let nonstop = new_line(&mut a, &stops);
        let net = &a.w.net;
        let back = net.back_path(nonstop).unwrap();
        for n in legs {
            let p = net.line_path(nonstop).iter().chain(&back).copied().find(|&p| net.path_nodes(p).1 == n).unwrap();
            let uses = net.plat_uses(&[n]);
            let aim = net.aimed_platform(&uses[0].1, n, net.arrive_side(p).unwrap(), p, None);
            assert_eq!(aim, crate::track::platgoal::Aim::RunThrough, "reverse={reverse} at {n}, way back: {}", back.contains(&p));
        }
    }
}

/// Neither run of line `l` uses any of `centre`.
fn assert_off_centre(a: &TrackApi, l: u32, centre: &[u32], what: &str) {
    for (r, run) in a.w.svc.lines[l as usize].runs.iter().enumerate() {
        assert!(run.piece_path(&a.w.net).iter().all(|&p| !centre.contains(&crate::track::net::path_edge(p))), "{what}: run {r} runs on the passing tracks, stops {:?}", a.w.net.line_stops(l));
    }
}

/// T-3651: with the passing tracks and stations at `xn` and `xs` on the two legs, every click order tried makes the same
/// line, each one-way station served once by its own leg's run.
fn click_order_never_matters(xn: &[f64], xs: &[f64]) {
    for right_hand in [true, false] {
        let rh = format!("right hand {right_hand}");
        let (mut a, [ar, lo, e12, un], ns, ss) = pair_wide(right_hand, 40.0, xn, xs);
        let centre = add_centre(&mut a);
        if ns.len() == 1 && ss.len() == 1 {
            same_line_every_order(&mut a, &[ar, ns[0], ss[0], un], &[ns[0], ss[0]], 0, &format!("{rh}, 1 and 1 (4 stops, exhaustive)"));
        }
        let set: Vec<u32> = [ar, lo, e12, un].into_iter().chain(ns.iter().copied()).chain(ss.iter().copied()).collect();
        let legs: Vec<u32> = ns.iter().chain(&ss).copied().collect();
        let what = format!("{rh}, {} and {}", ns.len(), ss.len());
        let l = same_line_every_order(&mut a, &set, &legs, 15, &what);
        assert_off_centre(&a, l, &centre, &what);
    }
}

// One test a layout, so they run side by side.
#[test]
fn t3651_click_order_never_matters_one_and_one() {
    click_order_never_matters(&[0.0], &[0.0]);
}

#[test]
fn t3651_click_order_never_matters_two_and_one() {
    click_order_never_matters(&[-300.0, 300.0], &[0.0]);
}

#[test]
fn t3651_click_order_never_matters_three_and_three() {
    click_order_never_matters(&[-400.0, 0.0, 400.0], &[-200.0, 200.0, 500.0]);
}

/// T-7186: a station on one-way single track takes passing tracks (one more track running its way, with a platform),
/// quotes the blueprint price delta in both loop and non-loop cases, routes the stopping local onto the added track
/// with a hold while the express keeps the straight through track, and still refuses a one-track station on double track.
#[test]
fn t7186_one_way_single_station_takes_passing_tracks() {
    use crate::track::compile::{WAY_AB, WAY_BA};
    use crate::track::net::{path_edge, path_key};
    use crate::track::upgrades::PASSING;

    let east_leg = |net: &crate::track::net::Network| -> (u32, bool) {
        let e = (0..net.edge_count() as u32)
            .find(|&e| {
                net.edge_ok(e)
                    && net.edge_tracks[e as usize] == 1
                    && ((net.node_x[net.edge_a[e as usize] as usize] < net.node_x[net.edge_b[e as usize] as usize])
                        == (net.edge_way(e) == WAY_AB))
            })
            .expect("east-running one-way single leg");
        let ab_east = net.node_x[net.edge_a[e as usize] as usize] < net.node_x[net.edge_b[e as usize] as usize];
        (e, ab_east)
    };

    for rh in [true, false] {
        let tag = format!("rh={rh}");
        // Case 1 (mid-leg, passing loop): full behaviour + price check.
        let mut a = pair_track(rh, 200.0);
        let st_a = station_near(&mut a, 1200.0, 0.0);
        let st_c = station_near(&mut a, 4800.0, 0.0);
        let (leg, ab_east) = east_leg(&a.w.net);
        let leg_way = a.w.net.edge_way(leg);
        let (mx, my, _) = crate::track::geom::pos_at(a.w.net.edge_pieces(leg), a.w.net.edge_len[leg as usize] * 0.5);
        let st_b = station_near(&mut a, mx, my);
        let local = new_line(&mut a, &[st_a, st_b, st_c]);
        let express = new_line(&mut a, &[st_a, st_c]);
        assert_eq!(a.construct_all(), 0, "{tag}: {}", a.issues());

        assert_ne!(a.w.net.station_one(st_b), 0, "{tag}: B starts one-track");
        let (e_b_before, _) = a.w.net.anchor_of(st_b).unwrap();
        let orig_keys: Vec<u8> = a.w.net.piece_tracks(e_b_before).map(|t| a.w.net.track(t).key).collect();

        let quote = a.station_upgrade_cost(st_b, PASSING);
        assert!(quote.is_finite() && quote > 0.0, "{tag}: B quotes finite positive price, got {quote}");
        let bp0 = a.costs()[0] - a.costs()[1];
        assert_eq!(a.set_station_upgrade(&[st_b], PASSING, true), 0, "{tag}: {}", a.issues());
        assert!(crate::track::loops::on_loop(&a.w.net, st_b, false), "{tag}: mid-leg B is on a passing loop");
        let bp1 = a.costs()[0] - a.costs()[1];
        assert!((bp1 - bp0 - quote).abs() < 1e-6, "{tag} loop: quote {quote} vs blueprint delta {}", bp1 - bp0);
        let cash0 = a.cash();
        assert_eq!(a.construct_all(), 0, "{tag}: {}", a.issues());
        assert!(cash0 - a.cash() >= quote - 1e-6, "{tag} loop: Construct charged {} against quote {quote}", cash0 - a.cash());

        let net = &a.w.net;
        let (e_b, _) = net.anchor_of(st_b).unwrap();
        let piece_ways: Vec<u8> = net.piece_tracks(e_b).map(|t| net.track(t).way).collect();
        let want_way = if (net.node_x[net.edge_a[e_b as usize] as usize] < net.node_x[net.edge_b[e_b as usize] as usize]) == ab_east {
            leg_way
        } else {
            if leg_way == WAY_AB { WAY_BA } else { WAY_AB }
        };
        assert_eq!(piece_ways.len(), 2, "{tag}: B's piece has two tracks: {piece_ways:?}");
        assert!(piece_ways.iter().all(|&w| w == want_way), "{tag}: both tracks run the leg's way ({want_way}): {piece_ways:?}");
        assert_eq!(net.station_data(st_b).unwrap().at.len(), 2, "{tag}: B has two platforms");
        assert_eq!(net.station_one(st_b), 0, "{tag}: B is no longer one-track");
        assert_eq!(a.station_passing_state(st_b), 2, "{tag}: B has built passing tracks");
        assert!(a.station_upgrade_cost(st_b, PASSING).is_nan(), "{tag}: second quote is NaN");

        let net = &a.w.net;
        let passing_keys: Vec<u8> = net.piece_tracks(e_b).map(|t| net.track(t).key).filter(|k| !orig_keys.contains(k)).collect();
        assert_eq!(passing_keys.len(), 1, "{tag}: one added track key: {passing_keys:?}");
        let east_run = (0..2).find(|&r| a.w.svc.lines[local as usize].runs[r].nodes.contains(&st_b)).expect("local run stops at B");
        let loc_run = &a.w.svc.lines[local as usize].runs[east_run];
        let k = loc_run.nodes.iter().position(|&n| n == st_b).unwrap();
        let loc_key = path_key(net.d_path_entry(loc_run.segs[k - 1]));
        assert_eq!(loc_key, passing_keys[0], "{tag}: local stops at B on the added track");
        let stop_idx = loc_run.stop_idx.iter().position(|&idx| idx as usize == k).expect("B is a stop of local");
        let hold = loc_run.stop_holds[0][stop_idx];
        assert!(hold > 0.0, "{tag}: local has a positive hold at B, got {hold}");

        let ex_run = (0..2)
            .find(|&r| a.w.svc.lines[express as usize].runs[r].segs.iter().any(|&x| path_edge(net.d_path_entry(x)) == e_b))
            .expect("express passes through B's piece");
        let ex_path: Vec<_> = a.w.svc.lines[express as usize].runs[ex_run].segs.iter().map(|&x| net.d_path_entry(x)).collect();
        let mut saw_b = false;
        for w in ex_path.windows(2) {
            if path_edge(w[1]) == e_b && path_edge(w[0]) != e_b {
                saw_b = true;
                assert!(net.moves_from_bent(w[0]).any(|(q, _, b)| path_edge(q) == e_b && b), "{tag}: B's branch node distinguishes a bent passing track");
                let bent = net.moves_from_bent(w[0]).find(|&(q, _, _)| q == w[1]).map(|(_, _, b)| b);
                assert_eq!(bent, Some(false), "{tag}: express enters B on the straight through track");
            }
        }
        assert!(saw_b, "{tag}: express enters B's piece {e_b}");

        // A one-track station on double track still quotes NaN.
        assert_eq!(a.set_station_tracks(st_a, true), 0, "{tag}: {}", a.issues());
        assert_ne!(a.w.net.station_one(st_a), 0, "{tag}: A is now one-track on double");
        assert!(a.station_upgrade_cost(st_a, PASSING).is_nan(), "{tag}: one-track station on double track quotes NaN");

        // Case 2 (near the west joint with the double, no passing loop): base price change is in the quote.
        let mut a2 = pair_track(rh, 200.0);
        let (leg2, ab_east2) = east_leg(&a2.w.net);
        let s_near = if ab_east2 { 100.0 } else { a2.w.net.edge_len[leg2 as usize] - 100.0 };
        let (bx, by, _) = crate::track::geom::pos_at(a2.w.net.edge_pieces(leg2), s_near);
        let st_b2 = station_near(&mut a2, bx, by);
        assert_eq!(a2.construct_all(), 0, "{tag} non-loop: {}", a2.issues());
        let quote2 = a2.station_upgrade_cost(st_b2, PASSING);
        assert!(quote2.is_finite() && quote2 > 0.0, "{tag} non-loop: finite positive quote, got {quote2}");
        let bp0 = a2.costs()[0] - a2.costs()[1];
        assert_eq!(a2.set_station_upgrade(&[st_b2], PASSING, true), 0, "{tag} non-loop: {}", a2.issues());
        assert!(!crate::track::loops::on_loop(&a2.w.net, st_b2, false), "{tag} non-loop: B2 near double joint is not a passing loop");
        let bp1 = a2.costs()[0] - a2.costs()[1];
        assert!((bp1 - bp0 - quote2).abs() < 1e-6, "{tag} non-loop: quote {quote2} vs blueprint delta {}", bp1 - bp0);
        let cash0 = a2.cash();
        assert_eq!(a2.construct_all(), 0, "{tag} non-loop: {}", a2.issues());
        assert!(cash0 - a2.cash() >= quote2 - 1e-6, "{tag} non-loop: Construct charged {} against quote {quote2}", cash0 - a2.cash());

        // Case 3 (node station at a plain joint on a one-way single leg): accepted like an anchor.
        let mut a3 = api(rh);
        assert_eq!(a3.add_route(&ends(free(0.0, 0.0), free(2000.0, 0.0)), &[], 1, false), 0, "{tag} node: {}", a3.issues());
        let mid = node_near(&a3, 2000.0, 0.0);
        assert_eq!(a3.add_route(&ends(at_node(&a3, mid), free(4000.0, 0.0)), &[], 1, false), 0, "{tag} node: {}", a3.issues());
        let leg_edges: Vec<u32> = (0..a3.w.net.edge_count() as u32).filter(|&e| a3.w.net.edge_ok(e)).collect();
        for &e in &leg_edges {
            let w = if a3.w.net.node_x[a3.w.net.edge_a[e as usize] as usize] < a3.w.net.node_x[a3.w.net.edge_b[e as usize] as usize] { WAY_AB } else { WAY_BA };
            assert_eq!(a3.set_edges_oneway(&[e], &[w]), 0, "{tag} node: {}", a3.issues());
        }
        let home_e = leg_edges[0];
        let home_end = if a3.w.net.edge_a[home_e as usize] == mid { 0 } else { 1 };
        let home_key = a3.w.net.edge_recs[home_e as usize].recs()[0].key;
        let sd = crate::track::net::StationData {
            platform: 120,
            name: "N".into(),
            named: false,
            built: false,
            off: false,
            upgrades: 0,
            berth: None,
            day: 0,
            one: 0,
            fare: 0,
            own: String::new(),
            road: None,
            at: crate::track::net::PlatformsAt(vec![crate::track::net::PlatformAt::On {
                piece: home_e,
                key: home_key,
                along: crate::track::net::Where::End(home_end),
                face: 0,
            }]),
            id: None,
        };
        assert_eq!(a3.run(Op::Station { node: mid, data: Some(sd) }), 0, "{tag} node: {}", a3.issues());
        assert!(a3.w.net.is_station(mid) && a3.w.net.anchor_of(mid).is_none(), "{tag} node: station is on the joint node");
        assert_ne!(a3.w.net.station_one(mid), 0, "{tag} node: starts one-track");
        assert_eq!(a3.construct_all(), 0, "{tag} node: {}", a3.issues());
        let quote3 = a3.station_upgrade_cost(mid, PASSING);
        assert!(quote3.is_finite() && quote3 > 0.0, "{tag} node: finite positive quote, got {quote3}");
        let bp0 = a3.costs()[0] - a3.costs()[1];
        assert_eq!(a3.set_station_upgrade(&[mid], PASSING, true), 0, "{tag} node: {}", a3.issues());
        let bp1 = a3.costs()[0] - a3.costs()[1];
        assert!((bp1 - bp0 - quote3).abs() < 1e-6, "{tag} node: quote {quote3} vs blueprint delta {}", bp1 - bp0);
        assert_eq!(a3.construct_all(), 0, "{tag} node: {}", a3.issues());
        assert_eq!(a3.station_passing_state(mid), 2, "{tag} node: built passing tracks");
        assert_eq!(a3.w.net.node_tracks(mid), 2, "{tag} node: two tracks at joint");
    }
}

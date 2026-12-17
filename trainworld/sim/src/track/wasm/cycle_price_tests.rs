use super::*;
use crate::track::net::{with_bound, Bound, CycleInput, CycleRuns, LapMode, TurnCosts};

#[test]
fn t6348_unpinned_one_way_waits_for_the_return_side() {
    use crate::track::runs::{run_stands, serve_walk, RunStop};
    let (t, l, [_, _, _, d, _]) = super::exact_tests::t5348_corridor(false);
    let net = &t.w.net;
    let (_, path) = net.back_run(l).unwrap();
    let mut passes = path.iter().enumerate().filter(|(_, p)| net.path_nodes(**p).1 == d);
    let (_, first) = passes.next().unwrap();
    let (i, second) = passes.next().unwrap();
    let side = net.arrive_side(*second).unwrap();
    assert_ne!(net.arrive_side(*first), Some(side));
    let mut line = net.line_data(l).unwrap();
    line.runs[1].insert(1, RunStop { one: true, side, ..RunStop::auto(d) });
    let input = CycleInput::of(net, l, &line, true).unwrap();
    let c = input.runs();
    let visits = serve_walk(net, &run_stands(&c, 1), c.vias[1], &path);
    assert!(visits.served[1]);
    assert_eq!(visits.at[1] as usize, i + 1);
}

#[test]
fn t6348_router_price_is_the_stored_price() {
    for mode in [Bound::Check, Bound::Off] {
        let (mut t, id, [a, b, c, d, e]) = super::exact_tests::t5348_corridor(true);
        // Check all candidate slots, including the return-platform alternatives the winning click skips.
        with_bound(mode, || {
            for station in [b, d, e] {
                assert!(!t.platform_reach(id, station).is_empty());
            }
        });
        let net = &t.w.net;
        let (_, back) = net.back_run(id).unwrap();
        let at_d = back.into_iter().find(|&p| net.path_nodes(p).1 == d).unwrap();
        let side = net.arrive_side(at_d).unwrap();
        let place = net.arrive_place(d, side, net.track_of(at_d).unwrap()).unwrap();
        assert_eq!(with_bound(mode, || t.platform_stop(id, d, side.into(), place.into())), 0, "{}", t.issues());
        let net = &t.w.net;
        let ld = net.line_data(id).unwrap();
        let inp = CycleInput::of(net, id, &ld, true).unwrap();
        assert_eq!(inp.runs, [vec![a, c, d], vec![d, c, a]], "slot 0");
        let cy = net.route_cycle(&inp.runs()).unwrap();
        let stored = route_search::line_cycle_cost(net, id, &ld).unwrap();
        inp.runs().assert_price(cy.cost_s, stored, Some(0));
    }
}

#[test]
fn t6348_reversal_at_own_stop_out_of_order() {
    let (a, p, q, n, s) = super::perdir_tests::split_world(true, 1);
    let net = &a.w.net;
    let south = net.fixture_path(&[p, s, q]).unwrap();
    let north = net.fixture_path(&[q, n, p]).unwrap();
    let back: Vec<_> = south.iter().rev().map(|&e| net.reverse_entry(e)).collect();
    let split = back.iter().position(|&e| net.path_nodes(e).1 == s).unwrap() + 1;
    let forward = [south.as_slice(), &north, &south, &back[..split]].concat();
    let paths = [forward, back[split..].to_vec()];
    let cr = CycleRuns {
        runs: [&[p, n, q, s], &[s, p]], exact: [&[], &[]], vias: [&[], &[]], legacy: &[],
        line: Some(0), one_way: false, tram: false, no_partway: false, lap: LapMode::Either,
        turn_s: TurnCosts { terminus_s: 180.0, dwell_s: 30.0 },
    };
    // P-S-Q-N-P-S-Q-S reverses at Q, P and Q. Only the second Q replaces a dwell.
    let running: f64 = paths.iter().flatten().map(|&e| net.entry_time(e)).sum();
    let price = net.cycle_cost(&cr, &paths).unwrap();
    assert!((price - running - (5.0 * 180.0 - 30.0)).abs() < 1e-6, "{price} vs running {running}");
}

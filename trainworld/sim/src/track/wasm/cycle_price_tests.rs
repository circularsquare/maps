use super::*;
use crate::track::net::{with_bound, Bound, CycleInput, CycleRuns, LapMode, TurnCosts};

#[test]
fn t6348_unpinned_one_way_waits_for_the_return_side() {
    use crate::track::runs::{run_visits, RunStop};
    let (t, l, [_, _, _, d, _]) = super::exact_tests::t5348_corridor(false);
    let net = &t.w.net;
    let (_, path) = net.back_run(l).unwrap();
    let mut passes = path.iter().enumerate().filter(|(_, p)| net.path_nodes(**p).1 == d);
    let (_, first) = passes.next().unwrap();
    let (i, second) = passes.next().unwrap();
    let side = net.arrive_side(*second).unwrap();
    assert_ne!(net.arrive_side(*first), Some(side));
    let mut line = net.line_data(l).unwrap();
    line.circuit.update_runs(net, |runs| runs[1].insert(1, RunStop { one: true, side, ..RunStop::auto(d) }));
    let input = CycleInput::of(net, l, &line, crate::track::net::View::Planned).unwrap();
    let c = input.runs();
    let visits = run_visits(net, &c, 1, &path);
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
        let inp = CycleInput::of(net, id, &ld, crate::track::net::View::Planned).unwrap();
        assert_eq!(inp.runs, [vec![a, c, d], vec![d, a]], "slot 0");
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
        runs: [&[p, n, q, s], &[s, p]], exact: [&[], &[]], vias: [&[], &[]],
        line: Some(0), one_way: false, tram: false, motion: Default::default(), no_partway: false, is_exact: false, lap: LapMode::Either,
        turn_s: TurnCosts { terminus_s: 180.0, dwell_s: 30.0 },
        view: crate::track::net::View::Planned, own: [&[], &[]],
    };
    // P-S-Q-N-P-S-Q-S reverses at Q, P and Q. Only the second Q replaces a dwell. At the first Q and at P the train
    // stands for no stop, which costs it the braking and starting of P-Q and N-P.
    let running: f64 = paths.iter().flatten().map(|&e| net.entry_time(e)).sum();
    for motion in [cr.motion, crate::track::params::Motion { accel: 0.8, ..cr.motion }] {
        let cr = CycleRuns { motion, ..cr };
        let price = net.cycle_cost(&cr, &paths).unwrap();
        let half_shunt = net.shunt_m(&cr.runs) / 2.0;
        let n_p = &north[north.iter().position(|&e| net.path_nodes(e).1 == n).unwrap() + 1..];
        let lost: f64 = [&south[..], n_p].into_iter().map(|leg| {
            let (mut m, mut limits) = (0.0, vec![]);
            for &e in leg {
                limits.push([m, net.entry_len(e) / net.entry_time(e)]);
                m += net.entry_len(e);
            }
            let hop = crate::track::profile::run(&limits, &[0.0, m - half_shunt], &[], &[0.0, 0.0], &[], motion).duration;
            hop - leg.iter().map(|&e| net.entry_time(e)).sum::<f64>()
        }).sum();
        let extra = price - running - (5.0 * 180.0 - 30.0);
        assert!(lost > 60.0 && (extra - lost).abs() < 2.0, "{extra:.2} s over the waits, the timetable's legs lose {lost:.2} s");
        let no_dwell = CycleRuns { turn_s: TurnCosts { dwell_s: 0.0, ..cr.turn_s }, ..cr };
        let saved = net.cycle_cost(&no_dwell, &paths).unwrap() - price;
        assert!((saved - 30.0).abs() < 1e-6, "one reversal replaces a dwell, not {saved} s of them");
    }
}

#[test]
fn t7161_router_prices_a_blueprint_end_start_once() {
    use super::test_util::{api_no_auto, draw_xo, lay_piece};
    use crate::track::net::{EdgeData, Tracks};
    use crate::track::params::TrackKind;
    use crate::track::tests::{edge_with, node, station, world};
    let mut w = world();
    let a = node(&mut w, 0.0, 0.0, 0);
    let b = node(&mut w, 3000.0, 0.0, 0);
    let c = node(&mut w, 6000.0, 0.0, 0);
    edge_with(&mut w, a, b, &[], 0, Tracks::new(1), true).unwrap();
    for n in [a, b, c] {
        station(&mut w, n, 200);
    }
    let blueprint = w.net.alloc_edge();
    w.apply(lay_piece(&w.net, blueprint, EdgeData {
        a: b, b: c, tracks: Tracks::new(2), pis: vec![], ramps: vec![], built: false, off: false,
        kind: TrackKind::Regular, sep: false, day: 0, limit: 0, ramp: 0, shift: Default::default(), bundle: Default::default(),
    })).unwrap();
    let mut api = api_no_auto();
    api.w = w;
    let _xo = draw_xo(&mut api, 5400.0, -2.0, 5600.0, 2.0);
    let cr = CycleRuns {
        runs: [&[b, c], &[c, b]], exact: [&[], &[]], vias: [&[], &[]],
        line: None, one_way: false, tram: false, motion: Default::default(), no_partway: false, is_exact: false, lap: LapMode::Either,
        turn_s: TurnCosts { terminus_s: 180.0, dwell_s: 30.0 },
        view: crate::track::net::View::Planned, own: [&[], &[]],
    };
    assert!(api.w.net.turn_end(b) && api.w.net.port_count(b) == 2 && api.w.net.built_ports(b) == 1);
    let blueprint_cy = api.w.net.route_cycle(&cr).expect("cycle closes on existing track");
    let blueprint_stored = api.w.net.cycle_cost(&cr, &blueprint_cy.runs).unwrap();
    cr.assert_price(blueprint_cy.cost_s, blueprint_stored, None);

    // Building B's blueprint port must not change the cycle's price.
    api.construct_all();
    assert!(!api.w.net.turn_end(b));
    let built_cy = api.w.net.route_cycle(&cr).expect("cycle closes once built");
    assert!((blueprint_cy.cost_s - built_cy.cost_s).abs() < 1e-6, "blueprint {} vs built {}", blueprint_cy.cost_s, built_cy.cost_s);
}

#[test]
fn t7161_one_port_end_with_turnless_far_stop() {
    use super::test_util::api_rich;
    use crate::track::tests::{edge, node, single, station, world};
    let mut w = world();
    let a = node(&mut w, 0.0, 0.0, 0);
    let j0 = node(&mut w, 1000.0, 0.0, 0);
    let j1 = node(&mut w, 2000.0, 0.0, 0);
    let j2 = node(&mut w, 3500.0, 0.0, 0);
    let j3 = node(&mut w, 4500.0, 0.0, 0);
    let tail = node(&mut w, 5500.0, 0.0, 0);
    let b = node(&mut w, 2750.0, 400.0, 0);
    single(&mut w, a, j0, &[], 0).unwrap();
    for (u, v) in [(j0, j1), (j1, j2), (j2, j3)] {
        edge(&mut w, u, v, &[], 0).unwrap();
    }
    single(&mut w, j3, tail, &[], 0).unwrap();
    let lp0 = single(&mut w, j2, b, &[(3400.0, 0.0), (3000.0, 400.0)], 0).unwrap();
    let lp1 = single(&mut w, b, j1, &[(2500.0, 400.0), (2100.0, 0.0)], 0).unwrap();
    for s in [a, b] {
        station(&mut w, s, 200);
    }
    let mut api = api_rich();
    api.w = w;
    for e in [lp0, lp1] {
        assert_eq!(api.set_edge_oneway(e, 1), 0, "{}", api.issues());
    }
    let net = &api.w.net;
    assert_eq!(net.port_count(a), 1);
    assert!(net.turnless(b));
    let cr = CycleRuns {
        runs: [&[a, b], &[b, a]], exact: [&[], &[]], vias: [&[], &[]],
        line: None, one_way: false, tram: false, motion: Default::default(), no_partway: false, is_exact: false, lap: LapMode::Either,
        turn_s: TurnCosts { terminus_s: 180.0, dwell_s: 30.0 },
        view: crate::track::net::View::Planned, own: [&[], &[]],
    };
    let cy = net.route_cycle(&cr).expect("cycle reverses at tail before B");
    assert!(!net.path_reversals(&cy.runs[0]).is_empty(), "run 0 reverses before B");
    let stored = net.cycle_cost(&cr, &cy.runs).unwrap();
    cr.assert_price(cy.cost_s, stored, None);
}

#[test]
fn t7161_anchor_stop0_turning_behind_prices_once() {
    use super::stations::TEMPLATE_SIDE;
    use super::test_util::{api_no_auto, draw_xo, edge_at, ends, free};
    let mut a = api_no_auto();
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(5000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    let _xo_w = draw_xo(&mut a, 1200.0, 2.0, 1400.0, -2.0);
    let _xo_e = draw_xo(&mut a, 4400.0, -2.0, 4600.0, 2.0);
    let place = |a: &mut TrackApi, x: f64, name: &str| -> u32 {
        let e = edge_at(a, x);
        assert_eq!(a.add_station_as(3, e, x, 0.0, 200, name.into(), TEMPLATE_SIDE, 2, x, 0.0), 0, "station {name}: {}", a.issue_text());
        a.last_stations()[0]
    };
    let b = place(&mut a, 2000.0, "B");
    let c = place(&mut a, 4000.0, "C");
    a.construct_all();
    let net = &a.w.net;
    assert_eq!(net.port_count(b), 0, "B is an anchor station");
    assert!(net.anchor_of(b).is_some());
    let cr = CycleRuns {
        runs: [&[b, c], &[c, b]], exact: [&[], &[]], vias: [&[], &[]],
        line: None, one_way: false, tram: false, motion: Default::default(), no_partway: false, is_exact: false, lap: LapMode::Either,
        turn_s: TurnCosts { terminus_s: 180.0, dwell_s: 30.0 },
        view: crate::track::net::View::Planned, own: [&[], &[]],
    };
    let cy = net.route_cycle(&cr).expect("cycle turns behind anchor B");
    assert!(!net.path_reversals(&cy.runs[0]).is_empty(), "run 0 reverses behind B before C");
    let stored = net.cycle_cost(&cr, &cy.runs).unwrap();
    cr.assert_price(cy.cost_s, stored, None);
}

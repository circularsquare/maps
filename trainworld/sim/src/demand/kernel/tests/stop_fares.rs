use super::*;
use crate::demand::api::FareInputs;

fn priced(net: &Network, p: &Params, per_stop: f32, mul: f32, zones: FareZones) -> Graph {
    let mut g = service_graph(net, p, per_stop != 0.0, None);
    let n = g.rn_line.len();
    FareInputs {
        per_km: p.fare_w, per_stop, km: vec![1.; n], mul: vec![mul; n],
        zones, limit: Some((500., 5.)), ..Default::default()
    }.put(&mut g, p);
    set_crowding(&mut g, &vec![1.; n]);
    g
}

fn line(lines: &[&[u32]]) -> Network {
    let mut net = common_test_net(lines, &vec![12.; lines.len()], &vec![3.; lines.len()]);
    net.st_x.push(4000.);
    net.st_y.push(4000.);
    net
}

// docs/track-and-service.md "Trains and lines"
#[test]
fn boarding_only_in_one_direction_at_any_stop_fare() {
    let p = common_test_params();
    let mut net = line(&[&[0, 1, 2]]);
    net.span = [1., crate::shared::SPAN_NO_ALIGHT + 1., 1., 1., 1., 1.].repeat(network::PERIODS);
    for rate in [0., 0.5, -0.25] {
        let g = priced(&net, &p, rate, 1., FareZones::default());
        let sk = skims(&g, &p);
        let routes = crate::demand::trip::routes(&g, &sk, &p, 1, 2, 0.);
        assert!(sk.cost(1, 2).is_finite() && !routes.is_empty(), "no trip 1 to 2 at {rate}");
        assert!(!sk.cost(0, 1).is_finite(), "disembarked at 1 at {rate}");
    }
}

// docs/track-and-service.md "Fares and the ledgers"
#[test]
fn fare_per_stop() {
    let p = common_test_params();
    for (net, count) in [
        (line(&[&[0, 4]]), 0.0),
        (line(&[&[0, 1, 2, 3, 4]]), 3.0),
        (line(&[&[0, 1, 2], &[2, 3, 4]]), 2.0),
    ] {
        let plain = skims(&build_graph(&net, &p), &p).cost(0, 4);
        let km = if count == 0.0 { 1.0 } else { 4.0 };
        for (rate, mul) in [(-0.1, 1.), (0.25, 1.5), (-1000., 1.), (0.25, 0.), (1000., 1.)] {
            let mut g = priced(&net, &p, rate, mul, FareZones::default());
            if rate == -1000. && count > 0. {
                // Only fares on hops into intermediate calls can be discounted to zero.
                let mut hops = vec![1.; g.rn_line.len()];
                for r in 0..hops.len() {
                    if g.rn_next[r] == NONE {
                        hops[r - 2] += 1.;
                        hops[r - 1] = 0.;
                    }
                }
                FareInputs { per_stop: rate, per_km: p.fare_w, km: hops, ..Default::default() }.put(&mut g, &p);
                let n = g.rn_line.len();
                set_crowding(&mut g, &vec![1.; n]);
            }
            let sk = skims(&g, &p);
            let expected = (km * mul + count * rate).max(0.).min(500. + 5. * km - p.fare_min / p.fare_w);
            let cost = (sk.cost(0, 4) - plain) / p.fare_w;
            assert!((cost - expected).abs() < 0.001, "{count} stops at {rate}, choice {cost} vs {expected}");
            let mut od = [0.; 25];
            od[4] = 1.;
            let loads = assign(&g, &sk, &od);
            let mut paid = 0.;
            for (r, &x) in loads.seg.iter().enumerate() {
                let income = x * g.rn_fare[r] + loads.rn_fare_x[r];
                assert!(income >= -0.001);
                paid += income + loads.rn_base_x[r];
            }
            assert!((paid / p.fare_w - expected).abs() < 0.001, "income {paid} vs {expected}");
            let routes = crate::demand::trip::routes(&g, &sk, &p, 0, 4, 0.01);
            let shown = routes[0].1.iter().map(|l| l.fare).sum::<f32>() + (routes[0].1[0].base_mul - 1.) * p.fare_min;
            assert!((shown / p.fare_w - expected).abs() < 0.001);
        }
    }
}

// docs/track-and-service.md "Fares and the ledgers"
#[test]
fn flat_start_still_discounts_the_local() {
    let p = Params { fare_w: 1., fare_min: 2.50, ..common_test_params() };
    let net = line(&[&[0, 1, 2, 4]]);
    let mut g = service_graph(&net, &p, true, None);
    FareInputs { per_stop: -0.25, per_km: 0., km: vec![5.; 8],
        curve: vec![0., 2.5, 5., 2.5, 20., 6.5], ..Default::default() }.put(&mut g, &p);
    set_crowding(&mut g, &[1.; 8]);
    let sk = skims(&g, &p);
    let mut od = [0.; 25];
    od[4] = 1.;
    let paid = assign(&g, &sk, &od).rn_fare_x.iter().sum::<f32>();
    let shown = crate::demand::trip::routes(&g, &sk, &p, 0, 4, 0.01)[0].1[0].fare;
    let choice = sk.cost(0, 4) - skims(&build_graph(&net, &p), &p).cost(0, 4);
    for x in [paid, shown, choice] {
        assert!((x - (4. * 10. / 15. - 0.50)).abs() < 0.001, "{x}");
    }
}

// docs/track-and-service.md "Fares and the ledgers"
#[test]
fn a_local_cannot_spend_the_express_fare() {
    let p = Params { fare_w: 1., fare_min: 2.5, ..common_test_params() };
    let mut net = line(&[&[0, 1, 2, 3, 4], &[0, 4]]);
    net.hop_min[5] = 12.;
    let mut od = [0.; 25];
    od[4] = 1.;
    for zoned in [false, true] {
        let mut g = service_graph(&net, &p, true, None);
        let mut f = FareInputs { per_stop: -1., per_km: 1., km: vec![1., 1., 1., 1., 0., 1., 1., 1., 1., 0., 4., 0., 4., 0.], ..Default::default() };
        if zoned {
            f.zones = FareZones { st: vec![257; 5], off: vec![0, 1], min: vec![3.5], ..Default::default() };
        } else {
            f.curve = vec![0., 2.5, 1., 3.5, 4., 3.5, 6., 8.5];
        }
        f.put(&mut g, &p);
        set_crowding(&mut g, &[1.; 14]);
        let sk = skims(&g, &p);
        let loads = assign(&g, &sk, &od);
        let (cost, express) = first_two(13., 3., 5.);
        assert!((loads.seg[10] - express).abs() < 0.001 && express > 0.);
        let paid: f32 = (0..14).map(|r| loads.seg[r] * g.rn_fare[r] + loads.rn_fare_x[r]).sum();
        let shown: f32 = crate::demand::trip::routes(&g, &sk, &p, 0, 4, 0.001).iter().map(|(w, legs)| w * legs[0].fare).sum();
        let choice = sk.cost(0, 4) - (cost - (1. + 3. * express));
        let express_paid = loads.seg[10] * g.rn_fare[10] + loads.rn_fare_x[10];
        assert!((express_paid - express).abs() < 0.001, "express lost income {express_paid} vs {express}");
        for x in [paid, shown, choice] {
            assert!((x - express).abs() < 0.001, "{zoned}: {x} vs {express}");
        }
    }
}

// docs/track-and-service.md "Fares and the ledgers"
#[test]
fn calls_follow_the_run() {
    let p = common_test_params();
    let mut net = line(&[&[0, 1, 2, 3, 4]]);
    net.span = [1., -1., -2., 3., 1., 1., 1., 1., 1., 1.].repeat(network::PERIODS);
    for kind in [LineKind::Train, LineKind::Tram, LineKind::Bus, LineKind::Cable, LineKind::Ferry] {
        net.line_kind = vec![kind];
        let plain = skims(&priced(&net, &p, 0., 1.5, FareZones::default()), &p);
        let sk = skims(&priced(&net, &p, 0.25, 1.5, FareZones::default()), &p);
        for (a, b, stops) in [(0, 4, 2.), (4, 0, 3.)] {
            assert!(((sk.cost(a, b) - plain.cost(a, b)) / p.fare_w - stops * 0.25).abs() < 0.001);
        }
    }
}

// docs/track-and-service.md "Fares and the ledgers"
#[test]
fn local_discount_changes_the_departure() {
    let p = common_test_params();
    let mut net = line(&[&[0, 1, 2, 3, 4], &[0, 4]]);
    net.hop_min[5] = 11.;
    let local = |rate| {
        let mut g = priced(&net, &p, rate, 1., FareZones::default());
        let mut km = vec![1.; 14];
        km[10] = 4.;
        km[12] = 4.;
        FareInputs { per_stop: rate, per_km: p.fare_w, km, ..Default::default() }.put(&mut g, &p);
        set_crowding(&mut g, &[1.; 14]);
        let mut od = [0.; 25];
        od[4] = 1.;
        assign(&g, &skims(&g, &p), &od).seg[0]
    };
    assert!(local(-0.5) > local(0.5));
}

// docs/track-and-service.md "Fares and the ledgers"
#[test]
fn mixed_zone_discount_preserves_the_transfer() {
    let mut p = common_test_params();
    p.xfer_fare = p.fare_w;
    let net = line(&[&[0, 1, 2], &[2, 3, 4]]);
    let z = FareZones { st: vec![257, 257, 257, 0, 0], off: vec![0, 1], min: vec![p.fare_min / p.fare_w], ..Default::default() };
    let g = priced(&net, &p, -0.75, 1., z);
    let sk = skims(&g, &p);
    let plain = skims(&build_graph(&net, &p), &p);
    assert!(((sk.cost(0, 4) - plain.cost(0, 4)) / p.fare_w - 0.5).abs() < 0.001);
    let mut od = [0.; 25];
    od[4] = 1.;
    let l = assign(&g, &sk, &od);
    let income: Vec<_> = (0..12).map(|i| l.seg[i] * g.rn_fare[i] + l.rn_fare_x[i]).collect();
    assert!(income.iter().all(|&v| v >= -0.001));
    assert!((income.iter().sum::<f32>() / p.fare_w - 0.5).abs() < 0.001);
}

// docs/track-and-service.md "Fares and the ledgers"
#[test]
fn stay_or_change_includes_the_current_call() {
    let p = Params { fare_w: 1., transfer_min: 1., ..common_test_params() };
    let mut net = line(&[&[0, 1, 4], &[1, 4]]);
    net.hop_min[1] = 6.;
    let mut od = [0.; 25];
    od[4] = 1.;
    for (rate, through) in [(0., 1.), (1., 0.), (-1., 1.)] {
        let g = priced(&net, &p, rate, 1., FareZones::default());
        let sk = skims(&g, &p);
        let rides = assign(&g, &sk, &od);
        assert_eq!(rides.seg[1], through, "rate {rate}");
        assert_eq!(rides.rn_fare_x.iter().sum::<f32>(), rate * through);
    }
}

// docs/track-and-service.md "Fares and the ledgers"
#[test]
fn uneven_express_and_local() {
    let p = Params { fare_w: 1., ..common_test_params() };
    let mut net = line(&[&[0, 1, 2, 3, 4], &[0, 4]]);
    net.hop_min[5] = 12.;
    let mut od = [0.; 25];
    od[4] = 1.;
    for (rate, local) in [(-0.50, 2.75f32), (0., 4.), (0.25, 4.75)] {
        let mut g = service_graph(&net, &p, rate != 0., None);
        let km = vec![0.25, 1., 2., 0.75, 0., 0.75, 2., 1., 0.25, 0., 4., 0., 4., 0.];
        FareInputs { per_stop: rate, per_km: 1., km: km.clone(), ..Default::default() }.put(&mut g, &p);
        set_crowding(&mut g, &[1.; 14]);
        let sk = skims(&g, &p);
        let loads = assign(&g, &sk, &od);
        let (cost, slow) = first_two(12. + local.min(4.), (local - 4.).abs(), 5.);
        let share = if local < 4. { 1. - slow } else { slow };
        let cents = |x: f32| (100. * x).round() as i32;
        assert_eq!(cents(sk.cost(0, 4)), cents(cost), "choice at {rate}");
        assert!((loads.seg[0] - share).abs() < 0.0001, "{rate}: {} vs {share}", loads.seg[0]);
        let routes = crate::demand::trip::routes(&g, &sk, &p, 0, 4, 0.01);
        assert_eq!(routes.len(), 2);
        for (weight, legs) in routes {
            let (range, price) = if legs[0].rn_from == 0 { (0..10, local) } else { (10..14, 4.) };
            let paid: f32 = range.map(|r| g.rn_fare[r] * loads.seg[r] + loads.rn_fare_x[r]).sum();
            assert_eq!(cents(paid / weight), cents(price));
            assert_eq!(cents(legs[0].fare), cents(price));
        }
        if rate == 0. {
            let mut plain = build_graph(&net, &p);
            plain.rn_fare = km.into();
            set_crowding(&mut plain, &[1.; 14]);
            let original = skims(&plain, &p);
            assert_eq!(sk.table_r(), original.table_r());
            assert_eq!(loads.seg, assign(&plain, &original, &od).seg);
        }
    }
}

// docs/track-and-service.md "Fares and the ledgers"
#[test]
fn calls_use_local_prices_even_at_zero_km() {
    let p = common_test_params();
    let net = line(&[&[0, 1, 2, 3, 4]]);
    let mut g = service_graph(&net, &p, true, None);
    FareInputs { per_stop: 0.25, stop_at: vec![5., 1., 2., 3., 5.], ..Default::default() }.put(&mut g, &p);
    let sk = skims(&g, &p);
    let plain = skims(&build_graph(&net, &p), &p);
    let mut od = [0.; 25];
    od[4] = 1.;
    let paid = assign(&g, &sk, &od).rn_fare_x.iter().sum::<f32>();
    let shown = crate::demand::trip::routes(&g, &sk, &p, 0, 4, 0.01)[0].1[0].fare;
    for value in [sk.cost(0, 4) - plain.cost(0, 4), paid, shown] {
        assert!((value / p.fare_w - 1.50).abs() < 0.001, "{value}");
    }
}

// docs/track-and-service.md "Fares and the ledgers"
#[test]
fn a_lower_zone_or_curve_price_can_exhaust_the_discount() {
    let p = common_test_params();
    let net = line(&[&[0, 1, 4]]);
    let base = p.fare_min / p.fare_w;
    for zoned in [false, true] {
        let mut g = service_graph(&net, &p, true, None);
        let mut f = FareInputs { per_stop: -1., km: vec![1.; 6], per_km: p.fare_w, ..Default::default() };
        if zoned {
            f.zones = FareZones { st: vec![257; 5], off: vec![0, 1], min: vec![base + 0.25], ..Default::default() };
        } else {
            f.curve = vec![0., base, 0.25, base + 0.25, 2., base + 0.25, 3., base + 3.];
        }
        f.put(&mut g, &p);
        set_crowding(&mut g, &[1.; 6]);
        let sk = skims(&g, &p);
        let mut od = [0.; 25];
        od[4] = 1.;
        let l = assign(&g, &sk, &od);
        let paid: f32 = (0..6).map(|r| l.seg[r] * g.rn_fare[r] + l.rn_fare_x[r]).sum();
        let shown = crate::demand::trip::routes(&g, &sk, &p, 0, 4, 0.01)[0].1[0].fare;
        let choice = sk.cost(0, 4) - skims(&build_graph(&net, &p), &p).cost(0, 4);
        assert!(paid.abs() < 0.001 && shown.abs() < 0.001 && choice.abs() < 0.001, "{zoned}: {paid}, {shown}, {choice}");
    }
}

/// docs/demand-rules.md "Service and waits" M211: a stop's extra time is paid only by who stays aboard. Line A-B-C-D (0 to 3), E-B (4, 1) to
/// change from at B, and a slow frequent B-D that beats staying aboard through a long stop at B.
#[test]
fn a_long_stop_costs_only_those_staying_aboard() {
    let p = Params { fare_w: 1., transfer_min: 2., ..common_test_params() };
    let lines: [(&[u32], f32, f32); 3] = [(&[0, 1, 2, 3], 3., 6.), (&[4, 1], 3., 6.), (&[1, 3], 14., 1.)];
    super::search::CHECK_PLAIN.with(|c| c.set(true));
    // every route of at most three rides, as its riders pay: the waits, a change each, the rides, and at each stop
    // stayed aboard its charge and its extra time
    struct Oracle<'a> { lines: &'a [(&'a [u32], f32, f32)], extra: [f32; 2], rate: f32, crowd: f32 }
    impl Oracle<'_> {
        fn best(&self, at: u32, dst: u32, off: Option<usize>, rides: usize) -> f32 {
            if at == dst { return 0.; }
            let mut best = f32::INFINITY;
            for (l, &(stops, hop, headway)) in self.lines.iter().enumerate().filter(|(l, _)| rides < 3 && off != Some(*l)) {
                for run in 0..2 {
                    let way: Vec<u32> = if run == 0 { stops.to_vec() } else { stops.iter().rev().copied().collect() };
                    let Some(from) = way.iter().position(|&s| s == at) else { continue };
                    let mut cost = headway / 2. + if off.is_some() { 2. } else { 0. };
                    for i in from + 1..way.len() {
                        if i > from + 1 {
                            cost += self.rate + if l == 0 && way[i - 1] == 1 { self.crowd * self.extra[run] } else { 0. };
                        }
                        cost += self.crowd * hop + 1.;
                        best = best.min(cost + self.best(way[i], dst, Some(l), rides + 1));
                    }
                }
            }
            best
        }
    }
    let mut changed = vec![];
    for (used, extra, rate, crowd) in [(1, [10., 10.], 0., 1.), (1, [10., 10.], 0., 2.), (1, [10., 0.], 0.5, 1.), (1, [10., 4.], -0.5, 1.), (3, [0., 0.], 0., 1.), (3, [10., 0.], 0., 1.), (3, [10., 0.], 0.5, 1.), (3, [10., 0.], -0.5, 1.)] {
        let lines = &lines[..used];
        let mut net = common_test_net(&lines.iter().map(|l| l.0).collect::<Vec<_>>(), &lines.iter().map(|l| 60. / l.2).collect::<Vec<_>>(), &lines.iter().map(|l| l.1).collect::<Vec<_>>());
        net.st_x.push(9000.);
        net.st_y.push(9000.);
        net.hop_back = lines.iter().flat_map(|l| (0..l.0.len()).map(|k| if k == 0 { 0. } else { l.1 })).collect();
        net.hop_min[1] += extra[0];
        net.hop_back[1] += extra[1];
        // B is route node 1 on the way out, 6 on the way back
        let nr = 2 * net.line_stops.len();
        net.stay_s = vec![0.; network::PERIODS * nr];
        for q in 0..network::PERIODS {
            (net.stay_s[q * nr + 1], net.stay_s[q * nr + 6]) = (60. * extra[0], 60. * extra[1]);
        }
        let mut g = service_graph(&net, &p, rate != 0., None);
        FareInputs { per_km: 1., per_stop: rate, km: vec![1.; nr], ..Default::default() }.put(&mut g, &p);
        set_crowding(&mut g, &vec![crowd; nr]);
        let sk = skims(&g, &p);
        let oracle = Oracle { lines, extra, rate, crowd };
        for (a, b) in (0..25u32).map(|i| (i / 5, i % 5)).filter(|(a, b)| a != b && (used == 3 || a.max(b) < &4)) {
            let (got, want) = (sk.cost(a as usize, b as usize), oracle.best(a, b, None, 0));
            let at = format!("{a} to {b}, {used} lines, extra {extra:?}, rate {rate}, crowding {crowd}");
            assert!((got - want).abs() < 1e-3, "{at}: {got} against {want}");
            // the Trip panel's figures and the riders' minutes
            let routes = crate::demand::trip::routes(&g, &sk, &p, a as usize, b as usize, 0.);
            assert_eq!(routes.len(), 1, "{at}");
            let legs = &routes[0].1;
            let counted: f32 = legs.iter().map(|l| l.perc + l.wait_perc + l.change + l.fare).sum();
            assert!((counted - want).abs() < 1e-3, "{at}: shown {counted} against {want}");
            let mut od = [0.; 25];
            od[(5 * a + b) as usize] = 1.;
            let (real, wait) = (legs.iter().map(|l| l.min).sum::<f32>(), legs.iter().map(|l| l.wait_min).sum::<f32>());
            assert!((assign(&g, &sk, &od).pax_min as f32 - real).abs() < 1e-3, "{at}: riders' minutes");
            assert!((sk.walked(a as usize, b as usize) as f32 - (real + wait) * p.walk_eq_m(1.)).abs() < 2., "{at}: travel time");
            if (a, b) == (0, 3) {
                changed.push(legs.len());
                if legs.len() == 1 {
                    assert!((real - (9. + extra[0])).abs() < 1e-3, "{at}: {real} minutes shown");
                }
            }
            if (a, b) == (1, 3) {
                assert!((real - 6.).abs() < 1e-3, "{at}: {real} minutes shown");
            }
        }
    }
    super::search::CHECK_PLAIN.with(|c| c.set(false));
    // with B-D running, the long stop sends riders across to it unless the discount for staying makes up for it
    assert_eq!(changed, [1, 1, 1, 1, 1, 2, 2, 1]);
}

/// A circle 0-1-2-3-4-5-0, a local 3-6-7-8 and an express 3-8 of the same length, and a ferry 8-9-10-11.
fn mixed_net() -> Network {
    let mut net = common_test_net(&[&[0, 1, 2, 3, 4, 5, 0], &[3, 6, 7, 8], &[3, 8], &[8, 9, 10, 11]], &[60., 12., 12., 12.], &[3., 3., 10., 3.]);
    net.st_x = (0..12).map(|i| i as f32 * 10_000.).collect();
    net.st_y = vec![0.; 12];
    net.hop_min[6] = 0.5;
    net.line_on = vec![[0, 1], [NONE; 2], [NONE; 2], [NONE; 2]];
    net.line_kind = vec![LineKind::Train, LineKind::Train, LineKind::Train, LineKind::Ferry];
    net
}

// docs/track-and-service.md "Fares and the ledgers"
#[test]
fn every_reader_charges_every_pair_the_same() {
    let (net, p) = (mixed_net(), Params { fare_w: 1., fare_min: 2.5, ..common_test_params() });
    let circle = [1., 1., 1., 1., 1., 1., 0.].repeat(2);
    let km = [&circle[..], &[1., 1., 1., 0., 1., 1., 1., 0., 3., 0., 3., 0., 2., 2., 2., 0., 2., 2., 2., 0.]].concat();
    let n = km.len();
    let mul = [vec![1.; 14], vec![1.5; 12], vec![1.; 8]].concat();
    let zoned = FareZones { st: vec![0, 0, 257, 257, 257, 0, 257, 258, 258, 0, 0, 0], off: vec![0, 2], min: vec![3.5, 4.5], ..Default::default() };
    let straight = vec![];
    let flat_start = vec![0., 2.5, 5., 2.5, 20., 6.5];
    let flattens = vec![0., 2.5, 2., 4.5, 20., 4.5];
    super::search::CHECK_PLAIN.with(|c| c.set(true));
    for (curve, per_km) in [(&straight, 1.), (&straight, 0.), (&flat_start, 0.), (&flattens, 1.)] {
        for zones in [FareZones::default(), zoned.clone()] {
            for rate in [0., 0.5, -0.25, -2.] {
                let mut g = service_graph(&net, &p, rate != 0., None);
                FareInputs { per_km, per_stop: rate, km: km.clone(), mul: mul.clone(), curve: curve.clone(), zones: zones.clone(), ..Default::default() }.put(&mut g, &p);
                set_crowding(&mut g, &vec![1.; n]);
                let sk = skims(&g, &p);
                for (a, b) in (0..144).map(|i| (i / 12, i % 12)).filter(|(a, b)| a != b) {
                    let at = format!("{a} to {b} at {rate}, {curve:?} from {per_km}, zones {}", !zones.is_empty());
                    let routes = crate::demand::trip::routes(&g, &sk, &p, a, b, 0.);
                    assert!(sk.cost(a, b).is_finite() && !routes.is_empty(), "no trip {at}");
                    let (mut shown, mut time) = (0., 0.);
                    for (w, legs) in &routes {
                        let fare = legs.iter().map(|l| l.fare).sum::<f32>();
                        assert!(fare > -0.001, "below the base {at}: {fare}");
                        shown += w * fare;
                        time += w * legs.iter().map(|l| l.perc + l.wait_perc + l.change).sum::<f32>();
                    }
                    let mut od = vec![0.; 144];
                    od[a * 12 + b] = 1.;
                    let l = assign(&g, &sk, &od);
                    let booked: Vec<f32> = (0..n).map(|r| l.seg[r] * g.rn_fare[r] + l.rn_fare_x[r]).collect();
                    assert!(booked.iter().all(|&v| v > -0.001), "negative income {at}: {booked:?}");
                    let (weighed, booked) = (sk.cost(a, b) - time, booked.iter().sum::<f32>());
                    assert!((weighed - shown).abs() < 0.002 && (booked - shown).abs() < 0.002, "{at}: weighed {weighed}, booked {booked}, shown {shown}");
                }
                let fans = FanCosts::new(&g, &p, &sk, &net.line_kind, &Places::all(12), |_| true).expect("fans");
                for (ij, &(from, to)) in fans.ride.iter().enumerate().filter(|(_, r)| r.0 != NONE) {
                    let ends = [from, to].map(|r| g.rn_station[r as usize] as usize);
                    let distance = (from..to).map(|r| g.rn_fare[r as usize]).sum::<f32>();
                    let paid = distance + fans.stop_fare.get(ij).copied().unwrap_or(0.);
                    let shown = crate::demand::trip::routes(&g, &sk, &p, ends[0], ends[1], 0.)[0].1[0].fare;
                    assert!(paid > -0.001 && (!curve.is_empty() || (paid - shown).abs() < 0.001), "a fan's sailing {ends:?} at {rate}: {paid} against {shown}");
                }
            }
        }
    }
    super::search::CHECK_PLAIN.with(|c| c.set(false));
}

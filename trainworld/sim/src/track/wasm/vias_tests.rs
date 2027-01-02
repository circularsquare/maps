use crate::track::wasm::test_util::{api_rich, ends, free, lay_piece, place_of, scenes::station_named, via_at};
use super::*;
use crate::track::net::{path_edge, CycleInput, View};
use crate::track::tests::{edge, node, station, world};
use crate::track::vias::{TrackSpot, Via};

/// `exact_tests::detour`: A - JA, a direct stretch to JB (10 km) and a long way round through X1 and X2, JB - B, stations
/// at A, X1, X2 and B; a line A - B on the direct stretch. Returns the api, the line, the stations and the X1 - X2 piece.
fn detour_line() -> (TrackApi, u32, [u32; 4], u32) {
    let mut w = world();
    let a = node(&mut w, 0.0, 0.0, 0);
    let ja = node(&mut w, 1000.0, 0.0, 0);
    let jb = node(&mut w, 11000.0, 0.0, 0);
    let b = node(&mut w, 12000.0, 0.0, 0);
    let x1 = node(&mut w, 4000.0, 15000.0, 0);
    let x2 = node(&mut w, 8000.0, 15000.0, 0);
    edge(&mut w, a, ja, &[], 0).unwrap();
    edge(&mut w, ja, jb, &[], 0).unwrap();
    edge(&mut w, jb, b, &[], 0).unwrap();
    edge(&mut w, ja, x1, &[(2500.0, 0.0), (2500.0, 15000.0)], 0).unwrap();
    edge(&mut w, x1, x2, &[], 0).unwrap();
    edge(&mut w, x2, jb, &[(9500.0, 15000.0), (9500.0, 0.0)], 0).unwrap();
    for n in [a, b, x1, x2] {
        station(&mut w, n, 200);
    }
    let mut t = TrackApi::new(-73.985, 40.758, true);
    t.set_cash(1e9);
    t.w = w;
    let l = t.new_line_id();
    assert_eq!(t.set_line_with_trains(l, &[a, b], 6, 4, 2, 0, 0, "L".into()), 0, "{}", t.issues());
    let far = (0..t.w.net.edge_count() as u32).find(|&e| t.w.net.edge_ok(e) && [t.w.net.edge_a[e as usize], t.w.net.edge_b[e as usize]] == [x1, x2]).unwrap();
    (t, l, [a, x1, x2, b], far)
}

#[test]
fn t8217_exact_loop_checks_late_waypoints_on_both_laps() {
    use crate::track::net::{with_bound, Bound};
    let (mut w, mut stops) = crate::track::tests::corridor(21);
    edge(&mut w, stops[20], stops[0], &[(42000.0, 0.0), (42000.0, 4000.0), (-2000.0, 4000.0), (-2000.0, 0.0)], 0).unwrap();
    stops.push(stops[0]);
    let mut a = test_util::api_rich();
    a.w = w;
    for hop in [1, 3, 17, 19] {
        let e = edge_under(&a, hop as f64 * 2000.0 + 1000.0, 0.0);
        answer_tests::draw_crossover(&mut a, e, [500.0, 650.0], [0, 1]);
        answer_tests::draw_crossover(&mut a, e, [1300.0, 1450.0], [1, 0]);
    }
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &stops, 6, 4, 2, 0, 0, "Loop".into()), 0, "{}", a.issues());
    assert_eq!(a.set_line_exact(l, true), 0, "{}", a.issues());
    let d = a.w.net.line_data(l).unwrap();
    assert!(CycleInput::of(&a.w.net, l, &d, View::Planned).unwrap().runs().no_partway);
    for run in [0, 1] {
        let hop = if run == 0 { 18 } else { 2 };
        let e = edge_under(&a, hop as f64 * 2000.0 + 1000.0, 0.0);
        let slot = detour_slot(&a, e, run);
        let [bounded, full] = [Bound::On, Bound::Off].map(|mode| with_bound(mode, || {
            assert_eq!(a.add_line_via(l, e, slot, 0.5), 0, "{}", a.issues());
            let via = &a.w.net.line_vias(l)[0];
            let place = (via.run, via.hop);
            assert_eq!(a.undo(), 0);
            place
        }));
        let (x, y) = (stops[hop], stops[hop + 1]);
        assert_eq!(full, if run == 0 { (0, (x, y)) } else { (1, (y, x)) });
        assert_eq!(bounded, full);
    }
}

#[test]
fn t6910_via_path_is_the_click() {
    let (mut a, l, _, far) = detour_line();
    let x = node(&mut a.w, 0.0, 20000.0, 0);
    let y = node(&mut a.w, 4000.0, 20000.0, 0);
    let apart = single_edge(&mut a.w, x, y, &[]);
    let before = a.w.net.line_path(l).to_vec();
    let hover = a.via_path(l, apart, 0, 0.5);
    assert!(lines::hover_pieces(&hover).next().is_none());
    assert_eq!(hover[2], 1.0, "no track joins it");
    let hover = a.via_path(l, far, 0, 0.5);
    assert!(lines::hover_pieces(&hover).any(|piece| piece == far));
    assert_eq!(hover[2], -1.0);
    assert!(a.line_vias(l).is_empty());
    assert_eq!(a.w.net.line_path(l), before);
    assert_eq!(a.add_line_via(l, far, 0, 0.5), 0, "{}", a.issues());
    a.settle_owed();
    assert_eq!(lines::tail_rows(&hover, 3), a.line_polylines_of(&[l]).as_slice());
    assert_eq!(a.add_line_via(l, apart, 0, 0.5), 0, "{}", a.issues());
    assert!(a.line_broken(l) && a.w.net.line_path(l).is_empty());
    assert!(a.w.net.line_vias(l).iter().any(|v| v.piece == apart));
    assert_eq!(a.undo(), 0);
    assert!(!a.line_broken(l));
    assert_eq!(a.put_via(l, apart, 0, 0.5, Some(via_at(&a, l, 0)), None, false), 0);
    assert!(a.line_broken(l));
    assert_eq!(a.w.net.line_vias(l)[0].piece, apart);
    assert_eq!(a.put_via(l, far, 0, 0.5, Some(via_at(&a, l, 0)), None, false), 0);
    assert!(!a.line_broken(l));
    use test_util::{ends, free, scenes::piece_near};
    for (kind, y, why, tier) in [(TrackKind::Tram, 22000.0, "TramTrack", 9.0), (TrackKind::Busway, 24000.0, "LinePath", 3.0)] {
        a.set_route_kind(kind as u8);
        assert_eq!(a.add_route(&ends(free(0.0, y), free(4000.0, y)), &[], 2, false), 0, "{}", a.issues());
        let edge = piece_near(&a, 2000.0, y);
        let before = a.w.net.line_data(l);
        assert_eq!(a.via_path(l, edge, 0, 0.5), [tier, -1.0, -1.0]);
        assert_ne!(a.add_line_via(l, edge, 0, 0.5), 0);
        assert_eq!(a.issue_kinds(), why);
        assert_eq!(a.w.net.line_data(l), before);
    }

    // Every other click that has a hover, one after the other on one line.
    let (mut a, l, [sa, x1, x2, sb], far) = detour_line();
    let far_slot = detour_slot(&a, far, 0);
    type Hover<'a> = &'a dyn Fn(&mut TrackApi) -> Vec<f64>;
    type Click<'a> = &'a dyn Fn(&mut TrackApi) -> u32;
    let clicks: [(&str, Hover, Click); 3] = [
        ("free waypoint", &|a| a.via_path(l, far, far_slot, 0.5), &|a| a.add_line_via(l, far, far_slot, 0.5)),
        ("waypoint out", &|a| a.place_path(l, via_at(a, l, 0)), &|a| a.take_place(l, via_at(&a, l, 0))),
        ("exact stop out", &|a| a.place_path(l, place_of(a, l, 0, 1)), &|a| a.take_place(l, place_of(&a, l, 0, 1))),
    ];
    for (what, hover, click) in clicks {
        if what == "exact stop out" {
            assert_eq!(a.set_line_exact(l, true), 0, "{}", a.issues());
            assert_eq!(a.put_stop_by(l, place_of(&a, l, 0, 0), false, x1, 2, 255), 0, "{}", a.issues());
            assert_eq!(a.w.net.line_run_stops(l)[0], [sa, x1, sb]);
        }
        a.settle_owed();
        let was = (a.save(), a.can_undo(), a.can_redo(), a.issue_text(), a.last_click_tier(), a.w.net.line_data(l));
        let hover = hover(&mut a);
        assert!((a.save(), a.can_undo(), a.can_redo(), a.issue_text(), a.last_click_tier(), a.w.net.line_data(l)) == was, "{what}: the hover changed the game");
        assert!(!lines::tail_rows(&hover, 3).is_empty(), "{what}: {hover:?}");
        assert_eq!(click(&mut a), 0, "{what}: {}", a.issues());
        a.settle_owed();
        assert_eq!(lines::tail_rows(&hover, 3), a.line_polylines_of(&[l]).as_slice(), "{what}");
    }

    let (mut a, ..) = detour_line();
    // A fifth waypoint in a gap goes in like any other, and the line passes all five in order.
    let legs = [x1, x2].map(|n| detour_leg(&a, n, far));
    for (run, legs, shares) in [(0, legs, [0.3, 0.7]), (1, [legs[1], legs[0]], [0.7, 0.3])] {
        for (e, t) in legs.into_iter().flat_map(|e| shares.map(|t| (e, t))) {
            assert_eq!(a.put_via(l, e, detour_slot(&a, e, run), t, None, Some(place_of(&a, l, run, 0)), false), 0, "{}", a.issues());
        }
    }
    let hover = a.via_path(l, far, far_slot, 0.5);
    assert_eq!(a.add_line_via(l, far, far_slot, 0.5), 0, "{}", a.issues());
    a.settle_owed();
    assert_eq!(lines::tail_rows(&hover, 3), a.line_polylines_of(&[l]));
    assert!(!a.line_broken(l));
    let on = |run: u8| a.w.net.line_vias(l).iter().filter(|v| v.run == run).map(|v| (v.piece, (v.s as f64 / a.w.net.edge_len[v.piece as usize] * 10.0).round() as u8)).collect::<Vec<_>>();
    let [west, east] = legs;
    assert_eq!(on(0), [(west, 3), (west, 7), (far, 5), (east, 3), (east, 7)]);
    assert_eq!(on(1), [(east, 7), (east, 3), (west, 7), (west, 3)]);
    let passed = a.w.net.line_path(l).iter().map(|&p| path_edge(p)).filter(|e| [west, far, east].contains(e)).collect::<Vec<_>>();
    assert_eq!(passed, [west, far, east]);

    // Two on one piece, which is then cut between them. A save from before they were kept in order has them the other way
    // round, and gets the order on load. One more goes in, and the line runs.
    for (run, shares, saved, cut) in [(0, [0.2, 0.8], false, true), (1, [0.8, 0.2], false, true), (0, [0.2, 0.8], true, false), (1, [0.8, 0.2], true, true)] {
        let (mut a, l, _, far) = detour_line();
        let slot = detour_slot(&a, far, run);
        for t in shares {
            assert_eq!(a.add_line_via(l, far, slot, t), 0, "{}", a.issues());
        }
        if cut {
            assert_eq!(a.add_point(far, 6000.0, 15000.0), 0, "{}", a.issues());
            assert_eq!(a.construct_all(), 0, "{}", a.issues());
        }
        a.settle_owed();
        let vias = a.w.net.line_vias(l);
        assert_eq!(vias.iter().map(|v| (v.run as u32, v.piece != far)).collect::<Vec<_>>(), shares.map(|t| (run, cut && t > 0.5)));
        if saved {
            let path = a.w.net.line_path(l).to_vec();
            a.w.net.line_circuit[l as usize].set_vias(&[vias[1], vias[0]]);
            let bytes = a.save();
            a = TrackApi::new(-73.985, 40.758, true);
            assert!(a.load(&bytes));
            assert_eq!(a.w.net.line_vias(l).iter().map(|v| v.hop_via()).collect::<Vec<_>>(), [vias[0].hop_via(), vias[1].hop_via()], "run {run}, cut {cut}: loaded");
            assert_eq!(a.w.net.line_path(l), path);
        }
        assert_eq!(a.add_line_via(l, far, slot, 0.1), 0, "{}", a.issues());
        a.settle_owed();
        assert!(!a.line_broken(l), "run {run}, saved {saved}, cut {cut}: {:?}", a.w.net.line_vias(l));
    }
}

#[test]
fn t7727_a_waypoint_takes_a_place_it_can_build() {
    for refused in [0, 1, usize::MAX] {
        let (mut a, l, _, far, _) = single_bypass_line();
        stop_places::REFUSE_PLACES.set(refused);
        let hover = a.via_path(l, far, 0, 0.5);
        assert_eq!(stop_places::REFUSE_PLACES.replace(refused), refused.saturating_sub(2));
        let code = a.add_line_via(l, far, 0, 0.5);
        stop_places::REFUSE_PLACES.set(0);
        assert_eq!(code, 0, "{}", a.issues());
        a.settle_owed();
        assert_eq!(a.line_broken(l), refused > 1, "refused {refused}, vias {:?}", a.w.net.line_vias(l));
        assert_eq!(a.w.net.line_vias(l)[0].run, u8::from(refused == 1));
        assert_eq!(lines::tail_rows(&hover, 3), a.line_polylines_of(&[l]));
    }

    // A waypoint one row off, so the line must double back: before X1 with no trip on the track there, however far that
    // goes on, and past X2 with one that turns far beyond B.
    use crate::track::net::{with_bound, Bound, Network};
    let xos = |a: &TrackApi| (0..a.w.net.edge_count() as u32).filter(|&e| a.w.net.edge_ok(e) && a.w.net.is_crossover_single(e)).collect::<Vec<_>>();
    let scene = |past_x2: bool, beyond: f64| {
        let (mut a, l, [sa, x1, x2, sb], far) = detour_line();
        if past_x2 {
            let laid = a.droppable_crossovers(l);
            let [at_b, at_a] = [true, false].map(|b| laid.chunks(3).find(|x| (x[1] > 6000.0) == b).expect("a crossover at each end"));
            // (built, as a planned one goes when the line loses its way)
            assert_eq!(a.construct(&[at_a[0] as u32], &[]), 0, "{}", a.issues());
            assert_eq!(a.drop_auto_crossover(l, at_b[1], at_b[2]), 0, "{}", a.issues());
        }
        (a.w.net.auto_crossovers, a.w.net.auto_turnbacks) = (false, false);
        let end = 12000.0 + beyond;
        let c = node(&mut a.w, end, 0.0, 0);
        edge(&mut a.w, sb, c, &[], 0).unwrap();
        test_util::draw_xo(&mut a, end - 300.0, -2.0, end - 190.0, 2.0);
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        assert_eq!(a.set_stops(l, &[sa, x1, x2, sb]), 0, "{}", a.issues());
        a.set_auto_crossovers(true);
        let leg = detour_leg(&a, if past_x2 { x2 } else { x1 }, far);
        let slot = detour_slot(&a, leg, 0);
        let add = move |a: &mut TrackApi| {
            assert_eq!(a.put_via(l, leg, slot, 0.5, None, Some(place_of(&a, l, 0, 1)), false), 0, "{}", a.issues());
            assert!(!a.line_broken(l));
        };
        (a, l, add)
    };
    let [with, without] = [Bound::On, Bound::Off].map(|bound| {
        let (mut a, l, add) = scene(false, 80000.0);
        Network::take_search_counts();
        with_bound(bound, || add(&mut a));
        (a.w.net.line_data(l), Network::take_search_counts().0)
    });
    assert_eq!(with.0, without.0);
    assert!(with.1 < without.1, "{} states with limits, {} without", with.1, without.1);

    let (mut a, l, add) = scene(true, 20000.0);
    add(&mut a);
    // With each spot for one taken out the line runs the long way, and none is laid that it doesn't use.
    while let Some(&[_, x, y]) = a.droppable_crossovers(l).chunks(3).next().and_then(|x| x.first_chunk::<3>()) {
        assert_eq!(a.drop_auto_crossover(l, x, y), 0, "{}", a.issues());
    }
    assert_eq!(a.take_place(l, via_at(&a, l, 0)), 0, "{}", a.issues());
    let before = xos(&a);
    add(&mut a);
    assert_eq!(xos(&a), before);
    let net = &a.w.net;
    let d = net.line_data(l).unwrap();
    let inp = CycleInput::of(net, l, &d, net.edit_from(l).see(net, &d)).unwrap();
    let trip = net.cycle_cost(&inp.runs(), &[net.line_path(l).to_vec(), net.back_path(l).unwrap()]).unwrap();
    assert!(trip > net.near_limit(&inp.runs()), "the long way, {trip} s");

    // A new crossover is looked for on built track first, so for a line not built yet its trip can be slower than one over
    // blueprint track that isn't near: the quicker one is taken, and no crossover is left that nothing uses.
    for (by_stop, running, whole) in [(false, false, true), (true, false, true), (false, true, true), (true, true, true), (false, true, false)] {
        // Single track A - X1 - S1 - S2 - X2 - Q - P - K with a double stub past K, the one place for a new crossover, and a
        // blueprint loop at P back to Q. The waypoint is past X2, before the stop there. The line takes a blueprint piece
        // S1 - S2, a little shorter than the built one, so it isn't a running line. A `running` one has none, its loop at P is
        // built, and there is a blueprint loop much nearer: that would make it wait, so it goes on to the built one.
        // Not `whole`, the waypoint is on built track that only blueprint leads to: every trip waits, and the near one is taken.
        let mut w = world();
        let [a, x1, s1, s2, x2, q0, p0, q, p, k, end] = [0.0, 1500.0, 2000.0, 6000.0, 6500.0, 8500.0, 10500.0, 23000.0, 25000.0, 35000.0, 37000.0].map(|x| node(&mut w, x, 0.0, 0));
        let mut past_x2 = 0;
        for (from, to) in [(a, x1), (x1, s1), (s2, x2), (x2, q0), (q0, p0), (p0, q), (q, p), (p, k)] {
            let e = crate::track::tests::edge_with(&mut w, from, to, &[], 0, crate::track::tracks::Tracks::new(1), whole || from != x2).unwrap();
            if from == if whole { x2 } else { q0 } {
                past_x2 = e;
            }
        }
        single_edge(&mut w, s1, s2, &[(2500.0, 0.0), (3300.0, 800.0), (4700.0, 800.0), (5500.0, 0.0)]);
        let mut with = |from, to, by: &[(f64, f64)], built| crate::track::tests::edge_with(&mut w, from, to, by, 0, crate::track::tracks::Tracks::new(1), built).unwrap();
        let mut near = None;
        if running {
            near = Some(with(p0, q0, &[(10800.0, 0.0), (11900.0, 1500.0), (10000.0, 2500.0), (8800.0, 0.0)], false));
        } else {
            with(s1, s2, &[], false);
        }
        let around = whole.then(|| with(p, q, &[(25300.0, 0.0), (26400.0, 1500.0), (24500.0, 2500.0), (23300.0, 0.0)], running));
        edge(&mut w, k, end, &[], 0).unwrap();
        let a = crate::track::tests::single_platform_terminus(&mut w, a, 200);
        for n in [x1, x2] {
            station(&mut w, n, 200);
        }
        let mut t = TrackApi::new(-73.985, 40.758, true);
        t.set_cash(1e9);
        t.w = w;
        t.set_auto_crossovers(false);
        let l = t.new_line_id();
        let stops = if by_stop { vec![a, x2] } else { vec![a, x1, x2] };
        assert_eq!(t.set_line_with_trains(l, &stops, 6, 4, 2, 0, 0, "L".into()), 0, "{}", t.issues());
        let via = |t: &mut TrackApi| {
            let n = stops.len();
            assert_eq!(t.put_via(l, past_x2, 0, 0.5, None, Some(place_of(&t, l, 0, n as u32 - 2)), false), 0, "{}", t.issues());
        };
        if by_stop {
            via(&mut t);
        }
        let from_before = t.w.net.edit_from(l);
        t.set_auto_crossovers(true);
        if by_stop {
            assert_eq!(t.add_stop(l, x1), 0, "{}", t.issues());
        } else {
            via(&mut t);
        }
        let net = &t.w.net;
        assert_eq!(net.edit_from(l).running, running && whole);
        let d = net.line_data(l).unwrap();
        assert_eq!(from_before.see(net, &d).view.built_only, running && whole);
        let inp = CycleInput::of(net, l, &d, net.edit_from(l).see(net, &d)).unwrap();
        let trip = net.cycle_cost(&inp.runs(), &[net.line_path(l).to_vec(), net.back_path(l).unwrap()]).unwrap();
        assert_eq!(trip > net.near_limit(&inp.runs()), whole, "{trip} s");
        assert!(net.line_stops(l) == [a, x1, x2] && net.line_path(l).iter().any(|&p| Some(path_edge(p)) == around.or(near)), "round the loop");
        assert!((0..net.edge_count() as u32).all(|e| !net.edge_ok(e) || !net.is_crossover_single(e)), "a crossover nothing uses");
        let slots = slot_price::Slots { n: 1, line: &|_| Some(&d), floors: None, left_out: &[], allow_dup: false };
        let (_, price, ..) = slot_price::choose_slots(net, l, &d, &slots, true, None, None).unwrap();
        assert!(price.on_track && (price.cost.secs - trip).abs() < 0.1, "a stop there costs {} s, not {trip}", price.cost.secs);
        // The way there passes the track past X2 twice, with the loop between. What the list says of a waypoint there stands,
        // the way there or the way back, also where two on the loop's own track are the wrong way round.
        if let Some(around) = around.filter(|_| !by_stop) {
            let piece = |from, to| (0..net.edge_count() as u32).find(|&e| [net.edge_a[e as usize], net.edge_b[e as usize]] == [from, to]).unwrap();
            let mut round = net.line_path(l).iter().map(|&p| path_edge(p)).filter(|e| [piece(q, p), around].contains(e));
            let [one, two] = [(); 2].map(|_| round.next().unwrap());
            let key = |e: u32| net.edge_recs[e as usize].recs()[0].key;
            let first = net.line_vias(l)[0];
            let list = |pieces: &[u32]| {
                let mut d = d.clone();
                d.circuit.set_vias(&pieces.iter().map(|&e| Via { spot: TrackSpot { piece: e, key: key(e), s: 100.0 }, ..first }).collect::<Vec<_>>());
                d
            };
            let order = |pieces: &[u32]| net.passing_order(&list(pieces)).map(|c| c.all_vias().map(|v| v.2.piece).collect::<Vec<_>>());
            let back = piece(q0, p0);
            for good in [[past_x2, one, two, back], [past_x2, back, one, two], [one, two, back, past_x2]] {
                assert_eq!(order(&good), None, "{good:?}");
            }
            assert_eq!(order(&[past_x2, two, one, back]), Some(vec![past_x2, one, two, back]));
        }
    }

    // Two in one gap of a line with no way through. It runs once the track is opened, whichever was clicked first.
    for back_to_front in [false, true] {
        let (mut a, l, _, _, long_way) = single_bypass_line();
        assert_eq!(a.set_edges_oneway(&long_way, &[1, 1, 2]), 0, "{}", a.issues());
        let mut clicks = [long_way[0], long_way[1]];
        if back_to_front {
            clicks.reverse();
        }
        for e in clicks {
            assert_eq!(a.add_line_via(l, e, 0, 0.5), 0, "{}", a.issues());
            assert!(a.line_broken(l));
        }
        assert_eq!(a.w.net.line_vias(l).iter().map(|v| v.piece).collect::<Vec<_>>(), long_way[..2], "back to front {back_to_front}");
        assert_eq!(a.set_edges_oneway(&long_way, &[1, 1, 1]), 0, "{}", a.issues());
        a.settle_owed();
        assert!(!a.line_broken(l), "back to front {back_to_front}");
    }

    // A running line that turns past B: at the end of a double stub, or sooner round a blueprint loop or over a new crossover
    // on the stub. The place with that crossover wins under a limit that cuts the built trip, and the route kept for its commit
    // is the built trip, never the one that waits.
    let mut w = world();
    let [a, b, q, p, k, end] = [0.0, 6500.0, 8500.0, 10500.0, 12500.0, 14500.0].map(|x| node(&mut w, x, 0.0, 0));
    let [_, past_b, ..] = [(a, b), (b, q), (q, p), (p, k)].map(|(from, to)| single_edge(&mut w, from, to, &[]));
    edge(&mut w, k, end, &[], 0).unwrap();
    crate::track::tests::edge_with(&mut w, p, q, &[(10800.0, 0.0), (11900.0, 1500.0), (10000.0, 2500.0), (8800.0, 0.0)], 0, crate::track::tracks::Tracks::new(1), false).unwrap();
    let a = crate::track::tests::single_platform_terminus(&mut w, a, 200);
    station(&mut w, b, 200);
    let mut t = TrackApi::new(-73.985, 40.758, true);
    t.set_cash(1e9);
    t.w = w;
    (t.w.net.auto_crossovers, t.w.net.auto_turnbacks) = (false, false);
    let l = t.new_line_id();
    assert_eq!(t.set_line_with_trains(l, &[a, b], 6, 4, 2, 0, 0, "L".into()), 0, "{}", t.issues());
    assert_eq!(t.put_via(l, past_b, 0, 0.5, None, Some(place_of(&t, l, 0, 0)), false), 0, "{}", t.issues());
    let net = &t.w.net;
    let d = net.line_data(l).unwrap();
    let from = net.edit_from(l);
    assert!(from.running);
    let inp = CycleInput::of(net, l, &d, from.see(net, &d)).unwrap();
    let built = net.cycle_cost(&inp.runs(), &[net.line_path(l).to_vec(), net.back_path(l).unwrap()]).unwrap();
    let near = net.near_limit(&inp.runs());
    let slots = slot_price::Slots { n: 1, line: &|_| Some(&d), floors: None, left_out: &[], allow_dup: false };
    let mut held = built - 1.0;
    for under_near in [false, true] {
        assert_eq!(held < near, under_near, "{held} s, near {near} s");
        let initial = slot_price::Price { cost: crate::track::net::RouteCost::new(false, held), on_track: true };
        let (_, price, _, route) = slot_price::choose_slots(net, l, &d, &slots, true, Some(initial), None).unwrap();
        assert!(!price.on_track && !price.cost.past && price.cost.secs < held, "over a new crossover, {price:?}");
        assert!(route.result.as_ref().is_ok_and(|(_, trip)| !trip.past), "the route kept waits on something unbuilt");
        held = price.cost.secs + 1.0;
    }

    built_track_is_tried_first_unless_a_waypoint_is_off_it();
    a_refused_waypoint_prices_each_place_once();
    a_click_replays_its_hovers_refused_waypoint();
}

/// T-8655: after a hover over a waypoint no place for which stands, the click gives what a click without one gives, and
/// tries no place again. In `Bound::Check` the click tries again and compares.
fn a_click_replays_its_hovers_refused_waypoint() {
    use crate::track::net::{with_bound, Bound, Network};
    use test_util::{edge_at, scenes};
    for bound in [Bound::On, Bound::Check] {
        let [plain, hovered] = [false, true].map(|hover| {
            let scenes::Straight { mut a, stations } = scenes::straight(4, 7000.0, &[(1000.0, "West"), (3000.0, "Mid"), (5000.0, "East")]);
            assert_eq!(a.construct_all(), 0, "{}", a.issues());
            a.set_auto_crossovers(true);
            assert_eq!(a.set_line_with_trains(0, &stations, 4, 2, 0, 0, 0, "L".into()), 0, "{}", a.issues());
            a.settle_owed();
            let e = edge_at(&a, 3500.0);
            let at = a.w.net.project(e, 3500.0, 0.0).0 / a.w.net.edge_len[e as usize];
            with_bound(bound, || {
                if hover {
                    stop_places::REFUSE_PLACES.set(usize::MAX);
                    a.via_path(0, e, 2, at);
                }
                // (a hovered click that tried a place again would lay it, unless it is comparing)
                stop_places::REFUSE_PLACES.set(if hover && bound == Bound::On { 0 } else { usize::MAX });
                Network::take_search_counts();
                let code = a.add_line_via(0, e, 2, at);
                stop_places::REFUSE_PLACES.set(0);
                let searches = Network::take_search_counts();
                if hover && bound == Bound::On {
                    // The 8 states are the click's own commit routing the unrouted line once (`rederive_ops`), which no
                    // hover's dry run keeps; a place tried again would count a crossover proposal.
                    assert_eq!((searches.0, searches.2), (8, 0), "searches in the click after its hover");
                }
                a.settle_owed();
                assert!(a.line_broken(0), "{}", a.issues());
                (code, a.issues(), a.w.net.line_data(0).unwrap())
            })
        });
        assert_eq!(plain, hovered, "{bound:?}");
    }
}

/// The direct piece's track back is planned, so the quickest trip back waits and the built one goes round by X2 and X1.
fn built_track_is_tried_first_unless_a_waypoint_is_off_it() {
    use crate::track::net::{Candidates, CycleRuns, Network};
    let (mut a, l, _, far) = detour_line();
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let [ja, jb] = [1000.0, 11000.0].map(|x| test_util::node_near(&a, x, 0.0));
    let direct = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e) && [a.w.net.edge_a[e as usize], a.w.net.edge_b[e as usize]] == [ja, jb]).unwrap();
    let slots = [0, 1].map(|run| detour_slot(&a, direct, run) as usize);
    a.w.net.edge_recs[direct as usize].recs_mut()[slots[1]].planned = true;
    let net = &a.w.net;
    let d = net.line_data(l).unwrap();
    let spot = |run: usize| TrackSpot { piece: direct, key: net.edge_recs[direct as usize].recs()[slots[run]].key, s: 5000.0 };
    let with_via = |run: usize| {
        let mut d = d.clone();
        d.circuit.insert_via(run, 0, 0, spot(run));
        CycleInput::of(net, l, &d, View::Planned).unwrap()
    };
    let propose = |c: &CycleRuns| {
        Network::take_search_counts();
        let trip = net.propose_cycle(c, &mut Candidates::default()).expect("a trip").cycle;
        (trip, Network::take_search_counts().2)
    };

    // On the built track of that piece: the slower trip on built track goes first.
    let inp = with_via(0);
    let c = inp.runs();
    let (trip, tries) = propose(&c);
    assert_eq!(tries, 1);
    assert!(trip.runs[0].iter().any(|&p| path_edge(p) == direct) && trip.runs[1].iter().any(|&p| path_edge(p) == far), "{trip:?}");
    assert!(trip.runs.iter().flatten().all(|&p| net.entry_built(p)));
    let quick = net.route_cycle(&c).unwrap();
    assert!(quick.cost_s < trip.cost_s && !quick.runs.iter().flatten().all(|&p| net.entry_built(p)), "premise: the planned track is quicker");
    // One that no trip passes, on track that is gone or in a hop the line doesn't have, changes nothing.
    let live = spot(1).hop_via();
    for idle in [(0, (net.edge_count() as u32, 0, 0)), (7, live)] {
        let vias = [&[(0, spot(0).hop_via()), idle][..], &[]];
        assert_eq!(propose(&CycleRuns { vias, ..inp.runs() }), (trip.clone(), 1), "{idle:?}");
    }

    // On the planned track: one try, and the one left out finds only trips that wait.
    let inp = with_via(1);
    let c = inp.runs();
    let (trip, tries) = propose(&c);
    assert_eq!(tries, 1);
    assert!(trip.runs[1].iter().any(|&p| path_edge(p) == direct && !net.entry_built(p)), "{trip:?}");
    let left_out = CycleRuns { view: View { built_only: true, ..c.view }, ..inp.runs() };
    assert!(net.propose_cycle(&left_out, &mut Candidates::default()).is_none_or(|p| p.cycle.past));
}

fn detour_leg(t: &TrackApi, n: u32, middle: u32) -> u32 {
    let net = &t.w.net;
    (0..net.edge_count() as u32).find(|&e| {
        let k = e as usize;
        e != middle && net.edge_ok(e) && [net.edge_a[k], net.edge_b[k]].contains(&n)
    }).unwrap()
}

fn detour_slot(t: &TrackApi, e: u32, run: u32) -> u32 {
    let want = if run == 0 { crate::track::compile::WAY_AB } else { crate::track::compile::WAY_BA };
    t.w.net.slot_ways(e).iter().position(|&w| w & want != 0).expect("slot running run's way") as u32
}

/// `line_visits` and `line_vias` number the line's places from 0 up, a stop two runs share once.
#[track_caller]
fn each_place_has_one_number(a: &TrackApi, l: u32) {
    let visits = a.line_visits(l);
    let runs = [0.0, 1.0].map(|r| visits.chunks_exact(7).filter(|v| v[0] == r).map(|v| (v[3] as usize, v[2])).collect::<Vec<_>>());
    let is_loop = runs[0][0].1 == runs[0].last().unwrap().1;
    let mut all: Vec<usize> = a.line_vias(l).chunks_exact(6).map(|v| v[3] as usize).collect();
    for r in (0..2).filter(|&r| !runs[r].is_empty()) {
        let ends_at = &runs[if is_loop { r } else { 1 - r }];
        assert_eq!(runs[r][0], *ends_at.last().unwrap(), "run {r} of {runs:?}");
        all.extend(runs[r][1..].iter().map(|x| x.0));
    }
    all.sort_unstable();
    assert_eq!(all, (0..all.len()).collect::<Vec<_>>(), "runs {runs:?}");
}

#[test]
fn waypoint_row_insertion() {
    for exact in [false, true] {
        for run in [0, 1] {
            let (mut t, l, [a, x1, x2, b], middle) = detour_line();
            if exact {
                assert_eq!(t.set_line_exact(l, true), 0);
            }
            let edge_at = |n| detour_leg(&t, n, middle);
            let (from, first, stop, last, to) = if run == 0 {
                (a, edge_at(x1), x1, edge_at(x2), b)
            } else {
                (b, edge_at(x2), x2, edge_at(x1), a)
            };
            let add = |t: &mut TrackApi, edge, by, before| {
                let tr = detour_slot(t, edge, run);
                assert_eq!(t.put_via(l, edge, tr, 0.5, None, Some(by), before), 0, "{}", t.issues());
                each_place_has_one_number(t, l);
            };
            // A flipped list can put the next displayed waypoint before the first in running order.
            let stop_by = place_of(&t, l, run, 0);
            add(&mut t, last, stop_by, false);
            let by = via_at(&t, l, 0);
            add(&mut t, first, by, true);
            add(&mut t, middle, by, false);
            let vias = t.w.net.line_vias(l);
            assert_eq!(vias.iter().map(|v| v.piece).collect::<Vec<_>>(), [first, middle, last]);
            assert_eq!(t.undo(), 0);
            // The free search could fit middle between first and last, but that is not the requested slot.
            let before = t.w.net.line_vias(l).to_vec();
            if t.put_via(l, middle, detour_slot(&t, middle, run), 0.5, None, Some(by), true) == 0 {
                assert_eq!(t.w.net.line_vias(l).iter().map(|v| v.piece).collect::<Vec<_>>(), [middle, first, last]);
                assert_eq!(t.undo(), 0);
            }
            assert_eq!(t.w.net.line_vias(l), before);
            // Distance would put first before stop. After the station's row it goes before both, as before the first: the same
            // stops, or the same refusal.
            if exact {
                let put = |t: &mut TrackApi, by, before_it| {
                    let code = t.put_stop_by(l, by, before_it, stop, 2, 255);
                    let out = (code == 0, t.w.net.line_runs(l).clone(), t.w.net.line_vias(l).iter().map(|v| (v.run, v.hop, v.piece)).collect::<Vec<_>>());
                    if code == 0 { assert_eq!(t.undo(), 0); }
                    out
                };
                let row = place_of(&t, l, run, 0);
                let (after_row, before_first) = (put(&mut t, row, false), put(&mut t, by, true));
                assert_eq!(after_row, before_first, "run {run}: right after the station's row");
            }
            if t.put_stop_by(l, by, true, stop, 2, 255) == 0 {
                assert_eq!(t.w.net.line_vias(l).iter().map(|v| v.hop).collect::<Vec<_>>(), [(stop, to); 2]);
                assert_eq!(t.undo(), 0);
            }
            assert_eq!(t.w.net.line_vias(l), before);
            assert_eq!(t.w.net.line_stops(l), &[a, b]);
            assert_eq!(t.put_stop_by(l, by, false, stop, 2, 255), 0, "{}", t.issues());
            let vias = t.w.net.line_vias(l);
            assert_eq!(vias.iter().map(|v| (v.run as u32, v.hop)).collect::<Vec<_>>(), [(run, (from, stop)), (run, (stop, to))]);

            // On one stretch of track a waypoint goes where trains pass it, whichever row asked.
            let (mut t, l, ..) = detour_line();
            if exact {
                assert_eq!(t.set_line_exact(l, true), 0);
            }
            let shares = if run == 0 { [0.2, 0.5, 0.8] } else { [0.8, 0.5, 0.2] };
            let slot = detour_slot(&t, middle, run);
            let by = place_of(&t, l, run, 0);
            assert_eq!(t.put_via(l, middle, slot, shares[0], None, Some(by), false), 0, "{}", t.issues());
            let by = via_at(&t, l, 0);
            assert_eq!(t.put_via(l, middle, slot, shares[2], None, Some(by), false), 0, "{}", t.issues());
            for (row, (k, before)) in [(0, true), (0, false), (1, false)].into_iter().enumerate() {
                let by = via_at(&t, l, k);
                assert_eq!(t.put_via(l, middle, slot, shares[1], None, Some(by), before), 0, "{}", t.issues());
                let len = t.w.net.edge_len[middle as usize];
                let at = t.w.net.line_vias(l).iter().map(|v| (v.s as f64 / len * 10.0).round() / 10.0).collect::<Vec<_>>();
                assert_eq!(at, shares, "exact {exact}, run {run}, row {row}");
                assert_eq!(t.undo(), 0);
            }
        }
    }
    a_stop_added_on_a_circle_goes_right_after_its_row();
}

/// On an exact circle too, where trains pass the new stop before the waypoint and where they pass it after. (There the line
/// has no route from a stop right after the station's row: the player asked for the waypoint after it.)
fn a_stop_added_on_a_circle_goes_right_after_its_row() {
    use crate::track::wasm::test_util::scenes;
    for (run, mid_x, via_x) in [(0, -300.0, 200.0), (0, 200.0, -300.0), (1, 300.0, -200.0), (1, -200.0, 300.0)] {
        let mut r = scenes::double_ring();
        let t = &mut r.a;
        let e = scenes::piece_near(t, mid_x, 1500.0);
        assert_eq!(t.add_station_as(3, e, mid_x, 1500.0, 120, "Mid".into(), scenes::TEMPLATE_SIDE, 2, mid_x, 1500.0), 0, "{}", t.issues());
        assert_eq!(t.construct_all(), 0, "{}", t.issues());
        let mid = scenes::station_named(t, "Mid");
        let l = t.new_line_id();
        assert_eq!(t.set_line_with_trains(l, &[r.st_a, r.st_b, r.st_c, r.st_d, r.st_a], 4, 2, 2, 0, 0, "L".into()), 0, "{}", t.issues());
        assert_eq!(t.set_line_exact(l, true), 0, "{}", t.issues());
        // (along the top: the way out from A to B, the way back from B to A)
        let (from, to) = if run == 0 { (r.st_a, r.st_b) } else { (r.st_b, r.st_a) };
        let row = |t: &TrackApi| place_of(t, l, run, t.w.net.line_runs(l)[run as usize].iter().position(|s| s.node == from).unwrap() as u32);
        let piece = scenes::piece_near(t, via_x, 1500.0);
        let share = t.w.net.project(piece, via_x, 1500.0).0 / t.w.net.edge_len[piece as usize] as f64;
        assert_eq!(t.put_via(l, piece, 1 - run, share, None, Some(row(t)), false), 0, "{}", t.issues());
        let stop_first = (mid_x < via_x) == (run == 0);
        for (by, hop, runs) in [(row(t), (mid, to), stop_first), (via_at(t, l, 0), (from, mid), !stop_first)] {
            assert_eq!(t.put_stop_by(l, by, false, mid, 2, 255), 0, "{}", t.issues());
            assert_eq!(t.w.net.line_vias(l).iter().map(|v| (v.run as u32, v.hop)).collect::<Vec<_>>(), [(run, hop)], "run {run}, stop at {mid_x}");
            assert_eq!(!t.line_broken(l), runs, "run {run}, stop at {mid_x}, waypoint at {via_x}, hop {hop:?}");
            assert_eq!(t.undo(), 0);
        }
    }
}

#[test]
fn waypoint_row_keeps_plain_stop_order() {
    let (mut t, l, [a, x1, x2, b], middle) = detour_line();
    let first = detour_leg(&t, x1, middle);
    let old = [a, x1, b];
    assert_eq!(order_table::with_order(false, || t.set_stops(l, &old)), 0, "{}", t.issues());
    assert_eq!(t.put_via(l, first, detour_slot(&t, first, 0), 0.5, None, Some(place_of(&t, l, 0, 0)), false), 0);
    // The order from t6283_waypoint_stays_on_a_reordered_line doubles back from X2 to X1.
    let requested = [a, x2, x1, b];
    let result = t.put_stop_by(l, via_at(&t, l, 0), false, x2, 2, 255);
    if result == 0 {
        assert_eq!(t.w.net.line_stops(l), requested);
        assert_eq!(t.w.net.line_vias(l)[0].hop, (a, x2));
    } else {
        assert_eq!(t.w.net.line_stops(l), old);
        assert_eq!(t.w.net.line_vias(l)[0].hop, (a, x1));
    }
}

fn on(a: &TrackApi, l: u32, e: u32) -> bool {
    a.w.net.line_path(l).iter().any(|&p| path_edge(p) == e)
}

/// A waypoint on the long way round takes the line there through X1 and X2 without stopping; its stops stay A and B.
/// The save carries it and writes it back; with the block cut off the line has none. Removing its track drops it, and the
/// line runs the direct way again.
#[test]
fn a_waypoint_moves_the_route_and_the_save_keeps_it() {
    let (mut a, l, [sa, x1, x2, sb], far) = detour_line();
    assert!(!on(&a, l, far), "the direct way first");
    assert!(!a.save().windows(4).any(|w| w == b"LRW1"), "no waypoint: no block");
    let tr = detour_slot(&a, far, 0);
    assert_eq!(a.add_line_via(l, far, tr, 0.5), 0, "{}", a.issues());
    assert!(on(&a, l, far), "round by the waypoint");
    assert_eq!(a.w.net.line_stops(l), &[sa, sb], "its stops as they were");
    assert!(a.w.svc.lines[l as usize].ok, "and it runs");
    let vias = a.line_vias(l);
    assert_eq!(vias.len(), 6);
    assert_eq!((vias[0], vias[1], vias[3], vias[4], vias[5]), (far as f64, tr as f64, 0.0, 0.0, 0.0));
    assert!((vias[2] - 0.5).abs() < 1e-3, "{vias:?}");
    assert_eq!(a.w.net.line_vias(l)[0].hop, (sa, sb));
    assert_eq!(a.removal_lines(&[far], &[]), vec![l as f64, 0.0, 0.0, 1.0], "removal asks about losing the waypoint");
    let nodes: Vec<u32> = a.w.net.line_path(l).iter().map(|&p| a.w.net.path_nodes(p).1).collect();
    assert!(nodes.contains(&x1) && nodes.contains(&x2), "it passes X1 and X2");
    a.settle_owed();
    let bytes = a.save();
    let at = bytes.windows(4).rposition(|w| w == b"LRW1").expect("LRW1 written");
    let mut b = TrackApi::new(-73.985, 40.758, true);
    assert!(b.load(&bytes));
    assert_eq!(b.w.net.line_vias(l), a.w.net.line_vias(l));
    assert_eq!(b.w.net.line_path(l), a.w.net.line_path(l));
    assert_eq!(b.save(), bytes, "and writes it back");
    assert!(save::decode(&bytes[..at]).map(|n| n.load_table.vias.is_empty()).unwrap(), "without the block none has one");
    // From before the runs were saved, and in the frame of the oldest saves.
    let runs_at = bytes.windows(4).rposition(|w| w == b"LRS1").expect("LRS1 written");
    let old_frame = save::convert_frame(&bytes, crate::track::frame::FrameKind::Equirect).unwrap();
    assert_ne!(save::twt7_frame(&old_frame), save::twt7_frame(&bytes), "premise: another frame");
    for old in [&bytes[..runs_at], &old_frame[..]] {
        let mut b = TrackApi::new(-73.985, 40.758, true);
        assert!(b.load(old));
        assert_eq!(b.w.net.line_vias(l).iter().map(|v| (v.piece, v.key, v.run, v.hop, v.hop_idx)).collect::<Vec<_>>(), [(far, a.w.net.line_vias(l)[0].key, 0, (sa, sb), 0)]);
        assert!(b.line_vias(l).iter().zip(&vias).all(|(x, y)| (x - y).abs() < 1e-3), "{:?} {vias:?}", b.line_vias(l));
        assert!(!b.line_broken(l) && on(&b, l, far));
    }
    // the track's removal drops it, the line back on the direct way
    assert_eq!(a.delete_edge(far), 0, "{}", a.issues());
    assert!(a.w.net.line_vias(l).is_empty(), "dropped with its track");
    assert!(a.w.svc.lines[l as usize].ok && !on(&a, l, far));
    assert_eq!(a.undo(), 0);
    assert_eq!(a.w.net.line_vias(l).len(), 1, "undo puts it back");
    // a click on it takes it out
    assert_eq!(a.take_place(l, via_at(&a, l, 0)), 0, "{}", a.issues());
    assert!(a.w.net.line_vias(l).is_empty() && !on(&a, l, far));

    a_saved_waypoint_waits_for_its_stops();
    a_waiting_waypoint_moves_to_the_hop_of_its_stops();
}

fn has_repeat_seg(path: &[crate::track::net::PathEntry]) -> bool {
    use crate::track::net::{path_dir, path_part};
    let mut seen: Vec<(u32, u32, u32)> = vec![];
    for &p in path {
        let seg = (path_edge(p), path_part(p), path_dir(p));
        if seen.contains(&seg) {
            return true;
        }
        seen.push(seg);
    }
    false
}

fn single_edge(w: &mut crate::track::world::TrackWorld, a: u32, b: u32, pts: &[(f64, f64)]) -> u32 {
    let id = w.net.alloc_edge();
    let pis = pts.iter().map(|&(x, y)| Corner::new(x, y, 0.0)).collect();
    w.apply(lay_piece(&w.net, id, EdgeData {
        a, b, tracks: crate::track::tracks::Tracks::new(1), pis, ramps: vec![], built: true, off: false,
        kind: TrackKind::Regular, sep: false, day: 0, limit: 0, ramp: 0, shift: Default::default(), bundle: Default::default(),
    }))
    .unwrap();
    id
}

/// `detour_line`, except the bypass `ja - x1 - x2 - jb` is single-track (so `set_edges_oneway` can set it to 1-way
/// with no partner track). Returns `(api, line, [a, x1, x2, b], far, detour_edges)`.
fn single_bypass_line() -> (TrackApi, u32, [u32; 4], u32, Vec<u32>) {
    let mut w = world();
    let a = node(&mut w, 0.0, 0.0, 0);
    let ja = node(&mut w, 1000.0, 0.0, 0);
    let jb = node(&mut w, 11000.0, 0.0, 0);
    let b = node(&mut w, 12000.0, 0.0, 0);
    let x1 = node(&mut w, 4000.0, 15000.0, 0);
    let x2 = node(&mut w, 8000.0, 15000.0, 0);
    single_edge(&mut w, a, ja, &[]);
    edge(&mut w, ja, jb, &[], 0).unwrap();
    single_edge(&mut w, jb, b, &[]);
    let d1 = single_edge(&mut w, ja, x1, &[(2500.0, 0.0), (2500.0, 15000.0)]);
    let far = single_edge(&mut w, x1, x2, &[]);
    let d3 = single_edge(&mut w, x2, jb, &[(9500.0, 15000.0), (9500.0, 0.0)]);
    let [a, b] = [a, b].map(|n| crate::track::tests::single_platform_terminus(&mut w, n, 200));
    for n in [x1, x2] {
        station(&mut w, n, 200);
    }
    let mut t = TrackApi::new(-73.985, 40.758, true);
    t.set_cash(1e9);
    t.w = w;
    let l = t.new_line_id();
    assert_eq!(t.set_line_with_trains(l, &[a, b], 6, 4, 2, 0, 0, "L".into()), 0, "{}", t.issues());
    (t, l, [a, x1, x2, b], far, vec![d1, far, d3])
}

/// T-5175: on a stop-twice line (`[A, B, A, B]`), a waypoint pinned to the second `A -> B` hop (index 2) routes only
/// hop 2 via the detour while keeping hop 0 direct, and round-trips through `LRW1`.
#[test]
fn stop_twice_line_binds_waypoint_to_exact_hop_occurrence() {
    let mut w = world();
    let a = node(&mut w, 0.0, 0.0, 0);
    let ja = node(&mut w, 1000.0, 0.0, 0);
    let jb = node(&mut w, 11000.0, 0.0, 0);
    let b = node(&mut w, 12000.0, 0.0, 0);
    let x1 = node(&mut w, 4000.0, 15000.0, 0);
    let x2 = node(&mut w, 8000.0, 15000.0, 0);
    single_edge(&mut w, a, ja, &[]);
    single_edge(&mut w, ja, jb, &[]);
    single_edge(&mut w, jb, b, &[]);
    single_edge(&mut w, ja, x1, &[(2500.0, 0.0), (2500.0, 15000.0)]);
    let far = single_edge(&mut w, x1, x2, &[]);
    single_edge(&mut w, x2, jb, &[(9500.0, 15000.0), (9500.0, 0.0)]);
    let [a, b] = [a, b].map(|n| crate::track::tests::single_platform_terminus(&mut w, n, 200));
    let mut t = TrackApi::new(-73.985, 40.758, true);
    t.set_cash(1e9);
    t.w = w;
    let l = t.new_line_id();
    assert_eq!(t.set_line_with_trains(l, &[a, b], 6, 4, 2, 0, 0, "L".into()), 0, "{}", t.issues());
    let (mut a_api, sa, sb) = (t, a, b);
    assert_eq!(a_api.set_stops(l, &[sa, sb, sa, sb]), 0, "{}", a_api.issues());
    assert_eq!(a_api.set_line_exact(l, true), 0, "{}", a_api.issues());
    assert!(!on(&a_api, l, far));

    // Pin waypoint to hop 2 (the second `A -> B` occurrence, run 0).
    assert_eq!(a_api.put_via(l, far, 0, 0.5, None, Some(place_of(&a_api, l, 0, 2)), false), 0, "{}", a_api.issues());
    let lv = a_api.line_vias(l);
    assert_eq!(lv.len(), 6);
    assert_eq!((lv[0], lv[1], lv[3], lv[4], lv[5]), (far as f64, 0.0, 2.0, 2.0, 0.0));
    let v = a_api.w.net.line_vias(l)[0];
    assert_eq!((v.hop, v.hop_idx, v.run), ((sa, sb), 2, 0));

    // Hop 0 (`A -> B` first time) stays direct; hop 2 (`A -> B` second time) detours through `far`.
    let e = a_api.w.net.shunt_m(&a_api.w.net.line_run_stops(l));
    let rules = a_api.w.net.line_rules(l);
    let path = a_api.w.net.line_path(l);
    let stops = a_api.w.net.line_stops(l);
    assert!(!a_api.w.net.path_hits_vias_in_hop(e, stops, path, rules, &[(0, v.hop_via())]), "hop 0 stays direct");
    assert!(a_api.w.net.path_hits_vias_in_hop(e, stops, path, rules, &[(2, v.hop_via())]), "hop 2 detours via far");

    // Save/load round-trip keeps exact hop_idx = 2.
    a_api.settle_owed();
    let bytes = a_api.save();
    let mut b_api = TrackApi::new(-73.985, 40.758, true);
    assert!(b_api.load(&bytes));
    assert_eq!(b_api.w.net.line_vias(l), a_api.w.net.line_vias(l));
    assert_eq!(b_api.w.net.line_path(l), a_api.w.net.line_path(l));
    assert_eq!(b_api.save(), bytes);
}

/// Line `l`'s floor and its cheapest trip's cost with waypoints at shares `at` of piece `e`, in that order, in run 0's hop `hop`.
fn floor_and_cost(t: &TrackApi, l: u32, e: u32, at: &[f32], hop: u32) -> (f64, Option<f64>) {
    let net = &t.w.net;
    let mut d = net.line_data(l).unwrap();
    let slot = detour_slot(t, e, 0) as usize;
    let (key, len) = (net.edge_recs[e as usize].recs()[slot].key, net.edge_len[e as usize] as f32);
    for (i, x) in at.iter().enumerate() {
        d.circuit.insert_via(0, hop as usize, i, TrackSpot { piece: e, key, s: x * len });
    }
    let inp = CycleInput::of(net, l, &d, View::Planned).unwrap();
    let floor = net.cycle_floor(&inp.runs()).expect("a floor");
    let cost = net.route_cycle(&inp.runs()).map(|cy| cy.cost_s);
    assert!(cost.is_none_or(|c| floor <= c), "floor {floor} over {cost:?}, waypoints {at:?} in hop {hop}");
    (floor, cost)
}

/// The estimate that aims the search counts waypoints and is never above a trip's cost, also where trains don't run to an
/// end of the waypoint's piece, or pass two on one piece. The search checks it at every step too (`Bound::Check`).
#[test]
fn t7735_the_estimate_counts_waypoints_and_is_never_too_high() {
    let single = single_bypass_line();
    for (t, l, far) in [detour_line(), (single.0, single.1, single.2, single.3)].map(|(t, l, _, far)| (t, l, far)) {
        let plain = floor_and_cost(&t, l, far, &[], 0).0;
        let (floor, cost) = floor_and_cost(&t, l, far, &[0.5], 0);
        assert!(floor > plain + 60.0 && cost.is_some(), "{plain} to {floor}, {cost:?}");
        let (two, cost) = floor_and_cost(&t, l, far, &[0.25, 0.75], 0);
        assert!((two - floor).abs() < 1e-3 && cost.is_some(), "two on one piece count once: {floor}, {two}");
        floor_and_cost(&t, l, far, &[0.75, 0.25], 0);
    }

    // A hop far from the waypoint can't win, and its floor says so.
    let (mut t, l, [a, x1, x2, b], far) = detour_line();
    assert_eq!(t.set_stops(l, &[a, x1, x2, b]), 0, "{}", t.issues());
    let first = detour_leg(&t, x1, far);
    let (near, cost) = floor_and_cost(&t, l, first, &[0.5], 0);
    assert!(floor_and_cost(&t, l, first, &[0.5], 2).0 > near.max(cost.unwrap()), "near {near}, {cost:?}");

    // Stop B is the node at one end of the waypoint's piece, a single-track tail its trains turn on.
    let (mut t, l, [_, _, _, b], _) = detour_line();
    let end = node(&mut t.w, 15000.0, 0.0, 0);
    let tail = single_edge(&mut t.w, b, end, &[]);
    let on_tail = [0.1, 0.5, 0.9].map(|at| floor_and_cost(&t, l, tail, &[at], 0).1.is_some());

    // Every stop is partway along the waypoint's piece.
    let test_util::scenes::DoubleLine { a: t, line, main, .. } = test_util::scenes::double_line();
    let between_stops = [0, 1].map(|hop| floor_and_cost(&t, line, main, &[0.25], hop).1.is_some());

    // Trains join and leave the waypoint's piece at blueprint branches, far from both ends.
    use test_util::{ends, free, node_near};
    let mut t = test_util::api_rich();
    assert_eq!(t.add_route(&ends(free(0.0, 0.0), free(20000.0, 0.0)), &[], 1, false), 0, "{}", t.issues());
    assert_eq!(t.construct_all(), 0, "{}", t.issues());
    let host = test_util::scenes::piece_near(&t, 10000.0, 0.0);
    let stops = [(8000.0, 5000.0, -2000.0), (12000.0, 15000.0, 2000.0)].map(|(x, sx, sy)| {
        assert_eq!(t.add_route(&ends([2.0, host as f64, x, 0.0, 0.0], free(sx, sy)), &[], 1, false), 0, "{}", t.issues());
        let n = node_near(&t, sx, sy);
        assert_eq!(t.add_station(1, n, sx, sy, 200, "S".into()), 0, "{}", t.issues());
        t.last_stations()[0]
    });
    assert_eq!(t.w.net.edge_recs[host as usize].blueprint_nodes().len(), 2, "premise: the piece stays whole");
    let l = t.new_line_id();
    assert_eq!(t.set_line_with_trains(l, &stops, 2, 2, 2, 0, 0, "L".into()), 0, "{}", t.issues());
    let between_branches = floor_and_cost(&t, l, host, &[0.5], 0).1.is_some();
    assert!(on_tail.contains(&true) && between_stops.contains(&true) && between_branches,
        "premise: trains pass the waypoint: {on_tail:?}, {between_stops:?}, {between_branches}");
}

/// T-5175: a 1-way bypass track with no partner routes ONLY the matching direction (forward or return), never flips
/// onto the opposite run, never traverses a segment twice in a loop, and round-trips `run = 1` vias in `LRW2`.
#[test]
fn one_way_bypass_routes_matching_direction_only_and_never_loops() {
    let (mut a, l, [sa, _, _, sb], far, detour_edges) = single_bypass_line();

    // 1. Make detour 1-way WEST (`B -> A`, dir = 2 on each edge `ja->x1`, `x1->x2`, `x2->jb`).
    assert_eq!(a.set_edges_oneway(&detour_edges, &[2, 2, 2]), 0, "{}", a.issues());
    assert!(!a.w.net.via_two_way(&TrackSpot { piece: far, key: 0, s: 0.0 }));

    // Trying to pin the westbound 1-way bypass onto forward (`run = 0`) must refuse rather than loop.
    assert_ne!(a.put_via(l, far, 0, 0.5, None, Some(place_of(&a, l, 0, 0)), false), 0, "wrong-way 1-way bypass refused on run 0");
    assert!(a.w.net.line_vias(l).is_empty());

    assert_eq!(a.issue_kinds(), "OneWayReach");

    // Unpinned `add_line_via` searches both forward and return hops and binds to `run = 1`.
    assert_eq!(a.add_line_via(l, far, 0, 0.5), 0, "{}", a.issues());
    assert_eq!(a.w.net.line_vias(l).len(), 1);
    let v = a.w.net.line_vias(l)[0];
    assert_eq!((v.hop, v.hop_idx, v.run), ((sb, sa), 0, 1));
    assert!(!on(&a, l, far), "forward stays direct");
    assert!(a.w.net.path_reversals(a.w.net.line_path(l)).is_empty());
    let back = a.w.net.back_path(l).expect("return run");
    assert!(back.iter().any(|&p| path_edge(p) == far), "return uses 1-way bypass");
    assert!(a.w.net.path_reversals(&back).is_empty(), "return has no reversals");
    assert!(!has_repeat_seg(&back), "return never repeats a segment");
    let lv = a.line_vias(l);
    assert_eq!(lv.len(), 6);
    assert_eq!((lv[0], lv[1], lv[3], lv[4], lv[5]), (far as f64, 0.0, 1.0, 0.0, 1.0));

    // Save writes `LRW2` (not `LRW1`) and reloads identically.
    a.settle_owed();
    let bytes = a.save();
    assert!(!bytes.windows(4).any(|w| w == b"LRW1"), "no run-0 via: no LRW1");
    let at = bytes.windows(4).rposition(|w| w == b"LRW2").expect("LRW2 written");
    let mut b = TrackApi::new(-73.985, 40.758, true);
    assert!(b.load(&bytes));
    assert_eq!(b.w.net.line_vias(l), a.w.net.line_vias(l));
    assert_eq!(b.w.net.line_path(l), a.w.net.line_path(l));
    assert_eq!((b.w.net.back_path(l), b.w.net.back_rows(l)), (a.w.net.back_path(l), a.w.net.back_rows(l)));
    assert_eq!(b.save(), bytes, "LRW2 round-trips byte-identically");
    assert!(save::decode(&bytes[..at]).map(|n| n.load_table.vias.is_empty()).unwrap());

    // Corrupt `LRW2` (bad piece / out-of-range hop) loads cleanly with it skipped.
    let varint = |mut n: u64| {
        let mut out = vec![];
        loop {
            let byte = (n & 0x7f) as u8;
            n >>= 7;
            if n == 0 { out.push(byte); return out; }
            out.push(byte | 0x80);
        }
    };
    for (e, k) in [(far as u64 + (1 << 32), 0), (far as u64, u64::MAX)] {
        let mut bad = bytes[..at].to_vec();
        bad.extend_from_slice(b"LRW2");
        for n in [1, l as u64, 1, e, 0, 5, k] {
            bad.extend(varint(n));
        }
        let net = save::decode(&bad).expect("corrupt LRW2 loads");
        assert!(net.load_table.vias.is_empty(), "e {e}, k {k}");
    }

    // Undo restores direct return and drops the waypoint.
    assert_eq!(a.undo(), 0, "{}", a.issues());
    assert!(a.w.net.line_vias(l).is_empty());
    assert!(!a.w.net.back_path(l).unwrap().iter().any(|&p| path_edge(p) == far));

    // 2. Flip detour to 1-way EAST (`A -> B`, dir = 1): unpinned `add_line_via` binds to `run = 0`, and return stays
    //    direct (never flipped onto the opposite direction when no partner exists).
    assert_eq!(a.set_edges_oneway(&detour_edges, &[1, 1, 1]), 0, "{}", a.issues());
    assert_eq!(a.add_line_via(l, far, 0, 0.5), 0, "{}", a.issues());
    let v = a.w.net.line_vias(l)[0];
    assert_eq!((v.hop, v.hop_idx, v.run), ((sa, sb), 0, 0));
    assert!(on(&a, l, far), "forward uses 1-way east bypass");
    assert!(!has_repeat_seg(a.w.net.line_path(l)));
    let back = a.w.net.back_path(l).expect("return run");
    assert!(!back.iter().any(|&p| path_edge(p) == far), "return stays direct without flipping 1-way via");
    assert!(a.w.net.path_reversals(&back).is_empty());
    assert!(!has_repeat_seg(&back));
}

/// T-5670: placing a waypoint on double track routes the full cycle and stores a joined return.
#[test]
fn a_waypoint_on_double_track_stores_a_joined_return() {
    let crate::track::wasm::test_util::scenes::DoubleLine { mut a, line: l, main, .. } =
        crate::track::wasm::test_util::scenes::double_line();
    assert!(!a.line_broken(l), "premise: L not broken");
    assert!(a.w.net.back_path(l).is_some(), "premise: a way back is stored");
    assert!(a.runs_join(l), "premise: runs_join");

    let key = a.w.net.line_path(l).iter().copied().find(|&p| path_edge(p) == main).map(crate::track::net::path_key).expect("premise: run 0 uses main");
    let slot = a.w.net.edge_recs[main as usize].slot_of(key).expect("premise: slot on main") as u32;
    assert_eq!(a.add_line_via(l, main, slot, 0.25), 0, "{}", a.issues());
    assert!(a.w.net.line_back[l as usize].is_some(), "line_back stored");
    assert!(a.runs_join(l), "runs join");
    assert_eq!(a.w.net.line_vias(l).len(), 1);
    assert_eq!(a.w.net.line_vias(l)[0].run, 0);
    assert!(!a.line_broken(l), "L not broken");
    let back_stops = a.w.net.back_rows(l);
    assert!(a.w.net.cycle_vias(&back_stops, a.w.net.circuit(l), 1).is_empty(), "run 1 holds no copy of run 0 waypoint");
}

/// T-6022 Guard C: an unreachable waypoint stays in `line_vias` and leaves the line broken instead of vanishing;
/// adding another keeps the line broken. Dropping one of two unreachable waypoints on a broken
/// line succeeds (R35).
#[test]
fn t6022_unreachable_waypoint_breaks_line() {
    let (mut a, l, _, far, detour_edges) = single_bypass_line();
    assert_eq!(a.set_edges_oneway(&detour_edges, &[1, 1, 1]), 0, "{}", a.issues());
    assert_eq!(a.add_line_via(l, far, 0, 0.5), 0, "{}", a.issues());
    assert_eq!(a.w.net.line_vias(l).len(), 1);
    assert_eq!(a.w.net.line_vias(l)[0].run, 0);
    assert!(on(&a, l, far));

    // Flipping only the entry leg `d1` west makes `far` unreachable (`d1` exits `x1`, `far` exits `x1`): the waypoint
    // stays in `line_vias` and the line breaks.
    let ja = a.w.net.edge_a[detour_edges[0] as usize];
    let jb = a.w.net.edge_b[detour_edges[2] as usize];
    let direct = (0..a.w.net.edge_count() as u32)
        .find(|&e| a.w.net.edge_ok(e) && [a.w.net.edge_a[e as usize], a.w.net.edge_b[e as usize]] == [ja, jb])
        .unwrap();
    assert_eq!(a.add_station(3, direct, 6000.0, 0.0, 200, "M".into()), 0, "{}", a.issues());
    let mid = a.w.net.anchors_by_record(direct)[0].0;
    assert_eq!(a.set_edges_oneway(&detour_edges, &[2, 1, 1]), 0, "{}", a.issues());
    assert_eq!(a.w.net.line_vias(l).len(), 1, "unreachable waypoint stays in line_vias");
    assert!(a.line_broken(l), "unreachable waypoint leaves line broken");

    // Neither kind of stop edit should discard the unreachable waypoint; unrouted commits re-hop it to the new stops.
    let vias_broken = a.w.net.line_vias(l).to_vec();
    let stops_broken = a.w.net.line_stops(l).to_vec();
    let expected_mid = [Via { hop: (mid, stops_broken[1]), hop_idx: 1, ..vias_broken[0] }];
    assert_eq!(a.add_stop(l, mid), 0, "add_stop commits unrouted while waypoint is unreachable: {}", a.issues());
    assert!(a.line_broken(l), "line stays broken with unreachable waypoint");
    assert_eq!(a.w.net.line_vias(l), expected_mid.as_slice(), "unrouted add_stop keeps unreachable waypoint on new hop");
    assert!(a.w.net.line_stops(l).contains(&mid));
    assert_eq!(a.undo(), 0);
    let order = [stops_broken[0], mid, stops_broken[1]];
    assert_eq!(a.set_stops(l, &order), 0, "{}", a.issues());
    assert!(a.line_broken(l) && a.w.net.line_path(l).is_empty());
    assert_eq!(a.w.net.line_vias(l), expected_mid.as_slice());
    assert_eq!(a.w.net.line_stops(l), &order);
    assert_eq!(a.undo(), 0);

    // Dropping it makes the line run again, direct.
    assert_eq!(a.take_place(l, via_at(&a, l, 0)), 0, "{}", a.issues());
    assert!(a.w.net.line_vias(l).is_empty());
    assert!(!a.line_broken(l) && !on(&a, l, far), "line runs direct again");

    assert_eq!(a.set_edges_oneway(&detour_edges, &[1, 1, 1]), 0, "{}", a.issues());
    assert_eq!(a.add_line_via(l, far, 0, 0.25), 0, "{}", a.issues());
    assert_eq!(a.add_line_via(l, far, 0, 0.75), 0, "{}", a.issues());
    assert_eq!(a.w.net.line_vias(l).len(), 2);
    assert_eq!(a.set_edges_oneway(&detour_edges, &[2, 1, 1]), 0, "{}", a.issues());
    assert!(a.line_broken(l));
    assert_eq!(a.w.net.line_vias(l).len(), 2);

    let vias_before = a.w.net.line_vias(l).to_vec();
    let runs_before = a.w.net.line_runs(l).clone();
    use crate::track::net::Network;
    // The counter measures settled states. Compare with routing the committed place once.
    let check_work = |a: &TrackApi, limit| {
        let (settled, _, proposals, _) = Network::take_search_counts();
        assert_eq!(proposals, 0);
        let net = &a.w.net;
        let d = net.line_data(l).unwrap();
        assert!(vias::route_via_cand(net, l, &d, false, f64::INFINITY, net.edit_from(l).see(net, &d)).is_none());
        let once = Network::take_search_counts().0;
        assert!(settled <= limit * once, "{settled} states, {once} for one search");
    };
    assert!(a.auto_crossovers());
    let row = place_of(&a, l, 0, 0);
    let out = via_at(&a, l, 0);
    for (drag, by, limit) in [(Some(out), None, 2usize), (None, Some(row), 1)] {
        Network::take_search_counts();
        assert_eq!(a.put_via(l, far, 0, 0.5, drag, by, false), 0, "{}", a.issues());
        assert!(a.line_broken(l));
        check_work(&a, limit);
        assert_eq!(a.undo(), 0);
    }
    Network::take_search_counts();
    assert_eq!(a.add_line_via(l, far, 0, 0.5), 0, "{}", a.issues());
    check_work(&a, 2);
    assert!(a.line_broken(l));
    assert_eq!(a.w.net.line_vias(l).len(), 3);
    assert_eq!(a.w.net.line_runs(l), &runs_before);
    assert_eq!(a.undo(), 0);
    assert_eq!(a.w.net.line_vias(l), vias_before.as_slice());
    assert_eq!(a.w.net.line_runs(l), &runs_before);

    assert_eq!(a.take_place(l, via_at(&a, l, 0)), 0, "dropping one of two unreachable waypoints succeeds: {}", a.issues());
    assert_eq!(a.w.net.line_vias(l).len(), 1);
    assert!(a.line_broken(l));
    assert_eq!(a.take_place(l, via_at(&a, l, 0)), 0, "{}", a.issues());
    assert!(a.w.net.line_vias(l).is_empty());
    assert!(!a.line_broken(l) && !on(&a, l, far));

    // An edit elsewhere on the line keeps a live waypoint even when its path misses it (no E5 drop).
    let missed = Via {
        spot: TrackSpot { piece: far, key: 0, s: (a.w.net.edge_len[far as usize] * 0.5) as f32 },
        hop: (stops_broken[0], stops_broken[1]),
        hop_idx: 0,
        run: 0,
    };
    a.w.net.line_circuit[l as usize].set_vias(&[missed]);
    assert_eq!(a.delete_edge(direct), 0, "{}", a.issues());
    assert_eq!(a.w.net.line_vias(l), [missed], "a live waypoint its path misses stays");

    t7785_broken_line_waypoint_survives_stop_edit_and_save();
    t8460_waypoint_retries_an_unreachable_auto_end();
    a_stop_after_a_row_past_the_line_is_refused();
}

fn stopped_with_auto_end(reachable: bool) -> (TrackApi, u32, u32, u32, u16) {
    let test_util::scenes::DoubleLine { mut a, line, main, east, .. } = test_util::scenes::double_line();
    let net = &a.w.net;
    let path = net.line_path(line).iter().copied().find(|&p| path_edge(p) == main).unwrap();
    let slot = net.edge_recs[main as usize].slot_of(crate::track::net::path_key(path)).unwrap() as u32;
    let mut d = net.line_data(line).unwrap();
    let last = d.circuit.runs()[0].len() - 1;
    let end = d.circuit.runs()[0][last];
    let list = if reachable { 1 << end.place.unwrap() } else { 0b11 << 12 };
    d.circuit.change_stop(0, last, |s| {
        if !reachable {
            s.put(east, crate::track::runs::EXACT_ONLY, None);
        }
        s.light(list);
    });
    assert_eq!(a.commit_unrouted(line, &d, vec![], super::crossovers::EditKind::Add), 0, "{}", a.issues());
    assert!(a.line_broken(line));
    let held = a.w.net.line_runs(line)[0].last().unwrap();
    assert!(!held.is_pinned() && held.lit == list, "{held:?}");
    (a, line, main, slot, list)
}

fn t8460_waypoint_retries_an_unreachable_auto_end() {
    let (mut a, line, main, slot, _) = stopped_with_auto_end(false);
    test_util::auto_off(&mut a);
    assert_eq!(a.add_line_via(line, main, slot, 0.25), 0, "{}", a.issues());
    assert!(!a.line_broken(line), "the waypoint is reachable on another platform");
    a.w.settle_owed();
    let end = a.w.net.line_runs(line)[0].last().unwrap();
    assert_eq!(end.place, Some(0));
    let alt = a.terminal_alt_ends(line).into_iter().find(|alt| alt.station == end.node).unwrap();
    let other = a.w.net.arrive_place(end.node, end.side, alt.alt_track).unwrap();
    assert_ne!(other, 0);
    assert_eq!(end.lit, (1 << 0) | (1 << other), "only the arrival and its reachable alternate");
}

fn t8460_waypoint_keeps_a_reachable_auto_end() {
    let (mut a, line, main, slot, list) = stopped_with_auto_end(true);
    a.set_auto_crossovers(true);
    assert_eq!(a.add_line_via(line, main, slot, 0.25), 0, "{}", a.issues());
    assert!(!a.line_broken(line));
    let end = a.w.net.line_runs(line)[0].last().unwrap();
    assert_eq!((end.place, end.lit), (Some(list.trailing_zeros() as u8), list));
}

fn t8460_stopped_waypoint_searches_only_the_nearest_directions() {
    use crate::track::net::Network;
    use test_util::{ends, free, scenes::{double_line, piece_near}};
    let test_util::scenes::DoubleLine { mut a, line, .. } = double_line();
    assert_eq!(a.add_route(&ends(free(-3000.0, -2000.0), free(-2000.0, -2000.0)), &[], 1, false), 0, "{}", a.issues());
    let apart = piece_near(&a, -2500.0, -2000.0);
    assert_eq!(a.add_line_via(line, apart, 0, 0.5), 0, "{}", a.issues());
    assert!(a.line_broken(line));
    let east = piece_near(&a, 2200.0, 0.0);
    let row = place_of(&a, line, 0, 1);
    for (listed, attempts) in [(true, 2), (false, 1)] {
        if !listed {
            a.w.net.each_line_stop(line, |s| s.lit = 0);
        }
        let d = a.w.net.line_data(line).unwrap();
        assert_eq!(CycleInput::of(&a.w.net, line, &d, View::Planned).unwrap().runs().unlisted().is_some(), listed);
        for (auto, by, proposals) in [(true, None, 2 * attempts), (true, Some(row), attempts), (false, None, 0)] {
            a.set_auto_crossovers(auto);
            Network::take_search_counts();
            assert_eq!(a.put_via(line, east, 0, 0.75, None, by, false), 0, "{}", a.issues());
            assert_eq!(Network::take_search_counts().2, proposals);
            assert!(a.line_broken(line));
            assert_eq!(a.undo(), 0);
        }
    }
}

/// T-6146: lay real crossovers + two-way south approaches on `a - ja` and `jb - b` so westbound trains can reach a
/// south-side bypass off a continuing double without hidden switches.
fn add_bypass_crossovers(t: &mut TrackApi, a_ja: u32, jb_b: u32, ja: u32, jb: u32) {
    use crate::track::wasm::test_util::{at_node, ends, node_near};
    for (e, x1, x2) in [(a_ja, 300.0, 500.0), (jb_b, 5500.0, 5700.0)] {
        t.set_route_join(&[x1, 2.0, x2, -2.0]);
        assert_eq!(t.add_route(&ends([2.0, e as f64, x1, 2.0, 0.0], [2.0, e as f64, x2, -2.0, 0.0]), &[], 1, false), 0, "{}", t.issues());
        let (n1, n2) = (node_near(t, x1, 0.0), node_near(t, x2, 0.0));
        t.set_route_join(&[x1, -2.0, x2, 2.0]);
        assert_eq!(t.add_route(&ends(at_node(t, n1), at_node(t, n2)), &[], 1, false), 0, "{}", t.issues());
    }
    t.set_route_join(&[]);
    assert_eq!(t.construct_all(), 0, "{}", t.issues());
    let (n500, n5500) = (node_near(t, 500.0, 0.0), node_near(t, 5500.0, 0.0));
    for (m, n) in [(n500, ja), (jb, n5500)] {
        let app = (0..t.w.net.edge_count() as u32)
            .find(|&e| t.w.net.edge_ok(e) && t.w.net.edge_a[e as usize] == m && t.w.net.edge_b[e as usize] == n && t.w.net.edge_tracks[e as usize] == 2)
            .unwrap();
        let south_s = t.w.net.slot_ways(app).iter().position(|&w| w == crate::track::compile::WAY_AB).unwrap() as u8;
        crate::track::wasm::test_util::set_ways_here(t, &[(app, south_s, 3)]);
    }
}

/// T-6022 (Opus fix 1): on a runs-once line, a live `run == 1` waypoint either moves onto run 0 when run 0 can pass it
/// or the edit is refused; a track edit that breaks lap 1 breaks the line rather than running one-way past it.
#[test]
fn t6022_runs_once_moves_or_refuses_return_via() {
    let mut w = world();
    let a = node(&mut w, 0.0, 0.0, 0);
    let ja = node(&mut w, 1000.0, 0.0, 0);
    let jb = node(&mut w, 5000.0, 0.0, 0);
    let b = node(&mut w, 6000.0, 0.0, 0);
    let c = node(&mut w, 6800.0, 1500.0, 0);
    let p1 = node(&mut w, 2000.0, -1000.0, 0);
    let p2 = node(&mut w, 4000.0, -1000.0, 0);
    let a_ja = edge(&mut w, a, ja, &[], 0).unwrap();
    edge(&mut w, ja, jb, &[], 0).unwrap();
    let jb_b = edge(&mut w, jb, b, &[], 0).unwrap();
    let d1 = single_edge(&mut w, ja, p1, &[(1500.0, 0.0), (1500.0, -1000.0)]);
    let pass = single_edge(&mut w, p1, p2, &[]);
    let d3 = single_edge(&mut w, p2, jb, &[(4500.0, -1000.0), (4500.0, 0.0)]);
    // T-6146 / T-7286: bypass lies on the double's centre line past RANK_D; link its ends to the south (eastbound) track.
    for (e, end, target_e, target_end) in [(d1, 0, a_ja, 1), (d3, 1, jb_b, 0)] {
        let mut d = w.net.edge_data(e).unwrap();
        d.tracks.recs_mut()[0].join[end] = crate::track::tracks::Join::Link;
        w.apply(lay_piece(&w.net, e, d)).unwrap();
        let n = w.net.end_node(e, end as u32);
        let eid = w.net.edge_recs[e as usize].recs()[0].end[end];
        let recs = w.net.edge_recs[target_e as usize].recs();
        let keep = recs[1].end[target_end];
        let drop = recs[0].end[target_end];
        let mut conns: Vec<(u32, u32)> = w.net.conns_at(n).iter().copied().filter(|&p| p != (eid.min(drop), eid.max(drop))).collect();
        conns.push((eid.min(keep), eid.max(keep)));
        w.apply(Op::Conns { node: n, conns }).unwrap();
    }
    edge(&mut w, b, c, &[(6800.0, 0.0)], 0).unwrap();
    edge(&mut w, c, a, &[(6800.0, 8000.0), (-800.0, 8000.0), (-800.0, 0.0)], 0).unwrap();
    for n in [a, b, c] {
        station(&mut w, n, 200);
    }
    let mut t = TrackApi::new(-73.985, 40.758, true);
    t.set_cash(1e9);
    t.w = w;
    add_bypass_crossovers(&mut t, a_ja, jb_b, ja, jb);
    assert_eq!(t.set_edges_oneway(&[d1, pass, d3], &[1, 1, 1]), 0, "{}", t.issues());

    // 1. Unpaired 1-way eastbound waypoint on run 1 of CCW loop [C, B, A, C]: making it one-way (CCW only) takes it off.
    let l = t.new_line_id();
    assert_eq!(t.set_line_with_trains(l, &[c, b, a, c], 6, 4, 2, 0, 0, "CCW".into()), 0, "{}", t.issues());
    assert_eq!(t.set_line_exact(l, true), 0, "{}", t.issues());
    assert_eq!(t.set_stops(l, &[c, b, a, c]), 0, "{}", t.issues());
    assert_eq!(t.add_line_via(l, pass, 0, 0.5), 0, "{}", t.issues());
    assert_eq!(t.w.net.line_vias(l)[0].run, 1);

    let vias_before = t.w.net.line_vias(l).to_vec();
    assert_eq!(t.set_line_one_way(l, true), 0, "{}", t.issues());
    assert!(t.line_one_way(l));
    assert!(t.w.net.line_vias(l).is_empty(), "unpaired run-1 via cannot move to run 0 and comes off");
    assert!(!t.line_broken(l));
    assert_eq!(t.undo(), 0, "{}", t.issues());
    assert!(!t.line_one_way(l));
    assert_eq!(t.w.net.line_vias(l), vias_before.as_slice());

    // The same on a line set One way while it was open, once it closes.
    let open = t.new_line_id();
    assert_eq!(t.set_line_with_trains(open, &[c, b, a], 6, 4, 2, 0, 0, "Open".into()), 0, "{}", t.issues());
    assert_eq!(t.set_line_one_way(open, true), 0, "{}", t.issues());
    assert_eq!(t.add_line_via(open, pass, 0, 0.5), 0, "{}", t.issues());
    assert_eq!(t.w.net.line_vias(open)[0].run, 1, "premise: on the way back");
    assert_eq!(t.set_stops(open, &[c, b, a, c]), 0, "{}", t.issues());
    assert!(t.w.net.line_one_way[open as usize] && t.w.net.line_vias(open).is_empty() && !t.line_broken(open));
    assert_eq!(t.remove_line(open), 0, "{}", t.issues());

    // Breaking lap 1's access to `pass` breaks the line rather than falling back to one-way-by-track.
    assert_eq!(t.set_edges_oneway(&[d1, pass, d3], &[2, 1, 1]), 0, "{}", t.issues());
    assert!(t.line_broken(l), "unreachable run-1 via breaks two-way loop instead of running one-way past it");
    assert_eq!(t.w.net.line_vias(l).len(), 1);
    assert_eq!(t.undo(), 0, "{}", t.issues());
    assert!(!t.line_broken(l));

    // The waypoint's own track two-way behind one-way legs: moved over it leaves no route, so it comes off.
    assert_eq!(t.set_edges_oneway(&[d1, pass, d3], &[1, 3, 1]), 0, "{}", t.issues());
    assert!(t.w.net.via_two_way(&t.w.net.line_vias(l)[0]) && !t.line_broken(l), "premise: it would move over");
    assert_eq!(t.set_line_one_way(l, true), 0, "{}", t.issues());
    assert!(t.line_one_way(l) && t.w.net.line_vias(l).is_empty() && !t.line_broken(l));
    assert_eq!(t.undo(), 0, "{}", t.issues());

    // 2. When `pass` is two-way (has a partner), making the loop one-way moves the run-1 waypoint onto run 0.
    assert_eq!(t.set_edges_oneway(&[d1, pass, d3], &[3, 3, 3]), 0, "{}", t.issues());
    assert_eq!(t.set_line_one_way(l, true), 0, "{}", t.issues());
    assert!(t.line_one_way(l));
    assert!(!t.line_broken(l));
    assert_eq!(t.w.net.line_vias(l).len(), 1);
    assert_eq!(t.w.net.line_vias(l)[0].run, 0, "paired run-1 via moved to run 0");
    assert!(on(&t, l, pass), "run 0 passes the moved waypoint");
}

/// T-6022 / T-6122: a loop set One way with a forward (`run == 0`) waypoint on two-way track keeps running when
/// the arc goes one way; the both-ways version breaks with `NoLapBack`.
#[test]
fn t6022_one_way_by_track_loop_with_forward_via_stays_running() {
    let mut w = world();
    let a = node(&mut w, 0.0, 0.0, 0);
    let ja = node(&mut w, 1000.0, 0.0, 0);
    let jb = node(&mut w, 5000.0, 0.0, 0);
    let b = node(&mut w, 6000.0, 0.0, 0);
    let c = node(&mut w, 6800.0, 1500.0, 0);
    let p1 = node(&mut w, 2000.0, -1000.0, 0);
    let p2 = node(&mut w, 4000.0, -1000.0, 0);
    let a_ja = edge(&mut w, a, ja, &[], 0).unwrap();
    edge(&mut w, ja, jb, &[], 0).unwrap();
    let jb_b = edge(&mut w, jb, b, &[], 0).unwrap();
    let d1 = single_edge(&mut w, ja, p1, &[(1500.0, 0.0), (1500.0, -1000.0)]);
    let pass = single_edge(&mut w, p1, p2, &[]);
    let d3 = single_edge(&mut w, p2, jb, &[(4500.0, -1000.0), (4500.0, 0.0)]);
    // T-6146 / T-7286: bypass lies on the double's centre line past RANK_D; link its ends to the south (eastbound) track,
    // pinned two-way so the links don't infer one-way.
    for (e, link) in [(d1, Some((0, a_ja, 1))), (pass, None), (d3, Some((1, jb_b, 0)))] {
        let mut d = w.net.edge_data(e).unwrap();
        d.tracks.recs_mut()[0].way = 3;
        if let Some((k, _, _)) = link {
            d.tracks.recs_mut()[0].join[k] = crate::track::tracks::Join::Link;
        }
        w.apply(lay_piece(&w.net, e, d)).unwrap();
        if let Some((k, target_e, target_end)) = link {
            let n = w.net.end_node(e, k as u32);
            let eid = w.net.edge_recs[e as usize].recs()[0].end[k];
            let recs = w.net.edge_recs[target_e as usize].recs();
            let keep = recs[1].end[target_end];
            let drop = recs[0].end[target_end];
            let mut conns: Vec<(u32, u32)> = w.net.conns_at(n).iter().copied().filter(|&p| p != (eid.min(drop), eid.max(drop))).collect();
            conns.push((eid.min(keep), eid.max(keep)));
            w.apply(Op::Conns { node: n, conns }).unwrap();
        }
    }
    edge(&mut w, b, c, &[(6800.0, 0.0)], 0).unwrap();
    let arc = single_edge(&mut w, c, a, &[(6800.0, 8000.0), (-800.0, 8000.0), (-800.0, 0.0)]);
    for n in [a, b, c] {
        station(&mut w, n, 200);
    }
    let mut t = TrackApi::new(-73.985, 40.758, true);
    t.set_cash(1e9);
    t.w = w;
    add_bypass_crossovers(&mut t, a_ja, jb_b, ja, jb);

    let l = t.new_line_id();
    assert_eq!(t.set_line_with_trains(l, &[a, b, c, a], 6, 4, 2, 0, 0, "CW".into()), 0, "{}", t.issues());
    assert!(!t.line_one_way(l));
    assert_eq!(t.add_line_via(l, pass, 0, 0.5), 0, "{}", t.issues());
    assert_eq!(t.w.net.line_vias(l)[0].run, 0);
    assert!(t.w.net.via_two_way(&t.w.net.line_vias(l)[0]), "two-way single track runs both ways");

    // Both-ways loop: making the north arc 1-way CW (`c -> a`) breaks it with NoLapBack.
    assert_eq!(t.set_edges_oneway(&[arc], &[1]), 0, "{}", t.issues());
    assert!(t.line_broken(l), "both-ways loop without return lap is broken");
    assert_eq!(t.w.net.check_line(l), Err(crate::track::net::Issue::NoLapBack { line: l }));

    // Restore arc, set loop One way, then make the arc 1-way CW: keeps running and passes `pass` on run 0.
    assert_eq!(t.set_edges_oneway(&[arc], &[0]), 0, "{}", t.issues());
    assert_eq!(t.set_line_one_way(l, true), 0, "{}", t.issues());
    assert_eq!(t.set_edges_oneway(&[arc], &[1]), 0, "{}", t.issues());
    assert!(!t.line_broken(l), "one-way loop with forward via stays running");
    assert!(t.line_one_way(l));
    assert_eq!(t.w.net.line_vias(l).len(), 1);
    assert_eq!(t.w.net.line_vias(l)[0].run, 0);
    assert!(on(&t, l, pass), "run 0 still passes the forward waypoint");

    // T-7833: a loop broken either way round, its route stored, keeps both ways' waypoints through the switch.
    assert_eq!(t.set_edges_oneway(&[arc], &[0]), 0, "{}", t.issues());
    assert_eq!(t.set_line_one_way(l, false), 0, "{}", t.issues());
    assert_eq!(t.put_via(l, pass, 0, 0.5, None, Some(place_of(&t, l, 1, 2)), false), 0, "{}", t.issues());
    assert_eq!(t.set_edges_oneway(&[arc], &[2]), 0, "{}", t.issues());
    assert!(t.line_broken(l) && !t.w.net.line_path(l).is_empty(), "premise: broken, route stored");
    for way in [true, false] {
        assert_eq!(t.set_line_one_way(l, way), 0, "{}", t.issues());
        assert_eq!(t.w.net.line_vias(l).len(), 2, "one way {way}");
        assert_eq!(t.w.net.line_stops(l), [a, b, c, a], "one way {way}");
    }
}

/// T-6040 Guard W: reversing a line's stops moves an unpaired one-way waypoint to the run passing its stops in order
/// (open line and two-way loop). A one-way loop keeps it between them, and stops running where no train passes it so.
#[test]
fn t6040_one_way_waypoint_moves_on_reverse_or_refuses() {
    let (mut a, l, [sa, _, _, sb], far, detour_edges) = single_bypass_line();
    assert_eq!(a.set_edges_oneway(&detour_edges, &[1, 1, 1]), 0, "{}", a.issues());
    assert_eq!(a.put_via(l, far, 0, 0.5, None, Some(place_of(&a, l, 0, 0)), false), 0, "{}", a.issues());
    assert_eq!(a.w.net.line_vias(l).len(), 1);
    assert_eq!(a.w.net.line_vias(l)[0].run, 0);
    assert!(on(&a, l, far));

    assert_eq!(a.set_stops(l, &[sb, sa]), 0, "{}", a.issues());
    assert_eq!(a.w.net.line_vias(l).len(), 1);
    assert_eq!(a.w.net.line_vias(l)[0].run, 1, "one-way waypoint moved to return run");
    assert!(!a.line_broken(l), "line stays running");
    let back = a.w.net.back_path(l).expect("return run");
    assert!(back.iter().any(|&p| path_edge(p) == far), "return path passes the waypoint's track");

    // Loop fixture: reversing a one-way loop stops it, with the waypoint kept; reversing a two-way loop
    // moves the unpaired one-way waypoint to run 1 and keeps `[na, nc, nb, na]`.
    let make_loop = |one_way: bool| {
        let mut w = world();
        let na = node(&mut w, 0.0, 0.0, 0);
        let ja = node(&mut w, 1000.0, 0.0, 0);
        let jb = node(&mut w, 5000.0, 0.0, 0);
        let nb = node(&mut w, 6000.0, 0.0, 0);
        let nc = node(&mut w, 6800.0, 1500.0, 0);
        let p1 = node(&mut w, 2000.0, -1000.0, 0);
        let p2 = node(&mut w, 4000.0, -1000.0, 0);
        edge(&mut w, na, ja, &[], 0).unwrap();
        edge(&mut w, ja, jb, &[], 0).unwrap();
        edge(&mut w, jb, nb, &[], 0).unwrap();
        let d1 = single_edge(&mut w, ja, p1, &[(1500.0, 0.0), (1500.0, -1000.0)]);
        let pass = single_edge(&mut w, p1, p2, &[]);
        let d3 = single_edge(&mut w, p2, jb, &[(4500.0, -1000.0), (4500.0, 0.0)]);
        edge(&mut w, nb, nc, &[(6800.0, 0.0)], 0).unwrap();
        edge(&mut w, nc, na, &[(6800.0, 8000.0), (-800.0, 8000.0), (-800.0, 0.0)], 0).unwrap();
        for n in [na, nb, nc] {
            station(&mut w, n, 200);
        }
        let mut t = TrackApi::new(-73.985, 40.758, true);
        t.set_cash(1e9);
        t.w = w;
        assert_eq!(t.set_edges_oneway(&[d1, pass, d3], &[1, 1, 1]), 0, "{}", t.issues());
        let l2 = t.new_line_id();
        assert_eq!(t.set_line_with_trains(l2, &[na, nb, nc, na], 6, 4, 2, 0, 0, "CW".into()), 0, "{}", t.issues());
        if one_way {
            assert_eq!(t.set_line_one_way(l2, true), 0, "{}", t.issues());
        }
        assert_eq!(t.put_via(l2, pass, 0, 0.5, None, Some(place_of(&t, l2, 0, 0)), false), 0, "{}", t.issues());
        assert!(on(&t, l2, pass));
        each_place_has_one_number(&t, l2);
        (t, l2, [na, nb, nc], pass)
    };

    let (mut t, l2, [na, nb, nc], pass) = make_loop(true);
    assert_eq!(t.set_stops(l2, &[na, nc, nb, na]), 0, "{}", t.issues());
    assert_eq!(t.w.net.line_stops(l2), &[na, nc, nb, na]);
    assert_eq!(t.w.net.line_vias(l2).iter().map(|v| (v.run, v.hop, v.piece)).collect::<Vec<_>>(), [(0, (nb, na), pass)], "it stays between its two stops");
    assert!(t.line_broken(l2), "no train passes it that way, so the line stops");
    assert_eq!(t.line_issue(l2), "LinePath");
    assert_eq!(t.undo(), 0, "{}", t.issues());
    assert!(!t.line_broken(l2) && on(&t, l2, pass), "back on its old order the line runs past it");

    let (mut t3, l3, [na3, nb3, nc3], pass3) = make_loop(false);
    assert_eq!(t3.set_stops(l3, &[na3, nc3, nb3, na3]), 0, "{}", t3.issues());
    assert_eq!(t3.w.net.line_stops(l3), &[na3, nc3, nb3, na3], "two-way loop keeps reversed order without extra stop");
    assert_eq!(t3.w.net.line_vias(l3).len(), 1);
    assert_eq!(t3.w.net.line_vias(l3)[0].run, 1, "two-way loop reversal moves one-way waypoint to run 1");
    assert!(!t3.line_broken(l3));
    let back3 = t3.w.net.back_path(l3).expect("two-way loop return run");
    assert!(back3.iter().any(|&p| path_edge(p) == pass3), "return lap passes the moved waypoint");

    // One lap alone stops at Side, which the list has between A and B for both. The other lap's button asks for its own
    // hop past it.
    let test_util::scenes::DoubleRing { mut a, st_a, st_b, st_c, st_d } = test_util::scenes::double_ring();
    let e = test_util::scenes::piece_near(&a, 300.0, 1500.0);
    a.set_station_one(&[300.0, 1490.0]);
    assert_eq!(a.add_station(2, e, 300.0, 1500.0, 60, "Side".into()), 0, "{}", a.issue_text());
    a.set_station_one(&[]);
    assert_eq!(a.construct_all(), 0, "{}", a.issue_text());
    let side = test_util::scenes::station_named(&a, "Side");
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &[st_a, side, st_b, st_c, st_d, st_a], 4, 2, 2, 0, 0, "L".into()), 0, "{}", a.issue_text());
    let own = a.w.net.line_run_stops(l);
    let r = own.iter().position(|run| !run.contains(&side)).expect("premise: one lap passes Side");
    assert!(own[1 - r].contains(&side), "premise: the other lap stops at Side");
    let hop = own[r].windows(2).position(|w| w == [st_a, st_b] || w == [st_b, st_a]).unwrap();
    let (from, to) = (own[r][hop], own[r][hop + 1]);
    let e = test_util::scenes::piece_near(&a, 550.0, 1500.0);
    let path = if r == 0 { a.w.net.line_path(l).to_vec() } else { a.w.net.back_path(l).unwrap() };
    let key = path.iter().copied().find(|&p| path_edge(p) == e).map(crate::track::net::path_key).unwrap();
    let slot = a.w.net.edge_recs[e as usize].slot_of(key).unwrap() as u32;
    let at = a.w.net.project(e, 550.0, 1500.0).0 / a.w.net.edge_len[e as usize];
    assert_eq!(a.add_line_via(l, e, slot, at), 0, "{}", a.issues());
    let free = a.w.net.line_data(l).unwrap();
    assert_eq!(a.undo(), 0);
    assert_eq!(a.put_via(l, e, slot, at, None, Some(place_of(&a, l, r as u32, hop as u32)), false), 0, "{}", a.issues());
    let v = a.w.net.line_vias(l)[0];
    assert_eq!((v.run as usize, v.hop, v.hop_idx as usize), (r, (from, to), hop));
    assert_eq!(a.w.net.line_data(l).unwrap(), free, "the same trip as a free click there");

    // A one-way loop has no other run to try a row's waypoint on, so one on the rail it doesn't use is unreachable.
    let (mut t, l, [_, nb, nc], _) = make_loop(true);
    let used = t.w.net.line_path(l).iter().copied().find(|&p| t.w.net.path_nodes(p) == (nb, nc)).expect("premise: one piece from B to C");
    let slot = t.w.net.edge_recs[path_edge(used) as usize].slot_of(crate::track::net::path_key(used)).unwrap() as u32;
    assert_eq!(t.put_via(l, path_edge(used), 1 - slot, 0.5, None, Some(place_of(&t, l, 0, 1)), false), 0, "{}", t.issues());
    assert!(t.line_broken(l) && t.w.net.line_vias(l).len() == 2, "the waypoint stays, and the line has no route");

    // A loop that loses its first stop keeps the waypoint on its stretch, the closing hop now.
    let (mut t, l, [_, nb, nc], _) = make_loop(true);
    assert_eq!(t.take_stop(l, t.w.net.line_stops(l)[0]), 0, "{}", t.issues());
    assert_eq!(t.w.net.line_vias(l).iter().map(|v| (v.run, v.hop, v.hop_idx)).collect::<Vec<_>>(), [(0, (nc, nb), 1)], "stops {:?}", t.w.net.line_stops(l));

    // With one on the hop into that stop too, the two run in the order the train passes them.
    assert_eq!(t.undo(), 0);
    let first = t.w.net.line_vias(l)[0].piece;
    let last = *t.w.net.line_path(l).last().unwrap();
    let slot = t.w.net.edge_recs[path_edge(last) as usize].slot_of(crate::track::net::path_key(last)).unwrap() as u32;
    assert_eq!(t.put_via(l, path_edge(last), slot, 0.5, None, Some(place_of(&t, l, 0, 2)), false), 0, "{}", t.issues());
    assert_eq!(t.take_stop(l, t.w.net.line_stops(l)[0]), 0, "{}", t.issues());
    assert_eq!(t.w.net.line_vias(l).iter().map(|v| (v.piece, v.hop, v.hop_idx)).collect::<Vec<_>>(), [(path_edge(last), (nc, nb), 1), (first, (nc, nb), 1)]);
    assert!(!t.line_broken(l), "{}", t.issues());

    // A ring run one way by a waypoint on the other track, so its trains go round twice. Whichever station goes, by the map
    // or by the list, it stays between the same two stops and the line runs.
    let test_util::scenes::DoubleRing { mut a, st_a, st_b, st_c, st_d } = test_util::scenes::double_ring();
    let ring = [st_a, st_b, st_c, st_d, st_a];
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &ring, 4, 2, 2, 0, 0, "L".into()), 0, "{}", a.issues());
    assert_eq!(a.set_line_one_way(l, true), 0, "{}", a.issues());
    let e = path_edge(a.w.net.line_path(l)[1]);
    assert_eq!(a.add_line_via(l, e, 0, 0.5), 0, "{}", a.issues());
    assert!(!a.line_broken(l), "{}", a.issues());
    assert_eq!(a.w.net.line_vias(l)[0].hop, (st_c, st_d));
    // (between the nearest left of A, B, C before it and of D, A after it; where that is two hops, the first)
    for (off, hop, idx) in [(st_a, (st_c, st_b), 2), (st_b, (st_c, st_a), 2), (st_c, (st_b, st_d), 2), (st_d, (st_c, st_b), 4)] {
        assert_eq!(a.take_stop(l, off), 0, "{}", a.issues());
        assert!(!a.line_broken(l), "{off} taken off: {:?}, {:?}", a.w.net.line_run_stops(l), a.w.net.line_vias(l));
        assert_eq!(a.w.net.line_vias(l).iter().map(|v| (v.run, v.hop, v.hop_idx)).collect::<Vec<_>>(), [(0, hop, idx)], "{off} taken off: {:?}", a.w.net.line_run_stops(l));
        let by_map = a.w.net.line_data(l);
        assert_eq!(a.undo(), 0);
        let mut left: Vec<u32> = ring.into_iter().filter(|&s| s != off).collect();
        if left.first() != left.last() {
            left.push(left[0]);
        }
        assert_eq!(a.set_stops(l, &left), 0, "{}", a.issues());
        assert_eq!(a.w.net.line_data(l), by_map, "{off} taken off");
        assert_eq!(a.undo(), 0);
    }

    // A platform of a new station goes in where a click on the station puts it, the waypoint too: the line's trains go round
    // twice then, and the platform is pinned in the list that already says so.
    assert_eq!(a.remove_line(l), 0, "{}", a.issues());
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &[st_b, st_c, st_d, st_b], 4, 2, 2, 0, 0, "L".into()), 0, "{}", a.issues());
    assert_eq!(a.set_line_one_way(l, true), 0, "{}", a.issues());
    let west = test_util::scenes::piece_near(&a, -2000.0, 700.0);
    assert_eq!(a.add_line_via(l, west, 0, 0.37), 0, "{}", a.issues());
    let line = |a: &TrackApi| (a.w.net.line_stops(l).to_vec(), a.w.net.line_vias(l).iter().map(|v| (v.run, v.hop, v.hop_idx)).collect::<Vec<_>>(), a.line_broken(l));
    assert_eq!(line(&a), (vec![st_b, st_c, st_d, st_b], vec![(0, (st_b, st_c), 0)], false));
    assert_eq!(a.toggle_stop(l, st_a), 0, "{}", a.issues());
    let by_station = line(&a);
    assert_eq!(by_station, (vec![st_b, st_a, st_d, st_c, st_b, st_a, st_d, st_c, st_b], vec![(0, (st_a, st_d), 1)], false));
    assert_eq!(a.undo(), 0);
    for (side, place) in [(0, 1), (1, 0)] {
        assert_eq!(a.platform_stop(l, st_a, side, place), 0, "{}", a.issues());
        assert_eq!(line(&a), by_station, "platform {side}/{place}");
        assert_eq!(a.undo(), 0);
    }

    // An open line that loses its first or last stop keeps the waypoints past it, on the hop that leaves the new end.
    let (mut t, l, stops, middle) = detour_line();
    let [a, x1, x2, b] = stops;
    assert_eq!(t.set_stops(l, &stops), 0, "{}", t.issues());
    for (n, hop) in [(x1, 0), (x2, 2)] {
        let e = detour_leg(&t, n, middle);
        assert_eq!(t.put_via(l, e, detour_slot(&t, e, 0), 0.5, None, Some(place_of(&t, l, 0, hop)), false), 0, "{}", t.issues());
    }
    for (gone, want) in [(0, [(0, (x1, x2), 0), (0, (x2, b), 1)]), (3, [(0, (a, x1), 0), (1, (x2, x1), 0)])] {
        assert_eq!(t.take_stop(l, t.w.net.line_stops(l)[gone]), 0, "{}", t.issues());
        assert_eq!(t.w.net.line_vias(l).iter().map(|v| (v.run, v.hop, v.hop_idx)).collect::<Vec<_>>(), want, "stop {gone} out");
        assert_eq!(t.undo(), 0);
    }

    // One each way past the new end stay in the order trains pass them, however the last stop is taken off, and trains
    // run on to them and turn there.
    for exact in [false, true] {
        let (mut t, l, stops, middle) = detour_line();
        let [_, x1, x2, b] = stops;
        assert_eq!(t.set_stops(l, &stops), 0, "{}", t.issues());
        if exact {
            assert_eq!(t.set_line_exact(l, true), 0, "{}", t.issues());
        }
        let e = detour_leg(&t, x2, middle);
        for (run, hop) in [(0, 2), (1, 0)] {
            assert_eq!(t.put_via(l, e, detour_slot(&t, e, run), 0.5, None, Some(place_of(&t, l, run, hop)), false), 0, "{}", t.issues());
        }
        let before = t.w.net.line_data(l).unwrap();
        let keys: Vec<u8> = before.circuit.rows().iter().map(|v| v.key).collect();
        let last = *before.circuit.runs()[0].last().unwrap();
        let place = last.place.map_or(platforms::NO_PLACE as u32, u32::from);
        for how in ["take_stop", "end_line_at", "platform_stop", "toggle_stops"] {
            let r = match how {
                "take_stop" => t.take_stop(l, t.w.net.line_stops(l)[3]),
                "end_line_at" => t.end_line_at(l, 2),
                "platform_stop" => t.platform_stop(l, b, u32::from(last.side), place),
                // (the clicks of a group go one by one on an exact line)
                _ if exact => continue,
                _ => t.toggle_stops(l, &[b, x1]),
            };
            let told = format!("exact {exact}, {how}: {} {:?}", t.issues(), t.w.net.line_vias(l));
            assert_eq!(r, 0, "{told}");
            assert!(!t.w.net.line_stops(l).contains(&b), "{told}");
            let vias: Vec<_> = t.w.net.line_vias(l).iter().map(|v| (v.run, v.hop_idx, v.hop.0, v.piece, v.key)).collect();
            assert_eq!(vias, [(1, 0, x2, e, keys[0]), (1, 0, x2, e, keys[1])], "{told}");
            assert!(!t.line_broken(l) && !t.w.net.line_path(l).is_empty(), "{told}");
            assert_eq!(t.undo(), 0);
            let after = t.w.net.line_data(l).unwrap();
            assert_eq!((after.circuit.runs(), after.circuit.rows(), after.path), (before.circuit.runs(), before.circuit.rows(), before.path.clone()), "{told}");
        }
    }
}

/// T-6040 (from T-6022): `route_cycle` refuses to reach a wrong-way one-way waypoint by repeating a directed segment.
#[test]
fn t6040_route_cycle_blocks_wrong_way_via_loop() {
    let (mut a, l, _, far, detour_edges) = single_bypass_line();
    assert_eq!(a.set_edges_oneway(&detour_edges, &[1, 1, 1]), 0, "{}", a.issues());
    assert_eq!(a.put_via(l, far, 0, 0.5, None, Some(place_of(&a, l, 0, 0)), false), 0, "{}", a.issues());
    assert!(on(&a, l, far));

    // Flipping all three bypass legs west makes `far` wrong-way for run 0: `route_cycle` must not loop over `ja - jb`
    // twice to reach it, so the line breaks and keeps the live waypoint.
    assert_eq!(a.set_edges_oneway(&detour_edges, &[2, 2, 2]), 0, "{}", a.issues());
    assert!(a.line_broken(l), "wrong-way one-way waypoint breaks line instead of looping");
    assert_eq!(a.w.net.line_vias(l).len(), 1, "live waypoint stays in line_vias");
}

/// T-6488: a free click on the return track binds to run 1 without moving run 0; reversing stops moves it to run 0.
#[test]
fn t6488_a_click_on_the_return_track_is_the_returns() {
    use crate::track::net::path_key;
    let crate::track::wasm::test_util::scenes::DoubleLine { mut a, west, mid, east, line: l, main, .. } =
        crate::track::wasm::test_util::scenes::double_line();
    let fwd_before = a.w.net.line_path(l).to_vec();
    let back_key = a
        .w
        .net
        .back_path(l)
        .expect("premise: back_path")
        .iter()
        .copied()
        .find(|&p| path_edge(p) == main)
        .map(path_key)
        .expect("premise: run 1 uses main");
    let slot = a.w.net.edge_recs[main as usize].slot_of(back_key).expect("premise: slot on main") as u32;
    assert_eq!(a.add_line_via(l, main, slot, 0.25), 0, "{}", a.issues());
    assert_eq!(a.w.net.line_vias(l).len(), 1);
    let v = a.w.net.line_vias(l)[0];
    assert_eq!(v.run, 1, "click on return track binds to run 1");
    assert_eq!(v.hop, (mid, west), "hop is run 1's hop on main at 0.25");
    assert_eq!(a.w.net.line_path(l), fwd_before.as_slice(), "run 0 path unchanged");
    assert!(
        a.w.net.back_path(l).unwrap().iter().any(|&p| path_edge(p) == main && path_key(p) == back_key),
        "run 1 passes main on clicked key"
    );

    assert_eq!(a.set_stops(l, &[east, mid, west]), 0, "{}", a.issues());
    assert!(!a.line_broken(l), "line runs after reverse");
    assert_eq!(a.w.net.line_vias(l).len(), 1);
    assert_eq!(a.w.net.line_vias(l)[0].run, 0, "reversed stops move waypoint to run 0");
    assert!(
        a.w.net.line_path(l).iter().any(|&p| path_edge(p) == main && path_key(p) == back_key),
        "run 0 passes main on clicked key"
    );
}

/// T-6488: on a pair of both-ways tracks, free-clicking the track run 1 uses binds to run 1 and leaves both runs' paths unchanged.
#[test]
fn t6488_both_ways_pair_runs_on_the_clicked_track() {
    use crate::track::compile::{WAY_AB, WAY_BA};
    use crate::track::net::path_key;
    let crate::track::wasm::test_util::scenes::DoubleLine { mut a, line: l, main, .. } =
        crate::track::wasm::test_util::scenes::double_line();
    let both = WAY_AB | WAY_BA;
    crate::track::wasm::test_util::set_ways_here(&mut a, &[(main, 0, both), (main, 1, both)]);
    let fwd_before = a.w.net.line_path(l).to_vec();
    let back_before = a.w.net.back_path(l).expect("premise: back_path").to_vec();
    let back_key = back_before
        .iter()
        .copied()
        .find(|&p| path_edge(p) == main)
        .map(path_key)
        .expect("premise: run 1 uses main");
    let slot = a.w.net.edge_recs[main as usize].slot_of(back_key).expect("premise: slot on main") as u32;
    assert_eq!(a.add_line_via(l, main, slot, 0.25), 0, "{}", a.issues());
    assert_eq!(a.w.net.line_vias(l).len(), 1);
    assert_eq!(a.w.net.line_vias(l)[0].run, 1, "free click on run 1's track binds to run 1");
    assert_eq!(a.w.net.line_path(l), fwd_before.as_slice(), "run 0 path unchanged");
    assert_eq!(a.w.net.back_path(l).unwrap(), back_before.as_slice(), "run 1 path unchanged");
}

/// T-6488: an old save storing a return-track waypoint as run 0 loads onto run 1 with both paths unchanged, and a
/// one-way loop's old partner-track waypoint loads onto the partner key run 0 passes.
#[test]
fn t6488_an_old_return_track_waypoint_loads_on_the_return() {
    use crate::track::net::path_key;
    let crate::track::wasm::test_util::scenes::DoubleLine { mut a, line: l, main, .. } =
        crate::track::wasm::test_util::scenes::double_line();
    let back_key = a
        .w
        .net
        .back_path(l)
        .expect("premise: back_path")
        .iter()
        .copied()
        .find(|&p| path_edge(p) == main)
        .map(path_key)
        .expect("premise: run 1 uses main");
    let slot = a.w.net.edge_recs[main as usize].slot_of(back_key).expect("premise: slot on main") as u32;
    assert_eq!(a.add_line_via(l, main, slot, 0.25), 0, "{}", a.issues());
    a.settle_owed();
    let expected_via = a.w.net.line_vias(l)[0];
    let fwd_saved = a.w.net.line_path(l).to_vec();
    let back_saved = a.w.net.back_path(l).unwrap().to_vec();

    // From before the runs were saved: they are worked out as the save loads.
    let bytes = a.save();
    let runs_at = bytes.windows(4).rposition(|w| w == b"LRS1").expect("LRS1 written");
    let mut b = TrackApi::new(-73.985, 40.758, true);
    assert!(b.load(&bytes[..runs_at]));
    assert_eq!(b.w.net.line_vias(l), &[expected_via], "still on the way back, between its stops");

    // Rewrite as an old build stored it: run 0, hop reversed, mirror hop_idx.
    let n_hops = a.w.net.line_stops(l).len() - 1;
    let mut old_via = expected_via;
    old_via.run = 0;
    old_via.hop = (expected_via.hop.1, expected_via.hop.0);
    old_via.hop_idx = (n_hops - 1 - expected_via.hop_idx as usize) as u32;
    let mut d = a.w.net.line_data(l).unwrap();
    d.circuit.set_vias(&[old_via]);
    a.w.net.set_line(l, Some(d)).unwrap();

    let bytes = a.save();
    let mut b = TrackApi::new(-73.985, 40.758, true);
    assert!(b.load(&bytes));
    assert_eq!(b.w.net.line_vias(l), &[expected_via], "loaded waypoint moved onto run 1");
    assert_eq!(b.w.net.line_path(l), fwd_saved.as_slice(), "forward path unchanged");
    assert_eq!(b.w.net.back_path(l).unwrap(), back_saved.as_slice(), "return path unchanged");

    // One-way loop on double track: old waypoint stored on the partner key moves to the key run 0 passes.
    let crate::track::wasm::test_util::scenes::DoubleRing { mut a, st_a, st_b, st_c, st_d } =
        crate::track::wasm::test_util::scenes::double_ring();
    let rl = a.new_line_id();
    assert_eq!(a.set_line_with_trains(rl, &[st_a, st_b, st_c, st_d, st_a], 6, 4, 2, 0, 0, "R".into()), 0, "{}", a.issues());
    assert_eq!(a.set_line_one_way(rl, true), 0, "{}", a.issues());
    let (pe, used_key, other_key) = a
        .w
        .net
        .line_path(rl)
        .iter()
        .copied()
        .find_map(|p| {
            let e = path_edge(p);
            let k = path_key(p);
            let pk = a
                .w
                .net
                .piece_tracks(e)
                .find(|&t| a.w.net.track(t).key == k)
                .and_then(|t| a.w.net.track(t).partner)
                .map(|q| a.w.net.track(q).key)
                .filter(|&pk| pk != k)?;
            Some((e, k, pk))
        })
        .expect("premise: one-way loop uses a paired track");
    let slot = a.w.net.edge_recs[pe as usize].slot_of(used_key).expect("premise: slot on ring") as u32;
    assert_eq!(a.add_line_via(rl, pe, slot, 0.5), 0, "{}", a.issues());
    a.settle_owed();
    let expected_loop_via = a.w.net.line_vias(rl)[0];
    let loop_path = a.w.net.line_path(rl).to_vec();
    let mut ld = a.w.net.line_data(rl).unwrap();
    ld.circuit.each_spot(|v| v.key = other_key);
    a.w.net.set_line(rl, Some(ld)).unwrap();
    let loop_bytes = a.save();
    let mut lb = TrackApi::new(-73.985, 40.758, true);
    assert!(lb.load(&loop_bytes));
    assert!(!lb.line_broken(rl), "one-way loop runs after load");
    assert_eq!(lb.w.net.line_vias(rl), &[expected_loop_via], "one-way loop waypoint took partner key run 0 passes");
    assert_eq!(lb.w.net.line_path(rl), loop_path.as_slice(), "one-way loop path unchanged");
}

/// T-6488: a running-side switch keeps each waypoint on its own run, rekeyed to the track that run now uses.
#[test]
fn t6488_a_side_switch_keeps_each_waypoint_on_its_run() {
    use crate::track::net::path_key;
    let crate::track::wasm::test_util::scenes::DoubleLine { mut a, line: l, main, .. } =
        crate::track::wasm::test_util::scenes::double_line();
    let key_on = |path: &[crate::track::net::PathEntry]| {
        path.iter().copied().find(|&p| path_edge(p) == main).map(path_key).expect("path uses main")
    };
    let fwd_before = key_on(a.w.net.line_path(l));
    let back_before = key_on(&a.w.net.back_path(l).expect("premise: back_path"));
    assert_ne!(fwd_before, back_before);
    let fwd_slot = a.w.net.edge_recs[main as usize].slot_of(fwd_before).unwrap() as u32;
    let back_slot = a.w.net.edge_recs[main as usize].slot_of(back_before).unwrap() as u32;
    assert_eq!(a.add_line_via(l, main, fwd_slot, 0.25), 0, "{}", a.issues());
    assert_eq!(a.add_line_via(l, main, back_slot, 0.75), 0, "{}", a.issues());
    assert_eq!(a.w.net.line_vias(l).len(), 2);

    a.flip_right_hand();
    assert!(
        !a.line_broken(l),
        "line stays running after side switch: {:?} vias={:?}",
        a.w.net.check_line(l),
        a.w.net.line_vias(l)
    );
    let fwd_after = key_on(a.w.net.line_path(l));
    let back_after = key_on(&a.w.net.back_path(l).expect("back_path after side switch"));
    assert_ne!(fwd_after, fwd_before);
    assert_ne!(back_after, back_before);
    let vias = a.w.net.line_vias(l);
    assert_eq!(vias.len(), 2);
    let v0 = vias.iter().find(|v| v.run == 0).expect("run 0 waypoint kept on run 0");
    let v1 = vias.iter().find(|v| v.run == 1).expect("run 1 waypoint kept on run 1");
    assert_eq!(v0.key, fwd_after, "run 0 waypoint rekeyed to run 0's new track");
    assert_eq!(v1.key, back_after, "run 1 waypoint rekeyed to run 1's new track");

    t8528_picks_move_with_the_side();
}

/// T-8528: a running-side switch moves picked platforms with the waypoints.
fn t8528_picks_move_with_the_side() {
    use crate::track::wasm::test_util::{api_rich, auto_off, draw_xo, ends, free, scenes, set_end};
    use crate::track::net::{CycleInput, View};
    use crate::track::runs::{RunStop, Runs};
    let runs = |a: &TrackApi, l: u32| -> Runs { a.w.net.line_data(l).unwrap().circuit.runs().clone() };
    let at = |r: &Runs, n: u32| -> Vec<(u8, Option<u8>)> { r.iter().map(|run| run.iter().find(|s| s.node == n).map(|s| (s.side, s.place)).expect("premise: stop on both runs")).collect() };
    #[track_caller]
    fn switch(a: &mut TrackApi, l: u32) {
        let broken = a.w.flip_right_hand().2;
        a.w.settle_owed();
        assert!(broken.is_empty() && !a.line_broken(l), "line runs after the switch: {:?} {:?}", a.w.net.check_line(l), a.w.net.line_runs(l));
        assert!(a.w.net.line_constructed(l), "trains run: {:?}", a.w.net.line_runs(l));
    }

    let built = |a: &mut TrackApi, l: u32| {
        // (refused where the scene is built already)
        a.construct_all();
        a.settle_owed();
        assert!(!a.line_broken(l) && a.w.net.line_constructed(l), "premise: runs");
    };
    let exact = |a: &mut TrackApi, l: u32| {
        assert_eq!(a.set_line_exact(l, true), 0, "{}", a.issues());
        built(a, l);
    };
    let new_line = |a: &mut TrackApi, stops: &[u32]| {
        let l = a.new_line_id();
        assert_eq!(a.set_line_with_trains(l, stops, 4, 2, 0, 0, 0, "L".into()), 0, "{}", a.issues());
        l
    };
    let ends_of = |a: &TrackApi, l: u32| runs(a, l).map(|r| *r.last().unwrap());

    // Double track, exact: Mid's two picks swap platforms, sides and order kept; a Terminal's lists stay.
    let scenes::DoubleLine { mut a, line: l, mid, .. } = scenes::double_line();
    exact(&mut a, l);
    let was = runs(&a, l);
    let was_ends = ends_of(&a, l);
    assert!(was_ends.iter().all(|s| s.lit.count_ones() == 2), "premise: lists of two: {was_ends:?}");
    let before = at(&was, mid);
    assert_ne!(before[0].1, before[1].1, "premise: a platform each way");
    switch(&mut a, l);
    let now = at(&runs(&a, l), mid);
    assert_eq!(now, vec![(before[0].0, before[1].1), (before[1].0, before[0].1)]);
    assert_eq!(ends_of(&a, l), was_ends);
    switch(&mut a, l);
    assert_eq!(runs(&a, l), was, "switched back");

    // A waypoint and the stop on its run end on the same track.
    let scenes::DoubleLine { mut a, line: l, mid, main, .. } = scenes::double_line();
    exact(&mut a, l);
    let key = at(&runs(&a, l), mid)[0].1.unwrap();
    let slot = a.w.net.edge_recs[main as usize].slot_of(key).expect("premise: Mid's track under main") as u32;
    assert_eq!(a.add_line_via(l, main, slot, 0.25), 0, "{}", a.issues());
    switch(&mut a, l);
    let now = at(&runs(&a, l), mid)[0].1.unwrap();
    assert_ne!(now, key);
    assert_eq!(a.w.net.line_vias(l)[0].key, now);

    // A last stop with one drawn crossover before it: trains turn at one platform only, so the end keeps it.
    let scenes::Straight { mut a, stations } = scenes::straight(2, 4000.0, &[(800.0, "W"), (3200.0, "E")]);
    a.set_auto_crossovers(false);
    draw_xo(&mut a, 1080.0, 2.0, 1200.0, -2.0);
    draw_xo(&mut a, 2800.0, 2.0, 2920.0, -2.0);
    let l = new_line(&mut a, &stations);
    exact(&mut a, l);
    let was = ends_of(&a, l);
    assert!(was.iter().all(RunStop::picked), "premise: {was:?}");
    switch(&mut a, l);
    assert_eq!(ends_of(&a, l).map(|s| (s.node, s.side, s.place, s.lit)), was.map(|s| (s.node, s.side, s.place, 0)));

    // A Terminal at one end, one crossover at the other: only the second keeps its old platform.
    let scenes::Straight { mut a, stations } = scenes::straight(2, 4000.0, &[(800.0, "W"), (3200.0, "E")]);
    a.set_auto_crossovers(false);
    draw_xo(&mut a, 2800.0, 2.0, 2920.0, -2.0);
    assert_eq!(a.set_station_upgrade(&stations[..1], crate::track::upgrades::TERMINAL, true), 0, "{}", a.issues());
    let l = new_line(&mut a, &stations);
    exact(&mut a, l);
    let mut d = a.w.net.line_data(l).unwrap();
    let i = d.circuit.runs()[1].len() - 1;
    d.circuit.change_stop(1, i, |s| s.pin_to(s.node, s.side, s.place));
    a.w.net.set_line(l, Some(d)).unwrap();
    built(&mut a, l);
    let was = ends_of(&a, l);
    assert!(was.iter().all(RunStop::picked), "premise: {was:?}");
    switch(&mut a, l);
    let now = ends_of(&a, l);
    assert_eq!(now.map(|s| (s.node, s.side, s.lit)), was.map(|s| (s.node, s.side, 0)));
    assert_eq!(now[0].place, was[0].place, "the crossover's end");
    assert_ne!(now[1].place, was[1].place, "the Terminal's end");

    // One turn back sign left at a Terminal: still one platform after the switch, and trains turn there. With one crossover
    // before it, it is the same platform.
    let one_sign = |a: &TrackApi, l: u32| {
        let end = ends_of(a, l)[0];
        let [out, back] = a.w.net.stored_paths(l);
        assert!(end.turns_here() && end.picked() && a.w.net.turns_back(*out.last().unwrap(), back[0]), "{end:?}");
        end.place.unwrap()
    };
    let scenes::DoubleLine { mut a, line: l, .. } = scenes::double_line();
    set_end(&mut a, l);
    built(&mut a, l);
    let was = one_sign(&a, l);
    switch(&mut a, l);
    assert_ne!(one_sign(&a, l), was);

    let scenes::Straight { mut a, stations } = scenes::straight(2, 4000.0, &[(800.0, "W"), (3200.0, "E")]);
    auto_off(&mut a);
    draw_xo(&mut a, 1080.0, 2.0, 1200.0, -2.0);
    draw_xo(&mut a, 2800.0, 2.0, 2920.0, -2.0);
    assert_eq!(a.set_station_upgrade(&stations[1..], crate::track::upgrades::TERMINAL, true), 0, "{}", a.issues());
    let l = new_line(&mut a, &stations);
    let mut d = a.w.net.line_data(l).unwrap();
    let i = d.circuit.runs()[0].len() - 1;
    d.circuit.change_stop(0, i, |s| s.pick(1 << s.place.unwrap()));
    a.w.net.set_line(l, Some(d)).unwrap();
    built(&mut a, l);
    let was = one_sign(&a, l);
    switch(&mut a, l);
    assert_eq!(one_sign(&a, l), was);

    // No platform serves a picked stop's direction any more: it stays as picked, and the line broken.
    let scenes::Straight { mut a, .. } = scenes::straight(2, 4000.0, &[]);
    let stations = [(800.0, "W", scenes::TEMPLATE_SIDE, 2, 0.0), (2000.0, "M", scenes::TEMPLATE_SINGLE, 0, -10.0), (3200.0, "E", scenes::TEMPLATE_SIDE, 2, 0.0)]
        .map(|(x, name, template, count, py)| {
            let e = scenes::piece_near(&a, x, 0.0);
            assert_eq!(a.add_station_as(3, e, x, 0.0, 120, name.into(), template, count, x, py), 0, "{}", a.issues());
            scenes::station_named(&a, name)
        });
    let l = new_line(&mut a, &stations);
    exact(&mut a, l);
    let picks = |a: &TrackApi| runs(a, l).iter().flatten().filter(|s| s.node == stations[1]).map(|s| (s.side, s.place)).collect::<Vec<_>>();
    let was = picks(&a);
    assert_eq!(was.len(), 1, "premise: one platform, one way: {was:?}");
    assert_eq!(a.w.flip_right_hand().2, vec![l]);
    assert!(a.line_broken(l));
    assert_eq!(picks(&a), was);

    // A last stop turned round (T-8498).
    let mut s = super::exact_tests::Corner::new(true);
    s.click(3, true);
    let l = s.line;
    // (the click lays its crossovers in blueprint)
    built(&mut s.a, l);
    switch(&mut s.a, l);

    // Four tracks: a local stays on its own pair.
    let scenes::FourTrack { mut a, local: l, st_b, .. } = scenes::four_track();
    exact(&mut a, l);
    let partner = |a: &TrackApi, s: &RunStop| {
        let e = a.w.net.home_of(s.node).unwrap().0;
        let t = a.w.net.piece_tracks(e).find(|&t| Some(a.w.net.track(t).key) == s.place).unwrap();
        Some(a.w.net.track(a.w.net.track(t).partner.expect("premise: a pair")).key)
    };
    let pairs: Vec<_> = runs(&a, l).iter().flatten().map(|s| (*s, partner(&a, s))).collect();
    switch(&mut a, l);
    for (s, (old, other)) in runs(&a, l).iter().flatten().zip(&pairs) {
        assert!(s.place == *other || s.node != st_b && s.place == old.place, "{old:?} -> {s:?}");
    }
    // (an end kept its platform only because there is no route with every stop moved)
    let mut moved = a.w.net.line_data(l).unwrap();
    moved.circuit.each_stop(|s| {
        let (_, other) = pairs.iter().find(|(old, _)| (old.node, old.side) == (s.node, s.side)).unwrap();
        s.put(s.node, s.side, *other);
    });
    assert!(!CycleInput::on_track(&a.w.net, l, &mut moved, View::of_built(true)));

    // Four tracks with side platforms only: the platform running its way, not a track without one.
    let scenes::Straight { mut a, .. } = scenes::straight(4, 4000.0, &[]);
    let stations = [(800.0, "W"), (2000.0, "M"), (3200.0, "E")].map(|(x, name)| {
        let e = scenes::piece_near(&a, x, 0.0);
        assert_eq!(a.add_station_as(3, e, x, 0.0, 120, name.into(), scenes::TEMPLATE_SIDE, 2, x, 0.0), 0, "{}", a.issues());
        scenes::station_named(&a, name)
    });
    let l = new_line(&mut a, &stations);
    exact(&mut a, l);
    let was = runs(&a, l);
    switch(&mut a, l);
    for (s, old) in runs(&a, l).iter().flatten().zip(was.iter().flatten()) {
        assert!(a.w.net.station_places(s.node).contains(&s.place.unwrap()), "{s:?}");
        assert!(s.node != stations[1] || s.place != old.place, "{old:?} -> {s:?}");
    }

    // An ordinary line with one picked platform partway: it runs, the pick moved.
    let scenes::DoubleLine { mut a, line: l, mid, .. } = scenes::double_line();
    let mut d = a.w.net.line_data(l).unwrap();
    d.circuit.change_stop(0, 1, RunStop::hold);
    a.w.net.set_line(l, Some(d)).unwrap();
    let was = runs(&a, l)[0][1];
    assert!(was.node == mid && was.picked(), "premise: {was:?}");
    switch(&mut a, l);
    let now = runs(&a, l)[0][1];
    assert!(now.picked() && now.side == was.side && now.place != was.place, "{was:?} -> {now:?}");

    // Picks on two-way track stay.
    let scenes::SingleLoop { mut a, line: l, .. } = scenes::single_loop();
    exact(&mut a, l);
    let was = ends_of(&a, l);
    assert!(was.iter().all(RunStop::picked), "premise: {was:?}");
    switch(&mut a, l);
    assert_eq!(ends_of(&a, l), was);

    // `turn_pieces` moves the picks on the pieces it turns and nowhere else.
    let mut a = api_rich();
    let [(l, mid), (other, other_mid)] = [0.0, 2000.0].map(|y| {
        assert_eq!(a.add_route(&ends(free(0.0, y), free(3000.0, y)), &[], 2, false), 0, "{}", a.issues());
        let stations = [(300.0, "W"), (1500.0, "M"), (2700.0, "E")].map(|(x, name)| {
            let e = scenes::piece_near(&a, x, y);
            let name = format!("{name}{y}");
            assert_eq!(a.add_station_as(3, e, x, y, 120, name.clone(), scenes::TEMPLATE_SIDE, 2, x, y), 0, "{}", a.issues());
            scenes::station_named(&a, &name)
        });
        let l = new_line(&mut a, &stations);
        exact(&mut a, l);
        (l, stations[1])
    });
    let (was, was_other) = (at(&runs(&a, l), mid), at(&runs(&a, other), other_mid));
    let turn: Vec<bool> = (0..a.w.net.edge_count()).map(|e| a.w.net.edge_ok(e as u32) && a.w.net.node_y[a.w.net.edge_a[e] as usize] < 1000.0).collect();
    a.w.turn_pieces(&turn);
    assert_eq!(at(&runs(&a, l), mid).iter().map(|x| x.1).collect::<Vec<_>>(), [was[1].1, was[0].1]);
    assert_eq!(at(&runs(&a, other), other_mid), was_other);
}

/// D1: every edit of a line lays a crossover that saves the round trip more than 20 s, in the middle of the line too:
/// adding a waypoint, whose hover shows it, taking one out, and turning the line's end. The line goes the long way around
/// until then.
#[test]
fn t7618_a_waypoint_click_builds_what_its_hover_showed() {
    use super::crossovers::detour::detour_tests::{add_west_feeder_station, trunk_with_detour_loop};
    use test_util::{at_node, ends, free, node_near, scenes::piece_near};
    let crossovers = |a: &TrackApi| (0..a.w.net.edge_count() as u32).filter(|&e| a.w.net.edge_ok(e) && a.w.net.is_crossover_single(e)).count();
    let len = |a: &TrackApi| a.w.net.line_path(1).iter().map(|&p| a.w.net.entry_len(p)).sum::<f64>();
    let line = || {
        let (mut a, _, b) = trunk_with_detour_loop(2000.0, 400.0, 3600.0, 2200.0, 0);
        let w = add_west_feeder_station(&mut a);
        assert_eq!(a.set_line_with_trains(1, &[w, b], 2, 2, 2, 4, 0, "L".into()), 0, "{}", a.issues());
        (a, b)
    };
    let add = |a: &mut TrackApi| {
        let on_way = piece_near(a, 3750.0, -400.0);
        let hover = a.via_path(1, on_way, 0, 0.1);
        assert_eq!(a.add_line_via(1, on_way, 0, 0.1), 0, "{}", a.issues());
        a.settle_owed();
        assert_eq!(a.line_vias(1).len(), 6, "premise: one waypoint");
        assert_eq!(lines::tail_rows(&hover, 3), a.line_polylines_of(&[1]));
    };
    let (mut a, _) = line();
    let around = len(&a);
    a.set_auto_crossovers(true);
    add(&mut a);
    assert!(crossovers(&a) > 0 && len(&a) < around - 1000.0, "{} m, {around} m around", len(&a));

    // Track joined to nothing: the waypoint goes in and the line is broken.
    let (mut a, _) = line();
    assert_eq!(a.add_route(&ends(free(3000.0, -2000.0), free(4000.0, -2000.0)), &[], 1, false), 0, "{}", a.issues());
    let apart = piece_near(&a, 3500.0, -2000.0);
    let hover = a.via_path(1, apart, 0, 0.5);
    assert_eq!(a.add_line_via(1, apart, 0, 0.5), 0, "{}", a.issues());
    a.settle_owed();
    assert_eq!(a.line_vias(1).len(), 6, "{}", a.issues());
    assert!(a.line_broken(1));
    assert_eq!(lines::tail_rows(&hover, 3), a.line_polylines_of(&[1]));

    for exact in [false, true] {
        if exact {
            assert_eq!(a.set_line_exact(1, true), 0, "{}", a.issues());
        }
        let joined = piece_near(&a, 3750.0, -400.0);
        let hover = a.via_path(1, joined, 0, 0.1);
        assert_eq!(a.add_line_via(1, joined, 0, 0.1), 0, "{}", a.issues());
        a.settle_owed();
        assert_eq!(a.line_vias(1).len(), 12);
        assert!(a.line_broken(1));
        assert_eq!(lines::tail_rows(&hover, 3), a.line_polylines_of(&[1]));
        assert_eq!(a.undo(), 0);
    }

    let (mut a, _) = line();
    add(&mut a);
    assert_eq!((crossovers(&a), len(&a)), (0, around), "premise: Auto-build off");
    a.set_auto_crossovers(true);
    assert_eq!(a.take_place(1, via_at(&a, 1, 0)), 0, "{}", a.issues());
    assert!(crossovers(&a) > 0 && len(&a) < around - 1000.0, "waypoint out: {} m, {around} m around", len(&a));

    // A loop of track past the line's east end, with a station K on it.
    let (mut a, b) = line();
    let tail = [2.0, piece_near(&a, 4300.0, -400.0) as f64, 4300.0, -400.0, 0.0];
    assert_eq!(a.add_route(&ends(tail, free(4800.0, -200.0)), &[], 1, false), 0, "{}", a.issues());
    let node = |a: &TrackApi, x, y| at_node(a, node_near(a, x, y));
    assert_eq!(a.add_route(&ends(node(&a, 4300.0, -400.0), free(4800.0, -600.0)), &[], 1, false), 0, "{}", a.issues());
    let legs = ends(node(&a, 4800.0, -200.0), node(&a, 4800.0, -600.0));
    assert_eq!(a.add_route(&legs, &[5300.0, 0.0, 200.0, 0.0, 5300.0, -800.0, 200.0, 0.0], 1, false), 0, "{}", a.issues());
    let e = piece_near(&a, 5300.0, -400.0);
    assert_eq!(a.add_station_as(3, e, 5300.0, -400.0, 120, "K".into(), test_util::scenes::TEMPLATE_SINGLE, 1, 5300.0, -400.0), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    a.set_auto_crossovers(true);
    assert_eq!(crossovers(&a), 0, "premise: none before the turn");
    assert_eq!(a.turn_end(1, b), 0, "{:?} {}", a.stop_tiers(1), a.issues());
    assert!(crossovers(&a) > 0, "turned: {} m", len(&a));
    t8460_waypoint_keeps_a_reachable_auto_end();
    t8460_stopped_waypoint_searches_only_the_nearest_directions();
}

/// T-7785: a waypoint on a broken line keeps its row and survives save/load when a stop beside it is added or removed
/// (run 0 and run 1), `put_stop_by` and `put_via` work on the updated row, and two waypoints on one hop keep
/// the order trains pass them in after the stops are reversed, saved, and loaded.
fn t7785_broken_line_waypoint_survives_stop_edit_and_save() {
    use crate::track::net::path_key;
    use super::platforms::NO_PLACE;
    let only = crate::track::net::EXACT_ONLY as u32;

    let (mut a, l, _, far, detour) = single_bypass_line();
    assert_eq!(a.set_edges_oneway(&detour, &[2, 2, 2]), 0, "{}", a.issues());
    let d = a.w.net.line_data(l).unwrap();
    assert_eq!(a.commit_unrouted(l, &d, vec![], super::crossovers::EditKind::Add), 0);
    assert!(a.line_broken(l));
    let row = place_of(&a, l, 0, 0);
    assert_eq!(a.put_via(l, far, 0, 0.5, None, Some(row), false), 0, "{}", a.issues());
    assert!(a.line_broken(l));
    assert_eq!(a.w.net.line_vias(l)[0].run, 0);
    assert_eq!(a.undo(), 0);
    assert!(a.line_broken(l));
    assert_eq!(a.add_line_via(l, far, 0, 0.5), 0, "{}", a.issues());
    assert!(!a.line_broken(l));
    assert_eq!(a.w.net.line_vias(l)[0].run, 1);

    // 1. Add and remove a stop beside a waypoint on a broken line (run 0 LRW1 and run 1 LRW2), and put one in among the waypoints of a row.
    for (run, at, open_ways, broken_ways) in [
        (0u8, 0.75, [1u8, 1, 1], [2u8, 1, 1]),
        (1u8, 0.25, [2u8, 2, 2], [2u8, 2, 1]),
    ] {
        let (mut a, l, [sa, _, _, sb], far, detour_edges) = single_bypass_line();
        let ja = a.w.net.edge_a[detour_edges[0] as usize];
        let jb = a.w.net.edge_b[detour_edges[2] as usize];
        let direct = (0..a.w.net.edge_count() as u32)
            .find(|&e| a.w.net.edge_ok(e) && [a.w.net.edge_a[e as usize], a.w.net.edge_b[e as usize]] == [ja, jb])
            .unwrap();
        assert_eq!(a.add_station(3, direct, 6000.0, 0.0, 200, "M".into()), 0, "{}", a.issues());
        assert_eq!(a.add_station(3, direct, 9000.0, 0.0, 200, "M2".into()), 0, "{}", a.issues());
        let anchors = a.w.net.anchors_by_record(direct);
        let mid = anchors.iter().find(|&&(n, _)| (a.w.net.node_x[n as usize] - 6000.0).abs() < 500.0).unwrap().0;
        let mid2 = anchors.iter().find(|&&(n, _)| (a.w.net.node_x[n as usize] - 9000.0).abs() < 500.0).unwrap().0;

        assert_eq!(a.set_edges_oneway(&detour_edges, &open_ways), 0, "{}", a.issues());
        assert_eq!(a.add_line_via(l, far, 0, at), 0, "{}", a.issues());
        assert_eq!(a.w.net.line_vias(l).len(), 1);
        assert_eq!(a.w.net.line_vias(l)[0].run, run);

        // Break the line so stop edits commit unrouted.
        assert_eq!(a.set_edges_oneway(&detour_edges, &broken_ways), 0, "{}", a.issues());
        assert!(a.line_broken(l), "run {run}: line is broken");

        // Add `mid`: waypoint is nearer the later half of the run, so it moves to hop 1 and survives save/load.
        assert_eq!(a.set_stops(l, &[sa, mid, sb]), 0, "{}", a.issues());
        assert!(a.line_broken(l), "run {run}: line stays broken after add");
        let lv_add = a.line_vias(l);
        assert_eq!(lv_add.len(), 6, "run {run}: waypoint present after add");
        assert_eq!(lv_add[4], 1.0, "run {run}: waypoint moved to hop 1 after add");
        let out = via_at(&a, l, 0);
        assert_eq!(a.put_via(l, far, 0, 1.0 - at, Some(out), None, false), 0, "{}", a.issues());
        let moved = a.w.net.line_vias(l)[0];
        assert_eq!((moved.run, moved.hop_idx), (run, 0), "nearest hop, original direction on a tie");
        assert_eq!(a.undo(), 0);
        let bytes = a.save();
        let mut b = TrackApi::new(-73.985, 40.758, true);
        assert!(b.load(&bytes), "run {run}: load after add");
        assert_eq!(b.w.net.line_vias(l).len(), 1, "run {run}: waypoint survives save/load after add");
        assert_eq!((b.w.net.line_vias(l)[0].piece, b.w.net.line_vias(l)[0].run), (far, run));
        assert_eq!(b.line_vias(l)[4], 1.0, "run {run}: loaded row matches pre-save row");

        // Adding a stop on the row after the waypoint's succeeds on hop 1.
        assert_eq!(b.put_stop_by(l, via_at(&b, l, 0), false, mid2, only, NO_PLACE as u32), 0, "run {run}: a stop behind the waypoint: {}", b.issues());
        assert_eq!(b.undo(), 0);

        // Remove `mid` beside the waypoint while broken: moves back to hop 0 and survives save/load.
        assert_eq!(b.take_stop(l, b.w.net.line_stops(l)[1]), 0, "{}", b.issues());
        assert!(b.line_broken(l), "run {run}: line stays broken after remove");
        let lv_rem = b.line_vias(l);
        assert_eq!(lv_rem.len(), 6, "run {run}: waypoint present after remove");
        assert_eq!(lv_rem[4], 0.0, "run {run}: waypoint keeps its row after remove");
        let bytes2 = b.save();
        let mut c = TrackApi::new(-73.985, 40.758, true);
        assert!(c.load(&bytes2), "run {run}: load after remove");
        assert_eq!(c.w.net.line_vias(l).len(), 1, "run {run}: waypoint survives save/load after remove");
        assert_eq!((c.w.net.line_vias(l)[0].piece, c.w.net.line_vias(l)[0].run), (far, run));
        assert_eq!(c.line_vias(l)[4], 0.0, "run {run}: loaded row matches after remove");
    }

    // 2. Adding another waypoint (`put_via`) on the row after an unrouted stop edit moves the first waypoint to hop 1.
    {
        let crate::track::wasm::test_util::scenes::DoubleLine { mut a, west, mid, east, line, main, .. } =
            crate::track::wasm::test_util::scenes::double_line();
        assert_eq!(a.set_stops(line, &[west, east]), 0, "{}", a.issues());
        let fwd_key = a.w.net.line_path(line).iter().copied().find(|&p| path_edge(p) == main).map(path_key).unwrap();
        let fwd_slot = a.w.net.edge_recs[main as usize].slot_of(fwd_key).unwrap() as u32;
        assert_eq!(a.add_line_via(line, main, fwd_slot, 0.75), 0, "{}", a.issues());
        assert_eq!(a.w.net.line_vias(line)[0].hop_idx, 0);

        // Commit `[west, mid, east]` unrouted: the waypoint is on hop 1 `(mid, east)`.
        let mut d = a.w.net.line_data(line).unwrap();
        d.circuit.set_runs(&a.w.net, crate::track::runs::autofill(&a.w.net, d.circuit.runs(), &[west, mid, east], d.one_way, crate::track::runs::PathHint::Run0(&[], None)));
        assert_eq!(a.commit_unrouted(line, &d, vec![], super::crossovers::EditKind::Add), 0, "{}", a.issues());
        assert_eq!(a.w.net.line_vias(line)[0].hop_idx, 1);
        assert_eq!(a.line_vias(line)[4], 1.0);
        assert_eq!(a.put_via(line, main, fwd_slot, 0.85, None, Some(via_at(&a, line, 0)), false), 0, "put_via on updated row: {}", a.issues());
        assert_eq!(a.w.net.line_vias(line).len(), 2);
        assert!(a.w.net.line_vias(line).iter().all(|v| v.hop_idx == 1 && v.hop == (mid, east)));
    }

    // 3. Two two-way waypoints on one hop go to the other run when the stops are reversed while broken, so trains take the
    // track they took; saving and loading keeps them there.
    {
        let (mut a, l, [sa, _, _, sb], far, detour_edges) = single_bypass_line();
        assert_eq!(a.put_via(l, far, 0, 0.25, None, Some(place_of(&a, l, 0, 0)), false), 0, "{}", a.issues());
        assert_eq!(a.put_via(l, far, 0, 0.75, None, Some(via_at(&a, l, 0)), false), 0, "{}", a.issues());
        let before = a.w.net.line_vias(l).to_vec();
        assert_eq!(before.len(), 2);
        assert!(before[0].s < before[1].s, "premise: w1 before w2");

        // Break both entry legs (`d1` west, `d3` east) while keeping `far` two-way, then reverse the stops.
        assert_eq!(a.set_edges_oneway(&detour_edges, &[2, 0, 1]), 0, "{}", a.issues());
        assert!(a.line_broken(l));
        assert_eq!(a.set_stops(l, &[sb, sa]), 0, "{}", a.issues());
        assert!(a.line_broken(l));
        let rev = a.w.net.line_vias(l);
        assert_eq!(rev.len(), 2);
        assert!(rev[0].s < rev[1].s, "w1 before w2, as trains passed them");
        assert!(rev.iter().all(|v| v.run == 1 && v.hop == (sa, sb) && v.hop_idx == 0));

        let bytes = a.save();
        let mut b = TrackApi::new(-73.985, 40.758, true);
        assert!(b.load(&bytes));
        let loaded = b.w.net.line_vias(l);
        assert_eq!(loaded.len(), 2);
        assert!(loaded[0].s < loaded[1].s, "saved and loaded order keeps w1 before w2");
        assert!(loaded.iter().all(|v| v.run == 1 && v.hop == (sa, sb) && v.hop_idx == 0));
    }

    // 4. Exact line whose way back has its own stop (`[west, east]` out, `[east, mid, west]` back), waypoint on run 1
    // `(mid, west)` (index 1): survives save/load after deleting track elsewhere (`gone_ops`) and after turning exact
    // stops off while broken (`set_line_exact`).
    {
        let crate::track::wasm::test_util::scenes::DoubleLine { mut a, west, mid, east, line, main, .. } =
            crate::track::wasm::test_util::scenes::double_line();
        assert_eq!(a.set_line_exact(line, true), 0, "{}", a.issues());
        assert_eq!(a.take_place(line, place_of(&a, line, 0, 1)), 0, "{}", a.issues());
        let back_key = a.w.net.back_path(line).unwrap().iter().copied().find(|&p| path_edge(p) == main).map(path_key).unwrap();
        let back_slot = a.w.net.edge_recs[main as usize].slot_of(back_key).unwrap() as u32;
        assert_eq!(a.put_via(line, main, back_slot, 0.25, None, Some(place_of(&a, line, 1, 1)), false), 0, "{}", a.issues());
        assert_eq!(a.w.net.line_vias(line).len(), 1);
        assert_eq!((a.w.net.line_vias(line)[0].run, a.w.net.line_vias(line)[0].hop, a.w.net.line_vias(line)[0].hop_idx), (1, (mid, west), 1));

        // 4a. Delete track elsewhere on the line (`gone_ops`): keeps the way back's rows, and waypoint across save/load.
        let other_edge = a.w.net.line_path(line).iter().map(|&p| path_edge(p))
            .find(|&e| e != main && a.w.net.edge_tracks[e as usize] == 2 && a.w.net.anchors_by_record(e).is_empty())
            .unwrap();
        assert_eq!(a.delete_edge(other_edge), 0, "{}", a.issues());
        assert!(a.line_broken(line));
        assert_eq!(a.line_vias(line)[4], 1.0, "exact return waypoint keeps row after delete_edge");
        let expected_back = (Some(vec![]), vec![east, mid, west]);
        assert_eq!((a.w.net.back_path(line), a.w.net.back_rows(line)), expected_back);
        let bytes = a.save();
        let mut b = TrackApi::new(-73.985, 40.758, true);
        assert!(b.load(&bytes));
        assert_eq!((b.w.net.back_path(line), b.w.net.back_rows(line)), expected_back);
        assert_eq!(b.w.net.line_vias(line).len(), 1, "exact return waypoint survives save/load after delete_edge");
        assert_eq!((b.w.net.line_vias(line)[0].run, b.w.net.line_vias(line)[0].hop, b.w.net.line_vias(line)[0].hop_idx), (1, (mid, west), 1));
        assert_eq!(b.line_vias(line)[4], 1.0);

        // 4c. Turning exact stops off while broken (`set_line_exact`) keeps row and survives save/load.
        assert_eq!(b.set_line_exact(line, false), 0, "{}", b.issues());
        assert!(b.line_vias(line)[4] >= 0.0, "waypoint keeps row after set_line_exact(false)");
        let bytes3 = b.save();
        let mut d = TrackApi::new(-73.985, 40.758, true);
        assert!(d.load(&bytes3));
        assert_eq!(d.w.net.line_vias(line).len(), 1, "waypoint survives save/load after set_line_exact(false)");
    }

    // 5. Broken two-way loop with a two-way return waypoint set to one way (`set_line_one_way`): moves to run 0 with
    // its hop updated to run 0's stops, keeps its row, and survives save/load.
    {
        let mut w = world();
        let a = node(&mut w, 0.0, 0.0, 0);
        let b = node(&mut w, 4000.0, 0.0, 0);
        let c = node(&mut w, 8000.0, 0.0, 0);
        single_edge(&mut w, a, b, &[]);
        let bc = single_edge(&mut w, b, c, &[]);
        let ca = single_edge(&mut w, c, a, &[(9600.0, 0.0), (9600.0, 4000.0), (-1600.0, 4000.0), (-1600.0, 0.0)]);
        for n in [a, b, c] {
            station(&mut w, n, 200);
        }
        let mut t = TrackApi::new(-73.985, 40.758, true);
        t.set_cash(1e9);
        t.w = w;
        let l = t.new_line_id();
        assert_eq!(t.set_line_with_trains(l, &[a, b, c, a], 6, 4, 2, 0, 0, "LP".into()), 0, "{}", t.issues());
        assert_eq!(t.put_via(l, bc, 0, 0.5, None, Some(place_of(&t, l, 1, 1)), false), 0, "{}", t.issues());
        assert_eq!((t.w.net.line_vias(l)[0].run, t.w.net.line_vias(l)[0].hop), (1, (c, b)));

        assert_eq!(t.delete_edge(ca), 0, "{}", t.issues());
        assert!(t.line_broken(l));
        assert_eq!(t.set_line_one_way(l, true), 0, "{}", t.issues());
        assert_eq!((t.w.net.line_vias(l)[0].run, t.w.net.line_vias(l)[0].hop, t.w.net.line_vias(l)[0].hop_idx), (0, (b, c), 1));
        assert_eq!(t.line_vias(l)[4], 1.0, "loop return waypoint keeps row after set_line_one_way(true)");

        let bytes = t.save();
        let mut u = TrackApi::new(-73.985, 40.758, true);
        assert!(u.load(&bytes));
        assert_eq!(u.w.net.line_vias(l).len(), 1, "loop waypoint survives save/load after set_line_one_way(true)");
        assert_eq!((u.w.net.line_vias(l)[0].run, u.w.net.line_vias(l)[0].hop, u.w.net.line_vias(l)[0].hop_idx), (0, (b, c), 1));
        assert_eq!(u.line_vias(l)[4], 1.0);
    }

    // 6. Exact line with a one-way stop on the way back, which the line's list has between the way out's two stops: the
    // way out's waypoint past it is still in that run's one hop, on the line and on a pasted copy.
    {
        let test_util::scenes::DoubleLine { mut a, west, mid, east, line, main, .. } = test_util::scenes::double_line();
        assert_eq!(a.set_line_exact(line, true), 0, "{}", a.issues());
        assert_eq!(a.take_place(line, place_of(&a, line, 0, 1)), 0, "{}", a.issues());
        let mut d = a.w.net.line_data(line).unwrap();
        d.circuit.change_stop(1, 1, |s| s.one = true);
        a.w.apply(Op::Line { id: line, data: Some(d) }).unwrap();
        assert_eq!(a.w.net.line_stops(line), [west, mid, east], "premise: the list has the way back's stop");
        let key = a.w.net.line_path(line).iter().copied().find(|&p| path_edge(p) == main).map(path_key).unwrap();
        let slot = a.w.net.edge_recs[main as usize].slot_of(key).unwrap() as u32;
        assert_eq!(a.put_via(line, main, slot, 0.85, None, Some(place_of(&a, line, 0, 0)), false), 0, "{}", a.issues());
        assert_eq!(a.line_vias(line)[4..], [0.0, 0.0], "the way out's hop 0");
        let edges: Vec<u32> = (0..a.w.net.edge_count() as u32).filter(|&e| a.w.net.edge_ok(e)).collect();
        let clip = a.clip(&edges, &[west, mid, east]);
        let mut b = TrackApi::new(-73.985, 40.758, true);
        b.set_cash(1e9);
        assert_eq!(b.paste(&clip, save::LEVEL), 0, "{}", b.issues());
        let copy = (0..b.w.net.line_count() as u32).find(|&l| b.line_exists(l)).expect("the line is pasted");
        let hops = |a: &TrackApi, l: u32| a.w.net.line_vias(l).iter().map(|v| (v.run, v.hop_idx, (v.s * 10.0).round())).collect::<Vec<_>>();
        assert_eq!(hops(&b, copy), hops(&a, line));
        assert_eq!(b.line_vias(copy)[4..], [0.0, 0.0]);

        // A clip in the frame of the oldest saves.
        let old_frame = save::convert_frame(&clip, crate::track::frame::FrameKind::Equirect).unwrap();
        let mut b = TrackApi::new(-73.985, 40.758, true);
        b.set_cash(1e9);
        assert_eq!(b.paste(&old_frame, save::LEVEL), 0, "{}", b.issues());
        let copy = (0..b.w.net.line_count() as u32).find(|&l| b.line_exists(l)).expect("the line is pasted");
        assert_eq!(b.line_vias(copy)[4..], [0.0, 0.0]);
        assert!((b.line_vias(copy)[2] - a.line_vias(line)[2]).abs() < 1e-3, "{:?}", b.line_vias(copy));

        // A clip from before the runs were saved: the line gets its stops as it is pasted, and the waypoint goes between the
        // two its row says, though it lies nearer to the next two.
        let mut net = save::decode(&clip).unwrap();
        net.load_table.vias.values_mut().flatten().for_each(|v| v.row = 0);
        let old = save::encode(&net);
        let at = old.windows(4).rposition(|w| w == b"LRS1").expect("LRS1 written");
        let mut c = TrackApi::new(-73.985, 40.758, true);
        c.set_cash(1e9);
        assert_eq!(c.paste(&old[..at], save::LEVEL), 0, "{}", c.issues());
        let copy = (0..c.w.net.line_count() as u32).find(|&l| c.line_exists(l)).expect("the line is pasted");
        assert_eq!(c.w.net.circuit(copy).runs()[0].len(), 3, "premise: the way out stops at all three");
        assert_eq!(hops(&c, copy), hops(&a, line), "on its row's hop");
    }
}

/// `net` as a save has it, line `l`'s way back still without stops.
fn without_way_back(t: &TrackApi, l: u32) -> crate::track::net::Network {
    let mut net = save::decode(&t.save()).unwrap();
    net.touch_all();
    let touch = net.take_touch();
    net.derive(&touch);
    let out = net.circuit(l).runs()[0].clone();
    net.line_circuit[l as usize] = crate::track::circuit::Circuit::new([out, vec![]]);
    net.line_back[l as usize] = None;
    net
}

/// A waypoint of a save whose run gets its stops only while loading goes between the stops it was saved between.
fn a_saved_waypoint_waits_for_its_stops() {
    let (mut t, l, stops, middle) = detour_line();
    let [a, x1, x2, b] = stops;
    assert_eq!(t.set_stops(l, &stops), 0, "{}", t.issues());
    let leg = detour_leg(&t, x1, middle);
    for (e, run) in [(leg, 0), (middle, 1)] {
        assert_eq!(t.put_via(l, e, detour_slot(&t, e, run), 0.5, None, Some(place_of(&t, l, run, run)), false), 0, "{}", t.issues());
    }
    let bus = t.new_line_id();
    assert_eq!(t.set_bus_line(bus, &[0.0, 200.0, 1.0, 2000.0, 200.0, 1.0], 480, 600, 1200, 0, "B".into()), 0, "{}", t.issues());
    assert_eq!(t.set_bus_brt(bus, true), 0, "{}", t.issues());
    assert_eq!(t.add_brt_station(1000.0, 220.0, 0.0, "Bus".into()), 0, "{}", t.issues());
    let brt = t.last_brt_station();
    t.settle_owed();
    let vias = t.w.net.line_vias(l);
    assert_eq!(vias.iter().map(|v| (v.run, v.hop, v.hop_idx)).collect::<Vec<_>>(), [(0, (a, x1), 0), (1, (x2, x1), 1)]);

    // Written again while one run's still wait, both runs' are there.
    let mut net = without_way_back(&t, l);
    let saved = net.load_table.vias.clone();
    net.own_vias();
    assert_eq!(net.load_table.vias[&l].len(), 1, "premise: one waits");
    assert_eq!(save::decode(&save::encode(&net)).unwrap().load_table.vias, saved);

    // A stop loading takes off, between B and X2 on the way back.
    let mut net = without_way_back(&t, l);
    let mut d = net.line_data(l).unwrap();
    d.stops = vec![a, x1, x2, brt, b];
    net.put_line_with_service(l, Some(d), false).unwrap();
    net.load_table.vias.get_mut(&l).unwrap()[1].row = 2;
    let w = crate::track::world::TrackWorld::opened(net, false);
    assert_eq!(w.net.line_stops(l), stops, "premise: the bus stop is off");
    assert_eq!(w.net.line_vias(l), vias);
}

/// A waiting waypoint on track only the way out passes, twice, goes on the hop between the stops it was saved between.
fn a_waiting_waypoint_moves_to_the_hop_of_its_stops() {
    let (mut t, l, [a, _, _, b], far, _) = single_bypass_line();
    assert_eq!(t.set_stops(l, &[a, b, a, b]), 0, "{}", t.issues());
    assert_eq!(t.set_line_exact(l, true), 0, "{}", t.issues());
    for hop in [0, 2] {
        assert_eq!(t.put_via(l, far, 0, 0.5, None, Some(place_of(&t, l, 0, hop)), false), 0, "{}", t.issues());
    }
    t.settle_owed();
    let mut net = without_way_back(&t, l);
    let saved = net.load_table.vias.get_mut(&l).unwrap();
    saved.remove(0);
    saved[0].run = 1;
    net.own_vias();
    assert!(net.vias_to_passing_run());
    assert_eq!(net.line_vias(l).iter().map(|v| (v.run, v.hop, v.hop_idx)).collect::<Vec<_>>(), [(0, (a, b), 2)]);
}

/// A way back's list that holds more stops than the line's own takes no stop after a row past the line's last.
fn a_stop_after_a_row_past_the_line_is_refused() {
    let (mut t, l, [a, _, x2, b], far, _) = single_bypass_line();
    // The repeated visits cannot share the outward list, even after Exact goes off.
    assert_eq!(t.set_line_exact(l, true), 0, "{}", t.issues());
    assert_eq!(super::exact_tests::set_exact_runs(&mut t, l, &[a, b], &[b, a, b, a]), 0, "{}", t.issues());
    assert_eq!(t.put_via(l, far, 0, 0.5, None, Some(place_of(&t, l, 1, 2)), false), 0, "{}", t.issues());
    assert_eq!(t.set_line_exact(l, false), 0, "{}", t.issues());
    let d = t.w.net.line_data(l).unwrap();
    assert_eq!(d.stops, [a, b]);
    assert_eq!(t.w.net.via_gap(&d, d.circuit.all_vias().next().unwrap()), Some(2), "premise: a row past the line's two stops");
    assert_ne!(t.put_stop_by(l, via_at(&t, l, 0), false, x2, 2, 255), 0);
    assert_eq!(t.issue_kinds(), "LinePath");
    assert_eq!(t.w.net.line_data(l).unwrap(), d);
}

#[test]
fn waypoints_keep_their_place() {
    use crate::track::circuit::{Circuit, Entry, Ground};
    use crate::track::runs::RunStop;
    /// Stops and waypoints along one straight way.
    struct Along;
    fn along(c: u32) -> f64 {
        match char::from_u32(c).unwrap() {
            'O' => -10.0,
            'X' => 5.0,
            'v' => 3.0,
            '1' | '2' => 0.0,
            c => f64::from(c.to_ascii_uppercase() as u32 - 'A' as u32) * 10.0,
        }
    }
    impl Ground for Along {
        fn added(&self, v: &TrackSpot, a: Entry, b: Entry) -> f64 {
            let [v, a, b] = [Entry::Via(*v), a, b].map(|e| along(match e {
                Entry::Stop(s) => s.node,
                Entry::Via(v) => v.piece,
            }));
            (a - v).abs() + (v - b).abs() - (a - b).abs()
        }
    }
    // A stop is a capital letter, a waypoint a small one; 1 and 2 are stand-ins of A, 3 is 1 as a stop of its own.
    let lap = |s: &str| s.chars().map(|c| match c {
        'a'..='z' => Entry::Via(TrackSpot { piece: c as u32, key: 0, s: 0.0 }),
        '3' => Entry::Stop(RunStop::auto('1' as u32)),
        '1' | '2' => Entry::Stop(RunStop { serves: 'A' as u32, ..RunStop::auto(c as u32) }),
        _ => Entry::Stop(RunStop::auto(c as u32)),
    }).collect::<Vec<_>>();
    let shown = |line: &Circuit| [0, 1].map(|r| {
        let run = &line.runs()[r];
        (0..run.len().max(1)).flat_map(|k| run.get(k).map(|s| s.node).into_iter().chain(line.vias(r).filter(move |v| v.0 == k).map(|v| v.1.piece)))
            .map(|c| char::from_u32(c).unwrap()).collect::<String>()
    });
    // The line, its stops after the edit, and where its waypoints are then.
    for (before, after, want) in [
        (["AvBCDEAB", "BAEDCBA"], ["AXBCDEAB", "BAEDCBA"], ["AvXBCDEAB", "BAEDCBA"]),
        (["AvB", "BCABA"], ["AXB", "BCABA"], ["AvXB", "BCABA"]),
        (["AvBCA", "ACBA"], ["AXBCA", "ACBA"], ["AvXBCA", "ACBA"]),
        (["OAvB", "BAO"], ["OB", "BO"], ["OvB", "BO"]),
        (["OAvB", "BAO"], ["OA", "AO"], ["OvA", "AO"]),
        (["1vB", "B1"], ["2B", "B2"], ["2vB", "B2"]),
        (["O1vB", "B1O"], ["O3B", "B3O"], ["O1vB", "B1O"]),
        (["AvBCA", ""], ["ACBA", ""], ["ACBvA", ""]),
        (["AvwBCA", ""], ["ACBA", ""], ["ACBwvA", ""]),
        (["ABCvA", ""], ["ACBA", ""], ["AvCBA", ""]),
        (["AvBA", ""], ["ACBA", ""], ["AvCBA", ""]),
        (["ABCA", "ACvBA"], ["ABCA", ""], ["ABvCA", ""]),
        (["AvBCwA", ""], ["BCB", ""], ["BCwvB", ""]),
        (["ABvCD", "DCBA"], ["ACBD", "DBCA"], ["ACBD", "DBvCA"]),
        (["ABvCDBC", "CBDCBA"], ["ABDBC", "CBDBA"], ["ABvDBC", "CBDBA"]),
        (["AcDEA", "AEDbA"], ["ADEA", ""], ["AbcDEA", ""]),
        (["AbDEA", "AEDcA"], ["ADEA", ""], ["AbcDEA", ""]),
        // Trains go round twice, and each pass is a stop: C to A is by way of B now, not the way from A to C.
        (["ABCvA", ""], ["ACBACBA", ""], ["ACBACBvA", ""]),
        (["ABCvDA", ""], ["ACBACBA", ""], ["ACBACBvA", ""]),
    ] {
        let mut line = Circuit::of(before.map(lap));
        line.set_runs(&Along, Circuit::of(after.map(lap)).runs().clone());
        assert_eq!(shown(&line), want, "{before:?} to {after:?}");
    }

    // A balloon's stem grows: a new first stop, and the old one still made on the way back.
    let grown = Circuit::of(["AvBCA", ""].map(lap)).grow_stem(RunStop::auto('S' as u32));
    assert_eq!(shown(&grown), ["SvBCAS", ""]);

    // A loop's laps change places, each with its waypoints; turned round twice it is the line it was.
    for (laps, turned) in [(["AvBCA", "ACBA"], ["ACBA", "AvBCA"]), (["ABCvA", "ACwBA"], ["ACwBA", "ABCvA"])] {
        let line = Circuit::of(laps.map(lap));
        assert_eq!(shown(&line.other_lap_first()), turned);
        assert_eq!(line.other_lap_first().other_lap_first(), line);
    }

    // A stop put in behind more waypoints than its hop has goes behind them all, before the next stop.
    for (hop, slot, want) in [(0, 1, "AvXwBC"), (0, 9, "AvwXBC"), (2, 9, "AvwBCX"), (9, 0, "AvwBCX")] {
        let mut line = Circuit::of(["AvwBC", ""].map(lap));
        line.insert_stop(0, hop, slot, RunStop::auto('X' as u32));
        assert_eq!(shown(&line)[0], want, "hop {hop}, slot {slot}");
    }

    a_platform_offer_leaves_waypoints_in_place();
}

/// T-8591 (R25): automatic crossovers off, another platform clicked at the middle station of four tracks: the crossovers are
/// offered whether or not a waypoint is past where they cut the track, and it stays where it was put.
fn a_platform_offer_leaves_waypoints_in_place() {
    use test_util::{auto_off, click_via, runs_with_vias_at, scenes};
    for (slot, x, side, place) in [(0, 3500.0, 1, 2), (1, 2800.0, 0, 3)] {
        let what = format!("a waypoint at {x} on track {slot}, platform {side}:{place}");
        let scenes::Straight { mut a, stations } = scenes::straight(4, 7000.0, &[(1000.0, "West"), (3000.0, "Mid"), (5000.0, "East")]);
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        a.set_auto_crossovers(true);
        assert_eq!(a.set_line_with_trains(0, &stations, 4, 2, 0, 0, 0, "L".into()), 0, "{}", a.issues());
        a.settle_owed();
        assert_eq!(click_via(&mut a, 0, slot, x, None), 0, "{what}: {}", a.issues());
        runs_with_vias_at(&a, 0, &[(slot, x)], &what);
        auto_off(&mut a);
        let was = a.w.net.line_data(0).unwrap();
        assert_ne!(a.platform_stop(0, stations[1], side, place), 0, "{what}: no offer");
        assert_eq!(a.issue_kinds(), "NeedCrossovers:0", "{what}");
        assert_eq!(a.w.net.line_data(0).unwrap(), was, "{what}: the line as it was");
        assert_eq!(a.accept_crossover_offer(), 0, "{what}: {}", a.issues());
        a.settle_owed();
        runs_with_vias_at(&a, 0, &[(slot, x)], &what);
    }
}

/// T-8366, docs/track-and-service.md "Pieces, reshaping and moving": a waypoint on reshaped track goes to the point of the new
/// track nearest where it stood, on planned track with the edit and on built track at Construct. On a piece that moves whole
/// it rides along, and it never passes a station, a branch's end or its line's next waypoint.
#[test]
fn a_waypoint_stays_put_when_its_track_is_reshaped() {
    // A - e - B, three pieces, each `built` or planned: `e` from (0, 0) along x round `pis` to its other end, with a station M on it at `mid`
    let line_over = |built: [bool; 3], pis: &[(f64, f64)], q: (f64, f64), mid: Option<(f64, f64)>| {
        let mut w = world();
        let last = pis[pis.len() - 1];
        let far = (q.0 - last.0).hypot(q.1 - last.1);
        let b = (q.0 + (q.0 - last.0) / far * 1000.0, q.1 + (q.1 - last.1) / far * 1000.0);
        let [na, ja, jb, nb] = [(-1000.0, 0.0), (0.0, 0.0), q, b].map(|(x, y)| node(&mut w, x, y, 0));
        edge(&mut w, na, ja, &[], 0).unwrap();
        let e = edge(&mut w, ja, jb, pis, 0).unwrap();
        edge(&mut w, jb, nb, &[], 0).unwrap();
        for n in [na, nb] {
            station(&mut w, n, 200);
        }
        for (id, built) in (0..).zip(built) {
            let d = EdgeData { built, ..w.net.edge_data(id).unwrap() };
            w.apply(lay_piece(&w.net, id, d)).unwrap();
        }
        for (n, built) in [(na, built[0]), (nb, built[2])] {
            let d = StationData { built, ..w.net.station_data(n).unwrap() };
            w.apply(Op::Station { node: n, data: Some(d) }).unwrap();
        }
        let mut a = api_rich();
        a.w = w;
        let mut stops = vec![na, nb];
        if let Some((x, y)) = mid {
            assert_eq!(a.add_station(2, e, x, y, 200, "M".into()), 0, "{}", a.issues());
            stops.insert(1, station_named(&a, "M"));
        }
        let l = a.new_line_id();
        assert_eq!(a.set_line_with_trains(l, &stops, 6, 4, 2, 0, 0, "L".into()), 0, "{}", a.issues());
        (a, e, l, stops)
    };
    let put = |a: &mut TrackApi, l: u32, e: u32, run: u32, x: f64, y: f64| {
        let share = a.w.net.project(e, x, y).0 / a.w.net.edge_len[e as usize];
        assert_eq!(a.add_line_via(l, e, detour_slot(a, e, run), share), 0, "{}", a.issues());
    };
    let spots = |a: &TrackApi, l: u32| a.w.net.line_vias(l).iter().map(|v| (a.w.net.via_xy(v), v.s)).collect::<Vec<_>>();
    // each waypoint of `l` at the point of its piece nearest where it was in `was`
    let nearest = |a: &TrackApi, l: u32, was: &[((f64, f64), f32)], what: &str| {
        let now = a.w.net.line_vias(l);
        assert_eq!(was.len(), now.len(), "{what}");
        for (((x, y), _), v) in was.iter().zip(&now) {
            let want = a.w.net.project(v.piece, *x, *y).0;
            assert!((want - v.s as f64).abs() < 0.5, "{what}: at {}, nearest {want}", v.s);
        }
        assert!(!a.line_broken(l), "{what}");
    };
    let (bend, end) = ([(400.0, 0.0), (1500.0, 0.0), (1500.0, 1200.0)], (1500.0, 1500.0));
    let to = |x: f64, y: f64, radius: f64| [400.0, 0.0, 0.0, x, y, radius, 1500.0, 1200.0, 0.0];
    let (dragged, back) = (to(1700.0, -200.0, 0.0), to(1500.0, 0.0, 0.0));

    // planned: with the drag, and undone to the byte
    let (mut a, e, l, _) = line_over([false; 3],&bend, end, None);
    put(&mut a, l, e, 0, 1000.0, 0.0);
    put(&mut a, l, e, 1, 1500.0, 1000.0);
    let (was, before) = (spots(&a, l), a.save());
    assert_eq!(a.preview_edge(e, &dragged)[0], 1.0, "{}", a.issues());
    assert_eq!(a.set_edge_pis(e, &dragged), 0, "{}", a.issues());
    nearest(&a, l, &was, "planned");
    let now = spots(&a, l);
    assert!((was[1].1 - now[1].1).abs() > 50.0, "premise: the way there is longer, {was:?} {now:?}");
    assert_eq!(a.undo(), 0);
    assert_eq!(a.save(), before);

    // the whole piece moved
    let both = [a.w.net.edge_a[e as usize], a.w.net.edge_b[e as usize]];
    assert_eq!(a.move_nodes(&both, 300.0, -40.0), 0, "{}", a.issues());
    for (((x, y), s), ((nx, ny), t)) in was.iter().zip(spots(&a, l)) {
        assert!(*s == t && (nx - x - 300.0).abs() < 0.01 && (ny - y + 40.0).abs() < 0.01, "{s} {t}");
    }
    assert_eq!(a.undo(), 0);

    // built: at Construct, from where it stood however many drags came between
    let (mut a, e, l, _) = line_over([true; 3],&bend, end, None);
    put(&mut a, l, e, 0, 1000.0, 0.0);
    put(&mut a, l, e, 1, 1500.0, 1000.0);
    let was = spots(&a, l);
    for pis in [to(1200.0, 300.0, 0.0), dragged] {
        assert_eq!(a.set_edge_pis(e, &pis), 0, "{}", a.issues());
        assert!(a.has_move_plan(), "premise: a planned move");
        assert_eq!(spots(&a, l), was, "the laid track is as it was");
    }
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert!(!a.has_move_plan());
    nearest(&a, l, &was, "built");
    assert!((was[1].1 - spots(&a, l)[1].1).abs() > 50.0);
    // and moved whole
    let was = spots(&a, l);
    assert_eq!(a.move_nodes(&both, 300.0, -40.0), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert_eq!(spots(&a, l).iter().map(|v| v.1).collect::<Vec<_>>(), was.iter().map(|v| v.1).collect::<Vec<_>>());
    // with no waypoint Construct has no line in it
    while a.w.net.circuit(l).has_vias() {
        assert_eq!(a.take_place(l, via_at(&a, l, 0)), 0, "{}", a.issues());
    }
    assert_eq!(a.set_edge_pis(e, &back), 0, "{}", a.issues());
    assert!(!a.w.net.move_plan_built(&a.w.net.move_plan).iter().any(|o| matches!(o, Op::CarryLine { .. })));

    // built: a radius alone, and the piece cut while its move waits
    for (pis, cut) in [(to(1500.0, 0.0, 200.0), false), (dragged, true)] {
        let what = if cut { "cut while it waits" } else { "a radius alone" };
        let (mut a, e, l, _) = line_over([true; 3],&bend, end, None);
        put(&mut a, l, e, 0, 1000.0, 0.0);
        put(&mut a, l, e, 1, 1500.0, 1000.0);
        let was = spots(&a, l);
        assert_eq!(a.set_edge_pis(e, &pis), 0, "{what}: {}", a.issues());
        assert!(a.has_move_plan(), "{what}: premise: a planned move");
        if cut {
            let (_, _, op) = a.w.net.split_op(e, 100.0);
            assert_eq!(a.run(op), 0, "{what}: {}", a.issues());
            assert!(a.has_move_plan(), "{what}: the move still waits");
        }
        assert_eq!(a.construct_all(), 0, "{what}: {}", a.issues());
        assert!(!a.has_move_plan(), "{what}");
        assert!(a.w.net.line_vias(l).iter().all(|v| (v.piece != e) == cut), "{what}: premise: on the piece past the cut");
        nearest(&a, l, &was, what);
        assert!((was[1].1 - spots(&a, l)[1].1).abs() > 10.0, "{what}: premise: the way there is another length");
    }

    // built: moved 300 m along itself, then a corner dragged, before one Construct. It goes where the station beside it goes.
    let (mut a, e, l, stops) = line_over([true; 3],&bend, end, Some((700.0, 0.0)));
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    put(&mut a, l, e, 0, 900.0, 0.0);
    let both = [a.w.net.edge_a[e as usize], a.w.net.edge_b[e as usize]];
    let (was, m) = (spots(&a, l)[0].0, a.w.net.anchor_of(stops[1]).unwrap().1);
    assert_eq!(a.move_nodes(&both, 300.0, 0.0), 0, "{}", a.issues());
    let mut pis: Vec<f64> = a.edge_pis(e).chunks(EDGE_PI_N).flat_map(|p| [p[0], p[1], p[2]]).collect();
    pis[4] -= 20.0;
    assert_eq!(a.set_edge_pis(e, &pis), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let now = (spots(&a, l)[0], a.w.net.anchor_of(stops[1]).unwrap().1);
    assert!((now.0 .0 .0 - was.0 - 300.0).abs() < 2.0, "from {was:?} to {:?}", now.0 .0);
    assert!((now.0 .1 as f64 - now.1 - (900.0 - m)).abs() < 2.0, "{} past the station, was {}", now.0 .1 as f64 - now.1, 900.0 - m);

    // while built track waits to move, the planned track after it made tram track sets the line anew, with its waypoints as laid
    let (mut a, e, l, _) = line_over([true, true, false], &bend, end, None);
    put(&mut a, l, e, 0, 1000.0, 0.0);
    put(&mut a, l, e, 1, 1500.0, 1000.0);
    let (was, line) = (spots(&a, l), a.w.net.line_data(l).unwrap());
    assert_eq!(a.set_edge_pis(e, &dragged), 0, "{}", a.issues());
    // (the line's turnback cuts the planned track)
    let tail: Vec<u32> = (0..a.w.net.edge_count() as u32).filter(|&p| a.w.net.edge_ok(p) && !a.w.net.edge_built[p as usize] && !a.w.net.is_crossover_single(p)).collect();
    assert_eq!(a.set_edges_kind(&tail, TrackKind::Tram as i32 + 1, &[]), 0, "{}", a.issues());
    assert_ne!(a.w.net.line_data(l).unwrap(), line, "premise: the edit sets the line");
    assert_eq!(spots(&a, l), was);
    assert_eq!(a.discard_move_plan(), 0);
    assert_eq!(spots(&a, l), was);

    // round a sharp corner the nearest points come in the other order: two waypoints with a station, a planned branch or nothing between
    for between in ["station", "branch", ""] {
        let mid = (between == "station").then_some((915.0, 0.0));
        let (mut a, e, l, stops) = line_over([between == "branch"; 3],&[(300.0, 0.0), (1500.0, 0.0), (300.0, 1200.0)], (0.0, 1500.0), mid);
        put(&mut a, l, e, 0, 850.0, 0.0);
        put(&mut a, l, e, 0, 980.0, 0.0);
        if between == "branch" {
            assert_eq!(a.add_route(&ends([2.0, e as f64, 915.0, 0.0, 0.0], free(1500.0, 2500.0)), &[], 2, false), 0, "{}", a.issues());
        }
        let was = spots(&a, l);
        assert!(was[0].1 < was[1].1, "{was:?}");
        assert_eq!(a.set_edge_pis(e, &[300.0, 0.0, 0.0, 1500.0, -800.0, 0.0, 300.0, 1200.0, 0.0]), 0, "{between}: {}", a.issues());
        if between == "branch" {
            assert_eq!(a.construct_all(), 0, "{}", a.issues());
        }
        if between != "branch" {
            let [v, w] = [0, 1].map(|k| a.w.net.project(e, was[k].0 .0, was[k].0 .1).0);
            assert!(v > w + 50.0, "premise: nearest {v} and {w}");
        }
        let now = spots(&a, l);
        match between {
            "station" => {
                let m = a.w.net.anchor_of(stops[1]).unwrap().1 as f32;
                assert!(now[0].1 < m && m < now[1].1, "{now:?} about {m}");
            }
            // (built, the branch cuts the piece at its joint, so the waypoints are on two pieces)
            "branch" => assert_ne!(a.w.net.line_vias(l)[0].piece, a.w.net.line_vias(l)[1].piece, "{now:?}"),
            _ => assert_eq!(now[0].1, now[1].1, "both at the first one's place"),
        }
        assert!(!a.line_broken(l) && a.w.svc.lines[l as usize].ok, "{between}: {}", a.issues());
    }

    // a station and a branch's end come nearer each other than the room it keeps from each: halfway between them
    let (mut a, e, l, stops) = line_over([true; 3],&bend, end, Some((600.0, 0.0)));
    put(&mut a, l, e, 0, 800.0, 0.0);
    assert_eq!(a.add_route(&ends([2.0, e as f64, 915.0, 0.0, 0.0], free(2500.0, -1500.0)), &[], 2, false), 0, "{}", a.issues());
    let net = &a.w.net;
    let mut track = net.edge_data(e).unwrap();
    let mut joints = track.tracks.blueprint_nodes().to_vec();
    assert!(!joints.is_empty(), "premise: a planned branch off the piece");
    joints.iter_mut().for_each(|b| b.s = crate::track::lateral::q64(816.0));
    track.tracks.set_blueprint_nodes(joints);
    let mut m = net.station_data(stops[1]).unwrap();
    for crate::track::net::PlatformAt::On { along, .. } in m.at.all_mut() {
        *along = crate::track::net::Where::Mid(810.0);
    }
    let ops = [lay_piece(net, e, track), Op::Station { node: stops[1], data: Some(m) }];
    let fit = net.fit_line(&net.edge_line(e));
    let set = net.waypoints_stay(&ops, &[(e, &fit, (0.0, 0.0))]);
    let [Op::CarryLine { data: Some(d), .. }] = &set[..] else { panic!("one line set, not {}", set.len()) };
    assert_eq!(d.circuit.all_vias().map(|v| v.2.s).collect::<Vec<_>>(), [813.0]);

    // an edit that reshapes `e` and leaves the line no way back goes through, a waypoint carried along or not; a waypoint
    // moved on track the edit doesn't lay is an edit of the line, which must then run
    for (via, reshape) in [(false, true), (true, true), (true, false)] {
        let what = format!("waypoint {via}, reshape {reshape}");
        let (mut a, e, l, _) = line_over([false; 3], &bend, end, None);
        if via {
            put(&mut a, l, e, 1, 1500.0, 1000.0);
        }
        let Ok(r) = a.reshaped(e, &dragged) else { panic!("{what}: reshaped") };
        let net = &a.w.net;
        let fit = net.fit_line(&r.line);
        let carried = net.waypoints_stay(&[], &[(e, &fit, (0.0, 0.0))]);
        assert_eq!(carried.len(), via as usize, "{what}: premise: the line is carried with its waypoint");
        let mut tail = net.edge_data(e + 1).unwrap();
        for slot in 0..2 {
            tail.tracks.set_slot_way(slot, 1, net.right_hand);
        }
        let ops = reshape.then_some(r.op).into_iter().chain([lay_piece(net, e + 1, tail)]).chain(carried).collect();
        let refused = a.run(Op::Batch(ops)) != 0;
        assert_eq!(refused, !reshape, "{what}: {}", a.issues());
        assert!(refused || a.line_broken(l), "{what}: premise: no way back");
    }
}

/// T-8463: a waypoint on a track only new crossovers reach, every place for it refused: each place is priced over them
/// once in the click, and a kept price is the one a fresh search gives (`Bound::Check`).
fn a_refused_waypoint_prices_each_place_once() {
    use crate::track::net::{with_bound, Bound, Network};
    use test_util::{click_via, scenes};
    let [on, check] = [Bound::On, Bound::Check].map(|bound| {
        let scenes::Straight { mut a, stations } = scenes::straight(4, 7000.0, &[(1000.0, "West"), (3000.0, "Mid"), (5000.0, "East")]);
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        a.set_auto_crossovers(true);
        assert_eq!(a.set_line_with_trains(0, &stations, 4, 2, 0, 0, 0, "L".into()), 0, "{}", a.issues());
        a.settle_owed();
        Network::take_search_counts();
        stop_places::REFUSE_PLACES.set(usize::MAX);
        let code = with_bound(bound, || click_via(&mut a, 0, 2, 3500.0, None));
        stop_places::REFUSE_PLACES.set(0);
        let proposals = Network::take_search_counts().2;
        assert_eq!(code, 0, "{}", a.issues());
        assert!(a.line_broken(0));
        // Two hops and two runs make four places.
        if bound == Bound::On {
            assert!((1..=4).contains(&proposals), "{proposals} crossover searches for 4 places");
        }
        a.w.net.line_data(0).unwrap()
    });
    assert_eq!(on, check);
}

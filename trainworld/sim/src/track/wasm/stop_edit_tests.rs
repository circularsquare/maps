use super::*;
use crate::track::tests::{edge, node, single, station, world};
use crate::track::wasm::test_util::api_bare as api;

#[test]
fn t7198_list_edits_keep_the_line_broken() {
    use crate::track::wasm::test_util::{ends, free, meta_phases, scenes};

    let mut s = scenes::double_line();
    assert_eq!(s.a.add_route(&ends(free(0.0, 1000.0), free(1500.0, 1000.0)), &[], 2, false), 0);
    for (x, name) in [(300.0, "IsoA"), (1200.0, "IsoB")] {
        let e = scenes::piece_near(&s.a, x, 1000.0);
        assert_eq!(s.a.add_station_as(3, e, x, 1000.0, 120, name.into(), scenes::TEMPLATE_SIDE, 2, x, 1000.0), 0);
    }
    s.a.construct_all();
    let check_phases = |a: &mut TrackApi| {
        assert_eq!(meta_phases(&a.profile_meta()) * 4, a.phases().len());
    };
    s.a.set_answer_first(true);
    check_phases(&mut s.a);
    let order = [s.west, s.mid, s.east, scenes::station_named(&s.a, "IsoA")];
    assert_eq!(s.a.set_stops(s.line, &order), 0, "{}", s.a.issues());
    assert_eq!(s.a.w.net.line_stops(s.line), &order);
    assert!(s.a.line_broken(s.line) && s.a.w.net.line_path(s.line).is_empty());
    assert!(s.a.owes());
    check_phases(&mut s.a);
    assert!(s.a.settle_owed());
    check_phases(&mut s.a);
    assert_eq!(s.a.undo(), 0);
    check_phases(&mut s.a);
    assert_eq!(s.a.w.net.line_stops(s.line), &order[..3]);
    assert!(!s.a.line_broken(s.line) && !s.a.w.net.line_path(s.line).is_empty());

    let mut s = scenes::single_loop();
    let e = scenes::piece_near(&s.a, 1000.0, 0.0);
    assert_eq!(s.a.set_edges_oneway(&[e], &[1]), 0, "{}", s.a.issues());
    assert_ne!(s.a.set_stops(s.line, &[s.west, s.east]), 0);
    assert_eq!(s.a.issue_kinds(), "OneWayReach");
    assert_eq!(s.a.w.net.line_stops(s.line), &[s.west, s.loop_station, s.east]);
}

#[test]
fn t7165_removal_keeps_two_platforms_of_one_station() {
    use crate::track::ring::{cut, ring as ring_of};
    use crate::track::runs::{drop_stops_where, reclose_exact_loop, Pin, RunStop, Runs};
    // (an open line's way out and back is a ring, which the line takes its stops off)
    let drop_b = |runs: &mut Runs| {
        let Some(ring) = ring_of(&crate::track::net::Circuit::new(runs.clone())) else { return drop_stops_where(runs, true, |_, _, s| s.node != 2) };
        let edit = ring.without(true, |i| ring.stops[i].node != 2);
        *runs = cut(&edit.stops, edit.ends).0;
        edit.stops.len() < ring.stops.len()
    };
    let a= RunStop::pinned(1, 0, Some(0));
    let b = RunStop::pinned(2, 0, Some(0));
    let c = RunStop::pinned(3, 1, Some(0));
    let other = RunStop::pinned(1, 0, Some(1));
    for (next, expected) in [(other, vec![a, other, c]), (a, vec![a, c])] {
        let mut runs = [vec![a, b, next, c], vec![]];
        assert!(drop_b(&mut runs));
        assert_eq!(runs[0], expected);
    }
    for leave in [RunStop { side: 1, ..a }, other] {
        let mut ring = [vec![leave, b, a], vec![]];
        assert!(drop_b(&mut ring));
        assert_eq!(ring[0], [a]);
    }
    let mut ring = [vec![a, other, b, c], vec![]];
    reclose_exact_loop(&mut ring[0], true);
    let leave = ring[0][0];
    assert!(drop_b(&mut ring));
    assert_eq!(ring[0], [leave, other, c, a]);

    for pin in [Pin::Any, Pin::Auto] {
        let open = RunStop { pin, ..RunStop::auto(a.node) };
        let mut single = [vec![open, b, a, c], vec![]];
        assert!(drop_b(&mut single));
        assert_eq!(single[0], [a, c]);

        let mut shared = [vec![RunStop::auto(a.node), a, b, c], vec![c, open]];
        assert!(drop_b(&mut shared));
        assert_eq!(shared[0], [RunStop { pin: Pin::Auto, ..a }, c]);
        assert_eq!(shared[1].last(), Some(&a));
    }

    // An end taken off passes to the one-way stop past the stop before it, which keeps both its ways (T-7993).
    let d = RunStop { one: true, ..RunStop::auto(4) };
    let nodes = |runs: &Runs| runs.each_ref().map(|run| run.iter().map(|s| s.node).collect::<Vec<_>>());
    let mut last = [vec![c, a, b], vec![b, d, a, c]];
    assert!(drop_b(&mut last));
    assert_eq!(nodes(&last), [vec![3, 1, 4], vec![4, 1, 3]]);
    let mut first = [vec![b, d, a, c], vec![c, a, b]];
    assert!(drop_b(&mut first));
    assert_eq!(nodes(&first), [vec![4, 1, 3], vec![3, 1, 4]]);
    // (never to one past the line's other end)
    let run = |nodes: &[u32]| nodes.iter().map(|&n| RunStop::auto(n)).collect::<Vec<_>>();
    let mut twice = [run(&[1, 3, 4, 5, 4, 2]), run(&[2, 1])];
    assert!(drop_b(&mut twice));
    assert_eq!(nodes(&twice), [vec![1, 3, 4, 5, 4], vec![4, 1]]);
}

#[test]
fn undo_express_stop_drop_restores_every_lines_departures() {
    let (w, _, _, express) = crate::track::overtake::tests::shinkansen();
    let mut a = api();
    a.w = w;
    let departures = |w: &TrackWorld| {
        let n = &w.net;
        (0..n.line_count() as u32)
            .map(|l| [n.line_phase_of(l), n.line_split_of(l), n.line_phase_rest_of(l), n.line_split_rest_of(l)])
            .collect::<Vec<_>>()
    };
    let before = departures(&a.w);
    assert_eq!(a.drop_stop(express, 1), 0, "{}", a.issues());
    assert_eq!(a.undo(), 0, "{}", a.issues());
    assert_eq!(departures(&a.w), before);

    assert!(!a.w.net.rest_solved);
    assert_eq!(a.set_line_weekend_share(express, 50), 0, "{}", a.issues());
    assert!(a.w.net.rest_solved && !a.w.net.line_phase_rest.is_empty());
    assert_eq!(a.undo(), 0, "{}", a.issues());
    assert!(!a.w.net.rest_solved);
    assert!(a.w.net.line_phase_rest.is_empty() && a.w.net.line_split_rest.is_empty());
    assert_eq!(departures(&a.w), before);
}

/// T-1674: S0 - S1 - T - J - M along x, and a branch J - B1 - B2 - B3 leaving J towards M (from T
/// a train may take either; from M to the branch it has to turn back).
fn y_fixture() -> (TrackWorld, [u32; 8]) {
    let mut w = world();
    let s0 = node(&mut w, -6000.0, 0.0, 0);
    let s1 = node(&mut w, -3000.0, 0.0, 0);
    let t = node(&mut w, 0.0, 0.0, 0);
    let j = node(&mut w, 3000.0, 0.0, 0);
    let m = node(&mut w, 6000.0, 0.0, 0);
    let b1 = node(&mut w, 5000.0, 1500.0, 0);
    let b2 = node(&mut w, 6600.0, 3000.0, 0);
    let b3 = node(&mut w, 8200.0, 4500.0, 0);
    single(&mut w, s0, s1, &[], 0).unwrap();
    single(&mut w, s1, t, &[], 0).unwrap();
    single(&mut w, t, j, &[], 0).unwrap();
    single(&mut w, j, m, &[], 0).unwrap();
    edge(&mut w, j, b1, &[(3400.0, 0.0)], 0).unwrap();
    edge(&mut w, b1, b2, &[], 0).unwrap();
    single(&mut w, b2, b3, &[], 0).unwrap();
    for n in [s0, s1, t, m, b1, b2, b3] {
        station(&mut w, n, 200);
    }
    (w, [s0, s1, t, j, m, b1, b2, b3])
}

/// Adding a stop to a line with a one-way stop on a loop off its main track, which the other way doesn't go by: every
/// place's floor is under its price (`choose_slots` checks it), and leaving places out by it changes no pick.
#[test]
fn t7618_a_bound_drops_no_winner() {
    use crate::track::net::{with_bound, Bound, NewStop};
    use crate::track::wasm::test_util::scenes;
    let click = |mode| {
        let scenes::Straight { mut a, stations } = scenes::straight(2, 8000.0, &[(500.0, "A"), (6300.0, "Q"), (7500.0, "C")]);
        let [st_a, q, c] = stations[..] else { unreachable!() };
        let main = |a: &TrackApi, x: f64| [2.0, scenes::piece_near(a, x, 0.0) as f64, x, 0.0, 0.0];
        let ends = [main(&a, 1500.0), main(&a, 5500.0)].concat();
        assert_eq!(a.add_route(&ends, &[2600.0, 700.0, 0.0, 0.0, 4400.0, 700.0, 0.0, 0.0], 2, false), 0, "{}", a.issues());
        let e = scenes::piece_near(&a, 3500.0, 700.0);
        assert_eq!(a.add_station(3, e, 3500.0, 700.0, 120, "P".into()), 0, "{}", a.issues());
        let p = scenes::station_named(&a, "P");
        let l = a.new_line_id();
        assert_eq!(a.set_line_with_trains(l, &[st_a, c], 6, 4, 2, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
        assert_eq!(a.one_way_stop(l, p), 0, "{}", a.issues());
        assert_eq!(a.line_one_stops(l), [p]);
        with_bound(mode, || assert_eq!(a.toggle_stop(l, q), 0, "{}", a.issues()));
        assert!(!a.line_broken(l) && a.line_one_stops(l) == [p]);
        a.w.net.line_runs(l).clone()
    };
    let [on, off, checked] = [Bound::On, Bound::Off, Bound::Check].map(click);
    assert_eq!(on, off);
    assert_eq!(on, checked);

    // The quickest place for D needs a crossover. With Auto-build off it goes in where trains get to it on existing track.
    use crate::track::wasm::crossovers::detour::detour_tests::{add_west_feeder_station, trunk_with_detour_loop};
    let detour_scene = || {
        let (mut a, _, b) = trunk_with_detour_loop(2000.0, 400.0, 3600.0, 1000.0, 0);
        let w = add_west_feeder_station(&mut a);
        let e = scenes::piece_near(&a, 3000.0, -400.0);
        assert_eq!(a.add_station_as(3, e, 3000.0, -400.0, 120, "D".into(), scenes::TEMPLATE_SINGLE, 1, 3000.0, -400.0), 0, "{}", a.issues());
        let d = scenes::station_named(&a, "D");
        assert_eq!(a.set_line_with_trains(1, &[w, b], 2, 2, 2, 30.0, 60.0, 4, 0, "L".into()), 0, "{}", a.issues());
        (a, d)
    };
    let click = |mode, auto: bool| {
        let (mut a, d) = detour_scene();
        a.set_auto_crossovers(auto);
        let code = with_bound(mode, || a.toggle_stop(1, d));
        assert!(code == 0 && !a.line_broken(1), "Auto-build {auto}: {}", a.issues());
        a.w.net.line_stops(1).iter().map(|&n| a.w.net.station_name(n)).collect::<Vec<_>>().join(" ")
    };
    assert_eq!(click(Bound::Check, true), "W D B", "premise: the quickest place");
    assert_eq!([Bound::On, Bound::Off, Bound::Check].map(|mode| click(mode, false)), ["W B D"; 3]);
    {
        let (a, d) = detour_scene();
        let net = &a.w.net;
        let d0 = net.line_data(1).unwrap();
        let cx = crate::track::complexes::ComplexesOnce::new();
        let places = stop_places::StopPlaces::new(net, 1, &d0, d, &cx);
        let won = places.choose(&[], true).unwrap().0;
        let line = places.line(won).unwrap().clone();
        let count = |cands: &[LineData]| {
            Network::take_search_counts();
            let picked = with_bound(Bound::On, || super::slot_price::choose_runs(net, 1, &d0, cands, true, &[], false));
            (picked, Network::take_search_counts().2)
        };
        let (p1, n1) = count(std::slice::from_ref(&line));
        let (p2, n2) = count(&[line.clone(), line]);
        assert!(n1 > 0, "premise: the place needs a crossover proposal");
        assert_eq!((p1, p2, n2), (Some(0), Some(0), n1));
    }

    // A stop whose platform serves one direction, with every kind of place it can have.
    let same_pick = |s: &mut OneWayStop, tag: &str| {
        let pick = |mode| with_bound(mode, || {
            assert_eq!(s.a.toggle_stop(s.line, s.stop), 0, "{tag}: {}", s.a.issues());
            let runs = s.a.w.net.line_runs(s.line).clone();
            assert_eq!(s.a.undo(), 0, "{tag}");
            runs
        });
        let [on, off, checked] = [Bound::On, Bound::Off, Bound::Check].map(pick);
        assert_eq!(on, off, "{tag}");
        assert_eq!(on, checked, "{tag}");
    };
    // The runs the platform button gives: both runs stop at the new end, or one run stops there and the other passes.
    let (end, passed, legs, one_leg) = (["A B C D E", "E D C B A"], ["A B", "B E A"], ["T B C D S", "S D C B T"], ["T B C S D", "D C B T"]);
    type Scene = (&'static str, fn(bool) -> OneWayStop, [[&'static str; 2]; 3]);
    for right_hand in [true, false] {
        let scenes: [Scene; 6] = [
            ("a platform for each direction", |rh| pair_past_the_end(rh, 2, true, false), [end; 3]),
            ("one direction only", |rh| pair_past_the_end(rh, 2, false, false), [end; 3]),
            ("four tracks", |rh| pair_past_the_end(rh, 4, true, false), [end; 3]),
            ("another platform not built yet", |rh| pair_past_the_end(rh, 2, true, true), [end; 3]),
            ("one-way legs", legs_past_the_end, if right_hand { [one_leg, legs, legs] } else { [legs, one_leg, legs] }),
            ("only the way back passes it", bypassed_pair, [passed; 3]),
        ];
        for (tag, scene, buttons) in scenes {
            let mut s = scene(right_hand);
            let tag = format!("{tag}, right hand {right_hand}");
            let net = &s.a.w.net;
            let d = net.line_data(s.line).unwrap();
            let cx = crate::track::complexes::ComplexesOnce::new();
            let places = stop_places::StopPlaces::new(net, s.line, &d, s.stop, &cx);
            let (won, ..) = with_bound(Bound::On, || places.choose(&[], true)).unwrap();
            let filled: Vec<usize> = (0..places.orders.len()).filter(|&i| places.filled[i].get().is_some()).collect();
            let is_end = |i: usize| [places.orders[i].first(), places.orders[i].last()].contains(&Some(&s.stop));
            if tag.starts_with("one-way legs") {
                assert!(filled.contains(&won), "{tag}: won {won} not in filled {filled:?}");
            }
            for (i, floor) in places.floors().unwrap().into_iter().enumerate().filter(|&(i, _)| !is_end(i)) {
                let without = net.order_floor(s.line, &places.orders[i], |_| true, &NewStop { station: s.stop, ways: vec![[None; 2]] }).unwrap();
                assert!(if tag.starts_with("four") { floor == without } else { floor > without + 1.0 }, "{tag}: place {i}, {floor} over {without}");
                if let Some((_, cost, ..)) = super::slot_price::choose_runs_in(net, s.line, &d, std::slice::from_ref(places.line(i).unwrap()), true, None) {
                    assert!(floor <= cost.cost.secs + 0.001, "{tag}: place {i}, {floor} over its price {cost:?}");
                }
            }
            for (side, want) in buttons.iter().enumerate() {
                assert_eq!(s.a.platform_stop(s.line, s.stop, side as u32, 255), 0, "{tag}: {}", s.a.issues());
                let net = &s.a.w.net;
                let runs = net.line_runs(s.line).each_ref().map(|r| r.iter().map(|x| net.station_name(x.node)).collect::<Vec<_>>().join(" "));
                assert_eq!(runs, *want, "{tag}: side {side}");
                assert_eq!(s.a.undo(), 0, "{tag}");
            }
            same_pick(&mut s, &tag);
            assert_eq!(s.a.set_line_exact(s.line, true), 0, "{tag}: {}", s.a.issues());
            same_pick(&mut s, &format!("{tag}, exact"));
        }

        // t3348's line (one-way legs, both passed) and R44's line with linked M not passed.
        let passed_legs = || {
            let (mut a, p, q, n, s) = super::perdir_tests::split_world(right_hand, 2);
            assert_eq!(a.link_stations(n, s), 0, "{}", a.issues());
            one_way_line(a, &[p, q], n)
        };
        let unpassed_m = || {
            use crate::track::wasm::test_util::{at_node, ends, free, node_near, scenes};
            let mut u = scenes::double_line();
            if !right_hand { let _ = u.a.flip_right_hand(); }
            let east_y = if right_hand { -10.0 } else { 10.0 };
            let e_edge = scenes::piece_near(&u.a, 900.0, 0.0);
            u.a.set_station_one(&[900.0, east_y]);
            assert_eq!(u.a.add_station(2, e_edge, 900.0, 0.0, 60, "E".into()), 0, "{}", u.a.issues());
            u.a.set_station_one(&[]);
            let ue = scenes::station_named(&u.a, "E");
            assert_eq!(u.a.add_route(&ends(free(750.0, 80.0), free(1050.0, 80.0)), &[], 2, false), 0, "{}", u.a.issues());
            let (jw, je) = (node_near(&u.a, 750.0, 80.0), node_near(&u.a, 1050.0, 80.0));
            let ew = scenes::piece_near(&u.a, 500.0, 0.0);
            assert_eq!(u.a.add_route(&ends([2.0, ew as f64, 500.0, 0.0, 0.0], at_node(&u.a, jw)), &[], 2, false), 0, "{}", u.a.issues());
            let ee = scenes::piece_near(&u.a, 1300.0, 0.0);
            assert_eq!(u.a.add_route(&ends(at_node(&u.a, je), [2.0, ee as f64, 1300.0, 0.0, 0.0]), &[], 2, false), 0, "{}", u.a.issues());
            let m_edge = scenes::piece_near(&u.a, 900.0, 80.0);
            assert_eq!(u.a.add_station(2, m_edge, 900.0, 80.0, 60, "M".into()), 0, "{}", u.a.issues());
            let um = scenes::station_named(&u.a, "M");
            assert_eq!(u.a.link_stations(ue, um), 0, "{}", u.a.issues());
            assert_eq!(u.a.construct_all(), 0, "{}", u.a.issues());
            one_way_line(u.a, &[u.west, u.east], ue)
        };
        for (tag, mut s) in [("t3348 passed legs", passed_legs()), ("R44 unpassed M", unpassed_m())] {
            let tag = format!("{tag}, right hand {right_hand}");
            let net = &s.a.w.net;
            let d = net.line_data(s.line).unwrap();
            let cx = crate::track::complexes::ComplexesOnce::new();
            let places = stop_places::StopPlaces::new(net, s.line, &d, s.stop, &cx);
            let (won, ..) = with_bound(Bound::On, || places.choose(&[], true)).unwrap();
            let filled: Vec<usize> = (0..places.orders.len()).filter(|&i| places.filled[i].get().is_some()).collect();
            assert!(filled.contains(&won), "{tag}: won {won} not in filled {filled:?}");
            same_pick(&mut s, &tag);
            assert_eq!(s.a.set_line_exact(s.line, true), 0, "{tag}: {}", s.a.issues());
            same_pick(&mut s, &format!("{tag}, exact"));
        }
    }

    let ring = |one_way: bool| {
        let scenes::DoubleRing { a, st_a, st_b, st_c, st_d } = scenes::double_ring();
        let mut s = one_way_line(a, &[st_a, st_b, st_d, st_a], st_c);
        assert_eq!(s.a.set_line_one_way(s.line, one_way), 0, "{}", s.a.issues());
        s
    };
    let balloon = || {
        let (scenes::TeardropTail { mut a, .. }, line) = super::balloon_tests::end_loop();
        let e = scenes::piece_near(&a, 3400.0, 0.0);
        assert_eq!(a.add_station_as(3, e, 3400.0, 0.0, 120, "X".into(), scenes::TEMPLATE_SIDE, 2, 3400.0, 0.0), 0, "{}", a.issues());
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        let stop = scenes::station_named(&a, "X");
        OneWayStop { a, line, stop }
    };
    // The lap starts and ends at a platform of another station than the one its first stop is listed as.
    let moved_ring = || {
        let build = || {
            let scenes::DoubleRing { mut a, st_b, st_c, st_d, .. } = scenes::double_ring();
            // (trains come to P2 right before P: where they pass it elsewhere, a click adds it as a stop)
            let [first, beside] = [(-50.0, "P"), (-300.0, "P2")].map(|(x, name)| one_track_station(&mut a, x, 1500.0, true, name));
            assert_eq!(a.link_stations(first, beside), 0, "{}", a.issues());
            assert_eq!(a.construct_all(), 0, "{}", a.issues());
            let mut s = one_way_line(a, &[first, st_b, st_d, first], st_c);
            assert_eq!(s.a.set_line_one_way(s.line, true), 0, "{}", s.a.issues());
            (s, first, beside, st_b, st_d)
        };
        let listed = |s: &OneWayStop| s.a.w.net.line_runs(s.line)[0].iter().map(|x| (x.node, x.serves)).collect::<Vec<_>>();
        // Copy 1: clicking P2 adds P2 as its own stop right before P.
        let (mut clicked, first, beside, st_b, st_d) = build();
        let side = clicked.a.w.net.line_runs(clicked.line)[0].last().unwrap().side;
        assert_eq!(clicked.a.platform_stop(clicked.line, beside, side as u32, 255), 0, "{}", clicked.a.issues());
        assert_eq!(listed(&clicked), [(first, first), (st_b, st_b), (st_d, st_d), (beside, beside), (first, first)]);
        // Copy 2 (older-save shape): P2 stored as stand-in for P at both ends of run 0, passed to the floor checks.
        let (mut s, first, beside, st_b, st_d) = build();
        let mut d = s.a.w.net.line_data(s.line).unwrap();
        let side = d.circuit.runs()[0].last().unwrap().side;
        let end_stop = crate::track::runs::RunStop { serves: first, ..crate::track::runs::RunStop::pinned(beside, side, None) };
        let last = d.circuit.runs()[0].len() - 1;
        d.circuit.restand(|runs| for i in [0, last] {
            runs[0][i] = end_stop;
        });
        assert!(crate::track::net::CycleInput::on_track(&s.a.w.net, s.line, &mut d, crate::track::net::View::Planned), "route moved_ring stand-in");
        s.a.w.apply(crate::track::world::Op::Line { id: s.line, data: Some(d) }).unwrap();
        s.a.settle_owed();
        assert_eq!(listed(&s), [(beside, first), (st_b, st_b), (st_d, st_d), (beside, first)]);
        s
    };
    for (tag, mut s) in [("ring both ways", ring(false)), ("ring one way", ring(true)), ("ring with its first stop moved", moved_ring()), ("balloon", balloon())] {
        let net = &s.a.w.net;
        let d = net.line_data(s.line).unwrap();
        let cx = crate::track::complexes::ComplexesOnce::new();
        let places = stop_places::StopPlaces::new(net, s.line, &d, s.stop, &cx);
        assert_eq!(places.floors(), None, "{tag}: floors come from the runs");
        let from = net.edit_from(s.line);
        for i in 0..places.orders.len() {
            let floor = super::slot_price::Placed::new(net, s.line, places.line(i).unwrap(), &from).unwrap().floor(net, s.line, &from);
            let price = super::slot_price::choose_runs_in(net, s.line, &d, std::slice::from_ref(places.line(i).unwrap()), true, None).map(|c| c.1.cost.secs);
            assert!(floor > 0.0 && price.is_none_or(|p| floor <= p + 0.001), "{tag}: place {i}, floor {floor}, price {price:?}");
        }
        same_pick(&mut s, tag);
    }

    // Where trains can't get between a station and the line's stops, no place for it is priced (T-7777).
    use crate::track::wasm::test_util::{at_node, ends, free, node_near};
    // A single-track branch off a double line to a track end, one way (1 away from the line, 2 to it) or both (3), then
    // the same track not joined to the line. With `pair`, the station is one with Q, on a branch of its own the other way:
    // trains get into P and out of Q, but none does both. With `mid`, the line has a stop for one direction between its ends,
    // so filling a place in would search for a route, and P is on track for both ways past the branch.
    for (way, joined, pair, mid, cut_off) in [
        (1, true, false, false, true), (2, true, false, false, true), (3, true, false, false, false), (3, false, false, false, true),
        (1, true, false, true, true), (1, true, true, false, true), (3, true, true, false, false),
    ] {
        let tag = format!("way {way}, joined {joined}, pair {pair}, mid {mid}");
        let scenes::Straight { mut a, mut stations } = scenes::straight(2, 8000.0, &[(500.0, "A"), (7500.0, "B")]);
        let from = if joined { [2.0, scenes::piece_near(&a, 1500.0, 0.0) as f64, 1500.0, 0.0, 0.0] } else { free(1500.0, 300.0) };
        a.set_route_ways(&[way]);
        let to = if mid { 3500.0 } else { 5500.0 };
        assert_eq!(a.add_route(&ends(from, free(to, 700.0)), &[2600.0, 700.0, 0.0, 0.0], 1, false), 0, "{tag}: {}", a.issues());
        if mid {
            a.set_route_ways(&[3]);
            let on = at_node(&a, node_near(&a, to, 700.0));
            assert_eq!(a.add_route(&ends(on, free(5500.0, 700.0)), &[], 1, false), 0, "{tag}: {}", a.issues());
        }
        a.set_route_ways(&[]);
        let e = scenes::piece_near(&a, 4500.0, 700.0);
        assert_eq!(a.add_station(3, e, 4500.0, 700.0, 120, "P".into()), 0, "{tag}: {}", a.issues());
        let p = scenes::station_named(&a, "P");
        if pair {
            let from = [2.0, scenes::piece_near(&a, 7000.0, 0.0) as f64, 7000.0, 0.0, 0.0];
            a.set_route_ways(&[if way == 1 { 2 } else { way }]);
            assert_eq!(a.add_route(&ends(from, free(3000.0, 900.0)), &[5900.0, 900.0, 0.0, 0.0], 1, false), 0, "{tag}: {}", a.issues());
            a.set_route_ways(&[]);
            let e = scenes::piece_near(&a, 4500.0, 900.0);
            assert_eq!(a.add_station(3, e, 4500.0, 900.0, 120, "Q".into()), 0, "{tag}: {}", a.issues());
            let q = scenes::station_named(&a, "Q");
            assert_eq!(a.link_stations(p, q), 0, "{tag}: {}", a.issues());
        }
        if mid {
            let m = one_track_station(&mut a, 4000.0, 0.0, true, "M");
            assert!(a.w.net.way_limited(m) && !a.w.net.way_limited(p), "premise, {tag}");
            stations.insert(1, m);
        }
        assert_eq!(a.construct_all(), 0, "{tag}: {}", a.issues());
        let mut s = one_way_line(a, &stations, p);
        let net = &s.a.w.net;
        let d = net.line_data(s.line).unwrap();
        assert_eq!(net.joined(p, d.stops[0]), joined, "premise, {tag}");
        let cx = crate::track::complexes::ComplexesOnce::new();
        let places = stop_places::StopPlaces::new(net, s.line, &d, p, &cx);
        assert_eq!(with_bound(Bound::On, || places.choose(&[], true)).is_none(), cut_off, "{tag}");
        assert_eq!(places.filled.iter().all(|f| f.get().is_none()), cut_off, "{tag}: places priced");
        if mid {
            Network::take_search_counts();
            assert!(with_bound(Bound::On, || places.all()).is_some());
            let (settled, _, proposals, _) = Network::take_search_counts();
            assert_eq!((settled, proposals), (0, 0), "{tag}: a route searched");
            for side in 0..2 {
                Network::take_search_counts();
                assert!(with_bound(Bound::On, || s.a.plan_click(s.line, p, side, 255, &[])).is_ok(), "{tag}: side {side}");
                let (settled, _, proposals, _) = Network::take_search_counts();
                assert_eq!((settled, proposals), (0, 0), "{tag}: side {side}: a route searched");
                assert!(with_bound(Bound::Check, || s.a.plan_click(s.line, p, side, 255, &[])).is_ok(), "{tag}: side {side}");
            }
        }
        s.a.toggle_stop(s.line, p);
        let runs = !s.a.line_broken(s.line) && s.a.w.net.line_stops(s.line).contains(&p);
        assert_eq!(runs, !cut_off, "{tag}: {}", s.a.issues());
        if !joined {
            assert_eq!(s.a.undo(), 0, "{tag}");
            for side in 0..2 {
                click_out_of_reach(&mut s, side, ["A B", "B P A"], &tag);
            }
        }
    }
    // A line back and forth on a double line that goes on past both its ends: trains turn at the other stops.
    let scenes::Straight { a, stations } = scenes::straight(2, 8000.0, &[(1500.0, "A"), (4000.0, "M"), (6500.0, "B")]);
    let s = one_way_line(a, &[stations[0], stations[2]], stations[1]);
    let net = &s.a.w.net;
    let any = crate::track::net::Candidates::default();
    assert!(!net.cut_off(&net.line_data(s.line).unwrap(), &crate::track::runs::RunStop::auto(s.stop), Some(&any)), "between two ends");
    // A line's last stop taken off and put back, the one before it on one leg of a one-way pair; then with the return run
    // starting at the other leg, as only a stored line may.
    let (mut a, p, q, n, other) = super::perdir_tests::split_world(true, 2);
    assert_eq!(a.link_stations(n, other), 0, "{}", a.issues());
    let mut s = one_way_line(a, &[p, n, q], q);
    assert_eq!(s.a.toggle_stop(s.line, q), 0, "{}", s.a.issues());
    let net = &s.a.w.net;
    let mut d = net.line_data(s.line).unwrap();
    let cx = crate::track::complexes::ComplexesOnce::new();
    for apart in [false, true] {
        if apart {
            let end = d.circuit.runs()[1][0];
            d.circuit.restand(|runs| runs[1][0] = crate::track::runs::RunStop { serves: end.serves, ..crate::track::runs::RunStop::auto(if end.node == n { other } else { n }) });
        }
        assert_eq!(d.circuit.runs()[0].last().unwrap().node != d.circuit.runs()[1][0].node, apart, "premise");
        let places = stop_places::StopPlaces::new(net, s.line, &d, q, &cx);
        assert!(with_bound(Bound::Check, || places.choose(&[], true)).is_some(), "an end put back, ends apart {apart}");
    }
    same_pick(&mut s, "an end put back");
    assert_eq!(s.a.toggle_stop(s.line, q), 0, "{}", s.a.issues());
    assert!(!s.a.line_broken(s.line), "an end put back");
    // A platform on one track, near the end of the line, which trains only get to by crossing in behind it.
    for east in [true, false] {
        let scenes::Straight { mut a, stations } = scenes::straight(2, 8000.0, &[(3500.0, "A"), (4500.0, "B")]);
        let e = one_track_station(&mut a, if east { 150.0 } else { 7850.0 }, 0.0, east, "E");
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        let mut s = one_way_line(a, &stations, e);
        let net = &s.a.w.net;
        let d = net.line_data(s.line).unwrap();
        // (as trains come: westbound to the platform for eastbound ones)
        let side = u8::from(east);
        let over = [None, Some(&any)].map(|with| net.cut_off(&d, &crate::track::runs::RunStop::pinned(e, side, None), with));
        assert_eq!(over, [true, false], "platform for trains going east: {east}");
        assert_eq!(s.a.platform_stop(s.line, e, side as u32, 255), 0, "{}", s.a.issues());
        assert!(!s.a.line_broken(s.line), "platform for trains going east: {east}");
    }
    // The same for a platform trains don't come in to, of a station they do get to: on a one-way track, against its way.
    for way in [1, 2] {
        let scenes::Straight { mut a, stations } = scenes::straight(2, 8000.0, &[(500.0, "A"), (7500.0, "B")]);
        let main = |a: &TrackApi, x: f64| [2.0, scenes::piece_near(a, x, 0.0) as f64, x, 0.0, 0.0];
        let at = [main(&a, 1500.0), main(&a, 6500.0)].concat();
        a.set_route_ways(&[way]);
        assert_eq!(a.add_route(&at, &[2600.0, 700.0, 0.0, 0.0, 5400.0, 700.0, 0.0, 0.0], 1, false), 0, "way {way}: {}", a.issues());
        a.set_route_ways(&[]);
        let e = scenes::piece_near(&a, 4000.0, 700.0);
        assert_eq!(a.add_station(3, e, 4000.0, 700.0, 120, "P".into()), 0, "way {way}: {}", a.issues());
        assert_eq!(a.construct_all(), 0, "way {way}: {}", a.issues());
        let p = scenes::station_named(&a, "P");
        let mut s = one_way_line(a, &stations, p);
        let served = u32::from(way == 2);
        assert_eq!(s.a.platform_stop(s.line, p, served, 255), 0, "way {way}: {}", s.a.issues());
        assert!(!s.a.line_broken(s.line), "way {way}");
        assert_eq!(s.a.undo(), 0, "way {way}");
        click_out_of_reach(&mut s, 1 - served, ["A P B", "B A"], &format!("way {way}"));
    }
}

/// Clicks a platform trains can't come to: no place is priced, and the stop goes in where it is nearest, with no route.
fn click_out_of_reach(s: &mut OneWayStop, side: u32, want: [&str; 2], tag: &str) {
    use crate::track::net::{with_bound, Bound};
    Network::take_search_counts();
    assert!(with_bound(Bound::On, || s.a.plan_click(s.line, s.stop, side as u8, 255, &[])).is_ok(), "{tag}: side {side}");
    let (settled, _, proposals, _) = Network::take_search_counts();
    assert_eq!((settled, proposals), (0, 0), "{tag}: side {side}: a route searched");
    assert_eq!(s.a.platform_stop(s.line, s.stop, side, 255), 0, "{tag}: side {side}: {}", s.a.issues());
    let net = &s.a.w.net;
    let runs = net.line_runs(s.line).each_ref().map(|r| r.iter().map(|x| net.station_name(x.node)).collect::<Vec<_>>().join(" "));
    assert_eq!(runs, want, "{tag}: side {side}");
    assert!(s.a.line_broken(s.line), "{tag}: side {side}");
    assert_eq!(s.a.undo(), 0, "{tag}: side {side}");
}

/// A line, and a station off it, in most scenes one whose platform serves one direction.
struct OneWayStop {
    a: TrackApi,
    line: u32,
    stop: u32,
}

fn one_way_line(mut a: TrackApi, stops: &[u32], stop: u32) -> OneWayStop {
    let line = a.new_line_id();
    assert_eq!(a.set_line_with_trains(line, stops, 6, 4, 2, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
    a.settle_owed();
    OneWayStop { a, line, stop }
}

/// A station on one track alone, the one trains take east (`east`) or west.
fn one_track_station(a: &mut TrackApi, x: f64, y: f64, east: bool, name: &str) -> u32 {
    use crate::track::wasm::test_util::scenes;
    let e = scenes::piece_near(a, x, y);
    let south = east == a.w.net.right_hand;
    let tracks = a.w.net.edge_tracks[e as usize] as f64;
    let py = y + if south { -2.0 } else { 2.0 } * (tracks - 1.0) * a.w.net.k_at(y);
    assert_eq!(a.add_station_as(3, e, x, y, 120, name.into(), scenes::TEMPLATE_SINGLE, 1, x, py), 0, "{}", a.issues());
    scenes::station_named(a, name)
}

/// A line A, B, C, D, and past its end E, a platform for one direction, and W beside it for the other (`partner`).
fn pair_past_the_end(right_hand: bool, tracks: u8, partner: bool, unbuilt: bool) -> OneWayStop {
    use crate::track::wasm::test_util::{api_rich_side, scenes};
    let at = [(500.0, "A"), (1500.0, "B"), (2500.0, "C"), (3500.0, "D")];
    let scenes::Straight { mut a, stations } = scenes::straight_on(api_rich_side(right_hand), tracks, 9000.0, &at);
    let e = one_track_station(&mut a, 6500.0, 0.0, true, "E");
    if partner {
        let w = one_track_station(&mut a, 6750.0, 0.0, false, "W");
        assert_eq!(a.link_stations(e, w), 0, "{}", a.issues());
    }
    if unbuilt {
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        let (piece, _) = a.w.net.anchor_of(e).unwrap();
        let y = if right_hand { 8.0 } else { -8.0 } * a.w.net.k_at(0.0);
        assert_eq!(a.add_station_as(3, piece, 6500.0, 0.0, 120, "E2".into(), scenes::TEMPLATE_SINGLE, 1, 6500.0, y), 0, "{}", a.issues());
        assert!(a.w.net.has_blueprint_platforms(e));
    }
    assert!(a.w.net.way_limited(e));
    one_way_line(a, &stations, e)
}

/// The same on one-way legs that rejoin past the stations N and S, one on each.
fn legs_past_the_end(right_hand: bool) -> OneWayStop {
    use crate::track::wasm::test_util::scenes;
    let (mut a, west, _, n, s) = super::perdir_tests::split_world(right_hand, 2);
    assert_eq!(a.link_stations(n, s), 0, "{}", a.issues());
    let mut stops = vec![west];
    for (x, name) in [(500.0, "B"), (900.0, "C"), (1300.0, "D")] {
        let e = scenes::piece_near(&a, x, 0.0);
        assert_eq!(a.add_station_as(3, e, x, 0.0, 120, name.into(), scenes::TEMPLATE_SIDE, 2, x, 0.0), 0, "{}", a.issues());
        stops.push(scenes::station_named(&a, name));
    }
    one_way_line(a, &stops, n)
}

/// Trains go east by a short one-way track and come back by a long double, past E, whose platform is for trains going
/// east there, and W, for those going west.
fn bypassed_pair(right_hand: bool) -> OneWayStop {
    use crate::track::wasm::test_util::{api_rich_side, at_node, ends, free, node_near, scenes};
    let mut a = api_rich_side(right_hand);
    for (x0, x1) in [(0.0, 2000.0), (12000.0, 14000.0)] {
        assert_eq!(a.add_route(&ends(free(x0, 0.0), free(x1, 0.0)), &[], 2, false), 0, "{}", a.issues());
    }
    let (j0, j1) = (node_near(&a, 2000.0, 0.0), node_near(&a, 12000.0, 0.0));
    let up = if right_hand { 1.0 } else { -1.0 };
    let long = [4500.0, 1250.0 * up, 300.0, 0.0, 4500.0, 24000.0 * up, 500.0, 0.0, 9500.0, 24000.0 * up, 500.0, 0.0, 9500.0, 1250.0 * up, 300.0, 0.0];
    assert_eq!(a.add_route(&ends(at_node(&a, j0), at_node(&a, j1)), &long, 2, false), 0, "{}", a.issues());
    scenes::pick_leg(&mut a, j0, j1, -up);
    a.set_route_ways(&[1]);
    assert_eq!(a.add_route(&ends(at_node(&a, j0), at_node(&a, j1)), &[7000.0, -400.0 * up, 0.0, 0.0], 1, false), 0, "{}", a.issues());
    a.set_route_ways(&[]);
    let mut stops = vec![];
    for (x, name) in [(500.0, "A"), (13500.0, "B")] {
        let e = scenes::piece_near(&a, x, 0.0);
        assert_eq!(a.add_station_as(3, e, x, 0.0, 120, name.into(), scenes::TEMPLATE_SIDE, 2, x, 0.0), 0, "{}", a.issues());
        stops.push(scenes::station_named(&a, name));
    }
    let e = one_track_station(&mut a, 2800.0, 400.0 * up, true, "E");
    let w = one_track_station(&mut a, 3040.0, 520.0 * up, false, "W");
    if !a.w.net.complex_of(e).contains(&w) {
        assert_eq!(a.link_stations(e, w), 0, "{}", a.issues());
    }
    one_way_line(a, &stops, e)
}

/// Where the quickest place for a stop can't be built, a click takes the next that can, and the line runs on.
#[test]
fn t7618_a_click_takes_a_place_it_can_build() {
    use crate::track::wasm::test_util::scenes;
    let click = |refuse: bool| {
        let mut s = scenes::y_junction();
        stop_places::REFUSE_PLACES.set(refuse.into());
        let hover = s.a.click_path(s.main_line, s.branch);
        assert_eq!(stop_places::REFUSE_PLACES.get(), 0);
        // (the stop order looked for after a click is no part of the hover)
        let picks = s.a.w.stop_memo.pick.clone();
        let code = order_table::with_order(false, || s.a.toggle_stop(s.main_line, s.branch));
        assert!(picks.is_some_and(|(_, p)| p.is_ok_and(|p| p.retried == refuse)), "the click takes the hover's place");
        assert_eq!(code, 0, "{}", s.a.issues());
        s.a.settle_owed();
        assert!(!s.a.line_broken(s.main_line) && s.a.issue_kinds().is_empty(), "{}", s.a.issues());
        assert_eq!(lines::tail_rows(&hover, 3), s.a.line_polylines_of(&[s.main_line]).as_slice(), "refused {refuse}: the hover shows the click");
        let name = |&n: &u32| s.a.w.net.station_name(n).to_string();
        s.a.w.net.line_stops(s.main_line).iter().map(name).collect::<Vec<_>>()
    };
    assert_eq!(click(false), ["Branch", "Trunk", "Main"]);
    assert_eq!(click(true), ["Trunk", "Main", "Branch"]);

    // So does a shift-click for a one-way stop.
    let mut s = scenes::y_junction();
    assert!(s.a.w.net.can_one_stop(s.branch) && !s.a.w.net.line_stops(s.main_line).contains(&s.branch));
    stop_places::REFUSE_PLACES.set(1);
    let code = s.a.one_way_stop(s.main_line, s.branch);
    assert_eq!((code, stop_places::REFUSE_PLACES.replace(0)), (0, 0), "{}", s.a.issues());
    s.a.settle_owed();
    assert!(!s.a.line_broken(s.main_line) && s.a.w.net.line_stops(s.main_line).contains(&s.branch), "{}", s.a.issues());

    // Where no place can be built, the stop goes in at the first one and the line stops, after a hover or without one.
    for hovered in [false, true] {
        let mut s = scenes::y_junction();
        stop_places::REFUSE_PLACES.set(usize::MAX);
        let hover = hovered.then(|| s.a.click_path(s.main_line, s.branch));
        let code = s.a.toggle_stop(s.main_line, s.branch);
        stop_places::REFUSE_PLACES.set(0);
        assert_eq!(code, 0, "{}", s.a.issues());
        assert!(s.a.line_broken(s.main_line) && s.a.w.net.line_path(s.main_line).is_empty());
        let names: Vec<_> = s.a.w.net.line_stops(s.main_line).iter().map(|&n| s.a.w.net.station_name(n).to_string()).collect();
        assert_eq!(names, ["Branch", "Trunk", "Main"]);
        if let Some(hover) = hover {
            assert_eq!(lines::tail_rows(&hover, 3), s.a.line_polylines_of(&[s.main_line]).as_slice(), "the hover shows the click");
        }
    }

    // A stop whose quickest place is in the middle, over a crossover not laid yet, though trains could go the long way
    // around without one.
    use crate::track::wasm::crossovers::detour::detour_tests::{add_west_feeder_station, trunk_with_detour_loop};
    let line = || {
        let (mut a, mid, b) = trunk_with_detour_loop(2000.0, 400.0, 3600.0, 2200.0, 0);
        let w = add_west_feeder_station(&mut a);
        assert_eq!(a.set_line_with_trains(1, &[w, b], 2, 2, 2, 30.0, 60.0, 4, 0, "L".into()), 0, "{}", a.issues());
        (a, [w, mid, b])
    };
    let secs = |a: &TrackApi| route_search::line_cycle_cost(&a.w.net, 1, &a.w.net.line_data(1).unwrap()).unwrap();
    let crossovers = |a: &TrackApi| (0..a.w.net.edge_count() as u32).filter(|&e| a.w.net.edge_ok(e) && a.w.net.is_crossover_single(e)).count();
    let (mut a, [w, mid, b]) = line();
    assert_eq!(a.set_stops(1, &[w, mid, b]), 0, "{}", a.issues());
    let around = secs(&a);
    let (mut a, _) = line();
    a.set_auto_crossovers(true);
    assert_eq!(a.toggle_stop(1, mid), 0, "{}", a.issues());
    let trip = secs(&a);
    assert_eq!((a.w.net.line_stops(1), a.line_broken(1)), (&[w, mid, b][..], false));
    assert!(crossovers(&a) > 0 && trip < around, "{trip} s with the stop, {around} without a crossover");
    for order in [[mid, w, b], [w, b, mid]] {
        let (mut a, _) = line();
        a.set_auto_crossovers(true);
        if a.set_stops(1, &order) == 0 && !a.line_broken(1) {
            assert!(trip <= secs(&a) + 0.001, "{trip} s in the middle, {} as {order:?}", secs(&a));
        }
    }
}

/// T-1899: A - JA, then from JA to JB a direct stretch (10 km) and a long way round north through
/// X1 and X2 (about 40 km), then JB - B. Both ways leave each junction on the same side, so a
/// train coming back from X1 to A has to reverse there to go on to B.
pub(super) fn detour_fixture() -> (TrackWorld, [u32; 4]) {
    let mut w = world();
    let a = node(&mut w, 0.0, 0.0, 0);
    let ja = node(&mut w, 1000.0, 0.0, 0);
    let jb = node(&mut w, 11000.0, 0.0, 0);
    let b = node(&mut w, 12000.0, 0.0, 0);
    let x1 = node(&mut w, 4000.0, 15000.0, 0);
    let x2 = node(&mut w, 8000.0, 15000.0, 0);
    single(&mut w, a, ja, &[], 0).unwrap();
    edge(&mut w, ja, jb, &[], 0).unwrap();
    single(&mut w, jb, b, &[], 0).unwrap();
    edge(&mut w, ja, x1, &[(2500.0, 0.0), (2500.0, 15000.0)], 0).unwrap();
    edge(&mut w, x1, x2, &[], 0).unwrap();
    edge(&mut w, x2, jb, &[(9500.0, 15000.0), (9500.0, 0.0)], 0).unwrap();
    for n in [a, b, x1, x2] {
        station(&mut w, n, 200);
    }
    (w, [a, x1, x2, b])
}

/// T-6972 (R36): a refused click after its hover reuses the hover's answer with no search states settled under
/// `Bound::On`, and an edit between them clears the memo so the click searches again.
#[test]
fn t6972_refused_click_after_hover_reuses_its_answer() {
    use crate::track::net::{with_bound, Bound, Network};
    use crate::track::wasm::test_util::{at_node, ends, free, scenes};

    // Standard double-track line West--East plus a 2-track spur off East's loose end with a one-way approach to two-way B.
    let s = scenes::double_line();
    let mut a = s.a;
    let l = s.line;
    assert_eq!(a.take_stop(l, s.mid), 0, "{}", a.issues());
    assert_eq!(a.add_route(&ends(at_node(&a, s.east_end), free(4000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    let whole = scenes::piece_near(&a, 3500.0, 0.0);
    // Split the spur at x=3300 with a stub so the approach piece (3000..3300) is separate from B's two-way piece (3300..4000).
    assert_eq!(a.add_route(&ends([2.0, whole as f64, 3300.0, 0.0, 0.0], free(3300.0, 300.0)), &[], 1, false), 0, "{}", a.issues());
    let approach = scenes::piece_near(&a, 3150.0, 0.0);
    let spur = scenes::piece_near(&a, 3600.0, 0.0);
    assert_eq!(a.add_station_as(3, spur, 3600.0, 0.0, 120, "B".into(), scenes::TEMPLATE_SIDE, 2, 3600.0, 0.0), 0, "{}", a.issues());
    let st_b = scenes::station_named(&a, "B");
    assert_eq!(a.set_tracks_way(&[approach, approach], &[0, 1], &[1, 1]), 0, "{}", a.issues());

    with_bound(Bound::On, || {
        // 1. Hover (`click_path`) then `toggle_stop` on the refused stop B (one-way blocked).
        let hover = a.click_path(l, st_b);
        assert_eq!(hover, vec![11.0, -1.0, -1.0], "expected OneWayReach tier 11, got {hover:?}");

        Network::take_search_counts();
        assert_ne!(a.toggle_stop(l, st_b), 0);
        assert_eq!(a.issue_kinds(), "OneWayReach");
        assert_eq!(Network::take_search_counts().0, 0, "refused toggle_stop after hover must settle no search states");

        // An edit between them clears the kept answer.
        assert_eq!(a.set_station_props(st_b, 120, "B2".into()), 0, "{}", a.issues());
        assert!(a.w.stop_memo.pick.is_none(), "an edit must clear the kept answer");
        assert_ne!(a.toggle_stop(l, st_b), 0);
        assert_eq!(a.issue_kinds(), "OneWayReach");

        // 2. Moving B to another eastbound platform adds no hop. The old return is blocked,
        // so the click can reuse the failed route search and keep the line broken.
        let s = scenes::double_line();
        let mut a = s.a;
        let [st_a, st_c] = [s.west, s.east];
        assert_eq!(a.take_stop(s.line, s.mid), 0, "{}", a.issues());
        assert_eq!(a.add_route(&ends(at_node(&a, s.east_end), free(3800.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
        let spur = (0..a.w.net.edge_count() as u32)
            .filter(|&e| a.w.net.edge_ok(e))
            .min_by(|&p, &q| a.w.net.project(p, 3400.0, 0.0).1.total_cmp(&a.w.net.project(q, 3400.0, 0.0).1))
            .unwrap();
        assert_eq!(a.add_station_as(3, spur, 3400.0, 0.0, 120, "B".into(), scenes::TEMPLATE_SIDE, 2, 3400.0, 0.0), 0, "{}", a.issues());
        let st_b = scenes::station_named(&a, "B");
        let spur_b = a.w.net.anchor_of(st_b).expect("B anchor").0;
        // The double past East's scissors, all drawn eastward.
        let net = &a.w.net;
        let live = || (0..net.edge_count() as u32).filter(|&e| net.edge_ok(e));
        let x_of = |e: u32, w: u32| net.node_x[net.end_node(e, w) as usize];
        let scissors = live().filter(|&e| net.is_crossover_single(e)).map(|e| x_of(e, 0).max(x_of(e, 1))).fold(0.0, f64::max);
        let past: Vec<u32> = live().filter(|&e| net.edge_tracks[e as usize] == 2 && x_of(e, 0) >= scissors).collect();
        assert!(past.contains(&spur_b), "premise: B's track is past the scissors");
        let ways = |a: &mut TrackApi, set: &[(u8, u8)]| {
            let set: Vec<_> = past.iter().flat_map(|&e| set.iter().map(move |&(slot, way)| (e, slot, way))).collect();
            super::test_util::set_ways_here(a, &set);
        };
        ways(&mut a, &[(0, 1), (1, 1)]);
        ways(&mut a, &[(0, 3)]);
        let l_spur = a.new_line_id();
        assert_eq!(a.set_line_with_trains(l_spur, &[st_c, st_b], 4, 2, 1, 30.0, 180.0, 0, 0, "Spur".into()), 0, "{}", a.issues());
        ways(&mut a, &[(0, 1)]);
        let b_side = a.w.net.line_runs(l_spur)[0].last().unwrap().side;
        let cur_place = a.w.net.line_runs(l_spur)[0].last().unwrap().place;
        let other_place = a.w.net.side_places(st_b, b_side).into_iter().find(|&p| Some(p) != cur_place).expect("B has second eastbound platform") as u32;
        let reach = a.can_platform_stop(l_spur, st_b, b_side, other_place);
        assert_eq!(reach, super::platforms::PlatReach::Ok);
        assert!(matches!(a.w.stop_memo.outcome, Some((_, super::platforms::CommitOutcome::Refused { .. }))), "dry commit_order refusal must populate stop_memo.outcome");

        Network::take_search_counts();
        assert_eq!(a.platform_stop(l_spur, st_b, b_side as u32, other_place), 0);
        assert!(a.line_broken(l_spur));
        assert_eq!(Network::take_search_counts().0, 0, "platform_stop after dry run must settle no search states");
        assert_eq!(a.undo(), 0);

        // An edit between them clears `stop_memo.outcome` so `platform_stop` searches again.
        assert_eq!(a.set_station_props(st_b, 120, "B3".into()), 0, "{}", a.issues());
        assert!(a.w.stop_memo.outcome.is_none());
        Network::take_search_counts();
        assert_eq!(a.platform_stop(l_spur, st_b, b_side as u32, other_place), 0);
        assert!(a.line_broken(l_spur));
        assert!(Network::take_search_counts().0 > 0, "platform_stop after an edit must search again");
        assert!(a.w.stop_memo.outcome.is_none(), "real clicks do not populate stop_memo.outcome");

        // 3. A money refusal on a priced edit is never stored in `stop_memo.outcome`, so raising cash succeeds.
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        let l2 = a.new_line_id();
        a.set_cash(0.0);
        assert_ne!(a.set_line_with_trains(l2, &[st_a, st_c], 4, 2, 1, 30.0, 180.0, 0, 0, "Priced".into()), 0);
        assert!(a.issue_kinds().starts_with("Money:"), "expected Money refusal, got {}", a.issue_kinds());
        assert!(a.w.stop_memo.outcome.is_none(), "money refusal must not populate stop_memo.outcome");
        a.set_cash(1e9);
        assert_eq!(a.set_line_with_trains(l2, &[st_a, st_c], 4, 2, 1, 30.0, 180.0, 0, 0, "Priced".into()), 0, "{}", a.issues());
    });
}

/// T-6972 (R36): an accepted stop click right after its hover replays the hover's trial op with no cycle search,
/// lays and records its turnback crossover, and matches a click with no hover first; an edit between them clears it.
#[test]
fn t6972_accepted_click_after_hover_replays_its_op() {
    let crossovers = |a: &TrackApi| -> Vec<u32> {
        (0..a.w.net.edge_count() as u32).filter(|&e| a.w.net.edge_ok(e) && a.w.net.crossover(e).is_some()).collect()
    };
    crate::track::net::with_bound(crate::track::net::Bound::On, || {
        super::order_table::with_order(false, || {
            let (mut s, l, [a, b, c, d]) = t5916_one_way_double_line();
            assert_eq!(s.a.take_stop(l, d), 0, "{}", s.a.issues());
            // (an edit in between, so putting D back searches for its route)
            assert_eq!(s.a.set_station_props(d, 400, "D1".into()), 0, "{}", s.a.issues());
            let xo_before = crossovers(&s.a);
            let placed_before = s.a.placed_turnbacks.len();

            let hp = s.a.click_path(l, d);
            assert!(hp.len() > 3 && hp[0] >= 1.0 && hp[0] <= 4.0, "expected accepted hover, got {:?}", &hp[..hp.len().min(3)]);
            assert!(
                matches!(s.a.w.stop_memo.outcome, Some((_, super::platforms::CommitOutcome::Accepted { .. }))),
                "accepted hover must store Accepted outcome"
            );

            // A second dry hover hits both pick and Accepted outcome with 0 search states.
            Network::take_search_counts();
            assert_eq!(s.a.click_path(l, d), hp);
            assert_eq!(Network::take_search_counts().0, 0, "second dry hover must settle no search states");

            Network::take_search_counts();
            assert_eq!(s.a.toggle_stop(l, d), 0, "{}", s.a.issues());
            let after_hover_states = Network::take_search_counts().0;
            let xo_after = crossovers(&s.a);
            assert!(xo_after.iter().any(|e| !xo_before.contains(e)), "re-adding D must lay D's turnback crossover");
            assert!(s.a.placed_turnbacks.len() > placed_before, "replayed click must record its placed turnback");

            let (mut twin, l2, [a2, b2, c2, d2]) = t5916_one_way_double_line();
            assert_eq!(twin.a.take_stop(l2, d2), 0, "{}", twin.a.issues());
            assert_eq!(twin.a.set_station_props(d2, 400, "D1".into()), 0, "{}", twin.a.issues());
            Network::take_search_counts();
            assert_eq!(twin.a.toggle_stop(l2, d2), 0, "{}", twin.a.issues());
            let no_hover_states = Network::take_search_counts().0;
            assert!(
                after_hover_states < no_hover_states,
                "accepted toggle_stop after hover ({after_hover_states}) must settle strictly fewer states than without hover ({no_hover_states})"
            );
            assert_eq!(s.a.w.net.line_path(l), twin.a.w.net.line_path(l2), "path must match click without hover");
            assert_eq!(s.a.w.net.line_back[l as usize], twin.a.w.net.line_back[l2 as usize], "back path must match click without hover");
            assert_eq!(xo_after, crossovers(&twin.a), "crossovers must match click without hover");
            assert_eq!(s.a.cash(), twin.a.cash(), "cash must match click without hover");

            // An edit between hover and click clears the memo so the click searches again.
            assert_eq!(s.a.undo(), 0, "{}", s.a.issues());
            let _ = s.a.click_path(l, d);
            assert!(s.a.w.stop_memo.outcome.is_some());
            assert_eq!(s.a.set_station_props(d, 400, "D2".into()), 0, "{}", s.a.issues());
            assert!(s.a.w.stop_memo.outcome.is_none());
            Network::take_search_counts();
            assert_eq!(s.a.toggle_stop(l, d), 0, "{}", s.a.issues());
            assert!(
                Network::take_search_counts().0 > after_hover_states,
                "toggle_stop after an edit must search again"
            );

            // A Priced replay refused for money falls back to master's full path and charges the same cash as no-hover when affordable.
            assert_eq!(s.a.construct_all(), 0, "{}", s.a.issues());
            assert_eq!(twin.a.construct_all(), 0, "{}", twin.a.issues());
            let l_new = s.a.new_line_id();
            s.a.set_cash(0.0);
            let dry_out = s.a.dry(false, |api| api.set_line_with_trains(l_new, &[a, b, c, d], 6, 4, 2, 30.0, 180.0, 0, 0, "Priced".into()));
            assert_eq!(dry_out.value, 0, "dry priced edit must succeed");
            assert!(
                matches!(s.a.w.stop_memo.outcome, Some((_, super::platforms::CommitOutcome::Accepted { .. }))),
                "dry priced edit must store Accepted outcome"
            );
            assert_ne!(s.a.set_line_with_trains(l_new, &[a, b, c, d], 6, 4, 2, 30.0, 180.0, 0, 0, "Priced".into()), 0);
            assert!(s.a.issue_kinds().starts_with("Money:"), "expected Money refusal, got {}", s.a.issue_kinds());
            assert!(!s.a.w.net.line_ok(l_new), "money-refused replay must not commit the line");
            assert_eq!(s.a.cash(), 0.0);

            s.a.set_cash(1e9);
            twin.a.set_cash(1e9);
            let l_new2 = twin.a.new_line_id();
            let dry_out2 = s.a.dry(false, |api| api.set_line_with_trains(l_new, &[a, b, c, d], 6, 4, 2, 30.0, 180.0, 0, 0, "Priced".into()));
            assert_eq!(dry_out2.value, 0);
            assert_eq!(s.a.set_line_with_trains(l_new, &[a, b, c, d], 6, 4, 2, 30.0, 180.0, 0, 0, "Priced".into()), 0, "{}", s.a.issues());
            assert_eq!(twin.a.set_line_with_trains(l_new2, &[a2, b2, c2, d2], 6, 4, 2, 30.0, 180.0, 0, 0, "Priced".into()), 0, "{}", twin.a.issues());
            assert!(s.a.cash() < 1e9, "priced replay must charge for bought trains");
            assert_eq!(s.a.cash(), twin.a.cash(), "cash after priced replay must match no-hover twin");
        });
    });

    // Where a station goes is worked out once for its hover and all its platforms.
    use crate::track::net::{with_bound, Bound};
    use crate::track::wasm::test_util::{ends, free, scenes};
    // On a line that can't get back from C, no place for P has a route, though trains get to P and on from it.
    let no_place = || {
        let scenes::Straight { mut a, stations } = scenes::straight(1, 8000.0, &[(500.0, "A"), (3000.0, "P"), (7500.0, "C")]);
        // (a branch, so the way set past it doesn't reach P)
        let e = scenes::piece_near(&a, 5000.0, 0.0);
        assert_eq!(a.add_route(&ends([2.0, e as f64, 5000.0, 0.0, 0.0], free(5600.0, 400.0)), &[], 1, false), 0, "{}", a.issues());
        let mut s = one_way_line(a, &[stations[0], stations[2]], stations[1]);
        let e = scenes::piece_near(&s.a, 6500.0, 0.0);
        assert_eq!(s.a.set_edges_oneway(&[e], &[1]), 0, "{}", s.a.issues());
        s.a.settle_owed();
        assert!(s.a.line_broken(s.line));
        s
    };
    let branch = || {
        let s = scenes::y_junction();
        OneWayStop { a: s.a, line: s.main_line, stop: s.branch }
    };
    for (tag, mut s, refuse) in [("a place", branch(), 0), ("no place", no_place(), 0), ("its first place can't be built", branch(), 1)] {
        let (l, st) = (s.line, s.stop);
        let plan = |a: &mut TrackApi, side: u8| {
            Network::take_search_counts();
            let line = with_bound(Bound::On, || a.plan_click(l, st, side, 255, &[])).map(|p| p.0);
            (line, Network::take_search_counts().0)
        };
        let cold = [0, 1].map(|side| {
            s.a.w.stop_memo = Default::default();
            plan(&mut s.a, side)
        });
        s.a.w.stop_memo = Default::default();
        let d = s.a.w.net.line_data(l).unwrap();
        Network::take_search_counts();
        let own = with_bound(Bound::On, || s.a.stop_pick(l, &d, st, &crate::track::complexes::ComplexesOnce::new(), &[], false)).unwrap();
        let station = Network::take_search_counts().0;
        assert_eq!((own.is_err(), station > 0), (tag == "no place", true), "{tag}");

        s.a.w.stop_memo = Default::default();
        stop_places::REFUSE_PLACES.set(refuse);
        s.a.click_path(l, st);
        assert_eq!(stop_places::REFUSE_PLACES.get(), 0);
        let kept = |a: &TrackApi| a.w.stop_memo.pick.as_ref().map(|(_, p)| p.as_ref().map(|p| (p.line.clone(), p.retried)).map_err(Clone::clone));
        let hovered = kept(&s.a);
        assert!(hovered.as_ref().is_some_and(|p| p.as_ref().is_ok_and(|p| p.1) == (refuse > 0)), "{tag}");
        for (side, (line, states)) in cold.iter().enumerate() {
            // (a place a click took instead of the quickest is no answer for a platform)
            let saved = if refuse > 0 { 0 } else { station };
            assert_eq!(plan(&mut s.a, side as u8), (line.clone(), states - saved), "{tag}, side {side}");
            assert_eq!(kept(&s.a), hovered, "{tag}, side {side}: the kept place stays");
            assert_eq!(s.a.can_platform_stop(l, st, side as u8, 255), super::platforms::PlatReach::Ok, "{tag}, side {side}");
        }
        if tag == "a place" {
            stop_places::REFUSE_PLACES.set(1);
            assert_eq!(s.a.can_platform_stop(l, st, 0, 255), super::platforms::PlatReach::Ok);
            assert_eq!((stop_places::REFUSE_PLACES.get(), kept(&s.a)), (0, hovered), "kept where the platform took a later place");
        }
        let click = |a: &mut TrackApi| {
            assert_eq!(a.platform_stop(l, st, 1, 255), 0, "{tag}: {}", a.issues());
            let line = (a.w.net.line_runs(l).clone(), a.w.net.line_path(l).to_vec(), a.w.net.line_back[l as usize].clone());
            assert_eq!(a.undo(), 0, "{tag}");
            line
        };
        let after_hovers = click(&mut s.a);
        s.a.w.stop_memo = Default::default();
        assert_eq!(after_hovers, click(&mut s.a), "{tag}: the click with nothing kept");
    }

    // T-7977: a hover that pauses goes on from there to the same answer; an edit makes it begin again, and a click there
    // takes over what it has done.
    use crate::track::hover::{with_pauses, Pauses};
    let scene = || {
        let mut s = scenes::y_junction();
        s.a.settle_owed();
        s
    };
    let s = scene();
    let (l, st, other) = (s.main_line, s.branch, s.branch_line);
    let buttons: Vec<(u8, u32)> = s.a.line_platforms(l).chunks_exact(7).filter(|r| r[0] == st as f64).map(|r| (r[1] as u8, r[4] as u32)).collect();
    let [p, q] = [buttons[0], buttons[1]];
    type Ask<'a> = (&'a str, &'a dyn Fn(&mut TrackApi) -> Vec<f64>);
    let asks: [Ask; 5] = [
        ("station", &|a| a.click_path(l, st)),
        ("a platform", &|a| a.platform_reach_at(l, st, p.0, p.1, true)),
        ("the other platform", &|a| a.platform_reach_at(l, st, q.0, q.1, true)),
        ("waypoint", &|a| a.via_path(l, s.trunk_piece, 0, 0.5)),
        ("waypoint no train reaches", &|a| a.via_path(l, s.branch_piece, 0, 0.5)),
    ];
    for (tag, ask) in asks {
        let whole = ask(&mut scene().a);
        assert_eq!(whole.len() > 6, tag != "waypoint no train reaches", "{tag}: {whole:?}");
        let mut s = scene();
        with_pauses(Pauses::Left, || ask(&mut s.a));
        assert!(s.a.pointer_paused(), "{tag}");
        assert_eq!(with_pauses(Pauses::Often, || ask(&mut s.a)), whole, "{tag}");
        assert_eq!((s.a.pointer_paused(), s.a.w.net.hover.steps()), (false, 0), "{tag}: a finished answer keeps no steps");
    }
    with_bound(Bound::On, || {
        let paused = || {
            let mut s = scene();
            for steps in 1..=6 {
                with_pauses(Pauses::Left, || s.a.click_path(l, st));
                assert_eq!((s.a.pointer_paused(), s.a.w.net.hover.steps()), (true, steps));
            }
            s.a
        };
        let (mut a, mut twin) = (paused(), scene().a);
        for a in [&mut a, &mut twin] {
            assert_eq!(a.take_stop(other, st), 0, "{}", a.issues());
        }
        assert_eq!(a.w.net.hover.steps(), 0, "an edit drops them");
        assert_eq!(a.click_path(l, st), twin.click_path(l, st), "asked again after an edit");

        let line = |a: &TrackApi| (a.w.net.line_data(l).unwrap(), a.cash());
        let (mut a, mut twin) = (paused(), scene().a);
        let before = line(&a);
        let states = [&mut a, &mut twin].map(|a| {
            Network::take_search_counts();
            assert_eq!(a.toggle_stop(l, st), 0, "{}", a.issues());
            Network::take_search_counts().0
        });
        assert!(states[0] < states[1], "the click takes over the hover's places: {states:?}");
        assert_eq!(line(&a), line(&twin), "the click after a paused hover");
        assert_eq!(a.undo(), 0, "{}", a.issues());
        assert_eq!(line(&a), before);
    });

    // T-8006: a question called off at any moment leaves the game as it was and no answer for the next question or the
    // click, and a click is never called off.
    use crate::track::hover::with_looks;
    type Click<'a> = &'a dyn Fn(&mut TrackApi) -> u32;
    // (the first place is the one refused: a question that got past it has kept a later one, which can be built)
    fn refused_once<T>(a: &mut TrackApi, f: impl FnOnce(&mut TrackApi) -> T) -> T {
        let past_it = matches!(&a.w.stop_memo.pick, Some((_, Ok(p))) if p.retried);
        stop_places::REFUSE_PLACES.set(usize::from(!past_it));
        let out = f(a);
        stop_places::REFUSE_PLACES.set(0);
        out
    }
    let clicks: [Click; 5] = [
        &|a| a.toggle_stop(l, st),
        &|a| a.platform_stop(l, st, p.0 as u32, p.1),
        &|a| a.platform_stop(l, st, q.0 as u32, q.1),
        &|a| a.add_line_via(l, s.trunk_piece, 0, 0.5),
        &|a| a.add_line_via(l, s.branch_piece, 0, 0.5),
    ];
    let refused: (Ask, Click) = (("station, its first place refused", &|a| refused_once(a, |a| a.click_path(l, st))), &|a| refused_once(a, |a| a.toggle_stop(l, st)));
    with_bound(Bound::On, || {
        for ((tag, ask), click) in asks.into_iter().zip(clicks).chain([refused]) {
            let whole = ask(&mut scene().a);
            let snap = |a: &mut TrackApi| (a.save(), a.can_undo(), a.can_redo(), a.issue_text(), a.crossover_offer.is_some(), a.kept_gen(), a.w.net.line_broken.clone());
            let clicked = |a: &mut TrackApi| {
                let line = |a: &TrackApi| (a.w.net.line_data(l).unwrap(), a.cash(), a.line_broken(l));
                let before = line(a);
                let code = with_looks(0, || click(a));
                let after = line(a);
                assert_eq!((code, a.undo()), (0, 0), "{tag}: {}", a.issues());
                assert_eq!(line(a), before, "{tag}: the click taken back");
                after
            };
            let cold = clicked(&mut scene().a);
            let mut looks = 0;
            loop {
                let called_off = || {
                    let mut a = scene().a;
                    a.kept_gen();
                    let before = snap(&mut a);
                    a.begin_question();
                    let out = with_looks(looks, || ask(&mut a));
                    let off = a.end_question();
                    assert_eq!(snap(&mut a), before, "{tag}, called off after {looks} looks");
                    (a, off, out)
                };
                let (mut a, off, out) = called_off();
                if !off {
                    assert_eq!(out, whole, "{tag}: not called off");
                    break;
                }
                assert_eq!(ask(&mut a), whole, "{tag}: asked again after {looks} looks");
                assert_eq!(clicked(&mut called_off().0), cold, "{tag}: the click after {looks} looks");
                looks += 1 + looks / 4;
            }
            assert!(looks > 1, "{tag}: nothing looked");
        }
    });
}

/// T-5685 / T-5875 (R36): `click_path` is a dry run of `toggle_stop`, so its edges and tier agree with the real click
/// across simple and exact lines, detours, teardrops, passed stations (`four_track`), balloon stem growth,
/// extending an exact line past a shared end (`single_loop`), and stand-in swap, pick and out (`stand_in_tests`).
#[test]
fn t5685_click_path_is_the_commit() {
    let committed_edges = |a: &TrackApi, id: u32, live_before: &std::collections::BTreeSet<u32>| -> Vec<f64> {
        let net = &a.w.net;
        let back = if net.line_runs_once(id) {
            &[][..]
        } else {
            net.line_back[id as usize].as_ref().map_or(&[][..], |b| b.path.as_slice())
        };
        crate::track::net::app_path(net.line_path(id))
            .into_iter()
            .chain(crate::track::net::app_path(back))
            .map(|p| p >> 1)
            .filter(|e| live_before.contains(e))
            .map(|e| e as f64)
            .collect()
    };
    let check_click = |a: &mut TrackApi, id: u32, s: u32, tag: &str| -> bool {
        let hover = a.click_path(id, s);
        let live_before: std::collections::BTreeSet<u32> = (0..a.w.net.edge_count() as u32).filter(|&e| a.w.net.edge_ok(e)).collect();
        let code = super::order_table::with_order(false, || a.toggle_stop(id, s));
        let hover_edges = super::lines::tail_edges(&hover, 3);
        if hover_edges.is_empty() {
            assert!(
                code != 0 || a.resolved_offer().is_some() || a.w.net.line_path(id).is_empty(),
                "{tag}: empty hover edges must refuse, offer crossovers, or leave no path"
            );
            false
        } else {
            assert_eq!(code, 0, "{tag}: {}", a.issues());
            assert_eq!(committed_edges(a, id, &live_before), hover_edges, "{tag}: hover path matches committed path");
            true
        }
    };

    // 1. y_fixture (simple and exact)
    {
        let (w, [s0, s1, t, _, _, b1, b2, b3]) = y_fixture();
        let mut a = api();
        a.w = w;
        let id = a.new_line_id();
        assert_eq!(a.set_line_with_trains(id, &[s0, t], 6, 4, 2, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
        for s in [b3, b1, b2, s1] {
            check_click(&mut a, id, s, &format!("y_fixture simple s={s}"));
        }
        assert_eq!(a.w.net.line_stops(id), &[s0, s1, t, b1, b2, b3]);
    }
    {
        let (w, [s0, s1, t, _, _, b1, b2, b3]) = y_fixture();
        let mut a = api();
        a.w = w;
        let id = a.new_line_id();
        assert_eq!(a.set_line_with_trains(id, &[s0, t], 6, 4, 2, 30.0, 180.0, 0, 0, "LE".into()), 0, "{}", a.issues());
        assert_eq!(a.set_line_exact(id, true), 0, "{}", a.issues());
        let t_r0_before = *a.w.net.line_runs(id)[0].last().unwrap();
        assert!(t_r0_before.is_pinned());
        for s in [b3, b1, b2, s1] {
            check_click(&mut a, id, s, &format!("y_fixture exact s={s}"));
            // (b3 goes past the end t, the others between two stops)
            assert!(s == b3 || a.w.net.line_runs(id).iter().all(|run| run.iter().any(|x| x.node == s)), "{s} is served both ways");
        }
        assert_eq!(a.w.net.line_stops(id), &[s0, s1, t, b1, b2, b3]);
        let runs = a.w.net.line_runs(id);
        let t_r0_after = runs[0].iter().find(|s| s.node == t).expect("t in run 0");
        assert_eq!(t_r0_after.side, t_r0_before.side, "run 0's t keeps its pinned side");
        assert!(t_r0_after.is_pinned(), "run 0's t stays pinned");
        assert!(runs[1].iter().all(|s| s.node != t), "the click on b3 adds no stop at t on the way back");
        assert!(a.line_reversals(id).is_empty(), "no reversals");
    }

    // 2. detour_fixture
    {
        let (w, [sa, x1, x2, sb]) = detour_fixture();
        let mut a = api();
        a.w = w;
        let id = a.new_line_id();
        assert_eq!(a.set_line_with_trains(id, &[sa, sb], 6, 4, 2, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
        for s in [x1, x2] {
            assert!(check_click(&mut a, id, s, &format!("detour s={s}")), "detour s={s}: non-empty hover");
        }
        a.settle_owed();
        let stops = a.w.net.line_stops(id);
        assert_eq!(stops, &[x2, x1, sa, sb], "detour clicks take the quicker route reversing at A: {stops:?}");
        let rev_stops: Vec<u32> = a.line_reversals(id).into_iter().map(|i| a.w.svc.lines[id as usize].stops[i as usize]).collect();
        assert_eq!(rev_stops, vec![sa], "partway reversal is at A");
    }

    // 3. turn_tests::teardrop
    {
        let (mut s, b) = super::turn_tests::teardrop();
        let id = s.a.new_line_id();
        assert_eq!(s.a.set_line_with_trains(id, &[s.first, s.mid], 6, 4, 2, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", s.a.issues());
        assert!(check_click(&mut s.a, id, b, "teardrop B"), "teardrop B: non-empty hover");
        assert!(s.a.w.net.line_stops(id).contains(&b), "teardrop stops include B");
    }

    // 4. tests::scenes::four_track (Express clicking B)
    {
        let mut ft = crate::track::wasm::test_util::scenes::four_track();
        check_click(&mut ft.a, ft.express, ft.st_b, "four_track Express B");
        assert_eq!(ft.a.w.net.line_stops(ft.express), &[ft.st_a, ft.st_b, ft.st_c]);
    }

    // 5. Balloon stem-growth click (settle_edit during pricing matches commit)
    {
        let (w, [a_st, m, _, k]) = crate::track::tests::balloon_fixture();
        let mut a = api();
        a.w = w;
        let id = crate::track::tests::line(&mut a.w, &[m, k, m], [6.0, 4.0, 2.0]);
        assert_eq!(a.line_loop(id), 2, "premise: balloon");
        assert!(check_click(&mut a, id, a_st, "balloon stem growth A"), "balloon stem growth A: non-empty hover");
        assert_eq!(a.w.net.line_stops(id), &[a_st, m, k, m, a_st]);
        assert_eq!(a.w.net.line_loop(id), crate::track::net::LoopKind::Balloon, "still a balloon after stem growth");
    }

    // 6. single_loop: extend past East (one-platform single-track end), set exact, click new station (E21)
    {
        use crate::track::wasm::test_util::{at_node, ends, free, node_near, scenes};
        let mut sl = scenes::single_loop();
        let end_node = node_near(&sl.a, 6000.0, 0.0);
        assert_eq!(sl.a.add_route(&ends(at_node(&sl.a, end_node), free(8000.0, 0.0)), &[], 1, false), 0, "{}", sl.a.issues());
        let piece = scenes::piece_near(&sl.a, 7700.0, 0.0);
        assert_eq!(
            sl.a.add_station_as(3, piece, 7700.0, 0.0, crate::track::params::PLATFORM_MIN, "Far".into(), scenes::TEMPLATE_SINGLE, 0, 7700.0, -10.0),
            0,
            "{}",
            sl.a.issues()
        );
        let far = scenes::station_named(&sl.a, "Far");
        assert_eq!(sl.a.construct_all(), 0, "{}", sl.a.issues());
        assert_eq!(sl.a.set_line_exact(sl.line, true), 0, "{}", sl.a.issues());
        let east_r0_before = *sl.a.w.net.line_runs(sl.line)[0].last().unwrap();
        assert!(east_r0_before.is_pinned());
        assert!(check_click(&mut sl.a, sl.line, far, "single_loop exact Far"), "single_loop exact Far: non-empty hover");
        assert_eq!(sl.a.w.net.line_stops(sl.line), &[sl.west, sl.loop_station, sl.east, far], "Far committed as new end");
        let runs = sl.a.w.net.line_runs(sl.line);
        let east_r0_after = runs[0].iter().find(|s| s.node == sl.east).expect("East in run 0");
        assert_eq!(east_r0_after.side, east_r0_before.side, "East keeps its pinned side in run 0");
        assert!(east_r0_after.is_pinned(), "East stays pinned in run 0");
        assert!(runs[1].iter().all(|s| s.node != sl.east), "the click on Far adds no stop at East on the way back");
    }

    // 7. stand-in swap, pick and out
    {
        use super::stand_in_tests::{line, quad, rig};
        // Out (via rig)
        let (mut a, _, east, west, term) = rig();
        let l = line(&mut a, &[term[0], west, term[1]]);
        assert_eq!(a.click_path(l, east)[0], -1.0, "stand-in Out keeps bulk tier");
        assert!(check_click(&mut a, l, east, "stand-in Out"), "stand-in Out: non-empty hover");
        assert_eq!(a.w.net.line_stops(l), &[term[0], term[1]]);

        // Moves in either direction and removal (via quad + 3-track Span3)
        let (mut a, pieces, term, k) = quad();
        let term = term.map(|t| crate::track::wasm::test_util::tool_station(&mut a, t, 200, &format!("T{t}")));
        assert_eq!(a.add_station_as(3, pieces[0], 2000.0, 0.0, 200, "Span3".into(), super::draw::TEMPLATE_SIDE, 3, 2000.0, 2.0 * k), 0, "{}", a.issues());
        let (mut both, mut east_only) = (0, 0);
        for m in 0..a.w.net.node_count() as u32 {
            if a.w.net.anchor_of(m).is_some() && a.w.net.station_name(m) == "Span3" {
                if a.w.net.anchor_of(m).unwrap().0 == pieces[0] { both = m } else { east_only = m }
            }
        }
        // Pick then Out (westbound line)
        let lp = line(&mut a, &[term[1], both, term[0]]);
        assert_eq!(a.click_path(lp, east_only)[0], -1.0, "stand-in Pick keeps bulk tier");
        assert!(check_click(&mut a, lp, east_only, "stand-in Pick"), "stand-in Pick: non-empty hover");
        assert_eq!(a.click_path(lp, east_only)[0], -1.0, "stand-in Out after Pick keeps bulk tier");
        assert!(check_click(&mut a, lp, east_only, "stand-in Out after Pick"), "stand-in Out after Pick: non-empty hover");
        // Eastbound line
        let ls = line(&mut a, &[term[0], both, term[1]]);
        assert_eq!(a.click_path(ls, east_only)[0], -1.0, "move keeps bulk tier");
        assert!(check_click(&mut a, ls, east_only, "eastbound move"), "eastbound move: non-empty hover");
        assert_eq!(a.w.net.line_stops(ls), &[term[0], both, term[1]]);
    }

    // 8. E25: unpassed one-way station added between stops: hover answers -1 with no rows, click still adds it.
    {
        use crate::track::wasm::test_util::{at_node, ends, free, node_near, scenes};
        let mut s = scenes::double_line();
        assert_eq!(s.a.add_route(&ends(free(750.0, 120.0), free(1050.0, 120.0)), &[], 2, false), 0, "{}", s.a.issues());
        let (jw, je) = (node_near(&s.a, 750.0, 120.0), node_near(&s.a, 1050.0, 120.0));
        let ew = scenes::piece_near(&s.a, 550.0, 0.0);
        assert_eq!(s.a.add_route(&ends([2.0, ew as f64, 550.0, 0.0, 0.0], at_node(&s.a, jw)), &[], 2, false), 0, "{}", s.a.issues());
        let ee = scenes::piece_near(&s.a, 1250.0, 0.0);
        assert_eq!(s.a.add_route(&ends(at_node(&s.a, je), [2.0, ee as f64, 1250.0, 0.0, 0.0]), &[], 2, false), 0, "{}", s.a.issues());
        let m_edge = scenes::piece_near(&s.a, 900.0, 120.0);
        s.a.set_station_one(&[900.0, 110.0]);
        assert_eq!(s.a.add_station(2, m_edge, 900.0, 120.0, 60, "Off1".into()), 0, "{}", s.a.issues());
        s.a.set_station_one(&[]);
        let off1 = scenes::station_named(&s.a, "Off1");
        assert_eq!(s.a.construct_all(), 0, "{}", s.a.issues());
        let hover = s.a.click_path(s.line, off1);
        assert_eq!(hover[0], -1.0, "unpassed one-way mid hover answers -1: {hover:?}");
        assert!(super::lines::tail_edges(&hover, 3).is_empty(), "no hover edges");
        assert!(super::lines::tail_rows(&hover, 3).is_empty(), "no hover rows");
        assert_eq!(s.a.toggle_stop(s.line, off1), 0, "click still adds stop: {}", s.a.issues());
        assert!(s.a.w.net.line_stops(s.line).contains(&off1));
    }
}

fn t5916_one_way_double_line() -> (crate::track::wasm::test_util::scenes::Straight, u32, [u32; 4]) {
    use crate::track::compile::{WAY_AB, WAY_BA};
    use crate::track::wasm::test_util::scenes;
    let mut s = scenes::straight(2, 4000.0, &[(500.0, "A"), (1500.0, "B"), (2500.0, "C"), (3500.0, "D")]);
    let [a, b, c, d]: [u32; 4] = s.stations.clone().try_into().unwrap();
    let e = scenes::piece_near(&s.a, 2000.0, 0.0);
    assert_eq!(s.a.set_tracks_way(&[e, e], &[0, 1], &[WAY_AB, WAY_BA]), 0, "{}", s.a.issues());
    s.a.set_auto_crossovers(true);
    let l = s.a.new_line_id();
    assert_eq!(s.a.set_line_with_trains(l, &[a, b, c, d], 6, 4, 2, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", s.a.issues());
    // Premise: runs A-B-C close no cycle on existing track before C gets its own turnback.
    let mut cand = s.a.w.net.line_data(l).unwrap();
    cand = super::lines::line_without(&s.a.w.net, l, &cand, |rs| rs.node != d && rs.serves != d);
    assert!(
        crate::track::net::CycleInput::route(&s.a.w.net, l, &cand, crate::track::net::View::Planned).is_none(),
        "premise: A-B-C must close no cycle on existing track"
    );
    (s, l, [a, b, c, d])
}

/// T-5916 (R35): with automatic crossovers off, removing an end stop when the shortened runs close no cycle commits
/// the line not running with no path stored.
#[test]
fn t5916_end_stop_removed_auto_off_commits_unrouted() {
    // T-7859: with them on, the stop clicked on again brings back the route it had, with the crossovers the first click took and
    // without those it laid, and the hover shows that route
    let (mut s, l, [_, _, _, d]) = t5916_one_way_double_line();
    let track = |a: &TrackApi| -> Vec<(u32, String)> {
        (0..a.w.net.edge_count() as u32).filter(|&e| a.w.net.edge_ok(e)).map(|e| (e, format!("{:?}", a.w.net.edge_data(e)))).collect()
    };
    let whole = |a: &TrackApi| (format!("{:?}", a.w.net.line_data(l)), track(a));
    let was = whole(&s.a);
    for toggles in [false, true] {
        assert_eq!(s.a.toggle_stop(l, d), 0, "{}", s.a.issues());
        let off = whole(&s.a);
        let crossovers = |w: &(String, Vec<(u32, String)>)| w.1.iter().map(|e| e.0).collect::<Vec<_>>();
        assert_ne!(crossovers(&off), crossovers(&was), "premise: D's crossover goes with its stop");
        let hover = s.a.click_path(l, d);
        assert_eq!(whole(&s.a), off, "a hover changes nothing");
        let there: Vec<u32> = crossovers(&off);
        assert_eq!(if toggles { s.a.toggle_stops(l, &[d, d, d]) } else { s.a.toggle_stop(l, d) }, 0, "{}", s.a.issues());
        assert_eq!(whole(&s.a), was);
        let ld = s.a.w.net.line_data(l).unwrap();
        let drawn: Vec<f64> = super::lines::drawn_edges(&s.a.w.net, l, &ld).into_iter().filter(|e| there.contains(e)).map(f64::from).collect();
        assert_eq!(super::lines::tail_edges(&hover, 3), drawn, "the hover's route is the click's");
    }

    let (mut s, l, [a, b, c, d]) = t5916_one_way_double_line();
    s.a.set_auto_crossovers(false);
    s.a.auto_turnbacks = false;
    assert_eq!(s.a.take_stop(l, d), 0, "{}", s.a.issues());
    assert_eq!(s.a.w.net.line_stops(l), &[a, b, c]);
    assert!(s.a.w.net.line_path(l).is_empty(), "no path stored when removal cannot close a cycle");
    assert_eq!(s.a.w.net.back_run(l), Some((vec![c, b, a], vec![])));
}

/// T-6094 (R35): removing a stop or ending a line at a stop drops those stations from both runs, on simple and exact lines.
#[test]
fn t6094_removing_a_stop_takes_it_out_of_both_runs() {
    use crate::track::runs;
    use crate::track::wasm::test_util::scenes;
    for exact in [false, true] {
        let mut s = scenes::straight(2, 4000.0, &[(500.0, "A"), (1500.0, "B"), (2500.0, "C"), (3500.0, "D")]);
        let [a, b, c, d]: [u32; 4] = s.stations.try_into().unwrap();
        let l = s.a.new_line_id();
        assert_eq!(s.a.set_line_with_trains(l, &[a, b, c, d], 6, 4, 2, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", s.a.issues());
        if s.a.blueprint_cost() > 0.0 {
            assert_eq!(s.a.construct_all(), 0, "{}", s.a.issues());
        }
        if exact {
            assert_eq!(s.a.set_line_exact(l, true), 0, "{}", s.a.issues());
        }

        let b_idx = s.a.w.net.line_stops(l).iter().position(|&x| x == b).unwrap() as u32;
        assert_eq!(s.a.drop_stop(l, b_idx), 0, "exact={exact}: {}", s.a.issues());
        let r = s.a.w.net.line_runs(l);
        assert!(!runs::stops_at(r, b), "exact={exact}: B must be in neither run");
        for st in [a, c, d] {
            assert!(
                r[0].iter().any(|x| x.serves == st) && r[1].iter().any(|x| x.serves == st),
                "exact={exact}: station {st} must be in both runs",
            );
        }
        assert!(s.a.line_stop_runs(l).is_empty(), "exact={exact}: no one-way stops");
        assert!(!s.a.line_exact_asymmetric(l), "exact={exact}: line stays symmetric");

        assert_eq!(s.a.undo(), 0, "exact={exact}: {}", s.a.issues());
        let c_idx = s.a.w.net.line_stops(l).iter().position(|&x| x == c).unwrap() as u32;
        assert_eq!(s.a.end_line_at(l, c_idx), 0, "exact={exact}: {}", s.a.issues());
        let r = s.a.w.net.line_runs(l);
        assert!(!runs::stops_at(r, d), "exact={exact}: D must be in neither run");
        for st in [a, b, c] {
            assert!(
                r[0].iter().any(|x| x.serves == st) && r[1].iter().any(|x| x.serves == st),
                "exact={exact}: station {st} must be in both runs",
            );
        }
        assert!(s.a.line_stop_runs(l).is_empty(), "exact={exact}: no one-way stops after end_line_at");
        assert!(!s.a.line_exact_asymmetric(l), "exact={exact}: line stays symmetric after end_line_at");

        // Positional cut: a station visited on both sides of the cut keeps its visit on the kept side.
        if exact {
            assert_eq!(s.a.set_line_exact(l, false), 0, "{}", s.a.issues());
        }
        assert_eq!(s.a.set_stops(l, &[a, b, c, b, d]), 0, "exact={exact}: {}", s.a.issues());
        assert_eq!(s.a.w.net.line_stops(l), &[a, b, c, b, d]);
        if exact {
            assert_eq!(s.a.set_line_exact(l, true), 0, "{}", s.a.issues());
        }
        assert_eq!(s.a.end_line_at(l, 2), 0, "exact={exact}: {}", s.a.issues());
        assert_eq!(s.a.w.net.line_stops(l), &[a, b, c], "exact={exact}: kept visit of B stays, cut visit goes");
        let r = s.a.w.net.line_runs(l);
        assert!(!runs::stops_at(r, d), "exact={exact}: D must be in neither run");
        for st in [a, b, c] {
            assert_eq!(r[0].iter().filter(|x| x.serves == st).count(), 1, "exact={exact}: station {st} once in run 0");
            assert_eq!(r[1].iter().filter(|x| x.serves == st).count(), 1, "exact={exact}: station {st} once in run 1");
        }
        assert!(s.a.line_stop_runs(l).is_empty(), "exact={exact}: no one-way stops after positional end_line_at");
        assert!(!s.a.line_exact_asymmetric(l), "exact={exact}: line stays symmetric after positional end_line_at");
    }
}

/// T-6966 (R36): hover ghosts (`click_path`, `platform_reach_at(..., true)`) carry the click's own `line_polylines`
/// rows track by track, and leave game state untouched.
#[test]
fn t6966_ghost_rows_are_the_clicks_rows() {
    let mut s = crate::track::wasm::test_util::scenes::four_track();
    let a = &mut s.a;
    let snap = |a: &mut TrackApi| {
        (a.save(), a.can_undo(), a.can_redo(), a.issue_text(), a.resolved_offer().is_some(), a.removal_done(), a.kept_gen(), a.w.net.line_broken.clone())
    };
    let row_keys_on = |buf: &[f64], piece: u32| -> std::collections::BTreeSet<u32> {
        let n = buf.first().copied().unwrap_or(0.0) as usize;
        (0..n)
            .filter_map(|k| {
                let r = 1 + k * super::polylines::LINE_STRIDE;
                (buf[r + 3] as u32 == piece).then_some(buf[r + 4] as u32)
            })
            .collect()
    };

    // 1. Express (A, C) hovered at B: tail rows equal line_polylines after the click, on fewer than 4 tracks of `main`.
    let before = snap(a);
    let hover = a.click_path(s.express, s.st_b);
    assert_eq!(snap(a), before, "click_path on express must not mutate game state");
    assert_eq!(super::order_table::with_order(false, || a.toggle_stop(s.express, s.st_b)), 0, "{}", a.issues());
    a.settle_owed();
    let after = a.line_polylines_of(&[s.express]);
    let ghost_rows = super::lines::tail_rows(&hover, 3);
    assert_eq!(ghost_rows, after.as_slice(), "express hover rows must equal post-click rows");
    let keys = row_keys_on(ghost_rows, s.main);
    assert_eq!(keys, row_keys_on(&after, s.main), "express hover tracks on main must equal post-click tracks");
    assert!(!keys.is_empty() && keys.len() < 4, "express must use fewer than all 4 tracks on main, got {keys:?}");
    assert_eq!(a.undo(), 0);
    a.settle_owed();

    // 2. Local hovered at B (a removal): tail rows equal line_polylines after the click.
    let before = snap(a);
    let hover = a.click_path(s.local, s.st_b);
    assert_eq!(snap(a), before, "click_path removal on local must not mutate game state");
    assert_eq!(super::order_table::with_order(false, || a.toggle_stop(s.local, s.st_b)), 0, "{}", a.issues());
    a.settle_owed();
    let after = a.line_polylines_of(&[s.local]);
    assert_eq!(super::lines::tail_rows(&hover, 3), after.as_slice(), "local removal hover rows must equal post-click rows");
    assert_eq!(a.undo(), 0);
    a.settle_owed();

    // 3. Local in exact mode: off and on platform circles at B match post-click rows and path=false reach numbers.
    assert_eq!(a.set_line_exact(s.local, true), 0, "{}", a.issues());
    a.settle_owed();
    let plats: Vec<(u8, u32, bool)> = a
        .line_platforms(s.local)
        .chunks_exact(7)
        .filter(|r| r[0] as u32 == s.st_b && r[4] as u32 != super::platforms::ANY_PLACE)
        .map(|r| (r[1] as u8, r[4] as u32, r[3] == 1.0))
        .collect();
    let off = plats
        .iter()
        .copied()
        .find(|&(side, place, on)| !on && a.platform_reach_at(s.local, s.st_b, side, place, false).get(2) == Some(&1.0))
        .expect("expected a reachable off platform circle at B");
    let on = plats.iter().copied().find(|&(_, _, on)| on).expect("expected an on platform circle at B");
    for (label, (side, place, _)) in [("off", off), ("on", on)] {
        let before = snap(a);
        let plain = a.platform_reach_at(s.local, s.st_b, side, place, false);
        assert_eq!(snap(a), before, "platform_reach_at(false) ({label}) must not mutate game state");
        let with_path = a.platform_reach_at(s.local, s.st_b, side, place, true);
        assert_eq!(snap(a), before, "platform_reach_at(true) ({label}) must not mutate game state");
        assert_eq!(&with_path[..6], plain.as_slice(), "reach numbers ({label}) must match path=false");
        assert_eq!(a.platform_stop(s.local, s.st_b, side as u32, place), 0, "{label}: {}", a.issues());
        a.settle_owed();
        let after = a.line_polylines_of(&[s.local]);
        assert_eq!(super::lines::tail_rows(&with_path, 6), after.as_slice(), "platform ({label}) hover rows must equal post-click rows");
        assert_eq!(a.undo(), 0);
        a.settle_owed();
    }

    // 4. A circle with several numbers names the stop its click takes off: each stop's hover shows that stop gone.
    for run in 0..2 {
        for idx in 0..a.w.net.line_runs(s.local)[run].len() as u32 {
            let before = snap(a);
            let hover = a.drop_stop_path(s.local, run as u32, idx);
            assert_eq!(snap(a), before, "drop_stop_path must not mutate game state");
            assert_eq!(a.remove_exact_stop(s.local, run as u32, idx), 0, "{}", a.issues());
            a.settle_owed();
            assert_eq!(super::lines::tail_rows(&hover, 3), a.line_polylines_of(&[s.local]).as_slice(), "stop {idx} of run {run}: hover rows must equal post-click rows");
            assert_eq!(a.undo(), 0);
            a.settle_owed();
        }
    }
}

/// T-7163: `toggle_stop` and `platform_stop` record `insert_tier`'s `(tier, node)` in `last_click_tier`,
/// matching `click_path` on a new reversal, resetting on removal, and untouched by dry runs.
#[test]
fn t7163_stop_click_reports_new_reversal_tier() {
    let mut a = TrackApi::new(0.0, 0.0, true);
    let main = [0.0, 0.0, 0.0, 6000.0, 0.0, 0.0];
    assert_eq!(a.add_route(&[0.0, 0.0, main[0], main[1], main[2], 0.0, 0.0, main[3], main[4], main[5]], &[], 1, false), 0, "{}", a.issues());
    let main_e = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e)).unwrap();
    // Facing-back single-track branch off the main line east of A, requiring a reversal at B to reach Z.
    assert_eq!(a.add_route(&[2.0, main_e as f64, 4200.0, 0.0, 0.0, 0.0, 0.0, 2600.0, -1200.0, 0.0], &[], 1, false), 0, "{}", a.issues());
    let place_st = |a: &mut TrackApi, x: f64, y: f64, name: &str| {
        let e = super::test_util::scenes::piece_near(a, x, y);
        assert_eq!(a.add_station(2, e, x, y, 200, name.into()), 0, "{name}: {}", a.issues());
        a.last_stations()[0]
    };
    let st_a = place_st(&mut a, 1000.0, 0.0, "A");
    let st_b = place_st(&mut a, 5200.0, 0.0, "B");
    let st_z = place_st(&mut a, 3100.0, -825.0, "Z");
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &[st_a, st_b], 6, 4, 2, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());

    // Dry run (`click_path`) reports tier 4 at B and leaves `last_click_tier` untouched.
    let hover = a.click_path(l, st_z);
    assert_eq!(hover[0], 4.0, "expected tier 4 from click_path, got {hover:?}");
    assert_eq!(hover[1], st_b as f64, "expected reversal at B from click_path");
    assert_eq!(a.last_click_tier(), vec![-1.0, -1.0]);

    // Real `toggle_stop` records the same `(4, B)` pair.
    assert_eq!(a.toggle_stop(l, st_z), 0, "{}", a.issues());
    assert_eq!(a.last_click_tier(), vec![4.0, st_b as f64]);

    // A dry run after the click does not clobber `last_click_tier`.
    let _ = a.click_path(l, st_z);
    assert_eq!(a.last_click_tier(), vec![4.0, st_b as f64]);

    // Removing the stop via `toggle_stop` resets `last_click_tier`.
    assert_eq!(a.toggle_stop(l, st_z), 0, "{}", a.issues());
    assert_eq!(a.last_click_tier(), vec![-1.0, -1.0]);

    // Adding the stop via `platform_stop` also records `(4, B)`.
    let plat = a.line_platforms(l).chunks_exact(7)
        .find(|r| r[0] as u32 == st_z && r[4] as u32 != super::platforms::ANY_PLACE)
        .map(|r| (r[1] as u32, r[4] as u32))
        .expect("platform at Z");
    assert_eq!(a.platform_stop(l, st_z, plat.0, plat.1), 0, "{}", a.issues());
    assert_eq!(a.last_click_tier(), vec![4.0, st_b as f64]);
    assert_eq!(a.toggle_stop(l, st_z), 0, "{}", a.issues());

    // A waypoint on the branch does too, as its hover says.
    let branch = super::test_util::scenes::piece_near(&a, 3100.0, -825.0);
    let hover = a.via_path(l, branch, 0, 0.5);
    assert_eq!(a.add_line_via(l, branch, 0, 0.5), 0, "{}", a.issues());
    assert_eq!(a.last_click_tier(), &hover[..2]);
    assert_eq!(hover[0], 4.0, "{hover:?}");
    assert_eq!(a.undo(), 0);

    // Z added from B's row of the stop list goes on the way back: trains turn at B, the end, as they did before.
    assert_eq!(a.set_line_exact(l, true), 0, "{}", a.issues());
    assert_eq!(a.add_exact_stop_after(l, 0, 1, st_z, 2, 255, None), 0, "{}", a.issues());
    assert_eq!(a.last_click_tier(), vec![1.0, -1.0]);
}

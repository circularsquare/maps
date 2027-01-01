use crate::track::wasm::test_util::lay_piece;
use super::platpic::PICTURE_ROW;
use super::*;
use crate::track::tests::{edge, node, station, world};
use crate::track::wasm::test_util::{api_bare as api, ones_at, tool_station, place_of};

/// T-6486: stop list edits keep the pick of every stop they keep.
fn picks_survive_stop_list_edits() {
    use crate::track::compile::{WAY_AB, WAY_BA};
    use crate::track::runs::RunStop;
    use crate::track::wasm::test_util::{live, scenes};

    let ring = scenes::double_ring();
    let (mut t, a, c, d) = (ring.a, ring.st_a, ring.st_b, ring.st_c);
    for e in live(&t) {
        assert_eq!(t.set_tracks_way(&[e, e], &[0, 1], &[WAY_AB | WAY_BA; 2]), 0, "{}", t.issues());
    }
    // Both A and C need a way onto their other platform and back without moving B's pick.
    let edge = scenes::piece_near(&t, -180.0, 1500.0);
    assert_eq!(t.add_station_as(3, edge, -180.0, 1500.0, 120, "Passed".into(), scenes::TEMPLATE_SIDE, 2, -180.0, 1500.0), 0, "{}", t.issues());
    let b = scenes::station_named(&t, "Passed");
    for (x, dy) in [(-1450.0, 2.0), (-1200.0, -2.0), (-650.0, 2.0), (-430.0, -2.0),
                    (150.0, 2.0), (400.0, -2.0), (1000.0, 2.0), (1250.0, -2.0)] {
        let e = scenes::piece_near(&t, x, 1500.0) as f64;
        t.set_route_join(&[x, 1500.0 + dy, x + 100.0, 1500.0 - dy]);
        assert_eq!(t.add_route(&[2.0, e, x, 1500.0, 0.0, 2.0, e, x + 100.0, 1500.0, 0.0], &[], 1, false), 0, "{}", t.issues());
    }
    t.set_route_join(&[]);
    assert_eq!(t.construct_all(), 0, "{}", t.issues());
    let l = t.new_line_id();
    assert_eq!(t.set_line_with_trains(l, &[a, c, d], 4, 2, 0, 0, 0, "L".into()), 0, "{}", t.issues());
    assert_eq!(t.set_line_exact(l, true), 0, "{}", t.issues());
    let passed = t.passed_stations(l);
    assert!(passed.chunks_exact(2).any(|pair| pair == [0.0, b as f64]), "{passed:?}, B={b}");
    assert_eq!(t.one_way_stop(l, c), 0, "{}", t.issues());
    let at_c = *t.w.net.line_runs(l).iter().flatten().find(|s| s.node == c && s.one).expect("C is one-way");
    t.set_auto_crossovers(true);
    let pick_other = |t: &mut TrackApi, stop: RunStop| {
        let other = t.w.net.side_places(stop.node, stop.side).into_iter().find(|&p| Some(p) != stop.place).expect("second platform");
        let result = t.platform_stop(l, stop.node, stop.side as u32, other as u32);
        if t.crossover_offer_info().is_empty() {
            assert_eq!(result, 0, "{}", t.issues());
        } else {
            assert_eq!(t.accept_crossover_offer(), 0, "{}", t.issues());
        }
        if t.blueprint_cost() > 0.0 {
            assert_eq!(t.construct_all(), 0, "{}", t.issues());
        }
        assert_eq!(t.platform_stop(l, stop.node, stop.side as u32, stop.place.unwrap() as u32), 0, "{}", t.issues());
        let picked = RunStop { place: Some(other), ..stop };
        assert!(t.w.net.line_runs(l).iter().any(|run| run[1..].contains(&picked)));
        picked
    };
    let picked = pick_other(&mut t, at_c);
    let edit = |t: &mut TrackApi, stops: &[u32]| {
        let before = t.w.net.line_runs(l).clone();
        assert_eq!(t.set_stops(l, stops), 0, "{stops:?}: {}", t.issues());
        assert!(t.line_running(l), "{stops:?}");
        assert_eq!(t.line_stops(l), stops);
        let after = t.w.net.line_runs(l);
        let visits: Vec<_> = after.iter().flatten().filter(|s| s.node == c).copied().collect();
        assert_eq!(visits, [picked], "{stops:?}");
        for (r, (old, run)) in before.iter().zip(after).enumerate() {
            assert!(run.iter().any(|s| s.node == b));
            let open = stops.first() != stops.last();
            if open {
                let arriving = after[1 - r].last().unwrap();
                assert_eq!(run[0], RunStop { pin: crate::track::runs::Pin::Auto, ..*arriving });
            }
            for (i, s) in old.iter().enumerate().filter(|(_, s)| s.is_pinned()) {
                // A run starts at the platform the other one ends at.
                if crate::track::runs::lap_start(old, i) || (open && run[0].node == s.node) {
                    continue;
                }
                assert!(run[1..].contains(s), "{stops:?} lost {s:?} going from {before:?} to {after:?}");
            }
            assert!(run.iter().skip(usize::from(open)).all(|s| s.is_pinned()), "{run:?}");
        }
    };
    let open = [a, b, c, d];
    let circle = [a, b, c, d, a];
    edit(&mut t, &open);
    let at_a = *t.w.net.line_runs(l)[1].last().unwrap();
    assert_eq!(at_a.node, a);
    let picked_a = pick_other(&mut t, at_a);
    for stops in [&circle[..], &open, &circle] {
        edit(&mut t, stops);
        assert_eq!(t.w.net.line_runs(l)[1].last(), Some(&picked_a));
    }
    edit(&mut t, &[b, c, d, a]);
    let reopened = t.w.net.line_runs(l);
    let arrival = reopened[0].last().unwrap();
    assert_eq!((arrival.node, arrival.side, arrival.is_pinned()), (a, 0, true));
    assert!(reopened[1][0].same_plat(arrival));
}

/// Test helper replacing the deleted `TrackApi::set_exact_back_stops`.
fn set_exact_back_stops(t: &mut TrackApi, id: u32, back_stops: &[u32]) -> u32 {
    let net = &t.w.net;
    let Some(mut d) = net.line_data(id) else { return 1 };
    if !d.exact || d.bus.is_some() || d.ferry.is_some() || net.line_runs_once(id) || back_stops.len() < 2 {
        return 1;
    }
    d.circuit.update_runs(net, |runs| runs[1] = back_stops.iter().map(|&s| crate::track::runs::RunStop::auto(s)).collect());
    if !crate::track::net::CycleInput::on_track(net, id, &mut d, crate::track::net::View::Planned) { return 1; }
    d.circuit.update_runs(&t.w.net, |runs| for rs in &mut runs[1] {
        rs.pin = crate::track::runs::Pin::Pinned;
    });
    t.run(Op::Line { id, data: Some(d) })
}

/// Test helper replacing the deleted `TrackApi::set_exact_runs`.
pub(in crate::track::wasm) fn set_exact_runs(t: &mut TrackApi, id: u32, fwd_stops: &[u32], back_stops: &[u32]) -> u32 {
    let net = &t.w.net;
    let Some(mut d) = net.line_data(id) else { return 1 };
    if !d.exact || d.bus.is_some() || d.ferry.is_some() || fwd_stops.len() < 2 || back_stops.len() < 2 {
        return 1;
    }
    d.circuit.set_runs(net, [fwd_stops, back_stops].map(|stops| stops.iter().map(|&s| crate::track::runs::RunStop::auto(s)).collect()));
    if !crate::track::net::CycleInput::on_track(net, id, &mut d, crate::track::net::View::Planned) { return 1; }
    d.circuit.each_stop(|rs| rs.pin = crate::track::runs::Pin::Pinned);
    t.run(Op::Line { id, data: Some(d) })
}

/// R18: a line whose ways list other stops keeps running where one way's platform is in blueprint and the other way
/// stops at a built one there; one whose only stop there is the blueprint waits for Construct.
#[test]
fn t7508_a_blueprint_platform_the_other_way_does_without_stops_no_line() {
    use crate::track::net::PlatformAt;
    use crate::track::wasm::test_util::scenes;
    let mut s = scenes::straight(2, 4000.0, &[(400.0, "A"), (3000.0, "C"), (3600.0, "B")]);
    let (t, [a, c, b]) = (&mut s.a, [s.stations[0], s.stations[1], s.stations[2]]);
    t.set_station_one(&[1500.0, -10.0]);
    assert_eq!(t.add_station(2, scenes::piece_near(t, 1500.0, 0.0), 1500.0, 0.0, 120, "M".into()), 0, "{}", t.issue_text());
    t.set_station_one(&[]);
    let m = scenes::station_named(t, "M");
    let exact_line = |t: &mut TrackApi, out: &[u32], back: &[u32]| {
        let l = t.new_line_id();
        assert_eq!(t.set_line_with_trains(l, out, 4, 2, 0, 0, 0, "L".into()), 0, "{}", t.issue_text());
        assert_eq!(t.set_line_exact(l, true), 0, "{}", t.issue_text());
        assert_eq!(set_exact_runs(t, l, out, back), 0, "{}", t.issue_text());
        assert!(t.w.net.exact_asymmetric(l) && t.w.net.line_run_stops(l)[0] == out, "premise: its ways list other stops");
        l
    };

    let l = exact_line(t, &[a, m, c, b], &[b, a]);
    assert_eq!(t.construct_all(), 0, "{}", t.issue_text());
    let picture = t.station_picture(m);
    let keys = [picture[8] as u8, picture[7 + PICTURE_ROW + picture[14] as usize + 1] as u8];
    let built = t.w.net.node_platforms(m).find_map(|x| x.1.at()).map(|PlatformAt::On { key, .. }| key).unwrap();
    let other = usize::from(keys[0] == built);
    assert_eq!(t.add_station_platform(m, keys[other], picture[0], 1 - other as u8, other as u8), 0, "{}", t.issue_text());
    assert!(t.w.net.has_blueprint_platforms(m) && t.w.net.line_constructed(l), "premise: the line only goes by the blueprint");
    assert_eq!(set_exact_back_stops(t, l, &[b, m, a]), 0, "{}", t.issue_text());
    assert!(t.w.net.line_constructed(l), "its other way stops at M's built platform");

    let waits = exact_line(t, &[b, m, a], &[a, c, b]);
    assert!(!t.w.net.line_constructed(waits), "its only stop at M is on the blueprint");
    assert_eq!(t.construct_all(), 0, "{}", t.issue_text());
    assert!([l, waits].iter().all(|&l| t.w.net.line_constructed(l)));

    // Cut where a station is left out, both lines it becomes keep the stops of each way.
    let mut s = scenes::straight(2, 10000.0, &[(500.0, "A1"), (1900.0, "A2"), (3300.0, "A3"), (4700.0, "B"), (6100.0, "C1"), (7500.0, "C2"), (8900.0, "C3")]);
    let (t, st) = (&mut s.a, s.stations.clone());
    let l = exact_line(t, &st, &[st[6], st[4], st[3], st[2], st[0]]);
    t.construct_all();
    assert!(t.w.svc.lines[l as usize].running, "premise: {:?}", t.w.net.check_line(l));
    t.cut_regions(&[st[3]]).unwrap();
    let net = &t.w.net;
    let lines: Vec<u32> = (0..net.line_count() as u32).filter(|&l| net.line_ok(l)).collect();
    assert_eq!(lines.iter().map(|&l| net.line_run_stops(l).to_vec()).collect::<Vec<_>>(), [
        vec![vec![st[0], st[1], st[2]], vec![st[2], st[0]]],
        vec![vec![st[4], st[5], st[6]], vec![st[6], st[4]]],
    ]);
    assert!(lines.iter().all(|&l| net.line_exact[l as usize] && t.w.svc.lines[l as usize].running));

    // Switched back from exact stops, a line keeps its stop at a platform in blueprint over save and load, though the
    // station's other track, constructed and quicker, serves that way.
    use crate::track::wasm::test_util::{api_rich, at_node, ends, free, node_near};
    let mut a = api_rich();
    let k = a.w.net.k_at(0.0);
    for (x0, x1) in [(0.0, 1500.0), (4500.0, 6000.0)] {
        assert_eq!(a.add_route(&ends(free(x0, 0.0), free(x1, 0.0)), &[], 1, false), 0, "{}", a.issue_text());
    }
    let (j0, j1) = (node_near(&a, 1500.0, 0.0), node_near(&a, 4500.0, 0.0));
    let detour = [2100.0, -300.0, 300.0, 0.0, 2700.0, -6.0 * k, 300.0, 0.0, 3300.0, -6.0 * k, 300.0, 0.0, 3900.0, -300.0, 300.0, 0.0];
    assert_eq!(a.add_route(&ends(at_node(&a, j0), at_node(&a, j1)), &detour, 2, false), 0, "{}", a.issue_text());
    assert_eq!(a.add_route(&ends(at_node(&a, j0), at_node(&a, j1)), &[], 1, false), 0, "{}", a.issue_text());
    let [double, single] = [-6.0 * k, 0.0].map(|y| scenes::piece_near(&a, 3000.0, y));
    assert_eq!([double, single].map(|e| a.w.net.edge_tracks[e as usize]), [2, 1], "premise: a double and a single side by side");
    assert_eq!(a.set_edges_oneway(&[single], &[3]), 0, "{}", a.issue_text());
    for (x, name) in [(500.0, "P"), (5500.0, "Q")] {
        let e = scenes::piece_near(&a, x, 0.0);
        assert_eq!(a.add_station_as(3, e, x, 0.0, 60, name.into(), scenes::TEMPLATE_SINGLE, 1, x, 0.0), 0, "{}", a.issue_text());
    }
    let (p, q) = (scenes::station_named(&a, "P"), scenes::station_named(&a, "Q"));
    let mut platform = |e: u32, y: f64, py: f64| {
        assert_eq!(a.add_station_as(3, e, 3000.0, y, 60, "N".into(), scenes::TEMPLATE_SINGLE, 2, 3000.0, py), 0, "{}", a.issue_text());
        a.last_stations()[0]
    };
    let n = platform(double, -6.0 * k, -4.0 * k);
    platform(single, 0.0, 0.0);
    assert_eq!(a.construct_all(), 0, "{}", a.issue_text());
    // (the first platform pushes the double's south track 6 m out)
    assert_eq!(a.add_station_as(3, double, 3000.0, -6.0 * k, 60, "N".into(), scenes::TEMPLATE_SINGLE, 2, 3000.0, -14.0 * k), 0, "{}", a.issue_text());
    let net = &a.w.net;
    assert!(net.has_blueprint_platforms(n) && net.way_limited(n) && !net.one_way_station(n), "premise: one way constructed, one planned, and the station's other track serves both");
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &[p, n, q], 4, 2, 0, 0, 0, "L".into()), 0, "{}", a.issue_text());
    assert_eq!(a.set_line_exact(l, true), 0, "{}", a.issue_text());
    assert_eq!(set_exact_runs(&mut a, l, &[p, n, q], &[q, n, p]), 0, "{}", a.issue_text());
    assert_eq!(a.set_line_exact(l, false), 0, "{}", a.issue_text());
    let runs = a.w.net.line_runs(l).clone();
    assert!(runs.iter().all(|r| r.iter().any(|s| s.node == n && s.serves == n && !s.is_pinned())), "premise: both ways stop at the double: {runs:?}");
    let mut b = api_rich();
    assert!(b.load(&a.save()));
    assert_eq!(b.w.net.line_runs(l), &runs, "as saved");
}

/// T-8065: a way back with stops of its own turns at a platform still to be built, where the way out has one that is: on
/// built track the line runs on, and passes that stop on the way back.
fn a_way_back_turning_at_a_platform_to_build_runs_on() {
    use super::test_util::scenes::{piece_near, station_named, straight};
    // a stem from 0 to 2000 with S near its end; both branches join it from the west
    let mut a = straight(2, 2000.0, &[]).a;
    let e = piece_near(&a, 1000.0, 0.0);
    assert_eq!(a.set_tracks_way(&[e, e], &[0, 1], &[3, 3]), 0, "{}", a.issues());
    let j = (0..a.w.net.node_count() as u32).find(|&n| a.w.net.node_ok(n) && a.w.net.node_x[n as usize].abs() < 1.0).unwrap();
    for y in [900.0, -900.0] {
        let ends = [1.0, j as f64, 0.0, 0.0, 0.0, 0.0, 0.0, -4000.0, y, 0.0];
        assert_eq!(a.add_route(&ends, &[-1500.0, y / 3.0, 0.0, 0.0], 2, false), 0, "{}", a.issues());
    }
    let [west, end, side, stem] = [(-3500.0, 900.0, "A"), (-3500.0, -900.0, "B"), (-2500.0, 650.0, "C"), (1700.0, 0.0, "S")].map(|(x, y, name)| {
        if name == "S" { a.set_station_one(&[x, y - 10.0]); }
        assert_eq!(a.add_station(2, piece_near(&a, x, y), x, y, 60, name.into()), 0, "{}", a.issues());
        station_named(&a, name)
    });
    a.set_station_one(&[]);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &[west, side, stem, end], 4, 2, 0, 0, 0, "L".into()), 0, "{}", a.issues());
    assert_eq!(a.set_line_exact(l, true), 0, "{}", a.issues());
    let index = |a: &TrackApi, r: usize, n: u32| a.w.net.line_runs(l)[r].iter().position(|x| x.serves == n).unwrap() as u32;
    let at = index(&a, 0, side);
    assert_eq!(a.take_place(l, place_of(&a, l, 0, at)), 0, "{}", a.issues());

    let places = |a: &TrackApi| [0, 1].map(|r| a.w.net.line_runs(l)[r][index(a, r, stem) as usize].place.unwrap());
    let keys = |a: &TrackApi| a.w.net.station_data(stem).unwrap().at.iter().map(|p| p.place()).collect::<Vec<_>>();
    let built = places(&a)[1];
    let other = 1 - built;
    assert_eq!(keys(&a), [built], "premise: one platform");
    // the way back to the other platform: the first time the track to it is built too
    let turn_at_other = |a: &mut TrackApi| {
        assert_eq!(a.add_station_platform(stem, other, 1.0, 1, 0), 0, "{}", a.issues());
        let before = place_of(a, l, 1, index(a, 1, side));
        assert_eq!(a.put_stop_by(l, before, true, stem, 0, other as u32), 0, "{}", a.issues());
        if let Some(k) = a.w.net.line_runs(l)[1].iter().position(|x| x.serves == stem && x.place == Some(built)) {
            assert_eq!(a.take_place(l, place_of(a, l, 1, k as u32)), 0, "{}", a.issues());
        }
        assert_eq!(places(a), [built, other]);
    };
    turn_at_other(&mut a);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert_eq!(a.set_station_way(stem, 90.0), 0, "{}", a.issues());
    if keys(&a) != [built] { assert_eq!((a.undo(), a.set_station_way(stem, 270.0)), (0, 0), "{}", a.issues()); }
    assert_eq!(keys(&a), [built]);
    turn_at_other(&mut a);
    assert!(a.w.net.exact_asymmetric(l) && a.w.net.has_blueprint_platforms(stem), "premise");
    assert!(a.w.net.line_constructed(l));
    let mut b = api();
    assert!(b.load(&a.save()));
    assert!(b.w.svc.lines[l as usize].running, "{}", b.line_issue(l));
}

/// T-5249: removing or moving a station platform with stopping lines (simple, exact, one-way stop, terminus,
/// and asymmetric exact return) succeeds without refusing, drops or re-assigns affected stops cleanly, leaves
/// unroutable lines broken instead of refusing, and preserves undo/redo.
#[test]
fn t5249_remove_platform_with_stopping_lines() {
    a_way_back_turning_at_a_platform_to_build_runs_on();
    // 1. One-way stop on the removed platform (both exact and simple): drops the stop and reroutes [A, C].
    for exact in [false, true] {
        let mut w = world();
        let a = node(&mut w, 0.0, 0.0, 0);
        let m = node(&mut w, 1500.0, 0.0, 0);
        let b = node(&mut w, 3000.0, 0.0, 0);
        edge(&mut w, a, m, &[], 0).unwrap();
        edge(&mut w, m, b, &[], 0).unwrap();
        for st in [a, m, b] {
            station(&mut w, st, 200);
        }
        let mut t = api();
        t.set_cash(1e9);
        t.w = w;
        let l = t.new_line_id();
        assert_eq!(t.set_line_with_trains(l, &[a, m, b], 6, 4, 2, 0, 0, "L".into()), 0, "{}", t.issues());
        if exact {
            assert_eq!(t.set_line_exact(l, true), 0, "{}", t.issues());
        }
        // Make M a one-way stop (click side 0 off, leaving side 1), then remove side 1's platform.
        assert_eq!(t.platform_stop(l, m, 0, 255), 0, "{}", t.issue_kinds());
        t.settle_owed();
        let kept_side = ones_at(&t.w.net,l).iter().find(|x| x.0 == m).unwrap_or_else(|| panic!("one-way stop on M: exact={exact} ones={:?} runs={:?} path_len={}", ones_at(&t.w.net,l), t.w.net.line_runs(l), t.w.net.line_path(l).len())).1;
        let remove_heading = t.w.net.node_heading[m as usize] + if kept_side == 0 { std::f64::consts::PI } else { 0.0 };
        let before = t.save();
        // Keep the opposite platform (removing `kept_side`): M must drop from line L.
        assert_eq!(t.set_station_way(m, remove_heading), 0, "exact={exact}: {}", t.issue_kinds());
        assert_eq!(t.line_stops(l), vec![a, b], "exact={exact}: one-way stop on removed platform dropped");
        assert!(!t.line_broken(l), "exact={exact}: rerouted cleanly");
        assert_eq!(t.undo(), 0);
        assert_eq!(t.save(), before, "exact={exact}: undo restores platform and one-way stop");
        assert_eq!(t.redo(), 0);
        assert_eq!(t.line_stops(l), vec![a, b], "exact={exact}: redo drops stop again");
    }

    // 2. Exact terminus ending at M westbound: removing westbound platform drops M, leaving [B] with undo/redo.
    {
        let mut w = world();
        let a = node(&mut w, 0.0, 0.0, 0);
        let m = node(&mut w, 1500.0, 0.0, 0);
        let b = node(&mut w, 3000.0, 0.0, 0);
        edge(&mut w, a, m, &[], 0).unwrap();
        edge(&mut w, m, b, &[], 0).unwrap();
        for st in [a, m, b] {
            station(&mut w, st, 200);
        }
        let mut t = api();
        t.set_cash(1e9);
        t.w = w;
        let l = t.new_line_id();
        assert_eq!(t.set_line_with_trains(l, &[b, m], 6, 4, 2, 0, 0, "End".into()), 0, "{}", t.issues());
        assert_eq!(t.set_line_exact(l, true), 0, "{}", t.issues());
        let before = t.save();
        assert_eq!(t.set_station_way(m, 0.0), 0, "{}", t.issue_kinds());
        assert_eq!(t.line_stops(l), vec![b]);
        assert_eq!(t.undo(), 0);
        assert_eq!(t.save(), before);
        assert_eq!(t.redo(), 0);
        assert_eq!(t.line_stops(l), vec![b]);
    }

    // 3. Asymmetric exact line on 2-track corridor: forward [A, M, B], back [B, M, A] with different stops;
    //    removing westbound platform keeps M on forward run and drops M from return run.
    {
        let mut w = world();
        let a = node(&mut w, 0.0, 0.0, 0);
        let m = node(&mut w, 1500.0, 0.0, 0);
        let c = node(&mut w, 2200.0, 0.0, 0);
        let b = node(&mut w, 3000.0, 0.0, 0);
        edge(&mut w, a, m, &[], 0).unwrap();
        edge(&mut w, m, c, &[], 0).unwrap();
        edge(&mut w, c, b, &[], 0).unwrap();
        for st in [a, m, c, b] {
            station(&mut w, st, 200);
        }
        let mut t = api();
        t.set_cash(1e9);
        t.w = w;
        let l = t.new_line_id();
        assert_eq!(t.set_line_with_trains(l, &[a, m, c, b], 6, 4, 2, 0, 0, "Asym".into()), 0, "{}", t.issues());
        assert_eq!(t.construct_all(), 0, "{}", t.issues());
        assert_eq!(t.set_line_exact(l, true), 0, "{}", t.issues());
        assert_eq!(set_exact_back_stops(&mut t, l, &[b, m, a]), 0, "{}", t.issues());
        let before = t.save();
        // Keep eastbound platform at M (remove westbound): forward keeps M, return drops M -> [B, A].
        assert_eq!(t.set_station_way(m, 0.0), 0, "{}", t.issue_kinds());
        assert_eq!(t.line_stops(l), vec![a, m, c, b]);
        assert_eq!(t.line_back_run_stops(l), vec![b, a]);
        assert!(!t.line_broken(l));
        assert_eq!(t.undo(), 0);
        assert_eq!(t.save(), before);
    }

    // 4. Moving a platform (`move_platform`) off an exact line's track on a 4-track station succeeds,
    //    re-assigning or dropping cleanly, and undo restores it.
    {
        use super::draw::TEMPLATE_SIDE;
        let mut b = api();
        b.set_cash(1e9);
        assert_eq!(b.add_route(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 4000.0, 0.0, 0.0], &[], 4, false), 0, "{}", b.issues());
        let e4 = (0..b.w.net.edge_count() as u32).find(|&e| b.w.net.edge_ok(e)).unwrap();
        for (x, name) in [(600.0, "A"), (2000.0, "B"), (3400.0, "C")] {
            assert_eq!(b.add_station_as(3, e4, x, 0.0, 120, name.into(), TEMPLATE_SIDE, 4, x, 0.0), 0, "{}", b.issues());
        }
        let st_near = |api: &TrackApi, x: f64| {
            let net = &api.w.net;
            (0..net.node_count() as u32)
                .filter(|&n| net.node_ok(n) && net.is_station(n))
                .min_by(|&p, &q| (net.node_x[p as usize] - x).abs().total_cmp(&(net.node_x[q as usize] - x).abs()))
                .unwrap()
        };
        let (sa, sb, sc) = (st_near(&b, 600.0), st_near(&b, 2000.0), st_near(&b, 3400.0));
        // Place a 2-platform station at B? Actually sb has 4 platforms; test a 2-platform anchor on 4-track:
        assert_eq!(b.remove_station(sb), 0, "{}", b.issues());
        let e4 = b.w.net.anchor_of(sa).unwrap().0;
        assert_eq!(b.add_station_as(3, e4, 2000.0, 0.0, 120, "B".into(), TEMPLATE_SIDE, 2, 2000.0, 0.0), 0, "{}", b.issues());
        let sb = st_near(&b, 2000.0);
        let l = b.new_line_id();
        assert_eq!(b.set_line_with_trains(l, &[sa, sb, sc], 6, 4, 2, 0, 0, "Q".into()), 0, "{}", b.issues());
        assert_eq!(b.set_line_exact(l, true), 0, "{}", b.issues());
        // Find an occupied platform at sb and an empty track key on the same piece
        let pic = b.station_picture(sb);
        let right = pic[0];
        let mut plat_id = None;
        let mut empty_key = None;
        let mut k = 2;
        for _ in 0..pic[1] as usize {
            let st = pic[k] as u32;
            let rows = pic[k + 4] as usize;
            k += 5;
            for _ in 0..rows {
                let key = pic[k + 1] as u8;
                let pid = pic[k + 3];
                let nl = pic[k + 7] as usize;
                if st == sb {
                    if pid >= 0.0 && nl > 0 && plat_id.is_none() {
                        plat_id = Some(pid as u32);
                    }
                    if pid < 0.0 && empty_key.is_none() {
                        empty_key = Some(key);
                    }
                }
                k += PICTURE_ROW + nl;
            }
        }
        let (pid, ek) = (plat_id.expect("platform with stopping line"), empty_key.expect("empty track at 4-track station"));
        let before = b.save();
        assert_eq!(b.move_platform(sb, pid, ek, right, 1, 0), 0, "moving platform with exact line succeeds: {}", b.issue_kinds());
        assert_eq!(b.undo(), 0);
        assert_eq!(b.save(), before, "undo restores moved platform and exact line");
    }

    // 5. [A, M, B] reverses at M. Removing its eastbound platform drops M and leaves [A, B] broken:
    //    N serves both tracks beyond M, so the line cannot turn at the far end. N is not a stop.
    //    T-8487 must revisit this setup if shunts can pass M: N starts 310 m from J, beyond a 240 m shunt.
    {
        use crate::track::net::{PlatformAt, PlatformsAt, Where};
        let mut w = world();
        let a = node(&mut w, 0.0, 0.0, 0);
        let j = node(&mut w, 1500.0, 0.0, 0);
        let b = node(&mut w, 0.0, 1200.0, 0);
        let m = node(&mut w, 1700.0, 0.0, 0);
        let n = node(&mut w, 1910.0, 0.0, 0);
        let c = node(&mut w, 3500.0, 0.0, 0);
        edge(&mut w, a, j, &[], 0).unwrap();
        edge(&mut w, b, j, &[(800.0, 1200.0), (800.0, 0.0)], 0).unwrap();
        let ejm = edge(&mut w, j, m, &[], 0).unwrap();
        let emn = edge(&mut w, m, n, &[], 0).unwrap();
        let enc = edge(&mut w, n, c, &[], 0).unwrap();
        for st in [a, b, m, n] {
            station(&mut w, st, 200);
        }
        for (node, piece) in [(m, ejm), (n, emn)] {
            let mut d = w.net.station_data(node).unwrap();
            d.at = PlatformsAt([0, 1].map(|key| PlatformAt::On { piece, key, along: Where::End(1), face: 0 }).to_vec());
            w.apply(Op::Station { node, data: Some(d) }).unwrap();
        }
        let rh = w.net.right_hand;
        let mut djm = w.net.edge_data(ejm).unwrap();
        djm.tracks.set_slot_way(0, 2, rh);
        djm.tracks.set_slot_way(1, 3, rh);
        w.apply(lay_piece(&w.net, ejm, djm)).unwrap();
        for e in [emn, enc] {
            let mut d = w.net.edge_data(e).unwrap();
            d.tracks.set_slot_way(0, 1, rh);
            d.tracks.set_slot_way(1, 1, rh);
            w.apply(lay_piece(&w.net, e, d)).unwrap();
        }
        let span = |s: u32| {
            let x = w.net.node_x[s as usize];
            let reach = w.net.platform_reach(s);
            (x - reach, x + reach)
        };
        assert_eq!([span(m), span(n)], [(1600.0, 1800.0), (1810.0, 2010.0)]);
        let mut t = api();
        t.set_cash(1e9);
        t.w = w;
        let l = t.new_line_id();
        assert_eq!(t.set_line_with_trains(l, &[a, m, b], 6, 4, 2, 0, 0, "Rev".into()), 0, "{}", t.issues());
        assert!(!t.line_broken(l), "{}", t.line_issue(l));
        assert_eq!(t.set_line_exact(l, true), 0, "{}", t.issues());
        let before = t.save();
        // M is a reversal stop arriving eastbound: keep westbound platform (PI), removing eastbound platform.
        assert_eq!(t.set_station_way(m, std::f64::consts::PI), 0, "platform removal succeeds even if line becomes broken: {}", t.issue_kinds());
        assert_eq!(t.line_stops(l), vec![a, b], "M dropped from stops");
        assert!(t.line_broken(l), "no route A->B without reversing at M: line left broken, path {:?}, back {:?}", t.line_path(l), t.line_back_path(l));
        assert_eq!(t.undo(), 0);
        assert_eq!(t.save(), before, "undo restores platform and unbroken line");
        assert!(!t.line_broken(l));
    }
}

pub(super) fn t5348_corridor(exact: bool) -> (TrackApi, u32, [u32; 5]) {
    use super::draw::TEMPLATE_SIDE;
    let mut t = api();
    t.set_auto_crossovers(true);
    t.set_cash(1e9);
    assert_eq!(t.add_route(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 3200.0, 0.0, 0.0], &[], 2, false), 0, "exact={exact}: {}", t.issues());
    let e = (0..t.w.net.edge_count() as u32).find(|&e| t.w.net.edge_ok(e)).unwrap();
    // A at 400, B at 1000, C at 1130 (10 m gap from B), D at 1260 (10 m gap from C), E at 2500.
    // L1 turns back at E; L2 stops at [A, C] and turns back via distant E (so L2's return run passes D on the return track).
    for (x, name) in [(400.0, "A"), (1000.0, "B"), (1130.0, "C"), (1260.0, "D"), (2500.0, "E")] {
        assert_eq!(t.add_station_as(3, e, x, 0.0, 120, name.into(), TEMPLATE_SIDE, 2, x, 0.0), 0, "exact={exact} {name}: {}", t.issues());
    }
    let st = |api: &TrackApi, name: &str| {
        (0..api.w.net.node_count() as u32)
            .find(|&n| api.w.net.node_ok(n) && api.w.net.is_station(n) && api.w.net.station_name(n) == name)
            .unwrap()
    };
    let (na, nb, nc, nd, ne) = (st(&t, "A"), st(&t, "B"), st(&t, "C"), st(&t, "D"), st(&t, "E"));
    let l1 = t.new_line_id();
    assert_eq!(t.set_line_with_trains(l1, &[na, ne], 4, 2, 0, 0, 0, "L1".into()), 0, "exact={exact}: {}", t.issues());
    let l2 = t.new_line_id();
    assert_eq!(t.set_line_with_trains(l2, &[na, nc], 4, 2, 0, 0, 0, "L2".into()), 0, "exact={exact}: {}", t.issues());
    if exact {
        assert_eq!(t.set_line_exact(l2, true), 0, "{}", t.issues());
    }
    (t, l2, [na, nb, nc, nd, ne])
}

/// T-5348: (1) adding a platform that an open line's return run (`back_run`) already traverses succeeds in both
/// non-exact and exact modes without returning `LinePath` ("No route to this platform");
/// (2) `platform_reach` (`can_platform_stop`) matches `platform_stop` across all unstopped platforms of a corridor,
/// never lighting a circle as clickable (`Ok`) that then refuses on click.
#[test]
fn t5348_passed_through_return_platform_and_reach_parity() {
    for exact in [false, true] {
        let (mut t, l2, [_, nb, _, nd, ne]) = t5348_corridor(exact);
        let ret_path = t.w.net.back_path(l2).expect("L2 has a return run");
        // Find the return-direction platform (side, place) at D that `ret_path` literally passes through.
        let mut d_ret_plat: Option<(u8, u8)> = None;
        for &pe in &ret_path {
            let (_, to) = t.w.net.path_nodes(pe);
            if to == nd {
                if let (Some(side), Some(tr)) = (t.w.net.arrive_side(pe), t.w.net.track_of(pe)) {
                    if let Some(place) = t.w.net.arrive_place(nd, side, tr) {
                        // Prefer the return-bound pass (side heading back toward A, i.e., side == 1 on eastbound->westbound).
                        d_ret_plat = Some((side, place));
                    }
                }
            }
        }
        let (ret_side, ret_place) = d_ret_plat.expect("L2 return run must pass through D");

        // 1. Hover/click parity across all unstopped platforms of B, D, E before mutating (`why == 1` is `PlatReach::Ok`).
        for &station in &[nb, nd, ne] {
            let reach = t.platform_reach(l2, station);
            let rows: Vec<(u8, u32, u32)> = reach.chunks_exact(REACH_STRIDE).map(|r| (r[0] as u8, r[1] as u32, r[2] as u32)).collect();
            for (side, place, why) in rows {
                let res = t.platform_stop(l2, station, side as u32, place);
                if why == 1 {
                    assert_eq!(res, 0, "exact={exact} st={station} side={side} place={place}: platform_reach said Ok, but platform_stop failed: {}", t.issues());
                    assert_eq!(t.undo(), 0, "undo after parity check");
                } else {
                    assert_ne!(res, 0, "exact={exact} st={station} side={side} place={place}: platform_reach said {why}, but platform_stop succeeded");
                }
            }
        }

        // 2. Clicking the passed-through return platform at D must be reported Ok (`1`) and succeed!
        let reach_d = t.platform_reach(l2, nd);
        let d_why = reach_d
            .chunks_exact(REACH_STRIDE)
            .find(|r| r[0] as u8 == ret_side && r[1] as u8 == ret_place)
            .map(|r| r[2] as u32);
        assert_eq!(d_why, Some(1), "exact={exact}: passed-through return platform at D must report Ok (1) in platform_reach");
        assert_eq!(t.platform_stop(l2, nd, ret_side as u32, ret_place as u32), 0, "exact={exact}: {}", t.issues());
        assert!(!t.line_broken(l2), "exact={exact}: line runs after adding passed-through return platform at D");
        let ret_stops = t.w.net.back_path(l2).map(|_| t.w.net.back_rows(l2)).unwrap_or_else(|| {
            panic!(
                "exact={exact}: return run after adding D (stops={:?}, path_len={}, ex={:?}, line_back={}, check_line={:?})",
                t.w.net.line_stops(l2),
                t.w.net.line_path(l2).len(),
                t.w.net.line_runs(l2),
                t.w.net.line_back[l2 as usize].is_some(),
                t.w.net.check_line(l2).is_ok(),
            )
        });
        assert!(ret_stops.contains(&nd), "exact={exact}: return run now stops at D: {ret_stops:?}");
    }
}

/// T-5669: a part-built asymmetric exact line stays Planned until constructed, then runs its stored asymmetric return.
#[test]
fn a_part_built_asymmetric_exact_line_waits_for_construct() {
    use crate::track::wasm::test_util::{
        at_node, ends, free,
        scenes::{double_line, piece_near, station_named, TEMPLATE_SIDE},
    };
    let mut s = double_line();
    // Extend double track past East as blueprint track and add a planned station Far.
    assert_eq!(s.a.add_route(&ends(at_node(&s.a, s.east_end), free(4500.0, 0.0)), &[], 2, false), 0, "{}", s.a.issues());
    let ext = piece_near(&s.a, 4200.0, 0.0);
    assert_eq!(s.a.add_station_as(3, ext, 4200.0, 0.0, 120, "Far".into(), TEMPLATE_SIDE, 2, 4200.0, 0.0), 0, "{}", s.a.issues());
    let far = station_named(&s.a, "Far");
    let l = s.line;
    assert_eq!(s.a.set_line_with_trains(l, &[s.west, s.mid, s.east, far], 4, 2, 1, 0, 0, "L".into()), 0, "{}", s.a.issues());
    assert_eq!(s.a.set_line_exact(l, true), 0, "{}", s.a.issues());
    assert_eq!(set_exact_back_stops(&mut s.a, l, &[far, s.east, s.west]), 0, "{}", s.a.issues());

    // Premise: part-built asymmetric exact line whose stored return skips Mid; not wholly built so Planned until Construct.
    assert!(!s.a.line_broken(l), "premise: line is not broken");
    assert!(!s.a.w.net.line_constructed(l), "premise: line has unbuilt Far extension");
    assert!(s.a.w.net.exact_asymmetric(l), "premise: line is exact asymmetric");
    let (stored_stops, stored_path) = s.a.w.net.back_path(l).map(|p| (s.a.w.net.back_rows(l), p)).expect("premise: stored return exists");
    assert_eq!(stored_stops, vec![far, s.east, s.west], "premise: stored return skips Mid");

    let ls = &s.a.w.svc.lines[l as usize];
    assert!(ls.ok && !ls.running, "partly built line previews as Planned until Construct");
    assert!(ls.asymmetric, "planned service stays asymmetric");
    assert_eq!(ls.stops, vec![s.west, s.mid, s.east, far]);

    assert_eq!(s.a.construct_all(), 0, "{}", s.a.issues());
    let ls = &s.a.w.svc.lines[l as usize];
    assert!(ls.ok && ls.running, "runs whole asymmetric plan once constructed");
    assert!(ls.asymmetric, "constructed service stays asymmetric");
    assert_eq!(ls.stops, vec![s.west, s.mid, s.east, far]);
    let run1_stops: Vec<u32> = (0..ls.run_stop_count(1)).filter_map(|k| ls.stop_node(1, k)).collect();
    assert_eq!(run1_stops, vec![far, s.east, s.west], "return run follows stored return (Far, East, West), skipping Mid");
    let run1_path = ls.runs[1].piece_path(&s.a.w.net);
    assert_eq!(run1_path, stored_path, "return path matches stored return");
}

/// T-6017 (R48): a station click (`add_stop`) on an exact line pins the new stop at the side and platform it
/// first runs at; making another platform cheaper moves a non-exact copy but keeps the exact stop fixed; removing the
/// way into that platform breaks the exact line instead of moving it.
#[test]
fn t6017_exact_station_click_pins_and_breaks() {
    let s = crate::track::wasm::test_util::scenes::straight(4, 3600.0, &[(600.0, "A"), (1800.0, "B"), (3000.0, "C")]);
    let (mut t, a, b, c) = (s.a, s.stations[0], s.stations[1], s.stations[2]);

    let exact_id = t.new_line_id();
    assert_eq!(t.set_line_with_trains(exact_id, &[a, c], 4, 2, 0, 0, 0, "E".into()), 0, "{}", t.issue_text());
    assert_eq!(t.set_line_exact(exact_id, true), 0, "{}", t.issue_text());
    assert_eq!(t.add_stop(exact_id, b), 0, "{}", t.issue_text());

    let ne_id = t.new_line_id();
    assert_eq!(t.set_line_with_trains(ne_id, &[a, c], 4, 2, 0, 0, 0, "N".into()), 0, "{}", t.issue_text());
    assert_eq!(t.add_stop(ne_id, b), 0, "{}", t.issue_text());

    // After add_stop on the exact line, B is pinned in both runs with side and platform set.
    let b0 = t.w.net.line_runs(exact_id)[0].iter().find(|rs| rs.node == b).copied().expect("B in exact run 0");
    let b1 = t.w.net.line_runs(exact_id)[1].iter().find(|rs| rs.node == b).copied().expect("B in exact run 1");
    assert!(b0.is_pinned() && b0.side < 2 && b0.place.is_some(), "exact B run 0 pinned: {b0:?}");
    assert!(b1.is_pinned() && b1.side < 2 && b1.place.is_some(), "exact B run 1 pinned: {b1:?}");

    // Move A and C on run 0 to the other eastbound platform so another platform at B is straight and cheaper.
    let pick_alt = |t: &mut TrackApi, l: u32, st: u32, side: u8, cur: Option<u8>| {
        let alt = t.w.net.side_places(st, side).into_iter().find(|&p| Some(p) != cur).expect("2+ platforms on side");
        let code = t.platform_stop(l, st, side as u32, alt as u32);
        if code != 0 && !t.crossover_offer_info().is_empty() {
            assert_eq!(t.accept_crossover_offer(), 0, "{}", t.issue_text());
        } else {
            assert_eq!(code, 0, "{}", t.issue_text());
        }
        if l == exact_id {
            assert_eq!(t.platform_stop(l, st, side as u32, cur.unwrap() as u32), 0, "{}", t.issues());
        }
    };
    let ne_b0_before = t.w.net.line_runs(ne_id)[0].iter().find(|rs| rs.node == b).copied().unwrap();
    let ne_a0 = t.w.net.line_runs(ne_id)[0][0];
    let ne_c0 = *t.w.net.line_runs(ne_id)[0].last().unwrap();
    pick_alt(&mut t, ne_id, a, ne_a0.side, ne_a0.place);
    pick_alt(&mut t, ne_id, c, ne_c0.side, ne_c0.place);
    let ne_b0_after = t.w.net.line_runs(ne_id)[0].iter().find(|rs| rs.node == b).copied().unwrap();
    assert_ne!(ne_b0_after.place, ne_b0_before.place, "premise: non-exact copy moves B to the cheaper platform");

    let ex_a0 = t.w.net.line_runs(exact_id)[0][0];
    let ex_c0 = *t.w.net.line_runs(exact_id)[0].last().unwrap();
    pick_alt(&mut t, exact_id, a, ex_a0.side, ex_a0.place);
    pick_alt(&mut t, exact_id, c, ex_c0.side, ex_c0.place);
    let b0_after = t.w.net.line_runs(exact_id)[0].iter().find(|rs| rs.node == b).copied().unwrap();
    assert!(b0_after.is_pinned(), "exact B stays pinned");
    assert_eq!((b0_after.side, b0_after.place), (b0.side, b0.place), "exact B keeps its side and platform");

    // Flip the track serving B's pinned platform to the opposite one-way direction: exact line breaks instead of moving.
    let arr_p = t.w.net.line_path(exact_id).iter().copied().find(|&p| t.w.net.path_nodes(p).1 == b).expect("path arrives at B");
    let (e, key) = (crate::track::net::path_edge(arr_p), crate::track::net::path_key(arr_p));
    let slot = t.w.net.edge_recs[e as usize].recs().iter().position(|r| r.key == key).expect("slot of pinned track") as u8;
    let opp = if crate::track::net::path_dir(arr_p) == 0 { crate::track::compile::WAY_BA } else { crate::track::compile::WAY_AB };
    assert_eq!(t.set_tracks_way(&[e], &[slot], &[opp]), 0, "{}", t.issue_text());
    assert!(t.line_broken(exact_id), "exact line shows broken when its pinned platform loses its way in");
    assert!(t.w.net.check_line(exact_id).is_err(), "check_line errs on broken exact line");
}

/// Every stop of `before` at another station stays in `after`, in the same run and order, with the same node, serves,
/// side, platform and pin.
fn others_kept(before: &crate::track::runs::Runs, after: &crate::track::runs::Runs, station: u32) {
    for r in 0..2 {
        let want: Vec<crate::track::runs::RunStop> = before[r].iter().copied().filter(|s| s.node != station).collect();
        let got: Vec<crate::track::runs::RunStop> = after[r].iter().copied().filter(|s| s.node != station).collect();
        assert_eq!(got, want, "run {r} stops other than station {station} changed");
    }
}

/// T-6019 (audit row 1): on an exact line on a double with no room for crossovers, clicking the other track's
/// platform at East keeps West and both East picks even when there is no route between them.
#[test]
fn t6019_exact_end_click_keeps_far_end() {
    use crate::track::wasm::test_util::{api_no_auto, live, scenes::straight_on};
    // 10 m between two platforms and past the last ones is too short for a crossover.
    let mut s = straight_on(api_no_auto(), 2, 400.0, &[(70.0, "West"), (200.0, "Mid"), (330.0, "East")]);
    let (west, east) = (s.stations[0], s.stations[2]);
    for e in live(&s.a) {
        assert_eq!(s.a.set_tracks_way(&[e, e], &[0, 1], &[crate::track::compile::WAY_AB | crate::track::compile::WAY_BA; 2]), 0, "{}", s.a.issues());
    }
    let l = s.a.new_line_id();
    assert_eq!(s.a.set_line_with_trains(l, &[west, east], 4, 2, 1, 0, 0, "L".into()), 0, "{}", s.a.issues());
    assert_eq!(s.a.set_line_exact(l, true), 0, "{}", s.a.issues());

    let before = s.a.w.net.line_runs(l).clone();
    let east_r0 = *before[0].last().expect("East is run 0's end");
    assert_eq!(east_r0.node, east);
    let other_place = s.a.w.net.side_places(east, east_r0.side).into_iter().find(|&p| Some(p) != east_r0.place).expect("East has 2 platforms on side");

    let code = s.a.platform_stop(l, east, east_r0.side as u32, other_place as u32);
    assert_eq!(code, 0, "{}", s.a.issues());
    assert!(s.a.line_broken(l));
    let after = s.a.w.net.line_runs(l);
    others_kept(&before, after, east);
    assert!(after[0].contains(&east_r0));
    assert!(after.iter().flatten().any(|s| s.is_pinned() && s.plat_key() == (east, east_r0.side, Some(other_place))));
}

/// T-6030, T-7864: extending an exact line past a shared end leaves the former end the one stop it was, on the way
/// to East, with its side, place and pin; both shared ends store their departing copy as Auto.
#[test]
fn t6030_shared_end_pin_stored_once() {
    use crate::track::wasm::test_util::{api_no_auto, live, scenes::straight_on};
    let mut s = straight_on(api_no_auto(), 2, 3000.0, &[(300.0, "West"), (1500.0, "Mid"), (2700.0, "East")]);
    let (west, mid, east) = (s.stations[0], s.stations[1], s.stations[2]);
    for e in live(&s.a) {
        assert_eq!(s.a.set_tracks_way(&[e, e], &[0, 1], &[crate::track::compile::WAY_AB | crate::track::compile::WAY_BA; 2]), 0, "{}", s.a.issues());
    }
    let l = s.a.new_line_id();
    assert_eq!(s.a.set_line_with_trains(l, &[west, mid], 4, 2, 1, 0, 0, "L".into()), 0, "{}", s.a.issues());
    assert_eq!(s.a.set_line_exact(l, true), 0, "{}", s.a.issues());

    let mid_before = *s.a.w.net.line_runs(l)[0].last().expect("Mid is run 0's end");
    assert_eq!(mid_before.node, mid);
    let east_side = mid_before.side;
    let east_place = mid_before.place.unwrap_or_else(|| s.a.w.net.side_places(east, east_side)[0]);
    assert_eq!(s.a.platform_stop(l, east, east_side as u32, east_place as u32), 0, "{}", s.a.issues());

    let runs = s.a.w.net.line_runs(l);
    let r0_mid = runs[0].iter().find(|rs| rs.node == mid).copied().expect("Mid in run 0");
    assert_eq!((r0_mid.side, r0_mid.place, r0_mid.is_pinned()), (mid_before.side, mid_before.place, true), "run 0 Mid keeps its side, place and pin");
    assert!(runs[1].iter().all(|rs| rs.node != mid), "the click on East adds no stop at Mid on the way back");
    assert!(!runs[0][0].is_pinned(), "run 0's first (departing copy) is Auto");
    assert!(!runs[1][0].is_pinned(), "run 1's first (departing copy) is Auto");
}

/// T-6019 (audit row 4): on an exact line, clicking a mid stop's other platform when existing track reaches it
/// only by reversing partway takes the click directly (no refusal or crossover offer), keeps all other stops fixed, and
/// increases partway reversals.
#[test]
fn t6019_exact_platform_click_allows_partway_reversal() {
    use crate::track::wasm::test_util::{api_no_auto, draw_xo, live, scenes::straight_on};
    let mut s = straight_on(api_no_auto(), 2, 3000.0, &[(300.0, "West"), (1500.0, "Mid"), (2700.0, "East")]);
    let (west, mid, east) = (s.stations[0], s.stations[1], s.stations[2]);
    for e in live(&s.a) {
        assert_eq!(s.a.set_tracks_way(&[e, e], &[0, 1], &[crate::track::compile::WAY_AB | crate::track::compile::WAY_BA; 2]), 0, "{}", s.a.issues());
    }
    // One crossover west of Mid and none east of Mid, so reaching Mid's other track from West and continuing to East
    // on the original track is possible on existing track only by reversing partway.
    draw_xo(&mut s.a, 900.0, -2.0, 1050.0, 2.0);

    let l = s.a.new_line_id();
    assert_eq!(s.a.set_line_with_trains(l, &[west, mid, east], 4, 2, 1, 0, 0, "L".into()), 0, "{}", s.a.issues());
    assert_eq!(s.a.set_line_exact(l, true), 0, "{}", s.a.issues());

    let before = s.a.w.net.line_runs(l).clone();
    let back_before = s.a.w.net.back_path(l).unwrap_or_default();
    let rev_before = s.a.w.net.runs_partway_reversals(&before, [s.a.w.net.line_path(l), &back_before], false);
    let mid_r0 = before[0].iter().find(|st| st.node == mid).copied().expect("Mid in run 0");
    let other_place = s.a.w.net.side_places(mid, mid_r0.side).into_iter().find(|&p| Some(p) != mid_r0.place).expect("Mid has 2 platforms on side");

    let code = s.a.platform_stop(l, mid, mid_r0.side as u32, other_place as u32);
    assert_eq!(code, 0, "click should succeed on existing track (offer={:?}, issues={})", s.a.crossover_offer_info(), s.a.issues());
    assert!(s.a.w.net.line_runs(l)[0].contains(&mid_r0));
    assert_eq!(s.a.platform_stop(l, mid, mid_r0.side as u32, mid_r0.place.unwrap() as u32), 0, "{}", s.a.issues());
    assert!(!s.a.line_broken(l), "line runs after click");
    let after = s.a.w.net.line_runs(l);
    others_kept(&before, after, mid);
    let mid_after = after[0].iter().find(|st| st.node == mid).copied().expect("Mid stays in run 0");
    assert_eq!((mid_after.side, mid_after.place), (mid_r0.side, Some(other_place)), "Mid keeps the clicked platform");
    let back_after = s.a.w.net.back_path(l).unwrap_or_default();
    let rev_after = s.a.w.net.runs_partway_reversals(after, [s.a.w.net.line_path(l), &back_after], false);
    assert!(rev_after > rev_before, "partway reversals increased ({rev_before} -> {rev_after})");
}

/// T-6013: for every row of `line_platforms(l)`, `platform_reach` says Ok (1) iff a click on a loaded copy succeeds
/// or leaves a crossover offer.
fn rows_match_clicks(t: &mut TrackApi, l: u32, label: &str) {
    let rows = t.line_platforms(l);
    assert!(!rows.is_empty(), "{label}: line_platforms must be non-empty");
    let snap = t.save();
    let mut stations: Vec<u32> = rows.chunks_exact(7).map(|c| c[0] as u32).collect();
    stations.sort_unstable();
    stations.dedup();
    let mut reach_map = std::collections::HashMap::new();
    for s in stations {
        for r in t.platform_reach(l, s).chunks_exact(REACH_STRIDE) {
            reach_map.insert((s, r[0] as u8, r[1] as u32), r[2] as u8);
        }
    }
    for c in rows.chunks_exact(7) {
        let (s, side, on, place) = (c[0] as u32, c[1] as u8, c[3] == 1.0, c[4] as u32);
        let why = *reach_map.get(&(s, side, place)).unwrap_or_else(|| panic!("{label}: missing reach for ({s}, {side}, {place})"));
        let mut probe = api();
        assert!(probe.load(&snap));
        probe.set_cash(1e9);
        let code = probe.platform_stop(l, s, side as u32, place);
        let offer = !probe.crossover_offer_info().is_empty();
        assert_eq!(
            why == 1,
            code == 0 || offer,
            "{label}: s={s} side={side} place={place} on={on}: reach={why} code={code} offer={offer} issues={}",
            probe.issues()
        );
    }
}

/// T-6013 Test B: on a two-way ring (exact and normal), the start station lights one circle per lap (and 1 on a
/// one-way ring), a new station's circles add it into the lap arriving that way with accurate `pin`, clicking a lit
/// start-station circle removes it from that lap only keeping the lap closed, and a normal ring keeps a one-way
/// platform choice across later edits.
fn circle_on_ring() {
    use crate::track::runs::exact_closed;

    for exact in [true, false] {
        let mut a = api();
        a.set_cash(1e9);
        assert_eq!(a.add_route(&[0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 1000.0, 0.0, -1.0], &[], 2, false), 0, "{}", a.issues());
        let nb = a.route_end();
        let na = (0..a.w.net.node_count() as u32).find(|&n| a.w.net.node_ok(n) && n != nb).unwrap();
        assert_eq!(a.add_route(&[1.0, nb as f64, 0.0, 0.0, 0.0, 0.0, 0.0, 1000.0, 2000.0, -1.0], &[2000.0, 1000.0], 2, false), 0, "{}", a.issues());
        let nc = a.route_end();
        assert_eq!(a.add_route(&[1.0, nc as f64, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2000.0, -1.0], &[], 2, false), 0, "{}", a.issues());
        let nd = a.route_end();
        assert_eq!(a.add_route(&[1.0, nd as f64, 0.0, 0.0, 0.0, 1.0, na as f64, 0.0, 0.0, 0.0], &[-1000.0, 1000.0], 2, false), 0, "{}", a.issues());
        let [na, nb, nc, nd] = [na, nb, nc, nd].map(|s| tool_station(&mut a, s, 120, &format!("L{s}")));
        let bottom = crate::track::wasm::test_util::scenes::piece_near(&a, 500.0, 0.0);
        assert_eq!(a.add_station(3, bottom, 500.0, 0.0, 120, "Mid1".into()), 0, "{}", a.issues());
        let ne = crate::track::wasm::test_util::scenes::station_named(&a, "Mid1");
        let top = crate::track::wasm::test_util::scenes::piece_near(&a, 500.0, 2000.0);
        assert_eq!(a.add_station(3, top, 500.0, 2000.0, 120, "Mid2".into()), 0, "{}", a.issues());
        let nf = crate::track::wasm::test_util::scenes::station_named(&a, "Mid2");

        let l = a.new_line_id();
        assert_eq!(a.set_line_with_trains(l, &[na, nb, nc, nd, na], 6, 4, 2, 0, 0, "Loop".into()), 0, "{}", a.issues());
        if exact {
            assert_eq!(a.set_line_exact(l, true), 0, "{}", a.issues());
        }

        // Start station lights one circle per lap (2 on two-way ring, 1 on one-way ring).
        let lit_at = |api: &TrackApi, st: u32| -> Vec<(u8, u32, f64)> {
            api.line_platforms(l)
                .chunks_exact(7)
                .filter(|c| c[0] as u32 == st && c[3] == 1.0)
                .map(|c| (c[1] as u8, c[4] as u32, c[6]))
                .collect()
        };
        assert_eq!(lit_at(&a, na).len(), 2, "exact={exact}: start station lights 1 circle per lap");
        let visits_both: Vec<(u8, u32)> = a.line_visits(l).chunks_exact(7).map(|c| (c[0] as u8, c[2] as u32)).collect();
        assert!(visits_both.iter().any(|&(r, _)| r == 0) && visits_both.iter().any(|&(r, _)| r == 1), "exact={exact}: two-way ring line_visits holds both laps");
        {
            let mut ow = api();
            assert!(ow.load(&a.save()));
            ow.set_cash(1e9);
            assert_eq!(ow.set_line_one_way(l, true), 0, "{}", ow.issues());
            assert_eq!(lit_at(&ow, na).len(), 1, "exact={exact}: one-way ring start station lights 1 circle");
            let visits_one: Vec<u8> = ow.line_visits(l).chunks_exact(7).map(|c| c[0] as u8).collect();
            assert!(!visits_one.is_empty() && visits_one.iter().all(|&r| r == 0), "exact={exact}: one-way ring line_visits holds run 0 only");
        }

        rows_match_clicks(&mut a, l, if exact { "ring exact" } else { "ring normal" });

        // Each heading circle of `ne` adds it into the lap arriving that way.
        let before = a.w.net.line_runs(l).clone();
        let ne_rows: Vec<(u8, u32)> = [0u8, 1]
            .into_iter()
            .map(|side| {
                let place = a.w.net.side_places(ne, side).first().copied().map_or(255u32, |p| p as u32);
                (side, place)
            })
            .collect();
        let snap = a.save();
        let mut added_runs = vec![];
        for &(side, place) in &ne_rows {
            let mut p = api();
            assert!(p.load(&snap));
            p.set_cash(1e9);
            assert_eq!(p.platform_stop(l, ne, side as u32, place), 0, "exact={exact} side={side}: {}", p.issues());
            let after = p.w.net.line_runs(l);
            assert!(exact_closed(&after[0]) && exact_closed(&after[1]), "exact={exact}: both laps stay closed");
            let in0 = after[0].iter().any(|s| s.node == ne);
            let in1 = after[1].iter().any(|s| s.node == ne);
            assert_ne!(in0, in1, "exact={exact} side={side}: ne added to one lap only (in0={in0}, in1={in1})");
            assert_eq!(lit_at(&p, ne), vec![(side, place, 1.0)], "exact={exact} side={side}: ne row reports Pinned (1.0)");
            if exact {
                others_kept(&before, after, ne);
            }
            added_runs.push(if in0 { 0usize } else { 1usize });
            if !exact {
                // One more station click elsewhere leaves `ne` in that lap only (`one` kept).
                assert_eq!(p.add_stop(l, nf), 0, "add nf on normal ring: {}", p.issues());
                let after2 = p.w.net.line_runs(l);
                assert_eq!(after2[0].iter().any(|s| s.node == ne), in0, "normal ring keeps ne in its lap (r0)");
                assert_eq!(after2[1].iter().any(|s| s.node == ne), in1, "normal ring keeps ne in its lap (r1)");
            }
        }
        assert_ne!(added_runs[0], added_runs[1], "exact={exact}: ne's two circles land in opposite laps");

        // Clicking the lit run-1 circle at start station `na` takes it off run 1 only, keeping run 1 closed,
        // and leaves `na` with only 1 lit circle.
        let r1_na = *before[1].last().expect("na closes run 1");
        let r1_place = r1_na.place.map_or(255u32, |p| p as u32);
        assert_eq!(a.platform_stop(l, na, r1_na.side as u32, r1_place), 0, "exact={exact}: off r1 na: {}", a.issues());
        let after_off = a.w.net.line_runs(l);
        assert!(after_off[0].iter().any(|s| s.node == na), "exact={exact}: na stays on run 0");
        assert!(!after_off[1].iter().any(|s| s.node == na), "exact={exact}: na removed from run 1");
        assert!(exact_closed(&after_off[0]) && exact_closed(&after_off[1]), "exact={exact}: both laps stay closed");
        assert_eq!(lit_at(&a, na).len(), 1, "exact={exact}: start station lights 1 circle after run-1 removal");
    }
}

/// T-7863 (R24): on a double stem with a one-way loop past its end, a run that goes by a stop's station on the wrong
/// track, or before a platform the player did not pick, stops there on its way back from the loop. Each such line also
/// takes a waypoint on the loop. `circle_on_ring` is the same rule on a two-way ring.
#[test]
fn t7863_a_stop_is_where_the_train_can_stand() {
    use crate::track::net::{CycleInput, View};
    use crate::track::runs::{stand_at, Pin, RunStop};
    use crate::track::wasm::test_util::scenes::{piece_near, station_named, teardrop, TeardropShape};

    let mut s = teardrop(TeardropShape { loop_tracks: 1, ..Default::default() });
    for (name, x, y) in [("Out", 1300.0, -10.0), ("Back", 1700.0, 10.0)] {
        s.a.set_station_one(&[x, y]);
        assert_eq!(s.a.add_station(2, piece_near(&s.a, x, 0.0), x, 0.0, 120, name.into()), 0, "{}", s.a.issues());
    }
    s.a.set_station_one(&[]);
    assert_eq!(s.a.construct_all(), 0, "{}", s.a.issues());
    let (d, k, out, back) = (s.first, s.mid, station_named(&s.a, "Out"), station_named(&s.a, "Back"));
    let net = &s.a.w.net;
    assert_eq!([out, back].map(|n| [net.serves_way(n, true), net.serves_way(n, false)]), [[true, false], [false, true]], "premise");
    let snap = s.a.save();
    let (away, home) = (0u32, 1u32);

    for clicks in [&[(d, home), (back, home)][..], &[(out, away), (k, home)], &[(d, home), (k, home), (back, home)]] {
        let mut a = api();
        assert!(a.load(&snap));
        a.set_cash(1e9);
        let l = a.new_line_id();
        assert_eq!(a.set_line_with_trains(l, &[], 4, 2, 0, 0, 0, "L".into()), 0, "{}", a.issues());
        assert_eq!(a.set_line_exact(l, true), 0, "{}", a.issues());
        for (i, &(n, side)) in clicks.iter().enumerate() {
            let place = a.w.net.side_places(n, side as u8).first().map_or(super::platforms::NO_PLACE as u32, |&p| p as u32);
            let code = if i == 0 { a.platform_stop(l, n, side, place) } else { a.put_stop_by(l, place_of(&a, l, 0, i as u32 - 1), false, n, side, place) };
            assert_eq!(code, 0, "{clicks:?} #{i}: {}", a.issues());
        }
        let stops_after_loop = |a: &TrackApi| {
            let net = &a.w.net;
            let (path, runs) = (net.line_path(l), net.line_runs(l));
            assert!(!a.line_broken(l), "{clicks:?}: broken, runs {runs:?}, check {:?}", net.check_line(l));
            assert!(net.check_line(l).is_ok(), "{clicks:?}: {:?}", net.check_line(l));
            // (of three stops, Mid is nearest the middle of the loop, so the line ends there and Back is on the way back)
            let want: [&[u32]; 2] = if clicks.len() == 3 { [&[d, k], &[k, back, d]] } else { [&[clicks[0].0, clicks[1].0], &[clicks[1].0, clicks[0].0]] };
            assert_eq!([0, 1].map(|r| runs[r].iter().map(|s| s.node).collect::<Vec<_>>()), want, "{runs:?}");
            assert_eq!((runs[0][1].node, runs[0][1].side as u32), clicks[1], "{runs:?}");
            let looped = path.iter().position(|&p| path_edge(p) == s.loop_out).expect("runs round the loop");
            let rows = crate::track::runs::run_nodes(runs, net.line_stops(l), 0);
            let at = net.stop_places(l, 0, &rows, path).expect("stops on its path").0;
            for (stop, &at) in runs[0].iter().zip(&at).skip(1) {
                assert!(at > looped && stand_at(net, &stop.stand(), path[at - 1]).is_some(), "{clicks:?}: {stop:?} at {at}, loop at {looped}");
            }
            if clicks.len() == 3 {
                let home = net.back_path(l).expect("a way back");
                assert!(!home.iter().any(|&p| path_edge(p) == s.loop_out), "{clicks:?}: the way back goes round the loop again");
                let at = net.stop_places(l, 1, &[k, back, d], &home).expect("stops on the way back").0[1];
                assert_eq!((runs[1][1].node, runs[1][1].side as u32), clicks[2], "{runs:?}");
                assert!(stand_at(net, &runs[1][1].stand(), home[at - 1]).is_some(), "{clicks:?}: Back at {at}");
            }
        };
        stops_after_loop(&a);
        assert_eq!(a.add_line_via(l, s.loop_out, 0, 0.5), 0, "{clicks:?}: {}", a.issues());
        assert_eq!(a.w.net.line_vias(l).len(), 1);
        stops_after_loop(&a);
    }

    // The way out starts at K and comes back through it, so the way back's list has K before Back too. Stored as an old
    // save has it: an edit would put the ends where trains turn.
    let mut a = api();
    assert!(a.load(&snap));
    a.set_cash(1e9);
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &[k, d], 4, 2, 0, 0, 0, "L".into()), 0, "{}", a.issues());
    assert_eq!(a.set_line_exact(l, true), 0, "{}", a.issues());
    let net = &a.w.net;
    let mut line = net.line_data(l).unwrap();
    line.circuit.set_runs(net, [&[k, back, k, d][..], &[d, k]].map(|r| r.iter().map(|&n| RunStop { pin: Pin::Pinned, ..RunStop::auto(n) }).collect()));
    let way = net.route_cycle(&CycleInput::of(net, l, &line, View::Planned).unwrap().runs()).expect("a round trip");
    line.back = CycleInput::settle_runs(net, &mut line, way.runs);
    a.w.net.put_line_with_service(l, Some(line), true).unwrap();
    let net = &a.w.net;
    assert!(!a.line_broken(l) && net.line_stops(l) == [k, back, k, d], "premise: {:?}, {:?}", net.line_stops(l), net.check_line(l));
    let path = net.back_path(l).expect("its own way back");
    let at = net.stop_places(l, 1, &[d, k, back, k], &path).expect("stops on its path").0;
    assert!(at[1] < path.len() && at[3] == path.len(), "K is stopped at once, at the end: {at:?} of {}", path.len());

    circle_on_ring();
    last_stop_is_the_runs_end();
    way_back_skips_a_repeated_stop();
}

/// A run that stops at both of East's platforms, going back between them, lists East once and ends at the second.
fn last_stop_is_the_runs_end() {
    use crate::track::wasm::test_util::{api_no_auto, live, scenes::straight_on};
    let mut s = straight_on(api_no_auto(), 2, 3000.0, &[(300.0, "West"), (2700.0, "East")]);
    let (west, east) = (s.stations[0], s.stations[1]);
    for e in live(&s.a) {
        assert_eq!(s.a.set_tracks_way(&[e, e], &[0, 1], &[crate::track::compile::WAY_AB | crate::track::compile::WAY_BA; 2]), 0, "{}", s.a.issues());
    }
    let l = s.a.new_line_id();
    assert_eq!(s.a.set_line_with_trains(l, &[west, east], 4, 2, 1, 0, 0, "L".into()), 0, "{}", s.a.issues());
    assert_eq!(s.a.set_line_exact(l, true), 0, "{}", s.a.issues());
    let end = *s.a.w.net.line_runs(l)[0].last().unwrap();
    let other = s.a.w.net.side_places(east, end.side).into_iter().find(|&p| Some(p) != end.place).expect("second platform");
    assert_ne!(s.a.platform_stop(l, east, end.side as u32, other as u32), 0, "premise: it needs crossovers");
    assert_eq!(s.a.accept_crossover_offer(), 0, "{}", s.a.issues());
    let net = &s.a.w.net;
    let (runs, path) = (net.line_runs(l), net.line_path(l));
    assert_eq!((runs[0].len(), net.line_stops(l)), (3, &[west, east][..]), "premise: {runs:?}");
    let rows = crate::track::runs::run_nodes(runs, net.line_stops(l), 0);
    assert_eq!(net.stop_places(l, 0, &rows, path).expect("stops on its path").0, [0, path.len()]);
}

/// The way out stops at B twice, the way back only after C. The way back's list has B on both sides of C all the same.
fn way_back_skips_a_repeated_stop() {
    let stands = |rows: &[u32], own: &[u32]| {
        let own: Vec<_> = own.iter().map(|&n| crate::track::runs::RunStop::auto(n).stand()).collect();
        crate::track::perdir::row_stands(rows, &own)
    };
    assert_eq!(stands(&[0, 1, 2, 1, 0], &[0, 2, 1, 0]), [Some(0), None, Some(1), Some(2), Some(3)]);
    // The run's last station is listed before too: its stop there is the last row.
    assert_eq!(stands(&[0, 1, 0, 2, 0], &[0, 1, 0]), [Some(0), Some(1), None, None, Some(2)]);
    assert_eq!(stands(&[0, 1, 3, 2, 3], &[0, 1, 3]), [Some(0), Some(1), None, None, Some(2)]);
    assert_eq!(stands(&[0, 3, 2, 3], &[0, 3, 3]), [Some(0), None, None, Some(1)]);
    // Two platforms of one station share its row, unless the list has it twice in a row.
    assert_eq!(stands(&[0, 1, 2, 1], &[0, 1, 1, 2, 1]), [Some(0), Some(1), Some(3), Some(4)]);
    assert_eq!(stands(&[0, 1, 1, 2, 1], &[0, 1, 1, 2, 1]), [Some(0), Some(1), Some(2), Some(3), Some(4)]);
    assert_eq!(stands(&[0, 3, 3], &[0, 3, 3]), [Some(0), Some(1), Some(2)]);
}

/// T-6082 (R55): reversing both tracks of a double marks them set, so Mid keeps both sides while an exact line is
/// offered no opposite-direction circle on slot 0 and clicking the other track's circle leaves both tracks' ways
/// unchanged; making slot 0 two-way offers it both ways and clicking it keeps both tracks' ways as set.
#[test]
fn t6080_reversed_double_keeps_its_way() {
    use crate::track::compile::{WAY_AB, WAY_BA};
    use crate::track::wasm::test_util::{auto_off, edge_at, scenes};

    // No crossover, so trains can't turn at Mid.
    let scenes::Straight { mut a, stations } = scenes::straight(2, 3000.0, &[(1500.0, "Mid")]);
    auto_off(&mut a);
    let (mid_station, main) = (stations[0], edge_at(&a, 1500.0));
    let orig = a.w.net.slot_ways(main);
    assert_ne!(orig[0], orig[1], "double starts with opposite ways");

    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &[], 4, 2, 0, 0, 0, "Exact".into()), 0, "{}", a.issues());
    assert_eq!(a.set_line_exact(l, true), 0, "{}", a.issues());

    let k0 = a.w.net.edge_recs[main as usize].recs()[0].key;
    let k1 = a.w.net.edge_recs[main as usize].recs()[1].key;
    let mid_places = |api: &TrackApi, side: u8| -> Vec<u8> {
        api.line_platforms(l)
            .chunks_exact(7)
            .filter(|c| c[0] as u32 == mid_station && c[1] as u8 == side)
            .map(|c| c[4] as u8)
            .collect()
    };

    // Before reversing, the automatic double offers no circle on slot 0 against its way.
    let orig_opp0: u8 = if orig[0] == WAY_AB { 1 } else { 0 };
    assert!(!mid_places(&a, orig_opp0).contains(&k0), "automatic double offers no opposite circle on slot 0");

    // Reverse both tracks so Mid keeps a platform on each side and both tracks are set.
    assert_eq!(a.set_tracks_way(&[main, main], &[0, 1], &[orig[1], orig[0]]), 0, "{}", a.issues());
    assert!(a.w.net.edge_recs[main as usize].recs().iter().all(|r| r.set), "both reversed tracks are set");

    let opp_of_slot0: u8 = if orig[1] == WAY_AB { 1 } else { 0 };
    let offered = mid_places(&a, opp_of_slot0);
    assert!(!offered.contains(&k0), "no opposite circle offered on reversed set slot 0: {offered:?}");
    assert!(offered.contains(&k1), "circle offered on slot 1 carrying that direction: {offered:?}");

    assert_eq!(a.platform_stop(l, mid_station, opp_of_slot0 as u32, k1 as u32), 0, "{}", a.issues());
    assert_eq!(a.w.net.slot_ways(main), vec![orig[1], orig[0]], "swapped ways stay unchanged");
    assert!(a.w.net.edge_recs[main as usize].recs().iter().all(|r| r.set), "both tracks stay set");

    // Making slot 0 two-way offers it both ways, and clicking there leaves both tracks' ways as set.
    let both = WAY_AB | WAY_BA;
    assert_eq!(a.set_tracks_way(&[main], &[0], &[both]), 0, "{}", a.issues());
    assert!(mid_places(&a, 0).contains(&k0) && mid_places(&a, 1).contains(&k0), "two-way slot 0 offered both ways");
    assert_eq!(a.platform_stop(l, mid_station, opp_of_slot0 as u32, k0 as u32), 0, "{}", a.issues());
    assert_eq!(a.w.net.slot_ways(main), vec![both, orig[0]], "ways stay as set after clicking two-way slot 0");
    assert!(a.w.net.edge_recs[main as usize].recs().iter().all(|r| r.set), "both tracks stay set");
}

#[test]
fn t6834_dim_circles_mark_one_way_platforms() {
    use crate::track::compile::{WAY_AB, WAY_BA};
    use crate::track::wasm::test_util::{auto_off, edge_at, scenes};

    // No crossover, so trains can't turn at Mid.
    let scenes::Straight { mut a, stations } = scenes::straight(2, 3000.0, &[(300.0, "West"), (1500.0, "Mid"), (2700.0, "East")]);
    auto_off(&mut a);
    let (mid_station, main, line) = (stations[1], edge_at(&a, 1500.0), a.new_line_id());
    assert_eq!(a.set_line_with_trains(line, &stations[..1], 4, 2, 1, 0, 0, "L".into()), 0, "{}", a.issues());
    assert!(a.line_platforms_against(line).is_empty());
    assert_eq!(a.set_line_exact(line, true), 0, "{}", a.issues());
    let check = |a: &TrackApi| {
        let offered = a.line_platforms(line);
        let dim = a.line_platforms_against(line);
        let ways = a.w.net.slot_ways(main);
        for row in dim.chunks_exact(7) {
            assert!(!offered.chunks_exact(7).any(|c| c[..2] == row[..2] && c[4] == row[4]), "also offered: {row:?}");
        }
        for (side, bit) in [WAY_AB, WAY_BA].into_iter().enumerate() {
            let mid = |rows: &[f64]| -> Vec<u8> {
                rows.chunks_exact(7).filter(|r| r[0] as u32 == mid_station && r[1] as usize == side).map(|r| r[4] as u8).collect()
            };
            let (normal, reverse) = (mid(&offered), mid(&dim));
            assert_eq!(normal.len() + reverse.len(), 2);
            for (slot, rec) in a.w.net.edge_recs[main as usize].recs().iter().enumerate() {
                assert_eq!(normal.contains(&rec.key), ways[slot] & bit != 0);
                assert_eq!(reverse.contains(&rec.key), ways[slot] & bit == 0);
            }
        }
    };
    check(&a);
    assert_eq!(a.set_tracks_way(&[main], &[0], &[WAY_AB | WAY_BA]), 0, "{}", a.issues());
    check(&a);
}

/// T-6827: clicking any offered platform circle on an exact line never changes any piece's `slot_ways`, `way`, or `set`.
#[test]
fn t6827_stop_clicks_never_change_ways() {
    let mut s = crate::track::wasm::test_util::scenes::double_line();
    assert_eq!(s.a.set_line_exact(s.line, true), 0, "{}", s.a.issues());
    let edge_state = |api: &TrackApi, e: u32| -> (Vec<u8>, Vec<(u8, bool)>) {
        let recs = api.w.net.edge_recs[e as usize].recs().iter().map(|r| (r.way, r.set)).collect();
        (api.w.net.slot_ways(e), recs)
    };
    let before: Vec<(u32, Vec<u8>, Vec<(u8, bool)>)> = (0..s.a.w.net.edge_count() as u32)
        .filter(|&e| s.a.w.net.edge_ok(e))
        .map(|e| {
            let (ways, recs) = edge_state(&s.a, e);
            (e, ways, recs)
        })
        .collect();
    let stations = [s.mid, s.west, s.east];
    let circles: Vec<(u32, u32, u32)> = s
        .a
        .line_platforms(s.line)
        .chunks_exact(7)
        .filter(|c| stations.contains(&(c[0] as u32)))
        .map(|c| (c[0] as u32, c[1] as u32, c[4] as u32))
        .collect();
    for &st in &stations {
        assert!(circles.iter().any(|&(n, _, _)| n == st), "station {st} offers at least one circle");
    }
    for (st, side, place) in circles {
        let code = s.a.platform_stop(s.line, st, side, place);
        for &(e, ref ways, ref recs) in &before {
            assert!(s.a.w.net.edge_ok(e), "click ({st}, {side}, {place}) (code {code}) removed piece {e}");
            assert_eq!(
                edge_state(&s.a, e),
                (ways.clone(), recs.clone()),
                "click ({st}, {side}, {place}) (code {code}) changed piece {e}'s ways"
            );
        }
        if code == 0 {
            assert_eq!(s.a.undo(), 0, "{}", s.a.issues());
        }
    }
}

/// T-7152: `set_line_exact(true)` on an unrouted two-stop line fills every stop as Auto with side and place; once it
/// routes, each stop is Pinned where `settle_auto` put it. `stop_passed` on a routed exact line pins where it stands.
#[test]
fn t7152_exact_toggle_unrouted_and_stop_passed() {
    use crate::track::runs::{Pin, RunStop};
    a_switch_keeps_the_line_running();
    let mut s = crate::track::wasm::test_util::scenes::double_line();

    // Unrouted two-stop line toggled to exact: no blank stops remain, all are Auto until first route.
    let l = s.a.new_line_id();
    let mut d = s.a.w.net.line_data(s.line).expect("base line");
    d.exact = false;
    d.path.clear();
    d.back = None;
    d.stops = vec![s.west, s.east];
    d.circuit.set_runs(&s.a.w.net, [
        vec![RunStop::auto(s.west), RunStop::auto(s.east)],
        vec![RunStop::auto(s.east), RunStop::auto(s.west)],
    ]);
    s.a.w.net.set_line(l, Some(d)).expect("store unrouted line");
    assert_eq!(s.a.set_line_exact(l, true), 0, "{}", s.a.issues());
    for (r, run) in s.a.w.net.line_runs(l).iter().enumerate() {
        assert_eq!(run.len(), 2, "run {r} has 2 stops");
        for rs in run {
            assert_eq!(rs.pin, Pin::Auto, "unrouted exact stop is Auto: {rs:?}");
            assert!(rs.side < 2 && rs.place.is_some(), "unrouted exact stop has side and place: {rs:?}");
        }
    }

    // Once the line routes (e.g. adding Mid), each stop is Pinned where `settle_auto` put it (departing ends mirror).
    assert_eq!(s.a.add_stop(l, s.mid), 0, "{}", s.a.issues());
    assert!(!s.a.w.net.line_path(l).is_empty(), "line routed");
    let runs = s.a.w.net.line_runs(l);
    for (r, run) in runs.iter().enumerate() {
        for (i, rs) in run.iter().enumerate() {
            assert!(rs.side < 2 && rs.place.is_some(), "routed stop ({r},{i}) has side and place: {rs:?}");
            if i > 0 {
                assert_eq!(rs.pin, Pin::Pinned, "routed arriving stop ({r},{i}) is Pinned: {rs:?}");
            }
        }
    }

    // `stop_passed` on a routed exact line pins the passed station where the route stands.
    let l2 = s.a.new_line_id();
    assert_eq!(s.a.set_line_with_trains(l2, &[s.west, s.east], 4, 2, 1, 0, 0, "P".into()), 0, "{}", s.a.issues());
    assert_eq!(s.a.set_line_exact(l2, true), 0, "{}", s.a.issues());
    assert_eq!(s.a.stop_passed(l2, s.mid), 0, "{}", s.a.issues());
    let mid_r0 = s.a.w.net.line_runs(l2)[0].iter().find(|rs| rs.node == s.mid).copied().expect("Mid in run 0");
    assert_eq!(mid_r0.pin, Pin::Pinned, "stop_passed pins Mid: {mid_r0:?}");
    assert!(mid_r0.side < 2 && mid_r0.place.is_some(), "stop_passed sets side and place: {mid_r0:?}");
}

/// T-7152: `facing_stand` by-axis branch picks the side matching bearing with `place: None`, and `fill_exact_blanks`
/// never overwrites a stop whose side is already set.
#[test]
fn t7152_facing_stand_by_axis_and_side_set_kept() {
    use crate::track::net::StationData;
    use crate::track::runs::RunStop;
    use crate::track::wasm::test_util::{api_rich, at_node, ends, free, node_near};

    let mut a = api_rich();
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(1500.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    let west = node_near(&a, 0.0, 0.0);
    let mid = node_near(&a, 1500.0, 0.0);
    let st = StationData {
        platform: 120, name: "Mid".into(), named: false, built: true, off: false, upgrades: 0, berth: None,
        day: 0, one: 0, fare: 0, own: String::new(), road: None, at: Default::default(), id: None,
    };
    assert_eq!(a.run(Op::Station { node: mid, data: Some(st.clone()) }), 0, "{}", a.issues());
    assert_eq!(a.add_route(&ends(at_node(&a, mid), free(3000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    let east = node_near(&a, 3000.0, 0.0);
    a.construct_all();

    // Test by-axis branch of `facing_stand` directly.
    a.w.net.set_station(mid, Some(st)).expect("by-axis station");
    assert!(!a.w.net.by_track(mid) && a.w.net.can_one_stop(mid), "premise: Mid is by-axis two-sided");
    let from_w = a.w.net.facing_stand(mid, Some(west), None).expect("from west");
    let from_e = a.w.net.facing_stand(mid, Some(east), None).expect("from east");
    let lone = a.w.net.facing_stand(mid, None, None).expect("lone");
    assert_eq!(from_w.1, None, "by-axis has no place");
    assert_eq!(from_e.1, None, "by-axis has no place");
    assert_ne!(from_w.0, from_e.0, "opposite bearings pick opposite sides");
    assert_eq!(lone, (0, None), "lone stop defaults to side 0");

    // A pinned stop with side already set (even without place) keeps its side and pin.
    let kept = RunStop::pinned(mid, from_e.0, None);
    let mut line = crate::track::net::Circuit::new([vec![RunStop::auto(west), kept], vec![]]);
    let _ = crate::track::runs::fill_exact_blanks(&a.w.net, &mut line);
    assert_eq!(line.runs()[0][1], kept, "side-set pinned stop is never overwritten");
}

/// T-7162: stop clicks never refuse for no route — `+ after` on an unrouted exact line with no track between commits
/// broken with the stop kept; a plain exact platform click with no route commits at the nearest slot; a normal line
/// marker click with no route commits broken; a wrong-way platform click is refused `OneWayReach`; `+ after` the only
/// stop on an exact line pairs both runs.
#[test]
fn t7162_stop_clicks_commit_unrouted_and_refuse_wrong_way() {
    use crate::track::wasm::test_util::{ends, free, scenes};

    // Two disconnected double-track corridors: West--Mid--East (y=0) and IsoA--IsoB (y=1000).
    let mut s = scenes::double_line();
    assert_eq!(s.a.add_route(&ends(free(0.0, 1000.0), free(1500.0, 1000.0)), &[], 2, false), 0, "{}", s.a.issues());
    let iso_e = (0..s.a.w.net.edge_count() as u32)
        .filter(|&e| s.a.w.net.edge_ok(e))
        .min_by(|&p, &q| s.a.w.net.project(p, 300.0, 1000.0).1.total_cmp(&s.a.w.net.project(q, 300.0, 1000.0).1))
        .unwrap();
    assert_eq!(s.a.add_station_as(3, iso_e, 300.0, 1000.0, 120, "IsoA".into(), scenes::TEMPLATE_SIDE, 2, 300.0, 1000.0), 0, "{}", s.a.issues());
    let iso_e2 = (0..s.a.w.net.edge_count() as u32)
        .filter(|&e| s.a.w.net.edge_ok(e))
        .min_by(|&p, &q| s.a.w.net.project(p, 1200.0, 1000.0).1.total_cmp(&s.a.w.net.project(q, 1200.0, 1000.0).1))
        .unwrap();
    assert_eq!(s.a.add_station_as(3, iso_e2, 1200.0, 1000.0, 120, "IsoB".into(), scenes::TEMPLATE_SIDE, 2, 1200.0, 1000.0), 0, "{}", s.a.issues());
    let iso_a = scenes::station_named(&s.a, "IsoA");
    let iso_b = scenes::station_named(&s.a, "IsoB");
    s.a.construct_all();

    let first_plat = |a: &TrackApi, l: u32, st: u32| -> (u32, u32) {
        let rows = a.line_platforms(l);
        let row = rows.chunks_exact(7).find(|r| r[0] as u32 == st).expect("station has platform");
        (row[1] as u32, row[4] as u32)
    };

    // 1. `+ after` on a 1-stop exact line pairs both runs `[A, B]` and `[B, A]`, and commits broken when unroutable.
    let l1 = s.a.new_line_id();
    assert_eq!(s.a.set_line_with_trains(l1, &[], 4, 2, 1, 0, 0, "Exact1".into()), 0, "{}", s.a.issues());
    assert_eq!(s.a.set_line_exact(l1, true), 0, "{}", s.a.issues());
    let (w_side, w_place) = first_plat(&s.a, l1, s.west);
    assert_eq!(s.a.platform_stop(l1, s.west, w_side, w_place), 0, "{}", s.a.issues());
    let (ia_side, ia_place) = first_plat(&s.a, l1, iso_a);
    assert_eq!(s.a.put_stop_by(l1, place_of(&s.a, l1, 0, 0), false, iso_a, ia_side, ia_place), 0, "{}", s.a.issues());
    assert!(s.a.line_broken(l1), "unroutable + after must leave line broken");
    let r = s.a.w.net.line_runs(l1);
    assert_eq!(r[0].iter().map(|x| x.node).collect::<Vec<_>>(), vec![s.west, iso_a]);
    assert_eq!(r[1].iter().map(|x| x.node).collect::<Vec<_>>(), vec![iso_a, s.west]);

    // 2. `+ after` on an unrouted exact line with no track between commits broken and keeps the stop.
    let (ib_side, ib_place) = first_plat(&s.a, l1, iso_b);
    assert_eq!(s.a.put_stop_by(l1, place_of(&s.a, l1, 0, 1), false, iso_b, ib_side, ib_place), 0, "{}", s.a.issues());
    assert!(s.a.line_broken(l1), "unroutable + after on broken line stays broken");
    assert_eq!(s.a.w.net.line_runs(l1)[0].iter().map(|x| x.node).collect::<Vec<_>>(), vec![s.west, iso_a, iso_b]);

    // 3. Plain exact platform click with no route commits at the nearest slot, line broken.
    let l2 = s.a.new_line_id();
    assert_eq!(s.a.set_line_with_trains(l2, &[s.west, s.east], 4, 2, 1, 0, 0, "Exact2".into()), 0, "{}", s.a.issues());
    assert_eq!(s.a.set_line_exact(l2, true), 0, "{}", s.a.issues());
    assert_eq!(s.a.platform_stop(l2, iso_a, ia_side, ia_place), 0, "{}", s.a.issues());
    assert!(s.a.line_broken(l2), "unroutable exact platform click commits broken");
    assert!(s.a.w.net.line_runs(l2).iter().flatten().any(|x| x.node == iso_a), "iso_a kept");

    // 4. Normal line marker click with no route commits broken.
    let l3 = s.a.new_line_id();
    assert_eq!(s.a.set_line_with_trains(l3, &[s.west, s.east], 4, 2, 1, 0, 0, "Normal".into()), 0, "{}", s.a.issues());
    assert_eq!(s.a.toggle_stop(l3, iso_a), 0, "{}", s.a.issues());
    assert!(s.a.line_broken(l3), "unroutable normal click commits broken");
    assert!(s.a.line_stops(l3).contains(&iso_a), "iso_a kept on normal line");

    // 5. Wrong-way platform click is refused `OneWayReach` where trains can't turn.
    let against = s.a.line_platforms_against(l2);
    let wrong = against.chunks_exact(7).find(|r| r[0] as u32 == iso_b).expect("IsoB has against platform");
    assert_ne!(s.a.platform_stop(l2, iso_b, wrong[1] as u32, wrong[4] as u32), 0);
    assert_eq!(s.a.issue_kinds(), "OneWayReach");
    assert_ne!(s.a.put_stop_by(l2, place_of(&s.a, l2, 0, 0), false, iso_b, wrong[1] as u32, wrong[4] as u32), 0);
    assert_eq!(s.a.issue_kinds(), "OneWayReach");
}

/// T-7198, T-8055: a second stop at a platform the line stops at is refused, and only that; and the lists of those platforms.
#[test]
fn t7198_duplicate_platform_names_its_reason() {
    use crate::track::runs::RunStop;
    let mut s = crate::track::wasm::test_util::scenes::double_line();
    assert_eq!(s.a.set_line_exact(s.line, true), 0);
    let mut d = s.a.w.net.line_data(s.line).unwrap();
    let mid = RunStop::pinned(s.mid, 0, Some(0));
    for r in 0..2 {
        d.circuit.change_stop(r, 1, |s| *s = mid);
    }
    let failed = Err(super::platforms::PlatReach::NoRoute);
    assert_ne!(s.a.finish_line_edit(s.line, d, false, false, super::crossovers::EditKind::Add, failed), 0);
    assert_eq!(s.a.issue_kinds(), "PlatformTwice");

    // a Manual circle's first stop counts once, where trains arrive: a click on any stop's platform for the other
    // direction adds a stop, and a second stop at a platform it stops at is refused, with a route or without
    let crate::track::wasm::test_util::scenes::DoubleRing { mut a, st_a, st_b, st_c, st_d } = crate::track::wasm::test_util::scenes::double_ring();
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &[st_a, st_b, st_c, st_d, st_a], 4, 2, 1, 0, 0, "Ring".into()), 0, "{}", a.issues());
    assert_eq!(a.set_line_one_way(l, true), 0, "{}", a.issues());
    assert_eq!(a.set_line_exact(l, true), 0, "{}", a.issues());
    let lap = a.w.net.line_runs(l)[0].clone();
    let routed = a.w.net.line_data(l).unwrap();
    for (i, &old) in lap.iter().enumerate().skip(1) {
        let place = a.w.net.side_places(old.node, 1 - old.side)[0];
        let new = RunStop::pinned(old.node, 1 - old.side, Some(place));
        assert_eq!(a.platform_stop(l, new.node, new.side as u32, place as u32), 0, "{new:?}: {}", a.issues());
        let run = &a.w.net.line_runs(l)[0];
        assert!(run[1..].contains(&new) && run.len() == lap.len() + 1, "{new:?}: {run:?}");
        assert!(lap.iter().all(|s| run.contains(s)), "{new:?}: {run:?}");
        assert_eq!(a.undo(), 0);

        for path in [routed.path.clone(), vec![]] {
            // (put in two hops on, so never next to itself)
            let mut twice = LineData { path, ..routed.clone() };
            twice.circuit.insert_stop(0, (i + 1) % (lap.len() - 1), 0, old);
            assert!(a.w.net.new_dup_refused(l, &twice, false), "{:?}", twice.circuit.runs()[0]);
            let failed = Err(super::platforms::PlatReach::NoRoute);
            assert_ne!(a.finish_line_edit(l, twice, false, false, super::crossovers::EditKind::Add, failed), 0);
            assert_eq!(a.issue_kinds(), "PlatformTwice");
        }
    }
    assert_a_circle_lists_only_where_its_trains_stop();
}

/// T-8216: every list of the platforms a line uses has at a circle's first stop the one its trains arrive at, each way it
/// runs, and never one a train could only start from; also straight after the line changes its kind of loop, before `derive`.
fn assert_a_circle_lists_only_where_its_trains_stop() {
    use crate::track::{net::{LoopKind, PathEntry}, platgoal::Aim};
    type Plats = std::collections::BTreeSet<(u8, u8)>;
    let crate::track::wasm::test_util::scenes::DoubleRing { mut a, st_a, st_b, st_c, .. } = crate::track::wasm::test_util::scenes::ring_of_tracks(4);
    let mut add = |stops: &[u32], name: &str| {
        let l = a.new_line_id();
        assert_eq!(a.set_line_with_trains(l, stops, 4, 2, 1, 0, 0, name.into()), 0, "{}", a.issues());
        l
    };
    let (ring, other) = (add(&[st_a, st_b, st_c, st_a], "Ring"), add(&[st_b, st_c], "Other"));
    // a normal line asks about its own stops alone, and gets there what an exact one gets
    let users = |a: &TrackApi| a.line_platform_users(other).chunks(4).map(|u| [u[0], u[1], u[2], u[3]].map(|x| x as u32)).collect::<std::collections::BTreeSet<_>>();
    let normal = users(&a);
    assert_eq!(a.set_line_exact(other, true), 0, "{}", a.issues());
    let at_stops = users(&a).into_iter().filter(|u| u[0] == st_b || u[0] == st_c).collect();
    assert!(normal == at_stops && [st_b, st_c].iter().all(|n| normal.iter().any(|u| u[0] == *n)), "{normal:?} {at_stops:?}");

    let at_first = |plats: &[(u32, u8, u8)]| plats.iter().filter(|p| p.0 == st_a).map(|p| (p.1, p.2)).collect::<Plats>();
    let arrivals = |a: &TrackApi| a.w.net.line_runs(ring).iter().filter_map(|run| run.last()).map(|s| (s.node, s.side, s.place.unwrap())).collect::<Vec<_>>();
    let check = |a: &TrackApi, ways: usize| {
        let net = &a.w.net;
        let stops = at_first(&arrivals(a));
        assert_eq!(stops.len(), ways);
        assert_eq!(at_first(net.line_plats(ring)), stops);
        let d = net.line_data(ring).unwrap();
        assert_eq!(at_first(&d.run_rules(net).plats), stops);
        let hint: Vec<(u32, u8, u8)> = a.line_platform_users(other).chunks(4).filter(|u| u[3] == ring as f64).map(|u| (u[0] as u32, u[1] as u8, u[2] as u8)).collect();
        assert_eq!(at_first(&hint), stops);
    };
    check(&a, 2);

    // moving where the return arrives moves it in the lists, and leaves the platform it had to another line
    assert_eq!(a.set_line_exact(ring, true), 0, "{}", a.issues());
    let mut moved = a.w.net.line_data(ring).unwrap();
    let was = *moved.circuit.runs()[1].last().unwrap();
    let place = a.w.net.side_places(st_a, was.side).into_iter().find(|&p| Some(p) != was.place).unwrap();
    let end = moved.circuit.runs()[1].len() - 1;
    super::platforms::move_visit(&mut moved, (1, end), st_a, was.side, Some(place));
    let way_in = |a: &TrackApi| *a.w.net.back_path(ring).unwrap().last().unwrap();
    // how another line's train stands to the platforms the return had first and moved to
    let aims = |a: &TrackApi, ins: [PathEntry; 2]| {
        let uses = a.w.net.plat_uses(&[st_a]);
        ins.map(|p| a.w.net.aimed_platform(&uses[0].1, st_a, was.side, p, Some(other)))
    };
    let had = way_in(&a);
    assert_eq!(a.commit_line_edit(ring, moved, super::crossovers::EditKind::Add, false), 0, "{}", a.issues());
    check(&a, 2);
    let ins = [had, way_in(&a)];
    assert_eq!(aims(&a, ins), [Aim::Aimed, Aim::Other]);
    assert_eq!(a.undo(), 0);
    check(&a, 2);
    assert_eq!(aims(&a, ins), [Aim::Other, Aim::Aimed]);
    assert_eq!(a.undo(), 0);

    assert_eq!(a.set_line_one_way(ring, true), 0, "{}", a.issues());
    check(&a, 1);
    let circle = a.w.net.line_data(ring).unwrap();
    for loop_kind in [LoopKind::Balloon, LoopKind::Circle] {
        a.w.net.put_line_with_service(ring, Some(LineData { loop_kind, ..circle.clone() }), false).unwrap();
        assert_eq!(a.w.net.line_plats(ring), a.w.net.line_places(ring as usize, true), "{loop_kind:?}");
        assert_eq!(at_first(a.w.net.line_plats(ring)).len(), 1, "{loop_kind:?}");
    }
}

/// T-7210: a line broken by an answered stop click reads as not running with no service while owed,
/// matching its settled row, while a routable answered stop click keeps running while owed.
#[test]
fn t7210_broken_line_reads_no_service_while_owed() {
    use crate::track::wasm::snapshot::LINE_INFO_STRIDE;
    use crate::track::wasm::test_util::{ends, free, scenes};

    let mut s = scenes::double_line();
    assert_eq!(s.a.add_route(&ends(free(0.0, 1000.0), free(1500.0, 1000.0)), &[], 2, false), 0, "{}", s.a.issues());
    let iso_e = (0..s.a.w.net.edge_count() as u32)
        .filter(|&e| s.a.w.net.edge_ok(e))
        .min_by(|&p, &q| s.a.w.net.project(p, 300.0, 1000.0).1.total_cmp(&s.a.w.net.project(q, 300.0, 1000.0).1))
        .unwrap();
    assert_eq!(s.a.add_station_as(3, iso_e, 300.0, 1000.0, 120, "IsoA".into(), scenes::TEMPLATE_SIDE, 2, 300.0, 1000.0), 0, "{}", s.a.issues());
    let iso_a = scenes::station_named(&s.a, "IsoA");
    s.a.construct_all();

    let l_brk = s.a.new_line_id();
    assert_eq!(s.a.set_line_with_trains(l_brk, &[s.west, s.east], 4, 2, 1, 0, 0, "Break".into()), 0, "{}", s.a.issues());
    let l_ctrl = s.a.new_line_id();
    assert_eq!(s.a.set_line_with_trains(l_ctrl, &[s.west, s.east], 4, 2, 1, 0, 0, "Ctrl".into()), 0, "{}", s.a.issues());

    let info_row = |a: &TrackApi, id: u32| -> Vec<f64> {
        a.lines_info()
            .chunks_exact(LINE_INFO_STRIDE)
            .find(|c| c[0] as u32 == id)
            .expect("line row")
            .to_vec()
    };

    let before = info_row(&s.a, l_brk);
    assert_eq!((before[2], before[3], before[4]), (1.0, 1.0, 0.0), "line starts running");

    s.a.set_answer_first(true);

    // 1. Routeless stop click on a running line while answered-first: owed, not running, broken, no run rows, empty path.
    assert_eq!(s.a.toggle_stop(l_brk, iso_a), 0, "{}", s.a.issues());
    assert!(s.a.owes(), "click leaves service work owed");
    let owed = info_row(&s.a, l_brk);
    assert_eq!(owed[2], 0.0, "broken line ok must be 0 while owed");
    assert_eq!(owed[3], 0.0, "broken line running must be 0 while owed");
    assert_eq!(owed[4], 1.0, "broken line broken flag must be 1 while owed");
    assert!(s.a.line_run_rows(l_brk).is_empty(), "broken line has no run rows while owed");
    assert!(s.a.line_path(l_brk).is_empty(), "broken line path is empty");
    assert!(s.a.line_stops(l_brk).contains(&iso_a), "iso_a kept in stops");

    // 2. Settled row is identical to the owed row.
    assert!(s.a.settle_owed(), "settle_owed processes the owed work");
    let settled = info_row(&s.a, l_brk);
    assert_eq!(settled, owed, "owed lines_info row must equal settled row");

    // 3. Control: routable stop click on another running line keeps ok 1, running 1 while owed.
    assert_eq!(s.a.toggle_stop(l_ctrl, s.mid), 0, "{}", s.a.issues());
    assert!(s.a.owes(), "control click leaves service work owed");
    let ctrl = info_row(&s.a, l_ctrl);
    assert_eq!((ctrl[2], ctrl[3], ctrl[4]), (1.0, 1.0, 0.0), "routable line stays running while owed");

    for exact in [false, true] {
        let scenes::DoubleLine { mut a, line, west, east, main, .. } = scenes::double_line();
        assert_eq!(a.set_stops(line, &[west, east]), 0, "{}", a.issues());
        if exact {
            assert_eq!(a.set_line_exact(line, true), 0, "{}", a.issues());
        }
        let entry = a.w.net.line_path(line).iter().copied().find(|&p| crate::track::net::path_edge(p) == main).unwrap();
        let slot = a.w.net.edge_recs[main as usize].slot_of(crate::track::net::path_key(entry)).unwrap();
        assert_eq!(a.add_line_via(line, main, slot as u32, 0.75), 0, "{}", a.issues());
        assert_eq!(a.set_line_one_way(line, true), 0, "{}", a.issues());
        assert_eq!(info_row(&a, line)[3], 1.0);
        a.set_answer_first(true);
        for (stop, left) in [(east, 1), (west, 0)] {
            assert_eq!(a.toggle_stop(line, stop), 0, "{}", a.issues());
            assert_eq!(a.line_stops(line).len(), left);
            assert!(a.owes());
            let owed = info_row(&a, line);
            assert_eq!(&owed[2..5], &[0.0; 3], "exact {exact}, {left} stops");
            assert!(a.settle_owed());
            assert_eq!(info_row(&a, line), owed);
            let d = a.w.net.line_data(line).unwrap();
            assert_eq!((d.circuit.has_vias(), d.one_way), (left == 1, left == 1));
        }
        assert_eq!(a.undo(), 0);
        let restored = a.w.net.line_data(line).unwrap();
        assert_eq!(restored.stops, [west]);
        assert!(restored.circuit.has_vias() && restored.one_way);
    }
}

/// An exact line's stops as its trains run them: an open line's ring, a loop's laps.
fn laps(d: &LineData) -> Vec<Vec<crate::track::runs::RunStop>> {
    match d.ring() {
        Some(ring) => vec![ring.stops],
        None if crate::track::runs::exact_closed(&d.circuit.runs()[0]) => d.circuit.runs().iter().map(|run| run.get(1..).unwrap_or(&[]).to_vec()).collect(),
        None => vec![d.circuit.runs()[0].clone()],
    }
}

/// Fails unless a click left every other stop of an exact line where it was: it put in, moved or took off one stop, or on a
/// whole station (`station`) only that one's. The runs must meet already, with nothing left to add at an end.
pub(crate) fn only_clicked_changed(net: &Network, before: &LineData, after: &LineData, station: Option<u32>) {
    use crate::track::runs::{exact_closed, RunStop};
    if !before.exact || !after.exact || exact_closed(&before.circuit.runs()[0]) != exact_closed(&after.circuit.runs()[0]) {
        return;
    }
    let shared = crate::track::net::Circuit::new(after.circuit.runs().clone());
    assert_eq!(shared.runs(), after.circuit.runs(), "the runs don't meet, before {:?}", before.circuit.runs());

    // (a stop the router places has its platform once the line runs)
    // (an end that trains turned at has its platform for the way its track runs once a stop is put in past it)
    // (and one with a list, its own platform's track running against its trains, keeps another of it where the stop was put in at
    // its own station, `put_in`)
    let same = |a: &RunStop, b: &RunStop, put_in: Option<u32>| {
        a.node == b.node && (a.one_platform_with(b) || !a.is_pinned() || !b.is_pinned() || net.turned_round(a).is_some_and(|t| t.same_plat(b))
            || put_in == Some(a.node) && a.side == b.side && b.place.is_some_and(|p| a.lights(p))
                && a.place.is_some_and(|own| net.against_places(a.node, a.side).contains(&own)))
    };
    let round_but = |a: &[RunStop], b: &[RunStop], put_in: Option<u32>| {
        a.len() == b.len() && (a.is_empty() || (0..a.len()).any(|k| (0..a.len()).all(|i| same(&a[i], &b[(i + k) % b.len()], put_in))))
    };
    let round = |a: &[RunStop], b: &[RunStop]| round_but(a, b, None);
    // two stops at one platform left next to each other are one
    let without = |a: &[RunStop], i: usize| {
        let mut left = a.to_vec();
        left.remove(i);
        left.dedup_by(|x, y| x.is_pinned() && x.same_plat(y));
        if left.len() > 1 && left[0].same_plat(left.last().unwrap()) {
            left.pop();
        }
        left
    };
    let one_apart = |a: &[RunStop], b: &[RunStop]| {
        (0..a.len()).any(|i| round(&without(a, i), b))
            || (0..b.len()).any(|i| round_but(a, &without(b, i), Some(b[i].node)))
            || (0..a.len()).any(|i| (0..b.len()).any(|j| round(&without(a, i), &without(b, j))))
    };
    let (old, new) = (laps(before), laps(after));
    let told = || format!("before {:?}, after {:?}", before.circuit.runs(), after.circuit.runs());
    if let Some(s) = station {
        let others = |laps: &[Vec<RunStop>]| -> Vec<Vec<RunStop>> {
            laps.iter().map(|lap| lap.iter().copied().filter(|x| x.node != s && x.serves != s).collect()).collect()
        };
        assert!(others(&old).iter().zip(&others(&new)).all(|(a, b)| round(a, b)), "a click on station {s} changed other stops: {}", told());
        return;
    }
    // (a longer stem's end is one stop, where both laps start and end)
    if let ([a0, a1], [Some((x, b0)), Some((y, b1))]) = (&old[..], &new.iter().map(|lap| lap.split_last()).collect::<Vec<_>>()[..]) {
        if after.balloon() && x.same_plat(y) && round(a0, b0) && round(a1, b1) {
            return;
        }
    }
    let changed: Vec<_> = old.iter().zip(&new).filter(|(a, b)| !round(a, b)).collect();
    assert!(old.len() == new.len() && changed.len() <= 1 && changed.iter().all(|(a, b)| one_apart(a, b)), "a click changed more than one stop: {}", told());
}

/// T-7864: on a line out to a turn and back round a loop, whichever stop is clicked last, a click past an end puts in that
/// stop alone and the line's trains stop at every platform clicked, in the order they pass them.
#[test]
fn t7864_a_click_changes_one_stop() {
    picks_survive_stop_list_edits();
    waypoints_keep_their_order_without_a_stop();
    a_station_off_the_way_is_served_both_ways();
    a_platform_past_the_end_ends_the_line();
    a_passed_end_is_an_ordinary_stop();
    a_stop_past_the_end_takes_its_sign_off();
    a_waypoint_past_the_end_takes_its_sign_off();
    a_waypoint_past_a_normal_end();
    a_waypoint_on_the_longer_way_round();
    closed_one_way_at_a_turning_end();
    use crate::track::wasm::test_util::scenes::{piece_near, station_named, teardrop, TeardropShape, TEMPLATE_SIDE};
    let mut s = teardrop(TeardropShape { loop_tracks: 1, ..Default::default() });
    let e = piece_near(&s.a, 3400.0, 0.0);
    assert_eq!(s.a.add_station_as(3, e, 3400.0, 0.0, 120, "Near".into(), TEMPLATE_SIDE, 2, 3400.0, 0.0), 0, "{}", s.a.issues());
    assert_eq!(s.a.construct_all(), 0, "{}", s.a.issues());
    let (d, l, k) = (s.first, s.mid, station_named(&s.a, "Near"));
    let snap = s.a.save();
    // (side 0 towards the loop, 1 back from it)
    let round = [(k, 1), (l, 1), (d, 1), (l, 0)];
    for clicks in [[(k, 1), (l, 1), (l, 0), (d, 1)], [(l, 1), (l, 0), (d, 1), (k, 1)]] {
        let mut a = api();
        assert!(a.load(&snap));
        a.set_cash(1e9);
        let line = a.new_line_id();
        assert_eq!(a.set_line_with_trains(line, &[], 4, 2, 0, 0, 0, "L".into()), 0, "{}", a.issues());
        assert_eq!(a.set_line_exact(line, true), 0, "{}", a.issues());
        for (i, &(n, side)) in clicks.iter().enumerate() {
            let place = a.w.net.side_places(n, side).first().map_or(super::platforms::NO_PLACE as u32, |&p| p as u32);
            assert_eq!(a.platform_stop(line, n, side as u32, place), 0, "{clicks:?} #{i}: {}", a.issues());
        }
        let ring = |a: &TrackApi| laps(&a.w.net.line_data(line).unwrap()).remove(0).iter().map(|x| (x.node, x.side)).collect::<Vec<_>>();
        let runs_as = |a: &TrackApi, want: &[(u32, u8)]| {
            let got = ring(a);
            assert!(!a.line_broken(line) && got.len() == want.len(), "{clicks:?}: {got:?}, want {want:?}");
            assert!((0..got.len()).any(|r| (0..got.len()).all(|i| got[(i + r) % got.len()] == want[i])), "{clicks:?}: {got:?}, want {want:?}");
        };
        runs_as(&a, &round);

        // An end taken off leaves the others as they are, and so does the same stop put back.
        let runs = a.w.net.line_runs(line).clone();
        for (r, end) in [(0, *runs[0].last().unwrap()), (1, *runs[1].last().unwrap())] {
            assert_eq!(a.take_place(line, place_of(&a, line, r, runs[r as usize].len() as u32 - 1)), 0, "{}", a.issues());
            runs_as(&a, &round.iter().copied().filter(|x| *x != (end.node, end.side)).collect::<Vec<_>>());
            assert_eq!(a.platform_stop(line, end.node, end.side as u32, end.place.map_or(255, u32::from)), 0, "{}", a.issues());
            runs_as(&a, &round);
            assert_eq!([a.undo(), a.undo()], [0, 0]);
        }

        // A waypoint stays between the stops it was between when a click past an end moves that end.
        assert_eq!(a.add_line_via(line, s.loop_out, 0, 0.5), 0, "{}", a.issues());
        let hop = a.w.net.line_vias(line)[0].hop;
        let (r, i) = laps_at(&a, line, (d, 1));
        assert_eq!(a.take_place(line, place_of(&a, line, r, i)), 0, "{}", a.issues());
        assert_eq!(a.w.net.line_vias(line).iter().map(|v| v.hop).collect::<Vec<_>>(), [hop]);
        let place = a.w.net.side_places(d, 1)[0];
        assert_eq!(a.platform_stop(line, d, 1, place as u32), 0, "{}", a.issues());
        assert_eq!(a.w.net.line_vias(line).iter().map(|v| v.hop).collect::<Vec<_>>(), [hop]);
        runs_as(&a, &round);
    }

    // Stopped at twice, a platform loses its later stop first.
    let mut s = crate::track::wasm::test_util::scenes::double_line();
    let l = s.line;
    assert_eq!(s.a.set_line_exact(l, true), 0, "{}", s.a.issues());
    let ring = |a: &TrackApi| laps(&a.w.net.line_data(l).unwrap()).remove(0).iter().map(|x| x.plat_key()).collect::<Vec<_>>();
    let out = s.a.w.net.line_runs(l)[0][1].plat_key();
    let place = out.2.map_or(255, u32::from);
    assert_eq!(s.a.put_stop_by(l, place_of(&s.a, l, 1, 1), false, s.mid, out.1 as u32, place), 0, "{}", s.a.issues());
    for left in [1, 0] {
        let mut want = ring(&s.a);
        want.remove(want.iter().rposition(|&x| x == out).unwrap());
        assert_eq!(want.iter().filter(|&&x| x == out).count(), left);
        assert_eq!(s.a.platform_stop(l, s.mid, out.1 as u32, place), 0, "{}", s.a.issues());
        let got = ring(&s.a);
        assert!(got.len() == want.len() && (0..got.len()).any(|k| (0..got.len()).all(|i| got[(i + k) % got.len()] == want[i])), "{got:?}, want {want:?}");
    }
}

/// The last stop with one turn back sign left, and then a stop past it: trains no longer turn back there, and stop at its
/// platform the way that track runs.
fn a_stop_past_the_end_takes_its_sign_off() {
    use crate::track::{runs::RunStop, wasm::test_util::{light_all_ends, scenes, set_end}};
    let mut s = scenes::straight(2, 6000.0, &[(300.0, "A"), (2700.0, "B"), (5700.0, "C")]);
    let [first, b, c] = s.stations[..] else { panic!() };
    let a = &mut s.a;
    assert_eq!(a.set_station_upgrade(&[b], crate::track::upgrades::TERMINAL, true), 0, "{}", a.issues());
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &[first, b], 4, 2, 0, 0, 0, "L".into()), 0, "{}", a.issues());
    light_all_ends(a);
    assert_eq!(a.set_line_exact(l, true), 0, "{}", a.issues());
    set_end(a, l);
    let end = *a.w.net.line_runs(l)[0].last().unwrap();
    assert!(end.node == b && end.turns_here() && end.picked(), "premise: one sign left, {end:?}");
    assert_eq!(a.toggle_stop(l, c), 0, "{}", a.issues());
    a.settle_owed();
    assert!(!a.line_broken(l), "{}", a.issues());
    let at_b: Vec<RunStop> = a.w.net.line_runs(l).iter().flatten().filter(|x| x.node == b).copied().collect();
    let [stop] = at_b[..] else { panic!("one stop at B: {at_b:?}") };
    assert!(stop.lit == 0 && stop.place == end.place && a.w.net.side_places(b, stop.side).contains(&stop.place.unwrap()), "{stop:?}");
}

/// How a waypoint is clicked onto the track: with shift, or by the row after a stop (before it, where `true`).
#[derive(Clone, Copy, Debug)]
enum ViaClick {
    Shift,
    Row(u32, bool),
}

/// A waypoint for line `l` at `(x, y)`, on the track in `slot`.
fn via_click(a: &mut TrackApi, l: u32, (x, y): (f64, f64), slot: u32, click: ViaClick) -> u32 {
    let net = &a.w.net;
    let e = (0..net.edge_count() as u32).filter(|&e| net.edge_ok(e) && !net.is_crossover_single(e)).min_by(|&p, &q| net.project(p, x, y).1.total_cmp(&net.project(q, x, y).1)).unwrap();
    let at = net.project(e, x, y).0 / net.edge_len[e as usize];
    let r = match click {
        ViaClick::Shift => a.add_line_via(l, e, slot, at),
        ViaClick::Row(n, before) => {
            let (r, i) = (0..2).find_map(|r| {
                let run = &a.w.net.line_runs(l)[r];
                (1..run.len()).find(|&i| run[i].node == n).map(|i| (r, i))
            }).unwrap();
            a.put_via(l, e, slot, at, None, Some(place_of(a, l, r as u32, i as u32)), before)
        }
    };
    a.settle_owed();
    r
}

/// Line `l` runs, stopping at `n` once on the way to a waypoint past it, where its trains turn: no list and no signs there.
#[track_caller]
fn passes_to_waypoint(a: &TrackApi, l: u32, n: u32, what: &str) -> crate::track::runs::RunStop {
    assert!(!a.line_broken(l) && a.runs_join(l), "{what}: {}", a.issues());
    let d = a.w.net.line_data(l).unwrap();
    let runs = d.circuit.runs();
    let arrivals = (0..2).flat_map(|r| (0..runs[r].len()).map(move |i| (r, i))).filter(|&(r, i)| d.circuit.arrival(r, i) == (r, i));
    let at: Vec<_> = arrivals.map(|(r, i)| runs[r][i]).filter(|s| s.node == n).collect();
    let [stop] = at[..] else { panic!("{what}: one stop, {at:?}") };
    assert!(stop.lit == 0 && a.line_turn_signs(l).chunks_exact(5).all(|s| s[0] as u32 != n), "{what}: {stop:?}");
    for (r, run) in runs.iter().enumerate().filter(|(_, run)| run.last().unwrap().node == n) {
        let paths = a.w.net.stored_paths(l);
        assert!(!a.w.net.turns_back(*paths[r].last().unwrap(), paths[1 - r][0]), "{what}: trains turn at {:?}", run.last());
    }
    stop
}

/// T-8580: and so for a waypoint past the last stop, whichever way it is clicked: trains stop there, turn past it and come back
/// as they do without a Terminal.
fn a_waypoint_past_the_end_takes_its_sign_off() {
    use crate::track::wasm::test_util::{auto_off, light_all_ends, scenes, via_at};
    use crate::track::upgrades::TERMINAL;
    let l = 0;
    // (the line from A by M to B, or from B by N to C, with B its Terminal)
    let scene = |first: bool, terminal: bool| {
        let mut s = scenes::straight(2, 6000.0, &[(300.0, "A"), (1500.0, "M"), (2700.0, "B"), (4200.0, "N"), (5700.0, "C")]);
        assert_eq!(s.a.construct_all(), 0, "{}", s.a.issues());
        let stops: [u32; 3] = s.stations[if first { 2..5 } else { 0..3 }].try_into().unwrap();
        assert_eq!(s.a.set_line_with_trains(l, &stops, 4, 2, 0, 0, 0, "L".into()), 0, "{}", s.a.issues());
        let b = s.stations[2];
        if terminal {
            assert_eq!(s.a.set_station_upgrade(&[b], TERMINAL, true), 0, "{}", s.a.issues());
            light_all_ends(&mut s.a);
        }
        assert_eq!(s.a.set_line_exact(l, true), 0, "{}", s.a.issues());
        s.a.settle_owed();
        (s.a, b, stops[1])
    };
    let end_at = |a: &TrackApi, b: u32| *a.w.net.line_runs(l).iter().filter_map(|r| r.last()).find(|s| s.node == b).unwrap();
    // One sign left at B: on the platform whose track runs with the trains coming in, or against them.
    let one_sign = |a: &mut TrackApi, b: u32, with: bool| {
        let end = end_at(a, b);
        let off = a.w.net.station_places(b).into_iter().find(|p| a.w.net.against_places(b, end.side).contains(p) == with).unwrap();
        assert_eq!(a.platform_stop(l, b, end.side as u32, off as u32), 0, "{}", a.issues());
        a.settle_owed();
        let end = end_at(a, b);
        assert!(end.turns_here() && end.picked() && end.place != Some(off), "premise: one sign left, {end:?}");
        end
    };
    let trip = |a: &TrackApi| (a.w.svc.lines[l as usize].round_trip[0], a.w.svc.lines[l as usize].lap_m());
    let data = |a: &TrackApi| a.w.net.line_data(l).unwrap();

    for first in [false, true] {
        let x = (if first { 2200.0 } else { 3200.0 }, 0.0);
        let clicks = |b: u32, m: u32| [ViaClick::Shift, ViaClick::Row(b, first), ViaClick::Row(m, first)];
        for (k, slot) in (0..3).flat_map(|k| [0, 1].map(|slot| (k, slot))) {
            let (mut a, b, m) = scene(first, false);
            assert_eq!(via_click(&mut a, l, x, slot, clicks(b, m)[0]), 0, "{}", a.issues());
            passes_to_waypoint(&a, l, b, "no Terminal");
            let (plain, plain_paths) = (trip(&a), a.w.net.stored_paths(l).map(<[_]>::to_vec));
            for signs in [None, Some(true), Some(false)] {
                let (mut a, b, m) = scene(first, true);
                let click = clicks(b, m)[k];
                let what = format!("first {first}, {click:?} on track {slot}, signs {signs:?}");
                if let Some(with) = signs {
                    one_sign(&mut a, b, with);
                }
                let (was, end) = (data(&a), end_at(&a, b));
                assert_eq!(via_click(&mut a, l, x, slot, click), 0, "{what}: {}", a.issues());
                let stop = passes_to_waypoint(&a, l, b, &what);
                let now = trip(&a);
                if signs == Some(false) {
                    assert_eq!((stop.place, stop.side), (end.place, 1 - end.side), "{what}");
                    assert!((now.1 - plain.1).abs() < 1e-3, "{what}: {now:?}, {plain:?} without a Terminal: {:?} and {:?}", a.w.net.stored_paths(l), plain_paths);
                    // (the same platform picked at a station without a Terminal)
                    let (mut c, ..) = scene(first, true);
                    one_sign(&mut c, b, false);
                    assert_eq!(c.set_station_upgrade(&[b], TERMINAL, false), 0, "{}", c.issues());
                    c.settle_owed();
                    assert!(end_at(&c, b).same_plat(&end) && end_at(&c, b).lit == 0, "premise: {:?}", end_at(&c, b));
                    assert_eq!(via_click(&mut c, l, x, slot, click), 0, "{what}, no Terminal: {}", c.issues());
                    assert!(passes_to_waypoint(&c, l, b, &what).same_plat(&stop), "{what}, no Terminal");
                    assert!((now.0 - trip(&c).0).abs() < 1e-6, "{what}: {now:?}, {:?} without a Terminal", trip(&c));
                    let (r, hop, _) = data(&a).circuit.all_vias().next().unwrap();
                    assert_eq!(a.w.net.line_runs(l)[r][hop + 1].node, b, "{what}: right before B");
                } else {
                    assert!(stop.side == end.side && (now.0 - plain.0).abs() < 1.0, "{what}: {stop:?}, {now:?} for {plain:?}");
                }
                let placed = data(&a);

                assert_eq!(a.undo(), 0);
                a.settle_owed();
                assert_eq!(data(&a), was, "{what}: undo");
                assert_eq!(via_click(&mut a, l, x, slot, click), 0, "{what}: {}", a.issues());
                assert_eq!(a.take_place(l, via_at(&a, l, 0)), 0, "{what}: {}", a.issues());
                a.settle_owed();
                assert_eq!(data(&a), was, "{what}: taken off at once");
                assert_eq!(via_click(&mut a, l, x, slot, click), 0, "{what}: {}", a.issues());

                assert_eq!(a.take_stop(l, m), 0, "{what}: {}", a.issues());
                a.settle_owed();
                assert!(passes_to_waypoint(&a, l, b, &what).same_plat(&stop), "{what}: a stop off");
                let mut c = api();
                assert!(c.load(&a.save()));
                assert!(passes_to_waypoint(&c, l, b, &what).same_plat(&stop), "{what}: saved and opened");
                assert_eq!(placed.circuit.all_vias().count(), 1);

                if signs == Some(false) && k == 0 {
                    // Once the waypoint is off B's stop is still its arrow. The other platform and then the arrow off: the signs are back.
                    let lit = |a: &TrackApi| a.line_platforms(l).chunks_exact(7).filter(|p| p[0] as u32 == b && p[3] == 1.0).map(|p| (p[1] as u8, p[4] as u8)).collect::<Vec<_>>();
                    let arrow = (stop.side, stop.place.unwrap());
                    assert_eq!(lit(&a), [arrow], "{what}");
                    assert_eq!(a.take_place(l, via_at(&a, l, 0)), 0, "{what}: {}", a.issues());
                    a.settle_owed();
                    assert!(!a.line_broken(l) && lit(&a) == [arrow], "{what}, the waypoint off: {:?}", a.w.net.line_runs(l));
                    assert!(a.w.net.line_runs(l).iter().flatten().filter(|s| s.node == b).all(|s| s.same_plat(&stop)), "{what}: {:?}", a.w.net.line_runs(l));
                    let other = a.w.net.station_places(b).into_iter().find(|&p| p != arrow.1).unwrap();
                    for (side, place) in [(end.side, other), arrow] {
                        assert_eq!(a.platform_stop(l, b, side as u32, place as u32), 0, "{what}: {}", a.issues());
                        a.settle_owed();
                    }
                    assert!(!a.line_broken(l) && lit(&a) == [(end.side, other)], "{what}: {:?}", a.w.net.line_runs(l));
                    assert_eq!(a.line_turn_signs(l).chunks_exact(5).filter(|s| s[0] as u32 == b).count(), 2, "{what}: the signs are back");
                }
            }
        }
    }

    // Automatic crossovers off: the click offers the one it needs. With that one gone again the line stops, and shows no signs.
    let (mut a, b, _) = scene(false, true);
    // (a stopped line keeps no planned crossover, so the others are built)
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    a.settle_owed();
    let singles =|a: &TrackApi| (0..a.w.net.edge_count() as u32).filter(|&e| a.w.net.edge_ok(e) && a.w.net.is_crossover_single(e)).collect::<Vec<_>>();
    let (was, before) = (data(&a), singles(&a));
    auto_off(&mut a);
    assert_ne!(via_click(&mut a, l, (3200.0, 0.0), 0, ViaClick::Shift), 0);
    assert_eq!((a.issue_kinds(), data(&a)), (format!("NeedCrossovers:{l}"), was));
    a.set_auto_crossovers(true);
    assert_eq!(via_click(&mut a, l, (3200.0, 0.0), 0, ViaClick::Shift), 0, "{}", a.issues());
    auto_off(&mut a);
    let laid: Vec<u32> = singles(&a).into_iter().filter(|e| !before.contains(e)).collect();
    let [xo] = laid[..] else { panic!("one crossover past B: {laid:?}") };
    let [p, q] = [a.w.net.edge_a[xo as usize], a.w.net.edge_b[xo as usize]].map(|n| a.w.net.node_x[n as usize]);
    assert_eq!(a.delete_edge(xo), 0, "{}", a.issues());
    a.settle_owed();
    assert!(a.line_broken(l) && a.line_turn_signs(l).chunks_exact(5).all(|s| s[0] as u32 != b), "{:?}", a.line_turn_signs(l));
    crate::track::wasm::test_util::draw_xo(&mut a, p.min(q), 2.0, p.max(q), -2.0);
    a.settle_owed();
    passes_to_waypoint(&a, l, b, "the crossover drawn again");

    // A stopped line whose last stop has the side of a neighbour that is gone: what is past it goes by the one it has.
    for (x, past) in [(3200.0, true), (2200.0, false)] {
        let (mut a, b, _) = scene(true, true);
        let (old, first) = (end_at(&a, b), crate::track::runs::RunStop::auto(scenes::station_named(&a, "A")));
        auto_off(&mut a);
        let mut d = data(&a);
        d.circuit.set_runs(&a.w.net, [vec![first, old], vec![old, first]]);
        assert_eq!(a.commit_unrouted(l, &d, vec![], crate::track::wasm::crossovers::EditKind::Add), 0, "{}", a.issues());
        a.settle_owed();
        let end = end_at(&a, b);
        assert!(a.line_broken(l) && end.lit != 0 && end.side == old.side, "premise: {:?}", a.w.net.line_runs(l));
        assert_eq!(via_click(&mut a, l, (x, 0.0), 0, ViaClick::Shift), 0, "{}", a.issues());
        assert_eq!(end_at(&a, b).lit == 0, past, "a waypoint at {x}: {:?}", end_at(&a, b));
        assert_eq!(a.line_turn_signs(l).chunks_exact(5).any(|s| s[0] as u32 == b), !past, "a waypoint at {x}");
    }
}

/// T-8580: and on a line without Exact stops: one sign clicked, the game's own two, and the arrow. The waypoint is on the
/// station's piece of track, and on another.
fn a_waypoint_past_a_normal_end() {
    use crate::track::wasm::test_util::{light_all_ends, scenes, via_at};
    for parts in [&[6000.0][..], &[2900.0, 6000.0]] {
        let scene = || {
            let mut s = scenes::straight_in_parts(crate::track::wasm::test_util::api_rich(), 2, parts, &[(300.0, "West"), (1500.0, "Mid"), (2700.0, "East")]);
            assert_eq!(s.a.construct_all(), 0, "{}", s.a.issues());
            assert_eq!(s.a.set_line_with_trains(0, &s.stations, 4, 2, 0, 0, 0, "L".into()), 0, "{}", s.a.issues());
            assert_eq!(s.a.set_station_upgrade(&[s.stations[2]], crate::track::upgrades::TERMINAL, true), 0, "{}", s.a.issues());
            light_all_ends(&mut s.a);
            s.a.settle_owed();
            (s.a, 0, s.stations[1], s.stations[2], (3200.0, 0.0))
        };
        let end_at = |a: &TrackApi, l: u32, n: u32| *a.w.net.line_runs(l).iter().filter_map(|r| r.last()).find(|s| s.node == n).unwrap();
        let signs = |a: &TrackApi, l: u32, n: u32| a.line_turn_signs(l).chunks_exact(5).filter(|s| s[0] as u32 == n).count();

        for off in 0..2 {
            let (mut a, l, _, east, xy) = scene();
            let end = end_at(&a, l, east);
            let place = a.w.net.station_places(east)[off];
            assert_eq!(a.platform_stop(l, east, end.side as u32, place as u32), 0, "{}", a.issues());
            a.settle_owed();
            let end = end_at(&a, l, east);
            assert!(end.turns_here() && end.picked(), "premise: {end:?}");
            assert_eq!(via_click(&mut a, l, xy, 0, ViaClick::Shift), 0, "{}", a.issues());
            assert_eq!(passes_to_waypoint(&a, l, east, "one sign clicked").place, end.place);
        }

        let (mut a, l, mid, east, xy) = scene();
        assert!(!end_at(&a, l, east).is_pinned() && signs(&a, l, east) == 2, "premise: the game's own two");
        assert_eq!(via_click(&mut a, l, xy, 0, ViaClick::Shift), 0, "{}", a.issues());
        passes_to_waypoint(&a, l, east, "the game's own two");
        assert_eq!(a.take_stop(l, mid), 0, "{}", a.issues());
        assert_eq!(a.take_place(l, via_at(&a, l, 0)), 0, "{}", a.issues());
        a.settle_owed();
        assert_eq!((signs(&a, l, east), end_at(&a, l, east).lit.count_ones()), (2, 2), "the waypoint off: {:?}", end_at(&a, l, east));

        let (mut a, l, _, east, xy) = scene();
        let back = 1 - end_at(&a, l, east).side;
        let arrow = a.w.net.side_places(east, back)[0];
        assert_eq!(a.platform_stop(l, east, back as u32, arrow as u32), 0, "{}", a.issues());
        a.settle_owed();
        assert!(end_at(&a, l, east).side == back && signs(&a, l, east) == 2, "premise: the arrow beside the signs");
        assert_eq!(via_click(&mut a, l, xy, 0, ViaClick::Shift), 0, "{}", a.issues());
        passes_to_waypoint(&a, l, east, "after the arrow");
    }
}

/// T-8580: on a ring, a line that goes the longer way round to its last stop: a waypoint on that way keeps the signs, one just
/// past the stop, by the row after it, takes them off.
fn a_waypoint_on_the_longer_way_round() {
    use crate::track::wasm::test_util::{light_all_ends, scenes};
    for (xy, past) in [((-300.0, -1500.0), false), ((1400.0, -1500.0), true)] {
        let scenes::DoubleRing { mut a, st_a, st_b, st_c, st_d } = scenes::double_ring();
        // (A and D are on the west side of the ring; B and C face each other across its east side)
        let short = a.new_line_id();
        assert_eq!(a.set_line_with_trains(short, &[st_b, st_c], 4, 2, 0, 0, 0, "S".into()), 0, "{}", a.issues());
        a.settle_owed();
        let short_m = a.w.svc.lines[short as usize].runs[0].len;
        assert_eq!(a.remove_line(short), 0, "{}", a.issues());
        let l = a.new_line_id();
        assert_eq!(a.set_line_with_trains(l, &[st_b, st_a, st_d, st_c], 4, 2, 0, 0, 0, "L".into()), 0, "{}", a.issues());
        assert_eq!(a.set_station_upgrade(&[st_c], crate::track::upgrades::TERMINAL, true), 0, "{}", a.issues());
        light_all_ends(&mut a);
        assert_eq!(a.set_line_exact(l, true), 0, "{}", a.issues());
        a.settle_owed();
        let signs = |a: &TrackApi| a.line_turn_signs(l).chunks_exact(5).filter(|s| s[0] as u32 == st_c).count();
        let end = *a.w.net.line_runs(l)[0].last().unwrap();
        let long_m = a.w.svc.lines[l as usize].runs[0].len;
        assert!(long_m > short_m + 1000.0, "premise: the longer way, {long_m} m for {short_m}");
        assert!(end.node == st_c && end.turns_here() && signs(&a) == 2 && a.w.net.side_heading(st_c, end.side).unwrap().cos() > 0.0, "premise: in from the west, {end:?}");
        // (shift+click puts the one past C at B, the other end, from where trains reach it about 1 s quicker)
        let click = if past { ViaClick::Row(st_c, false) } else { ViaClick::Shift };
        assert_eq!(via_click(&mut a, l, xy, 0, click), 0, "{}", a.issues());
        assert!(!a.line_broken(l), "{}", a.issues());
        assert_eq!(signs(&a), if past { 0 } else { 2 }, "a waypoint at {xy:?}: {:?}", a.w.net.line_runs(l));
    }
}

/// T-7864: a stop taken off from between two waypoints leaves them in the order trains pass them.
fn waypoints_keep_their_order_without_a_stop() {
    use crate::track::wasm::test_util::scenes::straight;
    let mut s = straight(2, 6000.0, &[(300.0, "A"), (2700.0, "B"), (5700.0, "C")]);
    assert_eq!(s.a.construct_all(), 0, "{}", s.a.issues());
    let [a, b, c] = s.stations[..] else { panic!() };
    let l = s.a.new_line_id();
    assert_eq!(s.a.set_line_with_trains(l, &[a, b, c], 4, 2, 0, 0, 0, "L".into()), 0, "{}", s.a.issues());
    assert_eq!(s.a.set_line_exact(l, true), 0, "{}", s.a.issues());
    let e = crate::track::wasm::test_util::scenes::piece_near(&s.a, 1500.0, 0.0);
    let key = crate::track::net::path_key(s.a.w.net.line_path(l)[0]);
    let slot = s.a.w.net.edge_recs[e as usize].recs().iter().position(|r| r.key == key).unwrap() as u32;
    for x in [1500.0, 4200.0] {
        assert_eq!(s.a.add_line_via(l, e, slot, x / 6000.0), 0, "{}", s.a.issues());
    }
    let before = s.a.w.net.line_data(l).unwrap();
    let run = before.circuit.rows()[0].run as usize;
    assert_eq!(before.circuit.rows().iter().map(|v| (v.run as usize, v.hop_idx)).collect::<Vec<_>>(), [(run, 0), (run, 1)], "premise: a waypoint each side of B");
    assert_eq!(before.circuit.runs()[run].iter().map(|x| x.node).collect::<Vec<_>>()[1], b);

    // B's other platform put in on the hop to B goes on the side of the waypoint asked for.
    let (net, ring) = (&s.a.w.net, before.ring().unwrap());
    let old = before.circuit.runs()[run][1];
    let other = crate::track::runs::RunStop { side: 1 - old.side, place: Some(net.side_places(b, 1 - old.side)[0]), ..old };
    for (split, hop) in [(0, 1), (1, 0)] {
        let line = before.recut(net, &ring, &ring.insert(&[ring.places[run][0]], other, None), Some(split));
        assert_eq!(line.circuit.runs()[run][1..3], [other, old]);
        assert_eq!(line.circuit.rows().iter().map(|v| (v.run as usize, v.hop_idx)).collect::<Vec<_>>(), [(run, hop), (run, 2)], "{split} waypoints before it");
    }

    assert_eq!(s.a.take_place(l, place_of(&s.a, l, run as u32, 1)), 0, "{}", s.a.issues());
    let hop = if run == 0 { (a, c) } else { (c, a) };
    assert_eq!(s.a.w.net.line_vias(l).iter().map(|v| (v.s, v.hop)).collect::<Vec<_>>(), before.circuit.rows().iter().map(|v| (v.s, hop)).collect::<Vec<_>>());
}

/// T-7864: zoomed out, a click on a station on another way between two stops puts in a stop each way, where trains go by
/// it both ways, and one past an end puts in the one stop there.
fn a_station_off_the_way_is_served_both_ways() {
    let mut s = crate::track::wasm::test_util::scenes::split_doubles(api());
    let l = s.a.new_line_id();
    assert_eq!(s.a.set_line_with_trains(l, &[s.w[1], s.south[0]], 4, 2, 0, 0, 0, "L".into()), 0, "{}", s.a.issues());
    assert_eq!(s.a.set_line_exact(l, true), 0, "{}", s.a.issues());
    let count = |a: &TrackApi, n: u32| a.w.net.line_data(l).unwrap().ring().unwrap().stops.iter().filter(|x| x.node == n).count();
    assert_eq!(s.a.toggle_stop(l, s.east), 0, "{}", s.a.issues());
    assert_eq!((count(&s.a, s.east), count(&s.a, s.south[0])), (1, 1), "past the end");
    assert_eq!(s.a.take_stop(l, s.south[0]), 0, "{}", s.a.issues());

    // The line takes one branch each way now; the station clicked is on the other.
    let passed = |a: &TrackApi, n: u32| {
        let d = a.w.net.line_data(l).unwrap();
        crate::track::runs::path_stands(&a.w.net, &d.path, n) || d.back.as_ref().is_some_and(|b| crate::track::runs::path_stands(&a.w.net, &b.path, n))
    };
    let off = [s.north, s.south[0]].into_iter().find(|&n| !passed(&s.a, n)).expect("premise: the trains leave out one branch");
    assert_eq!(s.a.toggle_stop(l, off), 0, "{}", s.a.issues());
    assert_eq!(count(&s.a, off), 2, "runs {:?}", s.a.w.net.line_runs(l));

    // A way so much longer that going by it once and turning there costs less than going by it both ways.
    use crate::track::wasm::test_util::{ends, scenes};
    let mut s = scenes::straight(2, 10000.0, &[(1200.0, "A"), (8800.0, "B")]);
    let e = scenes::piece_near(&s.a, 5000.0, 0.0);
    let bow = [3500.0, 1500.0, 300.0, 0.0, 3500.0, 4000.0, 300.0, 0.0, 6500.0, 4000.0, 300.0, 0.0, 6500.0, 1500.0, 300.0, 0.0];
    assert_eq!(s.a.add_route(&ends([2.0, e as f64, 2000.0, 0.0, 0.0], [2.0, e as f64, 8000.0, 0.0, 0.0]), &bow, 2, false), 0, "{}", s.a.issues());
    let e = scenes::piece_near(&s.a, 5000.0, 4000.0);
    assert_eq!(s.a.add_station_as(3, e, 5000.0, 4000.0, 120, "Long".into(), scenes::TEMPLATE_SIDE, 2, 5000.0, 4000.0), 0, "{}", s.a.issues());
    assert_eq!(s.a.construct_all(), 0, "{}", s.a.issues());
    let long = scenes::station_named(&s.a, "Long");
    assert_eq!(s.a.set_line_with_trains(l, &s.stations, 4, 2, 0, 0, 0, "L".into()), 0, "{}", s.a.issues());
    assert_eq!(s.a.set_line_exact(l, true), 0, "{}", s.a.issues());
    assert_eq!(s.a.toggle_stop(l, long), 0, "{}", s.a.issues());
    assert_eq!(count(&s.a, long), 2, "runs {:?}", s.a.w.net.line_runs(l));
}

/// A double tram track from town with a bend on each side of C, ending 50 m past D, and line A, B, C on exact stops. D is
/// nearer to B in a straight line than along the track, and no crossover fits past its platform. Not `joined`: D is on a
/// track of its own, straight on from C.
pub(super) struct Corner {
    pub(super) a: TrackApi,
    pub(super) line: u32,
    stations: Vec<u32>,
}

/// Clicks platform `(side, place)` of `s`; its hover shows the line as the click then leaves it.
#[track_caller]
pub(crate) fn click_as_hovered(a: &mut TrackApi, l: u32, s: u32, side: u8, place: u8) {
    let (planned, ..) = a.plan_click(l, s, side, place as u32, &[]).unwrap();
    click_by_hover(a, l, s, side, place);
    let nodes = |runs: &crate::track::runs::Runs| runs.each_ref().map(|r| r.iter().map(|x| x.node).collect::<Vec<_>>());
    assert_eq!(nodes(planned.circuit.runs()), nodes(a.w.net.line_runs(l)), "the place planned is the click's");
}

/// `click_as_hovered` for a stop taken off, whose plan isn't settled yet.
#[track_caller]
fn click_by_hover(a: &mut TrackApi, l: u32, s: u32, side: u8, place: u8) {
    let hover = a.platform_reach_at(l, s, side, place as u32, true);
    assert_eq!(a.platform_stop(l, s, side as u32, place as u32), 0, "{}", a.issues());
    a.settle_owed();
    let rows = &hover[super::platforms::REACH_STRIDE.min(hover.len())..];
    if a.line_broken(l) {
        assert!(rows.first().is_none_or(|&n| n == 0.0), "a hover with a route, a click without");
    } else {
        assert_eq!(a.line_polylines_of(&[l]).as_slice(), rows, "the hover's route is the click's");
    }
}

impl Corner {
    pub(super) fn new(joined: bool) -> Corner {
        use crate::track::wasm::test_util::{api_rich, at_node, ends, free, node_near, scenes};
        let mut a = api_rich();
        a.set_route_kind(TrackKind::Tram as u8);
        assert_eq!(a.add_route(&ends(free(0.0, 2900.0), free(-1750.0, 0.0)), &[0.0, 0.0, 200.0, 0.0], 2, false), 0, "{}", a.issues());
        let d = if joined {
            let joint = at_node(&a, node_near(&a, -1750.0, 0.0));
            assert_eq!(a.add_route(&ends(joint, free(-2000.0, -1450.0)), &[-2000.0, 0.0, 200.0, 0.0], 2, false), 0, "{}", a.issues());
            (-2000.0, -1400.0)
        } else {
            assert_eq!(a.add_route(&ends(free(-2500.0, 0.0), free(-3500.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
            (-3000.0, 0.0)
        };
        a.set_route_kind(0);
        let stations = [("A", 0.0, 2400.0, 40), ("B", 0.0, 700.0, 40), ("C", -1400.0, 0.0, 40), ("D", d.0, d.1, 60)].map(|(name, x, y, platform)| {
            let e = scenes::piece_near(&a, x, y);
            assert_eq!(a.add_station_as(3, e, x, y, platform, name.into(), scenes::TEMPLATE_SIDE, 2, x, y), 0, "{name}: {}", a.issues());
            scenes::station_named(&a, name)
        });
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        let line = a.new_line_id();
        assert_eq!(a.set_line_with_trains(line, &stations[..3], 4, 2, 0, 0, 0, "L".into()), 0, "{}", a.issues());
        assert_eq!(a.set_line_exact(line, true), 0, "{}", a.issues());
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        assert!(!a.line_broken(line), "{}", a.issues());
        Corner { a, line, stations: stations.to_vec() }
    }

    /// The platform of station `k` whose arrow points to town, or away from it: its side and place.
    fn arrow(&self, k: usize, town: bool) -> (u8, u8) {
        let net = &self.a.w.net;
        // (at every station the way to town is east or north)
        let along = |side: u8| net.side_heading(self.stations[k], side).map_or(0.0, |h| h.cos() + h.sin());
        let side = u8::from((along(1) > along(0)) == town);
        (side, net.side_places(self.stations[k], side)[0])
    }

    fn stop(&self, k: usize, town: bool) -> crate::track::runs::RunStop {
        let (side, place) = self.arrow(k, town);
        crate::track::runs::RunStop::pinned(self.stations[k], side, Some(place))
    }

    /// Clicks the platform of `arrow`; its hover shows the line as the click then leaves it.
    #[track_caller]
    pub(super) fn click(&mut self, k: usize, town: bool) {
        let (side, place) = self.arrow(k, town);
        self.click_at(k, side, place);
    }

    #[track_caller]
    fn click_at(&mut self, k: usize, side: u8, place: u8) {
        click_as_hovered(&mut self.a, self.line, self.stations[k], side, place);
    }

    /// Lays a double from the track's end past D to a new station E, and with `round` on back to A from its other side.
    fn lay_on(&mut self, round: bool) {
        use crate::track::wasm::test_util::{at_node, ends, free, node_near};
        let a = &mut self.a;
        let from = at_node(a, node_near(a, -2000.0, -1450.0));
        a.set_route_kind(TrackKind::Tram as u8);
        if round {
            let to = at_node(a, node_near(a, 0.0, 2900.0));
            let corners = [(-2000.0, -2500.0), (2000.0, -2500.0), (2000.0, 3900.0), (0.0, 3900.0)].map(|(x, y)| [x, y, 300.0, 0.0]);
            assert_eq!(a.add_route(&ends(from, to), &corners.concat(), 2, false), 0, "{}", a.issues());
        } else {
            assert_eq!(a.add_route(&ends(from, free(-2000.0, -2900.0)), &[], 2, false), 0, "{}", a.issues());
        }
        self.add_e(-2000.0, -2050.0);
        self.a.set_route_kind(0);
        assert_eq!(self.a.construct_all(), 0, "{}", self.a.issues());
    }

    /// Lays a double that no track joins, with a new station E.
    fn lay_apart(&mut self) {
        use crate::track::wasm::test_util::{ends, free};
        self.a.set_route_kind(TrackKind::Tram as u8);
        assert_eq!(self.a.add_route(&ends(free(-2500.0, -2500.0), free(-3500.0, -2500.0)), &[], 2, false), 0, "{}", self.a.issues());
        self.add_e(-3000.0, -2500.0);
        self.a.set_route_kind(0);
        assert_eq!(self.a.construct_all(), 0, "{}", self.a.issues());
    }

    fn add_e(&mut self, x: f64, y: f64) {
        use crate::track::wasm::test_util::scenes;
        let a = &mut self.a;
        let e = scenes::piece_near(a, x, y);
        assert_eq!(a.add_station_as(3, e, x, y, 40, "E".into(), scenes::TEMPLATE_SIDE, 2, x, y), 0, "{}", a.issues());
        self.stations.push(scenes::station_named(a, "E"));
    }

    /// The routes and the crossover plans `f` searches for, as the game does.
    fn searches(&mut self, f: impl FnOnce(&mut TrackApi)) -> [usize; 2] {
        use crate::track::{net::{with_bound, Bound}, scans};
        let _ = (Network::take_search_counts(), scans::take(), scans::take_steps());
        with_bound(Bound::On, || f(&mut self.a));
        // (a plan can be two searches, over built track and then over all of it)
        let for_plans = Network::take_search_counts().2;
        let plans = scans::take_steps().iter().find(|s| s.name == "crossover plan").map_or(0, |s| s.count as usize);
        [scans::take()[scans::Scan::RouteCycle as usize] as usize - for_plans, plans]
    }

    /// `click` on the stopped line, tried by platform and by station, with Exact on and off: at most 3 searches for a
    /// place, and no more to commit the line where it stays stopped.
    #[track_caller]
    fn click_stopped(&mut self, k: usize, town: bool) {
        let (l, s, (side, place)) = (self.line, self.stations[k], self.arrow(k, town));
        for exact in [true, false] {
            assert_eq!(self.a.set_line_exact(l, exact), u32::from(exact), "{}", self.a.issues());
            assert!(self.a.line_broken(l), "premise: stopped");
            let plan = self.searches(|a| assert!(a.plan_click(l, s, side, place as u32, &[]).is_ok()));
            assert!(plan.iter().all(|&n| n <= 3), "exact {exact}: {plan:?} for the place");
            let click = self.searches(|a| assert_eq!(a.platform_stop(l, s, side as u32, place as u32), 0, "{}", a.issues()));
            assert!(!self.a.line_broken(l) || click == plan, "exact {exact}: {click:?} with the commit, {plan:?} for the place");
            assert_eq!(self.a.undo(), 0);
            if !self.a.w.net.line_stops(l).contains(&s) {
                let click = self.searches(|a| assert_eq!(a.toggle_stop(l, s), 0, "{}", a.issues()));
                assert!(!self.a.line_broken(l) || click.iter().all(|&n| n <= 3), "exact {exact}, whole station: {click:?}");
                assert_eq!(self.a.undo(), 0);
            }
            if !exact {
                assert_eq!(self.a.undo(), 0);
            }
        }
        self.click(k, town);
    }

    fn click_station(&mut self, k: usize) {
        assert_eq!(self.a.toggle_stop(self.line, self.stations[k]), 0, "{}", self.a.issues());
        self.a.settle_owed();
        assert!(!self.a.line_broken(self.line), "{:?}: {}", self.runs(), self.a.issues());
    }

    /// Each run's stops, with `<` where the platform's arrow points to town and `>` where it points away.
    fn runs(&self) -> [String; 2] {
        let name = |s: &crate::track::runs::RunStop| {
            let k = self.stations.iter().position(|&n| n == s.node).unwrap();
            format!("{}{}", ["A", "B", "C", "D", "E"][k], if s.place == Some(self.arrow(k, true).1) { "<" } else { ">" })
        };
        self.a.w.net.line_runs(self.line).each_ref().map(|r| r.iter().map(name).collect::<Vec<_>>().join(" "))
    }

    /// The line stopped, with stops in this order, as edits before left it.
    fn stopped_with(&mut self, runs: [&[(usize, bool)]; 2]) {
        let runs = runs.map(|run| run.iter().map(|&(k, town)| self.stop(k, town)).collect::<Vec<_>>());
        let mut d = self.a.w.net.line_data(self.line).unwrap();
        d.circuit.set_runs(&self.a.w.net, runs);
        assert_eq!(self.a.commit_unrouted(self.line, &d, vec![], super::crossovers::EditKind::Add), 0, "{}", self.a.issues());
        self.a.settle_owed();
        assert!(self.a.line_broken(self.line), "premise: stopped");
    }
}

/// T-8498: a click on a platform past an exact line's last stop makes it the new last stop, and trains turn at that
/// platform whichever way its arrow points; with no way there the stop stays as clicked.
fn a_platform_past_the_end_ends_the_line() {
    let mut s = Corner::new(true);
    let was = (s.a.w.net.line_runs(s.line).clone(), s.a.w.net.line_path(s.line).to_vec());
    let before = s.runs();
    let (side, place) = s.arrow(3, true);
    s.click(3, true);
    assert!(!s.a.line_broken(s.line), "{:?}: {}", s.runs(), s.a.issues());
    let end = *s.a.w.net.line_runs(s.line)[0].last().unwrap();
    assert_eq!((end.node, end.side, end.place), (s.stations[3], 1 - side, Some(place)), "{:?}", s.runs());
    assert_eq!(s.a.w.net.line_runs(s.line).iter().flatten().filter(|x| x.node == s.stations[3]).count(), 2, "one stop, the end of one run and the start of the other");
    let circles = |s: &Corner, lit: bool| -> Vec<(u8, u8)> {
        s.a.line_platforms(s.line).chunks_exact(7).filter(|r| r[0] as u32 == s.stations[3] && (r[3] == 1.0) == lit).map(|r| (r[1] as u8, r[4] as u8)).collect()
    };
    assert_eq!((circles(&s, true), circles(&s, false)), (vec![(side, place)], vec![s.arrow(3, false)]), "the circle pressed is the lit one, with one for each platform");
    assert_eq!(s.a.line_platform_visits(s.line).chunks_exact(5).filter(|r| r[..3] == [s.stations[3] as f64, side as f64, place as f64]).count(), 2, "with the stop's number");
    assert!(s.a.line_visits(s.line).chunks_exact(7).filter(|r| r[2] as u32 == s.stations[3]).all(|r| (r[4] as u8, r[5] as u8) == (side, place)), "the stop list has it there");
    assert_ne!(s.a.platform_stop(s.line, s.stations[3], end.side as u32, place as u32), 0, "against the track");
    assert_eq!(s.a.issue_kinds(), "OneWayReach");
    s.click(3, true);
    assert_eq!(s.runs(), before, "off again");
    assert_eq!((s.a.w.net.line_runs(s.line).clone(), s.a.w.net.line_path(s.line).to_vec()), was, "off again");

    // The same circle is lit on a normal line, and takes the stop off.
    let mut s = Corner::new(true);
    assert_eq!(s.a.set_line_exact(s.line, false), 0, "{}", s.a.issues());
    let before = s.a.w.net.line_stops(s.line).to_vec();
    for on in [true, false] {
        assert_eq!(s.a.platform_stop(s.line, s.stations[3], side as u32, place as u32), 0, "{}", s.a.issues());
        s.a.settle_owed();
        assert!(!s.a.line_broken(s.line), "{:?}: {}", s.runs(), s.a.issues());
        assert_eq!(circles(&s, true), if on { vec![(side, place)] } else { vec![] }, "Exact off, pressed {on}: {:?}", s.a.w.net.line_runs(s.line));
    }
    assert_eq!(s.a.w.net.line_stops(s.line), before, "off again");

    // Nor where trains could turn at D but the route there can't be laid.
    let mut s = Corner::new(true);
    let (side, place) = s.arrow(3, true);
    super::stop_places::REFUSE_PLACES.set(1);
    assert_eq!(s.a.platform_stop(s.line, s.stations[3], side as u32, place as u32), 0, "{}", s.a.issues());
    assert_eq!(super::stop_places::REFUSE_PLACES.get(), 0);
    s.a.settle_owed();
    assert!(s.a.line_broken(s.line), "{:?}", s.runs());
    let end = *s.a.w.net.line_runs(s.line)[0].last().unwrap();
    assert_eq!((end.node, end.side, end.place), (s.stations[3], side, Some(place)), "as clicked: {:?}", s.runs());

    let mut s = Corner::new(false);
    let (side, place) = s.arrow(3, true);
    s.click(3, true);
    assert!(s.a.line_broken(s.line), "{:?}", s.runs());
    let end = *s.a.w.net.line_runs(s.line)[0].last().unwrap();
    assert_eq!((end.node, end.side, end.place), (s.stations[3], side, Some(place)), "as clicked: {:?}", s.runs());
}

/// T-8498: a stop trains turn at as the last one is an ordinary stop once the line goes on past it, on the way its arrow
/// points; where the track itself turns trains there they still do.
fn a_passed_end_is_an_ordinary_stop() {
    // D by its arrow to town, then E by platform and by station
    for by_station in [false, true] {
        let mut s = Corner::new(true);
        s.click(3, true);
        s.lay_on(false);
        assert_eq!(s.runs(), ["A< B> C> D<", "D< B< A<"], "premise: trains turn at D");
        if by_station { s.click_station(4) } else { s.click(4, false) }
        assert!(!s.a.line_broken(s.line), "{:?}: {}", s.runs(), s.a.issues());
        assert_eq!(s.runs(), ["A< B> C> E>", "E> D< B< A<"], "by station {by_station}");
        assert!(s.a.w.net.line_runs(s.line)[1].iter().any(|x| x.is_pinned() && x.same_plat(&s.stop(3, true))), "for the trains its track runs with");
        // E off again: D is the last stop as before
        let (side, place) = s.arrow(4, false);
        if by_station { s.click_station(4) } else { click_by_hover(&mut s.a, s.line, s.stations[4], side, place) }
        assert!(!s.a.line_broken(s.line), "{:?}: {}", s.runs(), s.a.issues());
        assert_eq!(s.runs(), ["A< B> C> D<", "D< B< A<"], "E off, by station {by_station}");
    }

    // E on a track of its own stops the line; off again, trains turn at D as before
    for by_station in [false, true] {
        let mut s = Corner::new(true);
        s.click(3, true);
        let was = (s.a.w.net.line_runs(s.line).clone(), s.a.w.net.line_path(s.line).to_vec());
        s.lay_apart();
        s.click(4, false);
        assert!(s.a.line_broken(s.line), "premise: no way to E, {:?}", s.runs());
        let (side, place) = s.arrow(4, false);
        if by_station { s.click_station(4) } else { click_by_hover(&mut s.a, s.line, s.stations[4], side, place) }
        assert_eq!((s.a.w.net.line_runs(s.line).clone(), s.a.w.net.line_path(s.line).to_vec()), was, "E off, by station {by_station}");
    }

    // D has a way as it is and one turned round, each over crossovers not built yet: it stays as it is
    let mut s = Corner::new(true);
    {
        use crate::track::wasm::test_util::{at_node, ends, free, node_near};
        let from = at_node(&s.a, node_near(&s.a, -2000.0, -1450.0));
        s.a.set_route_kind(TrackKind::Tram as u8);
        assert_eq!(s.a.add_route(&ends(from, free(-2000.0, -3400.0)), &[], 2, false), 0, "{}", s.a.issues());
    }
    s.lay_apart();
    let (town, away) = (true, false);
    s.stopped_with([&[(0, town), (1, away), (2, away), (4, away)], &[(4, away), (3, town), (1, town), (0, town)]]);
    let (side, place) = s.arrow(4, away);
    click_by_hover(&mut s.a, s.line, s.stations[4], side, place);
    assert!(!s.a.line_broken(s.line), "{:?}: {}", s.runs(), s.a.issues());
    assert_eq!(s.runs(), ["A< B> C> D<", "D< B< A<"]);
    assert!(s.a.w.net.line_runs(s.line)[0].last().unwrap().same_plat(&s.stop(3, town)), "not turned round: {:?}", s.a.w.net.line_runs(s.line)[0]);

    // Nor is it turned round where the route that needs it can't be laid.
    let mut s = Corner::new(true);
    s.click(3, true);
    s.lay_apart();
    s.click(4, false);
    super::stop_places::REFUSE_PLACES.set(1);
    assert_eq!(s.a.platform_stop(s.line, s.stations[4], side as u32, place as u32), 0, "{}", s.a.issues());
    s.a.settle_owed();
    assert_eq!(super::stop_places::REFUSE_PLACES.get(), 0);
    assert!(s.a.line_broken(s.line), "{:?}", s.runs());
    assert_eq!(s.runs(), ["A< B> C>", "C> D< B< A<"]);
    assert!(s.a.w.net.line_runs(s.line)[1][1].same_plat(&s.stop(3, town)), "{:?}", s.a.w.net.line_runs(s.line)[1]);

    // both arrows of D, and Exact off after
    let mut s = Corner::new(true);
    s.click(3, false);
    s.click(3, true);
    s.lay_on(false);
    s.click(4, false);
    assert!(!s.a.line_broken(s.line), "{:?}: {}", s.runs(), s.a.issues());
    let once = ["A< B> C> D> E>", "E> D< B< A<"];
    assert_eq!(s.runs(), once);
    assert_eq!(s.a.set_line_exact(s.line, false), 0, "{}", s.a.issues());
    s.a.settle_owed();
    assert!(!s.a.line_broken(s.line), "{}", s.a.issues());
    assert_eq!(s.runs(), once, "Exact off");

    // D on a spur: its trains go back the way they came for E as for C
    let mut s = Corner::new(true);
    s.click(3, true);
    let end = *s.a.w.net.line_runs(s.line)[0].last().unwrap();
    {
        use crate::track::wasm::test_util::{ends, free, scenes};
        s.a.set_route_kind(TrackKind::Tram as u8);
        let e = scenes::piece_near(&s.a, -1650.0, 0.0);
        assert_eq!(s.a.add_route(&ends([2.0, e as f64, -1650.0, 0.0, 0.0], free(-3650.0, 1000.0)), &[], 2, false), 0, "{}", s.a.issues());
        s.add_e(-3050.0, 700.0);
        s.a.set_route_kind(0);
        assert_eq!(s.a.construct_all(), 0, "{}", s.a.issues());
    }
    let d = s.a.w.net.line_data(s.line).unwrap();
    let ring = d.ring().unwrap();
    let past = ring.insert(&[ring.ends[1]], crate::track::runs::RunStop::auto(s.stations[4]), Some(1));
    let d = d.recut(&s.a.w.net, &ring, &past, None);
    assert!(s.a.commit_line(s.line, d, vec![], super::crossovers::EditKind::Add, false).is_ok_and(|r| r == 0), "{}", s.a.issues());
    s.a.settle_owed();
    assert!(!s.a.line_broken(s.line), "{:?}: {}", s.runs(), s.a.issues());
    let at_d: Vec<_> = s.a.w.net.line_data(s.line).unwrap().ring().unwrap().stops.into_iter().filter(|x| x.node == end.node).collect();
    assert!(at_d.len() == 1 && at_d[0].same_plat(&end), "it keeps turning trains: {:?}", s.runs());
}

/// T-8498: so on a normal line, whose last stop the player moved to the platform trains leave from.
pub(super) fn a_moved_end_is_passed_each_way() {
    let turning = || {
        let mut s = Corner::new(true);
        assert_eq!(s.a.set_line_exact(s.line, false), 0, "{}", s.a.issues());
        s.click_station(3);
        let (town, place) = s.arrow(3, true);
        assert_eq!(s.a.platform_stop(s.line, s.stations[3], town as u32, place as u32), 0, "{}", s.a.issues());
        s.a.settle_owed();
        let end = *s.a.w.net.line_runs(s.line)[0].last().unwrap();
        assert!(end.is_pinned() && (end.node, end.side, end.place) == (s.stations[3], 1 - town, Some(place)), "premise: {end:?}");
        s
    };
    let ordinary = |s: &Corner, case: &str| {
        assert!(!s.a.line_broken(s.line), "{case}: {}", s.a.issues());
        let at_d = s.a.w.net.line_runs(s.line).each_ref().map(|r| r[1..].iter().filter(|x| x.node == s.stations[3]).copied().collect::<Vec<_>>());
        assert!(at_d.iter().all(|x| x.len() == 1), "{case}: D once each way: {:?}", s.runs());
        let picked = at_d.concat().into_iter().filter(|x| x.is_pinned()).collect::<Vec<_>>();
        assert!(picked.len() == 1 && picked[0].same_plat(&s.stop(3, true)), "{case}: {at_d:?}");
    };
    let mut s = turning();
    s.lay_on(false);
    s.click_station(4);
    ordinary(&s, "E clicked");
    assert_eq!(s.runs()[1], "E> D< C< B< A<");

    let mut s = turning();
    s.lay_on(false);
    let was = s.a.w.net.line_runs(s.line).clone();
    let stops = s.stations.clone();
    assert_eq!(s.a.set_stops(s.line, &stops), 0, "{}", s.a.issues());
    s.a.settle_owed();
    ordinary(&s, "E from the list");
    assert_eq!(s.a.undo(), 0, "{}", s.a.issues());
    assert_eq!(*s.a.w.net.line_runs(s.line), was, "undone");

    let mut s = turning();
    s.lay_on(true);
    let round = [&s.stations[..], &s.stations[..1]].concat();
    assert_eq!(s.a.set_stops(s.line, &round), 0, "{}", s.a.issues());
    s.a.settle_owed();
    assert!(!s.a.w.net.line_data(s.line).unwrap().one_way, "both ways round");
    ordinary(&s, "closed");
}

/// T-8498: a line closed over one-way track keeps the last stop its trains turned at, at a platform the game picks.
fn closed_one_way_at_a_turning_end() {
    let mut s = Corner::new(true);
    s.click(3, true);
    s.lay_on(true);
    let e = crate::track::wasm::test_util::scenes::piece_near(&s.a, -2000.0, -2050.0);
    let ways = s.a.w.net.slot_ways(e);
    let on = s.a.w.net.edge_recs[e as usize].slot_of(s.arrow(4, false).1).unwrap() as usize;
    assert_eq!(s.a.set_tracks_way(&[e], &[1 - on as u8], &[ways[on]]), 0, "{}", s.a.issues());
    let round = [&s.stations[..], &s.stations[..1]].concat();
    assert_eq!(s.a.set_stops(s.line, &round), 0, "{}", s.a.issues());
    s.a.settle_owed();
    let d = s.a.w.net.line_data(s.line).unwrap();
    assert!(!s.a.line_broken(s.line), "{:?}: {}", d.circuit.runs(), s.a.issues());
    assert!(d.one_way, "premise: {:?}", d.circuit.runs());
    assert_eq!(d.circuit.runs().each_ref().map(|r| r.iter().map(|x| x.node).collect::<Vec<_>>()), [round, vec![]], "{:?}", d.circuit.runs());
}

/// T-8498: on a stopped line a stop goes where it adds the least track with trains passing it the way it faces, not
/// between the stops nearest in a straight line.
pub(super) fn a_stopped_line_takes_a_stop_by_its_track() {
    let (town, away) = (true, false);
    // Both stops of B before both of C.
    let mut s = Corner::new(true);
    s.stopped_with([&[(0, town), (1, away), (1, town), (2, town), (2, away)], &[(2, away), (0, town)]]);
    s.click_stopped(3, away);
    assert_eq!(s.runs(), ["A< B> B< C< C> D>", "D> A<"]);

    // D stored for trains that can't come in there.
    let mut s = Corner::new(true);
    s.stopped_with([&[(0, town), (1, away), (2, away), (3, town)], &[(3, town), (0, town)]]);
    s.click_stopped(2, town);
    assert_eq!(s.runs(), ["A< B> C> D<", "D< C< A<"]);
    s.click_stopped(1, town);
    assert_eq!(s.runs(), ["A< B> C> D<", "D< C< B< A<"]);
    assert!(s.a.line_broken(s.line), "premise: these clicks commit a line with no route");
}

/// The run and index of line `l`'s stop at `(node, side)`, an end's arriving copy.
fn laps_at(a: &TrackApi, l: u32, (node, side): (u32, u8)) -> (u32, u32) {
    let ring = a.w.net.line_data(l).unwrap().ring().unwrap();
    let i = ring.stops.iter().position(|s| (s.node, s.side) == (node, side)).unwrap();
    (ring.at[i].0 as u32, ring.at[i].1 as u32)
}

/// T-7864: an exact line's ends are the stops where its trains turn around, whatever order its stops were clicked in.
#[test]
fn t7864_ends_are_where_trains_turn() {
    use crate::track::wasm::test_util::{ends as route_ends, free, scenes};
    let ends = |a: &TrackApi, l: u32| {
        let run = &a.w.net.line_runs(l)[0];
        [run[0].node, run.last().unwrap().node]
    };
    let same = |got: [u32; 2], want: [u32; 2], tag: &str| assert!(got == want || got == [want[1], want[0]], "{tag}: ends {got:?}, want {want:?}");
    let exact_line = |a: &mut TrackApi| {
        let l = a.new_line_id();
        assert_eq!(a.set_line_with_trains(l, &[], 4, 2, 0, 0, 0, "L".into()), 0, "{}", a.issues());
        assert_eq!(a.set_line_exact(l, true), 0, "{}", a.issues());
        l
    };
    // The stops of `runs` in this order, cut there first: `set_exact_runs` routes them as an edit does.
    let cut = |a: &mut TrackApi, l: u32, runs: [&[u32]; 2], tag: &str| {
        assert_eq!(set_exact_runs(a, l, runs[0], runs[1]), 0, "{tag}: {}", a.issues());
        assert!(!a.line_broken(l), "{tag}: broken");
        ends(a, l)
    };

    // Her line: out through Mid, round the loop, back through Near and Mid. Trains turn at First and round the loop.
    let mut s = scenes::teardrop(scenes::TeardropShape { loop_tracks: 1, ..Default::default() });
    let e = scenes::piece_near(&s.a, 3400.0, 0.0);
    assert_eq!(s.a.add_station_as(3, e, 3400.0, 0.0, 120, "Near".into(), scenes::TEMPLATE_SIDE, 2, 3400.0, 0.0), 0, "{}", s.a.issues());
    assert_eq!(s.a.construct_all(), 0, "{}", s.a.issues());
    let near = scenes::station_named(&s.a, "Near");
    let (k, m, d, n) = ((near, 1), (s.mid, 1), (s.first, 1), (s.mid, 0));
    let snap = s.a.save();
    for clicks in [[k, m, n, d], [m, n, d, k], [d, n, m, k], [n, k, m, d]] {
        let mut a = api();
        assert!(a.load(&snap));
        a.set_cash(1e9);
        let l = exact_line(&mut a);
        for (station, side) in clicks {
            let place = a.w.net.side_places(station, side)[0];
            assert_eq!(a.platform_stop(l, station, side as u32, place as u32), 0, "{clicks:?}: {}", a.issues());
        }
        assert_eq!(a.w.net.line_data(l).unwrap().ring().unwrap().stops.len(), 4, "{clicks:?}");
        same(ends(&a, l), [s.first, near], &format!("{clicks:?}, broken {}, {:?}", a.line_broken(l), a.w.net.line_runs(l)));
    }

    // Three stops on the loop: the one in the middle, whichever way round.
    let mut s = scenes::teardrop_tail();
    for (name, y) in [("P1", 200.0), ("P3", -200.0)] {
        let e = scenes::piece_near(&s.a, 4500.0, y);
        assert_eq!(s.a.add_station_as(3, e, 4500.0, y, 120, name.into(), scenes::TEMPLATE_SIDE, 2, 4500.0, y), 0, "{}", s.a.issues());
    }
    assert_eq!(s.a.construct_all(), 0, "{}", s.a.issues());
    let [p1, p3] = ["P1", "P3"].map(|x| scenes::station_named(&s.a, x));
    let l = exact_line(&mut s.a);
    for [x, y] in [[p1, p3], [p3, p1]] {
        same(cut(&mut s.a, l, [&[s.first, x], &[x, s.k, y, s.first]], "loop"), [s.first, s.k], "loop");
    }

    // Trains that go round and round never turn: the ends stay.
    let mut r = scenes::double_ring();
    let l = exact_line(&mut r.a);
    assert_eq!(cut(&mut r.a, l, [&[r.st_a, r.st_b], &[r.st_b, r.st_c, r.st_d, r.st_a]], "ring"), [r.st_a, r.st_b]);

    // Single track west to east with a branch off to the north: trains between North and East turn west of the fork.
    let fork = |x: f64| {
        let mut s = scenes::straight(1, 8000.0, &[(x, "West"), (7500.0, "East")]);
        let e = scenes::piece_near(&s.a, 4000.0, 0.0);
        assert_eq!(s.a.add_route(&route_ends([2.0, e as f64, 4000.0, 0.0, 0.0], free(4600.0, 4600.0)), &[], 1, false), 0, "{}", s.a.issues());
        let e = scenes::piece_near(&s.a, 4600.0, 4200.0);
        assert_eq!(s.a.add_station_as(3, e, 4600.0, 4200.0, 120, "North".into(), scenes::TEMPLATE_SIDE, 1, 4600.0, 4200.0), 0, "{}", s.a.issues());
        assert_eq!(s.a.construct_all(), 0, "{}", s.a.issues());
        let [w, e, n] = ["West", "East", "North"].map(|x| scenes::station_named(&s.a, x));
        let l = exact_line(&mut s.a);
        (s.a, l, [w, e, n])
    };
    for x in [3400.0, 600.0] {
        let (mut a, l, [w, e, n]) = fork(x);
        same(cut(&mut a, l, [&[e, w], &[w, n, w, e]], "turning at West both ways"), [e, n], &format!("West at {x}, a stop both ways"));
    }
    let (mut a, l, [w, e, n]) = fork(3400.0);
    same(cut(&mut a, l, [&[e, w], &[w, n, e]], "a stop on the way out only"), [e, n], "West a stop on the way out only");
    let (mut a, l, [w, e, n]) = fork(600.0);
    same(cut(&mut a, l, [&[w, n], &[n, e, w]], "a branch on the way out only"), [w, e], "a branch on the way out only");

    // A waypoint and a pick up only stop stay where they are when the cut moves, and so does the way.
    let (built, l, [w, e, n]) = fork(3400.0);
    let mut a = api();
    assert!(a.load(&built.save()));
    a.set_cash(1e9);
    assert_eq!(a.set_line_exact(l, false), 0, "{}", a.issues());
    assert_eq!(a.set_stops(l,&[e, w, n]), 0, "{}", a.issues());
    assert_eq!(a.set_line_exact(l, true), 0, "{}", a.issues());
    let piece = scenes::piece_near(&a, 4600.0, 3000.0);
    assert_eq!(a.add_line_via(l, piece, 0, 0.5), 0, "{}", a.issues());
    assert_eq!(a.set_stop_only(l, n, 0, crate::track::net::BOARD_ONLY), 0, "{}", a.issues());
    let net = &a.w.net;
    let right = net.line_data(l).unwrap();
    let back = net.back_path(l).expect("its own way back");
    let ring = right.ring().unwrap();
    let count = ring.stops.len();
    let west = (0..count).find(|&i| ring.stops[i].node == w).unwrap();
    let arrives = right.path.iter().position(|&p| net.path_nodes(p).1 == w).expect("West on the way out") + 1;
    let edit = crate::track::ring::RingEdit { stops: ring.stops.clone(), ends: [ring.ends[0], west], to: (0..count).map(Some).collect() };
    let mut line = right.recut(net, &ring, &edit, None);
    line.path = right.path[..arrives].to_vec();
    line.back = Some(crate::track::net::RoutedBack { path: [&right.path[arrives..], &back].concat() });
    line.sync_stops(net);
    assert_ne!(line.circuit.runs(), right.circuit.runs(), "premise: cut at West");
    assert!(line.circuit.rows() != right.circuit.rows() && line.only != right.only, "premise: the cut renumbers them");
    // Opening a save moves no ends of a line saved with its route.
    let mut saved = api();
    a.w.net.put_line_with_service(l, Some(line.clone()), false).unwrap();
    assert!(saved.load(&a.save()));
    let opened = saved.w.net.line_data(l).unwrap();
    assert_eq!((opened.circuit.runs(), &opened.path, &opened.back.as_ref().unwrap().path), (line.circuit.runs(), &line.path, &line.back.as_ref().unwrap().path));
    let net = &a.w.net;
    assert!(line.end_at_turns(net).is_some());
    assert_eq!((line.circuit.runs(), &line.path, &line.back.as_ref().unwrap().path), (right.circuit.runs(), &right.path, &back));
    assert_eq!((line.circuit.rows(), &line.only), (right.circuit.rows(), &right.only));

    // A middle stop that becomes the end keeps a pick up or drop off only setting its two ways share, and riders can always
    // get on or off there.
    use crate::track::net::{pack_only, unpack_only, ALIGHT_ONLY as OFF, BOARD_ONLY as ON};
    for exact in [false, true] {
        let mut s = scenes::double_line();
        assert_eq!(s.a.set_line_exact(s.line, exact), u32::from(!exact), "{}", s.a.issues());
        for (was, want) in [((OFF, ON), (0, 0)), ((ON, OFF), (0, 0)), ((OFF, 0), (0, 0)), ((ON, ON), (ON, 0)), ((OFF, OFF), (0, OFF))] {
            assert_eq!(s.a.edit_stop_only(s.line, s.mid, |_| pack_only(was.0, was.1)), 0, "{}", s.a.issues());
            assert_eq!(s.a.take_stop(s.line, s.a.w.net.line_stops(s.line)[2]), 0, "{}", s.a.issues());
            assert_eq!(s.a.w.net.line_stops(s.line), &[s.west, s.mid]);
            let now = unpack_only(s.a.w.net.stop_only(s.line, s.mid));
            assert_ne!(now, (ON, OFF), "exact {exact}, {was:?}: nobody gets on or off");
            assert!(exact || now == want, "{was:?}: {now:?}, not {want:?}");
            assert_eq!((s.a.undo(), s.a.undo()), (0, 0));
        }
    }
}

/// T-7902: switching a line to exact stops and back changes only who picks its stops, also where a station is served one
/// way only: its trains keep their stops, tracks, times and waypoints. A save with the other mode's list for the way back
/// opens with the line running.
fn a_switch_keeps_the_line_running() {
    use crate::track::wasm::test_util::scenes::{piece_near, station_named, straight};
    let mut s = straight(2, 9000.0, &[(300.0, "A"), (8700.0, "D")]);
    // B has a platform on one track only and C on the other, so each serves one way
    for (x, y, name) in [(2700.0, -2.0, "B"), (5700.0, 2.0, "C")] {
        let e = piece_near(&s.a, x, 0.0);
        s.a.set_station_one(&[x, y]);
        assert_eq!(s.a.add_station(2, e, x, 0.0, 160, name.into()), 0, "{}", s.a.issues());
    }
    s.a.set_station_one(&[]);
    assert_eq!(s.a.construct_all(), 0, "{}", s.a.issues());
    let stops = ["A", "B", "C", "D"].map(|n| station_named(&s.a, n));
    let l = s.a.new_line_id();
    assert_eq!(s.a.set_line_with_trains(l, &stops, 4, 2, 0, 0, 0, "L".into()), 0, "{}", s.a.issues());
    assert_eq!(s.a.set_line_exact(l, true), 0, "{}", s.a.issues());
    let e = piece_near(&s.a, 7200.0, 0.0);
    for slot in [0, 1] {
        assert_eq!(s.a.add_line_via(l, e, slot, 0.5), 0, "{}", s.a.issues());
    }
    assert_eq!(s.a.construct_all(), 0, "{}", s.a.issues());
    let shown = |a: &mut TrackApi| {
        a.settle_owed();
        let net = &a.w.net;
        let (d, svc) = (net.line_data(l).unwrap(), &a.w.svc.lines[l as usize]);
        assert!(svc.ok && svc.running && !a.line_broken(l), "exact {}: the line stopped (ok {}, built {}, broken {})", d.exact, svc.ok, svc.built, a.line_broken(l));
                let stops: Vec<Vec<_>> = d.circuit.runs().iter().map(|r| r.iter().map(|x| x.plat_key()).collect()).collect();
        let vias: Vec<_> = d.circuit.rows().iter().map(|v| (v.run, v.hop, v.hop_idx, v.piece, v.key, v.s)).collect();
        (stops, d.path, d.back.unwrap().path, d.trains, svc.round_trip, vias)
    };
    let before = shown(&mut s.a);
    assert_eq!(before.5.iter().map(|v| v.0).collect::<Vec<_>>(), [0, 1], "premise: a waypoint each way");
    let mut lists = vec![];
    for on in [false, true] {
        lists.push(s.a.w.net.back_rows(l));
        assert_eq!(s.a.set_line_exact(l, on), 0, "{}", s.a.issues());
        assert_eq!(shown(&mut s.a), before, "exact {on}");
    }
    assert_ne!(lists[0], lists[1], "premise: the two modes list the way back differently");

    // T-7833: one-way track breaks the line and its old route stays stored; no switch then loses a waypoint or stop.
    let mut b = api();
    assert!(b.load(&s.a.save()));
    let e = piece_near(&b, 1500.0, 0.0);
    assert_eq!(b.set_tracks_way(&[e, e], &[0, 1], &[1, 1]), 0, "{}", b.issues());
    let kept = |a: &TrackApi| (a.w.net.line_vias(l).to_vec(), a.w.net.line_data(l).unwrap().circuit.runs().clone().map(|r| r.iter().map(|x| x.plat_key()).collect::<Vec<_>>()));
    let had = kept(&b);
    assert!(b.line_broken(l) && !b.w.net.line_path(l).is_empty() && had.0.len() == 2, "premise: broken, route stored");
    for (exact, one_way) in [(false, false), (false, true), (false, false), (true, false)] {
        assert!(b.set_line_exact(l, exact) <= 1, "{}", b.issues());
        assert_eq!(b.set_line_one_way(l, one_way), 0, "{}", b.issues());
        assert_eq!(kept(&b), had, "exact {exact}, one way {one_way}");
    }

    for (on, stale) in [(true, 1), (false, 0)] {
        assert!(s.a.set_line_exact(l, on) <= 1);
        assert_ne!(s.a.w.net.back_rows(l), lists[stale], "premise: a save with an old list");
        let mut opened = api();
        assert!(opened.load(&super::test_util::save_with_back_list(&mut s.a, l, &lists[stale])));
        assert_eq!(shown(&mut opened), before, "opened, exact {on}");
    }
}

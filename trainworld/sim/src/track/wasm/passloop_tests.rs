//! T-3971: a station on two-way single track stands on a real passing loop (`track::loops`): the station tool lays it, a
//! load lays a saved station's drawn one, and only the figures part 5 names move (notes/T-3444-design/05-sim.md 4).

use super::*;
use crate::track::capacity::ResKind;
use crate::track::loops::{loop_run_out, wants_loop};
use crate::track::upgrades;

fn piece_at(a: &TrackApi, x: f64) -> u32 {
    let net = &a.w.net;
    (0..net.edge_count() as u32).filter(|&e| net.edge_ok(e)).min_by(|&p, &q| net.project(p, x, 0.0).1.total_cmp(&net.project(q, x, 0.0).1)).unwrap()
}

fn station_near(a: &TrackApi, x: f64) -> u32 {
    (0..a.w.net.node_count() as u32).find(|&n| a.w.net.platform_len(n) > 0 && (a.w.net.node_x[n as usize] - x).abs() < 1.0).unwrap()
}

/// An 8 km straight single track west to east, stations 200 m long at 1, 4 and 7 km; `one`: placed with one platform
/// (no loop laid). Constructed when `built`.
pub(super) fn single_run(one: bool, built: bool) -> (TrackApi, [u32; 3]) {
    let mut a = TrackApi::new(-73.985, 40.758, true);
    a.set_cash(1e6);
    let ends = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 8000.0, 0.0, 0.0];
    assert_eq!(a.add_route(&ends, &[], 1, false), 0, "{}", a.issues());
    let mut st = [0; 3];
    for (i, x) in [1000.0, 4000.0, 7000.0].into_iter().enumerate() {
        let edge = piece_at(&a, x);
        let pt = [x, -10.0];
        a.set_station_one(if one { &pt } else { &[] });
        assert_eq!(a.add_station(2, edge, x, 0.0, 200, format!("S{i}")), 0, "{}", a.issues());
        st[i] = station_near(&a, x);
    }
    a.set_station_one(&[]);
    if built {
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
    }
    (a, st)
}

/// Stations `st` given both platforms on their one track, as a station on single track was saved before its loop was
/// track (the loop only drawn).
pub(super) fn drawn_loops(a: &mut TrackApi, st: &[u32]) {
    for &m in st {
        let mut d = a.w.net.station_data(m).unwrap();
        let (e, mid) = a.w.net.anchor_of(m).unwrap();
        d.one = 0;
        d.at = a.w.net.anchor_at(e, mid, 0);
        assert_eq!(a.run(Op::Station { node: m, data: Some(d) }), 0, "{}", a.issues());
        assert!(wants_loop(&a.w.net, m));
    }
}

fn line(a: &mut TrackApi, stops: &[u32]) -> u32 {
    let id = a.new_line_id();
    assert_eq!(a.set_line_with_trains(id, stops, 4, 2, 0, 0, 0, "Line".into()), 0, "{}", a.issue_kinds());
    id
}

pub(super) fn construct_if_planned(a: &mut TrackApi, l: u32) {
    if !a.w.net.line_constructed(l) {
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
    }
}

#[test]
fn t7193_slower_line_takes_the_passing_track() {
    use crate::track::runs::Pin;
    use crate::track::save::LOCALS_OUT_LEVEL;
    use crate::track::wasm::test_util::{api_rich_side, scenes::straight_on};

    for rh in [true, false] {
        let scene = || {
            let mut s = straight_on(api_rich_side(rh), 2, 8000.0,
                &[(500.0, "A"), (2250.0, "X"), (4000.0, "B"), (5750.0, "Y"), (7500.0, "C")]);
            assert_eq!(s.a.construct_all(), 0, "{}", s.a.issues());
            assert_eq!(s.a.set_station_upgrade(&[s.stations[2]], upgrades::PASSING, true), 0, "{}", s.a.issues());
            assert_eq!(s.a.construct_all(), 0, "{}", s.a.issues());
            (s.a, s.stations)
        };
        let (mut a, all) = scene();
        let b = all[2];
        let quick = [all[0], b, all[4]];
        let places = |a: &TrackApi, l: u32| [0, 1].map(|side| {
            a.w.net.line_runs(l).iter().flatten().find(|s| s.node == b && s.side == side).unwrap().place.unwrap()
        });
        let slots = |a: &TrackApi, l: u32| places(a, l).map(|p| a.w.net.place_slot(b, p));
        let outside = |a: &TrackApi, l: u32| assert!(slots(a, l).iter().all(|&x| x == 0 || x == 3), "rh={rh} line {l}: {:?}", slots(a, l));
        let inside = |a: &TrackApi, l: u32| assert!(slots(a, l).iter().all(|&x| x == 1 || x == 2), "rh={rh} line {l}: {:?}", slots(a, l));

        let express = line(&mut a, &quick);
        construct_if_planned(&mut a, express);
        let before = a.w.net.line_data(express).unwrap();
        outside(&a, express);
        let local = line(&mut a, &all);
        assert!(a.w.net.line_constructed(local));
        inside(&a, express);
        outside(&a, local);
        assert!(a.edit_impact().chunks_exact(3).any(|r| r == [express as f64, 3.0, b as f64]), "{:?}", a.edit_impact());
        let after = [express, local].map(|l| a.w.net.line_data(l).unwrap());
        assert_eq!(a.undo(), 0);
        assert_eq!(a.w.net.line_data(express).unwrap(), before);
        assert!(!a.w.net.line_ok(local));
        assert_eq!(a.redo(), 0);
        assert_eq!([express, local].map(|l| a.w.net.line_data(l).unwrap()), after);
        let second = line(&mut a, &all);
        outside(&a, second);
        outside(&a, local);
        inside(&a, express);

        let (mut a, _) = scene();
        let local = line(&mut a, &all);
        construct_if_planned(&mut a, local);
        let express = line(&mut a, &quick);
        outside(&a, local);
        inside(&a, express);

        misplaced(&mut a, express, &[(b, true)]);
        misplaced(&mut a, local, &[(b, false)]);
        let raw = a.save();
        let load = |level| {
            let mut x = api_rich_side(rh);
            x.set_load_level(level);
            assert!(x.load(&raw));
            x
        };
        let current = load(LOCALS_OUT_LEVEL);
        outside(&current, express);
        inside(&current, local);
        let old = load(LOCALS_OUT_LEVEL - 1);
        inside(&old, express);
        outside(&old, local);

        let (mut a, _) = scene();
        let first = line(&mut a, &quick);
        construct_if_planned(&mut a, first);
        let equal = line(&mut a, &quick);
        outside(&a, first);
        inside(&a, equal);
        assert_eq!(a.set_line_type(first, crate::track::params::TrainType::HighSpeed as u8), 0, "{}", a.issues());
        inside(&a, first);
        outside(&a, equal);
        for l in [first, equal] {
            assert!(a.w.net.line_runs(l).iter().flatten().all(|s| s.pin == Pin::Auto && s.lit == 0));
        }
        assert_eq!(a.set_stops(first, &all), 0, "{}", a.issues());
        outside(&a, first);
        inside(&a, equal);
        assert_eq!(a.undo(), 0);
        assert_eq!(a.undo(), 0);
        outside(&a, first);
        inside(&a, equal);
        let mut d = a.w.net.line_data(first).unwrap();
        d.circuit.each_stop(|s| if s.node == b { s.pin = Pin::Pinned });
        assert_eq!(a.run(Op::Line { id: first, data: Some(d) }), 0);
        assert_eq!(a.set_stops(equal, &all), 0);
        outside(&a, first);
        inside(&a, equal);

        let (mut a, _) = scene();
        let express = line(&mut a, &quick);
        construct_if_planned(&mut a, express);
        let edge = piece_at(&a, 1300.0);
        assert_eq!(a.add_station(2, edge, 1300.0, 0.0, 120, "P".into()), 0, "{}", a.issues());
        let mut blueprint = all.clone();
        blueprint.insert(1, station_near(&a, 1300.0));
        let local = line(&mut a, &blueprint);
        assert!(!a.w.net.line_constructed(local));
        outside(&a, express);
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        inside(&a, express);
        outside(&a, local);
    }
}

#[test]
fn t7193_which_stops_move_at_passing_stations() {
    cosmetic_and_blueprint_edits_leave_a_lone_express_inside();
    planned_crossover_cut_keeps_the_express_inside();
    removing_a_joint_station_keeps_the_express_inside();
    a_change_at_a_cut_moves_the_express_out();
    crate::track::passing::passing_platform_over_a_slower_approach();
    a_turnback_at_the_next_station_does_not_move_an_unaimed_stop();
    waypoint_blocks_only_its_own_platform();
    fast_at_one_stop_slow_at_the_next();
    fastest_group_stays_together_within_ten_percent();
    no_overtaking_where_every_line_turns();
    fastest_leaves_the_platforms_others_turn_on();
    moving_a_stop_keeps_the_busy_terminal_platform();
    old_terminal_keeps_its_platform_pair();
    an_edit_sorts_only_where_it_changed_something();
    an_express_that_leaves_makes_room();
    a_longer_far_piece_makes_its_line_the_fastest();
    old_passing_tracks_are_joined_on_load();
}

/// T-8399: a save from before passing tracks were track has them laid on load, joined at both ends, and the slower
/// line stops on them.
fn old_passing_tracks_are_joined_on_load() {
    let (mut a, s) = passing_scene(5, &[]);
    let b = s[2];
    let local = line(&mut a, &s);
    let express = line(&mut a, &[s[0], b, s[4]]);
    construct_if_planned(&mut a, express);
    let mut d = a.w.net.station_data(b).unwrap();
    d.upgrades |= upgrades::PASSING;
    assert_eq!(a.run(Op::Station { node: b, data: Some(d) }), 0, "{}", a.issues());
    let mut old = test_util::api_rich_side(true);
    old.set_load_level(crate::track::save::STORED_JOINS_LEVEL - 1);
    assert!(old.load(&a.save()));

    let net = &old.w.net;
    let (e, _) = net.anchor_of(b).unwrap();
    assert_eq!(net.edge_tracks[e as usize], 4);
    let unjoined: Vec<_> = [0, 1].into_iter().flat_map(|w| [0, 3].map(|slot| (w, slot)))
        .filter(|&(w, slot)| net.linked_ends(e << 1 | w, slot).is_empty())
        .collect();
    assert!(unjoined.is_empty(), "passing track ends with no join (end, slot): {unjoined:?}");
    assert!(passing_slots(&old, local, b).iter().all(|x| [0, 3].contains(x)));
    assert!(passing_slots(&old, express, b).iter().all(|x| [1, 2].contains(x)));
}

fn passing_scene(count: usize, passing: &[usize]) -> (TrackApi, Vec<u32>) {
    let names = ["A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M"];
    let stations: Vec<_> = (0..count).map(|i| (1000.0 + i as f64 * 2000.0, names[i])).collect();
    let mut s = test_util::scenes::straight(2, count as f64 * 2000.0, &stations);
    assert_eq!(s.a.construct_all(), 0, "{}", s.a.issues());
    for &i in passing {
        assert_eq!(s.a.set_station_upgrade(&[s.stations[i]], upgrades::PASSING, true), 0, "{}", s.a.issues());
    }
    if !passing.is_empty() {
        assert_eq!(s.a.construct_all(), 0, "{}", s.a.issues());
    }
    (s.a, s.stations)
}

fn passing_slots(a: &TrackApi, l: u32, n: u32) -> [i32; 2] {
    let net = &a.w.net;
    [0, 1].map(|r| net.place_slot(n, net.line_runs(l)[r].iter().find(|s| s.node == n).unwrap().place.unwrap()))
}

fn cosmetic_and_blueprint_edits_leave_a_lone_express_inside() {
    use crate::track::runs::Pin;
    let (mut a, s) = passing_scene(5, &[2]);
    let b = s[2];
    let fast = line(&mut a, &[s[0], b, s[4]]);
    construct_if_planned(&mut a, fast);
    let local = line(&mut a, &s);
    let inside = passing_slots(&a, fast, b);
    assert!(inside.iter().all(|x| [1, 2].contains(x)));
    assert_eq!(a.remove_line(local), 0);
    assert_eq!(passing_slots(&a, fast, b), inside);
    assert_eq!(passing_slots(&reload(&a), fast, b), inside);
    assert_eq!(a.set_line_look(fast, "Express".into(), 0x445566), 0);
    assert_eq!(passing_slots(&a, fast, b), inside);
    assert_eq!(a.set_station_name(b, "Middle".into()), 0);
    assert_eq!(passing_slots(&a, fast, b), inside);
    assert_eq!(a.set_station_upgrade(&[b], upgrades::PARK_RIDE, true), 0, "{}", a.issues());
    assert_eq!(passing_slots(&a, fast, b), inside);
    let e = piece_at(&a, 2000.0);
    let ends = test_util::ends([2.0, e as f64, 2000.0, 0.0, 0.0], test_util::free(3000.0, 800.0));
    assert_eq!(a.add_route(&ends, &[], 1, false), 0, "{}", a.issues());
    assert_eq!(passing_slots(&a, fast, b), inside);
    let e = piece_at(&a, 4000.0);
    assert_eq!(a.add_station(2, e, 4000.0, 0.0, 120, "Planned".into()), 0, "{}", a.issues());
    assert_eq!(passing_slots(&a, fast, b), inside);

    let mut d = a.w.net.line_data(fast).unwrap();
    d.circuit.each_stop(|stop| if stop.node == b { stop.pin = Pin::Pinned });
    assert_eq!(a.run(Op::Line { id: fast, data: Some(d) }), 0);
    assert_eq!(passing_slots(&a, fast, b), inside);
    let mut d = a.w.net.line_data(fast).unwrap();
    d.circuit.each_stop(|stop| if stop.node == b { stop.pin = Pin::Auto });
    let op = Op::Line { id: fast, data: Some(d) };
    let (_, preview) = a.priced_trial(op.clone(), |w| w.net.line_data(fast).unwrap()).unwrap();
    assert_eq!(passing_slots(&a, fast, b), inside);
    assert_eq!(a.run(op), 0);
    // Only the committed edit recalculates trains per hour.
    let edited = a.w.net.line_data(fast).unwrap();
    assert_eq!(edited.stops, preview.stops);
    assert_eq!(edited.circuit, preview.circuit);
    assert_eq!(edited.path, preview.path);
    assert_eq!(edited.back, preview.back);
    assert!(passing_slots(&a, fast, b).iter().all(|x| [0, 3].contains(x)));
}

fn four_track_middle() -> (TrackApi, [u32; 3]) {
    use test_util::scenes::{chain_with_tracks, TEMPLATE_ISLAND};
    let mut a = test_util::api_rich();
    a.set_quad_by_direction(true);
    let chain = chain_with_tracks(a, [2, 4, 4, 2], None);
    let mut a = chain.a;
    let [west, east] = chain.stations;
    assert_eq!(a.add_station_as(3, chain.xm, 3500.0, 0.0, 120, "Middle".into(),
        TEMPLATE_ISLAND, 4, 3500.0, 0.0), 0, "{}", a.issues());
    let b = station_near(&a, 3500.0);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    (a, [west, b, east])
}

/// A line alone on the inner platforms at `b`, which any sort there would move out, and its slots.
fn lone_inside(a: &mut TrackApi, stops: [u32; 3]) -> (u32, [i32; 2]) {
    let first = line(a, &stops);
    construct_if_planned(a, first);
    let fast = line(a, &stops);
    construct_if_planned(a, fast);
    assert_eq!(a.remove_line(first), 0);
    let inside = passing_slots(a, fast, stops[1]);
    assert!(inside.iter().all(|x| [1, 2].contains(x)));
    (fast, inside)
}

fn planned_crossover_cut_keeps_the_express_inside() {
    let (mut a, [west, b, east]) = four_track_middle();
    let (fast, inside) = lone_inside(&mut a, [west, b, east]);
    let host = piece_at(&a, 2900.0);
    assert_eq!(a.w.net.anchor_of(b).unwrap().0, host);
    test_util::draw_xo(&mut a, 2350.0, 2.0, 2500.0, -2.0);
    assert_eq!(passing_slots(&a, fast, b), inside);
    assert_eq!(a.add_station(3, host, 2900.0, 0.0, 120, "Planned".into()), 0, "{}", a.issues());
    assert_ne!(a.w.net.anchor_of(b).unwrap().0, host);
    assert_eq!(a.w.net.station_passing_state(b), 2);
    assert_eq!(passing_slots(&a, fast, b), inside);

    // An automatic crossover goes with the last line that wants it, and the cut pieces join again.
    let (mut a, [west, b, east]) = four_track_middle();
    let (fast, inside) = lone_inside(&mut a, [west, b, east]);
    let whole = a.w.net.anchor_of(b).unwrap().0;
    let len = a.w.net.edge_len[whole as usize];
    let ending = line(&mut a, &[b, east]);
    let joined = |a: &TrackApi| (a.w.net.edge_len[a.w.net.anchor_of(b).unwrap().0 as usize] - len).abs() < 0.01;
    assert!(!a.w.net.line_constructed(ending) && !joined(&a), "its planned crossover cuts the piece");
    assert_eq!(passing_slots(&a, fast, b), inside);
    assert_eq!(a.remove_line(ending), 0, "{}", a.issues());
    assert!(joined(&a));
    assert_eq!(passing_slots(&a, fast, b), inside);
    assert_eq!(a.undo(), 0);
    assert!(!joined(&a));
    assert_eq!(passing_slots(&a, fast, b), inside);
    assert_eq!(a.redo(), 0);
    assert!(joined(&a));
    assert_eq!(passing_slots(&a, fast, b), inside);

    assert_eq!(a.undo(), 0);
    construct_if_planned(&mut a, ending);
    assert!(a.w.net.line_constructed(ending));
    assert!(passing_slots(&a, fast, b).iter().all(|x| [0, 3].contains(x)), "Construct moves it");
}

/// Real changes at the node of a cut in the same edit, with no line routed anew.
fn a_change_at_a_cut_moves_the_express_out() {
    for change in ["none", "connection", "move"] {
        let (mut a, [west, b, east]) = four_track_middle();
        let (fast, inside) = lone_inside(&mut a, [west, b, east]);
        let host = a.w.net.anchor_of(b).unwrap().0;
        let s = a.w.net.project(host, 2500.0, 0.0).0;
        let mut data = a.w.net.split_plan(host, s).unwrap().0;
        let (node, _, cut) = a.w.net.split_op(host, s);
        let Op::Split { ends, .. } = &cut else { unreachable!() };
        let mut ops = vec![cut.clone()];
        match change {
            "connection" => {
                let conns = ends.iter().map(|x| (x.1[0], x.1[1])).chain([(ends[0].1[0], ends[1].1[1])]).collect();
                ops.push(Op::Conns { node, conns });
            }
            "move" => {
                // (a raw move drags built rail, which the rule checks refuse)
                a.allow_invariant_breaks();
                data.y += 0.5;
                ops.push(Op::Node { id: node, data: Some(data) });
            }
            _ => {}
        }
        assert_eq!(a.run(Op::Batch(ops)), 0, "{change}: {}", a.issues());
        let now = passing_slots(&a, fast, b);
        if change == "none" {
            assert_eq!(now, inside);
        } else {
            assert!(now.iter().all(|x| [0, 3].contains(x)), "{change}: {now:?}");
        }
    }
}

/// The passing station's piece can be the one renamed onto the other, which runs the other way.
fn removing_a_joint_station_keeps_the_express_inside() {
    use test_util::{api_rich, at_node, ends, free, node_near, old_node_station, scenes::TEMPLATE_ISLAND, tool_station};
    for renamed in [false, true] {
        let mut a = api_rich();
        a.set_quad_by_direction(true);
        let mut lay = |from: f64, to: f64, tracks: u8| {
            let end = |a: &TrackApi, x: f64| {
                let there = (0..a.w.net.node_count() as u32).find(|&n| a.w.net.node_ok(n) && (a.w.net.node_x[n as usize] - x).abs() < 1.0);
                there.map_or(free(x, 0.0), |n| at_node(a, n))
            };
            let route = ends(end(&a, from), end(&a, to));
            assert_eq!(a.add_route(&route, &[], tracks, false), 0, "renamed={renamed}: {}", a.issues());
        };
        lay(0.0, 2000.0, 2);
        lay(6000.0, 8000.0, 2);
        if renamed {
            lay(6000.0, 4000.0, 4);
            lay(2000.0, 4000.0, 4);
        } else {
            lay(2000.0, 4000.0, 4);
            lay(6000.0, 4000.0, 4);
        }
        let [n_west, joint, n_east] = [0.0, 4000.0, 8000.0].map(|x| node_near(&a, x, 0.0));
        let [west, east] = [(n_west, "West"), (n_east, "East")].map(|(n, name)| tool_station(&mut a, n, 200, name));
        let host = piece_at(&a, 3500.0);
        assert_eq!(a.add_station_as(3, host, 3500.0, 0.0, 120, "Middle".into(), TEMPLATE_ISLAND, 4, 3500.0, 0.0), 0, "{}", a.issues());
        let b = station_near(&a, 3500.0);
        old_node_station(&mut a, joint, 120, "Joint");
        assert_eq!(a.construct_all(), 0, "renamed={renamed}: {}", a.issues());
        assert!(a.w.net.station_built(joint) && a.w.net.anchor_of(joint).is_none());
        let (fast, _) = lone_inside(&mut a, [west, b, east]);
        assert_eq!(a.remove_station(joint), 0, "renamed={renamed}: {}", a.issues());
        let onto = a.w.net.anchor_of(b).unwrap().0;
        assert!((a.w.net.edge_len[onto as usize] - 4000.0).abs() < 1.0, "renamed={renamed}: the pieces join");
        assert_eq!(onto != host, renamed);
        assert_eq!(a.w.net.station_passing_state(b), 2);
        assert!(passing_slots(&a, fast, b).iter().all(|x| [1, 2].contains(x)), "renamed={renamed}: {:?}", passing_slots(&a, fast, b));
    }
}

// Set up old automatic assignments that the forward edit would now sort immediately.
fn misplaced(a: &mut TrackApi, l: u32, targets: &[(u32, bool)]) {
    use crate::track::net::{CycleInput, View};
    use crate::track::runs::Pin;
    let mut d = a.w.net.line_data(l).unwrap();
    let net = &a.w.net;
    d.circuit.each_stop(|s| {
        if let Some(&(_, outside)) = targets.iter().find(|t| t.0 == s.node) {
            s.place = Some(net.side_places(s.node, s.side).into_iter().find(|&p| {
                [0, 3].contains(&net.place_slot(s.node, p)) == outside
            }).unwrap());
            s.pin = Pin::Pinned;
        }
    });
    d.sync_stops(net);
    assert!(CycleInput::on_track(net, l, &mut d, View::of_built(true)));
    d.circuit.each_stop(|s| if targets.iter().any(|t| t.0 == s.node) { s.pin = Pin::Auto });
    a.w.net.set_line(l, Some(d)).unwrap();
}

fn sort_old(a: &TrackApi) -> TrackApi {
    let mut old = test_util::api_rich_side(true);
    old.set_load_level(crate::track::save::LOCALS_OUT_LEVEL - 1);
    assert!(old.load(&a.save()));
    old
}

fn waypoint_blocks_only_its_own_platform() {
    let (mut a, s) = passing_scene(6, &[2, 3]);
    let local = line(&mut a, &s);
    construct_if_planned(&mut a, local);
    let (e, _) = a.w.net.anchor_of(s[2]).unwrap();
    let inner = if passing_slots(&a, local, s[2])[0] == 0 { 1 } else { 2 };
    assert_eq!(a.add_line_via(local, e, inner, 0.25), 0, "{}", a.issues());
    assert_eq!(passing_slots(&a, local, s[2])[0], inner as i32);
    let express = line(&mut a, &[s[0], s[2], s[3], s[5]]);
    misplaced(&mut a, local, &[(s[2], false), (s[3], false)]);
    let a = sort_old(&a);
    assert_eq!(passing_slots(&a, local, s[2])[0], inner as i32);
    assert!(passing_slots(&a, local, s[3]).iter().all(|x| [0, 3].contains(x)));
    assert!(passing_slots(&a, express, s[3]).iter().all(|x| [1, 2].contains(x)));
    assert!(a.w.outer_plat_ops(&[s[2], s[3]], &Default::default()).is_empty());
}

fn a_turnback_at_the_next_station_does_not_move_an_unaimed_stop() {
    let (mut a, s) = passing_scene(7, &[2, 4]);
    let (b, c) = (s[2], s[4]);
    let express = line(&mut a, &[s[0], b, c, s[6]]);
    construct_if_planned(&mut a, express);
    let local = line(&mut a, &s);
    construct_if_planned(&mut a, local);
    test_util::auto_off(&mut a);
    test_util::draw_xo(&mut a, 9800.0, -2.0, 9900.0, 2.0);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let inside = passing_slots(&a, express, c);
    for n in [b, c] {
        assert!(passing_slots(&a, express, n).iter().all(|x| [1, 2].contains(x)));
    }
    let turning = line(&mut a, &[s[0], c]);
    construct_if_planned(&mut a, turning);
    let through = a.w.net.through_places(&[(c, vec![turning])]);
    assert!(through[&c].iter().any(|x| x.1 == 1 && [1, 2].contains(&a.w.net.place_slot(c, x.2.unwrap()))));
    assert!(passing_slots(&a, express, b).iter().all(|x| [0, 3].contains(x)));
    assert_eq!(passing_slots(&a, express, c), inside);
    misplaced(&mut a, express, &[(b, false)]);
    assert_eq!(passing_slots(&a, express, c), inside);
}

fn fast_at_one_stop_slow_at_the_next() {
    let (mut a, s) = passing_scene(7, &[2, 4]);
    let middle = line(&mut a, &[s[0], s[2], s[3], s[4], s[6]]);
    let local = line(&mut a, &s[..=3]);
    let express = line(&mut a, &[s[3], s[6]]);
    construct_if_planned(&mut a, express);
    misplaced(&mut a, middle, &[(s[2], true), (s[4], false)]);
    let a = sort_old(&a);
    assert!(passing_slots(&a, middle, s[2]).iter().all(|x| [1, 2].contains(x)));
    assert!(passing_slots(&a, local, s[2]).iter().all(|x| [0, 3].contains(x)));
    assert!(passing_slots(&a, middle, s[4]).iter().all(|x| [0, 3].contains(x)));
}

fn fastest_group_stays_together_within_ten_percent() {
    let (mut a, s) = passing_scene(13, &[6]);
    let mut stops = s.clone();
    stops.remove(2);
    stops.remove(1);
    let fast = line(&mut a, &stops);
    construct_if_planned(&mut a, fast);
    stops.insert(1, s[1]);
    let near = line(&mut a, &stops);
    assert_ne!(passing_slots(&a, fast, s[6]), passing_slots(&a, near, s[6]));
    let slow = line(&mut a, &s);
    for l in [fast, near] {
        assert!(passing_slots(&a, l, s[6]).iter().all(|x| [1, 2].contains(x)));
    }
    assert!(passing_slots(&a, slow, s[6]).iter().all(|x| [0, 3].contains(x)));
}

fn an_edit_sorts_only_where_it_changed_something() {
    let (mut a, s) = passing_scene(7, &[2, 4]);
    let express = line(&mut a, &[s[0], s[2], s[4], s[6]]);
    let local = line(&mut a, &s);
    construct_if_planned(&mut a, local);
    let outside = |a: &TrackApi, l: u32| [s[2], s[4]].map(|n| passing_slots(a, l, n).map(|x| [0, 3].contains(&x)));
    assert_eq!((outside(&a, express), outside(&a, local)), ([[false; 2]; 2], [[true; 2]; 2]));
    // As if the local had found no way out: an edit elsewhere on it doesn't ask again.
    misplaced(&mut a, local, &[(s[2], false), (s[4], false)]);
    let time = |a: &mut TrackApi, t| a.w.net.each_line_stop(local, |s| s.stop_s = t);
    time(&mut a, Some(90));
    let ops = a.w.outer_plat_ops(&[s[2], s[4]], &Default::default());
    assert!(matches!(&ops[..], [Op::Line { id, data: Some(d) }] if *id == local && d.circuit.runs().iter().flatten().all(|s| s.stop_s == Some(90))), "a moved stop keeps its time");
    time(&mut a, None);
    for n in [s[5], s[3], s[1]] {
        assert_eq!(a.toggle_stop(local, n), 0, "{}", a.issues());
        assert_eq!(outside(&a, local), [[false; 2]; 2]);
    }
    // With a stop more the express is the slower one at both, though it calls there as before.
    assert_eq!(a.toggle_stop(express, s[1]), 0, "{}", a.issues());
    assert_eq!((outside(&a, express), outside(&a, local)), ([[true; 2]; 2], [[false; 2]; 2]));
}

fn an_express_that_leaves_makes_room() {
    let mut wrong = vec![];
    // The others run on to the last station but one, or only to the second passing station (`end`).
    for (end, edits) in [(6, &["deleted", "shortened", "rerouted"][..]), (4, &["broken"][..])] {
        let (mut a, s) = passing_scene(8, &[2, 4]);
        let express = line(&mut a, &[s[0], s[2], s[4], s[7]]);
        let mut stops = s[..=end].to_vec();
        let local = line(&mut a, &stops);
        stops.remove(3);
        let middle = line(&mut a, &stops);
        construct_if_planned(&mut a, middle);
        let outside = |a: &TrackApi, i: usize| [express, middle, local].map(|l| passing_slots(a, l, s[i]).map(|x| [0, 3].contains(&x)));
        let last = piece_at(&a, 14000.0);
        for &edit in edits {
            assert_eq!(outside(&a, 2), [[false; 2], [true; 2], [true; 2]], "before: {edit}");
            let (result, left) = match edit {
                "deleted" => (a.remove_line(express), [2, 4]),
                "shortened" => (a.set_line_with_trains(express, &s[..2], 4, 2, 0, 0, 0, "Line".into()), [2, 4]),
                "rerouted" => (a.set_line_with_trains(express, &[s[4], s[7]], 4, 2, 0, 0, 0, "Line".into()), [2, 2]),
                _ => (a.delete_edge(last), [2, 2]),
            };
            assert_eq!(result, 0, "{edit}: {}", a.issues());
            assert_eq!(a.w.net.line_ok(express) && a.w.net.line_broken[express as usize], edit == "broken", "{edit}");
            for i in left {
                let now = [middle, local].map(|l| passing_slots(&a, l, s[i]).map(|x| [0, 3].contains(&x)));
                if now != [[false; 2], [true; 2]] { wrong.push((edit, i)); }
            }
            assert_eq!(a.undo(), 0, "{edit}");
        }
        assert_eq!(outside(&a, 2), [[false; 2], [true; 2], [true; 2]]);
    }
    assert!(wrong.is_empty(), "the next fastest line stays on the passing track: {wrong:?}");
}

fn a_longer_far_piece_makes_its_line_the_fastest() {
    use test_util::{at_node, free};
    let (mut a, s) = passing_scene(4, &[2]);
    let end = |a: &TrackApi, stop: bool| (0..a.w.net.node_count() as u32).filter(|&n| a.w.net.node_ok(n) && (!stop || a.w.net.platform_len(n) > 0)).max_by(|&m, &n| a.w.net.node_x[m as usize].total_cmp(&a.w.net.node_x[n as usize])).unwrap();
    let from = end(&a, false);
    assert_eq!(a.add_route(&[at_node(&a, from), free(9500.0, 0.0)].concat(), &[], 2, false), 0, "{}", a.issues());
    let far = end(&a, false);
    assert_eq!(a.add_station(1, far, 9500.0, 0.0, 120, "Far".into()), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let (far, b) = (end(&a, true), s[2]);
    let short = line(&mut a, &[s[0], b, s[3]]);
    let long = line(&mut a, &[s[0], s[1], b, s[3], far]);
    construct_if_planned(&mut a, long);
    let outside = |a: &TrackApi| [short, long].map(|l| passing_slots(a, l, b).map(|x| [0, 3].contains(&x)));
    assert_eq!(outside(&a), [[false; 2], [true; 2]]);
    let last = end(&a, false);
    assert_eq!(a.move_nodes(&[last, far], 6500.0, 0.0), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert!(a.w.net.line_run_m(long, 0, a.w.net.line_path(long)) > 14000.0);
    assert_eq!(outside(&a), [[true; 2], [false; 2]]);
}

fn no_overtaking_where_every_line_turns() {
    let (mut a, s) = passing_scene(6, &[4]);
    let end = s[4];
    let mut lines = vec![];
    for i in 0..4 {
        let mut stops = s[..=i].to_vec();
        stops.push(end);
        lines.push(line(&mut a, &stops));
    }
    for &l in &lines {
        construct_if_planned(&mut a, l);
    }
    assert!(lines.iter().all(|&l| a.w.net.ends_at(l, end)));
    assert!(a.w.outer_plat_ops(&[end], &Default::default()).is_empty());
}

fn fastest_leaves_the_platforms_others_turn_on() {
    let (mut a, s) = passing_scene(5, &[2]);
    let b = s[2];
    let fast = line(&mut a, &[s[0], b, s[4]]);
    construct_if_planned(&mut a, fast);
    let ending = line(&mut a, &s[..=2]);
    construct_if_planned(&mut a, ending);
    assert_eq!(a.set_station_upgrade(&[b], upgrades::TERMINAL, true), 0, "{}", a.issues());
    let all = a.w.net.station_places(b);
    let inner: Vec<_> = all.iter().copied().filter(|&p| [1, 2].contains(&a.w.net.place_slot(b, p))).collect();
    // A list with every platform in it keeps no line off the inner one.
    let lists = [(inner, true), (all, false)].map(|(list, outside)| (list.iter().fold(0u16, |keys, p| keys | 1 << p), outside));
    let mut local = None;
    for _ in 0..2 {
        for (lit, outside) in lists {
            misplaced(&mut a, fast, &[(b, local.is_some() || !outside)]);
            if let Some(l) = local { misplaced(&mut a, l, &[(b, false)]); }
            a.w.net.each_line_stop(ending, |s| if s.node == b { s.lit = 0 });
            misplaced(&mut a, ending, &[(b, false)]);
            a.w.net.each_line_stop(ending, |s| if s.node == b { s.light(lit) });
            let a = sort_old(&a);
            let out = |l: u32| passing_slots(&a, l, b).map(|x| [0, 3].contains(&x));
            // Without the local, the fast line stops alone the other way.
            assert_eq!(out(fast), [outside, outside || local.is_none()], "list {lit:b}");
            // The local makes room only for a fast line that comes in.
            assert!(local.is_none_or(|l| out(l) == [!outside; 2]), "list {lit:b}");
            assert_eq!(a.w.net.line_runs(ending)[0].last().unwrap().lit.count_ones(), lit.count_ones());
            assert!(a.w.outer_plat_ops(&[b], &Default::default()).is_empty());
        }
        let l = line(&mut a, &s);
        construct_if_planned(&mut a, l);
        local = Some(l);
    }
}

fn moving_a_stop_keeps_the_busy_terminal_platform() {
    use crate::track::runs::Pin;
    let (mut a, [west, end, east]) = four_track_middle();
    let e = piece_at(&a, 1100.0);
    assert_eq!(a.add_station(2, e, 1100.0, 0.0, 120, "B".into()), 0, "{}", a.issues());
    let b = station_near(&a, 1100.0);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert_eq!(a.set_station_upgrade(&[b], upgrades::PASSING, true), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let local = line(&mut a, &[west, b, end]);
    construct_if_planned(&mut a, local);
    assert_eq!(a.set_station_upgrade(&[end], upgrades::TERMINAL, true), 0, "{}", a.issues());
    test_util::light_all_ends(&mut a);
    let express = line(&mut a, &[east, end, west]);
    construct_if_planned(&mut a, express);
    assert_eq!(a.one_way_stop(express, end), 0, "{}", a.issues());
    let terminal = |a: &TrackApi| *a.w.net.line_runs(local)[0].last().unwrap();
    let pair = terminal(&a).lit;
    let through = a.w.net.through_places(&[(end, vec![express])]);
    assert_eq!(through[&end].len(), 1);
    let busy = through[&end][0].2.unwrap();
    assert!(terminal(&a).lights(busy));
    // The setup search would otherwise move the end off the through track before the sort.
    a.w.net.each_line_stop(local, |s| if s.node == end { s.pick(1 << busy); });
    misplaced(&mut a, local, &[(b, false)]);
    a.w.net.each_line_stop(local, |s| if s.node == end {
        s.pin = Pin::Auto;
        s.light(pair);
    });
    let before = terminal(&a);
    assert_eq!(before.pin, Pin::Auto);
    assert_eq!(before.lit.count_ones(), 2);
    assert_eq!(through[&end][0].2, before.place);
    assert!(passing_slots(&a, local, b).iter().all(|x| [1, 2].contains(x)));
    let a = sort_old(&a);
    assert!(passing_slots(&a, local, b).iter().all(|x| [0, 3].contains(x)));
    assert_eq!(terminal(&a), before);
}

fn old_terminal_keeps_its_platform_pair() {
    let (mut a, [west, b, east]) = four_track_middle();
    let end = line(&mut a, &[west, b]);
    construct_if_planned(&mut a, end);
    assert_eq!(a.set_station_upgrade(&[b], upgrades::TERMINAL, true), 0, "{}", a.issues());
    test_util::light_all_ends(&mut a);
    let through = line(&mut a, &[west, b, east]);
    construct_if_planned(&mut a, through);
    a.w.settle_owed();
    assert_eq!(a.w.net.station_passing_state(b), 2);
    let used = &a.w.svc.lines[end as usize].ends[0];
    assert_eq!(used.places(), 2, "{:?}", used.why);
    let stop = |a: &TrackApi| *a.w.net.line_runs(end)[0].last().unwrap();
    let original = stop(&a);
    assert_eq!(original.lit.count_ones(), 2, "{original:?}");
    let mut d = a.w.net.line_data(end).unwrap();
    d.circuit.each_stop(|s| s.lit = 0);
    a.w.net.set_line(end, Some(d)).unwrap();
    let mut old = test_util::api_rich_side(true);
    old.set_load_level(130);
    assert!(old.load(&a.save()));
    assert_eq!(stop(&old), original);
    assert_eq!(stop(&reload(&old)), original);
}

fn reload(a: &TrackApi) -> TrackApi {
    let mut b = TrackApi::new(-73.985, 40.758, true);
    assert!(b.load(&a.save()));
    b
}

fn singles(a: &TrackApi) -> Vec<u32> {
    let net = &a.w.net;
    (0..net.edge_count() as u32).filter(|&e| net.edge_ok(e) && net.edge_recs[e as usize].n() == 1).collect()
}

/// Each resource of `kind`: its users' (line, run, occupancy s).
fn users(a: &TrackApi, kind: ResKind) -> Vec<Vec<(u32, u8, f64)>> {
    let cap = &a.w.svc.cap;
    (0..cap.res.len()).filter(|&r| cap.res[r].kind == kind).map(|r| cap.users_of(r).iter().map(|u| (u.line, u.run, u.occ)).collect()).collect()
}

/// The station tool lays each station's loop: on two tracks along its platform and `loop_run_out` past it, a platform on
/// each, single track between.
#[test]
fn the_station_tool_lays_the_loop() {
    let (a, st) = single_run(false, false);
    let net = &a.w.net;
    for m in st {
        let (e, mid) = net.anchor_of(m).expect("an anchor");
        let len = net.edge_len[e as usize];
        assert_eq!(net.edge_recs[e as usize].n(), 2, "two tracks");
        assert!((len - (200.0 + 2.0 * loop_run_out(crate::track::params::TrackKind::Regular))).abs() < 2.5, "platform and run-out: {len}");
        assert!((mid - len / 2.0).abs() < 2.5, "{mid} of {len}");
        let keys: Vec<u8> = net.station_data(m).unwrap().at.all().map(|p| p.place()).collect();
        assert!(keys.len() == 2 && keys[0] != keys[1], "a platform on each track: {keys:?}");
        assert!(!wants_loop(net, m));
    }
    assert_eq!(singles(&a).len(), 4, "single track between the loops");
}

/// On constructed track the loop's second track waits in the blueprint, the old one running both ways with both
/// platforms until Construct, which gives each track its platform.
#[test]
fn on_built_track_the_loop_waits_for_construct() {
    let mut a = TrackApi::new(-73.985, 40.758, true);
    a.set_cash(1e6);
    let ends = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 4000.0, 0.0, 0.0];
    assert_eq!(a.add_route(&ends, &[], 1, false), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert_eq!(a.add_station(2, piece_at(&a, 2000.0), 2000.0, 0.0, 200, "Mid".into()), 0, "{}", a.issues());
    let m = station_near(&a, 2000.0);
    let (e, _) = a.w.net.anchor_of(m).unwrap();
    let recs = a.w.net.edge_recs[e as usize].recs().to_vec();
    assert!(a.w.net.edge_built[e as usize] && recs.len() == 2 && recs.iter().filter(|r| r.planned).count() == 1, "{recs:?}");
    assert!(a.w.net.edge_recs[e as usize].holds(recs.iter().position(|r| !r.planned).unwrap()));
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let (e, _) = a.w.net.anchor_of(m).unwrap();
    assert!(!a.w.net.edge_recs[e as usize].any_planned());
    let keys: Vec<u8> = a.w.net.station_data(m).unwrap().at.all().map(|p| p.place()).collect();
    assert!(keys.len() == 2 && keys[0] != keys[1], "{keys:?}");
}

/// A save whose stations on single track have their loops only drawn loads with the loops laid, free; a line over them
/// keeps its run lengths. The middle loop cuts the shared section in two and the runs lose the wait at the shared
/// platform track. The save written then loads with nothing more to lay.
#[test]
fn a_saved_drawn_loop_is_laid_on_load_with_its_figures() {
    let (mut a, st) = single_run(true, true);
    drawn_loops(&mut a, &st);
    let l = line(&mut a, &st);
    let b = reload(&a);
    for m in st {
        assert!(!wants_loop(&b.w.net, m), "laid");
        let (e, _) = b.w.net.anchor_of(m).unwrap();
        assert!(b.w.net.edge_built[e as usize] && b.w.net.edge_recs[e as usize].n() == 2 && !b.w.net.edge_recs[e as usize].any_planned());
    }
    let (la, lb) = (&a.w.svc.lines[l as usize], &b.w.svc.lines[l as usize]);
    for r in 0..2 {
        assert!((la.runs[r].len - lb.runs[r].len).abs() < 0.01, "run {r} length {} {}", la.runs[r].len, lb.runs[r].len);
        assert_eq!(la.runs[r].stop_idx.len(), lb.runs[r].stop_idx.len());
    }
    // Each way stops at its own platform track, so the two runs no longer wait for each other there.
    let wait = |a: &TrackApi| {
        let cap = &a.w.svc.cap;
        (0..cap.res.len()).filter(|&r| cap.res[r].kind == ResKind::Platform && cap.res[r].node == st[1]).map(|r| cap.delay[r][0] * cap.users_of(r).len() as f64).sum::<f64>()
    };
    assert!(wait(&a) > 1.0 && wait(&b) < 0.01, "{} {}", wait(&a), wait(&b));
    assert!((la.round_trip[0] - lb.round_trip[0] - wait(&a)).abs() < 0.5, "round trip {} {}, the shared platform's wait {}", la.round_trip[0], lb.round_trip[0], wait(&a));
    assert_eq!(users(&a, ResKind::SingleTrack).len(), 1, "one shared track through the middle stop");
    assert_eq!(users(&b, ResKind::SingleTrack).len(), 2, "trains can pass on the new loop");
    let c = reload(&b);
    assert_eq!(singles(&c), singles(&b), "nothing more to lay");
}

/// Two lines through a loop station: before, both ways shared one platform track; on the loop each way has its own.
#[test]
fn each_way_stops_at_its_own_platform() {
    let (mut a, st) = single_run(true, true);
    drawn_loops(&mut a, &st);
    line(&mut a, &st);
    line(&mut a, &st);
    let b = reload(&a);
    let at = |a: &TrackApi, n: u32| {
        let cap = &a.w.svc.cap;
        (0..cap.res.len()).filter(|&r| cap.res[r].kind == ResKind::Platform && cap.res[r].node == n).map(|r| cap.users_of(r).len()).collect::<Vec<_>>()
    };
    assert_eq!(at(&a, st[1]), vec![4], "one shared platform track");
    assert_eq!(at(&b, st[1]), vec![2, 2], "a platform track each way");
}

/// A terminal at a loop station turns trains on both its platform tracks: 30 an hour where its drawn loop turned 15.
#[test]
fn a_terminal_on_a_loop_turns_on_both_tracks() {
    let (mut a, st) = single_run(true, true);
    drawn_loops(&mut a, &st);
    let mut d = a.w.net.station_data(st[2]).unwrap();
    d.upgrades |= upgrades::TERMINAL;
    assert_eq!(a.run(Op::Station { node: st[2], data: Some(d) }), 0, "{}", a.issues());
    line(&mut a, &st);
    assert_eq!(crate::track::capacity::turn_places(&a.w.net, st[2]), 1);
    let b = reload(&a);
    assert_eq!(crate::track::capacity::turn_places(&b.w.net, st[2]), 2);
}

#[test]
fn t6792_last_single_reprices_the_built_stations_and_starts_the_line() {
    let (mut a, stops) = single_run(false, false);
    let single = piece_at(&a, 2500.0);
    let others: Vec<_> = a.w.net.blueprint_edges().into_iter().filter(|&e| e != single).collect();
    assert_eq!(a.construct(&others, &stops), 0, "{}", a.issues());
    let id = line(&mut a, &stops);
    let costs = a.line_costs(id);
    let piece = a.construct_cost(&[single], &[]).unwrap();
    let cash = a.cash();
    assert_eq!(a.construct_line(id), 0, "{}", a.issues());
    let paid = cash - a.cash();
    assert!(costs[1] > 0.0 && (costs.iter().sum::<f64>() - paid).abs() < 1e-8, "{costs:?}, paid {paid}");
    assert!((piece - paid).abs() < 1e-8, "piece {piece}, paid {paid}");
}

#[test]
fn t6788_construct_all_after_one_piece() {
    // The double only becomes a passing loop once it meets a built single.
    for first in [4000.0, 2500.0] {
        let (mut a, [_, mid, _]) = single_run(false, false);
        let piece = piece_at(&a, first);
        assert_eq!(a.construct(&[piece], &[mid]), 0, "{}", a.issues());
        let station = |a: &TrackApi| a.w.net.node_cost_parts(mid as usize).1[0];
        let before = station(&a);
        let rows = a.blueprint_cost_items();
        let quote: f64 = rows.chunks_exact(7).map(|r| r[6]).sum();
        let cash = a.cash();
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        let paid = cash - a.cash();
        assert!((quote - paid).abs() < 1e-8, "first at {first}: quoted {quote}, paid {paid}, rows {rows:?}");
        if first == 4000.0 {
            assert!(rows.chunks_exact(7).any(|r| r[0] == 8.0 && r[6] < 0.0), "{rows:?}");
        }
        let change = rows.chunks_exact(7).filter(|r| r[0] == 8.0).map(|r| r[6]).sum::<f64>();
        assert!((change - (station(&a) - before)).abs() < 1e-8, "{rows:?}");
        assert!(!rows.chunks_exact(7).any(|r| r[0] == 18.0), "{rows:?}");
    }
}

#[test]
fn t6788_construct_all_never_refunds_the_excess_station_credit() {
    let (mut a, [west, mid, east]) = single_run(false, false);
    let double = piece_at(&a, 1000.0);
    let single = piece_at(&a, 500.0);
    assert_eq!(a.construct(&[double], &[west]), 0, "{}", a.issues());
    let off: Vec<_> = a.w.net.blueprint_edges().into_iter().filter(|&e| e != single).collect();
    assert_eq!(a.set_blueprint_off(&off, &[mid, east], true), 0, "{}", a.issues());
    let rows = a.blueprint_cost_items();
    assert!(rows.chunks_exact(7).any(|r| r[0] == 0.0 && r[6] > 0.0), "{rows:?}");
    assert!(rows.chunks_exact(7).map(|r| r[6]).sum::<f64>().abs() < 1e-8, "{rows:?}");
    let cash = a.cash();
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert_eq!(a.cash(), cash);
}

/// T-4932: a node station at a converted joint where both sides get a loop (same or opposite piece orientation)
/// pairs straight-through only (2 pairs, no diagonals), and a line runs cleanly both ways.
#[test]
fn t4932_node_station_both_sides_loop_pairs_straight_through_only() {
    for opposite in [false, true] {
        let mut a = TrackApi::new(-73.985, 40.758, true);
        a.set_cash(1e6);
        // First stretch from x=0 to x=2000 (or x=2000 to x=0 so both pieces start at the middle node)
        let first = if opposite {
            [0.0, 0.0, 2000.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        } else {
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2000.0, 0.0, 0.0]
        };
        assert_eq!(a.add_route(&first, &[], 1, false), 0, "{}", a.issues());
        let mid = (0..a.w.net.node_count() as u32).find(|&n| a.w.net.node_ok(n) && (a.w.net.node_x[n as usize] - 2000.0).abs() < 1.0).unwrap();
        let second = [1.0, mid as f64, 0.0, 0.0, 0.0, 0.0, 0.0, 4000.0, 0.0, 0.0];
        assert_eq!(a.add_route(&second, &[], 1, false), 0, "{}", a.issues());
        // T-6551: `mid` already stores its explicit end ids and 1 pair on lay.
        let mut next = a.w.net.next_end;
        assert!(a.w.net.convert_node(mid, &mut next).is_none());
        assert_eq!(a.w.net.conns_at(mid).len(), 1, "converted joint before station");
        crate::track::wasm::test_util::old_node_station(&mut a, mid, 200, "Mid");
        assert!(a.w.net.anchor_of(mid).is_none(), "station stands on the node itself");
        assert_eq!(a.add_station(2, piece_at(&a, 400.0), 400.0, 0.0, 200, "W".into()), 0, "{}", a.issues());
        assert_eq!(a.add_station(2, piece_at(&a, 3600.0), 3600.0, 0.0, 200, "E".into()), 0, "{}", a.issues());
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        // Both sides of `mid` are doubled; `mid` must have exactly 2 straight-through pairs (never 4 with diagonals)
        assert_eq!(a.w.net.conns_at(mid).len(), 2, "opposite={opposite}: {:?}", a.w.net.conns_at(mid));
        let st = [station_near(&a, 400.0), mid, station_near(&a, 3600.0)];
        let l = line(&mut a, &st);
        assert!(a.w.svc.lines[l as usize].running && !a.w.net.line_broken[l as usize], "opposite={opposite}: line broken");
    }
    // T-7935: an edit past a loop's far end changes the turns of the single at its near end, past the loop's own
    // stations. Each derive compares every stub turn with the whole network's (`derive_with`).
    for on_node in [true, false] {
        far_end_edit(on_node);
    }
    long_double_constructed();
}

/// Single, then a built loop of two doubles, both its stations on the near one, and a long double drawn on past it.
/// Constructing the long one alone makes the run too long for a loop, and the edit is a whole piece away from the loop's
/// stations: only the stations found along the run (`beside_nodes`) lead back to the single.
fn long_double_constructed() {
    use crate::track::loops::passing_loop_end;
    use crate::track::wasm::test_util::node_near;
    let mut a = TrackApi::new(-73.985, 40.758, true);
    a.set_cash(1e6);
    assert_eq!(a.add_route(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1600.0, 0.0, 0.0], &[], 1, false), 0, "{}", a.issues());
    let double = |a: &mut TrackApi, x0: f64, x1: f64| {
        let start = node_near(a, x0, 0.0) as f64;
        assert_eq!(a.add_route(&[1.0, start, 0.0, 0.0, 0.0, 0.0, 0.0, x1, 0.0, 0.0], &[], 2, false), 0, "{}", a.issues());
    };
    double(&mut a, 1600.0, 2200.0);
    double(&mut a, 2200.0, 2400.0);
    for x in [1750.0, 2050.0] {
        assert_eq!(a.add_station(2, piece_at(&a, x), x, 0.0, 200, format!("S{x}")), 0, "{}", a.issues());
    }
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    double(&mut a, 2400.0, 5000.0);
    let (near, mid, long) = (piece_at(&a, 1900.0), piece_at(&a, 2300.0), piece_at(&a, 4000.0));
    assert!(near != mid && mid != long && !a.w.net.edge_built[long as usize], "three pieces, the long one drawn only");
    assert!(passing_loop_end(&a.w.net, near));
    let before = a.w.net.stubs.clone();
    assert_eq!(a.construct(&[long], &[]), 0, "{}", a.issues());
    assert!(!passing_loop_end(&a.w.net, near) && a.w.net.stubs != before);
}

/// Single, a passing loop, and an edit past the loop's far end that makes it no loop. `on_node`: the loop's station
/// stands on the node between two doubles and only joins change, those a piece further on, whose second track then
/// counts. Else two stations stand on the near part of a double split by a plain joint and one is built at its far end.
fn far_end_edit(on_node: bool) {
    use crate::track::wasm::test_util::{node_near, old_node_station};
    let mut a = TrackApi::new(-73.985, 40.758, true);
    a.set_cash(1e6);
    // The singles go first: one drawn on from a double's end would be double too.
    let doubles: &[f64] = if on_node { &[1700.0, 2000.0, 2300.0, 2600.0] } else { &[1600.0, 2200.0, 2400.0] };
    let (from, to) = (doubles[0], doubles[doubles.len() - 1]);
    for (x0, x1) in [(0.0, from), (4000.0, to)] {
        assert_eq!(a.add_route(&[0.0, 0.0, x0, 0.0, 0.0, 0.0, 0.0, x1, 0.0, 0.0], &[], 1, false), 0, "{}", a.issues());
    }
    for w in doubles.windows(2) {
        let start = node_near(&a, w[0], 0.0) as f64;
        let end = if w[1] == to { [1.0, node_near(&a, to, 0.0) as f64, 0.0, 0.0, 0.0] } else { [0.0, 0.0, w[1], 0.0, 0.0] };
        let ends = [&[1.0, start, 0.0, 0.0, 0.0][..], &end].concat();
        assert_eq!(a.add_route(&ends, &[], 2, false), 0, "{}", a.issues());
    }
    if on_node {
        let mid = node_near(&a, 2000.0, 0.0);
        old_node_station(&mut a, mid, 200, "Mid");
        assert!(a.w.net.anchor_of(mid).is_none(), "station stands on the node itself");
    } else {
        for x in [1750.0, 2050.0] {
            assert_eq!(a.add_station(2, piece_at(&a, x), x, 0.0, 200, format!("S{x}")), 0, "{}", a.issues());
        }
    }
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let at = |a: &TrackApi, x: f64| {
        let n = node_near(a, x, 0.0);
        assert!((a.w.net.node_x[n as usize] - x).abs() < 1.0 && a.w.net.port_count(n) == 2, "a joint at {x}");
        n
    };
    let derive = |a: &mut TrackApi| {
        let t = a.w.net.take_touch();
        a.w.net.derive(&t);
    };
    let same_as = |a: &TrackApi, before: &crate::track::stubturn::StubTurns, same: bool| assert_eq!(a.w.net.stubs == *before, same, "on_node={on_node}");
    if on_node {
        let (far, past) = (at(&a, 2300.0), at(&a, 2600.0));
        // Piece `far` to `past` joined by one of its tracks alone, so it counts as single.
        let beyond = piece_at(&a, 2450.0);
        let key_ends = a.w.net.edge_recs[beyond as usize].recs()[0].end;
        let w = usize::from(a.w.net.end_node(beyond, 1) == far);
        let whole = a.w.net.conns_at(past).to_vec();
        let only = |a: &TrackApi, n: u32, id: u32| a.w.net.conns_at(n).iter().copied().filter(|&(x, y)| x == id || y == id).collect::<Vec<_>>();
        let (at_far, at_past) = (only(&a, far, key_ends[w]), only(&a, past, key_ends[1 - w]));
        assert!(!at_far.is_empty() && !at_past.is_empty() && at_past != whole);
        a.w.net.set_conns(far, at_far);
        a.w.net.set_conns(past, at_past.clone());
        derive(&mut a);
        assert_eq!(a.w.net.line_slots(beyond, false).len(), 1);
        let before = a.w.net.stubs.clone();
        for (conns, same) in [(whole, false), (at_past, true)] {
            a.w.net.set_conns(past, conns);
            derive(&mut a);
            same_as(&a, &before, same);
        }
    } else {
        at(&a, 2200.0);
        let far = at(&a, 2400.0);
        let before = a.w.net.stubs.clone();
        let st = StationData { name: "Far".into(), at: Default::default(), id: None, platform: 40, ..a.w.net.station_data(station_near(&a, 1750.0)).unwrap() };
        for (data, same) in [(Some(StationData { built: false, ..st.clone() }), true), (Some(st), false), (None, true)] {
            a.w.net.set_station(far, data).unwrap();
            derive(&mut a);
            same_as(&a, &before, same);
        }
    }
}

/// Node station `n` stands on two double pieces whose tracks keep their place, 4 m apart, along its whole platforms and
/// meet one to one across the node.
fn assert_straight_platforms(net: &Network, n: u32, ctx: &str) {
    use crate::track::params::TRACK_PITCH_M;
    let half = net.platform_len(n) as f64 / 2.0;
    let mut ends = vec![];
    for &c in net.node_ports[n as usize].ends() {
        let (e, w) = (c >> 1, c & 1);
        let tracks = &net.edge_recs[e as usize];
        assert_eq!(tracks.n(), 2, "{ctx}: piece {e} is double");
        let from_node = |d: f64| if w == 0 { d } else { net.edge_len[e as usize] - d };
        let keys = [tracks.recs()[0].key, tracks.recs()[1].key];
        let at = |d: f64| keys.map(|k| net.track_off_at(e, k, from_node(d)).own_line_m());
        let start = at(0.0);
        for i in 0..=(half / 5.0) as usize {
            let off = at(i as f64 * 5.0);
            assert!(((off[0] - off[1]).abs() - TRACK_PITCH_M).abs() < 0.01, "{ctx}: piece {e} tracks at {off:?}, {} m from the node", i * 5);
            assert!((0..2).all(|k| (off[k] - start[k]).abs() < 0.01), "{ctx}: piece {e} tracks bend from {start:?} to {off:?}, {} m from the node", i * 5);
        }
        ends.push(keys.map(|k| net.track_pos_at(e, k, from_node(0.0))));
    }
    assert_eq!(ends.len(), 2, "{ctx}");
    for a in ends[0] {
        assert_eq!(ends[1].iter().filter(|b| (a.0 - b.0).hypot(a.1 - b.1) < 0.05).count(), 1, "{ctx}: track end {a:?} against {:?}", ends[1]);
    }
    assert_eq!(net.conns_at(n).len(), 2, "{ctx}: joined one to one");
}

/// T-7350: a 0.4 save's node station between two singles (drawn the same way or opposite ways), or between double and
/// single track, opens with a loop whose tracks are straight along the whole platforms. Where double meets single, no
/// save from a later build gets one.
#[test]
fn t7350_old_node_stations_open_with_straight_platforms() {
    use crate::track::save::{LEGACY_04_LEVEL, LEVEL};
    for (tracks, opposite) in [(1, false), (1, true), (2, false), (2, true)] {
        let ctx = format!("{tracks} tracks, opposite={opposite}");
        let mut a = TrackApi::new(-73.985, 40.758, true);
        a.set_cash(1e6);
        // The single goes first: one drawn on from a double's end would be double too.
        let (from, to) = if opposite { (2000.0, 4000.0) } else { (4000.0, 2000.0) };
        assert_eq!(a.add_route(&[0.0, 0.0, from, 0.0, 0.0, 0.0, 0.0, to, 0.0, 0.0], &[], 1, false), 0, "{ctx}: {}", a.issues());
        let mid = crate::track::wasm::test_util::node_near(&a, 2000.0, 0.0);
        assert_eq!(a.add_route(&[1.0, mid as f64, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], &[], tracks, false), 0, "{ctx}: {}", a.issues());
        for (x, name) in [(400.0, "W"), (3600.0, "E")] {
            assert_eq!(a.add_station(2, piece_at(&a, x), x, 0.0, 200, name.into()), 0, "{ctx}: {}", a.issues());
        }
        assert_eq!(a.construct_all(), 0, "{ctx}: {}", a.issues());
        // A limit of its own keeps the load from joining the two pieces under the station.
        assert_eq!(a.set_edges_limit(&[piece_at(&a, 2200.0)], 80), 0, "{ctx}: {}", a.issues());
        let [w, e] = [400.0, 3600.0].map(|x| station_near(&a, x));
        let st = StationData { name: "Mid".into(), at: Default::default(), id: None, ..a.w.net.station_data(w).unwrap() };
        crate::track::tests::set_old_station(&mut a.w, mid, st);
        a.w.reload();
        let mut lines = vec![line(&mut a, &[w, mid, e])];
        if tracks == 2 {
            // One that uses only the double and turns at the station.
            lines.push(line(&mut a, &[w, mid]));
            // The lines' turns are laid with them, in the blueprint.
            assert_eq!(a.construct_all(), 0, "{ctx}: {}", a.issues());
        }
        let runs = |b: &TrackApi, l: u32| b.w.svc.lines[l as usize].running && !b.w.net.line_broken[l as usize];
        for &l in &lines {
            assert!(runs(&a, l), "{ctx}: line {l} runs before saving: {}", a.line_issue(l));
        }
        assert_eq!(a.w.net.edge_recs[piece_at(&a, 2050.0) as usize].n(), 1, "{ctx}: no loop before saving");
        let newer = a.save();
        // A 0.4 save has no ramps, end ids or joins at the node.
        let ends = a.w.net.node_ports[mid as usize].ends().to_vec();
        for c in ends {
            let tracks = &mut a.w.net.edge_recs[(c >> 1) as usize];
            tracks.set_eases(vec![]);
            tracks.recs_mut().iter_mut().for_each(|r| r.end[(c & 1) as usize] = 0);
        }
        a.w.net.set_conns(mid, vec![]);
        let old = a.save();
        let load = |level: u32| {
            let mut b = TrackApi::new(-73.985, 40.758, true);
            b.set_load_level(level);
            assert!(b.load(if level == LEGACY_04_LEVEL { &old } else { &newer }), "{ctx} level {level}");
            assert!(b.w.net.anchor_of(mid).is_none(), "{ctx} level {level}: the station stays on its node");
            for &l in &lines {
                assert!(runs(&b, l), "{ctx} level {level}: line {l} runs: {}", b.line_issue(l));
                assert_eq!(b.w.net.line_stops(l), a.w.net.line_stops(l), "{ctx} level {level}");
            }
            b
        };
        let b = load(LEGACY_04_LEVEL);
        assert_straight_platforms(&b.w.net, mid, &ctx);
        // The double beyond is the station's own piece, and the loop still counts as one a train can turn at.
        assert!(crate::track::loops::passing_loop_end(&b.w.net, piece_at(&b, 2050.0)), "{ctx}: a loop for turns");
        if tracks == 2 {
            for level in [LEGACY_04_LEVEL + 1, LEVEL] {
                let b = load(level);
                assert_eq!(b.w.net.edge_recs[piece_at(&b, 2050.0) as usize].n(), 1, "{ctx} level {level}: nothing laid");
            }
        }
    }
}

/// T-7350: Anita's New York with single track turning into double, as 0.4 saved it: straight platforms at the two
/// stations on single track and at the one where double track ends, the line running as before. The same city already
/// converted and saved by 0.5 keeps its track exactly.
#[test]
#[ignore = "requires the two New York saves in artifacts/trainworld/scratch/t7350/fetched"]
fn t7350_her_single_to_double_stations() {
    use crate::track::wasm::mend::mend_tests::{load_real, save_net};
    let path = |f: &str| format!(concat!(env!("CARGO_MANIFEST_DIR"), "/../../../../artifacts/trainworld/scratch/t7350/fetched/{}"), f);
    let saved = |f: &str| {
        let (level, raw) = save_net(&path(f)).unwrap();
        let mut net = crate::track::save::decode_at(&raw, level).unwrap();
        net.touch_all();
        let t = net.take_touch();
        net.derive(&t);
        (level, net)
    };
    let a = load_real(&path("new-york-2-0.4.save")).unwrap();
    let (level, old) = saved("new-york-2-0.4.save");
    assert_eq!(level, crate::track::save::LEGACY_04_LEVEL);
    let net = &a.w.net;
    for name in ["48th Av", "Fresh Pond Road", "Middle Village"] {
        let n = (0..net.node_count() as u32).find(|&n| net.station_data(n).is_some_and(|d| d.name == name)).unwrap();
        assert_straight_platforms(net, n, name);
    }
    assert!(a.w.svc.lines[0].running && !net.line_broken[0]);
    assert_eq!(net.line_stops(0), old.line_stops(0));

    let b = load_real(&path("new-york-2-converted.save")).unwrap();
    let (_, old) = saved("new-york-2-converted.save");
    let net = &b.w.net;
    assert_eq!(net.edge_count(), old.edge_count());
    for e in (0..old.edge_count() as u32).filter(|&e| old.edge_ok(e)) {
        assert_eq!(net.edge_len[e as usize], old.edge_len[e as usize], "piece {e}");
        for key in old.edge_recs[e as usize].recs().iter().map(|r| r.key) {
            for i in 0..=20 {
                let s = old.edge_len[e as usize] * i as f64 / 20.0;
                assert_eq!(net.track_pos_at(e, key, s), old.track_pos_at(e, key, s), "piece {e} track {key} at {s}");
            }
        }
    }
}

/// T-6571 / T-6574: a passing loop on single track (tram, rail and high speed, through and terminus) runs
/// `loop_run_out(kind)` past each platform end so its bend stays off the platform, keeping full 4 m spacing
/// (within 0.01 m) along the whole platform while every stored ease stays at or above the kind's least radius.
#[test]
fn t6571_passing_loop_keeps_spacing_along_platform() {
    use crate::track::params::{TrackKind, TRACK_PITCH_M};
    let cases: &[(TrackKind, &str, &[u16])] = &[
        (TrackKind::Tram, "tram", &[60, 80]),
        (TrackKind::Regular, "rail", &[60, 100, 200]),
        (TrackKind::HighSpeed, "hsr", &[60, 200]),
    ];
    let check_ease_radii = |a: &TrackApi, e: u32, kind: TrackKind, ctx: &str| {
        let min_r = kind.spec().min_radius;
        for r in a.w.net.edge_recs[e as usize].eases() {
            let (dm, lm) = (r.d_m(), r.len_m());
            for w in 0..2 {
                if dm[w].out() > 1e-4 && lm[w] > 1e-6 {
                    let rad = lm[w] * lm[w] / (6.0 * dm[w].out());
                    assert!(rad >= min_r, "{ctx}: ease radius {rad:.2} m < min_radius {min_r} m");
                }
            }
        }
    };
    for &(kind, label, lens) in cases {
        let run = loop_run_out(kind);
        for &plat in lens {
            let mut a = TrackApi::new(-73.985, 40.758, true);
            a.set_cash(1e6);
            a.set_route_kind(kind as u8);
            a.set_route_hsr(kind == TrackKind::HighSpeed);
            assert_eq!(a.add_route(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 4000.0, 0.0, 0.0], &[], 1, false), 0, "{label} {plat}: {}", a.issues());
            let host = piece_at(&a, 2000.0);
            assert_eq!(a.add_station(2, host, 2000.0, 0.0, plat, "S".into()), 0, "{label} {plat}: {}", a.issues());
            let m = station_near(&a, 2000.0);
            let (e, mid) = a.w.net.anchor_of(m).unwrap();
            let len = a.w.net.edge_len[e as usize];
            assert_eq!(a.w.net.edge_kind[e as usize], kind, "{label} {plat}: loop kind");
            assert_eq!(a.w.net.edge_recs[e as usize].n(), 2, "{label} {plat}: loop is double");
            assert!(
                len <= plat as f64 + 2.0 * run + 2.5,
                "{label} {plat}: loop grew to {len:.1} m (max {:.1} m)",
                plat as f64 + 2.0 * run + 2.5
            );
            let recs = a.w.net.edge_recs[e as usize].recs();
            let (k0, k1) = (recs[0].key, recs[1].key);
            let (lo, hi) = (mid - plat as f64 / 2.0, mid + plat as f64 / 2.0);
            let mut worst = f64::INFINITY;
            for i in 0..=20 {
                let s = lo + (hi - lo) * (i as f64 / 20.0);
                let gap = (a.w.net.track_off_at(e, k0, s).own_line_m() - a.w.net.track_off_at(e, k1, s).own_line_m()).abs();
                worst = worst.min(gap);
                assert!(
                    (gap - TRACK_PITCH_M).abs() <= 0.01,
                    "{label} {plat}: gap at s={s:.1} (platform [{lo:.1}, {hi:.1}]) is {gap:.3} m (want {TRACK_PITCH_M} ± 0.01 m)"
                );
            }
            check_ease_radii(&a, e, kind, &format!("{label} {plat}"));
            let cap = kind.v_cap();
            let ease_kmh = a.w.net.edge_recs[e as usize]
                .eases()
                .iter()
                .flat_map(|r| {
                    let (dm, lm) = (r.d_m(), r.len_m());
                    (0..2).filter_map(move |w| {
                        (dm[w].out() > 1e-4 && lm[w] > 1e-6).then(|| {
                            let rad = lm[w] * lm[w] / (6.0 * dm[w].out());
                            crate::track::geom::curve_speed(rad).min(cap) * 3.6
                        })
                    })
                })
                .fold(cap * 3.6, f64::min);
            eprintln!("T-6571 loop {label} {plat} m: len={len:.1} m, min_gap={worst:.3} m, ease_speed={ease_kmh:.1} km/h");
        }
    }

    // T-7350: the switch to both platforms lays the same loop, at the price the panel showed.
    {
        let (mut a, st) = single_run(true, true);
        let (cost, cash) = (a.station_tracks_cost(st[1]), a.cash());
        assert_eq!(a.set_station_tracks(st[1], false), 0, "{}", a.issues());
        assert!((cash - a.cash() - cost).abs() < 1e-8, "paid {}, shown {cost}", cash - a.cash());
        let (e, _) = a.w.net.anchor_of(st[1]).unwrap();
        let len = a.w.net.edge_len[e as usize];
        assert!(a.w.net.edge_recs[e as usize].n() == 2 && (len - (200.0 + 2.0 * loop_run_out(TrackKind::Regular))).abs() < 2.5, "{len}");
        assert_eq!(singles(&a).len(), 2, "single track each side of the loop");
    }

    // Terminus passing loop (station standing on a loose end node, finding 1): bends only past its platform.
    for &(kind, label, plat) in &[
        (TrackKind::Tram, "tram", 60u16),
        (TrackKind::Regular, "rail", 200u16),
        (TrackKind::HighSpeed, "hsr", 200u16),
    ] {
        let run = loop_run_out(kind);
        let mut a = TrackApi::new(-73.985, 40.758, true);
        a.set_cash(1e6);
        a.set_route_kind(kind as u8);
        a.set_route_hsr(kind == TrackKind::HighSpeed);
        assert_eq!(a.add_route(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 3000.0, 0.0, 0.0], &[], 1, false), 0, "term {label}: {}", a.issues());
        let end = (0..a.w.net.node_count() as u32).find(|&n| a.w.net.node_ok(n) && a.w.net.node_x[n as usize] == 0.0).unwrap();
        let st = crate::track::wasm::test_util::tool_station(&mut a, end, plat, "Term");
        let (e, mid) = a.w.net.anchor_of(st).unwrap();
        let len = a.w.net.edge_len[e as usize];
        assert_eq!(a.w.net.edge_kind[e as usize], kind, "term {label}: loop kind");
        assert_eq!(a.w.net.edge_recs[e as usize].n(), 2, "term {label}: loop is double");
        assert!(len <= plat as f64 + 3.0 + run + 2.5, "term {label}: len={len:.1} m");
        let recs = a.w.net.edge_recs[e as usize].recs();
        let (k0, k1) = (recs[0].key, recs[1].key);
        let (lo, hi) = (mid - plat as f64 / 2.0, mid + plat as f64 / 2.0);
        for i in 0..=20 {
            let s = lo + (hi - lo) * (i as f64 / 20.0);
            let gap = (a.w.net.track_off_at(e, k0, s).own_line_m() - a.w.net.track_off_at(e, k1, s).own_line_m()).abs();
            assert!(
                (gap - TRACK_PITCH_M).abs() <= 0.01,
                "term {label} {plat}: gap at s={s:.1} (platform [{lo:.1}, {hi:.1}]) is {gap:.3} m (want {TRACK_PITCH_M} ± 0.01 m)"
            );
        }
        check_ease_radii(&a, e, kind, &format!("term {label} {plat}"));
    }
}

/// T-7007: single-track ends turn by the same `EndTurn` owner: drawn loops (one track) stay on one platform, real
/// passing loops with a Terminal turn on both platforms via their branch, and toggling Terminal off drops back to one.
#[test]
fn t7007_single_track_ends_turn_by_the_owner() {
    use crate::track::net::path_key;
    use super::runrows_tests;
    let (mut a, st) = single_run(true, true);
    drawn_loops(&mut a, &st);
    let mut d = a.w.net.station_data(st[2]).unwrap();
    d.upgrades |= upgrades::TERMINAL;
    assert_eq!(a.run(Op::Station { node: st[2], data: Some(d) }), 0, "{}", a.issues());
    let l = line(&mut a, &st);

    // Drawn loop (one track): 1 place, 1 platform in line_run_rows, no terminal_alt_ends entry at S2.
    assert_eq!(a.w.svc.lines[l as usize].end_places(&a.w.net, l as usize)[0], 1);
    assert_eq!(runrows_tests::sent(&a, l).places[0].len(), 1);
    assert!(!a.terminal_alt_ends(l).iter().any(|x| x.station == st[2]));

    // Reload lays the real 2-track passing loops, and with A clicked: 2 places, 2 platforms in line_run_rows, alt track is
    // the loop's other track.
    let mut b = reload(&a);
    crate::track::wasm::test_util::light_all_ends(&mut b);
    b.w.settle_owed();
    assert_eq!(b.w.svc.lines[l as usize].end_places(&b.w.net, l as usize)[0], 2);
    assert_eq!(runrows_tests::sent(&b, l).places[0].len(), 2);
    let alts = b.terminal_alt_ends(l);
    let alt = alts.iter().find(|x| x.station == st[2]).expect("terminal_alt_ends entry at S2");
    let (loop_e, _) = b.w.net.anchor_of(st[2]).unwrap();
    let arr_key = path_key(b.w.net.d_path_entry(*b.w.svc.lines[l as usize].runs[0].segs.last().unwrap()));
    let other_track = b.w.net.piece_tracks(loop_e).find(|&t| b.w.net.track(t).key != arr_key).expect("loop's other track");
    assert_eq!(alt.alt_track, other_track);
    assert!(!alt.rows.is_empty() && alt.rows.iter().all(|r| r[0] as u32 == loop_e), "branch alt rows only on loop_e {loop_e}: {:?}", alt.rows);
    // T-7082: branch end's way_in and way_out both join at the shared single track's branch node.
    let end_alt = &b.w.svc.lines[l as usize].ends[0].alts[0];
    let join_in = b.w.net.path_nodes(end_alt.way_in.entries[0]).0;
    let join_out = b.w.net.path_nodes(*end_alt.way_out.entries.last().unwrap()).1;
    assert_eq!(join_in, join_out, "branch end ways must join at the same branch node");
    let shared_single = b.w.net.node_ports[join_in as usize]
        .ends()
        .iter()
        .any(|&c| b.w.net.edge_tracks[(c >> 1) as usize] == 1);
    assert!(shared_single, "branch join node {join_in} must meet the shared single track");
    let sent = super::runrows_tests::sent(&b, l);
    let w_in = sent.ways.iter().find(|w| w.run == 0 && w.end == 1).expect("branch way_in");
    let w_out = sent.ways.iter().find(|w| w.run == 1 && w.end == 0).expect("branch way_out");
    let r0_pt = b.run_sampler(l, 0, w_in.s0, w_in.s0).sample(w_in.s0).own;
    let r1_pt = b.run_sampler(l, 1, w_out.s1, w_out.s1).sample(w_out.s1).own;
    assert!((w_in.pts[0][0] - r0_pt.0).hypot(w_in.pts[0][1] - r0_pt.1) < 0.5, "branch way_in join gap");
    assert!((w_out.pts.last().unwrap()[0] - r1_pt.0).hypot(w_out.pts.last().unwrap()[1] - r1_pt.1) < 0.5, "branch way_out join gap");

    // Turning Terminal off on the reloaded game drops back to 1 place, 1 platform in line_run_rows, no alt entry.
    assert_eq!(b.set_station_upgrade(&[st[2]], upgrades::TERMINAL, false), 0, "{}", b.issues());
    b.w.settle_owed();
    assert_eq!(b.w.svc.lines[l as usize].end_places(&b.w.net, l as usize)[0], 1);
    assert_eq!(runrows_tests::sent(&b, l).places[0].len(), 1);
    assert!(!b.terminal_alt_ends(l).iter().any(|x| x.station == st[2]));
}

/// T-7119: at a passing station, an express that doesn't stop keeps the straight through track in both directions,
/// while the stopping local uses the passing track and waits for it, whether lines are drawn before or after buying
/// passing tracks and on either running side.
#[test]
fn t7119_express_keeps_the_through_track() {
    use crate::track::net::{path_edge, path_key};
    use crate::track::wasm::test_util::{api_rich_side, scenes::straight_on};
    for rh in [true, false] {
        for lines_before in [true, false] {
            let tag = format!("rh={rh} lines_before={lines_before}");
            let mut s = straight_on(api_rich_side(rh), 2, 8000.0, &[(500.0, "A"), (4000.0, "B"), (7500.0, "C")]);
            assert_eq!(s.a.construct_all(), 0, "{tag}: {}", s.a.issues());
            let [st_a, st_b, st_c] = [s.stations[0], s.stations[1], s.stations[2]];
            let (e_b0, _) = s.a.w.net.anchor_of(st_b).unwrap();
            let orig_keys: Vec<u8> = s.a.w.net.piece_tracks(e_b0).map(|t| s.a.w.net.track(t).key).collect();
            let draw = |a: &mut TrackApi| {
                let local = line(a, &[st_a, st_b, st_c]);
                let express = line(a, &[st_a, st_c]);
                (local, express)
            };
            let (local, express) = if lines_before {
                let ids = draw(&mut s.a);
                assert_eq!(s.a.set_station_upgrade(&[st_b], upgrades::PASSING, true), 0, "{tag}: {}", s.a.issues());
                assert_eq!(s.a.construct_all(), 0, "{tag}: {}", s.a.issues());
                ids
            } else {
                assert_eq!(s.a.set_station_upgrade(&[st_b], upgrades::PASSING, true), 0, "{tag}: {}", s.a.issues());
                assert_eq!(s.a.construct_all(), 0, "{tag}: {}", s.a.issues());
                let ids = draw(&mut s.a);
                assert_eq!(s.a.construct_all(), 0, "{tag}: {}", s.a.issues());
                ids
            };
            let net = &s.a.w.net;
            let (e_b, _) = net.anchor_of(st_b).unwrap();
            let passing_keys: Vec<u8> = net.piece_tracks(e_b).map(|t| net.track(t).key).filter(|k| !orig_keys.contains(k)).collect();
            assert!(!passing_keys.is_empty(), "{tag}: passing edit must add passing tracks at B");
            for r in 0..2 {
                let ex_path: Vec<_> = s.a.w.svc.lines[express as usize].runs[r].segs.iter().map(|&x| net.d_path_entry(x)).collect();
                let mut saw_b = false;
                for w in ex_path.windows(2) {
                    if path_edge(w[1]) == e_b && path_edge(w[0]) != e_b {
                        saw_b = true;
                        assert!(net.moves_from_bent(w[0]).any(|(q, _, b)| path_edge(q) == e_b && b),
                            "{tag} express run {r}: B's branch node must distinguish a bent passing track");
                        let bent = net.moves_from_bent(w[0]).find(|&(q, _, _)| q == w[1]).map(|(_, _, b)| b);
                        assert_eq!(bent, Some(false),
                            "{tag} express run {r}: entering B must use the straight through track");
                    }
                }
                assert!(saw_b, "{tag} express run {r}: must enter B's piece {e_b}");
                let loc_run = &s.a.w.svc.lines[local as usize].runs[r];
                let k = loc_run.nodes.iter().position(|&n| n == st_b).expect("local stops at B");
                let loc_key = path_key(net.d_path_entry(loc_run.segs[k - 1]));
                assert!(passing_keys.contains(&loc_key), "{tag} local run {r}: track key {loc_key} not in passing_keys {passing_keys:?}");
                let hold = loc_run.stop_holds[0][1];
                assert!(hold > 0.0, "{tag} local run {r}: expected positive stop_hold at B, got {hold}");
            }
        }
    }

    // Quad passing station fed by doubles: outer tracks get keys 0 and 3, so key 0 beats inner key 1 on master's
    // old app_order tie; BEND_TIE_S keeps the express on the straight inner track in both runs.
    use crate::track::wasm::test_util::{at_node, ends, free, node_near, scenes::{TEMPLATE_ISLAND, TEMPLATE_SIDE}};
    for rh in [true, false] {
        let tag = format!("quad rh={rh}");
        let mut a = api_rich_side(rh);
        assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(3000.0, 0.0)), &[], 2, false), 0, "{tag}: {}", a.issues());
        assert_eq!(a.add_route(&ends(free(5000.0, 0.0), free(8000.0, 0.0)), &[], 2, false), 0, "{tag}: {}", a.issues());
        let (j_w, j_e) = (node_near(&a, 3000.0, 0.0), node_near(&a, 5000.0, 0.0));
        assert_eq!(a.add_route(&ends(at_node(&a, j_w), at_node(&a, j_e)), &[], 4, false), 0, "{tag}: {}", a.issues());
        let mut add_st = |name: &str, x: f64, tmpl: u8, n: u8| {
            let e = piece_at(&a, x);
            assert_eq!(a.add_station_as(3, e, x, 0.0, 120, name.into(), tmpl, n, x, 0.0), 0, "{tag}: {}", a.issues());
            station_near(&a, x)
        };
        let st_a = add_st("A", 500.0, TEMPLATE_SIDE, 2);
        let st_b = add_st("B", 4000.0, TEMPLATE_ISLAND, 4);
        let st_c = add_st("C", 7500.0, TEMPLATE_SIDE, 2);
        assert_eq!(a.construct_all(), 0, "{tag}: {}", a.issues());
        let local = line(&mut a, &[st_a, st_b, st_c]);
        let express = line(&mut a, &[st_a, st_c]);
        assert_eq!(a.construct_all(), 0, "{tag}: {}", a.issues());
        let net = &a.w.net;
        let (e_b, _) = net.anchor_of(st_b).unwrap();
        for r in 0..2 {
            let ex_path: Vec<_> = a.w.svc.lines[express as usize].runs[r].segs.iter().map(|&x| net.d_path_entry(x)).collect();
            let mut saw_b = false;
            for w in ex_path.windows(2) {
                if path_edge(w[1]) == e_b && path_edge(w[0]) != e_b {
                    saw_b = true;
                    assert!(net.moves_from_bent(w[0]).any(|(q, _, b)| path_edge(q) == e_b && b),
                        "{tag} express run {r}: B's branch node must distinguish a bent outer track");
                    let bent = net.moves_from_bent(w[0]).find(|&(q, _, _)| q == w[1]).map(|(_, _, b)| b);
                    assert_eq!(bent, Some(false),
                        "{tag} express run {r}: entering B must use the straight inner track");
                }
            }
            assert!(saw_b, "{tag} express run {r}: must enter B's piece {e_b}");
            let hold = a.w.svc.lines[local as usize].runs[r].stop_holds[0][1];
            assert!(hold > 0.0, "{tag} local run {r}: expected positive stop_hold at B, got {hold}");
        }
    }
}

/// T-7194: loading a save below `THROUGH_TRACK_LEVEL` moves an express stored on a passing station's side track onto
/// the straight through track in both directions, while keeping its stops, piece-direction sequence, and the local's
/// paths; loading at the current level leaves the forced side-track path as saved.
#[test]
fn t7194_old_express_moves_to_the_through_track() {
    use crate::track::net::{path_dir, path_edge};
    use crate::track::wasm::test_util::{api_rich_side, scenes::straight_on};
    let piece_dirs = |path: &[crate::track::net::PathEntry]| -> Vec<(u32, u32)> {
        let mut out = Vec::new();
        for &p in path {
            let pd = (path_edge(p), path_dir(p));
            if out.last() != Some(&pd) {
                out.push(pd);
            }
        }
        out
    };
    for rh in [true, false] {
        let tag = format!("rh={rh}");
        let mut s = straight_on(api_rich_side(rh), 2, 8000.0, &[(500.0, "A"), (4000.0, "B"), (7500.0, "C")]);
        assert_eq!(s.a.construct_all(), 0, "{tag}: {}", s.a.issues());
        let [st_a, st_b, st_c] = [s.stations[0], s.stations[1], s.stations[2]];
        assert_eq!(s.a.set_station_upgrade(&[st_b], upgrades::PASSING, true), 0, "{tag}: {}", s.a.issues());
        assert_eq!(s.a.construct_all(), 0, "{tag}: {}", s.a.issues());
        let local = line(&mut s.a, &[st_a, st_b, st_c]);
        let express = line(&mut s.a, &[st_a, st_c]);
        assert_eq!(s.a.construct_all(), 0, "{tag}: {}", s.a.issues());

        let loc_data = s.a.w.net.line_data(local).unwrap();
        let mut ex_data = s.a.w.net.line_data(express).unwrap();
        let orig_stops = ex_data.stops.clone();
        let orig_pd_fwd = piece_dirs(&ex_data.path);
        let orig_pd_back = piece_dirs(&ex_data.back.as_ref().unwrap().path);
        let loc_path = loc_data.path.clone();
        let loc_back = loc_data.back.as_ref().unwrap().path.clone();

        ex_data.path = loc_path;
        ex_data.back.as_mut().unwrap().path = loc_back;
        s.a.w.net.set_line(express, Some(ex_data)).unwrap_or_else(|e| panic!("{tag}: set_line refused forced side path: {e:?}"));
        let (e_b, _) = s.a.w.net.anchor_of(st_b).unwrap();
        let raw = s.a.save();

        // At current level: forced side-track path stays as saved (bent entry into B in both runs).
        let mut cur = api_rich_side(rh);
        cur.set_load_level(crate::track::save::LEVEL);
        assert!(cur.load(&raw), "{tag}: current-level load failed");
        assert_eq!(cur.w.net.line_path(express), cur.w.net.line_path(local), "{tag}: current level keeps fwd side path");
        assert_eq!(cur.w.net.back_path(express), cur.w.net.back_path(local), "{tag}: current level keeps back side path");
        for r in 0..2 {
            let ex_path: Vec<_> = cur.w.svc.lines[express as usize].runs[r].segs.iter().map(|&x| cur.w.net.d_path_entry(x)).collect();
            let bent = ex_path.windows(2)
                .find(|w| path_edge(w[1]) == e_b && path_edge(w[0]) != e_b)
                .and_then(|w| cur.w.net.moves_from_bent(w[0]).find(|&(q, _, _)| q == w[1]).map(|(_, _, b)| b));
            assert_eq!(bent, Some(true), "{tag} cur express run {r}: must stay on bent passing track");
        }

        // Below THROUGH_TRACK_LEVEL: express moves to the straight through track in both runs.
        let mut old = api_rich_side(rh);
        old.set_load_level(crate::track::save::MET_PAIRS_LEVEL);
        assert!(old.load(&raw), "{tag}: old load failed");
        let net = &old.w.net;
        for r in 0..2 {
            let ex_path: Vec<_> = old.w.svc.lines[express as usize].runs[r].segs.iter().map(|&x| net.d_path_entry(x)).collect();
            let mut saw_b = false;
            for w in ex_path.windows(2) {
                if path_edge(w[1]) == e_b && path_edge(w[0]) != e_b {
                    saw_b = true;
                    assert!(net.moves_from_bent(w[0]).any(|(q, _, b)| path_edge(q) == e_b && b),
                        "{tag} express run {r}: B's branch node must distinguish a bent passing track");
                    let bent = net.moves_from_bent(w[0]).find(|&(q, _, _)| q == w[1]).map(|(_, _, b)| b);
                    assert_eq!(bent, Some(false),
                        "{tag} express run {r}: entering B must use the straight through track");
                }
            }
            assert!(saw_b, "{tag} express run {r}: must enter B's piece {e_b}");
        }
        assert_eq!(net.line_stops(express), orig_stops.as_slice(), "{tag}: express stops unchanged");
        assert_eq!(piece_dirs(net.line_path(express)), orig_pd_fwd, "{tag}: express fwd piece-dir unchanged");
        assert_eq!(piece_dirs(&net.back_path(express).unwrap()), orig_pd_back, "{tag}: express back piece-dir unchanged");
        assert_eq!(net.line_path(local), cur.w.net.line_path(local), "{tag}: local fwd path unchanged");
        assert_eq!(net.back_path(local), cur.w.net.back_path(local), "{tag}: local back path unchanged");
    }
}

/// T-7403: a local with no platform picked takes the passing track whether it was drawn before or after the tracks, so an
/// express drawn later passes it; taking Construct's edit back restores it. A save below `LOCALS_OUT_LEVEL` has such a local moved
/// once on load, unless the player picked its platform or the express runs on the passing track. A line stopping one way
/// only counts as passing the other way.
#[test]
fn t7403_locals_use_passing_tracks_built_later() {
    use crate::track::net::{path_key, PathEntry};
    use crate::track::runs::{runs_places, Pin};
    use crate::track::save::{LEVEL, THROUGH_TRACK_LEVEL};
    use crate::track::wasm::test_util::{api_rich_side, scenes::straight_on};
    let routes = |a: &TrackApi, l: u32| -> [Vec<PathEntry>; 2] { [a.w.net.line_path(l).to_vec(), a.w.net.back_path(l).unwrap()] };
    for rh in [true, false] {
        let scene = || {
            let mut s = straight_on(api_rich_side(rh), 2, 8000.0, &[(500.0, "A"), (4000.0, "B"), (7500.0, "C")]);
            assert_eq!(s.a.construct_all(), 0, "rh={rh}: {}", s.a.issues());
            (s.a, [s.stations[0], s.stations[1], s.stations[2]])
        };
        let passing = |a: &mut TrackApi, b: u32| {
            assert_eq!(a.set_station_upgrade(&[b], upgrades::PASSING, true), 0, "rh={rh}: {}", a.issues());
        };
        let construct = |a: &mut TrackApi| assert_eq!(a.construct_all(), 0, "rh={rh}: {}", a.issues());

        // The local first, then the tracks, then the express.
        let (mut a, st) = scene();
        let local = line(&mut a, &st);
        passing(&mut a, st[1]);
        let before = a.w.net.line_data(local).unwrap();
        // Construct clears the player's undo, so its edit is taken back by its inverse, as the quote's trial is.
        let (op, _, _) = a.construct_batch(a.construct_all_ops()).unwrap();
        let (inv, _, _) = a.w.apply_rerouted(op, true).unwrap();
        assert_ne!(a.w.net.line_runs(local), before.circuit.runs(), "rh={rh}: Construct moves the local");
        a.w.apply_rerouted(inv, false).unwrap();
        assert_eq!(a.w.net.line_data(local).unwrap(), before, "rh={rh}: undoing Construct restores the local");
        construct(&mut a);
        let express = line(&mut a, &[st[0], st[2]]);

        // The same with the tracks first.
        let (mut b, st_b) = scene();
        passing(&mut b, st_b[1]);
        construct(&mut b);
        let (local_b, express_b) = (line(&mut b, &st_b), line(&mut b, &[st_b[0], st_b[2]]));
        construct(&mut b);
        assert_eq!((st, local, express), (st_b, local_b, express_b));
        // Piece ids follow the order things were laid, so each step is compared by its end positions and track slot.
        let on_map = |a: &TrackApi, l: u32| {
            let at = |n: u32| [a.w.net.node_x[n as usize], a.w.net.node_y[n as usize]].map(|v| v.round() as i64);
            routes(a, l).map(|run| run.into_iter().map(|p| { let (m, n) = a.w.net.path_nodes(p); (at(m), at(n), path_key(p)) }).collect::<Vec<_>>())
        };
        assert_eq!(on_map(&a, local), on_map(&b, local), "rh={rh}: local as with the tracks first");
        assert_eq!(on_map(&a, express), on_map(&b, express), "rh={rh}: express as with the tracks first");
        assert_eq!(a.w.net.line_runs(local), b.w.net.line_runs(local), "rh={rh}: same platforms");

        let place = |a: &TrackApi, side: u8| runs_places(a.w.net.line_runs(local)).into_iter().find(|x| x.0 == st[1] && x.1 == side).unwrap().2;
        for r in 0..2 {
            let net = &a.w.net;
            assert_ne!(routes(&a, local)[r], routes(&a, express)[r], "rh={rh} run {r}: the express runs on the through track");
            let old = runs_places(before.circuit.runs()).into_iter().find(|x| x.0 == st[1] && x.1 == r as u8).unwrap().2;
            assert!(net.side_places(st[1], r as u8).len() == 2 && place(&a, r as u8) != old, "rh={rh} side {r}: the local left the through track");
            let hold = a.w.svc.lines[local as usize].runs[r].stop_holds[0][1];
            assert!(hold > 0.0, "rh={rh} run {r}: the local waits at B, got {hold}");
        }

        // Old saves: the local's stops back on the through platforms, automatic or picked.
        let load = |raw: &[u8], level: u32| {
            let mut x = api_rich_side(rh);
            x.set_load_level(level);
            assert!(x.load(raw), "rh={rh}: load at {level}");
            x
        };
        let out = routes(&load(&a.save(), LEVEL), local);
        let put_inside = |a: &mut TrackApi, pin: Pin| {
            let mut d = a.w.net.line_data(local).unwrap();
            d.circuit.each_stop(|s| if s.node == st[1] {
                let inner = a.w.net.side_places(st[1], s.side).into_iter().find(|&p| Some(p) != s.place).unwrap();
                (s.place, s.pin) = (Some(inner), Pin::Pinned);
            });
            d.sync_stops(&a.w.net);
            // (routed with the platform picked, since an automatic stop would leave the express's track)
            assert!(crate::track::net::CycleInput::on_track(&a.w.net, local, &mut d, crate::track::net::View::of_built(true)));
            d.circuit.each_stop(|s| if s.node == st[1] { s.pin = pin });
            a.w.net.set_line(local, Some(d)).unwrap();
            assert_ne!(routes(a, local), out, "rh={rh}: the local is on the through track");
        };
        for pin in [Pin::Auto, Pin::Pinned] {
            let mut old = load(&a.save(), LEVEL);
            put_inside(&mut old, pin);
            let inside = routes(&old, local);
            let raw = old.save();
            assert_eq!(routes(&load(&raw, LEVEL), local), inside, "rh={rh} {pin:?}: this level leaves it");
            let want = if pin == Pin::Auto { &out } else { &inside };
            let loaded = load(&raw, THROUGH_TRACK_LEVEL);
            assert_eq!(&routes(&loaded, local), want, "rh={rh} {pin:?}: an older save");
            assert_eq!(loaded.mend.relaid.contains(&local), pin == Pin::Auto, "rh={rh} {pin:?}: noted as moved");
        }

        // An express already on the passing track: the local stays on the through track.
        let mut old = load(&a.save(), LEVEL);
        let mut ex = old.w.net.line_data(express).unwrap();
        ex.path = out[0].clone();
        ex.back.as_mut().unwrap().path = out[1].clone();
        old.w.net.set_line(express, Some(ex)).unwrap();
        put_inside(&mut old, Pin::Auto);
        let inside = routes(&old, local);
        let loaded = load(&old.save(), THROUGH_TRACK_LEVEL);
        assert_eq!(routes(&loaded, express), out, "rh={rh}: the express stays on the passing track");
        assert_eq!(routes(&loaded, local), inside, "rh={rh}: the local stays out of its way");

        // Two equal locals and a line stopping at B one way only: they leave the through track the way it passes, and
        // stay the way all three stop.
        let (mut c, st) = scene();
        let locals = [line(&mut c, &st), line(&mut c, &st)];
        let skips = line(&mut c, &st);
        assert_eq!(c.one_way_stop(skips, st[1]), 0, "rh={rh}: {}", c.issues());
        passing(&mut c, st[1]);
        let at_b = |a: &TrackApi, l: u32| -> [Option<u8>; 2] {
            let places = runs_places(a.w.net.line_runs(l));
            [0, 1].map(|side| places.iter().find(|x| x.0 == st[1] && x.1 == side).map(|x| x.2))
        };
        let was = locals.map(|l| at_b(&c, l));
        let passes = at_b(&c, skips).iter().position(|p| p.is_none()).expect("the third line passes B one way");
        construct(&mut c);
        for (l, was) in locals.into_iter().zip(was) {
            let now = at_b(&c, l);
            assert!(was[passes].is_some() && now[passes].is_some() && now[passes] != was[passes], "rh={rh} line {l}: moves where the third passes, {was:?} -> {now:?}");
            assert_eq!(now[1 - passes], was[1 - passes], "rh={rh} line {l}: stays where all three stop");
        }
    }
}

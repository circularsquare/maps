use super::*;
use crate::track::net::{PlatformAt, StationData};
use crate::track::wasm::test_util::{api_rich as api, at_node, auto_off, ends, free, node_near, ones_at, plat_of, set_end, tool_station, place_of, via_at};
use crate::track::wasm::test_util::scenes;

#[test]
fn t7165_chosen_exact_stop_stays_and_click_adds_beside() {
    use crate::track::runs::Pin;
    let (mut a, w, stations) = quad_stations(&[1600.0]);
    let t = stations[0];
    let l = line(&mut a, &[w, t]);
    assert_eq!(a.set_line_exact(l, true), 0, "{}", a.issues());
    auto_off(&mut a);
    let old = *a.w.net.line_runs(l)[0].last().unwrap();
    assert!(old.is_pinned());
    let to = a.w.net.side_places(t, old.side).into_iter().find(|&p| Some(p) != old.place).unwrap();
    let moves = |a: &mut TrackApi| a.platform_reach_at(l, t, old.side, to as u32, false)[5];
    assert_eq!(moves(&mut a), 0.0);
    assert_eq!(a.platform_stop(l, t, old.side as u32, to as u32), 0, "{}", a.issues());
    let after = a.w.net.line_runs(l);
    let new = crate::track::runs::RunStop::pinned(t, old.side, Some(to));
    assert!(after[0].windows(2).any(|p| p == [old, new] || p == [new, old])
        || (after[0].last() == Some(&old) && after[1][0].same_plat(&old) && after[1][1] == new), "{after:?}");
    assert!(runs(&a, l) || a.line_broken(l));
    assert_eq!(a.undo(), 0);
    a.w.net.update_line_runs(l, |runs| runs[0].last_mut().unwrap().pin = Pin::Auto);
    assert_eq!(moves(&mut a), 1.0);
    assert_eq!(a.platform_stop(l, t, old.side as u32, to as u32), 0, "{}", a.issues());
    let moved = a.w.net.line_runs(l);
    assert_eq!(moved[0].last(), Some(&new));
    assert!(!moved.iter().flatten().any(|s| s.same_plat(&old)));
    real_auto_beats_departing_copy();
}

#[test]
fn t7165_opposite_side_of_chosen_end_adds() {
    let (mut a, w, stations) = quad_stations(&[1600.0]);
    let t = stations[0];
    let l = line(&mut a, &[w, t]);
    assert_eq!(a.set_line_exact(l, true), 0);
    auto_off(&mut a);
    let old = *a.w.net.line_runs(l)[0].last().unwrap();
    let side = 1 - old.side;
    let place = a.w.net.side_places(t, side)[0];
    assert_eq!(a.platform_stop(l, t, side as u32, place as u32), 0, "{}", a.issues());
    let after = a.w.net.line_runs(l);
    let new = crate::track::runs::RunStop::pinned(t, side, Some(place));
    assert!(after.iter().any(|run| run.windows(2).any(|p| p[0].same_plat(&old) && p[1] == new || p == [new, old])), "{after:?}");
    assert!(after[0].contains(&old));
    assert!(after[1][0].same_plat(after[0].last().unwrap()));
    ring_compares_against_arrival();
    broken_line_adds_beside_interior_pick();
}

#[test]
fn t7165_add_after_checks_both_platforms() {
    let (mut a, w, stations) = quad_stations(&[800.0, 1500.0]);
    let t = stations[0];
    let l = line(&mut a, &[w, t, stations[1]]);
    assert_eq!(a.set_line_exact(l, true), 0);
    auto_off(&mut a);
    let old = a.w.net.line_runs(l)[0][1];
    for after in [0, 1] {
        for (side, place) in [(old.side as u32, old.place.unwrap() as u32), (2, 255)] {
            assert_ne!(a.put_stop_by(l, place_of(&a, l, 0, after), false, t, side, place), 0);
            assert_eq!(a.issue_kinds(), "StopTwice");
        }
    }
    let to = a.w.net.side_places(t, old.side).into_iter().find(|&p| Some(p) != old.place).unwrap();
    assert_eq!(a.put_stop_by(l, place_of(&a, l, 0, 1), false, t, old.side as u32, to as u32), 0, "{}", a.issues());
    let run = &a.w.net.line_runs(l)[0];
    assert_eq!(run[1], old);
    assert_eq!(run[2], crate::track::runs::RunStop::pinned(t, old.side, Some(to)));
}

fn broken_line_adds_beside_interior_pick() {
    let (mut a, w, stations) = quad_stations(&[800.0, 1500.0]);
    let t = stations[0];
    let l = line(&mut a, &[w, t, stations[1]]);
    assert_eq!(a.set_line_exact(l, true), 0);
    auto_off(&mut a);
    let d = a.w.net.line_data(l).unwrap();
    let old = d.circuit.runs()[0][1];
    let to = a.w.net.side_places(t, old.side).into_iter().find(|&p| Some(p) != old.place).unwrap();
    assert_eq!(a.commit_unrouted(l, &d, vec![], super::crossovers::EditKind::Add), 0);
    assert!(a.line_broken(l));
    assert_eq!(a.platform_stop(l, t, old.side as u32, to as u32), 0, "{}", a.issues());
    let run = &a.w.net.line_runs(l)[0];
    let new = crate::track::runs::RunStop::pinned(t, old.side, Some(to));
    assert!(run[1..3] == [old, new] || run[1..3] == [new, old], "{run:?}");
}

#[test]
fn t8314_repeat_and_one_way() {
    let (mut s, l) = crate::track::wasm::balloon_tests::end_loop();
    let a = &mut s.a;
    assert_ne!(a.set_stop_time(l, 0, 1, 240), 0);
    assert_eq!(a.set_line_one_way(l, true), 0);
    a.settle_owed();
    assert_eq!(a.set_line_daily_mode(l, true), 0);
    assert_ne!(a.set_stop_time(l, 1, 1, 240), 0);
    assert_ne!(a.set_stop_time(l, 0, 4, 240), 0);
    assert_ne!(a.set_stop_time(l, 0, 1, 29), 0);
    assert_ne!(a.set_stop_time(l, 0, 1, crate::track::daily::MAX_STOP_S + 1), 0);
    assert!(matches!(a.w.apply(Op::StopTime {
        id: l, run: 0, stop: 1, stop_s: Some(crate::track::daily::MAX_STOP_S + 1),
    }), Err(issues) if matches!(issues.as_slice(), [Issue::LineSchedule { line }] if *line == l)));
    let before = a.w.svc.lines[l as usize].runs[0].free.duration;
    assert_eq!(a.set_stop_time(l, 0, 1, 240), 0);
    let run = &a.w.svc.lines[l as usize].runs[0];
    assert!((run.free.duration - before - 210.0).abs() < 1e-6);
    assert_eq!(a.w.net.line_runs(l)[0][3].stop_s, None);
    assert_eq!(a.set_stop_time(l, 0, 3, 90), 0);
    assert_eq!(a.w.net.line_runs(l)[0][1].stop_s, Some(240));
    assert_eq!(a.set_stop_time(l, 0, 1, 30), 0);
    assert_eq!(a.w.net.line_runs(l)[0][1].stop_s, None);

    let (mut s, l) = crate::track::wasm::balloon_tests::end_loop();
    assert_eq!(s.a.set_line_daily_mode(l, true), 0);
    assert_eq!(s.a.set_stop_time(l, 0, 1, 240), 0);
    let net = &mut s.a.w.net;
    let out = net.line_runs(l)[0].clone();
    net.line_circuit[l as usize] = crate::track::circuit::Circuit::new([out, vec![]]);
    let ls = crate::track::service::build_line(net, l);
    assert!(ls.ok && ls.paired());
    assert_eq!(ls.runs[0].calls[1].seconds, 240);
    assert_eq!(ls.runs[1].calls[1].seconds, ls.stand.dwell_s as u32);
    assert!(ls.stop_times(1).any(|v| v.call.stop == 1));
    s.a.w.svc.lines.set_arc(l as usize, ls.into());
    let times = s.a.line_stop_times(l);
    assert!(times[1..].chunks_exact(4).any(|v| v[0] == 0 && v[1] == 1 && v[3] == 240));
    assert!(times[1..].chunks_exact(4).all(|v| v[0] == 0));
    assert_ne!(s.a.set_stop_time(l, 1, 1, 240), 0);
}

fn ring_compares_against_arrival() {
    use crate::track::runs::{exact_closed, reclose_laps, RunStop};
    let (mut a, w, stations) = quad_stations(&[1600.0]);
    let t = stations[0];
    let l = line(&mut a, &[w, t]);
    assert_eq!(a.set_line_exact(l, true), 0);
    auto_off(&mut a);
    let mut d = a.w.net.line_data(l).unwrap();
    let old = d.circuit.runs()[0][1];
    let to = a.w.net.side_places(t, old.side).into_iter().find(|&p| Some(p) != old.place).unwrap();
    let new = RunStop::pinned(t, old.side, Some(to));
    d.circuit.update_runs(&a.w.net, |runs| {
        *runs = [vec![old, runs[1][1]], vec![]];
        reclose_laps(runs, [true, false]);
    });
    d.loop_kind = crate::track::net::LoopKind::Circle;
    assert!(super::platforms::slot_fits(&d, 0, 1, &new));
    assert!(!super::platforms::slot_fits(&d, 0, 1, &old));
    assert_eq!(a.commit_unrouted(l, &d, vec![], super::crossovers::EditKind::Add), 0);
    assert_eq!(a.platform_stop(l, t, old.side as u32, to as u32), 0, "{}", a.issues());
    let run = &a.w.net.line_runs(l)[0];
    assert!(exact_closed(run));
    assert_eq!(run.last(), Some(&old));
    assert!(run[1] == new || run[run.len() - 2] == new, "{run:?}");
}

fn real_auto_beats_departing_copy() {
    use crate::track::runs::{Pin, RunStop};
    let (mut a, w, stations) = quad_stations(&[1600.0]);
    let t = stations[0];
    let l = line(&mut a, &[t, w]);
    assert_eq!(a.set_line_exact(l, true), 0);
    let mut d = a.w.net.line_data(l).unwrap();
    let old = d.circuit.runs()[1][1];
    assert_eq!(old.node, t);
    let others: Vec<_> = a.w.net.side_places(t, old.side).into_iter().filter(|&p| Some(p) != old.place).collect();
    d.circuit.update_runs(&a.w.net, |runs| runs[1].insert(1, RunStop { pin: Pin::Auto, place: Some(others[0]), ..old }));
    let at = super::platforms::move_target(&a.w.net, l, &d, t, old.side, others[1] as u32);
    assert_eq!(at, Some((1, 1)));
    super::platforms::move_visit(&mut d, at.unwrap(), t, old.side, Some(others[1]));
    assert_eq!(d.circuit.runs()[1][2], old);
    assert_eq!(d.circuit.runs()[1][1], RunStop::pinned(t, old.side, Some(others[1])));

    let chosen = d.circuit.runs()[1][1];
    d.circuit.update_runs(&a.w.net, |runs| runs[1].insert(2, RunStop { pin: Pin::Auto, place: Some(others[0]), ..old }));
    let at = super::platforms::move_target(&a.w.net, l, &d, t, old.side, others[2] as u32);
    assert_eq!(at, Some((1, 2)));
    super::platforms::move_visit(&mut d, at.unwrap(), t, old.side, Some(others[2]));
    assert_eq!(d.circuit.runs()[1][1..], [chosen, RunStop::pinned(t, old.side, Some(others[2])), old]);
}

/// The lit platforms of line `l` at station `n`: side and place.
fn lit_at(a: &TrackApi, l: u32, n: u32) -> Vec<(u32, u32)> {
    a.line_platforms(l).chunks_exact(7).filter(|p| p[0] as u32 == n && p[3] == 1.0).map(|p| (p[1] as u32, p[4] as u32)).collect()
}

/// The signs that line `l`'s trains turn back at station `n`: side, place and kind.
fn signs_at(a: &TrackApi, l: u32, n: u32) -> Vec<(u32, u32, u32)> {
    a.line_turn_signs(l).chunks_exact(5).filter(|p| p[0] as u32 == n).map(|p| (p[1] as u32, p[2] as u32, p[3] as u32)).collect()
}

#[test]
fn t6901_any_marks_the_platforms_it_uses() {
    {
        let scenes::DoubleLine { mut a, line: l, east, .. } = scenes::double_line();
        assert_eq!(a.set_station_upgrade(&[east], crate::track::upgrades::TERMINAL, false), 0);
        assert!(signs_at(&a, l, east).is_empty());
        assert_eq!(lit_at(&a, l, east).len(), 1);
    }
    let scenes::DoubleLine { mut a, line: l, east, .. } = scenes::double_line();
    let check = |a: &mut TrackApi| {
        a.w.settle_owed();
        let stop = a.w.net.line_runs(l)[0].last().unwrap();
        let side = stop.side;
        let place = stop.place.unwrap();
        let alt = a.terminal_alt_ends(l).into_iter().find(|alt| alt.station == east).unwrap();
        let other = a.w.net.arrive_place(east, side, alt.alt_track).unwrap();
        assert_ne!(place, other);
        let (side, place, other) = (side as u32, place as u32, other as u32);
        let mut lit = lit_at(a, l, east);
        lit.sort_unstable();
        assert_eq!(lit, [(side, place.min(other)), (side, place.max(other))]);
        assert_eq!(signs_at(a, l, east).len(), 2);
        (side, place, other)
    };
    let (side, place, other) = check(&mut a);
    assert_eq!(a.set_line_exact(l, true), 0);
    set_end(&mut a, l);
    assert_eq!(lit_at(&a, l, east), [(side, place)]);
    assert_eq!(a.platform_stop(l, east, side, other), 0);
    check(&mut a);
    let mut b = api();
    assert!(b.load(&a.save()));
    let (side, place, other) = check(&mut b);
    assert_eq!(b.platform_stop(l, east, side, other), 0);
    b.w.settle_owed();
    assert_eq!(lit_at(&b, l, east), [(side, place)]);
    older_saves_keep_the_platforms_ends_used();
    a_list_without_a_route();
    a_sold_terminal_takes_the_lists_off();
    a_removed_platform_leaves_the_list();
    a_bound_says_no_more_than_the_search();
    platforms_by_axis_keep_the_pair();
    old_lists_need_a_terminal();
    a_click_adds_a_platform_at_a_terminal();
    a_one_way_loop_adds_a_platform();
    an_end_turned_past_keeps_its_other_platforms();
    clicks_with_automatic_crossovers_off();
    a_double_s_dead_end_shows_both_platforms();
    a_click_asks_only_lines_near_its_crossovers();
    a_new_end_leaves_the_other_ends_list();
    a_line_laid_before_its_track_joins_has_new_ends();
}

/// Its stops clicked first, the gap in its track closed after, at Terminals without crossovers and with another line's.
fn a_line_laid_before_its_track_joins_has_new_ends() {
    for crossovers in [false, true] {
        let mut a = api();
        a.set_cash(1e9);
        for (from, to) in [(0.0, 3000.0), (6000.0, 9000.0)] {
            assert_eq!(a.add_route(&ends(free(from, 0.0), free(to, 0.0)), &[], 2, false), 0, "{}", a.issues());
        }
        let stations = [1000.0, 8000.0].map(|x| {
            let e = scenes::piece_near(&a, x, 0.0);
            assert_eq!(a.add_station(3, e, x, 0.0, 160, format!("S{x}")), 0, "{}", a.issues());
            a.last_stations()[0]
        });
        assert_eq!(a.set_station_upgrade(&stations, crate::track::upgrades::TERMINAL, true), 0, "{}", a.issues());
        let close = |a: &mut TrackApi| {
            let [w, e] = [3000.0, 6000.0].map(|x| at_node(a, node_near(a, x, 0.0)));
            assert_eq!(a.add_route(&ends(w, e), &[], 2, false), 0, "{}", a.issues());
        };
        if crossovers {
            close(&mut a);
            let first = line(&mut a, &stations);
            assert_eq!(a.construct_all(), 0, "{}", a.issues());
            assert_eq!(a.delete_edge(scenes::piece_near(&a, 4500.0, 0.0)), 0, "{}", a.issues());
            assert_eq!(a.remove_line(first), 0, "{}", a.issues());
        }
        let l = line(&mut a, &stations);
        assert!(a.line_broken(l), "premise: no way yet");
        close(&mut a);
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        a.w.settle_owed();
        assert!(runs(&a, l), "{}", a.issues());
        let places: Vec<_> = a.w.svc.lines[l as usize].ends.iter().map(|e| e.places()).collect();
        assert_eq!(places, [2, 2], "crossovers there already: {crossovers}");
    }
}

/// A line out to a Terminal of four platforms on `quad_stations`, its end there on the platform the router picked.
fn quad_line() -> (TrackApi, u32, u32) {
    let (mut a, w, stations) = quad_stations(&[1500.0]);
    assert_eq!(a.set_station_upgrade(&stations, crate::track::upgrades::TERMINAL, true), 0, "{}", a.issues());
    let l = line(&mut a, &[w, stations[0]]);
    a.w.settle_owed();
    (a, l, stations[0])
}

/// Line `l` with `stop` changed at the end of its way out.
fn with_end(a: &TrackApi, l: u32, stop: impl FnMut(&mut crate::track::runs::RunStop)) -> crate::track::net::LineData {
    let mut d = a.w.net.line_data(l).unwrap();
    let last = d.circuit.runs()[0].len() - 1;
    d.circuit.change_stop(0, last, stop);
    d
}

/// A platform taken off a station leaves the lists it is in, and what is left stays the player's choice, even one alone.
fn a_removed_platform_leaves_the_list() {
    let (mut a, l, t) = quad_line();
    let end = |a: &TrackApi| *a.w.net.line_runs(l)[0].last().unwrap();
    let own = end(&a).place.unwrap();
    let places = a.w.net.station_places(t);
    let far = *places.iter().max_by_key(|p| p.abs_diff(own)).unwrap();
    let third = places.iter().copied().find(|&p| p != own && p != far).unwrap();
    let keys = |list: &[u8]| list.iter().fold(0, |keys, p| keys | 1u16 << p);
    let d = with_end(&a, l, |s| {
        s.pin_to(t, s.side, Some(own));
        s.light(keys(&[own, far, third]));
    });
    crate::track::tests::edit_line(&mut a.w, l, d).unwrap();
    let was = end(&a);
    let take_off = |a: &mut TrackApi, place: u8| {
        let id = a.w.net.node_platforms(t).find(|x| x.1.at().is_some_and(|at| at.place() == place)).unwrap().0;
        assert_eq!(a.set_platform_edges(t, id.0, 0.0, 0, 0), 0, "{}", a.issues());
        a.w.settle_owed();
    };
    take_off(&mut a, third);
    assert_eq!((end(&a).place, end(&a).keys(), end(&a).is_pinned()), (Some(own), keys(&[own, far]), true));
    take_off(&mut a, own);
    assert!(end(&a).picked() && !a.line_broken(l), "{:?}", end(&a));
    assert_eq!(end(&a).place, Some(far));
    assert!(end(&a).turns_here() && end(&a).side < 2, "{:?}", end(&a));
    // The side its trains come in by goes: the stop does what the same one picked without a list does.
    let snap = a.save();
    let ends = [true, false].map(|listed| {
        let mut b = api();
        assert!(b.load(&snap));
        b.set_cash(1e9);
        let from = end(&b).side;
        if !listed {
            b.w.net.each_line_stop(l, |s| if s.picked() { s.lit = 0 });
        }
        let (e, slot, _) = b.w.net.place_track(t, from, far).unwrap();
        let only_other = |b: &TrackApi| [from, 1 - from].map(|side| b.w.net.reachable_places(t, side).contains(&far)) == [false, true];
        assert!([1, 2].into_iter().any(|way| {
            assert_eq!(b.set_tracks_way(&[e], &[slot as u8], &[way]), 0, "{}", b.issues());
            only_other(&b) || b.undo() != 0
        }), "premise: only the other side is left");
        b.w.settle_owed();
        (b.line_broken(l), b.w.net.line_runs(l).each_ref().map(|r| r.iter().map(|s| s.plat_key()).collect::<Vec<_>>()))
    });
    assert_eq!(ends[0], ends[1]);
    assert_eq!((a.undo(), a.undo()), (0, 0));
    assert_eq!(end(&a), was);
}

/// Under a bound, an automatic end's list no train has a way to is dropped as without one, and a list whose way is slower
/// than the bound is not. A pinned list is never dropped for the automatic copy of it the way back starts at.
fn a_bound_says_no_more_than_the_search() {
    use crate::track::net::{CycleInput, View};
    let scenes::DoubleLine { mut a, line: l, east: t, .. } = scenes::double_line();
    auto_off(&mut a);
    lay_tail_crossover(&mut a);
    // (without the leg its trains don't take, they come to the other platform only over the crossover past the station)
    let paths = a.w.net.stored_paths(l).map(|p| p.to_vec());
    let taken = |x: u32| paths.iter().flatten().any(|&p| crate::track::net::path_edge(p) == x);
    let near = |x: u32| a.w.net.project(x, 2700.0, 0.0).1 < 1000.0;
    let leg = a.w.net.line_crossovers(l).into_iter().find(|&x| !taken(x) && near(x)).unwrap();
    assert_eq!(a.delete_edge(leg), 0, "{}", a.issues());
    a.w.settle_owed();
    let input = |a: &TrackApi, keys: u16, pinned: bool| {
        let mut d = with_end(a, l, |s| {
            s.put(t, crate::track::runs::EXACT_ONLY, None);
            s.light(keys);
        });
        if pinned {
            d.exact = true;
            for r in 0..2 {
                let last = d.circuit.runs()[r].len() - 1;
                d.circuit.change_stop(r, last, |s| s.pin = crate::track::runs::Pin::Pinned);
            }
        }
        CycleInput::of(&a.w.net, l, &d, View::Planned).unwrap()
    };
    let cost = |keys: u16| a.w.net.route_cycle(&input(&a, keys, false).runs()).unwrap().cost_s;
    let free = cost(0);
    let (slow, key) = a.w.net.station_places(t).into_iter().map(|p| (cost(1 << p), 1u16 << p)).max_by(|x, y| x.0.total_cmp(&y.0)).unwrap();
    assert!(slow > free + 0.01, "premise: a slower platform, {slow} over {free}");
    let under = |keys: u16, ub: f64| a.w.net.route_cycle_bounded(&input(&a, keys, false).runs(), ub);
    let (none, cut) = under(key, (free + slow) / 2.0);
    assert!(none.is_none() && cut, "the list has a slower way");
    let (found, _) = under(0b11 << 12, slow + 1.0);
    assert_eq!(found.map(|cy| cy.cost_s), Some(free), "the list has no way");
    assert!(input(&a, 0b11 << 12, false).runs().unlisted().is_some());
    assert!(input(&a, 0b11 << 12, true).runs().unlisted().is_none());
}

/// R93 on four straight tracks: each click adds a platform and lays the crossovers it needs, offers them at their price
/// where automatic ones are off, and is refused with its reason where they don't fit; the line's other stops stay.
fn a_click_adds_a_platform_at_a_terminal() {
    let scene = |len: f64| {
        let mut a = api();
        a.set_cash(1e9);
        assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(len, 0.0)), &[], 4, false), 0, "{}", a.issues());
        let e = piece(&a, node_near(&a, 0.0, 0.0), node_near(&a, len, 0.0));
        let t = anchor_on_every_track(&mut a, e, len - 200.0);
        let w = anchor_on_every_track(&mut a, e, 200.0);
        let l = line(&mut a, &[w, t]);
        assert_eq!(a.set_station_upgrade(&[t], crate::track::upgrades::TERMINAL, true), 0, "{}", a.issues());
        set_end(&mut a, l);
        a.w.settle_owed();
        (a, l, t)
    };
    let used = |a: &mut TrackApi, l: u32| {
        a.w.settle_owed();
        a.w.svc.lines[l as usize].ends[0].places()
    };

    let (mut a, l, t) = scene(3000.0);
    let own = lit_at(&a, l, t)[0].1;
    let signs = signs_at(&a, l, t);
    assert_eq!(signs.len(), 4);
    assert!(signs.iter().any(|s| s.2 == 2), "a sign on a track that runs against arriving trains too");
    let stops = a.w.net.line_stops(l).to_vec();
    for (k, &(side, p, _)) in signs.iter().filter(|s| s.1 != own).enumerate() {
        assert_eq!(a.platform_reach_at(l, t, side as u8, p, false)[2], 1.0);
        assert_eq!(a.platform_stop(l, t, side, p), 0, "{}", a.issues());
        assert_eq!((lit_at(&a, l, t).len(), used(&mut a, l)), (k + 2, k as u8 + 2));
    }
    assert_eq!(a.platform_stop(l, t, 0, own), 0, "{}", a.issues());
    assert_eq!((lit_at(&a, l, t).len(), used(&mut a, l), a.line_broken(l)), (3, 3, false));
    assert_eq!(a.w.net.line_stops(l), stops);

    let (mut a, l, t) = scene(3000.0);
    assert_eq!(a.set_line_exact(l, true), 0);
    auto_off(&mut a);
    let was = a.w.net.line_runs(l).clone();
    let far = a.w.net.station_places(t).into_iter().max_by_key(|&p| (p as u32).abs_diff(own)).unwrap() as u32;
    assert_eq!(a.platform_stop(l, t, 0, far), 1);
    assert!(a.issue_text().contains("NeedCrossovers"), "{}", a.issues());
    assert_eq!(*a.w.net.line_runs(l), was);
    assert!(a.resolved_offer().is_some_and(|offer| offer.price > 0.0 && !offer.previews.is_empty()));
    assert_eq!(a.accept_crossover_offer(), 0, "{}", a.issues());
    assert_eq!((lit_at(&a, l, t).len(), used(&mut a, l)), (2, 2));

    let (mut a, l, t) = scene(900.0);
    assert_eq!(a.platform_stop(l, t, 0, own - 1), 0, "{}", a.issues());
    let was = a.w.net.line_runs(l).clone();
    assert_eq!(a.platform_reach_at(l, t, 0, far, false)[2..5], [4.0, t as f64, t as f64]);
    assert_eq!(a.platform_stop(l, t, 0, far), 1);
    assert!(a.issue_text().contains("NoRoomForCrossovers"), "{}", a.issues());
    assert!(*a.w.net.line_runs(l) == was && !a.line_broken(l));
}

/// A loop line that turns back at its first stop goes on with the same lap, so its other platforms have a way out.
fn a_one_way_loop_adds_a_platform() {
    let (mut s, l) = super::balloon_tests::end_loop();
    assert_eq!(s.a.set_line_one_way(l, true), 0, "{}", s.a.issues());
    assert_eq!(s.a.set_station_upgrade(&[s.first], crate::track::upgrades::TERMINAL, true), 0, "{}", s.a.issues());
    set_end(&mut s.a, l);
    let own = s.a.w.net.line_runs(l)[0].last().unwrap().place.unwrap() as u32;
    let &(side, other, _) = signs_at(&s.a, l, s.first).iter().find(|x| x.1 != own).expect("a sign on the other platform");
    assert_eq!(s.a.platform_stop(l, s.first, side, other), 0, "{}", s.a.issues());
    s.a.w.settle_owed();
    assert_eq!(s.a.w.svc.lines[l as usize].ends[0].places(), 2);
}

/// With automatic crossovers off a click pays only for crossovers at the station it is on, leaves other platforms that
/// already had no way in alone, and taking a platform off takes the planned crossovers it needed, in one undo step.
fn clicks_with_automatic_crossovers_off() {
    let scene = || {
        let mut a = api();
        a.set_cash(1e9);
        assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(4000.0, 0.0)), &[], 4, false), 0, "{}", a.issues());
        let e = piece(&a, node_near(&a, 0.0, 0.0), node_near(&a, 4000.0, 0.0));
        let t = anchor_on_every_track(&mut a, e, 3800.0);
        let w = anchor_on_every_track(&mut a, e, 200.0);
        let l = line(&mut a, &[w, t]);
        (a, l, w, t)
    };
    let terminals = |a: &mut TrackApi, at: &[u32]| {
        assert_eq!(a.set_station_upgrade(at, crate::track::upgrades::TERMINAL, true), 0, "{}", a.issues());
    };
    let own = |a: &TrackApi, l: u32| a.w.net.line_runs(l)[0].last().unwrap().place.unwrap();
    let far = |a: &TrackApi, l: u32, t: u32| a.w.net.station_places(t).into_iter().max_by_key(|&p| p.abs_diff(own(a, l))).unwrap();
    let planned = |a: &TrackApi| (0..a.w.net.edge_count() as u32).filter(|&e| a.w.net.is_crossover_single(e)).count();

    let (mut a, l, w, t) = scene();
    auto_off(&mut a);
    terminals(&mut a, &[w, t]);
    let p = far(&a, l, t) as u32;
    assert_eq!(a.platform_stop(l, t, 0, p), 1);
    let at_w = a.resolved_offer().unwrap().previews.iter().flatten().filter(|p| p.x < 2000.0).count();
    assert_eq!(at_w, 0, "nothing offered at the other end");

    let (mut a, l, _, t) = scene();
    terminals(&mut a, &[t]);
    set_end(&mut a, l);
    let before = planned(&a);
    let p = far(&a, l, t) as u32;
    assert_eq!(a.platform_stop(l, t, 0, p), 0, "{}", a.issues());
    let with = planned(&a);
    assert!(with > before, "premise: the click planned crossovers");
    auto_off(&mut a);
    assert_eq!(a.platform_stop(l, t, 0, p), 0, "{}", a.issues());
    assert!(planned(&a) <= before, "{} left of {with}, {before} before", planned(&a));
    assert_eq!(a.undo(), 0);
    assert_eq!(planned(&a), with);

    let (mut a, l, _, t) = scene();
    terminals(&mut a, &[t]);
    auto_off(&mut a);
    let own = own(&a, l);
    let list = |a: &mut TrackApi, keys: u16| {
        let d = with_end(a, l, |s| s.lit = keys);
        a.w.net.line_circuit[l as usize] = d.circuit;
        a.w.reload();
    };
    list(&mut a, 0b1111);
    let works: Vec<u8> = a.w.svc.lines[l as usize].ends[0].alts.iter().map(|x| x.key).collect();
    let dead = (0..4).find(|p| *p != own && !works.contains(p)).expect("premise: a platform with no way in or out");
    list(&mut a, 1 << own | 1 << dead);
    assert_eq!(a.platform_stop(l, t, 0, works[0] as u32), 0, "{}", a.issues());
    a.w.settle_owed();
    assert_eq!((lit_at(&a, l, t).len(), a.w.svc.lines[l as usize].ends[0].places()), (3, 2));
}

/// At a dead end with a track in and one out, a line ending there has a circle on both platforms, and another line none.
fn a_double_s_dead_end_shows_both_platforms() {
    let mut world = crate::track::tests::world();
    let [w, t] = [0.0, 3000.0].map(|x| crate::track::tests::node(&mut world, x, 0.0, 0));
    crate::track::tests::edge(&mut world, w, t, &[], 0).unwrap();
    for n in [w, t] {
        crate::track::tests::station(&mut world, n, 200);
    }
    let mut a = api();
    a.w = world;
    a.set_cash(1e9);
    assert_eq!(a.w.net.port_count(t), 1);
    assert_eq!(a.set_station_upgrade(&[t], crate::track::upgrades::TERMINAL, true), 0, "{}", a.issues());
    let l = line(&mut a, &[w, t]);
    set_end(&mut a, l);
    let circles = |a: &TrackApi| a.line_platforms(l).chunks_exact(7).filter(|p| p[0] as u32 == t).map(|p| (p[1] as u32, p[4] as u32, p[3] == 1.0)).collect::<Vec<_>>();
    let shown = circles(&a);
    assert_eq!((shown.len(), shown.iter().filter(|p| p.2).count()), (2, 1), "{shown:?}");
    let off = shown.iter().find(|p| !p.2).unwrap();
    assert_eq!(a.platform_stop(l, t, off.0, off.1), 0, "{}", a.issues());
    assert!(circles(&a).iter().all(|p| p.2));
}

/// A waypoint on the track along y = 0 that run `r` of line `l` uses at `x`.
#[track_caller]
fn add_via_on(a: &mut TrackApi, l: u32, r: usize, x: f64) {
    use crate::track::net::{path_edge, path_key};
    let net = &a.w.net;
    let e = scenes::piece_near(a, x, 0.0);
    let key = path_key(*a.w.net.stored_paths(l)[r].iter().find(|&&p| path_edge(p) == e).unwrap());
    let slot = net.edge_recs[e as usize].slot_of(key).unwrap() as u32;
    let at = net.project(e, x, 0.0).0 / net.edge_len[e as usize];
    assert_eq!(a.add_line_via(l, e, slot, at), 0, "{}", a.issues());
}

/// Where trains turn past the station, a list the game gave its end lights only the platform they stop at, and a click on another
/// turns them there.
fn an_end_turned_past_keeps_its_other_platforms() {
    let mut a = api();
    a.set_cash(1e9);
    auto_off(&mut a);
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(3000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    let e = piece(&a, node_near(&a, 0.0, 0.0), node_near(&a, 3000.0, 0.0));
    let [w, t] = [200.0, 2500.0].map(|x| anchor_on_every_track(&mut a, e, x));
    assert_eq!(a.set_station_upgrade(&[t], crate::track::upgrades::TERMINAL, true), 0, "{}", a.issues());
    for (from, to, slots) in [(400.0, 500.0, [0, 1]), (520.0, 620.0, [1, 0]), (2700.0, 2780.0, [0, 1]), (2790.0, 2870.0, [1, 0])] {
        let track = scenes::piece_near(&a, from, 0.0);
        let [s0, s1] = [from, to].map(|x| a.w.net.project(track, x, 0.0).0);
        let plan = a.plan_crossover(track, [s0.min(s1), s0.max(s1)], slots, 3, true, Fit::Normal).expect("a crossover");
        assert_eq!(a.commit(Op::Batch(plan.ops), EditMode::free(false)), 0, "{}", a.issues());
    }
    let l = line(&mut a, &[w, t]);
    assert_eq!(lit_at(&a, l, t).len(), 1, "a new end there gets no second platform");
    a.w.net.auto_crossovers = true;
    assert_eq!(a.second_platforms(&[t]).len(), 0, "nor does one whose station gets a Terminal");
    a.w.net.auto_crossovers = false;
    a.w.net.line_circuit[l as usize] = with_end(&a, l, |s| s.lit = 0b11).circuit;
    a.w.reload();
    let end = *a.w.net.line_runs(l)[0].last().unwrap();
    let net = &a.w.net;
    assert!(!net.turns_back(*net.line_path(l).last().unwrap(), net.back_path(l).unwrap()[0]), "premise: trains turn past the station");
    let other = (0..2).find(|&p| Some(p) != end.place).unwrap();
    assert_eq!(lit_at(&a, l, t).len(), 1);
    // T-8169: another line's map shows it leaving the platform its way runs through only the way it came
    let before = a.save();
    let through = line(&mut a, &[w, t]);
    let on: std::collections::BTreeSet<_> = a.line_platform_users(through).chunks(4).filter(|u| (u[0], u[3]) == (t as f64, l as f64)).map(|u| (u[1] as u8, u[2] as u8)).collect();
    let own = end.place.unwrap();
    assert_eq!(on, [(end.side, own), (end.side, other as u8), (1 - end.side, other as u8)].into());
    a.load(&before);
    // Where the list would be the player's, the end keeps its platform without it, and the line its way, after an edit too:
    // with Exact stops turned on, and in a save from before a player's list turned trains.
    let ways = a.w.net.stored_paths(l).map(|p| p.to_vec());
    let runs_on = |a: &mut TrackApi, what: &str| {
        a.w.settle_owed();
        let stop = *a.w.net.line_runs(l)[0].last().unwrap();
        assert!(stop.is_pinned() && (stop.side, stop.place, stop.lit) == (end.side, end.place, 0) && !a.line_broken(l), "{what}: {stop:?}");
        assert_eq!(a.w.net.stored_paths(l).map(|p| p.to_vec()), ways, "{what}");
        add_via_on(a, l, 0, 1500.0);
        a.w.settle_owed();
        let [out, back] = a.w.net.stored_paths(l);
        assert!(!a.line_broken(l) && !a.w.net.turns_back(*out.last().unwrap(), back[0]), "{what}, after an edit: {}", a.issues());
    };
    a.w.net.line_circuit[l as usize] = with_end(&a, l, |s| s.pin = crate::track::runs::Pin::Pinned).circuit;
    assert!(a.w.net.line_runs(l)[0].last().unwrap().turns_here(), "premise");
    let old = a.save();
    let mut b = api();
    auto_off(&mut b);
    assert!(b.load(&old));
    b.set_cash(1e9);
    runs_on(&mut b, "an older save");
    a.load(&before);
    assert_eq!(a.set_line_exact(l, true), 0, "{}", a.issues());
    runs_on(&mut a, "Exact stops on");
    a.load(&before);
    // (trains reach the other platform over the crossovers by the first station)
    assert_eq!(a.platform_stop(l, t, end.side as u32, other as u32), 0, "{}", a.issues());
    let left = a.w.net.line_runs(l)[0].last().map(|s| (s.node, s.place));
    assert_eq!(left, Some((t, Some(other as u8))));
}

/// A platform taken off asks what crossovers a line keeps, and the ways at its end, only of lines near them.
fn a_click_asks_only_lines_near_its_crossovers() {
    let mut a = api();
    a.set_cash(1e9);
    // (a network of a few map squares has every line near)
    assert_eq!(a.add_route(&ends(free(0.0, 12000.0), free(40000.0, 12000.0)), &[], 2, false), 0, "{}", a.issues());
    let lines = [0.0, 1500.0, 6000.0].map(|y| {
        assert_eq!(a.add_route(&ends(free(0.0, y), free(3000.0, y)), &[], 4, false), 0, "{}", a.issues());
        let e = piece(&a, node_near(&a, 0.0, y), node_near(&a, 3000.0, y));
        let [t, w] = [2800.0, 200.0].map(|m| anchor_on_every_track(&mut a, e, m));
        let l = line(&mut a, &[w, t]);
        assert_eq!(a.set_station_upgrade(&[t], crate::track::upgrades::TERMINAL, true), 0, "{}", a.issues());
        let own = a.w.net.line_runs(l)[0].last().unwrap().place.unwrap();
        let far = a.w.net.station_places(t).into_iter().max_by_key(|&p| p.abs_diff(own)).unwrap() as u32;
        if !a.w.net.line_runs(l)[0].last().unwrap().lights(far as u8) {
            assert_eq!(a.platform_stop(l, t, 0, far), 0, "{}", a.issues());
        }
        (l, t, far)
    });
    let [(l, t, far), (beside, ends_beside, _), (away, ..)] = lines;
    let asked = || crate::track::net::WAYS_ASKED.take();
    let lines_asked = || crate::track::net::LINES_ASKED.take();
    asked();
    lines_asked();
    assert_eq!(a.can_platform_stop(l, t, 0, far), super::platforms::PlatReach::Ok);
    let at = asked();
    assert!(at.contains(&t) && !at.contains(&ends_beside), "{at:?}");
    let of = lines_asked();
    assert!([l, beside].iter().all(|x| of.contains(x)) && !of.contains(&away), "{of:?}");
}

/// An end open to any platform in an old save turned trains on one where there is no Terminal, a tram stop too.
fn old_lists_need_a_terminal() {
    let mut a = api();
    a.set_route_kind(3);
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(2000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    let stops = [300.0, 1700.0].map(|x| {
        let e = scenes::piece_near(&a, x, 0.0);
        assert_eq!(a.add_station(2, e, x, 0.0, 40, "S".into()), 0, "{}", a.issues());
        node_near(&a, x, 0.0)
    });
    assert!(a.w.net.tram_stop(stops[1]));
    let l = line(&mut a, &stops);
    assert_eq!(a.set_line_exact(l, true), 0, "{}", a.issues());
    a.w.settle_owed();
    let d = with_end(&a, l, |s| s.light(0b11));
    a.w.net.line_circuit[l as usize] = d.circuit;
    assert!(a.w.net.line_runs(l)[0].last().unwrap().lit != 0, "premise: a list");
    let mut b = api();
    b.set_load_level(crate::track::save::LIT_LEVEL - 1);
    assert!(b.load(&a.save()));
    assert!(b.w.net.line_runs(l).iter().flatten().all(|s| s.lit == 0));
}

/// A station whose platforms name no track holds no list: its Terminal turns trains on the pair, after a load too.
fn platforms_by_axis_keep_the_pair() {
    let mut a = api();
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(3000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    let (w, t) = (node_near(&a, 0.0, 0.0), node_near(&a, 3000.0, 0.0));
    for (x, y) in [(6000.0, 0.0), (5000.0, 1500.0)] {
        assert_eq!(a.add_route(&ends(at_node(&a, t), free(x, y)), &[], 2, false), 0, "{}", a.issues());
    }
    let main = piece(&a, w, t);
    TrackApi::lay_test_turnback(&mut a.w, main, false);
    let w = station(&mut a, w);
    let st = StationData { upgrades: crate::track::upgrades::TERMINAL, ..crate::track::tests::old_station(120, "T", false, 0) };
    crate::track::tests::set_old_station(&mut a.w, t, st);
    assert!(!a.w.net.by_track(t));
    let l = line(&mut a, &[w, t]);
    a.w.settle_owed();
    let places = |a: &TrackApi| a.w.svc.lines[l as usize].ends[0].places();
    assert_eq!(places(&a), 2, "{:?}", a.w.svc.lines[l as usize].ends);
    let mut b = api();
    b.set_load_level(crate::track::save::LIT_LEVEL - 1);
    assert!(b.load(&a.save()));
    b.w.settle_owed();
    assert!(!b.w.net.by_track(t));
    assert_eq!(places(&b), 2);
}

/// A save from before the lists held an end open to any platform (`LRS1` flag 32) or, on a normal line, nothing. Its ends
/// get the platforms trains used, on the same route, a picked one stays alone, and a line without a route gets all.
fn older_saves_keep_the_platforms_ends_used() {
    use crate::track::save::LIT_LEVEL;
    let old = |a: &TrackApi, level: u32| {
        let mut b = api();
        b.set_load_level(level);
        assert!(b.load(&a.save()));
        b.w.settle_owed();
        b
    };
    let look = |a: &TrackApi, l: u32| (a.w.net.line_runs(l).clone(), a.w.net.stored_paths(l).map(|p| p.to_vec()), a.w.net.line_trains[l as usize], a.w.net.line_tph[l as usize], a.w.svc.lines[l as usize].ends.clone());

    let scenes::DoubleLine { mut a, line: l, main, .. } = scenes::double_line();
    a.w.settle_owed();
    let ends = look(&a, l);
    assert!(ends.4.iter().all(|e| e.places() == 2));
    let bare = |a: &mut TrackApi| {
        a.w.net.each_line_stop(l, |s| s.lit = 0);
        a.w.settle_owed();
    };
    bare(&mut a);
    let mut b = old(&a, LIT_LEVEL - 1);
    assert_eq!(look(&b, l), ends, "normal stops, nothing saved");
    assert_eq!(look(&old(&b, LIT_LEVEL), l), ends, "saved again as today's");
    assert_eq!(b.set_line_exact(l, true), 0, "{}", b.issues());
    assert_eq!(b.undo(), 0, "{}", b.issues());
    b.w.settle_owed();
    assert_eq!(look(&b, l), ends, "an edit after the load, undone");
    assert!(look(&old(&a, LIT_LEVEL), l).0.iter().flatten().all(|s| s.lit == 0), "a save of today keeps what the player chose");
    a.w.net.each_line_stop(l, |s| s.lit = 0);
    let mut t = scenes::double_line().a;
    assert_eq!(t.set_line_exact(l, true), 0, "{}", t.issues());
    t.w.settle_owed();
    assert_eq!(look(&old(&t, LIT_LEVEL - 1), l), look(&t, l), "exact stops, open ends");
    set_end(&mut t, l);
    // (a save that old holds no list of one)
    t.w.net.each_line_stop(l, |s| if s.picked() { s.lit = 0 });
    t.w.settle_owed();
    let picked = look(&t, l);
    assert_eq!(picked.0.each_ref().map(|r| r.last().unwrap().lit != 0), [false, true]);
    assert_eq!(look(&old(&t, LIT_LEVEL - 1), l), picked, "a picked end stays");

    assert_eq!(a.delete_edge(main), 0, "{}", a.issues());
    assert!(a.line_broken(l));
    let b = old(&a, LIT_LEVEL - 1);
    assert!(b.line_broken(l));
    for run in b.w.net.line_runs(l) {
        let end = run.last().unwrap();
        assert_eq!(end.lit.count_ones() as usize, b.w.net.station_places(end.node).len(), "{end:?}");
    }
}

/// A list no train has a way to goes from an automatic end, which runs to another platform; one the player set holds.
fn a_list_without_a_route() {
    let scenes::DoubleLine { mut a, line: l, .. } = scenes::double_line();
    let gone = |a: &TrackApi| {
        let mut d = a.w.net.line_data(l).unwrap();
        let last = d.circuit.runs()[0].len() - 1;
        d.circuit.change_stop(0, last, |s| {
            s.put(s.node, crate::track::runs::EXACT_ONLY, None);
            s.light(0b11 << 12);
        });
        d
    };
    let d = gone(&a);
    crate::track::tests::edit_line(&mut a.w, l, d).unwrap();
    assert!(!a.line_broken(l));
    let end = *a.w.net.line_runs(l)[0].last().unwrap();
    assert!(end.lit == 0 && end.place.is_some(), "{end:?}");

    let routes = |a: &TrackApi| {
        let input = crate::track::net::CycleInput::of(&a.w.net, l, &gone(a), crate::track::net::View::Planned).unwrap();
        a.w.net.route_cycle(&input.runs()).is_some()
    };
    assert!(routes(&a));
    assert_eq!(a.set_line_exact(l, true), 0, "{}", a.issues());
    assert!(!routes(&a), "no way to the platforms the player set");
}

/// E30: without a Terminal trains turn on one platform, so taking one off takes the lists there off, in the same edit.
fn a_sold_terminal_takes_the_lists_off() {
    use crate::track::upgrades::TERMINAL;
    let mut a = api();
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(3000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    let stops = [0.0, 3000.0].map(|x| {
        let n = node_near(&a, x, 0.0);
        tool_station(&mut a, n, 120, "S")
    });
    let l = line(&mut a, &stops);
    assert_eq!(a.set_station_upgrade(&stops, TERMINAL, true), 0, "{}", a.issues());
    crate::track::wasm::test_util::light_all_ends(&mut a);
    let was = a.w.net.line_runs(l).clone();
    let lit = |a: &TrackApi| a.w.net.line_runs(l).each_ref().map(|r| r.last().unwrap().lit != 0);
    assert_eq!(lit(&a), [true; 2]);
    // T-8169: another line's map shows this one on every platform it turns back on, in both directions, Exact stops or not
    let before = a.save();
    let other = line(&mut a, &stops);
    for exact in [false, true] {
        assert_eq!(a.set_line_exact(other, exact), u32::from(!exact), "{}", a.issues());
        let on: std::collections::BTreeSet<_> = a.line_platform_users(other).chunks(4).filter(|u| u[3] == l as f64).map(|u| [u[0], u[1], u[2]].map(|x| x as u32)).collect();
        for end in was.each_ref().map(|r| *r.last().unwrap()) {
            let turns = (0..16).filter(|p| end.lit >> p & 1 != 0).flat_map(|p| [0, 1].map(|side| [end.node, side, p])).collect::<Vec<_>>();
            assert!(turns.len() == 4 && turns.iter().all(|x| on.contains(x)), "exact {exact}: {turns:?} not in {on:?}");
        }
    }
    a.load(&before);
    assert_eq!(a.set_station_upgrade(&stops[1..], TERMINAL, false), 0, "{}", a.issues());
    assert_eq!(lit(&a), [false, true]);
    assert_eq!(a.w.net.line_runs(l)[0].last().unwrap().place, was[0].last().unwrap().place);
    assert_eq!(a.undo(), 0, "{}", a.issues());
    assert_eq!(*a.w.net.line_runs(l), was);
}

#[test]
fn t6543_exact_end_uses_all_turning_room() {
    let scenes::DoubleLine { mut a, line: l, east, mid, .. } = scenes::double_line();
    assert_eq!(a.set_line_exact(l, true), 0);
    assert_eq!(lit_at(&a, l, east).len(), 2, "both after the switch, neither was clicked off");
    set_end(&mut a, l);
    let [(side, own)] = lit_at(&a, l, east)[..] else { panic!("one lit") };
    let other = 1 - own;
    let both = |a: &mut TrackApi| {
        a.w.settle_owed();
        assert_eq!(lit_at(a, l, east).len(), 2);
        for place in [own, other] {
            assert!(a.line_platform_visits(l).chunks_exact(5).any(|p| p[..3] == [east as f64, side as f64, place as f64]));
        }
        assert_eq!(a.w.svc.lines[l as usize].end_places(&a.w.net, l as usize)[0], 2);
    };
    assert_eq!(a.platform_stop(l, east, side, other), 0, "{}", a.issues());
    both(&mut a);
    assert_eq!(a.take_stop(l, a.w.net.line_stops(l)[1]), 0, "{}", a.issues());
    assert!(!a.w.net.line_stops(l).contains(&mid));
    both(&mut a);
    assert_eq!(a.undo(), 0);
    both(&mut a);
    assert_eq!(a.redo(), 0);
    both(&mut a);
    let mut b = api();
    assert!(b.load(&a.save()));
    both(&mut b);
    let p = b.w.net.line_runs(l)[0].last().unwrap().place.unwrap() as u32;
    assert_eq!(b.platform_stop(l, east, side, p), 0, "{}", b.issues());
    b.w.settle_owed();
    assert_eq!(lit_at(&b, l, east), [(side, 1 - p)]);
    assert_eq!(b.w.svc.lines[l as usize].end_places(&b.w.net, l as usize)[0], 1);
    // (only the platform on the track trains arrive on has a way on past the station)
    let past = [0, 1].map(the_last_sign_holds_trains);
    assert_eq!(past.iter().filter(|&&p| p).count(), 1, "only a sign keeps trains from turning past East: {past:?}");
    an_arrow_with_a_station_farther_on();
}

/// T-8583: the arrow sends trains past a Terminal with another station at the end of the track. The click plans one crossover
/// close behind the Terminal, and one undo takes it and its price back.
fn an_arrow_with_a_station_farther_on() {
    let scenes::Straight { mut a, stations } = scenes::straight(2, 7000.0, &[(1000.0, "West"), (5000.0, "East"), (6930.0, "Far")]);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let (l, east) = (line(&mut a, &stations[..2]), stations[1]);
    assert_eq!(a.set_station_upgrade(&[east], crate::track::upgrades::TERMINAL, true), 0, "{}", a.issues());
    a.w.settle_owed();
    let xos = |a: &TrackApi| (0..a.w.net.edge_count() as u32).filter(|&e| a.w.net.edge_ok(e) && a.w.net.is_crossover_single(e)).collect::<Vec<_>>();
    let look = |a: &TrackApi| (xos(a), a.blueprint_cost(), a.w.net.stored_paths(l).map(|p| p.to_vec()), lit_at(a, l, east));
    let was = look(&a);
    let back = 1 - was.3[0].0;
    let arrow = a.w.net.side_places(east, back as u8)[0] as u32;
    assert_eq!(a.platform_reach_at(l, east, back as u8, arrow, false)[2], 1.0, "the hover offers it");
    assert_eq!(a.platform_stop(l, east, back, arrow), 0, "{}", a.issues());
    a.w.settle_owed();
    assert!(runs(&a, l) && lit_at(&a, l, east) == [(back, arrow)]);
    let now = look(&a);
    let past: Vec<f64> = now.0.iter().map(|&x| a.crossover_spot(x)[0]).filter(|&x| x > 5000.0).collect();
    assert!(matches!(past[..], [x] if x < 5510.0), "{past:?}");
    assert_eq!(a.undo(), 0);
    a.w.settle_owed();
    assert_eq!(look(&a), was);
}

/// With one turn back sign left of the two, trains turn back at that platform and never past the station, where they could,
/// after any later edit. Without the crossover they need for it, the line stops. Whether it would then run without the sign.
fn the_last_sign_holds_trains(left: usize) -> bool {
    let scenes::DoubleLine { mut a, line: l, east, mid, .. } = scenes::double_line();
    lay_tail_crossover(&mut a);
    let lit = lit_at(&a, l, east);
    let (sign, (side, off)) = (lit[left], lit[1 - left]);
    assert_eq!(a.platform_stop(l, east, side, off), 0, "{}", a.issues());
    let turns = |a: &mut TrackApi, l: u32, after: &str| {
        a.w.settle_owed();
        let [out, back] = a.w.net.stored_paths(l);
        assert!(!a.line_broken(l) && a.w.net.turns_back(*out.last().unwrap(), back[0]), "{sign:?} after {after}: {}", a.issues());
        assert_eq!(lit_at(a, l, east), [sign], "after {after}");
        assert_eq!(signs_at(a, l, east).len(), 2, "after {after}");
    };
    turns(&mut a, l, "the click");
    assert_eq!(a.take_stop(l, mid), 0, "{}", a.issues());
    turns(&mut a, l, "a stop off");
    assert_eq!(a.toggle_stop(l, mid), 0, "{}", a.issues());
    turns(&mut a, l, "a stop on");
    let mut b = api();
    assert!(b.load(&a.save()));
    turns(&mut b, l, "save and open");
    assert_eq!(a.set_line_exact(l, true), 0, "{}", a.issues());
    turns(&mut a, l, "Exact stops on");
    assert_eq!(a.undo(), 0);

    // A waypoint between East and the next stop on the way back.
    add_via_on(&mut a, l, 1, 2000.0);
    assert_eq!(a.w.net.line_vias(l).iter().map(|v| v.hop).collect::<Vec<_>>(), [(east, mid)], "premise: right after East");
    turns(&mut a, l, "a waypoint");
    let v = a.line_vias(l);
    assert_eq!(a.undo(), 0);
    let row = place_of(&a, l, 0, a.w.net.line_runs(l)[0].len() as u32 - 1);
    assert_eq!(a.put_via(l, v[0] as u32, v[1] as u32, v[2], None, Some(row), false), 0, "{}", a.issues());
    turns(&mut a, l, "a waypoint by the row after East");
    assert_eq!(a.undo(), 0);

    auto_off(&mut a);
    let near = |a: &TrackApi| a.w.net.line_crossovers(l).into_iter().find(|&x| (2000.0..2700.0).contains(&a.w.net.node_x[a.w.net.edge_a[x as usize] as usize]));
    let mut gone = vec![];
    while let Some(x) = near(&a) {
        gone.push([a.w.net.edge_a[x as usize], a.w.net.edge_b[x as usize]].map(|n| a.w.net.node_x[n as usize]));
        assert_eq!(a.delete_edge(x), 0, "{}", a.issues());
    }
    a.w.settle_owed();
    assert!(a.line_broken(l), "{sign:?}: {:?}", a.w.net.line_runs(l));
    let routes = |keep: bool| {
        let mut d = with_end(&a, l, |s| if !keep { s.lit = 0 });
        crate::track::net::CycleInput::on_track(&a.w.net, l, &mut d, crate::track::net::View::Planned)
    };
    assert!(!routes(true), "{sign:?}");
    let without = routes(false);
    // (the other platform can't be reached at all without a crossover)
    let fault = a.route_faults(&[l], &[u32::MAX]);
    let [turn, no_route] = [3.0, 6.0];
    assert_eq!(fault[1], if without { turn } else { no_route }, "{sign:?}: {fault:?}");
    if without {
        assert_eq!(fault[3], east as f64, "{fault:?}");
    }
    let [[p, q]] = gone[..] else { panic!("one crossover: {gone:?}") };
    // (drawn again off the track trains arrive on, or onto it from the other, which they leave by)
    let arrive = if a.w.net.right_hand { -2.0 } else { 2.0 };
    let from = if without { -arrive } else { arrive };
    crate::track::wasm::test_util::draw_xo(&mut a, p.min(q), from, p.max(q), -from);
    turns(&mut a, l, "the crossover put back");
    without
}

/// T-7908 (R48): a line whose trains fill two platforms at its ends keeps them all when it is switched to exact stops and
/// back, and an end the player set a platform at stays there.
#[test]
fn t7908_a_switch_leaves_ends_open() {
    use crate::track::runs::Pin;
    let scenes::DoubleLine { mut a, line: l, .. } = scenes::double_line();
    let runs = |a: &mut TrackApi| {
        a.w.settle_owed();
        let svc = &a.w.svc.lines[l as usize];
        (a.w.net.trains_of(l as usize), a.w.net.line_tph[l as usize], svc.end_places(&a.w.net, l as usize))
    };
    assert_eq!(a.set_line_row_trains(l, vec![40; 3]), 0, "{}", a.issues());
    let before = runs(&mut a);
    assert!(before.1[0] > 15.5, "premise: more trains than one platform turns: {before:?}");
    for on in [true, false, true] {
        assert_eq!(a.set_line_exact(l, on), 0, "{}", a.issues());
        assert_eq!(runs(&mut a), before, "exact {on}");
    }
    assert_eq!(a.take_place(l, place_of(&a, l, 0, 1)), 0, "{}", a.issues());
    assert!(a.w.net.line_runs(l).iter().all(|r| r.last().unwrap().lit != 0), "a click elsewhere leaves the ends open");

    let scenes::DoubleLine { mut a, line: l, .. } = scenes::double_line();
    set_end(&mut a, l);
    assert_eq!(a.set_line_exact(l, true), 0, "{}", a.issues());
    let ends = a.w.net.line_runs(l).each_ref().map(|r| (r.last().unwrap().pin, r.last().unwrap().lit.count_ones() > 1));
    assert_eq!(ends, [(Pin::Pinned, false), (Pin::Pinned, true)]);
}

#[test]
fn t6543_normal_end_clears_pick_then_removes() {
    let scenes::DoubleLine { mut a, line: l, east, .. } = scenes::double_line();
    let lit = lit_at(&a, l, east);
    let [(side, _), (_, other)] = lit[..] else { panic!("{lit:?}") };
    let simple = |a: &TrackApi| super::platforms::routes_simply(&a.w.net.line_data(l).unwrap());
    assert!(simple(&a));
    assert_eq!(a.platform_stop(l, east, side, other), 0);
    assert_eq!(lit_at(&a, l, east), lit[..1]);
    assert!(!simple(&a), "a click is the player's choice");
    assert_eq!(a.platform_stop(l, east, side, other), 0);
    assert_eq!(lit_at(&a, l, east), lit);
    for (side, place) in lit {
        assert_eq!(a.platform_stop(l, east, side, place), 0);
    }
    assert!(!a.w.net.line_stops(l).contains(&east));
}

#[test]
fn t6543_only_turning_ends_with_extra_room() {
    let scenes::DoubleRing { mut a, st_a: w, st_b: b, st_c: c, st_d: d } = scenes::double_ring();
    let l = line(&mut a, &[w, b, c]);
    let ends = |a: &TrackApi| [w, b, d].map(|n| !signs_at(a, l, n).is_empty());
    assert_eq!(ends(&a), [false; 3]);
    let end = a.w.net.line_runs(l)[1].last().unwrap();
    let side = end.side as u32;
    let [first, other] = a.w.net.station_places(w)[..] else { panic!("both") };
    let next = if end.place == Some(first) { other } else { first } as u32;
    let click = |a: &mut TrackApi, side: u32| {
        assert_eq!(a.platform_stop(l, w, side, next), 0, "{}", a.issues());
        a.settle_owed();
        lit_at(a, l, w).len()
    };
    assert_eq!(click(&mut a, 1 - side), 1, "without a Terminal the stop moves");
    assert_eq!(a.undo(), 0);
    assert_eq!(a.set_station_upgrade(&[w, b, d], crate::track::upgrades::TERMINAL, true), 0);
    assert_eq!(ends(&a), [true, false, false]);
    assert_eq!(click(&mut a, side), 1, "buying one lit both, and the click takes one off");
    assert_eq!(click(&mut a, side), 2, "with one the click adds");
    assert_eq!(a.undo(), 0);
    assert_eq!(a.undo(), 0);
    assert_eq!(ends(&a), [true, false, false]);
    assert_eq!(a.set_stops(l, &[w, b, c, d, w]), 0);
    a.settle_owed();
    assert_eq!(a.line_loop(l), 1);
    assert_eq!(ends(&a), [false; 3]);
}

/// A crossover on `double_line`'s track past East, where trains can turn beyond the station.
fn lay_tail_crossover(a: &mut TrackApi) {
    let tail = (0..a.w.net.edge_count() as u32)
        .filter(|&e| a.w.net.edge_ok(e) && a.w.net.edge_tracks[e as usize] == 2)
        .min_by(|&p, &q| a.w.net.project(p, 2900.0, 0.0).1.total_cmp(&a.w.net.project(q, 2900.0, 0.0).1))
        .unwrap();
    let s0 = a.w.net.project(tail, 2790.0, 0.0).0;
    let s1 = a.w.net.project(tail, 2890.0, 0.0).0;
    let (lo, hi) = (s0.min(s1), s0.max(s1));
    let slots = if a.w.net.right_hand { [0, 1] } else { [1, 0] };
    let plan = a.plan_crossover(tail, [lo, hi], slots, 3, true, Fit::Normal).expect("east tail crossover");
    assert_eq!(a.commit(Op::Batch(plan.ops), EditMode::free(false)), 0, "{}", a.issues());
}

#[test]
fn t6902_any_end_turns_from_the_quicker_side() {
    let scenes::DoubleLine { mut a, line: l, east, .. } = scenes::double_line();
    lay_tail_crossover(&mut a);
    assert_eq!(a.set_line_exact(l, true), 0, "{}", a.issues());
    set_end(&mut a, l);
    let old = *a.w.net.line_runs(l)[0].last().unwrap();
    let side1_place = a.w.net.side_places(east, 1)[0];
    assert_eq!(a.platform_stop(l, east, 1, side1_place as u32), 0, "{}", a.issues());
    assert_eq!(a.platform_stop(l, east, old.side as u32, old.place.unwrap() as u32), 0, "{}", a.issues());
    a.w.settle_owed();
    assert_eq!(a.w.net.line_runs(l)[0].last().unwrap().side, 1);
    let pinned_rt = a.w.svc.lines[l as usize].round_trip[0];
    assert_eq!(lit_at(&a, l, east), [(1, side1_place as u32)]);
    assert!(signs_at(&a, l, east).is_empty(), "trains turn past the station");

    let mut d = with_end(&a, l, |s| s.light(0b11));
    assert!(crate::track::net::CycleInput::on_track(&a.w.net, l, &mut d, crate::track::net::View::Planned));
    assert_eq!(a.run(Op::Line { id: l, data: Some(d) }), 0, "{}", a.issues());
    let check = |a: &mut TrackApi| {
        a.w.settle_owed();
        assert_eq!(a.w.net.line_runs(l)[0].last().unwrap().side, 0);
        assert_eq!(a.w.net.line_runs(l)[1][0].side, 0);
        assert_eq!(lit_at(a, l, east), [(0, 0), (0, 1)]);
        assert_eq!(a.w.svc.lines[l as usize].end_places(&a.w.net, l as usize)[0], 2);
        let rt = a.w.svc.lines[l as usize].round_trip[0];
        assert!(rt < pinned_rt, "expected quicker round trip: {rt} < {pinned_rt}");
    };
    check(&mut a);

    let mut b = api();
    assert!(b.load(&a.save()));
    check(&mut b);

    for place in [0, 1] {
        assert_eq!(b.platform_stop(l, east, 0, place), 0, "{}", b.issues());
    }
    assert!(!b.w.net.line_stops(l).contains(&east));
    an_arrow_stands_beside_the_signs();
}

/// `double_line` with track to turn on past East, its Terminal: the line, East, the signs there and the arrow of trains
/// coming back, each a side and a platform.
fn terminal_with_track_past() -> (TrackApi, u32, u32, Vec<(u32, u32)>, (u32, u32)) {
    let scenes::DoubleLine { mut a, line: l, east, .. } = scenes::double_line();
    lay_tail_crossover(&mut a);
    a.w.settle_owed();
    let signs = lit_at(&a, l, east);
    assert_eq!((signs.len(), signs_at(&a, l, east).len()), (2, 2), "premise: trains turn back on both");
    let back = 1 - signs[0].0;
    let arrow = (back, a.w.net.side_places(east, back as u8)[0] as u32);
    (a, l, east, signs, arrow)
}

/// Line `l` runs, turning back at East or going on past it, with only the buttons `lit` lit of the two signs and the arrow.
fn stands_at_east(a: &mut TrackApi, (l, east): (u32, u32), turns: bool, lit: &[(u32, u32)], what: &str) {
    a.w.settle_owed();
    let [out, back] = a.w.net.stored_paths(l);
    assert!(runs(a, l), "{what}: {}", a.issues());
    assert_eq!(a.w.net.turns_back(*out.last().unwrap(), back[0]), turns, "{what}");
    assert_eq!(lit_at(a, l, east), lit, "{what}");
    assert_eq!((signs_at(a, l, east).len(), plat_rows(a, l, east).len()), (2, 3), "{what}: signs and arrow together");
}

fn drop_crossover_before_east(a: &mut TrackApi) {
    let near = |a: &TrackApi| {
        let net = &a.w.net;
        (0..net.edge_count() as u32).find(|&e| net.edge_ok(e) && net.is_crossover_single(e) && (2000.0..2700.0).contains(&net.node_x[net.edge_a[e as usize] as usize]))
    };
    while let Some(x) = near(a) {
        assert_eq!(a.delete_edge(x), 0, "{}", a.issues());
    }
}

/// The end of line `l` at East holds the list `keys` the game gave it, its trains go on past, and only the button `stop` they
/// stand at is lit; the signs are the other platforms', all of them where they stop on the way back.
fn passes_with_list(a: &mut TrackApi, (l, east): (u32, u32), keys: u16, stop: (u32, u32), signs: &[(u32, u32)], what: &str) {
    a.w.settle_owed();
    let [out, back] = a.w.net.stored_paths(l);
    assert!(runs(a, l) && !a.w.net.turns_back(*out.last().unwrap(), back[0]), "{what}: premise, {}", a.issues());
    let end = a.w.net.line_runs(l)[0].last().unwrap();
    assert_eq!((end.lit, end.is_pinned()), (keys, false), "{what}: premise, the game's list");
    assert_eq!((end.side as u32, end.place.map(u32::from)), (stop.0, Some(stop.1)), "{what}: premise, where it stops");
    assert_eq!(lit_at(a, l, east), [stop], "{what}");
    let want: Vec<_> = signs.iter().copied().filter(|&s| s != stop).collect();
    assert_eq!(signs_at(a, l, east).iter().map(|s| (s.0, s.1)).collect::<Vec<_>>(), want, "{what}");
    assert_eq!(plat_rows(a, l, east).len(), 3, "{what}");
}

/// A list the game gave stays on an end whose trains come to turn past the station. The router does that once the crossover
/// before East goes.
fn a_list_stays_where_trains_go_past() {
    let (mut a, l, east, signs, _) = terminal_with_track_past();
    auto_off(&mut a);
    drop_crossover_before_east(&mut a);
    a.w.settle_owed();
    let end = *a.w.net.line_runs(l)[0].last().unwrap();
    passes_with_list(&mut a, (l, east), 0b11, (end.side as u32, end.place.unwrap() as u32), &signs, "crossover deleted");
}

/// The line saved in `snap`, whose trains stop at the button `stop` and go on past East, with a list the game gave its end: of both
/// platforms and of its own alone. Each sign turns trains back on that platform, and the lit arrow takes the stop off.
fn a_list_in_passing_turns_no_trains(snap: &[u8], at: (u32, u32), stop: (u32, u32), signs: &[(u32, u32)]) {
    for keys in [0b11, 1u16 << stop.1] {
        let what = format!("list {keys:#b} at {stop:?}");
        let mut a = api();
        assert!(a.load(snap));
        a.set_cash(1e9);
        (a.w.net.auto_crossovers, a.w.net.auto_turnbacks) = (true, true);
        let d = with_end(&a, at.0, |s| {
            s.pin = crate::track::runs::Pin::Auto;
            s.light(keys);
        });
        assert_eq!(a.run(Op::Line { id: at.0, data: Some(d) }), 0, "{what}: {}", a.issues());
        passes_with_list(&mut a, at, keys, stop, signs, &what);
        for &sign in signs.iter().filter(|&&s| s != stop) {
            assert_eq!(a.platform_stop(at.0, at.1, sign.0, sign.1), 0, "{what}, {sign:?}: {}", a.issues());
            stands_at_east(&mut a, at, true, &[sign], &what);
            assert_eq!(a.undo(), 0);
            passes_with_list(&mut a, at, keys, stop, signs, &what);
        }
        assert_eq!(a.platform_stop(at.0, at.1, stop.0, stop.1), 0, "{what}: {}", a.issues());
        assert!(!a.w.net.line_stops(at.0).contains(&at.1), "{what}: the lit arrow takes the stop off");
    }
}

/// R93: at a Terminal the arrow of trains coming back from past the station stands beside the turn back signs. A click on it
/// sends them on past, and one on a sign turns them at the station again, over a new crossover where that takes one.
fn an_arrow_stands_beside_the_signs() {
    let (mut a, l, east, signs, arrow) = terminal_with_track_past();
    let at = (l, east);
    let click = |a: &mut TrackApi, (side, place): (u32, u32)| a.platform_stop(l, east, side, place);
    let hover = |a: &mut TrackApi, (side, place): (u32, u32)| {
        let h = a.platform_reach_at(l, east, side as u8, place, false);
        (h[2], h[5])
    };
    let reopened = |a: &TrackApi| {
        let mut b = api();
        assert!(b.load(&a.save()));
        b
    };
    stands_at_east(&mut a, at, true, &signs, "at first");
    assert_eq!(hover(&mut a, arrow), (1.0, 1.0), "the arrow moves the stop");
    assert_eq!(click(&mut a, arrow), 0, "{}", a.issues());
    stands_at_east(&mut a, at, false, &[arrow], "arrow clicked");
    stands_at_east(&mut reopened(&a), at, false, &[arrow], "arrow clicked, opened again");
    assert_eq!(a.undo(), 0);
    stands_at_east(&mut a, at, true, &signs, "undone");
    assert_eq!(a.redo(), 0);
    for &sign in &signs {
        assert_eq!(hover(&mut a, sign), (1.0, 0.0), "the sign turns trains back");
        assert_eq!(click(&mut a, sign), 0, "{}", a.issues());
        stands_at_east(&mut a, at, true, &[sign], "sign clicked");
        stands_at_east(&mut reopened(&a), at, true, &[sign], "sign clicked, opened again");
        assert_eq!(a.undo(), 0);
        stands_at_east(&mut a, at, false, &[arrow], "sign undone");
    }

    // Without the crossover before East either sign needs a new one.
    drop_crossover_before_east(&mut a);
    stands_at_east(&mut a, at, false, &[arrow], "no crossover before East");
    for &sign in &signs {
        auto_off(&mut a);
        let was = a.w.net.line_runs(l).clone();
        assert_ne!(click(&mut a, sign), 0);
        assert!(a.issue_text().contains("NeedCrossovers"), "{}", a.issues());
        assert_eq!(*a.w.net.line_runs(l), was);
        (a.w.net.auto_crossovers, a.w.net.auto_turnbacks) = (true, true);
        assert_eq!(click(&mut a, sign), 0, "{}", a.issues());
        stands_at_east(&mut a, at, true, &[sign], "a crossover laid with the click");
        assert_eq!(a.undo(), 0);
    }

    // Trains that stop on the way out and turn past East: that platform keeps its lit arrow, and the other has a sign.
    auto_off(&mut a);
    let terminal = |a: &mut TrackApi, on: bool| {
        assert_eq!(a.set_station_upgrade(&[east], crate::track::upgrades::TERMINAL, on), 0, "{}", a.issues());
    };
    let came = signs[0].0;
    let (stop, sign): (Vec<_>, Vec<_>) = signs.iter().partition(|s| a.w.net.side_places(east, came as u8).contains(&(s.1 as u8)));
    let (&[stop], &[sign]) = (&stop[..], &sign[..]) else { panic!("premise: one track runs in, {signs:?}") };
    terminal(&mut a, false);
    assert_eq!(click(&mut a, stop), 0, "{}", a.issues());
    terminal(&mut a, true);
    let goes_on = |a: &mut TrackApi, what: &str| {
        a.w.settle_owed();
        let [out, back] = a.w.net.stored_paths(l);
        assert!(runs(a, l) && !a.w.net.turns_back(*out.last().unwrap(), back[0]), "{what}: {}", a.issues());
        let end = a.w.net.line_runs(l)[0].last().unwrap();
        assert_eq!((end.side as u32, end.lit), (came, 0), "{what}: on the way out, with no list");
        assert_eq!(lit_at(a, l, east), [stop], "{what}");
        assert_eq!(signs_at(a, l, east).iter().map(|s| (s.0, s.1)).collect::<Vec<_>>(), [sign], "{what}");
        assert_eq!(plat_rows(a, l, east).len(), 3, "{what}: two arrows and a sign");
    };
    goes_on(&mut a, "stops on the way out");
    goes_on(&mut reopened(&a), "stops on the way out, opened again");

    assert_eq!(click(&mut a, stop), 0, "{}", a.issues());
    assert!(!a.w.net.line_stops(l).contains(&east), "the lit arrow takes the stop off");
    assert_eq!(a.undo(), 0);
    goes_on(&mut a, "stop back");
    a_list_in_passing_turns_no_trains(&a.save(), at, stop, &signs);

    let was = a.w.net.line_runs(l).clone();
    assert_ne!(click(&mut a, sign), 0);
    assert!(a.issue_text().contains("NeedCrossovers"), "{}", a.issues());
    assert_eq!(*a.w.net.line_runs(l), was);
    (a.w.net.auto_crossovers, a.w.net.auto_turnbacks) = (true, true);
    assert_eq!(click(&mut a, sign), 0, "{}", a.issues());
    stands_at_east(&mut a, at, true, &[sign], "sign clicked from the way out");
    assert_eq!(click(&mut a, stop), 0, "{}", a.issues());
    stands_at_east(&mut a, at, true, &signs, "both signs clicked");
    assert_eq!((a.undo(), a.undo()), (0, 0));
    goes_on(&mut a, "signs undone");

    assert_eq!(hover(&mut a, arrow), (1.0, 1.0), "the arrow of trains coming back moves the stop");
    assert_eq!(click(&mut a, arrow), 0, "{}", a.issues());
    stands_at_east(&mut a, at, false, &[arrow], "from the way out to the way back");
    a_list_in_passing_turns_no_trains(&a.save(), at, arrow, &signs);
    a_list_stays_where_trains_go_past();
    an_end_loop_has_its_signs_on_the_loops_side();
}

/// An end loop whose trains turn on the tail past its Terminal, each lap followed by itself: the signs are on the side they come
/// in by from the loop, whether they stop on the way out or on the way back.
fn an_end_loop_has_its_signs_on_the_loops_side() {
    for (one_way, back) in [(false, false), (false, true), (true, false)] {
        let what = format!("one lap {one_way}, stops on the way back {back}");
        // (with no crossover at First, the tail is the only place to turn)
        let mut s = scenes::teardrop_tail();
        let (a, first) = (&mut s.a, s.first);
        auto_off(a);
        let l = line(a, &[first, s.mid, s.k, s.mid, first]);
        if one_way {
            assert_eq!(a.set_line_one_way(l, true), 0, "{what}: {}", a.issues());
        }
        // (the loop is east of First)
        let from_loop = (0..2u8).find(|&side| a.w.net.side_heading(first, side).unwrap().cos() < 0.0).unwrap();
        let side = if back { 1 - from_loop } else { from_loop };
        let stop = (side as u32, a.w.net.side_places(first, side)[0] as u32);
        if lit_at(a, l, first) != [stop] {
            assert_eq!(a.platform_stop(l, first, stop.0, stop.1), 0, "{what}: {}", a.issues());
        }
        assert_eq!(a.set_station_upgrade(&[first], crate::track::upgrades::TERMINAL, true), 0, "{what}: {}", a.issues());
        a.w.settle_owed();
        let paths = a.w.net.stored_paths(l);
        assert!(runs(a, l) && a.w.net.line_balloon(l) && paths[1].is_empty() == one_way, "{what}: {}", a.issues());
        for (lap, run) in paths.iter().zip(a.w.net.line_runs(l)).filter(|(lap, _)| !lap.is_empty()) {
            assert!(!a.w.net.turns_back(*lap.last().unwrap(), lap[0]), "{what}: premise, trains go on past: {:?}", run.last());
            let end = run.last().unwrap();
            assert_eq!((end.side, end.lit), (side, 0), "{what}: premise, one platform on that side");
        }
        assert_eq!(lit_at(a, l, first), [stop], "{what}");
        let signs: Vec<_> = signs_at(a, l, first).iter().map(|s| (s.0, s.1)).collect();
        let want: Vec<_> = [0, 1].map(|p| (from_loop as u32, p)).into_iter().filter(|&p| p != stop).collect();
        assert_eq!(signs, want, "{what}");
        assert_eq!(plat_rows(a, l, first).len(), 3, "{what}: signs and arrows together");
    }
}

/// At a Terminal with too little track past it to turn on, the arrow is refused with its reason, and the hover gives the same.
fn an_arrow_without_room_to_turn_is_refused() {
    let scenes::Straight { mut a, stations } = scenes::straight(2, 6000.0, &[(600.0, "A"), (5930.0, "B")]);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let l = line(&mut a, &stations);
    assert_eq!(a.set_station_upgrade(&stations, crate::track::upgrades::TERMINAL, true), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    a.w.settle_owed();
    let east = stations[1];
    let signs = lit_at(&a, l, east);
    stands_at_east(&mut a, (l, east), true, &signs, "premise");
    let refused = |a: &mut TrackApi, l: u32, s: u32| {
        a.w.settle_owed();
        let look = |a: &TrackApi| (a.w.net.line_runs(l).clone(), a.w.net.stored_paths(l).map(|p| p.to_vec()), lit_at(a, l, s));
        let was = look(a);
        assert!(runs(a, l) && signs_at(a, l, s).len() == 2, "premise: {}", a.issues());
        let back = 1 - was.2[0].0;
        let arrow = a.w.net.side_places(s, back as u8)[0] as u32;
        let hover = a.platform_reach_at(l, s, back as u8, arrow, false);
        assert_eq!(hover[2..5], [4.0, s as f64, s as f64], "no room for crossovers there");
        assert_ne!(a.platform_stop(l, s, back, arrow), 0);
        assert_eq!(a.issue_kinds(), format!("NoRoomForCrossovers:{l}:{s}:{s}"));
        a.w.settle_owed();
        assert!(runs(a, l) && look(a) == was, "{:?}", a.w.net.line_runs(l));
    };
    refused(&mut a, l, east);

    // The stem end of a loop line that runs one way, whose one lap starts and ends at the stop, 15 m from the track's end.
    let mut t = scenes::teardrop(scenes::TeardropShape { tail_len: 625.0, stem_len: 3375.0, ..Default::default() });
    let tail = scenes::piece_near(&t.a, 300.0, 0.0);
    assert_eq!(t.a.delete_edge(tail), 0, "{}", t.a.issues());
    let l = line(&mut t.a, &[t.first, t.mid, t.k, t.mid, t.first]);
    assert_eq!(t.a.set_line_one_way(l, true), 0, "{}", t.a.issues());
    assert_eq!(t.a.set_station_upgrade(&[t.first], crate::track::upgrades::TERMINAL, true), 0, "{}", t.a.issues());
    assert_eq!(t.a.construct_all(), 0, "{}", t.a.issues());
    assert!(t.a.w.net.line_balloon(l) && t.a.w.net.line_runs(l)[1].is_empty(), "premise: one lap");
    refused(&mut t.a, l, t.first);
    set_end(&mut t.a, l);
    refused(&mut t.a, l, t.first);
}

/// A lit arrow at a Terminal takes the stop off, as at any station. With Exact stops an unlit one sends trains on past the end: a
/// stop on the track that runs back becomes the arrow, and beside one on the other track it is added.
fn an_arrow_at_a_terminal_is_a_stop_like_any() {
    let (mut a, l, east, signs, arrow) = terminal_with_track_past();
    assert_eq!(a.platform_stop(l, east, arrow.0, arrow.1), 0, "{}", a.issues());
    assert_eq!(a.platform_stop(l, east, arrow.0, arrow.1), 0, "{}", a.issues());
    assert!(!a.w.net.line_stops(l).contains(&east) && !a.line_broken(l), "the lit arrow takes the stop off");
    assert_eq!((a.undo(), a.undo()), (0, 0));

    let trip = |a: &TrackApi, l: u32| a.w.svc.lines[l as usize].round_trip[0];
    // The stop added by a row beside East is the same click: after East or before it, after Mid, or after a waypoint between the two.
    for (off, waypoint) in [None, Some(0), Some(1)].into_iter().flat_map(|off| [(off, false), (off, true)]) {
        let clicked = |click: &dyn Fn(&mut TrackApi, u32, u32, (u32, u32)) -> u32| {
            let (mut a, l, east, signs, arrow) = terminal_with_track_past();
            if let Some(k) = off {
                assert_eq!(a.platform_stop(l, east, signs[k].0, signs[k].1), 0, "{}", a.issues());
            }
            assert_eq!(a.set_line_exact(l, true), 0, "{}", a.issues());
            a.w.settle_owed();
            let mid = a.w.net.line_runs(l)[0][1].node;
            if waypoint {
                add_via_on(&mut a, l, 0, 2000.0);
                a.w.settle_owed();
                assert_eq!(a.w.net.line_vias(l).iter().map(|v| v.hop).collect::<Vec<_>>(), [(mid, east)], "premise: between Mid and East");
            }
            let was = a.w.net.line_data(l);
            assert_eq!(click(&mut a, l, east, arrow), 0, "{}", a.issues());
            a.w.settle_owed();
            let now = (a.w.net.line_data(l), trip(&a, l));
            let stops = now.0.as_ref().unwrap().ring().unwrap().stops;
            let times = |n: u32| stops.iter().filter(|s| s.node == n).count();
            assert_eq!((times(mid), times(east)), (2, if off == Some(1) { 1 } else { 2 }), "{off:?} off: {stops:?}");
            assert_eq!(a.undo(), 0);
            a.w.settle_owed();
            assert_eq!(a.w.net.line_data(l), was, "undone");
            now
        };
        let want = clicked(&|a, l, east, arrow| a.platform_stop(l, east, arrow.0, arrow.1));
        // (stops back from East, and whether before it)
        let rows = if waypoint { vec![None] } else { vec![Some((1, false)), Some((1, true)), Some((2, false))] };
        for row in rows {
            let got = clicked(&|a, l, east, arrow| {
                let (by, before) = match row {
                    Some((back, before)) => (place_of(a, l, 0, a.w.net.line_runs(l)[0].len() as u32 - back), before),
                    None => (via_at(a, l, 0), false),
                };
                a.put_stop_by(l, by, before, east, arrow.0, arrow.1)
            });
            assert_eq!(got, want, "sign {off:?} taken off, waypoint {waypoint}, row {row:?}");
        }
    }
    the_arrow_at_the_first_station();
    the_arrow_beside_another_way_back();

    let arrow_alone = {
        let (mut a, l, east, _, arrow) = terminal_with_track_past();
        assert_eq!(a.platform_stop(l, east, arrow.0, arrow.1), 0, "{}", a.issues());
        a.w.settle_owed();
        trip(&a, l)
    };
    let mut with_both = None;
    // With the sign lit on the track that runs back, with both as the game lit them, and with both and that one the stop's own.
    for clicks in [1, 0, 2] {
        let (mut a, l, east, signs, arrow) = terminal_with_track_past();
        let lit = if clicks == 1 { &signs[..1] } else { &signs[..] };
        for _ in 0..clicks {
            assert_eq!(a.platform_stop(l, east, signs[1].0, signs[1].1), 0, "{}", a.issues());
        }
        let own = a.w.net.line_runs(l)[0].last().unwrap().place.unwrap() as u32;
        assert_eq!(own, signs[usize::from(clicks == 0)].1, "premise: the stop's own platform");
        assert_eq!(a.set_line_exact(l, true), 0, "{}", a.issues());
        stands_at_east(&mut a, (l, east), true, lit, "Exact stops on");
        let was = a.w.net.line_data(l);
        let hover = a.platform_reach_at(l, east, arrow.0 as u8, arrow.1, false);
        assert_eq!((hover[2], hover[5]), (1.0, f64::from(clicks == 1)), "the arrow moves the stop only where it is that stop");
        assert_eq!(a.platform_stop(l, east, arrow.0, arrow.1), 0, "{}", a.issues());
        a.w.settle_owed();
        let on = lit_at(&a, l, east);
        let want = if clicks == 1 { vec![arrow] } else { vec![signs[1], arrow] };
        assert!(runs(&a, l) && on == want, "{clicks} clicks, {on:?}: {:?}", a.w.net.line_runs(l));
        assert_eq!(a.w.net.line_data(l).unwrap().ring().unwrap().stops.iter().filter(|s| s.node == east).count(), want.len());
        let quick = if clicks == 1 { arrow_alone } else { *with_both.get_or_insert(trip(&a, l)) };
        assert!((trip(&a, l) - quick).abs() < 1e-3, "{clicks} clicks: {} s, not {quick}", trip(&a, l));
        assert_eq!(a.undo(), 0);
        a.w.settle_owed();
        assert_eq!(a.w.net.line_data(l), was, "undone");
        assert_eq!(a.redo(), 0);
        a.w.settle_owed();
        // Exact stops off with the arrow still lit: the line runs the way it did, and gets no signs where it turns past East.
        let way = a.w.net.stored_paths(l).map(|p| p.to_vec());
        assert_eq!(a.set_line_exact(l, false), 0, "{}", a.issues());
        a.w.settle_owed();
        assert!(runs(&a, l) && a.w.net.stored_paths(l).map(|p| p.to_vec()) == way, "{}", a.issues());
        assert_eq!(lit_at(&a, l, east), on);
        assert_eq!(a.undo(), 0);
        a.w.settle_owed();
        assert!(a.line_exact(l) && lit_at(&a, l, east) == on);
        assert_eq!(a.platform_stop(l, east, arrow.0, arrow.1), 0, "{}", a.issues());
        a.w.settle_owed();
        if clicks == 1 {
            assert!(runs(&a, l) && !a.w.net.line_stops(l).contains(&east), "the lit arrow takes the stop off");
            assert_eq!((a.undo(), a.undo()), (0, 0));
            a.w.settle_owed();
        } else {
            assert!(runs(&a, l) && !lit_at(&a, l, east).contains(&arrow));
            assert_eq!(signs_at(&a, l, east).len(), 2, "taken off, the signs are back");
        }

        // Exact stops off lights both signs again where the arrow took the end's list, and leaves a chosen one alone.
        let look = |a: &TrackApi| {
            let net = &a.w.net;
            let crossovers = (0..net.edge_count() as u32).filter(|&e| net.edge_ok(e) && net.is_crossover_single(e)).count();
            (a.cash(), crossovers)
        };
        let (was, held) = (look(&a), lit_at(&a, l, east));
        assert_eq!(a.set_line_exact(l, false), 0, "{}", a.issues());
        stands_at_east(&mut a, (l, east), true, lit, &format!("{} lit, Exact stops off", lit.len()));
        assert_eq!(look(&a), was, "nothing laid or paid");
        assert_eq!(a.undo(), 0);
        a.w.settle_owed();
        assert!(a.line_exact(l) && runs(&a, l) && lit_at(&a, l, east) == held, "one undo is back in Exact stops");
    }

    // A chosen sign, and the arrow, stay the only one lit through Exact stops on and off.
    for (button, turns) in [(signs[0], true), (signs[1], true), (arrow, false)] {
        let (mut a, l, east, ..) = terminal_with_track_past();
        let other = signs.iter().find(|&&s| s != button).unwrap();
        // (a lit sign clicked goes out, which leaves the other)
        let click = if turns { *other } else { button };
        assert_eq!(a.platform_stop(l, east, click.0, click.1), 0, "{}", a.issues());
        stands_at_east(&mut a, (l, east), turns, &[button], "chosen");
        assert_eq!((a.set_line_exact(l, true), a.set_line_exact(l, false)), (0, 0), "{}", a.issues());
        stands_at_east(&mut a, (l, east), turns, &[button], "chosen, Exact stops on and off");
    }
}

/// Line `l`, its trains turning back at Terminal `s` on platform `place` alone, with Exact stops: the side they come in by.
fn one_sign_lit(a: &mut TrackApi, l: u32, s: u32, place: impl Fn(&TrackApi, u8) -> u8) -> (u8, u8) {
    let end = |a: &TrackApi| *a.w.net.line_runs(l).iter().filter_map(|run| run.last()).find(|x| x.node == s).unwrap();
    let side = end(a).side;
    let p = place(a, side);
    let on = lit_at(a, l, s);
    let clicks = (!on.contains(&(side as u32, p as u32))).then_some(p as u32).into_iter().chain(on.iter().map(|x| x.1).filter(|&q| q != p as u32));
    for q in clicks.collect::<Vec<_>>() {
        assert_eq!(a.platform_stop(l, s, side as u32, q), 0, "{}", a.issues());
    }
    assert_eq!(a.set_line_exact(l, true), 0, "{}", a.issues());
    a.w.settle_owed();
    assert!(runs(a, l) && lit_at(a, l, s) == [(side as u32, p as u32)], "premise: one sign, {:?}", a.w.net.line_runs(l));
    (side, p)
}

/// The arrow at the line's first station, a Terminal with the sign lit on the track that runs away from it.
fn the_arrow_at_the_first_station() {
    let scenes::Straight { mut a, stations } = scenes::straight(2, 6000.0, &[(2000.0, "A"), (3500.0, "B"), (5700.0, "C")]);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let (l, s) = (line(&mut a, &stations), stations[0]);
    assert_eq!(a.set_station_upgrade(&[s], crate::track::upgrades::TERMINAL, true), 0, "{}", a.issues());
    a.w.settle_owed();
    let (side, p) = one_sign_lit(&mut a, l, s, |a, side| a.w.net.against_places(s, side)[0]);
    let was = a.w.net.line_data(l);
    assert_eq!(a.platform_stop(l, s, 1 - side as u32, p as u32), 0, "{}", a.issues());
    a.w.settle_owed();
    assert!(runs(&a, l) && lit_at(&a, l, s) == [(1 - side as u32, p as u32)], "{:?}", a.w.net.line_runs(l));
    let driven = a.w.net.stored_paths(l).concat();
    assert!((1..driven.len()).all(|i| !driven[..i].contains(&driven[i])), "track driven twice the same way: {driven:?}");
    assert_eq!(a.undo(), 0);
    a.w.settle_owed();
    assert_eq!(a.w.net.line_data(l), was, "undone");
}

/// On four tracks, the sign lit on one of the two that run back and the arrow clicked at the other: both platforms stay picked.
fn the_arrow_beside_another_way_back() {
    let scenes::Straight { mut a, stations } = scenes::straight(4, 7000.0, &[(1000.0, "A"), (3000.0, "B"), (5000.0, "C")]);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let (l, s) = (line(&mut a, &stations), stations[2]);
    assert_eq!(a.set_station_upgrade(&[s], crate::track::upgrades::TERMINAL, true), 0, "{}", a.issues());
    a.w.settle_owed();
    for k in 0..2 {
        let (side, p) = one_sign_lit(&mut a, l, s, |a, side| a.w.net.against_places(s, side)[k]);
        let was = a.w.net.line_data(l);
        let back = 1 - side as u32;
        let other = a.w.net.against_places(s, side)[1 - k];
        assert_eq!(a.platform_stop(l, s, back, other as u32), 0, "{}", a.issues());
        a.w.settle_owed();
        let mut want = [(back, p as u32), (back, other as u32)];
        want.sort_unstable();
        let on = lit_at(&a, l, s);
        assert!(runs(&a, l) && on == want, "{on:?}, want {want:?}: {:?}", a.w.net.line_runs(l));
        assert!(a.w.svc.lines[l as usize].round_trip[0] < 1400.0, "the line runs once: {} s", a.w.svc.lines[l as usize].round_trip[0]);
        assert_eq!(a.undo(), 0);
        a.w.settle_owed();
        assert_eq!(a.w.net.line_data(l), was, "undone");
        assert_eq!(a.set_line_exact(l, false), 0, "{}", a.issues());
        a.w.settle_owed();
    }
}

fn piece(a: &TrackApi, m: u32, n: u32) -> u32 {
    let net = &a.w.net;
    (0..net.edge_count() as u32).find(|&e| net.edge_ok(e) && net.edge_a[e as usize] == m && net.edge_b[e as usize] == n).unwrap()
}

fn station(a: &mut TrackApi, n: u32) -> u32 {
    tool_station(a, n, 200, "S")
}

fn line(a: &mut TrackApi, stops: &[u32]) -> u32 {
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, stops, 4, 2, 0, 0, 0, "L".into()), 0, "{}", a.issues());
    l
}

/// An anchor at `mid` on piece `e`, its platforms where `anchor_at` lays them.
fn anchor(a: &mut TrackApi, e: u32, mid: f64) -> u32 {
    let (px, py, _) = crate::track::geom::pos_at(a.w.net.edge_pieces(e), mid);
    let s = a.w.net.alloc_node();
    assert_eq!(a.run(Op::Node { id: s, data: Some(crate::track::net::NodeData { x: px, y: py, level: Lv::of(0), flying: false }) }), 0);
    let at = a.w.net.anchor_at(e, mid, 0);
    let st = StationData { platform: 200, name: "A".into(), named: false, built: false, off: false, upgrades: 0, berth: None, day: 0, one: 0, fare: 0, own: String::new(), road: None, at, id: None };
    assert_eq!(a.run(Op::Station { node: s, data: Some(st) }), 0, "{}", a.issues());
    s
}

/// T-4772: an anchor at `mid` on piece `e` with a platform on every track: the two `anchor_at` lays, then one on each other
/// track (as stage C's track count will lay them).
pub(super) fn anchor_on_every_track(a: &mut TrackApi, e: u32, mid: f64) -> u32 {
    let s = anchor(a, e, mid);
    let mut d = a.w.net.station_data(s).unwrap();
    let held: Vec<u8> = d.at.all().map(|p| p.place()).collect();
    let s_mid = match d.at.first() { Some(PlatformAt::On { along: Where::Mid(m), .. }) => *m, _ => mid };
    let keys: Vec<u8> = a.w.net.edge_recs[e as usize].recs().iter().map(|r| r.key).collect();
    d.at.extend(keys.into_iter().filter(|k| !held.contains(k)).map(|key| PlatformAt::On { piece: e, key, along: Where::Mid(s_mid), face: 0 }));
    assert_eq!(a.run(Op::Station { node: s, data: Some(d) }), 0, "{}", a.issues());
    assert_eq!(a.w.net.node_platforms(s).count(), a.w.net.edge_recs[e as usize].n() as usize, "a platform on every track");
    s
}

fn runs(a: &TrackApi, l: u32) -> bool {
    !a.w.net.line_broken[l as usize] && a.w.net.check_line(l).is_ok()
}

/// T-4773: W (0, 0) - J a double, J - E (4000, 0) four two-way tracks (a spur at J, so the double meets every one), W a
/// station and an anchor with a platform on each track at each of `mids` on the four. Returns the api, W, the anchors.
/// Not yet on `scenes::straight(4, ..)` with `set_tracks_way` (T-5806): there, t5199's Exact click on s[1]'s other
/// platform is taken by laying track past s[1] with auto crossovers off, where this layout refuses it.
fn quad_stations(mids: &[f64]) -> (TrackApi, u32, Vec<u32>) {
    let mut a = api();
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(2000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    let j = node_near(&a, 2000.0, 0.0);
    assert_eq!(a.add_route(&ends(at_node(&a, j), free(4000.0, 0.0)), &[], 4, false), 0, "{}", a.issues());
    assert_eq!(a.add_route(&ends(at_node(&a, j), free(3000.0, 1500.0)), &[], 1, false), 0, "{}", a.issues());
    let (w, end) = (node_near(&a, 0.0, 0.0), node_near(&a, 4000.0, 0.0));
    // T-6150: fan (two-way W-J plus crossover so trains reach all 4 platforms of q and reverse via J through Auto's 4x2 fan).
    let wj = piece(&a, w, j);
    assert_eq!(a.set_tracks_way(&[wj, wj], &[0, 1], &[3, 3]), 0, "{}", a.issues());
    TrackApi::lay_test_turnback(&mut a.w, wj, false);
    let q = piece(&a, j, end);
    assert_eq!(a.set_tracks_way(&[q; 4], &[0, 1, 2, 3], &[3; 4]), 0, "{}", a.issues());
    let w = station(&mut a, w);
    let anchors = mids.iter().map(|&m| anchor_on_every_track(&mut a, q, m)).collect();
    (a, w, anchors)
}

/// The `line_platforms` rows of line `l` at station `n`: side, on, place, across.
fn plat_rows(a: &TrackApi, l: u32, n: u32) -> Vec<(u8, bool, u8, f64)> {
    a.line_platforms(l).chunks(7).filter(|c| c[0] as u32 == n).map(|c| (c[1] as u8, c[3] == 1.0, c[4] as u8, c[5])).collect()
}

/// The platform key line `l` stops at at `n` for the trains arriving by `side`: its pick.
fn pick_at(a: &TrackApi, l: u32, n: u32, side: u8) -> Option<u8> {
    plat_of(&a.w.net, l).iter().find(|x| (x.0, x.1) == (n, side)).map(|x| x.2)
}

/// A click on another arriving platform moves the line's end there, its return leaving from there.
#[test]
fn t4773_a_click_on_another_platform_moves_the_line_s_end_to_it() {
    check_end_move(&[0.0, 1.0, 2.0, 3.0]);
    check_end_move(&[0.0, 1.0]);
    super::tests::exact_tests::a_moved_end_is_passed_each_way();
    a_turned_end_moves_to_its_neighbour();
    an_arrow_at_a_terminal_is_a_stop_like_any();
    an_arrow_without_room_to_turn_is_refused();
}

/// T-8548: a normal line's last stop whose trains come in against its platform's track is lit on that track's own arrow,
/// and moves to the next platform the same way round, trains coming in as before.
fn a_turned_end_moves_to_its_neighbour() {
    // Two tracks each way, trains turning at the last station, which has no room for a crossover past it.
    let turned = |two_way: bool| {
        let scenes::Straight { mut a, stations } = scenes::straight(4, 6000.0, &[(600.0, "A"), (3000.0, "B"), (5930.0, "C")]);
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        let c = stations[2];
        let town = (0..2u8).find(|&side| a.w.net.side_heading(c, side).unwrap().cos() < 0.0).unwrap();
        let [p, q] = a.w.net.side_places(c, town)[..] else { panic!("two platforms to town") };
        if two_way {
            let e = scenes::piece_near(&a, 5930.0, 0.0);
            let slot = a.w.net.edge_recs[e as usize].slot_of(q).unwrap();
            assert_eq!(a.set_tracks_way(&[e], &[slot as u8], &[3]), 0, "{}", a.issues());
        }
        let l = line(&mut a, &stations[..2]);
        assert_eq!(a.set_line_exact(l, true), 0, "{}", a.issues());
        assert_eq!(a.platform_stop(l, c, town as u32, p as u32), 0, "{}", a.issues());
        assert_eq!(a.set_line_exact(l, false), 0, "{}", a.issues());
        a.settle_owed();
        let end = *a.w.net.line_runs(l)[0].last().unwrap();
        assert!(runs(&a, l) && (end.node, end.side, end.place) == (c, 1 - town, Some(p)), "premise: {end:?} {}", a.issues());
        (a, l, c, town, [p, q])
    };
    let rows = |a: &TrackApi, l, c| plat_rows(a, l, c).into_iter().map(|r| (r.0, r.2, r.1)).collect::<Vec<_>>();
    let stands = |a: &TrackApi, l: u32| a.w.net.line_runs(l)[0].last().map(|s| (s.node, s.side, s.place)).unwrap();

    let (mut a, l, c, town, [p, q]) = turned(false);
    assert_eq!(rows(&a, l, c), [(town, p, true), (town, q, false)]);
    let hover = a.platform_reach_at(l, c, town, q as u32, false);
    assert_eq!((hover[2], hover[5]), (1.0, 1.0), "the hover says it moves the stop: {hover:?}");
    assert_eq!(a.platform_stop(l, c, town as u32, q as u32), 0, "{}", a.issues());
    a.settle_owed();
    assert!(runs(&a, l), "{}", a.issues());
    assert_eq!(stands(&a, l), (c, 1 - town, Some(q)), "trains come in the same way");
    assert_eq!(rows(&a, l, c), [(town, p, false), (town, q, true)]);
    assert_eq!(a.undo(), 0, "{}", a.issues());
    assert_eq!(rows(&a, l, c), [(town, p, true), (town, q, false)], "undone");

    // Where the move can't be laid, the line stops with the stop at the platform pressed, trains still to come in the same
    // way, and the way back is the first circle.
    super::stop_places::REFUSE_PLACES.set(1);
    assert_eq!(a.platform_stop(l, c, town as u32, q as u32), 0, "{}", a.issues());
    assert_eq!(super::stop_places::REFUSE_PLACES.get(), 0);
    a.settle_owed();
    assert!(a.line_broken(l));
    assert_eq!((stands(&a, l), a.line_issue(l).as_str()), ((c, 1 - town, Some(q)), "LinePath"), "stopped");
    assert_eq!(rows(&a, l, c), [(town, p, false), (town, q, true)], "stopped");
    assert_eq!(a.platform_stop(l, c, town as u32, p as u32), 0, "{}", a.issues());
    a.settle_owed();
    assert!(runs(&a, l), "{}", a.issues());
    assert_eq!(stands(&a, l), (c, 1 - town, Some(p)));

    assert_eq!(a.platform_stop(l, c, town as u32, p as u32), 0, "{}", a.issues());
    assert!(!a.w.net.line_stops(l).contains(&c), "the lit circle takes the stop off");

    let (a, l, c, town, [p, _]) = turned(true);
    assert_eq!(rows(&a, l, c), [(town, p, true)], "a two-way platform's circle is on the side trains come in by");
}

fn check_end_move(slots: &[f64]) {
    use crate::track::net::{path_edge, path_key};
    let (mut a, w, t) = quad_stations(&[1600.0]);
    let t = t[0];
    if slots.len() == 2 {
        let (q, _) = a.w.net.anchor_of(t).unwrap();
        assert_eq!(a.set_tracks_way(&[q; 2], &[2, 3], &[2, 2]), 0, "{}", a.issues());
    }
    let l = line(&mut a, &[w, t]);
    let side = a.w.net.arrive_side(*a.w.net.line_path(l).last().unwrap()).unwrap();
    let was = pick_at(&a, l, t, side).expect("a pick among arriving platforms");
    let rows = plat_rows(&a, l, t);
    assert!(signs_at(&a, l, t).is_empty());
    assert_eq!(rows.len(), slots.len(), "one button per arriving platform: {rows:?}");
    assert!(rows.iter().all(|r| r.0 == side));
    assert_eq!(rows.iter().filter(|r| r.1).map(|r| r.2).collect::<Vec<_>>(), vec![was], "only its pick on");
    let mut across: Vec<f64> = rows.iter().map(|r| r.3).collect();
    across.sort_by(|x, y| x.total_cmp(y));
    assert_eq!(across, slots, "the arriving tracks");
    let to = rows.iter().find(|r| r.2 != was).unwrap().2;
    let to_reach = a.platform_reach(l, t).chunks_exact(REACH_STRIDE).find(|c| c[0] as u8 == side && c[1] as u8 == to).map(|c| (c[2] as u8, c[5] as u8));
    assert_eq!(to_reach, Some((1, 1)), "hover over another platform at the end says Ok and Move");
    assert_eq!(a.platform_stop(l, t, side as u32, to as u32), 0, "{}", a.issues());
    let last = *a.w.net.line_path(l).last().unwrap();
    assert_eq!(path_key(last), to, "ends on the platform clicked");
    assert_eq!(pick_at(&a, l, t, side), Some(to));
    let first = a.w.net.back_path(l).expect("a return run")[0];
    assert_eq!((path_edge(first), path_key(first)), (path_edge(last), to), "and leaves it from there");
    assert!(runs(&a, l));
    assert_eq!(plat_rows(&a, l, t).iter().filter(|r| r.1).map(|r| r.2).collect::<Vec<_>>(), vec![to]);
    assert_eq!(a.undo(), 0, "{}", a.issues());
    assert_eq!(pick_at(&a, l, t, side), Some(was), "undone");
    assert_eq!(a.set_line_exact(l, true), 0);
    assert!(!signs_at(&a, l, t).is_empty());
}

fn platform_corridor(two_way: bool) -> (TrackApi, [u32; 3], u32) {
    use crate::track::tests::{edge, node, station, world};
    let mut w = world();
    let e0 = node(&mut w, 0.0, 0.0, 0);
    let na = node(&mut w, 1000.0, 0.0, 0);
    let nb = node(&mut w, 2000.0, 0.0, 0);
    let nc = node(&mut w, 3000.0, 0.0, 0);
    let e1 = node(&mut w, 4000.0, 0.0, 0);
    let pieces = [(e0, na), (na, nb), (nb, nc), (nc, e1)].map(|(u, v)| edge(&mut w, u, v, &[], 0).unwrap());
    let e_tail = pieces[3];
    for s in [na, nb, nc] {
        station(&mut w, s, 200);
    }
    let mut a = api();
    a.set_cash(1e9);
    a.w = w;
    if two_way {
        for e in pieces {
            assert_eq!(a.set_tracks_way(&[e, e], &[0, 1], &[3, 3]), 0, "{}", a.issues());
        }
    }
    (a, [na, nb, nc], e_tail)
}

#[test]
fn t6825_two_stop_end_beyond_turn() {
    for two_way in [true, false] {
        let (mut a, [west, _, east], tail) = platform_corridor(two_way);
        let l = line(&mut a, &[west, east]);
        assert_eq!(a.set_line_exact(l, true), 0, "{}", a.issues());
        let side = 1 - a.w.net.arrive_side(*a.w.net.line_path(l).last().unwrap()).unwrap();
        if !two_way {
            TrackApi::lay_test_turnback(&mut a.w, tail, false);
        }
        assert_eq!(a.platform_stop(l, east, side as u32, 255), 0, "two_way={two_way}: {}", a.issues());
        assert_eq!(a.platform_stop(l, east, (1 - side) as u32, 255), 0, "{}", a.issues());
        let net = &a.w.net;
        let runs = net.line_runs(l);
        assert_eq!((runs[0].len(), runs[1].len()), (2, 2));
        assert_eq!((runs[0][1].node, runs[0][1].side, runs[1][0].node), (east, side, east));
        let path = net.line_path(l);
        assert_eq!(net.arrive_side(*path.last().unwrap()), Some(side));
        assert!(net.path_reversals(path).iter().any(|&k| path[..k].iter().any(|&p| net.path_nodes(p).0 == east)));
    }
}

/// T-5199: clicking an explicit platform (exact mode OR Pick platforms) must stay on that exact side/platform
/// (never silently snapping back onto the opposite track) or refuse / offer a crossover when unreachable.
#[test]
fn t5199_explicit_platform_pick_never_overrides_terminus_or_other_picks() {
    // 1. 2-track corridor e0 - A - B - C - e1 (tail past C allows arriving at C on the opposite side via turnback).
    // Removing terminus C and clicking C's opposite platform must arrive on that opposite side in both Pick platforms
    // (!exact) and Exact mode (exact), never snapping back to the incoming side.
    let singles = |a: &TrackApi| -> Vec<u32> {
        let net = &a.w.net;
        (0..net.edge_count() as u32).filter(|&e| net.edge_ok(e) && net.edge_tracks[e as usize] == 1).collect()
    };
    let past_c = |a: &TrackApi| singles(a).iter().filter(|&&e| a.w.net.node_x[a.w.net.edge_a[e as usize] as usize] > 3000.0).count();
    for (exact, two_way) in [(false, false), (true, false), (false, true), (true, true)] {
        let (mut a, [na, nb, nc], e_tail) = platform_corridor(two_way);
        let l = a.new_line_id();
        assert_eq!(a.set_line_with_trains(l, &[na, nb, nc], 6, 4, 2, 0, 0, "L".into()), 0, "{}", a.issues());
        if exact {
            assert_eq!(a.set_line_exact(l, true), 0, "{}", a.issues());
        }
        let orig_side = a.w.net.arrive_side(*a.w.net.line_path(l).last().unwrap()).unwrap();
        let opp_side = 1 - orig_side;

        assert_eq!(a.take_stop(l, nc), 0, "{}", a.issues());
        if two_way {
            // The bare track end past C lets trains come back to the clicked platform.
            assert_eq!(a.platform_stop(l, nc, opp_side as u32, 255), 0, "exact={exact}: {}", a.issues());
            let runs = a.w.net.line_runs(l);
            let end = runs[0].last().unwrap();
            assert_eq!((end.node, end.side), (nc, opp_side));
            assert_eq!(runs[1].iter().map(|s| s.node).collect::<Vec<_>>(), [nc, nb, na]);
            assert_eq!(a.w.net.arrive_side(*a.w.net.line_path(l).last().unwrap()), Some(opp_side));
            continue;
        }

        // On one-way tracks, clicking C's opposite platform lays the crossover trains need to come back to it from the
        // track end past C (T-7460), instead of snapping back to orig_side (T-7162).
        assert_eq!(past_c(&a), 0, "exact={exact}");
        assert_eq!(a.platform_stop(l, nc, opp_side as u32, 255), 0, "exact={exact}: {}", a.issues());
        assert!(runs(&a, l), "exact={exact}: {}", a.issues());
        assert_eq!(past_c(&a), 1, "exact={exact}: one crossover past C");
        let added = a.w.net.line_runs(l).iter().flatten().find(|s| s.node == nc).copied().expect("C added");
        assert_eq!(added.side, opp_side, "exact={exact}: C must keep clicked opp_side, not snap back to orig_side");
        assert_eq!(a.undo(), 0);
        assert_eq!(past_c(&a), 0, "exact={exact}: undo takes the crossover back");
        a.clear_crossover_offer();

        // With a crossover on the tail past C, clicking C's opposite platform succeeds and stays on opp_side.
        TrackApi::lay_test_turnback(&mut a.w, e_tail, false);
        assert_eq!(a.platform_stop(l, nc, opp_side as u32, 255), 0, "exact={exact}: {}", a.issues());
        let got_side = a.w.net.arrive_side(*a.w.net.line_path(l).last().unwrap()).unwrap();
        assert_eq!(got_side, opp_side, "exact={exact}: terminus C must stay on clicked opposite side, not snap back");
        // (a shared end is no one-way stop: run 0's end is held on the clicked side)
        let end = *a.w.net.line_runs(l)[0].last().unwrap();
        assert!(end.node == nc && end.side == opp_side && end.is_pinned(), "exact={exact}: the end keeps the clicked side: {end:?}");
        if exact {
            let on: Vec<u8> = a.line_platforms(l).chunks(7).filter(|c| c[0] as u32 == nc && c[3] == 1.0).map(|c| c[1] as u8).collect();
            assert_eq!(on, vec![opp_side], "exact: only clicked opposite platform lit at terminus C");
            // Both sides stay until the player takes the first pick out.
            assert_eq!(a.platform_stop(l, nc, orig_side as u32, 255), 0, "{}", a.issues());
            let lit = plat_rows(&a, l, nc);
            assert!([orig_side, opp_side].iter().all(|&s| lit.iter().any(|p| p.0 == s && p.1)));
            assert_eq!(a.platform_stop(l, nc, opp_side as u32, 255), 0, "{}", a.issues());
            assert_eq!(a.w.net.arrive_side(*a.w.net.line_path(l).last().unwrap()), Some(orig_side));
        }
    }

    // C taken off an exact line: trains turn at B over one new crossover, and none is left unused. The one they turned
    // over at C goes with it while it is a blueprint, and stays once built.
    for built in [false, true] {
        let (mut a, [na, nb, nc], _) = platform_corridor(false);
        let l = line(&mut a, &[na, nb, nc]);
        assert_eq!(a.set_line_exact(l, true), 0, "{}", a.issues());
        if built {
            assert_eq!(a.construct_all(), 0, "{}", a.issues());
        }
        let opp_side = 1 - a.w.net.arrive_side(*a.w.net.line_path(l).last().unwrap()).unwrap();
        let had = singles(&a);
        assert_eq!(a.take_stop(l, nc), 0, "{}", a.issues());
        let now = singles(&a);
        assert_eq!((had.len(), now.len()), (2, 2 + usize::from(built)), "built={built}: {had:?} {now:?}");
        assert_eq!(a.w.net.unused_planned(&now, None), Vec::<u32>::new(), "built={built}");
        if !built {
            continue;
        }
        let mut b = api();
        b.set_auto_crossovers(true);
        assert!(b.load(&a.save()));
        b.set_cash(1e9);
        b.set_fleets(&a.fleets());
        let new = *singles(&b).iter().find(|&&e| !b.w.net.edge_built[e as usize]).expect("a blueprint crossover");
        // (its track, and a junction where it leaves each of the two tracks)
        let cost = b.w.net.edge_cost[new as usize] + 2.0 * crate::track::cost::junction_cost(crate::track::lv::Lv::GROUND, false, false);
        let quote: f64 = b.blueprint_quote()[1..].chunks_exact(7).map(|r| r[6]).sum();
        let cash = b.cash();
        assert_eq!(b.construct_all(), 0, "{}", b.issues());
        let paid = cash - b.cash();
        assert!(cost > 0.0 && (quote - cost).abs() < 1e-6 && (paid - cost).abs() < 1e-6, "quote {quote}, paid {paid}, crossover {cost}");

        assert_eq!(past_c(&a), 0);
        assert_eq!(a.platform_stop(l, nc, opp_side as u32, 255), 0, "{}", a.issues());
        assert!(runs(&a, l), "{}", a.issues());
        assert_eq!(past_c(&a), 1, "one crossover past C");
        assert_eq!(a.undo(), 0);
        assert_eq!(past_c(&a), 0, "undo takes the crossover back");
    }

    // 2. Exact mode on 4-track with no crossovers between s[0] and s[1]: clicking s[1]'s other platform must NOT
    // silently clear/shift s[0]'s platform pick; with `fits` removed (T-6019 row 4), the line keeps s[0] pinned and
    // reaches s[1]'s clicked platform on existing track by reversing partway via junction `j`.
    let (mut a, w, s) = quad_stations(&[800.0, 1500.0]);
    let l = line(&mut a, &[w, s[0], s[1]]);
    assert_eq!(a.set_line_exact(l, true), 0, "{}", a.issues());
    auto_off(&mut a);
    let side = a.w.net.arrive_side(*a.w.net.line_path(l).last().unwrap()).unwrap();
    let was = pick_at(&a, l, s[1], side).unwrap();
    assert_eq!(pick_at(&a, l, s[0], side), Some(was));
    let to = plat_rows(&a, l, s[1]).iter().find(|r| r.2 != was).unwrap().2;
    let r = a.platform_stop(l, s[1], side as u32, to as u32);
    assert_eq!(r, 0, "exact mode reaches s[1]'s other platform via partway reversal at junction j: {}", a.issues());
    assert_eq!(pick_at(&a, l, s[0], side), Some(was), "s[0]'s pick stays untouched");
    let lit = plat_rows(&a, l, s[1]);
    assert!([was, to].iter().all(|&p| lit.iter().any(|row| row.0 == side && row.1 && row.2 == p)));
    assert_eq!(a.platform_stop(l, s[1], side as u32, was as u32), 0, "{}", a.issues());
    assert_eq!(pick_at(&a, l, s[1], side), Some(to));
    let back = a.w.net.back_path(l).unwrap_or_default();
    assert!(
        a.w.net.runs_partway_reversals(a.w.net.line_runs(l), [a.w.net.line_path(l), &back], false) > 0,
        "reaches s[1]'s other platform via partway reversal at junction j"
    );
}

/// T-5244 (Stage 1): interior `ones` stops belong to whichever run naturally arrives on that side,
/// never forcing the outbound run to detour or fail when the return run serves the clicked platform.
#[test]
fn t5244_interior_return_side_ones_never_forces_outbound_run() {
    // 1. Madara shape (no turnaround loop) & 2. Kaubamaja shape (one-way turnaround loop past E).
    // Straight 2-track bypass W - X - Y - E is faster than bowed 2-track branch X - M - Y.
    for with_loop in [false, true] {
        for exact in [false, true] {
            let mut a = api();
            assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(2000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
            for k in 1..4 {
                let from = node_near(&a, 2000.0 * k as f64, 0.0);
                assert_eq!(a.add_route(&ends(at_node(&a, from), free(2000.0 * (k + 1) as f64, 0.0)), &[], 2, false), 0, "{}", a.issues());
            }
            let [nw, nx, _, ny, ne] = [0, 1, 2, 3, 4].map(|k| node_near(&a, 2000.0 * k as f64, 0.0));
            let edges_before = a.w.net.edge_count() as u32;
            assert_eq!(a.add_route(&ends(at_node(&a, nx), at_node(&a, ny)), &[4000.0, 400.0, 0.0, 0.0], 2, false), 0, "{}", a.issues());
            let branch_e = (edges_before..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e)).unwrap();
            let branch_mid = a.w.net.edge_len[branch_e as usize] * 0.5;
            let nm = anchor(&mut a, branch_e, branch_mid);
            let [sw, se] = [nw, ne].map(|n| station(&mut a, n));

            let nk = if with_loop {
                // One-way turnaround loop past E around K, letting a train reverse direction without a switchback
                // if the outbound run tried to arrive at M on the return side.
                let e_start = a.w.net.edge_count() as u32;
                assert_eq!(a.add_route(&ends(at_node(&a, ne), free(9000.0, 500.0)), &[], 1, false), 0, "{}", a.issues());
                let k1 = node_near(&a, 9000.0, 500.0);
                assert_eq!(
                    a.add_route(&ends(at_node(&a, k1), at_node(&a, ne)), &[9600.0, 0.0, 0.0, 0.0, 9000.0, -500.0, 0.0, 0.0], 1, false),
                    0,
                    "{}",
                    a.issues()
                );
                a.unchecked(|a| {
                    for e in e_start..a.w.net.edge_count() as u32 {
                        if a.w.net.edge_ok(e) {
                            let mut d = a.w.net.edge_data(e).unwrap();
                            d.tracks = crate::track::tracks::Tracks::single(1, Default::default());
                            // T-6583: The return fixture replaces the tracks with a single.
                            a.w.apply(Op::Edge { id: e, data: Some(d) }).unwrap();
                        }
                    }
                });
                let _ = station(&mut a, k1);
                Some(k1)
            } else {
                None
            };

            let l = line(&mut a, &[sw, se]);
            if exact {
                assert_eq!(a.set_line_exact(l, true), 0, "{}", a.issues());
            }

            // Determine M's return-direction arrival side (heading E -> Y -> M -> X -> W).
            let ret_path = a.w.net.fixture_path(&[se, nm, sw]).unwrap();
            let ret_entry = *ret_path.iter().find(|&&p| a.w.net.path_nodes(p).1 == nm).unwrap();
            let ret_side = a.w.net.arrive_side(ret_entry).unwrap();

            assert_eq!(
                a.platform_stop(l, nm, ret_side as u32, 255),
                0,
                "with_loop={with_loop} exact={exact}: clicking interior return-side platform must succeed: {}",
                a.issues()
            );
            assert!(ones_at(&a.w.net, l).contains(&(nm, ret_side)), "with_loop={with_loop} exact={exact}: ones keeps return side");

            // Run 0 must stay on the straight bypass (never detouring around the loop to reach M from the return side).
            let fwd = a.w.net.line_path(l);
            assert!(
                !fwd.iter().any(|&p| a.w.net.path_nodes(p).1 == nm),
                "with_loop={with_loop} exact={exact}: outbound run must not detour through return-only interior stop M"
            );
            if let Some(k) = nk {
                let k_visits = fwd.iter().filter(|&&p| a.w.net.path_nodes(p).1 == k).count();
                assert_eq!(k_visits, 0, "exact={exact}: outbound run must not loop through Kaubamaja");
            }

            // Run 1 must serve M on the clicked return side.
            let back = a.w.net.back_path(l).expect("return run");
            assert!(
                a.w.net.path_serves(&back, nm, &[(nm, ret_side)]),
                "with_loop={with_loop} exact={exact}: return run must serve M on clicked side {ret_side}"
            );
        }
    }
}

/// T-6144 (R67): on Anita's Tallinn Line 51 quad loop (`trainsworld-helsinki-day-108.save`), clicking a platform
/// the route already passes that way without stopping adds a stop at that pass instead of moving an existing stop,
/// keeps every earlier stop and the route unchanged, and `platform_reach` reports Ok (1) and Move 0.
/// `T6144_SAVE` names the save (default: `artifacts/trainworld/scratch/t6144/fetched/trainsworld-helsinki-day-108.save`).
/// `python trainworld/tools/agent_cargo.py test t6144_her_quad_loop_adds_a_stop_per_passed_platform -- --ignored --nocapture`
#[test]
#[ignore]
fn t6144_her_quad_loop_adds_a_stop_per_passed_platform() {
    use crate::track::runs::{stand_at, RunStop};
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/..");
    let path = std::env::var("T6144_SAVE").unwrap_or_else(|_| format!("{root}/../../../artifacts/trainworld/scratch/t6144/fetched/trainsworld-helsinki-day-108.save"));
    let mut a = crate::track::wasm::mend::mend_tests::load_real(&path).unwrap_or_else(|| panic!("T6144: no save at {path}"));
    let l = a
        .w
        .net
        .rail_lines()
        .find(|&l| a.w.net.line_name[l as usize].contains("51"))
        .expect("T6144: Line 51 not found in save");
    let d = a.w.net.line_data(l).expect("T6144: line_data");
    eprintln!("T6144: line {l} name={:?} exact={} one_way={} path_len={} back_len={:?}", a.w.net.line_name[l as usize], d.exact, d.one_way, d.path.len(), a.w.net.back_path(l).map(|b| b.len()));
    for r in 0..2 {
        eprintln!("  run[{r}] ({} stops):", d.circuit.runs()[r].len());
        for (i, s) in d.circuit.runs()[r].iter().enumerate() {
            eprintln!("    [{i}] node={} ({:?}) side={} place={:?} pin={:?}", s.node, a.w.net.station_name(s.node), s.side, s.place, s.pin);
        }
    }

    let passed_plats = |a: &TrackApi, st: u32| -> Vec<(u8, Option<u8>)> {
        let stand = RunStop::auto(st).stand();
        let mut out = vec![];
        let back = a.w.net.back_path(l).unwrap_or_default();
        for &entry in a.w.net.line_path(l).iter().chain(&back) {
            if let Some((_, side, place)) = stand_at(&a.w.net, &stand, entry) {
                if !out.contains(&(side, place)) {
                    out.push((side, place));
                }
            }
        }
        out
    };
    let stopped_plats = |a: &TrackApi, st: u32| -> Vec<(u8, Option<u8>)> {
        let mut out = vec![];
        for s in a.w.net.line_runs(l).iter().flatten() {
            if s.node == st && !out.contains(&(s.side, s.place)) {
                out.push((s.side, s.place));
            }
        }
        out
    };

    // Interior stations Line 51 stops at (excluding line ends, where opposite-side clicks move the terminus).
    let line_ends = [d.circuit.runs()[0][0].node, d.circuit.runs()[0].last().unwrap().node];
    let mut interior: Vec<u32> = vec![];
    for s in d.circuit.runs().iter().flatten() {
        if !line_ends.contains(&s.node) && !interior.contains(&s.node) {
            interior.push(s.node);
        }
    }
    eprintln!("T6144: interior stopped stations:");
    for &st in &interior {
        let passed = passed_plats(&a, st);
        let stopped = stopped_plats(&a, st);
        eprintln!("  station {st} ({:?}): passed={passed:?} stopped={stopped:?}", a.w.net.station_name(st));
    }

    let initial_runs = a.w.net.line_runs(l).clone();
    let mut targets: Vec<(u32, Vec<(u8, Option<u8>)>)> = vec![];
    for &st in &interior {
        let stopped = stopped_plats(&a, st);
        let unstopped: Vec<(u8, Option<u8>)> = passed_plats(&a, st).into_iter().filter(|p| !stopped.contains(p)).collect();
        if !unstopped.is_empty() {
            targets.push((st, unstopped));
        }
    }
    eprintln!("T6144: targets (unstopped passed platforms): {targets:?}");
    assert!(!targets.is_empty(), "T6144: save has no interior station passed on an unstopped platform");

    let mut clicks = 0usize;
    for &(st, ref unstopped) in &targets {
        for &(side, place) in unstopped {
            let place_u32 = place.map_or(255u32, |p| p as u32);
            let reach = a
                .platform_reach(l, st)
                .chunks_exact(REACH_STRIDE)
                .find(|c| c[0] as u8 == side && c[1] as u32 == place_u32)
                .map(|c| (c[2] as u8, c[5] as u8));
            assert_eq!(reach, Some((1, 0)), "st={st} side={side} place={place:?}: reach must say Ok and not Move");
            let before_runs = a.w.net.line_runs(l).clone();
            let before_path = a.w.net.line_path(l).to_vec();
            let before_back = a.w.net.back_path(l);
            assert_eq!(a.platform_stop(l, st, side as u32, place_u32), 0, "st={st} side={side} place={place:?}: {}", a.issue_text());
            clicks += 1;
            let after_runs = a.w.net.line_runs(l).clone();
            assert_eq!(a.w.net.line_path(l), before_path.as_slice(), "st={st} side={side} place={place:?}: line_path unchanged");
            assert_eq!(a.w.net.back_path(l), before_back, "st={st} side={side} place={place:?}: back_path unchanged");
            let mut gained = 0usize;
            for r in 0..2 {
                let b: Vec<_> = before_runs[r].iter().map(|s| s.plat_key()).collect();
                let f: Vec<_> = after_runs[r].iter().map(|s| s.plat_key()).collect();
                if f.len() == b.len() {
                    assert_eq!(f, b, "run {r} unchanged");
                } else {
                    assert_eq!(f.len(), b.len() + 1, "run {r} gained more than one stop");
                    let mut removed = false;
                    let mut stripped = Vec::with_capacity(b.len());
                    let mut bi = 0;
                    for &k in &f {
                        if !removed && bi < b.len() && k != b[bi] && k == (st, side, place) {
                            removed = true;
                        } else if !removed && bi == b.len() && k == (st, side, place) {
                            removed = true;
                        } else {
                            stripped.push(k);
                            bi += 1;
                        }
                    }
                    assert!(removed, "run {r} did not gain stop ({st}, {side}, {place:?}): before={b:?} after={f:?}");
                    assert_eq!(stripped, b, "run {r} earlier stops kept in order");
                    gained += 1;
                }
            }
            assert_eq!(gained, 1, "exactly one run gained a stop");
        }
    }
    for &(st, _) in &targets {
        let passed = passed_plats(&a, st);
        let stopped = stopped_plats(&a, st);
        for p in &passed {
            assert!(stopped.contains(p), "station {st} missing stop on passed platform {p:?}");
        }
        assert_eq!(stopped.len(), passed.len(), "station {st} stops at every distinct passed platform: stopped={stopped:?} passed={passed:?}");
    }
    for _ in 0..clicks {
        assert_eq!(a.undo(), 0, "undo click");
    }
    assert_eq!(a.w.net.line_runs(l), &initial_runs, "undo restores initial runs");
}

/// T-6205: a one-way loop opened by taking stops off keeps `one_way = true` (documented rule), and when reduced to
/// 1 stop and clicked at a second station, pairs both runs `[A, B]` / `[B, A]` and lists both runs in `line_visits`.
#[test]
fn t6205_reopened_one_way_loop_pairs_second_stop_both_ways() {
    let (s, b) = super::turn_tests::teardrop();
    let (mut a, a0, m, k) = (s.a, s.first, s.mid, s.k);
    a.set_auto_crossovers(true);
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &[a0, b, m, k, a0], 6, 4, 2, 0, 0, "L".into()), 0, "{}", a.issues());
    if a.blueprint_cost() > 0.0 {
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
    }
    assert_eq!(a.set_line_one_way(l, true), 0, "{}", a.issues());
    assert_eq!(a.set_line_exact(l, true), 0, "{}", a.issues());
    // Take stops off until only `a0` remains: open 1-stop line still carrying `one_way = true`.
    for st in [k, m, b] {
        assert_eq!(a.toggle_stop(l, st), 0, "remove {st}: {}", a.issues());
    }
    let d = a.w.net.line_data(l).expect("line_data");
    assert!(d.one_way, "premise: one_way flag carries over opening");
    assert_eq!(d.circuit.runs()[0].len(), 1, "premise: 1 stop in run 0");
    assert!(d.circuit.runs()[1].is_empty(), "premise: run 1 empty");

    // Click a platform at `b`: must pair both runs `[a0, b]` and `[b, a0]` despite leftover `one_way`.
    let (side, place) = a
        .line_platforms(l)
        .chunks_exact(7)
        .find(|c| c[0] as u32 == b)
        .map(|c| (c[1] as u32, c[4] as u32))
        .expect("platform row at B");
    assert_eq!(a.platform_stop(l, b, side, place), 0, "click B: {}", a.issues());
    let d2 = a.w.net.line_data(l).expect("line_data after click");
    let r0: Vec<u32> = d2.circuit.runs()[0].iter().map(|s| s.node).collect();
    let r1: Vec<u32> = d2.circuit.runs()[1].iter().map(|s| s.node).collect();
    assert!(
        (r0 == vec![a0, b] && r1 == vec![b, a0]) || (r0 == vec![b, a0] && r1 == vec![a0, b]),
        "expected paired runs [a0, b]/[b, a0], got r0={r0:?} r1={r1:?}"
    );
    let visits: Vec<(u8, u32)> = a.line_visits(l).chunks_exact(7).map(|c| (c[0] as u8, c[2] as u32)).collect();
    assert_eq!(visits.len(), r0.len() + r1.len(), "line_visits emits every made stop");
    assert!(visits.iter().any(|&(r, _)| r == 1), "line_visits includes run 1");
}

/// T-6205: on Anita's Helsinki day-113 save, line 39 is a reopened one-way loop whose `one_way` flag stayed true.
/// `line_visits` must emit run-1 stops at 805 and 806 and one row per `made` stop, and line 39 must load unbroken
/// with its stored return intact and `stops` matching `sync_stops` of its runs.
/// `python trainworld/tools/agent_cargo.py test t6205_her_reopened_one_way_loop_lists_way_back_stops -- --ignored --nocapture`
#[test]
#[ignore]
fn t6205_her_reopened_one_way_loop_lists_way_back_stops() {
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/..");
    let path = std::env::var("T6205_SAVE")
        .unwrap_or_else(|_| format!("{root}/../../../artifacts/trainworld/scratch/exactstops/fetched/trainsworld-helsinki-day-113.save"));
    let a = crate::track::wasm::mend::mend_tests::load_real(&path).unwrap_or_else(|| panic!("T6205: no save at {path}"));
    let l = 39u32;
    let d = a.w.net.line_data(l).expect("T6205: line 39 missing");
    assert!(d.one_way, "premise: line 39 carries leftover one_way flag");
    assert!(!crate::track::runs::exact_closed(&d.circuit.runs()[0]), "premise: line 39 is open");
    assert!(!a.line_broken(l), "line 39 must not be broken after load");
    assert!(a.w.net.line_back[l as usize].is_some(), "line 39 must keep its stored return after load");
    let mut synced = d.clone();
    synced.sync_stops(&a.w.net);
    assert_eq!(d.stops, synced.stops, "line 39 loaded stops must match sync_stops(runs)");
    let [m0, m1] = crate::track::net::made(&d);
    let visits: Vec<(u8, u32)> = a.line_visits(l).chunks_exact(7).map(|c| (c[0] as u8, c[2] as u32)).collect();
    assert_eq!(visits.len(), m0.len() + m1.len(), "line_visits must emit one row per made stop");
    assert!(visits.contains(&(1, 805)), "run 1 must list 805: visits={visits:?}");
    assert!(visits.contains(&(1, 806)), "run 1 must list 806: visits={visits:?}");
}

/// T-6205 (I-N, sim side): on real saves (Helsinki day-113 and NYC), for every exact rail line:
/// 1) every lit row of `line_platforms` is matched (`runs::matches_plat`) by some `line_visits` row;
/// 2) every `made` stop is a `line_visits` row;
/// 3) no two-way closed loop has an empty stored run 1 (path E).
/// `python trainworld/tools/agent_cargo.py test t6205_real_saves_invariant_every_lit_platform_has_visit_kept_save -- --ignored --nocapture`
#[test]
#[ignore]
fn t6205_real_saves_invariant_every_lit_platform_has_visit_kept_save() {
    use crate::track::runs::{exact_closed, matches_plat, Pin, RunStop};
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/..");
    let helsinki = std::env::var("T6205_SAVE")
        .unwrap_or_else(|_| format!("{root}/../../../artifacts/trainworld/scratch/exactstops/fetched/trainsworld-helsinki-day-113.save"));
    let Some(nyc) = crate::track::wasm::test_util::kept_save("T-007-real-nyc.save") else { return };
    let nyc = nyc.to_string_lossy().into_owned();
    for (label, path) in [("Helsinki-113", helsinki), ("NYC", nyc)] {
        let a = crate::track::wasm::mend::mend_tests::load_real(&path).unwrap_or_else(|| panic!("T6205: no save at {path}"));
        let mut checked = 0usize;
        let mut path_e: Vec<u32> = vec![];
        for l in a.w.net.rail_lines() {
            let Some(d) = a.w.net.line_data(l).filter(|d| d.exact) else { continue };
            checked += 1;
            if exact_closed(&d.circuit.runs()[0]) && !crate::track::net::line_runs_once(&d) && d.circuit.runs()[1].is_empty() {
                path_e.push(l);
            }
            let [m0, m1] = crate::track::net::made(&d);
            let visits_raw = a.line_visits(l);
            let visits: Vec<(u8, RunStop)> = visits_raw
                .chunks_exact(7)
                .map(|c| {
                    let place = if c[5] >= 255.0 { None } else { Some(c[5] as u8) };
                    let pin = if c[6] > 0.5 { Pin::Pinned } else { Pin::Auto };
                    (c[0] as u8, RunStop { node: c[2] as u32, side: c[4] as u8, place, pin, lit: 0, one: false, stop_s: None, serves: c[2] as u32 })
                })
                .collect();
            let made_count = m0.len() + m1.len();
            assert_eq!(visits.len(), made_count, "{label} line {l}: line_visits len {} != made len {made_count}", visits.len());
            for (r, slice) in [(0u8, m0), (1u8, m1)] {
                let got: Vec<(u32, u8, Option<u8>)> = visits.iter().filter(|(vr, _)| *vr == r).map(|(_, s)| (s.node, s.side, s.place)).collect();
                let want: Vec<(u32, u8, Option<u8>)> = slice.iter().map(|s| (s.node, s.side, s.place)).collect();
                assert_eq!(got, want, "{label} line {l} run {r}: visits differ from made");
            }
            let mut first_place: std::collections::HashMap<(u32, u8), Option<u8>> = std::collections::HashMap::new();
            for c in a.line_platforms(l).chunks_exact(7) {
                let (st, side, on, place) = (c[0] as u32, c[1] as u8, c[3] == 1.0, c[4] as u32);
                let fp = *first_place.entry((st, side)).or_insert_with(|| (place < 255).then_some(place as u8));
                if !on {
                    continue;
                }
                assert!(
                    visits.iter().any(|(_, vs)| matches_plat(&a.w.net, vs, st, side, place, fp)),
                    "{label} line {l}: lit platform (st={st}, side={side}, place={place}) has no matching visit"
                );
            }
        }
        eprintln!("T6205 {label}: checked {checked} exact rail lines, path_e={path_e:?}");
        assert!(path_e.is_empty(), "{label}: two-way closed loop(s) with empty stored run 1 (path E): {path_e:?}");
    }
}

/// T-6207 (I-L, sim side): on her Helsinki day-113 save, line 45's ring start circle (863, side 0, place 1) is paired
/// with run 0's closing copy `(0, last)` by `line_platform_visits`, and across every exact line each lit platform row
/// has at least one pair while every pair names a lit row and a non-leave-copy `made` stop.
/// `python trainworld/tools/agent_cargo.py test t6207_her_ring_start_circle_has_its_number -- --ignored --nocapture`
#[test]
#[ignore]
fn t6207_her_ring_start_circle_has_its_number() {
    use crate::track::runs::exact_closed;
    use crate::track::wasm::platforms::PLAT_VISIT_STRIDE;
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/..");
    let helsinki = std::env::var("T6205_SAVE")
        .unwrap_or_else(|_| format!("{root}/../../../artifacts/trainworld/scratch/exactstops/fetched/trainsworld-helsinki-day-113.save"));
    let a = crate::track::wasm::mend::mend_tests::load_real(&helsinki).unwrap_or_else(|| panic!("T6207: no save at {helsinki}"));

    // Premise asserts on line 45 (path D: departing copy is on side 1 place 0, skipped by `lights`, while closing copy lights 863/0/1).
    let d45 = a.w.net.line_data(45).expect("line 45 exists");
    assert!(d45.exact, "line 45 is exact");
    let made45 = crate::track::net::made(&d45);
    assert!(exact_closed(made45[0]), "line 45 run 0 is closed");
    let last = made45[0].len() - 1;
    assert_eq!((made45[0][0].node, made45[0][0].side, made45[0][0].place), (863, 1, Some(0)), "line 45 departing copy");
    assert_eq!((made45[0][last].node, made45[0][last].side, made45[0][last].place), (863, 0, Some(1)), "line 45 closing copy");

    let pairs45_raw = a.line_platform_visits(45);
    let pairs45: Vec<(u32, u8, u32, usize, usize)> = pairs45_raw
        .chunks_exact(PLAT_VISIT_STRIDE)
        .map(|c| (c[0] as u32, c[1] as u8, c[2] as u32, c[3] as usize, c[4] as usize))
        .collect();
    assert!(pairs45.contains(&(863, 0, 1, 0, last)), "line 45 pairs must include (863, 0, 1, 0, {last}): got {pairs45:?}");

    let visits45 = a.line_visits(45);
    eprintln!("T6207 line 45 visits (len {}): {:?}", visits45.len(), visits45);
    eprintln!("T6207 line 45 pairs (len {}): {:?}", pairs45_raw.len(), pairs45_raw);

    let mut checked = 0usize;
    for l in a.w.net.rail_lines() {
        let Some(d) = a.w.net.line_data(l).filter(|d| d.exact) else { continue };
        checked += 1;
        let made = crate::track::net::made(&d);
        let balloon = d.balloon();
        let lit: std::collections::HashSet<(u32, u8, u32)> = a
            .line_platforms(l)
            .chunks_exact(7)
            .filter(|c| c[3] == 1.0)
            .map(|c| (c[0] as u32, c[1] as u8, c[4] as u32))
            .collect();
        let pairs_raw = a.line_platform_visits(l);
        assert_eq!(pairs_raw.len() % PLAT_VISIT_STRIDE, 0, "line {l}: stride mismatch");
        let mut paired: std::collections::HashSet<(u32, u8, u32)> = Default::default();
        for c in pairs_raw.chunks_exact(PLAT_VISIT_STRIDE) {
            let key = (c[0] as u32, c[1] as u8, c[2] as u32);
            let (r, i) = (c[3] as usize, c[4] as usize);
            assert!(lit.contains(&key), "line {l}: pair {key:?} not in lit line_platforms");
            assert!(r < 2 && i < made[r].len(), "line {l}: pair ({r}, {i}) out of made bounds");
            let is_leave = i == 0 && !balloon && exact_closed(made[r]);
            assert!(!is_leave, "line {l}: pair ({r}, {i}) is a leave copy");
            paired.insert(key);
        }
        assert_eq!(paired, lit, "line {l}: lit platforms without pairs or vice versa");
    }
    eprintln!("T6207 Helsinki-113: checked {checked} exact rail lines");
}

/// T-7152: an empty exact line given its first stop by "+ after" with side 2 at a two-sided station stores it as Auto
/// with side < 2 and a place, lights one platform, and has one entry in `line_platform_visits`.
#[test]
fn t7152_exact_unrouted_add_after_side2_fills_one_platform() {
    use crate::track::runs::Pin;
    use crate::track::wasm::platforms::PLAT_VISIT_STRIDE;
    let mut s = crate::track::wasm::test_util::scenes::double_line();
    let l = s.a.new_line_id();
    let mut d = s.a.w.net.line_data(s.line).expect("base line");
    d.stops.clear();
    d.circuit.set_runs(&s.a.w.net, [vec![], vec![]]);
    d.path.clear();
    d.back = None;
    d.exact = true;
    s.a.w.net.set_line(l, Some(d)).expect("store empty exact line");

    assert_eq!(s.a.toggle_stop(l, s.mid), 0, "{}", s.a.issues());
    let runs = s.a.w.net.line_runs(l);
    assert_eq!(runs[0].len(), 1, "one stop stored in run 0: {runs:?}");
    let st = runs[0][0];
    assert_eq!(st.node, s.mid);
    assert_eq!(st.pin, Pin::Auto, "unrouted stop is Auto: {st:?}");
    assert!(st.side < 2 && st.place.is_some(), "exact stop has side and place: {st:?}");

    let lit: Vec<(u32, u8, u32)> = s.a
        .line_platforms(l)
        .chunks_exact(7)
        .filter(|c| c[3] == 1.0)
        .map(|c| (c[0] as u32, c[1] as u8, c[4] as u32))
        .collect();
    assert_eq!(lit.len(), 1, "exactly one platform lit: {lit:?}");
    assert_eq!(lit[0], (s.mid, st.side, st.place.unwrap() as u32));

    let visits: Vec<(u32, u8, u32, usize, usize)> = s.a
        .line_platform_visits(l)
        .chunks_exact(PLAT_VISIT_STRIDE)
        .map(|c| (c[0] as u32, c[1] as u8, c[2] as u32, c[3] as usize, c[4] as usize))
        .collect();
    assert_eq!(visits, vec![(s.mid, st.side, st.place.unwrap() as u32, 0, 0)]);

    // "+ after" that stop, a station no track joins to it: the line has no route, and the stop fills one platform too.
    use crate::track::wasm::test_util::{ends, free, scenes::{piece_near, station_named}};
    let mut a = s.a;
    assert_eq!(a.add_route(&ends(free(0.0, 9000.0), free(3000.0, 9000.0)), &[], 2, false), 0, "{}", a.issues());
    let e = piece_near(&a, 1500.0, 9000.0);
    assert_eq!(a.add_station(2, e, 1500.0, 9000.0, 120, "Apart".into()), 0, "{}", a.issues());
    let apart = station_named(&a, "Apart");
    assert_eq!(a.put_stop_by(l, 0, false, apart, 2, 255), 0, "{}", a.issues());
    assert!(a.line_broken(l));
    let st = *a.w.net.line_runs(l)[0].last().unwrap();
    assert_eq!((st.node, st.pin), (apart, Pin::Auto));
    assert!(st.side < 2 && st.place.is_some(), "exact stop has side and place: {st:?}");
    let lit = a.line_platforms(l).chunks_exact(7).filter(|c| c[0] as u32 == apart && c[3] == 1.0).count();
    assert_eq!(lit, 1, "one platform lit");
}

/// T-7152: her 11:26 Tashkent save (`tashkent-1126.save`, whose unrouted Line 2 had a blank Mirabad St in run 1)
/// loads with every exact stop naming a side and every lit platform carrying a visit entry.
/// `python trainworld/tools/agent_cargo.py test t7152_tashkent_load_fills_blank_exact_stop --ignored --nocapture`
#[test]
#[ignore]
fn t7152_tashkent_load_fills_blank_exact_stop() {
    use crate::track::runs::{exact_stop_blank, lap_start};
    use crate::track::wasm::platforms::PLAT_VISIT_STRIDE;
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/..");
    let save = format!("{root}/../../../artifacts/trainworld/scratch/d-stops/tashkent-1126.save");
    let a = crate::track::wasm::mend::mend_tests::load_real(&save).unwrap_or_else(|| panic!("T7152: no save at {save}"));

    let mut checked = 0usize;
    for l in a.w.net.rail_lines() {
        let Some(d) = a.w.net.line_data(l).filter(|d| d.exact) else { continue };
        checked += 1;
        for r in 0..2 {
            for i in 0..d.circuit.runs()[r].len() {
                if exact_stop_blank(&d.circuit, r, i) {
                    assert!(
                        a.w.net.facing_stand(d.circuit.runs()[r][i].node, i.checked_sub(1).map(|k| d.circuit.runs()[r][k].node), (i + 1 < d.circuit.runs()[r].len()).then(|| d.circuit.runs()[r][i + 1].node)).is_none(),
                        "line {l} run {r}[{i}] still blank despite competing side: {:?}",
                        d.circuit.runs()[r][i]
                    );
                }
            }
        }
        let made = crate::track::net::made(&d);
        let lit: std::collections::HashSet<(u32, u8, u32)> = a
            .line_platforms(l)
            .chunks_exact(7)
            .filter(|c| c[3] == 1.0)
            .map(|c| (c[0] as u32, c[1] as u8, c[4] as u32))
            .collect();
        let pairs_raw = a.line_platform_visits(l);
        let mut paired: std::collections::HashSet<(u32, u8, u32)> = Default::default();
        for c in pairs_raw.chunks_exact(PLAT_VISIT_STRIDE) {
            let key = (c[0] as u32, c[1] as u8, c[2] as u32);
            let (r, i) = (c[3] as usize, c[4] as usize);
            assert!(lit.contains(&key), "line {l}: pair {key:?} not in lit line_platforms");
            assert!(!lap_start(made[r], i), "line {l}: pair ({r}, {i}) starts a lap");
            paired.insert(key);
        }
        assert_eq!(paired, lit, "line {l}: lit platforms without pairs or vice versa");
    }
    assert!(checked > 0, "expected at least one exact rail line in tashkent-1126.save");
    eprintln!("T7152 Tashkent-1126: checked {checked} exact rail lines");
}

/// Trying free platforms at one end never takes the list off the other: two doubles side by side with no way between them,
/// so the pair of the second is out of reach for a line that turns on the first at its other end.
fn a_new_end_leaves_the_other_ends_list() {
    use crate::track::wasm::crossovers::Laid;
    let mut a = api();
    a.set_cash(1e9);
    auto_off(&mut a);
    a.set_route_ways(&[2, 1, 2, 1]);
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(3000.0, 0.0)), &[], 4, false), 0, "{}", a.issues());
    a.set_route_ways(&[]);
    let e = piece(&a, node_near(&a, 0.0, 0.0), node_near(&a, 3000.0, 0.0));
    let [t, w] = [2800.0, 200.0].map(|m| anchor_on_every_track(&mut a, e, m));
    assert_eq!(a.set_station_upgrade(&[t, w], crate::track::upgrades::TERMINAL, true), 0, "{}", a.issues());
    for first in [320.0, 2310.0] {
        for (k, slots) in [[0, 1], [1, 0], [2, 3], [3, 2]].into_iter().enumerate() {
            let from = first + 92.0 * k as f64;
            let track = scenes::piece_near(&a, from, 0.0);
            let [s0, s1] = [from, from + 80.0].map(|x| a.w.net.project(track, x, 0.0).0);
            let plan = a.plan_crossover(track, [s0.min(s1), s0.max(s1)], slots, 3, true, Fit::Normal).expect("a crossover");
            assert_eq!(a.commit(Op::Batch(plan.ops), EditMode::free(false)), 0, "{}", a.issues());
        }
    }
    let l = line(&mut a, &[w, t]);
    a.w.settle_owed();
    let lists = |a: &TrackApi| [0, 1].map(|r| a.w.net.line_runs(l)[r].last().unwrap().lit);
    let own = lists(&a);
    let beside = 0b1111 ^ own[0];
    assert!(own[0] == own[1] && [0b11, 0b1100].contains(&own[0]), "premise: a pair at each end, {own:?}");
    let mut laid = Laid::default();
    assert!(!a.move_end(l, 0, beside, f64::INFINITY, &mut laid));
    assert_eq!(lists(&a), own);
    // (without the other end's list there is a way)
    let mut d = a.w.net.line_data(l).unwrap();
    let last = d.circuit.runs()[1].len() - 1;
    d.circuit.change_stop(1, last, |s| s.lit = 0);
    assert!(a.sketch_line(l, d, &mut laid) && a.move_end(l, 0, beside, f64::INFINITY, &mut laid), "premise: a way there");
    a.unsketch_laid(&mut laid);
}

/// T-8370, Anita's station: a double that widens to 7 tracks, with one crossover before the widening. A click on any platform
/// lays at most the other leg of that crossover, in any order, and trains turn back at the station on all of them. Crossovers
/// built one at a time between the platform tracks cost no platform its way, and with those there nothing is laid.
pub(super) fn a_seven_track_throat_keeps_every_way() {
    use super::crossover_tests::{node_near, on, singles};
    use crate::track::wasm::test_util::{at_node, draw_xo, scenes};
    // (`near`: a plain station right behind the crossover, where trains could turn too)
    // (`built`, or only drawn)
    let scene_as = |near: bool, built: bool| {
        let mut a = api();
        a.set_cash(1e9);
        assert_eq!(a.add_route(&[free(-1250.0, 0.0), free(0.0, 0.0)].concat(), &[], 2, false), 0, "{}", a.issues());
        let joint = node_near(&a, 0.0);
        assert_eq!(a.add_route(&[at_node(&a, joint), free(605.0, 0.0)].concat(), &[], 7, false), 0, "{}", a.issues());
        let (double, fan) = (scenes::piece_near(&a, -900.0, 0.0), scenes::piece_near(&a, 400.0, 0.0));
        assert_eq!(a.add_station(3, double, -1000.0, 0.0, 120, "W".into()), 0, "{}", a.issues());
        if near {
            assert_eq!(a.add_station(3, double, -141.0, 0.0, 100, "Near".into()), 0, "{}", a.issues());
        }
        let e = anchor_on_every_track(&mut a, fan, 347.0);
        let mut d = a.w.net.station_data(e).unwrap();
        d.platform = 120;
        assert_eq!(a.run(Op::Station { node: e, data: Some(d) }), 0, "{}", a.issues());
        draw_xo(&mut a, -774.0, 2.0, -688.0, -2.0);
        draw_xo(&mut a, -79.0, -2.0, -5.0, 2.0);
        assert_eq!(a.set_station_upgrade(&[e], crate::track::upgrades::TERMINAL, true), 0, "{}", a.issues());
        if built {
            assert_eq!(a.construct_all(), 0, "{}", a.issues());
        }
        a.w.settle_owed();
        (a, e)
    };
    let scene = |near: bool| scene_as(near, true);
    let cross = |a: &mut TrackApi, x: [f64; 2], slots: [f64; 2]| {
        let net = &a.w.net;
        let holds = |e: u32| net.edge_ok(e) && net.edge_tracks[e as usize] == 7 && x.iter().all(|&x| net.project(e, x, 0.0).1 < 1.0);
        let fan = (0..net.edge_count() as u32).find(|&e| holds(e)).unwrap();
        let s = x.map(|x| net.project(fan, x, 0.0).0);
        a.set_route_pick(&[fan as f64, slots[0], s[0], fan as f64, slots[1], s[1]]);
        assert_eq!(a.add_route(&x.map(|x| on(fan, x, 0.0)).concat(), &[], 1, false), 0, "{x:?} {slots:?}: {}", a.issues());
        a.set_route_pick(&[]);
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        a.w.settle_owed();
    };
    let ladder = [([5.0, 98.0], [3.0, 4.0]), ([104.0, 204.0], [2.0, 3.0]), ([104.0, 204.0], [4.0, 5.0]), ([224.0, 282.0], [1.0, 2.0]), ([224.0, 282.0], [5.0, 6.0])];
    let line = |a: &mut TrackApi, e: u32| {
        let l = a.new_line_id();
        assert_eq!(a.set_line_with_trains(l, &[node_near(a, -1000.0), e], 4, 2, 0, 0, 0, "Line".into()), 0, "{}", a.issues());
        l
    };
    let end = |a: &TrackApi, l: u32| *a.w.net.line_runs(l)[0].last().unwrap();
    let click = |a: &mut TrackApi, l: u32, e: u32, key: u32, on: bool| {
        if (end(a, l).keys() >> key & 1 == 1) != on {
            assert_eq!(a.platform_stop(l, e, end(a, l).side as u32, key), 0, "{key} {on}: {}", a.issues());
        }
    };
    // what the line laid by the time the player leaves Edit stops, when it runs, on every platform and turning back there
    let left = |a: &mut TrackApi, l: u32, was: &[u32], keys: u16| {
        a.finalize_line_crossovers(l);
        a.w.settle_owed();
        assert_eq!((end(a, l).keys(), a.line_issue(l).as_str()), (keys, ""));
        assert_eq!(a.w.svc.lines[l as usize].ends[0].places() as u32, keys.count_ones());
        let net = &a.w.net;
        let ways = a.end_ways(l)[0].unwrap();
        assert_eq!((ways.keys, ways.work), (keys, keys));
        assert!(net.line_path(l).iter().chain(net.back_path(l).unwrap().iter()).all(|&p| net.node_x[net.path_nodes(p).1 as usize] < 500.0), "past the station");
        let at = |n: u32| net.node_x[n as usize].round();
        singles(a).into_iter().filter(|e| !was.contains(e)).map(|e| [at(net.edge_a[e as usize]), at(net.edge_b[e as usize])]).collect::<Vec<_>>()
    };
    // every platform by itself has a way in and out that turns back before the station
    let all_alone = |a: &TrackApi, l: u32, what: &str| {
        let net = &a.w.net;
        for key in 0..7 {
            let ways = a.w.net.on_platform_alone(l, 0, 1 << key, &net.edit_from(l)).and_then(|x| x.1);
            let ways = ways.unwrap_or_else(|| panic!("{what}: platform {key} lost its way"));
            assert!(ways.iter().flatten().all(|&p| net.node_x[net.path_nodes(p).1 as usize] < 500.0), "{what}: platform {key} past the station");
        }
    };
    let leg = [[-5.0, -79.0]];
    for (near, crossed) in [(false, false), (true, false), (true, true)] {
        for key in 0..7 {
            let (mut a, e) = scene(near);
            if crossed {
                ladder.iter().for_each(|&(x, slots)| cross(&mut a, x, slots));
            }
            let (was, l) = (singles(&a), line(&mut a, e));
            click(&mut a, l, e, key, true);
            (0..7).filter(|&k| k != key).for_each(|k| click(&mut a, l, e, k, false));
            // (the south tracks lead away from the track trains leave by; the one next to it has a built crossover to it)
            let laid = left(&mut a, l, &was, 1 << key);
            assert_eq!(laid.len(), usize::from(key > 3 + u32::from(crossed)), "near {near} crossed {crossed} platform {key} alone: {laid:?}");
            assert!(!crossed || laid.iter().all(|x| *x == leg[0]), "{laid:?}");
        }
    }
    for (near, crossed) in [(false, false), (true, false), (false, true), (true, true)] {
        for order in [[0, 1, 2, 3, 4, 5, 6], [6, 5, 4, 3, 2, 1, 0], [6, 0, 3, 1, 5, 2, 4]] {
            let (mut a, e) = scene(near);
            if crossed {
                ladder.iter().for_each(|&(x, slots)| cross(&mut a, x, slots));
            }
            let (was, l) = (singles(&a), line(&mut a, e));
            order.iter().for_each(|&key| click(&mut a, l, e, key, true));
            let laid = left(&mut a, l, &was, 0b1111111);
            assert_eq!(laid, leg[usize::from(crossed)..], "near {near} crossed {crossed} {order:?}");
            if crossed {
                continue;
            }
            all_alone(&a, l, "lit");
            for (x, slots) in ladder {
                cross(&mut a, x, slots);
                all_alone(&a, l, &format!("near {near} {x:?} {slots:?}"));
                left(&mut a, l, &was, 0b1111111);
            }
        }
    }
    // The same drawn and not built, and built with the platform tracks running both ways.
    for order in [[0, 1, 2, 3, 4, 5, 6], [6, 5, 4, 3, 2, 1, 0], [6, 0, 3, 1, 5, 2, 4]] {
        for both_ways in [false, true] {
            let (mut a, e) = scene_as(true, both_ways);
            if both_ways {
                let fan: Vec<u32> = (0..a.w.net.edge_count() as u32).filter(|&e| a.w.net.edge_ok(e) && a.w.net.edge_tracks[e as usize] == 7).collect();
                let (edges, slots): (Vec<u32>, Vec<u8>) = fan.iter().flat_map(|&e| (0..7).map(move |s| (e, s))).unzip();
                assert_eq!(a.set_tracks_way(&edges, &slots, &vec![3; edges.len()]), 0, "{}", a.issues());
                assert!(!fan.is_empty() && fan.iter().all(|&e| a.w.net.slot_ways(e) == [3; 7]), "premise");
            }
            let (was, l) = (singles(&a), line(&mut a, e));
            order.iter().for_each(|&key| click(&mut a, l, e, key, true));
            assert_eq!(left(&mut a, l, &was, 0b1111111), leg, "both ways {both_ways} {order:?}");
        }
    }
    // A line that turns at the plain station keeps its turn there over the nearest crossover, whichever of the two is a
    // Terminal, which changes no turn.
    let (mut a, e) = scene(true);
    ladder.iter().for_each(|&(x, slots)| cross(&mut a, x, slots));
    let (was, near, l) = (singles(&a), node_near(&a, -141.0), a.new_line_id());
    assert_eq!(a.set_line_with_trains(l, &[near, e], 4, 2, 0, 0, 0, "Line".into()), 0, "{}", a.issues());
    let turns_near = |a: &TrackApi| {
        let net = &a.w.net;
        let all: Vec<_> = net.line_path(l).iter().chain(net.back_path(l).unwrap().iter()).copied().collect();
        let nearest = |e: u32| net.crossover(e).is_some() && net.node_x[net.edge_a[e as usize] as usize].min(net.node_x[net.edge_b[e as usize] as usize]).round() == -79.0;
        all.iter().any(|&p| nearest(path_edge(p))) && all.iter().all(|&p| net.node_x[net.path_nodes(p).1 as usize] > -300.0)
    };
    assert!(turns_near(&a) && singles(&a) == was);
    let table = a.w.net.stubs.clone();
    for on in [true, false] {
        assert_eq!(a.set_station_upgrade(&[near], crate::track::upgrades::TERMINAL, on), 0, "{}", a.issues());
        a.w.settle_owed();
        assert!(a.w.net.stubs == table, "Terminal {on}");
        assert!(turns_near(&a) && a.line_issue(l).is_empty(), "Terminal {on}");
    }
    // A station drawn on the double behind the crossovers takes no way before Construct.
    let (mut a, e) = scene(false);
    let l = line(&mut a, e);
    (0..7).for_each(|key| click(&mut a, l, e, key, true));
    a.finalize_line_crossovers(l);
    ladder.iter().for_each(|&(x, slots)| cross(&mut a, x, slots));
    a_drawn_station_keeps_the_ways(&mut a, l, 7, |a| draw_at(a, -200.0, 120));
    // So one between two crossovers: the further one still serves the platform that needs it. So one on the very end of built
    // track that branches off behind the further one, as old saves have them.
    for on_an_end in [false, true] {
        let mut a = api();
        a.set_cash(1e9);
        assert_eq!(a.add_route(&[free(0.0, 0.0), free(3000.0, 0.0)].concat(), &[], 2, false), 0, "{}", a.issues());
        let trunk = scenes::piece_near(&a, 1500.0, 0.0);
        assert_eq!(a.add_station(3, trunk, 300.0, 0.0, 120, "W".into()), 0, "{}", a.issues());
        let trunk = scenes::piece_near(&a, 1500.0, 0.0);
        assert_eq!(a.add_station(3, trunk, 2880.0, 0.0, 120, "E".into()), 0, "{}", a.issues());
        draw_xo(&mut a, 2420.0, 2.0, 2494.0, -2.0);
        draw_xo(&mut a, 2700.0, -2.0, 2774.0, 2.0);
        let ends = [node_near(&a, 300.0), node_near(&a, 2880.0)];
        assert_eq!(a.set_station_upgrade(&[ends[1]], crate::track::upgrades::TERMINAL, true), 0, "{}", a.issues());
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        a.w.settle_owed();
        let l = a.new_line_id();
        assert_eq!(a.set_line_with_trains(l, &ends, 4, 2, 0, 0, 0, "Line".into()), 0, "{}", a.issues());
        (0..2).for_each(|key| click(&mut a, l, ends[1], key, true));
        a.w.settle_owed();
        a.finalize_line_crossovers(l);
        if !on_an_end {
            a_drawn_station_keeps_the_ways(&mut a, l, 2, |a| draw_at(a, 2597.0, 60));
            continue;
        }
        let fork = on(scenes::piece_near(&a, 2300.0, 0.0), 2300.0, 0.0);
        assert_eq!(a.add_route(&[fork, free(2100.0, -100.0)].concat(), &[], 2, false), 0, "{}", a.issues());
        let end_node = a.route_end();
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        a.w.settle_owed();
        a_drawn_station_keeps_the_ways(&mut a, l, 2, |a| {
            let data = Some(crate::track::net::StationData { built: false, ..crate::track::tests::station_data(end_node, 120) });
            assert_eq!(a.run(Op::Station { node: end_node, data }), 0, "{}", a.issues());
            end_node
        });
    }
}

/// A station of `platform` metres drawn at `x`.
fn draw_at(a: &mut TrackApi, x: f64, platform: u16) -> u32 {
    let e = scenes::piece_near(a, x, 0.0);
    assert_eq!(a.add_station(3, e, x, 0.0, platform, "New".into()), 0, "{}", a.issues());
    *a.last_stations().last().unwrap()
}

/// Running line `l` turns back at its last stop on each of `tracks` platforms alone, and on them all, over built track. That
/// stays as it is while the station that `draw` adds is only drawn, a plain one or a Terminal.
fn a_drawn_station_keeps_the_ways(a: &mut TrackApi, l: u32, tracks: u32, draw: impl Fn(&mut TrackApi) -> u32) {
    use crate::track::net::{path_dir, path_edge, path_key};
    // the pieces and tracks each way runs on
    let ways = |a: &TrackApi| -> Vec<_> {
        let net = &a.w.net;
        let on = |path: &[PathEntry]| path.iter().map(|&p| (path_edge(p), path_dir(p), path_key(p))).collect::<Vec<_>>();
        let mut all = vec![on(net.line_path(l)), on(&net.back_path(l).unwrap())];
        for key in 0..tracks {
            let alone = a.w.net.on_platform_alone(l, 0, 1 << key, &net.edit_from(l)).and_then(|x| x.1);
            all.extend(alone.unwrap_or_else(|| panic!("platform {key} has no way")).iter().map(|p| on(p)));
        }
        all.iter_mut().for_each(|w| w.dedup());
        all
    };
    assert!(a.w.net.line_constructed(l) && a.line_issue(l).is_empty(), "premise: it runs, {} {}", a.w.net.line_constructed(l), a.line_issue(l));
    let was = (ways(a), a.end_ways(l)[0].unwrap().work);
    assert_eq!(was.1.count_ones(), tracks, "premise: every platform works");
    let drawn = draw(a);
    a.w.settle_owed();
    for terminal in [false, true] {
        if terminal {
            assert_eq!(a.set_station_upgrade(&[drawn], crate::track::upgrades::TERMINAL, true), 0, "{}", a.issues());
            a.w.settle_owed();
        }
        assert!(!a.w.net.station_built(drawn));
        assert_eq!((ways(a), a.end_ways(l)[0].unwrap().work), was, "station {drawn} drawn, a Terminal {terminal}");
        assert_eq!(a.line_issue(l), "");
    }
}

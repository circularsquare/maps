//! T-5414 Option A: the one-time cycle mend of a save from before full cycles (notes/T-5414-option-a.md section 4).

use super::*;
use crate::track::save::{LEVEL, OLD_CYCLES};
use crate::track::wasm::test_util::{api_rich as api, auto_off, free, kept_save, node_near};

/// A kept save ([`kept_save`]) by name, or a whole path.
pub(crate) fn load_fixture_save(file: &str) -> Option<(u32, Vec<u8>)> {
    let path = kept_save(file)?;
    let path_str = path.to_str().expect("utf-8 fixture path");
    Some(save_net(path_str).unwrap_or_else(|| panic!("no fixture at {path_str}")))
}

fn load_t7112_fixture(file: &str) -> Option<(TrackApi, u32, u32)> {
    use super::test_util::scenes::station_named;
    let (level, raw) = load_fixture_save(file)?;
    let mut a = TrackApi::new(13.4, 52.52, true);
    a.set_load_level(level);
    assert!(a.load(&raw), "failed to load {file}");
    let west = station_named(&a, "Friesenstraße");
    let east = station_named(&a, "Golßener Straße");
    Some((a, west, east))
}

fn assert_ways_by_pos(before: &TrackApi, after: &TrackApi, skip: &[u32]) {
    use super::test_util::mid_of;
    let (bnet, net) = (&before.w.net, &after.w.net);
    for e in 0..net.edge_count() as u32 {
        if !net.edge_ok(e) || skip.contains(&e) {
            continue;
        }
        let orig = if (e as usize) < bnet.edge_count() && bnet.edge_ok(e) {
            e
        } else {
            let (x, y) = mid_of(after, e);
            (0..bnet.edge_count() as u32)
                .filter(|&p| bnet.edge_ok(p) && bnet.edge_tracks[p as usize] == net.edge_tracks[e as usize])
                .min_by(|&p, &q| bnet.project(p, x, y).1.total_cmp(&bnet.project(q, x, y).1))
                .expect("split half matches an original piece")
        };
        assert_eq!(net.slot_ways(e), bnet.slot_ways(orig), "edge {e} (was {orig}) kept its way");
    }
}

#[test]
fn t7112_her_day55_turns_back_at_friesenstrasse() {
    use crate::track::net::path_edge;
    use crate::track::wasm::stubturn_tests::{all_ways, wrong_way};
    let Some((mut a, west, east)) = load_t7112_fixture("t7112-berlin-day-55.save") else { return };
    a.set_auto_crossovers(false);
    let before = all_ways(&a);
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &[], 4, 2, 0, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
    assert_eq!(a.toggle_stop(l, west), 0, "{}", a.issues());
    assert_eq!(a.toggle_stop(l, east), 0, "{}", a.issues());
    let net = &a.w.net;
    assert!(!a.line_broken(l));
    assert!(net.check_line(l).is_ok(), "{:?}", net.check_line(l));
    let back = net.back_path(l).unwrap();
    let path: Vec<_> = net.line_path(l).iter().chain(&back).copied().collect();
    assert!(path.iter().any(|&p| path_edge(p) == 292 && wrong_way(net, p)), "wrong-way leg on double 292");
    let (fx, fy) = (net.node_x[west as usize], net.node_y[west as usize]);
    let near_west = |e: u32| {
        let (x, y) = super::test_util::mid_of(&a, e);
        (x - fx).hypot(y - fy) < 500.0
    };
    assert!(path.iter().all(|&p| !wrong_way(net, p) || !near_west(path_edge(p)) || path_edge(p) == 292), "wrong-way near Friesenstrasse is only on 292");
    assert_eq!(all_ways(&a), before);
}

#[test]
fn t7112_her_day55_turns_without_her_crossover() {
    use crate::track::net::path_edge;
    use crate::track::wasm::stubturn_tests::{all_ways, wrong_way};
    let Some((mut a, west, east)) = load_t7112_fixture("t7112-berlin-day-55.save") else { return };
    assert_eq!(a.delete_edge(294), 0, "delete her crossover 294: {}", a.issues());
    let before_singles: std::collections::HashSet<u32> = (0..a.w.net.edge_count() as u32)
        .filter(|&e| a.w.net.edge_ok(e) && a.w.net.edge_tracks[e as usize] == 1)
        .collect();
    let before = all_ways(&a);
    a.set_auto_crossovers(true);
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &[], 4, 2, 0, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
    assert_eq!(a.toggle_stop(l, west), 0, "{}", a.issues());
    assert_eq!(a.toggle_stop(l, east), 0, "{}", a.issues());
    let net = &a.w.net;
    assert!(!a.line_broken(l));
    assert!(net.check_line(l).is_ok(), "{:?}", net.check_line(l));
    let back = net.back_path(l).unwrap();
    let path: Vec<_> = net.line_path(l).iter().chain(&back).copied().collect();
    let new_xo: Vec<u32> = (0..net.edge_count() as u32)
        .filter(|&e| net.edge_ok(e) && net.edge_tracks[e as usize] == 1 && !before_singles.contains(&e) && net.stub_crossover(e, 0) && net.crossover(e).is_none())
        .collect();
    assert!(new_xo.is_empty(), "no new crossover laid between her two-way singles: {new_xo:?}");
    assert!(path.iter().any(|&p| path_edge(p) == 292 && wrong_way(net, p)), "wrong-way leg on double 292");
    let (fx, fy) = (net.node_x[west as usize], net.node_y[west as usize]);
    let near_west = |e: u32| {
        let (x, y) = super::test_util::mid_of(&a, e);
        (x - fx).hypot(y - fy) < 500.0
    };
    assert!(path.iter().all(|&p| !wrong_way(net, p) || !near_west(path_edge(p)) || path_edge(p) == 292), "wrong-way near Friesenstrasse is only on 292");
    assert_eq!(all_ways(&a), before);
}

#[test]
fn t7112_her_day56_gets_an_auto_crossover() {
    use crate::track::net::path_edge;
    let Some((mut a, west, east)) = load_t7112_fixture("t7112-berlin-day-56.save") else { return };
    let before_singles: std::collections::HashSet<u32> = (0..a.w.net.edge_count() as u32)
        .filter(|&e| a.w.net.edge_ok(e) && a.w.net.edge_tracks[e as usize] == 1)
        .collect();
    a.set_auto_crossovers(true);
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &[], 4, 2, 0, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
    assert_eq!(a.toggle_stop(l, west), 0, "{}", a.issues());
    assert_eq!(a.toggle_stop(l, east), 0, "{}", a.issues());
    let net = &a.w.net;
    assert!(!a.line_broken(l));
    assert!(net.check_line(l).is_ok(), "{:?}", net.check_line(l));
    let back = net.back_path(l).unwrap();
    let path: Vec<_> = net.line_path(l).iter().chain(&back).copied().collect();
    let new_xo: Vec<u32> = (0..net.edge_count() as u32)
        .filter(|&e| net.edge_ok(e) && net.edge_tracks[e as usize] == 1 && !before_singles.contains(&e) && net.stub_crossover(e, 0) && net.crossover(e).is_none())
        .collect();
    assert_eq!(new_xo.len(), 1, "one new auto crossover joins her two legs: {new_xo:?}");
    let path_edges: Vec<u32> = path.iter().map(|&p| path_edge(p)).collect();
    assert!(path.iter().any(|&p| path_edge(p) == new_xo[0]), "line runs over the new crossover {}; path edges: {path_edges:?}", new_xo[0]);

    let (mut b, west, east) = load_t7112_fixture("t7112-berlin-day-56.save").unwrap();
    assert_ways_by_pos(&b, &a, &new_xo);
    b.set_auto_crossovers(false);
    b.auto_turnbacks = false;
    let l = b.new_line_id();
    assert_eq!(b.set_line_with_trains(l, &[], 4, 2, 0, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", b.issues());
    assert_eq!(b.toggle_stop(l, west), 0, "{}", b.issues());
    assert_ne!(b.toggle_stop(l, east), 0, "auto off refuses with a crossover offer");
    assert!(b.issue_kinds().contains("NeedCrossovers"), "expected NeedCrossovers, got: {}", b.issue_kinds());
    assert!(!b.issue_kinds().contains("LinePath"), "not LinePath: {}", b.issue_kinds());
}

#[test]
fn t7112_her_day56_crossover_changes_no_way() {
    use crate::track::net::path_edge;
    use crate::track::wasm::test_util::{at_node, ends};
    let Some((before, _, _)) = load_t7112_fixture("t7112-berlin-day-56.save") else { return };
    let (mut a, west, east) = load_t7112_fixture("t7112-berlin-day-56.save").unwrap();
    a.set_route_kind(3);
    assert_eq!(a.add_route(&ends(at_node(&a, 354), at_node(&a, 355)), &[], 1, false), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let xo = super::test_util::scenes::piece_between(&a, 354, 355);
    assert_ways_by_pos(&before, &a, &[xo]);
    a.set_auto_crossovers(false);
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &[], 4, 2, 0, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
    assert_eq!(a.toggle_stop(l, west), 0, "{}", a.issues());
    assert_eq!(a.toggle_stop(l, east), 0, "{}", a.issues());
    let net = &a.w.net;
    assert!(!a.line_broken(l));
    assert!(net.check_line(l).is_ok(), "{:?}", net.check_line(l));
    let back = net.back_path(l).unwrap();
    assert!(net.line_path(l).iter().chain(&back).any(|&p| path_edge(p) == xo), "line runs over drawn crossover {xo}");
    assert_ways_by_pos(&before, &a, &[xo]);
    // T-7219 fixture branch-and-delete check (folded into R12's existing test; R12 is at MAX_TESTS = 5).
    t7219_her_day56_branch_and_delete_change_no_way();
}

fn t7219_her_day56_branch_and_delete_change_no_way() {
    use crate::track::wasm::test_util::{at_node, ends, free};
    let (before, _, _) = load_t7112_fixture("t7112-berlin-day-56.save").expect("t7112-berlin-day-56.save fixture missing");
    let (mut a, _, _) = load_t7112_fixture("t7112-berlin-day-56.save").unwrap();
    let (nx, ny) = (a.w.net.node_x[354], a.w.net.node_y[354]);
    let before_edges: std::collections::HashSet<u32> =
        (0..a.w.net.edge_count() as u32).filter(|&e| a.w.net.edge_ok(e)).collect();
    a.set_route_kind(3);
    assert_eq!(a.add_route(&ends(at_node(&a, 354), free(nx + 220.0, ny + 180.0)), &[], 1, false), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let added: Vec<u32> = (0..a.w.net.edge_count() as u32)
        .filter(|&e| a.w.net.edge_ok(e) && !before_edges.contains(&e))
        .collect();
    assert!(!added.is_empty(), "branch laid");
    assert_ways_by_pos(&before, &a, &added);
    assert_eq!(a.delete_pieces(&added, &[]), 0, "{}", a.issues());
    assert_ways_by_pos(&before, &a, &[]);
}

#[test]
#[ignore]
fn t6299_old_save_end_without_room_runs() {
    let path = std::env::var("T6179_SAVE").expect("pass the Korea day-1737 save with --save");
    std::thread::Builder::new()
        .stack_size(256 << 20)
        .spawn(move || {
            TrackApi::disable_reuse_check_for_timing();
            let (level, bytes) = save_net(&path).unwrap();
            let saved = crate::track::save::decode_at(super::super::saves::split_eras(&bytes).0, level).unwrap();
            let l = 24;
            let trains = saved.line_trains[l as usize];
            // The line's trains per hour by slot at its saved train counts, with both ends turning past the junctions.
            let tph = [11.14015, 5.589867, 11.110845, 5.6116123, 2.8108625];
            drop(saved);
            let a = load_real_bytes(&path, level, &bytes);
            assert!(a.load_mended().contains(&l) && !a.line_broken(l));
            let net = &a.w.net;
            let back = net.back_path(l).unwrap();
            let cycle: Vec<_> = net.line_path(l).iter().chain(back.iter()).copied().collect();
            for s in [1998, 2435] {
                let mut moves = cycle.iter().copied().zip(cycle.iter().copied().cycle().skip(1));
                let (p, q) = moves.find(|&(p, q)| net.stub_w(p, q).is_some_and(|w| w.r == s && w.slow_s == 0.0))
                    .unwrap_or_else(|| panic!("line {l} has no short stub turn at {s}"));
                eprintln!("line {l} end {s}: crossover move {p:?} -> {q:?}");
            }
            assert_eq!(a.w.net.line_trains[l as usize], trains);
            assert_eq!(a.w.net.line_tph[l as usize], tph);
            assert!(a.w.net.line_breaks(l).is_empty());
        })
        .unwrap()
        .join()
        .unwrap();
}

fn edges(a: &TrackApi) -> usize {
    (0..a.w.net.edge_count() as u32).filter(|&e| a.w.net.edge_ok(e)).count()
}

const OLD_TRAINS: [u32; 3] = [4, 2, 0];

fn assert_mended_trains(a: &TrackApi) {
    use crate::track::wasm::service::{HELD_CAP, HELD_STRIDE};
    let held = a.line_held(0);
    let expected = std::array::from_fn(|row| {
        let cap = held[row * HELD_STRIDE + HELD_CAP] as u32;
        if cap == 0 { OLD_TRAINS[row] } else { OLD_TRAINS[row].min(cap) }
    });
    assert_eq!(a.w.net.line_trains[0], Some(expected), "saved trains up to the repaired line's cap");
}

/// Line `l` along `stops` as a save from before full cycles holds it: on the track as drawn, no crossover laid for it.
pub(crate) fn old_line(a: &mut TrackApi, l: u32, stops: &[u32]) {
    let d = crate::track::tests::line_data(&a.w, stops, l, Some(OLD_TRAINS));
    assert!(a.w.sketch(Op::Line { id: l, data: Some(d) }, false).is_ok());
    a.w.reload();
}

/// Double track at `y` from 0 to 4000 with stations at 800 and 3200 (auto-crossovers off: nothing laid).
fn double_at(a: &mut TrackApi, y: f64) -> [u32; 2] {
    assert_eq!(a.add_route(&[free(0.0, y), free(4000.0, y)].concat(), &[], 2, false), 0, "{}", a.issues());
    let e = (0..a.w.net.edge_count() as u32).filter(|&e| a.w.net.edge_ok(e)).find(|&e| (a.w.net.node_y[a.w.net.edge_a[e as usize] as usize] - y).abs() < 1.0).unwrap();
    assert_eq!(a.add_station(3, e, 800.0, y, 120, "W".into()), 0, "{}", a.issues());
    assert_eq!(a.add_station(3, e, 3200.0, y, 120, "E".into()), 0, "{}", a.issues());
    [node_near(a, 800.0, y), node_near(a, 3200.0, y)]
}

/// An old line `0` with no way to turn, and line 1, a running line built as today's game builds it, saved.
fn old_save() -> (Vec<u8>, TrackApi) {
    let mut a = api();
    a.set_auto_crossovers(false);
    let m = double_at(&mut a, 0.0);
    old_line(&mut a, 0, &m);
    a.set_auto_crossovers(true);
    let v = double_at(&mut a, 20_000.0);
    assert_eq!(a.set_line_with_trains(1, &v, 4, 2, 0, 30.0, 180.0, 0, 0, "V".into()), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert!(a.line_broken(0) && !a.line_broken(1), "line 0 has no turn, line 1 runs");
    (a.save(), a)
}

fn old_partway_turn() -> TrackApi {
    let (_, mut a) = old_save();
    let mut d = a.w.net.line_data(0).unwrap();
    let from_end = crate::track::net::with_part(d.path[0], 0);
    d.path.splice(..0, [a.w.net.partner_entry(from_end).unwrap(), from_end]);
    a.w.net.set_line(0, Some(d)).unwrap();
    a
}

#[test]
fn t6336_old_line_reversing_onto_the_other_track_is_mended() {
    let mut a = old_partway_turn();
    let bytes = a.save();

    let mut current = api();
    current.set_load_level(LEVEL);
    assert!(current.load(&bytes));
    assert!(matches!(current.w.net.check_line(0), Err(Issue::LinePath { .. })));
    assert!(current.load_mended().is_empty());

    let mut b = api();
    b.set_load_level(OLD_CYCLES);
    assert!(b.load(&bytes));
    assert_eq!(b.load_mended(), [0]);
    assert!(!b.line_broken(0) && b.w.net.check_line(0).is_ok());
    assert_eq!(b.w.net.line_stops(0), a.w.net.line_stops(0));
    assert_mended_trains(&b);
    assert_eq!(b.w.net.line_path(1), a.w.net.line_path(1));
    assert_eq!(b.w.net.line_back[1], a.w.net.line_back[1]);
    assert_eq!(b.w.net.line_runs(1), a.w.net.line_runs(1));
    assert!(!b.line_broken(1));

    // A crossover cannot reach a stop on the disconnected line.
    let mut d = a.w.net.line_data(0).unwrap();
    d.stops[1] = a.w.net.line_stops(1)[1];
    a.w.net.set_line(0, Some(d)).unwrap();
    let mut b = api();
    b.set_load_level(OLD_CYCLES);
    assert!(b.load(&a.save()));
    assert!(b.line_broken(0) && b.load_mended().is_empty());
    assert!(b.load_changes(&[]).is_empty(), "no crossover is laid for the disconnected line");
    assert_eq!(b.load_changes(&[0]), [0, 0, 0], "it ran and now has no route");
}

// Inspect the fill before TrackApi takes its list for the relay.
fn load_fill(bytes: &[u8], level: u32) -> TrackWorld {
    let mut net = crate::track::save::decode_at(super::super::saves::split_eras(bytes).0, level).unwrap();
    net.cycle_lenient = level <= OLD_CYCLES;
    TrackWorld::loaded(net, false)
}

fn assert_no_more_turns(net: &Network, l: u32) {
    let inp = crate::track::net::CycleInput::line(net, l, crate::track::net::View::Planned).unwrap();
    let mut turns = crate::track::net::Candidates::turnbacks();
    let proposal = net.propose_cycle(&inp.runs(), &mut turns).unwrap();
    assert!(proposal.laid.is_empty(), "line {l} still wants {:?}", proposal.laid);
}

#[test]
fn t6400_load_routed_line_gets_the_edit_crossovers() {
    use crate::track::wasm::stubturn_tests::{double, draw_xo, station};
    let track = || {
        let mut a = double(8000.0, false);
        let stops = [station(&mut a, 2500.0, "W"), station(&mut a, 5500.0, "E")];
        draw_xo(&mut a, 500.0, 2.0, 350.0, -2.0);
        draw_xo(&mut a, 7500.0, -2.0, 7650.0, 2.0);
        (a, stops)
    };
    let (mut a, stops) = track();
    old_line(&mut a, 0, &stops);
    a.set_auto_crossovers(true);
    a.auto_turnbacks = true;
    let v = double_at(&mut a, 20_000.0);
    assert_eq!(a.set_line_with_trains(1, &v, 4, 2, 0, 30.0, 180.0, 0, 0, "V".into()), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let cost = |net: &Network| {
        let inp = crate::track::net::CycleInput::line(net, 0, crate::track::net::View::Planned).unwrap();
        net.route_cycle(&inp.runs()).unwrap().cost_s
    };
    a.w.net.update_line_runs(0, |runs| runs[0].last_mut().unwrap().pin = crate::track::runs::Pin::Pinned);
    let pinned = pins(&a.w.net.line_data(0).unwrap());
    assert!(!pinned.is_empty());
    let far = cost(&a.w.net);
    // old_line reloads the fixture, so omit the return at the save boundary.
    let back = a.w.net.line_back[0].take();
    let bytes = a.save();
    a.w.net.line_back[0] = back;
    let fill = load_fill(&bytes, OLD_CYCLES);
    assert_eq!(fill.load_routed, [0]);
    let saved = fill.net.line_data(1).unwrap();
    assert!(saved.back.is_some());

    let mut off = api();
    auto_off(&mut off);
    off.set_load_level(OLD_CYCLES);
    assert!(off.load(&bytes));
    assert_eq!(edges(&off), edges(&a));
    assert!(!off.line_broken(0));
    assert_eq!(pins(&off.w.net.line_data(0).unwrap()), pinned);
    assert_eq!(cost(&off.w.net), far);

    let mut b = api();
    b.set_load_level(OLD_CYCLES);
    assert!(b.load(&bytes));
    assert!(b.load_mended().is_empty());
    assert!(b.load_changes(&[]).is_empty(), "the relay is not an old-save mend");
    let net = &b.w.net;
    assert!(!b.line_broken(0) && net.check_line(0).is_ok());
    assert_eq!(pins(&net.line_data(0).unwrap()), pinned);
    assert_eq!(net.line_data(1).unwrap(), saved);
    let crossings = |n: &Network| {
        let mut pairs = Vec::new();
        for e in (0..n.edge_count() as u32).filter(|&e| n.is_crossover_single(e)) {
            let mut ends = [n.edge_a[e as usize], n.edge_b[e as usize]].map(|k| (n.node_x[k as usize], n.node_y[k as usize]));
            if ends.iter().all(|&(_, y)| y.abs() < 5.0) {
                ends.sort_by(|a, b| a.0.total_cmp(&b.0));
                pairs.push(ends);
            }
        }
        pairs.sort_by(|a, b| a[0].0.total_cmp(&b[0].0));
        pairs
    };
    let loaded = crossings(net);
    let (mut edit, stops) = track();
    edit.set_auto_crossovers(true);
    assert_eq!(edit.set_line_with_trains(0, &stops, 4, 2, 0, 30.0, 180.0, 0, 0, "L0".into()), 0, "{}", edit.issues());
    let fresh = crossings(&edit.w.net);
    assert_eq!(loaded.len(), fresh.len(), "{loaded:?} vs {fresh:?}");
    for (&(x, y), &(u, v)) in loaded.iter().flatten().zip(fresh.iter().flatten()) {
        assert!((x - u).hypot(y - v) <= 5.0, "{loaded:?} vs {fresh:?}");
    }
    assert!(cost(net) < far);
    assert_no_more_turns(net, 0);
    assert_settled("relayed", &mut b);
}

pub(crate) fn open_balloon() -> TrackApi {
    let (w, [s, m, _, k]) = crate::track::tests::balloon_fixture();
    let mut a = api();
    a.w = w;
    a.set_auto_crossovers(false);
    old_line(&mut a, 0, &[s, m, k, m, s]);
    assert!(a.line_broken(0));
    assert_eq!(a.w.net.check_line(0), Err(Issue::NoWayBack { line: 0 }));
    a
}

#[test]
fn t6270_a_balloon_that_cannot_turn_at_its_first_stop_is_broken() {
    let a = open_balloon();
    let net = &a.w.net;
    let path = net.line_path(0);
    assert_eq!(net.runs_gap(true, [path, &[]]), Some((0, path.len() - 1)));
    assert_eq!(net.line_gap(net.line_runs(0), path, &[]), Some((0, path.len() - 1)));
}

// ---- the real saves (notes/T-5414-option-a.md section 4.1-4.2) ----

/// A gzip stream's data (RFC 1952 around RFC 1951), for reading game saves in tests.
fn gunzip(b: &[u8]) -> Vec<u8> {
    assert_eq!(&b[..3], &[0x1f, 0x8b, 8], "not gzip");
    let flags = b[3];
    let mut pos = 10;
    if flags & 4 != 0 {
        pos += 2 + u16::from_le_bytes([b[pos], b[pos + 1]]) as usize;
    }
    for f in [8, 16] {
        if flags & f != 0 {
            while b[pos] != 0 {
                pos += 1;
            }
            pos += 1;
        }
    }
    if flags & 2 != 0 {
        pos += 2;
    }
    inflate(&b[pos..])
}

struct Bits<'a> {
    d: &'a [u8],
    pos: usize,
    buf: u32,
    cnt: u32,
}

impl Bits<'_> {
    fn get(&mut self, n: u32) -> u32 {
        while self.cnt < n {
            self.buf |= (self.d[self.pos] as u32) << self.cnt;
            self.pos += 1;
            self.cnt += 8;
        }
        let v = self.buf & ((1u32 << n) - 1);
        (self.buf, self.cnt) = (if n == 32 { 0 } else { self.buf >> n }, self.cnt - n);
        v
    }

    fn sym(&mut self, h: &(Vec<i32>, Vec<i32>)) -> usize {
        let (mut code, mut first, mut index) = (0i32, 0i32, 0i32);
        for len in 1..16 {
            code |= self.get(1) as i32;
            let count = h.0[len];
            if code - first < count {
                return h.1[(index + code - first) as usize] as usize;
            }
            index += count;
            first = (first + count) << 1;
            code <<= 1;
        }
        panic!("bad code")
    }
}

/// Canonical Huffman code (counts per length, symbols by code) from code lengths.
fn huff(lens: &[u8]) -> (Vec<i32>, Vec<i32>) {
    let mut count = vec![0i32; 16];
    for &l in lens {
        count[l as usize] += 1;
    }
    count[0] = 0;
    let mut offs = vec![0i32; 16];
    for l in 1..15 {
        offs[l + 1] = offs[l] + count[l];
    }
    let mut sym = vec![0i32; lens.len()];
    for (s, &l) in lens.iter().enumerate() {
        if l != 0 {
            sym[offs[l as usize] as usize] = s as i32;
            offs[l as usize] += 1;
        }
    }
    (count, sym)
}

fn inflate(d: &[u8]) -> Vec<u8> {
    const LB: [usize; 29] = [3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258];
    const LE: [u32; 29] = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0];
    const DB: [usize; 30] = [1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577];
    const DE: [u32; 30] = [0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13];
    const ORDER: [usize; 19] = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];
    let (mut s, mut out) = (Bits { d, pos: 0, buf: 0, cnt: 0 }, Vec::new());
    loop {
        let last = s.get(1);
        let kind = s.get(2);
        if kind == 0 {
            (s.buf, s.cnt) = (0, 0);
            let n = u16::from_le_bytes([d[s.pos], d[s.pos + 1]]) as usize;
            out.extend_from_slice(&d[s.pos + 4..s.pos + 4 + n]);
            s.pos += 4 + n;
        } else {
            let (lit, dist) = if kind == 1 {
                let mut l = [8u8; 288];
                l[144..256].fill(9);
                l[256..280].fill(7);
                (huff(&l), huff(&[5u8; 30]))
            } else {
                let (nlen, ndist, ncode) = (s.get(5) as usize + 257, s.get(5) as usize + 1, s.get(4) as usize + 4);
                let mut cl = [0u8; 19];
                for &o in &ORDER[..ncode] {
                    cl[o] = s.get(3) as u8;
                }
                let ch = huff(&cl);
                let mut lens = vec![];
                while lens.len() < nlen + ndist {
                    match s.sym(&ch) {
                        x @ 0..=15 => lens.push(x as u8),
                        16 => {
                            let p = *lens.last().unwrap();
                            lens.extend(std::iter::repeat(p).take(3 + s.get(2) as usize));
                        }
                        17 => lens.extend(std::iter::repeat(0).take(3 + s.get(3) as usize)),
                        _ => lens.extend(std::iter::repeat(0).take(11 + s.get(7) as usize)),
                    }
                }
                (huff(&lens[..nlen]), huff(&lens[nlen..]))
            };
            loop {
                let x = s.sym(&lit);
                if x < 256 {
                    out.push(x as u8);
                } else if x == 256 {
                    break;
                } else {
                    let len = LB[x - 257] + s.get(LE[x - 257]) as usize;
                    let ds = s.sym(&dist);
                    let back = DB[ds] + s.get(DE[ds]) as usize;
                    let at = out.len() - back;
                    for i in 0..len {
                        out.push(out[at + i]);
                    }
                }
            }
        }
        if last == 1 {
            return out;
        }
    }
}

/// A game save's level and network bytes (`checks/save_net.py`), as the game loads them: converted only where they are
/// not in the Mercator frame yet, since writing a save again finds its bundles again too.
pub(crate) fn save_net(path: &str) -> Option<(u32, Vec<u8>)> {
    let b = gunzip(&std::fs::read(path).ok()?);
    assert_eq!(&b[..4], b"TWG1");
    let n = u32::from_le_bytes(b[4..8].try_into().unwrap()) as usize;
    let head = std::str::from_utf8(&b[8..8 + n]).unwrap();
    let level = head.split("\"level\":").nth(1).map_or(0, |t| t.trim_start().chars().take_while(|c| c.is_ascii_digit()).collect::<String>().parse().unwrap_or(0));
    let raw = b[8 + n..].to_vec();
    let moved = if crate::track::save::is_merc(&raw) { vec![] } else { TrackApi::convert_save_frame(&raw, 2) };
    Some((level, if moved.is_empty() { raw } else { moved }))
}

fn assert_pushes_kept(name: &str, saved: &Network, net: &Network, n: u32) {
    use crate::track::ends::MEET_M;
    let mut remaining = net.stored_spread(n).to_vec();
    for p in saved.stored_spread(n) {
        // A turnback repair can split the host repeatedly. Each overlapping part must carry the
        // same push, with both platform bounds expressed from that part's start.
        let end = saved.edge_b[p.piece as usize];
        let mut part = p.piece;
        let mut start = 0.0;
        loop {
            let b = net.edge_b[part as usize];
            let stop = if b == end {
                saved.edge_len[p.piece as usize]
            } else {
                saved.project(p.piece, net.node_x[b as usize], net.node_y[b as usize]).0
            };
            assert!(stop > start, "{name} station {n} piece {part} does not advance on {}", p.piece);
            if start < p.s[1] + p.l[1] && stop > p.s[0] - p.l[0] {
                let i = remaining.iter().position(|q| {
                    q.piece == part && q.key == p.key && q.d == p.d && q.l == p.l && q.v == p.v
                        && if part == p.piece { q.s == p.s } else {
                            (0..2).all(|k| (q.s[k] + start - p.s[k]).abs() <= MEET_M)
                        }
                }).unwrap_or_else(|| panic!("{name} station {n} missing {p:?} on {part} at {start} m, remaining {remaining:?}"));
                remaining.swap_remove(i);
            }
            if b == end {
                break;
            }
            let slot = net.edge_recs[part as usize].slot_of(p.key).unwrap();
            let (next, w, _) = net.track_partner_past_crossover(part, 1, slot as usize)
                .unwrap_or_else(|| panic!("{name} station {n} lost continuation of {part} at {b}"));
            assert_eq!(w, 0, "{name} station {n} reversed continuation of {part}");
            part = next;
            start = stop;
        }
    }
    assert!(remaining.is_empty(), "{name} station {n} unexpected pushes {remaining:?}");
}

fn met_old_joins(before: &Network, net: &Network) -> std::collections::HashMap<(u32, u8), Vec<usize>> {
    use crate::track::ends::LEAD_M;
    let eases_of = |n: &Network, e: u32, k: u8| -> Vec<_> {
        n.edge_recs[e as usize].eases().iter().filter(|r| r.key == k).copied().collect()
    };
    let mut met: std::collections::HashMap<(u32, u8), Vec<usize>> = std::collections::HashMap::new();
    for n in (0..net.node_count() as u32).filter(|&n| net.node_ok(n) && net.port_count(n) >= 2 && before.node_ok(n)) {
        let ends = net.node_ends(n);
        let before_ends = before.node_ends(n);
        let find = |id| ends.iter().find(|x| x.at.id == id && net.edge_tracks[x.edge as usize] >= 2);
        for &(a, b) in net.conns_at(n) {
            let (Some(ea), Some(eb)) = (find(a), find(b)) else { continue };
            if (net.end_pos_m(n, ea).node_left_m() - net.end_pos_m(n, eb).node_left_m()).abs() > LEAD_M {
                continue;
            }
            let key_of = |edge: u32, slot: usize| net.edge_recs[edge as usize].recs()[slot].key;
            let (ka, kb) = (key_of(ea.edge, ea.slot), key_of(eb.edge, eb.slot));
            let before_end = |edge, w, key| before_ends.iter().find(|x| {
                x.edge == edge && x.w == w && before.edge_recs[edge as usize].recs()[x.slot].key == key
            });
            if let (Some(sa), Some(sb)) = (before_end(ea.edge, ea.w, ka), before_end(eb.edge, eb.w, kb)) {
                if (before.end_pos_m(n, sa).node_left_m() - before.end_pos_m(n, sb).node_left_m()).abs() > LEAD_M {
                    for (e, w, k) in [(ea.edge, ea.w, ka), (eb.edge, eb.w, kb)] {
                        if eases_of(net, e, k) != eases_of(before, e, k) {
                            let ws = met.entry((e, k)).or_default();
                            if !ws.contains(&w) {
                                ws.push(w);
                            }
                        }
                    }
                }
            }
        }
    }
    met
}

fn assert_load_rails(name: &str, stage: &str, before: &Network, after: &Network, skip: &std::collections::HashMap<(u32, u8), Vec<usize>>) {
    use crate::track::ends::MEET_M;
    use crate::track::invariants::RAIL_KEPT_M;
    use crate::track::wasm::tests::offset_tests::snapshot_rails;
    let rails: std::collections::HashMap<_, _> = snapshot_rails(after, 5.0).into_iter()
        .map(|(e, k, pts)| ((e, k), pts)).collect();
    for (e, k, pts) in snapshot_rails(before, 5.0) {
        let i = e as usize;
        let rail = rails.get(&(e, k)).unwrap_or_else(|| panic!("{name} {stage} missing piece {e} key {k}"));
        if &pts == rail {
            continue;
        }
        // A crossover repair can leave the host id on just the first part of the original rail.
        let span = |net: &Network| (net.edge_a[i], net.edge_b[i], net.edge_len[i]);
        let split = stage == "repaired" && span(before) != span(after);
        let mut parts = vec![e];
        if split {
            parts.extend(rails.keys().filter_map(|&(p, key)| (key == k && !before.edge_ok(p)).then_some(p)));
        }
        // A split re-fits corners within FIT_TOL (10 mm = RAIL_KEPT_M), which can shift an endpoint along its tangent.
        let limit = if split { RAIL_KEPT_M } else { MEET_M };
        // Splitting shifts the sample grid, so a chord between samples can miss the unchanged curve by over 1 mm.
        let check_pts: Vec<[f64; 2]> = match skip.get(&(e, k)) {
            None => pts,
            Some(eased_ends) => (0..2)
                .filter(|w| !eased_ends.contains(w))
                .filter_map(|w| if w == 0 { pts.first() } else { pts.last() }.copied())
                .collect(),
        };
        for p in check_pts {
            let m = parts.iter().map(|&part| {
                let (s, _) = after.project(part, p[0], p[1]);
                let (x, y, _) = after.track_pos_at(part, k, s);
                (x - p[0]).hypot(y - p[1])
            }).fold(f64::INFINITY, f64::min) / after.k_at(p[1]);
            assert!(m < limit, "{name} {stage} piece {e} key {k} moved {m} m at {p:?}, span {:?} -> {:?}, eases {:?} -> {:?}",
                span(before), span(after), before.edge_recs[i].eases(), after.edge_recs[i].eases());
        }
    }
}

#[test]
#[ignore]
fn t6518_held_saves_keep_station_pushes() {
    use crate::track::save::{decode_at, ENDS_LEVEL, OLD_NODE_STATIONS, STORED_JOINS_LEVEL};
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/../../../../artifacts/trainworld/held-saves/saves");
    let mut helsinki = false;
    let mut checked = 0;
    for file in std::fs::read_dir(root).unwrap() {
        let path = file.unwrap().path();
        let (level, bytes) = save_net(path.to_str().unwrap()).unwrap();
        let bytes = &bytes;
        let name = &format!("{} level {level}", path.file_name().unwrap().to_str().unwrap());
        if level <= OLD_NODE_STATIONS || level >= STORED_JOINS_LEVEL {
            continue;
        }
        let mut saved = decode_at(bytes, level).unwrap();
        saved.touch_all();
        let t = saved.take_touch();
        saved.derive(&t);
        let world = load_fill(bytes, level);
        if path.ends_with("trainsworld-helsinki-day-75.save") {
            // The extension must take the ramp even when the station piece comes first.
            for key in [0, 1] {
                let station = saved.rail(441, key);
                let want = station.stored_at(station.len()).own_line_m();
                for (e, s) in [(441, world.net.edge_len[441]), (442, 0.0)] {
                    let got = world.net.track_off_at(e, key, s).own_line_m();
                    assert!((got - want).abs() < 1e-3, "{name} piece {e} key {key}: {got} m instead of {want} m");
                }
            }
            helsinki = true;
        }
        let api = load_real_bytes(name, level, bytes);
        let net = &api.w.net;
        let unmet = net.unmet_joins(&net.stored_joins(), crate::track::ends::LEAD_M);
        assert!(unmet.is_empty(), "{name} unmet 2+ joins: {unmet:?}");
        let empty = std::collections::HashMap::new();
        let met = met_old_joins(&world.net, net);
        if level >= ENDS_LEVEL {
            saved.store_linked_ends();
            let met_saved = met_old_joins(&saved, net);
            for n in (0..saved.node_count() as u32).filter(|&n| saved.node_ok(n) && saved.is_station(n)) {
                assert_eq!(world.net.stored_spread(n), saved.stored_spread(n), "{name} station {n}");
                assert_pushes_kept(name, &saved, net, n);
            }
            for e in (0..saved.edge_count()).filter(|&e| saved.edge_ok(e as u32)) {
                assert!(net.edge_ok(e as u32), "{name} missing piece {e}");
                let kept = |r: &&crate::track::lateral::TrackEase| !met_saved.contains_key(&(e as u32, r.key));
                let got: Vec<_> = net.edge_recs[e].eases().iter().filter(kept).collect();
                let want: Vec<_> = saved.edge_recs[e].eases().iter().filter(kept).collect();
                assert_eq!(got, want, "{name} piece {e}");
            }
            assert_load_rails(name, "stored", &saved, &world.net, &empty);
            checked += 1;
        }
        assert_load_rails(name, "repaired", &world.net, net, &met);
    }
    assert!(helsinki, "missing Helsinki day 75 before stored ends");
    assert!(checked > 0, "no held saves with old stored ramps");
}

/// A game save at `path` loaded at its header level as the game loads it, None where there is no such file.
pub(crate) fn load_real(path: &str) -> Option<TrackApi> {
    load_real_at(path, None)
}

pub(crate) fn load_real_at(path: &str, override_level: Option<u32>) -> Option<TrackApi> {
    let (level, raw) = save_net(path)?;
    Some(load_real_bytes(path, override_level.unwrap_or(level), &raw))
}

fn load_real_bytes(path: &str, level: u32, bytes: &[u8]) -> TrackApi {
    let mut a = TrackApi::new(-73.985, 40.758, true);
    a.set_load_level(level);
    assert!(a.load(bytes), "{path} loads");
    a
}

/// Every I1, I2 and I5 break of a loaded network, as text.
pub(crate) fn load_breaks(a: &TrackApi) -> Vec<String> {
    let mut out: Vec<String> = a.invariant_lines().into_iter().flat_map(|l| a.w.net.line_breaks(l)).map(|b| format!("{} line {} node {}: {}", b.inv, b.line, b.node, b.detail)).collect();
    out.extend(super::polylines::polylines_tests::i5_breaks(a).1.into_iter().map(|g| format!("I5 {g}")));
    out
}

fn city_saves() -> Vec<(&'static str, String)> {
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/..");
    let tallinn = std::env::var("T5531_TALLINN").unwrap_or_else(|_| format!("{root}/../../../artifacts/trainworld/tallinn-repro-day77.save"));
    let nyc = kept_save("T-007-real-nyc.save").map(|p| ("NYC", p.to_string_lossy().into_owned()));
    nyc.into_iter().chain([("Tallinn", tallinn)]).collect()
}

#[test]
#[ignore]
fn t6592_real_saves_two_track_strokes() {
    use super::polylines::{crossover_spans, mid_chainages, neighbouring_tracks, same_window, LINE_PAIR, LINE_PT_STRIDE, LINE_STRIDE, LINE_STROKE};
    use crate::track::params::PAIR_COVER_M;
    use crate::track::drawn::SAME_S;
    let leeds = std::env::var("T7008_SAVE").unwrap_or_else(|_| {
        let in_tree = concat!(env!("CARGO_MANIFEST_DIR"), "/../../../../artifacts/trainworld/scratch/t6904/trainsworld-leeds-day-2.save");
        if std::path::Path::new(in_tree).exists() {
            in_tree.to_string()
        } else {
            concat!(env!("CARGO_MANIFEST_DIR"), "/../../artifacts/trainworld/scratch/t6904/trainsworld-leeds-day-2.save").to_string()
        }
    });
    let mut saves = city_saves();
    saves.push(("Leeds", leeds));
    let mut total_spreading = 0usize;
    let mut total_failed_ways = 0usize;
    for (name, path) in saves {
        let Some(a) = load_real(&path) else {
            assert_ne!(name, "Leeds", "Leeds save missing at {path}");
            eprintln!("{name}: missing {path}");
            continue;
        };
        let breaks: Vec<_> = load_breaks(&a).into_iter().filter(|b| b.starts_with("I5")).collect();
        eprintln!("{name}: {} I5 breaks", breaks.len());
        for b in breaks {
            eprintln!("{name}: {b}");
        }
        let net = &a.w.net;
        let lv = a.line_polylines();
        let n_rows = lv[0] as usize;
        let rows: Vec<_> = lv[1..1 + n_rows * LINE_STRIDE].chunks_exact(LINE_STRIDE).collect();
        let pts = &lv[1 + n_rows * LINE_STRIDE..];
        let mut mismatches = 0;
        let mut xo_unpaired = 0;
        for line in rows.chunk_by(|a, b| a[0] == b[0]) {
            let (routes, strokes) = line.split_at(line.partition_point(|r| r[8] as u32 & LINE_STROKE == 0));
            let is_pair = |r: &[f64]| r[14] >= 0.0 && strokes[r[14] as usize][8] as u32 & LINE_PAIR != 0;
            let mut pieces = std::collections::HashMap::<u32, Vec<&[f64]>>::new();
            for &r in routes {
                let e = r[3] as u32;
                if !net.shares_line_stroke(e) || is_pair(r) {
                    continue;
                }
                let prior = pieces.entry(e).or_default();
                let window = |q: &[f64]| same_window([r[6], r[7]], [q[6], q[7]]);
                if prior.iter().any(|q| q[4] == r[4] && window(q)) {
                    continue;
                }
                for q in prior.iter() {
                    let (start, end) = (q[6].max(r[6]), q[7].min(r[7]));
                    if end - start > SAME_S && !window(q) && neighbouring_tracks(net, e, r[4] as u8, q[4] as u8, (start + end) / 2.0) {
                        let rail_of = |key: u8| net.piece_tracks(e).find(|&t| net.track(t).key == key).map(|t| net.track_rail(t));
                        let fits = rail_of(r[4] as u8).zip(rail_of(q[4] as u8)).is_none_or(|(ra, rb)| {
                            mid_chainages(&ra, &rb, start, end).iter().all(|&s| (ra.off_at(s).own_line_m() - rb.off_at(s).own_line_m()).abs() <= PAIR_COVER_M)
                        });
                        if fits {
                            mismatches += 1;
                            let mid_pt = (r[15] as usize + r[16] as usize / 2) * LINE_PT_STRIDE;
                            let (lon, lat) = net.frame().to_lonlat(pts[mid_pt], pts[mid_pt + 1]);
                            eprintln!("  {name} unpaired: line={} piece={} r=[{:.1},{:.1}] k={} q=[{:.1},{:.1}] k={} lon={:.5} lat={:.5}", r[0] as u32, e, r[6], r[7], r[4] as u8, q[6], q[7], q[4] as u8, lon, lat);
                        }
                    }
                }
                prior.push(r);
            }
            for &r in routes {
                let se = r[3] as u32;
                if is_pair(r) {
                    continue;
                }
                let Some((spans, e_len, chain_len)) = crossover_spans(net, se) else { continue };
                for h in spans {
                    if !net.shares_line_stroke(h.piece) {
                        continue;
                    }
                    let (ha, hb) = (h.to_host(r[6], e_len, chain_len), h.to_host(r[7], e_len, chain_len));
                    let (r0, r1) = (ha.min(hb), ha.max(hb));
                    if r1 - r0 <= SAME_S {
                        continue;
                    }
                    for &q in routes.iter().filter(|q| q[3] as u32 == h.piece) {
                        let (start, end) = (r0.max(q[6]), r1.min(q[7]));
                        if end - start <= SAME_S {
                            continue;
                        }
                        let mid = (start + end) * 0.5;
                        let s_mid = h.to_single(mid, e_len, chain_len);
                        let s_off = {
                            let raw = net.track_off_at(se, r[4] as u8, s_mid).own_line_m();
                            if h.same_dir { raw } else { -raw }
                        };
                        let h_off = net.track_off_at(h.piece, q[4] as u8, mid).own_line_m();
                        let (lo, hi) = (s_off.min(h_off), s_off.max(h_off));
                        let neighbour = !net.piece_tracks(h.piece).any(|t| {
                            let k = net.track(t).key;
                            k != q[4] as u8 && { let z = net.track_off_at(h.piece, k, mid).own_line_m(); lo < z && z < hi }
                        });
                        if !neighbour {
                            continue;
                        }
                        let ra = net.rail(se, r[4] as u8);
                        let rb = net.rail(h.piece, q[4] as u8);
                        let (pa, pb) = (ra.point(s_mid), rb.point(mid));
                        let dist = (pa[0] - pb[0]).hypot(pa[1] - pb[1]) / net.k_at(0.5 * (pa[1] + pb[1]));
                        if dist <= PAIR_COVER_M {
                            xo_unpaired += 1;
                            let mid_pt = (r[15] as usize + r[16] as usize / 2) * LINE_PT_STRIDE;
                            let (lon, lat) = net.frame().to_lonlat(pts[mid_pt], pts[mid_pt + 1]);
                            eprintln!("  {name} xo_unpaired: line={} single={} [{:.1},{:.1}] k={} host={} [{:.1},{:.1}] k={} lon={:.5} lat={:.5}",
                                r[0] as u32, se, r[6], r[7], r[4] as u8, h.piece, q[6], q[7], q[4] as u8, lon, lat);
                        }
                    }
                }
            }
        }
        eprintln!("{name}: {mismatches} unpaired neighbouring stretches with different windows; {xo_unpaired} unpaired crossover stretches");
        assert_eq!(mismatches, 0, "{name}: expected 0 unpaired neighbouring stretches");
        assert_eq!(xo_unpaired, 0, "{name}: expected 0 unpaired crossover stretches");
        if name == "Leeds" {
            for &(want_line, want_piece) in &[(2u32, 26u32), (2u32, 30u32), (2u32, 12u32), (4u32, 41u32), (4u32, 39u32), (4u32, 37u32)] {
                let line = rows.chunk_by(|a, b| a[0] == b[0]).find(|l| l[0][0] as u32 == want_line).expect("Leeds line");
                let (routes, strokes) = line.split_at(line.partition_point(|r| r[8] as u32 & LINE_STROKE == 0));
                let on_e: Vec<_> = routes.iter().copied().filter(|r| r[3] as u32 == want_piece).collect();
                assert!(!on_e.is_empty(), "Leeds line {want_line} should have rows on piece {want_piece}");
                for r in on_e {
                    assert!(r[14] >= 0.0 && strokes[r[14] as usize][8] as u32 & LINE_PAIR != 0,
                        "Leeds line {want_line} piece {want_piece} row should name LINE_PAIR: {r:?}");
                }
            }
        }
        // T-7082: every spreading Terminal end builds both `way_in` and `way_out` and joins its run within 0.5 m.
        let (mut spreading, mut failed_ways) = (0usize, 0usize);
        for l in 0..a.w.net.line_count() as u32 {
            if !a.w.net.line_ok(l) || a.w.net.is_bus(l) || a.w.net.is_ferry(l) {
                continue;
            }
            let Some(ls) = a.drawn_geom(l, 0) else { continue };
            let live = ls.live_runs();
            let sent = super::tests::runrows_tests::sent(&a, l);
            for r in 0..live {
                let Some(alt) = ls.ends[r].alt else { continue };
                spreading += 1;
                let next_r = ls.after(r);
                let (Some(w_in), Some(w_out)) = (
                    sent.ways.iter().find(|w| w.run == r as u8 && w.end == 1),
                    sent.ways.iter().find(|w| w.run == next_r as u8 && w.end == 0),
                ) else {
                    eprintln!("T7082 {name} line {l} run {r}: missing way in line_run_rows (in={}, out={})", alt.way_in.len, alt.way_out.len);
                    failed_ways += 1;
                    continue;
                };
                let r_in = a.run_sampler(l, r, w_in.s0, w_in.s0).sample(w_in.s0).own;
                let r_out = a.run_sampler(l, next_r, w_out.s1, w_out.s1).sample(w_out.s1).own;
                let gap_in = (w_in.pts[0][0] - r_in.0).hypot(w_in.pts[0][1] - r_in.1);
                let gap_out = (w_out.pts.last().unwrap()[0] - r_out.0).hypot(w_out.pts.last().unwrap()[1] - r_out.1);
                if gap_in >= 0.5 || gap_out >= 0.5 {
                    eprintln!("T7082 {name} line {l} run {r}: join gap in={gap_in:.3}m out={gap_out:.3}m");
                    failed_ways += 1;
                }
            }
        }
        eprintln!("T7082 {name}: {spreading} spreading ends, {failed_ways} failed");
        total_spreading += spreading;
        total_failed_ways += failed_ways;
    }
    eprintln!("T7082 total: {total_spreading} spreading ends, {total_failed_ways} failed");
    assert!(total_spreading > 0, "expected at least one spreading end across real saves");
    assert_eq!(total_failed_ways, 0, "spreading ends with unjoined or gapped partner ways");
}

#[test]
#[ignore]
fn t6431_boblovespi_joins_meet() {
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/..");
    let path = std::env::var("T6431_SAVE").unwrap_or_else(|_| format!("{root}/../../../artifacts/trainworld/scratch/t6238/fetched/trainsworld-new-york-boblovespi-day-511.save"));
    let a = load_real(&path).unwrap_or_else(|| panic!("missing {path}"));
    super::polylines::polylines_tests::check_drawn_joins(&a, &[(1, 1, 4108, 4109), (21, 0, 4128, 2589), (21, 1, 2589, 4128), (21, 0, 4127, 2578), (21, 1, 2578, 4127)]);
}

#[test]
#[ignore]
fn t6416_her_niigata_parallel_tracks_cross_nothing() {
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/..");
    let path = std::env::var("T6416_SAVE").unwrap_or_else(|_| format!("{root}/../../../artifacts/trainworld/scratch/t6416/fetched/trainsworld-niigata-day-5.save"));
    for (name, path) in [("Niigata", path)].into_iter().chain(city_saves()) {
        let start = std::time::Instant::now();
        let a = load_real(&path).unwrap_or_else(|| panic!("missing {path}"));
        let n = &a.w.net;
        eprintln!("{name} loaded in {:?}, {} crossings", start.elapsed(), n.crossings.len());
        let crosses = |v| crate::track::capacity::junction_crosses(n, v);
        let marks: Vec<_> = (0..n.node_count() as u32).filter(|&v| n.node_ok(v) && crosses(v)).collect();
        eprintln!("{name} {} junctions {marks:?}", marks.len());
        if name == "Tallinn" {
            for v in [623, 560] {
                assert!(!crosses(v), "false junction at {v}");
            }
            for v in [433, 561] {
                assert!(crosses(v), "missing junction at {v}");
            }
        }
        if name == "Niigata" {
            for v in [407, 408, 400] {
                assert!(!crosses(v), "false junction at {v}");
            }
        }
        for c in &n.crossings {
            eprintln!("{name} {} {} {} {}", c.e1, c.e2, c.x, c.y);
        }
        let inspect = |[e, f]: [u32; 2]| {
            let [left, right] = [e, f].map(|edge| {
                n.edge_recs[edge as usize].recs().iter().map(|r| {
                    let rail = n.rail(edge, r.key);
                    rail.chainages(0.0, rail.len()).into_iter().map(|s| {
                        let [x, y, _] = rail.point(s);
                        [x, y]
                    }).collect::<Vec<_>>()
                }).collect::<Vec<_>>()
            });
            let mut gap = f64::INFINITY;
            for p in left.iter().flat_map(|r| r.windows(2)) {
                for q in right.iter().flat_map(|r| r.windows(2)) {
                    let d = crate::track::building::seg_gap(p[0], p[1], q[0], q[1]) / n.k_at(p[0][1]);
                    gap = gap.min(d);
                }
            }
            let ends = |edge: u32| [n.edge_a[edge as usize], n.edge_b[edge as usize]];
            let shared: Vec<_> = ends(e).into_iter().filter(|v| ends(f).contains(v)).collect();
            let hits = n.rail_hits(e, f);
            eprintln!("{name} {e}/{f} closest gap {gap} m, hits {hits:?}, shared {shared:?}, heights {:?} {:?}", n.edge_vert(e), n.edge_vert(f));
            for (s, t, _, x, y) in hits {
                let distances: Vec<_> = shared.iter().map(|&v| (x - n.node_x[v as usize]).hypot(y - n.node_y[v as usize]) / n.k_at(y)).collect();
                eprintln!("hit heights {} {}, distances {distances:?}", geom::height_at(n.edge_vert(e), s), geom::height_at(n.edge_vert(f), t));
            }
        };
        if name == "Tallinn" {
            inspect([430, 433]);
            inspect([530, 533]);
        }
        if name != "Niigata" {
            continue;
        }
        let between = |u, v| (0..n.edge_count()).filter(|&i| {
            let ends = [n.edge_a[i], n.edge_b[i]];
            n.edge_ok(i as u32) && (ends == [u, v] || ends == [v, u])
        }).map(|i| i as u32).collect::<Vec<_>>();
        let quads = between(407, 408);
        let island = [404, 405].map(|v| between(400, v)[0]);
        eprintln!("quad gap {quads:?}, island {island:?}");
        assert_eq!(quads.len(), 2);
        inspect(island);
        for pair in [&quads[..], &island[..]] {
            assert!(n.rail_hits(pair[0], pair[1]).is_empty(), "{pair:?}");
            assert!(!n.crossings.iter().any(|c| pair.contains(&c.e1) && pair.contains(&c.e2)), "{pair:?}");
        }
        for c in &n.crossings {
            assert!(n.rail_hits(c.e1, c.e2).iter().any(|&(s, _, _, _, _)| {
                n.crossings.iter().filter(|other| (other.e1, other.e2) == (c.e1, c.e2))
                    .all(|other| (c.s1 - s).abs() <= (other.s1 - s).abs())
            }), "unconfirmed {c:?}");
        }
    }
}

fn assert_settled(name: &str, a: &mut TrackApi) {
    let snapshot = |a: &TrackApi, l| (a.w.net.line_data(l), a.line_broken(l), a.line_run_rows(l));
    let before: Vec<_> = (0..a.w.net.line_count() as u32).map(|l| snapshot(a, l)).collect();
    let broken: Vec<_> = a.rail_lines().filter(|&l| a.line_broken(l)).collect();
    eprintln!("T6209 {name} mended {:?} broken {broken:?}", a.load_mended());
    assert!(a.w.net.touch.is_empty(), "{name}: {:?}", a.w.net.touch);
    a.w.reload();
    assert_eq!(a.w.net.line_count(), before.len(), "{name}");
    for (l, saved) in before.into_iter().enumerate() {
        assert_eq!(snapshot(a, l as u32), saved, "{name} line {l}");
    }
}

/// T-6098: her Bastioni save holds I5 on load and after dropping and restoring the last stop of its three longest
/// running lines (copying `artifacts/trainworld/scratch/t6077/probe.js`).
/// `T6098_BASTIONI` names the save (default: `artifacts/trainworld/scratch/bastioni/fetched/bastioni-helsinki-day-97.save`).
/// `python trainworld/tools/agent_cargo.py test t6098_bastioni_last_stop_round_trips -- --ignored --nocapture`
#[test]
#[ignore]
fn t6098_bastioni_last_stop_round_trips() {
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/..");
    let path = std::env::var("T6098_BASTIONI").unwrap_or_else(|_| format!("{root}/../../../artifacts/trainworld/scratch/bastioni/fetched/bastioni-helsinki-day-97.save"));
    let mut a = load_real(&path).unwrap_or_else(|| panic!("T6098: no save at {path}"));
    let dump_gaps = |a: &TrackApi, label: &str| {
        let lv = a.line_polylines();
        let n = lv[0] as usize;
        let stride = super::polylines::LINE_STRIDE;
        let rows: Vec<&[f64]> = lv[1..1 + n * stride].chunks(stride).filter(|r| r[8] as u32 & super::polylines::LINE_STROKE == 0).collect();
        let pts: Vec<[f64; 2]> = lv[1 + n * stride..].chunks(super::polylines::LINE_PT_STRIDE).map(|p| [p[0], p[1]]).collect();
        let rpts = |r: &[f64]| &pts[r[15] as usize..r[15] as usize + r[16] as usize];
        let net = &a.w.net;
        for k in 1..rows.len() {
            let (p, q) = (rows[k - 1], rows[k]);
            if p[0] != q[0] || p[1] != q[1] || p[13] != q[13] {
                continue;
            }
            let (end, start) = (*rpts(p).last().unwrap(), rpts(q)[0]);
            let gap = (end[0] - start[0]).hypot(end[1] - start[1]);
            if gap > 0.5 {
                let (pe, qe, node) = (p[3] as u32, q[3] as u32, p[12] as u32);
                let row_desc = |r: &[f64], tag: &str| {
                    let (e, key) = (r[3] as u32, r[4] as u8);
                    let len = net.edge_len[e as usize];
                    let end_s = if tag == "p" { if r[5] == 0.0 { r[7] } else { r[6] } } else { if r[5] == 0.0 { r[6] } else { r[7] } };
                    let t = net.piece_tracks(e).find(|&t| net.track(t).key == key);
                    let own = t.map(|t| net.track(t).off);
                    let drawn = net.track_off_at(e, key, end_s).own_line_m();
                    format!("{tag}: run={} br={} entry={} piece={e} (a={},b={},len={len:.1},tracks={}) key={key} dir={} win=[{:.2},{:.2}] moved={} t={t:?} own={own:?} track_off_at({end_s:.2})={drawn:.2} eases={:?}", r[1], r[13], r[2], net.edge_a[e as usize], net.edge_b[e as usize], net.edge_tracks[e as usize], r[5], r[6], r[7], r[8] as u32 & 3, net.edge_recs[e as usize].eases())
                };
                eprintln!("T6098 {label} GAP {gap:.3} m at line {} node {node}:", p[0]);
                eprintln!("  {}", row_desc(p, "p"));
                eprintln!("  {}", row_desc(q, "q"));
                let leads = net.leads_at(&[pe, qe]);
                eprintln!("  leads_at([{pe}, {qe}]): {leads:?}");
            }
        }
    };
    let on_load = super::polylines::polylines_tests::i5_breaks(&a).1;
    eprintln!("T6098 on load: {} I5 breaks", on_load.len());
    for b in &on_load {
        eprintln!("  {b}");
    }
    if !on_load.is_empty() {
        dump_gaps(&a, "load");
    }
    let mut lines: Vec<(u32, Vec<u32>)> = (0..a.w.net.line_count() as u32)
        .filter(|&l| a.w.net.line_ok(l) && !a.w.net.line_broken[l as usize] && a.w.net.line_stops(l).len() >= 3)
        .map(|l| (l, a.w.net.line_stops(l).to_vec()))
        .collect();
    lines.sort_by(|x, y| y.1.len().cmp(&x.1.len()));
    lines.truncate(3);
    eprintln!("T6098 editing lines: {:?}", lines.iter().map(|(l, s)| (*l, a.w.net.line_name[*l as usize].as_str(), s.len())).collect::<Vec<_>>());
    for (l, stops) in &lines {
        let rc = a.set_stops(*l, &stops[..stops.len() - 1]);
        assert_eq!(rc, 0, "drop last stop of line {l}: {}", a.issues());
    }
    for (l, stops) in &lines {
        let rc = a.set_stops(*l, stops);
        assert_eq!(rc, 0, "restore last stop of line {l}: {}", a.issues());
    }
    let after = super::polylines::polylines_tests::i5_breaks(&a).1;
    eprintln!("T6098 after round trips: {} I5 breaks", after.len());
    for b in &after {
        eprintln!("  {b}");
    }
    if !after.is_empty() {
        dump_gaps(&a, "after");
    }
    assert!(on_load.is_empty() && after.is_empty(), "T6098 I5 breaks: load={on_load:?} after={after:?}");
}

/// T-6118: single track that every running train uses one way is held per direction (`Section`), not shared
/// (`SingleTrack`), on Anita's 12-10 Helsinki/Tallinn day-106 save (lines 49 and 50 at Toompuiestee, pieces 859-861).
/// `T6118_SAVE` names the save (default: `artifacts/trainworld/scratch/t6118/fetched/trainsworld-helsinki-day-106.save`).
/// `python trainworld/tools/agent_cargo.py test t6118_her_single_used_one_way -- --ignored --nocapture`
#[test]
#[ignore]
fn t6118_her_single_used_one_way() {
    use crate::track::capacity::ResKind;
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/..");
    let path = std::env::var("T6118_SAVE").unwrap_or_else(|_| format!("{root}/../../../artifacts/trainworld/scratch/t6118/fetched/trainsworld-helsinki-day-106.save"));
    let a = load_real(&path).unwrap_or_else(|| panic!("T6118: no save at {path}"));
    let cap = &a.w.svc.cap;
    let net = &a.w.net;
    let target = [859u32, 860, 861];
    let mut hits = vec![];
    let mut busy_singles = vec![];
    for r in 0..cap.res.len() {
        let edges = cap.track_edges(net, r);
        if edges.iter().any(|e| target.contains(e)) {
            hits.push((r, cap.res[r].kind, edges.clone(), cap.rho[r]));
        }
        if cap.res[r].kind == ResKind::SingleTrack && cap.rho[r].iter().copied().fold(0.0f64, f64::max) >= 0.8 {
            busy_singles.push((r, edges, cap.rho[r]));
        }
    }
    for (r, kind, edges, rho) in &hits {
        eprintln!("T6118 res {r} {kind:?} pieces={edges:?} rho={rho:.3?}");
    }
    for (r, edges, rho) in &busy_singles {
        eprintln!("T6118 busy SingleTrack res {r} pieces={edges:?} rho={rho:.3?}");
    }
    assert!(!hits.is_empty(), "T6118: no track resource covers pieces {target:?}");
    assert!(hits.iter().all(|h| h.1 != ResKind::SingleTrack), "T6118: single used one way charged as SingleTrack: {hits:?}");
    assert!(hits.iter().any(|h| h.1 == ResKind::Section), "T6118: expected Section covering {target:?}: {hits:?}");
    // Every remaining SingleTrack resource on the save (including the 90.5% alert on pieces 60/341/343/395)
    // must have at least one key genuinely used both ways or shunted.
    let key_dirs = |k: u32| -> u8 {
        let mut d = 0u8;
        for ls in a.w.svc.lines.iter().filter(|ls| ls.running && !ls.is_bus()) {
            for run in ls.runs.iter().take(ls.live_runs()) {
                for (i, &p) in run.segs.iter().enumerate() {
                    if p.edge() == k && !crate::track::throat::turn_holds(net, p) {
                        d |= 1 << crate::track::throat::use_dir(run, i);
                    }
                }
            }
        }
        d
    };
    for r in 0..cap.res.len() {
        if cap.res[r].kind != ResKind::SingleTrack {
            continue;
        }
        let edges = cap.track_edges(net, r);
        let shared = edges.iter().flat_map(|&e| net.d_of_piece(e)).any(|k| {
            let d = key_dirs(k);
            d & 3 == 3 || d & crate::track::throat::SHUNT != 0
        });
        assert!(shared, "T6118: SingleTrack res {r} pieces={edges:?} rho={:.3?} has no both-ways or shunt key", cap.rho[r]);
    }
}

/// T-6141: Anita's 12-11 Tallinn/Helsinki day-106 save shows the unusable badge only where a one-way track has no move
/// (3 real unfed lanes; no two-way end and no crossover single).
/// `T6141_SAVE` names the save (default: `artifacts/trainworld/scratch/t6141/fetched/her-helsinki-day-106.save`).
/// `python trainworld/tools/agent_cargo.py test t6141_her_tallinn_badges -- --ignored --nocapture`
#[test]
#[ignore]
fn t6141_her_tallinn_badges() {
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/..");
    let path = std::env::var("T6141_SAVE").unwrap_or_else(|_| format!("{root}/../../../artifacts/trainworld/scratch/t6141/fetched/her-helsinki-day-106.save"));
    let a = load_real(&path).unwrap_or_else(|| panic!("T6141: no save at {path}"));
    let net = &a.w.net;
    let mut badged = vec![];
    let mut two_way_unused = vec![];
    let mut crossover_nodes = vec![];
    for n in 0..net.node_count() as u32 {
        if !net.node_ok(n) {
            continue;
        }
        let bits = net.node_unusable(n);
        if bits == 0 {
            continue;
        }
        badged.push(n);
        let p = &net.node_ports[n as usize];
        let nt = net.node_compiled(n);
        let mut unused = vec![];
        for (k, x) in nt.ends.iter().enumerate() {
            let e = p.end[x.port.real(p).unwrap()] >> 1;
            if net.crossover(e).is_some() {
                crossover_nodes.push((n, e));
            }
            if net.end_unusable(n, k) != 0 {
                let way = net.track(x.track).way;
                let tracks = net.edge_tracks[e as usize];
                unused.push(format!("e{e}({tracks}t,way={way},in={},out={})", x.arrive as u8, x.leave as u8));
                if x.arrive && x.leave {
                    two_way_unused.push((n, e, way));
                }
            }
        }
        eprintln!("T6141 n{n} ({:.1}, {:.1}) bits={bits} unused=[{}]", net.node_x[n as usize], net.node_y[n as usize], unused.join(", "));
    }
    eprintln!("T6141 total badged: {} (two_way_unused={two_way_unused:?}, crossover_nodes={crossover_nodes:?})", badged.len());
    assert!(two_way_unused.is_empty(), "T6141: badged node has unused two-way end: {two_way_unused:?}");
    assert!(crossover_nodes.is_empty(), "T6141: badged node holds a crossover single's end: {crossover_nodes:?}");
    assert_eq!(badged.len(), 3, "T6141: expected 3 badged nodes, got {}: {badged:?}", badged.len());
}

#[test]
#[ignore = "requires the Berlin day 48 save"]
fn t6825_her_berlin_end_at_turn() {
    let path = std::env::var("T6825_SAVE")
        .or_else(|_| std::env::var("T6179_SAVE"))
        .unwrap_or_else(|_| concat!(env!("CARGO_MANIFEST_DIR"), "/../../../../artifacts/trainworld/scratch/t6825/fetched/trainsworld-berlin-day-48-1.save").into());
    let (level, raw) = save_net(&path).expect("Berlin save");
    let mut a = TrackApi::new(13.4, 52.52, true);
    a.set_load_level(level);
    assert!(a.load(&raw));
    let net = &a.w.net;
    let id = (0..net.line_count() as u32)
        .find(|&l| net.line_ok(l) && net.line_name[l as usize] == "Line 11").unwrap();
    let runs = net.line_runs(id);
    let urban = runs[0].last().unwrap().node;
    let plu = runs[1][1].node;
    assert_eq!((urban, plu, runs[1][2].node), (325, 326, urban));
    assert_eq!(a.remove_exact_stop(id, 1, 1), 0);
    assert_eq!(a.remove_exact_stop(id, 1, 1), 0);
    assert_eq!(a.platform_stop(id, plu, 1, 0), 0, "{}", a.issues());
    let runs = a.w.net.line_runs(id);
    let end = runs[0].last().unwrap();
    assert_eq!((end.node, end.side, end.place), (plu, 1, Some(0)));
    assert_eq!(runs[1][0].node, plu);
    let buttons = a.line_platforms(id);
    let any: Vec<_> = buttons.chunks_exact(7).filter(|row| row[4] as u32 == super::platforms::ANY_PLACE)
        .map(|row| row[0] as u32).collect();
    assert!(!any.contains(&urban));
    assert!(any.contains(&plu), "{any:?}");
}

/// T-6551: her Berlin save settles node 1 on load (tracks 1..4 straight on, 5..6 into the double, no diagonal links,
/// no unusable badge, Line 2 runs straight on piece 45 without crossover 50, drawn forks at 36 and 40 kept, reload idempotent).
#[test]
#[ignore = "real save in artifacts/trainworld/scratch/orchestrator/berlin"]
fn t6551_her_berlin_save_node1() {
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/../../..");
    let path = std::env::var("T6551_SAVE")
        .or_else(|_| std::env::var("T6179_SAVE"))
        .unwrap_or_else(|_| format!("{root}/artifacts/trainworld/scratch/t6551/fetched/trainsworld-berlin-day-2.save"));
    let (level, bytes) = save_net(&path).unwrap_or_else(|| panic!("T6551: no save at {path}"));
    let (raw_net_bytes, _) = super::saves::split_eras(&bytes);
    let mut before_net = crate::track::save::decode_at(raw_net_bytes, level).expect("decode before load");
    before_net.touch_all();
    let t = before_net.take_touch();
    before_net.derive(&t);
    let before_36 = before_net.conns_at(36).to_vec();
    let before_40 = before_net.conns_at(40).to_vec();

    let mut a = TrackApi::new(13.4, 52.52, true);
    a.set_load_level(level);
    assert!(a.load(&bytes), "{path} loads");
    let net = &a.w.net;

    // Every joint of 2+ pieces has all end ids stored and no off-track pairs
    for n in 0..net.node_count() as u32 {
        if net.node_ok(n) && net.node_ports[n as usize].n >= 2 {
            assert!(net.node_ends(n).iter().all(|x| x.at.id != 0), "node {n} has unstored end id");
            assert!(net.off_track_pairs(n).is_empty(), "node {n} has off-track pairs: {:?}", net.off_track_pairs(n));
        }
    }
    // Node 1: no diagonal leads, no unusable badge
    let n1_edges: Vec<u32> = net.node_ports[1].ends().iter().map(|&c| c >> 1).collect();
    assert!(net.leads_at(&n1_edges).iter().all(|l| l.node != 1), "node 1 has leads: {:?}", net.leads_at(&n1_edges));
    assert_eq!(net.node_unusable(1), 0, "node 1 has no unusable badge");
    // Drawn forks at 36 and 40 keep their pairs
    assert_eq!(net.conns_at(36), &before_36[..], "node 36 keeps pairs");
    assert_eq!(net.conns_at(40), &before_40[..], "node 40 keeps pairs");
    // Line 2 runs, northbound uses piece 45 and not crossover 50
    let l2 = (0..net.line_count() as u32)
        .find(|&l| net.line_ok(l) && net.line_name[l as usize] == "Line 2")
        .expect("Line 2 exists");
    assert!(!net.line_broken[l2 as usize] && net.check_line(l2).is_ok(), "Line 2 runs");
    let fwd_edges: Vec<u32> = net.line_path(l2).iter().map(|&p| path_edge(p)).collect();
    let back_edges: Vec<u32> = net.line_back.get(l2 as usize).and_then(|b| b.as_ref()).map_or(vec![], |b| b.path.iter().map(|&p| path_edge(p)).collect());
    assert!(fwd_edges.contains(&45) || back_edges.contains(&45), "Line 2 uses piece 45: fwd={fwd_edges:?} back={back_edges:?}");
    assert!(!fwd_edges.contains(&50) && !back_edges.contains(&50), "Line 2 does not use crossover 50: fwd={fwd_edges:?} back={back_edges:?}");

    // Save and load again: nothing changes
    let saved = a.save();
    let mut b = TrackApi::new(13.4, 52.52, true);
    assert!(b.load(&saved), "reload succeeds");
    assert_eq!(b.w.net.conns_at(1), net.conns_at(1), "node 1 conns unchanged on reload");
    assert!(b.load_mended().is_empty(), "reload mends nothing: {:?}", b.load_mended());
}

/// T-6973: Anita's Leeds day-2 save: after re-picking Line 3's Regent St end (platform, then A), Line 3 turns back on
/// both Regent St platforms via her west double crossover (legs 29 and 46) across the 2-to-4 fan at node 20.
/// `python trainworld/tools/agent_cargo.py test t6973_her_leeds_regent_st_on_both_tracks --ignored --nocapture`
#[test]
#[ignore = "requires the Leeds day 2 save"]
fn t6973_her_leeds_regent_st_on_both_tracks() {
    let default_path = || {
        let in_tree = concat!(env!("CARGO_MANIFEST_DIR"), "/../../../../artifacts/trainworld/scratch/t6904/trainsworld-leeds-day-2.save");
        if std::path::Path::new(in_tree).exists() {
            in_tree.to_string()
        } else {
            concat!(env!("CARGO_MANIFEST_DIR"), "/../../artifacts/trainworld/scratch/t6904/trainsworld-leeds-day-2.save").to_string()
        }
    };
    let path = std::env::var("T6973_SAVE").unwrap_or_else(|_| default_path());
    let (level, raw) = save_net(&path).unwrap_or_else(|| panic!("T6973: no save at {path}"));
    let mut a = TrackApi::new(-1.55, 53.8, true);
    a.set_load_level(level);
    assert!(a.load(&raw), "{path} loads");
    let line = 2u32;
    let regent = 15u32;
    assert_eq!(a.platform_stop(line, regent, 0, 0), 0, "{}", a.issues());
    a.w.settle_owed();
    let rt_pinned = a.w.svc.lines[line as usize].round_trip[0];
    assert_eq!(a.platform_stop(line, regent, 0, super::platforms::ANY_PLACE), 0, "{}", a.issues());
    a.w.settle_owed();
    let rt_any = a.w.svc.lines[line as usize].round_trip[0];
    assert!((rt_any - rt_pinned).abs() < 1e-6, "round trip on A ({rt_any:.3}) must match forced west turn ({rt_pinned:.3})");
    assert!((rt_any - 587.65).abs() < 0.05, "expected ~587.65 s round trip, got {rt_any:.3}");

    let alts = a.terminal_alt_ends(line);
    let alt = alts.iter().find(|x| x.station == regent).expect("Regent St in terminal_alt_ends");
    let alt_t = a.w.net.track(alt.alt_track);
    assert_eq!((alt_t.piece, alt_t.key), (32, 1), "alt track must be key 1 on edge 32");
    assert!(alt.rows.iter().any(|row| row[0] as u32 == 46), "alt rows must include leg 46: {:?}", alt.rows);

    let buttons = a.line_platforms(line);
    let faded = buttons.chunks_exact(7).any(|row| {
        row[0] as u32 == regent && row[1] as u32 == 0 && row[4] as u32 == 1 && row[6] as i32 == 2
    });
    assert!(faded, "Regent St side 0 place 1 must have pin=2 (used by A)");

    let xos = a.line_crossovers(line);
    assert!(xos.contains(&29) && xos.contains(&46), "line_crossovers must hold 29 and 46: {xos:?}");
}

#[test]
#[ignore]
fn t7155_her_tashkent_line2_loads_joined() {
    let default_path = || {
        let in_tree = concat!(env!("CARGO_MANIFEST_DIR"), "/../../../../artifacts/trainworld/scratch/d-stops/tashkent-1126.save");
        if std::path::Path::new(in_tree).exists() {
            in_tree.to_string()
        } else {
            concat!(env!("CARGO_MANIFEST_DIR"), "/../../artifacts/trainworld/scratch/d-stops/tashkent-1126.save").to_string()
        }
    };
    let path = std::env::var("T7155_SAVE").unwrap_or_else(|_| default_path());
    let a = load_real(&path).unwrap_or_else(|| panic!("missing {path}"));
    let n = &a.w.net;
    let l = (0..n.line_count() as u32)
        .find(|&l| n.line_ok(l) && n.line_name[l as usize] == "Line 2")
        .expect("Line 2 in tashkent-1126.save");
    let runs = n.line_runs(l);
    let stops = n.line_stops(l);
    let broken = n.line_broken[l as usize];
    let has_path = !n.line_path(l).is_empty();
    let r0: Vec<u32> = runs[0].iter().map(|s| s.node).collect();
    let r1: Vec<u32> = runs[1].iter().map(|s| s.node).collect();
    eprintln!("Tashkent Line 2 (id={l}): stops={stops:?} runs0={r0:?} runs1={r1:?} has_path={has_path} broken={broken} check={:?}", n.check_line(l).err());
    assert_eq!(r0, vec![5, 8], "Line 2 way out joined: Bukhara St -> Mirabad St");
    assert_eq!(r1, vec![8, 10, 8, 6, 7, 8, 10, 8, 7, 6, 8, 5], "Line 2 way back keeps her 11 stored stops followed by Bukhara St");
    assert_eq!(stops, &[5, 8], "Line 2 lists both stations");
    assert!((!broken && has_path) || broken, "Line 2 is either ok and running or broken");
}

#[test]
fn t7118_her_warsaw_joints_heal_on_load() {
    use crate::track::tracks::Join;
    let Some((level, raw)) = load_fixture_save("t7118-warsaw-day-357.save") else { return };
    let mut healed = TrackApi::new(21.0, 52.23, true);
    healed.set_load_level(level);
    assert!(healed.load(&raw), "failed to load t7118-warsaw-day-357.save");
    let all_nodes: Vec<u32> = (0..healed.w.net.node_count() as u32)
        .filter(|&n| healed.w.net.node_ok(n) && healed.w.net.port_count(n) >= 2)
        .collect();
    assert!(healed.w.net.meet_pairs(&all_nodes).pairs.is_empty(), "healed load has no unjoined meets");
    assert!(healed.unjoined_meets().is_empty());
    let cuts = [
        (266u32, 234u32, 237u32, 0usize),
        (266, 234, 237, 3),
        (503, 480, 481, 3),
        (585, 568, 858, 0),
        (626, 612, 619, 0),
        (679, 676, 678, 0),
        (681, 679, 835, 0),
    ];
    for &(node, ea, eb, slot) in &cuts {
        let end = if healed.w.net.edge_a[ea as usize] == node { 0 } else { 1 };
        let on = healed.w.net.track_on(ea, end, slot);
        assert!(matches!(on, Some((e, _, _)) if e == eb), "n{node} e{ea} slot {slot} carries on onto e{eb}: got {on:?}");
        let (other_e, other_w, other_slot) = on.unwrap();
        assert_ne!(healed.w.net.edge_recs[ea as usize].recs()[slot].join[end], Join::Loose, "n{node} e{ea} slot {slot} not loose");
        assert_ne!(healed.w.net.edge_recs[other_e as usize].recs()[other_slot].join[other_w], Join::Loose, "n{node} e{other_e} slot {other_slot} not loose");
    }

    let mut skipped = TrackApi::new(21.0, 52.23, true);
    skipped.set_load_level(crate::track::save::MET_PAIRS_LEVEL);
    assert!(skipped.load(&raw), "failed to load t7118-warsaw-day-357.save at MET_PAIRS_LEVEL");
    let missing = skipped.w.net.meet_pairs(&all_nodes);
    assert!(missing.pairs.len() >= cuts.len(), "unhealed load finds all 7 cuts: {:?}", missing.pairs);
    for &(node, ea, _, slot) in &cuts {
        let end = if skipped.w.net.edge_a[ea as usize] == node { 0 } else { 1 };
        assert!(missing.pairs.iter().any(|&(n, _)| n == node), "unhealed load finds n{node}: {:?}", missing.pairs);
        assert!(skipped.w.net.track_on(ea, end, slot).is_none(), "n{node} e{ea} slot {slot} stays cut when heal is skipped");
    }
    // T-7847: line 6 has a detour, and only the healed joints give `relay_detours` a shorter way for it.
    let trip_m = [&healed, &skipped].map(|a| a.stored_trip(6).1);
    assert!(!healed.line_broken(6) && !skipped.line_broken(6), "line 6 runs in both loads");
    assert!(trip_m[0] < 80_000.0 && trip_m[1] > 94_000.0, "line 6's round trip, healed and not: {trip_m:?} m");
    for l in 0..healed.w.net.line_count() as u32 {
        if healed.w.net.line_ok(l) && l != 6 {
            assert_eq!(healed.w.net.line_path(l), skipped.w.net.line_path(l), "line {l} path unchanged");
            assert_eq!(healed.w.net.back_path(l), skipped.w.net.back_path(l), "line {l} back path unchanged");
        }
    }
}

/// Joins cut by deleting the track beside them (saves below `CUT_JOINED_LEVEL`): single pieces alone at a node are
/// joined again, and a line the cut broke runs again; one already running by another way keeps it.
fn cut_singles_join_on_load() {
    use crate::track::compile::{WAY_AB, WAY_BA};
    use crate::track::save::CUT_JOINED_LEVEL;
    use crate::track::tracks::Join;
    use crate::track::wasm::test_util::{api_rich_side, at_node, ends, tool_station};
    let mut a = api_rich_side(true);
    auto_off(&mut a);
    // a straight run of singles, each row apart from the others
    let run = |a: &mut TrackApi, y: f64, xs: &[f64]| -> Vec<u32> {
        assert_eq!(a.add_route(&ends(free(xs[0], y), free(xs[1], y)), &[], 1, false), 0, "{}", a.issues());
        for k in 2..xs.len() {
            let from = node_near(a, xs[k - 1], y);
            assert_eq!(a.add_route(&ends(at_node(a, from), free(xs[k], y)), &[], 1, false), 0, "{}", a.issues());
        }
        xs.iter().map(|&x| node_near(a, x, y)).collect()
    };
    // W - p - m - q - E, and a way round from p to q: m is the joint the running line can do without
    let main = run(&mut a, 0.0, &[0.0, 1000.0, 2000.0, 3000.0, 4000.0]);
    assert_eq!(a.add_route(&ends(at_node(&a, main[1]), free(2000.0, 150.0)), &[], 1, false), 0, "{}", a.issues());
    let top = node_near(&a, 2000.0, 150.0);
    assert_eq!(a.add_route(&ends(at_node(&a, top), at_node(&a, main[3])), &[], 1, false), 0, "{}", a.issues());
    let loose = run(&mut a, 1000.0, &[0.0, 500.0, 1000.0]);
    let opposed = run(&mut a, 2000.0, &[0.0, 500.0, 1000.0]);
    let wide = run(&mut a, 3000.0, &[0.0, 500.0]);
    assert_eq!(a.add_route(&ends(at_node(&a, wide[1]), free(1000.0, 3000.0)), &[], 2, false), 0, "{}", a.issues());
    let led = run(&mut a, 4000.0, &[500.0, 1000.0, 1500.0]);
    assert_eq!(a.add_route(&ends(free(0.0, 4000.0), at_node(&a, led[0])), &[], 2, false), 0, "{}", a.issues());

    let stops = [tool_station(&mut a, main[0], 200, "W"), tool_station(&mut a, main[4], 200, "E")];
    let line = |a: &mut TrackApi, name: &str| {
        let l = a.new_line_id();
        assert_eq!(a.set_line_with_trains(l, &stops, 4, 2, 0, 30.0, 180.0, 0, 0, name.into()), 0, "{}", a.issues());
        l
    };
    let direct = line(&mut a, "direct");
    assert_eq!(a.construct_all(), 0, "{}", a.issues());

    // cut before the ways are set: a way set on a joined run takes the whole run
    a.w.net.set_conns(opposed[1], vec![]);
    for (x, way) in [(0.0, WAY_BA), (1000.0, WAY_AB)] {
        let e = a.w.net.node_ports[node_near(&a, x, 2000.0) as usize].ends()[0] >> 1;
        assert_eq!(a.set_tracks_way(&[e], &[0], &[way]), 0, "{}", a.issues());
    }
    let joints = [main[2], loose[1], opposed[1], wide[1], led[1]];
    // (these cuts come last: an edit would route the broken line round)
    for n in [main[2], loose[1], wide[1], led[1]] {
        a.w.net.set_conns(n, vec![]);
    }
    let c = a.w.net.node_ports[loose[1] as usize].ends()[0];
    a.w.net.edge_recs[(c >> 1) as usize].recs_mut()[0].join[(c & 1) as usize] = Join::Loose;
    // `one_way` has no way set and runs one way only because it is linked to one track of the double before it; the
    // single past the joint is set both ways
    let at_double = a.w.net.node_ends(led[0]);
    let single = at_double.iter().find(|x| a.w.net.edge_tracks[x.edge as usize] == 1).unwrap();
    let from = at_double.iter().find(|x| x.edge != single.edge && a.w.net.slot_way(x.edge, x.slot) == if x.w == 1 { WAY_AB } else { WAY_BA }).unwrap();
    let (one_way, one_way_w, link) = (single.edge, single.w, (single.at.id.min(from.at.id), single.at.id.max(from.at.id)));
    let both_ways = a.w.net.node_ports[led[2] as usize].ends()[0] >> 1;
    a.w.net.set_conns(led[0], vec![link]);
    a.w.net.edge_recs[one_way as usize].recs_mut()[0].join[one_way_w] = Join::Link;
    a.w.net.edge_recs[both_ways as usize].set_way(3);
    let t = a.w.net.take_touch();
    a.w.net.derive(&t);
    assert!(a.w.net.check_line(direct).is_err(), "the cut breaks the direct line");
    let round = line(&mut a, "round");
    let raw = a.save();

    let open = |level: u32| {
        let mut b = api_rich_side(true);
        b.set_load_level(level);
        assert!(b.load(&raw), "{}", b.issues());
        b
    };
    let old = open(CUT_JOINED_LEVEL - 1);
    let joined = |b: &TrackApi| joints.map(|n| !b.w.net.conns_at(n).is_empty());
    assert_eq!(joined(&old), [true, false, false, false, false]);
    assert_eq!([one_way, both_ways].map(|e| (old.w.net.oneway_of(e), old.w.net.edge_way(e) != 0)), [(0, true), (3, false)]);
    assert!(old.w.net.check_line(direct).is_ok(), "{}", old.issues());
    let new = open(CUT_JOINED_LEVEL);
    // (against the same load without the joins: any load can rename a station's track, and the path with it)
    assert_eq!(old.w.net.line_path(round), new.w.net.line_path(round), "a running line keeps its way");
    let pieces = |b: &TrackApi, l: u32| b.w.net.line_path(l).iter().map(|&p| crate::track::net::path_edge(p)).collect::<Vec<_>>();
    let (via_joint, round_now) = (pieces(&old, direct), pieces(&old, round));
    let beside_joint: Vec<u32> = old.w.net.node_ports[main[2] as usize].ends().iter().map(|&c| c >> 1).collect();
    let passes = |path: &[u32]| beside_joint.iter().all(|e| path.contains(e));
    assert!(passes(&via_joint) && !passes(&round_now), "only the mended line takes the joint: {via_joint:?}, the way round {round_now:?}");
    assert_eq!(joined(&new), [false; 5]);
    assert!(new.w.net.check_line(direct).is_err());
}

#[test]
fn t7209_her_legionowo_split_joins_on_load() {
    cut_singles_join_on_load();
    let Some((level, raw)) = load_fixture_save("t7209-warsaw-day-378.save") else { return };
    let mut healed = TrackApi::new(21.0, 52.23, true);
    healed.set_load_level(level);
    assert!(healed.load(&raw), "failed to load t7209-warsaw-day-378.save");
    assert!(healed.unjoined_meets().is_empty(), "healed load has no unjoined meets");
    let end_a = if healed.w.net.edge_a[836] == 730 { 0 } else { 1 };
    for slot in [0usize, 2] {
        let on = healed.w.net.track_on(836, end_a, slot);
        assert!(matches!(on, Some((728, _, _))), "n730 e836 slot {slot} carries on onto e728: got {on:?}");
    }

    let mut skipped = TrackApi::new(21.0, 52.23, true);
    skipped.set_load_level(crate::track::save::MET_PAIRS_LEVEL);
    assert!(skipped.load(&raw), "failed to load t7209-warsaw-day-378.save at MET_PAIRS_LEVEL");
    let all_nodes: Vec<u32> = (0..skipped.w.net.node_count() as u32)
        .filter(|&n| skipped.w.net.node_ok(n) && skipped.w.net.port_count(n) >= 2)
        .collect();
    let missing = skipped.w.net.meet_pairs(&all_nodes);
    let at_730: Vec<_> = missing.pairs.iter().copied().filter(|&(n, _)| n == 730).collect();
    assert_eq!(at_730.len(), 2, "unhealed load finds both outer pairs at n730: {at_730:?}");

    for l in 0..healed.w.net.line_count() as u32 {
        if healed.w.net.line_ok(l) {
            assert_eq!(healed.w.net.line_path(l), skipped.w.net.line_path(l), "line {l} path unchanged");
            assert_eq!(healed.w.net.back_path(l), skipped.w.net.back_path(l), "line {l} back path unchanged");
        }
    }

    let line3 = (0..healed.w.net.line_count() as u32)
        .find(|&l| healed.w.net.line_ok(l) && healed.line_name(l) == "Line 3")
        .expect("Line 3 present in Warsaw save");
    assert_eq!(healed.add_stop(line3, 756), 0, "adding Legionowo east to Line 3: {}", healed.issues());
    assert!(!healed.line_broken(line3), "Line 3 runs with Legionowo east added");
}

#[test]
#[ignore]
fn t7181_weik_one_way_marks_survive_play() {
    let path = std::env::var("T7181_SAVE").unwrap_or_else(|_| {
        let in_tree = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../artifacts/trainworld/feedback/discord/bug-reports/1581766209769054360-1-trainsworld-singapore-day-292_1.save"
        );
        if std::path::Path::new(in_tree).exists() {
            in_tree.to_string()
        } else {
            concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../../../../artifacts/trainworld/feedback/discord/bug-reports/1581766209769054360-1-trainsworld-singapore-day-292_1.save"
            )
            .to_string()
        }
    });
    let lines = [84u32, 108, 109];

    #[derive(Clone, PartialEq, Eq, Debug)]
    struct LineSnap {
        runs: [Vec<(u32, u8, bool)>; 2],
        ones: Vec<(u32, u8)>,
        one_way: bool,
        kind: crate::track::net::LoopKind,
        svc_laps: Vec<(u32, Vec<usize>, Vec<usize>)>,
        ways: Vec<(u32, Vec<u8>)>,
    }

    let snap = |a: &TrackApi, l: u32, marked: &[u32]| -> LineSnap {
        let net = &a.w.net;
        let r = net.line_runs(l);
        let runs = [
            r[0].iter().map(|s| (s.serves, s.side, s.one)).collect(),
            r[1].iter().map(|s| (s.serves, s.side, s.one)).collect(),
        ];
        let ones = net.line_ones(l).to_vec();
        let one_way = a.line_one_way(l);
        let kind = net.line_kind[l as usize];
        let ls = &a.w.svc.lines[l as usize];
        let svc_laps = marked
            .iter()
            .map(|&st| {
                let mut stopped = vec![];
                let mut away = vec![];
                for (ri, run) in ls.runs.iter().enumerate() {
                    if run.stop_idx.iter().any(|&k| {
                        let nd = run.nodes[k as usize];
                        nd == st || net.station_of(nd).map(|s| s.0) == Some(st)
                    }) {
                        stopped.push(ri);
                    }
                    if run.away.iter().any(|&(_, s)| s == st) {
                        away.push(ri);
                    }
                }
                (st, stopped, away)
            })
            .collect();
        let ways = marked
            .iter()
            .map(|&st| {
                let mut w: Vec<u8> = if net.node_ok(st) {
                    net.node_ports[st as usize]
                        .ends()
                        .iter()
                        .map(|&c| net.oneway_of(c >> 1))
                        .collect()
                } else {
                    vec![]
                };
                w.sort_unstable();
                (st, w)
            })
            .collect();
        LineSnap { runs, ones, one_way, kind, svc_laps, ways }
    };

    let marked_of = |a: &TrackApi, l: u32| -> Vec<u32> {
        let r = a.w.net.line_runs(l);
        let mut out: Vec<u32> = r[0]
            .iter()
            .chain(r[1].iter())
            .filter(|s| s.one)
            .map(|s| s.serves)
            .collect();
        out.sort_unstable();
        out.dedup();
        out
    };

    let mut a = load_real(&path).unwrap_or_else(|| panic!("weik save missing at {path}"));
    let watched: Vec<Vec<u32>> = lines
        .iter()
        .map(|&l| {
            let stops = a.w.net.line_stops(l);
            let idxs: &[usize] = if l == 84 { &[5, 6, 7, 13, 14] } else { &[14, 15, 32, 33] };
            let mut out: Vec<u32> = idxs.iter().filter_map(|&idx| stops.get(idx).copied()).collect();
            out.sort_unstable();
            out.dedup();
            out
        })
        .collect();
    let marked: Vec<Vec<u32>> = lines.iter().map(|&l| marked_of(&a, l)).collect();
    let base: Vec<LineSnap> = lines.iter().enumerate().map(|(i, &l)| snap(&a, l, &watched[i])).collect();

    for (i, &l) in lines.iter().enumerate() {
        eprintln!("=== base line {l} ({}) marked={:?} ones={:?} ===", a.line_name(l), marked[i], base[i].ones);
    }

    let check = |tag: &str, a: &TrackApi, prev: &mut Vec<LineSnap>, first_diff: &mut Option<String>| {
        for (i, &l) in lines.iter().enumerate() {
            let cur = snap(a, l, &watched[i]);
            if cur != prev[i] {
                if first_diff.is_none() {
                    *first_diff = Some(format!("{tag} line {l}"));
                }
                eprintln!("DIFF at {tag} line {l}:");
                if cur.runs != prev[i].runs {
                    eprintln!("  runs[0] marked: {:?} -> {:?}",
                        prev[i].runs[0].iter().filter(|x| x.2).collect::<Vec<_>>(),
                        cur.runs[0].iter().filter(|x| x.2).collect::<Vec<_>>());
                    eprintln!("  runs[1] marked: {:?} -> {:?}",
                        prev[i].runs[1].iter().filter(|x| x.2).collect::<Vec<_>>(),
                        cur.runs[1].iter().filter(|x| x.2).collect::<Vec<_>>());
                }
                if cur.ones != prev[i].ones {
                    eprintln!("  ones: {:?} -> {:?}", prev[i].ones, cur.ones);
                }
                if cur.one_way != prev[i].one_way || cur.kind != prev[i].kind {
                    eprintln!("  one_way/kind: ({},{:?}) -> ({},{:?})", prev[i].one_way, prev[i].kind, cur.one_way, cur.kind);
                }
                if cur.svc_laps != prev[i].svc_laps {
                    eprintln!("  svc_laps: {:?} -> {:?}", prev[i].svc_laps, cur.svc_laps);
                }
                if cur.ways != prev[i].ways {
                    eprintln!("  ways: {:?} -> {:?}", prev[i].ways, cur.ways);
                }
                prev[i] = cur;
            }
        }
    };

    let mut prev = base.clone();
    let mut first_diff: Option<String> = None;

    // 2. Keep legacy (no edit)
    check("2_keep_legacy", &a, &mut prev, &mut first_diff);

    // 3. Redraw all
    a.upgrade_all_legacy_stations();
    check("3_redraw_all", &a, &mut prev, &mut first_diff);

    // 4. finalize_line_crossovers on each of the three lines
    for &l in &lines {
        a.finalize_line_crossovers(l);
    }
    check("4_finalize_crossovers", &a, &mut prev, &mut first_diff);

    // 5. save round trip at save::LEVEL
    let bytes = a.save();
    let mut rt = TrackApi::new(-73.985, 40.758, true);
    rt.set_load_level(crate::track::save::LEVEL);
    assert!(rt.load(&bytes), "round-trip save loads");
    a = rt;
    check("5_save_round_trip", &a, &mut prev, &mut first_diff);

    // 6. w.reload()
    a.w.reload();
    check("6_world_reload", &a, &mut prev, &mut first_diff);

    // 7. allocate_unallocated and rebuild_service
    a.w.allocate_unallocated();
    a.w.rebuild_service();
    check("7_alloc_and_rebuild_service", &a, &mut prev, &mut first_diff);

    assert_eq!(first_diff, None, "no event changed one-way marks, service laps, or track ways");

    // Line 84: 5 player one-way stops stay marked in line_runs and line_ones, pinned as nodes (not merged),
    // hover feed stays empty on closed loops, and service run 0 visits each once.
    assert_eq!(marked[0], watched[0], "line 84 kept all 5 RunStop::one marks on load");
    assert_eq!(marked_of(&a, 84), marked[0], "line 84 kept all 5 RunStop::one marks after play");
    let mut l84_ones: Vec<u32> = a.w.net.line_ones(84).iter().map(|&(st, _)| st).collect();
    l84_ones.sort_unstable();
    assert_eq!(l84_ones, marked[0], "line 84 line_ones matches RunStop::one marks");
    assert!(a.line_one_stops(84).is_empty(), "line 84 hover feed stays empty on closed loop");
    for &st in &marked[0] {
        assert!(a.w.net.anchor_of(st).is_none(), "line 84 marked stop {st} pinned by line_pins (not merged)");
    }

    // Lines 108 and 109: their 4 LOS1 stops are one-way by track (leg_stop), so they carry no RunStop::one mark
    // and stay leg stops served once per lap across all events.
    for (i, &l) in lines.iter().enumerate() {
        for &st in &watched[i] {
            if l != 84 {
                assert!(a.w.net.leg_stop(st), "line {l} stop {st} stays a one-way leg stop");
            }
            let hits = a.w.svc.lines[l as usize].runs[0]
                .stop_idx
                .iter()
                .filter(|&&k| {
                    let nd = a.w.svc.lines[l as usize].runs[0].nodes[k as usize];
                    nd == st || a.w.net.station_of(nd).map(|s| s.0) == Some(st)
                })
                .count();
            assert_eq!(hits, 1, "line {l} stops at {st} once per lap");
        }
    }
}

#[test]
#[ignore]
fn t7261_her_sao_paulo_hairpin() {
    use crate::track::geom::{self, GeomIssue};
    use crate::track::net::Issue;
    let sp_path = std::env::var("T7261_SAVE").unwrap_or_else(|_| {
        let in_tree = concat!(env!("CARGO_MANIFEST_DIR"), "/../../../../artifacts/trainworld/scratch/t7261/fetched/sao-paulo-day-926.save");
        if std::path::Path::new(in_tree).exists() {
            in_tree.to_string()
        } else {
            concat!(env!("CARGO_MANIFEST_DIR"), "/../../artifacts/trainworld/scratch/t7261/fetched/sao-paulo-day-926.save").to_string()
        }
    });
    let a = load_real(&sp_path).unwrap_or_else(|| panic!("Sao Paulo save missing at {sp_path}"));
    let net = &a.w.net;
    let st = super::test_util::scenes::station_named(&a, "Palmeiras-Barra Funda");
    let (sx, sy) = (net.node_x[st as usize], net.node_y[st as usize]);
    let k_st = net.k_at(sy);
    let mut near_flagged = Vec::new();
    for e in 0..net.edge_count() as u32 {
        if !net.edge_ok(e) || net.project(e, sx, sy).1 / k_st > 300.0 {
            continue;
        }
        let issues = net.validate_only(&[e], &[], &[]);
        if issues.iter().any(|i| matches!(i, Issue::Geom { issue: GeomIssue::RadiusTooSmall(_), .. })) {
            near_flagged.push(e);
            eprintln!("flagged near Palmeiras-Barra Funda: e={e} built={}/{} issues={issues:?}", net.built_tracks(e), net.edge_recs[e as usize].recs().len());
        }
    }
    assert!(near_flagged.contains(&535) && near_flagged.contains(&2008), "expected her tight pieces flagged: {near_flagged:?}");

    let count_new = |api: &TrackApi| -> usize {
        let n = &api.w.net;
        (0..n.edge_count() as u32)
            .filter(|&e| {
                if !n.edge_ok(e) {
                    return false;
                }
                let verts = n.edge_vertices(e);
                let min_r = n.edge_kind[e as usize].spec().min_radius;
                let f = geom::at_least(n.fit_shape(&verts), min_r);
                let centre_tight = f.issues.iter().any(|g| matches!(g, GeomIssue::RadiusTooSmall(_)));
                let all_tight = n.validate_only(&[e], &[], &[]).iter().any(|i| matches!(i, Issue::Geom { issue: GeomIssue::RadiusTooSmall(_), .. }));
                all_tight && !centre_tight
            })
            .count()
    };
    eprintln!("Sao Paulo new-check-only count: {}", count_new(&a));
    for (name, path) in city_saves() {
        let Some(c) = load_real(&path) else {
            eprintln!("{name}: missing {path}");
            continue;
        };
        eprintln!("{name} new-check-only count: {}", count_new(&c));
    }
}

#[test]
#[ignore]
fn t7350b_singapore_split_lines_run() {
    let path = std::env::var("T7360_SAVE").unwrap_or_else(|_| {
        let in_tree = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../artifacts/trainworld/feedback/discord/bug-reports/1581766209769054360-1-trainsworld-singapore-day-292_1.save"
        );
        if std::path::Path::new(in_tree).exists() {
            in_tree.to_string()
        } else {
            concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../../../../artifacts/trainworld/feedback/discord/bug-reports/1581766209769054360-1-trainsworld-singapore-day-292_1.save"
            )
            .to_string()
        }
    });
    let a = load_real(&path).unwrap_or_else(|| panic!("Singapore save missing at {path}"));
    // The three stopped lines plus the eight others whose routes detoured after T-7286.
    // Expected (line_id, stop_count, pre_7286_length_m).
    let expected: &[(u32, usize, f64)] = &[
        (87, 22, 10179.0),
        (102, 24, 20786.0),
        (169, 30, 20740.0),
        (89, 13, 6851.0),
        (92, 13, 5296.0),
        (103, 46, 32804.0),
        (154, 14, 5302.0),
        (193, 21, 9773.0),
        (194, 28, 16032.0),
        (195, 19, 11307.0),
        (201, 14, 6152.0),
    ];
    let info = a.lines_info();
    for &(l, stops, want_len) in expected {
        assert!(!a.line_broken(l), "L{l} must run (issue={})", a.line_issue(l));
        assert!(a.w.net.check_line(l).is_ok(), "L{l} check_line failed: {}", a.line_issue(l));
        assert_eq!(a.line_stops(l).len(), stops, "L{l} stop count");
        let len = info.chunks_exact(LINE_INFO_STRIDE).find(|r| r[0] as u32 == l).map_or(0.0, |r| r[9]);
        assert!((len - want_len).abs() <= 50.0, "L{l} route length {len:.0} m vs pre-T-7286 {want_len:.0} m");
    }

    // At n8468 the double keeps its 4 m spacing and each single meets its own track.
    let n = 8468u32;
    assert!(a.w.net.node_ok(n), "n8468 must exist");
    let p = a.w.net.ports_at(n);
    let mut dbl = None;
    let mut singles = vec![];
    for k in 0..p.n as usize {
        let c = p.end[k];
        let e = c >> 1;
        match a.w.net.edge_tracks[e as usize] {
            2 => dbl = Some((e, (c & 1) as usize)),
            1 => singles.push((e, (c & 1) as usize)),
            _ => {}
        }
    }
    let (de, dw) = dbl.expect("double piece at n8468");
    assert_eq!(singles.len(), 2, "two singles at n8468");
    let rows = a.track_rows();
    let n_tracks = rows[0] as usize;
    let end_offs = |edge: u32, end: usize| -> Vec<f32> {
        (0..n_tracks)
            .filter_map(|i| {
                let k = 1 + i * 7;
                (rows[k + 1] as u32 == edge).then_some(rows[k + 5 + end])
            })
            .collect()
    };
    let d_offs = end_offs(de, dw);
    assert_eq!(d_offs.len(), 2, "double has 2 tracks at n8468");
    assert!((d_offs[0] - d_offs[1]).abs() >= 3.5, "double stays 4 m wide at n8468: {d_offs:?}");
    let mut paired_slots = vec![];
    for &(se, sw) in &singles {
        let links = a.w.net.linked_ends(se << 1 | sw as u32, 0);
        assert_eq!(links.len(), 1, "single e{se} paired 1-to-1 at n8468: {links:?}");
        assert_eq!(links[0].0, de << 1 | dw as u32, "single e{se} paired to double e{de}");
        paired_slots.push(links[0].1);
    }
    assert_ne!(paired_slots[0], paired_slots[1], "singles paired to distinct tracks at n8468");

    // T-7381: the same Singapore save re-saved in 0.5.0.5 (level 105) keeps all 203 lines running,
    // the 11 lines at their 0.4 stop counts and lengths, every single's direction by position, and widens no piece.
    let beta_path = std::env::var("T7381_BETA_NET").unwrap_or_else(|_| {
        let in_tree = concat!(env!("CARGO_MANIFEST_DIR"), "/../../artifacts/trainworld/scratch/t7381/sg-beta105.net");
        if std::path::Path::new(in_tree).exists() {
            in_tree.to_string()
        } else {
            concat!(env!("CARGO_MANIFEST_DIR"), "/../../../../artifacts/trainworld/scratch/t7381/sg-beta105.net").to_string()
        }
    });
    let beta_bytes = std::fs::read(&beta_path).unwrap_or_else(|e| panic!("missing {beta_path}: {e}"));
    let raw_beta = crate::track::save::decode_at(&beta_bytes, 105).expect("decode sg-beta105.net");
    let raw_singles: usize = (0..raw_beta.edge_count() as u32)
        .filter(|&e| raw_beta.edge_ok(e) && raw_beta.edge_tracks[e as usize] == 1)
        .count();
    let raw_edges: usize = (0..raw_beta.edge_count() as u32).filter(|&e| raw_beta.edge_ok(e)).count();

    let mut b = TrackApi::new(0.0, 0.0, true);
    b.set_load_level(105);
    assert!(b.load(&beta_bytes), "sg-beta105.net loads at level 105");
    let live_lines: Vec<u32> = (0..b.w.net.line_count() as u32).filter(|&l| b.w.net.line_ok(l)).collect();
    assert_eq!(live_lines.len(), 203, "all 203 lines present in beta save");
    for &l in &live_lines {
        assert!(!b.line_broken(l), "beta L{l} must run (issue={})", b.line_issue(l));
    }
    let b_info = b.lines_info();
    for &(l, stops, want_len) in expected {
        assert_eq!(b.line_stops(l).len(), stops, "beta L{l} stop count");
        let len = b_info.chunks_exact(LINE_INFO_STRIDE).find(|r| r[0] as u32 == l).map_or(0.0, |r| r[9]);
        assert!((len - want_len).abs() <= 50.0, "beta L{l} route length {len:.0} m vs 0.4 {want_len:.0} m");
    }
    let after_singles: usize = (0..b.w.net.edge_count() as u32)
        .filter(|&e| b.w.net.edge_ok(e) && b.w.net.edge_tracks[e as usize] == 1)
        .count();
    let after_edges: usize = (0..b.w.net.edge_count() as u32).filter(|&e| b.w.net.edge_ok(e)).count();
    assert_eq!(after_singles, raw_singles, "no single widened on beta load");
    assert_eq!(after_edges, raw_edges, "no loop pieces added on beta load");

    // Every single's direction in the beta load matches the 0.4 load by position (endpoints + midpoint,
    // so parallel split singles between the same two nodes stay distinct).
    let single_key = |api: &TrackApi, e: u32| -> ((i64, i64, i64, i64, i64, i64), bool) {
        let (na, nb) = (api.w.net.edge_a[e as usize] as usize, api.w.net.edge_b[e as usize] as usize);
        let p0 = (api.w.net.node_x[na].round() as i64, api.w.net.node_y[na].round() as i64);
        let p1 = (api.w.net.node_x[nb].round() as i64, api.w.net.node_y[nb].round() as i64);
        let (mx, my, _) = crate::track::geom::pos_at(api.w.net.edge_pieces(e), api.w.net.edge_len[e as usize] * 0.5);
        let mid = (mx.round() as i64, my.round() as i64);
        if p0 <= p1 { ((p0.0, p0.1, p1.0, p1.1, mid.0, mid.1), false) } else { ((p1.0, p1.1, p0.0, p0.1, mid.0, mid.1), true) }
    };
    let canon_way = |w: u8, flipped: bool| match (w, flipped) {
        (1, true) => 2,
        (2, true) => 1,
        (w, _) => w,
    };
    let mut ways_04: std::collections::HashMap<_, Vec<u8>> = std::collections::HashMap::new();
    for e in 0..a.w.net.edge_count() as u32 {
        if a.w.net.edge_ok(e) && a.w.net.edge_tracks[e as usize] == 1 {
            let (key, fl) = single_key(&a, e);
            ways_04.entry(key).or_default().push(canon_way(a.w.net.edge_way(e), fl));
        }
    }
    let mut ways_beta: std::collections::HashMap<_, Vec<(u8, u32)>> = std::collections::HashMap::new();
    for e in 0..b.w.net.edge_count() as u32 {
        if b.w.net.edge_ok(e) && b.w.net.edge_tracks[e as usize] == 1 {
            let (key, fl) = single_key(&b, e);
            ways_beta.entry(key).or_default().push((canon_way(b.w.net.edge_way(e), fl), e));
        }
    }
    let mut matched = 0usize;
    let mut mismatches = 0usize;
    for (key, entries) in ways_beta {
        if let Some(mut w04) = ways_04.remove(&key) {
            let mut wb: Vec<u8> = entries.iter().map(|&(w, _)| w).collect();
            wb.sort_unstable();
            w04.sort_unstable();
            if wb != w04 {
                mismatches += 1;
                let edges: Vec<u32> = entries.iter().map(|&(_, e)| e).collect();
                let xos: Vec<bool> = edges.iter().map(|&e| b.w.net.crossover_across(e)).collect();
                let lines: Vec<u32> = edges.iter().flat_map(|&e| b.w.net.lines_on_edge(e).iter().copied()).collect();
                eprintln!(
                    "MISMATCH place={key:?} 0.4={w04:?} beta={wb:?} count=({},{}) edges={edges:?} xo_across={xos:?} lines={lines:?}",
                    w04.len(),
                    wb.len()
                );
            }
            matched += wb.len();
        }
    }
    assert_eq!(mismatches, 0, "found {mismatches} direction mismatches between beta and 0.4 loads");
    assert!(matched > 100, "expected >100 position-matched singles, got {matched}");

    // T-7381: Helsinki day-121 (level 93) has doubles with a player-set two-way track (`ways=[3,1]`);
    // `join_vote_04` reads `slot_ways` so its split singles stay two-way and L7 keeps running.
    let helsinki_path = std::env::var("T7381_HELSINKI_SAVE").unwrap_or_else(|_| {
        let in_tree = concat!(env!("CARGO_MANIFEST_DIR"), "/../../artifacts/trainworld/scratch/t6473/fetched/trainsworld-helsinki-day-121.save");
        if std::path::Path::new(in_tree).exists() {
            in_tree.to_string()
        } else {
            concat!(env!("CARGO_MANIFEST_DIR"), "/../../../../artifacts/trainworld/scratch/t6473/fetched/trainsworld-helsinki-day-121.save").to_string()
        }
    });
    let h = load_real(&helsinki_path).unwrap_or_else(|| panic!("Helsinki day-121 save missing at {helsinki_path}"));
    assert!(!h.line_broken(7), "Helsinki day-121 L7 must run (issue={})", h.line_issue(7));
    assert!(h.w.net.check_line(7).is_ok(), "Helsinki day-121 L7 check_line failed: {}", h.line_issue(7));
}

/// T-8106's count, for the held saves. `T8106_SAVES` is a folder, or several as in PATH, searched with their own folders.
/// Loads each save and, where it is under 3 MB, makes edits to every line with waypoints, undoing each. Prints the saved
/// waypoints that have neither of their stops left (NEITHER), where the old and the new rule put one differently (LOADING,
/// EDIT) and how each edit ends (RESULT).
#[test]
#[ignore]
fn t8106_where_waypoints_go() {
    use crate::track::old_place::SAID;
    let from = std::env::var_os("T8106_SAVES").expect("T8106_SAVES names a folder of saves");
    let mut folders: Vec<_> = std::env::split_paths(&from).collect();
    let mut files = vec![];
    while let Some(folder) = folders.pop() {
        for entry in std::fs::read_dir(&folder).unwrap_or_else(|e| panic!("{}: {e}", folder.display())) {
            let path = entry.unwrap().path();
            if path.is_dir() {
                folders.push(path);
            } else if path.extension().is_some_and(|x| x == "save") {
                files.push(path);
            }
        }
    }
    files.sort();
    let mut seen = std::collections::HashSet::new();
    let (mut read, mut unread, mut lines, mut vias, mut edits, mut refused, mut stopped) = (0, 0, 0, 0, 0, 0, 0);
    let mut loading = std::collections::BTreeMap::<String, usize>::new();
    let mut editing = std::collections::BTreeMap::<String, usize>::new();
    let kind = |said: &str| said.split('\t').next().unwrap().to_string();
    for path in &files {
        SAID.take();
        let open = || std::panic::catch_unwind(|| {
            let (level, raw) = save_net(path.to_str().unwrap()).unwrap();
            let mut a = crate::track::wasm::test_util::api_rich();
            a.w.allow_invariant_breaks();
            a.set_load_level(level);
            assert!(a.load(super::saves::split_eras(&raw).0));
            a.w.allow_invariant_breaks();
            a
        });
        let Ok(mut a) = open() else {
            unread += 1;
            println!("NOT READ {}", path.display());
            continue;
        };
        let net = &a.w.net;
        let with: Vec<u32> = (0..net.line_count() as u32).filter(|&l| net.line_ok(l) && !net.line_vias(l).is_empty()).collect();
        read += 1;
        for said in SAID.take() {
            *loading.entry(kind(&said)).or_default() += 1;
            println!("LOADING {}\t{said}", path.display());
        }
        lines += with.len();
        let small = std::fs::metadata(path).unwrap().len() < 3_000_000;
        for l in with {
            vias += a.w.net.line_vias(l).len();
            let was = a.w.net.line_data(l).unwrap();
            if !small || !seen.insert(format!("{:?} {:?} {}", was.circuit, was.stops, was.one_way)) {
                continue;
            }
            let stops = was.stops.clone();
            let n = stops.len();
            let shut = n > 2 && stops[0] == stops[n - 1];
            let mut asks: Vec<(String, Vec<u32>)> = vec![];
            for i in 0..n {
                let mut s = stops.clone();
                s.remove(i);
                asks.push((format!("take out {i}"), s));
                if i + 2 < n {
                    let mut s = stops.clone();
                    s.swap(i, i + 1);
                    asks.push((format!("swap {i}"), s));
                }
            }
            let near = |k: usize| (0..a.w.net.node_count() as u32).filter(|&s| a.w.net.is_station(s) && !stops.contains(&s)).min_by(|&s, &t| {
                let d = |s: u32| (a.w.net.node_x[s as usize] - a.w.net.node_x[stops[k] as usize]).hypot(a.w.net.node_y[s as usize] - a.w.net.node_y[stops[k] as usize]);
                d(s).total_cmp(&d(t))
            });
            for i in 0..=n {
                if let Some(x) = near(i.min(n - 1)) {
                    let mut s = stops.clone();
                    s.insert(i, x);
                    asks.push((format!("put in {i}"), s));
                }
            }
            asks.push(("turn round".into(), stops.iter().rev().copied().collect()));
            asks.push(if shut { ("open".into(), stops[..n - 1].to_vec()) } else { ("close".into(), stops.iter().copied().chain([stops[0]]).collect()) });
            type Do = Box<dyn Fn(&mut TrackApi) -> u32>;
            let mut all: Vec<(String, Do)> = asks.into_iter().map(|(what, s)| (what, Box::new(move |a: &mut TrackApi| a.set_stops(l, &s)) as Do)).collect();
            all.push(("one way".into(), Box::new(move |a| a.set_line_one_way(l, !a.w.net.line_one_way[l as usize]))));
            if !shut {
                for from_first in [false, true] {
                    let s = if from_first { stops[0] } else { stops[n - 1] };
                    all.push(("turn end".into(), Box::new(move |a| a.turn_end(l, s))));
                }
            }
            for (what, edit) in all {
                edits += 1;
                SAID.take();
                let code = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let code = edit(&mut a);
                    a.settle_owed();
                    code
                }));
                let mut said = SAID.take();
                said.sort();
                said.dedup();
                for said in said {
                    *editing.entry(kind(&said)).or_default() += 1;
                    println!("EDIT {} line {l} {what} -> {code:?}\t{said}", path.display());
                }
                let ends = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let d = a.w.net.line_data(l).unwrap();
                    let laps = [0, 1].map(|r| {
                        let vias: Vec<_> = d.circuit.vias(r).map(|(hop, v)| format!("v{}@{hop}", v.piece)).collect();
                        format!("{:?} {vias:?}", d.circuit.runs()[r].iter().map(|s| s.serves).collect::<Vec<_>>())
                    });
                    format!("one way {} broken {} {laps:?} {}", a.w.net.line_one_way[l as usize], a.line_broken(l), a.issue_kinds())
                }));
                println!("RESULT {} line {l} {what} -> {code:?} {ends:?}", path.file_name().unwrap().to_string_lossy());
                refused += usize::from(matches!(code, Ok(1..)));
                stopped += usize::from(code.is_err());
                let undone = code.as_ref().is_ok_and(|&c| c != 0 || std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| a.undo() == 0)).unwrap_or(false));
                if !undone {
                    let Ok(again) = open() else { break };
                    a = again;
                }
            }
        }
    }
    println!("T-8106: {read} saves read, {unread} not; {lines} lines with {vias} waypoints; loading {loading:?}; {edits} edits, {refused} refused, {stopped} stopped at a test's own check, {editing:?}");
}

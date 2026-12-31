//! docs/architecture.md "Real networks"

use crate::track::net::{LoopKind, Network};
use crate::track::params::ROW_SLOT;
use crate::track::upgrades::TERMINAL;
use crate::track::wasm::TrackApi;
use crate::track::world::TrackWorld;

#[cfg(any(test, not(target_arch = "wasm32")))]
pub fn reroute(w: TrackWorld) -> TrackWorld {
    let mut api = TrackApi::of_world(w);
    reroute_lines(&mut api);
    api.into_world()
}

#[cfg(any(test, not(target_arch = "wasm32")))]
pub fn reroute_lines(api: &mut TrackApi) {
    let lengths: Vec<_> = api.world().svc.lines.iter().map(|s| s.lap_m()).collect();
    api.reroute_on_track();
    let w = api.world();
    for (l, old) in lengths.into_iter().enumerate() {
        let new = w.svc.lines[l].lap_m();
        if old != new {
            eprintln!("line {l} ({}): {old:.1} m -> {new:.1} m", w.net.line_name[l]);
        }
    }
}

// Which side of its first stop a closed line comes in and leaves by is known only on a derived network, and the lines are
// laid before that.
pub fn loop_kinds(net: &mut Network) {
    net.balloons_old = true;
    net.touch_all();
    let t = net.take_touch();
    net.derive(&t);
}

// Real termini turn trains on all their platforms, also where another line runs on. Returns how many were given.
pub fn give_terminals(net: &mut Network) -> usize {
    let mut given = 0;
    for l in 0..net.line_count() as u32 {
        if !net.line_ok(l) || net.line_loop(l) == LoopKind::Circle {
            continue;
        }
        let &[first, .., last] = net.line_stops(l) else { continue };
        for n in [first, last] {
            let mut d = net.station_data(n).unwrap();
            if d.upgrades & TERMINAL == 0 {
                d.upgrades |= TERMINAL;
                net.set_station(n, Some(d)).unwrap();
                given += 1;
            }
        }
    }
    given
}

// Each real line has a continuous path, so its first piece identifies the whole group it votes in.
// Each line gives its id, route, whether it runs opposite to the network, and trains an hour.
pub fn keep_sides(w: &mut TrackWorld, lines: &[(u32, &str, bool, f64)]) {
    let net = &w.net;
    let mut group = vec![None; net.edge_count()];
    let mut votes = vec![];
    for e in 0..net.edge_count() {
        if group[e].is_some() || !net.edge_ok(e as u32) {
            continue;
        }
        let id = votes.len();
        votes.push([0.0, 0.0]);
        group[e] = Some(id);
        let mut stack = vec![e];
        while let Some(piece) = stack.pop() {
            for n in [net.edge_a[piece], net.edge_b[piece]] {
                for &end in net.node_ports[n as usize].ends() {
                    let next = (end >> 1) as usize;
                    if group[next].is_none() {
                        group[next] = Some(id);
                        stack.push(next);
                    }
                }
            }
        }
    }
    let mut voters = vec![];
    for &(l, route, other, tph) in lines {
        if let Some(&p) = net.line_path(l).first() {
            let id = group[crate::track::net::path_edge(p) as usize].unwrap();
            votes[id][usize::from(other)] += tph;
            voters.push((l, route, id, other));
        }
    }
    let turn = |id: usize| votes[id][1] > votes[id][0];
    for (id, [home, other]) in votes.iter().enumerate() {
        if turn(id) {
            eprintln!("turning group {id}: {other} against {home} trains per hour");
        }
    }
    for (l, route, id, other) in voters {
        if turn(id) != other {
            eprintln!("{route} line {l} ({}) in group {id} runs opposite to its side", net.line_name[l as usize]);
        }
    }
    let pieces: Vec<_> = group.into_iter().map(|id| id.is_some_and(turn)).collect();
    if pieces.contains(&true) {
        w.turn_pieces(&pieces);
    }
}

const TARGET: f64 = 0.9;

// Same visible capacity rows as itemsOf in TroubleList.tsx.
pub fn capacity_rows(api: &TrackApi) -> [Vec<[f64; 8]>; 3] {
    std::array::from_fn(|row| {
        api.markers(row).chunks_exact(8).filter(|m| {
            m[2] > 1.0 || m[6] != 0.0 || (m[2] >= TARGET && m[3].round() >= 2.0)
        }).map(|m| m.try_into().unwrap()).collect()
    })
}

const FIT_PASSES: usize = 5;

// Fewer trains change every round trip, so a pass can still leave a place over the target.
pub fn fit_trains(w: &mut TrackWorld) {
    for _ in 0..FIT_PASSES {
        if !fit_once(w) {
            break;
        }
    }
}

// Returns whether any line's trains changed.
fn fit_once(w: &mut TrackWorld) -> bool {
    let ids: Vec<_> = (0..w.net.line_count()).filter(|&l| w.net.line_ok(l as u32) && w.svc.lines[l].running).collect();
    let before: Vec<_> = ids.iter().map(|&l| w.net.line_trains[l].expect("allocate trains before fitting")).collect();
    let mut counts = before.clone();
    let mut rates = vec![[0.0; 3]; ids.len()];
    let mut cut = vec![[false; 3]; ids.len()];
    for (row, slot) in ROW_SLOT.into_iter().enumerate() {
        let want: Vec<_> = ids.iter().map(|&l| (l as u32, w.net.line_tph[l][slot] as f64 / TARGET)).collect();
        for (i, fit) in w.svc.cap.fill(&w.net, &want, &[], &[], &[], slot).into_iter().enumerate() {
            rates[i][row] = (fit * TARGET) as f32;
            cut[i][row] = fit < want[i].1;
        }
    }
    if !cut.iter().flatten().any(|&c| c) {
        return false;
    }
    // At the old counts, waits at a full place inflate the round trip and hence the fleet.
    for (i, &l) in ids.iter().enumerate() {
        w.net.set_auto(l as u32, None, None).unwrap();
        w.net.set_tph(l as u32, rates[i]).unwrap();
    }
    w.net.rates_from_save = false;
    w.rebuild_service();
    for (i, &l) in ids.iter().enumerate() {
        let svc = &w.svc.lines[l];
        let unit = if svc.paired() { 2 } else { 1 };
        let mut ceiling = u32::MAX;
        for (row, slot) in ROW_SLOT.into_iter().enumerate() {
            if cut[i][row] {
                let trains = (rates[i][row] as f64 * svc.round_trip[slot] / 3600.0).floor() as u32;
                ceiling = ceiling.min(unit * (trains / unit).max(1));
            }
            counts[i][row] = counts[i][row].min(ceiling);
            if ceiling != u32::MAX { ceiling = counts[i][row]; }
        }
        w.net.set_auto(l as u32, None, Some(counts[i])).unwrap();
    }
    w.rebuild_service();
    counts != before
}

fn ends(net: &Network, line: u32) -> String {
    let stops = net.line_stops(line);
    let Some((&first, &last)) = stops.first().zip(stops.last()) else { return String::new() };
    let name = |n| net.station_name(n).split(" / ").next().unwrap();
    let (a, b) = (name(first), name(last));
    if a == b { a.to_owned() } else { format!("{a} - {b}") }
}

// Real network codes follow letterOf in app/src/game/lineLetter.ts before the ends are added.
fn letter_of(name: &str) -> String {
    if let Some(n) = name.strip_prefix("Line ").or_else(|| name.strip_prefix("Bus ")) {
        if (1..=4).contains(&n.chars().count()) && !n.contains(char::is_whitespace) {
            return n.to_owned();
        }
    }
    let t = name.trim();
    if (1..=5).contains(&t.len()) && t.bytes().all(|c| c.is_ascii_alphanumeric())
        && (t.bytes().any(|c| c.is_ascii_digit()) || t.bytes().all(|c| c.is_ascii_uppercase())) {
        return t.to_owned();
    }
    t.chars().next().unwrap_or('?').to_uppercase().collect()
}

pub fn name_lines(net: &mut Network) {
    use std::collections::HashMap;
    let mut groups = HashMap::<String, Vec<u32>>::new();
    for l in 0..net.line_count() as u32 {
        let name = &net.line_name[l as usize];
        // Equal ends leave no separator on a finished ring. Its stored bullet also protects hand-picked symbols.
        if net.line_ok(l) && net.line_symbol[l as usize].is_empty() && !name.contains(" - ") {
            groups.entry(name.clone()).or_default().push(l);
        }
    }
    for (code, lines) in groups.into_iter().filter(|(_, ls)| ls.len() > 1) {
        let mut longest = HashMap::<String, usize>::new();
        for &l in &lines {
            let name = format!("{code} {}", ends(net, l));
            let n = net.line_stops(l).len();
            let max = longest.entry(name.clone()).or_default();
            *max = (*max).max(n);
            net.line_name[l as usize] = name;
            net.line_symbol[l as usize] = letter_of(&code);
        }
        for l in lines {
            if net.line_stops(l).len() < longest[&net.line_name[l as usize]] {
                net.line_name[l as usize].push_str(" express");
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::track::wasm::test_util::{free, node_near, scenes};

    fn line(a: &mut TrackApi, stops: &[u32], name: &str) -> u32 {
        let id = a.new_line_id();
        assert_eq!(a.set_line_with_trains(id, stops, 2, 1, 1, 0, 0, name.into()), 0, "line {name}");
        id
    }

    // Real saves choose sides before the return paths and their crossovers exist.
    fn real_lines<'a>(mut a: TrackApi, routes: &[([u32; 2], &'a str, bool, f64)]) -> (TrackWorld, Vec<(u32, &'a str, bool, f64)>) {
        assert_eq!(a.construct_all(), 0);
        let mut w = a.into_world();
        crate::track::tests::terminals_at_dead_ends(&mut w);
        let mut lines = vec![];
        for &(stops, kind, other, tph) in routes {
            let id = w.net.alloc_line();
            let mut d = crate::track::tests::line_data(&w, &stops, id, None);
            d.tph[0] = tph as f32;
            w.net.set_line(id, Some(d)).unwrap();
            lines.push((id, kind, other, tph));
        }
        w.reload();
        if w.merge_old_stations().0 > 0 {
            w.reload();
        }
        (w, lines)
    }

    // docs/world.md "Design"
    #[test]
    fn t8405_each_group_keeps_its_kinds_side() {
        use crate::track::params::TrackKind;
        use crate::track::wasm::test_util::{api_rich, tool_station};

        let mut a = api_rich();
        let mut routes = vec![];
        for (kind, y) in [("metro", 0.0), ("tram", 2000.0)] {
            a.set_route_kind(TrackKind::of_real_line(kind, false).unwrap().0 as u8);
            assert_eq!(a.add_route(&[free(0.0, y), free(4000.0, y)].concat(), &[], 2, false), 0);
            let stops = [0.0, 4000.0].map(|x| {
                let n = node_near(&a, x, y);
                tool_station(&mut a, n, 60, &format!("{kind} {x}"))
            });
            routes.push((stops, kind, kind == "tram", 6.0));
        }
        let (mut w, lines) = real_lines(a, &routes);
        keep_sides(&mut w, &lines);
        for &(l, kind, ..) in &lines {
            assert!(!w.net.line_path(l).is_empty());
            for &p in w.net.line_path(l) {
                assert_eq!(w.net.side_of(crate::track::net::path_edge(p)), w.net.right_hand == (kind == "metro"));
            }
        }
        w.store_initial_joins().unwrap();
        for &(id, ..) in &lines {
            let d = w.net.line_data(id).unwrap();
            let (op, left) = crate::track::wasm::cycle_new_line(&mut w, id, d);
            assert!(left.is_none(), "{left:?}");
            w.apply(op).unwrap();
        }
        w = reroute(w);
        w.allocate_unallocated();
        fit_trains(&mut w);
        for (l, kind, ..) in lines {
            let svc = &w.svc.lines[l as usize];
            assert!(svc.running, "{kind}");
            assert_eq!(svc.ends.each_ref().map(|end| end.station), [Some(svc.stops[1]), Some(svc.stops[0])], "{kind}");
        }
    }

    // docs/world.md "Design"
    #[test]
    fn t8405_shared_track_takes_the_side_with_more_trains() {
        use crate::track::wasm::test_util::{api_rich, tool_station};

        for tph in [6.0, 8.0] {
            let mut a = api_rich();
            assert_eq!(a.add_route(&[free(0.0, 0.0), free(5000.0, 0.0)].concat(), &[], 2, false), 0);
            let e = scenes::piece_near(&a, 2500.0, 0.0);
            let joint = [2.0, e as f64, 2500.0, 0.0, 0.0];
            assert_eq!(a.add_route(&[joint, free(4500.0, 2000.0)].concat(), &[], 2, false), 0);
            let [trunk, main, branch] = [(0.0, 0.0), (5000.0, 0.0), (4500.0, 2000.0)].map(|(x, y)| {
                let n = node_near(&a, x, y);
                tool_station(&mut a, n, 120, &format!("S{x}"))
            });
            let (mut w, lines) = real_lines(a, &[([trunk, main], "metro", false, 6.0), ([trunk, branch], "commuter", true, tph)]);
            keep_sides(&mut w, &lines);
            for (l, ..) in lines {
                assert!(!w.net.line_path(l).is_empty());
                for &p in w.net.line_path(l) {
                    assert_eq!(w.net.side_of(crate::track::net::path_edge(p)), w.net.right_hand == (tph == 6.0));
                }
            }
        }
    }

    // docs/architecture.md "Real networks"
    #[test]
    fn t8470_real_lines_keep_their_trains_after_reload() {
        use crate::track::params::{TrackKind, TrainType};
        use crate::track::wasm::test_util::{api_rich, tool_station};

        let mut a = api_rich();
        let mut lines = vec![];
        for (y, name, expected, cars) in [
            (0.0, "metro", TrainType::Metro, 6),
            (2000.0, "monorail", TrainType::Monorail, 4),
            (4000.0, "maglev", TrainType::Maglev, 3),
        ] {
            let (kind, train) = TrackKind::of_real_line(name, false).unwrap();
            a.set_route_kind(kind as u8);
            assert_eq!(a.add_route(&[free(0.0, y), free(8000.0, y)].concat(), &[], 2, false), 0);
            let stops = [0.0, 8000.0].map(|x| {
                let n = node_near(&a, x, y);
                tool_station(&mut a, n, 120, &format!("{name} {x}"))
            });
            let id = a.new_line_id();
            assert_eq!(a.set_line_with_trains(id, &stops, 2, 1, 1, train.line_cars(cars), 0, name.into()), 0);
            if TrainType::PICKS.contains(&train) {
                assert_eq!(a.set_line_type(id, train as u8), 0);
            }
            lines.push((id, expected, cars));
        }
        assert_eq!(a.construct_all(), 0);
        let bytes = a.save();
        let mut loaded = api_rich();
        assert!(loaded.load(&bytes));
        for (id, expected, cars) in lines {
            let svc = &loaded.world().svc.lines[id as usize];
            assert!(svc.running, "{expected:?}");
            assert_eq!(loaded.world().net.line_type(id), expected);
            assert_eq!(svc.cars as u64, cars);
        }
    }

    // docs/architecture.md "Real networks"
    #[test]
    fn merge_shares_room_without_cutting_a_separate_line() {
        let y = scenes::y_junction();
        let mut a = y.a;
        let h = 20000.0;
        assert_eq!(a.add_route(&[free(0.0, h), free(4000.0, h)].concat(), &[], 2, false), 0);
        let e = scenes::piece_near(&a, 2000.0, h);
        let stops = [800.0, 3200.0].map(|x| {
            assert_eq!(a.add_station(3, e, x, h, 120, format!("S{x}")), 0);
            node_near(&a, x, h)
        });
        let apart = line(&mut a, &stops, "Apart") as usize;
        assert_eq!(a.construct_all(), 0);
        let mut w = a.into_world();
        for id in [y.main_line, y.branch_line] {
            w.net.set_auto(id, None, Some([10, 8, 1])).unwrap();
        }
        w.rebuild_service();
        let before = w.net.line_trains[apart];
        fit_trains(&mut w);
        let [a, b] = [y.main_line, y.branch_line].map(|l| w.net.line_trains[l as usize].unwrap());
        assert_eq!(a, b);
        assert!(a[0] < 10 && a[0] >= a[1] && a[1] >= a[2] && a[2] == 1);
        assert_eq!(w.net.line_trains[apart], before);
        let fits = |w: &TrackWorld| w.svc.cap.rho.iter().all(|r| ROW_SLOT.iter().all(|&s| r[s] <= TARGET));
        assert!(fits(&w));

        // One pass is enough here too: no test covers the repeat in `fit_trains` (notes/T-8551.md).
        let ring = scenes::double_ring();
        let mut a = ring.a;
        let l = line(&mut a, &[ring.st_a, ring.st_b, ring.st_c, ring.st_d, ring.st_a], "Ring");
        let mut w = a.into_world();
        w.net.set_auto(l, None, Some([40, 30, 2])).unwrap();
        w.rebuild_service();
        assert!(!fits(&w), "more trains than fit");
        fit_trains(&mut w);
        assert!(fits(&w));
    }

    // docs/architecture.md "Real networks"
    #[test]
    fn new_lines_turn_on_both_platforms_of_a_terminal() {
        use crate::track::wasm::cycle_new_line;
        for middle in [4000.0, 1777.0] {
            let scene = scenes::straight(2, 8000.0, &[(1000.0, "West"), (middle, "Middle"), (7000.0, "East")]);
            let mut a = scene.a;
            assert_eq!(a.construct_all(), 0);
            let mut w = a.into_world();
            // (all stored before the first is laid, as realsave does: the second then has a way over the first one's crossovers)
            let s = &scene.stations;
            let ids = [[s[0], s[2]], [s[0], s[1]], [s[0], s[1]]].map(|stops| {
                let id = w.net.alloc_line();
                let d = crate::track::tests::line_data(&w, &stops, id, Some([2, 1, 1]));
                w.net.set_line(id, Some(d)).unwrap();
                id
            });
            assert_eq!(give_terminals(&mut w.net), 3);
            w.reload();
            for id in ids {
                let d = w.net.line_data(id).unwrap();
                let (op, left) = cycle_new_line(&mut w, id, d);
                assert!(left.is_none(), "{left:?}");
                w.apply(op).unwrap();
            }
            w.rebuild_service();
            for id in ids {
                let places: Vec<_> = w.svc.lines[id as usize].ends.iter().map(|e| e.places()).collect();
                assert_eq!(places, [2, 2], "middle {middle}, line {id}");
            }
        }
    }

    // docs/architecture.md "Real networks"
    #[test]
    fn t8518_a_ring_laid_before_the_network_is_derived_is_a_circle() {
        use crate::track::{net::EdgeData, tests::{balloon_fixture, line_data, ring_fixture}, tracks::Tracks};
        let (ring, mut round) = ring_fixture();
        round.push(round[0]);
        let (balloon, [a, m, _, k]) = balloon_fixture();
        for (w, stops, kind, given) in [(ring, round, LoopKind::Circle, 0), (balloon, vec![a, m, k, m, a], LoopKind::Balloon, 1)] {
            let from = &w.net;
            let mut net = Network::new(0.0, 0.0, true);
            for n in 0..from.node_count() as u32 {
                assert_eq!(net.alloc_node(), n);
                net.set_node(n, from.node_data(n)).unwrap();
                net.set_station(n, from.station_data(n).map(|mut d| { d.upgrades = 0; d })).unwrap();
            }
            for e in 0..from.edge_count() as u32 {
                assert_eq!(net.alloc_edge(), e);
                // (the fixture's track ends are joined already; a real network's aren't yet)
                net.set_edge(e, from.edge_data(e).map(|d| EdgeData { tracks: Tracks::new(2), ..d })).unwrap();
            }
            let l = net.alloc_line();
            let mut d = line_data(&w, &stops, l, None);
            (d.loop_kind, d.one_way) = (LoopKind::None, false);
            net.set_line(l, Some(d)).unwrap();
            assert_eq!(net.lap_kind(&stops, net.line_path(l)), LoopKind::Balloon, "no side is known yet");
            loop_kinds(&mut net);
            assert_eq!(net.line_loop(l), kind);
            assert_eq!(give_terminals(&mut net), given, "{kind:?}");
            let mut w = TrackWorld::new(net);
            w.store_initial_joins().unwrap();
            let d = w.net.line_data(l).unwrap();
            let (op, left) = crate::track::wasm::cycle_new_line(&mut w, l, d);
            assert!(left.is_none(), "{kind:?}: {left:?}");
            w.apply(op).unwrap();
            let svc = &w.svc.lines[l as usize];
            assert_eq!((svc.kind, svc.running), (kind, true), "broken: {}", w.net.line_broken[l as usize]);
        }
    }

    // docs/architecture.md "Real networks"
    #[test]
    fn original_bullets() {
        for case in include_str!("../../app/src/game/line-letter.tsv").lines() {
            let (name, bullet) = case.split_once('\t').unwrap();
            assert_eq!(letter_of(name), bullet, "{name}");
        }
    }

    // docs/architecture.md "Real networks"
    #[test]
    fn ring_names_survive_a_second_finish() {
        let ring = scenes::double_ring();
        let mut a = ring.a;
        assert_eq!(a.set_station_name(ring.st_a, "Central".into()), 0);
        let stops = [ring.st_a, ring.st_b, ring.st_c, ring.st_d, ring.st_a];
        for _ in 0..2 {
            line(&mut a, &stops, "JC");
        }
        let net = &mut a.world_mut().net;
        assert_eq!(give_terminals(net), 0);
        for _ in 0..2 {
            name_lines(net);
            assert_eq!(net.line_name, ["JC Central", "JC Central"]);
            assert_eq!(net.line_symbol, ["JC", "JC"]);
        }
    }

    // docs/architecture.md "Real networks"
    #[test]
    fn existing_end_names_stay_as_written() {
        let scene = scenes::straight(2, 8000.0, &[(1000.0, "West"), (7000.0, "East")]);
        let mut a = scene.a;
        let name = "Detkovo - Povarovo";
        for _ in 0..2 {
            line(&mut a, &scene.stations, name);
        }
        let net = &mut a.world_mut().net;
        name_lines(net);
        assert_eq!(net.line_name, [name, name]);
        assert_eq!(net.line_symbol, ["", ""]);
    }

    // docs/architecture.md "Real networks"
    #[test]
    fn shared_codes_keep_their_bullets_and_distinguish_shorter_patterns() {
        for (code, first, last) in [("JC", "Nakatsugawa", "Nagoya"), ("E", "Kanayama", "Nagoyako"),
            ("L", "Inari-machi", "Kanayama-cho"), ("EAL", "Lo Wu", "Admiralty"), ("6", "Hauptbahnhof", "Hohenstuecken Nord")] {
            let scene = scenes::straight(2, 8000.0, &[(1000.0, first), (4000.0, "Middle"), (7000.0, last)]);
            let mut a = scene.a;
            let s = scene.stations;
            line(&mut a, &s, code);
            line(&mut a, &[s[0], s[2]], code);
            line(&mut a, &[s[0], s[2]], code);
            line(&mut a, &s[1..], code);
            let net = &mut a.world_mut().net;
            name_lines(net);
            assert_eq!(net.line_name[0], format!("{code} {first} - {last}"));
            assert_eq!(net.line_name[1], format!("{code} {first} - {last} express"));
            assert_eq!(net.line_name[2], net.line_name[1]);
            assert_eq!(net.line_name[3], format!("{code} Middle - {last}"));
            assert!(net.line_symbol.iter().all(|s| s == code));
        }
    }
}

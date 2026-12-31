//! docs/architecture.md "Real networks"

use crate::track::net::Network;
use crate::track::params::ROW_SLOT;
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

const TARGET: f64 = 0.9;

// Same visible capacity rows as itemsOf in TroubleList.tsx.
pub fn capacity_rows(api: &TrackApi) -> [Vec<[f64; 8]>; 3] {
    std::array::from_fn(|row| {
        api.markers(row).chunks_exact(8).filter(|m| {
            m[2] > 1.0 || m[6] != 0.0 || (m[2] >= TARGET && m[3].round() >= 2.0)
        }).map(|m| m.try_into().unwrap()).collect()
    })
}

pub fn fit_trains(w: &mut TrackWorld) {
    let ids: Vec<_> = (0..w.net.line_count()).filter(|&l| w.net.line_ok(l as u32) && w.svc.lines[l].running).collect();
    let mut counts: Vec<_> = ids.iter().map(|&l| w.net.line_trains[l].expect("allocate trains before fitting")).collect();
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
        return;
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
        assert!(w.svc.cap.rho.iter().all(|r| ROW_SLOT.iter().all(|&s| r[s] <= TARGET)));
    }

    // docs/architecture.md "Real networks"
    #[test]
    fn new_lines_turn_on_both_platforms_of_a_terminal() {
        use crate::track::{upgrades::TERMINAL, wasm::cycle_new_line};
        for east in [7000.0, 1777.0] {
            let scene = scenes::straight(2, 8000.0, &[(1000.0, "West"), (east, "East")]);
            let mut a = scene.a;
            assert_eq!(a.construct_all(), 0);
            assert_eq!(a.set_station_upgrade(&scene.stations, TERMINAL, true), 0);
            let mut w = a.into_world();
            // (all stored before the first is laid, as realsave does: the second then has a way over the first one's crossovers)
            let ids = [0, 1].map(|_| {
                let id = w.net.alloc_line();
                let d = crate::track::tests::line_data(&w, &scene.stations, id, Some([2, 1, 1]));
                w.net.set_line(id, Some(d)).unwrap();
                id
            });
            for id in ids {
                let d = w.net.line_data(id).unwrap();
                let (op, left) = cycle_new_line(&mut w, id, d);
                assert!(left.is_none(), "{left:?}");
                w.apply(op).unwrap();
            }
            w.rebuild_service();
            for id in ids {
                let places: Vec<_> = w.svc.lines[id as usize].ends.iter().map(|e| e.places()).collect();
                assert_eq!(places, [2, 2], "east {east}, line {id}");
            }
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

//! docs/architecture.md "Real networks"

use crate::track::circuit::{laps_with, Circuit};
use crate::track::names::end_names;
use crate::track::net::{path_edge, path_key, CycleInput, Issue, LineData, LoopKind, Network, View};
use crate::track::params::ROW_SLOT;
use crate::track::runs::run_visits;
use crate::track::upgrades::TERMINAL;
use crate::track::vias::TrackSpot;
use crate::track::wasm::{cycle_new_line, TrackApi};
use crate::track::world::{Op, TrackWorld};
use std::collections::BTreeMap;

pub fn reroute(w: TrackWorld) -> TrackWorld {
    let mut api = TrackApi::of_world(w);
    reroute_lines(&mut api);
    api.into_world()
}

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

// The router takes each line's quickest way, so lines planned on tracks side by side would all pile onto one of them. While
// they are laid, a waypoint on each such piece keeps a line on the track it has. Returns the lines given waypoints, with how
// often each turns back as planned.
pub fn hold_ways(w: &mut TrackWorld) -> BTreeMap<u32, Turns> {
    let mut held = BTreeMap::new();
    for l in 0..w.net.line_count() as u32 {
        let net = &w.net;
        let Some(d) = net.line_data(l).filter(|d| d.bus.is_none() && d.ferry.is_none() && !d.path.is_empty() && !d.circuit.has_vias()) else { continue };
        let Some(vias) = way_vias(net, l, &d) else {
            eprintln!("line {l} ({}) not held: its way misses a stop", d.name);
            continue;
        };
        if !vias.is_empty() {
            held.insert(l, turns_back(net, l));
            w.net.line_circuit[l as usize] = Circuit::of(laps_with(d.circuit.runs(), vias));
        }
    }
    held
}

// The waypoints (run, hop, spot) that keep line `l` on its way. None where a run's way misses one of its stops, since its
// hops can't be told apart then.
fn way_vias(net: &Network, l: u32, d: &LineData) -> Option<Vec<(usize, usize, TrackSpot)>> {
    let input = CycleInput::of(net, l, d, View::Planned)?;
    let runs = input.runs();
    let back = match &d.back {
        Some(b) if !b.path.is_empty() => b.path.clone(),
        _ => d.path.iter().rev().map(|&p| net.reverse_entry(p)).collect(),
    };
    let paths = [&d.path[..], &back[..]];
    // Where trains turn, at a line's ends or partway, they need both tracks.
    let mut turns: Vec<u32> = if net.line_loop(l) == LoopKind::Circle { vec![] } else {
        paths.iter().flat_map(|path| [path.first(), path.last()]).flatten().map(|&p| path_edge(p)).collect()
    };
    for path in paths {
        turns.extend(net.path_reversals(path).into_iter().flat_map(|k| [path[k - 1], path[k]]).map(path_edge));
    }
    let shunt_m = net.shunt_m(&runs.runs);
    let mut vias = vec![];
    for (r, path) in paths.into_iter().enumerate().filter(|&(r, _)| !d.circuit.runs()[r].is_empty()) {
        let visits = run_visits(net, &runs, r, path);
        if visits.served.contains(&false) {
            return None;
        }
        for (hop, at) in visits.at.windows(2).enumerate() {
            for i in at[0] as usize..at[1] as usize {
                let piece = path_edge(path[i]);
                if turns.contains(&piece) || net.across(piece).next().is_none() {
                    continue;
                }
                let (a, b) = net.travelled(shunt_m, runs.runs[r], path, i)?;
                vias.push((r, hop, TrackSpot { piece, key: path_key(path[i]), s: ((a + b) / 2.0) as f32 }));
            }
        }
    }
    Some(vias)
}

// Takes the waypoints of `hold_ways` off again, each line's way staying as it is. Returns the lines that miss one.
pub fn release_ways(w: &mut TrackWorld, held: &BTreeMap<u32, Turns>) -> Vec<u32> {
    let net = &mut w.net;
    let held: Vec<u32> = held.keys().copied().collect();
    let strayed = held.iter().copied().filter(|&l| {
        let back = net.back_path(l).unwrap_or_default();
        let paths = [net.line_path(l), &back[..]];
        net.circuit(l).all_vias().any(|(r, _, v)| !paths[r].iter().any(|&p| (path_edge(p), path_key(p)) == (v.piece, v.key)))
    }).collect();
    for &l in &held {
        net.line_circuit[l as usize].retain_vias(|_, _| false);
    }
    net.touch_lines(&held);
    w.derive_pending();
    w.rebuild_service();
    strayed
}

// What was wrong with a line laid with its waypoints.
#[derive(Debug)]
pub enum Trouble {
    // It was laid again without them.
    Refused(Vec<Issue>),
    // It turns back on the way more often than planned. It keeps them unless it turns back less on its quickest way, which
    // may be refused.
    Turns { planned: Turns, held: Turns, quickest: Result<Turns, Vec<Issue>>, kept: bool },
}

// How often a line turns back on its way out and on its way back, without the turns between the two.
pub type Turns = [usize; 2];

// Lays line `l` with its turnback crossovers and way back as the game's line-add does, without its waypoints where it can't
// be laid well with them. `planned` is from `hold_ways`: crossovers laid for other lines since may have changed its way.
// Returns why it was refused, and what was wrong with its waypoints.
pub fn lay_line(w: &mut TrackWorld, l: u32, d: LineData, planned: Option<Turns>) -> (Vec<Issue>, Option<Trouble>) {
    let (op, left) = cycle_new_line(w, l, d);
    let Some(planned) = planned else {
        return (w.apply(op).map_or_else(|issues| issues, |_| Vec::from_iter(left)), None);
    };
    let trouble = match turns_with(w, l, &op, left) {
        Err(issues) => Trouble::Refused(issues),
        Ok(held) => {
            let turns = (0..2).any(|r| held[r] > planned[r]).then(|| {
                let quickest = turns_unheld(w, l);
                let kept = !quickest.as_ref().is_ok_and(|q| q[0] + q[1] < held[0] + held[1]);
                Trouble::Turns { planned, held, quickest, kept }
            });
            match turns {
                Some(trouble @ Trouble::Turns { kept: false, .. }) => trouble,
                turns => match w.apply(op) {
                    Ok(_) => return (vec![], turns),
                    Err(issues) => Trouble::Refused(issues),
                },
            }
        }
    };
    let d = unheld(&mut w.net, l);
    (lay_line(w, l, d, None).0, Some(trouble))
}

// Line `l` with its waypoints taken off. Without a way back it is routed afresh: its stored way may be a detour it was given
// when another line's crossovers were laid, and a way that runs is otherwise kept.
fn unheld(net: &mut Network, l: u32) -> LineData {
    net.line_circuit[l as usize].retain_vias(|_, _| false);
    LineData { back: None, ..net.line_data(l).unwrap() }
}

// How often line `l` would turn back laid without its waypoints, or why it can't be laid so.
fn turns_unheld(w: &mut TrackWorld, l: u32) -> Result<Turns, Vec<Issue>> {
    let held = w.net.line_circuit[l as usize].clone();
    let d = unheld(&mut w.net, l);
    let (op, left) = cycle_new_line(w, l, d);
    let turns = turns_with(w, l, &op, left);
    w.net.line_circuit[l as usize] = held;
    turns
}

// How often line `l` turns back once `op` of `cycle_new_line` is applied, or why it is refused.
fn turns_with(w: &mut TrackWorld, l: u32, op: &Op, left: Option<Issue>) -> Result<Turns, Vec<Issue>> {
    if let Some(why) = left {
        return Err(vec![why]);
    }
    let sketch = w.sketch(op.clone(), false)?;
    let turns = turns_back(&w.net, l);
    w.unsketch(sketch);
    Ok(turns)
}

fn turns_back(net: &Network, l: u32) -> Turns {
    let out = net.path_reversals(net.line_path(l)).len();
    [out, net.back_path(l).filter(|back| !back.is_empty()).map_or(out, |back| net.path_reversals(&back).len())]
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
    match end_names(net, net.line_stops(line)) {
        None => String::new(),
        Some([a, b]) => if a == b { a } else { format!("{a} - {b}") },
    }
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
    fn t8572_lines_keep_the_side_by_side_track_planned_for_them() {
        use crate::track::wasm::test_util::api_rich;

        // Whether the line's way out and its way back take the north branch, the south one being its mirror image.
        let norths = |net: &Network, l: u32| [net.line_path(l).to_vec(), net.back_path(l).unwrap()].map(|path| {
            let ys: Vec<f64> = path.iter().map(|&p| {
                let piece = path_edge(p);
                net.via_xy(&TrackSpot { piece, key: path_key(p), s: net.edge_len[piece as usize] as f32 / 2.0 }).1
            }).filter(|y| y.abs() > 100.0).collect();
            assert!(!ys.is_empty() && ys.iter().all(|y| (*y > 0.0) == (ys[0] > 0.0)), "one branch: {ys:?}");
            ys[0] > 0.0
        });
        for hold in [true, false] {
            let scenes::SplitDoubles { a, w: [west, _], south, north, east } = scenes::split_doubles(api_rich());
            let branches = [400.0, -400.0].map(|y| scenes::piece_near(&a, 3000.0, y));
            let mut w = a.into_world();
            crate::track::legacy::lay_bundles(&mut w.net, &[(branches[0], branches[1], 1)]);
            // (both stored before the first is laid, as realsave does)
            let ids = [north, south[0]].map(|by| {
                let id = w.net.alloc_line();
                let mut d = crate::track::tests::line_data(&w, &[west, by, east], id, None);
                d.stops = vec![west, east];
                w.net.set_line(id, Some(d)).unwrap();
                id
            });
            give_terminals(&mut w.net);
            w.reload();
            w.store_initial_joins().unwrap();

            let held = if hold { hold_ways(&mut w) } else { BTreeMap::new() };
            assert_eq!(held, if hold { ids.map(|id| (id, [0, 0])).into() } else { BTreeMap::new() });
            for id in ids {
                let d = w.net.line_data(id).unwrap();
                let (whys, trouble) = lay_line(&mut w, id, d, held.get(&id).copied());
                assert!(whys.is_empty() && trouble.is_none(), "{whys:?} {trouble:?}");
            }
            w = reroute(w);
            assert!(release_ways(&mut w, &held).is_empty());
            w.allocate_unallocated();
            fit_trains(&mut w);
            if !hold {
                assert_eq!(norths(&w.net, ids[0]), norths(&w.net, ids[1]), "both take the quickest way");
                continue;
            }
            let on_own = |w: &TrackWorld| {
                assert_eq!(ids.map(|l| norths(&w.net, l)), [[true; 2], [false; 2]]);
                assert!(ids.iter().all(|&l| !w.net.circuit(l).has_vias() && w.svc.lines[l as usize].running));
            };
            on_own(&w);
            let mut loaded = api_rich();
            assert!(loaded.load(&crate::track::save::encode(&w.net)));
            on_own(loaded.world());
            let held = hold_ways(loaded.world_mut());
            assert!(held.keys().eq(&ids));
            reroute_lines(&mut loaded);
            assert!(release_ways(loaded.world_mut(), &held).is_empty());
            on_own(loaded.world());
        }
    }

    // Double track through the points `xs`, one piece between each two, with track beside the pieces `beside` and stations at
    // the points `stations`, and the lines on it: each its stops (points) and its way (piece, whether against it). They are
    // stored before the first is laid, as realsave does.
    fn doubles<const N: usize>(xs: &[f64], beside: &[usize], stations: &[usize], lines: [(&[usize], Vec<(usize, bool)>); N]) -> (TrackWorld, [u32; N]) {
        use crate::track::{geom::Lv, net::{EdgeData, NodeData}, params::TrackKind, tests::{line_data, station_data}, tracks::Tracks};

        let mut net = Network::new(0.0, 0.0, true);
        let node = |net: &mut Network, x, y| {
            let n = net.alloc_node();
            net.set_node(n, Some(NodeData { x, y, level: Lv::of(0), flying: false })).unwrap();
            n
        };
        let double = |net: &mut Network, a, b| {
            let e = net.alloc_edge();
            net.set_edge(e, Some(EdgeData {
                a, b, tracks: Tracks::new(2), pis: vec![], ramps: vec![], built: true, off: false, kind: TrackKind::Regular, sep: true,
                day: 0, limit: 0, ramp: 0, bundle: Default::default(), shift: Default::default(),
            })).unwrap();
            e
        };
        let ns: Vec<u32> = xs.iter().map(|&x| node(&mut net, x, 0.0)).collect();
        let pieces: Vec<u32> = ns.windows(2).map(|n| double(&mut net, n[0], n[1])).collect();
        let mut across = BTreeMap::new();
        let links: Vec<_> = beside.iter().map(|&i| {
            let [a, b] = [i, i + 1].map(|k| *across.entry(k).or_insert_with(|| node(&mut net, xs[k], 8.0)));
            (pieces[i], double(&mut net, a, b), 1)
        }).collect();
        for &k in stations {
            net.set_station(ns[k], Some(station_data(ns[k], 160))).unwrap();
        }
        let mut w = TrackWorld::new(net);
        crate::track::legacy::lay_bundles(&mut w.net, &links);
        let ids = lines.map(|(stops, way)| {
            let l = w.net.alloc_line();
            let mut d = line_data(&w, &[], l, None);
            d.stops = stops.iter().map(|&k| ns[k]).collect();
            d.path = way.iter().map(|&(i, against)| w.net.entry_for(pieces[i], against as u32)).collect();
            w.net.set_line(l, Some(d)).unwrap();
            l
        });
        give_terminals(&mut w.net);
        w.reload();
        w.store_initial_joins().unwrap();
        (w, ids)
    }

    // docs/architecture.md "Real networks"
    #[test]
    fn t8572_a_line_planned_to_turn_back_partway_turns_at_its_station() {
        // As at Colleferro in Rome: the piece a line turns back on is short and has track beside it, so a waypoint on it
        // would leave no room for the crossover, and trains would turn on the long piece past the station.
        let way = (1..5).map(|i| (i, false)).chain((0..5).rev().map(|i| (i, true))).collect();
        let (mut w, [l]) = doubles(&[0.0, 1000.0, 2000.0, 4000.0, 4820.0, 5000.0, 9000.0], &[2, 4], &[0, 1, 5], [(&[1, 5, 0], way)]);
        let held = hold_ways(&mut w);
        assert_eq!(held, [(l, [1, 1])].into());
        let d = w.net.line_data(l).unwrap();
        let (whys, trouble) = lay_line(&mut w, l, d, Some(held[&l]));
        assert!(whys.is_empty() && trouble.is_none(), "{whys:?} {trouble:?}");
        for path in [w.net.line_path(l).to_vec(), w.net.back_path(l).unwrap()] {
            let far = path.iter().map(|&p| w.net.node_x[w.net.path_nodes(p).1 as usize]).fold(0.0, f64::max);
            assert!((far - 5000.0).abs() < 1.0, "it turns {far} m along, not at its station");
        }
        assert!(release_ways(&mut w, &held).is_empty() && w.svc.lines[l as usize].running);
    }

    // docs/architecture.md "Real networks"
    #[test]
    fn t8572_a_line_that_would_turn_back_partway_takes_its_quickest_way() {
        // As at Jersey Ave. in New York: short pieces with track beside them start where the platform ends, so with a
        // waypoint on each, no crossover fits before them. Trains could still turn on the track behind the station, at the
        // crossovers of the line laid first, which runs on to a station there. The third line has the second one's stops: it
        // finds that one's crossovers, while its own way went over the first line's (tram 96 in Berlin).
        let way = |from| (from..5).map(|i| (i, false)).collect();
        let (mut w, [first, second, third]) = doubles(&[-3000.0, 0.0, 90.0, 161.0, 281.0, 5000.0], &[2, 3], &[0, 1, 5],
            [(&[0, 5], way(0)), (&[1, 5], way(1)), (&[1, 5], way(1))]);

        let held = hold_ways(&mut w);
        assert_eq!(held, [first, second, third].map(|l| (l, [0, 0])).into());
        let d = w.net.line_data(first).unwrap();
        let (whys, trouble) = lay_line(&mut w, first, d, Some(held[&first]));
        assert!(whys.is_empty() && trouble.is_none(), "{whys:?} {trouble:?}");
        for l in [second, third] {
            assert_ne!(turns_back(&w.net, l), [0, 0], "line {l}: the first line's crossovers changed its way");
            let d = w.net.line_data(l).unwrap();
            let (whys, trouble) = lay_line(&mut w, l, d, Some(held[&l]));
            assert!(whys.is_empty() && matches!(trouble, Some(Trouble::Turns { kept: false, .. })), "line {l}: {whys:?} {trouble:?}");
            assert_eq!(turns_back(&w.net, l), [0, 0]);
            assert!(!w.net.circuit(l).has_vias() && w.svc.lines[l as usize].running);
        }
    }

    // docs/architecture.md "Real networks"
    #[test]
    fn t8572_a_line_that_turns_back_partway_either_way_keeps_its_planned_track() {
        // No piece between the line's two stations has the 20 m a crossover takes past the platforms, so its trains turn on the
        // track behind them, with or without waypoints.
        let way = (1..5).map(|i| (i, false)).collect();
        let (mut w, [l]) = doubles(&[-3000.0, 0.0, 90.0, 108.0, 126.0, 216.0, 3216.0], &[2, 3], &[1, 5], [(&[1, 5], way)]);
        let held = hold_ways(&mut w);
        assert_eq!(held, [(l, [0, 0])].into());
        let d = w.net.line_data(l).unwrap();
        let (whys, trouble) = lay_line(&mut w, l, d, Some(held[&l]));
        assert!(whys.is_empty(), "{whys:?}");
        let Some(Trouble::Turns { held: with, quickest: Ok(without), kept: true, .. }) = trouble else { panic!("{trouble:?}") };
        assert_eq!(with, without);
        assert!(w.net.circuit(l).has_vias());
        let ways = |w: &TrackWorld| [w.net.line_path(l).to_vec(), w.net.back_path(l).unwrap()];
        let laid = ways(&w);
        assert!(release_ways(&mut w, &held).is_empty(), "it left its planned track");
        assert_eq!(ways(&w), laid);
        assert!(!w.net.circuit(l).has_vias() && w.svc.lines[l as usize].running);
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
        let loops = [(ring, round, LoopKind::Circle, 0), (balloon, vec![a, m, k, m, a], LoopKind::Balloon, 1)];
        for ((w, stops, kind, given), one_way) in loops.iter().flat_map(|l| [(l, false), (l, true)]) {
            let (kind, given) = (*kind, *given);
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
            let mut d = line_data(w, stops, l, None);
            (d.loop_kind, d.one_way) = (LoopKind::None, one_way);
            net.set_line(l, Some(d)).unwrap();
            assert_eq!(net.lap_kind(stops, net.line_path(l)), LoopKind::Balloon, "no side is known yet");
            loop_kinds(&mut net);
            assert_eq!(net.line_loop(l), kind);
            assert_eq!(give_terminals(&mut net), given, "{kind:?}");
            let mut w = TrackWorld::new(net);
            w.store_initial_joins().unwrap();
            hold_ways(&mut w);
            assert!(!one_way || w.net.circuit(l).all_vias().all(|(r, ..)| r == 0), "{kind:?}");
            let d = w.net.line_data(l).unwrap();
            let (op, left) = crate::track::wasm::cycle_new_line(&mut w, l, d);
            assert!(left.is_none(), "{kind:?}: {left:?}");
            w.apply(op).unwrap();
            let runs_back = |w: &TrackWorld| w.net.back_path(l).is_some_and(|back| !back.is_empty());
            let svc = &w.svc.lines[l as usize];
            assert_eq!((svc.kind, svc.running, svc.one_way), (kind, true, one_way), "broken: {}", w.net.line_broken[l as usize]);
            if one_way {
                assert!(!runs_back(&w) && w.net.circuit(l).runs()[1].is_empty(), "{kind:?}");
                let mut api = TrackApi::of_world(w);
                assert_eq!(api.set_line_one_way(l, false), 0, "{kind:?}");
                let w = api.into_world();
                assert!(runs_back(&w) && w.svc.lines[l as usize].running, "{kind:?}");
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

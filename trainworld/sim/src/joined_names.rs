//! T-8193: of stations a real network joins into one, the one with the most important trains gives the name.
//! Used in `bin/realsave.rs`; lives in the lib so its tests run with the crate's tests.

use crate::track::net::Network;

/// A station of a joined one: its node, its name, and the kind of each line that stops there.
pub struct Joined<'a> {
    pub node: u32,
    pub name: String,
    pub kinds: Vec<&'a str>,
}

/// A kind of train's place in the order that joined stations are named by, the most important first.
pub fn kind_rank(kind: &str) -> Result<u8, String> {
    match kind {
        "commuter" => Ok(0),
        "metro" => Ok(1),
        "light_rail" | "monorail" | "maglev" => Ok(2),
        "tram" => Ok(3),
        _ => Err(format!("unknown kind of line {kind:?}")),
    }
}

/// T-8193: the station to name each group by, for the groups of several stations with more than one kind of train: the one
/// with the most important trains, then the most lines, then the oldest (the lowest node). A blank name never wins.
pub fn named_by(groups: &[Vec<Joined>]) -> Result<Vec<u32>, String> {
    let mut out = vec![];
    for group in groups {
        let mut kinds = std::collections::BTreeSet::new();
        let mut best = None;
        for s in group {
            let mut rank = u8::MAX;
            for &k in &s.kinds {
                rank = rank.min(kind_rank(k)?);
                kinds.insert(k);
            }
            if !s.name.trim().is_empty() {
                let key = (rank, std::cmp::Reverse(s.kinds.len()), s.node);
                best = best.into_iter().chain([key]).min();
            }
        }
        out.extend(best.filter(|_| group.len() > 1 && kinds.len() > 1).map(|b| b.2));
    }
    Ok(out)
}

/// `name` without a bracket at its end ("Hauptbahnhof (Tief)" is "Hauptbahnhof"), where something is left.
pub fn without_bracket(name: &str) -> &str {
    let mut depth = 0;
    let opens = name.trim_end().rfind(|c| {
        depth += i32::from(c == ')') - i32::from(c == '(');
        depth == 0
    });
    let left = opens.filter(|&i| name[i..].starts_with('(')).map_or("", |i| name[..i].trim_end());
    if left.is_empty() { name } else { left }
}

/// T-8193: mark the station that each joined one with several kinds of train goes by (`named_by`) as named, which the game
/// puts before its oldest, and take a bracket off the end of its name. `line_kinds`: each line's number in `net` and its kind.
pub fn name_joined(net: &mut Network, line_kinds: &[(u32, &str)]) {
    let mut kinds: std::collections::HashMap<u32, Vec<&str>> = Default::default();
    for &(id, kind) in line_kinds.iter().filter(|l| net.line_ok(l.0)) {
        for n in std::collections::BTreeSet::from_iter(net.line_stops(id)) {
            kinds.entry(*n).or_default().push(kind);
        }
    }
    let joined = net.complexes(|_| true);
    let mut groups: std::collections::BTreeMap<u32, Vec<Joined>> = Default::default();
    for (&node, &id) in joined.stations.iter().zip(&joined.of) {
        groups.entry(id).or_default().push(Joined { node, name: net.station_name(node).to_string(), kinds: kinds.remove(&node).unwrap_or_default() });
    }
    let groups = Vec::from_iter(groups.into_values());
    let marked = named_by(&groups).unwrap_or_else(|e| panic!("realsave: {e}"));
    for &n in &marked {
        let mut d = net.station_data(n).unwrap();
        d.named = true;
        d.name = without_bracket(&d.name).to_string();
        let oldest = net.station_name(joined.members(n).next().unwrap());
        if oldest != d.name {
            eprintln!("joined station named {:?}, not {oldest:?}", d.name);
        }
        net.set_station(n, Some(d)).unwrap();
    }
    eprintln!("joined stations with several kinds of train: {} named by their main trains", marked.len());
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::track::geom::Lv;
    use crate::track::net::{Circuit, EdgeData, LineData, NodeData, StationData};
    use crate::track::params::TrackKind;
    use crate::track::save;
    use crate::track::tracks::Tracks;
    use crate::track::wasm::TrackApi;
    use crate::track::world::TrackWorld;

    /// Stations oldest first: node 0, 1, 2 and so on.
    fn group(stations: &[(&str, &[&'static str])]) -> Vec<Joined<'static>> {
        stations.iter().enumerate().map(|(i, &(name, kinds))| Joined { node: i as u32, name: name.into(), kinds: kinds.to_vec() }).collect()
    }

    /// docs/track-and-service.md "Stations": a joined real-network station takes the name of its most important trains.
    #[test]
    fn t8193_a_joined_station_goes_by_its_main_trains() {
        let pick = |stations: &[(&str, &[&'static str])]| named_by(&[group(stations)]).unwrap();
        assert_eq!(pick(&[("Stop 11: Collins Street", &["tram", "tram", "tram"]), ("Flinders Street", &["commuter"])]), [1]);
        assert_eq!(pick(&[("Tram stop", &["tram"]), ("One metro", &["metro"]), ("Two metros", &["metro", "metro"])]), [2], "more lines");
        assert_eq!(pick(&[("Light rail", &["light_rail"]), ("Monorail", &["monorail", "monorail"])]), [1], "equal kinds, more lines");
        assert_eq!(pick(&[("Monorail", &["monorail"]), ("Light rail", &["light_rail"])]), [0], "equal kinds and lines, the oldest");
        assert_eq!(pick(&[("Tram stop", &["tram"]), (" ", &["commuter", "commuter"]), ("Metro", &["metro"])]), [2], "a blank name never wins");
        assert_eq!(pick(&[("", &["tram"]), ("", &["commuter"])]), [0u32; 0], "all blank");
        assert_eq!(pick(&[("One line", &["metro"]), ("Two lines", &["metro", "metro"])]), [0u32; 0], "one kind keeps the game's rule");
        assert_eq!(pick(&[("Shared", &["commuter", "metro"])]), [0u32; 0], "a station joined to no other");
        let two = [group(&[("Alone", &["tram"])]), group(&[("Tram stop", &["tram"]), ("Metro", &["metro"])])];
        assert_eq!(named_by(&two).unwrap(), [1], "each group by itself");
        let left = ["Berlin Hauptbahnhof (Tief)", "Hill (North (upper))", "(Tief)", "Hill (North) Road", "Hill)"].map(without_bracket);
        assert_eq!(left, ["Berlin Hauptbahnhof", "Hill", "(Tief)", "Hill (North) Road", "Hill)"], "a bracket at the end");
        let e = named_by(&[group(&[("Hill", &["funicular"])])]).unwrap_err();
        assert!(e.contains("funicular"), "{e}");
    }

    /// docs/track-and-service.md "Stations": a tram line laid first and a commuter line 60 m from it, both with three stops:
    /// each pair of stations is one, named by the commuter station without the bracket at its end, in the saved bytes too.
    #[test]
    fn t8193_the_main_station_is_marked_in_the_save() {
        let mut net = Network::new(145.0, -37.8, false);
        let (mut line_kinds, mut nodes) = (vec![], vec![]);
        for (li, (y, kind_name)) in [(0.0, "tram"), (60.0, "commuter")].into_iter().enumerate() {
            let (kind, _) = TrackKind::of_real_line(kind_name, false).unwrap();
            let stops: Vec<u32> = [0.0, 2000.0, 4000.0].map(|x| {
                let id = net.alloc_node();
                net.set_node(id, Some(NodeData { x, y, level: Lv::of(0), flying: false })).unwrap();
                let name = if kind.is_tram() { format!("Stop {x} (Road)") } else { format!("Station {x} (Tief)") };
                net.set_station(id, Some(StationData { platform: 60, name, named: false, built: true, off: false, upgrades: 0, berth: None, day: 0, one: 0, fare: 0, own: String::new(), road: None, at: Default::default(), id: None })).unwrap();
                id
            }).to_vec();
            let path = stops.windows(2).map(|s| {
                let e = net.alloc_edge();
                net.set_edge(e, Some(EdgeData { a: s[0], b: s[1], tracks: Tracks::new(2), pis: vec![], ramps: vec![], built: true, off: false, kind, sep: true, day: 0, limit: 0, ramp: 0, bundle: Default::default(), shift: Default::default() })).unwrap();
                net.entry_for(e, 0)
            }).collect();
            let id = net.alloc_line();
            net.set_line(id, Some(LineData { rows: 0, x: Default::default(), symbol: String::new(), trains: None, auto: None, name: format!("L{li}"), colour: 0, stops: stops.clone(), path, tph: [6.0; 3], cars: 2, pick: Default::default(), bus: None, ferry: None, group: 0, group_name: String::new(), group_look: Default::default(), outer: vec![], day: 0, one_way: false, loop_kind: Default::default(), limit: 0, weekend: Default::default(), only: vec![], fare_dist: false, exact: false, circuit: Circuit::new([vec![], vec![]]), xo_drops: vec![], xo_taken: vec![], back: None })).unwrap();
            line_kinds.push((id, kind_name));
            nodes.push(stops);
        }
        let mut w = TrackWorld::new(net);
        assert!(w.merge_old_stations().0 > 0, "premise: stations become anchors");
        w.reload();
        for (&(id, _), stops) in line_kinds.iter().zip(&nodes) {
            assert_eq!(w.net.line_stops(id), stops, "a station keeps its number");
        }
        name_joined(&mut w.net, &line_kinds);
        let named = |net: &Network| -> Vec<String> {
            (0..net.node_count() as u32).filter(|&n| net.is_station(n) && net.station_named(n)).map(|n| net.station_name(n).to_string()).collect()
        };
        let want = ["Station 0", "Station 2000", "Station 4000"];
        assert_eq!(named(&w.net), want);
        let mut a = TrackApi::new(0.0, 0.0, true);
        assert!(a.load(&save::encode(&w.net)));
        assert_eq!(named(&a.world().net), want, "loaded");
    }
}

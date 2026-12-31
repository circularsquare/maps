//! Checks that joined networks stay as their own files have them (docs/architecture.md "Real networks").

use crate::track::net::{path_edge, path_key, with_key, with_piece};
use crate::track::save;
use crate::track::world::TrackWorld;

/// Whether every id a save stores moves when its network is appended: appended to as many dead things as it has itself,
/// it must write the bytes it writes alone, as the writer counts live things from 0. An id left behind names a dead one.
pub fn every_id_moves(bytes: &[u8], level: u32) -> Result<bool, String> {
    let alone = save::decode_at(bytes, level)?;
    let mut joined = alone.blank_like();
    joined.append(save::decode_at(bytes, level)?)?;
    Ok(save::encode(&joined) == save::encode(&alone))
}

/// What a line has to keep when its network is joined to others, by name. Places stand in for ids, which move.
pub fn line_facts(w: &TrackWorld, l: u32) -> Vec<(&'static str, String)> {
    let (n, svc) = (&w.net, &w.svc.lines[l as usize]);
    let place = |node: u32| (n.node_x[node as usize], n.node_y[node as usize]);
    let path: Vec<_> = n.line_path(l).iter().map(|&p| {
        let e = path_edge(p) as usize;
        // (a load names each track by its slot, so a track laid since the last one can have another key)
        let slot = n.edge_recs[e].slot_of(path_key(p));
        (with_key(with_piece(p, 0), 0), slot, place(n.edge_a[e]), place(n.edge_b[e]))
    }).collect();
    let ways: Vec<_> = n.line_path(l).iter().map(|&p| n.slot_ways(path_edge(p))).collect();
    let stops: Vec<_> = n.line_stops(l).iter().map(|&s| (n.station_name(s), place(s))).collect();
    vec![
        ("name", n.line_name[l as usize].clone()),
        ("path", format!("{path:?}")),
        ("directions", format!("{ways:?}")),
        ("stops", format!("{stops:?}")),
        ("round trip", format!("{:?}", svc.round_trip)),
        ("trains", format!("{:?}", (svc.running, svc.trains, svc.cars))),
        ("trains an hour", format!("{:?}", n.line_tph[l as usize])),
        ("phases",format!("{:?}", n.schedule().phases_of(l as usize))),
        ("daily schedule", format!("{:?}", n.daily_of(l as usize))),
    ]
}

/// The names of what differs between line `l` of `w` and line `m` of `v`.
pub fn line_changes(w: &TrackWorld, l: u32, v: &TrackWorld, m: u32) -> Vec<&'static str> {
    line_facts(w, l).into_iter().zip(line_facts(v, m)).filter(|(a, b)| a != b).map(|(a, _)| a.0).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::track::frame::FrameKind;
    use crate::track::net::Network;
    use crate::track::wasm::test_util::{api_rich, api_rich_side, at_node, auto_off, ends, free, light_all_ends, node_near, scenes};
    use crate::track::wasm::{NetworkJoin, TrackApi};

    /// docs/architecture.md "Several real networks as one"
    #[test]
    fn every_stored_id_moves() {
        let mut saves = vec![("sample", save::tests::sample())];
        let ring = with_order(ring());
        for (name, a) in [
            ("double_line", scenes::double_line().a),
            ("single_loop", scenes::single_loop().a),
            ("eased_joint", scenes::eased_joint().a),
            ("y_junction", scenes::y_junction().a),
            ("four_track", scenes::four_track().a),
            ("single_off_double", scenes::single_curve().a),
            ("joint_station", scenes::joint_station().a),
            ("teardrop_tail", scenes::teardrop_tail().a),
            ("ring", ring),
        ] {
            saves.push((name, save::encode(&a.w.net)));
        }
        for (name, bytes) in saves {
            assert_eq!(every_id_moves(&bytes, save::LEVEL), Ok(true), "{name}");
        }
    }

    /// A right-hand ring with a circle and an open line.
    fn ring() -> TrackApi {
        let mut s = scenes::double_ring();
        lines(&mut s.a, [&[s.st_a, s.st_b, s.st_c, s.st_d, s.st_a], &[s.st_a, s.st_b]]);
        s.a
    }

    /// A left-hand double north of `ring`, its stations and lines named alike.
    fn left() -> TrackApi {
        let mut a = api_rich_side(false);
        assert_eq!(a.add_route(&ends(free(0.0, 9000.0), free(3000.0, 9000.0)), &[], 2, false), 0, "{}", a.issue_text());
        for (x, name) in [(300.0, "A"), (1500.0, "B"), (2700.0, "C")] {
            let e = scenes::piece_near(&a, x, 9000.0);
            let r = a.add_station_as(3, e, x, 9000.0, 120, name.into(), scenes::TEMPLATE_SIDE, 2, x, 9000.0);
            assert_eq!(r, 0, "{name}: {}", a.issue_text());
        }
        let [st_a, st_b, st_c] = ["A", "B", "C"].map(|name| scenes::station_named(&a, name));
        lines(&mut a, [&[st_a, st_b, st_c], &[st_a, st_c]]);
        a
    }

    fn lines(a: &mut TrackApi, stops: [&[u32]; 2]) {
        for (name, stops) in ["1", "2"].into_iter().zip(stops) {
            let l = a.new_line_id();
            assert_eq!(a.set_line_with_trains(l, stops, 4, 2, 1, 0, 0, name.into()), 0, "{name}: {}", a.issue_text());
            light_all_ends(a);
        }
        // (the crossovers the lines turn back by)
        assert_eq!(a.construct_all(), 0, "{}", a.issue_text());
        for l in 0..2 {
            assert!(a.w.svc.lines[l].running, "line {l}: {:?}", a.w.net.check_line(l as u32));
        }
    }

    /// Both lines in a group, a hand order of lines and stations, and daily departures on the second line.
    fn with_order(mut a: TrackApi) -> TrackApi {
        assert_eq!(a.set_group_members(&[0, 1], &[], 1, 0), 0, "{}", a.issue_text());
        a.set_list_order(0, &[1, 0]);
        let mut stations: Vec<_> = (0..a.w.net.node_count() as u32).filter(|&n| a.w.net.is_station(n)).collect();
        stations.reverse();
        a.set_list_order(1, &stations);
        assert_eq!(a.set_line_daily_mode(1, true), 0, "{}", a.issue_text());
        a
    }

    /// docs/architecture.md "Several real networks as one"
    #[test]
    fn joined_networks_keep_every_line() {
        // places in an old frame count from its origin
        let from = |kind, lon| Network::new_in(kind, lon, 40.0, true);
        assert!(from(FrameKind::Equirect, 1.0).append(from(FrameKind::Equirect, 2.0)).is_err());
        assert!(from(FrameKind::Equirect, 1.0).append(from(FrameKind::Equirect, 1.0)).is_ok());
        assert!(from(FrameKind::Merc, 1.0).append(from(FrameKind::Merc, 2.0)).is_ok());
        let saves = [ring(), left()].map(|a| with_order(a).save());
        let open = |bytes: &[u8]| {
            let mut a = TrackApi::new(0.0, 0.0, true);
            assert!(a.load(bytes));
            a
        };
        for (level, order) in [(save::LEVEL, [0, 1]), (save::LEVEL, [1, 0]), (save::LEVEL - 1, [0, 1])] {
            let mut join = NetworkJoin::new();
            let firsts = order.map(|i: usize| join.add(&saves[i], level).unwrap());
            assert_eq!(firsts, [0, 2]);
            let joined = open(&join.bytes());
            assert_eq!(joined.w.net.line_count(), 4);
            assert_eq!(joined.w.net.right_hand, order[0] == 0, "the first network's side is the game's");
            for (i, first) in order.into_iter().zip(firsts) {
                let alone = open(&saves[i]);
                for l in 0..2 {
                    assert!(alone.w.svc.lines[l as usize].running, "network {i} line {l} runs");
                    assert_eq!(line_facts(&joined.w, first + l), line_facts(&alone.w, l), "network {i} line {l}, order {order:?}");
                }
            }
            // track ends, groups and ranks, which the writer doesn't count anew
            let net = save::decode(&join.bytes()).unwrap();
            let parts = order.map(|i| save::decode(&saves[i]).unwrap());
            let (nodes, edges) = (parts[0].node_count(), parts[0].edge_count());
            let ends_of = |n: &Network, from: usize| -> Vec<u32> {
                n.edge_recs[from..].iter().flat_map(|t| t.recs()).flat_map(|r| r.end).collect()
            };
            let by = parts[0].next_end - 1;
            let moved = |id: u32| if id == 0 { 0 } else { id + by };
            let theirs = ends_of(&parts[1], 0);
            assert!(theirs.iter().any(|&id| id != 0) && by > 0, "both networks have track ends");
            assert!(ends_of(&net, 0).starts_with(&ends_of(&parts[0], 0)));
            assert_eq!(ends_of(&net, edges), theirs.into_iter().map(moved).collect::<Vec<_>>());
            let conns: Vec<Vec<_>> = parts[1].node_conns.iter().map(|c| c.iter().map(|&(a, b)| (moved(a), moved(b))).collect()).collect();
            assert!(conns.iter().any(|c| !c.is_empty()));
            assert_eq!(net.node_conns[nodes..nodes + conns.len()], conns);
            assert_eq!(net.line_group, [1, 1, 2, 2]);
            assert_eq!(net.line_rank, [2, 1, 4, 3]);
            assert_eq!(net.node_rank.iter().filter(|&&r| r != 0).count(), 7, "a rank for each station");
        }
    }

    const LOCAL_COLOUR: u32 = 0x3366cc;

    fn add_line(a: &mut TrackApi, name: &str, stops: &[&str], cars: u8) -> u32 {
        add_line_with(a, name, stops, cars, [6, 4, 2])
    }

    fn add_line_with(a: &mut TrackApi, name: &str, stops: &[&str], cars: u8, trains: [u32; 3]) -> u32 {
        let stops: Vec<u32> = stops.iter().map(|s| scenes::station_named(a, s)).collect();
        let l = a.new_line_id();
        assert_eq!(a.set_line_with_trains(l, &stops, trains[0], trains[1], trains[2], cars, LOCAL_COLOUR, name.into()), 0, "{name}: {}", a.issue_text());
        light_all_ends(a);
        // (a line over built track with its crossovers there leaves nothing to construct)
        a.construct_all();
        assert!(a.w.svc.lines[l as usize].running, "{name}: {:?}", a.w.net.check_line(l));
        l
    }

    const REGIONS: [(f64, &str); 6] = [(500.0, "A1"), (1900.0, "A2"), (3300.0, "B1"), (4700.0, "B2"), (6100.0, "C1"), (7500.0, "C2")];

    /// Regions A, B and C along one double track.
    fn three_regions() -> TrackApi {
        scenes::straight(2, 8000.0, &REGIONS).a
    }

    /// `a`'s save opened without the stations `dropped`.
    fn cut(a: &TrackApi, dropped: &[&str]) -> TrackApi {
        let net = &a.w.net;
        let places = dropped.iter().map(|s| scenes::station_named(a, s) as usize)
            .flat_map(|n| [net.node_x[n], net.node_y[n]]).map(|v| (v * 1000.0).round()).collect();
        let mut out = TrackApi::new(0.0, 0.0, true);
        out.set_load_drop(places);
        assert!(out.load(&a.save()), "{}", out.issue_text());
        for s in dropped {
            assert!((0..out.w.net.node_count() as u32).all(|n| !out.w.net.is_station(n) || out.w.net.station_name(n) != *s), "{s} is gone");
        }
        for l in lines_of(&out) {
            assert!(out.w.svc.lines[l as usize].running, "line {l}: {:?}", out.w.net.check_line(l));
        }
        out
    }

    fn lines_of(a: &TrackApi) -> Vec<u32> {
        (0..a.w.net.line_count() as u32).filter(|&l| a.w.net.line_ok(l)).collect()
    }

    fn stops_of(a: &TrackApi, l: u32) -> Vec<&str> {
        a.w.net.line_stops(l).iter().map(|&s| a.w.net.station_name(s)).collect()
    }

    fn trains_an_hour(a: &TrackApi, l: u32) -> [(f64, f64); 3] {
        let svc = &a.w.svc.lines[l as usize];
        std::array::from_fn(|row| {
            let slot = a.w.net.row_slot(l as usize, row);
            (svc.trains[slot] as f64, svc.round_trip[slot] / 3600.0)
        })
    }

    /// docs/architecture.md "Real networks"
    #[test]
    fn a_cut_line_turns_at_its_new_end() {
        let mut a = three_regions();
        let l = add_line(&mut a, "A1 - C2", &REGIONS.map(|s| s.1), 0);
        let out = cut(&a, &["C1", "C2"]);
        assert_eq!(lines_of(&out), [l]);
        assert_eq!(stops_of(&out, l), ["A1", "A2", "B1", "B2"]);
        assert_eq!(out.w.net.line_name[l as usize], "A1 - B2");
        assert!(out.w.net.line_back[l as usize].is_some());
        for ((was, was_hours), (now, hours)) in trains_an_hour(&a, l).into_iter().zip(trains_an_hour(&out, l)) {
            assert!((was / was_hours * hours - now).abs() <= 1.0, "{was} trains in {was_hours} h, now {now} in {hours} h");
        }
        let end = scenes::station_named(&out, "B2");
        assert_ne!(out.w.net.station_data(end).unwrap().upgrades & crate::track::upgrades::TERMINAL, 0);
        let turn = out.w.svc.lines[l as usize].ends.iter().find(|x| x.station == Some(end)).unwrap();
        assert_eq!(turn.places(), 2, "{:?}", turn.why);
        let net = &out.w.net;
        let far = (0..net.node_count()).filter(|&n| net.node_ok(n as u32)).map(|n| net.node_x[n]).fold(0.0, f64::max);
        assert!(far < 6100.0, "track goes on to {far}");
    }

    /// docs/architecture.md "Real networks"
    #[test]
    fn a_gap_makes_two_lines() {
        let mut a = api_rich();
        for (from, to) in [(0.0, 2000.0), (4000.0, 8500.0)] {
            assert_eq!(a.add_route(&ends(free(from, 0.0), free(to, 0.0)), &[], 2, false), 0, "{}", a.issue_text());
        }
        let (west, east) = (node_near(&a, 2000.0, 0.0), node_near(&a, 4000.0, 0.0));
        scenes::one_way_legs(&mut a, west, east, 3000.0, 300.0);
        let mut station = |name: &str, x: f64, y: f64, template, tracks| {
            let e = scenes::piece_near(&a, x, y);
            assert_eq!(a.add_station_as(3, e, x, y, 120, name.into(), template, tracks, x, y), 0, "{name}: {}", a.issue_text());
        };
        for (x, name) in [(400.0, "A1"), (1200.0, "A2"), (4800.0, "B1"), (5700.0, "B2"), (6700.0, "C1"), (7700.0, "C2")] {
            station(name, x, 0.0, scenes::TEMPLATE_SIDE, 2);
        }
        station("Back", 2700.0, -210.0, scenes::TEMPLATE_SINGLE, 0);
        let local = add_line(&mut a, "Local", &["A1", "A2", "B1", "B2", "C1", "C2"], 2);
        let express = add_line(&mut a, "Express", &["A1", "A2", "C1", "C2"], 3);
        let back = scenes::station_named(&a, "Back");
        let passes = |path: &[crate::track::net::PathEntry]| path.iter().any(|&p| a.w.net.path_nodes(p).1 == back);
        for l in [local, express] {
            assert!(!passes(a.w.net.line_path(l)) && passes(&a.w.net.line_back[l as usize].as_ref().unwrap().path), "Back is on the way back alone");
        }
        let check = |dropped: &str, local_stops: [&[&str]; 2]| {
            let out = cut(&a, &[dropped]);
            for (l, name, want) in [(local, "Local", local_stops), (express, "Express", [&["A1", "A2"], &["C1", "C2"]])] {
                let parts: Vec<u32> = lines_of(&out).into_iter().filter(|&m| out.w.net.line_name[m as usize] == name).collect();
                assert_eq!(parts.iter().map(|&m| stops_of(&out, m)).collect::<Vec<_>>(), want, "{name} without {dropped}");
                assert!(parts[0] == l && parts[1] > express, "{parts:?}");
                assert!(parts.iter().all(|&m| out.w.net.line_colour[m as usize] == LOCAL_COLOUR));
            }
        };
        // Local stops at B2 and Express runs through it.
        check("B2", [&["A1", "A2", "B1"], &["C1", "C2"]]);
        check("Back", [&["A1", "A2"], &["B1", "B2", "C1", "C2"]]);
    }

    /// "Tight" is among stations end to end on two one-way tracks: no crossover fits beside it, trains can't reach it on the
    /// wrong track, and a cut line doesn't go on through other stations to turn.
    /// docs/architecture.md "Real networks"
    #[test]
    fn an_end_without_room_moves_one_stop_in() {
        let mut a = api_rich();
        assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(2500.0, 0.0)), &[], 2, false), 0, "{}", a.issue_text());
        for (x, ways) in [(4500.0, &[2, 1][..]), (6000.0, &[])] {
            a.set_route_ways(ways);
            let from = at_node(&a, node_near(&a, if ways.is_empty() { 4500.0 } else { 2500.0 }, 0.0));
            assert_eq!(a.add_route(&ends(from, free(x, 0.0)), &[], 2, false), 0, "{}", a.issue_text());
        }
        let mut places = vec![(500.0, "A1".to_owned()), (1900.0, "A2".to_owned()), (5200.0, "Far".to_owned())];
        places.extend((0..15).map(|k| (2575.0 + 130.0 * k as f64, if k == 7 { "Tight".into() } else { format!("T{k}") })));
        for (x, name) in places {
            let e = scenes::piece_near(&a, x, 0.0);
            assert_eq!(a.add_station_as(3, e, x, 0.0, 120, name.clone(), scenes::TEMPLATE_SIDE, 2, x, 0.0), 0, "{name}: {}", a.issue_text());
        }
        let l = add_line(&mut a, "A1 - Far", &["A1", "A2", "Tight", "Far"], 0);
        let out = cut(&a, &["Far"]);
        assert_eq!(stops_of(&out, l), ["A1", "A2"]);
        assert_eq!(out.w.net.line_name[l as usize], "A1 - A2");
    }

    /// docs/architecture.md "Real networks"
    #[test]
    fn a_line_that_turned_through_a_dropped_station_turns_before_it() {
        let mut a = three_regions();
        auto_off(&mut a);
        for (x, dy) in [(50.0, 2.0), (250.0, -2.0), (6300.0, 2.0), (6600.0, -2.0)] {
            let e = scenes::piece_near(&a, x, 0.0) as f64;
            a.set_route_join(&[x, dy, x + 100.0, -dy]);
            assert_eq!(a.add_route(&[2.0, e, x, 0.0, 0.0, 2.0, e, x + 100.0, 0.0, 0.0], &[], 1, false), 0, "{}", a.issue_text());
        }
        a.set_route_join(&[]);
        a.construct_all();
        let l = add_line(&mut a, "A1 - B2", &["A1", "A2", "B1", "B2"], 0);
        let dropped = scenes::station_named(&a, "C1");
        let back = &a.w.net.line_back[l as usize].as_ref().unwrap().path;
        assert!(a.w.net.line_path(l).iter().chain(back).any(|&p| a.w.net.path_nodes(p).1 == dropped), "premise: trains turn past C1");
        let out = cut(&a, &["C1", "C2"]);
        assert_eq!(stops_of(&out, l), ["A1", "A2", "B1", "B2"]);
        let net = &out.w.net;
        let far = (0..net.node_count()).filter(|&n| net.node_ok(n as u32)).map(|n| net.node_x[n]).fold(0.0, f64::max);
        assert!(far < 6100.0, "track goes on to {far}");
    }

    /// docs/architecture.md "Real networks"
    #[test]
    fn one_stop_left_removes_the_line() {
        let mut a = three_regions();
        add_line(&mut a, "A2 - C2", &["A2", "B1", "B2", "C2"], 2);
        let stays = add_line(&mut a, "A1 - A2", &["A1", "A2"], 3);
        let out = cut(&a, &["B1", "B2", "C1", "C2"]);
        assert_eq!(lines_of(&out), [stays]);
        assert_eq!(stops_of(&out, stays), ["A1", "A2"]);
    }

    /// docs/architecture.md "Real networks"
    #[test]
    fn same_stops_become_one_line() {
        let mut a = three_regions();
        let long = add_line(&mut a, "A1 - C2", &REGIONS.map(|s| s.1), 0);
        let short = add_line(&mut a, "A1 - C1", &["A1", "A2", "B1", "B2", "C1"], 0);
        let out = cut(&a, &["C1", "C2"]);
        assert_eq!(lines_of(&out), [long]);
        for row in 0..3 {
            let (now, hours) = trains_an_hour(&out, long)[row];
            let want: f64 = [long, short].into_iter().map(|l| trains_an_hour(&a, l)[row]).map(|(n, h)| n / h * hours).sum();
            assert!((want - now).abs() <= 2.0, "{now} trains for {want}");
        }
    }

    /// docs/architecture.md "Real networks"
    #[test]
    fn the_other_network_is_untouched() {
        let mut a = three_regions();
        add_line(&mut a, "A1 - C2", &REGIONS.map(|s| s.1), 0);
        let beside = add_line(&mut a, "A1 - B1", &["A1", "A2", "B1"], 0);
        for (y, len) in [(9000.0, 3000.0), (12000.0, 1000.0)] {
            assert_eq!(a.add_route(&ends(free(0.0, y), free(len, y)), &[], 2, false), 0, "{}", a.issue_text());
        }
        for (x, name) in [(300.0, "N1"), (1500.0, "N2"), (2700.0, "N3")] {
            let e = scenes::piece_near(&a, x, 9000.0);
            assert_eq!(a.add_station_as(3, e, x, 9000.0, 120, name.into(), scenes::TEMPLATE_SIDE, 2, x, 9000.0), 0, "{}", a.issue_text());
        }
        let north = ["North", "North express"].map(|name| add_line_with(&mut a, name, if name == "North" { &["N1", "N2", "N3"] } else { &["N1", "N3"] }, 0, [3, 2, 1]));
        // One North line leaves close to the other, where nothing would place it.
        a.w.net.line_phase[north[1] as usize].iter_mut().for_each(|p| *p += 40.0);
        let open = || {
            let mut b = TrackApi::new(0.0, 0.0, true);
            assert!(b.load(&a.save()));
            b
        };
        let (alone, mut placed) = (open(), open());
        (placed.w.net.rates_from_save, placed.w.net.phases_placed) = (false, false);
        placed.w.rebuild_service();
        assert!(north.iter().any(|&l| line_changes(&placed.w, l, &alone.w, l).contains(&"phases")), "premise: placed again, they leave at other times");
        let out = cut(&a, &["C1", "C2"]);
        for l in north {
            assert!(alone.w.svc.lines[l as usize].running);
            assert_eq!(line_facts(&out.w, l), line_facts(&alone.w, l));
        }
        let kept = |w: &TrackWorld| line_facts(w, beside).into_iter().filter(|f| ["trains", "phases"].contains(&f.0)).collect::<Vec<_>>();
        assert_eq!(kept(&out.w), kept(&alone.w), "a line beside the cut one");
        let track = |a: &TrackApi| -> Vec<_> {
            let net = &a.w.net;
            (0..net.edge_count() as u32).filter(|&e| net.edge_ok(e)).map(|e| [net.edge_a[e as usize], net.edge_b[e as usize]])
                .filter(|n| net.node_y[n[0] as usize] > 8000.0).map(|n| n.map(|n| (net.node_x[n as usize], net.node_y[n as usize]))).collect()
        };
        assert!(track(&out).len() > 1);
        assert_eq!(track(&out), track(&alone));
    }
}

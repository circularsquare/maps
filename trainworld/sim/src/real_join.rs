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
    use crate::track::wasm::test_util::{api_rich_side, ends, free, light_all_ends, scenes};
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
}

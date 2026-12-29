//! T-4035 (track rework stage e): platforms name their tracks, so a station stands on a piece with two tracks one way,
//! and a track with no platform runs past it; at an anchor (a station off the track) and at a station node alike.

use super::*;
use crate::track::compile::{WAY_AB, WAY_BA};
use crate::track::capacity::ResKind;
use crate::track::net::{entry, path_key, PlatformAt, StationData};
use crate::track::wasm::test_util::{api_no_auto as api, draw_xo, place_of};
use crate::track::wasm::test_util::scenes::{chain_with_tracks, Chain};

/// Single approaches let all three middle tracks reach both end stations through the 3x1 fan.
fn triple() -> (TrackApi, [u32; 5], [u32; 2], [u32; 2]) {
    // Placing two platforms on single track would add a passing loop under each end station.
    let mut a = api();
    a.set_station_one(&[0.0, 0.0]);
    let Chain { mut a, nodes: ns, stations, xm, my } = chain_with_tracks(a, [1, 3, 3, 1], None);
    a.set_station_one(&[]);
    let ps = [xm, my];
    for n in stations {
        assert_eq!(a.set_station_tracks(n, true), 0, "{}", a.issues());
    }
    assert_eq!(a.set_tracks_way(&[xm; 3], &[0, 1, 2], &[WAY_AB | WAY_BA, WAY_BA, WAY_AB]), 0, "{}", a.issues());
    assert!(a.w.net.edge_recs[ps[0] as usize].shares_a_way(true), "the two-way track runs with each of the others");
    (a, ns, stations, ps)
}

fn line(a: &mut TrackApi, stops: &[u32]) -> u32 {
    let id = a.new_line_id();
    assert_eq!(a.set_line_with_trains(id, stops, 4, 2, 0, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
    id
}

fn set_line(a: &mut TrackApi, stops: &[u32], piece: u32, slot: u32) -> (u32, u32) {
    let id = line(a, stops);
    let r = a.put_via(id, piece, slot, 0.5, None, Some(place_of(&a, id, 0, 0)), false);
    if r == 0 && slot == 0 {
        let back_hop = (stops.len() - 2) as u32;
        return (id, a.put_via(id, piece, slot, 0.5, None, Some(place_of(&a, id, 1, back_hop)), false));
    }
    (id, r)
}

/// The platform resources at node `n` line `line` uses (its lines are blueprint until built: `build`), and per run
/// passing `n` whether its track there has a stop point.
fn platforms_at(a: &TrackApi, n: u32, line: u32) -> (usize, Vec<bool>) {
    let cap = &a.w.svc.cap;
    let res = (0..cap.res.len()).filter(|&r| cap.res[r].kind == ResKind::Platform && cap.res[r].node == n && cap.users_of(r).iter().any(|u| u.line == line)).count();
    let net = &a.w.net;
    let pts = a.w.svc.lines[line as usize].runs.iter().filter_map(|run| {
        let k = run
            .stop_idx
            .iter()
            .enumerate()
            .find_map(|(j, &idx)| (!run.passes(j) && run.nodes[idx as usize] == n).then_some(idx as usize))
            .or_else(|| run.nodes.iter().position(|&x| x == n))?;
        let x = run.segs[k - 1];
        Some(net.stop_point(n, net.d_arrive_side(x).unwrap_or(0), net.d_track(x.edge())).is_some())
    }).collect();
    (res, pts)
}

/// The crossovers a line needs to run on the two-way track and stop at the station too: off it eastbound, onto it
/// westbound, both between the waypoint and the station.
fn build(a: &mut TrackApi) {
    draw_xo(a, 2730.0, 4.0, 2860.0, -4.0);
    draw_xo(a, 2670.0, 0.0, 2580.0, 4.0);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
}

/// At a station node on three tracks: placed with the station tool on its home piece (T-5861). A line on the two-way
/// track runs past with no platform; one listing the station from it is refused; one on the east track stops and comes
/// back on its partner; a path changing track inside the station is refused (no move does that at a plain joint).
#[test]
fn t4035_station_on_home_piece_on_three_tracks() {
    let (mut a, ns, ends, ps) = triple();
    let m = ns[2];
    let at = [1u8, 2].into_iter().map(|key| PlatformAt::On { piece: ps[0], key, along: crate::track::net::Where::End(1), face: 0 }).collect();
    let st = StationData { platform: 200, name: "M".into(), named: false, built: true, off: false, upgrades: 0, berth: None, day: 0, one: 0, fare: 0, own: String::new(), road: None, at, id: None };
    crate::track::tests::set_old_station(&mut a.w, m, st);
    a.w.reload();
    build(&mut a);
    assert_eq!(a.w.net.station_tracks(m), 2, "priced on its two platforms' tracks");

    let (past, n) = set_line(&mut a, &ends, ps[0], 0);
    assert_eq!(n, 0, "{}", a.issues());
    a.settle_owed();
    assert!(a.w.svc.lines[past as usize].ok);
    assert_eq!(platforms_at(&a, m, past), (0, vec![false, false]), "the two-way track has no platform at M");
    let (via_stop, n) = set_line(&mut a, &[ends[0], m, ends[1]], ps[0], 0);
    assert_eq!(n, 0, "{}", a.issues());
    a.settle_owed();
    assert_eq!(platforms_at(&a, m, via_stop).1, vec![true, true], "a stop at M is made on a platform track, never the two-way one");
    let (stop, n) = set_line(&mut a, &[ends[0], m, ends[1]], ps[0], 2);
    assert_eq!(n, 0, "{}", a.issues());
    let ls = &a.w.svc.lines[stop as usize];
    assert!(ls.ok && ls.runs.iter().all(|r| r.stop_s.len() == 3 && !r.passes(1)), "both runs stop at M");
    assert_eq!(platforms_at(&a, m, stop), (2, vec![true, true]), "on its own platform each way");
    let back = a.w.net.back_path(stop).unwrap();
    assert!(back.iter().any(|&p| path_edge(p) == ps[0] && path_key(p) == 1), "back on the east track's partner");
    let mut jump = a.w.net.line_path(stop).to_vec();
    let k = jump.iter().position(|&p| path_edge(p) == ps[1]).unwrap();
    jump[k] = entry(ps[1], 0, 0);
    // Only a deliberately invalid path can ask for a track change inside the station.
    let mut d = a.w.net.line_data(stop).unwrap();
    d.path = jump;
    d.back.as_mut().unwrap().path = back;
    d.circuit.retain_vias(|_, _| false);
    let id = a.new_line_id();
    let n = a.run(Op::Line { id, data: Some(d) });
    assert_ne!(n, 0, "changing track inside the station: no move");
    // saved and loaded, the same
    let mut b = api();
    assert!(b.load(&a.save()));
    assert_eq!(b.w.net.station_data(m), a.w.net.station_data(m));
    assert_eq!(b.save(), a.save());
}

/// At an anchor on X to M (no ports, its platforms on the west and east tracks): the same, the compile cutting every
/// track there (the paths written in parts, T-4037); the stop's platform stands at the anchor.
#[test]
fn t4035_anchor_on_three_tracks() {
    let (mut a, _, ends, ps) = triple();
    let e = ps[0];
    let mid = a.w.net.edge_len[e as usize] / 2.0;
    let (px, py, _) = crate::track::geom::pos_at(a.w.net.edge_pieces(e), mid);
    let s = a.w.net.alloc_node();
    assert_eq!(a.run(Op::Node { id: s, data: Some(crate::track::net::NodeData { x: px, y: py, level: Lv::of(0), flying: false }) }), 0);
    let at: crate::track::net::PlatformsAt = [1u8, 2].into_iter().map(|k| PlatformAt::On { piece: e, key: k, along: crate::track::net::Where::Mid(mid), face: 0 }).collect();
    let st = StationData { platform: 200, name: "S".into(), named: false, built: true, off: false, upgrades: 0, berth: None, day: 0, one: 0, fare: 0, own: String::new(), road: None, at, id: None };
    assert_eq!(a.run(Op::Station { node: s, data: Some(st) }), 0, "{}", a.issues());
    assert_eq!(a.w.net.stops_cut_on(e).collect::<Vec<_>>(), vec![s]);
    build(&mut a);
    let (past, n) = set_line(&mut a, &ends, ps[0], 0);
    assert_eq!(n, 0, "{}", a.issues());
    a.settle_owed();
    assert!(a.w.svc.lines[past as usize].runs[0].nodes.contains(&s), "it runs through the cut");
    assert_eq!(platforms_at(&a, s, past), (0, vec![false, false]), "and past: the two-way track has no platform");
    let (via_stop, n) = set_line(&mut a, &[ends[0], s, ends[1]], ps[0], 0);
    assert_eq!(n, 0, "{}", a.issues());
    a.settle_owed();
    assert_eq!(platforms_at(&a, s, via_stop).1, vec![true, true], "a stop at M is made on a platform track, never the two-way one");
    let (stop, n) = set_line(&mut a, &[ends[0], s, ends[1]], ps[0], 2);
    assert_eq!(n, 0, "{}", a.issues());
    let ls = &a.w.svc.lines[stop as usize];
    assert!(ls.ok && ls.runs.iter().all(|r| r.stop_s.len() == 3 && !r.passes(1)), "both runs stop at the anchor");
    assert_eq!(platforms_at(&a, s, stop), (2, vec![true, true]));
    // (a load works out the rates the last edit still owes)
    a.settle_owed();
    let mut b = api();
    assert!(b.load(&a.save()));
    assert_eq!(b.w.net.station_data(s), a.w.net.station_data(s));
    assert_eq!(b.save(), a.save());
}

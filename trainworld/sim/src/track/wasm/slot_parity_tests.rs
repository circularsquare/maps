//! T-5445: a by-track node station (its platforms `PlatformAt::Slot`) is taken as an anchor station (`PlatformAt::On`)
//! is by the platform picture's removal, Copy layout, the one-way refusal and track purposes.

use super::draw::{TEMPLATE_SIDE, TEMPLATE_SINGLE};
use super::*;
use crate::track::compile::{WAY_AB, WAY_BA};
use crate::track::net::PlatformAt::{self, Slot};
use crate::track::net::{Join, PlatformsAt, StationData, Tracks};
use crate::track::tests::{edge, line, node, station};
use crate::track::tracks::TrackRec;

fn data(at: Vec<PlatformAt>) -> StationData {
    StationData { platform: 200, name: "M".into(), named: false, built: true, off: false, upgrades: 0, berth: None, day: 0, one: 0, fare: 0, own: String::new(), road: None, at: PlatformsAt(at), id: None }
}

/// Piece `e` made `ways.len()` tracks running those ways (slots from the left looking a to b).
fn set_tracks(a: &mut TrackApi, e: u32, ways: &[u8]) {
    let mut d = a.w.net.edge_data(e).unwrap();
    d.tracks = Tracks::from_recs(ways.iter().enumerate().map(|(s, &way)| TrackRec { key: s as u8, way, partner: None, join: [Join::Auto; 2], end: [0; 2], planned: false, held: false, only: 0, set: true, off: None }).collect());
    assert_eq!(a.run(Op::Edge { id: e, data: Some(d) }), 0, "{}", a.issues());
}

/// A joint `m` at x = 2000 between two pieces of `ways` tracks, with a by-track station there on `at`.
fn joint_station(ways: &[u8], at: Vec<PlatformAt>) -> (TrackApi, u32) {
    use super::trackpaths_tests::{api, ends, free, node_near};
    let mut a = api();
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(2000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    let m = node_near(&a, 2000.0, 0.0);
    assert_eq!(a.add_route(&ends([1.0, m as f64, 0.0, 0.0, 0.0], free(4000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    for e in (0..a.w.net.edge_count() as u32).filter(|&e| a.w.net.edge_ok(e)).collect::<Vec<_>>() {
        set_tracks(&mut a, e, ways);
    }
    assert_eq!(a.run(Op::Station { node: m, data: Some(data(at)) }), 0, "{}", a.issues());
    assert!(a.w.net.by_track(m) && a.w.net.anchor_of(m).is_none());
    (a, m)
}

const QUAD: [u8; 4] = [WAY_AB, WAY_AB, WAY_BA, WAY_BA];

fn slots(a: &TrackApi, m: u32) -> Vec<u8> {
    a.w.net.station_data(m).unwrap().at.all().map(|q| q.place()).collect()
}

/// The picture's click on a platform of a by-track node station takes it away (both its edges 0, as on an anchor),
/// one undoable edit; it has no edges to set, and the station's last platform and either of a single-track passing
/// loop's two stay.
#[test]
fn t5445_slot_platform_removed_from_the_picture() {
    let (mut a, m) = joint_station(&QUAD, vec![Slot(0), Slot(1), Slot(3)]);
    let id = |a: &TrackApi, i: usize| a.w.net.node_platforms(m).nth(i).unwrap().0 .0;
    let right = a.station_picture(m)[0];
    assert_ne!(a.set_platform_edges(m, id(&a, 1), right, 1, 0), 0, "no edges to set");
    assert_eq!(slots(&a, m), vec![0, 1, 3]);
    assert_eq!(a.set_platform_edges(m, id(&a, 1), right, 0, 0), 0, "{}", a.issues());
    assert_eq!(slots(&a, m), vec![0, 3]);
    assert_eq!(a.set_platform_edges(m, id(&a, 0), right, 0, 0), 0, "{}", a.issues());
    assert_eq!(slots(&a, m), vec![3]);
    assert_ne!(a.set_platform_edges(m, id(&a, 0), right, 0, 0), 0, "the last platform stays");
    assert_eq!(slots(&a, m), vec![3]);
    assert_eq!(a.undo(), 0);
    assert_eq!(a.undo(), 0);
    assert_eq!(slots(&a, m), vec![0, 1, 3]);

    let (mut a, m) = joint_station(&[WAY_AB | WAY_BA], vec![Slot(0), Slot(0)]);
    let right = a.station_picture(m)[0];
    for i in 0..2 {
        assert_ne!(a.set_platform_edges(m, id(&a, i), right, 0, 0), 0, "a passing loop keeps both");
    }
    assert_eq!(slots(&a, m), vec![0, 0]);
}

/// Copy layout reads a by-track node station's tracks with a platform, not two by its axis.
#[test]
fn t5445_layout_of_slot_station_counts_its_tracks() {
    for (at, want) in [
        (vec![Slot(0), Slot(1), Slot(3)], (TEMPLATE_SIDE, 3)),
        (vec![Slot(0), Slot(1), Slot(2), Slot(3)], (TEMPLATE_SIDE, 4)),
        (vec![Slot(1), Slot(2)], (TEMPLATE_SIDE, 2)),
        (vec![Slot(2)], (TEMPLATE_SINGLE, 1)),
    ] {
        let (a, m) = joint_station(&QUAD, at.clone());
        assert_eq!(a.layout_of(m), Some(want), "{at:?}");
    }
    let (a, m) = joint_station(&[WAY_AB | WAY_BA], vec![Slot(0), Slot(0)]);
    assert_eq!(a.layout_of(m), Some((TEMPLATE_SINGLE, 1)), "a passing loop is one track, as an anchor's");
}

/// T-5193's one-way branch with a by-track station at the end of the double track: a station only one-way track keeps
/// away is tier 11 (`oneWay`) and refused `OneWayReach`, not `cut` / `LinePath`.
#[test]
fn t5445_one_way_reach_at_a_slot_station() {
    let mut a = TrackApi::new(-73.985, 40.758, true);
    a.set_cash(1e9);
    let w = node(&mut a.w, 0.0, 0.0, 0);
    let j = node(&mut a.w, 1500.0, 0.0, 0);
    let e = node(&mut a.w, 3000.0, 0.0, 0);
    edge(&mut a.w, w, j, &[], 0).unwrap();
    edge(&mut a.w, j, e, &[], 0).unwrap();
    a.w.apply(Op::Station { node: e, data: Some(data(vec![Slot(0), Slot(1)])) }).unwrap();
    assert!(a.w.net.by_track(e));
    let b = node(&mut a.w, 2600.0, 400.0, 0);
    let e_br = edge(&mut a.w, j, b, &[(2000.0, 0.0)], 0).unwrap();
    let mut d = a.w.net.edge_data(e_br).unwrap();
    d.tracks = Tracks::new(1);
    a.w.apply(Op::Edge { id: e_br, data: Some(d) }).unwrap();
    station(&mut a.w, b, 200);
    assert_eq!(a.set_edge_oneway(e_br, 2), 0, "{}", a.issues());
    let l = line(&mut a.w, &[b], [0.0; 3]);
    let tiers: std::collections::HashMap<u32, f64> = a.stop_tiers(l).chunks(3).map(|c| (c[0] as u32, c[1])).collect();
    assert_eq!(tiers.get(&e), Some(&11.0));
    assert_ne!(a.add_stop(l, e), 0);
    assert_eq!(a.issue_kinds(), "OneWayReach");
}

/// A track closed to a line (a purpose naming another) gets no platform button at a by-track node station, and its
/// stored stop there no longer exists for that line, as at an anchor (T-3973); the line it is open to keeps both.
#[test]
fn t5445_closed_track_no_platform_at_slot_station() {
    let mut a = TrackApi::new(-73.985, 40.758, true);
    a.set_cash(1e9);
    let [w, m, e] = [0.0, 2000.0, 4000.0].map(|x| node(&mut a.w, x, 0.0, 0));
    let pieces = [edge(&mut a.w, w, m, &[], 0).unwrap(), edge(&mut a.w, m, e, &[], 0).unwrap()];
    for p in pieces {
        set_tracks(&mut a, p, &QUAD);
    }
    for n in [w, m, e] {
        a.w.apply(Op::Station { node: n, data: Some(data(vec![Slot(0), Slot(1), Slot(2), Slot(3)])) }).unwrap();
    }
    let express = line(&mut a.w, &[w, e], [4.0; 3]);
    let pieces: Vec<u32> = (0..a.w.net.edge_count() as u32)
        .filter(|&p| a.w.net.edge_ok(p) && a.w.net.edge_tracks[p as usize] == 4 && (a.w.net.edge_a[p as usize] == m || a.w.net.edge_b[p as usize] == m))
        .collect();
    assert_eq!(pieces.len(), 2);
    assert_eq!(a.set_tracks_purpose(&pieces, &[0, 0], &[express], false), 0, "{}", a.issues());
    let local = line(&mut a.w, &[w, m, e], [4.0; 3]);
    let net = &a.w.net;
    let t0 = net.piece_tracks(pieces[0]).find(|&t| net.track(t).key == 0).unwrap();
    let closed = net.axis_slot(m, t0).unwrap();
    let side = (0..2u8).find(|&s| net.side_places(m, s).contains(&closed)).expect("the closed track serves a side");
    assert!(!net.exact_plat_exists((m, side, closed), Some(local)));
    assert!(net.exact_plat_exists((m, side, closed), Some(express)));
    let rows = a.line_platforms(local);
    let places: Vec<u8> = rows.chunks(6).filter(|r| r[0] as u32 == m && r[1] as u8 == side).map(|r| r[4] as u8).collect();
    assert!(!places.is_empty() && !places.contains(&closed), "the closed track offers no platform: {places:?}");
}

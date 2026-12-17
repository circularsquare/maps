//! T-3979, T-5166: unified island geometry rule for joined facing side platforms and Y wedges.

use super::super::super::draw::{TEMPLATE_ISLAND, TEMPLATE_SINGLE};
use super::super::super::*;
use crate::track::net::{PlatformAt, FACE_LEFT, FACE_RIGHT, FACE_SIDES};
use crate::track::params::TrackKind;

/// Build two diverging legs starting near x = 0: leg A along y = 0 (east, 2 km), leg B diverging north-east at
/// `angle_rad` from y = `start_y_m` ground m (either same direction or reversed).
fn y_legs(tracks_a: u8, tracks_b: u8, angle_rad: f64, start_y_m: f64, rev_b: bool) -> (TrackApi, u32, u32, f64) {
    let mut a = TrackApi::new(-73.985, 40.758, true);
    a.set_cash(1e9);
    a.set_route_tangent(true);
    let k = a.w.net.k_at(0.0);
    let len = 2000.0 * k;
    let ends_a = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, len, 0.0, 0.0];
    assert_eq!(a.add_route(&ends_a, &[], tracks_a, false), 0, "{}", a.issues());
    let y0 = start_y_m * k;
    let x1 = len * angle_rad.cos();
    let y1 = y0 + len * angle_rad.sin();
    let ends_b = if rev_b {
        [0.0, 0.0, x1, y1, 0.0, 0.0, 0.0, 0.0, y0, 0.0]
    } else {
        [0.0, 0.0, 0.0, y0, 0.0, 0.0, 0.0, x1, y1, 0.0]
    };
    assert_eq!(a.add_route(&ends_b, &[], tracks_b, false), 0, "{}", a.issues());
    let live: Vec<u32> = (0..a.w.net.edge_count() as u32).filter(|&e| a.w.net.edge_ok(e)).collect();
    assert_eq!(live.len(), 2);
    (a, live[0], live[1], k)
}

/// Build two parallel horizontal tracks of `tracks_a` / `tracks_b` tracks separated by `gap_y_m` ground m.
fn parallel_tracks(tracks_a: u8, tracks_b: u8, gap_y_m: f64, kind: TrackKind) -> (TrackApi, u32, u32, f64) {
    let mut a = TrackApi::new(-73.985, 40.758, true);
    a.set_cash(1e9);
    a.set_route_tangent(true);
    a.set_route_kind(kind as u8);
    let k = a.w.net.k_at(0.0);
    let len = 2000.0 * k;
    let ends_a = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, len, 0.0, 0.0];
    assert_eq!(a.add_route(&ends_a, &[], tracks_a, false), 0, "{}", a.issues());
    let y = gap_y_m * k;
    let ends_b = [0.0, 0.0, 0.0, y, 0.0, 0.0, 0.0, len, y, 0.0];
    assert_eq!(a.add_route(&ends_b, &[], tracks_b, false), 0, "{}", a.issues());
    let live: Vec<u32> = (0..a.w.net.edge_count() as u32).filter(|&e| a.w.net.edge_ok(e)).collect();
    assert_eq!(live.len(), 2);
    (a, live[0], live[1], k)
}

fn anchors(a: &TrackApi) -> Vec<u32> {
    let n = &a.w.net;
    (0..n.node_count() as u32)
        .filter(|&k| n.node_ok(k) && n.anchor_of(k).is_some_and(|(e, _)| n.edge_ok(e)) && n.platform_len(k) > 0)
        .collect()
}

fn anchor_faces(a: &TrackApi, m: u32) -> Vec<(u32, u16)> {
    let net = &a.w.net;
    net.node_platforms(m)
        .filter_map(|(_, p)| match p.at() {
            Some(PlatformAt::On { piece, face, .. }) => Some((piece, face & FACE_SIDES)),
            _ => None,
        })
        .collect()
}

#[test]
fn island_auto_wedge_in_y_and_undo() {
    // 10 deg divergence: at x = 120 m with 100 m platform (70..170 m), gap ~ 12.2..29.5 m (width 8.2..25.5 m, in (5, 30])
    let angle = 10.0f64.to_radians();
    let (mut a, ea, eb, k) = y_legs(1, 1, angle, 0.0, false);
    let x = 120.0 * k;
    let pick = a.station_pick(ea, x, 0.0, 100, TEMPLATE_ISLAND, 2, x, 5.0 * k);
    assert_eq!(pick.len(), super::super::stations::STATION_PICK_HEADER + 2 * super::super::stations::STATION_PICK_STRIDE, "pick should cover both wedge legs: {pick:?}");
    assert_eq!(pick[1], 2.0);
    assert_eq!(a.add_station_as(3, ea, x, 0.0, 100, "Wedge".into(), TEMPLATE_ISLAND, 2, x, 5.0 * k), 0, "{}", a.issues());
    let ms = anchors(&a);
    assert_eq!(ms.len(), 2, "one anchor per leg");
    assert_eq!(a.w.net.station_of(ms[0]), a.w.net.station_of(ms[1]), "one StationId");
    let fa = anchor_faces(&a, ms[0]);
    let fb = anchor_faces(&a, ms[1]);
    assert!(fa.iter().any(|&(p, f)| p == ea && f == FACE_LEFT), "leg A faces left: {fa:?}");
    assert!(fb.iter().any(|&(p, f)| p == eb && f == FACE_RIGHT), "leg B faces right: {fb:?}");
    assert!(a.w.net.station_spread(ms[0]).unwrap().is_empty(), "diverging legs do not spread");
    let isl = a.station_islands();
    assert_eq!(isl.len(), 9, "one 9-tuple island pair: {isl:?}");
    assert_eq!(isl[2], 0.0, "same direction -> turned = 0");
    assert!(isl[5] < 0.05 && isl[6] > 0.95, "full stretch qualifies: {:?}", &isl[5..9]);
    assert_eq!(a.undo(), 0);
    assert!(anchors(&a).is_empty());
    assert!(a.station_islands().is_empty());
}

#[test]
fn delete_separate_shorten_undo_and_save_roundtrip() {
    let (mut a, ea, eb, k) = parallel_tracks(1, 1, 12.0, TrackKind::Regular);
    assert_eq!(a.add_station_as(3, ea, 500.0 * k, 0.0, 100, "Keep".into(), TEMPLATE_SINGLE, 1, 500.0 * k, 3.0 * k), 0);
    assert_eq!(a.add_station_as(3, eb, 540.0 * k, 12.0 * k, 100, "Keep".into(), TEMPLATE_SINGLE, 1, 540.0 * k, 9.0 * k), 0);
    assert_eq!(a.station_islands().len(), 9);

    // Save & load round-trip preserves the derived island with no extra save block
    let bytes = crate::track::save::encode(&a.w.net);
    let mut b = TrackApi::new(-73.985, 40.758, true);
    b.w = crate::track::world::TrackWorld::new(crate::track::save::decode(&bytes).unwrap());
    assert_eq!(b.station_islands().len(), 9, "derived island survives save/load");

    // Separate station removes island; undo restores it
    let mb = anchors(&a).into_iter().find(|&m| a.w.net.anchor_of(m).is_some_and(|(e, _)| e == eb)).unwrap();
    assert_eq!(a.separate_station(mb), 0, "{}", a.issues());
    assert!(a.station_islands().is_empty());
    assert_eq!(a.undo(), 0);
    assert_eq!(a.station_islands().len(), 9);

    // Shortening B from 100 m to 80 m reduces overlap from 60 m to 50 m (< 60 m) -> island drops; undo restores it
    assert_eq!(a.set_station_props(mb, 80, "Keep".into()), 0, "{}", a.issues());
    assert!(a.station_islands().is_empty(), "shortened overhang drops island");
    assert_eq!(a.undo(), 0);
    assert_eq!(a.station_islands().len(), 9);

    // Deleting leg B and its anchor clears station_islands; undo restores it
    assert_eq!(a.delete_pieces(&[eb], &[mb]), 0, "{}", a.issues());
    assert_eq!(anchors(&a).len(), 1);
    assert!(a.station_islands().is_empty());
    assert_eq!(a.undo(), 0);
    assert_eq!(a.station_islands().len(), 9);
}

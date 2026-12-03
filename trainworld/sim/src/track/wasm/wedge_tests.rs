//! T-3979: tapering (wedge) platforms in a Y and drawn platforms (T-3859).

use super::super::super::draw::TEMPLATE_ISLAND;
use super::super::super::*;
use crate::track::net::{PlatformAt, FACE_LEFT, FACE_RIGHT, FACE_SIDES};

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
            Some(PlatformAt::On { piece, mid, face, .. }) => Some((piece, net.face_on_piece(piece, mid, face) & FACE_SIDES)),
            _ => None,
        })
        .collect()
}

#[test]
fn island_auto_wedge_in_y_and_undo() {
    // 10 deg divergence: at x = 200 m, gap ~ 35 m; at x = 100 m, gap ~ 17.6 m; at x = 40..160 m, min gap ~ 7 m (>= 6 m)
    let angle = 10.0f64.to_radians();
    let (mut a, ea, eb, k) = y_legs(1, 1, angle, 0.0, false);
    let x = 120.0 * k;
    // Preview pick returns both legs' tracks (2 rows)
    let pick = a.station_pick(ea, x, 0.0, 100, TEMPLATE_ISLAND, 2, x, 5.0 * k);
    assert_eq!(pick.len(), super::super::stations::STATION_PICK_HEADER + 2 * super::super::stations::STATION_PICK_STRIDE, "pick should cover both wedge legs: {pick:?}");
    assert_eq!(pick[1], 2.0);
    // Place Island auto-wedge
    assert_eq!(a.add_station_as(3, ea, x, 0.0, 100, "Wedge".into(), TEMPLATE_ISLAND, 2, x, 5.0 * k), 0, "{}", a.issues());
    let ms = anchors(&a);
    assert_eq!(ms.len(), 2, "one anchor per leg");
    assert_eq!(a.w.net.station_of(ms[0]), a.w.net.station_of(ms[1]), "one StationId");
    // Leg A (south) faces LEFT (+y toward leg B); Leg B (north) faces RIGHT (-y toward leg A)
    let fa = anchor_faces(&a, ms[0]);
    let fb = anchor_faces(&a, ms[1]);
    assert!(fa.iter().any(|&(p, f)| p == ea && f == FACE_LEFT), "leg A faces left: {fa:?}");
    assert!(fb.iter().any(|&(p, f)| p == eb && f == FACE_RIGHT), "leg B faces right: {fb:?}");
    // No track spreading across diverging legs
    assert!(a.w.net.station_spread(ms[0]).unwrap().is_empty(), "diverging legs do not spread");
    // station_wedges exposes the pair
    let wedges = a.station_wedges();
    assert_eq!(wedges.len(), 5, "one wedge pair: {wedges:?}");
    assert_eq!(wedges[2], 0, "same direction -> turned = 0");
    // One undo removes both anchors
    assert_eq!(a.undo(), 0);
    assert!(anchors(&a).is_empty());
    assert!(a.station_wedges().is_empty());
}

#[test]
fn narrow_tip_refused_and_slide_down_succeeds() {
    // 10 deg divergence from y = 0: at x = 60 m with 100 m platform, narrow end is at x = 10 m -> gap ~ 1.7 m (< 6 m)
    let angle = 10.0f64.to_radians();
    let (mut a, ea, _eb, k) = y_legs(1, 1, angle, 0.0, false);
    let x_near = 60.0 * k;
    assert_ne!(a.add_station_as(3, ea, x_near, 0.0, 100, "Tight".into(), TEMPLATE_ISLAND, 2, x_near, 3.0 * k), 0);
    assert!(a.issue_kinds().contains("NoRoomToSpread"), "got {}", a.issue_kinds());
    // Slide down to x = 120 m (narrow end at x = 70 m -> gap ~ 12.3 m >= 6 m): succeeds
    let x_ok = 120.0 * k;
    assert_eq!(a.add_station_as(3, ea, x_ok, 0.0, 100, "Clear".into(), TEMPLATE_ISLAND, 2, x_ok, 5.0 * k), 0, "{}", a.issues());
    assert_eq!(anchors(&a).len(), 2);
}

#[test]
fn opposite_direction_double_track_wedge_and_clustered_spread() {
    let angle = 8.0f64.to_radians();
    // Leg B reversed, both double-track; place at x = 220 m so leg A's S-curve has room clear of leg B
    let (mut a, ea, _eb, k) = y_legs(2, 2, angle, 12.0, true);
    let x = 220.0 * k;
    // Pointer outside leg A's left track (+6 m) triggers wedge; pointer on leg A's centreline (0 m) places normal island on leg A
    assert_eq!(a.add_station_as(3, ea, x, 0.0, 100, "YDouble".into(), TEMPLATE_ISLAND, 2, x, 6.0 * k), 0, "{}", a.issues());
    let ms = anchors(&a);
    assert_eq!(ms.len(), 2);
    let wedges = a.station_wedges();
    assert_eq!(wedges.len(), 5, "wedge detected: {wedges:?}");
    assert_eq!(wedges[2], 1, "leg B reversed -> turned = 1");
    // Now click leg A with Island on its own centreline to add leg A's outer track (which has an internal island spread)
    assert_eq!(a.add_station_as(3, ea, x, 0.0, 100, "YDouble".into(), TEMPLATE_ISLAND, 2, x, 0.0), 0, "{}", a.issues());
    // Clustered spread_of spreads leg A's two tracks internally while leg B stays unspread
    let pushes = a.w.net.station_spread(ms[0]).unwrap();
    assert!(!pushes.is_empty(), "leg A should have internal spread pushes");
    assert!(pushes.iter().all(|p| p.piece == ea), "only leg A spreads, not diverging leg B: {pushes:?}");
}

#[test]
fn drawn_platform_wedge_length_rounding_and_refusals() {
    let angle = 8.0f64.to_radians();
    let (mut a, ea, _eb, k) = y_legs(1, 1, angle, 6.0, false);
    // Draw a polygon between x = 100..235 m (135 m on leg A) and shorter on leg B (100..205 m -> ~112 m with edge tol)
    // Shortest contact ~112 m -> rounded down to 20 m steps = 100 m
    let y_b = |xm: f64| (6.0 + xm * angle.tan()) * k;
    let corners = [
        100.0 * k, 0.5 * k,
        235.0 * k, 0.5 * k,
        205.0 * k, y_b(205.0) - 0.5 * k,
        100.0 * k, y_b(100.0) - 0.5 * k,
    ];
    let pick = a.drawn_platform_pick(&corners);
    assert!(!pick.is_empty(), "drawn_platform_pick should match both legs");
    assert_eq!(pick[0], 100.0, "shortest contact ~115 m rounds down to 100 m (20 m step)");
    assert_eq!(a.preview_drawn_platform(&corners), 0, "{}", a.issues());
    assert_eq!(a.add_drawn_platform(&corners, "DrawnWedge".into()), 0, "{}", a.issues());
    let ms = anchors(&a);
    assert_eq!(ms.len(), 2);
    assert_eq!(a.w.net.platform_len(ms[0]), 100);
    assert_eq!(a.w.net.platform_len(ms[1]), 100);
    assert_eq!(a.station_wedges().len(), 5);

    // Self-intersecting bowtie -> BuildingEdgesCross
    let bowtie = [400.0 * k, 0.0, 500.0 * k, 20.0 * k, 400.0 * k, 20.0 * k, 500.0 * k, 0.0];
    assert_ne!(a.preview_drawn_platform(&bowtie), 0);
    assert!(a.issue_kinds().contains("BuildingEdgesCross"), "got {}", a.issue_kinds());

    // Empty ground -> PlatformOffTrack
    let empty = [400.0 * k, -200.0 * k, 520.0 * k, -200.0 * k, 520.0 * k, -180.0 * k, 400.0 * k, -180.0 * k];
    assert_ne!(a.preview_drawn_platform(&empty), 0);
    assert!(a.issue_kinds().contains("PlatformOffTrack"), "got {}", a.issue_kinds());

    // Box drawn around leg A alone far down the line -> compiles to single-leg station
    let box_a = [800.0 * k, -5.0 * k, 945.0 * k, -5.0 * k, 945.0 * k, 5.0 * k, 800.0 * k, 5.0 * k];
    assert_eq!(a.add_drawn_platform(&box_a, "DrawnBox".into()), 0, "{}", a.issues());
    let ms2 = anchors(&a);
    assert_eq!(ms2.len(), 3);
    assert_eq!(a.w.net.platform_len(ms2[2]), 140, "145 m contact rounds down to 140 m");
    assert_eq!(a.w.net.anchor_of(ms2[2]).unwrap().0, ea);
}

#[test]
fn drawn_platform_narrow_tip_refused() {
    let angle = 10.0f64.to_radians();
    let (mut a, _ea, _eb, k) = y_legs(1, 1, angle, 0.0, false);
    // Polygon starting at x = 15 m (gap ~ 2.6 m < 6 m) to x = 140 m
    let y_b = |xm: f64| (xm * angle.tan()) * k;
    let corners = [
        15.0 * k, 0.2 * k,
        140.0 * k, 0.2 * k,
        140.0 * k, y_b(140.0) - 0.2 * k,
        15.0 * k, y_b(15.0) - 0.2 * k,
    ];
    assert_ne!(a.preview_drawn_platform(&corners), 0);
    assert!(a.issue_kinds().contains("NoRoomToSpread"), "got {}", a.issue_kinds());
}

#[test]
fn wedge_save_load_roundtrip_and_leg_removal() {
    let angle = 10.0f64.to_radians();
    let (mut a, ea, eb, k) = y_legs(1, 1, angle, 0.0, false);
    let x = 120.0 * k;
    assert_eq!(a.add_station_as(3, ea, x, 0.0, 100, "Keep".into(), TEMPLATE_ISLAND, 2, x, 5.0 * k), 0, "{}", a.issues());
    assert_eq!(a.station_wedges().len(), 5);

    // Save & load round-trip preserves the derived wedge with no extra save block
    let bytes = crate::track::save::encode(&a.w.net);
    let mut b = TrackApi::new(-73.985, 40.758, true);
    b.w = crate::track::world::TrackWorld::new(crate::track::save::decode(&bytes).unwrap());
    assert_eq!(b.station_wedges().len(), 5, "derived wedge survives save/load");

    // Deleting leg B and its anchor cleanly downgrades the remaining leg and clears station_wedges
    let mb = anchors(&a).into_iter().find(|&m| a.w.net.anchor_of(m).is_some_and(|(e, _)| e == eb)).unwrap();
    assert_eq!(a.delete_pieces(&[eb], &[mb]), 0, "{}", a.issues());
    assert_eq!(anchors(&a).len(), 1);
    assert!(a.station_wedges().is_empty());
}

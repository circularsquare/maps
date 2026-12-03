//! T-3979, T-5166: unified island geometry rule for joined facing side platforms and Y wedges.

use super::super::super::draw::{TEMPLATE_ISLAND, TEMPLATE_SIDE, TEMPLATE_SINGLE};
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
            Some(PlatformAt::On { piece, mid, face, .. }) => Some((piece, net.face_on_piece(piece, mid, face) & FACE_SIDES)),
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
fn narrow_tip_refused_and_slide_down_succeeds() {
    // 10 deg divergence from y = 0: at x = 60 m (10..110 m), gap > 9 m starts at x ~ 51.8 m -> stretch ~ 58.2 m < 60 m
    let angle = 10.0f64.to_radians();
    let (mut a, ea, _eb, k) = y_legs(1, 1, angle, 0.0, false);
    let x_near = 60.0 * k;
    assert_ne!(a.add_station_as(3, ea, x_near, 0.0, 100, "Tight".into(), TEMPLATE_ISLAND, 2, x_near, 3.0 * k), 0);
    assert!(a.issue_kinds().contains("NoRoomToSpread"), "got {}", a.issue_kinds());
    let x_ok = 120.0 * k;
    assert_eq!(a.add_station_as(3, ea, x_ok, 0.0, 100, "Clear".into(), TEMPLATE_ISLAND, 2, x_ok, 5.0 * k), 0, "{}", a.issues());
    assert_eq!(anchors(&a).len(), 2);
}

#[test]
fn opposite_direction_double_track_wedge_and_clustered_spread() {
    let angle = 6.0f64.to_radians();
    // Leg B reversed, both double-track; at x = 140 m (90..190 m), inner track gap ~ 15..26 m (width 11..22 m)
    let (mut a, ea, _eb, k) = y_legs(2, 2, angle, 10.0, true);
    let x = 140.0 * k;
    assert_eq!(a.add_station_as(3, ea, x, 0.0, 100, "YDouble".into(), TEMPLATE_ISLAND, 2, x, 6.0 * k), 0, "{}", a.issues());
    let ms = anchors(&a);
    assert_eq!(ms.len(), 2);
    let isl = a.station_islands();
    assert_eq!(isl.len(), 9, "wedge detected: {isl:?}");
    assert_eq!(isl[2], 1.0, "leg B reversed -> turned = 1");
    assert!(isl[7] > isl[8], "turned == 1 -> b0 > b1: {:?}", &isl[5..9]);
    // Click leg A with Island on its own centreline to add leg A's outer track (internal island spread)
    assert_eq!(a.add_station_as(3, ea, x, 0.0, 100, "YDouble".into(), TEMPLATE_ISLAND, 2, x, 0.0), 0, "{}", a.issues());
    let pushes = a.w.net.station_spread(ms[0]).unwrap();
    assert!(!pushes.is_empty(), "leg A should have internal spread pushes");
    assert!(pushes.iter().all(|p| p.piece == ea), "only leg A spreads, not diverging leg B: {pushes:?}");
}

#[test]
fn width_bounds_strictly_over_5m_to_30m() {
    // Clear platform width = gap - 4 m. Strictly > 5 m (gap > 9 m) and <= 30 m (gap <= 34 m).
    for (gap_m, expect_island) in [(9.0, false), (9.1, true), (34.0, true), (34.1, false)] {
        let (mut a, ea, eb, k) = parallel_tracks(1, 1, gap_m, TrackKind::Regular);
        let x = 500.0 * k;
        assert_eq!(a.add_station_as(3, ea, x, 0.0, 100, "A".into(), TEMPLATE_SINGLE, 1, x, 3.0 * k), 0, "{}", a.issues());
        let first = anchors(&a)[0];
        let pick = a.station_pick(eb, x, gap_m * k, 100, TEMPLATE_SINGLE, 1, x, (gap_m - 3.0) * k);
        assert_eq!(pick[0], if expect_island { first as f64 } else { -1.0 }, "gap {gap_m} m pick joined");
        assert_eq!(pick[2], if expect_island { 1.0 } else { 0.0 }, "gap {gap_m} m pick island flag");
        assert_eq!(
            a.add_station_as(3, eb, x, gap_m * k, 100, "B".into(), TEMPLATE_SINGLE, 1, x, (gap_m - 3.0) * k),
            0,
            "{}",
            a.issues()
        );
        let ms = anchors(&a);
        assert_eq!(ms.len(), 2);
        if expect_island {
            assert_eq!(a.w.net.station_of(ms[0]), a.w.net.station_of(ms[1]), "gap {gap_m} m should auto-join");
            assert_eq!(a.station_islands().len(), 9, "gap {gap_m} m should form island");
            assert!(a.w.net.station_spread(ms[0]).unwrap().is_empty(), "joined island never shifts tracks");
        } else {
            assert_ne!(a.w.net.station_of(ms[0]), a.w.net.station_of(ms[1]), "gap {gap_m} m must not auto-join");
            // Even if manually joined, NO island where clear width <= 5 m or > 30 m
            assert_eq!(a.join_station(ms[1], ms[0]), 0, "{}", a.issues());
            assert!(a.station_islands().is_empty(), "gap {gap_m} m must NOT form island");
        }
    }
}

#[test]
fn offset_overhang_stretch_and_min_length() {
    // Rail (60 m min): two 100 m platforms 12 m apart (width 8 m), offset by 40 m -> 60 m overlap
    let (mut a, ea, eb, k) = parallel_tracks(1, 1, 12.0, TrackKind::Regular);
    assert_eq!(a.add_station_as(3, ea, 500.0 * k, 0.0, 100, "A".into(), TEMPLATE_SINGLE, 1, 500.0 * k, 3.0 * k), 0);
    assert_eq!(a.add_station_as(3, eb, 540.0 * k, 12.0 * k, 100, "B".into(), TEMPLATE_SINGLE, 1, 540.0 * k, 9.0 * k), 0);
    let isl = a.station_islands();
    assert_eq!(isl.len(), 9, "60 m overlap qualifies");
    assert!((isl[5] - 0.4).abs() < 0.02 && (isl[6] - 1.0).abs() < 0.02, "A stretch 0.4..1.0: {:?}", &isl[5..9]);
    assert!((isl[7] - 0.0).abs() < 0.02 && (isl[8] - 0.6).abs() < 0.02, "B stretch 0.0..0.6: {:?}", &isl[5..9]);

    // Offset by 42 m -> 58 m overlap (< 60 m rail min) -> no island
    let (mut a2, ea2, eb2, k2) = parallel_tracks(1, 1, 12.0, TrackKind::Regular);
    assert_eq!(a2.add_station_as(3, ea2, 500.0 * k2, 0.0, 100, "A".into(), TEMPLATE_SINGLE, 1, 500.0 * k2, 3.0 * k2), 0);
    assert_eq!(a2.add_station_as(3, eb2, 542.0 * k2, 12.0 * k2, 100, "B".into(), TEMPLATE_SINGLE, 1, 542.0 * k2, 9.0 * k2), 0);
    let ms2 = anchors(&a2);
    assert_ne!(a2.w.net.station_of(ms2[0]), a2.w.net.station_of(ms2[1]), "58 m overlap must not auto-join");
    assert_eq!(a2.join_station(ms2[1], ms2[0]), 0);
    assert!(a2.station_islands().is_empty(), "58 m overlap < 60 m rail min");

    // Tram (20 m min): two 40 m platforms offset by 20 m -> 20 m overlap qualifies; offset by 22 m (18 m) -> refused
    let (mut t, te0, te1, kt) = parallel_tracks(1, 1, 12.0, TrackKind::Tram);
    assert_eq!(t.add_station_as(3, te0, 500.0 * kt, 0.0, 40, "T1".into(), TEMPLATE_SINGLE, 1, 500.0 * kt, 3.0 * kt), 0, "{}", t.issues());
    assert_eq!(t.add_station_as(3, te1, 520.0 * kt, 12.0 * kt, 40, "T2".into(), TEMPLATE_SINGLE, 1, 520.0 * kt, 9.0 * kt), 0, "{}", t.issues());
    let t_isl = t.station_islands();
    assert_eq!(t_isl.len(), 9, "20 m tram overlap qualifies");
    assert!((t_isl[5] - 0.5).abs() < 0.03 && (t_isl[6] - 1.0).abs() < 0.03, "tram A stretch 0.5..1.0: {:?}", &t_isl[5..9]);

    let (mut t2, te20, te21, kt2) = parallel_tracks(1, 1, 12.0, TrackKind::Tram);
    assert_eq!(t2.add_station_as(3, te20, 500.0 * kt2, 0.0, 40, "T1".into(), TEMPLATE_SINGLE, 1, 500.0 * kt2, 3.0 * kt2), 0);
    assert_eq!(t2.add_station_as(3, te21, 522.0 * kt2, 12.0 * kt2, 40, "T2".into(), TEMPLATE_SINGLE, 1, 522.0 * kt2, 9.0 * kt2), 0);
    assert!(t2.station_islands().is_empty(), "18 m tram overlap < 20 m tram min");
}

#[test]
fn diverging_ends_clipped_to_qualifying_stretch() {
    // 10 deg divergence: 200 m platforms centred at x = 130 m (30..230 m).
    // Narrow end (< 9 m) is clipped at x ~ 51.8 m (a0 ~ 0.11); wide end (> 34 m) is clipped at x ~ 195.8 m (a1 ~ 0.83).
    // Qualifying stretch ~ 144 m >= 60 m; both ends remain side-platform overhangs.
    let angle = 10.0f64.to_radians();
    let (mut a, ea, eb, k) = y_legs(1, 1, angle, 0.0, false);
    assert_eq!(a.add_station_as(3, ea, 130.0 * k, 0.0, 200, "A".into(), TEMPLATE_SINGLE, 1, 130.0 * k, 3.0 * k), 0, "{}", a.issues());
    let bx = 130.0 * k * angle.cos();
    let by = 130.0 * k * angle.sin();
    assert_eq!(
        a.add_station_as(3, eb, bx, by, 200, "B".into(), TEMPLATE_SINGLE, 1, bx + 3.0 * k * angle.sin(), by - 3.0 * k * angle.cos()),
        0,
        "{}",
        a.issues()
    );
    let isl = a.station_islands();
    assert_eq!(isl.len(), 9, "middle stretch qualifies");
    assert!(isl[5] > 0.08 && isl[5] < 0.16, "narrow tip clipped: a0 = {}", isl[5]);
    assert!(isl[6] > 0.78 && isl[6] < 0.88, "wide end clipped: a1 = {}", isl[6]);
}

#[test]
fn track_between_refused_unless_different_level() {
    // Two facing tracks 20 m apart (width 16 m), with a third track at y = 10 m between them
    let (mut a, ea, eb, k) = parallel_tracks(1, 1, 20.0, TrackKind::Regular);
    let len = 2000.0 * k;
    let mid_same = [0.0, 0.0, 0.0, 10.0 * k, 0.0, 0.0, 0.0, len, 10.0 * k, 0.0];
    assert_eq!(a.add_route(&mid_same, &[], 1, false), 0, "{}", a.issues());
    let x = 500.0 * k;
    assert_eq!(a.add_station_as(3, ea, x, 0.0, 100, "A".into(), TEMPLATE_SINGLE, 1, x, 3.0 * k), 0);
    assert_eq!(a.add_station_as(3, eb, x, 20.0 * k, 100, "B".into(), TEMPLATE_SINGLE, 1, x, 17.0 * k), 0);
    let ms = anchors(&a);
    assert_ne!(a.w.net.station_of(ms[0]), a.w.net.station_of(ms[1]), "track between prevents auto-join");
    assert_eq!(a.join_station(ms[1], ms[0]), 0);
    assert!(a.station_islands().is_empty(), "same-level track between blocks island");

    // Same setup but middle track elevated at level +1 (height diff > 2 m): island allowed!
    let (mut b, bea, beb, kb) = parallel_tracks(1, 1, 20.0, TrackKind::Regular);
    let mid_high = [0.0, 0.0, 0.0, 10.0 * kb, 1.0, 0.0, 0.0, 2000.0 * kb, 10.0 * kb, 1.0];
    assert_eq!(b.add_route(&mid_high, &[], 1, false), 0, "{}", b.issues());
    let xb = 500.0 * kb;
    assert_eq!(b.add_station_as(3, bea, xb, 0.0, 100, "A".into(), TEMPLATE_SINGLE, 1, xb, 3.0 * kb), 0);
    assert_eq!(b.add_station_as(3, beb, xb, 20.0 * kb, 100, "B".into(), TEMPLATE_SINGLE, 1, xb, 17.0 * kb), 0);
    assert_eq!(b.station_islands().len(), 9, "elevated track between (> 2 m) does not block island");
}

#[test]
fn different_family_height_and_heading_refused() {
    // Different track family: rail vs tram 12 m apart
    let mut a = TrackApi::new(-73.985, 40.758, true);
    a.set_cash(1e9);
    a.set_route_tangent(true);
    let k = a.w.net.k_at(0.0);
    let len = 2000.0 * k;
    a.set_route_kind(TrackKind::Regular as u8);
    assert_eq!(a.add_route(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, len, 0.0, 0.0], &[], 1, false), 0);
    a.set_route_kind(TrackKind::Tram as u8);
    assert_eq!(a.add_route(&[0.0, 0.0, 0.0, 12.0 * k, 0.0, 0.0, 0.0, len, 12.0 * k, 0.0], &[], 1, false), 0);
    let live: Vec<u32> = (0..a.w.net.edge_count() as u32).filter(|&e| a.w.net.edge_ok(e)).collect();
    assert_eq!(a.add_station_as(3, live[0], 500.0 * k, 0.0, 80, "M".into(), TEMPLATE_SINGLE, 1, 500.0 * k, 3.0 * k), 0);
    assert_eq!(a.add_station_as(3, live[1], 500.0 * k, 12.0 * k, 80, "T".into(), TEMPLATE_SINGLE, 1, 500.0 * k, 9.0 * k), 0);
    let ms = anchors(&a);
    assert_ne!(a.w.net.station_of(ms[0]), a.w.net.station_of(ms[1]));
    assert_eq!(a.join_station(ms[1], ms[0]), 0);
    assert!(a.station_islands().is_empty(), "rail + tram cannot form island");

    // Different height (> 2 m): level 0 vs level 1
    let mut h = TrackApi::new(-73.985, 40.758, true);
    h.set_cash(1e9);
    h.set_route_tangent(true);
    let kh = h.w.net.k_at(0.0);
    assert_eq!(h.add_route(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2000.0 * kh, 0.0, 0.0], &[], 1, false), 0);
    assert_eq!(h.add_route(&[0.0, 0.0, 0.0, 12.0 * kh, 1.0, 0.0, 0.0, 2000.0 * kh, 12.0 * kh, 1.0], &[], 1, false), 0);
    let hl: Vec<u32> = (0..h.w.net.edge_count() as u32).filter(|&e| h.w.net.edge_ok(e)).collect();
    assert_eq!(h.add_station_as(3, hl[0], 500.0 * kh, 0.0, 100, "L0".into(), TEMPLATE_SINGLE, 1, 500.0 * kh, 3.0 * kh), 0);
    assert_eq!(h.add_station_as(3, hl[1], 500.0 * kh, 12.0 * kh, 100, "L1".into(), TEMPLATE_SINGLE, 1, 500.0 * kh, 9.0 * kh), 0);
    let hms = anchors(&h);
    assert_eq!(h.join_station(hms[1], hms[0]), 0);
    assert!(h.station_islands().is_empty(), "> 2 m height diff cannot form island");
}

#[test]
fn auto_join_side_and_single_and_facing_away_stays_separate() {
    // Double-track Side facing Double-track Side (centres 16 m apart -> inner track gap 12 m, width 8 m)
    let (mut a, ea, eb, k) = parallel_tracks(2, 2, 16.0, TrackKind::Regular);
    let x = 500.0 * k;
    assert_eq!(a.add_station_as(3, ea, x, 0.0, 100, "Central".into(), TEMPLATE_SIDE, 2, x, 0.0), 0, "{}", a.issues());
    let m0 = anchors(&a)[0];
    // Preview pick reports joined == m0
    let pick = a.station_pick(eb, x, 16.0 * k, 100, TEMPLATE_SIDE, 2, x, 16.0 * k);
    assert_eq!(pick[0], m0 as f64, "station_pick should report facing partner: {pick:?}");
    assert_eq!(a.add_station_as(3, eb, x, 16.0 * k, 100, "Other".into(), TEMPLATE_SIDE, 2, x, 16.0 * k), 0, "{}", a.issues());
    let ms = anchors(&a);
    assert_eq!(ms.len(), 2);
    assert_eq!(a.w.net.station_of(ms[0]), a.w.net.station_of(ms[1]), "auto-joined into Central");
    assert_eq!(a.w.net.station_name(ms[1]), "Central");
    assert_eq!(a.station_islands().len(), 9);
    assert!(a.w.net.station_spread(ms[0]).unwrap().is_empty(), "no track shift on joined island");

    // Single-track Single facing AWAY stays separate
    let (mut b, bea, beb, kb) = parallel_tracks(1, 1, 12.0, TrackKind::Regular);
    let xb = 500.0 * kb;
    assert_eq!(b.add_station_as(3, bea, xb, 0.0, 100, "A".into(), TEMPLATE_SINGLE, 1, xb, 3.0 * kb), 0);
    // Pointer north (+3 m) of eb -> faces LEFT (away from ea)
    assert_eq!(b.add_station_as(3, beb, xb, 12.0 * kb, 100, "B".into(), TEMPLATE_SINGLE, 1, xb, 15.0 * kb), 0);
    let bms = anchors(&b);
    assert_ne!(b.w.net.station_of(bms[0]), b.w.net.station_of(bms[1]), "facing away must not auto-join");
    assert!(b.station_islands().is_empty());
}

#[test]
fn join_station_converts_built_facing_stations_and_long_overhang() {
    // Two built double-track stations placed separately (first constructed before placing second), then joined via join_station
    let (mut a, ea, eb, k) = parallel_tracks(2, 2, 16.0, TrackKind::Regular);
    let x = 500.0 * k;
    assert_eq!(a.add_station_as(3, ea, x, 0.0, 100, "North".into(), TEMPLATE_SIDE, 2, x, 0.0), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert_eq!(a.add_station_as(3, eb, x, 16.0 * k, 100, "South".into(), TEMPLATE_SIDE, 2, x, 16.0 * k), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let ms = anchors(&a);
    assert_eq!(ms.len(), 2);
    assert_ne!(a.w.net.station_of(ms[0]), a.w.net.station_of(ms[1]), "built partner stays separate until joined");
    assert!(a.can_join_island(ms[1], ms[0]), "can_join_island detects facing pair");
    assert_eq!(a.join_station(ms[1], ms[0]), 0, "{}", a.issues());
    assert_eq!(a.w.net.station_of(ms[0]), a.w.net.station_of(ms[1]));
    assert_eq!(a.station_islands().len(), 9, "join_station forms island immediately");

    // Two 400 m platforms overlapping by 60 m -> centres 340 m apart (> WAY_WALK_M 300 m) still joinable as an island
    let (mut c, cea, ceb, kc) = parallel_tracks(2, 2, 16.0, TrackKind::Regular);
    assert_eq!(c.add_station_as(3, cea, 400.0 * kc, 0.0, 400, "LongA".into(), TEMPLATE_SIDE, 2, 400.0 * kc, 0.0), 0);
    assert_eq!(c.construct_all(), 0, "{}", c.issues());
    assert_eq!(c.add_station_as(3, ceb, 740.0 * kc, 16.0 * kc, 400, "LongB".into(), TEMPLATE_SIDE, 2, 740.0 * kc, 16.0 * kc), 0);
    assert_eq!(c.construct_all(), 0, "{}", c.issues());
    let cms = anchors(&c);
    assert!(c.can_join_island(cms[1], cms[0]));
    assert_eq!(c.join_station(cms[1], cms[0]), 0, "{}", c.issues());
    assert_eq!(c.station_islands().len(), 9, "long overhang > 300 m centre distance forms island");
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

#[test]
fn curved_tracks_qualify_and_over_45_deg_refused() {
    // Two concentric curved tracks bending gently north, 14 m apart (10 m platform width)
    let mut a = TrackApi::new(-73.985, 40.758, true);
    a.set_cash(1e9);
    a.set_route_tangent(true);
    let k = a.w.net.k_at(0.0);
    let ends_a = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1200.0 * k, 300.0 * k, 0.0];
    let pis_a = [600.0 * k, 0.0, 0.0];
    assert_eq!(a.add_route(&ends_a, &pis_a, 1, false), 0, "{}", a.issues());
    let ends_b = [0.0, 0.0, 0.0, 14.0 * k, 0.0, 0.0, 0.0, 1200.0 * k, 314.0 * k, 0.0];
    let pis_b = [600.0 * k, 14.0 * k, 0.0];
    assert_eq!(a.add_route(&ends_b, &pis_b, 1, false), 0, "{}", a.issues());
    let live: Vec<u32> = (0..a.w.net.edge_count() as u32).filter(|&e| a.w.net.edge_ok(e)).collect();
    assert_eq!(live.len(), 2);
    let (ea, eb) = (live[0], live[1]);
    let mid_a = a.w.net.edge_len[ea as usize] * 0.5;
    let (ax, ay, ath) = geom::pos_at(a.w.net.edge_pieces(ea), mid_a);
    assert_eq!(
        a.add_station_as(3, ea, ax, ay, 100, "CurveA".into(), TEMPLATE_SINGLE, 1, ax - 3.0 * k * ath.sin(), ay + 3.0 * k * ath.cos()),
        0,
        "{}",
        a.issues()
    );
    let mid_b = a.w.net.edge_len[eb as usize] * 0.5;
    let (bx, by, bth) = geom::pos_at(a.w.net.edge_pieces(eb), mid_b);
    assert_eq!(
        a.add_station_as(3, eb, bx, by, 100, "CurveB".into(), TEMPLATE_SINGLE, 1, bx + 3.0 * k * bth.sin(), by - 3.0 * k * bth.cos()),
        0,
        "{}",
        a.issues()
    );
    let ms = anchors(&a);
    assert_eq!(ms.len(), 2);
    assert_eq!(a.w.net.station_of(ms[0]), a.w.net.station_of(ms[1]), "curved facing stations auto-join");
    assert_eq!(a.station_islands().len(), 9, "curved facing stations form island");

    // Heading > 45 deg (55 deg) refused even where gap is in (9, 34] m
    let (mut b, bea, beb, kb) = y_legs(1, 1, 55.0f64.to_radians(), 12.0, false);
    assert_eq!(b.add_station_as(3, bea, 80.0 * kb, 0.0, 100, "H1".into(), TEMPLATE_SINGLE, 1, 80.0 * kb, 3.0 * kb), 0);
    let (bx2, by2, bth2) = geom::pos_at(b.w.net.edge_pieces(beb), 80.0);
    assert_eq!(
        b.add_station_as(3, beb, bx2, by2, 100, "H2".into(), TEMPLATE_SINGLE, 1, bx2 + 3.0 * kb * bth2.sin(), by2 - 3.0 * kb * bth2.cos()),
        0
    );
    let bms = anchors(&b);
    assert_ne!(b.w.net.station_of(bms[0]), b.w.net.station_of(bms[1]), "> 45 deg must not auto-join");
    assert_eq!(b.join_station(bms[1], bms[0]), 0);
    assert!(b.station_islands().is_empty(), "> 45 deg must not form island");
}

#[test]
fn unfaced_single_tracks_lay_faces_on_auto_join_and_join_station() {
    // Two parallel one-way single tracks 12 m apart (width 8 m): TEMPLATE_SIDE places with face == 0
    let (mut a, ea, eb, k) = parallel_tracks(1, 1, 12.0, TrackKind::Regular);
    assert_eq!(a.set_tracks_way(&[ea], &[0], &[1]), 0, "{}", a.issues());
    assert_eq!(a.set_tracks_way(&[eb], &[0], &[1]), 0, "{}", a.issues());
    let x = 500.0 * k;
    assert_eq!(a.add_station_as(3, ea, x, 0.0, 100, "OneWay".into(), TEMPLATE_SIDE, 2, x, 0.0), 0, "{}", a.issues());
    // Partner initially has face == 0
    let m0 = anchors(&a)[0];
    assert!(anchor_faces(&a, m0).iter().all(|&(_, f)| f == 0), "one-way Side starts unfaced");
    // Placing Side on facing one-way track auto-joins and lays facing faces on both sides
    assert_eq!(a.add_station_as(3, eb, x, 12.0 * k, 100, "Other".into(), TEMPLATE_SIDE, 2, x, 12.0 * k), 0, "{}", a.issues());
    let ms = anchors(&a);
    assert_eq!(ms.len(), 2);
    assert_eq!(a.w.net.station_of(ms[0]), a.w.net.station_of(ms[1]));
    assert!(anchor_faces(&a, ms[0]).iter().any(|&(_, f)| f == FACE_LEFT), "partner laid FACE_LEFT");
    assert!(anchor_faces(&a, ms[1]).iter().any(|&(_, f)| f == FACE_RIGHT), "new station laid FACE_RIGHT");
    assert_eq!(a.station_islands().len(), 9);
}

//! T-3979, T-5166: unified island geometry rule for joined facing side platforms and Y wedges.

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
            Some(PlatformAt::On { piece, face, .. }) => Some((piece, face & FACE_SIDES)),
            _ => None,
        })
        .collect()
}

/// The boxes and island of the last hover, still held after the click, are what the click built.
#[track_caller]
fn hover_matches_built(a: &TrackApi) {
    let placed = a.last_stations();
    let built: Vec<u32> = crate::track::wasm::test_util::preview_boxes_of(a)
        .iter()
        .map(|(piece, _, way)| {
            let m = *placed.iter().find(|&&m| a.w.net.anchor_of(m).is_some_and(|(e, _)| e == *piece)).expect("a box with no station");
            // `[rows, [key, off, first point, points] per row, then x, y, z]`
            let built = a.station_platform_way(m);
            let rows = built.first().map_or(0, |&r| r as usize);
            let tol = |i: usize| if i == 0 || (i <= 4 * rows && (i - 1) % 4 != 1) { 0.0 } else { MM };
            assert_near(way, &built, tol, &format!("box line of station {m}"));
            m
        })
        .collect();
    let islands: Vec<Vec<f64>> = a.station_islands().chunks_exact(9).filter(|r| built.contains(&(r[0] as u32))).map(<[f64]>::to_vec).collect();
    let mut hover = a.preview_island();
    if !hover.is_empty() {
        hover[0] = built[hover[0] as usize] as f64;
        hover[1] = built[hover[1] as usize] as f64;
    }
    // ids, turned and slots, then each side's stretch as fractions of its platform
    let built_rows = islands.concat();
    let tol = |i: usize| {
        let (row, k) = (i - i % 9, i % 9);
        if k < 5 { 0.0 } else { MM / a.w.net.platform_len(built_rows[row + usize::from(k >= 7)] as u32) as f64 }
    };
    assert_near(&hover, &built_rows, tol, "island");
}

/// Positions agree within 1 mm: a built station holds its middle to the mm, as the save does (`Network::set_station`).
const MM: f64 = 1e-3;

/// `got` is `want`, number `i` within `tol(i)` (0: the same).
fn assert_near(got: &[f64], want: &[f64], tol: impl Fn(usize) -> f64, what: &str) {
    assert!(got.len() == want.len() && got.iter().zip(want).enumerate().all(|(i, (x, y))| (x - y).abs() <= tol(i)), "{what}: {got:?} != {want:?}");
}

#[test]
fn island_auto_wedge_in_y_and_undo() {
    use crate::track::wasm::stations::{STATION_PICK_HEADER, STATION_PICK_STRIDE};
    use crate::track::wasm::test_util::hover_is_click;
    // 10 deg divergence: at x = 120 m with 100 m platform (70..170 m), gap ~ 12.2..29.5 m (width 8.2..25.5 m, in (5, 30])
    let angle = 10.0f64.to_radians();
    let (mut a, ea, eb, k) = y_legs(1, 1, angle, 0.0, false);
    let x = 120.0 * k;
    let pick = hover_is_click(&mut a, ea, x, 0.0, 100, TEMPLATE_ISLAND, 2, x, 5.0 * k, "Wedge");
    assert_eq!(pick.len(), STATION_PICK_HEADER + 2 * STATION_PICK_STRIDE, "pick should cover both wedge legs: {pick:?}");
    assert_eq!(pick[1], 2.0);
    hover_matches_built(&a);
    // built island rows name the lower node first, so their match above also checks the hover's `plan.parts` order
    assert!(!a.preview_island().is_empty(), "no island in the hover");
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
    let mut d = a.w.net.station_data(ms[0]).unwrap();
    for PlatformAt::On { face, .. } in d.at.all_mut() {
        *face = crate::track::net::with_face_plan(*face & !FACE_SIDES, *face & FACE_SIDES);
    }
    let undo = a.w.sketch(Op::Station { node: ms[0], data: Some(d) }, false).unwrap();
    assert_eq!(a.station_islands(), isl);
    a.w.unsketch(undo);
    assert_eq!(a.undo(), 0);
    assert!(anchors(&a).is_empty());
    assert!(a.station_islands().is_empty());

    // Two-track legs with the other leg on the left: rows are left-to-right (one contiguous state-1 run).
    let (mut a2, ea2, _eb2, k2) = y_legs(2, 2, angle, 0.0, false);
    let x2 = 150.0 * k2;
    let pick2 = hover_is_click(&mut a2, ea2, x2, 0.0, 100, TEMPLATE_ISLAND, 2, x2, 10.0 * k2, "Wedge2");
    assert_eq!(pick2[1], 4.0);
    hover_matches_built(&a2);
    let states2: Vec<f64> = pick2[STATION_PICK_HEADER..].chunks_exact(STATION_PICK_STRIDE).map(|r| r[5]).collect();
    let offs2: Vec<f64> = pick2[STATION_PICK_HEADER..].chunks_exact(STATION_PICK_STRIDE).map(|r| r[6]).collect();
    assert_eq!(states2, vec![0.0, 1.0, 1.0, 0.0], "left-to-right order keeps picked tracks contiguous: {states2:?}");
    // each leg's offsets are in its own piece's frame
    assert!(offs2.iter().zip([2.0, -2.0, 2.0, -2.0]).all(|(o, w)| (o - w).abs() < 0.2), "leg offsets: {offs2:?}");

    // Y wedge with a station level beside one leg (parallel track outside leg B): hover and click both snap leg B to it,
    // each box stays on its own leg's middle (checked by `hover_is_click`), and leg B's offset row is from leg B.
    let (mut a3, ea3, eb3, k3) = y_legs(1, 1, angle, 0.0, false);
    let len3 = 2000.0 * k3;
    let nx = -angle.sin();
    let ny = angle.cos();
    let off = 6.0 * k3;
    let ends_par = [0.0, 0.0, nx * off, ny * off, 0.0, 0.0, 0.0, len3 * angle.cos() + nx * off, len3 * angle.sin() + ny * off, 0.0];
    assert_eq!(a3.add_route(&ends_par, &[], 1, false), 0, "{}", a3.issues());
    let ep3 = a3.route_pieces[0];
    let sx = 128.0 * k3 * angle.cos() + nx * off;
    let sy = 128.0 * k3 * angle.sin() + ny * off;
    assert_eq!(a3.add_station_as(3, ep3, sx, sy, 100, "Beside".into(), super::super::super::draw::TEMPLATE_SINGLE, 1, sx + nx * 2.0 * k3, sy + ny * 2.0 * k3), 0, "{}", a3.issues());
    let beside_m = a3.last_stations()[0];
    let beside_before = a3.w.net.station_data(beside_m);
    let x3 = 120.0 * k3;
    let pick3 = hover_is_click(&mut a3, ea3, x3, 0.0, 100, TEMPLATE_ISLAND, 2, x3, 5.0 * k3, "WedgeBeside");
    assert_eq!(pick3[0], beside_m as f64, "hover joins station beside leg B: {pick3:?}");
    let on_a = a3.last_stations().into_iter().find(|&m| a3.w.net.anchor_of(m).is_some_and(|(e, _)| e == ea3)).expect("anchor on leg A");
    let on_b = a3.last_stations().into_iter().find(|&m| a3.w.net.anchor_of(m).is_some_and(|(e, _)| e == eb3)).expect("anchor on leg B");
    assert_eq!(a3.w.net.station_of(on_a), a3.w.net.station_of(beside_m));
    assert_eq!(a3.w.net.station_of(on_b), a3.w.net.station_of(beside_m));
    assert_eq!(a3.w.net.station_name(on_a), "Beside");
    assert_eq!(a3.w.net.station_name(on_b), "Beside");
    hover_matches_built(&a3);
    assert_eq!(crate::track::wasm::test_util::preview_boxes_of(&a3).len(), 2);
    assert_eq!(a3.preview_island().len(), 9, "hover draws island: {:?}", a3.preview_island());
    assert_eq!(a3.station_islands().len(), 9, "map draws island: {:?}", a3.station_islands());
    let got_b_off = pick3[STATION_PICK_HEADER + 6];
    assert!(got_b_off.abs() < 0.2, "snapped leg B offset from its own middle: {got_b_off}");
    assert_eq!(a3.undo(), 0);
    assert_eq!(anchors(&a3), vec![beside_m]);
    assert_eq!(a3.w.net.station_data(beside_m), beside_before);

    // Y wedge where the hovered leg is an 80 m end piece joined to a longer piece (200 m platform slides across the joint):
    // both legs stay highlighted on hover and match the click.
    let mut a4 = TrackApi::new(-73.985, 40.758, true);
    a4.set_cash(1e9);
    a4.set_route_tangent(true);
    let k4 = a4.w.net.k_at(0.0);
    let stub = 80.0 * k4;
    let total = 2000.0 * k4;
    assert_eq!(a4.add_route(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, stub, 0.0, 0.0], &[], 1, false), 0, "{}", a4.issues());
    let ea4_stub = a4.route_pieces[0];
    let joint = a4.route_end();
    assert_eq!(a4.add_route(&[1.0, joint as f64, stub, 0.0, 0.0, 0.0, 0.0, total, 0.0, 0.0], &[], 1, false), 0, "{}", a4.issues());
    let ea4_main = a4.route_pieces[0];
    let ang4 = 5.0f64.to_radians();
    let y0_4 = 10.0 * k4;
    assert_eq!(a4.add_route(&[0.0, 0.0, 0.0, y0_4, 0.0, 0.0, 0.0, total * ang4.cos(), y0_4 + total * ang4.sin(), 0.0], &[], 1, false), 0, "{}", a4.issues());
    let pick4 = hover_is_click(&mut a4, ea4_stub, 65.0 * k4, 0.0, 200, TEMPLATE_ISLAND, 2, 65.0 * k4, 5.0 * k4, "WedgeHop");
    assert_eq!(pick4[1], 2.0, "both legs present after hop: {pick4:?}");
    hover_matches_built(&a4);
    let states4: Vec<f64> = pick4[STATION_PICK_HEADER..].chunks_exact(STATION_PICK_STRIDE).map(|r| r[5]).collect();
    assert_eq!(states4, vec![1.0, 1.0], "both legs highlighted after hop: {states4:?}");
    assert!(a4.last_stations().iter().any(|&m| a4.w.net.anchor_of(m).is_some_and(|(e, _)| e == ea4_main)), "hovered leg slid onto main piece");

    // T-7900: a 60 m platform on singles 6.6 deg apart that never join, leg B `gap` m left of leg A at the click, with
    // the pointer on leg A or 5 m to its outer side (its right).
    let angle = 6.6f64.to_radians();
    let at = |gap: f64| (gap / angle.cos() - 5.0) / angle.tan();
    for py in [0.0, -5.0] {
        let (mut a, ea, _eb, k) = y_legs(1, 1, angle, 5.0, false);
        let x = at(17.0) * k;
        hover_is_click(&mut a, ea, x, 0.0, 60, TEMPLATE_ISLAND, 2, x, py * k, "Angle");
        hover_matches_built(&a);
        assert_eq!(a.station_islands().len(), 9, "pointer at {py}");
    }
    for (gap, kind) in [(45.0, "IslandTooFar"), (80.0, "IslandHere")] {
        let (mut a, ea, _eb, k) = y_legs(1, 1, angle, 5.0, false);
        let x = at(gap) * k;
        let pick = a.preview_station_pick(ea, x, 0.0, 60, TEMPLATE_ISLAND, 2, x, 0.0);
        assert_ne!(pick.first().copied(), Some(1.0), "{gap} m apart places");
        assert_eq!(a.issue_kinds(), kind, "{gap} m apart");
    }

    // A double on a 250 m curve with a single 20 m inside it, hovered with a 200 m platform 5 m from the start: the
    // platform slides about 100 m on, but the pointer is read where it is, so on the rails it takes no other track and
    // 10 m inside them it takes the single.
    for (inward, islands) in [(0.0, 0), (10.0, 9)] {
        let mut a = TrackApi::new(-73.985, 40.758, true);
        a.set_cash(1e9);
        a.set_route_tangent(true);
        let k = a.w.net.k_at(0.0);
        for (r, y0, tracks) in [(250.0 * k, 0.0, 2), (230.0 * k, 20.0 * k, 1)] {
            let ends = [0.0, 0.0, 0.0, y0, 0.0, 0.0, 0.0, r, y0 + r, 0.0];
            assert_eq!(a.add_route(&ends, &[r, y0, r, 0.0], tracks, false), 0, "{}", a.issues());
        }
        let ea = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e) && a.w.net.edge_recs[e as usize].n() == 2).unwrap();
        let (t, r) = (5.0 / 250.0_f64, (250.0 - inward) * k);
        let (x, y) = (r * t.sin(), 250.0 * k - r * t.cos());
        assert_eq!(a.add_station_as(3, ea, x, y, 200, "Curve".into(), TEMPLATE_ISLAND, 2, x, y), 0, "{}", a.issues());
        assert_eq!(a.station_islands().len(), islands, "pointer {inward} m inside the rails");
    }

    // T-8041: two double Y legs with single tracks beside their outer sides and stations level with the click:
    // (1) both planned -> each leg joins its own, no island;
    // (2) leg B built, leg A planned -> both join leg A's, one island, leg A keeps its name, built untouched;
    // (3) leg B built, none beside leg A -> both form one new planned station named after B, one island, built untouched.
    let angle = 10.0f64.to_radians();
    for (has_a, b_built) in [(true, false), (true, true), (false, true)] {
        let (mut a, ea, eb, k) = y_legs(2, 2, angle, 0.0, false);
        let len = 2000.0 * k;
        let (nx, ny) = (-angle.sin(), angle.cos());
        let off = 8.0 * k;
        let ends_pb = [0.0, 0.0, nx * off, ny * off, 0.0, 0.0, 0.0, len * angle.cos() + nx * off, len * angle.sin() + ny * off, 0.0];
        assert_eq!(a.add_route(&ends_pb, &[], 1, false), 0, "{}", a.issues());
        let ep_b = a.route_pieces[0];
        let s_b = 152.0 * k;
        let (bx, by) = (s_b * angle.cos() + nx * off, s_b * angle.sin() + ny * off);
        assert_eq!(a.add_station_as(3, ep_b, bx, by, 100, "BesideB".into(), super::super::super::draw::TEMPLATE_SINGLE, 1, bx + nx * 2.0 * k, by + ny * 2.0 * k), 0, "{}", a.issues());
        let st_b = a.last_stations()[0];
        if b_built {
            assert_eq!(a.construct(&[ep_b], &[st_b]), 0, "{}", a.issues());
        }
        let b_before = a.w.net.station_data(st_b);
        let st_a = if has_a {
            let ends_pa = [0.0, 0.0, 0.0, -off, 0.0, 0.0, 0.0, len, -off, 0.0];
            assert_eq!(a.add_route(&ends_pa, &[], 1, false), 0, "{}", a.issues());
            let ep_a = a.route_pieces[0];
            let ax = 150.0 * k;
            assert_eq!(a.add_station_as(3, ep_a, ax, -off, 100, "BesideA".into(), super::super::super::draw::TEMPLATE_SINGLE, 1, ax, -off - 2.0 * k), 0, "{}", a.issues());
            Some(a.last_stations()[0])
        } else {
            None
        };
        let x = 150.0 * k;
        assert_eq!(a.beside_level(eb, 152.0, 100).map(|(m, _)| m), Some(st_b), "leg B level with st_b");
        if let Some(sa) = st_a {
            assert_eq!(a.beside_level(ea, 150.0, 100).map(|(m, _)| m), Some(sa), "leg A level with st_a");
        }
        hover_is_click(&mut a, ea, x, 0.0, 100, TEMPLATE_ISLAND, 2, x, 10.0 * k, "WedgeClick");
        hover_matches_built(&a);
        let on_a = a.last_stations().into_iter().find(|&m| a.w.net.anchor_of(m).is_some_and(|(e, _)| e == ea)).expect("anchor on leg A");
        let on_b = a.last_stations().into_iter().find(|&m| a.w.net.anchor_of(m).is_some_and(|(e, _)| e == eb)).expect("anchor on leg B");
        match (st_a, b_built) {
            (Some(sa), false) => {
                assert_eq!(a.w.net.station_of(on_a), a.w.net.station_of(sa));
                assert_eq!(a.w.net.station_of(on_b), a.w.net.station_of(st_b));
                assert_ne!(a.w.net.station_of(on_a), a.w.net.station_of(on_b));
                assert!(a.preview_island().is_empty() && a.station_islands().is_empty());
            }
            (Some(sa), true) => {
                assert_eq!(a.w.net.station_of(on_a), a.w.net.station_of(sa));
                assert_eq!(a.w.net.station_of(on_b), a.w.net.station_of(sa));
                assert_eq!(a.w.net.station_name(sa), "BesideA");
                assert_eq!(a.preview_island().len(), 9);
                assert_eq!(a.station_islands().len(), 9);
                assert_eq!(a.w.net.station_data(st_b), b_before);
            }
            (None, true) => {
                assert_eq!(a.w.net.station_of(on_a), a.w.net.station_of(on_b));
                assert_ne!(a.w.net.station_of(on_a), a.w.net.station_of(st_b));
                assert_eq!(a.w.net.station_name(on_a), "BesideB");
                assert_eq!(a.preview_island().len(), 9);
                assert_eq!(a.station_islands().len(), 9);
                assert_eq!(a.w.net.station_data(st_b), b_before);
            }
            (None, false) => unreachable!(),
        }
    }

    // T-8041: three parallel single tracks with planned T on track 1 and built B on track 3 nearer along-track to the
    // click: clicking over tracks 1 and 2 joins track 2 to T, keeps T's name, and leaves B untouched.
    let mut a5 = TrackApi::new(-73.985, 40.758, true);
    a5.set_cash(1e9);
    a5.set_route_tangent(true);
    let k5 = a5.w.net.k_at(0.0);
    let len5 = 2000.0 * k5;
    assert_eq!(a5.add_route(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, len5, 0.0, 0.0], &[], 1, false), 0, "{}", a5.issues());
    let e1 = a5.route_pieces[0];
    assert_eq!(a5.add_route(&[0.0, 0.0, 0.0, -12.0 * k5, 0.0, 0.0, 0.0, len5, -12.0 * k5, 0.0], &[], 1, false), 0, "{}", a5.issues());
    let e3 = a5.route_pieces[0];
    assert_eq!(a5.add_station_as(3, e1, 505.0 * k5, 0.0, 100, "PlannedT".into(), super::super::super::draw::TEMPLATE_SINGLE, 1, 505.0 * k5, 2.0 * k5), 0, "{}", a5.issues());
    let st_t = a5.last_stations()[0];
    assert_eq!(a5.add_station_as(3, e3, 500.0 * k5, -12.0 * k5, 100, "BuiltB".into(), super::super::super::draw::TEMPLATE_SINGLE, 1, 500.0 * k5, -14.0 * k5), 0, "{}", a5.issues());
    let st_b = a5.last_stations()[0];
    assert_eq!(a5.construct(&[e3], &[st_b]), 0, "{}", a5.issues());
    assert_eq!(a5.add_route(&[0.0, 0.0, 0.0, -6.0 * k5, 0.0, 0.0, 0.0, len5, -6.0 * k5, 0.0], &[], 1, false), 0, "{}", a5.issues());
    let e2 = a5.route_pieces[0];
    let b_before = a5.w.net.station_data(st_b);
    assert_eq!(a5.beside_level(e2, 500.0, 100).map(|(m, _)| m), Some(st_b), "track 2 sees built B as nearer beside");
    hover_is_click(&mut a5, e2, 500.0 * k5, -6.0 * k5, 100, TEMPLATE_ISLAND, 2, 500.0 * k5, -3.0 * k5, "Click");
    let on_2 = a5.last_stations().into_iter().find(|&m| a5.w.net.anchor_of(m).is_some_and(|(e, _)| e == e2)).expect("anchor on track 2");
    assert_eq!(a5.w.net.station_of(on_2), a5.w.net.station_of(st_t));
    assert_eq!(a5.w.net.station_name(st_t), "PlannedT");
    assert_eq!(a5.w.net.station_data(st_b), b_before);
}

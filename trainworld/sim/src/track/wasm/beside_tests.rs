use super::*;
use crate::track::wasm::test_util::live;
use std::f64::consts::FRAC_1_SQRT_2;

/// The first vertex of preview `pv` (`preview_route`).
fn first(pv: &[f64]) -> (f64, f64) {
    (pv[5], pv[6])
}

/// T-5437: a start clicked beside double track stays where the sim put it on the line, level with the click and on its
/// side, wherever the end goes: ahead or behind, near or far, across the track; at every track spacing the start and
/// end lie on the one line `beside_gap` sets.
#[test]
fn beside_start_stays_put() {
    for pitch in [4.0, 5.0, 6.0] {
        let mut a = TrackApi::new(-73.985, 40.758, true);
        a.set_route_tangent(true);
        a.set_track_spacing(pitch);
        assert_eq!(a.add_route(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 4000.0, 0.0, 0.0], &[], 2, false), 0, "{}", a.issues());
        let e = live(&a)[0];
        let gap = a.beside_gap(e, e, 0.0, 2);
        let mut at = None;
        for end in [(3000.0, 20.0), (3000.0, -20.0), (1500.0, 5.0), (1504.0, 30.0), (700.0, 14.0), (100.0, 25.0)] {
            a.set_route_beside(e, e);
            let pv = a.preview_route(&[0.0, 0.0, 800.0, 10.0, 0.0, 0.0, 0.0, end.0, end.1, 0.0], &[], 2, false);
            assert_eq!(pv[0], 1.0, "pitch {pitch}, end {end:?}: {}", a.issues());
            let s = first(&pv);
            assert!((s.0 - 800.0).abs() < 0.01 && (s.1 - gap).abs() < 0.01, "pitch {pitch}, end {end:?}: start at {s:?}, the line {gap} m out");
            assert!(at.is_none_or(|p| p == s), "pitch {pitch}, end {end:?}: start moved from {at:?} to {s:?}");
            at = Some(s);
            let nv = pv[3] as usize;
            let last = pv[5 + (nv - 1) * 4 + 1];
            assert!((last - gap).abs() < 0.01, "pitch {pitch}, end {end:?}: end {last} m out, the line {gap}");
        }
        // the end away from the track (not beside it): the start stays on the line all the same
        a.set_route_beside(e, u32::MAX);
        let pv = a.preview_route(&[0.0, 0.0, 800.0, 10.0, 0.0, 0.0, 0.0, 1500.0, 400.0, 0.0], &[], 2, false);
        assert_eq!(pv[0], 1.0, "pitch {pitch}: {}", a.issues());
        assert_eq!(Some(first(&pv)), at, "pitch {pitch}: the start with the end off the track");
        // pitch between nearest tracks, each double's outer track half a pitch from its middle
        assert!((gap - 2.0 * pitch).abs() < 1e-9, "pitch {pitch}: {gap} m");
    }
    // Single beside single at 4 m spacing sits 4 m centre to centre.
    let mut s = TrackApi::new(-73.985, 40.758, true);
    s.set_route_tangent(true);
    s.set_track_spacing(4.0);
    assert_eq!(s.add_route(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 4000.0, 0.0, 0.0], &[], 1, false), 0, "{}", s.issues());
    let e = live(&s)[0];
    assert!((s.beside_gap(e, e, 0.0, 1) - 4.0).abs() < 1e-9);
    s.set_route_beside(e, e);
    let pv = s.preview_route(&[0.0, 0.0, 800.0, 10.0, 0.0, 0.0, 0.0, 3000.0, 10.0, 0.0], &[], 1, false);
    assert_eq!(pv[0], 1.0, "single beside single: {}", s.issues());
    assert!((first(&pv).1 - 4.0).abs() < 0.01, "single beside single at {:?}", first(&pv));

    // T-6906: with a passing track on one side of a station, each side is measured from its own outermost track, and
    // only along the stretch beside; whichever way the track was drawn
    for (x0, x1) in [(0.0, 6000.0), (6000.0, 0.0)] {
        let mut a = TrackApi::new(-73.985, 40.758, true);
        a.set_route_tangent(true);
        a.set_track_spacing(4.0);
        assert_eq!(a.add_route(&[0.0, 0.0, x0, 0.0, 0.0, 0.0, 0.0, x1, 0.0, 0.0], &[], 2, false), 0, "{}", a.issues());
        let e = live(&a)[0];
        assert_eq!(a.add_station(2, e, 1000.0, 0.0, 200, "Mid".into()), 0, "{}", a.issues());
        let m = a.last_stations()[0];
        assert_eq!(a.add_passing_tracks(&[m]), 0, "{}", a.issues());
        // passing tracks lie both sides: take off the one on the -y side
        let at = |a: &TrackApi, x: f64| super::test_util::scenes::piece_near(a, x, 0.0);
        let st = at(&a, 1000.0);
        let low = (0..4).find(|&s| a.w.net.track_pos_at(st, a.w.net.edge_recs[st as usize].recs()[s].key, a.w.net.project(st, 1000.0, 0.0).0).1 < -5.0);
        assert_eq!(a.delete_station_track(&[st], &[low.expect("a track 6 m out") as u8], &[], m), 0, "{}", a.issues());
        let (st, far) = (at(&a, 1000.0), at(&a, 4000.0));
        assert!(st != far && a.w.net.edge_recs[st as usize].n() == 3 && a.w.net.edge_recs[far as usize].n() == 2, "{:?}", live(&a).iter().map(|&p| (p, a.w.net.node_x[a.w.net.edge_a[p as usize] as usize], a.w.net.node_x[a.w.net.edge_b[p as usize] as usize], a.w.net.edge_recs[p as usize].n())).collect::<Vec<_>>());
        for (piece, x, plus, minus) in [(st, 1000.0, 10.0, 6.0), (far, 4000.0, 6.0, 6.0)] {
            for y in [1.0, -1.0] {
                let side = a.start_side_on(piece, &[0.0, 0.0, x, 20.0 * y, 0.0]);
                let want = if y > 0.0 { plus } else { minus };
                let gap = a.beside_gap(piece, piece, side, 1);
                assert!((gap - want).abs() < 1e-6, "drawn from {x0}, at {x}, y side {y}: {gap} m, not {want}");
            }
        }
        // from a node short of the station, the passing track between it and the end's piece counts
        let near = at(&a, 400.0);
        let node = [a.w.net.edge_a[near as usize], a.w.net.edge_b[near as usize]].into_iter().find(|&n| a.w.net.node_x[n as usize] > 1.0 && a.w.net.node_x[n as usize] < 5999.0).unwrap();
        a.set_route_beside(u32::MAX, far);
        let pv = a.preview_route(&[1.0, node as f64, 0.0, 0.0, 0.0, 0.0, 0.0, 4000.0, 20.0, 0.0], &[], 1, false);
        assert_eq!(pv[0], 1.0, "{}", a.issues());
        let end = pv[5 + (pv[3] as usize - 1) * 4 + 1];
        // a start on the middle line takes the side the end is dragged to
        a.set_route_beside(st, st);
        let pv = a.preview_route(&[0.0, 0.0, 1000.0, 0.0, 0.0, 0.0, 0.0, 1060.0, -20.0, 0.0], &[], 1, false);
        assert_eq!(pv[0], 1.0, "{}", a.issues());
        let start = first(&pv).1;
        assert!((end - 10.0).abs() < 0.01 && (start + 6.0).abs() < 0.01, "drawn from {x0}: from a node the end is {end} m out (10), from the middle line the start {start} (-6)");
        // from track that doesn't connect, the whole run's widest
        assert_eq!(a.add_route(&[0.0, 0.0, 0.0, 2000.0, 0.0, 0.0, 0.0, 6000.0, 2000.0, 0.0], &[], 1, false), 0, "{}", a.issues());
        let apart = super::test_util::scenes::piece_near(&a, 3000.0, 2000.0);
        assert!((a.beside_gap(apart, at(&a, 4000.0), 1.0, 1) - 10.0).abs() < 1e-6);
        // from the joint of a wide and a narrow piece, only the side toward the end's piece counts
        let far = at(&a, 4000.0);
        let joint = [a.w.net.edge_a[far as usize], a.w.net.edge_b[far as usize]].into_iter().find(|&n| a.w.net.node_x[n as usize] > 1.0 && a.w.net.node_x[n as usize] < 5999.0).unwrap();
        a.set_route_beside(u32::MAX, far);
        let pv = a.preview_route(&[1.0, joint as f64, 0.0, 0.0, 0.0, 0.0, 0.0, 4000.0, 20.0, 0.0], &[], 1, false);
        assert_eq!(pv[0], 1.0, "{}", a.issues());
        let end = pv[5 + (pv[3] as usize - 1) * 4 + 1];
        // a placed start stays by its own piece while the end is over track that doesn't connect
        a.set_route_beside(far, apart);
        let pv = a.preview_route(&[0.0, 0.0, 4000.0, 20.0, 0.0, 0.0, 0.0, 3000.0, 2010.0, 0.0], &[], 1, false);
        assert_eq!(pv[0], 1.0, "{}", a.issues());
        let start = first(&pv).1;
        assert!((end - 6.0).abs() < 0.01 && (start - 6.0).abs() < 0.01, "drawn from {x0}: from the joint the end is {end} m out (6), with the end over other track the start {start} (6)");
    }
}

/// The one piece there is, a curve that ramps up and down on it, split by the player's split edit 50 m before the ramp up
/// and at the top, so it is stored as three arcs.
fn split_beside_ramp(a: &mut TrackApi) {
    let [e] = live(a)[..] else { panic!("one piece: {:?}", live(a)) };
    let ramps: Vec<_> = geom::ramp_spans(a.w.net.edge_vert(e)).collect();
    let [(foot, top, _), (down, ..), ..] = ramps[..] else { panic!("up and down: {ramps:?}") };
    // the far one first: `e` stays the near part
    for s in [(top + down) / 2.0, foot - 50.0] {
        let (x, y, _) = geom::pos_at(a.w.net.edge_pieces(e), s);
        assert_eq!(a.add_point(e, x, y), 0, "{}", a.issues());
    }
}

/// T-1895: the pointer level with the middle of a curve: the route ends there on the line, concentric
/// all the way (cut from the polyline of corners, the line used to stop where the curve's corner leg
/// did, and its last curve's set radius had no room).
#[test]
fn beside_ends_inside_a_curve() {
    let mut a = TrackApi::new(-73.985, 40.758, true);
    assert_eq!(a.add_route(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 3000.0, 3000.0, 0.0], &[3000.0, 0.0, 0.0, 0.0], 2, false), 0, "{}", a.issues());
    let local = live(&a);
    let gap = a.beside_gap(local[0], local[0], 0.0, 2);
    // the curve (the auto radius, capped) turns left about its centre; 30 m inside and outside its middle
    let c = (3000.0 - R_CAP, R_CAP);
    let at = |r: f64| (c.0 + r * FRAC_1_SQRT_2, c.1 - r * FRAC_1_SQRT_2);
    for (sx, sy, ptr) in [(300.0, gap, at(R_CAP - 30.0)), (300.0, -gap, at(R_CAP + 30.0))] {
        a.set_route_beside(u32::MAX, local[0]);
        let pv = a.preview_route(&[0.0, 0.0, sx, sy, 0.0, 0.0, 0.0, ptr.0, ptr.1, 0.0], &[], 2, false);
        assert_eq!(pv[0], 1.0, "{}", a.issues());
        let p0 = 5 + pv[3] as usize * 4;
        let worst = pv[p0..].chunks(3).map(|q| (a.w.net.project(local[0], q[0], q[1]).1 - gap).abs()).fold(0.0, f64::max);
        assert!(worst < 0.05, "{worst} m off the spacing");
        let end = pv[p0..].chunks(3).last().unwrap();
        assert!((end[0] - ptr.0).hypot(end[1] - ptr.1) < 30.0, "ends level with the pointer");
    }

    // T-6970: on the inside of a hairpin tighter than the spacing, the offset line folds across
    // the track and `beside_ends` returns `BesideEnds::Folds`, refused as `Geom:RadiusTooSmall`
    // (both on-line and coming-in), even where the plain straight route would not cross the track.
    let mut f = TrackApi::new(-73.985, 40.758, true);
    f.set_route_kind(3);
    assert_eq!(
        f.add_route(
            &[0.0, 0.0, -3000.0, -190.0, 0.0, 0.0, 0.0, -3000.0, 227.0, 0.0],
            &[800.0, 0.0, 19.0, 0.0, 800.0, 37.0, 19.0, 0.0],
            1,
            false,
        ),
        0,
        "hairpin: {}",
        f.issues()
    );
    let hairpin = live(&f)[0];
    f.set_track_spacing(20.0);
    let hg = f.beside_gap(hairpin, hairpin, 0.0, 4);
    assert!((hg - 50.0).abs() < 1e-9, "hairpin gap {hg}");
    for (label, req) in [
        ("on-line fold", [0.0, 0.0, -1000.0, -40.0, 0.0, 0.0, 0.0, -1000.0, 77.0, 0.0]),
        ("coming-in fold", [0.0, 0.0, -2900.0, -20.0, 0.0, 0.0, 0.0, 600.0, 42.0, 0.0]),
    ] {
        let straight = [Pi::new(req[2], req[3], 0.0, Lv::GROUND), Pi::new(req[7], req[8], 0.0, Lv::GROUND)];
        assert!(!beside::route_crosses(&straight, f.w.net.edge_pieces(hairpin), false, 0.0), "{label}: plain route should clear track");
        assert!(matches!(f.beside_ends(&req, f.beside_lie(&req, None, hairpin, 4).unwrap(), 4), beside::BesideEnds::Folds), "{label}: expected BesideEnds::Folds");
        f.set_route_beside(u32::MAX, hairpin);
        let pv = f.preview_route(&req, &[], 4, false);
        assert_eq!(pv[0], 0.0, "{label}: preview should be refused");
        assert_eq!(f.issue_kinds(), "Geom:RadiusTooSmall", "{label}: preview kind");
        f.set_route_beside(u32::MAX, hairpin);
        assert_ne!(f.add_route(&req, &[], 4, false), 0, "{label}: add_route should be refused");
        assert_eq!(f.issue_kinds(), "Geom:RadiusTooSmall", "{label}: add_route kind");
        assert_eq!(live(&f).len(), 1, "{label}: nothing added");
    }

    // Parity: a concentric inside curve under `MIN_RADIUS` (26 - 6 = 20 m < 25 m) gives the same
    // `Geom:RadiusTooSmall` refusal; on the outside at 20 m spacing the line is laid at the gap.
    let mut b = TrackApi::new(-73.985, 40.758, true);
    assert_eq!(
        b.add_route(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 400.0, 400.0, 0.0], &[400.0, 0.0, 26.0, 0.0], 1, false),
        0,
        "{}",
        b.issues()
    );
    let single = live(&b)[0];
    b.set_track_spacing(4.0);
    let g4 = b.beside_gap(single, single, 0.0, 2);
    assert!((g4 - 6.0).abs() < 1e-9, "4 m spacing gap {g4}");
    let tight_req = [0.0, 0.0, 100.0, g4, 0.0, 0.0, 0.0, 400.0 - g4, 300.0, 0.0];
    b.set_route_beside(u32::MAX, single);
    let pv = b.preview_route(&tight_req, &[], 2, false);
    assert_eq!(pv[0], 0.0, "4 m spacing inside should be refused");
    assert_eq!(b.issue_kinds(), "Geom:RadiusTooSmall", "4 m spacing preview");
    b.set_route_beside(u32::MAX, single);
    assert_ne!(b.add_route(&tight_req, &[], 2, false), 0, "4 m spacing add_route should be refused");
    assert_eq!(b.issue_kinds(), "Geom:RadiusTooSmall", "4 m spacing add_route");
    assert_eq!(live(&b).len(), 1, "4 m spacing nothing added");

    b.set_track_spacing(20.0);
    let g = b.beside_gap(single, single, 0.0, 2);
    let out_req = [0.0, 0.0, 100.0, -g, 0.0, 0.0, 0.0, 400.0 + g, 300.0, 0.0];
    b.set_route_beside(u32::MAX, single);
    let pv = b.preview_route(&out_req, &[], 2, false);
    assert_eq!(pv[0], 1.0, "outside at 20 m spacing: {}", b.issues());
    // At custom 20 m spacing the preview emits the double's two rails at `g ± 10 m`.
    let p0 = 5 + pv[3] as usize * 4;
    let worst_rail = pv[p0..]
        .chunks(3)
        .map(|q| {
            let d = b.w.net.project(single, q[0], q[1]).1;
            (d - (g - 10.0)).abs().min((d - (g + 10.0)).abs())
        })
        .fold(0.0, f64::max);
    assert!(worst_rail < 0.05, "outside at 20 m spacing: rail {worst_rail} m off");
    b.set_route_beside(u32::MAX, single);
    assert_eq!(b.add_route(&out_req, &[], 2, false), 0, "outside add_route: {}", b.issues());
    let added = live(&b).into_iter().find(|&e| e != single).unwrap();
    let len = b.w.net.edge_len[added as usize];
    let worst = (0..=20)
        .map(|i| {
            let (x, y, _) = geom::pos_at(b.w.net.edge_pieces(added), len * i as f64 / 20.0);
            (b.w.net.project(single, x, y).1 - g).abs()
        })
        .fold(0.0, f64::max);
    assert!(worst < 0.05, "outside at 20 m spacing: centre line {worst} m off the spacing");

    // T-7828: beside a curve stored as three arcs (one of them ramped), both inside and outside
    // get one corner there with the concentric radius instead of one corner per stored sub-arc.
    let mut c = TrackApi::new(-73.985, 40.758, true);
    c.set_route_ramp(true);
    assert_eq!(c.add_route(&[0.0, 0.0, 1200.0, 800.0, 0.0, 0.0, 0.0, 1750.0, 250.0, 0.0], &[], 1, false), 0, "obstacle: {}", c.issues());
    let obs = live(&c)[0];
    let (obs_a, obs_b) = (c.w.net.edge_a[obs as usize], c.w.net.edge_b[obs as usize]);
    assert_eq!(
        c.add_route(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2000.0, 2000.0, 1.0], &[2000.0, 0.0, 1800.0, 0.0], 2, true),
        0,
        "ramped curve: {}",
        c.issues()
    );
    c.delete_pieces(&[obs], &[obs_a, obs_b]);
    split_beside_ramp(&mut c);
    let mut pcs = live(&c);
    pcs.sort_by(|&u, &v| c.w.net.node_x[c.w.net.edge_a[u as usize] as usize].total_cmp(&c.w.net.node_x[c.w.net.edge_a[v as usize] as usize]));
    let (e_first, e_last) = (pcs[0], *pcs.last().unwrap());
    let scaled_c = c.w.net.frame().scaled();
    let (v_run, run_pcs) = c.beside_run(e_first, e_last, 0.0, scaled_c).unwrap();
    let f_run = geom::fit_shape(&v_run, scaled_c, R_CAP);
    let stored_arcs = f_run.pieces.iter().filter(|p| p.k != 0.0).count();
    let ramped_arcs = run_pcs
        .iter()
        .filter(|&&e| {
            let (na, nb) = (c.w.net.edge_a[e as usize] as usize, c.w.net.edge_b[e as usize] as usize);
            c.w.net.node_level[na] != c.w.net.node_level[nb] && c.w.net.edge_pieces(e).iter().any(|p| p.k != 0.0)
        })
        .count();
    assert!(stored_arcs >= 3 && ramped_arcs >= 1, "expected >= 3 stored arcs with >= 1 ramped, got {stored_arcs} arcs, {ramped_arcs} ramped");
    let gap_c = c.beside_gap(e_first, e_last, 0.0, 2);
    for (label, sign, sy, ex, ey) in [
        ("inside", 1.0, gap_c, 2000.0 - gap_c, 1950.0),
        ("outside", -1.0, -gap_c, 2000.0 + gap_c, 1950.0),
    ] {
        let req = [0.0, 0.0, 50.0, sy, 0.0, 0.0, 0.0, ex, ey, 0.0];
        let beside::BesideEnds::Line(_, pis, _, _, _) = c.beside_ends(&req, c.beside_lie(&req, None, e_last, 2).unwrap(), 2) else {
            panic!("{label}: expected BesideEnds::Line");
        };
        assert_eq!(pis.len() / 4, 1, "{label}: expected 1 corner, got {}", pis.len() / 4);
        let want_r = 1800.0 - sign * gap_c;
        assert!((pis[2] - want_r).abs() < 1.0, "{label}: radius {} m, expected ~{want_r} m", pis[2]);
        c.set_route_beside(e_first, e_last);
        let pv = c.preview_route(&req, &[], 2, false);
        assert_eq!(pv[0], 1.0, "{label}: preview failed: {}", c.issues());
        assert_eq!(pv[3] as usize, 3, "{label}: expected 3 vertices (1 corner), got {}", pv[3]);
    }

    // T-7828 (> 90 deg): a single unjoined 120 deg curve keeps its 1 corner; a split 120 deg curve
    // joined across its stored arcs gets the fewest equal corners of at most 90 deg (2).
    for (label, split, want_corners) in [("unjoined > 90", false, 1usize), ("joined > 90", true, 2usize)] {
        let mut d = TrackApi::new(-73.985, 40.758, true);
        d.set_route_ramp(true);
        let obs = if split {
            assert_eq!(d.add_route(&[0.0, 0.0, 1300.0, 700.0, 0.0, 0.0, 0.0, 1950.0, 300.0, 0.0], &[], 1, false), 0, "{label} obs: {}", d.issues());
            let o = live(&d)[0];
            Some((o, d.w.net.edge_a[o as usize], d.w.net.edge_b[o as usize]))
        } else {
            None
        };
        let end_lv = if split { 1.0 } else { 0.0 };
        assert_eq!(
            d.add_route(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1250.0, 2165.0635, end_lv], &[2500.0, 0.0, 1000.0, 0.0], 2, split),
            0,
            "{label} curve: {}",
            d.issues()
        );
        if let Some((o, na, nb)) = obs {
            d.delete_pieces(&[o], &[na, nb]);
            split_beside_ramp(&mut d);
        }
        let mut pcs = live(&d);
        pcs.sort_by(|&u, &v| d.w.net.node_y[d.w.net.edge_a[u as usize] as usize].total_cmp(&d.w.net.node_y[d.w.net.edge_a[v as usize] as usize]));
        let (e0, e1) = (pcs[0], *pcs.last().unwrap());
        let gap_d = d.beside_gap(e0, e1, 0.0, 2);
        let req = [0.0, 0.0, 100.0, -gap_d, 0.0, 0.0, 0.0, 1250.0 + gap_d * 0.8660254, 2165.0635 + gap_d * 0.5, 0.0];
        let beside::BesideEnds::Line(b_ends, pis, _, _, _) = d.beside_ends(&req, d.beside_lie(&req, None, e1, 2).unwrap(), 2) else {
            panic!("{label}: expected BesideEnds::Line");
        };
        assert_eq!(pis.len() / 4, want_corners, "{label}: expected {want_corners} corner(s), got {}", pis.len() / 4);
        if split {
            let scaled_d = d.w.net.frame().scaled();
            let (v_ref, _) = d.beside_run(e0, e1, 0.0, scaled_d).unwrap();
            let f_ref = geom::fit_shape(&v_ref, scaled_d, R_CAP);
            let ref_arc = f_ref.pieces.iter().find(|p| p.k != 0.0 && p.len > 100.0).unwrap();
            let (rcx, rcy) = ref_arc.center();
            let mut route = vec![Pi::new(b_ends[2], b_ends[3], 0.0, Lv::GROUND)];
            for c in pis.chunks(4) {
                route.push(Pi::new(c[0], c[1], c[2], Lv::GROUND));
            }
            route.push(Pi::new(b_ends[7], b_ends[8], 0.0, Lv::GROUND));
            let f_new = geom::fit_in(&route, scaled_d);
            let arcs: Vec<_> = f_new.pieces.iter().filter(|p| p.k != 0.0).collect();
            assert_eq!(arcs.len(), 2, "{label}: expected 2 fitted arcs, got {}", arcs.len());
            let want_r = 1000.0 + gap_d;
            for (k, arc) in arcs.iter().enumerate() {
                assert!((arc.ground_radius() - want_r).abs() < 1.0, "{label} arc {k}: ground radius {} m, expected ~{want_r} m", arc.ground_radius());
                let (cx, cy) = arc.center();
                assert!((cx - rcx).hypot(cy - rcy) < 0.2, "{label} arc {k}: centre ({cx:.2},{cy:.2}) off ref ({rcx:.2},{rcy:.2})");
            }
        }
    }

    // T-7828: a short reverse arc between two 1,000 m arcs must not distort the joined radius.
    {
        let p0 = geom::Piece { s0: 0.0, len: 10.0, x0: 0.0, y0: 0.0, th0: 0.0, k: 1.0 / 1000.0, plen: 10.0, g: 1.0, rhumb: false, lat0: 0.0 };
        let (x1, y1, th1) = p0.end();
        let p1 = geom::Piece { s0: 10.0, len: 0.1, x0: x1, y0: y1, th0: th1, k: -1.0 / 500.0, plen: 0.1, g: 1.0, rhumb: false, lat0: 0.0 };
        let (x2, y2, th2) = p1.end();
        let p2 = geom::Piece { s0: 10.1, len: 10.0, x0: x2, y0: y2, th0: th2, k: 1.0 / 1000.0, plen: 10.0, g: 1.0, rhumb: false, lat0: 0.0 };
        let mut fit = geom::fit_in(&[Pi::new(0.0, 0.0, 0.0, Lv::GROUND), Pi::new(1.0, 0.0, 0.0, Lv::GROUND)], false);
        fit.pieces = vec![p0, p1, p2];
        fit.len = 20.1;
        let (verts, joined) = beside::cut(&fit, 0.0, 20.1, Lv::GROUND, false, true);
        if joined {
            assert_eq!(verts.len(), 3, "joined should emit 1 corner");
            assert!((verts[1].radius - 1000.0).abs() < 1.0, "joined radius {} m distorted by short reverse arc", verts[1].radius);
        } else {
            assert_eq!(verts.len(), 4, "unjoined should keep 2 corners of 1,000 m");
        }
    }

    // T-7828: a diagonal straight with joints 400 m apart gives no false corner.
    let mut s = TrackApi::new(-73.985, 40.758, true);
    let (ux, uy) = (1500.0 / 1500.0_f64.hypot(1000.0), 1000.0 / 1500.0_f64.hypot(1000.0));
    assert_eq!(s.add_route(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 500.0 * ux, 500.0 * uy, 0.0], &[], 2, false), 0, "diag 1: {}", s.issues());
    let n1 = s.route_end();
    assert_eq!(s.add_route(&[1.0, n1 as f64, 0.0, 0.0, 0.0, 0.0, 0.0, 900.0 * ux, 900.0 * uy, 0.0], &[], 2, false), 0, "diag 2: {}", s.issues());
    let n2 = s.route_end();
    assert_eq!(s.add_route(&[1.0, n2 as f64, 0.0, 0.0, 0.0, 0.0, 0.0, 1500.0, 1000.0, 0.0], &[], 2, false), 0, "diag 3: {}", s.issues());
    let mut pcs = live(&s);
    pcs.sort_by(|&u, &v| s.w.net.node_x[s.w.net.edge_a[u as usize] as usize].total_cmp(&s.w.net.node_x[s.w.net.edge_a[v as usize] as usize]));
    assert_eq!(pcs.len(), 3, "diagonal straight has 3 pieces");
    let (e0, e1) = (pcs[0], *pcs.last().unwrap());
    let gap_s = s.beside_gap(e0, e1, 0.0, 2);
    let req = [0.0, 0.0, 100.0 * ux - uy * gap_s, 100.0 * uy + ux * gap_s, 0.0, 0.0, 0.0, 1400.0 * ux - uy * gap_s, 1400.0 * uy + ux * gap_s, 0.0];
    let beside::BesideEnds::Line(_, pis, _, _, _) = s.beside_ends(&req, s.beside_lie(&req, None, e1, 2).unwrap(), 2) else {
        panic!("diag straight: expected BesideEnds::Line");
    };
    assert!(pis.is_empty(), "diagonal straight with joints 400 m apart should give 0 corners, got {}", pis.len() / 4);
}

/// T-6904: drawing with Snap beside past a branch keeps the start's side and spacing all the way and crosses nothing:
/// (1) north of a station on a gentle arc to the outside of a right-hand curve past a 3-port branch node;
/// (2) north of a trunk splitting at J1 into two parallel doubles (south laid first) rejoining at J2, ending past J2.
#[test]
fn t6904_beside_past_a_branch_keeps_the_start_side() {
    use crate::track::wasm::test_util::{node_near, scenes::{piece_near, TEMPLATE_SIDE}};
    let mut a = TrackApi::new(-73.985, 40.758, true);
    a.set_route_tangent(true);
    // Double track: gentle arc bulging north, then a right-hand curve heading southeast
    assert_eq!(
        a.add_route(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 3000.0, -1000.0, 0.0], &[900.0, 260.0, 0.0, 0.0, 2000.0, 0.0, 0.0, 0.0], 2, false),
        0,
        "main: {}",
        a.issues()
    );
    // 120 m station on the north-bulging arc
    let e_main = piece_near(&a, 900.0, 200.0);
    let (st_s, _) = a.w.net.project(e_main, 900.0, 200.0);
    let (st_x, st_y, _) = geom::pos_at(a.w.net.edge_pieces(e_main), st_s);
    assert_eq!(a.add_station_as(3, e_main, st_x, st_y, 120, "Arc".into(), TEMPLATE_SIDE, 2, st_x, st_y), 0, "station: {}", a.issues());
    // Double branch leaving south between the station and the right-hand curve (laid as y_junction does)
    let e_junc = piece_near(&a, 1500.0, 100.0);
    let (js, _) = a.w.net.project(e_junc, 1500.0, 100.0);
    let (jx, jy, _) = geom::pos_at(a.w.net.edge_pieces(e_junc), js);
    assert_eq!(a.add_route(&[2.0, e_junc as f64, jx, jy, 0.0, 0.0, 0.0, 2200.0, -1400.0, 0.0], &[], 2, false), 0, "branch: {}", a.issues());

    let from = piece_near(&a, st_x, st_y);
    let east = piece_near(&a, 2400.0, -400.0);
    assert_ne!(from, east, "branch splits station piece from east curve");
    assert!(a.beside_run(from, from, 0.0, false).unwrap().1.iter().all(|&e| e != east), "runs are split by the branch node");

    let start = (st_x, st_y + 20.0);
    let (es, _) = a.w.net.project(east, 2200.0, -200.0);
    let (ex, ey, th) = geom::pos_at(a.w.net.edge_pieces(east), es);
    let (nx, ny) = if th.cos() >= 0.0 { (-th.sin(), th.cos()) } else { (th.sin(), -th.cos()) };
    let end = (ex + nx * 20.0, ey + ny * 20.0);
    let req = [0.0, 0.0, start.0, start.1, 0.0, 0.0, 0.0, end.0, end.1, 0.0];

    let start_req = [0.0, 0.0, start.0, start.1, 0.0, 0.0, 0.0, start.0 + 400.0, start.1, 0.0];
    a.set_route_beside(from, u32::MAX);
    let pv_start = a.preview_route(&start_req, &[], 2, false);
    assert_eq!(pv_start[0], 1.0, "start-only: {}", a.issues());
    let start_at = first(&pv_start);

    a.set_route_beside(from, east);
    let pv = a.preview_route(&req, &[], 2, false);
    assert_eq!(pv[0], 1.0, "beside preview: {}", a.issues());
    assert_eq!(first(&pv), start_at, "start moved from start-only preview");

    let scaled = a.w.net.frame().scaled();
    let (v_west, west_run) = a.beside_run(from, from, 0.0, scaled).unwrap();
    let f_west = geom::fit_shape(&v_west, scaled, R_CAP);
    let (v_east, east_run) = a.beside_run(east, east, 0.0, scaled).unwrap();
    let f_east = geom::fit_shape(&v_east, scaled, R_CAP);
    let nv = pv[3] as usize;
    let p0 = 5 + nv * 4;
    let pts: Vec<Pi> = pv[p0..].chunks(3).map(|q| Pi::new(q[0], q[1], 0.0, Lv::of_levels(0.0))).collect();
    let mut strokes: Vec<Vec<Pi>> = vec![vec![pts[0]]];
    for (i, &p) in pts.iter().enumerate().skip(1) {
        if a.preview_speeds.get(i - 1).is_some_and(|&v| v < 0.0) {
            strokes.push(vec![p]);
        } else {
            strokes.last_mut().unwrap().push(p);
        }
    }
    assert_eq!(strokes.len(), 2, "pushed double preview emits two rail strokes");
    for s_pis in &strokes {
        for &e in west_run.iter().chain(&east_run) {
            assert!(!beside::route_crosses(s_pis, a.w.net.edge_pieces(e), scaled, 0.0), "preview crosses piece {e}");
        }
        assert!(!beside::route_crosses(s_pis, &f_west.pieces, scaled, 0.0), "preview crosses west run");
        assert!(!beside::route_crosses(s_pis, &f_east.pieces, scaled, 0.0), "preview crosses east run");
    }

    let gap = a.beside_gap(from, east, 1.0, 2);
    let (arc_s, _) = geom::project(&f_west.pieces, st_x, st_y);
    for (r, s_pis) in strokes.iter().enumerate() {
        let last = s_pis.last().unwrap();
        let outer = geom::project(&f_east.pieces, last.x, last.y).1 > gap;
        let rail_off = gap + if outer { 2.0 } else { -2.0 };
        let min_clear = 2.0 + TRACK_PITCH_M + PLATFORM_STRIP_M + if outer { TRACK_PITCH_M } else { 0.0 };
        for q in s_pis {
            let (sw, dw) = geom::project(&f_west.pieces, q.x, q.y);
            let (se, de) = geom::project(&f_east.pieces, q.x, q.y);
            let (f, s, d) = if dw <= de { (&f_west, sw, dw) } else { (&f_east, se, de) };
            let (px, py, pth) = geom::pos_at(&f.pieces, s);
            let signed = if pth.cos() * (q.y - py) - pth.sin() * (q.x - px) >= 0.0 { d } else { -d };
            assert!(signed > 0.0, "rail {r} point ({:.1},{:.1}) landed on inside ({signed:.2})", q.x, q.y);
            if dw <= de && (sw - arc_s).abs() <= 60.0 {
                assert!(d >= min_clear - 0.05, "rail {r} beside Arc at ({:.1},{:.1}) is {d:.3} m, expected >= {min_clear}", q.x, q.y);
            } else if de < dw {
                assert!((d - rail_off).abs() < 0.05, "rail {r} past Arc at ({:.1},{:.1}) is {d:.3} m, expected {rail_off}", q.x, q.y);
            }
        }
    }

    // Shape 2: double splitting at J1 into two parallel doubles (south laid first) that rejoin at J2;
    // starting north of the west trunk and ending past J2 follows the north leg and crosses nothing.
    let mut b = TrackApi::new(-73.985, 40.758, true);
    b.set_route_tangent(true);
    assert_eq!(b.add_route(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1000.0, 0.0, 0.0], &[], 2, false), 0, "west: {}", b.issues());
    assert_eq!(b.add_route(&[0.0, 0.0, 2500.0, 0.0, 0.0, 0.0, 0.0, 3500.0, 0.0, 0.0], &[], 2, false), 0, "east: {}", b.issues());
    let j1 = node_near(&b, 1000.0, 0.0);
    let j2 = node_near(&b, 2500.0, 0.0);
    let j_ends = [1.0, j1 as f64, 1000.0, 0.0, 0.0, 1.0, j2 as f64, 2500.0, 0.0, 0.0];
    assert_eq!(b.add_route(&j_ends, &[1400.0, -150.0, 0.0, 0.0, 2100.0, -150.0, 0.0, 0.0], 2, false), 0, "south: {}", b.issues());
    assert_eq!(b.add_route(&j_ends, &[1400.0, 150.0, 0.0, 0.0, 2100.0, 150.0, 0.0, 0.0], 2, false), 0, "north: {}", b.issues());

    let west = piece_near(&b, 500.0, 0.0);
    let east = piece_near(&b, 3000.0, 0.0);
    let south = piece_near(&b, 1750.0, -150.0);
    let north = piece_near(&b, 1750.0, 150.0);

    let req = [0.0, 0.0, 500.0, 20.0, 0.0, 0.0, 0.0, 3000.0, 20.0, 0.0];
    b.set_route_beside(west, u32::MAX);
    let pv_start = b.preview_route(&req, &[], 2, false);
    assert_eq!(pv_start[0], 1.0, "start-only: {}", b.issues());
    let start_at = first(&pv_start);

    b.set_route_beside(west, east);
    let pv = b.preview_route(&req, &[], 2, false);
    assert_eq!(pv[0], 1.0, "beside preview: {}", b.issues());
    assert_eq!(first(&pv), start_at, "start moved from start-only preview");

    let scaled = b.w.net.frame().scaled();
    let nv = pv[3] as usize;
    let p0 = 5 + nv * 4;
    let poly_pis: Vec<Pi> = pv[p0..].chunks(3).map(|q| Pi::new(q[0], q[1], 0.0, Lv::of_levels(0.0))).collect();
    for &e in &[west, south, north, east] {
        assert!(!beside::route_crosses(&poly_pis, b.w.net.edge_pieces(e), scaled, 0.0), "preview crosses piece {e}");
    }
    let mid = pv[p0..].chunks(3).min_by(|p, q| (p[0] - 1750.0).abs().total_cmp(&(q[0] - 1750.0).abs())).unwrap();
    assert!(mid[1] > 100.0, "midpoint ({:.1}, {:.1}) did not follow the north leg", mid[0], mid[1]);
    let gap_b = b.beside_gap(west, east, 1.0, 2);
    let d_north = b.w.net.project(north, mid[0], mid[1]).1;
    assert!((d_north - gap_b).abs() < 0.05, "midpoint is {d_north:.3} m from north leg, expected {gap_b}");
}

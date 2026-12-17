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
        let gap = a.beside_gap(e, 2);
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
        // 8 m between nearest tracks, each double's outer track half a pitch from its middle
        assert!((gap - (8.0 + pitch).max(beside::BESIDE_SPACING)).abs() < 1e-9, "pitch {pitch}: {gap} m");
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
    let gap = beside::BESIDE_SPACING;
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
}

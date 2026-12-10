//! T-3134: a preview's answer says each segment's track count, so the ghost draws single track as single.

use super::*;
use crate::track::wasm::test_util::{api_rich as api, ends, free, live as alive};

fn aligned(a: &TrackApi) {
    assert_eq!(a.preview_render_lanes().len(), a.preview_render_speeds().len());
}

#[test]
fn route_preview_lanes_follow_the_track_count() {
    let mut a = api();
    for (tracks, want) in [(1u8, 0u8), (2, 255)] {
        let out = a.preview_route(&ends(free(0.0, 0.0), free(2000.0, 300.0)), &[], tracks, false);
        assert_eq!(out[0], 1.0, "{}", a.issues());
        aligned(&a);
        let lanes = a.preview_render_lanes();
        assert!(!lanes.is_empty() && lanes.iter().zip(a.preview_render_speeds()).all(|(&l, s)| s < 0.0 || l == want), "{tracks}: {lanes:?}");
        assert!(!a.preview_member(), "{tracks}: not drawn track-by-track");
    }
    // T-5171 (Slice 3): 4-track piece emits 4 individual track polylines (lane 0 each, 3 `-1.0` breaks, `preview_member()`)
    let out = a.preview_route(&ends(free(0.0, 0.0), free(2000.0, 300.0)), &[], 4, false);
    assert_eq!(out[0], 1.0, "{}", a.issues());
    aligned(&a);
    let speeds = a.preview_render_speeds();
    let lanes = a.preview_render_lanes();
    assert_eq!(speeds.iter().filter(|&&s| s < 0.0).count(), 3, "4 parallel tracks = 3 breaks");
    assert!(lanes.iter().all(|&l| l == 0), "each track of a 4-track piece is drawn single-width: {lanes:?}");
    assert!(a.preview_member(), "4-track preview sets F_MEMBER");
}

#[test]
fn flyover_preview_has_single_legs_on_a_double_route() {
    let mut a = api();
    assert_eq!(a.add_route(&ends(free(-3000.0, 0.0), free(5000.0, 0.0)), &[], 2, false), 0);
    let e = *alive(&a).iter().find(|&&e| a.w.net.project(e, 1000.0, 0.0).1 < 1.0).unwrap();
    a.set_route_ramp(true);
    let to = ends([2.0, e as f64, 1000.0, 0.0, 0.0], free(3500.0, 1500.0));
    assert_eq!(a.preview_route(&to, &[], 2, true)[0], 1.0, "{}", a.issues());
    aligned(&a);
    let (lanes, speeds) = (a.preview_render_lanes(), a.preview_render_speeds());
    let mut parts = vec![];
    let mut from = 0;
    for (i, &s) in speeds.iter().enumerate() {
        if s < 0.0 {
            parts.push(&lanes[from..i]);
            from = i + 1;
        }
    }
    parts.push(&lanes[from..]);
    let singles = parts.iter().filter(|p| !p.is_empty() && p.iter().all(|&l| l == 0)).count();
    let doubles = parts.iter().filter(|p| !p.is_empty() && p.iter().all(|&l| l == 255)).count();
    assert_eq!((singles, doubles), (2, 1), "2 single legs (plain + crossing) and 1 double branch: {parts:?}");
    // flat: the whole route is double
    a.preview_route(&to, &[], 2, false);
    assert!(a.preview_render_lanes().iter().all(|&l| l == 255));
}

#[test]
fn edge_and_node_previews_carry_their_edge_lanes() {
    for (tracks, want_lane, want_member) in [(1u8, 0u8, false), (2, 255, false), (3, 0, true), (4, 0, true)] {
        let mut a = api();
        assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(2000.0, 0.0)), &[], tracks, false), 0);
        let e = alive(&a)[0];
        assert_eq!(a.preview_edge(e, &[1000.0, 300.0, 0.0, 0.0])[0], 1.0, "{}", a.issues());
        aligned(&a);
        assert!(a.preview_render_lanes().iter().all(|&l| l == want_lane), "edge tracks={tracks}: {:?}", a.preview_render_lanes());
        assert_eq!(a.preview_member(), want_member, "edge tracks={tracks}");
        let node = a.w.net.end_node(e, 0);
        assert_eq!(a.preview_move_node(node, 0.0, 200.0)[0], 1.0, "{}", a.issues());
        aligned(&a);
        assert!(a.preview_render_lanes().iter().all(|&l| l == want_lane), "node tracks={tracks}: {:?}", a.preview_render_lanes());
        assert_eq!(a.preview_member(), want_member, "node tracks={tracks}");
    }
}

fn blueprint_four_track() -> (TrackApi, u32) {
    let mut a = api();
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(4000.0, 0.0)), &[], 4, false), 0);
    let main = alive(&a)[0];
    for (name, x) in [("A", 500.0), ("B", 2000.0), ("C", 3500.0)] {
        assert_eq!(a.add_station_as(2, main, x, 0.0, 120, name.into(), 1, 4, x, 0.0), 0, "{name}: {}", a.issues());
    }
    (a, main)
}

fn split_parts(pts: &[f64], speeds: &[f32]) -> Vec<Vec<[f64; 3]>> {
    let n = pts.len() / 3;
    if n == 0 {
        return vec![];
    }
    assert_eq!(speeds.len(), n - 1, "speeds count ({}) != pts - 1 ({})", speeds.len(), n - 1);
    let mut parts = vec![vec![[pts[0], pts[1], pts[2]]]];
    for (k, &s) in speeds.iter().enumerate() {
        let p = [pts[(k + 1) * 3], pts[(k + 1) * 3 + 1], pts[(k + 1) * 3 + 2]];
        if s < 0.0 {
            parts.push(vec![p]);
        } else {
            parts.last_mut().unwrap().push(p);
        }
    }
    parts
}

fn decode_rails(buf: &[f64]) -> Vec<Vec<[f64; 3]>> {
    let n = buf[0] as usize;
    let pts_off = 1 + n * 11;
    let mut rails = vec![];
    for i in 0..n {
        let r = &buf[1 + i * 11..1 + (i + 1) * 11];
        if r[5] != 0.0 {
            continue;
        }
        let first = r[9] as usize;
        let count = r[10] as usize;
        let mut line = Vec::with_capacity(count);
        for j in 0..count {
            let o = pts_off + (first + j) * 3;
            line.push([buf[o], buf[o + 1], buf[o + 2]]);
        }
        rails.push(line);
    }
    rails
}

fn pt_seg_dist(p: [f64; 2], a: [f64; 2], b: [f64; 2]) -> f64 {
    let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
    let l2 = dx * dx + dy * dy;
    let t = if l2 > 0.0 { (((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / l2).clamp(0.0, 1.0) } else { 0.0 };
    (p[0] - (a[0] + t * dx)).hypot(p[1] - (a[1] + t * dy))
}

fn dist_to_rails(p: [f64; 3], rails: &[Vec<[f64; 3]>]) -> f64 {
    rails
        .iter()
        .flat_map(|r| r.windows(2))
        .map(|w| pt_seg_dist([p[0], p[1]], [w[0][0], w[0][1]], [w[1][0], w[1][1]]))
        .fold(f64::INFINITY, f64::min)
}

fn y_at_x(part: &[[f64; 3]], x: f64) -> f64 {
    for w in part.windows(2) {
        if (w[0][0] <= x && x <= w[1][0]) || (w[1][0] <= x && x <= w[0][0]) {
            let dx = w[1][0] - w[0][0];
            let t = if dx.abs() > 1e-9 { (x - w[0][0]) / dx } else { 0.0 };
            return w[0][1] + t * (w[1][1] - w[0][1]);
        }
    }
    panic!("x={x} not spanned by part");
}

#[test]
fn t5858_previews_draw_the_trial_rails() {
    // 1. Reshape preview vs committed set_edge_pis
    let (mut a, main) = blueprint_four_track();
    let pv = a.preview_edge(main, &[2000.0, 150.0, 0.0, 0.0]);
    assert_eq!(pv[0], 1.0, "reshape preview: {}", a.issues());
    assert!(a.preview_member(), "reshape preview sets member");
    let vn = pv[3] as usize;
    let parts = split_parts(&pv[5 + 4 * vn..], &a.preview_render_speeds());
    assert_eq!(parts.len(), 4, "reshape preview has 4 tracks");
    assert_eq!(a.set_edge_pis(main, &[2000.0, 150.0, 0.0, 0.0]), 0, "reshape commit: {}", a.issues());
    let rails = decode_rails(&a.rail_polylines_of(&[main]));
    assert_eq!(rails.len(), 4);
    for (ti, part) in parts.iter().enumerate() {
        for &p in part {
            let d = dist_to_rails(p, &rails);
            assert!(d < 0.05, "reshape track {ti} point {p:?} is {d:.4} m off committed rails");
        }
    }
    let ys: Vec<f64> = parts.iter().map(|p| y_at_x(p, 2000.0)).collect();
    let spread = ys.iter().copied().fold(f64::NEG_INFINITY, f64::max) - ys.iter().copied().fold(f64::INFINITY, f64::min);
    assert!(spread > 3.0 * TRACK_PITCH_M + 1.0, "reshape pushes drawn at x=2000: spread={spread:.2}");

    // 2. Node drag preview vs committed move_node, followed by refused drag
    let (mut a, main) = blueprint_four_track();
    let east = a.w.net.end_node(main, 1);
    let pv = a.preview_move_node(east, 4000.0, 300.0);
    assert_eq!(pv[0], 1.0, "drag preview: {}", a.issues());
    assert!(a.preview_member(), "drag preview sets member");
    assert_eq!(pv[2] as usize, 1, "drag preview has 1 edge");
    let mut off = 3;
    let vn = pv[off] as usize;
    off += 1 + 4 * vn;
    let pn = pv[off] as usize;
    off += 1;
    let drag_pts = &pv[off..off + 3 * pn];
    let drag_speeds = a.preview_render_speeds();
    assert_eq!(drag_speeds.len(), pn - 1, "drag speeds count == pts - 1");
    let parts = split_parts(drag_pts, &drag_speeds);
    assert_eq!(parts.len(), 4, "drag preview has 4 tracks");
    assert_eq!(a.move_node(east, 4000.0, 300.0), 0, "drag commit: {}", a.issues());
    let rails = decode_rails(&a.rail_polylines_of(&[main]));
    assert_eq!(rails.len(), 4);
    for (ti, part) in parts.iter().enumerate() {
        for &p in part {
            let d = dist_to_rails(p, &rails);
            assert!(d < 0.05, "drag track {ti} point {p:?} is {d:.4} m off committed rails");
        }
    }
    let ys: Vec<f64> = parts.iter().map(|p| y_at_x(p, 2000.0)).collect();
    let spread = ys.iter().copied().fold(f64::NEG_INFINITY, f64::max) - ys.iter().copied().fold(f64::INFINITY, f64::min);
    assert!(spread > 3.0 * TRACK_PITCH_M + 1.0, "drag pushes drawn at x=2000: spread={spread:.2}");
    // Early refusal right after must clear preview speeds, lanes and member
    let bad = a.preview_move_node(999_999, 0.0, 0.0);
    assert_eq!(bad[0], 0.0);
    assert!(a.preview_render_speeds().is_empty(), "refused drag clears speeds");
    assert!(a.preview_render_lanes().is_empty(), "refused drag clears lanes");
    assert!(!a.preview_member(), "refused drag clears member");

    // 3. Open-ground station preview rails & slot offsets vs committed add_free_station
    let mut a = api();
    let e = ends(free(0.0, 0.0), free(300.0, 0.0));
    assert_eq!(a.preview_free_station(&e, 4, 120), 0, "preview_free_station: {}", a.issues());
    let pv_rails = a.preview_rails();
    let pv_offs = a.preview_slot_offs();
    assert!(!pv_rails.is_empty(), "preview_rails populated");
    assert_eq!(pv_offs.len(), 4, "preview_slot_offs has 4 slots");
    assert_eq!(a.add_free_station(&e, 4, 120, "Free".into()), 0, "add_free_station: {}", a.issues());
    let pieces = alive(&a);
    let st = a.last_stations()[0];
    assert_eq!(pv_rails, a.rail_polylines_of(&pieces), "preview_rails == committed rail_polylines_of");
    assert_eq!(pv_offs, a.station_slot_offs(st), "preview_slot_offs == committed station_slot_offs");
    let pushed = pv_offs.windows(2).any(|w| ((w[0] - w[1]).abs() - TRACK_PITCH_M).abs() > 0.1);
    assert!(pushed, "open-ground station pushes reach preview_slot_offs: {pv_offs:?}");

    // 4. Single-track open-ground station (with passing loop splits): preview_rails covers every piece add_free_station leaves
    let mut a = api();
    let e = ends(free(0.0, 0.0), free(300.0, 0.0));
    assert_eq!(a.preview_free_station(&e, 1, 120), 0, "1-track preview_free_station: {}", a.issues());
    let pv_rails = a.preview_rails();
    assert!(!pv_rails.is_empty(), "1-track preview_rails populated");
    assert_eq!(a.add_free_station(&e, 1, 120, "Single".into()), 0, "1-track add_free_station: {}", a.issues());
    let pieces = alive(&a);
    assert_eq!(pv_rails, a.rail_polylines_of(&pieces), "1-track preview_rails == committed rail_polylines_of over all {} pieces", pieces.len());
}

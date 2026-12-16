//! T-3134: a preview's answer says each segment's track count, so the ghost draws single track as single.

use super::*;
use crate::track::capacity::junction_crosses;
use crate::track::compile::{WAY_AB, WAY_BA};
use crate::track::wasm::test_util::{api_rich as api, at_node, ends, free, live as alive, node_near, scenes::{straight, y_junction}};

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

/// I-6028: a reshape square sits on the drawn middle of its piece's tracks, in `edge_pis` and in the reshape preview
/// alike, built or blueprint; on a centred piece it sits on its PI.
#[test]
fn t6028_corner_squares_sit_on_the_drawn_middle() {
    let rows = |raw: &[f64]| -> Vec<[f64; 4]> { raw[1..].chunks_exact(EDGE_PI_N).map(|c| [c[0], c[1], c[8], c[9]]).collect() };
    let same = |r: &[[f64; 4]], pc: &[f64], tol: f64| {
        assert_eq!(pc.len(), 2 * r.len(), "{pc:?}");
        for (k, (r, q)) in r.iter().zip(pc.chunks_exact(2)).enumerate() {
            let d = (r[2] - q[0]).hypot(r[3] - q[1]);
            assert!(d < tol, "corner {k}: edge_pis {:?} against preview {q:?}, {d:.4} m", &r[2..]);
        }
    };
    // the middle of the outermost tracks as drawn at chainage s
    let mid_at = |a: &TrackApi, e: u32, s: f64| -> [f64; 2] {
        let net = &a.w.net;
        let mut by: Vec<(f64, u8)> = net.edge_recs[e as usize].recs().iter().map(|r| (net.track_off_at(e, r.key, s), r.key)).collect();
        by.sort_by(|x, y| x.0.total_cmp(&y.0));
        let (p, q) = (net.track_pos_at(e, by[0].1, s), net.track_pos_at(e, by[by.len() - 1].1, s));
        [(p.0 + q.0) / 2.0, (p.1 + q.1) / 2.0]
    };
    let off_line = |x: [f64; 2], p: [f64; 2], q: [f64; 2]| ((q[0] - p[0]) * (x[1] - p[1]) - (q[1] - p[1]) * (x[0] - p[0])).abs() / (q[0] - p[0]).hypot(q[1] - p[1]);

    // 1. a single with one corner, a track added on its left: the drawn middle is off the centre line
    let mut a = api();
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(4000.0, 0.0)), &[2000.0, 600.0, 0.0, 0.0], 1, false), 0, "{}", a.issues());
    assert_eq!(a.add_track(&[alive(&a)[0]], 1), 0, "{}", a.issue_kinds());
    let [e] = alive(&a)[..] else { panic!("one piece: {:?}", alive(&a)) };
    let len = a.w.net.edge_len[e as usize];
    let offs = a.w.net.slot_offs_at(e, len / 2.0);
    let centre = (offs.iter().copied().fold(f64::INFINITY, f64::min) + offs.iter().copied().fold(f64::NEG_INFINITY, f64::max)) / 2.0;
    assert!(offs.len() == 2 && centre.abs() > 1.0, "a shifted double: {offs:?}");
    let pcs = a.w.net.edge_pieces(e);
    let (l0, l1) = (pcs[0].len, pcs[pcs.len() - 1].len);
    assert!(pcs[0].k == 0.0 && pcs[pcs.len() - 1].k == 0.0, "straight legs either side of the curve");
    let before = [mid_at(&a, e, 0.6 * l0), mid_at(&a, e, 0.9 * l0)];
    let after = [mid_at(&a, e, len - 0.9 * l1), mid_at(&a, e, len - 0.6 * l1)];
    let r = rows(&a.edge_pis(e));
    assert_eq!(r.len(), 1);
    let spot = [r[0][2], r[0][3]];
    assert!((spot[0] - r[0][0]).hypot(spot[1] - r[0][1]) > 1.0, "the square is off the PI: {:?}", r[0]);
    for (leg, [p, q]) in [("before", before), ("after", after)] {
        let d = off_line(spot, p, q);
        assert!(d < 0.05, "square {spot:?} is {d:.4} m off the drawn middle {leg} the curve");
    }

    // 2. the reshape preview sends the squares the edit then has
    let pis = [2000.0, 800.0, 0.0, 0.0];
    assert_eq!(a.preview_edge(e, &pis)[0], 1.0, "{}", a.issues());
    let pc = a.preview_corners();
    assert_eq!(a.set_edge_pis(e, &pis), 0, "{}", a.issues());
    same(&rows(&a.edge_pis(e)), &pc, 0.01);

    // 4. built, reshaped into the move plan: the planned preview's squares are the ones edge_pis then sends
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let pis = [2000.0, 500.0, 0.0, 0.0];
    assert_eq!(a.preview_edge(e, &pis)[0], 1.0, "{}", a.issues());
    let pc = a.preview_corners();
    assert_eq!(a.set_edge_pis(e, &pis), 0, "{}", a.issues());
    assert!(a.has_move_plan(), "a built piece's reshape is planned");
    let r = rows(&a.edge_pis(e));
    assert!((r[0][2] - r[0][0]).hypot(r[0][3] - r[0][1]) > 1.0, "the planned square is off the PI: {:?}", r[0]);
    same(&r, &pc, 0.01);
    assert!(a.preview_edge(999_999, &pis)[0] == 0.0 && a.preview_corners().is_empty(), "a refusal clears the squares");

    // 3. a centred piece: each square on its PI, a station's spread at the corner included
    let (mut a, main) = blueprint_four_track();
    assert_eq!(a.set_edge_pis(main, &[2000.0, 150.0, 0.0, 0.0]), 0, "{}", a.issues());
    let raw = a.edge_pis(main);
    assert_eq!(raw.len(), 1 + EDGE_PI_N, "one corner");
    for r in rows(&raw) {
        assert!((r[2] - r[0]).hypot(r[3] - r[1]) < 0.01, "a centred piece's square on its PI: {r:?}");
    }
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

fn t6081_loose_quad_setup() -> (TrackApi, u32, u32, u32, u32, u32) {
    let mut a = straight(4, 2000.0, &[(1600.0, "St")]).a;
    let mid = node_near(&a, 2000.0, 0.0);
    assert_eq!(a.add_route(&ends(at_node(&a, mid), free(2500.0, 0.0)), &[], 4, false), 0, "extend quad: {}", a.issues());
    let far = node_near(&a, 2500.0, 0.0);
    let quad_ext = *alive(&a).iter().find(|&&e| {
        let (na, nb) = (a.w.net.edge_a[e as usize], a.w.net.edge_b[e as usize]);
        (na == mid && nb == far) || (na == far && nb == mid)
    }).unwrap();
    let qlen = a.w.net.edge_len[quad_ext as usize];
    let s_far = if a.w.net.edge_b[quad_ext as usize] == far { qlen } else { 0.0 };
    // Double east off slots 2 & 3 (south/lower two tracks)
    a.set_route_pick(&[quad_ext as f64, 2.0, s_far, 3.0, -1.0, -1.0, 0.0, -1.0]);
    assert_eq!(a.add_route(&ends(at_node(&a, far), free(3500.0, 0.0)), &[], 2, false), 0, "east double: {}", a.issues());
    let east_d = *alive(&a).iter().find(|&&e| a.w.net.edge_tracks[e as usize] == 2).unwrap();
    // Two singles north-east off slots 0 & 1 (north/upper two tracks)
    a.set_route_pick(&[quad_ext as f64, 0.0, s_far, -1.0, -1.0, 0.0]);
    assert_eq!(a.add_route(&ends(at_node(&a, far), free(3300.0, 600.0)), &[], 1, false), 0, "NE single 0: {}", a.issues());
    let s0 = *alive(&a).iter().find(|&&e| a.w.net.edge_tracks[e as usize] == 1).unwrap();
    a.set_route_pick(&[quad_ext as f64, 1.0, s_far, -1.0, -1.0, 0.0]);
    assert_eq!(a.add_route(&ends(at_node(&a, far), free(3400.0, 400.0)), &[], 1, false), 0, "NE single 1: {}", a.issues());
    let s1 = *alive(&a).iter().find(|&&e| a.w.net.edge_tracks[e as usize] == 1 && e != s0).unwrap();
    // Left NE single one-way arriving at `far`
    let way_into_far = if a.w.net.edge_b[s0 as usize] == far { 1 } else { 2 };
    assert_eq!(a.set_edge_oneway(s0, way_into_far), 0, "oneway s0: {}", a.issues());
    // Delete the quad between station end and far node
    assert_eq!(a.delete_edge(quad_ext), 0, "delete quad_ext: {}", a.issues());
    (a, mid, far, s0, s1, east_d)
}

#[test]
fn t6081_quad_rejoins_loose_ends_one_to_one() {
    let (mut a, mid, far, s0, s1, east_d) = t6081_loose_quad_setup();
    assert!(a.w.net.one_sided(far), "far node is one-sided after delete");
    assert_eq!(a.w.net.node_unusable(far), 0, "loose multi-piece node shows no converging/diverging badge");

    // Loose ends' rails before the quad rejoin (to verify both 1:1 meeting and R3 rail stability)
    let (fx, fy) = (a.w.net.node_x[far as usize], a.w.net.node_y[far as usize]);
    let loose_before = decode_rails(&a.rail_polylines_of(&[s0, s1, east_d]));
    let mut loose_pts: Vec<[f64; 3]> = loose_before
        .iter()
        .map(|r| {
            let (first, last) = (*r.first().unwrap(), *r.last().unwrap());
            if (first[0] - fx).hypot(first[1] - fy) < (last[0] - fx).hypot(last[1] - fy) { first } else { last }
        })
        .collect();
    assert_eq!(loose_pts.len(), 4);
    loose_pts.sort_by(|p, q| q[1].total_cmp(&p[1]));

    // 1. Quad rejoin: preview matches loose ends 1:1, placed == preview, 1:1 conns, no crossing, ways taken, built == placed
    let seg = ends(at_node(&a, mid), at_node(&a, far));
    let pv = a.preview_route(&seg, &[], 4, false);
    assert_eq!(pv[0], 1.0, "quad rejoin preview: {}", a.issues());
    let vn = pv[3] as usize;
    let mut pv_parts = split_parts(&pv[5 + 4 * vn..], &a.preview_render_speeds());
    assert_eq!(pv_parts.len(), 4, "quad preview has 4 tracks");
    // Sort preview tracks north-to-south at `far`
    pv_parts.sort_by(|p, q| q.last().unwrap()[1].total_cmp(&p.last().unwrap()[1]));
    for (i, (part, &want)) in pv_parts.iter().zip(loose_pts.iter()).enumerate() {
        let got = *part.last().unwrap();
        let d = (got[0] - want[0]).hypot(got[1] - want[1]);
        assert!(d < 0.05, "preview track {i} far end {got:?} is {d:.4} m from loose end {want:?}");
    }

    assert_eq!(a.add_route(&seg, &[], 4, false), 0, "quad rejoin commit: {}", a.issues());
    let new_quad = *alive(&a).iter().find(|&&e| {
        let (na, nb) = (a.w.net.edge_a[e as usize], a.w.net.edge_b[e as usize]);
        (na == mid && nb == far) || (na == far && nb == mid)
    }).unwrap();
    let placed_rails = decode_rails(&a.rail_polylines_of(&[new_quad]));
    assert_eq!(placed_rails.len(), 4);
    for (ti, part) in pv_parts.iter().enumerate() {
        for &p in part {
            let d = dist_to_rails(p, &placed_rails);
            assert!(d < 0.05, "placed vs preview track {ti} point {p:?} is {d:.4} m off");
        }
    }
    let nw = if a.w.net.edge_a[new_quad as usize] == far { 0 } else { 1 };
    let conns = a.w.net.conns_at(far);
    let mut targets = vec![];
    for s in 0..4 {
        let eid = a.w.net.edge_recs[new_quad as usize].recs()[s].end[nw];
        assert_ne!(eid, 0, "new quad slot {s} has end id");
        let ps: Vec<u32> = conns.iter().filter_map(|&(x, y)| if x == eid { Some(y) } else if y == eid { Some(x) } else { None }).collect();
        assert_eq!(ps.len(), 1, "new quad slot {s} has exactly 1 pair at far: {ps:?}");
        targets.push(ps[0]);
    }
    targets.sort_unstable();
    targets.dedup();
    assert_eq!(targets.len(), 4, "4 distinct loose ends paired 1:1");
    assert!(!junction_crosses(&a.w.net, far), "quad rejoin has no crossings at far");
    assert_eq!(a.w.net.slot_ways(new_quad), vec![WAY_BA, WAY_BA, WAY_AB, WAY_AB], "new quad copies ways from drawn-from mid (T-6108)");
    // R3: existing loose ends' rails stay put after the quad rejoin
    let loose_after = decode_rails(&a.rail_polylines_of(&[s0, s1, east_d]));
    assert_eq!(loose_before.len(), loose_after.len());
    for (ri, (br, ar)) in loose_before.iter().zip(loose_after.iter()).enumerate() {
        assert_eq!(br.len(), ar.len(), "loose rail {ri} point count kept");
        for (pi, (&bp, &ap)) in br.iter().zip(ar.iter()).enumerate() {
            let d = (bp[0] - ap[0]).hypot(bp[1] - ap[1]);
            assert!(d < 0.001, "loose rail {ri} pt {pi} shifted by {d:.4} m");
        }
    }

    a.construct_all();
    let built_rails = decode_rails(&a.rail_polylines_of(&[new_quad]));
    assert_eq!(built_rails.len(), 4);
    for (ti, rail) in placed_rails.iter().enumerate() {
        for &p in rail {
            let d = dist_to_rails(p, &built_rails);
            assert!(d < 0.05, "built vs placed track {ti} point {p:?} is {d:.4} m off");
        }
    }

    // 2. Double rejoin with pointer between east_d's rails: pairs 1:1 with east_d only, no crossing, preview dots on east_d rails
    let (mut b, mid_b, far_b, _, _, east_d_b) = t6081_loose_quad_setup();
    let dlen = b.w.net.edge_len[east_d_b as usize];
    let s_ed = if b.w.net.edge_a[east_d_b as usize] == far_b { 0.0 } else { dlen };
    let seg_b = ends(at_node(&b, mid_b), at_node(&b, far_b));
    let east_pick = [-1.0, -1.0, f64::NAN, -1.0, east_d_b as f64, 0.0, s_ed, 1.0];
    b.set_route_pick(&east_pick);
    assert_eq!(b.preview_route(&seg_b, &[], 2, false)[0], 1.0, "double rejoin preview: {}", b.issues());
    let dots: Vec<[f64; 3]> = b.preview_dots().chunks_exact(3).filter(|d| d[2] == 1.0).map(|d| [d[0], d[1], 0.0]).collect();
    assert_eq!(dots.len(), 2, "2 preview dots at far on east_d");
    let east_rails = decode_rails(&b.rail_polylines_of(&[east_d_b]));
    for (di, &dot) in dots.iter().enumerate() {
        let d = dist_to_rails(dot, &east_rails);
        assert!(d < 0.05, "preview dot {di} {dot:?} is {d:.4} m off east_d rails");
    }
    b.set_route_pick(&east_pick);
    assert_eq!(b.add_route(&seg_b, &[], 2, false), 0, "double rejoin commit: {}", b.issues());
    let new_d = *alive(&b).iter().find(|&&e| {
        let (na, nb) = (b.w.net.edge_a[e as usize], b.w.net.edge_b[e as usize]);
        (na == mid_b && nb == far_b) || (na == far_b && nb == mid_b)
    }).unwrap();
    let dw = if b.w.net.edge_a[new_d as usize] == far_b { 0 } else { 1 };
    let ew = if b.w.net.edge_a[east_d_b as usize] == far_b { 0 } else { 1 };
    let east_ids: Vec<u32> = (0..2).map(|s| b.w.net.edge_recs[east_d_b as usize].recs()[s].end[ew]).collect();
    let conns_b = b.w.net.conns_at(far_b);
    let mut paired = vec![];
    for s in 0..2 {
        let eid = b.w.net.edge_recs[new_d as usize].recs()[s].end[dw];
        let ps: Vec<u32> = conns_b.iter().filter_map(|&(x, y)| if x == eid { Some(y) } else if y == eid { Some(x) } else { None }).collect();
        assert_eq!(ps.len(), 1, "double rejoin slot {s} pairs with 1 track: {ps:?}");
        assert!(east_ids.contains(&ps[0]), "double rejoin slot {s} pairs with east_d: {ps:?} vs {east_ids:?}");
        paired.push(ps[0]);
    }
    assert_ne!(paired[0], paired[1], "each double track pairs with its own east_d track");
    assert!(!junction_crosses(&b.w.net, far_b), "double rejoin has no X / crossing at far");

    // 3. Double rejoin with pointer on s1 (`[.., s1, 0, s, -1]`): window holding s1 toward the lean
    let (mut c, mid_c, far_c, s0_c, s1_c, _) = t6081_loose_quad_setup();
    let s_s1 = if c.w.net.edge_a[s1_c as usize] == far_c { 0.0 } else { c.w.net.edge_len[s1_c as usize] };
    let s1_pick = [-1.0, -1.0, f64::NAN, -1.0, s1_c as f64, 0.0, s_s1, -1.0];
    c.set_route_pick(&s1_pick);
    assert_eq!(c.add_route(&ends(at_node(&c, mid_c), at_node(&c, far_c)), &[], 2, false), 0, "s1 pick commit: {}", c.issues());
    let new_c = *alive(&c).iter().find(|&&e| {
        let (na, nb) = (c.w.net.edge_a[e as usize], c.w.net.edge_b[e as usize]);
        (na == mid_c && nb == far_c) || (na == far_c && nb == mid_c)
    }).unwrap();
    let cw = if c.w.net.edge_a[new_c as usize] == far_c { 0 } else { 1 };
    let end_of = |a: &TrackApi, e: u32, slot: usize, n: u32| a.w.net.edge_recs[e as usize].recs()[slot].end[if a.w.net.edge_a[e as usize] == n { 0 } else { 1 }];
    let want_c = [end_of(&c, s0_c, 0, far_c), end_of(&c, s1_c, 0, far_c)];
    let conns_c = c.w.net.conns_at(far_c);
    let got_c: Vec<u32> = (0..2).flat_map(|s| {
        let eid = c.w.net.edge_recs[new_c as usize].recs()[s].end[cw];
        conns_c.iter().filter_map(move |&(x, y)| if x == eid { Some(y) } else if y == eid { Some(x) } else { None })
    }).collect();
    assert_eq!(got_c.len(), 2);
    assert!(got_c.iter().all(|id| want_c.contains(id)) && got_c[0] != got_c[1], "s1 pick with right-hand default takes [s0, s1]: {got_c:?} vs {want_c:?}");
    assert!(!junction_crosses(&c.w.net, far_c), "s1 pick has no crossing");

    // 4. Double rejoin with no pick (zoomed out, pointer on the node): takes the middle two ([s1, east_d slot 0])
    let (mut d, mid_d, far_d, _, s1_d, east_d_d) = t6081_loose_quad_setup();
    d.set_route_pick(&[-1.0, -1.0, f64::NAN, -1.0, -1.0, -1.0, f64::NAN, -1.0]);
    assert_eq!(d.add_route(&ends(at_node(&d, mid_d), at_node(&d, far_d)), &[], 2, false), 0, "no pick commit: {}", d.issues());
    let new_dd = *alive(&d).iter().find(|&&e| {
        let (na, nb) = (d.w.net.edge_a[e as usize], d.w.net.edge_b[e as usize]);
        (na == mid_d && nb == far_d) || (na == far_d && nb == mid_d)
    }).unwrap();
    let ddw = if d.w.net.edge_a[new_dd as usize] == far_d { 0 } else { 1 };
    let want_d = [end_of(&d, s1_d, 0, far_d), end_of(&d, east_d_d, 0, far_d)];
    let conns_d = d.w.net.conns_at(far_d);
    let got_d: Vec<u32> = (0..2).flat_map(|s| {
        let eid = d.w.net.edge_recs[new_dd as usize].recs()[s].end[ddw];
        conns_d.iter().filter_map(move |&(x, y)| if x == eid { Some(y) } else if y == eid { Some(x) } else { None })
    }).collect();
    assert_eq!(got_d.len(), 2);
    assert!(got_d.iter().all(|id| want_d.contains(id)) && got_d[0] != got_d[1], "no pick takes middle two [s1, east_d[0]]: {got_d:?} vs {want_d:?}");
    assert!(!junction_crosses(&d.w.net, far_d), "no pick has no crossing");
}

#[test]
fn t6081_a_quad_into_a_junction_pairs_one_to_one() {
    // F2: non-loose junction (two doubles leaving east, plus a double on the quad's own west side) keeps the T-5186
    // 1:1 lateral zip even when `pointerJoin` sends a pick on one of the pieces.
    let mut a = straight(4, 2000.0, &[(1600.0, "St")]).a;
    let mid = node_near(&a, 2000.0, 0.0);
    // Lay the west siding into `far` first so both east doubles leave `far` on the east side.
    assert_eq!(a.add_route(&ends(free(1500.0, -500.0), free(2500.0, 0.0)), &[], 2, false), 0, "west siding: {}", a.issues());
    let far = node_near(&a, 2500.0, 0.0);
    assert_eq!(a.add_route(&ends(at_node(&a, far), free(3500.0, 0.0)), &[], 2, false), 0, "east d1: {}", a.issues());
    let east_d1 = *alive(&a).iter().find(|&&e| a.w.net.edge_tracks[e as usize] == 2 && (a.w.net.node_x[a.w.net.edge_b[e as usize] as usize] > 3000.0 || a.w.net.node_x[a.w.net.edge_a[e as usize] as usize] > 3000.0)).unwrap();
    assert_eq!(a.add_route(&ends(at_node(&a, far), free(3500.0, 500.0)), &[], 2, false), 0, "east d2: {}", a.issues());
    assert!(!a.w.net.one_sided(far), "far node is two-sided (not loose)");

    let s_d1 = if a.w.net.edge_a[east_d1 as usize] == far { 0.0 } else { a.w.net.edge_len[east_d1 as usize] };
    a.set_route_ways(&[WAY_BA, WAY_AB, WAY_BA, WAY_AB]);
    a.set_route_pick(&[-1.0, -1.0, f64::NAN, -1.0, east_d1 as f64, 0.0, s_d1, 1.0]);
    assert_eq!(a.add_route(&ends(at_node(&a, mid), at_node(&a, far)), &[], 4, false), 0, "quad into junction: {}", a.issues());
    a.set_route_ways(&[]);
    let new_q = *alive(&a).iter().find(|&&e| {
        let (na, nb) = (a.w.net.edge_a[e as usize], a.w.net.edge_b[e as usize]);
        (na == mid && nb == far) || (na == far && nb == mid)
    }).unwrap();
    let qw = if a.w.net.edge_a[new_q as usize] == far { 0 } else { 1 };
    let conns = a.w.net.conns_at(far);
    let mut targets = vec![];
    for s in 0..4 {
        let eid = a.w.net.edge_recs[new_q as usize].recs()[s].end[qw];
        let ps: Vec<u32> = conns.iter().filter_map(|&(x, y)| if x == eid { Some(y) } else if y == eid { Some(x) } else { None }).collect();
        assert_eq!(ps.len(), 1, "quad slot {s} at non-loose junction has 1 pair: {ps:?}");
        targets.push(ps[0]);
    }
    targets.sort_unstable();
    targets.dedup();
    assert_eq!(targets.len(), 4, "4 distinct east ends paired 1:1");
    // The quad's own moves at `far` do not cross each other (the west siding double forms a flat Y with `east_d1`).
    let nt = a.w.net.node_compiled(far);
    let p = &a.w.net.node_ports[far as usize];
    let q_moves: Vec<(f32, f32)> = nt.moves.iter().filter_map(|&(f, t)| {
        let (ef, et) = (&nt.ends[f as usize], &nt.ends[t as usize]);
        let (pf, pt) = (p.end[ef.port.real(p).unwrap()] >> 1, p.end[et.port.real(p).unwrap()] >> 1);
        if pf == new_q { Some((ef.pos, et.pos)) } else if pt == new_q { Some((et.pos, ef.pos)) } else { None }
    }).collect();
    assert_eq!(q_moves.len(), 4, "all 4 quad tracks have a move at far");
    for i in 0..q_moves.len() {
        for j in i + 1..q_moves.len() {
            let (q1, e1) = q_moves[i];
            let (q2, e2) = q_moves[j];
            assert!((q1 - q2) * (e1 - e2) > 0.0, "quad moves cross: {:?} vs {:?}", q_moves[i], q_moves[j]);
        }
    }
}

#[test]
fn t6081_opposite_ways_join_shows_unusable_badge() {
    // Her 12-10 call: joining tracks with opposite ways goes through and shows the converging/diverging badge.
    // 1. One-way singles at a loose node
    let mut a = api();
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(2000.0, 0.0)), &[], 1, false), 0, "{}", a.issues());
    let n = node_near(&a, 2000.0, 0.0);
    assert_eq!(a.add_route(&ends(at_node(&a, n), free(4000.0, 0.0)), &[], 1, false), 0, "{}", a.issues());
    assert_eq!(a.add_route(&ends(at_node(&a, n), free(4000.0, 800.0)), &[], 1, false), 0, "{}", a.issues());
    let west = *alive(&a).iter().find(|&&e| a.w.net.node_x[a.w.net.end_node(e, 0) as usize] < 1000.0 || a.w.net.node_x[a.w.net.end_node(e, 1) as usize] < 1000.0).unwrap();
    assert_eq!(a.delete_edge(west), 0, "{}", a.issues());
    assert!(a.w.net.one_sided(n), "two remaining east singles form a one-sided loose node");
    let east = alive(&a);
    let dirs: Vec<u8> = east.iter().map(|&e| if a.w.net.end_node(e, 1) == n { 1 } else { 2 }).collect();
    assert_eq!(a.set_edges_oneway(&east, &dirs), 0, "{}", a.issues());
    assert_eq!(a.w.net.node_unusable(n), 0, "loose node shows no badge before join");
    let seg = ends(free(0.0, 0.0), at_node(&a, n));
    a.set_route_ways(&[WAY_BA, WAY_AB]);
    assert_eq!(a.preview_route(&seg, &[], 2, false)[0], 1.0, "opposite-way join preview succeeds: {}", a.issues());
    assert_eq!(a.add_route(&seg, &[], 2, false), 0, "opposite-way join commits: {}", a.issues());
    a.set_route_ways(&[]);
    assert!(!junction_crosses(&a.w.net, n), "paired 1:1 without crossing");
    assert_ne!(a.w.net.node_unusable(n), 0, "opposite-way join shows converging/diverging badge");

    // 2. 2+ track case (F3): her shape, east double set one way into `far`, double drawn with east-double pick
    let (mut b, mid_b, far_b, _, _, east_d) = t6081_loose_quad_setup();
    let into_far = if b.w.net.end_node(east_d, 1) == far_b { 1 } else { 2 };
    assert_eq!(b.set_tracks_way(&[east_d, east_d], &[0, 1], &[into_far, into_far]), 0, "set east_d into far: {}", b.issues());
    assert_eq!(b.w.net.node_unusable(far_b), 0, "loose node shows no badge before join");
    let s_ed = if b.w.net.edge_a[east_d as usize] == far_b { 0.0 } else { b.w.net.edge_len[east_d as usize] };
    b.set_route_pick(&[-1.0, -1.0, f64::NAN, -1.0, east_d as f64, 0.0, s_ed, 1.0]);
    assert_eq!(b.add_route(&ends(at_node(&b, mid_b), at_node(&b, far_b)), &[], 2, false), 0, "double onto one-way east_d: {}", b.issues());
    let new_d = *alive(&b).iter().find(|&&e| {
        let (na, nb) = (b.w.net.edge_a[e as usize], b.w.net.edge_b[e as usize]);
        (na == mid_b && nb == far_b) || (na == far_b && nb == mid_b)
    }).unwrap();
    let dw = if b.w.net.edge_a[new_d as usize] == far_b { 0 } else { 1 };
    let conns_b = b.w.net.conns_at(far_b);
    for s in 0..2 {
        let eid = b.w.net.edge_recs[new_d as usize].recs()[s].end[dw];
        let cnt = conns_b.iter().filter(|&&(x, y)| x == eid || y == eid).count();
        assert_eq!(cnt, 1, "2+ opposite-way join slot {s} has 1 pair");
    }
    assert_ne!(b.w.net.node_unusable(far_b), 0, "2+ opposite-way join shows converging/diverging badge");
    // Finding 1: line routing across the dead 2+ join reports OneWayReach (way blocks it), not LinePath (no track)
    let st_w = (0..b.w.net.node_count() as u32).find(|&n| b.w.net.node_ok(n) && b.w.net.platform_len(n) > 0).unwrap();
    assert_eq!(b.add_station_as(2, east_d, 3000.0, 0.0, 120, "East".into(), 0, 2, 3000.0, 0.0), 0, "east station: {}", b.issues());
    let st_e = b.last_stations()[0];
    let lid = b.new_line_id();
    assert_ne!(b.set_line_with_trains(lid, &[st_w, st_e], 4, 2, 1, 30.0, 180.0, 0, 0, "L".into()), 0, "line across dead 2+ join refused");
    assert!(b.issue_kinds().contains("OneWayReach"), "dead 2+ join reports OneWayReach, got: {}", b.issue_kinds());
}

#[test]
fn t6081_quad_onto_two_doubles_keeps_their_rails_put() {
    // R3 + Finding 3/4: built from `scenes::y_junction()` with `trunk_piece` deleted (two unspread doubles side by side
    // at `junction`, whose drawn offsets tie at +2.25/-2.25).
    let mut y = y_junction();
    assert_eq!(y.a.delete_edge(y.trunk_piece), 0, "delete trunk: {}", y.a.issues());
    assert!(y.a.w.net.one_sided(y.junction), "junction is one-sided after trunk delete");
    let doubles = [y.main_piece, y.branch_piece];
    let before = decode_rails(&y.a.rail_polylines_of(&doubles));
    assert_eq!(before.len(), 4);

    assert_eq!(y.a.add_route(&ends(free(1000.0, 0.0), at_node(&y.a, y.junction)), &[], 4, false), 0, "{}", y.a.issues());
    let after = decode_rails(&y.a.rail_polylines_of(&doubles));
    assert_eq!(after.len(), 4);
    for (ri, (b_rail, a_rail)) in before.iter().zip(after.iter()).enumerate() {
        assert_eq!(b_rail.len(), a_rail.len(), "double rail {ri} point count kept");
        for (pi, (&bp, &ap)) in b_rail.iter().zip(a_rail.iter()).enumerate() {
            let d = (bp[0] - ap[0]).hypot(bp[1] - ap[1]);
            assert!(d < 0.001, "double rail {ri} pt {pi} shifted by {d:.4} m ({bp:?} -> {ap:?})");
        }
    }

    // Finding 4: on unspread doubles where drawn places tie (+2.25/-2.25), picking by identity selects the named double.
    for pick_branch in [true, false] {
        let mut y = y_junction();
        assert_eq!(y.a.delete_edge(y.trunk_piece), 0, "{}", y.a.issues());
        let target = if pick_branch { y.branch_piece } else { y.main_piece };
        let j = y.junction;
        let tw = if y.a.w.net.edge_a[target as usize] == j { 0 } else { 1 };
        let s_t = if tw == 0 { 0.0 } else { y.a.w.net.edge_len[target as usize] };
        y.a.set_route_pick(&[-1.0, -1.0, f64::NAN, -1.0, target as f64, 0.0, s_t, 1.0]);
        assert_eq!(y.a.add_route(&ends(free(1000.0, 0.0), at_node(&y.a, j)), &[], 2, false), 0, "pick_branch={pick_branch}: {}", y.a.issues());
        let new_d = *alive(&y.a).iter().find(|&&e| e != y.main_piece && e != y.branch_piece && (y.a.w.net.edge_a[e as usize] == j || y.a.w.net.edge_b[e as usize] == j)).unwrap();
        let dw = if y.a.w.net.edge_a[new_d as usize] == j { 0 } else { 1 };
        let target_ids: Vec<u32> = (0..2).map(|s| y.a.w.net.edge_recs[target as usize].recs()[s].end[tw]).collect();
        let conns = y.a.w.net.conns_at(j);
        for s in 0..2 {
            let eid = y.a.w.net.edge_recs[new_d as usize].recs()[s].end[dw];
            let ps: Vec<u32> = conns.iter().filter_map(|&(x, z)| if x == eid { Some(z) } else if z == eid { Some(x) } else { None }).collect();
            assert_eq!(ps.len(), 1, "pick_branch={pick_branch} slot {s} has 1 pair: {ps:?}");
            assert!(target_ids.contains(&ps[0]), "pick_branch={pick_branch} slot {s} pairs with named double: {ps:?} vs {target_ids:?}");
        }
    }
}

/// T-6111: two side-by-side doubles at a loose node (T-6081 shape): a double drawn into the middle window pairs with
/// one inner track of each double; `off_track_pairs` is empty (no I6) and reloading at the current level or at an old
/// level (`FAN_TRACK_LEVEL - 1`) keeps `conns_at(far)` unchanged.
#[test]
fn t6111_loose_node_side_by_side_doubles_survive_reload() {
    let mut a = straight(4, 2000.0, &[(1600.0, "St")]).a;
    let mid = node_near(&a, 2000.0, 0.0);
    assert_eq!(a.add_route(&ends(at_node(&a, mid), free(2500.0, 0.0)), &[], 4, false), 0, "extend quad: {}", a.issues());
    let far = node_near(&a, 2500.0, 0.0);
    let quad_ext = *alive(&a).iter().find(|&&e| {
        let (na, nb) = (a.w.net.edge_a[e as usize], a.w.net.edge_b[e as usize]);
        (na == mid && nb == far) || (na == far && nb == mid)
    }).unwrap();
    let qlen = a.w.net.edge_len[quad_ext as usize];
    let s_far = if a.w.net.edge_b[quad_ext as usize] == far { qlen } else { 0.0 };
    // Two side-by-side doubles leaving `far`: south pair (2, 3) and north pair (0, 1).
    a.set_route_pick(&[quad_ext as f64, 2.0, s_far, 3.0, -1.0, -1.0, 0.0, -1.0]);
    assert_eq!(a.add_route(&ends(at_node(&a, far), free(3500.0, 0.0)), &[], 2, false), 0, "south double: {}", a.issues());
    a.set_route_pick(&[quad_ext as f64, 0.0, s_far, 1.0, -1.0, -1.0, 0.0, -1.0]);
    assert_eq!(a.add_route(&ends(at_node(&a, far), free(3400.0, 500.0)), &[], 2, false), 0, "north double: {}", a.issues());
    assert_eq!(a.delete_edge(quad_ext), 0, "delete quad_ext: {}", a.issues());
    assert!(a.w.net.one_sided(far), "far node is one-sided");
    // Draw a double into the middle window (takes inner track of each side-by-side double).
    assert_eq!(a.add_route(&ends(free(2100.0, 0.0), at_node(&a, far)), &[], 2, false), 0, "middle window double: {}", a.issues());
    assert!(a.w.net.off_track_pairs(far).is_empty(), "middle window has no off_track_pairs");
    let live_ids: Vec<u32> = a.w.net.node_ends(far).into_iter().map(|x| x.at.id).collect();
    let live_pairs: Vec<(u32, u32)> = a.w.net.conns_at(far).iter().copied().filter(|(x, y)| live_ids.contains(x) && live_ids.contains(y)).collect();
    assert_eq!(live_pairs.len(), 2, "two live inner-track pairs at far: {live_pairs:?}");
    let (fx, fy) = (a.w.net.node_x[far as usize], a.w.net.node_y[far as usize]);
    let saved = a.save();
    let mut reloaded = vec![];
    for lvl in [crate::track::save::LEVEL, crate::track::save::STORED_JOINS_LEVEL - 1] {
        let mut b = TrackApi::new(0.0, 0.0, true);
        b.set_load_level(lvl);
        assert!(b.load(&saved), "load at level {lvl}");
        let bfar = node_near(&b, fx, fy);
        assert!(b.w.net.off_track_pairs(bfar).is_empty(), "level {lvl}: no off_track_pairs");
        assert_eq!(b.w.net.conns_at(bfar).len(), 2, "level {lvl}: middle-window pairs survive reload");
        reloaded.push(b.w.net.conns_at(bfar).to_vec());
    }
    assert_eq!(reloaded[0], reloaded[1], "old-level and current-level reload produce identical pairs");
}

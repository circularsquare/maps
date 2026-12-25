//! T-5473 stage 5a: the sim's finished rail and line polylines and stand points (invariant I5: drawn equals routed).

use crate::track::wasm::test_util::lay_piece;
use super::*;
use crate::track::wasm::stations::TEMPLATE_ISLAND;
use crate::track::wasm::test_util::{dist_to, free};

/// Furthest apart, m, a line's polyline may be across one entry to the next.
const JOIN_M: f64 = 0.5;
/// Furthest, m, a stand point may lie from its line's polyline.
const STAND_M: f64 = 2.0;

fn api() -> TrackApi {
    let mut a = TrackApi::new(-73.985, 40.758, true);
    a.set_cash(1e10);
    a
}

/// The live edge whose span holds `x` on the line y = 0 (a run drawn west to east).
fn edge_over(a: &TrackApi, x: f64) -> u32 {
    let n = &a.w.net;
    (0..n.edge_count() as u32)
        .find(|&e| {
            let (p, q) = (n.node_x[n.edge_a[e as usize] as usize], n.node_x[n.edge_b[e as usize] as usize]);
            n.edge_ok(e) && n.edge_tracks[e as usize] >= 2 && p.min(q) < x && p.max(q) > x
        })
        .or_else(|| {
            (0..n.edge_count() as u32).find(|&e| {
                let (p, q) = (n.node_x[n.edge_a[e as usize] as usize], n.node_x[n.edge_b[e as usize] as usize]);
                n.edge_ok(e) && p.min(q) < x && p.max(q) > x
            })
        })
        .unwrap()
}

fn station_at(a: &TrackApi, x: f64) -> u32 {
    let n = &a.w.net;
    (0..n.node_count() as u32).filter(|&k| n.node_ok(k) && n.platform_len(k) > 0).min_by(|&p, &q| (n.node_x[p as usize] - x).abs().total_cmp(&(n.node_x[q as usize] - x).abs())).unwrap()
}

/// A line over `stations`, running.
fn line(a: &mut TrackApi, stations: &[u32]) -> u32 {
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, stations, 4, 2, 0, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
    assert!(!a.line_broken(l), "line routed");
    l
}

/// An 8 km run of `tracks` west to east, a station (island platforms where `island`) at each of `xs`, a line over them.
fn run(tracks: u8, xs: &[f64], island: bool, crossovers: bool) -> (TrackApi, u32) {
    let mut a = api();
    a.set_auto_crossovers(crossovers);
    assert_eq!(a.add_route(&[free(0.0, 0.0), free(8000.0, 0.0)].concat(), &[], tracks, false), 0, "{}", a.issues());
    for (i, &x) in xs.iter().enumerate() {
        let e = edge_over(&a, x);
        let r = if island { a.add_station_as(3, e, x, 0.0, 200, format!("S{i}"), TEMPLATE_ISLAND, tracks, x, 0.0) } else { a.add_station(3, e, x, 0.0, 200, format!("S{i}")) };
        assert_eq!(r, 0, "station {i}: {}", a.issues());
    }
    let st: Vec<u32> = xs.iter().map(|&x| station_at(&a, x)).collect();
    let l = line(&mut a, &st);
    (a, l)
}

/// `[rows, rows x stride, points]` as rows and points.
fn unpack(v: &[f64], stride: usize) -> (Vec<&[f64]>, Vec<[f64; 2]>) {
    let n = v[0] as usize;
    let rows = v[1..1 + n * stride].chunks(stride).collect();
    let point_stride = if stride == LINE_STRIDE { LINE_PT_STRIDE } else { PT_STRIDE };
    let pts = v[1 + n * stride..].chunks(point_stride).map(|p| [p[0], p[1]]).collect();
    (rows, pts)
}

/// A row's points (its last two numbers: first point, count).
fn row_pts<'a>(row: &[f64], pts: &'a [[f64; 2]]) -> &'a [[f64; 2]] {
    let (first, count) = (row[row.len() - 2] as usize, row[row.len() - 1] as usize);
    &pts[first..first + count]
}

/// A line's routed rows (spine, turn, terminal and alt), its stroke rows left out (T-6004: they carry their lead
/// row's kind bits).
fn routed<'a>(rows: &[&'a [f64]]) -> Vec<&'a [f64]> {
    rows.iter().copied().filter(|r| r[8] as u32 & LINE_STROKE == 0).collect()
}

/// I5 over every line of `a`, the same three checks as `railPolylines.ts`'s `i5Breaks`: consecutive entries of one
/// chain (same line, run and branch) drawn more than `JOIN_M` apart, branches with neither end node on a spine of
/// their line, and stand points more than `STAND_M` off their line's routed rows on their own piece. Returns the joins checked
/// and every break as text.
pub(crate) fn i5_breaks(a: &TrackApi) -> (usize, Vec<String>) {
    let lv = a.line_polylines();
    let (all, pts) = unpack(&lv, LINE_STRIDE);
    for row in &all {
        assert!(row[7] - row[6] > SAME_S, "empty line row {row:?}");
    }
    let rows = routed(&all);
    let (mut joins, mut out) = (0, vec![]);
    let mut by_piece: std::collections::HashMap<(u32, u32), Vec<&[f64]>> = std::collections::HashMap::new();
    let mut spine_nodes: std::collections::HashMap<u32, std::collections::HashSet<u32>> = std::collections::HashMap::new();
    let mut branches: Vec<(u32, u32, u32, u32, u32)> = vec![];
    for (k, &q) in rows.iter().enumerate() {
        assert!(row_pts(q, &pts).len() >= 2, "entry {q:?}");
        let l = q[0] as u32;
        by_piece.entry((l, q[3] as u32)).or_default().push(q);
        if q[13] == -1.0 {
            let s = spine_nodes.entry(l).or_default();
            s.insert(q[11] as u32);
            s.insert(q[12] as u32);
        } else {
            let (run, br, na, nb) = (q[1] as u32, q[13] as u32, q[11] as u32, q[12] as u32);
            if let Some(last) = branches.last_mut().filter(|b| b.0 == l && b.1 == run && b.2 == br) {
                last.4 = nb;
            } else {
                branches.push((l, run, br, na, nb));
            }
        }
        if k > 0 {
            let p = rows[k - 1];
            if p[0] == q[0] && p[1] == q[1] && p[13] == q[13] {
                assert!(q[2] > p[2] || (q[2] == p[2] && q[3] == p[3]), "entries in order");
                let (end, start) = (*row_pts(p, &pts).last().unwrap(), row_pts(q, &pts)[0]);
                let gap = (end[0] - start[0]).hypot(end[1] - start[1]);
                if gap > JOIN_M {
                    out.push(format!("line {} node {}: run {} branch {} entry {} -> {} (pieces {} -> {}): {gap:.2} m apart", p[0], p[12], p[1], p[13], p[2], q[2], p[3], q[3]));
                }
                joins += 1;
            }
        }
    }
    for (l, run, br, first_a, last_b) in branches {
        let on_spine = spine_nodes.get(&l).is_some_and(|nodes| nodes.contains(&first_a) || nodes.contains(&last_b));
        if !on_spine {
            out.push(format!("line {l} node {first_a}: run {run} branch {br} ends ({first_a}, {last_b}) not on spine"));
        }
    }
    let sv = a.stop_stand_points();
    for s in sv.chunks(STAND_STRIDE) {
        let l = s[0] as u32;
        let p = [s[12], s[13]];
        let d = by_piece.get(&(l, s[10] as u32)).into_iter().flatten()
            .map(|r| dist_to(p, row_pts(r, &pts))).fold(f64::INFINITY, f64::min);
        if !(d <= STAND_M) {
            out.push(format!("line {l} node {}: run {} stop {} stands {d:.2} m off its line (piece {})", s[3], s[1], s[2], s[10]));
        }
    }
    (joins, out)
}

fn stroke_points<'a>(raw: &'a [f64], s: &[f64]) -> std::slice::ChunksExact<'a, f64> {
    let start = s[15] as usize * LINE_PT_STRIDE;
    raw[start..start + s[16] as usize * LINE_PT_STRIDE].chunks_exact(LINE_PT_STRIDE)
}

fn nearest_half(net: &Network, p: &[f64], [x, y]: [f64; 2]) -> [f64; 2] {
    let half = p[3] * TRACK_PITCH_M * net.k_at(p[1]) / 2.0;
    let d = half.copysign((x - p[0]) * p[4] + (y - p[1]) * p[5]);
    [p[0] + d * p[4], p[1] + d * p[5]]
}

fn dist_to_band(net: &Network, p: &[f64], q: &[f64], [x, y]: [f64; 2]) -> f64 {
    let (dx, dy) = (q[0] - p[0], q[1] - p[1]);
    let ll = dx * dx + dy * dy;
    let t = if ll > 0.0 { (((x - p[0]) * dx + (y - p[1]) * dy) / ll).clamp(0.0, 1.0) } else { 0.0 };
    let (cx, cy) = (p[0] + t * dx, p[1] + t * dy);
    let (ax, ay) = (p[4] + t * (q[4] - p[4]), p[5] + t * (q[5] - p[5]));
    let al = ax.hypot(ay);
    let (ax, ay) = if al > 0.0 { (ax / al, ay / al) } else { (p[4], p[5]) };
    let half = (p[3] + t * (q[3] - p[3])) * TRACK_PITCH_M * net.k_at(cy) / 2.0;
    let proj = ((x - cx) * ax + (y - cy) * ay).clamp(-half, half);
    let (u, v) = (cx + proj * ax, cy + proj * ay);
    (x - u).hypot(y - v) / net.k_at(y)
}

pub(crate) fn check_drawn_joins(a: &TrackApi, joins: &[(u32, u32, u32, u32)]) {
    let net = &a.w.net;
    let lv = a.line_polylines();
    let (all, pts) = unpack(&lv, LINE_STRIDE);
    let raw = &lv[1 + all.len() * LINE_STRIDE..];
    let rows = routed(&all);
    let end = |r: &[f64], last: bool| {
        let s = if r[14] < 0.0 { r } else {
            all.iter().copied().filter(|s| s[0] == r[0] && s[8] as u32 & LINE_STROKE != 0).nth(r[14] as usize).unwrap()
        };
        let rail = row_pts(r, &pts);
        let target = rail[if last { rail.len() - 1 } else { 0 }];
        let mut samples = stroke_points(raw, s);
        let first = samples.next().unwrap();
        let back = samples.next_back().unwrap_or(first);
        let dist = |p: &[f64]| (target[0] - p[0]).hypot(target[1] - p[1]);
        let p = if dist(back) < dist(first) { back } else { first };
        nearest_half(net, p, target)
    };
    let mut gaps = vec![];
    for &(l, run, from, to) in joins {
        let pair = rows.windows(2).find(|w| {
            w.iter().all(|r| r[0] == l as f64 && r[1] == run as f64 && r[13] < 0.0) && w[0][3] == from as f64 && w[1][3] == to as f64
        }).expect("consecutive spine rows");
        let ([x, y], [u, v]) = (end(pair[0], true), end(pair[1], false));
        gaps.push((from, to, (x - u).hypot(y - v) / net.k_at((y + v) / 2.0)));
    }
    eprintln!("drawn gaps in metres {gaps:?}");
    assert!(gaps.iter().all(|g| g.2 <= JOIN_M));
}

fn overlap_pts(net: &Network, row: &[f64], pts: &[[f64; 2]], start: f64, end: f64) -> Vec<[f64; 2]> {
    let poly = row_pts(row, pts);
    let rev = row[5] != 0.0;
    let total = row[7] - row[6];
    let mut dist = Vec::with_capacity(poly.len());
    dist.push(0.0);
    for w in poly.windows(2) {
        let d = (w[1][0] - w[0][0]).hypot(w[1][1] - w[0][1]) / net.k_at(0.5 * (w[0][1] + w[1][1]));
        dist.push(dist.last().unwrap() + d);
    }
    let scale = if *dist.last().unwrap() > 0.0 { total / dist.last().unwrap() } else { 1.0 };
    let at_s = |s: f64| {
        let target = if rev { row[7] - s } else { s - row[6] } / scale;
        let i = dist.partition_point(|&d| d < target).saturating_sub(1).min(poly.len() - 2);
        let seg = dist[i + 1] - dist[i];
        let t = if seg > 0.0 { ((target - dist[i]) / seg).clamp(0.0, 1.0) } else { 0.0 };
        [poly[i][0] + (poly[i + 1][0] - poly[i][0]) * t, poly[i][1] + (poly[i + 1][1] - poly[i][1]) * t]
    };
    let (first_s, last_s) = if rev { (end, start) } else { (start, end) };
    let mut out = vec![at_s(first_s)];
    for (&p, &d) in poly.iter().zip(&dist) {
        let s = if rev { row[7] - d * scale } else { row[6] + d * scale };
        if s > start + SAME_S && s < end - SAME_S {
            out.push(p);
        }
    }
    out.push(at_s(last_s));
    out
}

/// E19: every routed shape lies on exactly one stroke, including its moved ends.
fn check_strokes(net: &Network, all: &[&[f64]], pts: &[[f64; 2]], raw: &[f64], label: &str) {
    let mut lines: Vec<f64> = all.iter().map(|r| r[0]).collect();
    lines.dedup();
    for l in lines {
        let mine: Vec<&[f64]> = all.iter().copied().filter(|r| r[0] == l).collect();
        let strokes: Vec<&[f64]> = mine.iter().copied().filter(|r| r[8] as u32 & LINE_STROKE != 0).collect();
        let mut draws: Vec<Vec<&[f64]>> = vec![Vec::new(); strokes.len()];
        let paired = |r: &[f64]| r[14] >= 0.0 && strokes[r[14] as usize][8] as u32 & LINE_PAIR != 0;
        let frame_of = |r: &[f64]| {
            let e = r[3] as u32;
            let f = row_frame(net, e, 0.5 * (r[6] + r[7]));
            (f.map_or(e, |f| f.span.piece), f.map_or([r[6], r[7]], |f| f.host_window([r[6], r[7]])), f)
        };
        let own_span = |f: Option<RowFrame>, a: f64, b: f64| match f {
            None => (a, b),
            Some(f) => {
                let (x, y) = (f.to_single(a), f.to_single(b));
                (x.min(y), x.max(y))
            }
        };
        let off_in = |r: &[f64], f: Option<RowFrame>, s: f64| match f {
            None => net.track_off_at(r[3] as u32, r[4] as u8, s).own_line_m(),
            Some(f) => f.off_in_host(net, r[3] as u32, r[4] as u8, s),
        };
        let rows = routed(&mine);
        for (i, &r) in rows.iter().enumerate() {
            let ends = |q: &[f64]| {
                let p = row_pts(q, pts);
                [p[0], p[p.len() - 1]]
            };
            let (fe, fw, fr) = frame_of(r);
            if net.shares_line_stroke(fe) && !paired(r) {
                for &q in rows[..i].iter().filter(|q| !paired(q)) {
                    let (qe, qw, fq) = frame_of(q);
                    if qe != fe || (fr.is_some() && fq.is_some()) || (r[3] == q[3] && r[4] == q[4]) {
                        continue;
                    }
                    let (start, end) = (qw[0].max(fw[0]), qw[1].min(fw[1]));
                    let mid = (start + end) / 2.0;
                    if end - start <= SAME_S
                        || !neighbouring_in_frame(
                            net,
                            fe,
                            off_in(r, fr, mid),
                            fr.is_none().then_some(r[4] as u8),
                            off_in(q, fq, mid),
                            fq.is_none().then_some(q[4] as u8),
                            mid,
                        )
                    {
                        continue;
                    }
                    // Opposite rails may have different sample counts where just one follows a lead.
                    let (rs, re) = own_span(fr, start, end);
                    let (qs, qe_s) = own_span(fq, start, end);
                    let rp = overlap_pts(net, r, pts, rs, re);
                    let qp = overlap_pts(net, q, pts, qs, qe_s);
                    let fits = |a: &[[f64; 2]], b: &[[f64; 2]]| a.iter().all(|&p| dist_to(p, b) <= crate::track::params::PAIR_COVER_M * net.k_at(p[1]));
                    assert!(!(fits(&rp, &qp) && fits(&qp, &rp)), "{label}: missing pair stroke for {r:?} and {q:?}");
                }
            }
            let prior = rows[..i].iter().copied().filter(|q| q[3] == r[3] && same_window([q[6], q[7]], [r[6], r[7]]));
            for q in prior.filter(|q| q[4] == r[4]) {
                let mut other = ends(q);
                if q[5] != r[5] {
                    other.reverse();
                }
                if ends(r).into_iter().zip(other).all(|([x, y], [u, v])| (x - u).hypot(y - v) <= SAME_S * net.k_at(y)) {
                    assert!(r[14] >= 0.0 && r[14] == q[14], "{label}: two strokes for one shape: {r:?} and {q:?}");
                }
            }
            if r[14] < 0.0 {
                continue;
            }
            let s = strokes.get(r[14] as usize).unwrap_or_else(|| panic!("{label}: line {l}: row {r:?} names no stroke"));
            let (se, sw) = if s[3] == r[3] { (r[3] as u32, [r[6], r[7]]) } else { (fe, fw) };
            assert!(s[3] == se as f64 && (0..2).all(|k| (s[6 + k] - sw[k]).abs() < 2e-3), "{label}: line {l}: row {r:?} drawn by stroke {s:?} off its stretch");
            draws[r[14] as usize].push(r);
        }
        for (s, members) in strokes.iter().zip(draws) {
            let n = members.len();
            assert!(n >= 2 && s[14] == -1.0 && row_pts(s, pts).len() >= 2, "{label}: line {l}: stroke {s:?} draws {n} rows");
            let e = s[3] as u32;
            let mut host_keys: Vec<u8> = members.iter().filter(|r| r[3] as u32 == e).map(|r| r[4] as u8).collect();
            host_keys.sort_unstable();
            host_keys.dedup();
            let mut xo_rows: Vec<&[f64]> = members.iter().copied().filter(|r| r[3] as u32 != e).collect();
            xo_rows.sort_by_key(|r| r[3] as u32);
            xo_rows.dedup_by_key(|r| r[3] as u32);
            if s[8] as u32 & LINE_PAIR != 0 {
                let mid = (s[6] + s[7]) / 2.0;
                assert!(net.shares_line_stroke(e) && !host_keys.is_empty(), "{label}: invalid pair {s:?} host_keys={host_keys:?}");
                if host_keys.len() == 2 {
                    assert!(neighbouring_tracks(net, e, host_keys[0], host_keys[1], mid), "{label}: invalid pair {s:?} {host_keys:?}");
                    for &xr in &xo_rows {
                        let xf = row_frame(net, xr[3] as u32, 0.5 * (xr[6] + xr[7])).expect("absorbed member must be a crossover");
                        assert_eq!(xf.span.piece, e, "{label}: absorbed member {xr:?} is not a crossover of host {e}");
                    }
                } else {
                    assert_eq!(host_keys.len(), 1, "{label}: {s:?} draws host_keys={host_keys:?}");
                    assert_eq!(xo_rows.len(), 1, "{label}: {s:?} draws xo_rows={xo_rows:?}");
                    let xr = xo_rows[0];
                    let xf = row_frame(net, xr[3] as u32, 0.5 * (xr[6] + xr[7])).expect("xo member has frame");
                    assert_eq!(xf.span.piece, e);
                    assert!(
                        neighbouring_in_frame(net, e, net.track_off_at(e, host_keys[0], mid).own_line_m(), Some(host_keys[0]), xf.off_in_host(net, xr[3] as u32, xr[4] as u8, mid), None, mid),
                        "{label}: invalid host+xo pair {s:?} {host_keys:?} {xr:?}"
                    );
                }
            } else {
                assert_eq!(host_keys.len(), 1, "{label}: {s:?} draws {host_keys:?}");
                assert!(xo_rows.is_empty(), "{label}: non-pair {s:?} draws xo {xo_rows:?}");
            }
            let host_pair = (s[8] as u32 & LINE_PAIR != 0) && host_keys.len() == 2;
            let spts: Vec<&[f64]> = stroke_points(raw, s).collect();
            for r in members {
                let absorbed = host_pair && r[3] as u32 != e;
                for &[x, y] in row_pts(r, pts) {
                    let gap = if absorbed {
                        spts.windows(2).map(|w| dist_to_band(net, w[0], w[1], [x, y])).fold(f64::INFINITY, f64::min)
                    } else {
                        spts.iter()
                            .map(|p| {
                                let [u, v] = nearest_half(net, p, [x, y]);
                                (x - u).hypot(y - v) / net.k_at(y)
                            })
                            .fold(f64::INFINITY, f64::min)
                    };
                    assert!(gap <= SAME_S, "{label}: {r:?} misses {s:?} by {gap} m (absorbed={absorbed})");
                }
            }
        }
    }
}

/// I5 over every line of `a`: each chain's polyline joins within `JOIN_M` across consecutive entries; every branch has
/// at least one end node on a spine of its line; every stop of every run has a stand point within `STAND_M` of its
/// line's polyline and on a rail (`rail_polylines`); each track's rail passes through `track_pos_at`. Returns the
/// entries joined and the stand points checked.
pub(crate) fn check_i5(a: &TrackApi, label: &str) -> (usize, usize) {
    let net = &a.w.net;
    let rv = a.rail_polylines();
    let (rails, rpts) = unpack(&rv, RAIL_STRIDE);
    assert!(!rails.is_empty(), "{label}: rails");
    // every track's rail is where the sim puts the track (`track_pos_at`)
    for r in rails.iter().filter(|r| r[5] == RAIL_TRACK) {
        let (e, key) = (r[0] as u32, r[2] as u8);
        let poly = row_pts(r, &rpts);
        assert!(poly.len() >= 2, "{label}: rail {r:?}");
        let len = net.edge_len[e as usize];
        for f in [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0] {
            let (x, y, _) = net.track_pos_at(e, key, f * len);
            let d = dist_to([x, y], poly);
            assert!(d < 0.1, "{label}: piece {e} key {key} at {f}: {d} m off track_pos_at");
        }
    }
    let (joins, breaks) = i5_breaks(a);
    assert!(breaks.is_empty(), "{label}: {breaks:?}");
    let lv = a.line_polylines();
    let (all, pts) = unpack(&lv, LINE_STRIDE);
    let rows = routed(&all);
    check_strokes(net, &all, &pts, &lv[1 + all.len() * LINE_STRIDE..], label);
    let sv = a.stop_stand_points();
    let stands: Vec<&[f64]> = sv.chunks(STAND_STRIDE).collect();
    let all_rails: Vec<&[[f64; 2]]> = rails.iter().map(|r| row_pts(r, &rpts)).collect();
    for l in (0..net.line_count() as u32).filter(|&l| net.line_ok(l)) {
        let Some(ls) = a.drawn_run(l, 0) else { continue };
        let mine: Vec<&[f64]> = stands.iter().copied().filter(|s| s[0] == l as f64).collect();
        let want: usize = ls.runs.iter().take(ls.live_runs()).filter(|r| !r.segs.is_empty()).map(|r| r.stop_s.len()).sum();
        assert_eq!(mine.len(), want, "{label}: line {l}: a stand point per stop of each run");
        for s in mine {
            let p = [s[12], s[13]];
            let on_rail = all_rails.iter().map(|q| dist_to(p, q)).fold(f64::INFINITY, f64::min);
            assert!(on_rail <= JOIN_M, "{label}: line {l} run {} stop {}: stands {on_rail} m off any rail", s[1], s[2]);
            assert!(((s[14]).hypot(s[15]) - 1.0).abs() < 1e-6, "{label}: unit tangent");
            // the stand's entry is the spine entry `line_polylines` names (when on a spine)
            if s[9] >= 0.0 {
                let via = rows.iter()
                    .filter(|r| r[0] == l as f64 && r[1] == s[8] && r[2] == s[9] && r[13] == -1.0)
                    .min_by(|a, b| dist_to(p, row_pts(a, &pts)).total_cmp(&dist_to(p, row_pts(b, &pts))))
                    .expect("stand's entry");
                assert_eq!((via[3], via[4]), (s[10], s[11]), "{label}: stand on its entry's track");
                assert!(dist_to(p, row_pts(via, &pts)) <= JOIN_M, "{label}: stand on its entry");
            }
        }
    }
    (joins, stands.len())
}

/// Single track with passing loops at its stations: the single eases onto each loop's track, held at the joints.
#[test]
fn single_track_with_loops_joins_and_stands_on_its_rails() {
    let (a, _) = run(1, &[1000.0, 4000.0, 7000.0], false, false);
    let n = &a.w.net;    assert!((0..n.edge_count() as u32).any(|e| n.edge_ok(e) && n.edge_tracks[e as usize] == 1));
    assert!((0..n.edge_count() as u32).any(|e| n.edge_ok(e) && n.edge_tracks[e as usize] == 2), "loops");
    let (joins, stands) = check_i5(&a, "single+loops");
    assert!(joins >= 8 && stands >= 6, "{joins} {stands}");
}

/// Double track with auto crossovers at its ends and island platforms pushing the tracks apart (station spreads).
#[test]
fn double_track_with_islands_and_turnback_crossovers() {
    let (a, l) = run(2, &[800.0, 4000.0, 7200.0], true, true);
    let n = &a.w.net;
    assert!(!n.spread_all().pieces.is_empty(), "islands spread the tracks");
    assert!((0..n.edge_count() as u32).any(|e| n.edge_ok(e) && n.edge_tracks[e as usize] == 1), "crossovers laid");
    let (joins, stands) = check_i5(&a, "double+islands");
    assert!(joins >= 4 && stands >= 6, "{joins} {stands}");
    // the two runs stand on the two tracks at the middle station, facing opposite ways
    let sv = a.stop_stand_points();
    let mid: Vec<&[f64]> = sv.chunks(STAND_STRIDE).filter(|s| s[0] == l as f64 && s[2] == 1.0).collect();
    assert_eq!(mid.len(), 2);
    assert!((mid[0][13] - mid[1][13]).abs() > 3.0, "{mid:?}");
    assert!(mid[0][14] * mid[1][14] < 0.0, "{mid:?}");

    // A station on the joint at M leaves an empty path entry between the drawn halves in both directions.
    let mut s = crate::track::wasm::test_util::scenes::chain(api(), None);
    let m = crate::track::wasm::test_util::tool_station(&mut s.a, s.nodes[2], 200, "M");
    let l = line(&mut s.a, &[s.stations[0], m, s.stations[1]]);
    check_i5(&s.a, "double through node station");
    check_drawn_joins(&s.a, &[(l, 0, s.xm, s.my), (l, 1, s.my, s.xm)]);

    // Turnback crossovers can split the original pieces at M.
    line(&mut s.a, &[s.stations[0], m]);
    line(&mut s.a, &[m, s.stations[1]]);
    check_i5(&s.a, "double terminating at node station from both sides");
}

/// Line `l`'s rows of `a` and points: its stroke rows, and per stroke row the routed rows naming it.
fn strokes_of(a: &TrackApi, l: u32) -> (Vec<Vec<f64>>, Vec<Vec<Vec<f64>>>, Vec<[f64; 2]>) {
    let lv = a.line_polylines_of(&[l]);
    let (all, pts) = unpack(&lv, LINE_STRIDE);
    let strokes: Vec<Vec<f64>> = all.iter().filter(|r| r[8] as u32 & LINE_STROKE != 0).map(|r| r.to_vec()).collect();
    let members = (0..strokes.len()).map(|s| routed(&all).into_iter().filter(|r| r[14] == s as f64).map(|r| r.to_vec()).collect()).collect();
    (strokes, members, pts)
}

/// How many of line `l`'s stroke rows on piece `e` draw rows on both its tracks, and how many lie on the middle of the
/// two (`LINE_PAIR`).
fn both_track_strokes(a: &TrackApi, l: u32, e: u32) -> (usize, usize) {
    let (strokes, members, _) = strokes_of(a, l);
    let both = (0..strokes.len()).filter(|&s| strokes[s][3] == e as f64 && members[s].iter().any(|m| m[4] != members[s][0][4])).count();
    let pair = strokes.iter().filter(|s| s[3] == e as f64 && s[8] as u32 & LINE_PAIR != 0).count();
    (both, pair)
}

/// T-5878, T-6004 (E19): on `double_line()`, each plain two-way entry of the line between its stations is one stroke row
/// on the middle of the double's two rails, which both runs' rows over it name.
#[test]
fn t6004_two_way_plain_double_is_one_stroke_on_the_middle() {
    use crate::track::wasm::test_util::scenes::double_line;
    let s = double_line();
    let a = &s.a;
    let net = &a.w.net;
    let (strokes, members, pts) = strokes_of(a, s.line);
    let rv = a.rail_polylines();
    let (rails, rpts) = unpack(&rv, RAIL_STRIDE);
    let on_main: Vec<usize> = (0..strokes.len()).filter(|&i| strokes[i][3] == s.main as f64).collect();
    assert!(!on_main.is_empty(), "the line runs both ways over Mid's piece");
    for i in on_main {
        let (p, m) = (&strokes[i], &members[i]);
        assert!(p[8] as u32 & LINE_PAIR != 0 && p[13] == -1.0 && p[14] == -1.0, "a spine-led stroke over both tracks: {p:?}");
        assert!(m.len() == 2 && m[0][1] != m[1][1] && m[0][4] != m[1][4], "one row of each run, one per track: {m:?}");
        let piece_rails: Vec<&[[f64; 2]]> = rails.iter().filter(|r| r[5] == RAIL_TRACK && r[0] == p[3]).map(|r| row_pts(r, &rpts)).collect();
        assert_eq!(piece_rails.len(), 2, "a double's two rails");
        for q in row_pts(p, &pts) {
            for rail in &piece_rails {
                let d = dist_to(*q, rail) / net.k_at(q[1]);
                assert!((d - TRACK_PITCH_M / 2.0).abs() < 0.01, "stroke point {q:?} lies {d} m from a rail of piece {}", p[3]);
            }
        }
    }
    check_i5(a, "t6004-double-line");
}

fn check_straight_pair(net: &Network, p: &[f64], members: &[&[f64]], pts: &[[f64; 2]]) {
    // Compare at equal chainage even on the island taper.
    for r in members {
        let rail = row_pts(r, pts);
        let ab = rail.windows(2).find(|w| (w[0][0] - p[0]) * (w[1][0] - p[0]) <= 0.0).unwrap();
        let y = ab[0][1] + (ab[1][1] - ab[0][1]) * (p[0] - ab[0][0]) / (ab[1][0] - ab[0][0]);
        let d = (y - p[1]).abs() / net.k_at(p[1]);
        assert!((d - p[3] * TRACK_PITCH_M / 2.0).abs() < 0.01, "{p:?} is {d} m from its rail");
    }
}

#[test]
fn t6592_four_track_line_on_two_tracks_is_one_stroke() {
    let scene = crate::track::wasm::test_util::scenes::four_track_with_station_tracks(2);
    let net = &scene.a.w.net;
    assert_eq!(net.edge_tracks[scene.main as usize], 4);
    let mut pairs = 0;
    for line in [scene.local, scene.express] {
        let lv = scene.a.line_polylines_of(&[line]);
        let (all, pts) = unpack(&lv, LINE_STRIDE);
        let raw = &lv[1 + all.len() * LINE_STRIDE..];
        let rows: Vec<_> = routed(&all).into_iter().filter(|r| r[3] == scene.main as f64).collect();
        let strokes: Vec<_> = all.iter().copied().filter(|s| s[8] as u32 & LINE_STROKE != 0).collect();
        for (i, &r) in rows.iter().enumerate() {
            for &q in &rows[..i] {
                if r[4] == q[4] || !same_window([r[6], r[7]], [q[6], q[7]]) {
                    continue;
                }
                let shared = r[14] >= 0.0 && r[14] == q[14];
                if !neighbouring_tracks(net, scene.main, r[4] as u8, q[4] as u8, (r[6] + r[7]) / 2.0) {
                    assert!(!shared, "non-neighbours {r:?} {q:?}");
                    continue;
                }
                let ra = net.rail(scene.main, r[4] as u8);
                let rb = net.rail(scene.main, q[4] as u8);
                let fits = mid_chainages(&ra, &rb, r[6], r[7])
                    .iter()
                    .all(|&s| (ra.off_at(s).own_line_m() - rb.off_at(s).own_line_m()).abs() <= crate::track::params::PAIR_COVER_M);
                if !fits {
                    assert!(!shared, "wide stretch paired {r:?} {q:?}");
                    continue;
                }
                assert!(shared, "separate strokes {r:?} {q:?}");
                let s = strokes[r[14] as usize];
                assert_ne!(s[8] as u32 & LINE_PAIR, 0);
                for p in stroke_points(raw, s) {
                    check_straight_pair(net, p, &[r, q], &pts);
                }
                pairs += 1;
            }
        }
    }
    assert!(pairs > 0, "expected neighbouring tracks on the four-track piece");
    check_i5(&scene.a, "t6592-four-track");
}

#[test]
fn t7147_pushed_apart_double_pairs_only_where_one_stroke_covers() {
    use crate::track::wasm::test_util::{at_node, ends, node_near};

    let mut a = api();
    a.set_auto_crossovers(true);
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(2500.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    let n1 = node_near(&a, 2500.0, 0.0);
    assert_eq!(a.add_route(&ends(at_node(&a, n1), free(5500.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    let n2 = node_near(&a, 5500.0, 0.0);
    assert_eq!(a.add_route(&ends(at_node(&a, n2), free(8000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    let e0 = edge_over(&a, 800.0);
    assert_eq!(a.add_station(3, e0, 800.0, 0.0, 200, "S0".into()), 0, "{}", a.issues());
    let e1 = edge_over(&a, 4000.0);
    assert_eq!(a.add_station_as(3, e1, 4000.0, 0.0, 200, "S1".into(), TEMPLATE_ISLAND, 2, 4000.0, 0.0), 0, "{}", a.issues());
    let e2 = edge_over(&a, 7200.0);
    assert_eq!(a.add_station(3, e2, 7200.0, 0.0, 200, "S2".into()), 0, "{}", a.issues());
    let st: Vec<u32> = [800.0, 4000.0, 7200.0].into_iter().map(|x| station_at(&a, x)).collect();
    let l = line(&mut a, &st);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let net = &a.w.net;
    let lv = a.line_polylines_of(&[l]);
    let (all, _) = unpack(&lv, LINE_STRIDE);
    let raw = &lv[1 + all.len() * LINE_STRIDE..];
    let rows = routed(&all);
    let piece = edge_over(&a, 4000.0);
    assert!(net.spread_all().pieces.contains(&piece));
    let strokes: Vec<_> = all.iter().copied().filter(|s| s[8] as u32 & LINE_STROKE != 0).collect();

    // On the 2500-5500 piece, the plain stretches (gap <= PAIR_COVER_M) pair into LINE_PAIR strokes while
    // the spread stretch around the island (gap > PAIR_COVER_M, up to 10 m) stays one row per track,
    // each sending half its gap toward the double's two-rail middle.
    let spread_rows: Vec<_> = rows.iter().copied().filter(|r| r[3] == piece as f64).collect();
    assert!(!spread_rows.is_empty(), "line should run on spread piece {piece}");
    let recs = net.edge_recs[piece as usize].recs();
    assert_eq!(recs.len(), 2);
    let r0 = net.rail(piece, recs[0].key);
    let r1 = net.rail(piece, recs[1].key);
    let mut saw_spread_plain_pair = false;
    let mut saw_wide = false;
    for r in &spread_rows {
        let is_pair = r[14] >= 0.0 && strokes[r[14] as usize][8] as u32 & LINE_PAIR != 0;
        let mid_s = 0.5 * (r[6] + r[7]);
        let mid_gap = (r0.off_at(mid_s).own_line_m() - r1.off_at(mid_s).own_line_m()).abs();
        if mid_gap <= crate::track::params::PAIR_COVER_M {
            assert!(is_pair, "plain stretch of spread piece (mid_gap={mid_gap:.2}) should pair: {r:?}");
            saw_spread_plain_pair = true;
        } else {
            assert!(!is_pair, "wide stretch of spread piece (mid_gap={mid_gap:.2}) must not pair: {r:?}");
            let key = r[4] as u8;
            let (own_rail, other_rail) = if recs[0].key == key { (&r0, &r1) } else { (&r1, &r0) };
            for p in stroke_points(raw, r) {
                let s = net.project(piece, p[0], p[1]).0;
                let want = 0.5 * (other_rail.off_at(s).own_line_m() - own_rail.off_at(s).own_line_m());
                assert!((p[6] - want).abs() < 0.05, "spread row at s={s:.1} shared_mid {} != {want}", p[6]);
                if want.abs() > 4.5 {
                    saw_wide = true;
                }
            }
        }
    }
    assert!(saw_spread_plain_pair, "expected paired plain stretches on the 2500-5500 piece");
    assert!(saw_wide, "spread piece should reach ~5 m half-gap at the island");

    // Plain 4 m double pieces between the terminal crossovers and the spread piece still pair into LINE_PAIR strokes.
    let mut saw_plain_pair = false;
    for x in [1800.0, 6200.0] {
        let pe = edge_over(&a, x);
        assert!(!net.spread_all().pieces.contains(&pe), "piece {pe} at x={x} should be a plain double");
        let plain_rows: Vec<_> = rows.iter().copied().filter(|r| r[3] == pe as f64).collect();
        assert!(!plain_rows.is_empty(), "line should run on plain piece {pe}");
        for r in plain_rows {
            assert!(r[14] >= 0.0 && strokes[r[14] as usize][8] as u32 & LINE_PAIR != 0, "plain double row should pair: {r:?}");
            saw_plain_pair = true;
        }
    }
    assert!(saw_plain_pair, "expected paired rows on plain double pieces");
    check_i5(&a, "t7147-islands");

    // A crossover bridging a 12 m wide double (> PAIR_COVER_M) stays one unbroken single-track stroke with no I5 break.
    {
        use crate::track::wasm::test_util::draw_xo;
        let mut b = api();
        b.set_auto_crossovers(true);
        assert_eq!(b.add_route(&ends(free(0.0, 0.0), free(3000.0, 0.0)), &[], 4, false), 0, "{}", b.issues());
        let e = edge_over(&b, 1500.0);
        // Delete the two inner tracks (+2, -2) so the remaining double sits 12 m apart (+6, -6).
        assert_eq!(b.delete_tracks(&[e, e], &[1, 2]), 0, "{}", b.issues());
        assert_eq!(b.set_tracks_way(&[e, e], &[0, 1], &[2, 1]), 0, "{}", b.issues());
        assert_eq!(b.add_station(3, e, 300.0, 0.0, 120, "S0".into()), 0, "{}", b.issues());
        assert_eq!(b.add_station(3, e, 2700.0, 0.0, 120, "S1".into()), 0, "{}", b.issues());
        assert_eq!(b.construct_all(), 0, "{}", b.issues());
        let xo = draw_xo(&mut b, 1000.0, 6.0, 1150.0, -6.0);
        assert_eq!(b.construct_all(), 0, "{}", b.issues());
        let (s0, s1) = (station_at(&b, 300.0), station_at(&b, 2700.0));
        let lx = line(&mut b, &[s0, s1]);
        assert_eq!(b.construct_all(), 0, "{}", b.issues());
        let lv = b.line_polylines_of(&[lx]);
        let (all, _) = unpack(&lv, LINE_STRIDE);
        let strokes: Vec<_> = all.iter().copied().filter(|s| s[8] as u32 & LINE_STROKE != 0).collect();
        let on_xo: Vec<_> = routed(&all).into_iter().filter(|r| r[3] as u32 == xo).collect();
        assert!(!on_xo.is_empty(), "line should use 12 m wide-double crossover {xo}");
        let xo_len = b.w.net.edge_len[xo as usize];
        for r in &on_xo {
            let is_pair = r[14] >= 0.0 && strokes[r[14] as usize][8] as u32 & LINE_PAIR != 0;
            assert!(!is_pair, "wide-double crossover must not pair: {r:?}");
            assert!((r[6] - 0.0).abs() < SAME_S && (r[7] - xo_len).abs() < SAME_S, "wide-double crossover must stay unbroken: {r:?} (len={xo_len})");
        }
        check_i5(&b, "t7156-wide-double-crossover");
    }
}

/// T-6004 (E19): on a built double with one track still in the blueprint, a line over both tracks keeps a stroke on each,
/// the planned one blueprint.
#[test]
fn t6004_double_with_a_planned_track_keeps_a_stroke_per_track() {
    use crate::track::wasm::test_util::scenes::double_line;
    let s = double_line();
    let mut a = s.a;
    let e = s.main;
    let mut d = a.w.net.edge_data(e).unwrap();
    if let Some(r) = d.tracks.recs_mut().into_iter().next() {
        r.planned = true;
    }
    assert_eq!(a.run(lay_piece(&a.w.net, e, d)), 0, "{}", a.issues());
    let net = &a.w.net;
    assert!(net.edge_planned(e) && !net.shares_line_stroke(e), "premise: piece {e} has a planned track");
    let planned = net.edge_recs[e as usize].recs()[0].key as f64;
    let lv = a.line_polylines_of(&[s.line]);
    let (all, _) = unpack(&lv, LINE_STRIDE);
    let rows: Vec<&[f64]> = routed(&all).into_iter().filter(|r| r[3] == e as f64).collect();
    assert!(rows.iter().any(|r| r[4] == planned) && rows.iter().any(|r| r[4] != planned), "premise: the line runs both tracks of piece {e}: {rows:?}");
    assert!(rows.iter().filter(|r| r[4] == planned).all(|r| r[8] as u32 & LINE_BLUEPRINT != 0), "the planned track's rows are blueprint");
    assert_eq!(both_track_strokes(&a, s.line, e), (0, 0), "a stroke per track");
    check_i5(&a, "t6004-planned");
}

/// T-5857 (R37): `station_slot_offs` and `preview_station_pick`'s offset column match the drawn rails from `rail_polylines_of`
/// within 1 cm on eased track, node stations, and pushed-apart four-track stations.
#[test]
fn t5857_station_offsets_are_the_drawn_rails() {
    use crate::track::params::PLATFORM_MIN;
    use crate::track::wasm::stations::{STATION_PICK_HEADER, STATION_PICK_STRIDE, TEMPLATE_SIDE};
    use crate::track::wasm::test_util::scenes::{eased_joint, four_track, joint_station};

    // 1. Eased double (12 m narrowing to 4 m): pick and placed station offsets match the drawn rails
    let ej = eased_joint();
    let mut a = ej.a;
    let piece = ej.narrow_piece;
    let len = a.w.net.edge_len[piece as usize];
    // Sample inside the ease just beyond the minimum platform's 31 m clearance.
    let plat = PLATFORM_MIN;
    let s_mid = (311..400)
        .map(|i| i as f64 * 0.1)
        .find(|&s| {
            s <= len - 31.1 && {
                let offs = a.w.net.slot_offs_m(piece, s);
                offs.len() == 2 && (offs[0] - offs[1]).abs() > 5.0 && (offs[0] - offs[1]).abs() < 11.0
            }
        })
        .expect("an eased chainage on narrow_piece clear of the taper joint with spacing between 5 and 11 m");
    let (mx, my, th) = crate::track::geom::pos_at(a.w.net.edge_pieces(piece), s_mid);
    let pick = crate::track::wasm::test_util::pick_rows(&mut a, piece, mx, my, plat, TEMPLATE_SIDE, 2, mx, my);
    assert!(!pick.is_empty(), "preview_station_pick accepted on eased double at s={s_mid}");
    let pick_offs: Vec<f64> = pick[STATION_PICK_HEADER..].chunks(STATION_PICK_STRIDE).map(|r| r[6]).collect();
    assert_eq!(pick_offs.len(), 2, "two pick rows: {pick_offs:?}");

    let before: std::collections::BTreeSet<u32> = (0..a.w.net.node_count() as u32).filter(|&n| a.w.net.node_ok(n)).collect();
    let r = a.add_station_as(3, piece, mx, my, plat, "Eased".into(), TEMPLATE_SIDE, 2, mx, my);
    assert_eq!(r, 0, "place eased station: {}", a.issues());
    let st = (0..a.w.net.node_count() as u32)
        .find(|&n| a.w.net.node_ok(n) && !before.contains(&n) && a.w.net.platform_len(n) > 0)
        .expect("placed eased station");
    let st_offs = a.station_slot_offs(st);
    assert_eq!(st_offs.len(), 2, "two slot offsets: {st_offs:?}");
    assert!(
        (st_offs[0] - 2.0).abs() > 0.5 && (st_offs[1] + 2.0).abs() > 0.5,
        "eased station offsets differ from +-2 m by >0.5 m: {st_offs:?}"
    );
    for (slot, (&so, &po)) in st_offs.iter().zip(&pick_offs).enumerate() {
        assert!((so - po).abs() < 0.01, "slot {slot}: station_slot_offs {so} vs pick {po}");
    }
    let assert_offs_match_rails = |api: &TrackApi, station: u32, label: &str| {
        let offs = api.station_slot_offs(station);
        let (st_piece, st_s) = api.w.net.slot_place(station).expect("slot_place for station");
        let (cx, cy, cth) = crate::track::geom::pos_at(api.w.net.edge_pieces(st_piece), st_s);
        let (tx, ty) = (cth.cos(), cth.sin());
        let (nx, ny) = (-cth.sin(), cth.cos());
        let k = api.w.net.k_at(cy);
        let rv = api.rail_polylines_of(&[st_piece]);
        let (rrows, rpts) = unpack(&rv, RAIL_STRIDE);
        assert_eq!(rrows.len(), offs.len(), "{label}: rail polyline count matches slot count");
        for row in &rrows {
            let slot = row[3] as usize;
            let seg = row_pts(row, &rpts);
            let mut lat = None;
            for w in seg.windows(2) {
                let d0 = (w[0][0] - cx) * tx + (w[0][1] - cy) * ty;
                let d1 = (w[1][0] - cx) * tx + (w[1][1] - cy) * ty;
                if (d0 <= 0.0 && d1 >= 0.0) || (d0 >= 0.0 && d1 <= 0.0) {
                    let t = if (d1 - d0).abs() < 1e-12 { 0.0 } else { -d0 / (d1 - d0) };
                    let px = w[0][0] + (w[1][0] - w[0][0]) * t;
                    let py = w[0][1] + (w[1][1] - w[0][1]) * t;
                    lat = Some(((px - cx) * nx + (py - cy) * ny) / k);
                    break;
                }
            }
            let rail_off = lat.expect("rail crosses station middle");
            assert!(
                (offs[slot] - rail_off).abs() < 0.01,
                "{label} slot {slot}: station_slot_offs {} vs drawn rail {rail_off}",
                offs[slot]
            );
        }
    };
    let _ = th;
    assert_offs_match_rails(&a, st, "eased_joint");

    // 2. Joint station: Mid has 3 offsets equal to slot_offs_at(xm, end)
    let ns = joint_station();
    let (ns_e, ns_s) = ns.a.w.net.slot_place(ns.mid).expect("slot_place for Mid");
    let ns_offs = ns.a.station_slot_offs(ns.mid);
    assert_eq!(ns_offs.len(), 3, "Mid has 3 slot offsets: {ns_offs:?}");
    let expected_ns = ns.a.w.net.slot_offs_m(ns.xm, if ns_e == ns.xm { ns_s } else { ns.a.w.net.edge_len[ns.xm as usize] });
    for (i, (&got, &exp)) in ns_offs.iter().zip(&expected_ns).enumerate() {
        assert!((got - exp).abs() < 1e-9, "joint_station Mid slot {i}: {got} vs {exp}");
    }

    // 3. Four-track pushed-apart station: B's offsets equal slot_offs_at(main, mid) and match drawn rails
    let ft = four_track();
    let (ft_e, ft_s) = ft.a.w.net.slot_place(ft.st_b).expect("slot_place for B");
    assert_eq!(ft_e, ft.main);
    let ft_offs = ft.a.station_slot_offs(ft.st_b);
    let expected_ft = ft.a.w.net.slot_offs_m(ft.main, ft_s);
    assert_eq!(ft_offs, expected_ft, "four_track B offsets match slot_offs_at(main, mid)");
    assert_offs_match_rails(&ft.a, ft.st_b, "four_track B");
}

/// T-5881: `preview_route_pieces` samples each drawn track at the exact same chainages and points as `rail_polylines_in`
/// (both read `Rail`), verified on an eased piece (`eased_joint().narrow_piece`) and a spread piece (`four_track().main`).
#[test]
fn t5881_ghost_is_the_rails() {
    use super::draw::preview_route_pieces;
    use crate::track::wasm::test_util::scenes::{eased_joint, four_track};

    let check = |net: &Network, e: u32, label: &str| {
        let (pts, speeds, _, _) = preview_route_pieces(net, &[e]);
        let n_pts = pts.len() / PT_STRIDE;
        assert!(n_pts >= 2, "{label}: ghost has points");
        assert_eq!(speeds.len() + 1, n_pts, "{label}: one speed per segment");
        let mut ghost: Vec<Vec<[f64; 3]>> = vec![vec![]];
        for i in 0..n_pts {
            ghost.last_mut().unwrap().push([pts[i * 3], pts[i * 3 + 1], pts[i * 3 + 2]]);
            if i < speeds.len() && speeds[i] < 0.0 {
                ghost.push(vec![]);
            }
        }
        let buf = rail_polylines_in(net, &[e]);
        let n_rows = buf[0] as usize;
        let pts_off = 1 + n_rows * RAIL_STRIDE;
        let mut rails: Vec<Vec<[f64; 3]>> = vec![];
        for r in 0..n_rows {
            let row = &buf[1 + r * RAIL_STRIDE..1 + (r + 1) * RAIL_STRIDE];
            if row[5] != RAIL_TRACK {
                continue;
            }
            let (first, count) = (row[9] as usize, row[10] as usize);
            let mut tr_pts = Vec::with_capacity(count);
            for k in 0..count {
                let p = pts_off + (first + k) * PT_STRIDE;
                tr_pts.push([buf[p], buf[p + 1], buf[p + 2]]);
            }
            rails.push(tr_pts);
        }
        assert_eq!(ghost.len(), rails.len(), "{label}: same number of drawn tracks");
        for (ti, (g, r)) in ghost.iter().zip(&rails).enumerate() {
            assert_eq!(g.len(), r.len(), "{label} track {ti}: same point count ({} vs {})", g.len(), r.len());
            for (pi, (gp, rp)) in g.iter().zip(r).enumerate() {
                let d = ((gp[0] - rp[0]).powi(2) + (gp[1] - rp[1]).powi(2) + (gp[2] - rp[2]).powi(2)).sqrt();
                assert!(d < 1e-6, "{label} track {ti} pt {pi}: gap {d:.3e} m ({gp:?} vs {rp:?})");
            }
        }
    };

    let ej = eased_joint();
    check(&ej.a.w.net, ej.narrow_piece, "eased_joint.narrow_piece");
    let ft = four_track();
    check(&ft.a.w.net, ft.main, "four_track.main");
}

/// T-7008 (E19): a double where a one-way stop cuts only one track's entry still pairs every row on
/// that piece into non-overlapping `LINE_PAIR` strokes covering the piece window.
#[test]
fn t7008_double_cut_on_one_track_is_one_pair() {
    use crate::track::wasm::test_util::scenes::double_line;
    let mut s = double_line();
    assert_eq!(s.a.one_way_stop(s.line, s.mid), 0, "{}", s.a.issues());
    let lv = s.a.line_polylines_of(&[s.line]);
    let (all, _) = unpack(&lv, LINE_STRIDE);
    let strokes: Vec<&[f64]> = all.iter().copied().filter(|r| r[8] as u32 & LINE_STROKE != 0).collect();
    let on_main: Vec<&[f64]> = routed(&all).into_iter().filter(|r| r[3] == s.main as f64).collect();
    assert!(on_main.len() >= 4, "cut double should have split rows on both tracks: {on_main:?}");
    let mut pair_wins: Vec<[f64; 2]> = vec![];
    for r in &on_main {
        assert!(r[14] >= 0.0, "every row on main should name a stroke: {r:?}");
        let st = strokes[r[14] as usize];
        assert_ne!(st[8] as u32 & LINE_PAIR, 0, "every row on main should name a LINE_PAIR stroke: {r:?} -> {st:?}");
    }
    for st in strokes.iter().filter(|st| st[3] == s.main as f64) {
        assert_ne!(st[8] as u32 & LINE_PAIR, 0);
        pair_wins.push([st[6], st[7]]);
    }
    pair_wins.sort_by(|a, b| a[0].total_cmp(&b[0]));
    assert_eq!(pair_wins.len(), 2, "two abutting pair strokes across the one-way stop: {pair_wins:?}");
    assert!((pair_wins[0][1] - pair_wins[1][0]).abs() < SAME_S, "pair strokes should abut without overlap or gap: {pair_wins:?}");
    let piece_lo = on_main.iter().map(|r| r[6]).fold(f64::INFINITY, f64::min);
    let piece_hi = on_main.iter().map(|r| r[7]).fold(f64::NEG_INFINITY, f64::max);
    assert!((pair_wins[0][0] - piece_lo).abs() < SAME_S && (pair_wins[1][1] - piece_hi).abs() < SAME_S, "pair strokes should cover the piece window: {pair_wins:?} vs [{piece_lo}, {piece_hi}]");
    check_i5(&s.a, "t7008-one-way-stop");

    // T-7021 (E19): a line taking a crossover single in one direction and its host track in the other draws as one LINE_PAIR stroke
    // once built, while an unbuilt blueprint crossover stays separate and keeps its blueprint flag.
    use crate::track::wasm::test_util::{draw_xo, scenes::straight};
    let mut xs = straight(2, 3000.0, &[(300.0, "A"), (2700.0, "B")]);
    assert_eq!(xs.a.construct_all(), 0, "{}", xs.a.issues());
    xs.a.set_auto_crossovers(true);
    let xo = draw_xo(&mut xs.a, 450.0, 2.0, 520.0, -2.0);
    let line = xs.a.new_line_id();
    assert_eq!(xs.a.set_line_with_trains(line, &[xs.stations[0], xs.stations[1]], 6, 4, 2, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", xs.a.issues());
    {
        let lv = xs.a.line_polylines_of(&[line]);
        let (all, _) = unpack(&lv, LINE_STRIDE);
        let on_xo: Vec<&[f64]> = routed(&all).into_iter().filter(|r| r[3] == xo as f64).collect();
        assert!(!on_xo.is_empty(), "line should use blueprint crossover {xo}");
        for r in &on_xo {
            assert_ne!(r[8] as u32 & LINE_BLUEPRINT, 0, "unbuilt crossover should stay blueprint: {r:?}");
            assert!(r[14] < 0.0, "unbuilt crossover should not pair with built host: {r:?}");
        }
    }
    assert_eq!(xs.a.construct_all(), 0, "{}", xs.a.issues());
    let host = xs.a.w.net.crossover(xo).and_then(|r| r.only_host()).expect("crossover host");
    let lv = xs.a.line_polylines_of(&[line]);
    let (all, pts) = unpack(&lv, LINE_STRIDE);
    let strokes: Vec<&[f64]> = all.iter().copied().filter(|r| r[8] as u32 & LINE_STROKE != 0).collect();
    let rows = routed(&all);
    let on_xo: Vec<&[f64]> = rows.iter().copied().filter(|r| r[3] == xo as f64).collect();
    let on_host: Vec<&[f64]> = rows.iter().copied().filter(|r| r[3] == host as f64).collect();
    assert!(!on_xo.is_empty() && !on_host.is_empty(), "line should use crossover {xo} and host {host}: xo={on_xo:?} host={on_host:?}");
    let sid = on_xo[0][14] as usize;
    assert!(on_xo[0][14] >= 0.0, "crossover row should name a stroke: {:?}", on_xo[0]);
    for r in on_xo.iter().chain(&on_host) {
        assert_eq!(r[14] as usize, sid, "crossover and host rows should share one stroke: {r:?}");
    }
    let st = strokes[sid];
    assert_ne!(st[8] as u32 & LINE_PAIR, 0, "shared stroke should be LINE_PAIR: {st:?}");
    assert_eq!(st[3] as u32, host, "pair stroke should carry host piece: {st:?}");
    let st_pts = row_pts(st, &pts);
    let (st_a, st_b) = (st_pts[0], st_pts[st_pts.len() - 1]);
    let net = &xs.a.w.net;
    for end_pt in [st_a, st_b] {
        let near = strokes.iter().enumerate().any(|(i, other)| {
            if i == sid {
                return false;
            }
            let op = row_pts(other, &pts);
            [op[0], op[op.len() - 1]].iter().any(|p| (p[0] - end_pt[0]).hypot(p[1] - end_pt[1]) / net.k_at(end_pt[1]) <= SAME_S)
        });
        assert!(near, "pair stroke end {end_pt:?} should meet adjacent stroke within SAME_S");
    }
    check_i5(&xs.a, "t7021-crossover-pair");
}

#[test]
fn t7025_rows_send_shared_middle() {
    use crate::track::drawn::SHARED_MID_FADE_M;
    use crate::track::wasm::test_util::{ends, node_near, scenes};

    fn raw_of(lv: &[f64]) -> (Vec<&[f64]>, &[f64]) {
        let n = lv[0] as usize;
        (lv[1..1 + n * LINE_STRIDE].chunks(LINE_STRIDE).collect(), &lv[1 + n * LINE_STRIDE..])
    }

    // 1. Two one-way single legs drawn from picked tracks of doubles (her Leeds split shape).
    {
        let mut a = api();
        assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(2000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
        assert_eq!(a.add_route(&ends(free(4000.0, 0.0), free(6000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
        let (j0, j1) = (node_near(&a, 2000.0, 0.0), node_near(&a, 4000.0, 0.0));
        scenes::one_way_legs(&mut a, j0, j1, 3000.0, 200.0);
        let legs: Vec<u32> = (0..a.w.net.edge_count() as u32)
            .filter(|&e| a.w.net.edge_ok(e) && a.w.net.edge_tracks[e as usize] == 1)
            .collect();
        assert_eq!(legs.len(), 2);
        let east = |net: &Network, e: u32, w: u8| {
            (net.node_x[net.edge_a[e as usize] as usize] < net.node_x[net.edge_b[e as usize] as usize]) == (w == 1)
        };
        for (k, &e) in legs.iter().enumerate() {
            let w = if east(&a.w.net, e, 1) == (k == 0) { 1 } else { 2 };
            assert_eq!(a.set_edge_oneway(e, w), 0, "{}", a.issues());
        }
        let e0 = edge_over(&a, 1000.0);
        assert_eq!(a.add_station(3, e0, 1000.0, 0.0, 120, "S0".into()), 0, "{}", a.issues());
        let e1 = edge_over(&a, 5000.0);
        assert_eq!(a.add_station(3, e1, 5000.0, 0.0, 120, "S1".into()), 0, "{}", a.issues());
        let (s0, s1) = (station_at(&a, 1000.0), station_at(&a, 5000.0));
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        let l = line(&mut a, &[s0, s1]);
        let lv = a.line_polylines_of(&[l]);
        let (all, raw) = raw_of(&lv);
        let net = &a.w.net;
        for &leg in &legs {
            let rows: Vec<&[f64]> = routed(&all).into_iter().filter(|r| r[3] as u32 == leg).collect();
            assert!(!rows.is_empty(), "line should run on leg {leg}");
            let r = rows[0];
            let rail = net.rail(leg, r[4] as u8);
            let len = rail.len();
            let pts: Vec<&[f64]> = stroke_points(raw, r).collect();
            assert!(pts.len() >= 3);
            let (first, last) = (pts[0], pts[pts.len() - 1]);
            // Both doubles sit at y = +-2 m (two-rail mean y = 0), so each leg pulls 2 m toward y = 0 along its across normal.
            let want_at = |p: &[f64]| -p[1].signum() * p[5].signum() * 2.0;
            let (want_first, want_last) = (want_at(first), want_at(last));
            assert!((first[6] - want_first).abs() < 1e-6, "leg {leg} start shared_mid {} != {want_first}", first[6]);
            assert!((last[6] - want_last).abs() < 1e-6, "leg {leg} end shared_mid {} != {want_last}", last[6]);
            let mut saw_zero = false;
            for p in &pts {
                let s = net.project(leg, p[0], p[1]).0;
                if s > SHARED_MID_FADE_M + 1.0 && s < len - SHARED_MID_FADE_M - 1.0 {
                    assert!(p[6].abs() < 1e-9, "leg {leg} past 30 m at s={s:.1} should be 0, got {}", p[6]);
                    saw_zero = true;
                }
            }
            assert!(saw_zero, "leg {leg} should have points past 30 m");
        }
    }

    // 2. Single off a double (end ramp): single meets the double on its two-rail mean (y = 0), so it sends 0 at the joint.
    {
        let sc = scenes::single_off_double(None);
        let lv = sc.a.line_polylines_of(&[sc.line]);
        let (all, raw) = raw_of(&lv);
        let net = &sc.a.w.net;
        let rows: Vec<&[f64]> = routed(&all).into_iter().filter(|r| r[3] as u32 == sc.single).collect();
        assert!(!rows.is_empty(), "single_off_double should have rows on single");
        let joint_end = if net.edge_a[sc.single as usize] == sc.joint { 0.0 } else { net.edge_len[sc.single as usize] };
        let mut saw_joint = false;
        for r in rows {
            let pts: Vec<&[f64]> = stroke_points(raw, r).collect();
            let at_start = (r[6] - joint_end).abs() < 1.0;
            let at_end = (r[7] - joint_end).abs() < 1.0;
            if at_start || at_end {
                let p = if (at_start && r[5] == 0.0) || (at_end && r[5] == 1.0) { pts[0] } else { pts[pts.len() - 1] };
                assert!(p[6].abs() < 1e-6, "single_off_double joint shared_mid {} != 0.0", p[6]);
                saw_joint = true;
            }
        }
        assert!(saw_joint, "single_off_double should visit the joint");
    }

    // 3. Double line with a one-way stop: one-track rows on the 2-track piece send +-2 m, pair rows send 0.
    {
        let mut sc = scenes::double_line();
        assert_eq!(sc.a.one_way_stop(sc.line, sc.mid), 0, "{}", sc.a.issues());
        let lv = sc.a.line_polylines_of(&[sc.line]);
        let (all, raw) = raw_of(&lv);
        let net = &sc.a.w.net;
        let mut saw_one_track = false;
        let mut saw_pair = false;
        for r in &all {
            let flags = r[8] as u32;
            let e = r[3] as u32;
            if net.edge_tracks[e as usize] != 2 {
                continue;
            }
            if flags & LINE_PAIR != 0 {
                saw_pair = true;
                for p in stroke_points(raw, r) {
                    assert!(p[6].abs() < 1e-9, "pair row must send 0, got {}", p[6]);
                }
            } else if flags & LINE_STROKE == 0 {
                let rail = net.rail(e, r[4] as u8);
                let off = rail.off_at(0.5 * (r[6] + r[7])).own_line_m();
                if (off.abs() - 2.0).abs() < 0.1 {
                    saw_one_track = true;
                    let pts: Vec<&[f64]> = stroke_points(raw, r).collect();
                    let mid_pt = pts[pts.len() / 2];
                    assert!((mid_pt[6].abs() - 2.0).abs() < 0.1, "2-track one-track row should send +-2, got {}", mid_pt[6]);
                }
            }
        }
        assert!(saw_one_track && saw_pair, "double_line should have both one-track ({saw_one_track}) and pair ({saw_pair}) rows");
    }

    // 4. Four-track piece: always sends 0.
    {
        let sc = scenes::four_track();
        let lv = sc.a.line_polylines_of(&[sc.local, sc.express]);
        let (all, raw) = raw_of(&lv);
        let net = &sc.a.w.net;
        let mut saw_four = false;
        for r in &all {
            if net.edge_tracks[r[3] as usize] == 4 {
                saw_four = true;
                for p in stroke_points(raw, r) {
                    assert!(p[6].abs() < 1e-9, "4-track piece must send 0, got {}", p[6]);
                }
            }
        }
        assert!(saw_four, "four_track should have rows on 4-track pieces");
    }
}

#[test]
fn t7087_crossover_row_sends_host_middle() {
    use crate::track::drawn::SHARED_MID_FADE_M;
    use crate::track::wasm::test_util::{draw_xo, scenes::straight};

    let mut xs = straight(2, 3000.0, &[(300.0, "A"), (2700.0, "B")]);
    assert_eq!(xs.a.construct_all(), 0, "{}", xs.a.issues());
    xs.a.set_auto_crossovers(true);
    // 100 m crossover (> 2 * SHARED_MID_FADE_M) so interior points past 30 m from both ends still pull toward the host double's middle.
    let xo = draw_xo(&mut xs.a, 450.0, 2.0, 550.0, -2.0);
    assert_eq!(xs.a.construct_all(), 0, "{}", xs.a.issues());
    let line = xs.a.new_line_id();
    assert_eq!(xs.a.set_line_with_trains(line, &[xs.stations[0], xs.stations[1]], 6, 4, 2, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", xs.a.issues());

    let lv = xs.a.line_polylines_of(&[line]);
    let n = lv[0] as usize;
    let all: Vec<&[f64]> = lv[1..1 + n * LINE_STRIDE].chunks(LINE_STRIDE).collect();
    let raw = &lv[1 + n * LINE_STRIDE..];
    let net = &xs.a.w.net;
    let on_xo: Vec<&[f64]> = routed(&all).into_iter().filter(|r| r[3] as u32 == xo).collect();
    assert!(!on_xo.is_empty(), "line should have a routed row on crossover {xo}");
    let r = on_xo[0];
    let rail = net.rail(xo, r[4] as u8);
    let len = rail.len();
    assert!(len > 2.0 * SHARED_MID_FADE_M + 10.0, "crossover length {len} should exceed 2 * SHARED_MID_FADE_M");
    let pts: Vec<&[f64]> = stroke_points(raw, r).collect();
    assert!(pts.len() >= 5);
    let (s_first, s_last) = if r[5] == 0.0 { (r[6], r[7]) } else { (r[7], r[6]) };
    let want_first = -rail.off_at(s_first).own_line_m();
    let want_last = -rail.off_at(s_last).own_line_m();
    assert!(want_first.abs() > 1.5 && want_last.abs() > 1.5, "crossover ends on double tracks: {want_first}, {want_last}");
    assert!((pts[0][6] - want_first).abs() < 1e-6, "crossover start shared_mid {} != {want_first}", pts[0][6]);
    assert!((pts[pts.len() - 1][6] - want_last).abs() < 1e-6, "crossover end shared_mid {} != {want_last}", pts[pts.len() - 1][6]);
    let mut saw_interior = false;
    let host_run = net.crossover(xo).expect("crossover host run");
    let (spans, chain_len) = host_run.spans(net);
    for p in &pts {
        let s = net.project(xo, p[0], p[1]).0;
        if s > SHARED_MID_FADE_M + 1.0 && s < len - SHARED_MID_FADE_M - 1.0 && rail.off_at(s).own_line_m().abs() > 0.2 {
            let s_chain = (s / len) * chain_len;
            let span = spans.iter().find(|h| s_chain < h.s1).or_else(|| spans.last()).unwrap();
            let hs = span.to_host(s, len, chain_len);
            let [r0, r1] = net.edge_recs[span.piece as usize].recs() else { panic!("2-track host") };
            let (x0, y0, _) = net.rail(span.piece, r0.key).pos_at(hs);
            let (x1, y1, _) = net.rail(span.piece, r1.key).pos_at(hs);
            let want = rail.double_mid_from([p[0], p[1], p[2]], [p[4], p[5]], [0.5 * (x0 + x1), 0.5 * (y0 + y1)]);
            assert!((p[6] - want).abs() < 1e-3, "crossover interior at s={s:.1} shared_mid {} != {want}", p[6]);
            saw_interior = true;
        }
    }
    assert!(saw_interior, "crossover should have interior points past 30 m with nonzero host offset");
}

#[test]
fn t7147_off_centre_double_draws_on_its_middle() {
    use crate::track::wasm::test_util::ends;

    let mut a = api();
    a.set_auto_crossovers(true);
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(3000.0, 0.0)), &[], 4, false), 0, "{}", a.issues());
    let e = edge_over(&a, 1500.0);
    // Delete the two left tracks (+6, +2) so the remaining double sits off its centre line at -2 and -6 (mean -4).
    assert_eq!(a.delete_tracks(&[e, e], &[0, 1]), 0, "{}", a.issues());
    assert_eq!(a.w.net.edge_tracks[e as usize], 2);
    assert_eq!(a.set_tracks_way(&[e, e], &[0, 1], &[2, 1]), 0, "{}", a.issues());
    for (x, name) in [(300.0, "S0"), (1500.0, "S1"), (2700.0, "S2")] {
        let pe = edge_over(&a, x);
        assert_eq!(a.add_station(3, pe, x, 0.0, 120, name.into()), 0, "{}", a.issues());
    }
    let (s0, s1, s2) = (station_at(&a, 300.0), station_at(&a, 1500.0), station_at(&a, 2700.0));
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let l = line(&mut a, &[s0, s1, s2]);
    assert_eq!(a.one_way_stop(l, s1), 0, "{}", a.issues());

    let lv = a.line_polylines_of(&[l]);
    let n = lv[0] as usize;
    let all: Vec<&[f64]> = lv[1..1 + n * LINE_STRIDE].chunks(LINE_STRIDE).collect();
    let raw = &lv[1 + n * LINE_STRIDE..];
    let net = &a.w.net;
    let mut saw_pair = false;
    let mut saw_single_row = false;
    for r in &all {
        let flags = r[8] as u32;
        let pe = r[3] as u32;
        if net.edge_tracks[pe as usize] != 2 {
            continue;
        }
        let recs = net.edge_recs[pe as usize].recs();
        let mid_s = 0.5 * (r[6] + r[7]);
        let o0 = net.rail(pe, recs[0].key).off_at(mid_s).own_line_m();
        let o1 = net.rail(pe, recs[1].key).off_at(mid_s).own_line_m();
        if ((o0 + o1) * 0.5).abs() < 2.0 {
            continue;
        }
        if flags & LINE_PAIR != 0 {
            saw_pair = true;
            for p in stroke_points(raw, r) {
                assert!(p[6].abs() < 1e-9, "off-centre pair stroke must send 0, got {}", p[6]);
            }
            let pts: Vec<&[f64]> = stroke_points(raw, r).collect();
            let mp = pts[pts.len() / 2];
            let (x0, y0, _) = net.rail(pe, recs[0].key).pos_at(net.project(pe, mp[0], mp[1]).0);
            let (x1, y1, _) = net.rail(pe, recs[1].key).pos_at(net.project(pe, mp[0], mp[1]).0);
            let err = (mp[0] - 0.5 * (x0 + x1)).hypot(mp[1] - 0.5 * (y0 + y1));
            assert!(err < 1e-3, "pair stroke midpoint should lie on the two rails' mean, err={err}");
        } else if flags & LINE_STROKE == 0 {
            let rail = net.rail(pe, r[4] as u8);
            let own = rail.off_at(mid_s).own_line_m();
            let other = if recs[0].key == r[4] as u8 { o1 } else { o0 };
            let want = 0.5 * (other - own);
            if want.abs() > 1.0 && (want - (-own)).abs() > 2.0 {
                saw_single_row = true;
                let pts: Vec<&[f64]> = stroke_points(raw, r).collect();
                let mp = pts[pts.len() / 2];
                assert!((mp[6] - want).abs() < 0.05, "one-track row on off-centre double (own={own}, other={other}) should send {want}, got {}", mp[6]);
            }
        }
    }
    assert!(saw_pair && saw_single_row, "expected both pair ({saw_pair}) and one-track ({saw_single_row}) rows on off-centre double");
}

#[test]
fn t7147_station_single_pulls_to_the_double_it_meets() {
    use crate::track::drawn::SHARED_MID_FADE_M;
    use crate::track::wasm::test_util::{at_node, ends, node_near};

    let mut a = api();
    a.set_auto_crossovers(true);
    // Two 4-track pieces meeting at (2000, 0), then delete 3 tracks on the west piece (leaving a single at -6 m)
    // and 2 tracks on the east piece (leaving a double at -2 and -6 m, middle at -4 m).
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(2000.0, 0.0)), &[], 4, false), 0, "{}", a.issues());
    let j = node_near(&a, 2000.0, 0.0);
    assert_eq!(a.add_route(&ends(at_node(&a, j), free(4000.0, 0.0)), &[], 4, false), 0, "{}", a.issues());
    let west = edge_over(&a, 1000.0);
    let east = edge_over(&a, 3000.0);
    assert_eq!(a.delete_tracks(&[west, west, west], &[0, 1, 2]), 0, "{}", a.issues());
    assert_eq!(a.delete_tracks(&[east, east], &[0, 1]), 0, "{}", a.issues());
    assert_eq!(a.w.net.edge_tracks[west as usize], 1);
    assert_eq!(a.w.net.edge_tracks[east as usize], 2);
    assert_eq!(a.set_tracks_way(&[west, east, east], &[0, 0, 1], &[3, 3, 3]), 0, "{}", a.issues());
    assert_eq!(a.add_station(3, west, 500.0, 0.0, 120, "W".into()), 0, "{}", a.issues());
    assert_eq!(a.add_station(3, east, 3500.0, 0.0, 120, "E".into()), 0, "{}", a.issues());
    let (sw, se) = (station_at(&a, 500.0), station_at(&a, 3500.0));
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let l = line(&mut a, &[sw, se]);

    let lv = a.line_polylines_of(&[l]);
    let n = lv[0] as usize;
    let all: Vec<&[f64]> = lv[1..1 + n * LINE_STRIDE].chunks(LINE_STRIDE).collect();
    let raw = &lv[1 + n * LINE_STRIDE..];
    let net = &a.w.net;
    let single = (0..net.edge_count() as u32)
        .find(|&e| net.edge_ok(e) && net.edge_tracks[e as usize] == 1 && (net.edge_a[e as usize] == j || net.edge_b[e as usize] == j))
        .expect("single piece at joint");
    let rows: Vec<&[f64]> = routed(&all).into_iter().filter(|r| r[3] as u32 == single).collect();
    assert!(!rows.is_empty(), "line should run on single {single}");
    let joint_s = if net.edge_a[single as usize] == j { 0.0 } else { net.edge_len[single as usize] };
    let rail = net.rail(single, rows[0][4] as u8);
    assert!((rail.off_at(joint_s).own_line_m() - (-6.0)).abs() < 0.2, "single should sit ~6 m off its centre line, got {}", rail.off_at(joint_s).own_line_m());
    let mut saw_joint = false;
    let mut saw_zero = false;
    for r in rows {
        let pts: Vec<&[f64]> = stroke_points(raw, r).collect();
        let at_start = (r[6] - joint_s).abs() < 1.0;
        let at_end = (r[7] - joint_s).abs() < 1.0;
        if at_start || at_end {
            let p = if (at_start && r[5] == 0.0) || (at_end && r[5] == 1.0) { pts[0] } else { pts[pts.len() - 1] };
            // Double's rails are at -6 and -2 (middle -4), so shift from -6 is +2 m (never +6 m to centre line).
            assert!((p[6] - 2.0).abs() < 0.05, "single at joint should pull +2 m toward double's middle, got {}", p[6]);
            saw_joint = true;
        }
        for p in &pts {
            let s = net.project(single, p[0], p[1]).0;
            if (s - joint_s).abs() > SHARED_MID_FADE_M + 1.0 {
                assert!(p[6].abs() < 1e-9, "single past fade distance should send 0, got {}", p[6]);
                saw_zero = true;
            }
        }
    }
    assert!(saw_joint && saw_zero, "expected joint ({saw_joint}) and faded ({saw_zero}) samples on single");
    t7183_row_meeting_pair_with_converged_rails_fades_to_zero();
    t7183_stop_near_joint_rows_meet_on_one_value();
}

#[test]
fn t7156_double_fades_to_zero_at_multi_track_joint() {
    use crate::track::drawn::SHARED_MID_FADE_M;
    use crate::track::wasm::test_util::{at_node, ends, node_near};

    let mut a = api();
    a.set_auto_crossovers(true);
    // 2-track piece meeting a 4-track piece at j = (2000, 0) (Mestre node 10185 shape).
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(2000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    let j = node_near(&a, 2000.0, 0.0);
    assert_eq!(a.add_route(&ends(at_node(&a, j), free(4000.0, 0.0)), &[], 4, false), 0, "{}", a.issues());
    let dbl = edge_over(&a, 1000.0);
    let quad = edge_over(&a, 3000.0);
    assert_eq!(a.w.net.edge_tracks[dbl as usize], 2);
    assert_eq!(a.w.net.edge_tracks[quad as usize], 4);
    assert_eq!(a.set_tracks_way(&[dbl, dbl], &[0, 1], &[3, 3]), 0, "{}", a.issues());
    assert_eq!(a.add_station(3, dbl, 500.0, 0.0, 120, "W".into()), 0, "{}", a.issues());
    assert_eq!(a.add_station(3, quad, 3500.0, 0.0, 120, "E".into()), 0, "{}", a.issues());
    let (sw, se) = (station_at(&a, 500.0), station_at(&a, 3500.0));
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let l = line(&mut a, &[sw, se]);

    let lv = a.line_polylines_of(&[l]);
    let n = lv[0] as usize;
    let all: Vec<&[f64]> = lv[1..1 + n * LINE_STRIDE].chunks(LINE_STRIDE).collect();
    let raw = &lv[1 + n * LINE_STRIDE..];
    let net = &a.w.net;
    let dbl = (0..net.edge_count() as u32)
        .find(|&e| net.edge_ok(e) && net.edge_tracks[e as usize] == 2 && (net.edge_a[e as usize] == j || net.edge_b[e as usize] == j))
        .expect("double piece at joint");
    let joint_s = if net.edge_a[dbl as usize] == j { 0.0 } else { net.edge_len[dbl as usize] };
    let dbl_rows: Vec<&[f64]> = routed(&all).into_iter().filter(|r| r[3] as u32 == dbl).collect();
    assert!(!dbl_rows.is_empty(), "line should run on double {dbl}");
    let mut saw_joint = false;
    let mut saw_interior = false;
    for r in dbl_rows {
        let pts: Vec<&[f64]> = stroke_points(raw, r).collect();
        let at_start = (r[6] - joint_s).abs() < 1.0;
        let at_end = (r[7] - joint_s).abs() < 1.0;
        if at_start || at_end {
            let p = if (at_start && r[5] == 0.0) || (at_end && r[5] == 1.0) { pts[0] } else { pts[pts.len() - 1] };
            assert!(p[6].abs() < 1e-6, "double at 4-track joint must fade to 0, got {}", p[6]);
            saw_joint = true;
        }
        for p in &pts {
            let s = net.project(dbl, p[0], p[1]).0;
            if (s - joint_s).abs() > SHARED_MID_FADE_M + 1.0 {
                assert!((p[6].abs() - 2.0).abs() < 0.05, "double past fade distance should send +-2 m, got {}", p[6]);
                saw_interior = true;
            }
        }
    }
    assert!(saw_joint && saw_interior, "expected joint ({saw_joint}) and interior ({saw_interior}) samples on double");
    check_i5(&a, "t7156-double-multi");
    t7183_four_track_row_cut_from_pair_pulls_to_pair_at_cut();
}

fn t7183_row_meeting_pair_with_converged_rails_fades_to_zero() {
    use crate::track::wasm::test_util::{at_node, ends, node_near};

    let mut a = api();
    a.set_auto_crossovers(true);
    // A 1-track piece meeting a 2-track piece at j = (2000, 0): the double's lead converges both of its rails onto
    // the single's rail at j, so the line's pair on the double has gap 0 at j and the single must send shared_mid ~0 there.
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(2000.0, 0.0)), &[], 1, false), 0, "{}", a.issues());
    let j = node_near(&a, 2000.0, 0.0);
    assert_eq!(a.add_route(&ends(at_node(&a, j), free(4000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    let west = edge_over(&a, 1000.0);
    let east = edge_over(&a, 3000.0);
    assert_eq!(a.add_station(3, west, 500.0, 0.0, 120, "W".into()), 0, "{}", a.issues());
    assert_eq!(a.add_station(3, east, 3500.0, 0.0, 120, "E".into()), 0, "{}", a.issues());
    let (sw, se) = (station_at(&a, 500.0), station_at(&a, 3500.0));
    let l = line(&mut a, &[sw, se]);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());

    let lv = a.line_polylines_of(&[l]);
    let (all, _) = unpack(&lv, LINE_STRIDE);
    let raw = &lv[1 + all.len() * LINE_STRIDE..];
    let strokes: Vec<_> = all.iter().copied().filter(|s| s[8] as u32 & LINE_STROKE != 0).collect();
    let net = &a.w.net;
    let single = (0..net.edge_count() as u32)
        .find(|&e| net.edge_ok(e) && net.edge_tracks[e as usize] == 1 && (net.edge_a[e as usize] == j || net.edge_b[e as usize] == j))
        .expect("single piece at joint");
    let dbl = (0..net.edge_count() as u32)
        .find(|&e| net.edge_ok(e) && net.edge_tracks[e as usize] == 2 && (net.edge_a[e as usize] == j || net.edge_b[e as usize] == j))
        .expect("double piece at joint");
    let joint_s = if net.edge_a[single as usize] == j { 0.0 } else { net.edge_len[single as usize] };

    assert!(
        strokes.iter().any(|s| s[3] as u32 == dbl && (s[8] as u32 & LINE_PAIR != 0)),
        "expected LINE_PAIR stroke on double piece {dbl}"
    );
    let single_rows: Vec<&[f64]> = routed(&all).into_iter().filter(|r| r[3] as u32 == single).collect();
    assert!(!single_rows.is_empty(), "line should run on single {single}");
    let mut saw_joint = false;
    for r in single_rows {
        let pts: Vec<&[f64]> = stroke_points(raw, r).collect();
        let at_start = (r[6] - joint_s).abs() < 1.0;
        let at_end = (r[7] - joint_s).abs() < 1.0;
        if at_start || at_end {
            let p = if (at_start && r[5] == 0.0) || (at_end && r[5] == 1.0) { pts[0] } else { pts[pts.len() - 1] };
            assert!(p[6].abs() < 0.05, "single meeting converged pair at joint should send shared_mid ~0, got {}", p[6]);
            saw_joint = true;
        }
    }
    assert!(saw_joint, "expected joint sample on single");
    check_i5(&a, "t7183-converged-pair-joint");
}

fn t7183_stop_near_joint_rows_meet_on_one_value() {
    use crate::track::drawn::SHARED_MID_FADE_M;
    use crate::track::wasm::test_util::{at_node, ends, node_near};

    let mut a = api();
    a.set_auto_crossovers(true);
    a.set_route_kind(3); // tram: 20 m platforms fit within 30 m of the joint
    // 2-track piece meeting a 4-track piece at j = (2000, 0) with a tram stop M at c = 1980 (20 m < 30 m from j).
    // The 2-track piece has a non-zero end fade at j (|d| = 2 m), so the two rows meeting at M must share one
    // shared_mid value there rather than leaking the piece-end fade into the interior row.
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(2000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    let j = node_near(&a, 2000.0, 0.0);
    assert_eq!(a.add_route(&ends(at_node(&a, j), free(4000.0, 0.0)), &[], 4, false), 0, "{}", a.issues());
    let dbl = edge_over(&a, 1000.0);
    let quad = edge_over(&a, 3000.0);
    assert_eq!(a.set_tracks_way(&[dbl, dbl], &[0, 1], &[3, 3]), 0, "{}", a.issues());
    assert_eq!(a.add_station(3, dbl, 500.0, 0.0, 40, "W".into()), 0, "{}", a.issues());
    assert_eq!(a.add_station(3, dbl, 1980.0, 0.0, 20, "M".into()), 0, "{}", a.issues());
    assert_eq!(a.add_station(3, quad, 3500.0, 0.0, 40, "E".into()), 0, "{}", a.issues());
    let (sw, sm, se) = (station_at(&a, 500.0), station_at(&a, 1980.0), station_at(&a, 3500.0));
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &[sw, sm, se], 4, 2, 1, 20.0, 120.0, 2, 0, "L".into()), 0, "{}", a.issues());
    assert!(!a.line_broken(l), "tram line routed");

    let lv = a.line_polylines_of(&[l]);
    let (all, _) = unpack(&lv, LINE_STRIDE);
    let raw = &lv[1 + all.len() * LINE_STRIDE..];
    let net = &a.w.net;
    let dbl = (0..net.edge_count() as u32)
        .find(|&e| net.edge_ok(e) && net.edge_tracks[e as usize] == 2 && (net.edge_a[e as usize] == j || net.edge_b[e as usize] == j))
        .expect("double piece at joint");
    let joint_s = if net.edge_a[dbl as usize] == j { 0.0 } else { net.edge_len[dbl as usize] };
    let rows: Vec<&[f64]> = routed(&all).into_iter().filter(|r| r[3] as u32 == dbl).collect();
    let mut saw_stop_join = false;
    for w in rows.windows(2) {
        let (p, q) = (w[0], w[1]);
        if p[1] != q[1] || p[13] != q[13] {
            continue;
        }
        let p_pts: Vec<&[f64]> = stroke_points(raw, p).collect();
        let q_pts: Vec<&[f64]> = stroke_points(raw, q).collect();
        let p_end = p_pts[p_pts.len() - 1];
        let q_start = q_pts[0];
        let s = net.project(dbl, p_end[0], p_end[1]).0;
        if (s - joint_s).abs() > 1.0 && (s - joint_s).abs() < SHARED_MID_FADE_M {
            assert!(
                (p_end[6] - q_start[6]).abs() < 1e-6,
                "rows meeting at stop s={s:.1} (< 30 m from joint {joint_s:.1}) must share one shared_mid: {} vs {}",
                p_end[6],
                q_start[6]
            );
            assert!((p_end[6].abs() - 2.0).abs() < 0.05, "both rows at stop s={s:.1} should meet on base (+-2 m), got {}", p_end[6]);
            saw_stop_join = true;
        }
    }
    assert!(saw_stop_join, "expected two consecutive rows on double {dbl} meeting at stop < 30 m from joint");
    check_i5(&a, "t7183-stop-near-joint");
}

fn t7183_four_track_row_cut_from_pair_pulls_to_pair_at_cut() {
    use crate::track::drawn::SHARED_MID_FADE_M;
    use crate::track::params::PAIR_COVER_M;
    use crate::track::wasm::test_util::{at_node, ends, node_near};

    let mut a = api();
    a.set_auto_crossovers(true);
    // 4-track line with a 2-track island station on the middle 2500-5500 piece: tracks 1 and 2 pair where gap <= 7 m
    // and split into lone rows > 30 m from both piece ends around the island.
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(2500.0, 0.0)), &[], 4, false), 0, "{}", a.issues());
    let n1 = node_near(&a, 2500.0, 0.0);
    assert_eq!(a.add_route(&ends(at_node(&a, n1), free(5500.0, 0.0)), &[], 4, false), 0, "{}", a.issues());
    let n2 = node_near(&a, 5500.0, 0.0);
    assert_eq!(a.add_route(&ends(at_node(&a, n2), free(8000.0, 0.0)), &[], 4, false), 0, "{}", a.issues());
    let e0 = edge_over(&a, 800.0);
    assert_eq!(a.add_station(3, e0, 800.0, 0.0, 200, "S0".into()), 0, "{}", a.issues());
    let e1 = edge_over(&a, 4000.0);
    assert_eq!(a.add_station_as(3, e1, 4000.0, 0.0, 200, "S1".into(), TEMPLATE_ISLAND, 2, 4000.0, 0.0), 0, "{}", a.issues());
    let e2 = edge_over(&a, 7200.0);
    assert_eq!(a.add_station(3, e2, 7200.0, 0.0, 200, "S2".into()), 0, "{}", a.issues());
    let st: Vec<u32> = [800.0, 4000.0, 7200.0].into_iter().map(|x| station_at(&a, x)).collect();
    let l = line(&mut a, &st);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());

    let net = &a.w.net;
    let piece = edge_over(&a, 4000.0);
    assert_eq!(net.edge_tracks[piece as usize], 4);
    let len = net.edge_len[piece as usize];
    // (an automatic crossover may cut the piece short, so S1 need not stand at its middle)
    let station_s = net.project(piece, 4000.0, 0.0).0;
    let lv = a.line_polylines_of(&[l]);
    let (all, _) = unpack(&lv, LINE_STRIDE);
    let raw = &lv[1 + all.len() * LINE_STRIDE..];
    let strokes: Vec<_> = all.iter().copied().filter(|s| s[8] as u32 & LINE_STROKE != 0).collect();
    let rows: Vec<&[f64]> = routed(&all).into_iter().filter(|r| r[3] as u32 == piece).collect();
    assert!(!rows.is_empty(), "line should run on 4-track spread piece {piece}");

    let mut saw_pair = false;
    let mut saw_cut = false;
    let mut saw_plain = false;
    for r in &rows {
        let is_pair = r[14] >= 0.0 && (strokes[r[14] as usize][8] as u32 & LINE_PAIR != 0);
        if is_pair {
            saw_pair = true;
            continue;
        }
        let (lo, hi) = (r[6], r[7]);
        assert!(lo > SHARED_MID_FADE_M && hi < len - SHARED_MID_FADE_M, "expected mid-piece cut > 30 m from ends, got [{lo:.1}, {hi:.1}] of {len:.1}");
        let pts: Vec<&[f64]> = stroke_points(raw, r).collect();
        // Station S1 at `station_s` splits the wide stretch into two lone rows; only the non-station end meets the pair cut.
        let cut_s = if (lo - station_s).abs() < 1.0 { hi } else { lo };
        let cut_pt = if ((cut_s - lo).abs() < 1.0) == (r[5] == 0.0) { pts[0] } else { pts[pts.len() - 1] };
        assert!(
            (cut_pt[6].abs() - 0.5 * PAIR_COVER_M).abs() < 0.15,
            "4-track lone row at 7 m cut (s={cut_s:.1}) should send ~{} m, got {}",
            0.5 * PAIR_COVER_M,
            cut_pt[6]
        );
        saw_cut = true;
        for p in &pts {
            let s = net.project(piece, p[0], p[1]).0;
            if (s - cut_s).abs() > SHARED_MID_FADE_M + 1.0 {
                assert!(p[6].abs() < 1e-6, "4-track lone row past fade distance (s={s:.1}) should send 0, got {}", p[6]);
                saw_plain = true;
            }
        }
    }
    assert!(saw_pair && saw_cut && saw_plain, "expected pair ({saw_pair}), cut ({saw_cut}) and plain ({saw_plain}) samples on 4-track piece");
    check_i5(&a, "t7183-four-track-cut");
}

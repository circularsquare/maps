//! T-5473 stage 5a: the sim's finished rail and line polylines and stand points (invariant I5: drawn equals routed).

use crate::track::wasm::test_util::lay_piece;
use super::*;
use crate::track::drawn::spaced;
use crate::track::net::conns::NodeEnd;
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

fn on(e: u32, x: f64, y: f64) -> [f64; 5] {
    [2.0, e as f64, x, y, 0.0]
}

fn first_edge(a: &TrackApi) -> u32 {
    (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e)).unwrap()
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

/// A double (0, 0) to (4000, 0) with single track drawn across it from the north track at 1500 to the south at 1700,
/// the middle half one-way westbound so eastbound trains take the crossover, stations at 300 and 3700, a line over them.
fn drawn_crossover() -> (TrackApi, u32) {
    let mut a = api();
    a.set_auto_crossovers(false);
    assert_eq!(a.add_route(&[free(0.0, 0.0), free(4000.0, 0.0)].concat(), &[], 2, false), 0, "{}", a.issues());
    let e = first_edge(&a);
    assert_eq!(a.set_tracks_way(&[e, e], &[0, 1], &[3, 3]), 0, "{}", a.issues());
    a.set_route_join(&[1500.0, 2.0, 1700.0, -2.0]);
    assert_eq!(a.add_route(&[on(e, 1500.0, 2.0), on(e, 1700.0, -2.0)].concat(), &[], 1, false), 0, "{}", a.issues());
    let n = &a.w.net;
    let single = (0..n.edge_count() as u32).find(|&e| n.edge_ok(e) && n.edge_tracks[e as usize] == 1).unwrap();
    let (n1, n2) = (n.edge_a[single as usize], n.edge_b[single as usize]);
    let (n1, n2) = if n.node_x[n1 as usize] < n.node_x[n2 as usize] { (n1, n2) } else { (n2, n1) };
    let between = |p: u32, q: u32| {
        (0..n.edge_count() as u32).find(|&e| n.edge_ok(e) && n.edge_tracks[e as usize] == 2 && [n.edge_a[e as usize], n.edge_b[e as usize]].iter().all(|k| [p, q].contains(k))).unwrap()
    };
    let mid = between(n1, n2);
    let mut d = n.edge_data(mid).unwrap();
    for r in d.tracks.recs_mut() {
        r.way = 2;
    }
    assert_eq!(a.run(lay_piece(&a.w.net, mid, d)), 0, "{}", a.issues());
    for x in [300.0, 3700.0] {
        let e = edge_over(&a, x);
        assert_eq!(a.add_station(2, e, x, 0.0, 120, "S".into()), 0, "{}", a.issues());
    }
    let st = [station_at(&a, 300.0), station_at(&a, 3700.0)];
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
                assert_eq!(q[2], p[2] + 1.0, "entries in order");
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
        let mut samples = stroke_points(raw, s);
        let p = if last == (r[5] == s[5]) { samples.next_back() } else { samples.next() }.unwrap();
        let rail = row_pts(r, &pts);
        nearest_half(net, p, rail[if last { rail.len() - 1 } else { 0 }])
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

/// E19: every routed shape lies on exactly one stroke, including its moved ends.
fn check_strokes(net: &Network, all: &[&[f64]], pts: &[[f64; 2]], raw: &[f64], label: &str) {
    let mut lines: Vec<f64> = all.iter().map(|r| r[0]).collect();
    lines.dedup();
    for l in lines {
        let mine: Vec<&[f64]> = all.iter().copied().filter(|r| r[0] == l).collect();
        let strokes: Vec<&[f64]> = mine.iter().copied().filter(|r| r[8] as u32 & LINE_STROKE != 0).collect();
        let mut draws = vec![0; strokes.len()];
        let rows = routed(&mine);
        for (i, &r) in rows.iter().enumerate() {
            let ends = |q: &[f64]| {
                let p = row_pts(q, pts);
                [p[0], p[p.len() - 1]]
            };
            let mut prior = rows[..i].iter().copied().filter(|q| q[3] == r[3] && (0..2).all(|k| (q[6 + k] - r[6 + k]).abs() < SAME_S));
            let same_track = prior.clone().filter(|q| q[4] == r[4]);
            if same_track.clone().next().is_none() && net.shares_line_stroke(r[3] as u32) {
                if let Some(q) = prior.next() {
                    // Opposite rails may have different sample counts where just one follows a lead.
                    let fits = |a: &[f64], b: &[f64]| row_pts(a, pts).iter().all(|&p| dist_to(p, row_pts(b, pts)) <= PAIR_LIMIT_M * net.k_at(p[1]));
                    if fits(r, q) && fits(q, r) {
                        assert!(
                            r[14] >= 0.0 && r[14] == q[14] && strokes[r[14] as usize][8] as u32 & LINE_PAIR != 0,
                            "{label}: missing pair stroke for {r:?} and {q:?}"
                        );
                    }
                }
            }
            for q in same_track {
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
            assert!(s[3] == r[3] && (0..2).all(|k| (s[6 + k] - r[6 + k]).abs() < 2e-3), "{label}: line {l}: row {r:?} drawn by stroke {s:?} off its stretch");
            for &[x, y] in row_pts(r, pts) {
                let gap = stroke_points(raw, s).map(|p| {
                    let [u, v] = nearest_half(net, p, [x, y]);
                    (x - u).hypot(y - v) / net.k_at(y)
                }).fold(f64::INFINITY, f64::min);
                assert!(gap <= SAME_S, "{label}: {r:?} misses {s:?} by {gap} m");
            }
            draws[r[14] as usize] += 1;
        }
        for (s, &n) in strokes.iter().zip(&draws) {
            assert!(n >= 2 && s[14] == -1.0 && row_pts(s, pts).len() >= 2, "{label}: line {l}: stroke {s:?} draws {n} rows");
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
                let via = rows.iter().find(|r| r[0] == l as f64 && r[1] == s[8] && r[2] == s[9] && r[13] == -1.0).expect("stand's entry");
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
}

/// Quad track with auto crossovers and two lines.
#[test]
fn quad_track_lines_join_and_stand() {
    let (mut a, _) = run(4, &[800.0, 4000.0, 7200.0], false, true);
    let st = [station_at(&a, 800.0), station_at(&a, 7200.0)];
    line(&mut a, &st);
    let (joins, stands) = check_i5(&a, "quad");
    assert!(joins >= 4 && stands >= 10, "{joins} {stands}");
}

/// A drawn crossover the line's eastbound trains take from the north track to the south.
#[test]
fn drawn_crossover_line_joins_across_it() {
    let (a, l) = drawn_crossover();
    let lv = a.line_polylines();
    let (rows, _) = unpack(&lv, LINE_STRIDE);
    let n = &a.w.net;
    assert!(rows.iter().any(|r| r[0] == l as f64 && r[13] == -1.0 && n.edge_tracks[r[3] as usize] == 1), "over the crossover");
    check_i5(&a, "drawn crossover");
}

/// The pieces' and lines' own exports answer as the whole ones do for them.
#[test]
fn of_exports_match_the_whole() {
    let (a, l) = run(2, &[800.0, 7200.0], true, true);
    assert_eq!(a.line_polylines_of(&[l]), a.line_polylines());
    assert_eq!(a.stop_stand_points_of(&[l]), a.stop_stand_points());
    let all = a.rail_polylines();
    let n = &a.w.net;
    let pieces: Vec<u32> = (0..n.edge_count() as u32).collect();
    assert_eq!(a.rail_polylines_of(&pieces), all);
    let e = first_edge(&a);
    let (rows, pts) = unpack(&all, RAIL_STRIDE);
    let alone = a.rail_polylines_of(&[e]);
    let (one, one_pts) = unpack(&alone, RAIL_STRIDE);
    for r in one.iter().filter(|r| r[5] == RAIL_TRACK) {
        let w = rows.iter().find(|q| q[5] == RAIL_TRACK && q[1] == r[1]).unwrap();
        assert_eq!(row_pts(r, &one_pts), row_pts(w, &pts), "a piece's rails alone as in the whole");
    }
    assert_eq!(TrackApi::polyline_strides(), vec![RAIL_STRIDE as u32, LINE_STRIDE as u32, STAND_STRIDE as u32, PT_STRIDE as u32, LINE_PT_STRIDE as u32]);
}

/// A stretch's chainages keep both its exact ends, however close a grid point falls to one, and never fewer than two.
#[test]
fn spaced_keeps_both_ends() {
    assert_eq!(spaced(0.0, 10.0, vec![9.9995, 5.0, 0.0002, 5.0001, 10.0, 12.0]), vec![0.0, 5.0, 10.0]);
    assert_eq!(spaced(3.0, 3.0004, vec![3.0, 3.0002]), vec![3.0, 3.0004]);
}

/// The `_of` exports answer each live id once: nothing for none or dead ids, an id asked twice as asked once.
#[test]
fn of_exports_skip_dead_and_repeated_ids() {
    let (a, l) = run(2, &[800.0, 7200.0], true, true);
    let n = &a.w.net;
    let e = (0..n.edge_count() as u32).find(|&e| n.edge_ok(e) && n.edge_tracks[e as usize] == 2).unwrap();
    let (dead_e, dead_l) = (n.edge_count() as u32 + 5, n.line_count() as u32 + 5);
    let none = vec![0.0];
    assert_eq!(a.rail_polylines_of(&[]), none);
    assert_eq!(a.rail_polylines_of(&[dead_e]), none);
    assert_eq!(a.line_polylines_of(&[]), none);
    assert_eq!(a.line_polylines_of(&[dead_l]), none);
    assert!(a.stop_stand_points_of(&[]).is_empty());
    assert!(a.stop_stand_points_of(&[dead_l]).is_empty());
    let once = a.rail_polylines_of(&[e]);
    assert!(once[0] >= 2.0, "a double's two rails");
    assert_eq!(a.rail_polylines_of(&[e, dead_e, e]), once);
    assert_eq!(a.line_polylines_of(&[l, l, dead_l]), a.line_polylines_of(&[l]));
    assert_eq!(a.stop_stand_points_of(&[l, dead_l, l]), a.stop_stand_points_of(&[l]));
}

/// T-5467: at an end station whose track runs on past it to turn (Tallinn's Vineeri), the return run's first stand
/// faces the way the return run leaves (on past the platform, not back).
#[test]
fn run_on_end_stand_faces_the_way_the_run_leaves() {
    let (a, l, _, back, _) = crate::track::runs::tests::end_line(200.0, [2580.0, 2650.0], None);
    let net = &a.w.net;
    let came_in = *net.line_path(l).last().unwrap();
    assert!(!net.turns_back(came_in, back[0]), "the train runs on past the end");
    let sv = a.stop_stand_points_of(&[l]);
    let s = sv.chunks(STAND_STRIDE).find(|s| s[1] == 1.0 && s[2] == 0.0).expect("run 1's first stand");
    let lv = a.line_polylines_of(&[l]);
    let (rows, pts) = unpack(&lv, LINE_STRIDE);
    let first = rows.iter().find(|r| r[1] == 1.0 && r[2] == 0.0 && r[13] == -1.0).expect("run 1's first entry");
    let p = row_pts(first, &pts);
    let (dx, dy) = (p[1][0] - p[0][0], p[1][1] - p[0][1]);
    assert!(s[14] * dx + s[15] * dy > 0.0, "faces the way run 1 leaves: {s:?} {p:?}");
    check_i5(&a, "run-on end");
}

/// A single-lead link (old saves only since T-5121's tools lay none) runs from the joined track at its node onto the
/// other over `TAPER_M`, meeting that track's rail; a line's train on the other track runs over it (its end moved).
#[test]
fn lead_runs_onto_the_track_it_reaches() {
    let mut a = api();
    assert_eq!(a.add_route(&[free(0.0, 0.0), free(4000.0, 0.0)].concat(), &[], 2, false), 0, "{}", a.issues());
    let n = &a.w.net;
    let e = first_edge(&a);
    let [p, q] = [0, 1].map(|i| n.piece_tracks(e).nth(i).unwrap());
    let (from, to) = (n.track(p).off, n.track(q).off);
    let (single, other) = (TrackId(99), TrackId(98));
    let lead = Lead { node: n.edge_b[e as usize], piece: e, single: 99, track: single, end: 1, from, to };
    let mut pts = vec![];
    let count = lead_into(n, &lead, &mut pts);
    assert!(count >= 3, "{count}");
    let len = n.edge_len[e as usize];
    let at = |i: usize| [pts[i * PT_STRIDE], pts[i * PT_STRIDE + 1]];
    let near = |p: [f64; 2], r: [f64; 3]| (p[0] - r[0]).hypot(p[1] - r[1]);
    let rail = |t| n.track_rail(t);
    assert!(near(at(0), rail(p).point(len)) < 1e-6, "starts on the joined track at the node");
    assert!(near(at(count - 1), rail(q).point(len - TAPER_M)) < 1e-6, "ends on the track it reaches");
    // the line's view: track q's b end moves onto p where the piece across b is the lead's single
    let (moved, bits) = lead_ends(&[lead], rail(q), [None, Some(single)]);
    assert_eq!(bits, 2);
    assert!(near(at(0), moved.point(len)) < 1e-6, "the moved track meets the lead at the node");
    let m0 = moved.point(0.0);
    assert!(near([m0[0], m0[1]], rail(q).point(0.0)) < 1e-6, "its other end stays");
    assert_eq!(lead_ends(&[lead], rail(q), [None, Some(other)]).1, 0, "not over the lead");
    assert_eq!(lead_ends(&[lead], rail(p), [None, Some(single)]).1, 0, "already the joined track");
}

/// T-5531 (R9, I5): at a node where two pieces of three tracks meet end to end, each pair of their tracks that a stored
/// move joins but whose ends do not meet (an old save's junction) is drawn by exactly one lead, and a train taking that
/// move runs over it: its entries join. Every such pair is tried in turn.
#[test]
fn a_move_between_tracks_of_multi_track_pieces_is_drawn_once() {
    let mut a = api();
    assert_eq!(a.add_route(&[free(0.0, 0.0), free(2000.0, 0.0)].concat(), &[], 3, false), 0, "{}", a.issues());
    let e0 = first_edge(&a);
    let n = if a.w.net.node_x[a.w.net.edge_a[e0 as usize] as usize] > 1000.0 { a.w.net.edge_a[e0 as usize] } else { a.w.net.edge_b[e0 as usize] };
    assert_eq!(a.add_route(&[[1.0, n as f64, 2000.0, 0.0, 0.0], free(4000.0, 0.0)].concat(), &[], 3, false), 0, "{}", a.issues());
    let e1 = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e) && e != e0).unwrap();
    // (two-way, so every pair of tracks a stored pair joins is a move)
    assert_eq!(a.set_tracks_way(&[e0, e0, e0, e1, e1, e1], &[0, 1, 2, 0, 1, 2], &[3; 6]), 0, "{}", a.issues());
    if a.w.net.node_ends(n).iter().any(|x| x.at.id == 0) {
        assert!(super::super::tests::conns_tests::convert(&mut a, n));
    }
    let ends = a.w.net.node_ends(n);
    assert!(ends.len() == 6 && ends.iter().all(|x| x.at.id != 0), "{ends:?}");
    let base = a.w.net.conns_at(n).to_vec();
    fn track(net: &Network, e: &NodeEnd) -> TrackId {
        net.piece_tracks(e.edge).find(|&t| net.edge_recs[e.edge as usize].slot_of(net.track(t).key) == Some(e.slot as u8)).unwrap()
    }
    fn at_node(net: &Network, e: &NodeEnd) -> [f64; 3] {
        net.track_rail(track(net, e)).point(e.w as f64 * net.edge_len[e.edge as usize])
    }
    let mut tried = 0;
    for x in ends.iter().filter(|x| x.edge == e0) {
        for y in ends.iter().filter(|y| y.edge == e1) {
            let (p, q) = (at_node(&a.w.net, x), at_node(&a.w.net, y));
            if (p[0] - q[0]).hypot(p[1] - q[1]) <= JOIN_M {
                continue;
            }
            let mut pairs = base.clone();
            pairs.push((x.at.id, y.at.id));
            a.w.net.set_conns(n, pairs);
            a.w.reload();
            let net = &a.w.net;
            let (tx, ty) = (track(net, x), track(net, y));
            let leads: Vec<Lead> = net.leads_at(&[e0, e1]).into_iter().filter(|l| l.node == n).collect();
            assert_eq!(leads.len(), 1, "{x:?} {y:?}: one lead: {leads:?}");
            let l = leads[0];
            let (host, from) = if l.track == tx { (ty, x) } else { (tx, y) };
            assert_eq!(net.track(host).piece, l.piece, "along the other piece");
            let mut across = [None; 2];
            across[l.end as usize] = Some(l.track);
            let (moved, bits) = lead_ends(&leads, net.track_rail(host), across);
            assert_ne!(bits, 0, "{x:?} {y:?}: the train runs over the lead");
            let m = moved.point(l.end as f64 * net.edge_len[l.piece as usize]);
            let f = at_node(net, from);
            assert!((m[0] - f[0]).hypot(m[1] - f[1]) <= JOIN_M, "{x:?} {y:?}: joins {m:?} {f:?}");
            a.w.net.set_conns(n, base.clone());
            a.w.reload();
            tried += 1;
        }
    }
    assert!(tried >= 4, "the outer tracks' pairs at least: {tried}");
}

/// Emitting everything for a multi-station double + quad network with crossovers is quick (the map asks after every
/// edit; incremental `_of` calls ask less).
#[test]
fn polylines_are_quick() {
    let (mut a, _) = run(2, &[800.0, 2400.0, 4000.0, 5600.0, 7200.0], true, true);
    let far = [free(0.0, 3000.0), free(8000.0, 3000.0)].concat();
    assert_eq!(a.add_route(&far, &[], 4, false), 0, "{}", a.issues());
    let quad = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e) && a.w.net.edge_tracks[e as usize] == 4).unwrap();
    for (i, x) in [1000.0, 7000.0].into_iter().enumerate() {
        let e = if i == 0 { quad } else { (0..a.w.net.edge_count() as u32).filter(|&e| a.w.net.edge_ok(e) && a.w.net.edge_tracks[e as usize] == 4).last().unwrap() };
        assert_eq!(a.add_station(3, e, x, 3000.0, 200, format!("Q{i}")), 0, "{}", a.issues());
    }
    let q: Vec<u32> = (0..a.w.net.node_count() as u32).filter(|&k| a.w.net.node_ok(k) && a.w.net.platform_len(k) > 0 && a.w.net.node_y[k as usize] > 2000.0).collect();
    line(&mut a, &q);
    use crate::track::geom::POSITIONS;
    POSITIONS.take();
    let size = a.rail_polylines().len() + a.line_polylines().len() + a.stop_stand_points().len();
    assert!(size > 0);
    crate::track::tests::assert_work("polyline positions", POSITIONS.take(), 3_821);
    check_i5(&a, "double+quad");
}

/// T-5770 (R37): `station_platform_way` / `platform_way` stitches a platform's tracks across a joint it continues over
/// (cut to `[s - half, s + half]`), and `take_touched` includes the anchor when its far piece changes.
#[test]
fn t5770_platform_way_crosses_joint_and_touched_tracks_far_piece() {
    use crate::track::wasm::test_util::scenes::{double_line, piece_near};
    let s = double_line();
    let mut a = s.a;
    assert_eq!(a.add_point(s.main, 1540.0, 0.0), 0, "{}", a.issues());
    assert_eq!(a.set_edges_limit(&[piece_near(&a, 1600.0, 0.0)], 80), 0, "{}", a.issue_kinds());
    // Mid at 1500, 200 m -> 1400..1600, running 60 m onto the far piece past the speed-limit joint at 1540
    assert_eq!(a.set_station_props(s.mid, 200, "Mid".into()), 0, "{}", a.issue_kinds());
    let far = piece_near(&a, 1600.0, 0.0);
    let raw = a.station_platform_way(s.mid);
    let (rows, pts) = unpack(&raw, PLAT_STRIDE);
    assert_eq!(rows.len(), 2, "two platform tracks");
    let k = a.w.net.k_at(a.w.net.node_y[s.mid as usize]);
    let mid_x = a.w.net.node_x[s.mid as usize];
    for r in &rows {
        let (first, count) = (r[2] as usize, r[3] as usize);
        assert!(count >= 2, "at least two points per track");
        let seg = &pts[first..first + count];
        let x0 = seg[0][0];
        let x1 = seg[count - 1][0];
        let span_m = (x1 - x0).abs() / k;
        assert!((span_m - 200.0).abs() < 1.0, "platform spans 200 m across the joint: {span_m}");
        assert!(x1.max(x0) > mid_x + 50.0 * k, "reaches onto the far piece past x=1540: {x0}..{x1} vs mid {mid_x}");
        // continuous across the joint (no jump)
        for w in seg.windows(2) {
            assert!((w[1][1] - w[0][1]).abs() < 0.1 * k, "no lateral jump across joint: {w:?}");
        }
    }
    // Editing the far piece marks Mid in take_touched so the app re-reads its platform line
    let _ = a.take_touched();
    assert_eq!(a.set_edges_limit(&[far], 90), 0, "{}", a.issue_kinds());
    let touched = a.take_touched();
    let ne = touched[0] as usize;
    let nodes = &touched[1 + ne..];
    assert!(nodes.contains(&s.mid), "take_touched includes Mid ({}) when far piece changes: {nodes:?}", s.mid);
}

/// T-5770 (R37): a one-track platform crossing a 2-to-3-track joint samples its own track's offset on the far piece,
/// and `preview_station` populates `preview_platform_way` for the planned station.
#[test]
fn t5770_platform_way_2_to_3_track_single_platform_follows_far_offset() {
    use crate::track::net::TrackRec;
    use crate::track::wasm::test_util::scenes::{double_line, piece_near};
    let s = double_line();
    let mut a = s.a;
    assert_eq!(a.add_point(s.main, 2000.0, 0.0), 0, "{}", a.issues());
    let e1 = piece_near(&a, 1900.0, 0.0);
    let e2 = piece_near(&a, 2100.0, 0.0);
    // Add a 3rd track at -6 m on e2 so e1 (2 tracks: +2, -2) meets e2 (3 tracks: +2, -2, -6) with tracks 0 & 1 in line
    let mut ed = a.w.net.edge_data(e2).unwrap();
    let mut recs = ed.tracks.recs().to_vec();
    recs[0].off = Some(200);
    recs[1].off = Some(-200);
    let next_key = recs.iter().map(|r| r.key).max().unwrap_or(0) + 1;
    recs.push(TrackRec { key: next_key, off: Some(-600), end: [0; 2], ..recs[recs.len() - 1] });
    ed.tracks = crate::track::net::Tracks::from_recs(recs);
    // T-6583: The third track fixture replaces retained records.
    assert_eq!(a.run(Op::Edge { id: e2, data: Some(ed) }), 0, "{}", a.issue_kinds());
    let key0 = a.w.net.edge_recs[e1 as usize].recs()[0].key;
    let k = a.w.net.k_at(0.0);
    let s_near = a.w.net.project(e1, 1960.0, 0.0).0;
    let raw = a.platform_way(e1, s_near, 200, &[key0]);
    let (rows, pts) = unpack(&raw, PLAT_STRIDE);
    assert_eq!(rows.len(), 1, "one platform track");
    assert!((rows[0][1] - 2.0).abs() < 0.05, "track 0 offset is +2 m: {}", rows[0][1]);
    let seg = &pts[rows[0][2] as usize..rows[0][2] as usize + rows[0][3] as usize];
    assert!(seg.iter().any(|p| p[0] > 2040.0 * k), "reaches onto the 3-track far piece: {seg:?}");
    for p in seg.iter().filter(|p| p[0] > 2000.0 * k) {
        assert!((p[1] - 2.0 * k).abs() < 0.1 * k, "far-piece point sits at track 0's +2 m offset: {p:?}");
    }
    // No-template preview_station also populates preview_platform_way across the joint
    let _ = a.preview_station(3, e1, 1960.0, 0.0, 200);
    let pway = a.preview_platform_way();
    let (prows, ppts) = unpack(&pway, PLAT_STRIDE);
    assert_eq!(prows.len(), 2, "preview walks both planned tracks");
    let pseg = &ppts[prows[0][2] as usize..prows[0][2] as usize + prows[0][3] as usize];
    assert!(pseg.iter().any(|p| p[0] > 2040.0 * k), "preview_platform_way crosses onto far piece");
}

/// T-5796: checks that every crossover single in `singles` has no spread push of its own, joins its linked
/// host tracks within `JOIN_M` (`track_pos_at`) and passes `check_i5`.
fn assert_crossover_joined(a: &TrackApi, singles: &[u32], expect_drift: bool, label: &str) {
    let net = &a.w.net;
    let mut max_drift = 0.0f64;
    for &s in singles {
        assert_eq!(net.edge_tracks[s as usize], 1, "{label}: single {s}");
        let key = net.edge_recs[s as usize].recs()[0].key;
        let len = net.edge_len[s as usize];
        assert!(net.spread_push_at(s, key, 0.0, &[]).abs() < 1e-9, "{label}: single {s} has no push at a");
        assert!(net.spread_push_at(s, key, len, &[]).abs() < 1e-9, "{label}: single {s} has no push at b");
        for w in 0..2 {
            let ends = net.linked_ends(s << 1 | w as u32, 0);
            assert_eq!(ends.len(), 1, "{label}: single {s} end {w} linked");
            let (o, slot) = ends[0];
            let (oe, ow) = (o >> 1, o & 1);
            let okey = net.edge_recs[oe as usize].recs()[slot].key;
            let os = if ow == 0 { 0.0 } else { net.edge_len[oe as usize] };
            let host_off = net.track_off_at(oe, okey, os);
            let host_in_s = if (ow == 1) == (w == 0) { host_off } else { -host_off };
            let stored = net.track_laid_at(s, key, w as f64 * len);
            max_drift = max_drift.max((host_in_s - stored).abs());
            let (sx, sy, _) = net.track_pos_at(s, key, w as f64 * len);
            let (hx, hy, _) = net.track_pos_at(oe, okey, os);
            let gap = (sx - hx).hypot(sy - hy) / net.k_at(sy);
            assert!(gap < JOIN_M, "{label}: single {s} end {w} is {gap:.3} m from host track");
        }
    }
    if expect_drift {
        assert!(max_drift > 0.5, "{label}: premise: host moved >0.5 m from single's stored end (got {max_drift:.3} m)");
    } else {
        assert!(max_drift < 1e-3, "{label}: stored crossover end differs from host by {max_drift:.4} m");
    }
    check_i5(a, label);
}

#[test]
fn t6580_station_edits_keep_the_single_on_its_track() {
    let mut a = api();
    a.set_auto_crossovers(false);
    assert_eq!(a.add_route(&[free(0.0, 0.0), free(4000.0, 0.0)].concat(), &[], 2, false), 0);
    let e = first_edge(&a);
    assert_eq!(a.set_tracks_way(&[e, e], &[0, 1], &[3, 3]), 0);
    a.set_route_join(&[1500.0, 2.0, 1700.0, -2.0]);
    assert_eq!(a.add_route(&[on(e, 1500.0, 2.0), on(e, 1700.0, -2.0)].concat(), &[], 1, false), 0);
    let s = a.route_pieces[0];
    let west = edge_over(&a, 1390.0);
    let key = a.w.net.edge_recs[s as usize].recs()[0].key;
    let at_joint = |a: &TrackApi| a.w.net.track_laid_at(s, key, 0.0);
    let initial = at_joint(&a);
    assert_eq!(a.add_station_as(3, west, 1390.0, 0.0, 160, "Isl".into(), TEMPLATE_ISLAND, 2, 1390.0, 0.0), 0, "{}", a.issues());
    let island = station_at(&a, 1390.0);
    assert_crossover_joined(&a, &[s], false, "placed");
    let placed = at_joint(&a);
    assert!((placed - initial).abs() > 1e-3);
    assert_eq!(a.set_station_props(island, 200, "Isl".into()), 0, "{}", a.issues());
    assert_crossover_joined(&a, &[s], false, "lengthened");
    assert!((at_joint(&a) - placed).abs() > 1e-3);
    assert_eq!(a.remove_station(island), 0, "{}", a.issues());
    assert_crossover_joined(&a, &[s], false, "removed");
    assert!((at_joint(&a) - initial).abs() < 1e-3);
}

/// T-5796 (I5): adding an island station whose spread S runs past an earlier crossover (single or scissors)
/// keeps every crossover end joined to its moved host track.
#[test]
fn t5796_spread_over_an_earlier_crossover_keeps_it_joined() {
    for paired in [false, true] {
        let label = if paired { "spread-over-scissors" } else { "spread-over-single" };
        let mut a = api();
        a.set_auto_crossovers(false);
        assert_eq!(a.add_route(&[free(0.0, 0.0), free(4000.0, 0.0)].concat(), &[], 2, false), 0, "{label}: {}", a.issues());
        let e = first_edge(&a);
        assert_eq!(a.set_tracks_way(&[e, e], &[0, 1], &[3, 3]), 0, "{label}: {}", a.issues());
        a.set_route_join(&[1500.0, 2.0, 1700.0, -2.0]);
        assert_eq!(a.add_route(&[on(e, 1500.0, 2.0), on(e, 1700.0, -2.0)].concat(), &[], 1, false), 0, "{label}: {}", a.issues());
        let s1 = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e) && a.w.net.edge_tracks[e as usize] == 1).unwrap();
        let (n1, n2) = (a.w.net.edge_a[s1 as usize], a.w.net.edge_b[s1 as usize]);
        let (n1, n2) = if a.w.net.node_x[n1 as usize] < a.w.net.node_x[n2 as usize] { (n1, n2) } else { (n2, n1) };
        let mut singles = vec![s1];
        if paired {
            a.set_route_join(&[1500.0, -2.0, 1700.0, 2.0]);
            let pts = [[1.0, n1 as f64, 1500.0, -2.0, 0.0], [1.0, n2 as f64, 1700.0, 2.0, 0.0]].concat();
            assert_eq!(a.add_route(&pts, &[], 1, false), 0, "{label} second single: {}", a.issues());
            let s2 = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e) && a.w.net.edge_tracks[e as usize] == 1 && e != s1).unwrap();
            singles.push(s2);
        }
        // Make middle double piece one-way westbound so eastbound trains take the crossover.
        let mid = (0..a.w.net.edge_count() as u32)
            .find(|&e| a.w.net.edge_ok(e) && a.w.net.edge_tracks[e as usize] == 2 && [a.w.net.edge_a[e as usize], a.w.net.edge_b[e as usize]].iter().all(|k| [n1, n2].contains(k)))
            .unwrap();
        let mut d = a.w.net.edge_data(mid).unwrap();
        for r in d.tracks.recs_mut() {
            r.way = 2;
        }
        assert_eq!(a.run(lay_piece(&a.w.net, mid, d)), 0, "{label}: {}", a.issues());
        // Island station whose platform ends ~10 m before node 1500 so its S runs past the crossover node.
        let west = edge_over(&a, 1390.0);
        assert_eq!(a.add_station_as(3, west, 1390.0, 0.0, 200, "Isl".into(), TEMPLATE_ISLAND, 2, 1390.0, 0.0), 0, "{label}: {}", a.issues());
        for x in [300.0, 3700.0] {
            let ex = edge_over(&a, x);
            assert_eq!(a.add_station(2, ex, x, 0.0, 120, "End".into()), 0, "{label}: {}", a.issues());
        }
        let st = [station_at(&a, 300.0), station_at(&a, 1390.0), station_at(&a, 3700.0)];
        let _l = line(&mut a, &st);
        assert_crossover_joined(&a, &singles, false, label);
    }
}

/// T-5796 (I5): a crossover (single or scissors) laid inside an island station's spread S stays joined when the
/// station is deleted, and stays joined again after undo.
#[test]
fn t5796_crossover_laid_in_a_spread_stays_joined_when_the_station_goes() {
    for paired in [false, true] {
        let label = if paired { "spread-removed-scissors" } else { "spread-removed-single" };
        let mut a = api();
        a.set_auto_crossovers(false);
        assert_eq!(a.add_route(&[free(0.0, 0.0), free(4000.0, 0.0)].concat(), &[], 2, false), 0, "{label}: {}", a.issues());
        let e = first_edge(&a);
        assert_eq!(a.set_tracks_way(&[e, e], &[0, 1], &[3, 3]), 0, "{label}: {}", a.issues());
        assert_eq!(a.add_station_as(3, e, 1500.0, 0.0, 200, "Isl".into(), TEMPLATE_ISLAND, 2, 1500.0, 0.0), 0, "{label}: {}", a.issues());
        let isl = station_at(&a, 1500.0);
        let recs = a.w.net.edge_recs[e as usize].recs();
        let (k0, k1) = (recs[0].key, recs[1].key);
        let (s0, s1) = (1630.0, 1710.0);
        let (p0x, p0y, _) = a.w.net.track_pos_at(e, k0, s0);
        let (p1x, p1y, _) = a.w.net.track_pos_at(e, k1, s1);
        let (q0x, q0y, _) = a.w.net.track_pos_at(e, k1, s0);
        let (q1x, q1y, _) = a.w.net.track_pos_at(e, k0, s1);
        a.set_route_join(&[p0x, p0y, p1x, p1y]);
        assert_eq!(a.add_route(&[on(e, s0, 0.0), on(e, s1, 0.0)].concat(), &[], 1, false), 0, "{label}: {}", a.issues());
        let x1 = a.route_pieces[0];
        let (n1, n2) = (a.w.net.edge_a[x1 as usize], a.w.net.edge_b[x1 as usize]);
        let (n1, n2) = if a.w.net.node_x[n1 as usize] < a.w.net.node_x[n2 as usize] { (n1, n2) } else { (n2, n1) };
        let mut singles = vec![x1];
        if paired {
            a.set_route_join(&[q0x, q0y, q1x, q1y]);
            let pts = [[1.0, n1 as f64, q0x, q0y, 0.0], [1.0, n2 as f64, q1x, q1y, 0.0]].concat();
            assert_eq!(a.add_route(&pts, &[], 1, false), 0, "{label} second single: {}", a.issues());
            singles.push(a.route_pieces[0]);
        }
        for &s in &singles {
            let key = a.w.net.edge_recs[s as usize].recs()[0].key;
            let len = a.w.net.edge_len[s as usize];
            for w in 0..2 {
                let (o, slot) = a.w.net.linked_ends(s << 1 | w as u32, 0)[0];
                let (oe, ow) = (o >> 1, o & 1);
                let okey = a.w.net.edge_recs[oe as usize].recs()[slot].key;
                let os = if ow == 0 { 0.0 } else { a.w.net.edge_len[oe as usize] };
                let host_off = a.w.net.track_off_at(oe, okey, os);
                let host_in_s = if (ow == 1) == (w == 0) { host_off } else { -host_off };
                let drawn = a.w.net.track_off_at(s, key, w as f64 * len);
                assert!((host_in_s - drawn).abs() < 0.05, "{label}: premise: drawn end {drawn} matches pushed rail {host_in_s}");
            }
        }
        let mid = (0..a.w.net.edge_count() as u32)
            .find(|&e| a.w.net.edge_ok(e) && a.w.net.edge_tracks[e as usize] == 2 && [a.w.net.edge_a[e as usize], a.w.net.edge_b[e as usize]].iter().all(|k| [n1, n2].contains(k)))
            .unwrap();
        let mut d = a.w.net.edge_data(mid).unwrap();
        for r in d.tracks.recs_mut() {
            r.way = 2;
        }
        assert_eq!(a.run(lay_piece(&a.w.net, mid, d)), 0, "{label}: {}", a.issues());
        for x in [300.0, 3700.0] {
            let ex = edge_over(&a, x);
            assert_eq!(a.add_station(2, ex, x, 0.0, 120, "End".into()), 0, "{label}: {}", a.issues());
        }
        let st = [station_at(&a, 300.0), station_at(&a, 3700.0)];
        let _l = line(&mut a, &st);

        // Delete the island station: host push at n1 drops to 0, crossover stays joined.
        assert_eq!(a.remove_station(isl), 0, "{label} remove: {}", a.issues());
        let host_at_n1 = (0..a.w.net.edge_count() as u32)
            .find(|&e| a.w.net.edge_ok(e) && a.w.net.edge_tracks[e as usize] == 2 && (a.w.net.edge_a[e as usize] == n1 || a.w.net.edge_b[e as usize] == n1))
            .unwrap();
        let h_s = if a.w.net.edge_a[host_at_n1 as usize] == n1 { 0.0 } else { a.w.net.edge_len[host_at_n1 as usize] };
        for r in a.w.net.edge_recs[host_at_n1 as usize].recs() {
            assert!(a.w.net.spread_push_at(host_at_n1, r.key, h_s, &[]).abs() < 1e-9, "{label}: premise: host push is 0 after delete");
        }
        assert_crossover_joined(&a, &singles, false, &format!("{label}-after-delete"));

        // Undo restores the spread: host is pushed again and crossover stays joined.
        assert_eq!(a.undo(), 0, "{label}: undo remove_station");
        let push_back: f64 = a.w.net.edge_recs[host_at_n1 as usize].recs().iter().map(|r| a.w.net.spread_push_at(host_at_n1, r.key, h_s, &[]).abs()).fold(0.0, f64::max);
        assert!(push_back > 0.5, "{label}: premise: undo restores host push > 0.5 m (got {push_back:.3} m)");
        assert_crossover_joined(&a, &singles, false, &format!("{label}-after-undo"));
    }
}

/// T-5833 (L1a): one-way double with built stations and auto blueprint crossovers emits both spines joined end-to-end
/// within 0.5 m before and after `construct_all`, with faded/blueprint flags flipping once constructed.
#[test]
fn t5833_one_way_double_auto_blueprint_crossover_spines_join_before_and_after_construct() {
    let mut a = TrackApi::new(-73.985, 40.758, false);
    a.set_cash(1e10);
    a.set_auto_crossovers(true);
    assert_eq!(a.add_route(&[free(0.0, 0.0), free(6000.0, 0.0)].concat(), &[], 2, false), 0, "{}", a.issues());
    for (i, x) in [800.0, 3000.0, 5200.0].into_iter().enumerate() {
        let e = edge_over(&a, x);
        assert_eq!(a.add_station(3, e, x, 0.0, 200, format!("S{i}")), 0, "station {i}: {}", a.issues());
    }
    assert_eq!(a.construct_all(), 0, "construct base track and stations: {}", a.issues());
    let st: Vec<u32> = [800.0, 3000.0, 5200.0].into_iter().map(|x| station_at(&a, x)).collect();
    let l = line(&mut a, &st);
    // Auto crossovers laid by `set_line_with_trains` are blueprints until `construct_all`.
    let has_bp_xo = (0..a.w.net.edge_count() as u32).any(|e| a.w.net.edge_ok(e) && a.w.net.edge_tracks[e as usize] == 1 && !a.w.net.edge_built[e as usize]);
    assert!(has_bp_xo, "premise: auto crossover is blueprint before construct_all");
    assert!(!a.w.net.line_constructed(l), "premise: line is not wholly constructed while turnback crossovers are blueprint");

    let lv = a.line_polylines();
    let (all, _) = unpack(&lv, LINE_STRIDE);
    let rows = routed(&all);
    let r0: Vec<&[f64]> = rows.iter().copied().filter(|r| r[0] == l as f64 && r[1] == 0.0 && r[13] == -1.0).collect();
    let r1: Vec<&[f64]> = rows.iter().copied().filter(|r| r[0] == l as f64 && r[1] == 1.0 && r[13] == -1.0).collect();
    assert!(!r0.is_empty() && !r1.is_empty(), "both spines emitted before construct_all: r0={} r1={}", r0.len(), r1.len());
    let ls = &a.w.svc.lines[l as usize];
    assert!(ls.ok && !ls.running, "not wholly built: Planned until Construct");
    let net = &a.w.net;
    let (back_stops, _) = net.back_run(l).expect("premise: line has a stored return spine");
    for (k, r) in r0.iter().enumerate() {
        assert_ne!(r[8] as u32 & LINE_FADED, 0, "fwd row {k} faded while Planned");
    }
    for (k, r) in r1.iter().enumerate() {
        assert_ne!(r[8] as u32 & LINE_FADED, 0, "return row {k} faded while Planned");
    }
    let xo_rows: Vec<&[f64]> = rows.iter().copied().filter(|r| r[0] == l as f64 && r[13] == -1.0 && net.edge_tracks[r[3] as usize] == 1).collect();
    assert!(!xo_rows.is_empty(), "crossover rows present on spines");
    for r in &xo_rows {
        let f = r[8] as u32;
        assert_eq!(f & (LINE_FADED | LINE_BLUEPRINT), LINE_FADED | LINE_BLUEPRINT, "crossover row {r:?} is faded and blueprint");
    }
    // Stretches start at 0 and end at stops.len() - 2 on both spines, and app_entry is non-decreasing.
    let fwd_stops = net.line_stops(l);
    for (name, sp, n_stops) in [("fwd", &r0, fwd_stops.len()), ("back", &r1, back_stops.len())] {
        assert_eq!(sp[0][10], 0.0, "{name}: starts at stretch 0");
        assert_eq!(sp.last().unwrap()[10], (n_stops - 2) as f64, "{name}: ends at stretch {}", n_stops - 2);
        assert!(sp.windows(2).all(|w| w[1][9] >= w[0][9]), "{name}: app_entry non-decreasing");
    }
    check_i5(&a, "t5833-before-construct");

    assert_eq!(a.construct_all(), 0, "construct crossovers: {}", a.issues());
    assert!(a.w.net.line_constructed(l) && a.w.svc.lines[l as usize].running, "line wholly constructed and running after construct_all");
    let lv2 = a.line_polylines();
    let (all2, _) = unpack(&lv2, LINE_STRIDE);
    let rows2 = routed(&all2);
    let r0_after: Vec<&[f64]> = rows2.iter().copied().filter(|r| r[0] == l as f64 && r[1] == 0.0 && r[13] == -1.0).collect();
    let r1_after: Vec<&[f64]> = rows2.iter().copied().filter(|r| r[0] == l as f64 && r[1] == 1.0 && r[13] == -1.0).collect();
    assert!(!r0_after.is_empty() && !r1_after.is_empty(), "both spines emitted after construct_all");
    assert!(rows2.iter().filter(|r| r[0] == l as f64).all(|r| (r[8] as u32 & (LINE_FADED | LINE_BLUEPRINT | LINE_TURN)) == 0), "no faded, blueprint or turn rows after construct_all");
    check_i5(&a, "t5833-after-construct");
}

/// T-5870: a line whose stops and outward path are all built while its stored return still crosses
/// blueprint track stays Planned (not running) until the rest is constructed.
#[test]
fn t5870_whole_outward_built_blueprint_return_stays_planned_until_construct() {
    let mut a = TrackApi::new(-73.985, 40.758, false);
    a.set_cash(1e10);
    a.set_auto_crossovers(true);
    assert_eq!(a.add_route(&[free(0.0, 0.0), free(6000.0, 0.0)].concat(), &[], 2, false), 0, "{}", a.issues());
    for (i, x) in [800.0, 3000.0, 5200.0].into_iter().enumerate() {
        let e = edge_over(&a, x);
        assert_eq!(a.add_station(3, e, x, 0.0, 200, format!("S{i}")), 0, "station {i}: {}", a.issues());
    }
    assert_eq!(a.construct_all(), 0, "construct base track and stations: {}", a.issues());
    let st: Vec<u32> = [800.0, 3000.0, 5200.0].into_iter().map(|x| station_at(&a, x)).collect();
    let l = line(&mut a, &st);

    // Construct only the blueprint single-track pieces on the outward path, leaving return-only blueprint crossovers.
    let mut outward_bp: Vec<u32> = a
        .w
        .net
        .line_path(l)
        .iter()
        .map(|&p| path_edge(p))
        .filter(|&e| a.w.net.edge_tracks[e as usize] == 1 && !a.w.net.edge_built[e as usize])
        .collect();
    outward_bp.sort_unstable();
    outward_bp.dedup();
    assert!(!outward_bp.is_empty(), "premise: outward path has at least one blueprint single-track crossover");
    assert_eq!(a.construct(&outward_bp, &[]), 0, "construct outward blueprint pieces: {}", a.issues());

    assert!(!a.w.net.line_constructed(l), "premise: line is not wholly constructed while return crosses blueprint");
    let (_, back_path) = a.w.net.back_run(l).expect("premise: line has a stored return");
    assert!(back_path.iter().any(|&p| !a.w.net.entry_built(p)), "premise: stored return still has an unbuilt entry");

    let ls = &a.w.svc.lines[l as usize];
    assert!(ls.ok && !ls.running, "line previews as Planned until return is built: ok={} running={}", ls.ok, ls.running);
    let lv = a.line_polylines();
    let (rows, _) = unpack(&lv, LINE_STRIDE);
    assert!(
        rows.iter().filter(|r| r[0] == l as f64 && r[8] as u32 & LINE_FADED == 0).all(|r| r[8] as u32 & LINE_BLUEPRINT == 0),
        "no unfaded polyline row is blueprint"
    );
    check_i5(&a, "t5870-before-construct");

    assert_eq!(a.construct_all(), 0, "construct remaining crossovers: {}", a.issues());
    let ls_after = &a.w.svc.lines[l as usize];
    assert!(a.w.net.line_constructed(l) && ls_after.running, "line wholly constructed after construct_all");
    let expected_back: Vec<DEntry> = a.w.net.back_run(l).unwrap().1.iter().map(|&p| a.w.net.d_entry(p).unwrap()).collect();
    assert_eq!(ls_after.runs[1].segs, expected_back, "run 1 uses stored return once constructed");
    check_i5(&a, "t5870-after-construct");
}

/// T-5833 (L1a): a rail line that never runs (all blueprint track and stations) still emits both spines,
/// all rows flagged faded and blueprint, joining within 0.5 m.
#[test]
fn t5833_line_that_never_runs_emits_both_spines_faded() {
    let mut a = TrackApi::new(-73.985, 40.758, false);
    a.set_cash(1e10);
    a.set_auto_crossovers(true);
    assert_eq!(a.add_route(&[free(0.0, 0.0), free(4000.0, 0.0)].concat(), &[], 2, false), 0, "{}", a.issues());
    for (i, x) in [800.0, 3200.0].into_iter().enumerate() {
        let e = edge_over(&a, x);
        assert_eq!(a.add_station(3, e, x, 0.0, 200, format!("S{i}")), 0, "station {i}: {}", a.issues());
    }
    let st = [station_at(&a, 800.0), station_at(&a, 3200.0)];
    let l = line(&mut a, &st);
    assert!(!a.w.svc.lines[l as usize].running, "premise: line never runs");
    let lv = a.line_polylines();
    let (rows, _) = unpack(&lv, LINE_STRIDE);
    let r0 = rows.iter().filter(|r| r[0] == l as f64 && r[1] == 0.0 && r[13] == -1.0).count();
    let r1 = rows.iter().filter(|r| r[0] == l as f64 && r[1] == 1.0 && r[13] == -1.0).count();
    assert!(r0 > 0 && r1 > 0, "both spines emitted for unbuilt line: r0={r0} r1={r1}");
    assert!(rows.iter().filter(|r| r[0] == l as f64).all(|r| (r[8] as u32 & (LINE_FADED | LINE_BLUEPRINT)) == (LINE_FADED | LINE_BLUEPRINT)), "all rows faded and blueprint");
    let (joins, gaps) = i5_breaks(&a);
    assert!(joins >= 2 && gaps.is_empty(), "joins={joins} gaps={gaps:?}");
}

/// T-5833 (L1a): a one-way loop emits only the forward spine (no return spine), joining end-to-end within 0.5 m.
#[test]
fn t5833_one_way_loop_emits_forward_spine_only() {
    let (w, n, _e) = crate::track::tests::single_triangle();
    let mut a = api();
    a.w = w;
    let l = line(&mut a, &[n[0], n[1], n[2], n[0]]);
    assert_eq!(a.set_line_one_way(l, true), 0, "{}", a.issues());
    assert!(a.w.net.line_runs_once(l), "premise: one-way loop");
    let lv = a.line_polylines();
    let (rows, _) = unpack(&lv, LINE_STRIDE);
    let r0: Vec<&[f64]> = rows.iter().copied().filter(|r| r[0] == l as f64 && r[1] == 0.0 && r[13] == -1.0).collect();
    let r1: Vec<&[f64]> = rows.iter().copied().filter(|r| r[0] == l as f64 && r[1] == 1.0 && r[13] == -1.0).collect();
    assert!(!r0.is_empty(), "forward spine emitted");
    assert!(r1.is_empty(), "one-way loop has no return spine, got {}", r1.len());
    check_i5(&a, "t5833-one-way-loop");
}

/// T-5852: terminal platform rows reach each terminus platform's far end on `double_line()`, alt rows cover the
/// scissors alternate platforms and opposing crossover legs, and I5 holds across spines and branches.
#[test]
fn t5852_terminal_and_alt_branches_join_spines() {
    use crate::track::wasm::test_util::scenes::double_line;
    let s = double_line();
    let a = &s.a;
    let net = &a.w.net;
    let lv = a.line_polylines_of(&[s.line]);
    let (all, pts) = unpack(&lv, LINE_STRIDE);
    let rows = routed(&all);
    let term: Vec<&[f64]> = rows.iter().copied().filter(|r| r[0] == s.line as f64 && r[8] as u32 & LINE_TERMINAL != 0).collect();
    let alt: Vec<&[f64]> = rows.iter().copied().filter(|r| r[0] == s.line as f64 && r[8] as u32 & LINE_ALT != 0).collect();
    assert_eq!(term.len(), 2, "one terminal platform extension per spine end (East for run 0, West for run 1): {term:?}");
    let k = net.k_at(0.0);
    // East at 2700 (120 m platform -> far end at 2760), West at 300 (120 m platform -> far end at 240)
    let east_term = term.iter().find(|r| r[1] == 0.0).expect("run 0 terminal row at East");
    let east_end = row_pts(east_term, &pts).last().unwrap();
    assert!((east_end[0] / k - 2760.0).abs() < 1.0, "East terminal row reaches platform end 2760: {}", east_end[0] / k);
    let west_term = term.iter().find(|r| r[1] == 1.0).expect("run 1 terminal row at West");
    let west_end = row_pts(west_term, &pts).last().unwrap();
    assert!((west_end[0] / k - 240.0).abs() < 1.0, "West terminal row reaches platform end 240: {}", west_end[0] / k);
    assert!(!alt.is_empty(), "TERMINAL scissors at West and East emit alt branch rows");
    assert!(alt.iter().any(|r| r[1] == 0.0) && alt.iter().any(|r| r[1] == 1.0), "alt rows on both runs: {alt:?}");
    assert!(alt.iter().all(|r| r[2] == 0.0 && r[9] == -1.0 && r[13] >= 0.0), "each alt row is entry 0 of its own branch");
    check_i5(a, "t5852-double-line");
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

#[test]
fn t6431_strokes_follow_moved_ends_within_one_pitch() {
    let scene = crate::track::wasm::test_util::scenes::double_line();
    let net = &scene.a.w.net;
    let e = scene.main;
    let [a, b] = [0, 1].map(|i| net.piece_tracks(e).nth(i).unwrap());
    let row = |t, end| LineRow {
        rail: net.track_rail(t).moved_to(0, end),
        window: [0.0, net.edge_len[e as usize]],
        nodes: (net.edge_a[e as usize], net.edge_b[e as usize]),
        run: 0, entry: 0, dir: 0, flags: 1, app_entry: 0, stretch: 0, branch: -1,
    };
    let sign = net.track_rail(a).off_at(0.0).signum();
    for (half, paired) in [(2.0, true), (2.01, false), (6.0, false)] {
        let rows = [row(a, sign * half), row(b, -sign * half), row(a, sign * half), row(a, sign * (half + 1.5))];
        let groups = stroke_groups(net, &rows);
        assert_eq!(groups[0].pair.is_some(), paired, "gap {} m", 2.0 * half);
        assert!(groups[0].members.contains(&2));
        assert_eq!(groups.last().unwrap().members, [3]);
    }
}

#[test]
fn t6364_loop_pair_closes_onto_single() {
    let s = crate::track::wasm::test_util::scenes::single_loop();
    let buf = s.a.line_polylines_of(&[s.line]);
    let (all, pts) = unpack(&buf, LINE_STRIDE);
    let raw = &buf[1 + all.len() * LINE_STRIDE..];
    let rows = routed(&all);
    let mut ends = [0, 0];
    for (i, stroke) in all.iter().filter(|r| r[8] as u32 & LINE_STROKE != 0).enumerate() {
        if stroke[3] != s.loop_piece as f64 || stroke[8] as u32 & LINE_PAIR == 0 {
            continue;
        }
        let mid = row_pts(stroke, &pts);
        let members: Vec<_> = rows.iter().filter(|r| r[14] == i as f64).collect();
        assert_eq!(members.len(), 2);
        for side in 0..2 {
            let station = stroke[11 + side] == s.loop_station as f64;
            ends[station as usize] += 1;
            let j = if side == 0 { 0 } else { mid.len() - 1 };
            let lane = raw[(stroke[15] as usize + j) * LINE_PT_STRIDE + 3];
            let want = if station { 1.0 } else { 0.0 };
            assert!((lane - want).abs() <= JOIN_M / TRACK_PITCH_M, "lane {lane}, expected {want} at {stroke:?}");
            let [x, y] = mid[j];
            let [u, v] = mid[if side == 0 { 1 } else { j - 1 }];
            let k = s.a.w.net.k_at(y);
            let half = lane * TRACK_PITCH_M * k / 2.0 / (u - x).hypot(v - y);
            let rails = [0, 1].map(|m| {
                let r = members[m];
                let rail = row_pts(r, &pts);
                rail[if (r[5] == stroke[5]) == (side == 0) { 0 } else { rail.len() - 1 }]
            });
            let fits = |sign: f64, [a, b]: [f64; 2]| {
                (x + sign * half * (v - y) - a).hypot(y - sign * half * (u - x) - b) <= JOIN_M * k
            };
            assert!([-1.0, 1.0].iter().any(|&sign| fits(sign, rails[0]) && fits(-sign, rails[1])), "{stroke:?} misses {rails:?}");
        }
    }
    assert!(ends.iter().all(|&n| n > 0), "both merge and station ends: {ends:?}");
    check_i5(&s.a, "single_loop");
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

#[test]
fn paired_strokes_reach_both_rails_through_a_turn() {
    let s = crate::track::wasm::test_util::scenes::y_junction();
    let net = &s.a.w.net;
    let data = s.a.line_polylines_of(&[s.branch_line]);
    let (rows, _) = unpack(&data, LINE_STRIDE);
    let raw = &data[1 + rows.len() * LINE_STRIDE..];
    let mut ends = vec![];
    for r in rows.into_iter().filter(|r| r[8] as u32 & LINE_PAIR != 0) {
        let rails: Vec<_> = net.piece_tracks(r[3] as u32).map(|t| net.track_rail(t)).collect();
        let mut ss = mid_chainages(&rails[0], &rails[1], r[6], r[7]);
        if r[5] == 1.0 {
            ss.reverse();
        }
        assert_eq!(ss.len(), r[16] as usize);
        for (i, at) in ss.into_iter().enumerate() {
            let j = (r[15] as usize + i) * LINE_PT_STRIDE;
            let p = &raw[j..j + LINE_PT_STRIDE];
            let k = net.k_at(p[1]);
            let half = p[3] * TRACK_PITCH_M * k / 2.0;
            for rail in &rails {
                let q = rail.point(at);
                assert!([-half, half].iter().any(|d| (p[0] + d * p[4] - q[0]).hypot(p[1] + d * p[5] - q[1]) < 1e-6 * k));
            }
            if (i == 0 && r[11] == s.junction as f64) || (i + 1 == r[16] as usize && r[12] == s.junction as f64) {
                ends.push([p[4], p[5]]);
            }
        }
    }
    assert_eq!(ends.len(), 2);
    assert!((ends[0][0] * ends[1][0] + ends[0][1] * ends[1][1]).abs() > 1.0 - 1e-12);
}

/// T-6004 (E19, Tallinn east of Madara): a double with one track two-way runs ways of its own and is drawn track by
/// track; a line over both its tracks is still one stroke there, on their middle.
#[test]
fn t6004_double_with_own_ways_is_one_stroke() {
    use crate::track::wasm::test_util::scenes::double_line;
    let s = double_line();
    let mut a = s.a;
    let e = s.main;
    let mut d = a.w.net.edge_data(e).unwrap();
    if let Some(r) = d.tracks.recs_mut().into_iter().next() {
        r.way = 3;
    }
    assert_eq!(a.run(lay_piece(&a.w.net, e, d)), 0, "{}", a.issues());
    let net = &a.w.net;
    assert!(net.edge_recs[e as usize].own_ways() && net.drawn_by_track(e), "premise: piece {e} runs ways of its own");
    let (strokes, members, _) = strokes_of(&a, s.line);
    let own: Vec<usize> = (0..strokes.len()).filter(|&i| strokes[i][3] == e as f64 && members[i].iter().any(|m| m[4] != members[i][0][4])).collect();
    assert!(!own.is_empty(), "premise: the line runs both tracks of piece {e}");
    for i in own {
        assert!(strokes[i][8] as u32 & LINE_PAIR != 0, "on the middle: {:?}", strokes[i]);
    }
    check_i5(&a, "t6004-own-ways");
}

/// T-6004 (E19): island platforms push a double's tracks apart (station spreads): there a line keeps a stroke on each
/// track (the plain double's one stroke is `t6004_two_way_plain_double_is_one_stroke_on_the_middle`).
#[test]
fn t6004_pushed_apart_double_keeps_a_stroke_per_track() {
    let (a, l) = run(2, &[800.0, 4000.0, 7200.0], true, true);
    let net = &a.w.net;
    let spread = net.spread_all();
    let lv = a.line_polylines_of(&[l]);
    let (all, _) = unpack(&lv, LINE_STRIDE);
    let rows = routed(&all);
    let both = |e: u32| rows.iter().filter(|r| r[3] == e as f64).map(|r| r[4] as i64).collect::<std::collections::HashSet<i64>>().len() == 2;
    let pushed: Vec<u32> = rows.iter().map(|r| r[3] as u32).filter(|&e| spread.pieces.contains(&e) && net.edge_tracks[e as usize] == 2 && both(e)).collect();
    assert!(!pushed.is_empty(), "premise: the line runs both tracks of a pushed-apart double");
    for &e in &pushed {
        assert_eq!(both_track_strokes(&a, l, e), (0, 0), "piece {e}: a stroke per track");
    }
    check_i5(&a, "t6004-islands");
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

/// T-6004 (E19, Tallinn's Bastioni): a return run that runs on past its end station to a crossover and back passes both
/// tracks of the double beyond the platform; it is one stroke there.
#[test]
fn t6004_out_and_back_over_a_double_is_one_stroke() {
    let (a, l, ..) = crate::track::runs::tests::end_line(200.0, [2580.0, 2650.0], None);
    let net = &a.w.net;
    let lv = a.line_polylines_of(&[l]);
    let (all, _) = unpack(&lv, LINE_STRIDE);
    let rows = routed(&all);
    let both: Vec<u32> = rows
        .iter()
        .filter(|r| r[1] == 1.0 && net.edge_tracks[r[3] as usize] == 2)
        .filter(|r| rows.iter().any(|q| q[1] == 1.0 && q[3] == r[3] && q[4] != r[4] && (q[6] - r[6]).abs() < 1e-3 && (q[7] - r[7]).abs() < 1e-3))
        .map(|r| r[3] as u32)
        .collect();
    assert!(!both.is_empty(), "premise: the return run goes out and back over both tracks of a piece");
    for &e in &both {
        assert!(net.shares_line_stroke(e), "premise: piece {e} is a plain double");
        let (n, pair) = both_track_strokes(&a, l, e);
        assert!(n >= 1 && pair == n, "piece {e}: one stroke over both tracks per window: {n} {pair}");
    }
    check_i5(&a, "t6004-out-and-back");
}

/// T-6004 (E19): on single track a two-way line's rows of both runs share one stroke on the rail.
#[test]
fn t6004_two_way_single_track_is_one_stroke_on_its_rail() {
    let (a, l) = run(1, &[1000.0, 4000.0, 7000.0], false, false);
    let net = &a.w.net;
    let (strokes, members, pts) = strokes_of(&a, l);
    let rv = a.rail_polylines();
    let (rails, rpts) = unpack(&rv, RAIL_STRIDE);
    let single: Vec<usize> = (0..strokes.len()).filter(|&i| net.edge_tracks[strokes[i][3] as usize] == 1).collect();
    assert!(!single.is_empty(), "strokes on the single track");
    for i in single {
        let (p, m) = (&strokes[i], &members[i]);
        assert!(p[8] as u32 & LINE_PAIR == 0 && m.iter().any(|r| r[1] == 0.0) && m.iter().any(|r| r[1] == 1.0), "both runs, on the rail: {p:?} {m:?}");
        let rail = rails.iter().find(|r| r[5] == RAIL_TRACK && r[0] == p[3]).map(|r| row_pts(r, &rpts)).unwrap();
        assert!(row_pts(p, &pts).iter().all(|q| dist_to(*q, rail) < 0.01), "on its rail: {p:?}");
    }
    check_i5(&a, "t6004-single");
}

/// T-5852: a node-station terminus with continuing track past it emits a terminal platform branch reaching `half` m
/// onto the continuing piece, attached to the station node on the spine.
#[test]
fn t5852_node_station_terminus_emits_terminal_branch() {
    use crate::track::tests::{edge, node, station, world};
    let mut w = world();
    let (n0, n1, n2, n3) = (node(&mut w, 0.0, 0.0, 0), node(&mut w, 1000.0, 0.0, 0), node(&mut w, 2000.0, 0.0, 0), node(&mut w, 3000.0, 0.0, 0));
    edge(&mut w, n0, n1, &[], 0).unwrap();
    edge(&mut w, n1, n2, &[], 0).unwrap();
    edge(&mut w, n2, n3, &[], 0).unwrap();
    station(&mut w, n1, 120);
    station(&mut w, n2, 120);
    let mut a = api();
    a.w = w;
    let l = line(&mut a, &[n1, n2]);
    let lv = a.line_polylines_of(&[l]);
    let (all, pts) = unpack(&lv, LINE_STRIDE);
    let rows = routed(&all);
    let term: Vec<&[f64]> = rows.iter().copied().filter(|r| r[0] == l as f64 && r[8] as u32 & LINE_TERMINAL != 0).collect();
    assert_eq!(term.len(), 2, "one terminal branch per node-station terminus (E for run 0, W for run 1): {term:?}");
    let k = a.w.net.k_at(0.0);
    let east_term = term.iter().find(|r| r[1] == 0.0).expect("run 0 terminal row past E");
    assert_eq!(east_term[11] as u32, n2, "East terminal row attaches at E");
    let east_end = row_pts(east_term, &pts).last().unwrap();
    assert!((east_end[0] / k - 2060.0).abs() < 1.0, "East terminal row reaches 2060: {}", east_end[0] / k);
    let west_term = term.iter().find(|r| r[1] == 1.0).expect("run 1 terminal row past W");
    assert_eq!(west_term[11] as u32, n1, "West terminal row attaches at W");
    let west_end = row_pts(west_term, &pts).last().unwrap();
    assert!((west_end[0] / k - 940.0).abs() < 1.0, "West terminal row reaches 940: {}", west_end[0] / k);
    check_i5(&a, "t5852-node-terminus");
}

/// T-5857 (R37): `station_slot_offs` and `station_pick`'s offset column match the drawn rails from `rail_polylines_of`
/// within 1 cm on eased track, node stations, and pushed-apart four-track stations.
#[test]
fn t5857_station_offsets_are_the_drawn_rails() {
    use crate::track::params::PLATFORM_MIN;
    use crate::track::wasm::stations::{STATION_PICK_HEADER, STATION_PICK_STRIDE, TEMPLATE_SIDE};
    use crate::track::wasm::test_util::scenes::{eased_joint, four_track, node_station};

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
                let offs = a.w.net.slot_offs_at(piece, s);
                offs.len() == 2 && (offs[0] - offs[1]).abs() > 5.0 && (offs[0] - offs[1]).abs() < 11.0
            }
        })
        .expect("an eased chainage on narrow_piece clear of the taper joint with spacing between 5 and 11 m");
    let (mx, my, th) = crate::track::geom::pos_at(a.w.net.edge_pieces(piece), s_mid);
    let pick = a.station_pick(piece, mx, my, plat, TEMPLATE_SIDE, 2, mx, my);
    assert!(!pick.is_empty(), "station_pick accepted on eased double at s={s_mid}");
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

    // 2. Node station: Mid has 3 offsets equal to slot_offs_at(xm, end)
    let ns = node_station();
    let (ns_e, ns_s) = ns.a.w.net.slot_place(ns.mid).expect("slot_place for Mid");
    let ns_offs = ns.a.station_slot_offs(ns.mid);
    assert_eq!(ns_offs.len(), 3, "Mid has 3 slot offsets: {ns_offs:?}");
    let expected_ns = ns.a.w.net.slot_offs_at(ns.xm, if ns_e == ns.xm { ns_s } else { ns.a.w.net.edge_len[ns.xm as usize] });
    for (i, (&got, &exp)) in ns_offs.iter().zip(&expected_ns).enumerate() {
        assert!((got - exp).abs() < 1e-9, "node_station Mid slot {i}: {got} vs {exp}");
    }

    // 3. Four-track pushed-apart station: B's offsets equal slot_offs_at(main, mid) and match drawn rails
    let ft = four_track();
    let (ft_e, ft_s) = ft.a.w.net.slot_place(ft.st_b).expect("slot_place for B");
    assert_eq!(ft_e, ft.main);
    let ft_offs = ft.a.station_slot_offs(ft.st_b);
    let expected_ft = ft.a.w.net.slot_offs_at(ft.main, ft_s);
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

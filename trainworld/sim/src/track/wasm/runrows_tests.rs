//! T-4811: what `line_run_rows` sends for a line's runs.

use super::runrows::{MIRROR, ROW, RUNS_ON_0, RUNS_ON_1, WHY_1};
use super::*;
use crate::track::net::EndWhy;
use crate::track::wasm::test_util::{api_rich as api, mid_of, place_of};

/// One partner-platform way in `line_run_rows`.
#[allow(dead_code)]
pub(in crate::track::wasm) struct SentWay {
    pub run: u8,
    pub end: u8,
    pub place: u8,
    pub s0: f64,
    pub s1: f64,
    pub pts: Vec<[f64; 2]>,
}

/// One past-stop platform walk in `line_run_rows`.
#[allow(dead_code)]
pub(in crate::track::wasm) struct SentWalk {
    pub run: u8,
    pub end: u8,
    pub place: u8,
    pub s0: f64,
    pub s1: f64,
    pub pts: Vec<[f64; 2]>,
}

/// A line's rows as `line_run_rows` sends them: flags, each block's rows, throat lengths, end places, partner ways, and end walks.
#[allow(dead_code)]
pub(in crate::track::wasm) struct Sent {
    pub flags: u32,
    pub own: Vec<Vec<f64>>,
    pub back: Vec<Vec<f64>>,
    pub throat: [f64; 2],
    pub places: [Vec<u8>; 2],
    pub ways: Vec<SentWay>,
    pub walks: Vec<SentWalk>,
    pub drawing: Vec<Vec<[usize; 4]>>,
    pub against: Vec<[f64; 4]>,
}
pub(in crate::track::wasm) fn sent(a: &TrackApi, l: u32) -> Sent {
    let v = a.line_run_rows(l);
    assert!(!v.is_empty(), "no rows");
    let mut at = 1;
    let mut block = || {
        let n = v[at] as usize;
        let rows: Vec<Vec<f64>> = v[at + 1..at + 1 + n * ROW].chunks(ROW).map(|r| r.to_vec()).collect();
        at += 1 + n * ROW;
        rows
    };
    let (own, back) = (block(), block());
    drop(block);
    let throat = [v[at], v[at + 1]];
    at += 2;
    let mut read_places = || {
        let n = v[at] as usize;
        at += 1;
        let out = v[at..at + n].iter().map(|&x| x as u8).collect();
        at += n;
        out
    };
    let places = [read_places(), read_places()];
    drop(read_places);
    let n_ways = v[at] as usize;
    at += 1;
    let mut ways = Vec::with_capacity(n_ways);
    for _ in 0..n_ways {
        let (run, end, place, s0, s1, n) = (v[at] as u8, v[at + 1] as u8, v[at + 2] as u8, v[at + 3], v[at + 4], v[at + 5] as usize);
        at += 6;
        let pts = v[at..at + n * 2].chunks_exact(2).map(|p| [p[0], p[1]]).collect();
        at += n * 2;
        ways.push(SentWay { run, end, place, s0, s1, pts });
    }
    let n_walks = v[at] as usize;
    at += 1;
    let mut walks = Vec::with_capacity(n_walks);
    for _ in 0..n_walks {
        let (run, end, place, s0, s1, n) = (v[at] as u8, v[at + 1] as u8, v[at + 2] as u8, v[at + 3], v[at + 4], v[at + 5] as usize);
        at += 6;
        let pts = v[at..at + n * 2].chunks_exact(2).map(|p| [p[0], p[1]]).collect();
        at += n * 2;
        walks.push(SentWalk { run, end, place, s0, s1, pts });
    }
    let drawing = (0..if back.is_empty() { 1 } else { 2 }).map(|_| {
        let n = v[at] as usize;
        at += 1;
        let ranges = v[at..at + 4 * n].chunks_exact(4).map(|q| std::array::from_fn(|i| q[i] as usize)).collect();
        at += 4 * n;
        ranges
    }).collect();
    let n = v[at] as usize;
    at += 1;
    let against = v[at..at + 4 * n].chunks_exact(4).map(|q| q.try_into().unwrap()).collect();
    at += 4 * n;
    assert_eq!(at, v.len());
    if !a.w.owes() {
        let mut pieces: Vec<u32> = back.iter().map(|r| (r[0] as u32) << 1 | r[4] as u32).collect();
        pieces.dedup();
        assert_eq!(a.line_back_path(l), pieces, "an edit's map patch sends the way back the settled rows have");
    }
    Sent { flags: v[0] as u32, own, back, throat, places, ways, walks, drawing, against }
}

fn t7749_first_stop_removed() {
    use super::polylines::{LINE_STRIDE, LINE_STROKE, LINE_TURN};
    use super::stations::TEMPLATE_SINGLE;
    use super::test_util::{ends, free, scenes::piece_near};
    let a = &mut api();
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(3200.0, 0.0)), &[], 1, false), 0, "{}", a.issues());
    let piece = piece_near(a, 1600.0, 0.0);
    // Passing loops would split the piece shared by the old turn and the shortened spine.
    for (x, name) in [(800.0, "A"), (1600.0, "B"), (2400.0, "C")] {
        assert_eq!(a.add_station_as(3, piece, x, 0.0, 120, name.into(), TEMPLATE_SINGLE, 1, x, 0.0), 0, "{}", a.issues());
    }
    let stations = anchors(a);
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &stations, 4, 4, 4, 4, 0, "Mid".into()), 0, "{}", a.issues());
    assert_eq!(a.construct_line(l), 0, "{}", a.issues());
    a.settle_owed();
    a.set_answer_first(true);
    assert_eq!(a.toggle_stop(l, stations[0]), 0, "{}", a.issues());
    assert!(a.owes());
    let buf = a.line_polylines_of(&[l]);
    let rows = &buf[1..1 + buf[0] as usize * LINE_STRIDE];
    let mut parts = vec![];
    for [j, src, k, n] in sent(a, l).drawing[0].iter().copied() {
        assert_eq!((j, n), (0, 1));
        for q in rows.chunks_exact(LINE_STRIDE).filter(|q| q[8] as u32 & LINE_STROKE == 0 && q[1] == 0.0 && q[2] == k as f64) {
            if (src == 2 && q[8] as u32 & LINE_TURN != 0) || (src == 0 && q[13] == -1.0) {
                parts.push((src, [q[6], q[7]]));
            }
        }
    }
    // The platform walk at the new terminus can split the turn without interrupting the old run.
    let turns = parts.iter().take_while(|(src, _)| *src == 2).count();
    assert!(turns > 0 && turns < parts.len() && parts[turns..].iter().all(|&(src, _)| src == 0));
    assert_eq!((parts[0].1[0], parts.last().unwrap().1[1]), (800.0, 2400.0));
    assert!(parts.iter().all(|&(_, [start, end])| end > start));
    assert!(parts.windows(2).all(|w| (w[1].1[0] - w[0].1[1]).abs() < 1e-6));
}
impl Sent {
    fn has(&self, flag: f64) -> bool {
        self.flags & flag as u32 != 0
    }
    fn show(&self) -> String {
        format!("flags {} own {:?} back {:?}", self.flags, self.own, self.back)
    }
}
/// A row's piece, direction, stretch and window.
fn at(r: &[f64]) -> (u32, u32, u32, f64, f64) {
    (r[0] as u32, r[4] as u32, r[5] as u32, (r[2] * 100.0).round() / 100.0, (r[3] * 100.0).round() / 100.0)
}
fn anchors(a: &TrackApi) -> Vec<u32> {
    let n = &a.w.net;
    (0..n.node_count() as u32).filter(|&k| n.node_ok(k) && n.anchor_of(k).is_some()).collect()
}

/// Her Tallinn loop terminal: a line to a stop in the middle of a piece of a one-way loop. Run 0 runs that piece to the platform's
/// middle, run 1 carries on round the rest of it and back along the stem: its rows are sent, and the end of run 0 is one trains carry
/// on from, not reverse at.
#[test]
fn t4811_a_loop_terminal_sends_run_1_round_the_loop() {
    use crate::track::wasm::test_util::scenes::{piece_near, TeardropShape};
    let (s, b) = super::turn_tests::teardrop_with(TeardropShape { loop_tracks: 1, ..TeardropShape::default() }.short_tail());
    let (mut a, a0, m, loop_back) = (s.a, s.first, s.mid, s.loop_back);
    // the loop one way round from the junction, piece by piece (K's station splits the arc)
    let net = &a.w.net;
    let jx = net.node_x[s.junction as usize];
    let on_loop: Vec<u32> = (0..net.edge_count() as u32).filter(|&e| net.edge_ok(e) && net.edge_tracks[e as usize] == 1 && (0..2).all(|i| net.node_x[net.end_node(e, i) as usize] > jx - 1.0)).collect();
    let (mut ways, mut node, mut e) = (vec![], s.junction, s.loop_out);
    loop {
        let from_a = net.end_node(e, 0) == node;
        ways.push((e, if from_a { 1 } else { 2 }));
        node = net.end_node(e, from_a as u32);
        match on_loop.iter().find(|&&f| !ways.iter().any(|w| w.0 == f) && (0..2).any(|i| net.end_node(f, i) == node)) {
            Some(&f) => e = f,
            None => break,
        }
    }
    assert_eq!((ways.len(), node), (on_loop.len(), s.junction), "round the loop: {ways:?}");
    for &(e, way) in &ways {
        assert_eq!(a.set_edges_oneway(&[e], &[way]), 0, "{}", a.issues());
    }
    // a stop in the middle of the arc's second half, past K
    let lp = piece_near(&a, jx + 1900.0, -500.0);
    let (x, y) = mid_of(&a, lp);
    assert_eq!(a.add_station(3, lp, x, y, 200, "K2".into()), 0, "{}", a.issues());
    let an = anchors(&a).into_iter().find(|&n| a.w.net.station_name(n) == "K2").expect("K2 an anchor");
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &[a0, b, m, an], 6, 4, 2, 0, 0, "L".into()), 0, "{}", a.issues());
    if a.blueprint_cost() > 0.0 {
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
    }
    // the double under Mid, B to the junction (the stem's end by First is split off by its crossover)
    let stem = piece_near(&a, 2400.0, 0.0);
    let s = sent(&a, l);
    // run 1 ends at First, on two tracks with no Terminal
    assert_eq!(s.flags, (RUNS_ON_0 + EndWhy::code(Some(EndWhy::NoTerminal)) * WHY_1) as u32, "{}", s.show());
    let (last, first) = (s.own.last().unwrap(), &s.back[0]);
    assert_eq!(at(last), (lp, 0, 2, 0.0, 0.5), "run 0 to the platform's middle: {}", s.show());
    assert_eq!(at(first), (lp, 0, 0, 0.5, 1.0), "run 1 on round: {}", s.show());
    // past the loop's way back to the junction, back along the stem on the other track of its double, the stretches
    // counted from the stop
    let back: Vec<_> = s.back.iter().map(|r| (r[0] as u32, r[1] as u32, r[4] as u32, r[5] as u32, r[6])).collect();
    assert_eq!(back[1].0, loop_back, "{}", s.show());
    assert_eq!(back[2..5], [(stem, 0, 1, 0, 0.0), (stem, 0, 1, 1, 0.0), (stem, 0, 1, 2, 0.0)], "{}", s.show());
    assert!(s.own.iter().filter(|r| r[0] as u32 == stem).all(|r| r[1] == 1.0 && r[6] == 0.0), "out along the stem's second track: {}", s.show());
    assert_eq!(a.toggle_stop(l, b), 0, "{}", a.issues());
    assert!(a.owes_trains());
    assert_eq!(sent(&a, l).back, s.back, "return trains still use the previous run");
    a.settle_owed();
    assert_ne!(sent(&a, l).back, s.back, "the removed stop no longer splits the stem");
}

/// Her one-way loop: a line between two stops on a ring of one-way track: run 0 goes one way round to the second, run 1 on
/// round the rest.
#[test]
fn t4811_a_ring_of_one_way_track_sends_both_halves() {
    let (w, _, e) = crate::track::tests::single_triangle();
    let mut a = api();
    a.w = w;
    for &x in &e {
        assert_eq!(a.set_edges_oneway(&[x], &[1]), 0, "{}", a.issues());
    }
    for &x in &e[..2] {
        let (px, py) = mid_of(&a, x);
        assert_eq!(a.add_station(3, x, px, py, 200, "V".into()), 0, "{}", a.issues());
    }
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let an = anchors(&a);
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &an, 6, 4, 2, 0, 0, "R".into()), 0, "{}", a.issues());
    let s = sent(&a, l);
    // run 0 over the second half of the first piece and the first half of the next; run 1 over the rest of the second, the third
    // and the first half of the first: both halves, none of it mirrored, trains carry on at both ends
    assert_eq!(s.flags, (RUNS_ON_0 + RUNS_ON_1) as u32, "{}", s.show());
    let rows = |v: &[Vec<f64>]| v.iter().map(|r| at(r)).collect::<Vec<_>>();
    assert_eq!(rows(&s.own), [(e[0], 0, 0, 0.5, 1.0), (e[1], 0, 0, 0.0, 0.5)], "{}", s.show());
    assert_eq!(rows(&s.back), [(e[1], 0, 0, 0.5, 1.0), (e[2], 0, 0, 0.0, 1.0), (e[0], 0, 0, 0.0, 0.5)], "{}", s.show());
    assert!(s.own.iter().chain(&s.back).all(|r| r[6] == -1.0), "single track is drawn alone");
    t8637_the_high_speed_share_follows_the_route_the_click_made();
    t8637_a_loop_run_one_way_has_the_share_of_its_way_round();
}

/// X - M - Y has four tracks between double approaches. From the left looking east: two-way, two-way, east, west (the east and west pair keeping left, against the
/// running side). Three lines: L0 W to E on slot 0, L1 E to W on slot 1 (its path runs b to a), L2 W to E east on
/// slot 2 (and back on its partner, slot 3), so every track carries a line. Built and running. Returns the api, the two four-track pieces and the lines.
fn four_tracks() -> (TrackApi, [u32; 2], [u32; 3]) {
    use crate::track::compile::{WAY_AB, WAY_BA};
    use crate::track::wasm::test_util::api_no_auto;
    use crate::track::wasm::test_util::scenes::{chain_with_tracks, piece_between, Chain};
    // Automatic crossovers would split the pieces whose track slots the test checks.
    let Chain { mut a, nodes: [w, x, _, y, e], stations: [st_w, st_e], xm, my } = chain_with_tracks(api_no_auto(), [2, 4, 4, 2], None);
    let quads = [xm, my];
    let both = WAY_AB | WAY_BA;
    // T-6150: fan (two-way approaches so all 4 tracks of `quads` reach W/E through Auto's 4x2 fan).
    for p in [piece_between(&a, w, x), piece_between(&a, y, e)] {
        assert_eq!(a.set_tracks_way(&[p, p], &[0, 1], &[both, both]), 0, "{}", a.issues());
    }
    assert_eq!(a.set_tracks_way(&[xm; 4], &[0, 1, 2, 3], &[both, both, WAY_AB, WAY_BA]), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let colours = [0xe6b800, 0x3a7bd5, 0xc2185b];
    let lines = [0, 1, 2].map(|k| {
        let l = a.new_line_id();
        let stops = if k == 1 { [st_e, st_w] } else { [st_w, st_e] };
        assert_eq!(a.set_line_with_trains(l, &stops, 6, 4, 2, 0, colours[k], format!("L{k}")), 0, "{}", a.issues());
        assert_eq!(a.add_line_via(l, xm, k as u32, 0.5), 0, "{}", a.issues());
        if k < 2 {
            assert_eq!(a.put_via(l, xm, k as u32, 0.5, None, Some(place_of(&a, l, 1, 0)), false), 0, "{}", a.issues());
        }
        l
    });
    // The return rows come from services, which the last waypoint edit can leave pending.
    a.settle_owed();
    (a, quads, lines)
}

/// T-4814 (T-4951): on a piece drawn track by track (4 tracks), a return run on another track (partner slot 3 vs slot 2)
/// is not collapsed into `MIRROR`, so the app gets its slot from `back` rows;
/// a line using the same two-way track both ways stays a mirror.
#[test]
fn t4814_by_track_return_sends_back_rows() {
    let (a, quads, [l0, l1, l2]) = four_tracks();
    for (line, slot) in [(l0, 0.0), (l1, 1.0)] {
        let s = sent(&a, line);
        for &q in &quads {
            let fwd = s.own.iter().find(|r| r[0] as u32 == q).expect("fwd row on quad");
            assert_eq!(fwd[1], slot, "piece {q}: {}", s.show());
            if !s.has(MIRROR) {
                let ret = s.back.iter().find(|r| r[0] as u32 == q).expect("back row on quad");
                assert_eq!(fwd[1], ret[1], "same two-way track on piece {q}: {}", s.show());
            }
        }
    }
    let s2 = sent(&a, l2);
    assert!(!s2.has(MIRROR) && !s2.back.is_empty(), "partner track on by-track piece must send back rows: {}", s2.show());
    for q in quads {
        let fwd = s2.own.iter().find(|r| r[0] as u32 == q).expect("fwd row on quad");
        let ret = s2.back.iter().find(|r| r[0] as u32 == q).expect("back row on quad");
        assert_eq!((fwd[1], ret[1]), (2.0, 3.0), "return runs on partner track on piece {q}: {}", s2.show());
        assert_eq!((fwd[6], ret[6]), (-1.0, -1.0));
    }
    // T-7086: when both runs share the same track of a paired double piece (e.g. a double stub fed by single track),
    // `line_run_rows` must not collapse run 1 into `MIRROR` (which would negate `sampleSide` onto the other track).
    use crate::track::wasm::test_util::{at_node, ends, free, node_near};
    let mut b = api();
    assert_eq!(b.add_route(&ends(free(2800.0, 0.0), free(1500.0, 0.0)), &[], 1, false), 0, "{}", b.issues());
    let joint = node_near(&b, 1500.0, 0.0);
    assert_eq!(b.add_route(&ends(at_node(&b, joint), free(0.0, 0.0)), &[], 2, false), 0, "{}", b.issues());
    let e_single = (0..b.w.net.edge_count() as u32).find(|&e| b.w.net.edge_ok(e) && b.w.net.edge_tracks[e as usize] == 1).unwrap();
    let e_double = (0..b.w.net.edge_count() as u32).find(|&e| b.w.net.edge_ok(e) && b.w.net.edge_tracks[e as usize] == 2).unwrap();
    b.set_station_one(&[2680.0, -10.0]);
    assert_eq!(b.add_station(2, e_single, 2680.0, 0.0, 60, "End".into()), 0, "{}", b.issues());
    b.set_station_one(&[600.0, -10.0]);
    assert_eq!(b.add_station(2, e_double, 600.0, 0.0, 120, "Double".into()), 0, "{}", b.issues());
    assert_eq!(b.construct_all(), 0, "{}", b.issues());
    let an = anchors(&b);
    let l = b.new_line_id();
    assert_eq!(b.set_line_with_trains(l, &an, 6, 4, 2, 0, 0, "R".into()), 0, "{}", b.issues());
    let s = sent(&b, l);
    assert!(!s.has(MIRROR) && !s.back.is_empty(), "same track on paired double must send back rows: {}", s.show());
    assert!(
        s.own.iter().any(|fwd| fwd[6] >= 0.0 && s.back.iter().any(|ret| ret[0] == fwd[0] && ret[1] == fwd[1])),
        "both runs share the same track on a paired double piece: {}",
        s.show()
    );
    // T-6477: past-stop platform walks in `line_run_rows` (folded into R37's named `runrows_tests` test).
    t6477_curved_mid_piece_and_joint_own_walks();
    t6477_mirrored_line_run1_walk_on_run1_track();
    t6477_scissors_terminal_other_walk();
    let past = crate::track::wasm::crossovers::turns::turns_tests::turn_past_an_end(false, false);
    let east = super::test_util::scenes::piece_near(&past, 3200.0, 0.0);
    let (at_e, _) = past.w.net.project(east, 3200.0, 0.0);
    let pos = at_e / past.w.net.edge_len[east as usize];
    assert!(sent(&past, 0).against.iter().all(|&[e, _, lo, hi]| e != east as f64 || pos < lo || pos > hi));
    t6477_runs_on_sends_no_walk();
    t7749_first_stop_removed();
}

fn dist_to_rail(net: &Network, t: crate::track::compile::TrackId, pt: [f64; 2]) -> f64 {
    let rail = net.track_rail(t);
    let len = rail.len();
    let n = ((len / 2.0).ceil() as usize).max(1);
    let mut best = f64::INFINITY;
    let (mut px, mut py, _) = rail.pos_at(0.0);
    for i in 1..=n {
        let (qx, qy, _) = rail.pos_at(len * i as f64 / n as f64);
        let (dx, dy) = (qx - px, qy - py);
        let l2 = dx * dx + dy * dy;
        let u = (if l2 > 1e-12 { ((pt[0] - px) * dx + (pt[1] - py) * dy) / l2 } else { 0.0 }).clamp(0.0, 1.0);
        best = best.min((pt[0] - (px + dx * u)).hypot(pt[1] - (py + dy * u)));
        (px, py) = (qx, qy);
    }
    best
}

fn walk_arc_len(pts: &[[f64; 2]]) -> f64 {
    pts.windows(2).map(|w| (w[1][0] - w[0][0]).hypot(w[1][1] - w[0][1])).sum()
}

/// T-6477: through termini on a curve (mid-piece anchor) and across a node joint send own walks along the run's rail,
/// half the platform long, continuous across the stop.
fn t6477_curved_mid_piece_and_joint_own_walks() {
    use crate::track::wasm::test_util::scenes::{double_ring, joint_station, single_curve};
    // 1. Curved mid-piece anchor terminus (single_curve: End is on the curved single piece, Double on the straight double)
    let sc = single_curve();
    let s = sent(&sc.a, sc.line);
    let end_half = sc.a.w.net.platform_len(sc.end) as f64 / 2.0;
    let w_end = s.walks.iter().find(|w| w.run == 0 && w.end == 1 && w.place == s.places[0][0]).expect("own walk at curved End");
    assert!((w_end.s1 - w_end.s0 - end_half).abs() < 0.5, "curved End walk span {} vs half {end_half}", w_end.s1 - w_end.s0);
    assert!((walk_arc_len(&w_end.pts) - end_half).abs() < 0.5, "curved End walk arc len");
    let end_p = *sc.a.w.svc.lines[sc.line as usize].runs[0].piece_path(&sc.a.w.net).last().unwrap();
    let end_t = sc.a.w.net.entry_track(end_p).unwrap();
    for &pt in &w_end.pts {
        let d = dist_to_rail(&sc.a.w.net, end_t, pt);
        assert!(d < 0.1, "curved End walk point {pt:?} off rail by {d:.3} m");
    }
    // 2. Curved double-track mid-piece anchor terminus (double_ring with an open 2-stop line A -> B)
    let mut dr = double_ring();
    let l = dr.a.new_line_id();
    assert_eq!(dr.a.set_line_with_trains(l, &[dr.st_a, dr.st_b], 6, 4, 2, 0, 0, "C".into()), 0, "{}", dr.a.issues());
    if dr.a.blueprint_cost() > 0.0 {
        assert_eq!(dr.a.construct_all(), 0, "{}", dr.a.issues());
    }
    let sd = sent(&dr.a, l);
    let half_b = dr.a.w.net.platform_len(dr.st_b) as f64 / 2.0;
    let wb = sd.walks.iter().find(|w| w.run == 0 && w.end == 1 && w.place == sd.places[0][0]).expect("own walk at curved B");
    assert!((wb.s1 - wb.s0 - half_b).abs() < 0.5, "curved B walk span {} vs {half_b}", wb.s1 - wb.s0);
    let b_p = *dr.a.w.svc.lines[l as usize].runs[0].piece_path(&dr.a.w.net).last().unwrap();
    let b_t = dr.a.w.net.entry_track(b_p).unwrap();
    for &pt in &wb.pts {
        let d = dist_to_rail(&dr.a.w.net, b_t, pt);
        assert!(d < 0.1, "curved B walk point off rail by {d:.3} m");
    }
    // Continuity across stop B
    let run0_end = dr.a.run_sampler(l, 0, wb.s0, wb.s0).sample(wb.s0).own;
    assert!((wb.pts[0][0] - run0_end.0).hypot(wb.pts[0][1] - run0_end.1) < 0.1, "walk continuous at stop B");
    // 3. Through node-station terminus across a joint (joint_station: open line West -> Mid, so Mid is a node terminus
    // whose platform crosses the joint onto M-Y)
    let mut js = joint_station();
    let l2 = js.a.new_line_id();
    assert_eq!(js.a.set_line_with_trains(l2, &[js.west, js.mid], 6, 4, 2, 0, 0, "J".into()), 0, "{}", js.a.issues());
    if js.a.blueprint_cost() > 0.0 {
        assert_eq!(js.a.construct_all(), 0, "{}", js.a.issues());
    }
    let sj = sent(&js.a, l2);
    let half_m = js.a.w.net.platform_len(js.mid) as f64 / 2.0;
    let wm = sj.walks.iter().find(|w| w.run == 0 && w.end == 1 && w.place == sj.places[0][0]).expect("own walk across joint at Mid");
    assert!((wm.s1 - wm.s0 - half_m).abs() < 0.5, "joint Mid walk span {} vs {half_m}", wm.s1 - wm.s0);
    // Walk points lie on one of M-Y's tracks (the continuation past Mid)
    let my_tracks: Vec<_> = js.a.w.net.piece_tracks(js.my).collect();
    for &pt in &wm.pts {
        let d = my_tracks.iter().map(|&t| dist_to_rail(&js.a.w.net, t, pt)).fold(f64::INFINITY, f64::min);
        assert!(d < 0.1, "joint Mid walk point off M-Y rails by {d:.3} m");
    }
    // True dead-end node stations (no track past the stop) send no walk
    use crate::track::wasm::test_util::{ends, free, node_near};
    let mut da = api();
    assert_eq!(da.add_route(&ends(free(0.0, 0.0), free(1000.0, 0.0)), &[], 2, false), 0, "{}", da.issues());
    let (na, nb) = (node_near(&da, 0.0, 0.0), node_near(&da, 1000.0, 0.0));
    assert_eq!(da.set_station(na, 200, "DeadA".into()), 0, "{}", da.issues());
    assert_eq!(da.set_station(nb, 200, "DeadB".into()), 0, "{}", da.issues());
    assert_eq!(da.construct_all(), 0, "{}", da.issues());
    let ld = da.new_line_id();
    assert_eq!(da.set_line_with_trains(ld, &[na, nb], 6, 4, 2, 0, 0, "D".into()), 0, "{}", da.issues());
    if da.blueprint_cost() > 0.0 {
        assert_eq!(da.construct_all(), 0, "{}", da.issues());
    }
    let sd_dead = sent(&da, ld);
    assert!(sd_dead.walks.is_empty(), "dead ends send no walk, got {}", sd_dead.walks.len());
}

/// T-6477: on a mirrored line (`single_loop`), run 1's own walks are sent at both ends (despite empty `back`),
/// half the platform long, on the station rail, joined to run 1's sampler, with end 0 ordered from `-walk` to `0`.
fn t6477_mirrored_line_run1_walk_on_run1_track() {
    use crate::track::wasm::test_util::scenes::single_loop;
    let sl = single_loop();
    let s = sent(&sl.a, sl.line);
    assert!(s.has(MIRROR) && s.back.is_empty(), "expected mirrored line with empty back: {}", s.show());
    let w1_end0 = s.walks.iter().find(|w| w.run == 1 && w.end == 0 && w.place == s.places[0][0]).expect("run 1 end 0 walk");
    let w1_end1 = s.walks.iter().find(|w| w.run == 1 && w.end == 1 && w.place == s.places[1][0]).expect("run 1 end 1 walk");
    let half_e = sl.a.w.net.platform_len(sl.east) as f64 / 2.0;
    let half_w = sl.a.w.net.platform_len(sl.west) as f64 / 2.0;
    assert!((w1_end0.s1 - w1_end0.s0 - half_e).abs() < 0.5 && (w1_end0.s1 - 0.0).abs() < 1e-6, "end 0 walk spans [-{half_e}, 0]");
    assert!((w1_end1.s1 - w1_end1.s0 - half_w).abs() < 0.5, "end 1 walk length {} vs {half_w}", w1_end1.s1 - w1_end1.s0);
    let r1_path = sl.a.w.svc.lines[sl.line as usize].runs[1].piece_path(&sl.a.w.net);
    let t_east = sl.a.w.net.entry_track(r1_path[0]).unwrap();
    let t_west = sl.a.w.net.entry_track(*r1_path.last().unwrap()).unwrap();
    for &pt in &w1_end0.pts {
        let d = dist_to_rail(&sl.a.w.net, t_east, pt);
        assert!(d < 0.1, "run 1 end 0 walk point off East rail by {d:.3} m");
    }
    for &pt in &w1_end1.pts {
        let d = dist_to_rail(&sl.a.w.net, t_west, pt);
        assert!(d < 0.1, "run 1 end 1 walk point off West rail by {d:.3} m");
    }
    let r1_len = sl.a.w.svc.lines[sl.line as usize].runs[1].len;
    let r1_e = sl.a.run_sampler(sl.line, 1, 0.0, 0.0).sample(0.0).own;
    let r1_w = sl.a.run_sampler(sl.line, 1, r1_len, r1_len).sample(r1_len).own;
    let p_e = *w1_end0.pts.last().unwrap();
    let p_w = w1_end1.pts[0];
    assert!((p_e[0] - r1_e.0).hypot(p_e[1] - r1_e.1) < 0.1, "run 1 end 0 walk joins run 1 at s = 0");
    assert!((p_w[0] - r1_w.0).hypot(p_w[1] - r1_w.1) < 0.1, "run 1 end 1 walk joins run 1 at run len");
    assert!(w1_end0.pts[0][0] > p_e[0] + 10.0, "end 0 walk ordered from -walk to 0");
}

/// T-6477: a scissors Terminal on a through station sends an other-platform walk on the alt track, half the platform long,
/// continuous with `way_in` and `way_out`.
fn t6477_scissors_terminal_other_walk() {
    use crate::track::wasm::test_util::scenes::straight;
    let mut st = straight(2, 2400.0, &[(400.0, "W"), (1800.0, "E")]);
    let es = st.stations[1];
    let l = st.a.new_line_id();
    assert_eq!(st.a.set_line_with_trains(l, &st.stations, 6, 4, 2, 0, 0, "X".into()), 0, "{}", st.a.issues());
    assert_eq!(st.a.set_station_upgrade(&[es], crate::track::upgrades::TERMINAL, true), 0, "{}", st.a.issues());
    crate::track::wasm::test_util::light_all_ends(&mut st.a);
    assert_eq!(st.a.construct_all(), 0, "{}", st.a.issues());
    let s = sent(&st.a, l);
    let half_e = st.a.w.net.platform_len(es) as f64 / 2.0;
    let (own_k, alt_k) = (s.places[0][0], s.places[0][1]);
    let last = s.own.last().unwrap();
    let e = last[0] as usize;
    for key in [own_k, alt_k] {
        let slot = st.a.w.net.edge_recs[e].slot_of(key).unwrap();
        assert!(s.against.contains(&[last[0], slot as f64, last[2], last[3]]), "platform {key} to crossover: {last:?} {:?}", s.against);
    }
    let w_in = s.ways.iter().find(|w| w.run == 0 && w.end == 1 && w.place == alt_k).expect("way_in");
    let w_out = s.ways.iter().find(|w| w.run == 1 && w.end == 0 && w.place == alt_k).expect("way_out");
    let wk_in = s.walks.iter().find(|w| w.run == 0 && w.end == 1 && w.place == alt_k).expect("other walk end 1");
    let wk_out = s.walks.iter().find(|w| w.run == 1 && w.end == 0 && w.place == alt_k).expect("other walk end 0");
    assert!((wk_in.s1 - wk_in.s0 - half_e).abs() < 0.5, "other walk end 1 length");
    assert!((wk_out.s1 - wk_out.s0 - half_e).abs() < 0.5, "other walk end 0 length");
    // Continuous with way_in's stop end and way_out's stop end
    let p_in = *w_in.pts.last().unwrap();
    let p_out = w_out.pts[0];
    assert!((wk_in.pts[0][0] - p_in[0]).hypot(wk_in.pts[0][1] - p_in[1]) < 0.1, "other walk end 1 continuous with way_in");
    assert!((wk_out.pts.last().unwrap()[0] - p_out[0]).hypot(wk_out.pts.last().unwrap()[1] - p_out[1]) < 0.1, "other walk end 0 continuous with way_out");
    // Alt walk is on the alt rail (distinct from run 0's own walk)
    let wk_own = s.walks.iter().find(|w| w.run == 0 && w.end == 1 && w.place == own_k).expect("own walk end 1");
    assert!((wk_in.pts[0][1] - wk_own.pts[0][1]).abs() > 1.0, "other walk on alt track, not own track");
}

/// T-6477: runs-on ends send no walk.
fn t6477_runs_on_sends_no_walk() {
    let (w, _, e) = crate::track::tests::single_triangle();
    let mut a = api();
    a.w = w;
    for &x in &e {
        assert_eq!(a.set_edges_oneway(&[x], &[1]), 0, "{}", a.issues());
    }
    for &x in &e[..2] {
        let (px, py) = mid_of(&a, x);
        assert_eq!(a.add_station(3, x, px, py, 200, "V".into()), 0, "{}", a.issues());
    }
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let an = anchors(&a);
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &an, 6, 4, 2, 0, 0, "R".into()), 0, "{}", a.issues());
    let s = sent(&a, l);
    assert_eq!(s.flags, (RUNS_ON_0 + RUNS_ON_1) as u32);
    assert!(s.walks.is_empty(), "runs-on ends send no walk, got {}", s.walks.len());
}

/// A built double track with two stations, high-speed or not, its track in slot `ordinary` made ordinary; and a line
/// with only its first stop, as a new line has after one click.
pub(super) fn one_stop_line(hsr: bool, ordinary: Option<u32>) -> (TrackApi, u32, [u32; 2]) {
    use crate::track::params::TrackKind;
    use crate::track::wasm::test_util::{ends, free, place};
    let mut a = api();
    a.set_route_hsr(hsr);
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(3000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    let stops = [place(&mut a, 300.0, 0.0, 120, "West"), place(&mut a, 2700.0, 0.0, 120, "East")];
    if let Some(slot) = ordinary {
        let edges: Vec<u32> = (0..a.w.net.edge_count() as u32).filter(|&e| a.w.net.edge_ok(e)).collect();
        assert_eq!(a.set_edges_kind(&edges, TrackKind::Regular as i32 + 1, &vec![1 << slot; edges.len()]), 0, "{}", a.issues());
    }
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &stops[..1], 6, 4, 2, 0, 0, "R".into()), 0, "{}", a.issues());
    (a, l, stops)
}

/// The high-speed share of line `l` as the click that sets `stops` leaves it, and once settled.
fn shares_after_click(a: &mut TrackApi, l: u32, stops: &[u32]) -> [f64; 2] {
    a.settle_owed();
    a.set_answer_first(true);
    assert_eq!(a.set_stops(l, stops), 0, "{}", a.issues());
    assert!(a.owes());
    let answered = a.w.net.line_fast_share(l);
    a.settle_owed();
    [answered, a.w.net.line_fast_share(l)]
}

fn t8637_the_high_speed_share_follows_the_route_the_click_made() {
    // (one track of two ordinary: the automatic crossover at each end, 58 m, is ordinary track too)
    for (hsr, ordinary, want) in [(true, None, 1.0), (false, None, 0.0), (true, Some(0), (2400.0 - 58.0) / 4800.0)] {
        let (mut a, l, stops) = one_stop_line(hsr, ordinary);
        let got = shares_after_click(&mut a, l, &stops);
        assert!(got.iter().all(|s| (s - want).abs() < 0.01), "hsr {hsr}, ordinary {ordinary:?}: {got:?}, not {want}");
    }
}

fn t8637_a_loop_run_one_way_has_the_share_of_its_way_round() {
    let (mut w, n, e) = crate::track::tests::single_triangle();
    for &x in &e {
        w.net.edge_kind[x as usize] = crate::track::params::TrackKind::HighSpeed;
    }
    let mut a = api();
    a.w = w;
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &[n[0], n[1], n[0]], 6, 4, 2, 0, 0, "R".into()), 0, "{}", a.issues());
    assert_eq!(a.set_line_one_way(l, true), 0, "{}", a.issues());
    let got = shares_after_click(&mut a, l, &[n[0], n[1], n[2], n[0]]);
    assert!(a.w.net.line_runs_once(l));
    assert!(got.iter().all(|s| (s - 1.0).abs() < 0.01), "{got:?}");
}

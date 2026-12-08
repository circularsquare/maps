//! T-4811: what `line_run_rows` sends for a line's runs.

use super::runrows::{MIRROR, ROW, RUNS_ON_0, RUNS_ON_1};
use super::*;
use crate::track::wasm::test_util::api_no_auto as api;

/// A line's rows as `line_run_rows` sends them: flags, then each block's rows.
struct Sent {
    flags: u32,
    own: Vec<Vec<f64>>,
    back: Vec<Vec<f64>>,
    faded: Vec<Vec<f64>>,
}
fn sent(a: &TrackApi, l: u32) -> Sent {
    let v = a.line_run_rows(l);
    assert!(!v.is_empty(), "no rows");
    let mut at = 1;
    let mut block = || {
        let n = v[at] as usize;
        let rows = v[at + 1..at + 1 + n * ROW].chunks(ROW).map(|r| r.to_vec()).collect();
        at += 1 + n * ROW;
        rows
    };
    let (own, back, faded) = (block(), block(), block());
    drop(block);
    if at < v.len() {
        let n = v[at] as usize;
        at += 1 + n * ROW;
    }
    assert_eq!(at, v.len());
    Sent { flags: v[0] as u32, own, back, faded }
}
impl Sent {
    fn has(&self, flag: f64) -> bool {
        self.flags & flag as u32 != 0
    }
    fn show(&self) -> String {
        format!("flags {} own {:?} back {:?} faded {:?}", self.flags, self.own, self.back, self.faded)
    }
}
/// A row's piece, direction, stretch and window.
fn at(r: &[f64]) -> (u32, u32, u32, f64, f64) {
    (r[0] as u32, r[4] as u32, r[5] as u32, (r[2] * 100.0).round() / 100.0, (r[3] * 100.0).round() / 100.0)
}
fn mid_of(a: &TrackApi, e: u32) -> (f64, f64) {
    let len = a.w.net.edge_len[e as usize];
    let (x, y, _) = crate::track::geom::pos_at(a.w.net.edge_pieces(e), len / 2.0);
    (x, y)
}
fn anchors(a: &TrackApi) -> Vec<u32> {
    let n = &a.w.net;
    (0..n.node_count() as u32).filter(|&k| n.node_ok(k) && n.anchor_of(k).is_some()).collect()
}

/// A double line W - E with a stop at an anchor in the middle: one row per stretch, each a pair on the double, and run 1 is run 0
/// backward, so not sent.
#[test]
fn t4811_a_double_line_is_a_mirror_with_a_row_per_stretch() {
    let mut a = api();
    let free = |x: f64, y: f64| [0.0, 0.0, x, y, 0.0];
    let ends: Vec<f64> = free(0.0, 0.0).iter().chain(free(4000.0, 0.0).iter()).copied().collect();
    assert_eq!(a.add_route(&ends, &[], 2, false), 0, "{}", a.issues());
    let near = |a: &TrackApi, x: f64| {
        let n = &a.w.net;
        (0..n.node_count() as u32).filter(|&k| n.node_ok(k) && n.node_ports[k as usize].n > 0).min_by(|&p, &q| (n.node_x[p as usize] - x).abs().total_cmp(&(n.node_x[q as usize] - x).abs())).unwrap()
    };
    let (w, e) = (near(&a, 0.0), near(&a, 4000.0));
    for n in [w, e] {
        let (x, y) = (a.w.net.node_x[n as usize], a.w.net.node_y[n as usize]);
        assert_eq!(a.add_station(1, n, x, y, 200, "S".into()), 0, "{}", a.issues());
    }
    let l = a.w.net.alloc_line();
    assert_eq!(a.set_line_with_trains(l, &[w, e], 4, 2, 0, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
    let s = sent(&a, l);
    let piece = (0..a.w.net.edge_count() as u32)
        .filter(|&e| a.w.net.edge_ok(e) && a.w.net.edge_tracks[e as usize] == 2)
        .min_by(|&p, &q| a.w.net.project(p, 2000.0, 0.0).1.total_cmp(&a.w.net.project(q, 2000.0, 0.0).1))
        .unwrap();
    let mid_row = s.own.iter().find(|r| r[0] as u32 == piece).expect("mid piece in own rows");
    assert_eq!(at(mid_row), (piece, 0, 0, 0.0, 1.0));
    assert_eq!(mid_row[6], 0.0, "the two tracks of a double are one pair: {}", s.show());
    let (x, y) = (2000.0, 30.0);
    assert_eq!(a.add_station(3, piece, x, y, 200, "M".into()), 0, "{}", a.issues());
    let m = anchors(&a)[0];
    assert_eq!(a.add_stop(l, m), 0, "{}", a.issues());
    let s = sent(&a, l);
    let rows: Vec<_> = s.own.iter().filter(|r| r[0] as u32 == piece).map(|r| at(r)).collect();
    assert_eq!(rows, [(piece, 0, 0, 0.0, 0.5), (piece, 0, 1, 0.5, 1.0)], "a row each side of the stop: {}", s.show());
    // the line's end is a through terminus: trains reverse
    assert!(!s.has(RUNS_ON_0) && !s.has(RUNS_ON_1));
}

/// Her Tallinn loop terminal: a line to a stop in the middle of a piece of a one-way loop. Run 0 runs that piece to the platform's
/// middle, run 1 carries on round the rest of it and back along the stem: its rows are sent, and the end of run 0 is one trains carry
/// on from, not reverse at.
#[test]
fn t4811_a_loop_terminal_sends_run_1_round_the_loop() {
    use crate::track::wasm::test_util::scenes::{piece_near, TeardropShape};
    let (s, b) = super::turn_tests::teardrop_with(TeardropShape { loop_tracks: 1, ..TeardropShape::default() });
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
        assert_eq!(a.set_edge_oneway(e, way), 0, "{}", a.issues());
    }
    // a stop in the middle of the arc's second half, past K
    let lp = piece_near(&a, jx + 1900.0, -500.0);
    let (x, y) = mid_of(&a, lp);
    assert_eq!(a.add_station(3, lp, x, y, 200, "K2".into()), 0, "{}", a.issues());
    let an = anchors(&a).into_iter().find(|&n| a.w.net.station_name(n) == "K2").expect("K2 an anchor");
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &[a0, b, m, an], 6, 4, 2, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
    if a.blueprint_cost() > 0.0 {
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
    }
    // the double under Mid, B to the junction (the stem's end by First is split off by its crossover)
    let stem = piece_near(&a, 2400.0, 0.0);
    let s = sent(&a, l);
    assert_eq!(s.flags, RUNS_ON_0 as u32, "{}", s.show());
    let (last, first) = (s.own.last().unwrap(), &s.back[0]);
    assert_eq!(at(last), (lp, 0, 2, 0.0, 0.5), "run 0 to the platform's middle: {}", s.show());
    assert_eq!(at(first), (lp, 0, 0, 0.5, 1.0), "run 1 on round: {}", s.show());
    // past the loop's way back to the junction, back along the stem on the other track of its double, the stretches
    // counted from the stop
    let back: Vec<_> = s.back.iter().map(|r| (r[0] as u32, r[1] as u32, r[4] as u32, r[5] as u32, r[6])).collect();
    assert_eq!(back[1].0, loop_back, "{}", s.show());
    assert_eq!(back[2..5], [(stem, 1, 1, 0, 0.0), (stem, 1, 1, 1, 0.0), (stem, 1, 1, 2, 0.0)], "{}", s.show());
    assert!(s.own.iter().filter(|r| r[0] as u32 == stem).all(|r| r[1] == 0.0 && r[6] == 0.0), "out along the stem's first track: {}", s.show());
}

/// Her one-way loop: a line between two stops on a ring of one-way track: run 0 goes one way round to the second, run 1 on
/// round the rest.
#[test]
fn t4811_a_ring_of_one_way_track_sends_both_halves() {
    let (w, _, e) = crate::track::tests::single_triangle();
    let mut a = api();
    a.w = w;
    for &x in &e {
        assert_eq!(a.set_edge_oneway(x, 1), 0, "{}", a.issues());
    }
    for &x in &e[..2] {
        let (px, py) = mid_of(&a, x);
        assert_eq!(a.add_station(3, x, px, py, 200, "V".into()), 0, "{}", a.issues());
    }
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let an = anchors(&a);
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &an, 6, 4, 2, 30.0, 180.0, 0, 0, "R".into()), 0, "{}", a.issues());
    let s = sent(&a, l);
    // run 0 over the second half of the first piece and the first half of the next; run 1 over the rest of the second, the third
    // and the first half of the first: both halves, none of it mirrored, trains carry on at both ends
    assert_eq!(s.flags, (RUNS_ON_0 + RUNS_ON_1) as u32, "{}", s.show());
    let rows = |v: &[Vec<f64>]| v.iter().map(|r| at(r)).collect::<Vec<_>>();
    assert_eq!(rows(&s.own), [(e[0], 0, 0, 0.5, 1.0), (e[1], 0, 0, 0.0, 0.5)], "{}", s.show());
    assert_eq!(rows(&s.back), [(e[1], 0, 0, 0.5, 1.0), (e[2], 0, 0, 0.0, 1.0), (e[0], 0, 0, 0.0, 0.5)], "{}", s.show());
    assert!(s.own.iter().chain(&s.back).all(|r| r[6] == -1.0), "single track is drawn alone");
}

/// T-4814 (T-4951): on a piece drawn track by track (4 tracks), a return run on another track (partner slot 3 vs slot 2)
/// is not collapsed into `MIRROR`, so the app gets its track index from `back` rows without needing `line_back_tracks`;
/// a line using the same two-way track both ways stays a mirror.
#[test]
fn t4814_by_track_return_sends_back_rows() {
    let (a, quads, [l0, _l1, l2]) = super::trackdraw_tests::four_tracks();
    let s0 = sent(&a, l0);
    for &q in &quads {
        let fwd = s0.own.iter().find(|r| r[0] as u32 == q).expect("l0 fwd row on quad");
        if let Some(ret) = s0.back.iter().find(|r| r[0] as u32 == q) {
            assert_eq!(fwd[1], ret[1], "same two-way track on piece {q}: {}", s0.show());
        }
    }
    let s2 = sent(&a, l2);
    assert!(!s2.has(MIRROR) && !s2.back.is_empty(), "partner track on by-track piece must send back rows: {}", s2.show());
    for q in quads {
        let fwd = s2.own.iter().find(|r| r[0] as u32 == q).expect("fwd row on quad");
        let ret = s2.back.iter().find(|r| r[0] as u32 == q).expect("back row on quad");
        assert_ne!(fwd[1], ret[1], "return runs on partner track on piece {q}: {}", s2.show());
        assert_eq!((fwd[6], ret[6]), (-1.0, -1.0));
    }
}

/// T-4811: the real New York save (`T1895_NET`: its network bytes, `python trainworld/checks/save_net.py trainworld/T-007-real-nyc.save <out>`).
/// Every line's rows: how many are a mirror, where trains carry on, and the lines that are not a mirror though their `line_back_path` is empty.
/// `cargo test --manifest-path sim/Cargo.toml --release t4811_real_save -- --ignored --nocapture`
#[test]
#[ignore]
fn t4811_real_save() {
    let raw = std::fs::read(std::env::var("T1895_NET").expect("T1895_NET: the save's network bytes")).unwrap();
    let mut a = TrackApi::new(-73.985, 40.758, true);
    assert!(a.load(&super::save::convert_frame(&raw, crate::track::frame::FrameKind::Merc).unwrap()));
    let net = &a.w.net;
    let (mut rail, mut empty, mut mirror, mut on0, mut on1) = (0, 0, 0, 0, 0);
    for l in (0..net.line_count() as u32).filter(|&l| net.line_ok(l) && !net.is_bus(l) && !net.is_ferry(l)) {
        rail += 1;
        if a.line_run_rows(l).is_empty() {
            empty += 1;
            eprintln!("no rows: line {l} {} running {}", net.line_name[l as usize], a.w.svc.lines.get(l as usize).is_some_and(|s| s.running));
            continue;
        }
        let s = sent(&a, l);
        mirror += s.has(MIRROR) as u32;
        on0 += s.has(RUNS_ON_0) as u32;
        on1 += s.has(RUNS_ON_1) as u32;
        if !s.has(MIRROR) || s.has(RUNS_ON_0) || s.has(RUNS_ON_1) {
            eprintln!("line {l} {}: flags {} own {} back {} faded {}, line_back_path {}", net.line_name[l as usize], s.flags, s.own.len(), s.back.len(), s.faded.len(), a.line_back_path(l).len());
        }
    }
    eprintln!("rail lines {rail}: no rows {empty}, mirror {mirror}, runs on at end 0 {on0}, at end 1 {on1}");
    assert!(rail > 100 && empty + mirror == rail && on0 + on1 == 0, "NYC should be mirrors everywhere");
}

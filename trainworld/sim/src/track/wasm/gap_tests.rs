//! T-6515: `route_faults` marks missing track for broken lines and refused stops.
use super::conns_tests::convert;
use super::trackpaths_tests::{at_node, chain, ends, free, lay, node_near, piece};
use super::*;
use crate::track::compile::{WAY_AB, WAY_BA};
use crate::track::params::TrackKind;
use crate::track::runs::{Pin, RunStop, EXACT_ONLY};
use crate::track::wasm::test_util::{api_bare as api, scenes};

fn route(a: &mut TrackApi, x0: f64, y0: f64, x1: f64, y1: f64) {
    let e = ends(free(x0, y0), free(x1, y1));
    assert_eq!(a.add_route(&e, &[], 2, false), 0, "{}", a.issues());
}

fn route_between(a: &mut TrackApi, n0: u32, n1: u32, tracks: u8) {
    let e = ends(at_node(a, n0), at_node(a, n1));
    assert_eq!(a.add_route(&e, &[], tracks, false), 0, "{}", a.issues());
}

fn station(a: &mut TrackApi, x: f64, y: f64, name: &str) -> u32 {
    let net = &a.w.net;
    let e = (0..net.edge_count() as u32)
        .filter(|&e| net.edge_ok(e))
        .min_by(|&p, &q| net.project(p, x, y).1.total_cmp(&net.project(q, x, y).1))
        .unwrap();
    assert_eq!(a.add_station(2, e, x, y, 200, name.into()), 0, "{name}: {}", a.issues());
    let net = &a.w.net;
    (0..net.node_count() as u32)
        .filter(|&k| net.is_station(k))
        .min_by(|&p, &q| {
            let d = |k: u32| (net.node_x[k as usize] - x).hypot(net.node_y[k as usize] - y);
            d(p).total_cmp(&d(q))
        })
        .unwrap()
}

fn line(a: &mut TrackApi, stops: &[u32]) -> u32 {
    let id = a.new_line_id();
    assert_eq!(a.set_line_with_trains(id, stops, 6, 4, 2, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
    id
}

#[derive(Debug)]
struct Fault {
    line: u32,
    reason: u32,
    from: u32,
    to: u32,
    metres: f64,
    a: [f64; 2],
    b: [f64; 2],
}

fn faults(a: &TrackApi, lines: &[u32], stations: &[u32]) -> Vec<Fault> {
    let raw = a.route_faults(lines, stations);
    assert_eq!(raw.len() % 9, 0);
    let f = a.w.net.frame();
    raw.chunks_exact(9)
        .map(|r| {
            let (ax, ay) = f.from_lonlat(r[5], r[6]);
            let (bx, by) = f.from_lonlat(r[7], r[8]);
            Fault { line: r[0] as u32, reason: r[1] as u32, from: r[2] as u32, to: r[3] as u32, metres: r[4], a: [ax, ay], b: [bx, by] }
        })
        .collect()
}

fn near(p: [f64; 2], want: [f64; 2], tol: f64) -> bool {
    (p[0] - want[0]).hypot(p[1] - want[1]) < tol
}

fn id_of(a: &TrackApi, p: u32, slot: usize, n: u32) -> u32 {
    let w = if a.w.net.edge_a[p as usize] == n { 0 } else { 1 };
    a.w.net.edge_recs[p as usize].recs()[slot].end[w]
}

/// 1. Refused stop: the three places the old test checked (line stops 500 m short, a branch not joined,
/// a far stub) still come out, now with station ids and metres.
#[test]
fn refused_stop_marks_the_nearest_gap() {
    let mut a = api();
    route(&mut a, 0.0, 0.0, 9000.0, 0.0);
    route(&mut a, 9500.0, 0.0, 15000.0, 0.0);
    route(&mut a, 30000.0, 8000.0, 32000.0, 8000.0);
    route(&mut a, 5000.0, 400.0, 5000.0, 3000.0);
    let s1 = station(&mut a, 1000.0, 0.0, "A");
    let s2 = station(&mut a, 3000.0, 0.0, "B");
    let far = station(&mut a, 12000.0, 0.0, "C");
    let branch = station(&mut a, 5000.0, 2000.0, "D");
    let stub = station(&mut a, 31000.0, 8000.0, "E");
    let id = line(&mut a, &[s1, s2]);
    let k0 = a.w.net.k_at(0.0);

    let fs = faults(&a, &[id], &[far]);
    assert_eq!(fs.len(), 1);
    assert_eq!((fs[0].line, fs[0].reason, fs[0].from, fs[0].to), (id, 1, s2, far));
    assert!(near(fs[0].a, [9000.0, 0.0], 10.0) && near(fs[0].b, [9500.0, 0.0], 10.0), "{:?}", fs[0]);
    assert!((fs[0].metres - 500.0 / k0).abs() < 10.0, "{:?}", fs[0]);

    let fs = faults(&a, &[id], &[branch]);
    assert_eq!(fs.len(), 1);
    assert_eq!((fs[0].from, fs[0].to), (s2, branch));
    assert!(near(fs[0].a, [5000.0, 0.0], 10.0) && near(fs[0].b, [5000.0, 400.0], 10.0), "{:?}", fs[0]);
    assert!((fs[0].metres - 400.0 / a.w.net.k_at(200.0)).abs() < 10.0, "{:?}", fs[0]);

    let fs = faults(&a, &[id], &[stub]);
    assert_eq!(fs.len(), 1);
    assert_eq!((fs[0].from, fs[0].to), (s2, stub));
    assert!(near(fs[0].a, [9000.0, 0.0], 10.0) && near(fs[0].b, [30000.0, 8000.0], 10.0), "{:?}", fs[0]);
    assert!(fs[0].metres > 15000.0, "{:?}", fs[0]);

    assert!(a.route_faults(&[id], &[s2]).is_empty());
}

/// 2. Broken line: stops on both sides of a removed piece. The row names the two stops either side
/// and its points are the hole's ends.
#[test]
fn broken_line_marks_the_removed_piece() {
    let mut a = api();
    route(&mut a, 0.0, 0.0, 3000.0, 0.0);
    let n1 = node_near(&a, 3000.0, 0.0);
    assert_eq!(a.add_route(&ends(at_node(&a, n1), free(6000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    let n2 = node_near(&a, 6000.0, 0.0);
    assert_eq!(a.add_route(&ends(at_node(&a, n2), free(9000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    let s1 = station(&mut a, 1000.0, 0.0, "A");
    let s2 = station(&mut a, 8000.0, 0.0, "B");
    let id = line(&mut a, &[s1, s2]);
    let mid = piece(&a, n1, n2);
    assert_eq!(a.delete_edge(mid), 0, "{}", a.issues());

    let fs = faults(&a, &[id], &[u32::MAX]);
    assert_eq!(fs.len(), 1);
    assert_eq!((fs[0].line, fs[0].reason, fs[0].from, fs[0].to), (id, 1, s1, s2));
    assert!(near(fs[0].a, [3000.0, 0.0], 10.0) && near(fs[0].b, [6000.0, 0.0], 10.0), "{:?}", fs[0]);
    assert!((fs[0].metres - 3000.0 / a.w.net.k_at(0.0)).abs() < 10.0, "{:?}", fs[0]);
}

/// 3. Two holes: the first in stop order is marked; with it filled, the second.
#[test]
fn two_holes_marks_first_then_second() {
    let mut a = api();
    route(&mut a, 0.0, 0.0, 2000.0, 0.0);
    let mut prev = node_near(&a, 2000.0, 0.0);
    for k in 2..=5 {
        assert_eq!(a.add_route(&ends(at_node(&a, prev), free(2000.0 * k as f64, 0.0)), &[], 2, false), 0, "{}", a.issues());
        prev = node_near(&a, 2000.0 * k as f64, 0.0);
    }
    let s1 = station(&mut a, 1000.0, 0.0, "A");
    let s2 = station(&mut a, 5000.0, 0.0, "B");
    let s3 = station(&mut a, 9000.0, 0.0, "C");
    let id = line(&mut a, &[s1, s2, s3]);
    let (n2, n4, n6, n8) = (node_near(&a, 2000.0, 0.0), node_near(&a, 4000.0, 0.0), node_near(&a, 6000.0, 0.0), node_near(&a, 8000.0, 0.0));
    let (p1, p2) = (piece(&a, n2, n4), piece(&a, n6, n8));
    assert_eq!(a.delete_edge(p1), 0, "{}", a.issues());
    assert_eq!(a.delete_edge(p2), 0, "{}", a.issues());

    let fs = faults(&a, &[id], &[u32::MAX]);
    assert_eq!(fs.len(), 1);
    assert_eq!((fs[0].from, fs[0].to), (s1, s2));
    assert!(near(fs[0].a, [2000.0, 0.0], 10.0) && near(fs[0].b, [4000.0, 0.0], 10.0), "{:?}", fs[0]);

    route_between(&mut a, n2, n4, 2);
    let fs = faults(&a, &[id], &[u32::MAX]);
    assert_eq!(fs.len(), 1);
    assert_eq!((fs[0].from, fs[0].to), (s2, s3));
    assert!(near(fs[0].a, [6000.0, 0.0], 10.0) && near(fs[0].b, [8000.0, 0.0], 10.0), "{:?}", fs[0]);
}

/// 4. By track: at a converted joint, both stops set to the track whose pair was taken out:
/// marked at the joint, though the two pieces meet there.
#[test]
fn by_track_converted_joint_marks_the_joint() {
    let (mut a, [_, x, m, y, _]) = chain();
    let (xm, my) = (piece(&a, x, m), piece(&a, m, y));
    lay(&mut a, xm, &[WAY_BA, WAY_AB], &[]);
    lay(&mut a, my, &[WAY_BA, WAY_AB], &[]);
    assert!(!convert(&mut a, m), "T-6551: joint already converted on lay");
    let s1 = {
        assert_eq!(a.add_station_as(3, xm, 3000.0, 0.0, 200, "A".into(), scenes::TEMPLATE_SIDE, 2, 3000.0, 0.0), 0, "{}", a.issues());
        node_near(&a, 3000.0, 0.0)
    };
    let s2 = {
        assert_eq!(a.add_station_as(3, my, 5000.0, 0.0, 200, "B".into(), scenes::TEMPLATE_SIDE, 2, 5000.0, 0.0), 0, "{}", a.issues());
        node_near(&a, 5000.0, 0.0)
    };
    assert!(a.w.net.by_track(s1) && a.w.net.by_track(s2));
    // Start with 1 stop so set_line_with_trains does not auto-lay turnback crossovers linking slot 0 and slot 1.
    let id = line(&mut a, &[s1]);

    let (p, q) = (id_of(&a, xm, 1, m), id_of(&a, my, 1, m));
    let kept: Vec<(u32, u32)> = a.w.net.conns_at(m).iter().copied().filter(|&c| c != (p.min(q), p.max(q))).collect();
    assert_eq!(kept.len() + 1, a.w.net.conns_at(m).len());
    assert_eq!(a.run(Op::Conns { node: m, conns: kept }), 0, "{}", a.issues());

    // Two-way line in `share_ends` shape: each departing end is Auto and its arriving copy in the
    // other run holds the pin to slot 1 (WAY_AB, side 0, place 1).
    let mut d = a.w.net.line_data(id).unwrap();
    d.stops = vec![s1, s2];
    d.path.clear();
    d.runs[0] = vec![
        RunStop { node: s1, side: EXACT_ONLY, place: None, pin: Pin::Auto, one: false, serves: s1 },
        RunStop { node: s2, side: 0, place: Some(1), pin: Pin::Pinned, one: false, serves: s2 },
    ];
    d.runs[1] = vec![
        RunStop { node: s2, side: EXACT_ONLY, place: None, pin: Pin::Auto, one: false, serves: s2 },
        RunStop { node: s1, side: 0, place: Some(1), pin: Pin::Pinned, one: false, serves: s1 },
    ];
    assert_eq!(a.run(Op::Line { id, data: Some(d) }), 0, "{}", a.issues());

    let fs = faults(&a, &[id], &[u32::MAX]);
    assert_eq!(fs.len(), 1);
    assert_eq!((fs[0].from, fs[0].to), (s1, s2));
    let (mx, my_y) = (a.w.net.node_x[m as usize], a.w.net.node_y[m as usize]);
    assert!(near(fs[0].a, [mx, my_y], 15.0) && near(fs[0].b, [mx, my_y], 15.0), "{:?}", fs[0]);
    assert!(fs[0].metres < 5.0, "{:?}", fs[0]);
}

/// 5. Two separate closed loops: a stop on each gives a row, at the place they come nearest.
#[test]
fn two_separate_closed_loops_mark_their_nearest_place() {
    let mut a = api();
    let make_loop = |a: &mut TrackApi, x0: f64| {
        route(a, x0, 0.0, x0 + 2000.0, 0.0);
        let n0 = node_near(a, x0, 0.0);
        let n1 = node_near(a, x0 + 2000.0, 0.0);
        assert_eq!(a.add_route(&ends(at_node(a, n1), free(x0 + 2000.0, 2000.0)), &[], 2, false), 0, "{}", a.issues());
        let n2 = node_near(a, x0 + 2000.0, 2000.0);
        assert_eq!(a.add_route(&ends(at_node(a, n2), free(x0, 2000.0)), &[], 2, false), 0, "{}", a.issues());
        let n3 = node_near(a, x0, 2000.0);
        route_between(a, n3, n0, 2);
    };
    make_loop(&mut a, 0.0);
    make_loop(&mut a, 4000.0);
    let s1 = station(&mut a, 1000.0, 0.0, "A");
    let s2 = station(&mut a, 5000.0, 0.0, "B");
    let id = line(&mut a, &[s1]);

    let fs = faults(&a, &[id], &[s2]);
    assert_eq!(fs.len(), 1);
    assert_eq!((fs[0].from, fs[0].to), (s1, s2));
    assert!(fs[0].a[0] >= 1990.0 && fs[0].b[0] <= 4010.0, "{:?}", fs[0]);
    let want_m = (fs[0].a[0] - fs[0].b[0]).hypot(fs[0].a[1] - fs[0].b[1]) / a.w.net.k_at(0.5 * (fs[0].a[1] + fs[0].b[1]));
    assert!((fs[0].metres - want_m).abs() < 1.0 && fs[0].metres < 2000.0 / a.w.net.k_at(0.0), "{:?}", fs[0]);
}

/// 6. Two lines in one query: the same rows as asking for each alone.
#[test]
fn two_lines_in_one_query_match_each_alone() {
    let mut a = api();
    route(&mut a, 0.0, 0.0, 2000.0, 0.0);
    route(&mut a, 2500.0, 0.0, 4500.0, 0.0);
    route(&mut a, 0.0, 3000.0, 2000.0, 3000.0);
    route(&mut a, 2800.0, 3000.0, 4800.0, 3000.0);
    let s1 = station(&mut a, 1000.0, 0.0, "A1");
    let s2 = station(&mut a, 3500.0, 0.0, "B1");
    let s3 = station(&mut a, 1000.0, 3000.0, "A2");
    let s4 = station(&mut a, 3800.0, 3000.0, "B2");
    let l1 = line(&mut a, &[s1]);
    let l2 = line(&mut a, &[s3]);

    let both = a.route_faults(&[l1, l2], &[s2, s4]);
    let mut each = a.route_faults(&[l1], &[s2]);
    each.extend(a.route_faults(&[l2], &[s4]));
    assert_eq!(both.len(), 18);
    assert_eq!(both, each);
}

/// 7. No row: one-way track against the line; a train line joined only over tram track;
/// a missing crossover on `four_track()`; planned track joining the stops.
#[test]
fn no_row_when_not_a_gap() {
    // (a) One-way track against the line
    {
        let mut a = api();
        assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(4000.0, 0.0)), &[], 1, false), 0, "{}", a.issues());
        let e = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e)).unwrap();
        let s1 = station(&mut a, 1000.0, 0.0, "A");
        let s2 = station(&mut a, 3000.0, 0.0, "B");
        let id = line(&mut a, &[s1, s2]);
        assert_eq!(a.set_edge_oneway(e, 2), 0, "{}", a.issues());
        assert!(a.route_faults(&[id], &[u32::MAX]).is_empty(), "one-way track is not a gap");
    }

    // (b) Train line joined only over tram track
    {
        let mut a = api();
        route(&mut a, 0.0, 0.0, 2000.0, 0.0);
        let n1 = node_near(&a, 2000.0, 0.0);
        a.set_route_kind(TrackKind::Tram as u8);
        assert_eq!(a.add_route(&ends(at_node(&a, n1), free(4000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
        let n2 = node_near(&a, 4000.0, 0.0);
        a.set_route_kind(TrackKind::Regular as u8);
        assert_eq!(a.add_route(&ends(at_node(&a, n2), free(6000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
        let s1 = station(&mut a, 1000.0, 0.0, "A");
        let s2 = station(&mut a, 5000.0, 0.0, "B");
        let id = line(&mut a, &[s1]);
        assert!(a.route_faults(&[id], &[s2]).is_empty(), "train line joined over tram track is not a gap");
    }

    // (c) Missing crossover on four_track()
    {
        let mut ft = scenes::four_track();
        let mut d = ft.a.w.net.line_data(ft.express).unwrap();
        d.path.clear();
        d.runs[0] = vec![
            RunStop { node: ft.st_a, side: 0, place: Some(0), pin: Pin::Pinned, one: false, serves: ft.st_a },
            RunStop { node: ft.st_c, side: 0, place: Some(2), pin: Pin::Pinned, one: false, serves: ft.st_c },
        ];
        d.runs[1] = vec![];
        assert_eq!(ft.a.run(Op::Line { id: ft.express, data: Some(d) }), 0, "{}", ft.a.issues());
        assert!(ft.a.route_faults(&[ft.express], &[u32::MAX]).is_empty(), "missing crossover is not a gap");
    }

    // (d) Planned track joining the stops
    {
        let mut a = api();
        route(&mut a, 0.0, 0.0, 2000.0, 0.0);
        route(&mut a, 4000.0, 0.0, 6000.0, 0.0);
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        let s1 = station(&mut a, 1000.0, 0.0, "A");
        let s2 = station(&mut a, 5000.0, 0.0, "B");
        let id = line(&mut a, &[s1]);
        let (n1, n2) = (node_near(&a, 2000.0, 0.0), node_near(&a, 4000.0, 0.0));
        // Unconstructed planned piece joining n1 and n2
        route_between(&mut a, n1, n2, 2);
        assert!(a.route_faults(&[id], &[s2]).is_empty(), "planned track counts as joined");
    }
}

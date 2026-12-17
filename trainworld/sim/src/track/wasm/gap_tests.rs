use crate::track::wasm::test_util::{api_bare as api, at_node, ends, free, node_near, scenes::piece_between as piece};
use super::*;

fn route(a: &mut TrackApi, x0: f64, y0: f64, x1: f64, y1: f64) {
    let e = ends(free(x0, y0), free(x1, y1));
    assert_eq!(a.add_route(&e, &[], 2, false), 0, "{}", a.issues());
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

/// Broken line: stops on both sides of a removed piece. The row names the two stops either side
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

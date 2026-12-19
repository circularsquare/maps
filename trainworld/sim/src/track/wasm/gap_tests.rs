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

#[test]
fn one_way_marks_against_track() {
    use crate::track::compile::{span_slot, WAY_BA};
    use crate::track::wasm::test_util::{edge_at, scenes};

    let scenes::Straight { mut a, stations } = scenes::straight(2, 6000.0, &[(1000.0, "A"), (3000.0, "B"), (5000.0, "C")]);
    let [sa, sb, sc] = [stations[0], stations[1], stations[2]];
    let id = line(&mut a, &[sa, sb, sc]);
    let e = edge_at(&a, 3000.0);
    // Right-hand running: slot 1 runs A->B (eastbound); turn it against the outward run.
    let slot = span_slot(2, true, 0).unwrap();
    assert_eq!(a.set_tracks_way(&[e], &[slot], &[WAY_BA]), 0, "{}", a.issues());
    assert!(a.line_broken(id));

    let fs = faults(&a, &[id], &[u32::MAX]);
    assert_eq!(fs.len(), 1, "{fs:?}");
    assert_eq!((fs[0].line, fs[0].reason, fs[0].from, fs[0].to), (id, 2, sa, sb));
    assert_eq!(fs[0].metres, 0.0);
    assert!(near(fs[0].a, fs[0].b, 1e-3), "{:?}", fs[0]);
    assert!(near(fs[0].a, [3000.0, 0.0], 15.0), "{:?}", fs[0]);
}

#[test]
fn one_way_picks_fewest_against() {
    let mut a = api();
    // Stem A -> J1, two branches J1 -> J2 (north: 1 piece, south: 2 pieces), stem J2 -> B.
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(2000.0, 0.0)), &[], 1, false), 0, "{}", a.issues());
    let j1 = node_near(&a, 2000.0, 0.0);
    assert_eq!(a.add_route(&ends(at_node(&a, j1), free(6000.0, 0.0)), &[4000.0, 800.0], 1, false), 0, "{}", a.issues());
    let j2 = node_near(&a, 6000.0, 0.0);
    let north = piece(&a, j1, j2);
    assert_eq!(a.add_route(&ends(at_node(&a, j1), free(4000.0, -800.0)), &[], 1, false), 0, "{}", a.issues());
    let mid_s = node_near(&a, 4000.0, -800.0);
    let south1 = piece(&a, j1, mid_s);
    assert_eq!(a.add_route(&ends(at_node(&a, mid_s), at_node(&a, j2)), &[], 1, false), 0, "{}", a.issues());
    let south2 = piece(&a, mid_s, j2);
    assert_eq!(a.add_route(&ends(at_node(&a, j2), free(8000.0, 0.0)), &[], 1, false), 0, "{}", a.issues());

    let sa = station(&mut a, 1000.0, 0.0, "A");
    let sb = station(&mut a, 7000.0, 0.0, "B");
    let id = line(&mut a, &[sa, sb]);
    // Turn all three branch pieces westbound (against A -> B).
    for e in [north, south1, south2] {
        let dir = if a.w.net.node_x[a.w.net.edge_a[e as usize] as usize] < a.w.net.node_x[a.w.net.edge_b[e as usize] as usize] { 2 } else { 1 };
        assert_eq!(a.set_edge_oneway(e, dir), 0, "{}", a.issues());
    }
    assert!(a.line_broken(id));

    let fs = faults(&a, &[id], &[u32::MAX]);
    assert_eq!(fs.len(), 1, "{fs:?}");
    assert_eq!((fs[0].line, fs[0].reason, fs[0].from, fs[0].to), (id, 2, sa, sb));
    assert!(near(fs[0].a, [4000.0, 0.0], 15.0), "ring should be on the 1-piece north branch at (4000, 0), got {:?}", fs[0].a);
}

#[test]
fn t6139_one_way_single_refusal_marks_track() {
    let mut a = api();
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(6000.0, 0.0)), &[], 1, false), 0, "{}", a.issues());
    let s1 = station(&mut a, 1000.0, 0.0, "A");
    let s2 = station(&mut a, 3000.0, 0.0, "B");
    let _s3 = station(&mut a, 5000.0, 0.0, "C");
    let e = {
        let net = &a.w.net;
        (0..net.edge_count() as u32)
            .find(|&e| net.edge_ok(e) && net.project(e, 2000.0, 0.0).1 < 5.0)
            .expect("single under 2000")
    };
    assert_eq!(a.set_edge_oneway(e, 1), 0, "{}", a.issues());

    let id = a.new_line_id();
    assert_eq!(a.set_line_with_trains(id, &[s1], 6, 4, 2, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
    let rc = a.add_stop(id, s2);
    assert_ne!(rc, 0, "adding second stop on one-way single must be refused");
    let issues = a.issues();
    assert!(
        issues.contains("OneWayReach") || issues.contains("NoWayBack"),
        "expected OneWayReach or NoWayBack, got {issues}"
    );
    let click = a.click_path(id, s2);
    assert_eq!(click.first().copied(), Some(11.0), "expected tier 11 (oneWay) from click_path for s2, got {click:?}");

    let fs = faults(&a, &[id], &[s2]);
    assert_eq!(fs.len(), 1, "{fs:?}");
    assert_eq!(fs[0].reason, 2, "{:?}", fs[0]);
    assert!(fs[0].from == s2 || fs[0].to == s2, "{:?}", fs[0]);
    assert!(near(fs[0].a, [2000.0, 0.0], 15.0), "{:?}", fs[0]);
}

#[test]
fn open_balloon_marks_turn_place() {
    let a = crate::track::wasm::mend::mend_tests::open_balloon();
    let s0 = a.w.net.line_stops(0)[0];
    let want = [a.w.net.node_x[s0 as usize], a.w.net.node_y[s0 as usize]];

    let fs = faults(&a, &[0], &[u32::MAX]);
    assert_eq!(fs.len(), 1, "{fs:?}");
    assert_eq!((fs[0].line, fs[0].reason, fs[0].from, fs[0].to), (0, 3, s0, s0));
    assert_eq!(fs[0].metres, 0.0);
    assert!(near(fs[0].a, want, 10.0) && near(fs[0].b, want, 10.0), "{:?} vs {:?}", fs[0], want);
}

#[test]
fn sikora_branch_between_platform_and_crossover_marks_turn_place() {
    use crate::track::wasm::test_util::{draw_xo, edge_at, scenes};

    let scenes::Straight { mut a, stations } = scenes::straight(2, 4000.0, &[(800.0, "W"), (3200.0, "E")]);
    a.set_auto_crossovers(false);
    // Arrival-side crossovers at W (1080..1200) and E (2800..2920): trains reverse along the arrival track (`stub_walk`).
    draw_xo(&mut a, 1080.0, 2.0, 1200.0, -2.0);
    draw_xo(&mut a, 2800.0, 2.0, 2920.0, -2.0);
    let [sw, se] = [stations[0], stations[1]];
    let id = line(&mut a, &[sw, se]);
    assert!(!a.line_broken(id));
    // Draw a single joining the eastbound (south, y = -2) track between E's crossover (2920) and E's platform (3140).
    let join_x = 3030.0;
    let host = edge_at(&a, join_x);
    let start = [2.0, host as f64, join_x, -2.0, 0.0];
    assert_eq!(a.add_route(&[start, free(join_x - 300.0, -400.0)].concat(), &[], 1, false), 0, "{}", a.issues());
    assert!(a.line_broken(id), "E1 not reproduced: line still runs after branch at {join_x}");
    let back = a.w.net.back_path(id).unwrap_or_default();
    assert_eq!(a.w.net.dead_step([a.w.net.line_path(id), &back]), None, "add_route left a dead entry in line {id}'s stored path");

    let fs = faults(&a, &[id], &[u32::MAX]);
    assert_eq!(fs.len(), 1, "{fs:?}");
    assert_eq!((fs[0].line, fs[0].reason, fs[0].from, fs[0].to), (id, 3, se, se));
    assert_eq!(fs[0].metres, 0.0);
    assert!(
        near(fs[0].a, [join_x, 0.0], 15.0) || near(fs[0].a, [3200.0, 0.0], 15.0),
        "ring should sit at the branch ({join_x}) or E (3200), got {:?}",
        fs[0].a
    );
}

#[test]
fn dead_track_entry_gets_no_turn_row() {
    use crate::track::net::PathEntry;
    use crate::track::wasm::test_util::scenes;

    let scenes::Straight { mut a, stations } = scenes::straight(2, 4000.0, &[(800.0, "W"), (3200.0, "E")]);
    a.set_auto_crossovers(true);
    let id = line(&mut a, &[stations[0], stations[1]]);
    assert!(!a.line_broken(id));
    // Stale entry on a live piece whose track key (15) no longer exists: dead_step is None, but entry_track is None.
    let mut path = a.w.net.line_path(id).to_vec();
    path[0] = PathEntry::from_raw((path[0].raw() & !(15 << 1)) | (15 << 1));
    a.w.net.line_path[id as usize] = a.w.net.paths.replace(a.w.net.line_path[id as usize], &path);
    a.w.net.line_broken[id as usize] = true;
    let back = a.w.net.back_path(id).unwrap_or_default();
    assert_eq!(a.w.net.dead_step([a.w.net.line_path(id), &back]), None);
    assert!(a.w.net.entry_track(a.w.net.line_path(id)[0]).is_none());

    let fs = faults(&a, &[id], &[u32::MAX]);
    assert!(fs.is_empty(), "live-piece dead-track entry must not get a reason-3 row: {fs:?}");
}

#[test]
fn closed_loop_no_lap_back_gets_no_turn_row() {
    let (w, n, e) = crate::track::tests::single_triangle();
    let mut a = api();
    a.w = w;
    let l = crate::track::tests::line(&mut a.w, &[n[0], n[1], n[2], n[0]], [8.0, 4.0, 2.0]);
    assert_eq!(a.set_edge_oneway(e[0], 1), 0, "{}", a.issues());
    assert!(a.line_broken(l));
    assert_eq!(a.w.net.check_line(l), Err(Issue::NoLapBack { line: l }));

    let fs = faults(&a, &[l], &[u32::MAX]);
    assert!(fs.iter().all(|f| f.reason != 3), "NoLapBack loop must not get reason 3: {fs:?}");
}

#[test]
fn one_way_before_gap_reports_one_way() {
    use crate::track::compile::{span_slot, WAY_BA};
    use crate::track::wasm::test_util::edge_at;

    let mut b = api();
    route(&mut b, 0.0, 0.0, 3000.0, 0.0);
    let m1 = node_near(&b, 3000.0, 0.0);
    assert_eq!(b.add_route(&ends(at_node(&b, m1), free(6000.0, 0.0)), &[], 2, false), 0, "{}", b.issues());
    let m2 = node_near(&b, 6000.0, 0.0);
    assert_eq!(b.add_route(&ends(at_node(&b, m2), free(9000.0, 0.0)), &[], 2, false), 0, "{}", b.issues());
    let m3 = node_near(&b, 9000.0, 0.0);
    assert_eq!(b.add_route(&ends(at_node(&b, m3), free(12000.0, 0.0)), &[], 2, false), 0, "{}", b.issues());
    let s1 = station(&mut b, 1000.0, 0.0, "A");
    let s2 = station(&mut b, 4500.0, 0.0, "B");
    let s3 = station(&mut b, 11000.0, 0.0, "C");
    let lid = line(&mut b, &[s1, s2, s3]);
    let p0 = edge_at(&b, 2000.0);
    let p2 = edge_at(&b, 7500.0);
    let slot = span_slot(2, true, 0).unwrap();
    assert_eq!(b.set_tracks_way(&[p0], &[slot], &[WAY_BA]), 0, "{}", b.issues());
    assert_eq!(b.delete_edge(p2), 0, "{}", b.issues());

    let fs = faults(&b, &[lid], &[u32::MAX]);
    assert_eq!(fs.len(), 1, "{fs:?}");
    assert_eq!((fs[0].line, fs[0].reason, fs[0].from, fs[0].to), (lid, 2, s1, s2));
}

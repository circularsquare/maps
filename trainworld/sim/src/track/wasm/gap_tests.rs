use crate::track::wasm::test_util::{api_bare as api, at_node, ends, free, node_near, scenes::piece_between as piece, place_of};
use crate::track::wasm::crossovers::detour;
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
    assert_eq!(a.set_line_with_trains(id, stops, 6, 4, 2, 0, 0, "L".into()), 0, "{}", a.issues());
    id
}

fn detour_trunk() -> (TrackApi, u32, u32, u32) {
    use detour::detour_tests::{add_west_feeder_station, trunk_with_detour_loop};
    let (mut a, _, b) = trunk_with_detour_loop(2000.0, 400.0, 3600.0, 2200.0, 0);
    let w = add_west_feeder_station(&mut a);
    let joint = node_near(&a, 1700.0, 0.0);
    (a, w, b, joint)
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

    // T-7844: two 2 km doubles crossing at right angles, stops near the ends -> crossing, 0 m.
    {
        let mut a = api();
        route(&mut a, -1000.0, 0.0, 1000.0, 0.0);
        route(&mut a, 0.0, -1000.0, 0.0, 1000.0);
        let s1 = station(&mut a, -880.0, 0.0, "A");
        let s2 = station(&mut a, 0.0, -880.0, "B");
        let id = line(&mut a, &[s1]);
        let fs = faults(&a, &[id], &[s2]);
        assert_eq!(fs.len(), 1, "{fs:?}");
        assert_eq!((fs[0].reason, fs[0].metres), (1, 0.0), "{:?}", fs[0]);
        assert!(near(fs[0].a, [0.0, 0.0], 1.0) && near(fs[0].b, [0.0, 0.0], 1.0), "{:?}", fs[0]);
    }

    // 30-degree crossing with one track a level up, stops on both wide and narrow sides -> crossing, 0 m.
    for sign in [1.0_f64, -1.0] {
        let mut a = api();
        route(&mut a, -1000.0, 0.0, 1000.0, 0.0);
        let (c, s) = (30.0_f64.to_radians().cos(), 30.0_f64.to_radians().sin());
        let e = [[0.0, 0.0, -1000.0 * c, -1000.0 * s, 1.0], [0.0, 0.0, 1000.0 * c, 1000.0 * s, 1.0]].concat();
        assert_eq!(a.add_route(&e, &[], 2, false), 0, "{}", a.issues());
        let s1 = station(&mut a, -880.0, 0.0, "A");
        let s2 = station(&mut a, sign * 880.0 * c, sign * 880.0 * s, "B");
        let id = line(&mut a, &[s1]);
        let fs = faults(&a, &[id], &[s2]);
        assert_eq!(fs.len(), 1, "sign={sign} {fs:?}");
        assert_eq!((fs[0].reason, fs[0].metres), (1, 0.0), "sign={sign} {:?}", fs[0]);
        assert!(near(fs[0].a, [0.0, 0.0], 1.0) && near(fs[0].b, [0.0, 0.0], 1.0), "sign={sign} {:?}", fs[0]);
    }

    // Real 500 m hole between two ends in line -> 500 m at the hole ends.
    {
        let mut a = api();
        let k = a.w.net.k_at(0.0);
        route(&mut a, 0.0, 0.0, 1000.0 * k, 0.0);
        route(&mut a, 1500.0 * k, 0.0, 2500.0 * k, 0.0);
        let s1 = station(&mut a, 200.0 * k, 0.0, "A");
        let s2 = station(&mut a, 2300.0 * k, 0.0, "B");
        let id = line(&mut a, &[s1]);
        let fs = faults(&a, &[id], &[s2]);
        assert_eq!(fs.len(), 1, "{fs:?}");
        assert_eq!(fs[0].reason, 1, "{:?}", fs[0]);
        assert!((fs[0].metres - 500.0).abs() < 5.0, "{:?}", fs[0]);
        assert!(near(fs[0].a, [1000.0 * k, 0.0], 10.0) && near(fs[0].b, [1500.0 * k, 0.0], 10.0), "{:?}", fs[0]);
    }

    // Crossing with a loose end 38 m past it -> crossing, 0 m.
    {
        let mut a = api();
        let k = a.w.net.k_at(0.0);
        route(&mut a, -1000.0 * k, 0.0, 1000.0 * k, 0.0);
        route(&mut a, 0.0, -1000.0 * k, 0.0, 38.0 * k);
        let s1 = station(&mut a, -800.0 * k, 0.0, "A");
        let s2 = station(&mut a, 0.0, -800.0 * k, "B");
        let id = line(&mut a, &[s1]);
        let fs = faults(&a, &[id], &[s2]);
        assert_eq!(fs.len(), 1, "{fs:?}");
        assert_eq!((fs[0].reason, fs[0].metres), (1, 0.0), "{:?}", fs[0]);
        assert!(near(fs[0].a, [0.0, 0.0], 1.0) && near(fs[0].b, [0.0, 0.0], 1.0), "{:?}", fs[0]);
    }

    // 500 m hole with other track of the same two sides crossing 1 km away -> stays at the hole.
    {
        use crate::track::cross;
        let mut a = api();
        let k = a.w.net.k_at(0.0);
        route(&mut a, 0.0, 0.0, 1000.0 * k, 0.0);
        route(&mut a, 1500.0 * k, 0.0, 2500.0 * k, 0.0);
        let n_w = node_near(&a, 0.0, 0.0);
        let n_e = node_near(&a, 2500.0 * k, 0.0);
        assert_eq!(a.add_route(&ends(at_node(&a, n_w), free(-1000.0 * k, 0.0)), &[], 2, false), 0, "{}", a.issues());
        let n_w1 = node_near(&a, -1000.0 * k, 0.0);
        assert_eq!(a.add_route(&ends(at_node(&a, n_w1), free(-1000.0 * k, 1200.0 * k)), &[], 2, false), 0, "{}", a.issues());
        let n_wa = node_near(&a, -1000.0 * k, 1200.0 * k);
        assert_eq!(a.add_route(&ends(at_node(&a, n_wa), free(2500.0 * k, 1200.0 * k)), &[], 2, false), 0, "{}", a.issues());
        let n_wa2 = node_near(&a, 2500.0 * k, 1200.0 * k);
        let ea_branch = piece(&a, n_wa, n_wa2);
        assert_eq!(a.add_route(&ends(at_node(&a, n_e), free(3500.0 * k, 0.0)), &[], 2, false), 0, "{}", a.issues());
        let n_e1 = node_near(&a, 3500.0 * k, 0.0);
        assert_eq!(a.add_route(&ends(at_node(&a, n_e1), free(1250.0 * k, 700.0 * k)), &[], 2, false), 0, "{}", a.issues());
        let n_ea = node_near(&a, 1250.0 * k, 700.0 * k);
        let e_cross = [at_node(&a, n_ea), [0.0, 0.0, 1250.0 * k, 2500.0 * k, 0.0]].concat();
        assert_eq!(a.add_route(&e_cross, &[], 2, false), 0, "{}", a.issues());
        let n_ea2 = node_near(&a, 1250.0 * k, 2500.0 * k);
        let eb_branch = piece(&a, n_ea, n_ea2);
        let mut hits = vec![];
        cross::intersect_alignments(a.w.net.edge_pieces(ea_branch), a.w.net.edge_pieces(eb_branch), false, &mut hits);
        assert!(!hits.is_empty(), "far branches must cross");
        let s1 = station(&mut a, 200.0 * k, 0.0, "A");
        let s2 = station(&mut a, 2300.0 * k, 0.0, "B");
        let id = line(&mut a, &[s1]);
        let fs = faults(&a, &[id], &[s2]);
        assert_eq!(fs.len(), 1, "{fs:?}");
        assert_eq!(fs[0].reason, 1, "{:?}", fs[0]);
        assert!((fs[0].metres - 500.0).abs() < 5.0, "{:?}", fs[0]);
        assert!(near(fs[0].a, [1000.0 * k, 0.0], 10.0) && near(fs[0].b, [1500.0 * k, 0.0], 10.0), "{:?}", fs[0]);
    }

    // Looped ramp: one piece flies over B, loops round and stops 60 m short of B -> keeps the 60 m hole.
    {
        use crate::track::cross;
        let mut a = api();
        let k = a.w.net.k_at(0.0);
        route(&mut a, -1000.0 * k, 0.0, 1000.0 * k, 0.0);
        let b_start = node_near(&a, -1000.0 * k, 0.0);
        let b_end = node_near(&a, 1000.0 * k, 0.0);
        let eb = piece(&a, b_start, b_end);
        let lead = [[0.0, 0.0, -400.0 * k, -1000.0 * k, 1.0], [0.0, 0.0, -400.0 * k, -400.0 * k, 1.0]].concat();
        assert_eq!(a.add_route(&lead, &[], 2, false), 0, "{}", a.issues());
        let n_ramp = node_near(&a, -400.0 * k, -400.0 * k);
        let ramp_ends = [at_node(&a, n_ramp), [0.0, 0.0, 300.0 * k, 60.0 * k, 0.0]].concat();
        let ramp_via = [-400.0 * k, 400.0 * k, 0.0, 1.0, 300.0 * k, 400.0 * k, 0.0, 0.0];
        assert_eq!(a.add_route(&ramp_ends, &ramp_via, 2, false), 0, "{}", a.issues());
        let n_ramp_end = node_near(&a, 300.0 * k, 60.0 * k);
        let er = piece(&a, n_ramp, n_ramp_end);
        let mut hits = vec![];
        cross::intersect_alignments(a.w.net.edge_pieces(er), a.w.net.edge_pieces(eb), false, &mut hits);
        assert!(!hits.is_empty(), "looped ramp must fly over track B");
        let s1 = station(&mut a, -400.0 * k, -800.0 * k, "A");
        let s2 = station(&mut a, -800.0 * k, 0.0, "B");
        let id = line(&mut a, &[s1]);
        let fs = faults(&a, &[id], &[s2]);
        assert_eq!(fs.len(), 1, "{fs:?}");
        assert_eq!(fs[0].reason, 1, "{:?}", fs[0]);
        assert!((fs[0].metres - 60.0).abs() < 10.0, "{:?}", fs[0]);
        assert!(near(fs[0].a, [300.0 * k, 60.0 * k], 15.0) && near(fs[0].b, [300.0 * k, 0.0], 15.0), "{:?}", fs[0]);
    }

    // Converging tracks: start 100 m apart, get closer all the way and cross 20 km later, stops near start -> keeps 100 m mark.
    {
        use crate::track::cross;
        use crate::track::wasm::test_util::tool_station;
        let mut a = api();
        let k = a.w.net.k_at(0.0);
        route(&mut a, 0.0, 0.0, 21000.0 * k, 0.0);
        let eb_ends = [[0.0, 0.0, 0.0, 100.0 * k, 1.0], [0.0, 0.0, 21000.0 * k, -5.0 * k, 1.0]].concat();
        assert_eq!(a.add_route(&eb_ends, &[], 2, false), 0, "{}", a.issues());
        let na0 = node_near(&a, 0.0, 0.0);
        let na1 = node_near(&a, 21000.0 * k, 0.0);
        let nb0 = node_near(&a, 0.0, 100.0 * k);
        let nb1 = node_near(&a, 21000.0 * k, -5.0 * k);
        let (ea, eb) = (piece(&a, na0, na1), piece(&a, nb0, nb1));
        let mut hits = vec![];
        cross::intersect_alignments(a.w.net.edge_pieces(ea), a.w.net.edge_pieces(eb), false, &mut hits);
        assert!(!hits.is_empty(), "converging tracks must cross at 20 km");
        let s1 = tool_station(&mut a, na0, 200, "A");
        let s2 = tool_station(&mut a, nb0, 200, "B");
        let id = line(&mut a, &[s1]);
        let fs = faults(&a, &[id], &[s2]);
        assert_eq!(fs.len(), 1, "{fs:?}");
        assert_eq!(fs[0].reason, 1, "{:?}", fs[0]);
        assert!((fs[0].metres - 100.0).abs() < 5.0, "{:?}", fs[0]);
        assert!(near(fs[0].a, [0.0, 0.0], 10.0) && near(fs[0].b, [0.0, 100.0 * k], 10.0), "{:?}", fs[0]);
    }

    // Single tracks crossing at 5 degrees, stops on opposite sides -> crossing, 0 m.
    {
        let mut a = api();
        let k = a.w.net.k_at(0.0);
        assert_eq!(a.add_route(&ends(free(-1000.0 * k, 0.0), free(1000.0 * k, 0.0)), &[], 1, false), 0, "{}", a.issues());
        let (c, s) = (5.0_f64.to_radians().cos(), 5.0_f64.to_radians().sin());
        let e = [[0.0, 0.0, -1000.0 * k * c, -1000.0 * k * s, 1.0], [0.0, 0.0, 1600.0 * k * c, 1600.0 * k * s, 1.0]].concat();
        assert_eq!(a.add_route(&e, &[], 1, false), 0, "{}", a.issues());
        let s1 = station(&mut a, -880.0 * k, 0.0, "A");
        let s2 = station(&mut a, 1480.0 * k * c, 1480.0 * k * s, "B");
        let id = line(&mut a, &[s1]);
        let fs = faults(&a, &[id], &[s2]);
        assert_eq!(fs.len(), 1, "{fs:?}");
        assert_eq!((fs[0].reason, fs[0].metres), (1, 0.0), "{:?}", fs[0]);
        assert!(near(fs[0].a, [0.0, 0.0], 1.0) && near(fs[0].b, [0.0, 0.0], 1.0), "{:?}", fs[0]);
    }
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
    // Trains get from A to B by turning at both, but pass through B.
    assert_eq!((fs[0].line, fs[0].reason, fs[0].from, fs[0].to), (id, 2, sb, sc));
    assert_eq!(fs[0].metres, 0.0);
    assert!(near(fs[0].a, fs[0].b, 1e-3), "{:?}", fs[0]);
    assert!(near(fs[0].a, [3000.0, 0.0], 15.0), "{:?}", fs[0]);

    // No crossover to turn at, both tracks running into A.
    let mut a = tracks(&[(4000.0, &[W, W])]);
    let [sa, sb] = [(1000.0, "A"), (3000.0, "B")].map(|(x, name)| station(&mut a, x, 0.0, name));
    let id = line(&mut a, &[sa]);
    assert_ne!(a.add_stop(id, sb), 0, "one-way track refuses the stop");
    assert_eq!(a.issue_kinds(), "OneWayReach");
    let fs = faults(&a, &[id], &[sb]);
    assert_eq!(fs.len(), 1, "{fs:?}");
    assert_eq!((fs[0].reason, fs[0].from, fs[0].to), (2, sa, sb), "{:?}", fs[0]);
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
    assert_eq!(a.set_edges_oneway(&[e], &[1]), 0, "{}", a.issues());

    let id = a.new_line_id();
    assert_eq!(a.set_line_with_trains(id, &[s1], 6, 4, 2, 0, 0, "L".into()), 0, "{}", a.issues());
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

    // T-7736: past a joint where opposite directions meet, the ring is on the joint.
    let mut a = tracks(&[(3000.0, &[W, E]), (6000.0, &[E, W])]);
    end_xos(&mut a, 800.0, 2200.0);
    let [sa, sb, sc] = [(800.0, "A"), (2200.0, "B"), (5000.0, "C")].map(|(x, name)| station(&mut a, x, 0.0, name));
    let id = line(&mut a, &[sa, sb]);
    assert_ne!(a.add_stop(id, sc), 0, "one-way track still refuses the stop");
    assert!(a.issue_kinds().contains("OneWayReach"), "{}", a.issue_kinds());
    let fs = faults(&a, &[id], &[sc]);
    assert_eq!(fs.len(), 1, "{fs:?}");
    assert_eq!((fs[0].reason, fs[0].from, fs[0].to), (2, sb, sc));
    assert!(near(fs[0].a, [3000.0, 0.0], 15.0), "{:?}", fs[0]);

    // A loop in two halves, stopped by missing track from B to C: a stop added right after A, refused for one-way track, is
    // marked there, not at the gap. (A click on the station itself puts it next to the gap, where nothing refuses it.)
    let test_util::scenes::DoubleRing { mut a, st_a, st_b, st_c, st_d } = test_util::scenes::double_ring();
    let x = station(&mut a, -300.0, 1500.0, "X");
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let id = line(&mut a, &[st_a, st_b, st_c, st_d, st_a]);
    let near_at = test_util::scenes::piece_near;
    for side in [-2000.0, 2000.0] {
        for y in [-800.0, -700.0] {
            assert_eq!(a.add_point(near_at(&a, side, y), side, y), 0, "{}", a.issues());
        }
        assert_eq!(a.delete_edge(near_at(&a, side, -750.0)), 0, "{}", a.issues());
    }
    let north = near_at(&a, -550.0, 1500.0);
    assert_eq!(a.set_tracks_way(&[north; 2], &[0, 1], &[W; 2]), 0, "{}", a.issues());
    let fs = faults(&a, &[id], &[u32::MAX]);
    assert_eq!((fs[0].reason, fs[0].from, fs[0].to), (1, st_b, st_c), "{fs:?}");
    assert_eq!(a.set_line_exact(id, true), 0, "{}", a.issues());
    assert_ne!(a.put_stop_by(id, place_of(&a, id, 0, 0), false, x, 2, 255), 0, "one-way track refuses the stop");
    assert!(a.issue_kinds().contains("OneWayReach"), "{}", a.issue_kinds());
    let fs = faults(&a, &[id], &[x]);
    assert_eq!(fs.len(), 1, "{fs:?}");
    assert_eq!((fs[0].reason, fs[0].from, fs[0].to), (2, st_a, x), "{:?}", fs[0]);

    // All three tracks run into N, where trains turn and run back to the singles: T's circle on the track trains don't come in
    // on applies, and the reason given is that one. M keeps trains from running against the arrows to T to turn there.
    let mut a = tracks(&[(600.0, &[W, E, E])]);
    assert_eq!(a.add_route(&ends(free(1100.0, 0.0), free(850.0, 0.0)), &[], 1, false), 0, "{}", a.issues());
    for (y, x) in [(4.0, 850.0), (0.0, 850.0), (-4.0, 1100.0)] {
        a.set_route_join(&[600.0, y, f64::NAN, f64::NAN]);
        let e = ends(at_node(&a, node_near(&a, 600.0, 0.0)), at_node(&a, node_near(&a, x, 0.0)));
        assert_eq!(a.add_route(&e, &[], 1, false), 0, "{}", a.issues());
    }
    lay(&mut a, [1100.0, 0.0], [5115.0, 0.0], &[W, E]);
    station(&mut a, 4785.0, 0.0, "M");
    let (sn, st) = (island(&mut a, 300.0, 3, "N"), station(&mut a, 5000.0, 0.0, "T"));
    let edge_at = crate::track::wasm::test_util::edge_at;
    let (main, east) = (edge_at(&a, 300.0), edge_at(&a, 5000.0));
    assert_eq!(a.set_tracks_way(&[main; 3], &[0, 1, 2], &[W; 3]), 0, "{}", a.issues());
    let north = a.w.net.edge_recs[east as usize].recs()[0].key as f64;
    let id = line(&mut a, &[]);
    assert_eq!(a.set_line_exact(id, true), 0, "{}", a.issues());
    for (node, side, place) in [(sn, None, None), (st, Some(1.0), Some(north))] {
        let rows = a.line_platforms(id);
        let row = rows.chunks_exact(7).find(|r| r[0] as u32 == node && side.is_none_or(|s| r[1] == s) && place.is_none_or(|p| r[4] == p)).expect("a circle");
        assert_eq!(a.platform_stop(id, node, row[1] as u32, row[4] as u32), 0, "{}", a.issues());
    }
    assert!(a.line_broken(id) && a.line_stops(id).contains(&st));
    let fs = faults(&a, &[id], &[u32::MAX]);
    assert_eq!(fs.len(), 1, "{fs:?}");
    assert_eq!((fs[0].reason, fs[0].from, fs[0].to), (6, sn, st), "{:?}", fs[0]);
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
    use crate::track::wasm::test_util::{auto_off, draw_xo, edge_at, scenes};

    let scenes::Straight { mut a, stations } = scenes::straight(2, 4000.0, &[(800.0, "W"), (3200.0, "E")]);
    auto_off(&mut a);
    // Arrival-side crossovers at W (1080..1200) and E (2600..2720): trains reverse along the arrival track (`stub_walk`), at E
    // over more than the 450 m within which they run past a branch.
    draw_xo(&mut a, 1080.0, 2.0, 1200.0, -2.0);
    draw_xo(&mut a, 2600.0, 2.0, 2720.0, -2.0);
    let [sw, se] = [stations[0], stations[1]];
    let id = line(&mut a, &[sw, se]);
    assert!(!a.line_broken(id));
    // Draw a single joining the eastbound (south, y = -2) track between E's crossover (2720) and E's platform (3140).
    let join_x = 3030.0;
    let host = edge_at(&a, join_x);
    let start = [2.0, host as f64, join_x, -2.0, 0.0];
    assert_eq!(a.add_route(&[start, free(join_x - 300.0, -400.0)].concat(), &[], 1, false), 0, "{}", a.issues());
    assert!(a.line_broken(id), "E1 not reproduced: line still runs after branch at {join_x}");
    let back = a.w.net.back_path(id).unwrap_or_default();
    assert_eq!(a.w.net.gone_entry([a.w.net.line_path(id), &back]), None, "add_route left a gone entry in line {id}'s stored path");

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
    // Stale entry on a live piece whose track key (15) no longer exists: `span_of.slot` is None so `gone_entry` catches it.
    a.allow_invariant_breaks();
    let mut path = a.w.net.line_path(id).to_vec();
    path[0] = PathEntry::from_raw((path[0].raw() & !(15 << 1)) | (15 << 1));
    a.w.net.line_path[id as usize] = a.w.net.paths.replace(a.w.net.line_path[id as usize], &path);
    a.w.net.line_broken[id as usize] = true;
    let back = a.w.net.back_path(id).unwrap_or_default();
    assert_eq!(a.w.net.gone_entry([a.w.net.line_path(id), &back]), Some((0, 0)));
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
    assert_eq!(a.set_edges_oneway(&[e[0]], &[1]), 0, "{}", a.issues());
    assert!(a.line_broken(l));
    assert_eq!(a.w.net.check_line(l), Err(Issue::NoLapBack { line: l }));

    let fs = faults(&a, &[l], &[u32::MAX]);
    assert!(fs.iter().all(|f| f.reason != 3), "NoLapBack loop must not get reason 3: {fs:?}");

    // T-8116: broken for another reason than before, it is handed over with the new one
    a.w.settle_owed();
    let was = a.line_issue(l);
    a.take_changed_lines();
    assert_eq!(a.delete_edge(e[1]), 0, "{}", a.issues());
    a.w.settle_owed();
    assert!(a.line_broken(l));
    assert_ne!(a.line_issue(l), was);
    assert!(a.take_changed_lines().contains(&l));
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
    // Trains get from A to B by turning at both, so only the gap stops the line.
    assert_eq!((fs[0].line, fs[0].reason, fs[0].from, fs[0].to), (lid, 1, s2, s3));
}

#[test]
fn seoul_joint_marks_crossover_gap() {
    use crate::track::wasm::test_util::tool_station;

    // Lay xm at 5 m spacing (+2.5 / -2.5) and my as a single off slot 0 (+2.5) with a second track added on its right
    // (-1.5): slot 1 ends 1.0 m apart at M (> LEAD_M so R9 leaves the cut open, <= JOINT_SIDE_M for the gap mark).
    let mut a = api();
    a.set_track_spacing(5.0);
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(1000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    let (w, x) = (node_near(&a, 0.0, 0.0), node_near(&a, 1000.0, 0.0));
    assert_eq!(a.add_route(&ends(at_node(&a, x), free(2000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    let m = node_near(&a, 2000.0, 0.0);
    a.set_track_spacing(4.0);
    a.set_route_join(&[2000.0, 2.5, f64::NAN, f64::NAN]);
    assert_eq!(a.add_route(&ends(at_node(&a, m), free(3000.0, 0.0)), &[], 1, false), 0, "{}", a.issues());
    let y = node_near(&a, 3000.0, 0.0);
    let my = piece(&a, m, y);
    assert_eq!(a.add_track(&[my], -1), 0, "{}", a.issues());
    assert_eq!(a.add_route(&ends(at_node(&a, y), free(4000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    let e = node_near(&a, 4000.0, 0.0);
    let (wx, xm, ye) = (piece(&a, w, x), piece(&a, x, m), piece(&a, y, e));
    let (st_w, st_e) = (tool_station(&mut a, w, 200, "S"), tool_station(&mut a, e, 200, "S"));
    // Both tracks two-way on both sides of the cut at M so automatic crossovers can route around slot 1.
    assert_eq!(a.set_tracks_way(&[xm, xm, my], &[0, 1, 1], &[3, 3, 3]), 0, "{}", a.issues());
    // Compute M's track 1 end before laying the line (the laid crossover splits xm).
    let xm_end = if a.w.net.edge_a[xm as usize] == m { 0.0 } else { a.w.net.edge_len[xm as usize] };
    let k1 = a.w.net.edge_recs[xm as usize].recs()[1].key;
    let p_t1 = a.w.net.rail(xm, k1).point(xm_end);
    let k1_w = a.w.net.edge_recs[wx as usize].recs()[1].key;
    let k1_e = a.w.net.edge_recs[ye as usize].recs()[1].key;

    let id = a.new_line_id();
    assert_eq!(a.set_line_with_trains(id, &[], 6, 4, 2, 0, 0, "L".into()), 0, "{}", a.issues());
    assert_eq!(a.platform_stop(id, st_w, 1, k1_w as u32), 0, "{}", a.issues());
    assert_eq!(a.platform_stop(id, st_e, 0, k1_e as u32), 0, "{}", a.issues());
    assert!(!a.line_broken(id), "line should run around the unjoined slot via automatic crossovers");
    let has_auto = a.w.net.line_path(id).iter().any(|&p| a.w.net.is_auto_turnback(crate::track::net::path_edge(p)));
    assert!(has_auto, "expected automatic crossover around M");

    let fs = faults(&a, &[id], &[u32::MAX]);
    assert_eq!(fs.len(), 1, "{fs:?}");
    assert_eq!((fs[0].line, fs[0].reason, fs[0].from, fs[0].to), (id, 4, st_w, st_e));
    assert!(near(fs[0].a, [p_t1[0], p_t1[1]], 2.0) && near(fs[0].b, [p_t1[0], p_t1[1]], 2.0), "{:?} vs {p_t1:?}", fs[0]);
}

#[test]
fn joined_gap_clears_mark_and_keeps_crossover() {
    use crate::track::wasm::test_util::edge_at;

    let mut a = api();
    // Two double pieces with a 30 m gap between x = 2000 and x = 2030.
    route(&mut a, 0.0, 0.0, 2000.0, 0.0);
    route(&mut a, 2030.0, 0.0, 4000.0, 0.0);
    // Join only track 0 (north, y = +2) across the gap; track 1 (south, y = -2) stays open.
    let e_left = edge_at(&a, 1000.0);
    let e_right = edge_at(&a, 3000.0);
    assert_eq!(a.set_tracks_way(&[e_left, e_left, e_right, e_right], &[0, 1, 0, 1], &[3; 4]), 0, "{}", a.issues());
    let n_left = node_near(&a, 2000.0, 0.0);
    let n_right = node_near(&a, 2030.0, 0.0);
    let k0_l = a.w.net.edge_recs[e_left as usize].recs()[0].key;
    let k0_r = a.w.net.edge_recs[e_right as usize].recs()[0].key;
    let p0_l = a.w.net.rail(e_left, k0_l).point(a.w.net.edge_len[e_left as usize]);
    let p0_r = a.w.net.rail(e_right, k0_r).point(0.0);
    let k1_l = a.w.net.edge_recs[e_left as usize].recs()[1].key;
    let k1_r = a.w.net.edge_recs[e_right as usize].recs()[1].key;
    let p1_l = a.w.net.rail(e_left, k1_l).point(a.w.net.edge_len[e_left as usize]);
    let p1_r = a.w.net.rail(e_right, k1_r).point(0.0);
    a.set_route_join(&[p0_l[0], p0_l[1], p0_r[0], p0_r[1]]);
    assert_eq!(a.add_route(&ends(at_node(&a, n_left), at_node(&a, n_right)), &[], 1, false), 0, "{}", a.issues());

    let sw = station(&mut a, 500.0, 0.0, "W");
    let se = station(&mut a, 3500.0, 0.0, "E");
    let k1_w = a.w.net.edge_recs[edge_at(&a, 1200.0) as usize].recs()[1].key;
    let k1_e = a.w.net.edge_recs[edge_at(&a, 2800.0) as usize].recs()[1].key;
    let id = a.new_line_id();
    assert_eq!(a.set_line_with_trains(id, &[], 6, 4, 2, 0, 0, "L".into()), 0, "{}", a.issues());
    assert_eq!(a.platform_stop(id, sw, 1, k1_w as u32), 0, "{}", a.issues());
    assert_eq!(a.platform_stop(id, se, 0, k1_e as u32), 0, "{}", a.issues());
    assert!(!a.line_broken(id), "line should run via automatic crossovers across the single-track bridge");

    let fs = faults(&a, &[id], &[u32::MAX]);
    assert_eq!(fs.len(), 1, "{fs:?}");
    assert_eq!(fs[0].reason, 4, "{:?}", fs[0]);
    assert!((fs[0].metres - 30.0 / a.w.net.k_at(0.0)).abs() < 3.0, "{:?}", fs[0]);
    let auto_xos: Vec<u32> = (0..a.w.net.edge_count() as u32).filter(|&e| a.w.net.is_auto_turnback(e)).collect();
    assert!(!auto_xos.is_empty(), "expected automatic crossovers");

    // Now join track 1 (south, y = -2) across the 30 m gap.
    a.set_route_join(&[p1_l[0], p1_l[1], p1_r[0], p1_r[1]]);
    assert_eq!(a.add_route(&ends(at_node(&a, n_left), at_node(&a, n_right)), &[], 1, false), 0, "{}", a.issues());

    let fs_after = faults(&a, &[id], &[u32::MAX]);
    assert!(fs_after.is_empty(), "joining the gap must clear the mark: {fs_after:?}");
    assert!(auto_xos.iter().any(|&xo| a.w.net.is_auto_turnback(xo)), "goal-keeping: automatic crossovers stay after join");
}

#[test]
fn end_turnback_gets_no_mark() {
    let (a, _, _) = crate::track::wasm::crossovers::turns::turns_tests::double_line(true, 0);
    assert!(!a.line_broken(0));
    let back = a.w.net.back_path(0).unwrap_or_default();
    let has_auto = a.w.net.line_path(0).iter().chain(back.iter()).any(|&p| a.w.net.is_auto_turnback(crate::track::net::path_edge(p)));
    assert!(has_auto, "fixture must actually cross an automatic turnback crossover");
    let fs = faults(&a, &[0], &[u32::MAX]);
    assert!(fs.is_empty(), "ordinary end turnback must get no mark: {fs:?}");
}

#[test]
fn small_network_ahead_mark_when_in_box_none() {
    let mut a = api();
    // Short network spanning <= 2 grid cells (1 km each) so the ~200 m search box straddling y = 0 and x = 1000
    // covers 4 cells > grid.cells.len(), making `grid.in_box` return None.
    assert_eq!(a.add_route(&ends(free(100.0, 0.0), free(950.0, 0.0)), &[], 1, false), 0, "{}", a.issues());
    let main = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e)).unwrap();
    assert_eq!(a.add_route(&ends([2.0, main as f64, 650.0, 0.0, 0.0], free(350.0, 250.0)), &[], 1, false), 0, "{}", a.issues());
    let sa = station(&mut a, 250.0, 0.0, "A");
    let sb = station(&mut a, 450.0, 166.0, "B");
    let id = line(&mut a, &[sa, sb]);
    assert!(!a.line_broken(id));
    assert!(!a.w.net.path_reversals(a.w.net.line_path(id)).is_empty(), "expected a reversal at the stub end");

    // Add a piece 30 m ahead at (980, 0)..(1150, 0): still only 2 cells ((0,0) and (1,0)).
    assert_eq!(a.add_route(&ends(free(980.0, 0.0), free(1150.0, 0.0)), &[], 1, false), 0, "{}", a.issues());
    let k = a.w.net.k_at(0.0);
    let r = 100.0 * k;
    assert!(a.w.net.grid.in_box([950.0 - r, -r, 950.0 + r, r]).is_none(), "precondition: in_box must return None on tiny grid");

    let fs = faults(&a, &[id], &[u32::MAX]);
    assert_eq!(fs.len(), 1, "{fs:?}");
    assert_eq!((fs[0].line, fs[0].reason, fs[0].from, fs[0].to), (id, 5, sa, sb));
    assert!(near(fs[0].a, [950.0, 0.0], 2.0) && near(fs[0].b, [980.0, 0.0], 2.0), "{:?}", fs[0]);
}

#[test]
fn reversal_past_branch_marks_ahead_gap_only() {
    let mut a = api();
    // Main single 0..2600, branch off at x = 2000 back toward (1000, 800): train from A(500, 0) to B(1000, 800)
    // must run into the stub 2000..2600, reverse at 2600, and take the branch.
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(2600.0, 0.0)), &[], 1, false), 0, "{}", a.issues());
    let main = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e)).unwrap();
    assert_eq!(a.add_route(&ends([2.0, main as f64, 2000.0, 0.0, 0.0], free(1000.0, 800.0)), &[], 1, false), 0, "{}", a.issues());
    let sa = station(&mut a, 500.0, 0.0, "A");
    let sb = station(&mut a, 1200.0, 640.0, "B");
    let id = line(&mut a, &[sa, sb]);
    assert!(!a.line_broken(id));
    assert!(!a.w.net.path_reversals(a.w.net.line_path(id)).is_empty(), "expected a reversal at the stub end");

    // With no track ahead of the stub end: no mark.
    assert!(faults(&a, &[id], &[u32::MAX]).is_empty(), "no piece ahead must get no mark");

    // Add a piece lined up 30 m beyond the stub end at (2630, 0).
    assert_eq!(a.add_route(&ends(free(2630.0, 0.0), free(3600.0, 0.0)), &[], 1, false), 0, "{}", a.issues());
    let fs = faults(&a, &[id], &[u32::MAX]);
    assert_eq!(fs.len(), 1, "{fs:?}");
    assert_eq!((fs[0].line, fs[0].reason, fs[0].from, fs[0].to), (id, 5, sa, sb));
    assert!(near(fs[0].a, [2600.0, 0.0], 2.0) && near(fs[0].b, [2630.0, 0.0], 2.0), "{:?}", fs[0]);
    assert!((fs[0].metres - 30.0 / a.w.net.k_at(0.0)).abs() < 3.0, "{:?}", fs[0]);
}

#[test]
fn t8418_late_hop_names_its_stations() {
    use crate::track::tests::{node, single, station};

    let mut a = api();
    let [west, mid, east] = [0.0, 1000.0, 2000.0].map(|x| node(&mut a.w, x, 0.0, 0));
    let short = single(&mut a.w, west, mid, &[], 0).unwrap();
    single(&mut a.w, mid, east, &[], 0).unwrap();
    let bends = [(6000.0, 0.0), (6000.0, 240000.0), (-4000.0, 240000.0), (-4000.0, 0.0)];
    single(&mut a.w, east, west, &bends, 0).unwrap();
    station(&mut a.w, west, 200);
    station(&mut a.w, east, 200);
    let id = line(&mut a, &[west, east]);
    let lines = [id, line(&mut a, &[west, east]), line(&mut a, &[west, east])];
    let out = a.w.net.line_path(id).to_vec();
    assert!(!out.is_empty());
    assert_eq!(a.set_edges_oneway(&[short], &[1]), 0, "{}", a.issues());
    assert!(a.line_broken(id));
    let check = |a: &TrackApi| {
        let rows = faults(a, &[id], &[u32::MAX]);
        assert_eq!(rows.len(), 1, "{rows:?}");
        let f = &rows[0];
        assert_eq!((f.reason, f.from, f.to, f.metres), (7, east, west, 0.0));
        assert!(near(f.a, [2000.0, 0.0], 0.1) && near(f.b, [0.0, 0.0], 0.1), "{f:?}");
    };
    check(&a);

    // Losing the stored path leaves no inferred turn. Even the last line must get its own search.
    let mut left = 1;
    let rows = a.route_faults_with_budget(&lines, &[u32::MAX; 3], &mut left);
    assert_eq!(left, 1);
    assert_eq!(rows.len(), 9 * lines.len());
    for (row, line) in rows.chunks_exact(9).zip(lines) {
        assert_eq!(&row[..4], &[line as f64, 7.0, east as f64, west as f64]);
    }

    // With just the outward path stored, line_gap points to a turn at East.
    a.allow_invariant_breaks();
    let net = &mut a.w.net;
    net.line_path[id as usize] = net.paths.replace(net.line_path[id as usize], &out);
    net.line_back[id as usize] = None;
    check(&a);

    use crate::track::net::Network;
    use crate::track::wasm::{mend::mend_tests::old_line, test_util::{draw_xo, scenes}};

    let scenes::Straight { mut a, stations } = scenes::straight(2, 4000.0, &[(800.0, "W"), (2000.0, "M"), (3200.0, "E")]);
    a.set_auto_crossovers(false);
    draw_xo(&mut a, 2800.0, 2.0, 2920.0, -2.0);
    old_line(&mut a, 0, &stations);
    let (west, east) = (stations[0], stations[2]);
    assert!(!a.w.net.line_path(0).is_empty() && a.w.net.back_path(0).is_none());
    for ask in [usize::MAX, 1] {
        let was = Network::set_proof_at(ask);
        let rows = faults(&a, &[0], &[u32::MAX]);
        Network::set_proof_at(was);
        assert_eq!(rows.len(), 1, "{rows:?}");
        assert_eq!((rows[0].reason, rows[0].from, rows[0].to), (3, west, west), "ask {ask}");
    }

    // The first search hits the limit. The next has no budget to start. Both keep the stored end.
    let mut left = 1;
    let rows = a.route_faults_with_budget(&[0, 0], &[u32::MAX; 2], &mut left);
    assert_eq!(left, 0);
    assert_eq!(rows.len(), 18);
    for row in rows.chunks_exact(9) {
        assert_eq!(&row[1..4], &[3.0, east as f64, east as f64]);
    }
}

#[test]
#[ignore]
fn t8418_polska_line_29_labels() {
    use crate::track::params::CYCLE_SETTLE_MAX;
    use crate::track::wasm::mend::mend_tests::load_real;

    let path = std::env::var("T6179_SAVE").expect("pass Polska day 15922 with --save");
    std::thread::Builder::new().stack_size(256 << 20).spawn(move || {
        let mut a = load_real(&path).unwrap();
        while a.settle_owed_step() {}
        a.settle_owed();
        let mut left = CYCLE_SETTLE_MAX;
        let row = a.route_faults_with_budget(&[29], &[u32::MAX], &mut left);
        eprintln!("line 29: {} reach labels, row {row:?}", CYCLE_SETTLE_MAX - left);
        assert_eq!(row[1], 7.0);
    }).unwrap().join().unwrap();
}

#[test]
fn t7199_deleted_end_crossover_names_turn_back() {
    use crate::track::wasm::test_util::{draw_xo, scenes};

    let scenes::Straight { mut a, stations } = scenes::straight(2, 4000.0, &[(800.0, "W"), (2000.0, "M"), (3200.0, "E")]);
    a.set_auto_crossovers(false);
    draw_xo(&mut a, 1080.0, 2.0, 1200.0, -2.0);
    draw_xo(&mut a, 2800.0, 2.0, 2920.0, -2.0);
    let [sw, sm, se] = [stations[0], stations[1], stations[2]];
    let id = line(&mut a, &[sw, sm, se]);
    assert!(!a.line_broken(id));

    let xo_e = (0..a.w.net.edge_count() as u32)
        .find(|&e| a.w.net.edge_ok(e) && a.w.net.edge_tracks[e as usize] == 1 && a.w.net.project(e, 2860.0, 0.0).1 < 10.0)
        .expect("E's crossover");
    assert_eq!(a.delete_edge(xo_e), 0, "{}", a.issues());
    assert!(a.line_broken(id), "deleting E's crossover must break the line");
    assert!(a.w.net.line_path(id).is_empty(), "broken line stores no path");

    let fs = faults(&a, &[id], &[u32::MAX]);
    assert_eq!(fs.len(), 1, "{fs:?}");
    assert_eq!((fs[0].line, fs[0].reason, fs[0].from, fs[0].to), (id, 3, se, se));
    assert_eq!(fs[0].metres, 0.0);
    assert!(near(fs[0].a, [3200.0, 0.0], 10.0) && near(fs[0].b, [3200.0, 0.0], 10.0), "{:?}", fs[0]);
}

#[test]
fn t7199_other_track_of_a_double_names_the_hop() {
    // The 15 m of track past each platform holds no crossover for trains to change tracks at.
    let mut a = api();
    route(&mut a, 685.0, 0.0, 3315.0, 0.0);
    a.set_auto_crossovers(false);
    let [sw, se] = [station(&mut a, 800.0, 0.0, "W"), station(&mut a, 3200.0, 0.0, "E")];
    let id = a.new_line_id();
    assert_eq!(a.set_line_with_trains(id, &[], 6, 4, 2, 0, 0, "L".into()), 0, "{}", a.issues());
    assert_eq!(a.set_line_exact(id, true), 0, "{}", a.issues());

    let plats = |a: &TrackApi, st: u32| -> Vec<(u32, u32)> {
        a.line_platforms(id)
            .chunks_exact(7)
            .filter(|r| r[0] as u32 == st)
            .map(|r| (r[1] as u32, r[4] as u32))
            .collect()
    };
    let (w_side, w_place) = plats(&a, sw)[0];
    let (e_side, e_place) = plats(&a, se).into_iter().find(|&(s, p)| (s, p) != (w_side, w_place)).expect("other track platform at E");
    assert_eq!(a.platform_stop(id, sw, w_side, w_place), 0, "{}", a.issues());
    assert_eq!(a.put_stop_by(id, place_of(&a, id, 0, 0), false, se, e_side, e_place), 0, "{}", a.issues());
    assert!(a.line_broken(id), "stops on opposite tracks with no crossover must break the line");

    let fs = faults(&a, &[id], &[u32::MAX]);
    assert_eq!(fs.len(), 1, "{fs:?}");
    assert_eq!((fs[0].line, fs[0].reason, fs[0].from, fs[0].to), (id, 6, sw, se));
    assert_eq!(fs[0].metres, 0.0);
    assert!(near(fs[0].a, [800.0, 0.0], 10.0) && near(fs[0].b, [3200.0, 0.0], 10.0), "{:?}", fs[0]);

    use crate::track::wasm::test_util::scenes;
    let scenes::Straight { a, stations } = scenes::straight(2, 6000.0, &[(1000.0, "A"), (5000.0, "B")]);
    let net = &a.w.net;
    for (from, to) in [(stations[0], stations[1]), (stations[1], stations[0])] {
        let (m, way) = net.least_hop_m(from, to, false, crate::track::net::View::of_built(false).with_pick(TrainType::Train), 5000.0).unwrap();
        assert!((m - 4000.0).abs() < 1.0, "{m}");
        assert!(way.iter().all(|&p| net.track_of(p).is_some()));
        assert_eq!(net.path_nodes(way[0]).0, from);
        assert_eq!(net.path_nodes(*way.last().unwrap()).1, to);
    }

    let (mut a, w, b, joint) = detour_trunk();
    let net = &a.w.net;
    let direct = net.node_ports[joint as usize].ends().iter().map(|&port| port >> 1)
        .find(|&e| net.edge_tracks[e as usize] == 1).unwrap();
    let outward = if net.edge_a[direct as usize] == joint { 1 } else { 2 };
    // Only W to B has a shorter way. The direct branch runs against B to W.
    assert_eq!(a.set_edges_oneway(&[direct], &[outward]), 0, "{}", a.issues());
    let id = line(&mut a, &[w, b]);
    let row = a.line_detours(id);
    assert_eq!(&row[..2], &[w as f64, b as f64]);
    assert_eq!(row.len(), 7 + 2 * row[6] as usize);
    let net = &a.w.net;
    let real: f64 = net.line_path(id).iter().map(|&p| net.entry_len(p)).sum();
    assert_eq!(row[2], real);
    assert!((row[3] - 4416.0).abs() < 1.0, "{}", row[3]);
    assert_eq!((row[4], row[5]), net.frame().to_lonlat(net.node_x[joint as usize], net.node_y[joint as usize]));
    let arc = test_util::scenes::piece_near(&a, 2500.0, 2200.0);
    assert_eq!(a.put_via(id, arc, 0, 0.5, None, Some(place_of(&a, id, 0, 0)), false), 0, "{}", a.issues());
    assert!(a.line_detours(id).is_empty());
    let net = &a.w.net;
    assert!(net.least_hop_m(w, w, false, crate::track::net::View::Planned.with_pick(TrainType::Train), real).is_none());
    let mut line = crate::track::net::Circuit::new([[b, w, b, w].map(crate::track::runs::RunStop::auto).to_vec(), vec![]]);
    line.insert_via(0, 1, 0, net.line_vias(id)[0].spot);
    let stops = [b, w, b, w];
    let vias = net.cycle_vias(&stops, &line, 0);
    let hops = crate::track::net::detour::active_hops(&[false, true, true, true], &vias).collect::<Vec<_>>();
    assert_eq!(hops, [(2, 3, None)]);
}

// Joints where opposite directions meet (T-7736), with automatic crossovers off. Ways run west to east and are listed from
// the north.
const E: u8 = crate::track::compile::WAY_AB;
const W: u8 = crate::track::compile::WAY_BA;
const BOTH: u8 = E | W;

/// A broken line and its stops.
type Shape = (TrackApi, u32, Vec<u32>);

/// Track along y = 0 west to east, from x = 0: each piece's far end and its ways.
fn tracks(pieces: &[(f64, &[u8])]) -> TrackApi {
    use crate::track::wasm::test_util::{auto_off, scenes};

    let scenes::Straight { mut a, .. } = scenes::straight(pieces[0].1.len() as u8, pieces[0].0, &[]);
    auto_off(&mut a);
    let ways = pieces[0].1;
    let e = scenes::piece_near(&a, 10.0, 0.0);
    if a.w.net.slot_ways(e) != ways {
        let slots: Vec<u8> = (0..ways.len() as u8).collect();
        assert_eq!(a.set_tracks_way(&vec![e; ways.len()], &slots, ways), 0, "{}", a.issues());
    }
    for i in 1..pieces.len() {
        lay(&mut a, [pieces[i - 1].0, 0.0], [pieces[i].0, 0.0], pieces[i].1);
    }
    a
}

/// A piece drawn on from the track that ends at `from`, with its ways set.
fn lay(a: &mut TrackApi, from: [f64; 2], to: [f64; 2], ways: &[u8]) {
    let start = at_node(a, node_near(a, from[0], from[1]));
    a.set_route_ways(ways);
    assert_eq!(a.add_route(&ends(start, free(to[0], to[1])), &[], ways.len() as u8, false), 0, "{}", a.issues());
    a.set_route_ways(&[]);
}

/// Crossovers for trains to turn at, just east of a stop at `west` and just west of one at `east`: their singles.
fn end_xos(a: &mut TrackApi, west: f64, east: f64) -> [u32; 2] {
    use crate::track::wasm::test_util::draw_xo;

    [draw_xo(a, west + 280.0, 2.0, west + 400.0, -2.0), draw_xo(a, east - 400.0, 2.0, east - 280.0, -2.0)]
}

/// An island between the middle two tracks of `count`, or across them all.
fn island(a: &mut TrackApi, x: f64, count: u8, name: &str) -> u32 {
    use crate::track::wasm::test_util::scenes;

    let e = scenes::piece_near(a, x, 0.0);
    assert_eq!(a.add_station_as(3, e, x, 0.0, 120, name.into(), scenes::TEMPLATE_ISLAND, count, x, 0.0), 0, "{name}: {}", a.issues());
    a.last_stations()[0]
}

/// Track from x = 0 to 3000 and from 4000 to 7000, with a crossover to turn at just east of a stop at 1000.
fn apart(west: &[u8], east: &[u8]) -> TrackApi {
    let mut a = tracks(&[(3000.0, west)]);
    a.set_route_ways(east);
    assert_eq!(a.add_route(&ends(free(4000.0, 0.0), free(7000.0, 0.0)), &[], east.len() as u8, false), 0, "{}", a.issues());
    a.set_route_ways(&[]);
    crate::track::wasm::test_util::draw_xo(&mut a, 1280.0, 2.0, 1400.0, -2.0);
    a
}

/// A line over the hole of `apart`, which is then filled. Each stop goes in without a route: on joined track one a
/// crossover would mend is refused.
fn filled(mut a: TrackApi, stops: Vec<u32>, ways: &[u8]) -> Shape {
    let id = line(&mut a, &stops[..1]);
    for &s in &stops[1..] {
        assert_eq!(a.add_stop(id, s), 0, "{}", a.issues());
    }
    let e = ends(at_node(&a, node_near(&a, 3000.0, 0.0)), at_node(&a, node_near(&a, 4000.0, 0.0)));
    a.set_route_ways(ways);
    assert_eq!(a.add_route(&e, &[], ways.len() as u8, false), 0, "{}", a.issues());
    a.set_route_ways(&[]);
    (a, id, stops)
}

fn two_up_two_down() -> Shape {
    let mut a = apart(&[W, W, E, E], &[W, E, W, E]);
    let stops = vec![island(&mut a, 1000.0, 2, "W"), island(&mut a, 6000.0, 2, "E")];
    filled(a, stops, &[W, W, E, E])
}

fn in_but_not_back() -> Shape {
    // Trains turning back run against the arrows to the crossover (R73), unless a station comes first.
    let ways = [W, W, W, E, E, E];
    let mut a = apart(&ways, &[BOTH; 6]);
    let stops = vec![island(&mut a, 1000.0, 6, "W"), island(&mut a, 2200.0, 6, "M"), island(&mut a, 6000.0, 6, "E")];
    filled(a, stops, &ways)
}

fn joint_at_a_station() -> Shape {
    let mut a = apart(&[W, E], &[E, W]);
    let n = node_near(&a, 3000.0, 0.0);
    let sm = crate::track::wasm::test_util::tool_station(&mut a, n, 120, "M");
    let stops = vec![station(&mut a, 1000.0, 0.0, "W"), sm, station(&mut a, 6000.0, 0.0, "E")];
    filled(a, stops, &[E, W])
}

fn one_joint_or_two() -> Shape {
    let mut a = tracks(&[(2000.0, &[BOTH])]);
    let north = [[2000.0, 0.0], [3000.0, 400.0], [4000.0, 600.0], [5000.0, 400.0], [6000.0, 0.0]];
    for (leg, way) in north.windows(2).zip([E, W, E]) {
        lay(&mut a, leg[0], leg[1], &[way]);
    }
    let join = |a: &mut TrackApi, from: [f64; 2], to: [f64; 2], way: u8| {
        let e = ends(at_node(a, node_near(a, from[0], from[1])), at_node(a, node_near(a, to[0], to[1])));
        a.set_route_ways(&[way]);
        assert_eq!(a.add_route(&e, &[], 1, false), 0, "{}", a.issues());
        a.set_route_ways(&[]);
    };
    assert_eq!(a.add_route(&ends(free(6000.0, 0.0), free(8000.0, 0.0)), &[], 1, false), 0, "{}", a.issues());
    join(&mut a, north[3], north[4], W);
    lay(&mut a, [2000.0, 0.0], [4000.0, -800.0], &[E]);
    join(&mut a, [4000.0, -800.0], [6000.0, 0.0], W);
    // The straight way, two-way, carries the line until it is deleted.
    join(&mut a, [2000.0, 0.0], [6000.0, 0.0], BOTH);
    let [sw, se] = [station(&mut a, 1000.0, 0.0, "W"), station(&mut a, 7000.0, 0.0, "E")];
    let id = line(&mut a, &[sw, se]);
    assert!(!a.line_broken(id));
    let straight = piece(&a, node_near(&a, 2000.0, 0.0), node_near(&a, 6000.0, 0.0));
    assert_eq!(a.delete_edge(straight), 0, "{}", a.issues());
    (a, id, vec![sw, se])
}

fn both_branches_turned() -> Shape {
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
        assert_eq!(a.set_edges_oneway(&[e], &[dir]), 0, "{}", a.issues());
    }
    (a, id, vec![sa, sb])
}

fn joint_past_the_stops() -> Shape {
    let mut a = tracks(&[(2000.0, &[W, W, E, E])]);
    for (y, way) in [(1.0, W), (-1.0, E)] {
        a.set_route_join(&[2000.0, 4.0 * y, f64::NAN, f64::NAN]);
        lay(&mut a, [2000.0, 0.0], [5000.0, 300.0 * y], &[way; 2]);
    }
    lay(&mut a, [5000.0, -300.0], [7000.0, -500.0], &[W; 2]);
    let [sw, se] = [station(&mut a, 3500.0, 150.0, "N"), station(&mut a, 4000.0, -200.0, "S")];
    let id = line(&mut a, &[sw, se]);
    (a, id, vec![sw, se])
}

fn stops_on_two_tracks() -> Shape {
    past_a_junction(true)
}

/// A two-way single opening into a double, the last stop on the track trains don't come in on. They run against its arrow to
/// turn there, unless a station comes first (`between`).
fn past_a_junction(between: bool) -> Shape {
    // The 15 m past the last platform holds no crossover, nor does the 15 m between it and M's.
    let mut a = tracks(&[(2000.0, &[BOTH]), (5115.0, &[W, E])]);
    if between {
        station(&mut a, 4785.0, 0.0, "M");
    }
    let [sw, se] = [station(&mut a, 1000.0, 0.0, "W"), station(&mut a, 5000.0, 0.0, "E")];
    let id = line(&mut a, &[]);
    assert_eq!(a.set_line_exact(id, true), 0, "{}", a.issues());
    let plats = |a: &TrackApi, st: u32| -> Vec<(u32, u32)> {
        a.line_platforms(id).chunks_exact(7).filter(|r| r[0] as u32 == st).map(|r| (r[1] as u32, r[4] as u32)).collect()
    };
    let east = crate::track::wasm::test_util::edge_at(&a, 5000.0);
    let north = a.w.net.edge_recs[east as usize].recs()[0].key as u32;
    let (w_side, w_place) = plats(&a, sw)[0];
    let (e_side, e_place) = plats(&a, se).into_iter().find(|&p| p == (1, north)).expect("a platform on the north track");
    assert_eq!(a.platform_stop(id, sw, w_side, w_place), 0, "{}", a.issues());
    assert_eq!(a.put_stop_by(id, place_of(&a, id, 0, 0), false, se, e_side, e_place), 0, "{}", a.issues());
    (a, id, vec![sw, se])
}

/// The same junction with a crossover partway, and none at the last stop.
fn no_crossover_at_the_end() -> Shape {
    use crate::track::wasm::test_util::draw_xo;

    let mut a = tracks(&[(2000.0, &[BOTH]), (6000.0, &[W, E])]);
    draw_xo(&mut a, 3000.0, 2.0, 3120.0, -2.0);
    let xo_e = draw_xo(&mut a, 4600.0, 2.0, 4720.0, -2.0);
    // (M keeps trains turning at E from running back to the first crossover)
    let [sw, sm, se] = [(1000.0, "W"), (3800.0, "M"), (5000.0, "E")].map(|(x, name)| station(&mut a, x, 0.0, name));
    let id = line(&mut a, &[sw, sm, se]);
    assert!(!a.line_broken(id));
    assert_eq!(a.delete_edge(xo_e), 0, "{}", a.issues());
    (a, id, vec![sw, sm, se])
}

/// Constructed double track in `lengths` of 1000 m with 70 m missing between them: stops A and B on the first, one on each other.
fn gapped(lengths: usize) -> (TrackApi, Vec<u32>) {
    let mut a = api();
    let mut at = vec![(150.0, "A"), (800.0, "B")];
    for i in 0..lengths {
        let x = 1070.0 * i as f64;
        route(&mut a, x, 0.0, x + 1000.0, 0.0);
        if i > 0 {
            at.push((x + 630.0, ["C", "D"][i - 1]));
        }
    }
    let stops = at.into_iter().map(|(x, name)| station(&mut a, x, 0.0, name)).collect();
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    (a, stops)
}

/// A line over `gapped` track, each stop added in turn: the ones past a gap leave it broken.
fn gapped_line(a: &mut TrackApi, stops: &[u32]) -> u32 {
    let id = line(a, &stops[..1]);
    for &s in &stops[1..] {
        assert_eq!(a.add_stop(id, s), 0, "{}", a.issues());
    }
    assert!(a.line_broken(id));
    id
}

fn draw_missing(a: &mut TrackApi, gap: usize) {
    let x = 1070.0 * gap as f64;
    let e = ends(at_node(a, node_near(a, x + 1000.0, 0.0)), at_node(a, node_near(a, x + 1070.0, 0.0)));
    assert_eq!(a.add_route(&e, &[], 2, false), 0, "{}", a.issues());
}

/// Its automatic crossovers, and how many of them are blueprint.
fn auto_xos(a: &TrackApi) -> [usize; 2] {
    let xos: Vec<u32> = (0..a.w.net.edge_count() as u32).filter(|&e| a.w.net.edge_ok(e) && a.w.net.is_auto_turnback(e)).collect();
    [xos.len(), xos.iter().filter(|&&e| !a.w.net.edge_built[e as usize]).count()]
}

/// Each row: the hop named (which stops) and the ring's place, or none for the hop's own stops.
#[test]
fn t7736_the_joint_that_stops_a_line_is_marked() {
    type Row = (&'static str, fn() -> Shape, u32, [usize; 2], Option<[f64; 2]>);
    let rows: [Row; 8] = [
        ("two up two down meet up down up down", two_up_two_down, 2, [0, 1], Some([4000.0, 0.0])),
        ("one-way tracks meet two-way ones, found on the way back", in_but_not_back, 2, [2, 1], Some([4000.0, 0.0])),
        ("joint at a station", joint_at_a_station, 2, [1, 2], Some([3000.0, 0.0])),
        ("two joints on one way, one on the other", one_joint_or_two, 2, [0, 1], Some([4000.0, -800.0])),
        ("both branches turned: where they begin", both_branches_turned, 2, [0, 1], Some([2000.0, 0.0])),
        ("joint past the last stop is not the cause", joint_past_the_stops, 6, [0, 1], None),
        ("healthy junction, stops on two tracks", stops_on_two_tracks, 6, [0, 1], None),
        ("healthy junction, no crossover at the end", no_crossover_at_the_end, 3, [2, 2], None),
    ];
    let mut wrong = String::new();
    for (name, shape, reason, hop, at) in rows {
        let (a, id, stops) = shape();
        if !a.line_broken(id) {
            wrong += &format!("{name}: the line runs\n");
            continue;
        }
        let net = &a.w.net;
        let hop = hop.map(|i| stops[i]);
        let want = at.map_or(hop.map(|n| [net.node_x[n as usize], net.node_y[n as usize]]), |p| [p; 2]);
        let fs = faults(&a, &[id], &[u32::MAX]);
        let ok = matches!(&fs[..], [f] if (f.line, f.reason, [f.from, f.to]) == (id, reason, hop) && near(f.a, want[0], 15.0) && near(f.b, want[1], 15.0));
        if !ok {
            wrong += &format!("{name}: want reason {reason} on {hop:?} at {want:?}, got {fs:?}\n");
        }
    }
    assert!(wrong.is_empty(), "{wrong}");
    let (a, id, stops) = past_a_junction(false);
    let end = *a.w.net.line_runs(id)[0].last().unwrap();
    assert!(!a.line_broken(id) && (end.node, end.side) == (stops[1], 0), "the last stop, clicked for trains from the east, is turned round: {end:?}");

    let (mut a, w, b, joint) = detour_trunk();
    let id = line(&mut a, &[w, b]);
    let net = &a.w.net;
    let view = crate::track::net::View::Planned.with_pick(TrainType::Train);
    let (_, out) = net.least_hop_m(w, b, false, view, f64::INFINITY).unwrap();
    let (_, back) = net.least_hop_m(b, w, false, view, f64::INFINITY).unwrap();
    let arrival = Some(*net.back_path(id).unwrap().last().unwrap());
    assert_eq!(detour::detour_place(net, view, arrival, net.line_path(id), &[]), None);
    assert_eq!(detour::detour_place(net, view, arrival, &out, &[]), Some(joint));
    assert_eq!(detour::detour_place(net, view, arrival, &out, &back), None);
    assert_eq!(detour::detour_place(net, view, arrival, &[out.as_slice(), back.as_slice()].concat(), &[]), None);

    // Only the second track joins the direct branch. A switch to it cannot help until it is built.
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let net = &mut a.w.net;
    let host = out.iter().copied().find(|&p| net.path_nodes(p).1 == joint).unwrap();
    let e = crate::track::net::path_edge(host) as usize;
    net.edge_recs[e].recs_mut()[1].planned = true;
    assert!(net.edge_built[e] && net.edge_planned(e as u32));
    assert_eq!(detour::detour_place(net, view, arrival, &out, &[]), Some(joint));
    assert_eq!(detour::detour_place(net, crate::track::net::View::AsBuilt.with_pick(TrainType::Train), arrival, &out, &[]), None);

    let test_util::scenes::DoubleRing { mut a, st_a, st_b, st_c, st_d } = test_util::scenes::double_ring();
    let id = line(&mut a, &[st_a, st_b, st_c, st_d, st_a]);
    assert_eq!(a.set_line_one_way(id, true), 0, "{}", a.issues());
    assert!(a.line_detours(id).is_empty());

    // T-7751: drawing the missing track lays the crossover the line needs, one undo for both.
    let bytes = |a: &TrackApi| crate::track::save::encode(&a.w.net);
    let (mut a, stops) = gapped(2);
    let id = gapped_line(&mut a, &stops);
    let before = bytes(&a);
    assert_eq!(auto_xos(&a), [0, 0], "the broken line keeps none");
    draw_missing(&mut a, 0);
    assert!(!a.line_broken(id), "{:?}", faults(&a, &[id], &[u32::MAX]));
    assert_eq!(auto_xos(&a), [2, 2]);
    a.settle_owed();
    let after = bytes(&a);
    assert_eq!(a.undo(), 0);
    assert!(bytes(&a) == before, "one undo takes back the track and the crossover");
    assert_eq!(a.redo(), 0);
    assert!(bytes(&a) == after && !a.line_broken(id), "redo brings both back");
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert!(!a.line_broken(id));
    assert_eq!(auto_xos(&a), [2, 0]);

    // The end crossover deleted as track stays gone when track is drawn on from there, nearby or beside.
    let xo_c = (0..a.w.net.edge_count() as u32)
        .find(|&e| a.w.net.edge_ok(e) && a.w.net.is_auto_turnback(e) && a.crossover_spot(e)[0] > 1070.0)
        .expect("C's crossover");
    assert_eq!(a.delete_edge(xo_c), 0, "{}", a.issues());
    assert!(a.line_broken(id));
    let left = auto_xos(&a);
    let east = at_node(&a, node_near(&a, 2070.0, 0.0));
    assert_eq!(a.add_route(&ends(east, free(2500.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    route(&mut a, 1100.0, 60.0, 2000.0, 60.0);
    let last = crate::track::wasm::test_util::edge_at(&a, 2300.0);
    assert_eq!(a.add_track(&[last], 1), 0, "{}", a.issues());
    assert_eq!(auto_xos(&a), left, "a crossover deleted as track came back");

    // Automatic crossovers off: the track alone goes in.
    let (mut a, stops) = gapped(2);
    let id = gapped_line(&mut a, &stops);
    let had = auto_xos(&a);
    crate::track::wasm::test_util::auto_off(&mut a);
    draw_missing(&mut a, 0);
    assert!(a.line_broken(id));
    assert_eq!(auto_xos(&a), had);

    // One of two gaps filled: the track stays, and the line, still broken, neither gains nor loses a crossover.
    let (mut a, stops) = gapped(3);
    let id = gapped_line(&mut a, &stops);
    let had = auto_xos(&a);
    draw_missing(&mut a, 0);
    assert!(a.line_broken(id));
    assert_eq!(auto_xos(&a), had);
    piece(&a, node_near(&a, 1000.0, 0.0), node_near(&a, 1070.0, 0.0));
    draw_missing(&mut a, 1);
    assert!(!a.line_broken(id));

    // Two lines broken by one gap.
    let (mut a, stops) = gapped(2);
    let ids = [gapped_line(&mut a, &stops), gapped_line(&mut a, &stops[1..])];
    draw_missing(&mut a, 0);
    assert_eq!(ids.map(|id| a.line_broken(id)), [false; 2]);

    // Exact stops, and an end stop on one platform only: the picks stay as they were.
    let (east, west) = ((0, 1), (1, 0));
    for exact in [true, false] {
        let (mut a, stops) = gapped(2);
        let id = if exact {
            // Every platform picked: a stop without a pick is pinned once the line has a route.
            let id = line(&mut a, &[]);
            assert_eq!(a.set_line_exact(id, true), 0, "{}", a.issues());
            assert_eq!(a.platform_stop(id, stops[0], west.0, west.1), 0, "{}", a.issues());
            for (run, stop, (side, place)) in [(0, stops[2], east), (0, stops[1], east), (1, stops[1], west)] {
                assert_eq!(a.put_stop_by(id, place_of(&a, id, run, 0), false, stop, side, place), 0, "{}", a.issues());
            }
            let nodes = a.w.net.line_runs(id).clone().map(|r| r.iter().map(|s| s.node).collect::<Vec<_>>());
            assert_eq!(nodes, [vec![stops[0], stops[1], stops[2]], vec![stops[2], stops[1], stops[0]]]);
            assert!(a.line_visits(id).chunks_exact(7).all(|v| v[6] == 1.0), "{:?}", a.w.net.line_runs(id));
            id
        } else {
            let id = line(&mut a, &[]);
            for (stop, (side, place)) in [(stops[0], west), (stops[2], east)] {
                assert_eq!(a.platform_stop(id, stop, side, place), 0, "{}", a.issues());
            }
            id
        };
        assert!(a.line_broken(id));
        let picks = a.w.net.line_runs(id).clone();
        draw_missing(&mut a, 0);
        assert!(!a.line_broken(id), "exact {exact}: {:?}", faults(&a, &[id], &[u32::MAX]));
        assert_eq!(*a.w.net.line_runs(id), picks, "exact {exact}");
    }
}

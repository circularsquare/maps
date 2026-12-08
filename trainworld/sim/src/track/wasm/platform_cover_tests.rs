use super::super::TrackApi;
use super::super::draw::PLAT_TURNOUT_CLEAR;
use crate::track::params::SPREAD_CLEAR_M;
use crate::track::wasm::test_util::scenes::{TEMPLATE_ISLAND, double_line, piece_near, station_named};
use crate::track::wasm::test_util::{ends, free};

fn on_edge(a: &TrackApi, x: f64, y: f64) -> [f64; 5] {
    [2.0, piece_near(a, x, y) as f64, x, y, 0.0]
}

/// T-5772: a branch drawn from a far piece under a platform extending across a speed-limit joint is moved past the
/// platform's far end (+ `PLAT_TURNOUT_CLEAR`) and accepted.
#[test]
fn t5772_branch_on_far_piece_moves_past_platform() {
    let s = double_line();
    let mut a = s.a;
    assert_eq!(a.add_point(s.main, 1540.0, 0.0), 0, "{}", a.issues());
    assert_eq!(a.set_edges_limit(&[piece_near(&a, 1600.0, 0.0)], 80), 0, "{}", a.issue_kinds());
    // Mid at 1500, 200 m -> 1400..1600, running 60 m onto the far piece past the speed-limit joint at 1540.
    assert_eq!(a.set_station_props(s.mid, 200, "Mid".into()), 0, "{}", a.issue_kinds());
    assert_eq!(
        a.add_route(&ends(on_edge(&a, 1570.0, 0.0), free(2000.0, 500.0)), &[], 2, false),
        0,
        "branch from far piece under Mid's platform should move past 1600 + PLAT_TURNOUT_CLEAR: {}",
        a.issues()
    );
    let turnout_x = (0..a.w.net.node_count() as u32)
        .filter(|&n| a.w.net.node_ok(n) && a.w.net.node_ports[n as usize].n >= 3)
        .map(|n| a.w.net.node_x[n as usize])
        .next()
        .expect("a 3-way turnout node");
    assert!(
        turnout_x >= 1600.0 + PLAT_TURNOUT_CLEAR - 0.1,
        "turnout should sit at 1600 + PLAT_TURNOUT_CLEAR ({}) or beyond, got {turnout_x}",
        1600.0 + PLAT_TURNOUT_CLEAR
    );
    assert_eq!(a.check_invariants_lines(&a.invariant_lines()), "", "rule checks");
}

/// T-5777 (a): a faced station reaching across a speed-limit joint onto the far piece and a faced neighbour on a
/// parallel piece beside far form one spread cluster.
#[test]
fn t5777_faced_station_across_joint_shares_spread_with_far_neighbour() {
    let s = double_line();
    let mut a = s.a;
    assert_eq!(a.add_point(s.main, 1540.0, 0.0), 0, "{}", a.issues());
    let far = piece_near(&a, 1600.0, 0.0);
    assert_eq!(a.set_edges_limit(&[far], 80), 0, "{}", a.issue_kinds());
    // Mid at 1500, 200 m -> 1400..1600, running 60 m onto `far` past the speed-limit joint at 1540.
    assert_eq!(a.set_station_props(s.mid, 200, "Mid".into()), 0, "{}", a.issue_kinds());
    // Parallel double track south of main at y = -10 (6 m inner gap at Equirect k = 1, within LANE_GAP_M = 8.5 m),
    // also split at 1540 so its far piece stands only beside `far`.
    assert_eq!(a.add_route(&ends(free(1200.0, -10.0), free(2200.0, -10.0)), &[], 2, false), 0, "{}", a.issues());
    let par = piece_near(&a, 1500.0, -10.0);
    assert_eq!(a.add_point(par, 1540.0, -10.0), 0, "{}", a.issues());
    let par_far = piece_near(&a, 1600.0, -10.0);
    assert_eq!(a.set_edges_limit(&[par_far], 80), 0, "{}", a.issue_kinds());
    // Island neighbour on `par_far` at 1580, 60 m -> 1550..1610 (wholly on `par_far`, overlapping Mid's 1540..1600 on `far`).
    assert_eq!(a.add_station_as(3, par_far, 1580.0, -10.0, 60, "Nbr".into(), TEMPLATE_ISLAND, 2, 1580.0, -10.0), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let nbr = station_named(&a, "Nbr");
    let (cluster, _, _) = a.w.net.compute_station_spread_full(nbr, false);
    assert!(cluster.contains(&s.mid), "{cluster:?}");
    assert_eq!(a.check_invariants_lines(&a.invariant_lines()), "", "rule checks");
}

/// T-5777 (b): a faced station's S-curve on the far piece stops short of another station's platform reaching onto that
/// piece across a speed-limit joint (`room_out`).
#[test]
fn t5777_push_on_far_piece_stops_short_of_platform() {
    let s = double_line();
    let mut a = s.a;
    assert_eq!(a.add_point(s.main, 1540.0, 0.0), 0, "{}", a.issues());
    let far = piece_near(&a, 1600.0, 0.0);
    assert_eq!(a.set_edges_limit(&[far], 80), 0, "{}", a.issue_kinds());
    // Mid at 1500, 200 m -> 1400..1600, running 0..60 m onto `far`.
    assert_eq!(a.set_station_props(s.mid, 200, "Mid".into()), 0, "{}", a.issue_kinds());
    // Island station on `far` at x = 1690 (chainage 150 on `far`, span 120..180): full 80 km/h S (~77 m) would reach
    // ~43 m into Mid's 0..60 m stretch, so `room_out` must shorten the westward S to stop at 60 + SPREAD_CLEAR_M.
    assert_eq!(a.add_station_as(3, far, 1690.0, 0.0, 60, "Isl".into(), TEMPLATE_ISLAND, 2, 1690.0, 0.0), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let isl = station_named(&a, "Isl");
    let pushes = a.w.net.station_spread(isl).expect("Isl spread");
    let far_pushes: Vec<_> = pushes.iter().filter(|p| p.piece == far).collect();
    assert!(!far_pushes.is_empty(), "Isl should have pushes on far piece");
    for p in far_pushes {
        assert!(
            p.s[0] - p.l[0] >= 60.0 + SPREAD_CLEAR_M - 0.1,
            "westward S on far piece should stop short of Mid's platform at 60 + SPREAD_CLEAR_M ({}), got s0={} l0={} (end={})",
            60.0 + SPREAD_CLEAR_M,
            p.s[0],
            p.l[0],
            p.s[0] - p.l[0]
        );
        assert!(p.l[0] < p.l[1] - 1.0, "westward S ({}) should be shortened relative to unobstructed eastward S ({})", p.l[0], p.l[1]);
    }
    assert_eq!(a.check_invariants_lines(&a.invariant_lines()), "", "rule checks");
}

/// T-5777 (c): Mid spans the 1540 speed-limit joint while islands sit on both sides of the split parallel track (`par`
/// beside `main` and `par_far` beside `far`); all three form one spread group without conflicting shifts.
#[test]
fn t5777_both_sides_of_split_parallel_share_one_spread_group() {
    let s = double_line();
    let mut a = s.a;
    assert_eq!(a.add_point(s.main, 1540.0, 0.0), 0, "{}", a.issues());
    let far = piece_near(&a, 1600.0, 0.0);
    assert_eq!(a.set_edges_limit(&[far], 80), 0, "{}", a.issue_kinds());
    assert_eq!(a.set_station_props(s.mid, 200, "Mid".into()), 0, "{}", a.issue_kinds());
    assert_eq!(a.add_route(&ends(free(1200.0, -10.0), free(2200.0, -10.0)), &[], 2, false), 0, "{}", a.issues());
    let par = piece_near(&a, 1500.0, -10.0);
    assert_eq!(a.add_point(par, 1540.0, -10.0), 0, "{}", a.issues());
    let par_far = piece_near(&a, 1600.0, -10.0);
    assert_eq!(a.set_edges_limit(&[par_far], 80), 0, "{}", a.issue_kinds());
    let par_near = piece_near(&a, 1450.0, -10.0);
    assert_eq!(a.add_station_as(3, par_near, 1470.0, -10.0, 60, "Oth".into(), TEMPLATE_ISLAND, 2, 1470.0, -10.0), 0, "{}", a.issues());
    assert_eq!(a.add_station_as(3, par_far, 1580.0, -10.0, 60, "Nbr".into(), TEMPLATE_ISLAND, 2, 1580.0, -10.0), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let (oth, nbr) = (station_named(&a, "Oth"), station_named(&a, "Nbr"));
    let main_near = piece_near(&a, 1450.0, 0.0);
    let (cluster, pushes_nbr, _) = a.w.net.compute_station_spread_full(nbr, false);
    assert!(cluster.contains(&s.mid) && cluster.contains(&oth) && cluster.contains(&nbr), "{cluster:?}");
    let pushes_nbr = pushes_nbr.expect("nbr spread");
    // Exactly one push per (piece, key) across all four pieces (main, far, par, par_far).
    for &p in &[main_near, far, par_near, par_far] {
        for r in a.w.net.edge_recs[p as usize].recs() {
            let count = pushes_nbr.iter().filter(|q| q.piece == p && q.key == r.key).count();
            assert_eq!(count, 1, "expected 1 push for piece {p} key {}, got {count}: {pushes_nbr:?}", r.key);
        }
    }
    // Same push list whichever cluster member computes it.
    let pushes_mid = a.w.net.compute_station_spread_full(s.mid, false).1.expect("mid spread");
    let pushes_oth = a.w.net.compute_station_spread_full(oth, false).1.expect("oth spread");
    assert_eq!(pushes_mid, pushes_nbr, "Mid vs Nbr pushes differ");
    assert_eq!(pushes_oth, pushes_nbr, "Oth vs Nbr pushes differ");
    assert_eq!(a.check_invariants_lines(&a.invariant_lines()), "", "rule checks");
}

use super::super::TrackApi;
use super::super::draw::PLAT_TURNOUT_CLEAR;
use crate::track::wasm::test_util::scenes::{double_line, piece_near};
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

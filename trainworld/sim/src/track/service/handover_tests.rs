use super::*;

fn trip(run: u8, dep: f64, ready: f64, hw: f64) -> Trip {
    Trip { line: 0, run, level: 0, dep, draw: dep, end: ready, hw, next: None, var: 0, moved: 0.0, ready }
}

/// T-5535: two trains standing at a 2-platform terminal across a change both take the new pattern's
/// next departures there, first come first; with one place the second leaves service at the change.
#[test]
fn two_trains_waiting_at_terminal_hand_over_in_fifo_order() {
    let (until, hw) = (1000.0, 600.0);
    let era = Era { until, lat: Lattice::NONE, moves: Moves::default(), drawn: vec![(0, 0.0), (0, 300.0)], vars: vec![] };
    let (pre, d0, d1) = (until - 0.5 * hw, until + 0.8 * hw, until + 1.8 * hw);
    let fresh = || vec![trip(0, 0.0, 900.0, hw), trip(0, 300.0, 950.0, hw), trip(1, pre, pre + 3000.0, hw), trip(1, d0, d0 + 3000.0, hw), trip(1, d1, d1 + 3000.0, hw)];
    let mut two = fresh();
    Service::hand_over(&mut two, std::slice::from_ref(&era), false, [2, 2]);
    assert_eq!((two[0].next, two[1].next), (Some(d0), Some(d1)));
    assert_eq!((two[0].end, two[1].end), (d0, d1));
    let mut one = fresh();
    Service::hand_over(&mut one, std::slice::from_ref(&era), false, [1, 1]);
    assert_eq!((one[0].next, one[1].next), (Some(d0), None));
    assert_eq!(one[1].end, until);
}

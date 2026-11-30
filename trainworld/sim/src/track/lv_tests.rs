//! T-4754: heights in fifths of a level. A flat 0.4 is priced 0.6 of ground's and 0.4 of a viaduct's; 0.4 is on the
//! street and 0.6 clears it; both are too low over water, where a whole level up or down is not; a route drawn from 0.4
//! to 0.6 keeps its heights through a save.

use super::cost;
use super::geom::{self, Lv};
use super::params::{TrackKind, LEVEL_H};

fn flat(levels: f64) -> [[f64; 2]; 2] {
    let z = Lv::of_levels(levels).m();
    [[0.0, z], [1000.0, z]]
}

#[test]
fn a_fraction_is_priced_between_its_two_levels() {
    let track = |l: f64| cost::track_cost(1000.0, &flat(l), &[], 2, TrackKind::Regular);
    let station = |l: f64| cost::station_cost(Lv::of_levels(l), 200, 2, false);
    for (l, lo, hi, t) in [(0.4, 0.0, 1.0, 0.4), (-1.4, -2.0, -1.0, 0.6), (2.2, 2.0, 3.0, 0.2)] {
        assert!((track(l) - ((1.0 - t) * track(lo) + t * track(hi))).abs() < 1e-9, "track at {l}");
        assert!((station(l) - ((1.0 - t) * station(lo) + t * station(hi))).abs() < 1e-9, "station at {l}");
    }
    // whole levels are the table's own
    assert_eq!(cost::station_cost(Lv::of(1), 200, 2, false), 90.0);
    assert_eq!(cost::junction_cost(Lv::of(0), false, false), 0.25 * 37.5);
}

#[test]
fn a_fraction_on_the_street_and_over_water() {
    let roads = |l: f64| super::roads::charge(&flat(l), &[[500.0, 1.0]]).0;
    assert_eq!((roads(0.0), roads(0.4), roads(0.6), roads(-0.4), roads(-0.6)), (1.0, 1.0, 0.0, 1.0, 0.0));
    let low = |l: f64| geom::low_over_water(&flat(l), 500.0);
    assert_eq!((low(0.0), low(0.4), low(0.6), low(-0.6), low(1.0), low(1.2), low(-1.0)), (true, true, true, true, false, false, false));
    // a ramp from the ground to level 1 is low over water on its lower half only, as before
    let ramp = [[0.0, 0.0], [100.0, 0.0], [300.0, LEVEL_H], [400.0, LEVEL_H]];
    assert_eq!((geom::low_over_water(&ramp, 150.0), geom::low_over_water(&ramp, 250.0)), (true, false));
}

#[cfg(feature = "track-api")]
#[test]
fn a_route_between_fractions_keeps_them_through_a_save() {
    use super::wasm::TrackApi;
    let mut a = TrackApi::new(-73.985, 40.758, true);
    let p = a.from_lonlat(-73.985, 40.758);
    let ends = [0.0, 0.0, p[0], p[1], 0.4, 0.0, 0.0, p[0] + 1000.0, p[1], 0.6];
    assert_eq!(a.add_route(&ends, &[], 2, false), 0, "{}", a.issue_kinds());
    // `nodes_info`: ten numbers a node, its level fourth
    let levels = |a: &TrackApi| a.nodes_info().chunks(10).map(|c| c[3]).collect::<Vec<f64>>();
    assert_eq!(levels(&a), vec![0.4, 0.6]);
    let bytes = a.save();
    let mut b = TrackApi::new(-73.985, 40.758, true);
    assert!(b.load(&bytes));
    assert_eq!(levels(&b), levels(&a));
    assert_eq!(b.save(), bytes);
}

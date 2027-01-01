//! Riders who need a way home: docs/demand-runtime.md "A way back".

use super::tests::{small, small_everyday};
use super::*;
use crate::demand::everyday::EverydayApi;
use crate::demand::purpose::ERRANDS;
use crate::demand::trip::{NO_ROUTE, NO_WAY_BACK, RAIL_OFFERED, WALK_FURTHER};
use crate::shared::frame::EARTH_R;
use crate::shared::SPAN_NO_BOARD;

/// On line A, 4 km east of the centre.
const LIMITED: usize = 12;

/// The small network with nobody boarding at the stations `limited` either way, and what `way_back` gives for it.
fn network(limited: &[usize]) -> NetIn {
    let (_, xy, n, stops, times, tph, cars) = small();
    let nr = 2 * stops.len();
    let mut span = vec![1.0; PERIODS * nr];
    for i in limited {
        for q in 0..PERIODS {
            (span[q * nr + i], span[q * nr + 17 + 16 - i]) = (SPAN_NO_BOARD, SPAN_NO_BOARD);
        }
    }
    let net = NetIn { span, ..Default::default() };
    let ll: Vec<f64> = xy.iter().map(|&v| (v as f64 / EARTH_R).to_degrees()).collect();
    let way_back = crate::demand::way_back::way_back(&ll, &n, &stops, &times, &tph, &cars, net.clone()).unwrap();
    NetIn { way_back, ..net }
}

fn solved(net: NetIn) -> DemandApi {
    let (mut api, xy, n, stops, times, tph, cars) = small();
    api.set_network(&xy, &n, &stops, &times, &tph, &cars, net).unwrap();
    (0..PERIODS).for_each(|q| assert!(api.solve(q)));
    api
}

fn solved_everyday(net: NetIn) -> EverydayApi {
    let (api, xy, n, stops, times, tph, cars) = small();
    let mut e = small_everyday(&api);
    e.set_network(&xy, &n, &stops, &times, &tph, &cars, net).unwrap();
    (0..PERIODS).for_each(|q| assert!(e.solve(q)));
    e
}

fn sum(v: &[f32]) -> f64 {
    v.iter().map(|&x| x as f64).sum()
}

/// docs/demand-runtime.md "A way back"
#[test]
fn every_commute_counted_as_transit_rides() {
    let net = network(&[LIMITED]);
    assert_eq!(net.way_back.iter().enumerate().filter(|e| *e.1 != 0).map(|e| e.0).collect::<Vec<_>>(), [LIMITED]);
    let before = solved(NetIn { way_back: vec![], ..net.clone() });
    let now = solved(net);
    // (`exits` has the trips no train takes too, so those who ride are the first boardings)
    let riders = |a: &DemandApi, q: usize| sum(&a.board(q)) - sum(&a.transfers_in(q));
    for q in 0..PERIODS {
        let (counted, rode) = (now.summary(q)[2], riders(&now, q));
        assert!(rode > 0.0 && (counted - rode).abs() < 1e-4 * rode, "period {q}: {counted} counted, {rode} rode");
        assert_eq!(now.exits(q)[LIMITED], 0.0);
        let (counted, rode) = (before.summary(q)[2], riders(&before, q));
        // (few go home in the morning, so a small part of its trips)
        assert!(counted - rode > 3e-4 * rode && before.exits(q)[LIMITED] > 0.0, "period {q}: {counted} counted, {rode} rode");
        for near in [LIMITED - 1, LIMITED + 1] {
            assert!(now.exits(q)[near] > before.exits(q)[near], "period {q}: station {near} takes some");
        }
    }
}

/// docs/demand-runtime.md "A way back"
#[test]
fn one_group_is_the_same_as_none() {
    assert!(network(&[]).way_back.is_empty());
    let (plain, one) = (solved(network(&[])), solved(NetIn { way_back: vec![3; 33], ..network(&[]) }));
    for q in 0..PERIODS {
        assert!(same_bits(&plain.seg(q), &one.seg(q)) && same_bits(&plain.board(q), &one.board(q)));
        // (slot 4 is the time it took)
        let figures = |a: &DemandApi| a.summary(q).iter().enumerate().filter(|e| e.0 != 4).map(|e| e.1.to_bits()).collect::<Vec<_>>();
        assert_eq!(figures(&plain), figures(&one));
    }
}

/// docs/demand-runtime.md "A way back"
#[test]
fn stations_merged_take_the_larger_group_and_a_new_one_forgets_every_period() {
    assert_eq!(demand_way_back(&[0, 1, 1, 2], 3, &[0, 2, 1, 2]), [0, 1, 2]);
    assert!(demand_way_back(&[0, 0, 1], 2, &[1, 2, 1]).is_empty());
    let (mut api, xy, n, stops, times, tph, cars) = small();
    let mut set = |net: NetIn| {
        api.set_network(&xy, &n, &stops, &times, &tph, &cars, net).unwrap();
        api.same
    };
    let net = network(&[LIMITED]);
    set(net.clone());
    assert_eq!(set(net.clone()), (1 << PERIODS) - 1);
    assert_eq!(set(NetIn { way_back: vec![], ..net }), 0);
}

/// docs/demand-runtime.md "A way back"
#[test]
fn an_outing_inside_a_zone_rides_where_it_has_no_way_back() {
    let net = network(&[LIMITED]);
    let plain = solved_everyday(NetIn { way_back: vec![], ..net.clone() });
    let listed = solved_everyday(net);
    for q in 0..PERIODS {
        assert!(same_bits(&plain.seg(q), &listed.seg(q)) && same_bits(&plain.alight(q), &listed.alight(q)));
        assert!(listed.alight(q)[LIMITED] > 0.0, "period {q}");
    }
}

/// The Trip panel: a trip east, where no station in reach has a way back; one along the line's other part; one between
/// neighbors; and one north at night, when that line has no trains.
/// docs/demand-runtime.md "A way back"
#[test]
fn the_trip_panel_gives_each_of_its_answers() {
    let east: Vec<usize> = (LIMITED..17).collect();
    let net = network(&east);
    assert!(east.iter().all(|&s| net.way_back[s] != 0));
    let (api, e) = (solved(net.clone()), solved_everyday(net));
    let why = |v: Vec<f64>| v[26] as u32;
    let to_east = (-6000.0, 0.0, 8400.0, 0.0);
    let (ox, oy, dx, dy) = to_east;
    assert_eq!(why(api.trip(0, ox, oy, dx, dy)), NO_WAY_BACK);
    assert_eq!(why(e.trip(ERRANDS as u32, 0, ox, oy, dx, dy)), RAIL_OFFERED);
    assert_eq!(why(api.trip(0, -6000.0, 0.0, 0.0, 0.0)), RAIL_OFFERED);
    assert_eq!(why(api.trip(0, -5600.0, 0.0, -5000.0, 0.0)), WALK_FURTHER);
    assert_eq!(why(api.trip(4, -6000.0, 0.0, 0.0, 8400.0)), NO_ROUTE);
}

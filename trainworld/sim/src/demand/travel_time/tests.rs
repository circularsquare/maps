//! docs/ui-demand-views.md "Travel time to here".
use super::*;
use crate::demand::{api::FARE_MIN_PER_USD, intercity::travel_walkable, network::PERIODS, pack};

const XY: [f32; 4] = [0., 0., 12000., 0.];
const TIMES: [f32; 12] = [120., 0., 120., 0., 120., 0., 0., 120., 0., 120., 0., 120.];

fn prices(km: &[f32], transfer: f32) -> FareIn {
    FareIn { weight: FARE_MIN_PER_USD, base: 10., km: km.to_vec(), transfer: Some(transfer), limit: vec![100., 1.], ..FareIn::default() }
}

fn city() -> DemandApi {
    let city = pack::City {
        name: "Walk".into(), h3: vec![1, 2, 3, 4], x: vec![0., 1000., 12000., 500.], y: vec![0.; 4],
        pop: vec![100., 100., 100., 0.], jobs: vec![100., 100., 100., 0.], region: vec![], gravity: None, attractions: vec![],
    };
    let (h, b) = pack::write(&city);
    DemandApi::new(&h, &b).unwrap()
}

fn connected() -> DemandApi {
    let mut api = city();
    api.set_network(&XY, &[2], &[0, 1], &TIMES, &[12.; 3], &[4.], NetIn::default()).unwrap();
    api
}

fn one_way() -> NetIn {
    let span = (0..PERIODS).flat_map(|_| [1., 1., 0., 0.]).collect();
    NetIn { span, ..NetIn::default() }
}

fn one_way_times(api: &DemandApi, entries: &[f64]) -> Vec<f32> {
    api.travel_stations(entries, &XY, &[2], &[0, 1], &TIMES, &[12.; 3], &[4.], one_way(), prices(&[12., 0., 0., 12.], 0.))
}

// docs/ui-demand-views.md "Travel time to here"
#[test]
fn travel_time_toward_pin_matches_passenger_column() {
    let mut api = city();
    api.set_network(&XY, &[2], &[0, 1], &TIMES, &[12.; 3], &[4.], one_way()).unwrap();
    let p = api.params(MIDDAY);
    let (_, g, _) = api.fares.free_flow(api.svc(), &p, &api.base);
    let sk = skims(&g, &p);
    let toward = one_way_times(&api, &[1., 7., 1., 3.]);
    assert!(toward[0].is_finite());
    assert!((p.walk_eq_m(toward[0] - 3.) - sk.walked(0, 1) as f32).abs() <= 0.5);
    assert!(toward[1].is_infinite());
    assert!(one_way_times(&api, &[0., 0.])[1].is_infinite());
}

// docs/ui-demand-views.md "Travel time to here"
#[test]
fn travel_time_current_cluster_without_market() {
    let api = connected();
    // The installed service runs both ways, the requested snapshot only forward.
    assert!(one_way_times(&api, &[0., 0.])[1].is_infinite());
    assert_eq!(one_way_times(&api, &[1., 0.])[0], 2.5 + 2.);
}

// docs/ui-demand-views.md "Travel time to here"
#[test]
fn travel_time_transfer_fare_changes_the_route_only() {
    let api = city();
    let xy = [0., 0., 6000., 0., 12000., 0.];
    let times = [TIMES, TIMES, TIMES.map(|v| v * 10.)].concat();
    let run = |fare| api.travel_stations(&[2., 0.], &xy, &[2; 3], &[0, 1, 1, 2, 0, 2], &times,
        &[12.; 9], &[4.; 3], NetIn::default(), prices(&[0.; 12], fare))[0];
    assert_eq!(run(0.), 2. * (2.5 + 2.));
    assert_eq!(run(10.), 2.5 + 20.);
}

// docs/ui-demand-views.md "Travel time to here"
#[test]
fn travel_time_bare_walk_and_unreachable() {
    let api = city();
    let pin = api.travel_pin(10., 0.);
    assert_eq!(pin, [0., 0., 0.]);
    let t = api.travel_cells(&[1, 0, 2], &[], Some(pin[0] as u32), 0., 0., &[]);
    assert_eq!(t, [api.base.walk_min(1000.), 0., f32::INFINITY]);
}

// docs/ui-demand-views.md "Travel time to here"
#[test]
fn travel_time_city_adds_the_access_walk() {
    let api = connected();
    let pin = api.travel_pin(12000., 0.);
    assert_eq!(&pin[3..], &[1., 0.]);
    let access = api.travel_pin(1000., 0.);
    assert_eq!(access[3], 0.);
    let t = api.travel_cells(&[1, 2], &[8., f32::INFINITY], Some(2), 0., 0., &[]);
    assert_eq!(t, [8. + access[4] as f32, 0.]);
}

// docs/ui-demand-views.md "Travel time to here"
#[test]
fn travel_time_cells_of_one_subzone_keep_their_own_walks() {
    let api = connected();
    let sz = api.sz.as_ref().unwrap();
    assert_ne!(sz.cell[0], u32::MAX);
    assert_eq!(sz.cell[0], sz.cell[1]);
    let t = api.travel_cells(&[0, 1], &[8., f32::INFINITY], Some(2), 0., 0., &[]);
    assert!((t[1] - t[0] - api.base.walk_min(1000.)).abs() < 0.01);
}

// docs/ui-demand-views.md "Travel time to here"
#[test]
fn travel_time_no_commuters_uses_cell_walk_at_both_ends() {
    let api = connected();
    assert_eq!(api.sz.as_ref().unwrap().cell[3], u32::MAX);
    let walk = api.base.walk_min(500.);
    assert_eq!(&api.travel_pin(500., 0.)[3..], &[0., walk as f64]);
    assert_eq!(api.travel_cells(&[3], &[8., f32::INFINITY], Some(2), 0., 0., &[]), [walk + 8.]);
}

// docs/ui-demand-views.md "Travel time to here"
#[test]
fn travel_time_pin_keeps_shorter_walk_at_shared_bus_and_rail_station() {
    use crate::demand::network::LineKind;
    let mut api = city();
    let xy = [500., 0., 500., 0., 12000., 0.];
    let net = NetIn {
        kind: vec![LineKind::Train as u8, LineKind::Bus as u8],
        bus_n: vec![0, 0, 2, 0],
        bus_pts: vec![500., 0., 700., 0.],
        ..NetIn::default()
    };
    api.set_network(&xy, &[2, 2], &[0, 2, 1, 2], &TIMES.repeat(2), &[12.; 6], &[4., 0.5], net).unwrap();
    let sz = api.sz.as_ref().unwrap();
    assert_eq!(sz.cell[3], u32::MAX);
    let walks = api.cell_walks(&api.base, sz, api.svc(), 3);
    assert_eq!(walks.len(), 2);
    assert_eq!(walks[0].1, walks[1].1);
    assert!(walks[0].2 < walks[1].2);
    assert_eq!(&api.travel_pin(500., 0.)[3..], &[0., 0., 1., 0.]);
}

// docs/ui-demand-views.md "Travel time to here"
#[test]
fn travel_time_pin_lists_each_snapshot_station_of_a_merged_station() {
    let mut api = city();
    let xy = [0., 0., 12100., 0., 12100., 0.];
    api.set_network(&xy, &[2, 2], &[0, 1, 0, 2], &TIMES.repeat(2), &[12.; 6], &[4.; 2], NetIn::default()).unwrap();
    assert_eq!(api.station_map(), [0, 1, 1]);
    let walk = api.base.walk_min(100.) as f64;
    assert_eq!(&api.travel_pin(12000., 0.)[3..], &[1., walk, 2., walk]);
}

// docs/ui-demand-views.md "Travel time to here"
#[test]
fn travel_time_cross_city_walk_without_market() {
    let api = city();
    let flags = travel_walkable(&[3., 7.], 3.);
    assert_eq!(flags, [1, 0]);
    assert_eq!(api.travel_cells(&[0, 1], &[], None, 500., 0., &flags), [api.base.walk_min(500.), f32::INFINITY]);
}

// docs/ui-demand-views.md "Isochrone map"
#[test]
fn travel_drives_are_the_trip_explorers() {
    let mut api = city();
    api.params_mut().home_dens = Some(std::sync::Arc::new(vec![40_000., 0., 15_000., 0.]));
    api.set_network(&[], &[], &[], &[], &[], &[], NetIn::default()).unwrap();
    api.solve(0);
    let t = api.travel_drives(&[2, 1, 0], 0);
    assert_eq!(t.len(), 3);
    let mut parking = vec![];
    for (i, x) in [12000., 1000., 0.].into_iter().enumerate() {
        let trip = api.trip(0, x, 0., 0., 0.);
        assert!((t[i] - (trip[9] + trip[11]) as f32).abs() < 1e-3, "the drive and parking from {x}");
        parking.push(trip[11] as f32);
    }
    assert!(parking[0] > parking[1], "a dense home pays for its space too");
    assert!((parking[1] - api.travel_park(0)).abs() < 1e-3);
    assert!(api.travel_drives(&[4], 0).is_empty() && api.travel_drives(&[0], 4).is_empty());
}

// docs/ui-demand-views.md "Isochrone map"
#[test]
fn travel_drives_charge_no_home_parking_where_nobody_lives() {
    let city = pack::City {
        name: "Jobs".into(), h3: vec![1, 2, 3], x: vec![0., 1000., 12000.], y: vec![0.; 3],
        pop: vec![100., 0., 100.], jobs: vec![100.; 3], region: vec![], gravity: None, attractions: vec![],
    };
    let (h, b) = pack::write(&city);
    let mut api = DemandApi::new(&h, &b).unwrap();
    // a cell has its whole zone's density, people or not
    api.params_mut().home_dens = Some(std::sync::Arc::new(vec![40_000.; 3]));
    api.set_network(&XY, &[2], &[0, 1], &TIMES, &[12.; 3], &[4.], NetIn::default()).unwrap();
    api.solve(0);
    let t = api.travel_drives(&[1, 0], 2);
    let parking = [1000., 0.].map(|x| {
        let trip = api.trip(0, x, 0., 12000., 0.);
        assert!(trip[4] >= 0. && trip[5] >= 0., "both ends have a station");
        ((trip[9] + trip[11]) as f32, trip[11] as f32)
    });
    for (drive, (panel, _)) in t.iter().zip(parking) {
        assert!((drive - panel).abs() < 1e-3);
    }
    assert!((parking[0].1 - api.travel_park(2)).abs() < 1e-3 && parking[1].1 > parking[0].1);
    // and with no station in reach of either end
    api.set_network(&[], &[], &[], &[], &[], &[], NetIn::default()).unwrap();
    api.solve(0);
    for (x, (_, with_station)) in [1000., 0.].into_iter().zip(parking) {
        let trip = api.trip(0, x, 0., 12000., 0.);
        assert!(trip[4] < 0. || trip[5] < 0., "an end without a station");
        assert!((trip[11] as f32 - with_station).abs() < 1e-3, "parking from {x}");
    }
}

// docs/ui-demand-views.md "Travel time to here"
#[test]
fn travel_time_mismatch_answers_empty() {
    let api = connected();
    for times in [&[1.][..], &[1., 2., 3.]] {
        assert!(api.travel_cells(&[0], times, Some(2), 0., 0., &[]).is_empty());
    }
    assert!(city().travel_cells(&[0], &[1., 2.], Some(2), 0., 0., &[]).is_empty());
    assert!(api.travel_cells(&[0], &[], None, 0., 0., &[]).is_empty());
    assert!(api.travel_cells(&[4], &[], Some(2), 0., 0., &[]).is_empty());
    assert!(one_way_times(&api, &[2., 0.]).is_empty());
    assert!(one_way_times(&api, &[1., f64::INFINITY]).is_empty());
    assert!(api.travel_stations(&[0., 1.], &[], &[], &[], &[], &[], &[], NetIn::default(), prices(&[], 0.)).is_empty());
    assert!(api.travel_stations(&[0., 1.], &XY, &[2], &[0, 1], &TIMES, &[12.; 3], &[4.], one_way(), prices(&[], 0.)).is_empty());
}

// docs/ui-demand-views.md "Travel time to here"
#[test]
fn travel_time_snapshot_indices_bridge_different_merges() {
    let mut api = city();
    // Isolate the station's cell from its neighbour's access walk.
    api.params_mut().band_min = -1.;
    let xy = [0., 0., 0., 0., 12000., 0.];
    api.set_network(&xy, &[2], &[1, 2], &TIMES, &[12.; 3], &[4.], NetIn::default()).unwrap();
    assert_eq!(api.station_map(), [0, 0, 1]);
    let net = NetIn { apart: vec![0, 1], ..NetIn::default() };
    let t = api.travel_stations(&[2., 0.], &xy, &[2], &[1, 2], &TIMES, &[12.; 3], &[4.], net, prices(&[0.; 4], 0.));
    assert_eq!(t, [f32::INFINITY, 4.5, f32::INFINITY]);
    assert_eq!(api.travel_cells(&[0], &t, None, 12000., 0., &[0]), [4.5]);
}

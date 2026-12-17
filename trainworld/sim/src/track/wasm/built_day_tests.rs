use super::*;
use crate::track::bus::{BusRoute, K_CORNER};
use crate::track::wasm::test_util::api_bare as api;

fn plain_line(stops: Vec<u32>, path: Vec<crate::track::net::PathEntry>) -> LineData {
    LineData { rows: 0, x: Default::default(), name: "L".into(), symbol: String::new(), colour: 0, stops, path, tph: [0.0; 3], trains: Some([0; 3]), auto: None, dwell_s: 30.0, turnaround_s: 120.0, cars: 0, fast: false, bus: None, ferry: None, group: 0, group_name: String::new(), group_look: Default::default(), outer: vec![], day: 0, one_way: false, loop_kind: crate::track::net::LoopKind::None, limit: 0, weekend: Default::default(), only: vec![], fare_dist: false, exact: false, runs: [vec![], vec![]], vias: vec![], legacy_ends: vec![], xo_drops: vec![], back: None }
}

#[test]
fn a_planned_bus_route_has_no_day_until_constructed() {
    let mut a = api();
    a.set_game_day(2);
    let id = a.w.net.alloc_line();
    let route = BusRoute::new(vec![[0.0, 0.0], [100.0, 0.0]], vec![K_CORNER, K_CORNER], false);
    let mut d = LineData { bus: Some(route), ..plain_line(vec![], vec![]) };
    a.w.net.set_line(id, Some(d.clone())).unwrap();
    assert_eq!(a.line_built_days()[id as usize], -2);
    a.set_game_day(6);
    d.bus.as_mut().unwrap().built = true;
    a.w.net.set_line(id, Some(d)).unwrap();
    assert_eq!(a.line_built_days()[id as usize], 6);
}

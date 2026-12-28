//! T-4155: street speeds landing time again only the bus lines whose route meets them, to the same figures a
//! rework of every bus line gives.

use super::*;
use crate::track::bus;
use crate::track::wasm::test_util::{api_bare as api, tool_station};

/// A bus line along x from `x` for 6 km, buses every 10 minutes.
fn bus(a: &mut TrackApi, x: f64) -> u32 {
    let id = a.new_line_id();
    let pts = [x, 0.0, bus::K_CORNER as f64, x + 6000.0, 0.0, bus::K_CORNER as f64];
    assert_eq!(a.set_bus_line(id, &pts, 600, 600, 600, 20.0, 60.0, 0, "B".into()), 0, "{}", a.issues());
    id
}

/// One pack's street speeds about (`lon`, `lat`): a dense square, then open ones, 8 km along x.
fn grid(a: &mut TrackApi, lon: f64, lat: f64) -> i32 {
    let (pop, jobs) = ([40_000.0f32, 10.0, 10.0, 10.0], [40_000.0f32, 10.0, 10.0, 10.0]);
    a.add_pack_streets(2000.0, -1000.0, -1000.0, 4, 1, &pop, &jobs, &[0, 1, 2, 3], &[0, 1, 2, 3], &[0, 0, 0, 0], &[], &[1, 1, 1, 1], lon, lat)
}

fn times(a: &TrackApi, lines: &[u32]) -> Vec<(Vec<f64>, Vec<u32>)> {
    lines.iter().map(|&l| {
        let s = &a.w.svc.lines[l as usize];
        (s.round_trip.to_vec(), s.trains.to_vec())
    }).collect()
}

#[test]
fn streets_landing_time_again_only_the_bus_lines_they_meet() {
    let lon_far = |a: &TrackApi, x: f64| a.w.net.frame().to_lonlat(x, 0.0).0;
    let mut a = api();
    let near = bus(&mut a, 0.0);
    let far = bus(&mut a, 200_000.0);
    let lines = [near, far];
    // the first speeds: every bus samples streets from then on
    let (lon_nowhere, _) = a.w.net.frame().to_lonlat(-600_000.0, 0.0);
    assert_eq!(grid(&mut a, lon_nowhere, 0.0), 2);
    // speeds over the near line only
    let mut whole = api();
    let (n2, f2) = (bus(&mut whole, 0.0), bus(&mut whole, 200_000.0));
    assert_eq!(grid(&mut whole, lon_nowhere, 0.0), 2);
    let before = times(&a, &lines);
    assert_eq!(grid(&mut a, 0.0, 0.0), 1, "only the near line");
    assert_ne!(times(&a, &lines)[0], before[0], "the near line runs at the new speeds");
    assert_eq!(times(&a, &lines)[1], before[1]);
    grid(&mut whole, 0.0, 0.0);
    whole.w.rework_buses(None);
    assert_eq!(times(&a, &lines), times(&whole, &[n2, f2]), "the same figures as timing every bus line again");
    // speeds over neither: nothing timed again, nothing changed
    let after = times(&a, &lines);
    let lon_mid = lon_far(&a, 100_000.0);
    assert_eq!(grid(&mut a, lon_mid, 0.0), 0);
    assert_eq!(times(&a, &lines), after);
    // and over the far one
    let lon_f = lon_far(&a, 201_000.0);
    assert_eq!(grid(&mut a, lon_f, 0.0), 1);
    grid(&mut whole, lon_mid, 0.0);
    grid(&mut whole, lon_f, 0.0);
    whole.w.rework_buses(None);
    assert_eq!(times(&a, &lines), times(&whole, &[n2, f2]));
}

/// T-4585: speeds whose box meets a bus line's route but that speak nowhere along it time nothing again (they would only
/// settle the network again, which is path dependent, T-4239)
#[test]
fn speeds_that_speak_nowhere_along_a_route_time_nothing_again() {
    let mut a = api();
    let line = bus(&mut a, 0.0);
    let (lon_nowhere, _) = a.w.net.frame().to_lonlat(-600_000.0, 0.0);
    assert_eq!(grid(&mut a, lon_nowhere, 0.0), 1, "the first speeds time every bus line again");
    let before = times(&a, &[line]);
    // a pack whose box spans the route (squares from y -1 to 5 km), with dense zones only in its top row, 3 to 5 km off it
    let (pop, jobs) = ([40_000.0f32, 40_000.0], [40_000.0f32, 40_000.0]);
    let off = a.add_pack_streets(2000.0, -1000.0, -1000.0, 4, 3, &pop, &jobs, &[0, 1], &[0, 3], &[2, 2], &[], &[1, 1], 0.0, 0.0);
    assert_eq!(off, 0, "no line's pace moved");
    assert_eq!(times(&a, &[line]), before);
    // the same zones on the route's row: timed again
    let on = a.add_pack_streets(2000.0, -1000.0, -1000.0, 4, 3, &pop, &jobs, &[0, 1], &[0, 3], &[0, 0], &[], &[1, 1], 0.0, 0.0);
    assert_eq!(on, 1);
    assert_ne!(times(&a, &[line]), before);
}

/// docs/architecture.md "Loading, panics and memory": a save's bus routes' points (T-4193) and line stops, read without
/// deriving it, are the loaded network's
#[test]
fn save_bus_points_and_line_stops_are_the_loaded_ones() {
    let mut a = api();
    bus(&mut a, 0.0);
    let gone = bus(&mut a, 100_000.0);
    bus(&mut a, 200_000.0);
    a.remove_line(gone);
    let bytes = a.save();
    let mut b = api();
    assert!(b.load(&bytes));
    let routes: Vec<f64> = b.bus_lines().iter().flat_map(|&l| b.bus_route(l)[1..].chunks(3).flat_map(|p| [p[0], p[1]]).collect::<Vec<_>>()).collect();
    assert_eq!(b.bus_lines().len(), 2);
    assert_eq!(TrackApi::save_bus_points(&bytes), routes);
    assert!(TrackApi::save_bus_points(&api().save()).is_empty(), "no bus line");
    assert!(TrackApi::save_bus_points(b"not a save").is_empty());

    // the line stops: two tracks 50 km apart, four stations each; a line on all of the first, one on three of the second
    let mut a = api();
    let mut lines = vec![];
    for (y, calls) in [(0.0, vec![0, 1, 2, 3]), (50_000.0, vec![0, 1, 3])] {
        let mut ns: Vec<u32> = vec![];
        for i in 0..3 {
            let from = ns.last().map_or([0.0, 0.0, 0.0, y, -1.0], |&n| [1.0, n as f64, 0.0, 0.0, 0.0]);
            let ends: Vec<f64> = from.into_iter().chain([0.0, 0.0, (i + 1) as f64 * 3000.0, y, -1.0]).collect();
            assert_eq!(a.add_route(&ends, &[], 2, false), 0, "{}", a.issues());
            if i == 0 {
                ns.push(a.nodes_info().chunks_exact(10).find(|c| c[1] == 0.0 && c[2] == y).unwrap()[0] as u32);
            }
            ns.push(a.route_end());
        }
        let st: Vec<u32> = ns.iter().enumerate().map(|(i, &n)| tool_station(&mut a, n, 120, &format!("S{y}-{i}"))).collect();
        let l = a.new_line_id();
        let calls: Vec<u32> = calls.into_iter().map(|k: usize| st[k]).collect();
        assert_eq!(a.set_line_with_trains(l, &calls, 6, 4, 2, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
        lines.push(l);
    }
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let bytes = a.save();
    let mut b = api();
    assert!(b.load(&bytes));
    let at = |v: &[f64], k: usize| [v[3 + 2 * k], v[4 + 2 * k]];
    let (xy, got) = (TrackApi::save_stations(&bytes), TrackApi::save_line_stops(&bytes));
    let mut k = 0;
    for l in 0..lines.len() as u32 {
        let n = got[k] as usize;
        let places: Vec<[f64; 2]> = got[k + 1..k + 1 + n].iter().map(|&p| at(&xy, p as usize)).collect();
        let loaded: Vec<[f64; 2]> = b.line_stops(l).iter().map(|&s| [b.w.net.node_x[s as usize], b.w.net.node_y[s as usize]]).collect();
        assert_eq!(places, loaded, "line {l}");
        assert!(n >= 3);
        k += 1 + n;
    }
    assert_eq!(k, got.len());
    assert!(TrackApi::save_line_stops(b"not a save").is_empty());
}

/// T-4193: street speeds put in before a load time its buses in the load's one settle, to the figures the load
/// and then the speeds give, where the settle holds still
#[test]
fn streets_before_a_load_give_the_figures_of_streets_after_it() {
    let mut a = api();
    let lines = [bus(&mut a, 0.0), bus(&mut a, 200_000.0)];
    let bytes = a.save();
    let tph = |a: &TrackApi| lines.iter().map(|&l| a.w.net.line_tph[l as usize]).collect::<Vec<_>>();
    let mut plain = api();
    assert!(plain.load(&bytes));
    let mut after = api();
    assert!(after.load(&bytes));
    assert_eq!(grid(&mut after, 0.0, 0.0), 2, "the first speeds time every bus line again");
    let mut before = api();
    assert_eq!(grid(&mut before, 0.0, 0.0), 0, "an empty network has no bus to time");
    assert!(before.load(&bytes));
    assert_ne!(times(&before, &lines)[0], times(&plain, &lines)[0], "the load ran its buses at the speeds");
    assert_eq!(times(&before, &lines), times(&after, &lines));
    assert_eq!(tph(&before), tph(&after));
}

//! T-1464: bus lines through the clock worker's API.

use super::*;
use crate::track::bus::{self, KIND_CROSSING, KIND_END, KIND_MIDDLE, KIND_STATION, ROAD_FACTOR};
use crate::track::wasm::test_util::{run_hour, tool_station};

fn api() -> TrackApi {
    let mut a = TrackApi::new(-73.985, 40.758, true);
    a.set_cash(1e6);
    a
}

/// A constructed rail line along y = 0 with stations every `step` m up to `km` km; its stations.
fn rail(a: &mut TrackApi, km: usize, step: f64) -> (u32, Vec<u32>) {
    let n = (km as f64 * 1000.0 / step).round() as usize;
    let mut ns = vec![];
    for i in 0..n {
        let from = if i == 0 { [0.0, 0.0, 0.0, 0.0, -1.0] } else { [1.0, ns[i] as f64, 0.0, 0.0, 0.0] };
        let ends: Vec<f64> = from.iter().chain([0.0, 0.0, (i + 1) as f64 * step, 0.0, -1.0].iter()).copied().collect();
        assert_eq!(a.add_route(&ends, &[], 2, false), 0, "{}", a.issues());
        if i == 0 {
            ns.push(a.nodes_info()[0] as u32);
        }
        ns.push(a.route_end());
    }
    let st: Vec<u32> = ns.iter().enumerate().map(|(i, &s)| tool_station(a, s, 120, &format!("S{i}"))).collect();
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &st, 6, 4, 2, 0, 0xd7263d, "Rail".into()), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    (l, st)
}

fn stops(a: &TrackApi, l: u32) -> Vec<Vec<f64>> {
    a.bus_stops(l).chunks_exact(8).map(|c| c.to_vec()).collect()
}

#[test]
fn a_feeder_bus_stops_at_the_station_it_reaches_and_runs_at_its_speed() {
    let mut a = api();
    let (_, st) = rail(&mut a, 10, 5000.0);
    let cash = a.cash();
    let b = a.new_line_id();
    // 6 km north of the middle station, ending 100 m short of it
    assert_eq!(a.set_bus_line(b, &[5000.0, 6100.0, 1.0, 5000.0, 100.0, 1.0], 480, 600, 1200, 0x2d7dd2, "B1".into()), 0, "{}", a.issues());
    assert!(a.is_bus(b) && a.bus_lines() == vec![b]);
    let s = stops(&a, b);
    assert_eq!(s[0][4], KIND_END as f64);
    assert_eq!(s.last().unwrap()[4], KIND_STATION as f64, "the end merges into the station: {s:?}");
    assert_eq!(s.last().unwrap()[5], st[1] as f64);
    // T-2982: the stop is on the route, the point nearest the station, not on the station's centre
    let (sx, sy) = (s.last().unwrap()[1], s.last().unwrap()[2]);
    assert!((sx - 5000.0).abs() < 1e-6 && (sy - 100.0).abs() < 1e-6, "{sx} {sy}");
    // 7.2 km of road: ends, and a stop demand sees at every point of the 400 m grid (T-3924)
    let road = 6000.0 * ROAD_FACTOR;
    assert!((a.lines_info()[LINE_INFO_STRIDE + 9] - road).abs() < 1.0, "{:?}", a.lines_info());
    let mid: Vec<&Vec<f64>> = s.iter().filter(|c| c[4] == KIND_MIDDLE as f64).collect();
    assert_eq!(mid.len(), (road / 400.0).round() as usize - 1, "{s:?}");
    for c in &mid {
        let k = c[3] / (road / (road / 400.0).round());
        assert!((k - k.round()).abs() < k.max(1.0) * 1e-6, "a middle stop on the street grid: {c:?}");
    }
    assert!(a.bus_street(b).is_empty());
    // The linked station bounds the last street stop's corridor.
    let covers: Vec<[f64; 2]> = s.iter().filter(|c| c[6].is_finite()).map(|c| [c[6], c[7]]).collect();
    assert_eq!(covers.len(), s.len() - 1);
    assert_eq!(covers[0][0], 0.0);
    assert!((covers.last().unwrap()[1] - 0.5 * (s[s.len() - 2][3] + road)).abs() < road * 1e-6);
    assert!(covers.windows(2).all(|w| (w[0][1] - w[1][0]).abs() < 1e-9));
    // planned: no service yet, no cost, nothing charged
    assert!(!a.w.svc.lines[b as usize].running && a.cash() == cash);
    // run time: open-country road with a stop every 400 m, no dwell between (no station between)
    let t = a.stop_times(b, 0, 0);
    let auto_t = bus::Pace::default().auto_time(0.0, road);
    assert!((t.last().unwrap() - auto_t).abs() < auto_t * 1e-6, "{t:?}");
    // construct: the road at `BUS_ROUTE_COST_PER_KM` and the buses at $0.6M
    let quote = a.line_build_cost(b);
    assert!((quote - road / 1000.0 * BUS_ROUTE_COST_PER_KM).abs() < 1e-6, "{quote}");
    assert_eq!(a.construct_line(b), 0, "{}", a.issues());
    let ls = &a.w.svc.lines[b as usize];
    assert!(ls.running);
    // T-5950: a Standard bus is 70 at crush and rated at two thirds of it (T-2919)
    assert!(ls.crush() == 70.0 && (ls.rated() - 140.0 / 3.0).abs() < 1e-9, "{} {}", ls.crush(), ls.rated());
    let buses = ls.trains[0];
    assert!(buses > 0 && a.fleets()[2] == buses && cars_needed(&a.w)[2] == buses);
    assert!((cash - a.cash() - (road / 1000.0 * BUS_ROUTE_COST_PER_KM + buses as f64 * BUS_PRICE)).abs() < 1e-6, "{} {}", cash - a.cash(), buses);
    // running cost: `RUN_COST_BUS_KM` a bus-km at the economy scale, on top of the rail line's
    let rail_only = {
        let mut r = api();
        rail(&mut r, 10, 5000.0);
        run_hour(&r, 0)
    };
    let bus_hour = a.w.net.line_tph[b as usize][0] as f64 * 2.0 * road / 1000.0 * RUN_COST_BUS_KM * ECONOMY / 1e6;
    assert!((run_hour(&a, 0) - rail_only - bus_hour).abs() < bus_hour.max(1e-3) * 1e-6);
    // upkeep: $3k a road-km a game day
    let up = a.upkeep();
    assert!((up[5] - road / 1000.0 * 0.003).abs() < (road / 1000.0 * 0.003) * 1e-6 && (up[6] - road / 1000.0).abs() < (road / 1000.0) * 1e-6, "{up:?}");
    // a bus is drawn along the route
    let (x, y) = a.w.svc.position(&a.w.net, b, 0, road / 2.0);
    assert!((x - 5000.0).abs() < 5000.0 * 1e-6 && (y - 3100.0).abs() < 3100.0 * 1e-6, "{x} {y}");
    let (x, y) = a.w.svc.position(&a.w.net, b, 1, 0.0);
    assert!((x - 5000.0).abs() < 1e-6 && (y - 100.0).abs() < 1e-6);
    // save and load: the route, its state and its stops come back
    let saved = a.save();
    let bits = |v: Vec<f64>| v.into_iter().map(f64::to_bits).collect::<Vec<_>>();
    let before = bits(a.bus_stops(b));
    assert!(a.load(&saved));
    assert_eq!(bits(a.bus_stops(b)), before);
    assert_eq!(a.bus_route(b)[0], 1.0);
    // removing a constructed route is final, as for track
    assert_eq!(a.remove_line(b), 0, "{}", a.issues());
    assert!(!a.can_undo() && !a.is_bus(b));
}

#[test]
fn an_automatic_bus_terminal_does_not_cover_the_road_beyond_nearby_stations() {
    let mut a = api();
    let (_, stations) = rail(&mut a, 9, 500.0);
    let line = a.new_line_id();
    let route = [-500.0, 0.0, 1.0, 9000.0, 0.0, (bus::K_CORNER | bus::K_ROAD) as f64];
    assert_eq!(a.set_bus_line(line, &route, 480, 600, 1200, 0x2d7dd2, "B1".into()), 0, "{}", a.issues());
    let s = stops(&a, line);
    assert_eq!(s.len(), stations.len() + 1);
    assert_eq!(s[0][4], KIND_END as f64);
    assert!(s[1..].iter().all(|stop| stop[4] == KIND_STATION as f64 && stop[6].is_nan()));
    let catches = a.bus_catches(line);
    assert_eq!(catches[0], 2.0);
    assert!((catches[3] + 218.5).abs() < 1e-6, "the terminal's corridor ends halfway to the first station: {catches:?}");
}

#[test]
fn stops_follow_stations_built_near_the_route_and_crossings() {
    let mut a = api();
    let (_, st) = rail(&mut a, 4, 2000.0);
    let b = a.new_line_id();
    // along the rail line 150 m north of it: every station is a stop
    assert_eq!(a.set_bus_line(b, &[-1000.0, 150.0, 1.0, 5000.0, 150.0, 1.0], 480, 600, 1200, 0, "B".into()), 0, "{}", a.issues());
    let s = stops(&a, b);
    let at: Vec<f64> = s.iter().filter(|c| c[4] == KIND_STATION as f64).map(|c| c[5]).collect();
    assert_eq!(at, st.iter().map(|&n| n as f64).collect::<Vec<_>>(), "{s:?}");
    // the line's dwell at stations, a short stand at the other stops
    let t = a.stop_times(b, 0, 0);
    let d = a.stop_departures(b, 0, 0);
    for (k, c) in s.iter().enumerate().skip(1).take(s.len() - 2) {
        let stand = d[k] - t[k];
        if c[4] == KIND_STATION as f64 {
            assert!((stand - 30.0).abs() < 1e-9);
        } else {
            assert!(stand > 0.0 && stand <= bus::STREET_DWELL_S + 1e-9, "{stand}");
        }
    }
    // a second bus crossing the first: both stop where they cross, at the same point
    let c = a.new_line_id();
    assert_eq!(a.set_bus_line(c, &[3000.0, -2000.0, 1.0, 3000.0, 3000.0, 1.0], 480, 600, 1200, 0, "C".into()), 0, "{}", a.issues());
    let cross = |a: &TrackApi, l: u32| stops(a, l).into_iter().find(|c| c[4] == KIND_CROSSING as f64);
    let (p, q) = (cross(&a, b).expect("b stops at the crossing"), cross(&a, c).expect("c stops at the crossing"));
    assert!((p[1] - q[1]).abs() < 1e-6 && (p[2] - q[2]).abs() < 1e-6 && (p[1] - 3000.0).abs() < 1e-6);
    // undoing the second line takes the first's crossing stop away
    assert!(a.undo() == 0);
    assert!(cross(&a, b).is_none());
    // a station built near the route becomes a stop (the line keeps its stops otherwise)
    let ends: Vec<f64> = [0.0, 0.0, 0.0, 600.0, -1.0, 0.0, 0.0, 2000.0, 600.0, -1.0].to_vec();
    assert_eq!(a.add_route(&ends, &[], 2, false), 0, "{}", a.issues());
    let n0 = a.nodes_info().chunks_exact(10).find(|c| c[1] == 0.0 && c[2] == 600.0).unwrap()[0] as u32;
    let s0 = tool_station(&mut a, n0, 120, "North");
    a.settle_owed(); // T-4272: its services after its answer
    assert!(!stops(&a, b).iter().any(|c| c[5] == s0 as f64), "600 m away is out of reach");
    let nodes_before = a.nodes_info().len();
    let ends: Vec<f64> = [0.0, 0.0, 500.0, 300.0, -1.0, 0.0, 0.0, 1500.0, 300.0, -1.0].to_vec();
    assert_eq!(a.add_route(&ends, &[], 2, false), 0, "{}", a.issues());
    assert!(a.nodes_info().len() > nodes_before);
    let n1 = a.route_end();
    let s1 = tool_station(&mut a, n1, 120, "Near");
    a.settle_owed();
    assert!(stops(&a, b).iter().any(|c| c[5] == s1 as f64), "a planned bus previews planned stations");
}

/// T-2952 (found in T-2949): two bus lines crossing near a station only one of them reaches.
#[test]
fn crossing_bus_lines_share_one_stop_or_a_station() {
    let mut a = api();
    let (_, st) = rail(&mut a, 4, 2000.0);
    let s1 = st[1] as f64;
    // A runs 150 m north of the rail line: its stop for the station at x = 2000 is 150 m along from where B crosses
    let ln = a.new_line_id();
    assert_eq!(a.set_bus_line(ln, &[-1000.0, 150.0, 1.0, 5000.0, 150.0, 1.0], 480, 600, 1200, 0, "A".into()), 0, "{}", a.issues());
    // B crosses A at (2150, 150) square to the line from the station, so it passes no nearer than 212 m: out of reach
    let (cx, cy, d) = (2150.0, 150.0, std::f64::consts::FRAC_1_SQRT_2);
    let b = a.new_line_id();
    assert_eq!(a.set_bus_line(b, &[cx - 2000.0 * d, cy + 2000.0 * d, 1.0, cx + 2000.0 * d, cy - 2000.0 * d, 1.0], 480, 600, 1200, 0, "B".into()), 0, "{}", a.issues());
    let cross = |a: &TrackApi, l: u32| stops(a, l).into_iter().filter(|c| c[4] == KIND_CROSSING as f64).collect::<Vec<_>>();
    let (p, q) = (cross(&a, ln), cross(&a, b));
    assert_eq!((p.len(), q.len()), (1, 1), "both stop at the crossing: {p:?} {q:?}");
    assert!((p[0][1] - cx).abs() < 1e-6 && (p[0][2] - cy).abs() < 1e-6 && (q[0][1] - cx).abs() < 1e-6 && (q[0][2] - cy).abs() < 1e-6, "{p:?} {q:?}");
    assert!(stops(&a, ln).iter().any(|c| c[5] == s1), "A still stops at the station");
    assert!(!stops(&a, b).iter().any(|c| c[5] == s1), "B is out of its reach");
    // C crosses A 100 m east of the station and reaches it too: the two change there, and neither stops at the crossing
    let c = a.new_line_id();
    assert_eq!(a.set_bus_line(c, &[2100.0, 2000.0, 1.0, 2100.0, -2000.0, 1.0], 480, 600, 1200, 0, "C".into()), 0, "{}", a.issues());
    assert!(stops(&a, c).iter().any(|x| x[5] == s1), "C stops at the station");
    let at_c = |a: &TrackApi, l: u32| cross(a, l).into_iter().filter(|x| (x[1] - 2100.0).abs() < 1.0 && (x[2] - 150.0).abs() < 1.0).count();
    assert_eq!((at_c(&a, ln), at_c(&a, c)), (0, 0), "{:?} {:?}", cross(&a, ln), cross(&a, c));
    // B and C cross far from any station: both stop there
    assert_eq!((cross(&a, b).len(), cross(&a, c).len()), (2, 1), "{:?} {:?}", cross(&a, b), cross(&a, c));
    // by hand, B keeps only its own stops; A still stops where B crosses
    assert_eq!(a.set_bus_hand(b), 0, "{}", a.issues());
    assert!(cross(&a, b).is_empty());
    assert_eq!(cross(&a, ln).len(), 1);
}

#[test]
fn a_bus_route_needs_length_and_lines_without_buses_save_as_before() {
    let mut a = api();
    let (l, _) = rail(&mut a, 2, 1000.0);
    let plain = a.save();
    assert!(!plain.windows(4).any(|w| w == b"LBS2"));
    let b = a.new_line_id();
    assert_eq!(a.set_bus_line(b, &[0.0, 500.0, 1.0, 50.0, 500.0, 1.0], 480, 600, 1200, 0, "Short".into()), 1);
    assert_eq!(a.set_bus_line(b, &[0.0, 500.0, 1.0], 480, 600, 1200, 0, "One".into()), 1);
    assert_eq!(a.set_bus_line(b, &[0.0, 500.0, 1.0, 3000.0, 500.0, 1.0], 480, 600, 1200, 0, "Ok".into()), 0, "{}", a.issues());
    assert!(a.save().windows(4).any(|w| w == b"LBS2"));
    // the quote agrees with the line
    let q = a.bus_quote(u32::MAX, &[0.0, 500.0, 1.0, 3000.0, 500.0, 1.0]);
    assert!((q[0] - 3000.0 * ROAD_FACTOR).abs() < 3000.0 * ROAD_FACTOR * 1e-6 && q[2] == 1.0 && q[3] as usize == stops(&a, b).len(), "{q:?}");
    // removing the planned bus line leaves the rail line's service as it was
    let rail_times = a.stop_times(l, 0, 0);
    assert_eq!(a.remove_line(b), 0);
    assert_eq!(a.stop_times(l, 0, 0), rail_times);
    assert_eq!(a.save(), plain);
    assert!(bus::is_stop_id(bus::stop_id(5, 3)) && !bus::is_stop_id(5));
}

#[test]
fn stop_spacing_is_one_undoable_edit_kept_through_a_redraw_and_a_save() {
    let bits = |a: &TrackApi, b: u32| stops(a, b).iter().flatten().map(|v| v.to_bits()).collect::<Vec<_>>();
    let mut a = api();
    let (_, st) = rail(&mut a, 20, 2000.0);
    let b = a.new_line_id();
    // along the rail line, 100 m from its 11 stations
    let route = [-500.0, 100.0, 1.0, 20_500.0, 100.0, 3.0];
    assert_eq!(a.set_bus_line(b, &route, 480, 600, 1200, 0, "Far".into()), 0, "{}", a.issues());
    let auto = stops(&a, b);
    let auto_bits = bits(&a, b);
    assert_eq!(auto.iter().filter(|c| c[4] == KIND_STATION as f64).count(), st.len());
    assert!(!a.save().windows(4).any(|w| w == b"LBP1"), "no spacing set: no block");
    assert_eq!(a.bus_spacing(b), 0.0);
    let auto_trip = a.stop_times(b, 0, 0);

    assert_eq!(a.set_bus_spacing(b, 5000.0), 0, "{}", a.issues());
    assert_eq!(a.bus_spacing(b), 5000.0);
    let far = stops(&a, b);
    let far_bits = bits(&a, b);
    assert!(far.len() < auto.len() && far.iter().filter(|c| c[4] == KIND_STATION as f64).count() >= 3, "{far:?}");
    assert!(a.bus_street(b).is_empty());
    assert!(far.windows(2).all(|w| w[1][3] - w[0][3] >= 2500.0 - 1e-6), "{far:?}");
    assert!(a.stop_times(b, 0, 0).last() < auto_trip.last(), "fewer stops, a shorter trip");

    assert_eq!(a.undo(), 0);
    assert_eq!((a.bus_spacing(b), bits(&a, b)), (0.0, auto_bits.clone()));
    assert_eq!(a.redo(), 0);
    assert_eq!((a.bus_spacing(b), bits(&a, b)), (5000.0, far_bits.clone()));

    // a redraw keeps it, and so does a save
    assert_eq!(a.set_bus_route(b, &route), 0, "{}", a.issues());
    assert_eq!(a.bus_spacing(b), 5000.0);
    let bytes = a.save();
    assert!(bytes.windows(4).any(|w| w == b"LBP1"));
    let mut c = api();
    assert!(c.load(&bytes));
    assert_eq!((c.bus_spacing(b), bits(&c, b)), (5000.0, far_bits));

    // back to automatic
    assert_eq!(a.set_bus_spacing(b, 0.0), 0, "{}", a.issues());
    assert_eq!(bits(&a, b), auto_bits);
    assert!(!a.save().windows(4).any(|w| w == b"LBP1"));
    // limits
    assert_eq!(a.set_bus_spacing(b, 1.0), 0);
    assert_eq!(a.bus_spacing(b), 0.0);
    assert_eq!(a.set_bus_spacing(b, bus::SPACING_MIN_M as f64), 0);
    assert_eq!(a.bus_spacing(b), 0.0);
    assert_eq!(a.set_bus_spacing(b, 1e9), 0);
    assert_eq!(a.bus_spacing(b), bus::SPACING_MAX_M as f64);
}

/// T-4380: a by-hand line's start is a stop that comes out like another, goes back with a click on it, and is kept in
/// a save; a loop's closing stop and the last two stops stay.
#[test]
fn a_by_hand_lines_first_stop_comes_out_and_goes_back() {
    let kinds = |a: &TrackApi, b: u32| stops(a, b).iter().map(|c| c[4] as u8).collect::<Vec<_>>();
    let mut a = api();
    let b = a.new_line_id();
    let route = [-500.0, 100.0, 1.0, 20_500.0, 100.0, 3.0];
    assert_eq!(a.set_bus_line(b, &route, 480, 600, 1200, 0, "First".into()), 0, "{}", a.issues());
    assert_eq!(a.set_bus_hand(b), 0);
    assert!(!a.bus_first_off(b));
    // two stops: the start stays
    assert_eq!(a.set_bus_stop(b, -500.0, 100.0, false), 0);
    assert!(!a.bus_first_off(b) && kinds(&a, b) == vec![KIND_END, KIND_END]);
    assert_eq!(a.set_bus_stop(b, 9000.0, 50.0, true), 0);
    assert_eq!(kinds(&a, b), vec![KIND_END, KIND_MIDDLE, KIND_END]);
    // the start comes out: the line keeps its route, the first stop is the next one, which covers the stretch before it
    assert_eq!(a.set_bus_stop(b, -500.0, 100.0, false), 0, "{}", a.issues());
    assert!(a.bus_first_off(b));
    assert_eq!(kinds(&a, b), vec![KIND_MIDDLE, KIND_END]);
    let s = stops(&a, b);
    assert!((s[0][1] - 9000.0).abs() < 1e-6 && (s[0][6] - 9100.0).abs() < 9100.0 * 1e-6, "{s:?}");
    assert_eq!(a.bus_route(b)[1..], route, "the route is kept");
    // the bus still runs the whole route from its first point: it reaches the first stop only after the lead-in, and
    // the way back goes on to the route's start
    let (arr, dep) = (a.stop_times(b, 0, 0), a.stop_departures(b, 0, 0));
    assert!(arr[0] > 60.0 && arr[0] < arr[1] && dep[0] >= arr[0], "{arr:?} {dep:?}");
    let back = a.stop_times(b, 1, 0);
    assert!(back.len() == 2, "{back:?}");
    // two stops left: the first stays now
    assert_eq!(a.set_bus_stop(b, 9000.0, 100.0, false), 0);
    assert_eq!(kinds(&a, b), vec![KIND_MIDDLE, KIND_END]);
    // a save and a load keep it
    let saved = a.save();
    assert!(saved.windows(4).any(|w| w == b"LAF1"));
    let mut c = api();
    assert!(c.load(&saved), "{}", c.issues());
    assert!(c.bus_first_off(b) && kinds(&c, b) == vec![KIND_MIDDLE, KIND_END]);
    // a click on the start puts its stop back
    assert_eq!(a.set_bus_stop(b, -480.0, 100.0, true), 0, "{}", a.issues());
    assert!(!a.bus_first_off(b));
    assert_eq!(kinds(&a, b), vec![KIND_END, KIND_MIDDLE, KIND_END]);
    assert_eq!(a.undo(), 0);
    assert!(a.bus_first_off(b));
    // a redraw that leaves no placed stop on the route keeps two stops: the start is one again
    assert_eq!(a.set_bus_route(b, &[-500.0, 100.0, 1.0, 5000.0, 100.0, 3.0]), 0, "{}", a.issues());
    assert!(stops(&a, b).len() >= 2 && kinds(&a, b).first() == Some(&KIND_END), "{:?}", stops(&a, b));
    // by spacing and back: a line with no placed stops has no start taken out
    assert_eq!(a.set_bus_spacing(b, 1000.0), 0);
    assert!(!a.bus_first_off(b) && kinds(&a, b).first() == Some(&KIND_END));
}

/// T-4380: `first_off` clears on any edit that makes the start a stop again or leaves Manual (a redraw dropping
/// all placed stops, a redraw into a loop, or switching to Auto/Spaced and back), so a later stop keeps the start.
#[test]
fn first_off_clears_when_start_is_a_stop_again_or_leaving_manual() {
    let kinds = |a: &TrackApi, b: u32| stops(a, b).iter().map(|c| c[4] as u8).collect::<Vec<_>>();
    let setup = || {
        let mut a = api();
        let b = a.new_line_id();
        let route = [-500.0, 100.0, 1.0, 20_500.0, 100.0, 3.0];
        assert_eq!(a.set_bus_line(b, &route, 480, 600, 1200, 0, "First".into()), 0, "{}", a.issues());
        assert_eq!(a.set_bus_hand(b), 0);
        assert_eq!(a.set_bus_stop(b, 9000.0, 100.0, true), 0);
        assert_eq!(a.set_bus_stop(b, -500.0, 100.0, false), 0);
        assert!(a.bus_first_off(b) && kinds(&a, b) == vec![KIND_MIDDLE, KIND_END]);
        (a, b, route)
    };
    // 1. Redraw from the same start so all placed stops fall off: `first_off` clears, not saved, and a new stop keeps the start
    let (mut a, b, _) = setup();
    assert_eq!(a.set_bus_route(b, &[-500.0, 100.0, 1.0, 5000.0, 100.0, 3.0]), 0, "{}", a.issues());
    assert!(!a.bus_first_off(b) && kinds(&a, b) == vec![KIND_END, KIND_END]);
    assert!(!a.save().windows(4).any(|w| w == b"LAF1"));
    assert_eq!(a.set_bus_stop(b, 2500.0, 100.0, true), 0, "{}", a.issues());
    assert!(!a.bus_first_off(b) && kinds(&a, b) == vec![KIND_END, KIND_MIDDLE, KIND_END]);
    // undoing both restores `first_off`
    assert_eq!(a.undo(), 0);
    assert_eq!(a.undo(), 0);
    assert!(a.bus_first_off(b) && kinds(&a, b) == vec![KIND_MIDDLE, KIND_END]);

    // 2. Redraw into a closed loop from the same start: `first_off` clears, not saved, and re-opening keeps the start
    let (mut a, b, route) = setup();
    let loop_route = [-500.0, 100.0, 1.0, 5000.0, 100.0, 1.0, 5000.0, 2000.0, 1.0, -500.0, 100.0, 1.0];
    assert_eq!(a.set_bus_route(b, &loop_route), 0, "{}", a.issues());
    assert!(!a.bus_first_off(b));
    assert!(!a.save().windows(4).any(|w| w == b"LAF1"));
    assert_eq!(a.set_bus_route(b, &route), 0, "{}", a.issues());
    assert!(!a.bus_first_off(b) && kinds(&a, b).first() == Some(&KIND_END));

    // 3. Switch Manual -> Auto -> Manual: leaving Manual clears `first_off` even when `hand_kept` is restored
    let (mut a, b, _) = setup();
    assert_eq!(a.set_bus_spacing(b, 0.0), 0, "{}", a.issues());
    assert!(!a.bus_first_off(b));
    assert_eq!(a.set_bus_hand(b), 0, "{}", a.issues());
    assert!(!a.bus_first_off(b) && kinds(&a, b) == vec![KIND_END, KIND_MIDDLE, KIND_END]);
    assert_eq!(a.undo(), 0);
    assert_eq!(a.undo(), 0);
    assert!(a.bus_first_off(b) && kinds(&a, b) == vec![KIND_MIDDLE, KIND_END]);
}

#[test]
fn stops_by_hand_clear_the_automatic_ones_and_keep_through_undo_a_redraw_and_a_save() {
    let bits = |a: &TrackApi, b: u32| stops(a, b).iter().flatten().map(|v| v.to_bits()).collect::<Vec<_>>();
    let kinds = |a: &TrackApi, b: u32| stops(a, b).iter().map(|c| c[4] as u8).collect::<Vec<_>>();
    let mut a = api();
    let (_, st) = rail(&mut a, 20, 2000.0);
    let b = a.new_line_id();
    let route = [-500.0, 100.0, 1.0, 20_500.0, 100.0, 3.0];
    assert_eq!(a.set_bus_line(b, &route, 480, 600, 1200, 0, "Hand".into()), 0, "{}", a.issues());
    let auto_bits = bits(&a, b);
    let auto_trip = a.stop_times(b, 0, 0);
    let plain_save = a.save();
    assert!(!plain_save.windows(4).any(|w| w == b"LBH1"), "nobody placed stops: no block");

    // the ends alone, one long hop, running fast
    assert_eq!(a.set_bus_hand(b), 0, "{}", a.issues());
    assert!(a.bus_hand(b));
    assert_eq!(kinds(&a, b), vec![KIND_END, KIND_END]);
    assert!(a.bus_street(b).is_empty());
    let one_hop = *a.stop_times(b, 0, 0).last().unwrap();
    assert!(one_hop < 0.5 * auto_trip.last().unwrap(), "{one_hop} against {auto_trip:?}");
    assert_eq!(a.bus_reach(b).len() / 6, st.len(), "every station stays in reach");

    // near a station is the station; elsewhere it is a stop where the click was, 400 m of route each way
    assert_eq!(a.set_bus_stop(b, 6120.0, 90.0, true), 0, "{}", a.issues());
    assert_eq!(a.set_bus_stop(b, 9000.0, 50.0, true), 0, "{}", a.issues());
    let s = stops(&a, b);
    assert_eq!(s.iter().map(|c| c[4] as u8).collect::<Vec<_>>(), vec![KIND_END, KIND_STATION, KIND_MIDDLE, KIND_END], "{s:?}");
    assert_eq!(s[1][5], st[3] as f64);
    assert!((s[2][1] - 9000.0).abs() < 1e-6 && (s[2][2] - 100.0).abs() < 1e-6, "on the route: {s:?}");
    assert!((s[2][6] - 9100.0).abs() < 9100.0 * 1e-6 && (s[2][7] - 9900.0).abs() < 9900.0 * 1e-6, "{s:?}");
    assert!(s[0][6] == 0.0 && (s[0][7] - 400.0).abs() < 1e-6, "{s:?}");
    let two = bits(&a, b);

    // on top of a stop or an end, nothing changes and no undo step is made
    assert_eq!(a.set_bus_stop(b, 9020.0, 100.0, true), 0);
    assert_eq!(a.set_bus_stop(b, -480.0, 100.0, true), 0);
    assert_eq!(a.set_bus_stop(b, 20_500.0, 100.0, false), 0);
    assert_eq!(bits(&a, b), two);
    assert_eq!(a.undo(), 0);
    assert_eq!(stops(&a, b).len(), 3, "the last real edit went");
    assert_eq!(a.redo(), 0);
    assert_eq!(bits(&a, b), two);

    // a click on a stop takes it out, and all of a station's points with it
    let at = s[1].clone();
    assert_eq!(a.set_bus_stop(b, at[1], at[2], false), 0, "{}", a.issues());
    assert_eq!(kinds(&a, b), vec![KIND_END, KIND_MIDDLE, KIND_END]);
    assert_eq!(a.undo(), 0);
    assert_eq!(bits(&a, b), two);

    // a copy has them; a redraw keeps those it still passes, on the new route
    let copy = a.new_line_id();
    assert_eq!(a.copy_line(b, copy, "Copy".into(), None, None, None), 0, "{}", a.issues());
    a.settle_owed();
    assert_eq!(bits(&a, copy).len(), bits(&a, b).len());
    assert!(a.bus_hand(copy));
    assert_eq!(a.remove_line(copy), 0);
    assert_eq!(a.set_bus_route(b, &[-500.0, 150.0, 1.0, 10_500.0, 150.0, 3.0]), 0, "{}", a.issues());
    assert_eq!(kinds(&a, b), vec![KIND_END, KIND_STATION, KIND_MIDDLE, KIND_END]);
    assert_eq!(a.undo(), 0);
    assert_eq!(a.set_bus_route(b, &[-500.0, 100.0, 1.0, 7000.0, 100.0, 3.0]), 0, "{}", a.issues());
    assert_eq!(kinds(&a, b), vec![KIND_END, KIND_STATION, KIND_END], "the stop at 9 km is off the new road");
    assert_eq!(a.undo(), 0);
    assert_eq!(bits(&a, b), two);

    // a save keeps them
    let bytes = a.save();
    assert!(bytes.windows(4).any(|w| w == b"LBH1"));
    let mut c = api();
    assert!(c.load(&bytes));
    assert!(c.bus_hand(b));
    assert_eq!(bits(&c, b), two);
    assert_eq!(c.save(), bytes, "bit for bit");

    // a save from before has none, and loads as it did
    assert!(c.load(&plain_save));
    assert!(!c.bus_hand(b));
    assert_eq!(bits(&c, b), auto_bits);
    assert_eq!(c.save(), plain_save);

    // leaving goes back to the automatic stops; a spacing is another way out
    assert_eq!(a.set_bus_spacing(b, 0.0), 0, "{}", a.issues());
    assert!(!a.bus_hand(b));
    assert_eq!(bits(&a, b), auto_bits);
    // T-2939: choosing By hand again gives the stops back; a redraw in between keeps those still on the route
    assert_eq!(a.set_bus_hand(b), 0);
    assert_eq!(bits(&a, b), two, "the placed stops came back");
    assert_eq!(a.set_bus_spacing(b, 0.0), 0);
    assert_eq!(a.set_bus_route(b, &[-500.0, 100.0, 1.0, 7000.0, 100.0, 3.0]), 0, "{}", a.issues());
    assert_eq!(a.set_bus_hand(b), 0);
    assert_eq!(kinds(&a, b), vec![KIND_END, KIND_STATION, KIND_END], "the stop at 9 km is off the new road");
    assert_eq!(a.undo(), 0);
    assert_eq!(a.undo(), 0);
    assert_eq!(a.undo(), 0);
    assert_eq!(a.set_bus_spacing(b, 5000.0), 0);
    assert!(!a.bus_hand(b) && a.bus_spacing(b) == 5000.0);
    // only a by-hand line takes a placed stop
    assert_eq!(a.set_bus_stop(b, 9000.0, 100.0, true), 1);
}

#[test]
fn a_route_laid_along_roads_counts_its_drawn_length_and_keeps_its_corners() {
    let mut a = api();
    let b = a.new_line_id();
    // corner, road, road+corner, then a straight stretch to the last corner: 1000 m of road at 1.0
    // and 500 m straight at 1.2
    let route = [0.0, 0.0, 1.0, 500.0, 0.0, 2.0, 1000.0, 0.0, 3.0, 1000.0, 500.0, 1.0];
    assert_eq!(a.set_bus_line(b, &route, 480, 600, 1200, 0, "R".into()), 0, "{}", a.issues());
    let road = 1000.0 + 500.0 * ROAD_FACTOR;
    assert!((a.bus_road_m(b) - road).abs() < 1e-6);
    assert!((a.bus_quote(u32::MAX, &route)[0] - road).abs() < 1e-6);
    assert_eq!(a.bus_route(b), [vec![0.0], route.to_vec()].concat());
    // a bus is drawn along it, at road metres
    let (x, y) = a.w.svc.position(&a.w.net, b, 0, 1000.0 + 120.0);
    assert!((x - 1000.0).abs() < 1e-6 && (y - 100.0).abs() < 1e-6, "{x} {y}");
    let saved = a.save();
    assert!(a.load(&saved));
    assert_eq!(a.bus_route(b), [vec![0.0], route.to_vec()].concat());
    // drawn again straight: the same corners cost more
    let straight = [0.0, 0.0, 1.0, 1000.0, 0.0, 1.0, 1000.0, 500.0, 1.0];
    assert_eq!(a.set_bus_route(b, &straight), 0, "{}", a.issues());
    assert!((a.bus_road_m(b) - 1500.0 * ROAD_FACTOR).abs() < 1e-6);
}

#[test]
fn a_long_road_route_is_thinned_for_demand_and_still_covers_its_ends() {
    let mut a = api();
    let b = a.new_line_id();
    // 8 km along x with a point every 20 m, 0.5 m of wobble: 400 points
    let mut route = vec![];
    for i in 0..=400 {
        route.extend([i as f64 * 20.0, if i % 2 == 0 { 0.0 } else { 0.5 }, if i == 0 || i == 400 { 3.0 } else { 2.0 }]);
    }
    assert_eq!(a.set_bus_line(b, &route, 480, 600, 1200, 0, "L".into()), 0, "{}", a.issues());
    let c = a.bus_catches(b);
    let mut k = 0;
    while k < c.len() {
        let n = c[k] as usize;
        assert!(n <= 4, "a stretch of 2 km straight within 15 m keeps few points, got {n}");
        k += 1 + 2 * n;
    }
    assert!((a.bus_road_m(b) - 8000.0).abs() < 5.0);
}

/// T-1577: a pack's street speeds slow a bus where its zones are dense, time its trip again and
/// need more buses at the same headway; they outlive a load.
#[test]
fn a_bus_in_dense_streets_runs_slower_and_needs_more_buses() {
    let mut a = api();
    let b = a.new_line_id();
    // 6 km of straight route east from the origin: 7.2 km of road, timed as open country
    assert_eq!(a.set_bus_line(b, &[0.0, 0.0, 1.0, 6000.0, 0.0, 1.0], 480, 600, 1200, 0, "B".into()), 0, "{}", a.issues());
    let road = 6000.0 * ROAD_FACTOR;
    let flat = *a.stop_times(b, 0, 0).last().unwrap();
    assert!((flat - bus::Pace::default().auto_time(0.0, road)).abs() < 1e-6);
    let buses = a.w.svc.lines[b as usize].trains[0];
    // a pack at the same origin: one zone of 2 km squares from x = -1 km, three squares, the first
    // two dense (about 100,000 homes and jobs a km2), the third open
    let (pop, jobs) = ([30_000.0f32, 30_000.0, 50.0], [20_000.0f32, 20_000.0, 5.0]);
    assert_eq!(a.add_pack_streets(2000.0, -1000.0, -1000.0, 3, 1, &pop, &jobs, &[0, 1], &[0, 1, 2], &[0, 0, 0], &[], &[1, 1, 1], 0.0, 0.0), -1);
    assert!(a.add_pack_streets(2000.0, -1000.0, -1000.0, 3, 1, &pop, &jobs, &[0, 1, 2], &[0, 1, 2], &[0, 0, 0], &[], &[1, 1, 1], 0.0, 0.0) >= 0);
    let slow = *a.stop_times(b, 0, 0).last().unwrap();
    // the first 3 km of ground (3.6 km of road) in the bus lane, the rest at open country's bus speed, and 18 stops
    let want = 3600.0 / (crate::track::streets::BUS_LANE_KMH / 3.6) + 3600.0 / (crate::track::streets::bus_kmh(44.0) / 3.6) + 18.0 * 28.0;
    assert!(slow > flat && (slow - want).abs() < 0.04 * want, "{flat} {slow} {want}");
    assert!(a.w.svc.lines[b as usize].trains[0] >= buses);
    // the way back is as long
    let back = *a.stop_times(b, 1, 0).last().unwrap();
    assert!((back - slow).abs() < 1e-6, "{back} {slow}");
    // kept across a load
    let saved = a.save();
    assert!(a.load(&saved));
    assert!((*a.stop_times(b, 0, 0).last().unwrap() - slow).abs() < 1e-6);
}

/// T-3704: a bus line uses no track, so no capacity resource names it; a change to its buses or its
/// headway still settles into the buses an hour it runs, on every edit.
fn a_built_bus() -> (TrackApi, u32) {
    let mut a = api();
    let b = a.new_line_id();
    assert_eq!(a.set_bus_line(b, &[0.0, 0.0, 1.0, 6000.0, 0.0, 1.0], 480, 900, 1800, 0, "B".into()), 0, "{}", a.issues());
    assert_eq!(a.construct_line(b), 0, "{}", a.issues());
    (a, b)
}

/// T-4272: the cars a station click's services buy are named by what they are: a bus line already short of buses
/// buys buses once the click's services are worked out, and the notice's noun says buses, though no line's own buses rose.
#[test]
fn buses_bought_after_a_click_are_named_as_buses() {
    let (mut a, _) = a_built_bus();
    let ends = [0.0, 0.0, 0.0, 3000.0, -1.0, 0.0, 0.0, 6000.0, 3000.0, -1.0];
    assert_eq!(a.add_route(&ends, &[], 2, false), 0, "{}", a.issues());
    let e = a.route_pieces[0];
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let need = cars_needed(&a.w);
    assert!(need[2] > 0, "the bus line runs buses");
    a.fleet[2] = need[2] - 1;
    assert_eq!(a.add_station(2, e, 3000.0, 3000.0, 200, String::new()), 0, "{}", a.issues());
    assert!(a.owes(), "answered before its services");
    assert!(a.settle_owed());
    assert_eq!(a.fleet[2], need[2], "the bus bought");
    assert_eq!(a.take_bought_vehicle(), 3, "buses");
}

#[test]
fn a_bus_lines_rate_follows_its_buses() {
    let (mut a, b) = a_built_bus();
    let trip = a.w.svc.lines[b as usize].round_trip[0];
    for n in [1u32, 2, 4, 8, 12, 20, 4, 2] {
        assert_eq!(a.set_train_counts(b, n, 3, 2), 0, "{}", a.issues());
        let tph = a.w.net.line_tph[b as usize][0] as f64;
        assert!((tph - n as f64 * 3600.0 / trip).abs() < 0.01, "{n} buses: {tph} an hour over a {trip} s round trip");
    }
}

#[test]
fn a_bus_lines_rate_follows_its_headway() {
    let (mut a, b) = a_built_bus();
    for h in [600u32, 300, 1200, 240, 120] {
        assert_eq!(a.set_auto_headway(b, h, 900, 1800), 0, "{}", a.issues());
        let tph = a.w.net.line_tph[b as usize][0] as f64;
        assert!((tph - 3600.0 / h as f64).abs() < 0.01, "a {h} s headway runs {tph} an hour");
    }
}

/// T-4052: a bus stop holds what a bus's length of pavement holds (`BUS_STOP_WAITING`), as a platform side holds
/// `WAITING_CAP`: with a bus every 2 minutes and three times their room coming all morning, its queue stays within it,
/// and the riders the day's buses left at the stop stay under 1.5 a rider carried, as a station's do.
#[test]
fn a_crowded_bus_stop_holds_a_bus_stops_crowd() {
    use crate::track::boarding::{BUS_STOP_WAITING, DAY, PERIODS};
    let (mut a, b) = a_built_bus();
    assert_eq!(a.set_auto_headway(b, 120, 900, 1800), 0, "{}", a.issues());
    let n = a.w.svc.lines[b as usize].runs[0].stop_s.len();
    assert!(n >= 3 && (0..n).all(|k| a.w.svc.lines[b as usize].waiting_cap(&a.w.net, 0, k) == BUS_STOP_WAITING), "{n} stops");
    // run 0's riders board at its first stop for its last: 30 full buses an hour all morning
    let per_hour = [30.0 * BUS_CRUSH as f32, 100.0, 100.0, 100.0, 10.0];
    let (mut riders, mut come) = (vec![1.0f32; PERIODS], vec![]);
    riders.extend([b as f32, n as f32, n as f32]);
    riders.extend([0.0; 2 * PERIODS]);
    come.extend([b as f32, n as f32, n as f32]);
    for (p, &(h0, h1)) in PERIOD_HOURS.iter().enumerate() {
        let x = per_hour[p] * (h1 - h0) as f32;
        let (mut on, mut off, mut came) = (vec![0.0f32; 2 * n], vec![0.0f32; 2 * n], vec![0.0f32; 2 * n]);
        (on[0], off[n - 1], came[0]) = (x, x, if p == 0 { 3.0 * x } else { x });
        riders.extend(on.into_iter().chain(off));
        come.extend(came);
    }
    a.set_riders(riders, 0);
    a.set_arrivals(come, 0);
    a.boarding.ensure(&a.w.net, &a.w.svc);
    let ra = &a.boarding.accounts[0][b as usize].as_ref().unwrap().runs[0];
    let most = (0..ra.trains.deps.len()).map(|j| ra.queues.q_after(j * n)).fold(0.0f32, f32::max) as f64;
    assert!(most > 0.0 && most <= BUS_STOP_WAITING - BUS_CRUSH + 1e-3, "{most} waiting as a bus leaves");
    let v = a.boarding.today(&a.w.net, &a.w.svc, 2.0 * DAY + 23.999 * 3600.0);
    let (carried, left) = (v[3], v[5]);
    assert!(left > 0.0 && left <= 1.5 * carried, "{left} left behind, {carried} carried");
}

/// T-4052 stage 2: the riders full buses leave at a stop count once each, however many buses they miss, and riders
/// turned away by a full stop are not counted. A bus every 2 minutes fills at its first stop for its last but for
/// room for 30 at its second, where three times that come all morning: the stop holds 200, so a rider who joins waits
/// through about six buses, and two in three who come are turned away. The past 24 hours' riders left at the stop are
/// about the morning's boarders there (counting each bus's newcomers up to the queue it left, as before, made it 3x).
#[test]
fn riders_left_at_a_bus_stop_count_once_each() {
    use crate::track::boarding::{BUS_STOP_WAITING, DAY, PERIODS};
    let (mut a, b) = a_built_bus();
    assert_eq!(a.set_auto_headway(b, 120, 900, 1800), 0, "{}", a.issues());
    let n = a.w.svc.lines[b as usize].runs[0].stop_s.len();
    assert!(n >= 3 && a.w.svc.lines[b as usize].waiting_cap(&a.w.net, 0, 1) == BUS_STOP_WAITING, "{n} stops");
    let (mut riders, mut come) = (vec![1.0f32; PERIODS], vec![]);
    riders.extend([b as f32, n as f32, n as f32]);
    riders.extend([0.0; 2 * PERIODS]);
    come.extend([b as f32, n as f32, n as f32]);
    for (p, &(h0, h1)) in PERIOD_HOURS.iter().enumerate() {
        let hours = (h1 - h0) as f32;
        // the rest of the day, no more than the fewer buses then take
        let calm = [0.0, 100.0, 100.0, 20.0, 10.0][p] * hours;
        let (first, second) = if p == 0 { (30.0 * (BUS_CRUSH as f32 - 30.0) * hours, 30.0 * 30.0 * hours) } else { (calm, calm) };
        let (mut on, mut off, mut came) = (vec![0.0f32; 2 * n], vec![0.0f32; 2 * n], vec![0.0f32; 2 * n]);
        (on[0], on[1], off[n - 1]) = (first, second, first + second);
        (came[0], came[1]) = (first, if p == 0 { 3.0 * second } else { second });
        riders.extend(on.into_iter().chain(off));
        come.extend(came);
    }
    a.set_riders(riders, 0);
    a.set_arrivals(come, 0);
    a.boarding.ensure(&a.w.net, &a.w.svc);
    let ra = &a.boarding.accounts[0][b as usize].as_ref().unwrap().runs[0];
    // the second stop's boarders, those of buses leaving it in the morning
    let morning: f64 = (0..ra.trains.deps.len())
        .filter(|&j| { let t = (ra.trains.deps[j] + ra.stop_dep_of(j)[1]).rem_euclid(DAY); t >= 6.0 * 3600.0 && t < 10.0 * 3600.0 })
        .map(|j| (ra.load[j * n + 1] - ra.load[j * n]) as f64)
        .sum();
    // nobody waits at the first stop; the second holds its 200, the next buses' room for 30 each
    let most = |k: usize| (0..ra.trains.deps.len()).map(|j| ra.queues.q_after(j * n + k)).fold(0.0f32, f32::max) as f64;
    assert!(most(0) == 0.0 && (most(1) - (BUS_STOP_WAITING - 30.0)).abs() < 5.0, "{} {}", most(0), most(1));
    assert!((morning - 4.0 * 900.0).abs() < 0.05 * 3600.0, "{morning} boarded in the morning");
    let v = a.boarding.past_day(&a.w.net, &a.w.svc, 2.0 * DAY + 12.0 * 3600.0);
    let (carried, left) = (v[3], v[5]);
    // each morning boarder there but the first bus's was left behind once, and those still waiting as the morning ends
    // (the 170 its last bus leaves, and the first midday riders behind them) once too
    assert!(left > morning && left < morning + 300.0, "{left} left behind against {morning} who boarded in the morning");
    // the turned away (no one waits 90 minutes here), nearly twice as many, are not among them
    assert!(ra.gave_up > 1.5 * left, "{} turned away, {left} left behind", ra.gave_up);
    assert!(left < carried && left <= ra.arrived - ra.gave_up, "{left} {carried}");
    // T-4232: the riders who came to the stops (the block's slot after the line's trains and crowding) are the day's
    // arrivals, turned away included, each once: boarded plus left behind counts those who boarded later twice
    let came = v[8 + 2 * v[7] as usize + n + 6];
    assert!((came - ra.arrived).abs() < 1e-6 * ra.arrived && came > left, "{came} came, {} arrived, {left} left behind", ra.arrived);    // the day's count by hour (`line_summary`) and the past 24 hours' (the issues row and the line panel) agree
    let day = a.boarding.line_summary_day(&a.w.svc, b as usize, 0)[2];
    assert!((day - left).abs() < 1e-4 * left, "{day} in the day, {left} in the past 24 hours");
}

/// T-3767: a bus line sets five rows as a rail line does: made in a game of five, its midday and
/// afternoon start at its high headway; a midday headway or count edit moves the midday's rate at once
/// (T-3704), and only the midday's running cost.
#[test]
fn a_bus_line_runs_five_periods() {
    let mut a = api();
    assert_eq!(a.set_game_periods(5), 0, "{}", a.issues());
    let b = a.new_line_id();
    assert_eq!(a.set_bus_line(b, &[0.0, 0.0, 1.0, 6000.0, 0.0, 1.0], 480, 900, 1800, 0, "B".into()), 0, "{}", a.issues());
    assert_eq!(a.construct_line(b), 0, "{}", a.issues());
    assert_eq!(a.line_period_count(b), 5);
    assert_eq!(a.line_row_headways(b), vec![480, 480, 480, 900, 1800]);
    let tph = |a: &TrackApi, s: usize| a.w.net.line_tph[b as usize][s] as f64;
    assert!((tph(&a, 1) - 7.5).abs() < 0.01, "midday at high's 8 minutes: {}", tph(&a, 1));
    let cost = |a: &TrackApi| (0..5).map(|k| run_hour(a, k)).collect::<Vec<_>>();
    let before = cost(&a);
    assert_eq!(a.set_line_row_headways(b, vec![480, 1200, 480, 900, 1800]), 0, "{}", a.issues());
    assert!((tph(&a, 1) - 3.0).abs() < 0.01 && (tph(&a, 0) - 7.5).abs() < 0.01 && (tph(&a, 2) - 7.5).abs() < 0.01, "a 20 minute midday: {:?}", a.w.net.line_tph[b as usize]);
    let after = cost(&a);
    assert!(after[1] < before[1] && [0, 2, 3, 4].iter().all(|&k| after[k] == before[k]), "only midday's cost moves: {before:?} {after:?}");
    // its buses by count, then a midday count of its own
    assert_eq!(a.clear_auto_headway(b), 0, "{}", a.issues());
    let trip = a.w.svc.lines[b as usize].round_trip[1];
    let mut t = a.line_row_trains(b);
    t[1] = 1;
    assert_eq!(a.set_line_row_trains(b, t.clone()), 0, "{}", a.issues());
    assert!((tph(&a, 1) - 3600.0 / trip).abs() < 0.01, "one midday bus over a {trip} s round trip: {}", tph(&a, 1));
    t[1] = 3;
    assert_eq!(a.set_line_row_trains(b, t), 0, "{}", a.issues());
    assert!((tph(&a, 1) - 3.0 * 3600.0 / trip).abs() < 0.01, "three midday buses: {}", tph(&a, 1));
}

/// T-3767: a bus line follows the game's hours: the morning from 5 puts an hour of its 5 minute
/// morning into the night's slot, (5 x 3 + 12) / 6 = 4.5 an hour (hours_tests `t3542_morning_from_five`).
#[test]
fn a_bus_line_follows_the_games_hours() {
    let mut a = api();
    assert_eq!(a.set_game_periods(5), 0, "{}", a.issues());
    let b = a.new_line_id();
    assert_eq!(a.set_bus_line(b, &[0.0, 0.0, 1.0, 6000.0, 0.0, 1.0], 300, 900, 1200, 0, "B".into()), 0, "{}", a.issues());
    assert_eq!(a.construct_line(b), 0, "{}", a.issues());
    assert!((a.w.net.line_tph[b as usize][4] - 3.0).abs() < 1e-3);
    assert_eq!(a.set_game_hours(vec![5, 10, 16, 20, 24]), 0, "{}", a.issues());
    assert_eq!(a.line_hours(b), vec![5, 10, 16, 20, 24]);
    let night = a.w.net.line_tph[b as usize][4];
    assert!((night - 4.5).abs() < 1e-3, "night slot {night} against 4.5");
    // its own periods and hours, as a rail line's
    assert_eq!(a.set_line_periods(b, 4), 0, "{}", a.issues());
    assert_eq!((a.line_period_count(b), a.line_periods_own(b)), (4, 4));
    assert_eq!(a.set_line_hours(b, vec![6, 10, 16, 20, 24]), 0, "{}", a.issues());
    assert_eq!(a.line_hours_own(b), vec![6, 10, 16, 20, 24]);
    assert!((a.w.net.line_tph[b as usize][4] - 3.0).abs() < 1e-3);
}

/// T-3767: a save from before bus lines followed the game's rows (level 28) loads with its bus lines
/// on three rows of their own at the default hours, as it ran; one of this level follows the game.
#[test]
fn an_older_saves_bus_lines_keep_three_rows() {
    let mut a = api();
    let b = a.new_line_id();
    assert_eq!(a.set_bus_line(b, &[0.0, 0.0, 1.0, 6000.0, 0.0, 1.0], 480, 900, 1800, 0, "B".into()), 0, "{}", a.issues());
    assert_eq!(a.construct_line(b), 0, "{}", a.issues());
    assert_eq!(a.set_game_periods(5), 0, "{}", a.issues());
    assert_eq!(a.set_game_hours(vec![5, 10, 16, 20, 24]), 0, "{}", a.issues());
    let saved = a.save();
    assert!(a.load(&saved));
    assert_eq!((a.line_period_count(b), a.line_periods_own(b), a.line_hours(b)), (5, 0, vec![5, 10, 16, 20, 24]));
    let was = &a.mend.was[b as usize];
    assert!(was.rows.is_empty() && was.len == [None; 2], "the update card compares no bus line's buses or route");
    a.set_load_level(crate::track::save::OLD_BUS_ROWS);
    assert!(a.load(&saved));
    assert_eq!((a.line_period_count(b), a.line_periods_own(b), a.line_hours(b)), (3, 3, CUTS_DEFAULT.iter().map(|&c| c as u32).collect::<Vec<_>>()));
    assert_eq!(a.line_row_headways(b), vec![480, 900, 1800]);
    // a game of three rows at the default hours is left as it was
    let mut c = api();
    let b = c.new_line_id();
    assert_eq!(c.set_bus_line(b, &[0.0, 0.0, 1.0, 6000.0, 0.0, 1.0], 480, 900, 1800, 0, "B".into()), 0, "{}", c.issues());
    let saved = c.save();
    c.set_load_level(crate::track::save::OLD_BUS_ROWS);
    assert!(c.load(&saved));
    assert_eq!(c.line_periods_own(b), 0);
    assert_eq!(c.save(), saved);
}

/// T-3907: a BRT line runs at no less than its floor along its whole route, costs `BRT_COST_PER_KM` a road-km when its
/// lanes are constructed (T-3944: put in the blueprint first; nothing back when switched off or undone), upkeeps at `UPKEEP_BRT_KM`, is kept by a save and a
/// redraw, and a planned line's BRT is in the blueprint.
#[test]
fn a_brt_line_runs_at_its_floor_is_paid_for_saved_and_undone() {
    use crate::track::streets::{bus_kmh, lane_kmh};
    let mut a = api();
    let b = a.new_line_id();
    assert_eq!(a.set_bus_line(b, &[0.0, 0.0, 1.0, 6000.0, 0.0, 1.0], 480, 600, 1200, 0, "B".into()), 0, "{}", a.issues());
    let road = 6000.0 * ROAD_FACTOR;
    // the first 3.6 km of road dense, the rest open country (as `a_bus_in_dense_streets_runs_slower_and_needs_more_buses`)
    let (pop, jobs) = ([30_000.0f32, 30_000.0, 50.0], [20_000.0f32, 20_000.0, 5.0]);
    assert!(a.add_pack_streets(2000.0, -1000.0, -1000.0, 3, 1, &pop, &jobs, &[0, 1, 2], &[0, 1, 2], &[0, 0, 0], &[], &[1, 1, 1], 0.0, 0.0) >= 0);
    let time = |a: &TrackApi| *a.stop_times(b, 0, 0).last().unwrap();
    let plain = time(&a);
    let want_plain = 3600.0 / (crate::track::streets::BUS_LANE_KMH / 3.6) + 3600.0 / (bus_kmh(44.0) / 3.6) + 18.0 * 28.0;
    assert!((plain - want_plain).abs() < 0.04 * want_plain, "{plain} {want_plain}");
    // planned: switching on is free now and in the blueprint as its own row (kind 16)
    let cash = a.cash();
    assert_eq!(a.set_bus_brt(b, true), 0, "{}", a.issues());
    assert!(a.bus_brt(b) && a.cash() == cash);
    // in town: the dense 3.6 km of road, where a plain bus is under BRT's floor; open country's 37.4 is not
    let town = a.bus_town_m(b);
    assert!((town - 3600.0).abs() <= 100.0, "{town}");
    let rows = a.w.net.blueprint_cost_items();
    let brt_row = rows.chunks_exact(7).find(|r| r[0] == 16.0).expect("a BRT row");
    assert!((brt_row[5] - town).abs() < 1e-6 && (brt_row[6] - town / 1000.0 * BRT_COST_PER_KM).abs() < 1e-6, "{brt_row:?}");
    assert!((a.w.net.total_cost() - a.w.net.built_cost() - rows.chunks_exact(7).map(|r| r[6]).sum::<f64>()).abs() < 1e-8);
    // the dense streets rise from 25 to BRT's floor; open country's 37.4 is over it and stays
    let brt = time(&a);
    let want = 3600.0 / (lane_kmh(true) / 3.6) + 3600.0 / (bus_kmh(44.0).max(lane_kmh(true)) / 3.6) + 18.0 * 28.0;
    assert!((brt - want).abs() < 0.04 * want && brt < plain, "{brt} {want} {plain}");
    // off again, constructed plain, then on: T-3944, in the blueprint, free and no faster, its lanes drawn as new
    assert_eq!(a.set_bus_brt(b, false), 0);
    assert_eq!(a.construct_line(b), 0, "{}", a.issues());
    let cash = a.cash();
    assert!((time(&a) - plain).abs() < 1e-6);
    assert!(a.bus_lane_marks(b).is_empty());
    assert_eq!(a.set_bus_brt(b, true), 0, "{}", a.issues());
    assert!(a.cash() == cash && !a.bus_brt(b) && a.bus_brt_bp(b) && (time(&a) - plain).abs() < 1e-6);
    let rows = a.w.net.blueprint_cost_items();
    assert!(rows.chunks_exact(7).any(|r| r[0] == 16.0 && (r[5] - town).abs() < 1e-6), "{rows:?}");
    assert!((a.line_build_cost(b) - town / 1000.0 * BRT_COST_PER_KM).abs() < 1e-6, "{}", a.line_build_cost(b));
    let marks = a.bus_lane_marks(b);
    assert!(marks[0] == 0.0 && marks[1] >= 2.0 && marks.len() == 2 + 2 * marks[1] as usize, "{marks:?}");
    // the blueprint is saved (`LBQ1`) and taken out free in one undo step
    let saved = a.save();
    assert!(saved.windows(4).any(|w| w == b"LBQ1"));
    assert!(a.load(&saved) && a.bus_brt_bp(b) && !a.bus_brt(b));
    assert_eq!(a.set_bus_brt(b, false), 0);
    assert!(!a.bus_brt_bp(b) && a.w.net.blueprint_cost_items().chunks_exact(7).all(|r| r[0] != 16.0));
    assert_eq!(a.undo(), 0, "{}", a.issues());
    assert!(a.bus_brt_bp(b) && a.cash() == cash);
    // Construct pays the rise in built value and the buses run faster
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert!((cash - a.cash() - town / 1000.0 * BRT_COST_PER_KM).abs() < 1e-6, "{}", cash - a.cash());
    assert!(a.bus_brt(b) && !a.bus_brt_bp(b) && (time(&a) - brt).abs() < 1e-6);
    assert!(a.bus_lane_marks(b)[0] == 2.0);
    // the upkeep: street tram track's a road-km in town, a plain route's out of town
    let up = a.upkeep();
    assert_eq!(UPKEEP_BRT_KM, UPKEEP_GROUND_KM * TrackKind::StreetTram.spec().upkeep);
    assert!((up[5] - ((road - town) * UPKEEP_BUS_KM + town * UPKEEP_BRT_KM) / 1000.0 * ECONOMY / 1e6).abs() < 1e-9, "{up:?}");
    // saved and loaded (`LBR1`), no blueprint block
    let saved = a.save();
    assert!(saved.windows(4).any(|w| w == b"LBR1") && !saved.windows(4).any(|w| w == b"LBQ1"));
    assert!(a.load(&saved));
    assert!(a.bus_brt(b) && (time(&a) - brt).abs() < 1e-6);
    // one undo step: off, nothing back; redo: on, nothing charged again
    let cash = a.cash();
    assert_eq!(a.set_bus_brt(b, false), 0);
    assert!(!a.bus_brt(b) && a.cash() == cash && (time(&a) - plain).abs() < 1e-6);
    assert!(a.can_undo());
    assert_eq!(a.undo(), 0, "{}", a.issues());
    assert!(a.bus_brt(b) && a.cash() == cash && (time(&a) - brt).abs() < 1e-6);
    assert_eq!(a.redo(), 0, "{}", a.issues());
    assert!(!a.bus_brt(b) && a.cash() == cash);
    assert_eq!(a.undo(), 0);
    // a redraw keeps it
    assert_eq!(a.set_bus_route(b, &[0.0, 0.0, 1.0, 6500.0, 0.0, 1.0]), 0, "{}", a.issues());
    assert!(a.bus_brt(b));
    // a save with no BRT line writes no block and loads with none
    assert_eq!(a.set_bus_brt(b, false), 0);
    let plain_save = a.save();
    assert!(!plain_save.windows(4).any(|w| w == b"LBR1"));
    assert!(a.load(&plain_save) && !a.bus_brt(b));
}

/// T-3944: a constructed line on BRT: its lanes put in the blueprint, then constructed.
fn brt_on(a: &mut TrackApi, l: u32) {
    assert_eq!(a.set_bus_brt(l, true), 0, "{}", a.issues());
    assert_eq!(a.construct_line(l), 0, "{}", a.issues());
}

/// T-3378: two BRT lines on one road share its lanes: the second pays only its own road in town, run either way and
/// a carriageway apart; the lanes' upkeep is paid once, split between them; switching one off or deleting it costs
/// nothing; a planned line on constructed lanes adds nothing to the blueprint; and a save keeps it all.
#[test]
fn brt_lines_on_one_road_share_its_lanes() {
    let mut a = api();
    let (pop, jobs) = ([30_000.0f32, 30_000.0, 50.0], [20_000.0f32, 20_000.0, 5.0]);
    assert!(a.add_pack_streets(2000.0, -1000.0, -1000.0, 3, 1, &pop, &jobs, &[0, 1, 2], &[0, 1, 2], &[0, 0, 0], &[], &[1, 1, 1], 0.0, 0.0) >= 0);
    let line = |a: &mut TrackApi, pts: &[f64]| {
        let l = a.new_line_id();
        assert_eq!(a.set_bus_line(l, pts, 480, 600, 1200, 0, "B".into()), 0, "{}", a.issues());
        assert_eq!(a.construct_line(l), 0, "{}", a.issues());
        l
    };
    let price = |m: f64| m / 1000.0 * BRT_COST_PER_KM;
    let l1 = line(&mut a, &[0.0, 0.0, 1.0, 6000.0, 0.0, 1.0]);
    // the other way, 10 m over, and on 500 m further west, in the dense streets too
    let l2 = line(&mut a, &[6000.0, 10.0, 1.0, -500.0, 10.0, 1.0]);
    let (t1, t2) = (a.bus_town_m(l1), a.bus_town_m(l2));
    assert!((t2 - t1 - 500.0 * ROAD_FACTOR).abs() <= 100.0, "{t1} {t2}");
    let cash = a.cash();
    brt_on(&mut a, l1);
    assert!((cash - a.cash() - price(t1)).abs() < 1e-6, "{}", cash - a.cash());
    // the second pays its 600 road-m west of the first, and its hover says so
    let lanes = a.bus_lanes(l2);
    assert!((lanes[0] - t2).abs() < 1e-6 && (lanes[1] - 500.0 * ROAD_FACTOR).abs() <= 100.0 && lanes[2] == 0.0, "{lanes:?}");
    let cash = a.cash();
    // T-3944: in the blueprint, the stretch on the first's lanes is drawn as shared
    assert_eq!(a.set_bus_brt(l2, true), 0, "{}", a.issues());
    let marks = a.bus_lane_marks(l2);
    let (mut k, mut kinds) = (0, vec![]);
    while k < marks.len() {
        kinds.push(marks[k]);
        k += 2 + 2 * marks[k + 1] as usize;
    }
    assert!(kinds.contains(&0.0) && kinds.contains(&1.0), "{kinds:?}");
    assert_eq!(a.construct_line(l2), 0, "{}", a.issues());
    let paid = cash - a.cash();
    assert!((paid - price(lanes[1])).abs() <= price(100.0) + 1e-6, "{paid} {lanes:?}");
    let union = a.w.net.brt_lane_m(true);
    assert!((union - t1 - lanes[1]).abs() <= 100.0, "{union}");
    // upkeep: the shared road once, half on each line's share; each line's own road at a plain route's rate
    let parts = a.w.net.brt_upkeep_m();
    assert!((parts[l1 as usize] + parts[l2 as usize] - union).abs() <= 100.0, "{parts:?} {union}");
    assert!((parts[l1 as usize] - 0.5 * t1).abs() <= 100.0, "{parts:?}");
    let road = a.bus_road_m(l1) + a.bus_road_m(l2);
    let want = ((road - parts[l1 as usize] - parts[l2 as usize]) * UPKEEP_BUS_KM + (parts[l1 as usize] + parts[l2 as usize]) * UPKEEP_BRT_KM) / 1000.0 * ECONOMY / 1e6;
    assert!((a.upkeep()[5] - want).abs() < 1e-9, "{} {want}", a.upkeep()[5]);
    // a planned third line on the first's road: no blueprint row for its lanes
    let l3 = a.new_line_id();
    assert_eq!(a.set_bus_line(l3, &[100.0, 0.0, 1.0, 2900.0, 0.0, 1.0], 480, 600, 1200, 0, "C".into()), 0, "{}", a.issues());
    assert_eq!(a.set_bus_brt(l3, true), 0, "{}", a.issues());
    let rows = a.w.net.blueprint_cost_items();
    assert!(rows.chunks_exact(7).filter(|r| r[0] == 16.0).all(|r| r[5] <= 100.0), "{rows:?}");
    assert!((a.w.net.total_cost() - a.w.net.built_cost() - rows.chunks_exact(7).map(|r| r[6]).sum::<f64>()).abs() < 1e-8);
    // a save keeps the sharing
    let built = a.w.net.built_cost();
    let saved = a.save();
    assert!(a.load(&saved));
    assert!((a.w.net.built_cost() - built).abs() < 1e-9);
    // off and deleted: nothing charged
    let cash = a.cash();
    assert_eq!(a.set_bus_brt(l1, false), 0, "{}", a.issues());
    assert_eq!(a.cash(), cash);
    brt_on(&mut a, l1);
    assert!(cash - a.cash() <= price(100.0) + 1e-6, "{}", cash - a.cash());
    let cash = a.cash();
    assert_eq!(a.remove_line(l1), 0, "{}", a.issues());
    assert_eq!(a.cash(), cash);
}

/// T-4381: a BRT lane has no buses-per-hour cap: lines sharing a road above 100 buses an hour each way run all
/// their buses on both weekdays and weekends, with no lane limit in `line_held`.
#[test]
fn brt_lane_has_no_bus_cap() {
    let mut a = api();
    let (pop, jobs) = ([30_000.0f32, 30_000.0, 50.0], [20_000.0f32, 20_000.0, 5.0]);
    assert!(a.add_pack_streets(2000.0, -1000.0, -1000.0, 3, 1, &pop, &jobs, &[0, 1, 2], &[0, 1, 2], &[0, 0, 0], &[], &[1, 1, 1], 0.0, 0.0) >= 0);
    // a bus every 50 s each: 72 an hour each way, 144 on the shared road
    let line = |a: &mut TrackApi, pts: &[f64]| {
        let l = a.new_line_id();
        assert_eq!(a.set_bus_line(l, pts, 50, 50, 50, 0, "B".into()), 0, "{}", a.issues());
        assert_eq!(a.construct_line(l), 0, "{}", a.issues());
        l
    };
    let l1 = line(&mut a, &[0.0, 0.0, 1.0, 2800.0, 0.0, 1.0]);
    let l2 = line(&mut a, &[-400.0, 10.0, 1.0, 2800.0, 10.0, 1.0]);
    let lev = a.w.net.period_slot()[0];
    let tph = |a: &TrackApi, l: u32| a.w.net.line_tph[l as usize][lev] as f64;
    let (p1, p2) = (tph(&a, l1), tph(&a, l2));
    assert!(p1 > 70.0 && p2 > 70.0, "{p1} {p2}");
    brt_on(&mut a, l1);
    brt_on(&mut a, l2);
    assert!((tph(&a, l1) - p1).abs() < 0.5 && (tph(&a, l2) - p2).abs() < 0.5, "{} {} vs {p1} {p2}", tph(&a, l1), tph(&a, l2));
    assert!(a.line_held(l1).iter().all(|&x| x == 0.0));
}

/// T-4382: a BRT line stops at every BRT station it passes, however close two are, on automatic stops and by hand.
#[test]
fn a_brt_line_stops_at_each_of_two_close_brt_stations() {
    let mut a = api();
    let b = a.new_line_id();
    assert_eq!(a.set_bus_line(b, &[0.0, 0.0, 1.0, 6000.0, 0.0, 1.0], 480, 600, 1200, 0, "B".into()), 0, "{}", a.issues());
    assert_eq!(a.construct_line(b), 0, "{}", a.issues());
    assert_eq!(a.set_bus_brt(b, true), 0, "{}", a.issues());
    let mut ids = vec![];
    for x in [3000.0, 3040.0, 3190.0] {
        assert_eq!(a.add_brt_station(x, 20.0, 0.0, "S".into()), 0, "{}", a.issues());
        ids.push(a.last_brt_station());
    }
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let at = |a: &TrackApi| stops(a, b).iter().filter(|c| c[5] >= 0.0).map(|c| c[5] as u32).collect::<Vec<_>>();
    assert_eq!(at(&a), ids, "automatic: {:?}", stops(&a, b));
    // by hand: a click at each station's place puts its stop on
    assert_eq!(a.set_bus_hand(b), 0);
    assert!(at(&a).is_empty());
    for x in [3000.0, 3040.0, 3190.0] {
        assert_eq!(a.set_bus_stop(b, x * 1.0, 0.0, true), 0, "{}", a.issues());
    }
    assert_eq!(at(&a), ids, "by hand: {:?}", stops(&a, b));
}

#[test]
fn old_manual_plain_bus_stops_keep_their_places() {
    let mut a = api();
    let (_, stations) = rail(&mut a, 8, 2000.0);
    let b = a.new_line_id();
    assert_eq!(a.set_bus_line(b, &[500.0, 100.0, 1.0, 7500.0, 100.0, 3.0], 480, 600, 1200, 0, "Hand".into()), 0);
    assert_eq!(a.set_bus_hand(b), 0);
    assert_eq!(a.construct_line(b), 0);
    for x in [3000.0, 4100.0] {
        assert_eq!(a.set_bus_stop(b, x, 100.0, true), 0);
    }
    let places = |a: &TrackApi| stops(a, b).iter().map(|s| (s[1], s[5])).collect::<Vec<_>>();
    let original = places(&a);
    assert_eq!(original[1], (3000.0, -1.0));
    assert_eq!(original[2], (4000.0, stations[2] as f64));
    for x in [3030.0, 4100.0, 5000.0] {
        assert_eq!(a.add_brt_station(x, 120.0, 0.0, "Road".into()), 0);
    }
    let road = a.last_brt_station();
    assert_eq!(a.construct_all(), 0);
    assert_ne!(places(&a), original);
    let saved = a.save();
    a.set_load_level(save::BUS_STATIONS_LEVEL - 1);
    assert!(a.load(&saved));
    assert_eq!(places(&a), original);
    assert_eq!(a.set_bus_stop(b, 5000.0, 100.0, true), 0);
    let now = places(&a);
    assert_eq!(now[3], (5000.0, road as f64));
    let saved = a.save();
    assert!(a.load(&saved));
    assert_eq!(places(&a), now);
}

#[test]
fn a_brt_station_serves_all_bus_lines() {
    let mut a = api();
    let line = |a: &mut TrackApi, y: f64| {
        let l = a.new_line_id();
        assert_eq!(a.set_bus_line(l, &[0.0, y, 1.0, 6000.0, y, 1.0], 480, 600, 1200, 0, "B".into()), 0, "{}", a.issues());
        assert_eq!(a.construct_line(l), 0, "{}", a.issues());
        l
    };
    let (p, b) = (line(&mut a, 0.0), line(&mut a, 5.0));
    assert_eq!(a.set_bus_brt(b, true), 0, "{}", a.issues());
    assert_eq!(a.add_brt_station(3000.0, 20.0, 0.0, "Mid".into()), 0, "{}", a.issues());
    let s = a.last_brt_station();
    assert!(a.is_brt_station(s) && a.brt_stations() == vec![s] && !a.is_port(s));
    // a blueprint row of its own, kind 17, at US$2M
    let rows = a.w.net.blueprint_cost_items();
    let row = rows.chunks_exact(7).find(|r| r[0] == 17.0).expect("a BRT station row");
    assert!(row[5] == 1.0 && row[6] == BRT_STATION_COST, "{row:?}");
    let cash = a.cash();
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert!((cash - a.cash() - BRT_STATION_COST).abs() < 1e-9, "{}", cash - a.cash());
    let at = |a: &TrackApi, l: u32| stops(a, l).iter().position(|c| c[5] == s as f64);
    for (l, y, stand, cap) in [(p, 0.0, bus::STREET_DWELL_S, 200.0), (b, 5.0, BRT_STATION_STOP_S, 667.0)] {
        let k = at(&a, l).expect("both lines stop there");
        let stop = &stops(&a, l)[k];
        assert_eq!((stop[1], stop[2], stop[4]), (3000.0, y, KIND_STATION as f64));
        let (arr, dep) = (a.stop_times(l, 0, 0), a.stop_departures(l, 0, 0));
        assert!((dep[k] - arr[k] - stand).abs() < 1e-6, "{} {}", arr[k], dep[k]);
        let hop = bus::Pace::default().brt(l == b).auto_time(stops(&a, l)[k - 1][3], stop[3]);
        let cost = crate::track::streets::BUS_STOP_S - (hop - (dep[k] - dep[k - 1]));
        assert!((cost - if l == b { 18.0 } else { 28.0 }).abs() < 1e-6, "{cost}");
        assert_eq!(a.w.svc.lines[l as usize].waiting_cap(&a.w.net, 0, k).round(), cap);
    }
    assert_eq!(a.set_bus_brt(p, true), 0, "{}", a.issues());
    assert!(a.bus_brt_bp(p) && at(&a, p).is_some());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert!(a.bus_brt(p) && at(&a, p).is_some());
    assert_eq!(a.set_bus_brt(p, false), 0, "{}", a.issues());
    assert!(at(&a, p).is_some());
    // T-4012: the waiting room is built in, so no upgrade is sold
    assert_ne!(a.set_station_upgrade(&[s], crate::track::upgrades::PARK_RIDE, true), 0);
    assert_ne!(a.set_station_upgrade(&[s], crate::track::upgrades::WAITING_ROOM, true), 0);
    // its own upkeep among the stations
    let up = a.upkeep();
    assert_eq!(up[4], 1.0, "{up:?}");
    assert!((up[2] - upkeep_rates().bus_station * ECONOMY / 1e6).abs() < 1e-9, "{up:?}");
    // saved and loaded
    let saved = a.save();
    assert!(saved.windows(4).any(|w| w == b"LBT1"));
    assert!(a.load(&saved));
    let s = a.brt_stations()[0];
    assert!(a.w.net.station_road(s) == Some(0.0) && at(&a, b).is_some() && at(&a, p).is_some());
    // removed as any station a bus passes is (its node with it): the line stops there no more
    assert_eq!(a.remove_station(s), 0, "{}", a.issues());
    // (its services worked out after its answer, as the clock worker does before its state: T-4272)
    a.settle_owed();
    assert!(a.brt_stations().is_empty() && !a.w.net.node_ok(s) && at(&a, b).is_none());
}

/// T-3944 on T-3378: a BRT station, built lanes and a blueprint's lanes, saved together. A level-35 save (the
/// station, no `LBQ1`) and an older one (`LBR1` only) load, the lanes of `LBR1` as built.
#[test]
fn brt_stations_and_blueprint_lanes_save_together() {
    let mut a = api();
    let line = |a: &mut TrackApi, y: f64| {
        let l = a.new_line_id();
        assert_eq!(a.set_bus_line(l, &[0.0, y, 1.0, 6000.0, y, 1.0], 480, 600, 1200, 0, "B".into()), 0, "{}", a.issues());
        assert_eq!(a.construct_line(l), 0, "{}", a.issues());
        l
    };
    let (built, bp) = (line(&mut a, 0.0), line(&mut a, 5.0));
    assert_eq!(a.set_bus_brt(built, true), 0, "{}", a.issues());
    assert_eq!(a.add_brt_station(3000.0, 20.0, 0.0, "Mid".into()), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert_eq!(a.set_bus_brt(bp, true), 0, "{}", a.issues());
    assert!(a.bus_brt(built) && !a.bus_brt_bp(built) && a.bus_brt_bp(bp) && !a.bus_brt(bp));
    let s = a.brt_stations()[0];
    let saved = a.save();
    let pos = |b: &[u8], t: &[u8; 4]| b.windows(4).rposition(|w| w == t);
    let (r, t, q) = (pos(&saved, b"LBR1").unwrap(), pos(&saved, b"LBT1").unwrap(), pos(&saved, b"LBQ1").unwrap());
    assert!(r < t && t < q, "LBQ1 follows LBT1: {r} {t} {q}");
    assert!(a.load(&saved));
    assert!(a.bus_brt(built) && a.bus_brt_bp(bp) && !a.bus_brt(bp) && a.brt_stations() == vec![s]);
    // a level-35 save: the station and the built lanes, no blueprint block
    assert!(a.load(&saved[..q]));
    assert!(a.bus_brt(built) && !a.bus_brt(bp) && !a.bus_brt_bp(bp) && a.brt_stations() == vec![s]);
    assert!(a.w.net.station_road(s) == Some(0.0));
    // an older save, `LBR1` lines with no station block: the lanes are as built
    assert!(a.load(&saved[..t]));
    assert!(a.bus_brt(built) && !a.bus_brt_bp(built) && a.brt_stations().is_empty());
}

/// T-4381: weekends on a shared BRT lane past 100 buses an hour also run uncapped.
#[test]
fn brt_lane_has_no_weekend_bus_cap() {
    let mut a = api();
    let (pop, jobs) = ([30_000.0f32, 30_000.0, 50.0], [20_000.0f32, 20_000.0, 5.0]);
    assert!(a.add_pack_streets(2000.0, -1000.0, -1000.0, 3, 1, &pop, &jobs, &[0, 1, 2], &[0, 1, 2], &[0, 0, 0], &[], &[1, 1, 1], 0.0, 0.0) >= 0);
    let line = |a: &mut TrackApi, pts: &[f64]| {
        let l = a.new_line_id();
        // Equal headways would share weekday service and leave no separate weekend rates to check.
        assert_eq!(a.set_bus_line(l, pts, 60, 60, 60, 0, "B".into()), 0, "{}", a.issues());
        assert_eq!(a.construct_line(l), 0, "{}", a.issues());
        l
    };
    let l1 = line(&mut a, &[0.0, 0.0, 1.0, 2800.0, 0.0, 1.0]);
    let l2 = line(&mut a, &[-400.0, 10.0, 1.0, 2800.0, 10.0, 1.0]);
    let lev = a.w.net.period_slot()[0];
    let rest = |a: &TrackApi, l: u32| a.w.net.line_tph_rest[l as usize][lev] as f64;
    for l in [l1, l2] {
        assert_eq!(a.set_line_row_weekend(l, vec![30, 30, 30], vec![50, 50, 50]), 0, "{}", a.issues());
    }
    let (p1, p2) = (rest(&a, l1), rest(&a, l2));
    assert!(a.w.net.rest_solved && p1 + p2 > 105.0, "{p1} {p2}");
    for l in [l1, l2] {
        assert_eq!(a.set_bus_brt(l, true), 0, "{}", a.issues());
    }
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let (r1, r2) = (rest(&a, l1), rest(&a, l2));
    assert!(r1 >= 65.0 && r2 >= 65.0 && r1 + r2 > 130.0, "weekends {r1} {r2}");
}

/// T-3378 stage 4: a busway built over constructed BRT lanes frees them, and the blueprint's total is what Construct
/// charges: the lanes it frees come off.
#[test]
fn a_busway_over_built_brt_lanes_quotes_what_construct_charges() {
    let mut a = api();
    let (pop, jobs) = ([30_000.0f32, 30_000.0, 50.0], [20_000.0f32, 20_000.0, 5.0]);
    assert!(a.add_pack_streets(2000.0, -1000.0, -1000.0, 3, 1, &pop, &jobs, &[0, 1, 2], &[0, 1, 2], &[0, 0, 0], &[], &[1, 1, 1], 0.0, 0.0) >= 0);
    let l = a.new_line_id();
    assert_eq!(a.set_bus_line(l, &[0.0, 0.0, 1.0, 3000.0, 0.0, 1.0], 480, 600, 1200, 0, "B".into()), 0, "{}", a.issues());
    assert_eq!(a.construct_line(l), 0, "{}", a.issues());
    brt_on(&mut a, l);
    let lanes = a.w.net.brt_lane_m(true);
    assert!(lanes > 1000.0, "{lanes}");
    a.set_route_kind(TrackKind::Busway as u8);
    let ends = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2000.0, 0.0, 0.0];
    assert_eq!(a.add_route(&ends, &[], 2, false), 0, "{}", a.issues());
    let total = |a: &mut TrackApi| a.blueprint_cost_items().chunks_exact(7).map(|r| r[6]).sum::<f64>();
    let shown = total(&mut a);
    let cash = a.cash();
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let charged = cash - a.cash();
    assert!(a.w.net.brt_lane_m(true) < lanes - 500.0, "{}", a.w.net.brt_lane_m(true));
    assert!((shown - charged).abs() < 1e-6, "shown {shown} charged {charged}");
}

/// T-3378 stage 4: an off-road busway, drawn as track of kind 4: US$25M a km in the blueprint (its own row), built
/// at Construct; any bus on it runs 60 km/h with 7 s more a stop, BRT or not, and needs no BRT lane there; its
/// upkeep is off-road tram track's; it joins no other track and holds no station; no train path uses it; it saves at
/// level 37, undoes as track does, and deleting it takes the speed away.
#[test]
fn a_busway_costs_runs_buses_at_its_speed_and_saves() {
    use crate::track::bus::{Pace, K_CORNER, K_ROAD};
    let mut a = api();
    let route = [-100.0, 50.0, 3100.0, 50.0];
    a.set_route_kind(TrackKind::Busway as u8);
    let ends = [0.0, 0.0, route[0], route[1], 0.0, 0.0, 0.0, route[2], route[3], 0.0];
    assert_eq!(a.add_route(&ends, &[], 2, false), 0, "{}", a.issues());
    let ways: Vec<u32> = (0..a.w.net.edge_count() as u32).filter(|&e| a.w.net.edge_ok(e)).collect();
    assert!(!ways.is_empty() && ways.iter().all(|&e| a.w.net.edge_kind[e as usize] == TrackKind::Busway), "{ways:?}");
    let len: f64 = ways.iter().map(|&e| a.w.net.edge_len[e as usize]).sum();
    // the blueprint: its own row at US$25M a km, the whole blueprint
    let rows = a.w.net.blueprint_cost_items();
    let row = rows.chunks_exact(7).find(|r| r[0] == 0.0 && r[2] == BUSWAY_ROW as f64).expect("a busway row");
    assert!((row[5] - len).abs() < 1e-6 && (row[6] - len / 1000.0 * 25.0).abs() < 1e-6, "{row:?} {len}");
    assert!((a.w.net.total_cost() - a.w.net.built_cost() - len / 1000.0 * 25.0).abs() < 1e-6);
    // undo takes the blueprint away, redo puts it back
    assert_eq!(a.undo(), 0, "{}", a.issues());
    assert!(a.w.net.blueprint_cost_items().chunks_exact(7).all(|r| r[2] != BUSWAY_ROW as f64));
    assert_eq!(a.redo(), 0, "{}", a.issues());
    // a bus line along it, BRT and a plain one, each constructed while the busway is still blueprint
    let k = (K_CORNER | K_ROAD) as f64;
    let pts = [0.0, 50.0, k, 3000.0, 50.0, k];
    let mk = |a: &mut TrackApi, brt: bool| {
        let l = a.new_line_id();
        assert_eq!(a.set_bus_line(l, &pts, 480, 600, 1200, 0, "B".into()), 0, "{}", a.issues());
        assert_eq!(a.construct_line(l), 0, "{}", a.issues());
        if brt {
            brt_on(a, l);
        }
        l
    };
    let (brt, plain) = (mk(&mut a, true), mk(&mut a, false));
    let time = |a: &TrackApi, l: u32| *a.stop_times(l, 0, 0).last().unwrap();
    let road = 3000.0;
    let before = time(&a, plain);
    assert!((before - Pace::default().auto_time(0.0, road)).abs() < 1e-6, "{before}");
    // Construct pays US$25M a km; the buses then run the busway's speed (T-5565: with no street grid, open country's
    // 93.5) with 35 s a stop every 400 m of road
    let cash = a.cash();
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert!((cash - a.cash() - len / 1000.0 * 25.0).abs() < 1e-6, "{}", cash - a.cash());
    let want = road * 3.6 / crate::track::streets::busway_kmh(crate::track::streets::CAR_TOWN_KMH) + (28.0 + BUSWAY_STOP_EXTRA_S) * road / 400.0;
    for l in [brt, plain] {
        assert!((time(&a, l) - want).abs() < 1e-6, "{l}: {} {want}", time(&a, l));
    }
    assert!(want < before);
    // no lanes on a busway to pay for or draw; upkeep off-road tram track's, US$35k a km a game day
    assert!(a.bus_town_m(brt) == 0.0 && a.bus_lane_marks(brt).is_empty());
    let up = a.upkeep();
    assert!((up[1] - len / 1000.0 * UPKEEP_GROUND_KM * TrackKind::Tram.spec().upkeep * ECONOMY / 1e6).abs() < 1e-9, "{up:?}");
    // it joins no other track and holds no station
    let end = a.w.net.edge_b[ways[ways.len() - 1] as usize];
    a.set_route_kind(0);
    let on = [1.0, end as f64, 0.0, 0.0, 0.0, 0.0, 0.0, 3100.0, 1000.0, 0.0];
    assert_ne!(a.add_route(&on, &[], 2, false), 0);
    assert!(a.issue_kinds().contains("JoinsOwnOnly:Busway"), "{}", a.issues());
    let (ex, ey) = (a.w.net.node_x[end as usize], a.w.net.node_y[end as usize]);
    assert_ne!(a.add_station_as(1, end, ex, ey, 60, "S".into(), stations::TEMPLATE_SIDE, 2, ex, ey), 0);
    // saved at level 37 and loaded, the buses as fast
    let saved = a.save();
    assert!(a.load(&saved));
    assert!(a.w.net.edge_kind[ways[0] as usize] == TrackKind::Busway && (time(&a, plain) - want).abs() < 1e-6);
    // deleting it takes the speed away
    assert_eq!(a.delete_pieces(&ways, &[]), 0, "{}", a.issues());
    // (its services worked out after its answer, as the clock worker does before its state: T-4272)
    a.settle_owed();
    assert!((time(&a, plain) - before).abs() < 1e-6, "{}", time(&a, plain));
}

#[test]
fn a_busway_extension_beyond_the_last_stop_does_not_hold_or_charge_the_line() {
    use bus::{K_BUSWAY, K_CORNER, K_ROAD};
    let mut a = api();
    a.set_route_kind(TrackKind::Busway as u8);
    let way = [0.0, 0.0, 0.0, 50.0, 0.0, 0.0, 0.0, 3000.0, 50.0, 0.0];
    assert_eq!(a.add_route(&way, &[], 2, false), 0, "{}", a.issues());
    let end = a.w.net.edge_b[*a.w.net.blueprint_edges().last().unwrap() as usize];
    let pts = [0.0, 50.0, K_CORNER as f64, 3000.0, 50.0, (K_CORNER | K_ROAD | K_BUSWAY) as f64];
    let l = a.new_line_id();
    assert_eq!(a.set_bus_line(l, &pts, 480, 600, 1200, 0, "B".into()), 0);
    assert_eq!(a.construct_line(l), 0);
    assert!(a.w.svc.lines[l as usize].running);

    let extension = [1.0, end as f64, 0.0, 0.0, 0.0, 0.0, 0.0, 5000.0, 50.0, 0.0];
    assert_eq!(a.add_route(&extension, &[], 2, false), 0, "{}", a.issues());
    a.settle_owed();
    assert!(!a.w.net.blueprint_edges().is_empty());
    assert!(a.w.svc.lines[l as usize].running);
    assert_eq!(a.line_build_cost(l), 0.0);
    assert!((a.bus_quote(u32::MAX, &pts)[1] - 3.0 * BUS_ROUTE_COST_PER_KM).abs() < 1e-6);
}

#[test]
fn t6427_a_bus_line_needs_the_busway_it_was_drawn_along() {
    use bus::{K_BUSWAY, K_CORNER, K_ROAD, Pace};
    let mut a = api();
    let plan = |a: &mut TrackApi, y: f64| {
        a.set_route_kind(TrackKind::Busway as u8);
        let ends = [0.0, 0.0, -100.0, y, 0.0, 0.0, 0.0, 3100.0, y, 0.0];
        assert_eq!(a.add_route(&ends, &[], 2, false), 0, "{}", a.issues());
        a.w.net.blueprint_edges()
    };
    let route = |y: f64, mark: u8| [0.0, y, K_CORNER as f64, 3000.0, y, (K_CORNER | K_ROAD | mark) as f64];
    let add = |a: &mut TrackApi, pts: &[f64]| {
        let l = a.new_line_id();
        assert_eq!(a.set_bus_line(l, pts, 480, 600, 1200, 0, "B".into()), 0, "{}", a.issues());
        l
    };
    let time = |a: &TrackApi, l| *a.stop_times(l, 0, 0).last().unwrap();
    let want = 3000.0 * 3.6 / crate::track::streets::busway_kmh(crate::track::streets::CAR_TOWN_KMH) + (28.0 + BUSWAY_STOP_EXTRA_S) * 3000.0 / 400.0;
    let ways = plan(&mut a, 50.0);
    let pts = route(50.0, K_BUSWAY);
    let cost = 3.0 * BUS_ROUTE_COST_PER_KM + a.w.net.total_cost() - a.w.net.built_cost();
    assert!(!ways.is_empty() && (a.bus_quote(u32::MAX, &pts)[1] - cost).abs() < 1e-6);
    let l = add(&mut a, &pts);
    assert!(!a.w.svc.lines[l as usize].running);
    assert!((a.line_build_cost(l) - cost).abs() < 1e-6);
    let charge = cost + a.line_train_cost(l);
    let cash = a.cash();
    assert_eq!(a.construct_line(l), 0, "{}", a.issues());
    assert!((cash - a.cash() - charge).abs() < 1e-6);
    assert!(ways.iter().all(|&e| a.w.net.edge_built[e as usize]));
    assert!(a.w.svc.lines[l as usize].running && (time(&a, l) - want).abs() < 1e-6);

    let plain = add(&mut a, &route(1005.0, 0));
    assert_eq!(a.construct_line(plain), 0);
    plan(&mut a, 1000.0);
    a.settle_owed();
    assert!(a.w.svc.lines[plain as usize].running);
    let auto_t = Pace::default().auto_time(0.0, 3000.0);
    assert!((time(&a, plain) - auto_t).abs() < auto_t * 1e-6);
    assert_eq!(a.line_build_cost(plain), 0.0);
    assert_eq!(a.construct_all(), 0);
    assert!((time(&a, plain) - want).abs() < want * 1e-6);

    let off = plan(&mut a, 2000.0);
    assert_eq!(a.set_blueprint_off(&off, &[], true), 0);
    let held = add(&mut a, &route(2000.0, K_BUSWAY));
    assert_eq!(a.construct_all(), 0);
    let saved = a.save();
    assert!(a.load(&saved));
    assert_ne!(a.w.net.line_bus[held as usize].as_ref().unwrap().kinds[1] & K_BUSWAY, 0);
    assert!(!a.w.svc.lines[held as usize].running);
    assert_eq!(a.construct_line(held), 0, "{}", a.issues());
    assert!(a.w.svc.lines[held as usize].running && off.iter().all(|&e| a.w.net.edge_built[e as usize]));
}

#[test]
fn a_bus_line_pays_its_share_of_the_busway() {
    use bus::{K_BUSWAY, K_CORNER, K_ROAD};
    let mut a = api();
    let hours = [4.0, 6.0, 4.0, 6.0, 4.0];
    let share = |rows: &[f64], id: f64| rows.chunks_exact(2).find(|r| r[0] == id).map_or(0.0, |r| r[1]);
    let check = |a: &mut TrackApi| {
        let rows = a.line_upkeep_periods(&hours);
        let diff = a.kept_check(&hours);
        assert!(diff.is_empty(), "{diff}");
        rows
    };
    let close = |x: f64, y: f64| assert!((x - y).abs() <= y.abs().max(1e-3) * 1e-6, "{x} vs {y}");
    a.set_route_kind(TrackKind::Busway as u8);
    let ends = [0.0, 0.0, -100.0, 50.0, 0.0, 0.0, 0.0, 3100.0, 50.0, 0.0];
    assert_eq!(a.add_route(&ends, &[], 2, false), 0, "{}", a.issues());
    let e = a.w.net.blueprint_edges()[0];
    assert_eq!(a.construct_all(), 0);
    let cost = edge_upkeep(&a.w.net, e as usize).unwrap();
    let empty = share(&check(&mut a), -1.0);
    close(empty, cost);
    let route = |y, mark| [0.0, y, K_CORNER as f64, 3000.0, y, (K_CORNER | K_ROAD | mark) as f64];
    let pts = route(50.0, K_BUSWAY);
    let add = |a: &mut TrackApi, gap| {
        let l = a.new_line_id();
        assert_eq!(a.set_bus_line(l, &pts, gap, gap, gap, 0, "B".into()), 0, "{}", a.issues());
        assert_eq!(a.construct_line(l), 0, "{}", a.issues());
        l
    };
    let first = add(&mut a, 300);
    let road = a.bus_road_m(first) * UPKEEP_BUS_KM / 1000.0 * ECONOMY / 1e6;
    close(a.bus_busways(first)[0], a.bus_road_m(first));
    let rows = check(&mut a);
    close(share(&rows, first as f64), cost);
    close(empty - share(&rows, -1.0), cost);
    close(share(&a.line_upkeep(&hours), first as f64), cost);

    let second = add(&mut a, 900);
    let split = |a: &mut TrackApi| {
        let rows = check(a);
        let weight = |l: u32| a.w.net.period_slot().iter().zip(hours).map(|(&k, h)| a.w.net.line_tph[l as usize][k] as f64 * h).sum::<f64>();
        let (x, y) = (weight(first), weight(second));
        assert!(x > y && y > 0.0);
        close(share(&rows, first as f64), cost * x / (x + y));
        close(share(&rows, second as f64), cost * y / (x + y));
    };
    split(&mut a);
    assert_eq!(a.set_bus_route(first, &route(500.0, 0)), 0);
    let rows = check(&mut a);
    close(share(&rows, first as f64), road);
    close(share(&rows, second as f64), cost);
    assert_eq!(a.set_bus_route(first, &pts), 0);
    split(&mut a);

    a.set_route_kind(TrackKind::Busway as u8);
    let branch = [2.0, e as f64, 1500.0, 50.0, 0.0, 0.0, 0.0, 3500.0, 1050.0, 0.0];
    assert_eq!(a.add_route(&branch, &[], 2, false), 0, "{}", a.issues());
    // A blueprint junction leaves its built host intact until Construct.
    assert_eq!(a.bus_busways(first)[2..], [e as f64]);
    split(&mut a);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert_eq!(a.bus_busways(first)[2..].len(), 2);
    split(&mut a);
    assert_eq!(a.remove_line(second), 0);
    close(share(&check(&mut a), first as f64), cost);

    let mixed = [0.0, 50.0, K_CORNER as f64, 3000.0, 50.0, (K_ROAD | K_BUSWAY) as f64, 4000.0, 50.0, (K_CORNER | K_ROAD) as f64];
    assert_eq!(a.set_bus_route(first, &mixed), 0);
    close(share(&check(&mut a), first as f64), cost + road / 3.0);

    let remote = [0.0, 0.0, -100.0, 5000.0, 0.0, 0.0, 0.0, 3100.0, 5000.0, 0.0];
    assert_eq!(a.add_route(&remote, &[], 2, false), 0, "{}", a.issues());
    let planned = a.w.net.blueprint_edges();
    assert_eq!(a.set_bus_route(first, &route(5000.0, K_BUSWAY)), 0);
    let usage = a.bus_busways(first);
    close(usage[0], 0.0);
    close(usage[1], a.bus_road_m(first));
    let rest = share(&check(&mut a), -1.0);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let built = check(&mut a);
    close(rest - share(&built, -1.0), road);
    close(share(&built, first as f64), edge_upkeep(&a.w.net, planned[0] as usize).unwrap());
    assert_eq!(a.delete_pick(&planned, &[], &[]), 0, "{}", a.issues());
    assert!(a.bus_busways(first).is_empty());
    close(share(&check(&mut a), first as f64), road);
}

#[test]
fn manual_stop_reach_is_the_same_when_the_station_is_built_later() {
    for later in [false, true] {
        let mut a = api();
        if !later {
            rail(&mut a, 8, 2000.0);
        }
        let b = a.new_line_id();
        let route = [1850.0, 100.0, 1.0, 7500.0, 100.0, 3.0];
        assert_eq!(a.set_bus_line(b, &route, 480, 600, 1200, 0, "Hand".into()), 0, "{}", a.issues());
        assert_eq!(a.set_bus_hand(b), 0);
        for x in [4100.0, 6150.0] {
            assert_eq!(a.set_bus_stop(b, x, 100.0, true), 0, "{}", a.issues());
        }
        if later {
            assert_eq!(stops(&a, b)[1][4] as u8, KIND_MIDDLE);
            rail(&mut a, 8, 2000.0);
        }
        let s = stops(&a, b);
        assert_eq!(s.iter().map(|c| c[4] as u8).collect::<Vec<_>>(), [KIND_STATION, KIND_STATION, KIND_MIDDLE, KIND_END], "{s:?}");
        assert!((s[1][1] - 4000.0).abs() < 1e-6 && (s[2][1] - 6150.0).abs() < 1e-6, "{s:?}");
        assert_eq!(a.set_bus_stop(b, s[0][1], s[0][2], false), 0);
        assert!(a.bus_first_off(b));
        assert_eq!(a.set_bus_stop(b, s[0][1], s[0][2], true), 0);
        assert!(!a.bus_first_off(b));
        assert_eq!(stops(&a, b)[0][5], s[0][5]);
    }
}

/// T-4069: Ctrl+click puts a by-hand stop where the pointer is, beside a station too; a plain click there is the station's.
#[test]
fn an_exact_stop_beside_a_station_stays_a_plain_stop_through_a_redraw_and_a_save() {
    let mut a = api();
    let (_, _st) = rail(&mut a, 20, 2000.0);
    let b = a.new_line_id();
    let route = [-500.0, 100.0, 1.0, 20_500.0, 100.0, 3.0];
    assert_eq!(a.set_bus_line(b, &route, 480, 600, 1200, 0, "Hand".into()), 0, "{}", a.issues());
    assert_eq!(a.set_bus_hand(b), 0);
    assert!(!a.save().windows(4).any(|w| w == b"LBE1"), "none placed exactly: no block");
    // 120 m off the station at 6000: plain, it is the station's; exact, it stays where it was
    assert_eq!(a.put_bus_stop(b, 6120.0, 90.0, true, None, None), 0, "{}", a.issues());
    let s = stops(&a, b);
    assert_eq!(s.iter().map(|c| c[4] as u8).collect::<Vec<_>>(), vec![KIND_END, KIND_MIDDLE, KIND_END], "{s:?}");
    assert!((s[1][1] - 6120.0).abs() < 1e-6, "{s:?}");
    assert_eq!(a.set_bus_stop(b, 9000.0, 50.0, true), 0);
    assert_eq!(a.set_bus_stop(b, 12_120.0, 50.0, true), 0);
    let s = stops(&a, b);
    assert_eq!(s.iter().map(|c| c[4] as u8).collect::<Vec<_>>(), vec![KIND_END, KIND_MIDDLE, KIND_MIDDLE, KIND_STATION, KIND_END], "{s:?}");
    // a redraw keeps it exact
    let again = [-500.0, 100.0, 1.0, 20_600.0, 100.0, 3.0];
    assert_eq!(a.set_bus_route(b, &again), 0, "{}", a.issues());
    assert_eq!(stops(&a, b)[1][4] as u8, KIND_MIDDLE);
    // so does a save
    let bytes = a.save();
    assert!(bytes.windows(4).any(|w| w == b"LBE1"));
    let mut c = api();
    assert!(c.load(&bytes));
    assert_eq!(stops(&c, b)[1][4] as u8, KIND_MIDDLE);
    // taking it out takes it from the list too
    let at = stops(&a, b)[1].clone();
    assert_eq!(a.set_bus_stop(b, at[1], at[2], false), 0);
    assert!(!a.save().windows(4).any(|w| w == b"LBE1"));
}

#[test]
fn undoing_a_redraw_puts_the_stops_back_where_they_were() {
    // T-4091: a by-hand line 90 m beside a station pair, its route bent and the bend undone
    let bits = |a: &TrackApi, b: u32| stops(a, b).iter().flatten().map(|v| v.to_bits()).collect::<Vec<_>>();
    let route_bits = |a: &TrackApi, b: u32| a.bus_route(b).iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    let mut a = api();
    rail(&mut a, 6, 1700.0);
    let b = a.new_line_id();
    assert_eq!(a.set_bus_line(b, &[-500.0, 90.0, 1.0, 7300.0, 90.0, 3.0], 480, 600, 1200, 0, "Hand".into()), 0, "{}", a.issues());
    assert_eq!(a.set_bus_hand(b), 0);
    for x in [1700.0, 3400.0, 2500.0] {
        assert_eq!(a.set_bus_stop(b, x, 90.0, true), 0, "{}", a.issues());
    }
    assert_eq!(a.put_bus_stop(b, 1830.0, 90.0, true, None, None), 0, "{}", a.issues());
    let kinds: Vec<u8> = stops(&a, b).iter().map(|c| c[4] as u8).collect();
    assert_eq!(kinds, vec![KIND_END, KIND_STATION, KIND_MIDDLE, KIND_MIDDLE, KIND_STATION, KIND_END]);
    let (was, was_route) = (bits(&a, b), route_bits(&a, b));
    for bend in [4.0, 60.0] {
        assert_eq!(a.set_bus_route(b, &[-500.0, 90.0, 1.0, 2600.0, 90.0 + bend, 1.0, 7300.0, 90.0, 3.0]), 0, "{}", a.issues());
        let moved = bits(&a, b);
        assert_ne!(moved, was, "a bend moves the station stops");
        assert_eq!(a.undo(), 0, "{}", a.issues());
        assert_eq!(route_bits(&a, b), was_route);
        assert_eq!(bits(&a, b), was, "{bend} m bend undone: {:?}", stops(&a, b));
        assert_eq!(a.redo(), 0, "{}", a.issues());
        assert_eq!(bits(&a, b), moved);
        assert_eq!(a.undo(), 0, "{}", a.issues());
        assert_eq!(bits(&a, b), was);
    }
}

/// T-4333: per-direction boarding-only and disembarking-only on a manual bus line's stops (both a street stop
/// and a station stop): marks each run's span independently, survives inserting another stop before it,
/// copies with remapped stop ids, and round-trips through `LBO2`.
#[test]
fn bus_stop_only_per_direction_remaps_and_round_trips() {
    use crate::track::net::{pack_only, ALIGHT_ONLY, BOARD_ONLY};
    use crate::track::save::{decode_read, encode};
    use crate::track::span::{line_span, stop_span};
    let mut a = api();
    rail(&mut a, 3, 1700.0);
    let b = a.new_line_id();
    assert_eq!(a.set_bus_line(b, &[-500.0, 90.0, 1.0, 5000.0, 90.0, 3.0], 480, 600, 1200, 0, "BusOnly".into()), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert_eq!(a.set_bus_hand(b), 0);
    assert_eq!(a.set_bus_stop(b, 1700.0, 90.0, true), 0, "{}", a.issues());
    assert_eq!(a.set_bus_stop(b, 3200.0, 90.0, true), 0, "{}", a.issues());
    let st = stops(&a, b);
    assert_eq!(st.len(), 4);
    let (mid_station, mid_street) = (st[1][0] as u32, st[2][0] as u32);
    let k1 = pack_only(BOARD_ONLY, ALIGHT_ONLY);
    let k2 = pack_only(0, BOARD_ONLY);
    assert_eq!(a.edit_stop_only(b, mid_station, |_| k1), 0, "{}", a.issues());
    assert_eq!(a.set_stop_only(b, mid_street, 1, BOARD_ONLY), 0, "{}", a.issues());
    let ls = &a.w.svc.lines[b as usize];
    let span = line_span(ls, &a.w.svc.lattice(&a.w.net, b as usize).unwrap(), &a.w.svc.moves_of(b as usize));
    let n = ls.stops.len();
    let at = |r: usize, k: usize| stop_span(span[r * n + k]);
    assert!(at(0, 1).1 && !at(0, 1).2, "station run 0: board only");
    assert!(!at(1, n - 2).1 && at(1, n - 2).2, "station run 1: disembark only");
    assert!(at(0, 2).1 && at(0, 2).2, "street run 0: both");
    assert!(at(1, n - 3).1 && !at(1, n - 3).2, "street run 1: board only");

    // insert a new stop before mid_street: its stop_id shifts from index 2 to index 3 and keeps k2
    assert_eq!(a.set_bus_stop(b, 500.0, 90.0, true), 0, "{}", a.issues());
    let st2 = stops(&a, b);
    assert_eq!(st2.len(), 5);
    let new_street = st2[3][0] as u32;
    let only_of = |a: &TrackApi, l: u32, s: u32| a.line_stop_only(l).chunks_exact(2).find(|c| c[0] == s).map_or(0, |c| c[1] as u8);
    assert_eq!(only_of(&a, b, new_street), k2, "street stop kept its only mark after insert");
    assert_eq!(only_of(&a, b, mid_station), k1);
    let ls = &a.w.svc.lines[b as usize];
    assert_eq!(pack_only(ls.stop_only_at(0, 3), ls.stop_only_at(1, st2.len() - 1 - 3)), k2);

    // save round-trip via LBO2
    let bytes = encode(&a.w.net);
    assert!(bytes.windows(4).any(|w| w == b"LBO2"));
    let (back, unread) = decode_read(&bytes).unwrap();
    assert_eq!(unread, 0);
    assert_eq!(back.line_only(b), a.w.net.line_only(b));
    assert_eq!(back.line_bus[b as usize].as_ref().unwrap().only, a.w.net.line_bus[b as usize].as_ref().unwrap().only);

    // copy_line keeps both station and street restrictions on the copy
    let c = a.new_line_id();
    assert_eq!(a.copy_line(b, c, "Copy".into(), None, None, None), 0, "{}", a.issues());
    a.settle_owed();
    let copy_street = stops(&a, c)[3][0] as u32;
    assert_eq!(only_of(&a, c, copy_street), k2);
    assert_eq!(only_of(&a, c, mid_station), k1);
}

/// The game reads the upkeep and costs between an answered edit and its owed services: a bus line copied
/// or deleted is in them already.
#[test]
fn t7623_a_copied_bus_line_is_in_the_money_before_its_owed_work() {
    let mut a = api();
    let b = a.new_line_id();
    assert_eq!(a.set_bus_line(b, &[0.0, 0.0, 1.0, 2400.0, 0.0, 3.0], 480, 600, 1200, 0, "B".into()), 0, "{}", a.issues());
    assert_eq!(a.construct_line(b), 0, "{}", a.issues());
    a.set_answer_first(true);
    let hours = [4.0, 6.0, 4.0, 6.0, 4.0];
    let one = (a.upkeep(), a.costs());
    // the figures while the edit's services are owed, and once they are worked out
    let read = |a: &mut TrackApi, what: &str| {
        assert!(a.owes(), "{what} is answered first");
        let early = (a.upkeep(), a.costs());
        let diff = a.kept_check(&hours);
        assert!(diff.is_empty(), "{what}: {diff}");
        a.settle_owed();
        assert_eq!(early, (a.upkeep(), a.costs()), "{what}");
        let diff = a.kept_check(&hours);
        assert!(diff.is_empty(), "{what}, settled: {diff}");
        early
    };
    let c = a.new_line_id();
    assert_eq!(a.copy_line(b, c, "Copy".into(), None, None, None), 0, "{}", a.issues());
    let two = read(&mut a, "copy");
    assert_eq!(two.0, one.0, "a planned route has no upkeep");
    assert!(two.1[0] > one.1[0] && two.1[1] == one.1[1], "{:?} -> {:?}", one.1, two.1);
    assert_eq!(a.remove_line(c), 0, "{}", a.issues());
    assert_eq!(read(&mut a, "delete"), one);
    assert_eq!(a.undo(), 0);
    assert_eq!((a.upkeep(), a.costs()), two);
    assert_eq!(a.construct_line(c), 0, "{}", a.issues());
    assert_eq!(a.upkeep()[5], 2.0 * one.0[5]);
}

/// T-4333: street-stop boarding/disembarking restrictions are keyed by route position, so they stay on the
/// right stop (never jumping to a neighbour) across station builds/removals, BRT toggles, route redraws,
/// and `copy_line` when a planned station enters the copy's plan.
#[test]
fn bus_stop_only_survives_station_build_brt_redraw_and_copy() {
    use crate::track::net::{pack_only, ALIGHT_ONLY, BOARD_ONLY};
    let mut a = api();
    let b = a.new_line_id();
    // 2400 m route with auto street stops every 400 m (x = 0, 400, 800, 1200, 1600, 2000, 2400)
    assert_eq!(a.set_bus_line(b, &[0.0, 0.0, 1.0, 2400.0, 0.0, 3.0], 480, 600, 1200, 0, "AutoBus".into()), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let only_of = |a: &TrackApi, l: u32, s: u32| a.line_stop_only(l).chunks_exact(2).find(|c| c[0] == s).map_or(0, |c| c[1] as u8);

    // mark the street stop at x = 1600
    let st0 = stops(&a, b);
    let target = st0.iter().find(|s| (s[1] - 1600.0).abs() < 5.0).expect("stop at 1600");
    let k = pack_only(BOARD_ONLY, ALIGHT_ONLY);
    assert_eq!(a.edit_stop_only(b, target[0] as u32, |_| k), 0, "{}", a.issues());

    // 1. Place a planned station at x = 350, y = 50: not yet built, so built bus `b` ignores it,
    //    but `copy_line` sets `built = false`, letting the planned station into the copy's plan and shifting indices!
    assert_eq!(a.add_route(&[0.0, 0.0, 350.0, 50.0, -1.0, 0.0, 0.0, 350.0, 500.0, -1.0], &[], 2, false), 0, "{}", a.issues());
    let n0 = a.nodes_info()[0] as u32;
    let st = tool_station(&mut a, n0, 120, "PlannedSt");
    let c = a.new_line_id();
    assert_eq!(a.copy_line(b, c, "CopyAuto".into(), None, None, None), 0, "{}", a.issues());
    a.settle_owed();
    let st_c = stops(&a, c);
    assert!(st_c.iter().any(|s| s[0] as u32 == st), "copy includes planned station");
    for s in &st_c {
        let want = if (s[1] - 1600.0).abs() <= 25.0 && s[5] < 0.0 { k } else { 0 };
        assert_eq!(only_of(&a, c, s[0] as u32), want, "copy stop at x={} got wrong only", s[1]);
    }

    // 2. Construct the planned station so it enters built bus `b`'s plan and shifts later street stops
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let st1 = stops(&a, b);
    assert!(st1.iter().any(|s| s[0] as u32 == st), "built bus picked up newly constructed station");
    for (idx, s) in st1.iter().enumerate() {
        let want = if (s[1] - 1600.0).abs() <= 25.0 && s[5] < 0.0 { k } else { 0 };
        assert_eq!(only_of(&a, b, s[0] as u32), want, "after station build, stop at x={} got wrong only", s[1]);
        let ls = &a.w.svc.lines[b as usize];
        assert_eq!(pack_only(ls.stop_only_at(0, idx), ls.stop_only_at(1, st1.len() - 1 - idx)), want, "service only at idx={idx}");
    }

    // 3. Toggle BRT on and off (changes station reach): street stop at x = 1600 keeps its mark
    assert_eq!(a.set_bus_brt(b, true), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    for s in stops(&a, b) {
        let want = if (s[1] - 1600.0).abs() <= 25.0 && s[5] < 0.0 { k } else { 0 };
        assert_eq!(only_of(&a, b, s[0] as u32), want, "after BRT on, stop at x={} got wrong only", s[1]);
    }
    assert_eq!(a.set_bus_brt(b, false), 0, "{}", a.issues());
    for s in stops(&a, b) {
        let want = if (s[1] - 1600.0).abs() <= 25.0 && s[5] < 0.0 { k } else { 0 };
        assert_eq!(only_of(&a, b, s[0] as u32), want, "after BRT off, stop at x={} got wrong only", s[1]);
    }

    // 4. Redraw the route (extend start back to x = -400): stop at x = 1600 projects onto the new route and keeps its mark
    assert_eq!(a.set_bus_route(b, &[-400.0, 0.0, 1.0, 2400.0, 0.0, 3.0]), 0, "{}", a.issues());
    let st_r = stops(&a, b);
    let kept = st_r.iter().find(|s| (s[1] - 1600.0).abs() <= 25.0 && s[5] < 0.0).expect("stop near 1600 after redraw");
    assert_eq!(only_of(&a, b, kept[0] as u32), k, "after redraw, stop at x=1600 kept its mark");
    assert_eq!(a.line_stop_only(b).len(), 2, "only the one stop is restricted after redraw");
}

/// T-4333: on a bus circle and a route that loops back over the same street stop, a street-stop restriction
/// applies to every visit at that location (matching rail circles), and clicking either copy updates it cleanly.
#[test]
fn bus_circle_and_loopback_street_stop_only_applies_to_all_visits() {
    use crate::track::net::{pack_only, ALIGHT_ONLY, BOARD_ONLY};
    use crate::track::save::{decode_read, encode};
    use crate::track::span::{line_span, stop_span};

    let only_of = |a: &TrackApi, l: u32, s: u32| a.line_stop_only(l).chunks_exact(2).find(|c| c[0] == s).map_or(0, |c| c[1] as u8);

    // 1. Closed bus circle (two-way) with a street closing stop at (0, 0)
    let mut a = api();
    let b = a.new_line_id();
    let circle = [0.0, 0.0, 1.0, 1000.0, 0.0, 1.0, 1000.0, 1000.0, 1.0, 0.0, 1000.0, 1.0, 0.0, 0.0, 1.0];
    assert_eq!(a.set_bus_line(b, &circle, 480, 600, 1200, 0, "Circle".into()), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert_eq!(a.set_bus_hand(b), 0, "{}", a.issues());
    assert_eq!(a.set_bus_stop(b, 1000.0, 0.0, true), 0, "{}", a.issues());
    assert_eq!(a.set_bus_stop(b, 1000.0, 1000.0, true), 0, "{}", a.issues());
    assert_eq!(a.set_line_one_way(b, false), 0, "{}", a.issues());
    let st = stops(&a, b);
    let n = st.len();
    assert_eq!(n, 4);
    let (first_id, last_id) = (st[0][0] as u32, st[n - 1][0] as u32);
    assert_eq!(first_id, last_id, "closing street stop shares stop 0's id");

    let k1 = pack_only(BOARD_ONLY, ALIGHT_ONLY);
    assert_eq!(a.edit_stop_only(b, first_id, |_| k1), 0, "{}", a.issues());
    assert_eq!(only_of(&a, b, first_id), k1);
    assert_eq!(only_of(&a, b, last_id), k1, "closing stop copy gets the same mark");
    assert_eq!(a.w.net.line_bus[b as usize].as_ref().unwrap().only.len(), 1);

    let ls = &a.w.svc.lines[b as usize];
    assert_eq!(pack_only(ls.stop_only_at(0, 0), ls.stop_only_at(1, n - 1)), k1);
    assert_eq!(pack_only(ls.stop_only_at(0, n - 1), ls.stop_only_at(1, 0)), k1);
    let span = line_span(ls, &a.w.svc.lattice(&a.w.net, b as usize).unwrap(), &a.w.svc.moves_of(b as usize));
    let at = |r: usize, k: usize| stop_span(span[r * n + k]);
    assert!(at(0, 0).1 && !at(0, 0).2, "run 0 start: board only");
    assert!(at(0, n - 1).1 && !at(0, n - 1).2, "run 0 lap end: still board only (no disembarking)");
    assert!(!at(1, 0).1 && at(1, 0).2, "run 1 start: disembark only (no boarding)");
    assert!(!at(1, n - 1).1 && at(1, n - 1).2, "run 1 lap end: disembark only");

    // clicking the duplicate closing stop with the same kind is a no-op
    assert_eq!(a.edit_stop_only(b, last_id, |_| k1), 1, "same kind on closing copy is no-op");
    assert_eq!(a.w.net.line_bus[b as usize].as_ref().unwrap().only.len(), 1);

    // clicking the duplicate closing stop updates both copies cleanly with no duplicate entry
    let k2 = pack_only(ALIGHT_ONLY, BOARD_ONLY);
    assert_eq!(a.edit_stop_only(b, last_id, |_| k2), 0, "{}", a.issues());
    assert_eq!(only_of(&a, b, first_id), k2);
    assert_eq!(only_of(&a, b, last_id), k2);
    assert_eq!(a.w.net.line_bus[b as usize].as_ref().unwrap().only.len(), 1);

    // save round-trip keeps one BusRoute::only entry and resolves both stops
    let bytes = encode(&a.w.net);
    let (back, unread) = decode_read(&bytes).unwrap();
    assert_eq!(unread, 0);
    assert_eq!(back.line_bus[b as usize].as_ref().unwrap().only.len(), 1);

    // clearing via the duplicate closing stop clears both copies and empties BusRoute::only
    assert_eq!(a.edit_stop_only(b, last_id, |_| 0), 0, "{}", a.issues());
    assert_eq!(only_of(&a, b, first_id), 0);
    assert_eq!(only_of(&a, b, last_id), 0);
    assert!(a.w.net.line_bus[b as usize].as_ref().unwrap().only.is_empty());

    // T-8160: setting run 0 on the first stop and run 1 on its closing copy via set_stop_only holds both in one entry
    assert_eq!(a.set_stop_only(b, first_id, 0, BOARD_ONLY), 0, "{}", a.issues());
    assert_eq!(a.set_stop_only(b, last_id, 1, ALIGHT_ONLY), 0, "{}", a.issues());
    assert_eq!(only_of(&a, b, first_id), k1);
    assert_eq!(only_of(&a, b, last_id), k1);
    assert_eq!(a.w.net.line_bus[b as usize].as_ref().unwrap().only.len(), 1);

    // 2. Route that loops back (T-3109): out 2 km, round a 1 km square and back; placed stop at (1500, 0) appears on both passes
    let lb = a.new_line_id();
    let loopback = [0.0, 0.0, 1.0, 2000.0, 0.0, 1.0, 3000.0, 0.0, 1.0, 3000.0, 1000.0, 1.0, 2000.0, 1000.0, 1.0, 2000.0, 0.0, 1.0, 0.0, 0.0, 1.0];
    assert_eq!(a.set_bus_line(lb, &loopback, 480, 600, 1200, 0, "Loopback".into()), 0, "{}", a.issues());
    assert_eq!(a.set_bus_hand(lb), 0, "{}", a.issues());
    assert_eq!(a.set_bus_stop(lb, 1500.0, 0.0, true), 0, "{}", a.issues());
    let lbst = stops(&a, lb);
    let copies: Vec<u32> = lbst.iter().filter(|s| (s[1] - 1500.0).abs() < 1.0 && s[2].abs() < 1.0).map(|s| s[0] as u32).collect();
    assert_eq!(copies.len(), 2, "placed point on loopback makes two stops: {lbst:?}");
    assert_ne!(copies[0], copies[1], "loopback visits have distinct stop ids");
    assert!(a.line_one_way(lb), "loopback bus defaults to one way (run 0 only)");
    assert_eq!(a.edit_stop_only(lb, copies[0], |_| k1), 0, "{}", a.issues());
    // T-5892: run 1 does not run on a one-way loop, so line_stop_only masks its bits while both visits report run 0
    assert_eq!(only_of(&a, lb, copies[0]), k1 & 3);
    assert_eq!(only_of(&a, lb, copies[1]), k1 & 3);
    assert_eq!(a.edit_stop_only(lb, copies[1], |_| k1), 1, "same kind on second copy is no-op");
    assert_eq!(a.edit_stop_only(lb, copies[1], |_| k2), 0, "{}", a.issues());
    assert_eq!(only_of(&a, lb, copies[0]), k2 & 3);
    assert_eq!(only_of(&a, lb, copies[1]), k2 & 3);
    assert_eq!(a.w.net.line_bus[lb as usize].as_ref().unwrap().only.len(), 1);

    // T-8160: clicking run 0 on a one-way bus keeps run 1's hidden stored setting
    assert_eq!(a.set_stop_only(lb, copies[1], 0, BOARD_ONLY), 0, "{}", a.issues());
    assert_eq!(only_of(&a, lb, copies[0]), BOARD_ONLY);
    assert_eq!(a.w.net.line_bus[lb as usize].as_ref().unwrap().only.len(), 1);
    assert_eq!(a.w.net.line_bus[lb as usize].as_ref().unwrap().only[0].1, pack_only(BOARD_ONLY, BOARD_ONLY), "hidden run 1 setting kept");
}

/// T-5565, T-8318: a line on a bigger type of bus holds what that type does and runs as fast, a Double decker 12 s
/// longer at each stop; it buys its own fleet at its own price and runs at its own cost a bus-km, the Standard buses
/// staying as spares; undo puts the size back, a redraw keeps it, and it saves in `LBZ1` (none written while every line
/// is Standard) and round trips.
#[test]
fn articulated_buses_carry_buy_run_save_and_undo() {
    use crate::track::bus::{BusSize, K_CORNER, K_ROAD};
    // (crush, rated, length), price US$M, running cost a bus-km, seconds more a hop
    for (size, holds, price, run_km, extra) in [
        (BusSize::Articulated, (120.0, 80.0, 18.0), 0.9, 8.0, 0.0),
        (BusSize::DoubleDecker, (130.0, 130.0 * 160.0 / 240.0, 13.0), 0.9, 7.0, 12.0),
    ] {
        let fleet = size.spec().fleet;
        let mut a = api();
        let k = (K_CORNER | K_ROAD) as f64;
        let pts = [0.0, 50.0, k, 3000.0, 50.0, k];
        let l = a.new_line_id();
        assert_eq!(a.set_bus_line(l, &pts, 480, 600, 1200, 0, "B".into()), 0, "{}", a.issues());
        // (automatic stops share their cost out over the road, a stop's worth every 400 m)
        assert_eq!(a.set_bus_spacing(l, 1000.0), 0, "{}", a.issues());
        assert_eq!(a.construct_line(l), 0, "{}", a.issues());
        let plain = a.save();
        assert!(!plain.windows(4).any(|w| w == b"LBZ1"));
        let (standard, run) = (cars_needed(&a.w)[2], [a.stop_times(l, 0, 0), a.stop_departures(l, 0, 0)]);
        assert!(standard > 0 && a.fleets()[2] == standard && a.w.svc.lines[l as usize].crush() == BUS_CRUSH);
        let (cash, running) = (a.cash(), run_hour(&a, 0));
        assert!(running > 0.0);
        assert_eq!(a.set_bus_size(l, size.code()), 0, "{}", a.issues());
        let ls = &a.w.svc.lines[l as usize];
        assert_eq!((ls.crush(), ls.rated(), ls.train_len), holds);
        let now = [a.stop_times(l, 0, 0), a.stop_departures(l, 0, 0)];
        if extra == 0.0 {
            assert_eq!(now, run, "the same speed and stops");
        } else {
            assert!(run[1].len() == 4 && run[1].iter().zip(&now[1]).enumerate().all(|(i, (was, t))| (t - was - extra * i as f64).abs() < 1e-9), "{run:?} {now:?}");
        }
        let need = cars_needed(&a.w)[fleet];
        assert!(need >= standard && (extra > 0.0 || need == standard));
        assert!(cars_needed(&a.w)[2] == 0 && a.fleets()[2] == standard && a.fleets()[fleet] == need);
        assert!((cash - a.cash() - need as f64 * price).abs() < 1e-6, "{}", cash - a.cash());
        let want = running * run_km / RUN_COST_BUS_KM;
        assert!((run_hour(&a, 0) - want).abs() < 1e-12, "{} {want}", run_hour(&a, 0));
        // undone: Standard again, the bigger buses kept as spares; redone
        assert_eq!(a.undo(), 0, "{}", a.issues());
        assert_eq!((a.bus_size(l), cars_needed(&a.w)[fleet], a.fleets()[fleet]), (BusSize::Standard.code(), 0, need));
        assert_eq!(a.redo(), 0, "{}", a.issues());
        assert_eq!(a.bus_size(l), size.code());
        // a size past the last is refused; a redraw (final on a constructed line) keeps the size
        assert_ne!(a.set_bus_size(l, 3), 0);
        assert_eq!(a.set_bus_route(l, &[0.0, 50.0, k, 1500.0, 50.0, k, 3000.0, 50.0, k]), 0, "{}", a.issues());
        assert_eq!(a.bus_size(l), size.code());
        let saved = a.save();
        assert!(saved.windows(4).any(|w| w == b"LBZ1"));
        assert_eq!(TrackApi::save_unread(&saved), 0);
        let mut b = api();
        assert!(b.load(&saved));
        assert_eq!((b.bus_size(l), b.w.svc.lines[l as usize].crush()), (size.code(), holds.0));
        assert_eq!(b.save(), saved, "a save with bus sizes round trips to the bit");
    }
}

#[test]
fn t6512_set_stops_refuses_bus_ferry_and_non_station() {
    let mut a = api();
    let free = |x: f64, y: f64| [0.0, 0.0, x, y, 0.0];
    let ends: Vec<f64> = free(0.0, 0.0).into_iter().chain(free(2000.0, 0.0)).collect();
    assert_eq!(a.add_route(&ends, &[], 2, false), 0, "{}", a.issues());
    let ns: Vec<u32> = a.nodes_info().chunks(10).map(|c| c[0] as u32).collect();
    let (s0, s1) = (tool_station(&mut a, ns[0], 200, "A"), tool_station(&mut a, ns[1], 200, "B"));
    let rail = a.new_line_id();
    assert_eq!(a.set_line_with_trains(rail, &[s0, s1], 2, 1, 1, 4, 0, "R".into()), 0, "{}", a.issues());

    let extra: Vec<f64> = free(0.0, 1000.0).into_iter().chain(free(1000.0, 1000.0)).collect();
    assert_eq!(a.add_route(&extra, &[], 2, false), 0, "{}", a.issues());
    let plain = a.nodes_info().chunks(10).map(|c| c[0] as u32).find(|&n| n != s0 && n != s1).unwrap();
    assert!(!a.w.net.is_station(plain));

    let bus = a.new_line_id();
    assert_eq!(a.set_bus_line(bus, &[0.0, 2000.0, 1.0, 2000.0, 2000.0, 1.0], 480, 600, 1200, 0, "Bus".into()), 0, "{}", a.issues());
    let bus_stops = a.line_stops(bus);
    assert!(bus_stops.len() >= 2 && !a.w.net.is_station(bus_stops[0]));

    assert_eq!(a.add_port(0.0, -500.0, 0.0, -400.0, "P0".into()), 0, "{}", a.issues());
    let p0 = a.last_port();
    assert_eq!(a.add_port(2000.0, -500.0, 2000.0, -400.0, "P1".into()), 0, "{}", a.issues());
    let p1 = a.last_port();
    let ferry = a.new_line_id();
    let route = [0.0, -400.0, crate::track::ferry::K_PORT as f64, 25.0 / 3.6, 2000.0, -400.0, crate::track::ferry::K_PORT as f64, 25.0 / 3.6];
    assert_eq!(a.set_ferry_line(ferry, &[p0, p1], &route, 900, 1200, 1800, 0, "F".into()), 0, "{}", a.issues());

    assert_ne!(a.set_stops(bus, &bus_stops), 0);
    assert!(matches!(a.issues.as_slice(), [Issue::LinePath { line }] if *line == bus), "{:?}", a.issues);
    assert_ne!(a.set_stops(ferry, &[p0, p1]), 0);
    assert!(matches!(a.issues.as_slice(), [Issue::LinePath { line }] if *line == ferry), "{:?}", a.issues);
    assert_ne!(a.set_stops(rail, &[s0, bus_stops[0]]), 0);
    assert!(matches!(a.issues.as_slice(), [Issue::LinePath { line }] if *line == rail), "{:?}", a.issues);
    assert_ne!(a.set_stops(rail, &[s0, plain]), 0);
    assert!(matches!(a.issues.as_slice(), [Issue::LinePath { line }] if *line == rail), "{:?}", a.issues);
}

#[test]
fn a_train_line_refuses_a_brt_station_as_a_stop() {
    let mut a = api();
    let (l, st) = rail(&mut a, 4, 2000.0);
    let b = a.new_line_id();
    assert_eq!(a.set_bus_line(b, &[0.0, 200.0, 1.0, 4000.0, 200.0, 1.0], 480, 600, 1200, 0, "B".into()), 0, "{}", a.issues());
    assert_eq!(a.set_bus_brt(b, true), 0, "{}", a.issues());
    assert_eq!(a.add_brt_station(2000.0, 220.0, 0.0, "Mid".into()), 0, "{}", a.issues());
    let brt = a.last_brt_station();

    let fresh = a.new_line_id();
    assert_ne!(a.set_line_with_trains(fresh, &[brt], 2, 1, 0, 0, 0, "T".into()), 0);
    assert!(a.issue_kinds().contains("BrtStop"), "{}", a.issue_kinds());
    assert!(!a.w.net.line_ok(fresh));

    assert_ne!(a.add_stop(l, brt), 0);
    assert!(a.issue_kinds().contains("BrtStop"), "{}", a.issue_kinds());
    assert_eq!(a.line_stops(l), st);

    assert_ne!(a.one_way_stop(l, brt), 0);
    assert!(a.issue_kinds().contains("BrtStop"), "{}", a.issue_kinds());
    assert_eq!(a.line_stops(l), st);

    let with_brt: Vec<u32> = st.iter().copied().chain([brt]).collect();
    assert_ne!(a.set_stops(l, &with_brt), 0);
    assert!(a.issue_kinds().contains("BrtStop"), "{}", a.issue_kinds());
    assert_eq!(a.line_stops(l), st);

    assert_ne!(a.put_stop_by(l, 0, false, brt, 2, 255), 0);
    assert!(a.issue_kinds().contains("BrtStop"), "{}", a.issue_kinds());
    assert_eq!(a.line_stops(l), st);

    let tiers = a.stop_tiers(l);
    let brt_tier = tiers.chunks_exact(3).find(|c| c[0] == brt as f64).map(|c| c[1]);
    assert_eq!(brt_tier, Some(10.0), "BRT station should be tier 10: {tiers:?}");
}

#[test]
fn a_saved_train_lines_brt_stop_is_dropped_on_load() {
    let mut a = api();
    let (l, st) = rail(&mut a, 2, 2000.0);
    let b = a.new_line_id();
    assert_eq!(a.set_bus_line(b, &[0.0, 200.0, 1.0, 2000.0, 200.0, 1.0], 480, 600, 1200, 0, "B".into()), 0, "{}", a.issues());
    assert_eq!(a.set_bus_brt(b, true), 0, "{}", a.issues());
    assert_eq!(a.add_brt_station(1000.0, 220.0, 0.0, "Mid".into()), 0, "{}", a.issues());
    let brt = a.last_brt_station();

    // (a) A built rail line saved unrouted with a BRT stop between its real stops.
    let mut d = a.w.net.line_data(l).unwrap();
    let with_brt = vec![st[0], brt, st[1]];
    d.stops = with_brt.clone();
    d.path = vec![];
    d.back = None;
    d.only.push((brt, 1));
    d.circuit.set_runs(&a.w.net, [
        with_brt.iter().map(|&s| crate::track::runs::RunStop::auto(s)).collect(),
        with_brt.iter().rev().map(|&s| crate::track::runs::RunStop::auto(s)).collect(),
    ]);
    a.w.net.set_line(l, Some(d.clone())).unwrap();

    // (b) A rail line whose only stop is the BRT station.
    (d.stops, d.path, d.back, d.only) = (vec![brt], vec![], None, vec![]);
    d.circuit.set_runs(&a.w.net, [vec![], vec![]]);
    let only_brt = a.w.net.alloc_line();
    a.w.net.set_line(only_brt, Some(d)).unwrap();

    let saved = a.save();
    assert!(a.load(&saved));

    assert_eq!(a.line_stops(l), st);
    assert!(a.w.net.line_only(l).iter().all(|x| !a.w.net.trackless(x.0)), "dropped BRT stop's board/disembark mark cleared");
    assert!(a.w.net.check_line(l).is_ok(), "{:?}", a.w.net.check_line(l));
    assert!(a.w.svc.lines[l as usize].running, "dropped BRT stop should leave the train line running");

    assert!(a.w.net.line_ok(only_brt) && a.line_stops(only_brt).is_empty() && !a.w.net.line_broken[only_brt as usize]);
    assert!(a.w.net.check_line(only_brt).is_ok());

    assert!(stops(&a, b).iter().any(|s| s[5] == brt as f64), "BRT bus line still stops at its BRT station: {:?}", stops(&a, b));

    for id in 0..a.w.net.line_count() as u32 {
        if a.w.net.line_ok(id) && !a.w.net.is_bus(id) && !a.w.net.is_ferry(id) {
            assert!(a.w.net.line_stops(id).iter().all(|&s| !a.w.net.is_brt_station(s)), "line {id} kept a BRT stop");
            assert!(
                a.w.net.line_runs(id).iter().flatten().all(|s| !a.w.net.is_brt_station(s.serves) && !a.w.net.is_brt_station(s.node)),
                "line {id} kept a BRT run stop"
            );
        }
    }
}

#[test]
fn a_built_bus_line_says_which_brt_stations_it_skips() {
    let mut a = api();
    let line = |a: &mut TrackApi, y: f64, brt: bool| {
        let l = a.new_line_id();
        assert_eq!(a.set_bus_line(l, &[0.0, y, 1.0, 6000.0, y, 1.0], 480, 600, 1200, 0, "B".into()), 0, "{}", a.issues());
        if brt {
            assert_eq!(a.set_bus_brt(l, true), 0, "{}", a.issues());
        }
        assert_eq!(a.construct_line(l), 0, "{}", a.issues());
        l
    };
    let plain = line(&mut a, 0.0, false);
    let brt_built = line(&mut a, 5.0, true);
    let brt_bp = line(&mut a, 10.0, false);

    // a built BRT station, then blueprint BRT lanes on `brt_bp`, then an unbuilt BRT station
    assert_eq!(a.add_brt_station(2000.0, 20.0, 0.0, "Built".into()), 0, "{}", a.issues());
    let s_built = a.last_brt_station();
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert_eq!(a.set_bus_brt(brt_bp, true), 0, "{}", a.issues());
    assert_eq!(a.add_brt_station(4000.0, 20.0, 0.0, "Planned".into()), 0, "{}", a.issues());
    let s_bp = a.last_brt_station();
    a.settle_owed();

    let reach = |a: &TrackApi, l: u32| -> Vec<(u32, u8)> {
        a.bus_reach(l).chunks_exact(6).map(|r| (r[0] as u32, r[5] as u8)).collect()
    };
    let has_stop = |a: &TrackApi, l: u32, s: u32| stops(a, l).iter().any(|c| c[5] == s as f64);

    for l in [plain, brt_built, brt_bp] {
        assert_eq!(reach(&a, l), vec![(s_built, 0), (s_bp, 1)]);
        assert!(has_stop(&a, l, s_built) && !has_stop(&a, l, s_bp));
    }

    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    for l in [plain, brt_built, brt_bp] {
        assert_eq!(reach(&a, l), vec![(s_built, 0), (s_bp, 0)]);
        assert!(has_stop(&a, l, s_built) && has_stop(&a, l, s_bp));
    }
}

#[test]
fn a_manual_bus_line_stops_at_a_station_on_each_pass() {
    let mut a = api();
    let add_st = |a: &mut TrackApi, x: f64, y: f64, name: &str| {
        assert_eq!(a.add_brt_station(x, y, 0.0, name.into()), 0, "{}", a.issues());
        a.last_brt_station()
    };
    // U-shaped route: out along y = 0, back along y = 150 (stations at y = 75 are ~57 m from each street)
    let s_far = add_st(&mut a, 1000.0, 75.0, "Far");
    let s_turn = add_st(&mut a, 2650.0, 75.0, "Turn");
    let b = a.new_line_id();
    let route = [0.0, 0.0, 1.0, 3000.0, 0.0, 3.0, 3000.0, 150.0, 3.0, 0.0, 150.0, 3.0];
    assert_eq!(a.set_bus_line(b, &route, 480, 600, 1200, 0, "U".into()), 0, "{}", a.issues());
    assert_eq!(a.set_bus_brt(b, true), 0, "{}", a.issues());

    let reach_rows = |a: &TrackApi, l: u32| -> Vec<(u32, f64, f64, u8)> {
        a.bus_reach(l).chunks_exact(6).map(|r| (r[0] as u32, r[3], r[4], r[5] as u8)).collect()
    };
    let count_stops = |a: &TrackApi, l: u32, s: u32| stops(a, l).iter().filter(|c| c[5] == s as f64).count();

    // Auto stops once at each station and lists each once in reach
    assert_eq!(count_stops(&a, b, s_far), 1);
    assert_eq!(count_stops(&a, b, s_turn), 1);
    assert_eq!(reach_rows(&a, b).iter().filter(|r| r.0 == s_far).count(), 1);
    assert_eq!(reach_rows(&a, b).iter().filter(|r| r.0 == s_turn).count(), 1);

    // Manual: s_far (> 1 km between passes) appears twice in reach; s_turn (< 1 km between passes) once
    assert_eq!(a.set_bus_hand(b), 0, "{}", a.issues());
    let far_passes: Vec<_> = reach_rows(&a, b).into_iter().filter(|r| r.0 == s_far).collect();
    assert_eq!(far_passes.len(), 2, "two passes of s_far: {far_passes:?}");
    assert!((far_passes[0].2 - 0.0).abs() < 1.0 && (far_passes[1].2 - 150.0).abs() < 1.0, "one on each street: {far_passes:?}");
    assert_eq!(reach_rows(&a, b).iter().filter(|r| r.0 == s_turn).count(), 1, "near-turn passes under 1 km merge");

    // clicking beside each pass puts two consecutive stops at s_far with none between
    assert_eq!(a.set_bus_stop(b, 1000.0, 0.0, true), 0, "{}", a.issues());
    assert_eq!(a.set_bus_stop(b, 1000.0, 150.0, true), 0, "{}", a.issues());
    let st = stops(&a, b);
    assert_eq!(st.len(), 4, "end, s_far pass 1, s_far pass 2, end: {st:?}");
    assert_eq!(st[1][5], s_far as f64);
    assert_eq!(st[2][5], s_far as f64);
    assert!((st[1][2] - 0.0).abs() < 1.0 && (st[2][2] - 150.0).abs() < 1.0, "{st:?}");
    let times = a.stop_times(b, 0, 0);
    assert_eq!(times.len(), 4, "stop times for all 4 stops: {times:?}");
    assert!(times.windows(2).all(|w| w[1] > w[0]), "increasing stop times: {times:?}");

    // survives save and load
    let saved = a.save();
    assert!(a.load(&saved));
    let st2 = stops(&a, b);
    assert_eq!(st2.len(), 4, "after load: {st2:?}");
    assert_eq!(st2[1][5], s_far as f64);
    assert_eq!(st2[2][5], s_far as f64);
    assert_eq!(a.stop_times(b, 0, 0).len(), 4);
}

#[test]
fn a_station_near_a_manual_loops_closing_corner_has_one_pass() {
    let mut a = api();
    assert_eq!(a.add_brt_station(150.0, 150.0, 0.0, "Corner".into()), 0, "{}", a.issues());
    let st = a.last_brt_station();
    let b = a.new_line_id();
    // closed 2 km square loop; (150, 150) is ~212 m from closing corner (0, 0) (not anchor) and 150 m from both legs (300 m apart around the corner)
    let route = [0.0, 0.0, 1.0, 2000.0, 0.0, 3.0, 2000.0, 2000.0, 3.0, 0.0, 2000.0, 3.0, 0.0, 0.0, 3.0];
    assert_eq!(a.set_bus_line(b, &route, 480, 600, 1200, 0, "Loop".into()), 0, "{}", a.issues());
    assert_eq!(a.set_bus_brt(b, true), 0, "{}", a.issues());
    assert_eq!(a.set_bus_hand(b), 0, "{}", a.issues());

    let reach = a.bus_reach(b);
    let passes: Vec<_> = reach.chunks_exact(6).filter(|r| r[0] as u32 == st).collect();
    assert_eq!(passes.len(), 1, "one pass around the closing corner: {passes:?}");

    assert_eq!(a.set_bus_stop(b, 150.0, 0.0, true), 0, "{}", a.issues());
    assert_eq!(a.set_bus_stop(b, 0.0, 150.0, true), 0, "{}", a.issues());
    assert_eq!(stops(&a, b).iter().filter(|c| c[5] == st as f64).count(), 1, "at most one stop at the corner station: {:?}", stops(&a, b));
}

/// A Manual bus line 100 m beside a rail line with stations every 2 km; the rail stations and the line.
fn manual_beside_rail(a: &mut TrackApi) -> (Vec<u32>, u32) {
    let (_, st) = rail(a, 8, 2000.0);
    let b = a.new_line_id();
    assert_eq!(a.set_bus_line(b, &[500.0, 100.0, 1.0, 7500.0, 100.0, 3.0], 480, 600, 1200, 0, "Hand".into()), 0, "{}", a.issues());
    assert_eq!(a.set_bus_hand(b), 0);
    (st, b)
}

/// A station at (x, y) on a short track of its own, its platform from the track's west end.
fn station_at(a: &mut TrackApi, x: f64, y: f64, name: &str) -> u32 {
    assert_eq!(a.add_route(&[0.0, 0.0, x - 63.0, y, -1.0, 0.0, 0.0, x + 500.0, y, -1.0], &[], 2, false), 0, "{}", a.issues());
    let n = a.nodes_info().chunks_exact(10).find(|c| c[1] == x - 63.0 && c[2] == y).unwrap()[0] as u32;
    let s = tool_station(a, n, 120, name);
    assert!((a.w.net.node_x[s as usize] - x).abs() < 1.0, "{}", a.w.net.node_x[s as usize]);
    a.settle_owed();
    s
}

fn stations_of(a: &TrackApi, l: u32) -> Vec<u32> {
    stops(a, l).iter().filter(|c| c[5] >= 0.0).map(|c| c[5] as u32).collect()
}

/// T-6490: a stop placed at a station stays there when another opens nearer the route; a street stop joins the nearer.
#[test]
fn a_bus_stop_stays_at_the_station_it_was_placed_at() {
    let mut a = api();
    let (st, b) = manual_beside_rail(&mut a);
    assert_eq!(a.put_bus_stop(b, 2000.0, 100.0, false, Some(st[1]), None), 0, "{}", a.issues());
    assert_eq!(a.set_bus_stop(b, 6000.0, 100.0, true), 0, "{}", a.issues());
    assert_eq!(stations_of(&a, b), [st[1], st[3]]);
    let near = [station_at(&mut a, 2040.0, 140.0, "Near"), station_at(&mut a, 6040.0, 140.0, "Nearer")];
    assert_eq!(stations_of(&a, b), [st[1], near[1]]);
    // both of two close stations can be clicked
    let reach: Vec<u32> = a.bus_reach(b).chunks_exact(6).map(|r| r[0] as u32).collect();
    assert!(reach.contains(&st[1]) && reach.contains(&near[0]), "{reach:?}");
    let saved = a.save();
    assert!(a.load(&saved));
    assert_eq!(stations_of(&a, b), [st[1], near[1]]);
    assert_eq!(a.save(), saved);
    // on Auto and back, and on a copy
    assert_eq!((a.set_bus_spacing(b, 0.0), a.set_bus_hand(b)), (0, 0));
    let copy = a.new_line_id();
    assert_eq!(a.copy_line(b, copy, "Copy".into(), None, None, None), 0, "{}", a.issues());
    a.settle_owed();
    assert_eq!((stations_of(&a, b), stations_of(&a, copy)), (vec![st[1], near[1]], vec![st[1], near[1]]));
    assert_ne!(a.put_bus_stop(b, 3000.0, 100.0, false, Some(u32::MAX), None), 0, "no station there");
}

/// T-6490: a save from before stops stored their station has it stored on load: nothing moves, and it stays from then on.
#[test]
fn an_older_saves_bus_stops_are_stored_at_the_stations_they_are_at() {
    let mut a = api();
    let (st, b) = manual_beside_rail(&mut a);
    for x in [2050.0, 4500.0] {
        assert_eq!(a.set_bus_stop(b, x, 100.0, true), 0, "{}", a.issues());
    }
    let before = a.bus_stops(b);
    let saved = a.save();
    assert!(!saved.windows(4).any(|w| w == b"LBA1"));
    a.set_load_level(save::HAND_STATIONS_LEVEL - 1);
    assert!(a.load(&saved));
    assert_eq!(a.bus_stops(b).iter().map(|v| v.to_bits()).collect::<Vec<_>>(), before.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
    station_at(&mut a, 2040.0, 140.0, "Near");
    let later = station_at(&mut a, 4540.0, 140.0, "Street");
    assert_eq!(stations_of(&a, b), [st[1], later], "the street stop still joins a station built later");

    // a loop out and back 20 m apart, a stop on both ways: each way is at a station of its own, so it is neither's
    let mut a = api();
    let b = a.new_line_id();
    let route = [0.0, 0.0, 1.0, 1000.0, 0.0, 1.0, 1000.0, 20.0, 1.0, 0.0, 20.0, 1.0, 0.0, 0.0, 1.0];
    assert_eq!(a.set_bus_line(b, &route, 480, 600, 1200, 0, "Loop".into()), 0, "{}", a.issues());
    assert_eq!(a.set_bus_hand(b), 0);
    let two = [-50.0, 70.0].map(|y| {
        assert_eq!(a.add_brt_station(800.0, y, 0.0, "Side".into()), 0, "{}", a.issues());
        a.last_brt_station()
    });
    a.settle_owed();
    assert_eq!(a.set_bus_stop(b, 800.0, 0.0, true), 0, "{}", a.issues());
    assert_eq!(stations_of(&a, b), two);
    let saved = a.save();
    a.set_load_level(save::HAND_STATIONS_LEVEL - 1);
    assert!(a.load(&saved));
    assert_eq!(stations_of(&a, b), two);
    let hand = a.w.net.line_bus[b as usize].as_ref().unwrap().hand.clone().unwrap();
    assert!(hand.iter().all(|h| h.at == bus::HandAt::Near), "{hand:?}");
}

/// T-6490: a stop goes with its station along the route, and taking it out takes that stop, not the one its old point is
/// near; a redraw past the station keeps it.
#[test]
fn a_bus_stop_follows_its_station_and_comes_out_there() {
    let mut a = api();
    let b = a.new_line_id();
    assert_eq!(a.set_bus_line(b, &[0.0, 0.0, 1.0, 6000.0, 0.0, 1.0], 480, 600, 1200, 0, "Hand".into()), 0, "{}", a.issues());
    assert_eq!(a.set_bus_hand(b), 0);
    assert_eq!(a.add_brt_station(2000.0, 20.0, 0.0, "Road".into()), 0, "{}", a.issues());
    let s = a.last_brt_station();
    assert_eq!(a.put_bus_stop(b, 2000.0, 0.0, false, Some(s), None), 0, "{}", a.issues());
    let xs = |a: &TrackApi| stops(a, b).iter().map(|c| (c[1].round(), c[5])).collect::<Vec<_>>();
    let node = a.w.net.node_data(s).unwrap();
    let at = |x: f64| Op::Node { id: s, data: Some(NodeData { x, ..node.clone() }) };
    assert_eq!(a.run(at(2600.0)), 0, "{}", a.issues());
    a.settle_owed();
    assert_eq!(a.set_bus_stop(b, 2050.0, 0.0, true), 0, "{}", a.issues());
    let (road, street, ends) = ((2600.0, s as f64), (2050.0, -1.0), [(0.0, -1.0), (6000.0, -1.0)]);
    assert_eq!(xs(&a), [ends[0], street, road, ends[1]]);
    assert_eq!(a.set_bus_stop(b, 2600.0, 0.0, false), 0);
    assert_eq!(xs(&a), [ends[0], street, ends[1]], "the station's stop came out, the street one stays");
    assert_eq!(a.undo(), 0);
    // the new route is over 200 m from where the stop was put, and passes the station
    assert_eq!(a.set_bus_route(b, &[2600.0, -2000.0, 1.0, 2600.0, 2000.0, 1.0]), 0, "{}", a.issues());
    assert_eq!(stations_of(&a, b), [s]);
}

/// T-6490: a deleted station's stop is a street stop, which no station later made on the same node takes; an undo gives
/// it back.
#[test]
fn deleting_a_station_leaves_its_bus_stop_on_the_street() {
    let mut a = api();
    let b = a.new_line_id();
    assert_eq!(a.set_bus_line(b, &[0.0, 0.0, 1.0, 6000.0, 0.0, 1.0], 480, 600, 1200, 0, "Hand".into()), 0, "{}", a.issues());
    assert_eq!(a.set_bus_hand(b), 0);
    assert_eq!(a.add_brt_station(2000.0, 20.0, 0.0, "Road".into()), 0, "{}", a.issues());
    let s = a.last_brt_station();
    assert_eq!(a.put_bus_stop(b, 2000.0, 0.0, false, Some(s), None), 0, "{}", a.issues());
    let tph = a.w.net.line_tph[b as usize];
    assert_eq!(a.remove_station(s), 0, "{}", a.issues());
    a.settle_owed();
    assert_eq!((stops(&a, b).len(), stations_of(&a, b), a.w.net.line_tph[b as usize]), (3, vec![], tph));
    assert_eq!(a.undo(), 0);
    assert_eq!(stations_of(&a, b), [s]);
    assert!(a.w.net.line_bus[b as usize].as_ref().unwrap().placed_at(s));
    assert_eq!(a.redo(), 0);
    a.settle_owed();
    assert_eq!(a.add_brt_station(4000.0, 20.0, 0.0, "Other".into()), 0, "{}", a.issues());
    a.settle_owed();
    assert_eq!(a.last_brt_station(), s, "the node is used again");
    assert_eq!((stops(&a, b).len(), stations_of(&a, b)), (3, vec![]));
}

/// T-6490: marks are saved by the stop's place in the list, so the stations are read before them.
#[test]
fn a_boarding_mark_keeps_its_stop_through_a_save_with_two_close_stations() {
    use crate::track::net::{pack_only, BOARD_ONLY};
    let mut a = api();
    let (st, b) = manual_beside_rail(&mut a);
    let near = station_at(&mut a, 2040.0, 140.0, "Near");
    assert_eq!(a.put_bus_stop(b, 2000.0, 100.0, false, Some(st[1]), None), 0, "{}", a.issues());
    assert_eq!(a.put_bus_stop(b, 2040.0, 100.0, false, Some(near), None), 0, "{}", a.issues());
    assert_eq!(stations_of(&a, b), [st[1], near]);
    let mut d = a.w.net.line_data(b).unwrap();
    d.only = vec![(st[1], pack_only(BOARD_ONLY, 0))];
    assert_eq!(a.run(Op::Line { id: b, data: Some(d) }), 0, "{}", a.issues());
    let marks = a.w.net.line_only(b).to_vec();
    let saved = a.save();
    assert!(a.load(&saved));
    assert_eq!((stations_of(&a, b), a.w.net.line_only(b).to_vec()), (vec![st[1], near], marks));
}

/// An Auto bus line through `route`'s points on the street.
fn bus_over(a: &mut TrackApi, route: &[[f64; 2]]) -> u32 {
    let b = a.new_line_id();
    assert_eq!(a.set_bus_line(b, &street(route), 480, 600, 1200, 0, "Ends".into()), 0, "{}", a.issues());
    b
}

fn street(route: &[[f64; 2]]) -> Vec<f64> {
    route.iter().flat_map(|p| [p[0], p[1], 1.0]).collect()
}

/// A line's first and last stops' stations.
fn ends_of(a: &TrackApi, l: u32) -> [f64; 2] {
    let s = stops(a, l);
    [s[0][5], s[s.len() - 1][5]]
}

/// T-7544: a route drawn to a station ends there when another opens nearer the street, short of the end or past it.
#[test]
fn a_bus_routes_ends_stay_at_their_stations() {
    for manual in [false, true] {
        let mut a = api();
        let (_, st) = rail(&mut a, 8, 2000.0);
        let b = bus_over(&mut a, &[[2000.0, 80.0], [6000.0, 80.0]]);
        if manual {
            assert_eq!(a.set_bus_hand(b), 0);
        }
        let at = if manual { vec![st[1], st[3]] } else { vec![st[1], st[2], st[3]] };
        assert_eq!(stations_of(&a, b), at);
        for (x, y) in [(5960.0, 100.0), (6040.0, 120.0), (1960.0, 100.0)] {
            station_at(&mut a, x, y, "Near");
            assert_eq!(stations_of(&a, b), at, "one built at {x}");
        }
        // a bus station merges with none: its stop comes before the end at the very same place
        assert_eq!(a.add_brt_station(6010.0, 80.0, 0.0, "Road".into()), 0, "{}", a.issues());
        a.settle_owed();
        assert_eq!(ends_of(&a, b), [st[1], st[3]].map(f64::from));
        let before = stations_of(&a, b);
        let saved = a.save();
        assert!(a.load(&saved));
        assert_eq!(stations_of(&a, b), before);
        assert_eq!(a.save(), saved);
        let copy = a.new_line_id();
        assert_eq!(a.copy_line(b, copy, "Copy".into(), None, None, None), 0, "{}", a.issues());
        a.settle_owed();
        assert_eq!(stations_of(&a, copy), before);
    }
}

/// T-7544: a deleted station's end goes to the one near it, not to a station later made on the same node; an undo gives
/// it back.
#[test]
fn deleting_a_station_frees_the_bus_routes_end() {
    let mut a = api();
    let brt = |a: &mut TrackApi, x: f64, y: f64| {
        assert_eq!(a.add_brt_station(x, y, 0.0, "Road".into()), 0, "{}", a.issues());
        a.settle_owed();
        a.last_brt_station()
    };
    let s = brt(&mut a, 6000.0, 0.0);
    let b = bus_over(&mut a, &[[0.0, 80.0], [6000.0, 80.0]]);
    let near = brt(&mut a, 6010.0, 80.0);
    assert_eq!(ends_of(&a, b), [-1.0, s as f64]);
    assert_eq!(a.remove_station(s), 0, "{}", a.issues());
    a.settle_owed();
    assert_eq!(ends_of(&a, b), [-1.0, near as f64]);
    assert_eq!(a.undo(), 0);
    assert_eq!(ends_of(&a, b), [-1.0, s as f64]);
    assert_eq!(a.redo(), 0);
    a.settle_owed();
    assert_eq!(brt(&mut a, 5950.0, 100.0), s, "the node is used again");
    assert_eq!(ends_of(&a, b), [-1.0, near as f64]);
}

/// T-7544: a redraw keeps each end left where it was, either way around, as the drawing tool's quote has it; an end drawn
/// somewhere new is at the station there.
#[test]
fn a_redrawn_bus_route_keeps_the_ends_left_in_place() {
    let mut a = api();
    let (_, st) = rail(&mut a, 8, 2000.0);
    let [from, to] = [[2000.0, 80.0], [6000.0, 80.0]];
    let b = bus_over(&mut a, &[from, to]);
    for x in [2040.0, 5960.0] {
        station_at(&mut a, x, 100.0, "Near");
    }
    let ids = |k: [usize; 2]| k.map(|k| st[k] as f64);
    // x, y and station per stop
    let quoted = |q: &[f64]| q[4..4 + 4 * q[3] as usize].chunks_exact(4).map(|c| [c[0], c[1], c[3]]).collect::<Vec<_>>();
    let made = |a: &TrackApi| stops(a, b).iter().map(|c| [c[1], c[2], c[5]]).collect::<Vec<_>>();
    for (route, ends) in [(vec![from, [4000.0, 900.0], to], ids([1, 3])), (vec![to, from], ids([3, 1])), (vec![from, [4000.0, 80.0]], ids([1, 2]))] {
        let quote = a.bus_quote(b, &street(&route));
        assert_eq!(a.set_bus_route(b, &street(&route)), 0, "{}", a.issues());
        assert_eq!(ends_of(&a, b), ends, "{route:?}");
        assert_eq!(quoted(&quote), made(&a), "{route:?}");
    }
    station_at(&mut a, 3960.0, 100.0, "Nearer");
    assert_eq!(ends_of(&a, b), ids([1, 2]));
    // a constructed line redrawn to a blueprint station ends there once it is constructed
    assert_eq!(a.construct_line(b), 0, "{}", a.issues());
    let brt = |a: &mut TrackApi, x: f64, y: f64| {
        assert_eq!(a.add_brt_station(x, y, 0.0, "Road".into()), 0, "{}", a.issues());
        a.settle_owed();
        a.last_brt_station()
    };
    // short of the route's end, so the stop built at the end below is past it
    let drawn = brt(&mut a, 4975.0, 100.0);
    let route = street(&[from, [5000.0, 80.0]]);
    let quote = a.bus_quote(b, &route);
    assert_eq!(quoted(&quote).last().unwrap()[2], drawn as f64);
    assert_eq!(a.set_bus_route(b, &route), 0, "{}", a.issues());
    let nearer = brt(&mut a, 5000.0, 70.0);
    assert_eq!(a.construct(&[], &[nearer]), 0, "{}", a.issues());
    a.settle_owed();
    assert_eq!(ends_of(&a, b)[1], nearer as f64);
    assert_eq!(a.construct(&[], &[drawn]), 0, "{}", a.issues());
    a.settle_owed();
    assert_eq!(ends_of(&a, b)[1], drawn as f64);
    let saved = a.save();
    assert!(a.load(&saved));
    assert_eq!(ends_of(&a, b)[1], drawn as f64);
}

/// T-7544: a loop's one end stays at its station too, and one built nearer its closing point is no stop beside it.
#[test]
fn a_bus_loop_keeps_the_station_it_closes_at() {
    for manual in [false, true] {
        let mut a = api();
        let (_, st) = rail(&mut a, 8, 2000.0);
        let b = bus_over(&mut a, &[[4000.0, 80.0], [5000.0, 80.0], [5000.0, 1080.0], [4000.0, 1080.0], [4000.0, 80.0]]);
        if manual {
            assert_eq!(a.set_bus_hand(b), 0);
        }
        assert_eq!(stations_of(&a, b), [st[2]; 2]);
        station_at(&mut a, 4040.0, 100.0, "Near");
        assert_eq!(stations_of(&a, b), [st[2]; 2]);
        let saved = a.save();
        assert!(a.load(&saved));
        assert_eq!(stations_of(&a, b), [st[2]; 2]);
    }
}

/// T-7544: only a loop's closing stop is held to its stored station: where the loop passes that station again farther on,
/// a street stop stays at the nearer one, through an older save's load too.
#[test]
fn a_manual_loop_passing_its_closing_station_again_keeps_the_stop_there() {
    let mut a = api();
    let (_, st) = rail(&mut a, 8, 2000.0);
    let near = station_at(&mut a, 4040.0, -125.0, "Near");
    let b = bus_over(&mut a, &[[4000.0, 80.0], [5500.0, 80.0], [5500.0, -100.0], [2500.0, -100.0], [2500.0, 80.0], [4000.0, 80.0]]);
    assert_eq!(a.set_bus_hand(b), 0);
    assert_eq!(a.set_bus_stop(b, 4040.0, -100.0, true), 0, "{}", a.issues());
    let on_far_pass = |a: &TrackApi| stops(a, b).iter().filter(|c| c[2] < 0.0).map(|c| c[5] as u32).collect::<Vec<_>>();
    assert_eq!((ends_of(&a, b), on_far_pass(&a)), ([st[2] as f64; 2], vec![near]));
    let before = a.bus_stops(b);
    a.w.net.line_bus[b as usize].as_mut().unwrap().ends = bus::STREET_ENDS;
    let saved = a.save();
    a.set_load_level(save::HAND_STATIONS_LEVEL - 1);
    assert!(a.load(&saved));
    assert_eq!(a.bus_stops(b).iter().map(|v| v.to_bits()).collect::<Vec<_>>(), before.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
}

/// T-7544: two lines crossing at a station that is one's end change there, and neither gets a stop at the crossing.
#[test]
fn lines_crossing_at_a_bus_routes_end_change_at_its_station() {
    let mut a = api();
    let (_, st) = rail(&mut a, 8, 2000.0);
    let ending = bus_over(&mut a, &[[2000.0, 80.0], [6000.0, 80.0]]);
    let across = bus_over(&mut a, &[[5980.0, -2000.0], [5980.0, 2000.0]]);
    station_at(&mut a, 5940.0, 100.0, "Near");
    for l in [ending, across] {
        let s = stops(&a, l);
        assert!(s.iter().any(|c| c[5] == st[3] as f64), "{s:?}");
        assert!(s.iter().all(|c| c[4] != KIND_CROSSING as f64), "{s:?}");
    }
}

/// T-7544: a save from before ends stored their station has them stored on load: nothing moves, and they stay from then on.
#[test]
fn an_older_saves_bus_ends_are_stored_at_the_stations_they_are_at() {
    let mut a = api();
    let (_, st) = rail(&mut a, 8, 2000.0);
    let b = bus_over(&mut a, &[[1000.0, 80.0], [6000.0, 80.0]]);
    a.w.net.line_bus[b as usize].as_mut().unwrap().ends = bus::STREET_ENDS;
    let bits = |a: &TrackApi| a.bus_stops(b).iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    let before = bits(&a);
    let saved = a.save();
    assert!(!saved.windows(4).any(|w| w == b"LBY1"));
    a.set_load_level(save::END_STATIONS_LEVEL - 1);
    assert!(a.load(&saved));
    assert_eq!(bits(&a), before);
    station_at(&mut a, 5960.0, 100.0, "Near");
    let later = station_at(&mut a, 1040.0, 100.0, "Street");
    assert_eq!(ends_of(&a, b), [later, st[3]].map(f64::from), "the street end still joins a station built later");
}

/// T-7544: marks are saved by the stop's place in the list, so the ends' stations are read before them.
#[test]
fn a_boarding_mark_on_a_bus_routes_end_keeps_its_stop_through_a_save() {
    use crate::track::net::{pack_only, BOARD_ONLY};
    let mut a = api();
    let (_, st) = rail(&mut a, 8, 2000.0);
    let b = bus_over(&mut a, &[[2000.0, 80.0], [5000.0, 80.0]]);
    station_at(&mut a, 2040.0, 100.0, "Near");
    let mut d = a.w.net.line_data(b).unwrap();
    d.only = vec![(st[1], pack_only(BOARD_ONLY, 0))];
    assert_eq!(a.run(Op::Line { id: b, data: Some(d) }), 0, "{}", a.issues());
    let marks = a.w.net.line_only(b).to_vec();
    assert_eq!(marks.len(), 1);
    let saved = a.save();
    assert!(a.load(&saved));
    assert_eq!((ends_of(&a, b)[0], a.w.net.line_only(b).to_vec()), (st[1] as f64, marks));
}

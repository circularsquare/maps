//! T-2193: ports and ferry lines through the clock worker's API.

use super::*;
use crate::track::boarding::{PERIODS, QUEUE_STRIDE};
use crate::track::ferry::{K_PORT, K_ROUTE, K_WAYPOINT};
use crate::track::upgrades;
use crate::track::wasm::test_util::run_hour;

fn api() -> TrackApi {
    let mut a = TrackApi::new(-73.985, 40.758, true);
    a.set_cash(1e6);
    a
}

/// A port with its landing 100 m south of its berth at (x, 0).
fn port(a: &mut TrackApi, x: f64, name: &str) -> u32 {
    port_at(a, x, 0.0, name)
}

fn port_at(a: &mut TrackApi, x: f64, y: f64, name: &str) -> u32 {
    assert_eq!(a.add_port(x, y - 100.0, x, y, name.into()), 0, "{}", a.issues());
    a.last_port()
}

/// A straight route along y = 0 through `xs`, the given ones ports, every point at `kmh`.
fn straight(xs: &[f64], ports: &[usize], kmh: f64) -> Vec<f64> {
    xs.iter().enumerate().flat_map(|(i, &x)| [x, 0.0, if ports.contains(&i) { K_PORT } else { K_ROUTE } as f64, kmh / 3.6]).collect()
}

fn ferry_line(a: &mut TrackApi, ports: &[u32], route: &[f64]) -> u32 {
    let l = a.new_line_id();
    assert_eq!(a.set_ferry_line(l, ports, route, 900, 1200, 1800, 0x1f77b4, "Ferry 1".into()), 0, "{}", a.issues());
    l
}

/// Rows of `blueprint_cost_items` of a kind: (count, US$M).
fn row(a: &mut TrackApi, kind: f64) -> Option<(f64, f64)> {
    a.blueprint_cost_items().chunks_exact(7).find(|r| r[0] == kind).map(|r| (r[5], r[6]))
}

#[test]
fn a_ferry_line_runs_its_boats_at_its_speeds_and_pays_ports_and_boats() {
    let mut a = api();
    let (p, q) = (port(&mut a, 0.0, "Whitehall"), port(&mut a, 8000.0, "St George"));
    assert!(a.is_port(p) && a.ports() == vec![p, q] && a.port_berth(q) == vec![8000.0, 0.0]);
    let cash = a.cash();
    let l = ferry_line(&mut a, &[p, q], &straight(&[0.0, 8000.0], &[0, 1], 25.0));
    assert!(a.is_ferry(l) && !a.is_bus(l) && a.ferry_lines() == vec![l]);
    assert_eq!(a.line_stops(l), vec![p, q]);
    // planned: nothing paid, nothing running; the quote has two ports, the free route and the boats
    assert!(!a.w.svc.lines[l as usize].running && a.cash() == cash);
    assert_eq!(row(&mut a, 12.0), Some((2.0, 2.0 * PORT_COST)));
    assert_eq!(row(&mut a, 14.0), Some((8000.0, 0.0)));
    // the run: 8 km at 25 km/h, one acceleration and one braking at the Medium boat's rate
    let medium = TrainType::MediumBoat.spec();
    let v = crate::track::ferry::quant_v(25.0 / 3.6) as f64;
    let run = 8000.0 / v + v / medium.accel;
    let t = a.stop_times(l, 0, 0);
    assert!((t[1] - run).abs() < 1e-6, "{t:?} {run}");
    assert!((a.stop_times(l, 1, 0)[1] - run).abs() < 1e-6);
    let q8 = a.ferry_quote(u32::MAX, &[p, q], &straight(&[0.0, 8000.0], &[0, 1], 25.0), 60.0);
    assert!((q8[0] - 8000.0).abs() < 1e-9 && (q8[1] - run).abs() < 1e-6 && q8[2] == 2.0 * PORT_COST && q8[3] == 1.0, "{q8:?}");
    // boats: the round trip (two runs and two turnarounds of 300 s) over the 15 minute headway
    let boats = auto_trains(2.0 * (run + 300.0), 900);
    assert_eq!(a.w.svc.lines[l as usize].trains[0], boats);
    assert_eq!(row(&mut a, 13.0), Some((boats as f64, boats as f64 * BOAT_PRICE)));
    let quote = a.line_build_cost(l);
    assert!((quote - 2.0 * PORT_COST).abs() < 1e-9, "{quote}");
    // construct: the ports at $10M and the boats at $8M, out of the boat fleet only
    assert_eq!(a.construct_line(l), 0, "{}", a.issues());
    let ls = &a.w.svc.lines[l as usize];
    assert!(ls.running && ls.ferry && ls.crush() == 480.0);
    assert!((cash - a.cash() - (2.0 * PORT_COST + boats as f64 * BOAT_PRICE)).abs() < 1e-6, "{}", cash - a.cash());
    assert_eq!((a.fleets()[3], cars_needed(&a.w)[3], a.fleet(), a.fleets()[2]), (boats, boats, 0, 0));
    // running: a Medium boat's rate a boat-km at the economy scale
    let hour = a.w.net.line_tph[l as usize][0] as f64 * 2.0 * 8.0 * medium.run_train_km * ECONOMY / 1e6;
    // boats run all day, so no period has any finishing after it
    let rates = a.line_run_rates(l);
    assert!((rates[0] / 1e6 - hour).abs() < 1e-12, "{rates:?} {hour}");
    // upkeep: the port rate for each port a game day, no station among them
    let (up, ports) = (a.upkeep(), 2.0 * port_upkeep());
    assert!((up[7] - ports).abs() < 1e-12 && up[8] == 2.0 && up[2] == 0.0 && up[4] == 0.0 && (up[0] - ports).abs() < 1e-12, "{up:?}");
    let shares = a.line_upkeep(&[4.0, 6.0, 4.0, 4.0, 6.0]);
    assert!(shares.len() == 4 && shares[0] == l as f64 && (shares[1] - ports).abs() < 1e-12, "{shares:?}");
    // a boat is drawn along the route, the way back from the far end
    let (x, y) = a.w.svc.position(&a.w.net, l, 0, 4000.0);
    assert!((x - 4000.0).abs() < 1e-9 && y.abs() < 1e-9);
    let (x, _) = a.w.svc.position(&a.w.net, l, 1, 1000.0);
    assert!((x - 7000.0).abs() < 1e-9);
    // redrawn with the same ports: free, undoable, still running
    let c0 = a.cash();
    assert!(!a.can_undo());
    assert_eq!(a.set_ferry_route(l, &[p, q], &straight(&[0.0, 4000.0, 8000.0], &[0, 2], 25.0)), 0, "{}", a.issues());
    assert!(a.cash() == c0 && a.can_undo() && a.w.svc.lines[l as usize].running);
    // removing the line: its ports stay, its boats become spares, and it can be undone
    assert_eq!(a.remove_line(l), 0, "{}", a.issues());
    assert!(a.can_undo() && a.is_port(p) && a.fleets()[3] == boats && cars_needed(&a.w)[3] == 0);
    // a second line sharing a constructed port and a new one takes the spare boats: only its new
    // port is paid
    let r = port(&mut a, -4000.0, "Battery");
    let m = ferry_line(&mut a, &[r, p], &straight(&[-4000.0, 0.0], &[0, 1], 25.0));
    let before = a.cash();
    assert_eq!(a.construct_line(m), 0, "{}", a.issues());
    let need = cars_needed(&a.w)[3];
    assert!(need > 0 && need <= boats && a.fleets()[3] == boats);
    assert!((before - a.cash() - PORT_COST).abs() < 1e-6, "{}", before - a.cash());
    // that line redrawn to a third port, planned: the port is constructed with it and paid now, with
    // any boats the longer line needs past the spares
    let s = port(&mut a, -8000.0, "Pier A");
    let (c1, f1) = (a.cash(), a.fleets()[3]);
    assert_eq!(a.set_ferry_route(m, &[s, r, p], &straight(&[-8000.0, -4000.0, 0.0], &[0, 1, 2], 25.0)), 0, "{}", a.issues());
    let bought = a.fleets()[3] - f1;
    assert!(a.w.net.station_built(s) && a.w.svc.lines[m as usize].running && a.fleets()[3] == cars_needed(&a.w)[3].max(f1));
    assert!((c1 - a.cash() - PORT_COST - bought as f64 * BOAT_PRICE).abs() < 1e-6, "{} {bought}", c1 - a.cash());
}

/// T-3922: a constructed port's waiting room pays its 0.1% a day with the port, in its line's share.
#[test]
fn a_ports_waiting_room_pays_upkeep_with_the_port() {
    let mut a = api();
    let (p, q) = (port(&mut a, 0.0, "Whitehall"), port(&mut a, 8000.0, "St George"));
    let l = ferry_line(&mut a, &[p, q], &straight(&[0.0, 8000.0], &[0, 1], 25.0));
    assert_eq!(a.construct_line(l), 0, "{}", a.issues());
    assert_eq!(a.set_station_upgrade(&[p], upgrades::WAITING_ROOM, true), 0, "{}", a.issues());
    let room = upgrades::WAITING_ROOM_COST * upgrades::UPKEEP_SHARE;
    let (up, ports) = (a.upkeep(), 2.0 * port_upkeep());
    assert!((up[7] - ports - room).abs() < 1e-12 && (up[9] - room).abs() < 1e-12 && up[2] == 0.0 && (up[0] - ports - room).abs() < 1e-12, "{up:?}");
    let shares = a.line_upkeep(&[4.0, 6.0, 4.0, 4.0, 6.0]);
    assert!(shares.len() == 4 && shares[0] == l as f64 && (shares[1] - up[0]).abs() < 1e-12, "{shares:?}");
}

#[test]
fn a_port_is_a_station_off_the_track() {
    let mut a = api();
    let p = port(&mut a, 0.0, "Pier");
    // no track to it
    let ends = [1.0, p as f64, 0.0, 0.0, 0.0, 0.0, 0.0, 1000.0, -100.0, 0.0];
    assert_ne!(a.add_route(&ends, &[], 2, false), 0);
    assert!(a.issue_kinds().contains("NotAtPort"), "{}", a.issue_kinds());
    // no platform upgrades, the waiting room apart (T-3419)
    assert_ne!(a.set_station_upgrade(&[p], upgrades::TERMINAL, true), 0);
    assert_ne!(a.set_station_upgrade(&[p], upgrades::PARK_RIDE, true), 0);
    assert_eq!(a.set_station_upgrade(&[p], upgrades::WAITING_ROOM, true), 0, "{}", a.issues());
    assert_eq!(a.station_upgrades(), vec![p, upgrades::WAITING_ROOM as u32]);
    assert_eq!(row(&mut a, 8.0), Some((1.0, upgrades::WAITING_ROOM_COST)));
    assert_eq!(a.set_station_upgrade(&[p], upgrades::WAITING_ROOM, false), 0, "{}", a.issues());
    // a berth out of reach
    assert_ne!(a.add_port(5000.0, -100.0, 5000.0, 900.0, "Far".into()), 0);
    assert!(a.issue_kinds().contains("PortBerth") && a.last_port() == u32::MAX, "{}", a.issue_kinds());
    // T-4989: the ghost's check is the click's own edit tried: the same refusal, and one that would work leaves nothing behind
    assert_ne!(a.preview_port(5000.0, -100.0, 5000.0, 900.0), 0);
    assert!(a.issue_kinds().contains("PortBerth"), "{}", a.issue_kinds());
    let ports = a.ports().len();
    assert_eq!(a.preview_port(5000.0, -100.0, 5000.0, 0.0), 0, "{}", a.issues());
    assert_eq!(a.ports().len(), ports);
    assert_eq!(a.preview_brt_station(3000.0, 20.0, 0.0), 0, "{}", a.issues());
    assert!(a.brt_stations().is_empty());
    // a bus along the shore stops there as at a train station
    let b = a.new_line_id();
    assert_eq!(a.set_bus_line(b, &[-3000.0, -250.0, 1.0, 3000.0, -250.0, 1.0], 480, 600, 1200, 0, "B".into()), 0, "{}", a.issues());
    assert!(a.bus_stops(b).chunks_exact(8).any(|c| c[5] == p as f64), "{:?}", a.bus_stops(b));
    // a passage to a station near it
    let q = port(&mut a, 250.0, "Pier 2");
    assert_eq!(a.link_stations(p, q), 0, "{}", a.issues());
    let l = ferry_line(&mut a, &[p, q], &straight(&[0.0, 250.0], &[0, 1], 10.0));
    // its route must start, stop and end at its ports' berths
    let refused = |a: &mut TrackApi, ports: &[u32], route: &[f64]| a.set_ferry_route(l, ports, route) != 0;
    assert!(refused(&mut a, &[p, q], &[0.0, 0.0, K_PORT as f64, 2.0, 250.0, 80.0, K_PORT as f64, 2.0]), "80 m off the berth");
    assert!(refused(&mut a, &[p, q], &straight(&[0.0, 250.0], &[0], 10.0)), "a port with no point");
    assert!(refused(&mut a, &[p], &straight(&[0.0, 250.0], &[0, 1], 10.0)), "one port");
    assert!(refused(&mut a, &[p, p], &straight(&[0.0, 0.0], &[0, 1], 10.0)), "no length");
    // a waypoint is passed, not stopped at
    assert_eq!(a.set_ferry_route(l, &[p, q], &[0.0, 0.0, K_PORT as f64, 2.0, 125.0, 40.0, K_WAYPOINT as f64, 2.0, 250.0, 0.0, K_PORT as f64, 2.0]), 0, "{}", a.issues());
    assert_eq!(a.stop_times(l, 0, 0).len(), 2);
    assert!(a.ferry_m(l) > 250.0);
    assert_eq!(a.remove_station(p), 0, "{}", a.issues());
    assert!(!a.is_port(p) && a.station_links().is_empty() && a.line_stops(l) == vec![q]);
}

/// docs/track-and-service.md "6.9 Ferry lines": removing a port takes it out of its lines, which keep their route
/// between the ports left.
#[test]
fn t7699_removing_a_port_takes_it_off_its_lines() {
    use crate::track::ferry::Boat;
    let at = |a: &mut TrackApi, x: f64, y: f64| {
        assert_eq!(a.add_port(x, y - 100.0, x, y, format!("{x} {y}")), 0, "{}", a.issues());
        a.last_port()
    };
    // a route at 25 km/h through (x, y, kind)
    let route = |pts: &[(f64, f64, u8)]| pts.iter().flat_map(|p| [p.0, p.1, p.2 as f64, 25.0 / 3.6]).collect::<Vec<f64>>();
    let built = |a: &mut TrackApi, ports: &[u32], r: &[f64]| {
        let l = ferry_line(a, ports, r);
        assert_eq!(a.construct_line(l), 0, "{}", a.issues());
        l
    };
    let remove = |a: &mut TrackApi, ports: &[u32]| {
        let cash = a.cash();
        assert_eq!(a.delete_pieces(&[], ports), 0, "{}", a.issues());
        a.settle_owed();
        assert!(ports.iter().all(|&p| !a.is_port(p)) && a.cash() == cash);
    };
    let runs = |a: &TrackApi, l: u32| a.w.svc.lines[l as usize].running && !a.line_broken(l);
    // x, y, kind of each route point
    let way = |a: &TrackApi, l: u32| a.ferry_route(l)[1..].chunks_exact(4).map(|c| (c[0], c[1], c[2] as u8)).collect::<Vec<_>>();
    let (w, r) = (K_WAYPOINT, K_ROUTE);

    // a middle port, then an end one
    let mut a = api();
    let p: Vec<u32> = [0.0, 4000.0, 8000.0, 12000.0].iter().map(|&x| at(&mut a, x, 0.0)).collect();
    let l = built(&mut a, &p, &route(&[(0.0, 0.0, K_PORT), (4000.0, 0.0, K_PORT), (6000.0, 50.0, w), (8000.0, 0.0, K_PORT), (9000.0, 0.0, r), (12000.0, 0.0, K_PORT)]));
    let (m, t) = (a.ferry_m(l), a.stop_times(l, 0, 0)[3]);
    remove(&mut a, &[p[1]]);
    assert!(runs(&a, l) && a.line_stops(l) == vec![p[0], p[2], p[3]] && a.ferry_m(l) == m);
    assert_eq!(way(&a, l), vec![(0.0, 0.0, K_PORT), (4000.0, 0.0, r), (6000.0, 50.0, w), (8000.0, 0.0, K_PORT), (9000.0, 0.0, r), (12000.0, 0.0, K_PORT)]);
    // the stand, and one braking and one acceleration
    let stop = 60.0 + crate::track::ferry::quant_v(25.0 / 3.6) as f64 / TrainType::MediumBoat.spec().accel;
    assert!((t - a.stop_times(l, 0, 0)[2] - stop).abs() < 1e-6, "{t} {stop}");
    let (was, cash) = (a.ferry_route(l), a.cash());
    remove(&mut a, &[p[3]]);
    assert!(runs(&a, l) && a.line_stops(l) == vec![p[0], p[2]]);
    assert_eq!(way(&a, l), vec![(0.0, 0.0, K_PORT), (4000.0, 0.0, r), (6000.0, 50.0, w), (8000.0, 0.0, K_PORT)]);
    // one undo puts back the constructed port, the stops and the route, free as a station's
    assert_eq!(a.undo(), 0, "{}", a.issues());
    a.settle_owed();
    assert!(a.w.net.station_built(p[3]) && runs(&a, l) && a.line_stops(l) == vec![p[0], p[2], p[3]]);
    assert!(a.ferry_route(l) == was && a.cash() == cash);

    // two lines, two ports in one edit, named by the question before it
    let mut a = api();
    let p: Vec<u32> = [0.0, 4000.0, 8000.0, 12000.0].iter().map(|&x| at(&mut a, x, 0.0)).collect();
    let l = built(&mut a, &p, &straight(&[0.0, 4000.0, 8000.0, 12000.0], &[0, 1, 2, 3], 25.0));
    let k = built(&mut a, &[p[1], p[2], p[3]], &straight(&[4000.0, 8000.0, 12000.0], &[0, 1, 2], 25.0));
    let gone = [p[1], p[2]];
    let row = |l: u32| [l as f64, 1.0, 0.0, 0.0, 2.0, p[1] as f64, p[2] as f64];
    assert_eq!(a.removal_report(&[], &[], &[], &gone, u32::MAX), [&[0.0][..], &row(l), &row(k)].concat());
    remove(&mut a, &gone);
    assert!(runs(&a, l) && a.line_stops(l) == vec![p[0], p[3]] && a.ferry_m(l) == 12000.0);
    assert!(!runs(&a, k) && !a.line_broken(k) && a.line_stops(k) == vec![p[3]]);

    // no trip out to a port that is gone and back
    let mut a = api();
    let (p, q, s) = (at(&mut a, 0.0, 0.0), at(&mut a, 3000.0, 0.0), at(&mut a, -5000.0, 0.0));
    let l = built(&mut a, &[p, q, p, s], &straight(&[0.0, 3000.0, 0.0, -5000.0], &[0, 1, 2, 3], 25.0));
    remove(&mut a, &[q]);
    assert!(runs(&a, l) && a.line_stops(l) == vec![p, s] && a.ferry_m(l) == 5000.0);

    // a loop that loses its first port is as long, from its next one; of three, it is a line on the shorter side
    let mut a = api();
    let c: Vec<u32> = [(0.0, 0.0), (4000.0, 0.0), (4000.0, 3000.0), (0.0, 3000.0)].iter().map(|&(x, y)| at(&mut a, x, y)).collect();
    let l = built(&mut a, &[c[0], c[1], c[2], c[3], c[0]], &route(&[(0.0, 0.0, K_PORT), (4000.0, 0.0, K_PORT), (4000.0, 3000.0, K_PORT), (0.0, 3000.0, K_PORT), (0.0, 0.0, K_PORT)]));
    assert_eq!(a.set_ferry_boat(l, Boat::Large.code()), 0, "{}", a.issues());
    let m = a.ferry_m(l);
    remove(&mut a, &[c[0]]);
    assert!(runs(&a, l) && a.line_stops(l) == vec![c[1], c[2], c[3], c[1]] && (a.ferry_m(l) - m).abs() < 1e-6);
    assert_eq!(way(&a, l), vec![(4000.0, 0.0, K_PORT), (4000.0, 3000.0, K_PORT), (0.0, 3000.0, K_PORT), (0.0, 0.0, r), (4000.0, 0.0, K_PORT)]);
    remove(&mut a, &[c[3]]);
    assert!(runs(&a, l) && a.line_stops(l) == vec![c[1], c[2]]);
    assert_eq!(way(&a, l), vec![(4000.0, 0.0, K_PORT), (4000.0, 3000.0, K_PORT)]);

    // one port left, then none: the line stays, with its boat, and runs again once it has two
    for (gone, stops) in [(c[2], vec![c[1]]), (c[1], vec![])] {
        remove(&mut a, &[gone]);
        assert!(a.is_ferry(l) && !runs(&a, l) && !a.line_broken(l) && a.line_stops(l) == stops);
        assert!(way(&a, l).len() == stops.len() && a.ferry_boat(l) == Boat::Large.code());
        let saved = a.save();
        let mut b = api();
        // (a save numbers its nodes afresh, so ports are told by their berths)
        let berths = |a: &TrackApi| a.line_stops(l).iter().map(|&p| a.port_berth(p)).collect::<Vec<_>>();
        assert!(b.load(&saved) && berths(&b) == berths(&a) && !b.line_broken(l) && b.ferry_route(l) == a.ferry_route(l));
        assert_eq!(b.save(), saved);
    }
    let (p, q) = (at(&mut a, 0.0, 0.0), at(&mut a, 5000.0, 0.0));
    assert_eq!(a.set_ferry_route(l, &[p, q], &straight(&[0.0, 5000.0], &[0, 1], 25.0)), 0, "{}", a.issues());
    a.settle_owed();
    assert!(runs(&a, l) && a.ferry_boat(l) == Boat::Large.code());

    // blueprint: one undo puts back the port, the stops and the route; what is left may be shorter than a drawn route
    let mut a = api();
    let (p, q, s) = (at(&mut a, 0.0, 0.0), at(&mut a, 60.0, 0.0), at(&mut a, 4000.0, 0.0));
    let l = ferry_line(&mut a, &[p, q, s], &straight(&[0.0, 60.0, 4000.0], &[0, 1, 2], 25.0));
    let was = a.ferry_route(l);
    remove(&mut a, &[s]);
    assert!(a.line_stops(l) == vec![p, q] && a.ferry_m(l) == 60.0 && !a.line_broken(l));
    assert_eq!(a.ferry_quote(l, &[p, q], &straight(&[0.0, 60.0], &[0, 1], 25.0), 60.0)[3], 0.0);
    assert_eq!(a.ferry_quote(l, &[p], &straight(&[0.0], &[0], 25.0), 60.0)[3], 0.0);
    assert_eq!(a.undo(), 0, "{}", a.issues());
    assert!(a.is_port(s) && a.line_stops(l) == vec![p, q, s] && a.ferry_route(l) == was);
}

#[test]
fn t7699_a_planned_line_with_one_port_is_not_constructed() {
    let mut a = api();
    let (p, q) = (port(&mut a, 0.0, "P"), port(&mut a, 4000.0, "Q"));
    let l = ferry_line(&mut a, &[p, q], &straight(&[0.0, 4000.0], &[0, 1], 25.0));
    assert_eq!(a.remove_station(q), 0, "{}", a.issues());
    a.settle_owed();
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert!(a.w.net.station_built(p) && !a.w.net.route_built(l));
    assert!(a.construct_line(l) != 0 && a.issue_kinds() == "NothingToConstruct" && !a.w.net.route_built(l));
    // with a second port it is still planned, and constructs
    let s = port(&mut a, 5000.0, "S");
    assert_eq!(a.set_ferry_route(l, &[p, s], &straight(&[0.0, 5000.0], &[0, 1], 25.0)), 0, "{}", a.issues());
    assert!(!a.w.net.route_built(l) && !a.w.net.station_built(s));
    assert_eq!(a.construct_line(l), 0, "{}", a.issues());
    assert!(a.w.net.route_built(l) && a.w.net.station_built(s));
}

fn ferries_lie_over_180() {
    use crate::track::frame::{canon_x, wrap_dx, WORLD_W};
    let half = WORLD_W / 2.0;
    let sail = |mid: f64, points: &[(f64, f64, u8)]| {
        let mut a = api();
        let mut ports = Vec::new();
        let mut route = Vec::new();
        for &(dx, y, kind) in points {
            let x = if dx == 0.0 { mid } else { canon_x(mid + dx) };
            if kind == K_PORT {
                let id = if !ports.is_empty() && (dx, y, kind) == points[0] {
                    ports[0]
                } else {
                    port_at(&mut a, x, y, "Port")
                };
                assert!((-half..half).contains(&a.port_berth(id)[0]));
                ports.push(id);
            }
            route.extend([x, y, kind as f64, 7.0]);
        }
        let l = ferry_line(&mut a, &ports, &route);
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        assert_eq!(a.line_one_way(l), ports.first() == ports.last());
        let way = a.ferry_route(l);
        assert!(way[1..].chunks_exact(4).all(|p| (-half..half).contains(&p[0])));
        assert!(a.nodes_info().chunks_exact(10).all(|p| (-half..half).contains(&p[1])));
        let figures = |a: &TrackApi| {
            let raw = a.run_samples(l, 0, 200.0, 0.25, 0, usize::MAX);
            let samples = &raw[1..1 + 3 * raw[0] as usize];
            let steps = samples.windows(6).step_by(3).flat_map(|p| [wrap_dx(p[3] - p[0]), p[4] - p[1]]).collect();
            vec![vec![a.ferry_m(l)], a.stop_times(l, 0, 0), a.stop_times(l, 1, 0), steps]
        };
        let was = figures(&a);
        assert_eq!(a.remove_line(l), 0);
        assert_eq!(a.undo(), 0);
        assert_eq!(a.ferry_route(l), way);
        assert_eq!(a.redo(), 0);
        assert_eq!(a.undo(), 0);
        assert_eq!(a.ferry_route(l), way);
        assert_eq!(figures(&a), was);
        let saved = a.save();
        let mut b = api();
        assert!(b.load(&saved));
        assert!(b.save() == saved);
        assert_eq!(b.ferry_route(l), way);
        assert_eq!(figures(&b), was);
        was
    };
    let (p, w) = (K_PORT, K_WAYPOINT);
    // Yokohama to Seattle, in steps up to 50 km as the water router returns them.
    let frame = crate::track::frame::Frame::merc();
    let (x, y) = frame.from_lonlat(-40.4, 35.4);
    let (u, v) = frame.from_lonlat(57.6, 47.6);
    let n = ((u - x).hypot(v - y) / 50_000.0).ceil() as usize;
    let ocean: Vec<_> = (0..=n).map(|i| {
        let t = i as f64 / n as f64;
        (x + (u - x) * t, y + (v - y) * t, if i == 0 || i == n { p } else { K_ROUTE })
    }).collect();
    let trips: [&[_]; 4] = [
        &[(-5000.0, 0.0, p), (5000.0, 0.0, p)],
        &[(6000.0, 0.0, p), (0.0, -900.0, w), (-20.0, 0.0, p)],
        &[(-9000.0, 0.0, p), (3000.0, 0.0, p), (0.0, 1400.0, w), (-3000.0, 0.0, p), (-9000.0, 0.0, p)],
        &ocean,
    ];
    for (k, points) in trips.iter().enumerate() {
        let (over, home) = (sail(half, points), sail(0.0, points));
        for (part, (a, b)) in over.iter().zip(&home).enumerate() {
            let apart = a.iter().zip(b).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
            assert!(a.len() == b.len() && apart < 0.01, "trip {k}, part {part}: {} and {} figures, {apart} apart", a.len(), b.len());
        }
    }
}

#[test]
fn ferries_save_and_load_and_saves_without_them_are_unchanged() {
    ferries_lie_over_180();
    let mut a = api();
    // track and a bus line, saved before any ferry
    let ends = [0.0, 0.0, 0.0, 2000.0, 0.0, 0.0, 0.0, 6000.0, 2000.0, 0.0];
    assert_eq!(a.add_route(&ends, &[], 2, false), 0, "{}", a.issues());
    let b = a.new_line_id();
    assert_eq!(a.set_bus_line(b, &[0.0, 1000.0, 1.0, 3000.0, 1000.0, 1.0], 480, 600, 1200, 0, "B".into()), 0, "{}", a.issues());
    let plain = a.save();
    assert!(!plain.windows(4).any(|w| w == b"LFR3") && plain.windows(4).any(|w| w == b"LBS2"));
    assert!(a.load(&plain));
    assert_eq!(a.save(), plain, "a save with no ferry loads and saves to the bit");
    // ports and a constructed line with a slow end and a waypoint
    let (p, q) = (port(&mut a, 0.0, "A"), port(&mut a, 5000.0, "B"));
    let route = [0.0, 0.0, K_PORT as f64, 2.778, 300.0, 0.0, K_ROUTE as f64, 5.139, 2500.0, 150.0, K_WAYPOINT as f64, 6.944, 5000.0, 0.0, K_PORT as f64, 3.417];
    let l = ferry_line(&mut a, &[p, q], &route);
    assert_eq!(a.construct_line(l), 0, "{}", a.issues());
    let saved = a.save();
    assert!(saved.windows(4).any(|w| w == b"LFR3"));
    assert_eq!(TrackApi::save_unread(&saved), 0);
    let bits = |v: Vec<f64>| v.into_iter().map(f64::to_bits).collect::<Vec<_>>();
    let (times, back, way) = (bits(a.stop_times(l, 0, 0)), bits(a.stop_times(l, 1, 1)), a.ferry_route(l));
    assert_eq!(way, [vec![1.0], route.to_vec()].concat());
    let mut b = api();
    assert!(b.load(&saved));
    assert!(b.is_ferry(l) && b.is_port(p) && b.port_berth(q) == vec![5000.0, 0.0]);
    assert_eq!(b.ferry_route(l), way);
    assert_eq!((bits(b.stop_times(l, 0, 0)), bits(b.stop_times(l, 1, 1))), (times, back));
    assert!(b.w.svc.lines[l as usize].running);
    assert_eq!(b.save(), saved, "a ferry save round trips to the bit");
    // into another frame and back on load: ports and routes move with the ground
    let eq = TrackApi::convert_save_frame(&saved, 0);
    let mut c = api();
    assert!(c.load(&eq));
    let berth = c.port_berth(q);
    let landing = c.nodes_info().chunks_exact(10).find(|n| n[0] == q as f64).map(|n| [n[1], n[2]]).unwrap();
    assert!(((berth[0] - landing[0]).hypot(berth[1] - landing[1]) / c.w.net.k_at(landing[1]) - 100.0).abs() < 0.5);
    assert!(c.is_ferry(l) && c.w.svc.lines[l as usize].running && (c.ferry_m(l) - b.ferry_m(l)).abs() < 1.0);
    // T-2450: the same block as an LFR1 save wrote it loads with its speeds on today's curve: the
    // channel speed as it was, 25 km/h (6.944) the top then, 12.5 (45 km/h) now, between them in proportion
    let at = saved.windows(4).position(|w| w == b"LFR3").unwrap();
    let mut old = saved.clone();
    old[at + 3] = b'1';
    let mut d = api();
    assert!(d.load(&old));
    let speeds: Vec<f64> = d.ferry_route(l)[1..].chunks_exact(4).map(|c| c[3]).collect();
    assert_eq!(speeds, vec![2.778, 8.287, 12.499, 4.269]);
    // T-3435: an LFR2 save, searched at 32 km/h (8.889), loads on the 45 km/h curve the same way
    old[at + 3] = b'2';
    let mut e = api();
    assert!(e.load(&old));
    let speeds: Vec<f64> = e.ferry_route(l)[1..].chunks_exact(4).map(|c| c[3]).collect();
    assert_eq!(speeds, vec![2.778, 6.534, 9.406, 3.795]);
    assert!(d.stop_times(l, 0, 0)[1] < b.stop_times(l, 0, 0)[1]);
}

#[test]
fn riders_wait_at_ports() {
    let mut a = api();
    let (p, q) = (port(&mut a, 0.0, "A"), port(&mut a, 3000.0, "B"));
    let l = ferry_line(&mut a, &[p, q], &straight(&[0.0, 3000.0], &[0, 1], 25.0));
    assert_eq!(a.construct_line(l), 0, "{}", a.issues());
    // 200 an hour each way all day: boarding at the first port of each run, alighting at the last
    let mut v = vec![1.0f32; PERIODS];
    v.extend([l as f32, 2.0, 2.0]);
    v.extend([0.0; 2 * PERIODS]);
    for &(h0, h1) in PERIOD_HOURS.iter() {
        let x = 200.0 * (h1 - h0) as f32;
        v.extend([x, 0.0, x, 0.0, 0.0, x, 0.0, x]);
    }
    a.set_riders(v, 0);
    while a.boarding_step(8) {}
    let h = a.boarding_hour_kept(86400.0 + 8.0 * 3600.0);
    let (trips, loads, queues) = (h[0] as usize, h[1] as usize, h[2] as usize);
    assert!(trips > 0 && queues > 0, "{:?}", &h[..5]);
    let q0 = 5 + 2 * trips + loads;
    let nodes: Vec<u32> = (0..queues).map(|k| h[q0 + k * QUEUE_STRIDE] as u32).collect();
    assert!(nodes.contains(&p) && nodes.contains(&q), "{nodes:?}");
    // a boat takes two cars' riders, rated at two thirds of its crush as a train car is (T-2919)
    assert_eq!(a.w.svc.lines[l as usize].crush(), 480.0);
    assert_eq!(a.w.svc.lines[l as usize].rated(), 320.0);
}

/// T-3892: a line's boat sets its riders, speed, price, running cost and time in port; each size is a
/// fleet of its own, the old boats stay as spares, and undo puts it all back.
#[test]
fn boat_sizes_carry_buy_run_and_undo() {
    use crate::track::ferry::Boat;
    let mut a = api();
    let (p, q) = (port(&mut a, 0.0, "A"), port(&mut a, 20000.0, "B"));
    let l = ferry_line(&mut a, &[p, q], &straight(&[0.0, 20000.0], &[0, 1], 45.0));
    assert_eq!(a.construct_line(l), 0, "{}", a.issues());
    assert_eq!(a.ferry_boat(l), Boat::Medium.code());
    let ls = &a.w.svc.lines[l as usize];
    assert_eq!((ls.crush(), ls.rated()), (480.0, 320.0));
    let (medium, run_m) = (cars_needed(&a.w)[3], a.stop_times(l, 0, 0)[1]);
    assert_eq!(a.fleets()[3], medium);
    // Large: 1,280 riders, five minutes in port and twenty at the ends, bought at US$50M each
    let cash = a.cash();
    assert_eq!(a.set_ferry_boat(l, Boat::Large.code()), 0, "{}", a.issues());
    let ls = &a.w.svc.lines[l as usize];
    assert_eq!((ls.crush(), ls.rated(), ls.cars), (1920.0, 1280.0, 1));
    assert_eq!(a.w.net.line_stand_s(l), (300.0, 1200.0));
    let large = cars_needed(&a.w)[6];
    assert!(large > 0 && cars_needed(&a.w)[3] == 0 && a.fleets()[3] == medium && a.fleets()[6] == large);
    assert!((cash - a.cash() - large as f64 * LARGE_BOAT_PRICE).abs() < 1e-6, "{}", cash - a.cash());
    let hour = a.w.net.line_tph[l as usize][0] as f64 * 2.0 * 20.0 * TrainType::LargeBoat.spec().run_train_km * ECONOMY / 1e6;
    assert!((run_hour(&a, 0) - hour).abs() < 1e-12, "{} {hour}", run_hour(&a, 0));
    // at Medium's speed, but slower to start and stop
    let longer = a.stop_times(l, 0, 0)[1] - run_m;
    assert!((longer - 45.0 / 3.6 * (1.0 / 0.15 - 1.0 / 0.2)).abs() < 0.1, "{longer} s longer");
    // undone: Medium again with its old dwell, the Large boats kept as spares
    assert_eq!(a.undo(), 0, "{}", a.issues());
    assert_eq!((a.ferry_boat(l), a.w.net.line_stand_s(l)), (Boat::Medium.code(), (60.0, 300.0)));
    assert_eq!(cars_needed(&a.w)[6], 0);
    // Small: 160 riders, 65 km/h in open water, so the run is shorter, at US$15M a boat
    let cash = a.cash();
    assert_eq!(a.set_ferry_boat(l, Boat::Small.code()), 0, "{}", a.issues());
    let ls = &a.w.svc.lines[l as usize];
    assert_eq!((ls.crush(), ls.rated()), (240.0, 160.0));
    let run_s = a.stop_times(l, 0, 0)[1];
    let (v, accel) = (65.0 / 3.6, TrainType::SmallBoat.spec().accel);
    assert!((run_s - (20000.0 / v + v / accel)).abs() < 1e-6, "{run_s} against {run_m}");
    let small = cars_needed(&a.w)[5];
    assert!(small > 0 && (cash - a.cash() - small as f64 * SMALL_BOAT_PRICE).abs() < 1e-6);
    // the drawing tool quotes the line's own boat
    let quote = a.ferry_quote(l, &[p, q], &straight(&[0.0, 20000.0], &[0, 1], 45.0), 60.0);
    assert!((quote[1] - run_s).abs() < 1e-6, "{quote:?}");
    // a boat code past Large is refused
    assert_ne!(a.set_ferry_boat(l, 3), 0);
    // redrawing the route keeps the boat
    assert_eq!(a.set_ferry_route(l, &[p, q], &straight(&[0.0, 10000.0, 20000.0], &[0, 2], 45.0)), 0, "{}", a.issues());
    assert_eq!(a.ferry_boat(l), Boat::Small.code());
}

/// T-3892: the boats save in `LFB1`; a save without it (an older one) loads every ferry as Medium, and
/// a game with only Medium boats writes none.
#[test]
fn boat_sizes_save_and_older_saves_load_as_medium() {
    use crate::track::ferry::Boat;
    let mut a = api();
    let (p, q, s) = (port(&mut a, 0.0, "A"), port(&mut a, 8000.0, "B"), port(&mut a, -8000.0, "C"));
    let l = ferry_line(&mut a, &[p, q], &straight(&[0.0, 8000.0], &[0, 1], 45.0));
    let m = ferry_line(&mut a, &[s, p], &straight(&[-8000.0, 0.0], &[0, 1], 45.0));
    let plain = a.save();
    assert!(!plain.windows(4).any(|w| w == b"LFB1"));
    assert_eq!(a.set_ferry_boat(l, Boat::Large.code()), 0, "{}", a.issues());
    let saved = a.save();
    let at = saved.windows(4).position(|w| w == b"LFB1").expect("LFB1 written");
    assert_eq!(TrackApi::save_unread(&saved), 0);
    let mut b = api();
    assert!(b.load(&saved));
    assert_eq!((b.ferry_boat(l), b.ferry_boat(m)), (Boat::Large.code(), Boat::Medium.code()));
    assert_eq!(b.w.svc.lines[l as usize].crush(), 1920.0);
    assert_eq!(b.save(), saved, "a save with boat sizes round trips to the bit");
    // the same save as an older build wrote it, with no LFB1: every boat Medium
    let mut c = api();
    assert!(c.load(&saved[..at]));
    assert_eq!((c.ferry_boat(l), c.ferry_boat(m)), (Boat::Medium.code(), Boat::Medium.code()));
}

/// T-3767: a ferry line sets five rows as a rail line does; a midday edit moves the midday's rate at once.
#[test]
fn a_ferry_line_runs_five_periods() {
    let mut a = api();
    let (p, q) = (port(&mut a, 0.0, "Whitehall"), port(&mut a, 8000.0, "St George"));
    let l = ferry_line(&mut a, &[p, q], &straight(&[0.0, 8000.0], &[0, 1], 25.0));
    assert_eq!(a.construct_line(l), 0, "{}", a.issues());
    assert_eq!(a.set_game_periods(5), 0, "{}", a.issues());
    assert_eq!(a.line_period_count(l), 5);
    assert_eq!(a.line_row_headways(l), vec![900, 900, 900, 1200, 1800]);
    assert_eq!(a.set_line_row_headways(l, vec![900, 3600, 900, 1200, 1800]), 0, "{}", a.issues());
    let r = a.w.net.line_tph[l as usize];
    assert!((r[1] - 1.0).abs() < 0.01 && (r[0] - 4.0).abs() < 0.01 && (r[2] - 4.0).abs() < 0.01, "{r:?}");
}

/// T-3911: a train or tram line takes no ferry port as a stop, whichever edit adds it.
#[test]
fn a_train_line_refuses_a_ferry_port_as_a_stop() {
    let mut a = api();
    let p = port(&mut a, 0.0, "Whitehall");
    let l = a.new_line_id();
    assert_ne!(a.set_line_with_trains(l, &[p], 2, 1, 0, 0, 0, "Train".into()), 0);
    assert!(a.issue_kinds().contains("PortStop"), "{}", a.issue_kinds());
}

/// T-7245: a save made when a train line could stop at a port drops that stop on load; adding it back is refused.
#[test]
fn a_saved_train_lines_port_stop_is_dropped_on_load() {
    let mut a = api();
    let (p, q) = (port(&mut a, 0.0, "Whitehall"), port(&mut a, 8000.0, "St George"));
    let f = ferry_line(&mut a, &[p, q], &straight(&[0.0, 8000.0], &[0, 1], 25.0));
    let mut d = a.w.net.line_data(f).unwrap();
    (d.ferry, d.bus, d.stops, d.path) = (None, None, vec![p], vec![]);
    let l = a.w.net.alloc_line();
    a.w.net.set_line(l, Some(d)).unwrap();
    let bytes = crate::track::save::encode(&a.w.net);
    let w = crate::track::world::TrackWorld::new(crate::track::save::decode(&bytes).unwrap());
    assert!(w.net.line_ok(l) && w.net.line_stops(l).is_empty() && !w.net.line_broken[l as usize], "dropped, not broken");
    assert!(w.net.check_line(l).is_ok());
    assert_eq!(w.net.line_stops(f), &[p, q]);
    let mut b = TrackApi::new(-73.985, 40.758, true);
    b.w = w;
    assert_ne!(b.set_stops(l, &[p]), 0);
    assert!(b.issue_kinds().contains("PortStop"), "{}", b.issue_kinds());
}

/// T-5097: bus and ferry lines have no track segments, so `run_samples` must sample their drawn route rather than
/// returning empty (which left their vehicles drawing on line 0's first two samples).
#[test]
fn ferry_and_bus_lines_sample_their_own_routes() {
    let mut a = api();
    let (p, q) = (port(&mut a, 1000.0, "A"), port(&mut a, 5000.0, "B"));
    let f = ferry_line(&mut a, &[p, q], &straight(&[1000.0, 5000.0], &[0, 1], 25.0));
    let endpoints = |raw: Vec<f64>, start: f64, end: f64| {
        assert!(raw[0] >= 2.0, "route needs two samples");
        let samples = &raw[1..1 + 3 * raw[0] as usize];
        assert!((samples[0] - start).abs() < 1e-6 && (samples[samples.len() - 3] - end).abs() < 1e-6);
        assert!(samples.chunks_exact(3).all(|p| p[2] == 0.0));
    };
    endpoints(a.run_samples(f, 0, 50.0, 0.25, 0, usize::MAX), 1000.0, 5000.0);
    let b = a.new_line_id();
    assert_eq!(a.set_bus_line(b, &[2000.0, 500.0, 1.0, 6000.0, 500.0, 1.0], 480, 600, 1200, 0, "B".into()), 0, "{}", a.issues());
    endpoints(a.run_samples(b, 0, 50.0, 0.25, 0, usize::MAX), 2000.0, 6000.0);
}

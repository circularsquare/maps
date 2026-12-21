use super::*;
use crate::track::wasm::test_util::{api_bare as api, free, live};

fn route(a: &mut TrackApi, from: (f64, f64), to: (f64, f64), tracks: u8) -> u32 {
    let ends: Vec<f64> = free(from.0, from.1).iter().chain(free(to.0, to.1).iter()).copied().collect();
    a.add_route(&ends, &[], tracks, false)
}
fn edge_at(a: &TrackApi, x: f64, y: f64) -> u32 {
    let net = &a.w.net;
    live(a).into_iter().min_by(|&p, &q| net.project(p, x, y).1.total_cmp(&net.project(q, x, y).1)).unwrap()
}

#[test]
fn rail_and_tram_track_join_and_cross_flat() {
    let mut a = api();
    a.set_route_kind(3);
    let ends: Vec<f64> = free(0.0, 0.0).iter().chain(free(2000.0, 0.0).iter()).copied().collect();
    assert_eq!(a.add_route(&ends, &[], 2, false), 0);
    let tram_end = a.route_end();
    a.set_route_kind(0);
    // T-3889: rail from the tram's end node joins it there
    let from_end = vec![1.0, tram_end as f64, 0.0, 0.0, 0.0, 0.0, 0.0, 3000.0, 0.0, 0.0];
    assert_eq!(a.add_route(&from_end, &[], 2, false), 0, "{}", a.issues());
    let kinds: Vec<TrackKind> = a.w.net.node_ports[tram_end as usize].ends().iter().map(|&c| a.w.net.edge_kind[(c >> 1) as usize]).collect();
    assert!(kinds.contains(&TrackKind::Tram) && kinds.contains(&TrackKind::Regular), "{kinds:?}");
    assert_eq!(a.w.net.node_kind(tram_end), TrackKind::Regular);
    // no station where they meet: its kind would hang on which track came last
    assert_ne!(a.add_station_as(1, tram_end, 2000.0, 0.0, 80, "Joint".into(), stations::TEMPLATE_SIDE, 2, 2000.0, 0.0), 0);
    assert!(a.issue_kinds().starts_with("PlatformRoom:Family:"), "{}", a.issue_kinds());
    let e = edge_at(&a, 1990.0, 0.0);
    assert_ne!(a.add_station(2, e, 1990.0, 0.0, 40, "T".into()), 0);
    assert!(a.issue_kinds().starts_with("PlatformRoom:Family:"), "{}", a.issue_kinds());
    assert!(a.platform_continues_of(&[e]).contains(&-3));
    // rail across it crosses flat
    assert_eq!(route(&mut a, (1000.0, -1000.0), (1000.0, 1000.0), 2), 0, "{}", a.issues());
    assert!(a.w.net.crossings.iter().any(|c| matches!(c.kind, CrossKind::Flat(_))));
    assert!(!a.issue_kinds().contains("Crossing"));
}

fn station_at(a: &TrackApi, x: f64, y: f64) -> u32 {
    let net = &a.w.net;
    (0..net.node_count() as u32).find(|&n| net.node_ok(n) && net.platform_len(n) > 0 && (net.node_x[n as usize] - x).abs() < 30.0 && (net.node_y[n as usize] - y).abs() < 30.0).unwrap()
}

/// T-3889: regular track from 0 to 5 km east with a rail station at 4 km, tram track drawn on from
/// its west end to -2 km with a tram stop at -1 km, and regular track on again to -4 km with a rail
/// station at -3 km: (west rail station, tram stop, east rail station).
fn tram_between_rail() -> (TrackApi, [u32; 3]) {
    let mut a = api();
    a.set_cash(1e6);
    assert_eq!(route(&mut a, (0.0, 0.0), (5000.0, 0.0), 2), 0, "{}", a.issues());
    let start = (0..a.w.net.node_count() as u32).find(|&n| a.w.net.node_ok(n) && a.w.net.node_x[n as usize] == 0.0).unwrap();
    a.set_route_kind(3);
    let ends = [1.0, start as f64, 0.0, 0.0, 0.0, 0.0, 0.0, -2000.0, 0.0, 0.0];
    assert_eq!(a.add_route(&ends, &[], 2, false), 0, "{}", a.issues());
    let west = a.route_end();
    a.set_route_kind(0);
    let ends = [1.0, west as f64, 0.0, 0.0, 0.0, 0.0, 0.0, -4000.0, 0.0, 0.0];
    assert_eq!(a.add_route(&ends, &[], 2, false), 0, "{}", a.issues());
    for (x, platform, name) in [(-3000.0, 200u16, "West"), (-1000.0, 40, "Stop"), (4000.0, 200, "East")] {
        assert_eq!(a.add_station(2, edge_at(&a, x, 0.0), x, 0.0, platform, name.into()), 0, "{name}: {}", a.issues());
    }
    let st = [station_at(&a, -3000.0, 0.0), station_at(&a, -1000.0, 0.0), station_at(&a, 4000.0, 0.0)];
    assert!(!a.w.net.tram_stop(st[0]) && a.w.net.tram_stop(st[1]) && !a.w.net.tram_stop(st[2]));
    (a, st)
}

/// T-3889: a tram line runs from a tram stop onto rail track to a rail station, at its 75 km/h
/// there, with tram cars from the tram fleet; a train line between the two rail stations, which only
/// tram track joins, is refused, saying why, until it stops at the tram stop (a tram line then).
#[test]
fn a_tram_line_runs_onto_rail_track_and_a_train_line_keeps_off_tram_track() {
    let (mut a, st) = tram_between_rail();
    let tram = a.new_line_id();
    assert_eq!(a.set_line_with_trains(tram, &st[1..], 6, 3, 1, DEFAULT_DWELL_S, 120.0, 2, 0xff0000, "Tram-train".into()), 0, "{}", a.issues());
    assert!(a.line_tram(tram));
    let net = &a.w.net;
    assert!(net.line_path(tram).iter().any(|&p| net.edge_kind[crate::track::net::path_edge(p) as usize] == TrackKind::Regular), "it runs on the rail");
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let l = &a.w.svc.lines[tram as usize];
    assert!(l.running);
    let top = l.runs[0].limits.iter().map(|x| x[1]).fold(0.0, f64::max);
    assert!((top - 75.0 / 3.6).abs() < 1e-9, "top {} km/h", top * 3.6);
    // T-3921: it brakes as a tram, on the rail too
    let braking: Vec<f64> = l.runs.iter().flat_map(|r| r.free.phases.iter().filter(|p| p.a < 0.0).map(|p| p.a)).collect();
    assert!(!braking.is_empty() && braking.iter().all(|&b| b == -TRAM_BRAKE), "{braking:?}");
    assert!(a.trams_needed() > 0 && a.cars_needed() == 0);

    let train = a.new_line_id();
    assert_ne!(a.set_line_with_trains(train, &[st[0], st[2]], 2, 1, 0, 30.0, 180.0, 0, 0, "Train".into()), 0);
    assert!(a.issue_kinds().contains("TramTrack"), "{}", a.issue_kinds());
    // a one-stop line, then the far station clicked: refused the same way
    assert_eq!(a.set_line_with_trains(train, &st[..1], 2, 1, 0, 30.0, 180.0, 0, 0, "Train".into()), 0, "{}", a.issues());
    assert_ne!(a.add_stop(train, st[2]), 0);
    assert!(a.issue_kinds().contains("TramTrack"), "{}", a.issue_kinds());
    // the tram stop clicked: a tram line, with the tram's dwell and turnaround, that then takes the far station
    assert_eq!(a.add_stop(train, st[1]), 0, "{}", a.issues());
    assert!(a.line_tram(train));
    assert_eq!((a.w.net.line_dwell[train as usize], a.w.net.line_turn[train as usize]), (DEFAULT_DWELL_S, 120.0));
    assert_eq!(a.add_stop(train, st[2]), 0, "{}", a.issues());
    assert_eq!(a.line_stops(train), st);
    // T-5416 §2.3: removals always succeed; dropping the tram stop leaves the line not running (trains cannot run on tram track).
    assert_eq!(a.drop_stop(train, 1), 0);
    assert!(a.w.net.line_path(train).is_empty());
    assert_eq!(a.undo(), 0);
    // a high-speed tram line is refused
    let mut d = a.w.net.line_data(train).unwrap();
    d.fast = true;
    assert!(a.w.net.set_line(train, Some(d)).is_err());

    // the joined network and its lines load the same
    let bytes = a.save();
    let mut b = api();
    assert!(b.load(&bytes));
    assert_eq!(b.save(), bytes);
    // (each entry by where it runs and on which track: the save numbers pieces afresh)
    let ran = |x: &TrackApi, l: u32| -> Vec<(i64, i64, i64, i64, u8)> {
        let net = &x.w.net;
        let at = |n: u32| ((net.node_x[n as usize] * 1e3).round() as i64, (net.node_y[n as usize] * 1e3).round() as i64);
        net.line_path(l).iter().map(|&p| (at(net.path_nodes(p).0), at(net.path_nodes(p).1), crate::track::net::path_key(p))).map(|((ax, ay), (bx, by), k)| (ax, ay, bx, by, k)).collect()
    };
    for l in [tram, train] {
        assert_eq!((b.line_tram(l), b.line_stops(l)), (a.line_tram(l), a.line_stops(l)));
        assert_eq!(ran(&b, l), ran(&a, l));
    }
}

/// A tram line across a train line at a flat crossing, built (the tram line's id, the train line's).
fn tram_over_train(tram_line: bool, vertical_kind: u8) -> (TrackApi, u32, u32) {
    let mut a = api();
    a.set_route_kind(3);
    assert_eq!(route(&mut a, (0.0, 0.0), (2000.0, 0.0), 2), 0);
    a.set_route_kind(vertical_kind);
    assert_eq!(route(&mut a, (1000.0, -1000.0), (1000.0, 1000.0), 2), 0, "{}", a.issues());
    let mut stops = vec![];
    for (x, y, platform) in [(300.0, 0.0, 40u16), (1700.0, 0.0, 40), (1000.0, -600.0, 100), (1000.0, 600.0, 100)] {
        let e = edge_at(&a, x, y);
        assert_eq!(a.add_station(2, e, x, y, platform, format!("S{x}{y}")), 0, "{}", a.issues());
        let net = &a.w.net;
        stops.push((0..net.node_count() as u32).find(|&n| net.node_ok(n) && net.platform_len(n) > 0 && (net.node_x[n as usize] - x).abs() < 30.0 && (net.node_y[n as usize] - y).abs() < 30.0).unwrap());
    }
    let mut ids = [u32::MAX; 2];
    for (k, (stops, cars, name)) in [(&stops[..2], 2u8, "Tram"), (&stops[2..], 4, "Train")].into_iter().enumerate() {
        if k == 0 && !tram_line {
            continue;
        }
        let l = a.new_line_id();
        assert_eq!(a.set_line_with_trains(l, stops, 6, 3, 1, 20.0, 120.0, cars, 0x00ff00, name.into()), 0, "{}", a.issues());
        ids[k] = l;
    }
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    (a, ids[0], ids[1])
}

fn fill_tram_crossing(a: &mut TrackApi, want: [(u32, f64); 2]) -> Vec<f64> {
    let cap = &mut a.w.svc.cap;
    let net = &mut a.w.net;
    for (l, tph) in want { net.line_tph[l as usize][0] = tph as f32; }
    let got = cap.fill(net, &want, 0);
    for ((l, _), &tph) in want.into_iter().zip(&got) {
        net.line_tph[l as usize][0] = tph as f32;
        assert_eq!(net.line_tph[l as usize][0] as f64, tph);
    }
    crate::track::capacity::solve(cap, net);
    for r in (0..cap.res.len()).filter(|&r| cap.limits(r)) {
        assert!(cap.rho[r][0] <= 1.0, "{:?} load {} at {got:?}", cap.res[r], cap.rho[r][0]);
    }
    got
}

fn held_crossing_train(seconds_per_place: f64) -> (TrackApi, u32, u32) {
    use crate::track::capacity::turn_places;
    use crate::track::params::TERMINUS_MARGIN_S;
    let (mut a, tram, train) = tram_over_train(true, 0);
    let stops = a.line_stops(train);
    let turn = seconds_per_place * turn_places(&a.w.net, stops[0]) as f64 - TERMINUS_MARGIN_S;
    assert_eq!(a.set_line_with_trains(train, &stops, 6, 3, 1, 20.0, turn as f32, 4, 0x00ff00, "Train".into()), 0, "{}", a.issues());
    a.settle_owed();
    (a, tram, train)
}

#[test]
fn t_new_tram_room_is_what_trains_run() {
    use crate::track::capacity::ResKind;
    let (mut a, tram, train) = held_crossing_train(256.0);
    let want = [(train, 60.0), (tram, 40.0)];
    let got = fill_tram_crossing(&mut a, want);
    let cap = &a.w.svc.cap;
    let limit = cap.line_limits(&a.w.net)[train as usize][0].0;
    assert!(limit > 0.0 && limit < 15.0, "{limit}");
    assert_eq!(got[0], limit);
    assert!(got[1] > 0.0 && got[1] < want[1].1, "{got:?}");
    let mut checked = false;
    for r in (0..cap.res.len()).filter(|&r| cap.res[r].kind == ResKind::Crossing) {
        let load: f64 = cap.users_of(r).iter().map(|u| got[usize::from(u.line == tram)] * u.occ / 3600.0).sum();
        assert!(load <= 1.0 && (load - 1.0).abs() < 1e-9, "{load} at {got:?}");
        checked = true;
    }
    assert!(checked);
}

#[test]
fn t6736_tram_gets_room_after_train_rate_rounds_down() {
    let (mut a, tram, train) = held_crossing_train(257.0);
    let got = fill_tram_crossing(&mut a, [(train, 60.0), (tram, 40.0)]);
    let next = |tph: f64| f32::from_bits((tph as f32).to_bits() + 1) as f64;
    let limit = 3600.0 / 257.0;
    assert!(got[0] < limit && next(got[0]) > limit, "{got:?}");
    let room = (3600.0 - 2.0 * got[0] * 120.0) / 45.0;
    assert!(got[1] <= room && next(got[1]) > room, "{got:?} for {room}");
}

#[test]
fn t6736_train_cut_to_zero_leaves_crossing_inactive() {
    use crate::track::capacity::{ResKind, User};
    let (mut a, tram, train) = tram_over_train(true, 0);
    // A fixed service fills one train terminus without using the crossing.
    let fixed = a.w.net.alloc_line();
    a.w.net.line_tph[fixed as usize][0] = 15.0;
    let cap = &mut a.w.svc.cap;
    let r = (0..cap.res.len()).find(|&r| cap.res[r].kind == ResKind::Terminus && cap.users_of(r)[0].line == train).unwrap();
    let user = cap.users_of(r)[0];
    cap.res[r].first = cap.users.len() as u32;
    cap.res[r].count = 2;
    cap.users.extend([user, User { line: fixed, occ: 240.0, ..user }]);
    // An active crossing would cap even an unopposed tram at six per hour.
    let crossing = cap.res.iter().position(|x| x.kind == ResKind::Crossing).unwrap();
    let x = &cap.res[crossing];
    for u in &mut cap.users[x.first as usize..(x.first + x.count) as usize] {
        if u.owner { u.occ = 600.0; }
    }
    let got = fill_tram_crossing(&mut a, [(train, 60.0), (tram, 10.0)]);
    assert_eq!(got, [0.0, 10.0]);
    assert_eq!(a.w.svc.cap.rho[crossing][0], 0.0);
}

/// T-3032: at a flat crossing a tram yields. The train's capacity through it is what it would be
/// with no crossing, whatever the tram frequency; the tram's resource holds each tram pass at the
/// tram's 45 s and each train pass at the train's 120 s.
#[test]
fn a_tram_yields_to_a_train_at_a_flat_crossing() {
    check_tram_yields(0, 120.0);
}

fn check_tram_yields(vertical_kind: u8, pass_s: f64) {
    use crate::track::capacity::ResKind;
    let (alone, _, train_alone) = tram_over_train(false, vertical_kind);
    let limit = |a: &TrackApi, l: u32| a.w.svc.cap.line_limits(&a.w.net)[l as usize][0];
    let base = limit(&alone, train_alone);
    for trams in [(1, 1, 1), (6, 3, 1), (40, 20, 10)] {
        let (mut a, tram, train) = tram_over_train(true, vertical_kind);
        assert_eq!(a.set_train_counts(tram, trams.0, trams.1, trams.2), 0, "{}", a.issues());
        let cap = &a.w.svc.cap;
        assert_eq!(limit(&a, train).0, base.0, "train capacity with {trams:?} trams");
        assert!(cap.wire_kind(limit(&a, train).1 as usize) != 4, "the crossing limits the train");
        let crossing: Vec<usize> = (0..cap.res.len()).filter(|&r| cap.res[r].kind == ResKind::Crossing).collect();
        assert!(!crossing.is_empty(), "no crossing resource");
        for r in crossing {
            let us = cap.users_of(r);
            assert!(us.iter().all(|u| u.line == tram || !u.owner), "a train owns a crossing a tram crosses");
            assert!(us.iter().filter(|u| u.owner).all(|u| u.occ == 45.0));
            assert!(us.iter().filter(|u| !u.owner).all(|u| u.occ == pass_s && u.line == train));
            let tph = |l: u32| a.w.net.line_tph[l as usize][0] as f64;
            // one direction of the tram line: its trams at 45 s, the other line's passes at its own rate (T-3894: none, where
            // the trains have cut the trams to none)
            let want = if tph(tram) > 0.0 { (tph(tram) * 45.0 + 2.0 * tph(train) * pass_s) / 3600.0 } else { 0.0 };
            assert!((cap.rho[r][0] - want).abs() < 1e-9, "{trams:?}: {}", cap.rho[r][0]);
        }
    }
}

#[test]
fn t4484_a_tram_gives_way_to_monorail_and_monorail_to_no_one() {
    use crate::track::capacity::ResKind;
    check_tram_yields(5, 150.0);
    let (a, rail, monorail) = train_over_train(true, 5);
    let net = &a.w.net;
    let c = net.crossings.iter().find(|c| matches!(c.kind, CrossKind::Flat(_))).unwrap();
    assert_eq!(net.crossing_trams(c.e1, c.e2), 0);
    let cap = &a.w.svc.cap;
    for line in [rail, monorail] {
        assert!(cap.res.iter().enumerate().any(|(r, res)| {
            res.kind == ResKind::Crossing && cap.users_of(r).iter().any(|u| u.owner && u.line == line)
                && cap.track_edges(net, r).len() == 2
        }));
    }
}

/// Two train lines over a flat crossing, built (the horizontal line's id, the vertical one's). `vertical` false builds the
/// horizontal line alone.
fn train_over_train(vertical: bool, vertical_kind: u8) -> (TrackApi, u32, u32) {
    let mut a = api();
    assert_eq!(route(&mut a, (0.0, 0.0), (2000.0, 0.0), 2), 0);
    a.set_route_kind(vertical_kind);
    assert_eq!(route(&mut a, (1000.0, -1000.0), (1000.0, 1000.0), 2), 0, "{}", a.issues());
    let mut stops = vec![];
    for (x, y) in [(300.0, 0.0), (1700.0, 0.0), (1000.0, -600.0), (1000.0, 600.0)] {
        let e = edge_at(&a, x, y);
        assert_eq!(a.add_station(2, e, x, y, 100, format!("S{x}{y}")), 0, "{}", a.issues());
        let net = &a.w.net;
        stops.push((0..net.node_count() as u32).find(|&n| net.node_ok(n) && net.platform_len(n) > 0 && (net.node_x[n as usize] - x).abs() < 30.0 && (net.node_y[n as usize] - y).abs() < 30.0).unwrap());
    }
    let mut ids = [u32::MAX; 2];
    for (k, (stops, name)) in [(&stops[..2], "East"), (&stops[2..], "North")].into_iter().enumerate() {
        if k == 1 && !vertical {
            continue;
        }
        let l = a.new_line_id();
        assert_eq!(a.set_line_with_trains(l, stops, 6, 3, 1, 20.0, 120.0, 4, 0x00ff00, name.into()), 0, "{}", a.issues());
        ids[k] = l;
    }
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    (a, ids[0], ids[1])
}

/// T-4728: the track limit on weekends counts the other lines' weekend trains: a line crossing a line that runs a fifth
/// as many on weekends is capped higher then than on weekdays, and the same where both run alike.
#[test]
fn a_weekend_limit_counts_the_other_lines_weekend_trains() {
    let (mut a, east, north) = train_over_train(true, 0);
    let week = a.w.svc.cap.line_limits(&a.w.net)[east as usize][0];
    assert_eq!(a.w.weekend_limits(true)[east as usize][0], week, "no line other on weekends: the weekdays' limit");
    assert_eq!(a.set_line_weekend_share(north, 20), 0, "{}", a.issues());
    assert!(a.w.net.rest_solved, "the weekends settled on their own");
    let rest = a.w.weekend_limits(true)[east as usize][0];
    let own = a.w.svc.cap.line_limits(&a.w.net)[east as usize][0];
    assert_eq!(own, week, "the weekdays' limit is where it was");
    assert!(rest.0 > week.0 + 0.5, "the crossing's weekend limit {rest:?} is over its weekday limit {week:?}");
    // what the panel reads: the weekend row's headway is shorter than the weekday row's
    let (held, lim) = (a.line_row_held(east), a.line_row_limits_rest(east));
    assert_eq!(lim.len(), held.len());
    assert!(lim[service::HELD_LIMIT] < held[service::HELD_LIMIT], "weekend headway limit {} s, weekday {} s", lim[service::HELD_LIMIT], held[service::HELD_LIMIT]);
    assert!(lim.chunks(service::HELD_STRIDE).all(|r| r[..service::HELD_LIMIT].iter().all(|&x| x == 0.0)), "no held numbers");
}

/// T-3894: a line with no trains in a period holds no share of a flat crossing in it: it neither fills the crossing
/// nor caps the line across it, as a line that is not there. The line itself is still held back by the other's trains.
#[test]
fn a_line_with_no_trains_caps_no_line_crossing_it() {
    use crate::track::capacity::ResKind;
    let limit = |a: &TrackApi, l: u32| a.w.svc.cap.line_limits(&a.w.net)[l as usize][0];
    let (alone, east_alone, _) = train_over_train(false, 0);
    let (mut a, east, north) = train_over_train(true, 0);
    let busy = limit(&a, east);
    assert!(busy.0 < limit(&alone, east_alone).0, "a running line crossing it caps it: {busy:?}");
    assert_eq!(a.set_train_counts(north, 0, 0, 0), 0, "{}", a.issues());
    assert_eq!(a.w.net.line_tph[north as usize][0], 0.0);
    let cap = &a.w.svc.cap;
    assert!(cap.res[busy.1 as usize].kind == ResKind::Crossing, "a running line crossing it caps it at the crossing");
    let idle_east = limit(&a, east);
    assert!(idle_east.1 == u32::MAX || cap.res[idle_east.1 as usize].kind != ResKind::Crossing, "the idle line caps it: {idle_east:?}");
    assert_eq!(idle_east.0, limit(&alone, east_alone).0);
    for r in (0..cap.res.len()).filter(|&r| cap.res[r].kind == ResKind::Crossing) {
        assert_eq!(cap.rho[r][0], 0.0, "a crossing with one side idle is full");
    }
    // still held back by the traffic it would cross
    let idle = limit(&a, north);
    assert!(idle.1 != u32::MAX && cap.res[idle.1 as usize].kind == ResKind::Crossing, "{idle:?}");
}

/// T-7002 fixture shaped like her Leeds save (1043 + 77 + 183 m, one middle crossover, two island stops, built):
/// returns `(api, line, first_stop, mid_crossover)`.
fn stub_turned_fixture(kind: u8, long: f64, first_x: f64, platform: u16) -> (TrackApi, u32, u32, u32) {
    use crate::track::wasm::test_util::{api_rich, draw_xo, scenes};
    let mut a = api_rich();
    a.set_route_kind(kind);
    assert_eq!(route(&mut a, (0.0, 0.0), (long + 77.0 + 183.0, 0.0), 2), 0, "{}", a.issues());
    let mid_xo = draw_xo(&mut a, long, 2.0, long + 77.0, -2.0);
    let second_x = long + 77.0 + 45.0;
    for (x, name) in [(first_x, "First"), (second_x, "Second")] {
        let e = edge_at(&a, x, 0.0);
        assert_eq!(a.add_station_as(3, e, x, 0.0, platform, name.into(), scenes::TEMPLATE_ISLAND, 2, x, 0.0), 0, "{name}: {}", a.issues());
    }
    let st0 = station_at(&a, first_x, 0.0);
    let st1 = station_at(&a, second_x, 0.0);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let l = a.new_line_id();
    let cars = if kind == 3 { 2 } else { 4 };
    assert_eq!(a.set_line_with_trains(l, &[st0, st1], 6, 3, 1, DEFAULT_DWELL_S, 120.0, cars, 0xff0000, "Line 14".into()), 0, "{}", a.issues());
    assert!(a.w.svc.lines[l as usize].running, "kind={kind}: line should run before mid stop");
    assert_eq!(a.line_crossovers(l), vec![mid_xo], "kind={kind}: only the middle crossover");
    assert!(a.w.net.line_path(l).iter().chain(a.w.net.back_path(l).iter().flatten()).any(|&p| a.w.net.track_of(p).is_none() && a.w.net.entry_track(p).is_some()), "kind={kind}: turns at far stop by stub turn");
    (a, l, st0, mid_xo)
}

#[test]
fn t7002_stop_between_stub_turned_stops_keeps_the_line() {
    use crate::track::wasm::test_util::scenes;
    // Tram (her exact 1043 + 77 + 183 m shape) and regular track (short enough for D1 to keep the stub turn): same rule.
    for (kind, long, platform, mid_x) in [(3u8, 1043.0, 40u16, 558.0), (0, 560.0, 80, 380.0)] {
        let (mut a, l, st0, mid_xo) = stub_turned_fixture(kind, long, 143.0, platform);
        let cash = a.cash();
        let e = edge_at(&a, mid_x, 0.0);
        assert_eq!(a.add_station_as(3, e, mid_x, 0.0, platform, "Mid".into(), scenes::TEMPLATE_ISLAND, 2, mid_x, 0.0), 0, "kind={kind}: {}", a.issues());
        assert!((a.cash() - cash).abs() < 1e-9, "kind={kind}: station click should charge nothing");
        assert!(!a.w.net.line_broken[l as usize], "kind={kind}: line must not break");
        assert!(a.runs_join(l), "kind={kind}: runs must join");
        let new_xos: Vec<u32> = a.line_crossovers(l).into_iter().filter(|&xo| xo != mid_xo && a.is_blueprint_turnback(xo)).collect();
        assert!(!new_xos.is_empty(), "kind={kind}: expected a new blueprint turnback");
        let st0_x = a.w.net.node_x[st0 as usize];
        let half = platform as f64 * 0.5;
        assert!(new_xos.iter().any(|&xo| (a.crossover_spot(xo)[0] - st0_x).abs() - half <= 450.0), "kind={kind}: turnback not within 450 m of first stop");
        let quote = a.line_costs(l)[0];
        assert!(quote > 0.0, "kind={kind}: blueprint crossover must have a positive Construct quote");
        let before_construct = a.cash();
        assert_eq!(a.construct_line(l), 0, "kind={kind}: {}", a.issues());
        assert!((before_construct - a.cash() - quote).abs() < 1e-6, "kind={kind}: charged {} quoted {quote}", before_construct - a.cash());
        assert!(a.w.svc.lines[l as usize].running, "kind={kind}: line should run after Construct");
    }
}

#[test]
fn t7002_no_room_leaves_the_line_broken() {
    use crate::track::params::{S_LEAST_V, TRACK_PITCH_M};
    use crate::track::wasm::test_util::scenes;
    let least = geom::s_len(TRACK_PITCH_M, S_LEAST_V);
    // First stop near the loose end so no crossover fits behind it, and the new stop closer than `least` ahead of it.
    let platform = 40u16;
    let first_x = 40.0;
    let (mut a, l, _, _) = stub_turned_fixture(3, 940.0, first_x, platform);
    let mid_x = first_x + platform as f64 + least * 0.5;
    let e = edge_at(&a, mid_x, 0.0);
    assert_eq!(a.add_station_as(3, e, mid_x, 0.0, platform, "Tight".into(), scenes::TEMPLATE_ISLAND, 2, mid_x, 0.0), 0, "{}", a.issues());
    assert!(a.w.net.line_broken[l as usize], "line should be broken when no crossover fits");
    assert!(matches!(a.w.net.check_line(l), Err(Issue::LinePath { line }) if line == l), "{:?}", a.w.net.check_line(l));
    assert!(live(&a).into_iter().all(|e| !a.is_blueprint_turnback(e)), "no blueprint turnback should be left from the edit");
}

#[test]
fn t7002_refused_relay_falls_back_to_station_alone() {
    use crate::track::wasm::test_util::scenes;
    let (mut a, l, _, _) = stub_turned_fixture(3, 1043.0, 143.0, 40);
    // Water covers where the re-laid ground crossover lands (not the stop at 558 m), so the commit check rejects the
    // crossover while the hover preview reports ok; the click must still place the stop (R36 / Track 9).
    let bx = a.w.net.node_x[a.w.net.edge_a[edge_at(&a, 143.0, 0.0) as usize] as usize];
    a.w.net.set_water_mask(Box::new(move |x, _y| x > bx + 165.0 && x < bx + 535.0));
    let mid_x = 558.0;
    let e = edge_at(&a, mid_x, 0.0);
    let preview = a.preview_station_pick(e, mid_x, 0.0, 40, scenes::TEMPLATE_ISLAND, 2, mid_x, 0.0);
    assert_eq!(preview[0], 1.0, "hover must allow the stop: {}", a.issue_kinds());
    assert_eq!(a.add_station_as(3, e, mid_x, 0.0, 40, "Mid".into(), scenes::TEMPLATE_ISLAND, 2, mid_x, 0.0), 0, "{}", a.issues());
    assert!(a.w.net.line_broken[l as usize], "line stays broken when re-laid crossover is refused");
    assert!(matches!(a.w.net.check_line(l), Err(Issue::LinePath { line }) if line == l), "{:?}", a.w.net.check_line(l));
    assert!(live(&a).into_iter().all(|e| !a.is_blueprint_turnback(e)), "no blueprint turnback should be left from the fallback");
}

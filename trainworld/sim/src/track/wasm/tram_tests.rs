use super::*;
use crate::track::wasm::test_util::{api_bare as api, free, live, via_at};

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
pub(super) fn tram_between_rail() -> (TrackApi, [u32; 3]) {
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

fn t8203_edit_view_keeps_the_pick_before_a_line_has_a_path() {
    let (mut a, st) = tram_between_rail();
    let id = a.new_line_id();
    assert_eq!(a.set_line_with_trains(id, &st[..1], 2, 1, 0, 0, 0, "Train".into()), 0, "{}", a.issues());
    assert_eq!(a.set_line_type(id, TrainType::Metro as u8), 0, "{}", a.issues());
    let net = &a.w.net;
    let from = net.edit_from(id);
    let mut d = net.line_data(id).unwrap();
    assert!(d.path.is_empty());
    assert_eq!(from.see_stops(net, d.circuit.runs(), &d.stops, &d.circuit, d.pick).pick, TrainType::Metro);
    d.pick = TrainType::Intercity;
    assert_eq!(from.see(net, &d).pick, TrainType::Intercity);
}

/// T-3889: a tram line runs from a tram stop onto rail track to a rail station, at its 75 km/h
/// there, with tram cars from the tram fleet; a train line between the two rail stations, which only
/// tram track joins, is refused, saying why, until it stops at the tram stop (a tram line then). A line keeps the type
/// picked for it through a save, a save with neither Metro nor Intercity is as it was before they were picks, and a tram
/// stop sends a pick back to Train.
#[test]
fn a_tram_line_runs_onto_rail_track_and_a_train_line_keeps_off_tram_track() {
    for (kind, level, limit, reason) in [(TrackKind::StreetTram, 0.0, 60.0, 6.0), (TrackKind::StreetTram, 1.0, 75.0, 0.0), (TrackKind::Tram, 0.0, 75.0, 0.0)] {
        let mut a = api();
        a.set_cash(1e6);
        a.set_route_kind(kind as u8);
        let ends = [0.0, 0.0, 0.0, 0.0, level, 0.0, 0.0, 3000.0, 0.0, level];
        assert_eq!(a.add_route(&ends, &[], 2, false), 0, "{}", a.issues());
        for (x, name) in [(500.0, "West"), (2500.0, "East")] {
            assert_eq!(a.add_station(2, edge_at(&a, x, 0.0), x, 0.0, 40, name.into()), 0, "{}", a.issues());
        }
        let stops = [station_at(&a, 500.0, 0.0), station_at(&a, 2500.0, 0.0)];
        let id = a.new_line_id();
        assert_eq!(a.set_line_with_trains(id, &stops, 6, 3, 1, 2, 0xff0000, "Tram".into()), 0, "{}", a.issues());
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        let speeds = a.line_stretch_speeds(id);
        assert!((speeds[1] - limit).abs() < 1e-6 && speeds[2] == reason, "{kind:?} at {level}: {speeds:?}");
    }
    let (mut a, st) = tram_between_rail();
    let tram = a.new_line_id();
    assert_eq!(a.set_line_with_trains(tram, &st[1..], 6, 3, 1, 2, 0xff0000, "Tram-train".into()), 0, "{}", a.issues());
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
    assert!(!braking.is_empty() && braking.iter().all(|&b| b == -TrainType::Tram.spec().brake), "{braking:?}");
    assert!(cars_needed(&a.w)[4] > 0 && cars_needed(&a.w)[0] == 0);

    let train = a.new_line_id();
    assert_ne!(a.set_line_with_trains(train, &[st[0], st[2]], 2, 1, 0, 0, 0, "Train".into()), 0);
    assert!(a.issue_kinds().contains("TramTrack"), "{}", a.issue_kinds());
    // a one-stop line, then the far station clicked: refused the same way
    assert_eq!(a.set_line_with_trains(train, &st[..1], 2, 1, 0, 0, 0, "Train".into()), 0, "{}", a.issues());
    assert_ne!(a.add_stop(train, st[2]), 0);
    assert!(a.issue_kinds().contains("TramTrack"), "{}", a.issue_kinds());
    // the tram stop clicked: a tram line, with the tram's dwell and turnaround, that then takes the far station
    assert_eq!(a.add_stop(train, st[1]), 0, "{}", a.issues());
    assert!(a.line_tram(train));
    assert_eq!(a.w.net.line_stand_s(train), (DEFAULT_DWELL_S, 120.0));
    assert_eq!(a.add_stop(train, st[2]), 0, "{}", a.issues());
    assert_eq!(a.line_stops(train), st);
    // without the tram stop it is a tram line still
    assert_eq!(a.take_stop(train, a.w.net.line_stops(train)[1]), 0);
    assert!(!a.w.net.line_path(train).is_empty() && a.line_tram(train));
    assert_eq!(a.undo(), 0);
    a_tram_line_emptied_starts_over(&mut a, train, st);
    // a high-speed tram line is refused
    assert_ne!(a.set_line_type(train, TrainType::HighSpeed as u8), 0);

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

    // four train lines, one of each pick
    // (the save holds the lines' settled rates, so its hash moves with a train type's figures)
    let (mut a, st) = tram_between_rail();
    assert_eq!(a.add_station(2, edge_at(&a, 1500.0, 0.0), 1500.0, 0.0, 200, "Middle".into()), 0, "{}", a.issues());
    let ends = [station_at(&a, 1500.0, 0.0), st[2]];
    let lines = [0, 1, 2, 3].map(|i| {
        let l = a.new_line_id();
        assert_eq!(a.set_line_with_trains(l, &ends, 1, 1, 1, 4, i, format!("L{i}")), 0, "{}", a.issues());
        l
    });
    assert_eq!(a.set_line_type(lines[1], TrainType::HighSpeed as u8), 0, "{}", a.issues());
    // (without the byte of its body level, after the magic and the origin: a new level alone moves no hash)
    let hash = a.save().iter().enumerate().filter(|x| x.0 != 20).fold(0xcbf29ce484222325u64, |h, (_, &b)| (h ^ b as u64).wrapping_mul(0x100000001b3));
    assert_eq!(hash, 3904911792373297263);

    let picks = [TrainType::Train, TrainType::HighSpeed, TrainType::Metro, TrainType::Intercity];
    for (l, pick) in lines.into_iter().zip(picks).skip(2) {
        assert_eq!(a.set_line_type(l, pick as u8), 0, "{}", a.issues());
    }
    let bytes = a.save();
    let mut b = api();
    assert!(b.load(&bytes));
    assert_eq!(lines.map(|l| b.line_type(l)), picks.map(|t| t as u8));
    assert_eq!(b.save(), bytes);

    let metro = lines[2];
    assert_eq!(a.add_stop(metro, st[1]), 0, "{}", a.issues());
    assert_eq!((a.w.net.line_pick[metro as usize], a.w.net.line_type(metro)), (TrainType::Tram, TrainType::Tram));

    t8203_edit_view_keeps_the_pick_before_a_line_has_a_path();
    a_tram_line_from_an_old_save_turns_in_two_minutes();
}

/// T-8203: tram line `l` emptied is a train line of 5 cars, as a new one, and its next stop decides again. Undo gives the
/// tram line back.
fn a_tram_line_emptied_starts_over(a: &mut TrackApi, l: u32, st: [u32; 3]) {
    assert_eq!(a.set_line_cars(l, 3), 0, "{}", a.issues());
    let was = a.w.net.line_data(l);
    for by in 0..3 {
        let edits = match by {
            0 => st.iter().map(|&s| assert_eq!(a.take_stop(l, s), 0, "{}", a.issues())).count(),
            1 => { assert_eq!(a.set_stops(l, &[]), 0, "{}", a.issues()); 1 }
            _ => st.iter().map(|&s| assert_eq!(a.remove_station(s), 0, "{}", a.issues())).count(),
        };
        assert!(a.line_stops(l).is_empty());
        assert_eq!(mode(a, l), (TrainType::Train, 5, false), "emptied {by}");
        if by < 2 {
            for (stop, tram) in [(st[0], false), (st[1], true)] {
                assert_eq!(a.add_stop(l, stop), 0, "{}", a.issues());
                assert_eq!(a.line_tram(l), tram);
                assert_eq!(a.undo(), 0, "{}", a.issues());
            }
        }
        for _ in 0..edits { assert_eq!(a.undo(), 0, "{}", a.issues()); }
        assert_eq!(a.w.net.line_data(l), was, "undone {by}");
    }
}

/// docs/track-and-service.md "Trains and lines" (T-7928): a line stands what its type does, whatever its save stored. A
/// tram line saved with the 180 s an older version gave it turns around in 120; a bus, each boat and every other train
/// type keep their own times.
fn a_tram_line_from_an_old_save_turns_in_two_minutes() {
    use crate::track::ferry::{Boat, K_PORT};
    let (mut a, st) = tram_between_rail();
    let tram = a.new_line_id();
    assert_eq!(a.set_line_with_trains(tram, &st[1..], 6, 3, 1, 2, 0, "Old tram".into()), 0, "{}", a.issues());
    assert_eq!(a.add_station(2, edge_at(&a, 1500.0, 0.0), 1500.0, 0.0, 200, "Middle".into()), 0, "{}", a.issues());
    let ends = [station_at(&a, 1500.0, 0.0), st[2]];
    let mut want = vec![(tram, (30.0, 120.0))];
    for pick in [TrainType::Train, TrainType::HighSpeed, TrainType::Metro, TrainType::Intercity] {
        let l = a.new_line_id();
        assert_eq!(a.set_line_with_trains(l, &ends, 1, 1, 1, 4, 0, format!("{pick:?}")), 0, "{}", a.issues());
        assert_eq!(a.set_line_type(l, pick as u8), 0, "{pick:?}: {}", a.issues());
        want.push((l, pick.stands()));
    }
    a.set_route_kind(5);
    assert_eq!(route(&mut a, (0.0, -10_000.0), (5000.0, -10_000.0), 2), 0, "{}", a.issues());
    let mono = [1000.0, 4000.0].map(|x| {
        assert_eq!(a.add_station(2, edge_at(&a, x, -10_000.0), x, -10_000.0, 120, format!("M{x}")), 0, "{}", a.issues());
        station_at(&a, x, -10_000.0)
    });
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &mono, 1, 1, 1, 4, 0, "Monorail".into()), 0, "{}", a.issues());
    assert_eq!(a.line_type(l), TrainType::Monorail as u8);
    want.push((l, (30.0, 180.0)));
    let l = a.new_line_id();
    assert_eq!(a.set_bus_line(l, &[0.0, 10_000.0, 1.0, 6000.0, 10_000.0, 1.0], 480, 900, 1800, 0, "Bus".into()), 0, "{}", a.issues());
    want.push((l, (30.0, 120.0)));
    let ports = [0.0, 20_000.0].map(|x| {
        assert_eq!(a.add_port(x, 29_900.0, x, 30_000.0, format!("P{x}")), 0, "{}", a.issues());
        a.last_port()
    });
    for (boat, times) in [(Boat::Small, (60.0, 300.0)), (Boat::Large, (300.0, 1200.0))] {
        let l = a.new_line_id();
        let way = [0.0, 30_000.0, K_PORT as f64, 12.0, 20_000.0, 30_000.0, K_PORT as f64, 12.0];
        assert_eq!(a.set_ferry_line(l, &ports, &way, 1200, 1800, 3600, 0, format!("{boat:?}")), 0, "{}", a.issues());
        assert_eq!(a.set_ferry_boat(l, boat.code()), 0, "{}", a.issues());
        want.push((l, times));
    }

    // the tram line's record as an older version wrote it: after its name, color, rates and trains, the two times in tenths
    let mut bytes = a.save();
    let name = b"Old tram";
    let at = bytes.windows(name.len()).position(|w| w == name).unwrap() + name.len();
    assert_eq!(bytes[at..at + 10], [0, 0, 0, 0, 1, 6, 3, 1, 0, 0]);
    bytes.splice(at + 8..at + 10, [0xac, 0x02, 0x88, 0x0e]); // 30.0 and 180.0
    let mut b = api();
    assert!(b.load(&bytes));
    for (l, times) in want {
        let name = &b.w.net.line_name[l as usize];
        assert_eq!(b.w.net.line_stand_s(l), times, "{name}");
        let stand = b.w.svc.lines[l as usize].stand;
        assert_eq!((stand.dwell_s as f32, stand.terminus_s as f32), times, "{name}: its service");
    }

    // a train line's first tram stop makes it a tram line, so its trip with the stop is priced as one before it is laid,
    // while the edit still lists the stops it had
    use crate::track::net::{CycleInput, TurnCosts, View};
    let net = &b.w.net;
    let mut d = net.line_data(tram + 1).unwrap();
    let priced = |d: &LineData| CycleInput::of(net, tram + 1, d, View::Planned).unwrap().runs().turn_s;
    assert_eq!(priced(&d), TurnCosts { terminus_s: 180.0, dwell_s: 30.0 });

    // an exact line's stop on the way back only is not in its list, and makes the line a tram's
    let mut exact = d.clone();
    exact.exact = true;
    exact.circuit.update_runs(net, |runs| runs[1].insert(1, crate::track::runs::RunStop::auto(station_at(&b, -1000.0, 0.0))));
    exact.sync_stops(net);
    assert_eq!((&exact.stops, priced(&exact)), (&d.stops, TurnCosts { terminus_s: 120.0, dwell_s: 30.0 }));

    let order = [-1000.0, 1500.0, 4000.0].map(|x| station_at(&b, x, 0.0));
    d.circuit.set_runs(net, crate::track::runs::autofill(net, d.circuit.runs(), &order, false, crate::track::runs::PathHint::Search(View::Planned.with_pick(TrainType::Train))));
    assert_eq!(priced(&d), TurnCosts { terminus_s: 120.0, dwell_s: 30.0 });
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
        assert_eq!(a.set_line_with_trains(l, stops, 6, 3, 1, cars, 0x00ff00, name.into()), 0, "{}", a.issues());
        ids[k] = l;
    }
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    (a, ids[0], ids[1])
}

fn fill_tram_crossing(a: &mut TrackApi, want: [(u32, f64); 2]) -> Vec<f64> {
    let cap = &mut a.w.svc.cap;
    let net = &mut a.w.net;
    for (l, tph) in want { net.line_tph[l as usize][0] = tph as f32; }
    let got = cap.fill(net, &want, &[], &[], &[], 0);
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
    assert_eq!(a.set_line_timed(train, &stops, 6, 3, 1, (20.0, turn as f32), 4, 0x00ff00, "Train".into()), 0, "{}", a.issues());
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

/// Regular track from 0 to 5 km east with rail stations at 1 and 4 km, and tram track from 5.5 to 8 km on the same line,
/// with a tram stop at 6.5 km: a running Metro line of 6 cars between the stations, and the stops from west to east.
fn metro_beside_tram() -> (TrackApi, u32, [u32; 3]) {
    let mut a = api();
    a.set_cash(1e6);
    assert_eq!(route(&mut a, (0.0, 0.0), (5000.0, 0.0), 2), 0, "{}", a.issues());
    a.set_route_kind(TrackKind::Tram as u8);
    assert_eq!(route(&mut a, (5500.0, 0.0), (8000.0, 0.0), 2), 0, "{}", a.issues());
    for (x, platform, name) in [(1000.0, 200u16, "West"), (4000.0, 200, "East"), (6500.0, 40, "Stop")] {
        assert_eq!(a.add_station(2, edge_at(&a, x, 0.0), x, 0.0, platform, name.into()), 0, "{name}: {}", a.issues());
    }
    let st = [1000.0, 4000.0, 6500.0].map(|x| station_at(&a, x, 0.0));
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &st[..2], 2, 2, 1, 6, 0, "Metro".into()), 0, "{}", a.issues());
    assert_eq!(a.set_line_type(l, TrainType::Metro as u8), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert!(a.line_running(l));
    (a, l, st)
}

/// Line `l`'s type, stored cars and whether it has a route.
fn mode(a: &TrackApi, l: u32) -> (TrainType, u8, bool) {
    let net = &a.w.net;
    (net.line_type(l), net.line_cars[l as usize], !net.line_path(l).is_empty())
}

fn join_the_tram_track(a: &mut TrackApi) {
    let node = |a: &TrackApi, x: f64| (0..a.w.net.node_count() as u32).find(|&n| a.w.net.node_ok(n) && (a.w.net.node_x[n as usize] - x).abs() < 1.0).unwrap();
    let ends = [1.0, node(a, 5000.0) as f64, 5000.0, 0.0, 0.0, 1.0, node(a, 5500.0) as f64, 5500.0, 0.0, 0.0];
    a.set_route_kind(TrackKind::Tram as u8);
    assert_eq!(a.add_route(&ends, &[], 2, false), 0, "{}", a.issues());
}

/// T-8203: a stop on tram track (or monorail track) that a Metro line can't reach leaves it a Metro line without a route, by
/// hand or on an Exact line, through a save and undo. It becomes a tram line in the edit that joins the track, and undo
/// gives the Metro line back.
#[test]
fn t8203_a_tram_stop_turns_a_line_only_with_a_route() {
    use TrainType::{Metro, Tram};
    for exact in [false, true] {
        let (mut a, l, st) = metro_beside_tram();
        a.set_route_kind(TrackKind::Monorail as u8);
        assert_eq!(route(&mut a, (0.0, 2000.0), (3000.0, 2000.0), 2), 0, "{}", a.issues());
        assert_eq!(a.add_station(2, edge_at(&a, 1500.0, 2000.0), 1500.0, 2000.0, 120, "Mono".into()), 0, "{}", a.issues());
        let mono = station_at(&a, 1500.0, 2000.0);
        if exact { assert_eq!(a.set_line_exact(l, true), 0, "{}", a.issues()); }
        let was = a.w.net.line_data(l);
        for stop in [mono, st[2]] {
            assert_eq!(a.add_stop(l, stop), 0, "{}", a.issues());
            assert_eq!(mode(&a, l), (Metro, 6, false), "exact {exact}");
            assert!(!a.line_running(l));
            let mut b = api();
            assert!(b.load(&a.save()));
            assert_eq!((mode(&b, l), b.line_stops(l)), (mode(&a, l), a.line_stops(l)));
            assert_eq!(a.undo(), 0, "{}", a.issues());
            assert_eq!(a.w.net.line_data(l), was, "exact {exact}: undone");
            assert_eq!(a.add_stop(l, stop), 0, "{}", a.issues());
            assert_eq!(a.take_stop(l, stop), 0, "{}", a.issues());
            assert_eq!(mode(&a, l), (Metro, 6, true), "exact {exact}: taken off");
            assert!(a.line_running(l));
        }
        assert_eq!(a.add_stop(l, st[2]), 0, "{}", a.issues());
        join_the_tram_track(&mut a);
        assert_eq!(mode(&a, l), (Tram, 2, true), "exact {exact}: joined");
        assert_eq!(a.undo(), 0, "{}", a.issues());
        assert_eq!(mode(&a, l), (Metro, 6, false), "exact {exact}: the join undone");
    }

    // A waypoint on tram track needs a tram stop among the line's stops.
    let (mut a, l, st) = metro_beside_tram();
    let e = edge_at(&a, 7500.0, 0.0);
    assert_ne!(a.add_line_via(l, e, 0, 0.8), 0);
    assert!(a.issue_kinds().contains("TramTrack"), "{}", a.issue_kinds());
    assert_eq!(a.add_stop(l, st[2]), 0, "{}", a.issues());
    assert_eq!(a.add_line_via(l, e, 0, 0.8), 0, "{}", a.issues());
    assert_eq!(mode(&a, l), (Metro, 6, false));

    // A line without a route keeps its type with a tram stop it could reach.
    let (mut a, l, st) = metro_beside_tram();
    a.set_route_kind(TrackKind::Regular as u8);
    assert_eq!(route(&mut a, (0.0, 2000.0), (3000.0, 2000.0), 2), 0, "{}", a.issues());
    assert_eq!(a.add_station(2, edge_at(&a, 1500.0, 2000.0), 1500.0, 2000.0, 200, "Apart".into()), 0, "{}", a.issues());
    join_the_tram_track(&mut a);
    let apart = station_at(&a, 1500.0, 2000.0);
    assert_eq!(a.add_stop(l, apart), 0, "{}", a.issues());
    // (the hover knows that tram track leads there, and the gap shown is the one to the station apart)
    assert_eq!(a.click_path(l, st[2])[2], -1.0, "joined");
    assert_eq!(a.set_stops(l, &[st[0], st[1], st[2], apart]), 0, "{}", a.issues());
    assert_eq!(a.route_faults(&[l], &[u32::MAX])[1..4], [1.0, st[2] as f64, apart as f64]);
    assert_eq!(mode(&a, l), (Metro, 6, false));
    assert_eq!(a.take_stop(l, apart), 0, "{}", a.issues());
    assert_eq!(mode(&a, l), (Tram, 2, true));
}

/// T-8203: a tram line whose last tram stop went still runs over tram track, and takes stops only tram track leads to.
#[test]
fn t8203_a_tram_line_without_a_tram_stop_keeps_its_ways() {
    // a ring, its south side regular track and the rest tram track, run one way round with a middle stop on one track only
    let mut a = api();
    a.set_cash(1e6);
    assert_eq!(route(&mut a, (0.0, 0.0), (6000.0, 0.0), 2), 0, "{}", a.issues());
    let node = |a: &TrackApi, x: f64| (0..a.w.net.node_count() as u32).find(|&n| a.w.net.node_ok(n) && (a.w.net.node_x[n as usize] - x).abs() < 1.0).unwrap();
    let round = [7500.0, 0.0, 0.0, 0.0, 7500.0, 3000.0, 0.0, 0.0, -1500.0, 3000.0, 0.0, 0.0, -1500.0, 0.0, 0.0, 0.0];
    a.set_route_kind(TrackKind::Tram as u8);
    let ends = [1.0, node(&a, 6000.0) as f64, 6000.0, 0.0, 0.0, 1.0, node(&a, 0.0) as f64, 0.0, 0.0, 0.0];
    assert_eq!(a.add_route(&ends, &round, 2, false), 0, "{}", a.issues());
    for (x, y, platform, one) in [(1000.0, 0.0, 200u16, 0.0), (2500.0, 0.0, 200, -10.0), (4000.0, 0.0, 200, 0.0), (5200.0, 0.0, 200, 0.0), (3000.0, 3000.0, 40, 0.0)] {
        a.set_station_one(if one != 0.0 { &[2500.0, -10.0] } else { &[] });
        assert_eq!(a.add_station(2, edge_at(&a, x, y), x, y, platform, format!("S{x}")), 0, "{}", a.issues());
    }
    a.set_station_one(&[]);
    let [west, one, mid, east] = [1000.0, 2500.0, 4000.0, 5200.0].map(|x| station_at(&a, x, 0.0));
    let tram = station_at(&a, 3000.0, 3000.0);
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &[west, one, mid, tram, west], 2, 2, 1, 2, 0, "Ring".into()), 0, "{}", a.issues());
    assert_eq!(a.set_line_one_way(l, true), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert_eq!(a.take_stop(l, tram), 0, "{}", a.issues());
    assert_eq!((mode(&a, l), a.line_stops(l)), ((TrainType::Tram, 2, true), vec![west, one, mid, west]));
    assert!(a.w.net.path_tram(a.w.net.line_path(l)));
    assert_eq!(a.remove_station(west), 0, "{}", a.issues());
    assert_eq!((mode(&a, l), a.line_stops(l)), ((TrainType::Tram, 2, true), vec![one, mid, one]));
    assert_eq!(a.add_stop(l, east), 0, "{}", a.issues());
    assert_eq!((mode(&a, l), a.line_stops(l)), ((TrainType::Tram, 2, true), vec![one, mid, east, one]));

    // two rail stations with tram track between them
    let (mut a, st) = tram_between_rail();
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &st[..2], 2, 1, 0, 0, 0, "Tram".into()), 0, "{}", a.issues());
    assert_eq!(a.take_stop(l, st[1]), 0, "{}", a.issues());
    assert_eq!((a.line_stops(l), a.line_tram(l)), (vec![st[0]], true));
    assert_eq!(a.add_stop(l, st[2]), 0, "{}", a.issues());
    assert_eq!((a.line_stops(l), a.line_tram(l), a.w.net.line_path(l).is_empty()), (vec![st[0], st[2]], true, false));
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
        assert_eq!(a.set_line_with_trains(l, stops, 6, 3, 1, 4, 0x00ff00, name.into()), 0, "{}", a.issues());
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
    assert_eq!(a.set_line_with_trains(l, &[st0, st1], 6, 3, 1, cars, 0xff0000, "Line 14".into()), 0, "{}", a.issues());
    assert!(a.w.svc.lines[l as usize].running, "kind={kind}: line should run before mid stop");
    assert_eq!(a.w.net.line_crossovers(l), vec![mid_xo], "kind={kind}: only the middle crossover");
    assert!(a.w.net.line_path(l).iter().chain(a.w.net.back_path(l).iter().flatten()).any(|&p| a.w.net.track_of(p).is_none() && a.w.net.entry_track(p).is_some()), "kind={kind}: turns at far stop by stub turn");
    (a, l, st0, mid_xo)
}

#[test]
fn t7002_stop_between_stub_turned_stops_keeps_the_line() {
    use crate::track::wasm::test_util::scenes;
    // Tram (her exact 1043 + 77 + 183 m shape) and regular track (short enough for D1 to keep the stub turn): same rule.
    // R33 (T-7319): the running line keeps its route until Construct; the blueprint crossover is laid ahead of time.
    for (kind, long, platform, mid_x) in [(3u8, 1043.0, 40u16, 558.0), (0, 560.0, 80, 380.0)] {
        let (mut a, l, st0, mid_xo) = stub_turned_fixture(kind, long, 143.0, platform);
        let cash = a.cash();
        let e = edge_at(&a, mid_x, 0.0);
        assert_eq!(a.add_station_as(3, e, mid_x, 0.0, platform, "Mid".into(), scenes::TEMPLATE_ISLAND, 2, mid_x, 0.0), 0, "kind={kind}: {}", a.issues());
        assert!((a.cash() - cash).abs() < 1e-9, "kind={kind}: station click should charge nothing");
        assert!(!a.w.net.line_broken[l as usize], "kind={kind}: line must not break");
        assert!(a.runs_join(l), "kind={kind}: runs must join");
        assert!(a.w.svc.lines[l as usize].running, "kind={kind}: line keeps running before Construct");
        let new_xos: Vec<u32> = live(&a).into_iter().filter(|&xo| xo != mid_xo && a.w.net.is_blueprint_turnback(xo)).collect();
        assert!(!new_xos.is_empty(), "kind={kind}: expected a new blueprint turnback");
        let st0_x = a.w.net.node_x[st0 as usize];
        let half = platform as f64 * 0.5;
        assert!(new_xos.iter().any(|&xo| (a.crossover_spot(xo)[0] - st0_x).abs() - half <= 450.0), "kind={kind}: turnback not within 450 m of first stop");
        assert_eq!(a.construct_all(), 0, "kind={kind}: {}", a.issues());
        assert!(a.w.svc.lines[l as usize].running, "kind={kind}: line should run after Construct");
        assert!(new_xos.iter().any(|xo| a.w.net.line_crossovers(l).contains(xo)), "kind={kind}: line should use the new crossover after Construct");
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
    assert!(!a.w.net.line_broken[l as usize] && a.w.svc.lines[l as usize].running, "line keeps running before Construct");
    assert!(live(&a).into_iter().all(|e| !a.w.net.is_blueprint_turnback(e)), "no blueprint turnback should be left from the edit");
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert!(a.w.net.line_broken[l as usize], "line should be broken once the station is constructed");
    assert!(matches!(a.w.net.check_line(l), Err(Issue::LinePath { line }) if line == l), "{:?}", a.w.net.check_line(l));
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
    assert!(!a.w.net.line_broken[l as usize] && a.w.svc.lines[l as usize].running, "line keeps running before Construct");
    assert!(live(&a).into_iter().all(|e| !a.w.net.is_blueprint_turnback(e)), "no blueprint turnback should be left from the fallback");
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert!(a.w.net.line_broken[l as usize], "line breaks once the station is constructed");
    assert!(matches!(a.w.net.check_line(l), Err(Issue::LinePath { line }) if line == l), "{:?}", a.w.net.check_line(l));
}

fn her_r3_running_branch() -> (TrackApi, u32, u32) {
    use crate::track::params::PLATFORM_MIN;
    use crate::track::wasm::test_util::{ends, scenes};
    let s = scenes::single_loop();
    let mut a = s.a;
    let e = scenes::piece_near(&a, 2000.0, 0.0);
    assert_eq!(a.add_route(&ends([2.0, e as f64, 2000.0, 0.0, 0.0], free(2800.0, 600.0)), &[], 1, false), 0, "branch: {}", a.issues());
    let branch = scenes::piece_near(&a, 2800.0, 600.0);
    let (s_end, _) = a.w.net.project(branch, 2800.0, 600.0);
    let (bx, by, _) = geom::pos_at(a.w.net.edge_pieces(branch), if s_end > 1.0 { s_end - 150.0 } else { 150.0 });
    assert_eq!(a.add_station_as(3, branch, bx, by, PLATFORM_MIN, "Spur".into(), stations::TEMPLATE_SINGLE, 0, bx, by - 10.0), 0, "Spur: {}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let spur = scenes::station_named(&a, "Spur");
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &[spur, s.east], 4, 2, 1, 0, 0, "Spur - East".into()), 0, "{}", a.issues());
    assert!(a.w.svc.lines[l as usize].running, "Spur - East should run");
    assert!(!a.w.svc.lines[l as usize].runs[0].shunts.is_empty(), "Spur - East should reverse in a shunt");
    (a, l, spur)
}

#[test]
fn t7231_a_blueprint_station_leaves_running_lines_alone() {
    use crate::track::params::{PLATFORM_MIN, S_LEAST_V, TRACK_PITCH_M};
    use crate::track::wasm::test_util::scenes;
    // 1. Inside a stub turn (both where a new crossover fits and where none fits).
    let least = geom::s_len(TRACK_PITCH_M, S_LEAST_V);
    for (kind, long, first_x, platform, mid_x, tag) in [
        (3u8, 1043.0, 143.0, 40u16, 558.0, "tram-room"),
        (0, 560.0, 143.0, 80, 380.0, "rail-room"),
        (3, 940.0, 40.0, 40, 40.0 + 40.0 + least * 0.5, "tram-tight"),
    ] {
        let (mut a, l, _, _) = stub_turned_fixture(kind, long, first_x, platform);
        let len0 = a.line_plan_info(l)[0];
        let rt0 = a.w.svc.lines[l as usize].round_trip[0];
        let e = edge_at(&a, mid_x, 0.0);
        assert_eq!(a.add_station_as(3, e, mid_x, 0.0, platform, "Mid".into(), scenes::TEMPLATE_ISLAND, 2, mid_x, 0.0), 0, "{tag}: {}", a.issues());
        assert!(!a.w.net.line_broken[l as usize], "{tag}: running line broke");
        assert!(a.w.svc.lines[l as usize].running, "{tag}: running line stopped");
        assert!((a.line_plan_info(l)[0] - len0).abs() < 1e-6, "{tag}: len {} != {len0}", a.line_plan_info(l)[0]);
        assert!((a.w.svc.lines[l as usize].round_trip[0] - rt0).abs() < 1e-6, "{tag}: rt {} != {rt0}", a.w.svc.lines[l as usize].round_trip[0]);
        // A planned line ending at the unbuilt station still turns there.
        let mid = station_at(&a, mid_x, 0.0);
        let st1 = a.w.net.line_stops(l)[1];
        let plan = a.new_line_id();
        assert_eq!(a.set_line_with_trains(plan, &[mid, st1], 4, 2, 1, 2, 0x00ff00, "Plan".into()), 0, "{tag}: {}", a.issues());
        assert!(!a.w.net.line_broken[plan as usize], "{tag}: planned line ending at unbuilt stop broke");
    }
    // 2. Inside a shunt and 3. past a shunt on the her_r3 branch scene.
    for (tag, inside) in [("inside-shunt", true), ("past-shunt", false)] {
        let (mut a, l, spur) = her_r3_running_branch();
        let len0 = a.line_plan_info(l)[0];
        let rt0 = a.w.svc.lines[l as usize].round_trip[0];
        let shunt_m = a.w.net.shunt_m(&a.w.net.line_run_stops(l));
        let x = if inside { 2000.0 - shunt_m * 0.5 } else { 2000.0 - shunt_m - 120.0 };
        let e = scenes::piece_near(&a, x, 0.0);
        assert_eq!(a.add_station_as(3, e, x, 0.0, PLATFORM_MIN, "Bp".into(), stations::TEMPLATE_SINGLE, 0, x, -10.0), 0, "{tag}: {}", a.issues());
        assert!(!a.w.net.line_broken[l as usize], "{tag}: running line broke");
        assert!(a.w.svc.lines[l as usize].running, "{tag}: running line stopped");
        assert!((a.line_plan_info(l)[0] - len0).abs() < 1e-6, "{tag}: len {} != {len0}", a.line_plan_info(l)[0]);
        assert!((a.w.svc.lines[l as usize].round_trip[0] - rt0).abs() < 1e-6, "{tag}: rt {} != {rt0}", a.w.svc.lines[l as usize].round_trip[0]);
        let bp = scenes::station_named(&a, "Bp");
        let plan = a.new_line_id();
        assert_eq!(a.set_line_with_trains(plan, &[spur, bp], 4, 2, 1, 0, 0, "Plan".into()), 0, "{tag}: {}", a.issues());
        assert!(!a.w.net.line_broken[plan as usize], "{tag}: planned line ending at unbuilt stop broke");
    }
    t7319_unbuilt_station_turnless_and_load_reroute();
    t7319_new_and_edited_lines_lay_crossover_with_blueprint_station();
    t7319_no_room_past_blueprint_station();
    t7319_drawn_crossover_moves_planned_line_off_past_turn();
    t7319_planned_line_moves_onto_crossover_when_mid_placed();
    t7319_two_planned_lines_both_move_onto_crossover_when_mid_placed();
}

#[test]
fn t7319_blueprint_station_waited_crossover_lifecycle() {
    use crate::track::wasm::test_util::{api_rich, scenes};
    let bp_xos = |a: &TrackApi, mid_xo: u32| -> Vec<u32> {
        live(a).into_iter().filter(|&xo| xo != mid_xo && a.w.net.is_blueprint_turnback(xo)).collect()
    };
    // (a) Click keeps the line's route & running state, lays one blueprint crossover, station unbuilt, cash unchanged.
    let (mut a, l, _, mid_xo) = stub_turned_fixture(3, 1043.0, 143.0, 40);
    let len0 = a.line_plan_info(l)[0];
    let rt0 = a.w.svc.lines[l as usize].round_trip[0];
    let cash0 = a.cash();
    let e = edge_at(&a, 558.0, 0.0);
    assert_eq!(a.add_station_as(3, e, 558.0, 0.0, 40, "Mid".into(), scenes::TEMPLATE_ISLAND, 2, 558.0, 0.0), 0, "{}", a.issues());
    let mid = station_at(&a, 558.0, 0.0);
    assert!(!a.w.net.station_built(mid), "station stays unbuilt");
    assert!((a.cash() - cash0).abs() < 1e-9, "cash unchanged");
    assert!(a.w.svc.lines[l as usize].running && !a.w.net.line_broken[l as usize]);
    assert_eq!(a.w.net.line_crossovers(l), vec![mid_xo], "running line still uses only mid_xo before Construct");
    assert!((a.line_plan_info(l)[0] - len0).abs() < 1e-6 && (a.w.svc.lines[l as usize].round_trip[0] - rt0).abs() < 1e-6);
    let xos = bp_xos(&a, mid_xo);
    assert_eq!(xos.len(), 1, "one new blueprint crossover: {xos:?}");
    let waited_xo = xos[0];
    // (b) finalize_line_crossovers builds none of it, then save and load: the crossover is still there, unbuilt.
    assert_eq!(a.finalize_line_crossovers(l)[0], 0.0, "it waits for the station");
    assert_eq!(bp_xos(&a, mid_xo), vec![waited_xo]);
    let bytes = a.save();
    let mut loaded = api_rich();
    assert!(loaded.load(&bytes), "save must load");
    assert_eq!(bp_xos(&loaded, mid_xo).len(), 1, "waited crossover survives save/load unbuilt");
    // (c) Deleting the station removes the waited crossover; one undo brings both back; undoing the placing removes both.
    assert_eq!(a.remove_station(mid), 0, "{}", a.issues());
    assert!(bp_xos(&a, mid_xo).is_empty(), "deleting station removes waited crossover");
    assert_eq!(a.undo(), 0, "undo station delete");
    assert!(a.w.net.station(mid).is_some() && !a.w.net.station_built(mid));
    assert_eq!(bp_xos(&a, mid_xo).len(), 1, "one undo brings back both station and crossover");
    assert_eq!(a.undo(), 0, "undo station placement");
    assert!(a.w.net.station(mid).is_none(), "station undone");
    assert!(bp_xos(&a, mid_xo).is_empty(), "undoing placement removes crossover too");
    // (d) Deleting the line removes the waited crossover.
    let e = edge_at(&a, 558.0, 0.0);
    assert_eq!(a.add_station_as(3, e, 558.0, 0.0, 40, "Mid".into(), scenes::TEMPLATE_ISLAND, 2, 558.0, 0.0), 0, "{}", a.issues());
    assert_eq!(bp_xos(&a, mid_xo).len(), 1);
    assert_eq!(a.remove_line(l), 0, "{}", a.issues());
    assert!(bp_xos(&a, mid_xo).is_empty(), "deleting line removes waited crossover");
    // (e) Construct all: the line runs over the new crossover.
    let (mut a, l, _, mid_xo) = stub_turned_fixture(3, 1043.0, 143.0, 40);
    let e = edge_at(&a, 558.0, 0.0);
    assert_eq!(a.add_station_as(3, e, 558.0, 0.0, 40, "Mid".into(), scenes::TEMPLATE_ISLAND, 2, 558.0, 0.0), 0, "{}", a.issues());
    let xo = bp_xos(&a, mid_xo)[0];
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert!(a.w.svc.lines[l as usize].running && a.w.net.line_crossovers(l).contains(&xo), "line runs over crossover after Construct all");
    // (f) A planned line shares the waited crossover, and another line's own goes in the edit that deletes that line.
    let (mut a, l, st0, mid_xo) = stub_turned_fixture(3, 1043.0, 143.0, 40);
    let e = edge_at(&a, 558.0, 0.0);
    assert_eq!(a.add_station_as(3, e, 558.0, 0.0, 40, "Mid".into(), scenes::TEMPLATE_ISLAND, 2, 558.0, 0.0), 0, "{}", a.issues());
    let mid = station_at(&a, 558.0, 0.0);
    let waited = bp_xos(&a, mid_xo)[0];
    let plan = a.new_line_id();
    assert_eq!(a.set_line_with_trains(plan, &[st0, mid], 4, 2, 1, 2, 0x00ff00, "Plan".into()), 0, "{}", a.issues());
    assert!(a.w.net.line_crossovers(plan).contains(&waited), "planned line shares the waited crossover");
    assert!(!a.droppable_crossovers(plan).chunks_exact(3).any(|c| c[0] as u32 == waited), "waited crossover must not be droppable by a planned line");
    let spot = a.crossover_spot(waited);
    assert_ne!(a.drop_auto_crossover(plan, spot[0], spot[1]), 0, "dropping a waited crossover must be refused");
    assert!(live(&a).contains(&waited), "waited crossover stays alive");
    // A second planned line ending at a new station lays its own blueprint crossover distinct from `waited`.
    let e_far = edge_at(&a, 850.0, 0.0);
    assert_eq!(a.add_station_as(3, e_far, 850.0, 0.0, 40, "Far".into(), scenes::TEMPLATE_ISLAND, 2, 850.0, 0.0), 0, "{}", a.issues());
    let far = station_at(&a, 850.0, 0.0);
    let plan2 = a.new_line_id();
    assert_eq!(a.set_line_with_trains(plan2, &[mid, far], 4, 2, 1, 2, 0x0000ff, "Plan2".into()), 0, "{}", a.issues());
    let extra: Vec<u32> = bp_xos(&a, mid_xo).into_iter().filter(|&xo| xo != waited && a.w.net.line_crossovers(plan2).contains(&xo)).collect();
    assert!(!extra.is_empty(), "plan2 lays its own blueprint crossover distinct from waited");
    a.w.apply(Op::Line { id: plan2, data: None }).unwrap();
    assert_eq!(bp_xos(&a, mid_xo), vec![waited], "only the waited crossover remains, whatever deletes the line");
    assert_eq!(a.undo(), 0, "{}", a.issues());
    assert!(extra.iter().all(|&xo| a.w.net.is_blueprint_turnback(xo)), "one undo brings it back with the line");
    // T-8352: a step of train counts with a track edit joined to it needs a new network, back and again.
    assert_eq!(a.redo(), 0, "{}", a.issues());
    assert_eq!(a.set_train_counts(l, 3, 2, 2), 0, "{}", a.issues());
    assert!(a.step_is_service(false));
    a.join_edit(true);
    assert_eq!(a.remove_line(plan), 0, "{}", a.issues());
    a.join_edit(false);
    assert!(!a.step_is_service(false));
    assert_eq!(a.undo(), 0, "{}", a.issues());
    assert!(!a.step_is_service(true));
    t8438_unused_crossovers_go();
    t7319_lengthen_over_waited_crossover();
    t7319_ordinary_delete_skips_route_search_with_waited_crossover();
    t7319_moving_blueprint_station_lays_and_undoes_crossover();
    t7319_construct_station_alone_builds_waited_crossover();
    t7319_both_ends_waited_crossovers_independent();
    t7319_construct_all_builds_waited_crossover_even_when_switched_off();
    t7546_construct_all_leaves_a_crossover_on_a_switched_off_move();
}

fn t7319_unbuilt_station_turnless_and_load_reroute() {
    use crate::track::net::{entry, with_part, CycleRuns, LapMode, TurnCosts};
    use crate::track::tests::{edge, node, single, station, world};
    use crate::track::wasm::test_util::{api_rich, scenes};
    // Point 2: a planned line ending at an unbuilt station on built double track: turnless is false before & after Construct.
    let mut a = api_rich();
    assert_eq!(route(&mut a, (0.0, 0.0), (2000.0, 0.0), 2), 0, "{}", a.issues());
    let e0 = edge_at(&a, 300.0, 0.0);
    assert_eq!(a.add_station_as(3, e0, 300.0, 0.0, 80, "A".into(), scenes::TEMPLATE_ISLAND, 2, 300.0, 0.0), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let st_a = station_at(&a, 300.0, 0.0);
    let e1 = edge_at(&a, 1700.0, 0.0);
    assert_eq!(a.add_station_as(3, e1, 1700.0, 0.0, 80, "B".into(), scenes::TEMPLATE_SIDE, 2, 1700.0, 0.0), 0, "{}", a.issues());
    let st_b = station_at(&a, 1700.0, 0.0);
    assert!(!a.w.net.station_built(st_b), "B is unbuilt on built double track");
    assert!(!a.w.net.turnless(st_b), "turnless must be false for unbuilt station on built double track");
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &[st_a, st_b], 4, 2, 1, 4, 0xff0000, "AB".into()), 0, "{}", a.issues());
    assert!(!a.w.net.line_broken[l as usize], "planned line ending at B must not break");
    let rt_before = a.w.svc.lines[l as usize].round_trip[0];
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert!(!a.w.net.turnless(st_b), "turnless still false after Construct");
    assert!(!a.w.net.line_broken[l as usize] && a.w.svc.lines[l as usize].running);
    assert!((a.w.svc.lines[l as usize].round_trip[0] - rt_before).abs() < 1e-6, "round trip unchanged after Construct: {} != {rt_before}", a.w.svc.lines[l as usize].round_trip[0]);
    // Point 3: saved running line reversing at an unbuilt non-stop station reroutes on load.
    let mut w = world();
    let na = node(&mut w, 0.0, 0.0, 0);
    let j0 = node(&mut w, 1000.0, 0.0, 0);
    let j1 = node(&mut w, 2000.0, 0.0, 0);
    let j2 = node(&mut w, 3500.0, 0.0, 0);
    let j3 = node(&mut w, 4500.0, 0.0, 0);
    let tail = node(&mut w, 5500.0, 0.0, 0);
    let nb = node(&mut w, 2750.0, 400.0, 0);
    single(&mut w, na, j0, &[], 0).unwrap();
    for (u, v) in [(j0, j1), (j1, j2), (j2, j3)] {
        edge(&mut w, u, v, &[], 0).unwrap();
    }
    let tail_e = single(&mut w, j3, tail, &[], 0).unwrap();
    let lp0 = single(&mut w, j2, nb, &[(3400.0, 0.0), (3000.0, 400.0)], 0).unwrap();
    let lp1 = single(&mut w, nb, j1, &[(2500.0, 400.0), (2100.0, 0.0)], 0).unwrap();
    for s in [na, nb] {
        station(&mut w, s, 200);
    }
    let mut a = api_rich();
    a.w = w;
    for e in [lp0, lp1] {
        assert_eq!(a.set_edges_oneway(&[e], &[1]), 0, "{}", a.issues());
    }
    assert!(a.w.net.turnless(nb));
    // Place a built station at 4800 (breaks any shunt from j3) and an unbuilt station Bp at 5150 past it.
    assert_eq!(a.add_station_as(3, tail_e, 4800.0, 0.0, 80, "Mid".into(), stations::TEMPLATE_SINGLE, 0, 4800.0, -10.0), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert_eq!(a.add_station_as(3, tail_e, 5150.0, 0.0, 80, "Bp".into(), stations::TEMPLATE_SINGLE, 0, 5150.0, -10.0), 0, "{}", a.issues());
    let bp = station_at(&a, 5150.0, 0.0);
    assert!(!a.w.net.station_built(bp));
    let key = a.w.net.edge_recs[tail_e as usize].recs()[0].key;
    let into_bp = with_part(entry(tail_e, key, 0), 1);
    assert!(a.w.net.platform_turn(into_bp) && !a.w.net.turn_point(into_bp), "unbuilt station on built track: platform_turn=true, turn_point=false");
    // Build the valid cycle (which reverses at `Mid` or shunts past `j3`), then write a path reversing at `bp` and save/load.
    let cr = CycleRuns {
        runs: [&[na, nb], &[nb, na]], exact: [&[], &[]], vias: [&[], &[]],
        line: None, one_way: false, tram: false, motion: Default::default(), no_partway: false, is_exact: false, lap: LapMode::Either,
        turn_s: TurnCosts { terminus_s: 180.0, dwell_s: 30.0 },
        view: crate::track::net::View::AsBuilt, own: [&[], &[]],
    };
    let cy = a.w.net.route_cycle(&cr).expect("valid cycle");
    // Construct a path that runs past `Mid` into `tail_e` part 1 (`Mid -> bp`), reverses at `bp`, and returns along `bp -> Mid`.
    let rev = a.w.net.path_reversals(&cy.runs[0])[0];
    let mut bad_out = cy.runs[0][..rev].to_vec();
    let leave_bp = with_part(entry(tail_e, key, 1), 1);
    bad_out.extend([into_bp, leave_bp]);
    bad_out.extend_from_slice(&cy.runs[0][rev..]);
    let bp_rev = a.w.net.stop_reversals(a.w.net.shunt_m(&cr.runs), &[na, nb], &bad_out);
    assert!(bp_rev.iter().any(|&k| a.w.net.path_nodes(bad_out[k - 1]).1 == bp), "bad_out must have a stop_reversal at bp");
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &[na, nb], 4, 2, 1, 0, 0, "Loop".into()), 0, "{}", a.issues());
    let mut d = a.w.net.line_data(l).unwrap();
    d.path = bad_out;
    if let Some(back) = d.back.as_mut() {
        back.path = cy.runs[1].clone();
    }
    a.w.net.set_line(l, Some(d)).unwrap();
    let bytes = a.save();
    let mut loaded = api_rich();
    assert!(loaded.load(&bytes), "save loads");
    assert!(!loaded.w.net.line_broken[l as usize] && loaded.w.svc.lines[l as usize].running, "rerouted line runs after load");
    let revs = loaded.w.net.path_reversals(loaded.w.net.line_path(l));
    assert!(revs.iter().all(|&k| loaded.w.net.path_nodes(loaded.w.net.line_path(l)[k - 1]).1 != bp), "no longer reverses at unbuilt station bp");
}

#[test]
fn t7319_oneway_double_shunt_and_far_turn_run() {
    use crate::track::wasm::test_util::{api_no_auto, draw_xo, scenes};
    // One-way double track shunts (facing & trailing), unbuilt station inside the shunt.
    for (tag, facing) in [("one-way facing", true), ("one-way trailing", false)] {
        let mut a = api_no_auto();
        assert_eq!(route(&mut a, (0.0, 0.0), (6000.0, 0.0), 2), 0, "{tag}: {}", a.issues());
        for (x, name) in [(400.0, "PW"), (2100.0, "W"), (3900.0, "E"), (5600.0, "PE")] {
            let e = edge_at(&a, x, 0.0);
            assert_eq!(a.add_station(3, e, x, 0.0, 120, name.into()), 0, "{tag} {name}: {}", a.issues());
        }
        if facing {
            draw_xo(&mut a, 1940.0, 2.0, 1830.0, -2.0);
            draw_xo(&mut a, 4060.0, -2.0, 4170.0, 2.0);
        } else {
            draw_xo(&mut a, 1830.0, 2.0, 1940.0, -2.0);
            draw_xo(&mut a, 4170.0, -2.0, 4060.0, 2.0);
        }
        assert_eq!(a.construct_all(), 0, "{tag}: {}", a.issues());
        let w = station_at(&a, 2100.0, 0.0);
        let es = station_at(&a, 3900.0, 0.0);
        let l = a.new_line_id();
        assert_eq!(a.set_line_with_trains(l, &[w, es], 4, 2, 0, 0, 0, "L".into()), 0, "{tag}: {}", a.issues());
        crate::track::wasm::test_util::light_all_ends(&mut a);
        assert!(a.w.svc.lines[l as usize].running, "{tag}: line running");
        assert!(!a.w.svc.lines[l as usize].runs[0].shunts.is_empty(), "{tag}: line uses shunt");
        let len0 = a.line_plan_info(l)[0];
        let rt0 = a.w.svc.lines[l as usize].round_trip[0];
        // Place blueprint stations 80 m past each crossover, strictly inside shunt_m = 160 m.
        for (bp_x, name) in [(1750.0, "BpW"), (4250.0, "BpE")] {
            let e = edge_at(&a, bp_x, 0.0);
            assert_eq!(a.add_station_as(3, e, bp_x, 0.0, 80, name.into(), scenes::TEMPLATE_SIDE, 2, bp_x, 0.0), 0, "{tag} {name}: {}", a.issues());
        }
        assert!(!a.w.net.line_broken[l as usize] && a.w.svc.lines[l as usize].running, "{tag}: keeps running");
        assert!((a.line_plan_info(l)[0] - len0).abs() < 1e-6, "{tag}: len {} != {len0}", a.line_plan_info(l)[0]);
        assert!((a.w.svc.lines[l as usize].round_trip[0] - rt0).abs() < 1e-6, "{tag}: rt {} != {rt0}", a.w.svc.lines[l as usize].round_trip[0]);
    }
    t7319_terminal_keeps_second_platform_with_blueprint_station();
    t7319_terminal_blueprint_second_scissors_leg_kept_and_finalized();
    t7319_terminal_mid_placed_and_deleted_drops_waited_legs();
}

#[test]
fn t7326_shunt_turn_keeps_throat_length() {
    use crate::track::service::Run;
    use crate::track::wasm::test_util::{api_no_auto, draw_xo};
    let mut a = api_no_auto();
    assert_eq!(route(&mut a, (0.0, 0.0), (6000.0, 0.0), 2), 0, "{}", a.issues());
    for (x, name) in [(400.0, "PW"), (2100.0, "W"), (3900.0, "E"), (5600.0, "PE")] {
        let e = edge_at(&a, x, 0.0);
        assert_eq!(a.add_station(3, e, x, 0.0, 120, name.into()), 0, "{name}: {}", a.issues());
    }
    draw_xo(&mut a, 1940.0, 2.0, 1830.0, -2.0);
    draw_xo(&mut a, 4060.0, -2.0, 4170.0, 2.0);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let w = station_at(&a, 2100.0, 0.0);
    let es = station_at(&a, 3900.0, 0.0);
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &[w, es], 4, 2, 0, 0, 0, "L".into()), 0, "{}", a.issues());
    assert!(a.w.svc.lines[l as usize].running, "line running");
    assert!(!a.w.svc.lines[l as usize].runs[0].shunts.is_empty(), "line uses shunt");
    let net = &a.w.net;
    let mut arr = a.w.svc.lines[l as usize].runs[0].clone();
    let path = arr.piece_path(net);
    let k = arr.shunts[0] as usize;
    let stops = net.line_run_stops(l);
    assert!(matches!(net.reversal(net.shunt_m(&stops), &stops[0], &path, k), crate::track::shunt::Reversal::Shunt { span: 1, .. }));
    assert!(net.entry_len(path[k]) > arr.seg_off[k + 1] - arr.seg_off[k] + 100.0);
    // Give the run a stop after path[0] (opposite track of path[k + 2]) so arr_lo = 1 and path[k] is the parting entry.
    arr.stop_idx.insert(1, 1);
    let got = super::runrows::dep_throat_m(net, &arr, &path, &Run::default(), &path[k + 1..]);
    assert!((got - (arr.len - arr.seg_off[k + 1])).abs() < 1e-6);
}

/// Finding 1: lengthening First or Mid over a waited blueprint crossover re-lays it clear of the longer platform,
/// keeping the running line's route and round trip unchanged before Construct and running after Construct all.
fn t7319_lengthen_over_waited_crossover() {
    use crate::track::wasm::test_util::{api_rich, draw_xo, scenes};
    let bp_xos = |a: &TrackApi| -> Vec<u32> {
        live(a).into_iter().filter(|&xo| a.w.net.is_blueprint_turnback(xo)).collect()
    };
    for lengthen_mid in [false, true] {
        let tag = if lengthen_mid { "lengthen Mid" } else { "lengthen First" };
        let mut a = api_rich();
        assert_eq!(route(&mut a, (0.0, 0.0), (2000.0, 0.0), 2), 0, "{tag}: {}", a.issues());
        for (x, name) in [(200.0, "First"), (1600.0, "Second")] {
            let e = edge_at(&a, x, 0.0);
            assert_eq!(a.add_station_as(3, e, x, 0.0, 80, name.into(), scenes::TEMPLATE_SIDE, 2, x, 0.0), 0, "{tag}: {}", a.issues());
        }
        draw_xo(&mut a, 620.0, -2.0, 700.0, 2.0);
        draw_xo(&mut a, 1420.0, 2.0, 1500.0, -2.0);
        assert_eq!(a.construct_all(), 0, "{tag}: {}", a.issues());
        let first = station_at(&a, 200.0, 0.0);
        let second = station_at(&a, 1600.0, 0.0);
        let l = a.new_line_id();
        assert_eq!(a.set_line_with_trains(l, &[first, second], 4, 2, 1, 4, 0xff0000, "L".into()), 0, "{tag}: {}", a.issues());
        assert!(a.w.svc.lines[l as usize].running);
        let len0 = a.line_plan_info(l)[0];
        let rt0 = a.w.svc.lines[l as usize].round_trip[0];
        let e = edge_at(&a, 420.0, 0.0);
        assert_eq!(a.add_station_as(3, e, 420.0, 0.0, 80, "Mid".into(), scenes::TEMPLATE_SIDE, 2, 420.0, 0.0), 0, "{tag}: {}", a.issues());
        let mid = station_at(&a, 420.0, 0.0);
        let waited0 = bp_xos(&a);
        assert_eq!(waited0.len(), 1, "{tag}: one waited crossover before lengthen");
        let xo0 = waited0[0];
        let sx = a.crossover_spot(xo0)[0];
        if lengthen_mid {
            let near_end = a.w.net.node_x[a.w.net.edge_a[xo0 as usize] as usize]
                .max(a.w.net.node_x[a.w.net.edge_b[xo0 as usize] as usize]);
            let need_len = ((((420.0 - sx).abs() + 20.0) * 2.0).max(620.0 - near_end) / 20.0).ceil() as u16 * 20;
            let need_len = need_len.clamp(100, 340);
            assert_eq!(a.set_station_props(mid, need_len, "Mid".into()), 0, "{tag} len={need_len}: {}", a.issues());
        } else {
            assert_eq!(a.set_station_props(first, 300, "First".into()), 0, "{tag} len=300: {}", a.issues());
        }
        let after = bp_xos(&a);
        assert_eq!(after.len(), 1, "{tag}: one replacement blueprint crossover: {after:?}");
        let sx_after = a.crossover_spot(after[0])[0];
        assert!((sx_after - sx).abs() > 1.0, "{tag}: waited crossover should move clear of lengthened platform ({sx} -> {sx_after})");
        assert!(a.w.svc.lines[l as usize].running && !a.w.net.line_broken[l as usize], "{tag}: keeps running");
        assert!((a.line_plan_info(l)[0] - len0).abs() < 1e-6 && (a.w.svc.lines[l as usize].round_trip[0] - rt0).abs() < 1e-6);
        assert_eq!(a.construct_all(), 0, "{tag} construct: {}", a.issues());
        assert!(a.w.svc.lines[l as usize].running && a.w.net.line_crossovers(l).contains(&after[0]), "{tag}: runs on replacement after Construct");
    }
}

/// Finding 2: built double track with one crossover ~420 m from First and unbuilt Mid between them.
/// Four lines: First->Second passing Mid; First->Mid->Second; running line gaining Mid; planned line ending at Mid.
/// The first three get a blueprint crossover at once; Construct line then Construct station keeps each running on it.
fn t7319_new_and_edited_lines_lay_crossover_with_blueprint_station() {
    use crate::track::wasm::test_util::{api_rich, draw_xo, scenes};
    let setup = || -> (TrackApi, u32, u32, u32) {
        let mut a = api_rich();
        assert_eq!(route(&mut a, (0.0, 0.0), (2000.0, 0.0), 2), 0, "{}", a.issues());
        for (x, name) in [(200.0, "First"), (1600.0, "Second")] {
            let e = edge_at(&a, x, 0.0);
            assert_eq!(a.add_station_as(3, e, x, 0.0, 80, name.into(), scenes::TEMPLATE_SIDE, 2, x, 0.0), 0, "{}", a.issues());
        }
        draw_xo(&mut a, 580.0, -2.0, 660.0, 2.0);
        draw_xo(&mut a, 1420.0, 2.0, 1500.0, -2.0);
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        let first = station_at(&a, 200.0, 0.0);
        let second = station_at(&a, 1600.0, 0.0);
        let e = edge_at(&a, 480.0, 0.0);
        assert_eq!(a.add_station_as(3, e, 480.0, 0.0, 80, "Mid".into(), scenes::TEMPLATE_SIDE, 2, 480.0, 0.0), 0, "{}", a.issues());
        let mid = station_at(&a, 480.0, 0.0);
        (a, first, mid, second)
    };
    let new_bp_xos = |a: &TrackApi| -> Vec<u32> {
        live(a).into_iter().filter(|&xo| a.w.net.is_blueprint_turnback(xo)).collect()
    };

    // 1. New line [First, Second] passing Mid.
    let (mut a, first, _mid, second) = setup();
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &[first, second], 4, 2, 1, 4, 0xff0000, "Pass".into()), 0, "{}", a.issues());
    let xos = new_bp_xos(&a);
    assert_eq!(xos.len(), 1, "passing line lays blueprint crossover at once: {xos:?}");
    let xo = xos[0];
    assert_eq!(a.construct_line(l), 0, "{}", a.issues());
    assert!(a.w.svc.lines[l as usize].running && a.w.net.line_crossovers(l).contains(&xo));
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert!(a.w.svc.lines[l as usize].running && a.w.net.line_crossovers(l).contains(&xo));

    // 2. New line [First, Mid, Second] stopping at Mid and going on.
    let (mut a, first, mid, second) = setup();
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &[first, mid, second], 4, 2, 1, 4, 0x00ff00, "Stop".into()), 0, "{}", a.issues());
    let xos = new_bp_xos(&a);
    assert_eq!(xos.len(), 1, "line stopping at Mid lays blueprint crossover at once: {xos:?}");
    let xo = xos[0];
    assert_eq!(a.construct_line(l), 0, "{}", a.issues());
    assert!(a.w.net.station_built(mid) && a.w.svc.lines[l as usize].running && a.w.net.line_crossovers(l).contains(&xo));

    // 3. Running line [First, Second] gains Mid as a stop.
    let mut a = api_rich();
    assert_eq!(route(&mut a, (0.0, 0.0), (2000.0, 0.0), 2), 0, "{}", a.issues());
    for (x, name) in [(200.0, "First"), (1600.0, "Second")] {
        let e = edge_at(&a, x, 0.0);
        assert_eq!(a.add_station_as(3, e, x, 0.0, 80, name.into(), scenes::TEMPLATE_SIDE, 2, x, 0.0), 0, "{}", a.issues());
    }
    draw_xo(&mut a, 580.0, -2.0, 660.0, 2.0);
    draw_xo(&mut a, 1420.0, 2.0, 1500.0, -2.0);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let first = station_at(&a, 200.0, 0.0);
    let second = station_at(&a, 1600.0, 0.0);
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &[first, second], 4, 2, 1, 4, 0x0000ff, "Run".into()), 0, "{}", a.issues());
    assert!(a.w.svc.lines[l as usize].running);
    let e = edge_at(&a, 480.0, 0.0);
    assert_eq!(a.add_station_as(3, e, 480.0, 0.0, 80, "Mid".into(), scenes::TEMPLATE_SIDE, 2, 480.0, 0.0), 0, "{}", a.issues());
    let mid = station_at(&a, 480.0, 0.0);
    assert_eq!(a.set_line_with_trains(l, &[first, mid, second], 4, 2, 1, 4, 0x0000ff, "Run".into()), 0, "{}", a.issues());
    let xos = new_bp_xos(&a);
    assert_eq!(xos.len(), 1, "running line gaining Mid has blueprint crossover at once: {xos:?}");
    let xo = xos[0];
    assert_eq!(a.construct_line(l), 0, "{}", a.issues());
    assert!(a.w.net.station_built(mid) && a.w.svc.lines[l as usize].running && a.w.net.line_crossovers(l).contains(&xo));

    // 4. Planned line [First, Mid] ending at Mid.
    let (mut a, first, mid, _) = setup();
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &[first, mid], 4, 2, 1, 4, 0xff00ff, "End".into()), 0, "{}", a.issues());
    assert!(!a.w.net.line_broken[l as usize]);
    assert_eq!(a.construct_line(l), 0, "{}", a.issues());
    assert!(a.w.net.station_built(mid) && a.w.svc.lines[l as usize].running);
}

/// No room between First and unbuilt Mid:
/// - running line passing Mid takes a stop edit elsewhere and keeps its turn;
/// - new line passing Mid goes through and stops at Construct if still no turn;
/// - new line stopping at Mid and going on is saved but does not run, as on master (T-7198).
fn t7319_no_room_past_blueprint_station() {
    use crate::track::wasm::test_util::{api_rich, draw_xo, scenes};
    let setup = || -> (TrackApi, u32, u32, u32, u32) {
        let mut a = api_rich();
        assert_eq!(route(&mut a, (0.0, 0.0), (2400.0, 0.0), 2), 0, "{}", a.issues());
        // First at 60 m (platform 20..100 m): no room behind First, and Mid at 155 m (115..195 m) leaves only 15 m ahead.
        for (x, name) in [(60.0, "First"), (1500.0, "Second"), (2100.0, "Third")] {
            let e = edge_at(&a, x, 0.0);
            assert_eq!(a.add_station_as(3, e, x, 0.0, 80, name.into(), scenes::TEMPLATE_SIDE, 2, x, 0.0), 0, "{}", a.issues());
        }
        draw_xo(&mut a, 380.0, -2.0, 460.0, 2.0);
        draw_xo(&mut a, 1340.0, 2.0, 1420.0, -2.0);
        draw_xo(&mut a, 1940.0, 2.0, 2020.0, -2.0);
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        let first = station_at(&a, 60.0, 0.0);
        let second = station_at(&a, 1500.0, 0.0);
        let third = station_at(&a, 2100.0, 0.0);
        let e = edge_at(&a, 155.0, 0.0);
        assert_eq!(a.add_station_as(3, e, 155.0, 0.0, 80, "Mid".into(), scenes::TEMPLATE_SIDE, 2, 155.0, 0.0), 0, "{}", a.issues());
        let mid = station_at(&a, 155.0, 0.0);
        (a, first, mid, second, third)
    };

    // 1. Running line past Mid with no room takes a stop edit elsewhere and keeps its turn.
    let mut a = api_rich();
    assert_eq!(route(&mut a, (0.0, 0.0), (2400.0, 0.0), 2), 0, "{}", a.issues());
    for (x, name) in [(60.0, "First"), (1500.0, "Second"), (2100.0, "Third")] {
        let e = edge_at(&a, x, 0.0);
        assert_eq!(a.add_station_as(3, e, x, 0.0, 80, name.into(), scenes::TEMPLATE_SIDE, 2, x, 0.0), 0, "{}", a.issues());
    }
    draw_xo(&mut a, 380.0, -2.0, 460.0, 2.0);
    draw_xo(&mut a, 1340.0, 2.0, 1420.0, -2.0);
    draw_xo(&mut a, 1940.0, 2.0, 2020.0, -2.0);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let first = station_at(&a, 60.0, 0.0);
    let second = station_at(&a, 1500.0, 0.0);
    let third = station_at(&a, 2100.0, 0.0);
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &[first, second], 4, 2, 1, 4, 0xff0000, "Run".into()), 0, "{}", a.issues());
    assert!(a.w.svc.lines[l as usize].running);
    let e = edge_at(&a, 155.0, 0.0);
    assert_eq!(a.add_station_as(3, e, 155.0, 0.0, 80, "Mid".into(), scenes::TEMPLATE_SIDE, 2, 155.0, 0.0), 0, "{}", a.issues());
    assert!(a.w.svc.lines[l as usize].running, "keeps running after placing Mid");
    assert_eq!(a.set_line_with_trains(l, &[first, second, third], 4, 2, 1, 4, 0xff0000, "Run".into()), 0, "{}", a.issues());
    assert!(a.w.svc.lines[l as usize].running && !a.w.net.line_broken[l as usize], "running line keeps its turn on stop edit elsewhere");

    // 2. New line passing Mid with no room goes through and stops at Construct.
    let (mut a, first, _mid, second, _) = setup();
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &[first, second], 4, 2, 1, 4, 0x00ff00, "Pass".into()), 0, "{}", a.issues());
    assert!(!a.w.net.line_broken[l as usize], "passing line goes through before Construct");
    let xos_before = a.w.net.line_crossovers(l);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert!(
        a.w.net.line_broken[l as usize],
        "passing line stops at Construct when still no turn (xos_before={xos_before:?}, spots={:?}, xos_after={:?})",
        xos_before.iter().map(|&x| (x, a.crossover_spot(x))).collect::<Vec<_>>(),
        a.w.net.line_crossovers(l),
    );

    // 3. New line stopping at Mid and going on with no room is saved but does not run, as on master (T-7198).
    let (mut a, first, mid, second, _) = setup();
    let xos_before = live(&a);
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &[first, mid, second], 4, 2, 1, 4, 0x0000ff, "Stop".into()), 0, "{}", a.issues());
    assert_eq!(a.w.net.line_stops(l), &[first, mid, second], "the three stops are kept");
    assert!(a.w.net.line_broken[l as usize], "line is broken with no room for a crossover");
    assert!(a.w.net.line_path(l).is_empty(), "broken line has an empty path");
    assert_eq!(live(&a), xos_before, "no new crossover laid");
}

/// Finding 3: a running Terminal line with built scissors some way out keeps end_places == 2,
/// no crossover missing (`EndTurn::why`), and unchanged runs when an unbuilt station is placed between them
/// (both with room for a laid-ahead crossover and without).
fn t7319_terminal_keeps_second_platform_with_blueprint_station() {
    use crate::track::wasm::test_util::{api_rich, draw_xo, scenes};
    for (tag, mid_x) in [("with room", 400.0), ("without room", 200.0)] {
        let mut a = api_rich();
        assert_eq!(route(&mut a, (0.0, 0.0), (2000.0, 0.0), 2), 0, "{tag}: {}", a.issues());
        for (x, name) in [(80.0, "Term"), (1600.0, "Far")] {
            let e = edge_at(&a, x, 0.0);
            assert_eq!(a.add_station_as(3, e, x, 0.0, 80, name.into(), scenes::TEMPLATE_SIDE, 2, x, 0.0), 0, "{tag}: {}", a.issues());
        }
        draw_xo(&mut a, 460.0, -2.0, 520.0, 2.0);
        draw_xo(&mut a, 530.0, 2.0, 590.0, -2.0);
        draw_xo(&mut a, 1420.0, 2.0, 1500.0, -2.0);
        assert_eq!(a.construct_all(), 0, "{tag}: {}", a.issues());
        let term = station_at(&a, 80.0, 0.0);
        let far = station_at(&a, 1600.0, 0.0);
        let mut sd = a.w.net.station_data(term).unwrap();
        sd.upgrades |= crate::track::upgrades::TERMINAL;
        assert_eq!(a.run(Op::Station { node: term, data: Some(sd) }), 0, "{tag}: {}", a.issues());
        let l = a.new_line_id();
        assert_eq!(a.set_line_with_trains(l, &[far, term], 4, 2, 1, 4, 0xff0000, "T".into()), 0, "{tag}: {}", a.issues());
        crate::track::wasm::test_util::light_all_ends(&mut a);
        let ep0 = a.w.svc.lines[l as usize].end_places(&a.w.net, l as usize);
        assert_eq!(ep0[0], 2, "{tag}: baseline Terminal end_places == 2");
        assert_eq!(a.w.svc.lines[l as usize].ends[0].why, None, "{tag}: baseline has no crossover missing");
        let rt0 = a.w.svc.lines[l as usize].round_trip[0];
        let e = edge_at(&a, mid_x, 0.0);
        assert_eq!(a.add_station_as(3, e, mid_x, 0.0, 80, "Mid".into(), scenes::TEMPLATE_SIDE, 2, mid_x, 0.0), 0, "{tag}: {}", a.issues());
        assert_eq!(a.w.svc.lines[l as usize].end_places(&a.w.net, l as usize), ep0, "{tag}: end_places stays 2");
        assert_eq!(a.w.svc.lines[l as usize].ends[0].why, None, "{tag}: still none missing");
        assert!((a.w.svc.lines[l as usize].round_trip[0] - rt0).abs() < 1e-6, "{tag}: round trip unchanged");
    }
}

/// Finding 4: with a waited crossover in the save, deleting unrelated track and its preview do no route search.
fn t7319_ordinary_delete_skips_route_search_with_waited_crossover() {
    use crate::track::scans::{take, Scan};
    use crate::track::wasm::test_util::scenes;
    let (mut a, _, _, mid_xo) = stub_turned_fixture(3, 1043.0, 143.0, 40);
    let e = edge_at(&a, 558.0, 0.0);
    assert_eq!(a.add_station_as(3, e, 558.0, 0.0, 40, "Mid".into(), scenes::TEMPLATE_ISLAND, 2, 558.0, 0.0), 0, "{}", a.issues());
    assert!(live(&a).iter().any(|&xo| xo != mid_xo && a.w.net.is_blueprint_turnback(xo)), "waited crossover present");
    assert_eq!(route(&mut a, (0.0, 500.0), (500.0, 500.0), 2), 0, "{}", a.issues());
    let unrelated = edge_at(&a, 250.0, 500.0);
    let _ = take();
    let _ = a.removal_report(&[unrelated], &[0], &[], &[], 0);
    assert_eq!(take()[Scan::RouteCycle as usize], 0, "delete preview of unrelated track must do no route search");
    assert_eq!(a.delete_parts(&[unrelated], &[], &[]), 0, "{}", a.issues());
    assert_eq!(take()[Scan::RouteCycle as usize], 0, "deleting unrelated track must do no route search");
}

/// Finding 5: Mid placed where nothing fits, moved to where a crossover fits:
/// one blueprint crossover is laid, one undo takes back both, and the line runs after Construct all.
fn t7319_moving_blueprint_station_lays_and_undoes_crossover() {
    use crate::track::params::{S_LEAST_V, TRACK_PITCH_M};
    use crate::track::wasm::test_util::scenes;
    let bp_xos = |a: &TrackApi, mid_xo: u32| -> Vec<u32> {
        live(a).into_iter().filter(|&xo| xo != mid_xo && a.w.net.is_blueprint_turnback(xo)).collect()
    };
    let least = geom::s_len(TRACK_PITCH_M, S_LEAST_V);
    let (mut a, l, _, mid_xo) = stub_turned_fixture(3, 940.0, 40.0, 40);
    // Place Mid too close to First (at 40 m with no room behind it) so no crossover fits.
    let tight_x = 40.0 + 40.0 + least * 0.5;
    let e = edge_at(&a, tight_x, 0.0);
    assert_eq!(a.add_station_as(3, e, tight_x, 0.0, 40, "Mid".into(), scenes::TEMPLATE_ISLAND, 2, tight_x, 0.0), 0, "{}", a.issues());
    let mid = station_at(&a, tight_x, 0.0);
    assert!(bp_xos(&a, mid_xo).is_empty(), "no crossover fits at {tight_x} m");
    assert!(a.w.svc.lines[l as usize].running);
    // Slide Mid to 500 m where a crossover fits.
    assert_eq!(a.move_node(mid, 500.0, 0.0), 0, "{}", a.issues());
    assert_eq!(bp_xos(&a, mid_xo).len(), 1, "moving Mid lays one blueprint crossover");
    assert!(a.w.svc.lines[l as usize].running);
    // One undo takes back both the move and the crossover.
    assert_eq!(a.undo(), 0, "undo move");
    assert!(bp_xos(&a, mid_xo).is_empty(), "one undo removes the crossover too");
    assert!((a.w.net.node_x[mid as usize] - tight_x).abs() < 1.0, "Mid back at {tight_x} m");
    // Redo brings both back, and Construct all keeps the line running on the crossover.
    assert_eq!(a.redo(), 0, "redo move");
    let xo = bp_xos(&a, mid_xo)[0];
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert!(a.w.svc.lines[l as usize].running && a.w.net.line_crossovers(l).contains(&xo), "line runs on crossover after Construct all");
}

/// A planned line on a `past` stub turn past a blueprint station moves onto a player-drawn crossover as soon as one
/// exists, and keeps running on it after Construct.
fn t7319_drawn_crossover_moves_planned_line_off_past_turn() {
    use crate::track::wasm::test_util::{api_rich, auto_off, draw_xo, scenes};
    let mut a = api_rich();
    assert_eq!(route(&mut a, (0.0, 0.0), (2000.0, 0.0), 2), 0, "{}", a.issues());
    let e_first = edge_at(&a, 200.0, 0.0);
    assert_eq!(a.add_station_as(3, e_first, 200.0, 0.0, 80, "First".into(), scenes::TEMPLATE_SIDE, 2, 200.0, 0.0), 0, "{}", a.issues());
    // Built crossover past Mid (640..720), and built crossover near Second.
    draw_xo(&mut a, 640.0, -2.0, 720.0, 2.0);
    draw_xo(&mut a, 1420.0, 2.0, 1500.0, -2.0);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let first = station_at(&a, 200.0, 0.0);
    // Unbuilt Mid between First and the built crossover at 640..720, and unbuilt Second so line `l` is planned.
    for (x, name) in [(500.0, "Mid"), (1600.0, "Second")] {
        let e = edge_at(&a, x, 0.0);
        assert_eq!(a.add_station_as(3, e, x, 0.0, 80, name.into(), scenes::TEMPLATE_SIDE, 2, x, 0.0), 0, "{}", a.issues());
    }
    let second = station_at(&a, 1600.0, 0.0);
    // With auto-crossovers off, a new planned line First->Second uses the `past` turn past Mid.
    auto_off(&mut a);
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &[first, second], 4, 2, 1, 4, 0x0088ff, "Plan".into()), 0, "{}", a.issues());
    assert!(!a.w.net.line_constructed(l), "line must be planned before Construct");
    assert!(!a.w.net.line_broken[l as usize], "planned line routes via past turn");
    // Player draws a manual crossover between First and Mid.
    let drawn = draw_xo(&mut a, 320.0, -2.0, 400.0, 2.0);
    assert!(
        a.w.net.line_crossovers(l).contains(&drawn),
        "planned line must move off past turn onto drawn crossover {drawn}, got {:?}",
        a.w.net.line_crossovers(l),
    );
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert!(a.w.svc.lines[l as usize].running && !a.w.net.line_broken[l as usize], "line runs on drawn crossover after Construct");
    assert!(a.w.net.line_crossovers(l).contains(&drawn));
}

/// Review 2 item 1: a planned line already passing the spot where Mid is placed moves onto the crossover laid for it
/// at once, so leaving Edit stops keeps it and Construct all keeps the line running on it.
fn t7319_planned_line_moves_onto_crossover_when_mid_placed() {
    use crate::track::wasm::test_util::{api_rich, draw_xo, scenes};
    let mut a = api_rich();
    assert_eq!(route(&mut a, (0.0, 0.0), (2000.0, 0.0), 2), 0, "{}", a.issues());
    let e_first = edge_at(&a, 200.0, 0.0);
    assert_eq!(a.add_station_as(3, e_first, 200.0, 0.0, 80, "First".into(), scenes::TEMPLATE_SIDE, 2, 200.0, 0.0), 0, "{}", a.issues());
    draw_xo(&mut a, 640.0, -2.0, 720.0, 2.0);
    draw_xo(&mut a, 1420.0, 2.0, 1500.0, -2.0);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let first = station_at(&a, 200.0, 0.0);
    // Second is still blueprint so line `l` is planned.
    let e_second = edge_at(&a, 1600.0, 0.0);
    assert_eq!(a.add_station_as(3, e_second, 1600.0, 0.0, 80, "Second".into(), scenes::TEMPLATE_SIDE, 2, 1600.0, 0.0), 0, "{}", a.issues());
    let second = station_at(&a, 1600.0, 0.0);
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &[first, second], 4, 2, 1, 4, 0x0088ff, "Plan".into()), 0, "{}", a.issues());
    assert!(!a.w.net.line_constructed(l), "line must be planned");
    let before = live(&a);
    // Place Mid between First and the built crossover at 640..720.
    let e_mid = edge_at(&a, 460.0, 0.0);
    assert_eq!(a.add_station_as(3, e_mid, 460.0, 0.0, 80, "Mid".into(), scenes::TEMPLATE_SIDE, 2, 460.0, 0.0), 0, "{}", a.issues());
    let laid: Vec<u32> = live(&a).into_iter().filter(|&xo| !before.contains(&xo) && a.w.net.is_blueprint_turnback(xo)).collect();
    assert_eq!(laid.len(), 1, "one blueprint crossover laid for planned line");
    let xo = laid[0];
    assert!(a.w.net.line_crossovers(l).contains(&xo), "planned line must move onto laid crossover {xo} at once, got {:?}", a.w.net.line_crossovers(l));
    a.finalize_line_crossovers(l);
    assert!(a.w.net.line_crossovers(l).contains(&xo), "leaving Edit stops keeps the crossover");
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert!(a.w.svc.lines[l as usize].running && !a.w.net.line_broken[l as usize], "line runs after Construct all");
    assert!(a.w.net.line_crossovers(l).contains(&xo));
}

/// Review 2 item 2: a running Terminal line with one built crossover gets a blueprint second scissors leg on a stop
/// edit; crossover_users, droppable, line_parts, and finalize_line_crossovers all count it as used and build it.
fn t7319_terminal_blueprint_second_scissors_leg_kept_and_finalized() {
    use crate::track::upgrades::TERMINAL;
    use crate::track::wasm::test_util::{api_rich, auto_off, draw_xo, scenes};
    let mut a = api_rich();
    assert_eq!(route(&mut a, (0.0, 0.0), (2000.0, 0.0), 2), 0, "{}", a.issues());
    for (x, name) in [(200.0, "Term"), (1000.0, "Mid2"), (1600.0, "Far")] {
        let e = edge_at(&a, x, 0.0);
        assert_eq!(a.add_station_as(3, e, x, 0.0, 80, name.into(), scenes::TEMPLATE_SIDE, 2, x, 0.0), 0, "{}", a.issues());
    }
    draw_xo(&mut a, 280.0, -2.0, 360.0, 2.0);
    draw_xo(&mut a, 820.0, 2.0, 900.0, -2.0);
    draw_xo(&mut a, 1420.0, 2.0, 1500.0, -2.0);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let term = station_at(&a, 200.0, 0.0);
    let mid2 = station_at(&a, 1000.0, 0.0);
    let far = station_at(&a, 1600.0, 0.0);
    let mut td = a.w.net.station_data(term).unwrap();
    td.upgrades |= TERMINAL;
    assert_eq!(a.commit(Op::Station { node: term, data: Some(td) }, EditMode::free(false)), 0, "{}", a.issues());
    // Create running line with auto crossovers off so only the one built leg at Term exists.
    auto_off(&mut a);
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &[term, mid2], 4, 2, 1, 4, 0xff4400, "T".into()), 0, "{}", a.issues());
    assert!(a.w.net.line_constructed(l) && a.w.svc.lines[l as usize].running);
    // Turn auto crossovers on, edit stops and click Term's second platform: lays the second scissors leg there as a
    // blueprint crossover.
    a.set_auto_crossovers(true);
    a.w.net.auto_turnbacks = true;
    let before = live(&a);
    assert_eq!(a.set_line_with_trains(l, &[term, mid2, far], 4, 2, 1, 4, 0xff4400, "T".into()), 0, "{}", a.issues());
    crate::track::wasm::test_util::light_all_ends(&mut a);
    let bp_legs: Vec<u32> = live(&a).into_iter().filter(|&xo| !before.contains(&xo) && a.w.net.is_blueprint_turnback(xo)).collect();
    assert_eq!(bp_legs.len(), 1, "one blueprint second scissors leg laid");
    let leg2 = bp_legs[0];
    assert!(a.w.net.line_constructed(l), "running line stays constructed while second leg is blueprint");
    assert!(a.w.net.line_crossovers(l).contains(&leg2), "line_crossovers must include blueprint second leg");
    let drop_ids: Vec<u32> = a.droppable_crossovers(l).chunks_exact(3).map(|c| c[0] as u32).collect();
    assert!(drop_ids.contains(&leg2), "droppable_crossovers must list blueprint second leg: {drop_ids:?}");
    let fin = a.finalize_line_crossovers(l);
    assert!(fin[0] >= 1.0 && a.w.net.edge_built[leg2 as usize], "finalize_line_crossovers must build blueprint second leg (fin={fin:?})");
}

/// Review 2 item 3: constructing a blueprint station alone (or a line stopping at it) also constructs and quotes the
/// blueprint crossovers that running lines over that station are waiting for, so the running line never stops.
fn t7319_construct_station_alone_builds_waited_crossover() {
    use crate::track::wasm::test_util::{api_rich, draw_xo, scenes};
    let setup = || -> (TrackApi, u32, u32, u32, u32) {
        let mut a = api_rich();
        assert_eq!(route(&mut a, (0.0, 0.0), (2000.0, 0.0), 2), 0, "{}", a.issues());
        for (x, name) in [(200.0, "First"), (1600.0, "Second")] {
            let e = edge_at(&a, x, 0.0);
            assert_eq!(a.add_station_as(3, e, x, 0.0, 80, name.into(), scenes::TEMPLATE_SIDE, 2, x, 0.0), 0, "{}", a.issues());
        }
        draw_xo(&mut a, 640.0, -2.0, 720.0, 2.0);
        draw_xo(&mut a, 1420.0, 2.0, 1500.0, -2.0);
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        let first = station_at(&a, 200.0, 0.0);
        let second = station_at(&a, 1600.0, 0.0);
        let l = a.new_line_id();
        assert_eq!(a.set_line_with_trains(l, &[first, second], 4, 2, 1, 4, 0xff0000, "Run".into()), 0, "{}", a.issues());
        assert!(a.w.svc.lines[l as usize].running);
        let before = live(&a);
        let e_mid = edge_at(&a, 460.0, 0.0);
        assert_eq!(a.add_station_as(3, e_mid, 460.0, 0.0, 80, "Mid".into(), scenes::TEMPLATE_SIDE, 2, 460.0, 0.0), 0, "{}", a.issues());
        let mid = station_at(&a, 460.0, 0.0);
        let waited: Vec<u32> = live(&a).into_iter().filter(|&xo| !before.contains(&xo) && a.w.net.is_blueprint_turnback(xo)).collect();
        assert_eq!(waited.len(), 1, "one waited crossover");
        (a, l, mid, second, waited[0])
    };

    // Case A: construct Mid alone — quote includes waited crossover, act builds both, running line keeps running.
    let (mut a, l, mid, _second, xo) = setup();
    let xo_cost = a.w.net.edge_cost[xo as usize];
    assert!(xo_cost > 0.0);
    let quote = a.construct_cost(&[], &[mid]).unwrap();
    let cash0 = a.cash();
    assert_eq!(a.construct(&[], &[mid]), 0, "{}", a.issues());
    let spent = cash0 - a.cash();
    assert!((quote - spent).abs() < 1e-4, "quote ({quote}) must match actual Construct spend ({spent})");
    assert!(quote > xo_cost, "quote ({quote}) must include waited crossover cost ({xo_cost})");
    assert!(a.w.net.station_built(mid) && a.w.net.edge_built[xo as usize], "station and waited crossover both built");
    assert_eq!(a.construct_cost(&[], &[mid]), None);
    assert!(a.w.svc.lines[l as usize].running && !a.w.net.line_broken[l as usize], "running line never stops");
    assert!(a.w.net.line_crossovers(l).contains(&xo));

    // Case B: construct another line stopping at Mid — also builds the waited crossover so `l` stays running.
    let (mut a, l, mid, second, xo) = setup();
    let other = a.new_line_id();
    assert_eq!(a.set_line_with_trains(other, &[mid, second], 4, 2, 1, 4, 0x00aa00, "Other".into()), 0, "{}", a.issues());
    assert_eq!(a.construct_line(other), 0, "{}", a.issues());
    assert!(a.w.net.station_built(mid) && a.w.net.edge_built[xo as usize], "construct_line builds Mid and waited crossover");
    assert!(a.w.svc.lines[l as usize].running && !a.w.net.line_broken[l as usize], "running line never stops");
    assert!(a.w.net.line_crossovers(l).contains(&xo));
}

/// Review 3 item 1: with two planned lines passing Mid, both move onto the crossover laid when Mid is placed;
/// deleting the first keeps the crossover for the second, and Construct all keeps the second running.
fn t7319_two_planned_lines_both_move_onto_crossover_when_mid_placed() {
    use crate::track::wasm::test_util::{api_rich, draw_xo, scenes};
    let mut a = api_rich();
    assert_eq!(route(&mut a, (0.0, 0.0), (2000.0, 0.0), 2), 0, "{}", a.issues());
    let e_first = edge_at(&a, 200.0, 0.0);
    assert_eq!(a.add_station_as(3, e_first, 200.0, 0.0, 80, "First".into(), scenes::TEMPLATE_SIDE, 2, 200.0, 0.0), 0, "{}", a.issues());
    draw_xo(&mut a, 640.0, -2.0, 720.0, 2.0);
    draw_xo(&mut a, 1420.0, 2.0, 1500.0, -2.0);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let first = station_at(&a, 200.0, 0.0);
    let e_second = edge_at(&a, 1600.0, 0.0);
    assert_eq!(a.add_station_as(3, e_second, 1600.0, 0.0, 80, "Second".into(), scenes::TEMPLATE_SIDE, 2, 1600.0, 0.0), 0, "{}", a.issues());
    let second = station_at(&a, 1600.0, 0.0);
    let l1 = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l1, &[first, second], 4, 2, 1, 4, 0x0088ff, "P1".into()), 0, "{}", a.issues());
    let l2 = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l2, &[first, second], 4, 2, 1, 4, 0x00cc44, "P2".into()), 0, "{}", a.issues());
    assert!(!a.w.net.line_constructed(l1) && !a.w.net.line_constructed(l2));
    let before = live(&a);
    let e_mid = edge_at(&a, 460.0, 0.0);
    assert_eq!(a.add_station_as(3, e_mid, 460.0, 0.0, 80, "Mid".into(), scenes::TEMPLATE_SIDE, 2, 460.0, 0.0), 0, "{}", a.issues());
    let laid: Vec<u32> = live(&a).into_iter().filter(|&xo| !before.contains(&xo) && a.w.net.is_blueprint_turnback(xo)).collect();
    assert_eq!(laid.len(), 1, "one blueprint crossover laid");
    let xo = laid[0];
    assert!(a.w.net.line_crossovers(l1).contains(&xo), "first planned line uses {xo}");
    assert!(a.w.net.line_crossovers(l2).contains(&xo), "second planned line must also move onto {xo}: {:?}", a.w.net.line_crossovers(l2));
    assert_eq!(a.remove_line(l1), 0, "{}", a.issues());
    assert!(a.w.net.edge_ok(xo), "deleting first line must keep crossover {xo} for second line");
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert!(a.w.svc.lines[l2 as usize].running && !a.w.net.line_broken[l2 as usize], "second line runs after Construct all");
    assert!(a.w.net.line_crossovers(l2).contains(&xo));
}

/// Review 3 item 2: a running Terminal line with both scissors legs built further out; placing Mid lays nearer
/// blueprint legs, finalize_line_crossovers does not build/charge them while Mid is blueprint, and deleting Mid
/// removes them.
fn t7319_terminal_mid_placed_and_deleted_drops_waited_legs() {
    use crate::track::upgrades::TERMINAL;
    use crate::track::wasm::test_util::{api_rich, draw_xo, scenes};
    let mut a = api_rich();
    assert_eq!(route(&mut a, (0.0, 0.0), (2000.0, 0.0), 2), 0, "{}", a.issues());
    for (x, name) in [(80.0, "Term"), (1600.0, "Far")] {
        let e = edge_at(&a, x, 0.0);
        assert_eq!(a.add_station_as(3, e, x, 0.0, 80, name.into(), scenes::TEMPLATE_SIDE, 2, x, 0.0), 0, "{}", a.issues());
    }
    // Both scissors legs built within Term's throat at 460..520 and 530..590, plus Far's crossover.
    draw_xo(&mut a, 460.0, -2.0, 520.0, 2.0);
    draw_xo(&mut a, 530.0, 2.0, 590.0, -2.0);
    draw_xo(&mut a, 1420.0, 2.0, 1500.0, -2.0);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let term = station_at(&a, 80.0, 0.0);
    let far = station_at(&a, 1600.0, 0.0);
    let mut td = a.w.net.station_data(term).unwrap();
    td.upgrades |= TERMINAL;
    assert_eq!(a.commit(Op::Station { node: term, data: Some(td) }, EditMode::free(false)), 0, "{}", a.issues());
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &[far, term], 4, 2, 1, 4, 0xff0000, "T".into()), 0, "{}", a.issues());
    crate::track::wasm::test_util::light_all_ends(&mut a);
    assert!(a.w.svc.lines[l as usize].running);
    let before = live(&a);
    let e_mid = edge_at(&a, 400.0, 0.0);
    assert_eq!(a.add_station_as(3, e_mid, 400.0, 0.0, 80, "Mid".into(), scenes::TEMPLATE_SIDE, 2, 400.0, 0.0), 0, "{}", a.issues());
    let mid = station_at(&a, 400.0, 0.0);
    let waited: Vec<u32> = live(&a).into_iter().filter(|&xo| !before.contains(&xo) && a.w.net.is_blueprint_turnback(xo)).collect();
    assert!(!waited.is_empty(), "waited blueprint scissors legs laid between Term and Mid");
    // Leaving Edit stops on the running line must neither build nor delete the waited legs while Mid is blueprint.
    let fin = a.finalize_line_crossovers(l);
    assert_eq!(fin[0], 0.0, "must not build waited legs while Mid is blueprint (fin={fin:?})");
    assert!(waited.iter().all(|&xo| a.w.net.edge_ok(xo) && !a.w.net.edge_built[xo as usize]));
    // Deleting Mid removes all waited legs.
    assert_eq!(a.remove_station(mid), 0, "{}", a.issues());
    let still: Vec<u32> = waited.into_iter().filter(|&xo| a.w.net.edge_ok(xo)).collect();
    assert!(still.is_empty(), "deleting Mid must drop waited Terminal legs, remaining: {still:?}");
    assert!(a.w.svc.lines[l as usize].running && !a.w.net.line_broken[l as usize]);
}

/// Review 4 item 1: with blueprint stations near both ends of a running line, deleting one drops only its crossover
/// and keeps the other; constructing the first alone builds only its own crossover.
fn t7319_both_ends_waited_crossovers_independent() {
    use crate::track::wasm::test_util::{api_rich, draw_xo, scenes};
    let setup = || -> (TrackApi, u32, u32, u32, u32, u32) {
        let mut a = api_rich();
        assert_eq!(route(&mut a, (0.0, 0.0), (2000.0, 0.0), 2), 0, "{}", a.issues());
        for (x, name) in [(200.0, "First"), (1600.0, "Second")] {
            let e = edge_at(&a, x, 0.0);
            assert_eq!(a.add_station_as(3, e, x, 0.0, 80, name.into(), scenes::TEMPLATE_SIDE, 2, x, 0.0), 0, "{}", a.issues());
        }
        draw_xo(&mut a, 640.0, -2.0, 720.0, 2.0);
        draw_xo(&mut a, 1100.0, 2.0, 1180.0, -2.0);
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        let first = station_at(&a, 200.0, 0.0);
        let second = station_at(&a, 1600.0, 0.0);
        let l = a.new_line_id();
        assert_eq!(a.set_line_with_trains(l, &[first, second], 4, 2, 1, 4, 0xff0000, "Run".into()), 0, "{}", a.issues());
        assert!(a.w.svc.lines[l as usize].running);
        let before1 = live(&a);
        let e1 = edge_at(&a, 460.0, 0.0);
        assert_eq!(a.add_station_as(3, e1, 460.0, 0.0, 80, "Mid1".into(), scenes::TEMPLATE_SIDE, 2, 460.0, 0.0), 0, "{}", a.issues());
        let mid1 = station_at(&a, 460.0, 0.0);
        let xo_a: Vec<u32> = live(&a).into_iter().filter(|&xo| !before1.contains(&xo) && a.w.net.is_blueprint_turnback(xo)).collect();
        assert_eq!(xo_a.len(), 1, "one waited crossover near First");
        let before2 = live(&a);
        let e2 = edge_at(&a, 1340.0, 0.0);
        assert_eq!(a.add_station_as(3, e2, 1340.0, 0.0, 80, "Mid2".into(), scenes::TEMPLATE_SIDE, 2, 1340.0, 0.0), 0, "{}", a.issues());
        let mid2 = station_at(&a, 1340.0, 0.0);
        let xo_b: Vec<u32> = live(&a).into_iter().filter(|&xo| !before2.contains(&xo) && a.w.net.is_blueprint_turnback(xo)).collect();
        assert_eq!(xo_b.len(), 1, "one waited crossover near Second");
        (a, l, mid1, mid2, xo_a[0], xo_b[0])
    };

    // Deleting Mid2 drops xo_b and keeps xo_a.
    let (mut a, l, _mid1, mid2, xo_a, xo_b) = setup();
    assert_eq!(a.remove_station(mid2), 0, "{}", a.issues());
    assert!(!a.w.net.edge_ok(xo_b), "deleting Mid2 must remove xo_b ({xo_b})");
    assert!(a.w.net.edge_ok(xo_a) && !a.w.net.edge_built[xo_a as usize], "xo_a must stay waiting for Mid1");
    assert!(a.w.svc.lines[l as usize].running && !a.w.net.line_broken[l as usize]);

    // Constructing Mid1 alone builds Mid1 and xo_a only, leaving Mid2 and xo_b in blueprint.
    let (mut a, l, mid1, mid2, xo_a, xo_b) = setup();
    assert_eq!(a.construct(&[], &[mid1]), 0, "{}", a.issues());
    assert!(a.w.net.station_built(mid1) && a.w.net.edge_built[xo_a as usize], "Mid1 and xo_a built");
    assert!(!a.w.net.station_built(mid2) && !a.w.net.edge_built[xo_b as usize], "Mid2 and xo_b stay blueprint");
    assert!(a.w.svc.lines[l as usize].running && !a.w.net.line_broken[l as usize]);
}

/// Review 4 item 2: Construct all brings the waiting crossover along even when its blueprint row is switched off,
/// in both quote and act, so the running line never stops.
fn t7319_construct_all_builds_waited_crossover_even_when_switched_off() {
    use crate::track::wasm::test_util::{api_rich, draw_xo, scenes};
    let mut a = api_rich();
    assert_eq!(route(&mut a, (0.0, 0.0), (2000.0, 0.0), 2), 0, "{}", a.issues());
    for (x, name) in [(200.0, "First"), (1600.0, "Second")] {
        let e = edge_at(&a, x, 0.0);
        assert_eq!(a.add_station_as(3, e, x, 0.0, 80, name.into(), scenes::TEMPLATE_SIDE, 2, x, 0.0), 0, "{}", a.issues());
    }
    draw_xo(&mut a, 640.0, -2.0, 720.0, 2.0);
    draw_xo(&mut a, 1420.0, 2.0, 1500.0, -2.0);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let first = station_at(&a, 200.0, 0.0);
    let second = station_at(&a, 1600.0, 0.0);
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &[first, second], 4, 2, 1, 4, 0xff0000, "Run".into()), 0, "{}", a.issues());
    let before = live(&a);
    let e_mid = edge_at(&a, 460.0, 0.0);
    assert_eq!(a.add_station_as(3, e_mid, 460.0, 0.0, 80, "Mid".into(), scenes::TEMPLATE_SIDE, 2, 460.0, 0.0), 0, "{}", a.issues());
    let mid = station_at(&a, 460.0, 0.0);
    let waited: Vec<u32> = live(&a).into_iter().filter(|&xo| !before.contains(&xo) && a.w.net.is_blueprint_turnback(xo)).collect();
    assert_eq!(waited.len(), 1);
    let xo = waited[0];
    assert_eq!(a.set_blueprint_off(&[xo], &[], true), 0, "{}", a.issues());
    assert!(a.w.net.edge_off[xo as usize], "crossover row switched off");
    let quote: f64 = a.blueprint_cost_items().chunks_exact(7).map(|r| r[6]).sum();
    let cash0 = a.cash();
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let spent = cash0 - a.cash();
    assert!((quote - spent).abs() < 1e-4, "Construct all quote ({quote}) must match actual spend ({spent})");
    assert!(a.w.net.station_built(mid) && a.w.net.edge_built[xo as usize], "Construct all builds Mid and waited crossover even when switched off");
    assert!(a.w.svc.lines[l as usize].running && !a.w.net.line_broken[l as usize], "running line never stops");
    assert!(a.w.net.line_crossovers(l).contains(&xo));
}

/// Construct all with a move switched off: a waited crossover that would bring the move waits with it, and the line too.
/// One that would not, at an end of the moved piece that stays, is built, also where Construct takes the station alone.
fn t7546_construct_all_leaves_a_crossover_on_a_switched_off_move() {
    use crate::track::wasm::test_util::{api_rich, draw_xo, scenes};
    for (drawn, alone) in [(true, false), (false, false), (false, true)] {
        let mut a = api_rich();
        assert_eq!(route(&mut a, (0.0, 0.0), (2000.0, 0.0), 2), 0, "{}", a.issues());
        for (x, name) in [(200.0, "First"), (1600.0, "Second")] {
            let e = edge_at(&a, x, 0.0);
            assert_eq!(a.add_station_as(3, e, x, 0.0, 80, name.into(), scenes::TEMPLATE_SIDE, 2, x, 0.0), 0, "{}", a.issues());
        }
        draw_xo(&mut a, 640.0, -2.0, 720.0, 2.0);
        draw_xo(&mut a, 1420.0, 2.0, 1500.0, -2.0);
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        let (first, second) = (station_at(&a, 200.0, 0.0), station_at(&a, 1600.0, 0.0));
        let l = a.new_line_id();
        assert_eq!(a.set_line_with_trains(l, &[first, second], 4, 2, 1, 4, 0xff0000, "Run".into()), 0, "{}", a.issues());
        let before = live(&a);
        let e = edge_at(&a, 460.0, 0.0);
        assert_eq!(a.add_station_as(3, e, 460.0, 0.0, 80, "Mid".into(), scenes::TEMPLATE_SIDE, 2, 460.0, 0.0), 0, "{}", a.issues());
        let mid = station_at(&a, 460.0, 0.0);
        let waited = |a: &TrackApi| live(a).into_iter().filter(|&x| !before.contains(&x) && !a.w.net.edge_built[x as usize]).collect::<Vec<u32>>();
        if drawn {
            // (one drawn before Mid is placed cuts the track once the line needs it)
            for x in waited(&a) {
                assert_eq!(a.delete_edge(x), 0, "{}", a.issues());
            }
            let piece = edge_at(&a, 330.0, 0.0);
            let end = |w| a.w.net.node_x[a.w.net.end_node(piece, w) as usize];
            let x = end(0).min(end(1)) + crate::track::net::CUT_ROOM;
            a.set_route_join(&[x, -2.0, 370.0, 2.0]);
            let e = piece as f64;
            assert_eq!(a.add_route(&[2.0, e, x, -2.0, 0.0, 2.0, e, 370.0, 2.0, 0.0], &[], 1, false), 0, "{}", a.issues());
            a.set_route_join(&[]);
        }
        let waited = waited(&a);
        assert_eq!(waited.len(), 1);
        let xo = waited[0];
        let joints = [a.w.net.edge_a[xo as usize], a.w.net.edge_b[xo as usize]].map(|n| a.w.net.blueprint_host(n).is_some());
        assert_eq!(joints, [drawn; 2], "drawn, the crossover joins the piece partway; laid for the line, it cuts it");
        // (alone, the move is on the piece on the crossover's other side: Mid would bring one on its own)
        let from = if alone { 40.0 } else { 380.0 };
        let e = edge_at(&a, from, 0.0);
        assert!(!alone || a.w.net.anchor_of(mid).unwrap().0 != e);
        assert_eq!(a.set_edge_pis(e, &[from, 0.0, 0.0, from + 15.0, 0.4, 0.0, from + 30.0, 0.0, 0.0]), 0, "{}", a.issues());
        let root = a.w.net.move_plan.groups(&a.w.net)[0].root;
        assert_eq!(a.set_move_plan_off(root, true), 0, "{}", a.issues());
        let plan = a.w.net.move_plan.clone();
        let quote: f64 = if alone { a.construct_cost(&[], &[mid]).unwrap() } else { a.blueprint_cost_items().chunks_exact(7).map(|r| r[6]).sum() };
        let cash = a.cash();
        assert_eq!(if alone { a.construct(&[], &[mid]) } else { a.construct_all() }, 0, "{}", a.issues());
        assert!((quote - (cash - a.cash())).abs() < 1e-4, "quote {quote}, paid {}", cash - a.cash());
        assert_eq!(a.w.net.move_plan.edges, plan.edges, "the move stays");
        assert!(a.w.net.station_built(mid));
        assert_eq!((a.w.net.edge_built[xo as usize], a.w.svc.lines[l as usize].running), (!drawn, !drawn), "[crossover built, line running]");
    }
}

#[test]
fn t7334_built_route_first_through_construct_and_delete() {
    t7334_construct_keeps_running_line_on_built_route_over_quicker_blueprint_bypass();
    t7334_delete_station_keeps_running_line_on_built_route();
    t7334_shunt_with_unbuilt_second_leg_not_taken();
    t7334_blueprint_platform_not_taken_over_built_platform();
    t7334_only_blueprint_way_left_waits_and_construct_starts();
    for (reload, auto) in [(false, false), (true, false), (false, true)] {
        t7337_running_line_takes_drawn_crossover_when_constructed(reload, auto);
    }
    t7337_running_line_keeps_running_when_its_segment_gains_a_track();
    t7337_construct_quote_counts_the_moved_line();
    t7337_running_terminal_line_takes_drawn_scissors_when_constructed();
    t7380_side_switch_avoids_blueprint_partner_track();
    t7380_side_switch_keeps_running_line_on_built_route();
    t7380_side_switch_waits_where_only_blueprint_is_left();
    t7339_construct_brings_the_crossover_a_drawn_bypass_hides();
    t7339_construct_leaves_a_quicker_drawn_crossover_not_needed();
    t7339_bypass_in_the_same_act_brings_no_crossover();
    t7339_drawn_crossover_to_a_blueprint_platform_is_a_last_choice();
    t7339_moved_crossover_keeps_the_line_off_a_drawn_bypass();
    t7339_lengthened_station_keeps_the_line_off_a_drawn_bypass();
    t7339_lengthened_terminal_builds_its_leg_again_beside_a_drawn_one();
    t7339_two_blueprint_stations_beside_a_built_crossover();
    t7339_construct_away_from_every_turn_searches_nothing();
    t7339_ground_lists_the_waiting_crossover();
    t7339_ground_lists_a_crossover_for_a_line_in_the_same_act();
    t7339_ground_lists_a_crossover_past_another_blueprint_station();
    t7487_crossover_past_a_joint_is_brought();
    t7487_the_other_ends_crossover_stays_blueprint();
    t7487_a_turn_at_a_track_end_is_noticed_past_a_joint();
    t7487_a_terminal_turned_past_gets_both_legs();
    t7339_single_track_bypass_is_no_crossover();
    t7422_load_repair_keeps_running_line_on_built_route();
    t7429_load_without_a_stored_return();
    t7429_load_keeps_the_stops_of_an_end_loop();
    t7429_load_leaves_waiting_lines_waiting();
    super::crossover_tests::t8078_a_line_keeps_its_turn_past_what_is_built_there();
    super::crossover_tests::t8078_construct_at_one_end_leaves_the_other_planned();
    super::crossover_tests::t8078_a_planned_branch_takes_no_turn_once_its_junction_is_real();
}

fn t7429_load(a: &TrackApi) -> TrackApi {
    let bytes = a.save();
    let mut b = crate::track::wasm::test_util::api_rich();
    assert!(b.load(&bytes), "{}", b.issues());
    b
}

/// Load `a` and check that line `l` runs, both ways on constructed track, and that the blueprint is still there.
#[track_caller]
fn t7429_loads_running(a: &TrackApi, l: u32) -> TrackApi {
    let b = t7429_load(a);
    let net = &b.w.net;
    assert!(!net.blueprint_edges().is_empty(), "the blueprint track is still planned");
    let back = net.back_path(l).unwrap_or_default();
    assert!(!net.line_path(l).is_empty() && !back.is_empty(), "both ways are stored");
    assert!(net.line_path(l).iter().chain(&back).all(|&p| net.entry_built(p)), "on built track both ways");
    assert!(!net.line_broken[l as usize] && b.w.svc.lines[l as usize].running, "the line runs once loaded");
    b
}

/// A running line saved with no way back, as some old saves are, beside a quicker blueprint bypass.
fn t7429_load_without_a_stored_return() {
    let (mut a, l, _) = t7380_bypass_scene(true, 80.0);
    assert!(a.w.svc.lines[l as usize].running, "runs on the slower built arc");
    a.allow_invariant_breaks();
    a.w.net.line_back[l as usize] = None;
    t7429_loads_running(&a, l);
}

/// An end loop line saved stopping at Mid on the way out only loads with the stops it was saved with.
fn t7429_load_keeps_the_stops_of_an_end_loop() {
    use crate::track::wasm::test_util::{at_node, ends, node_near, scenes::piece_near};
    let (s, l) = crate::track::wasm::balloon_tests::end_loop();
    let mut a = s.a;
    let on = |a: &TrackApi, x: f64| [2.0, piece_near(a, x, 0.0) as f64, x, 0.0, 0.0];
    assert_eq!(a.add_route(&ends(on(&a, 2800.0), on(&a, 3400.0)), &[3100.0, 260.0, 0.0, 0.0], 2, false), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let (west, east) = (node_near(&a, 2800.0, 0.0), node_near(&a, 3400.0, 0.0));
    assert_eq!(a.add_route(&ends(at_node(&a, west), at_node(&a, east)), &[3100.0, 80.0, 0.0, 0.0], 2, false), 0, "{}", a.issues());
    assert_eq!(a.delete_edge(piece_near(&a, 3100.0, 0.0)), 0, "{}", a.issues());
    t7337_assert_runs_on_built_track(&mut a, l);

    a.allow_invariant_breaks();
    let mut d = a.w.net.line_data(l).unwrap();
    assert_eq!((d.circuit.runs()[0].len(), d.circuit.runs()[1].len()), (5, 5), "First, Mid, K, Mid, First both ways round");
    d.circuit.update_runs(&a.w.net, |runs| (runs[0].remove(3), runs[1].remove(1)));
    a.w.net.set_line(l, Some(d)).unwrap();
    assert_eq!(a.w.net.line_stops(l).len(), 4, "First, Mid, K, First");
    let b = t7429_loads_running(&a, l);
    assert_eq!(b.w.net.line_stops(l), a.w.net.line_stops(l), "a load adds no stop");
}

/// Lines that wait for Construct when saved keep their planned route through a load, their way back stored or not.
fn t7429_load_leaves_waiting_lines_waiting() {
    let (only_blueprint, l, _) = t7380_bypass_scene(false, 140.0);
    let (mut beside_built, _, _) = t7380_bypass_scene(true, 80.0);
    let k = beside_built.new_line_id();
    let stops = [station_at(&beside_built, 200.0, 0.0), station_at(&beside_built, 1600.0, 0.0)];
    assert_eq!(beside_built.set_line_with_trains(k, &stops, 4, 2, 1, 4, 0xff0000, "Plan".into()), 0, "{}", beside_built.issues());
    beside_built.allow_invariant_breaks();
    beside_built.w.net.line_back[k as usize] = None;
    for (a, l) in [(only_blueprint, l), (beside_built, k)] {
        assert!(a.w.net.line_path(l).iter().any(|&p| !a.w.net.entry_built(p)), "planned on the blueprint bypass");
        let mut b = t7429_load(&a);
        let net = &b.w.net;
        assert!(net.line_path(l).iter().any(|&p| !net.entry_built(p)), "still on the bypass");
        assert!(!net.line_broken[l as usize] && !net.line_constructed(l) && !b.w.svc.lines[l as usize].running, "still waits");
        assert_eq!(b.construct_line(l), 0, "{}", b.issues());
        b.w.rebuild_service();
        assert!(b.w.net.line_constructed(l) && b.w.svc.lines[l as usize].running, "constructing the line starts it");
    }
}

/// A load repair routes the line again with crossovers allowed or not, and either way leaves the quicker bypass alone.
fn t7422_load_repair_keeps_running_line_on_built_route() {
    for crossovers in [true, false] {
        let (mut a, l, bypass) = t7380_bypass_scene(true, 80.0);
        if !crossovers {
            crate::track::wasm::test_util::auto_off(&mut a);
        }
        assert!(a.w.net.line_constructed(l) && a.w.svc.lines[l as usize].running, "runs on the slower built arc");
        a.relay_load_lines(vec![l], Some(crate::track::wasm::crossovers::MidRun::UntilClosed));
        a.w.rebuild_service();
        assert!(bypass.iter().all(|&e| a.w.net.edge_ok(e) && !a.w.net.edge_built[e as usize]), "the bypass stays blueprint");
        assert!(a.w.net.line_constructed(l) && a.w.svc.lines[l as usize].running, "the line keeps running, crossovers {crossovers}");
    }
}

fn t7334_construct_keeps_running_line_on_built_route_over_quicker_blueprint_bypass() {
    use crate::track::net::{CycleInput, View};
    use crate::track::wasm::test_util::{api_rich, at_node, draw_xo, ends, scenes};
    let mut a = api_rich();
    // Reuse the proven 3-piece scene: built straight middle + slower built y=260 arc between n600 and n1200.
    assert_eq!(route(&mut a, (0.0, 0.0), (600.0, 0.0), 2), 0, "{}", a.issues());
    let n600 = a.route_end();
    assert_eq!(a.add_route(&ends(at_node(&a, n600), free(1200.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    let n1200 = a.route_end();
    assert_eq!(a.add_route(&ends(at_node(&a, n1200), free(2000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    assert_eq!(a.add_route(&ends(at_node(&a, n600), at_node(&a, n1200)), &[900.0, 260.0, 0.0, 0.0], 2, false), 0, "{}", a.issues());
    for (x, name) in [(200.0, "First"), (1600.0, "Second")] {
        let e = edge_at(&a, x, 0.0);
        assert_eq!(a.add_station_as(3, e, x, 0.0, 80, name.into(), scenes::TEMPLATE_SIDE, 2, x, 0.0), 0, "{}", a.issues());
    }
    draw_xo(&mut a, 400.0, -2.0, 480.0, 2.0);
    draw_xo(&mut a, 1400.0, 2.0, 1480.0, -2.0);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let first = station_at(&a, 200.0, 0.0);
    let second = station_at(&a, 1600.0, 0.0);
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &[first, second], 4, 2, 1, 4, 0xff0000, "Run".into()), 0, "{}", a.issues());
    assert!(a.w.svc.lines[l as usize].running);
    // Quicker blueprint bypass (y = 80) between n600 and n1200.
    let before = live(&a);
    assert_eq!(a.add_route(&ends(at_node(&a, n600), at_node(&a, n1200)), &[900.0, 80.0, 0.0, 0.0], 2, false), 0, "{}", a.issues());
    let bypass: Vec<u32> = live(&a).into_iter().filter(|&e| !before.contains(&e) && !a.w.net.edge_built[e as usize]).collect();
    assert!(!bypass.is_empty(), "blueprint bypass edges drawn");
    // Delete the built straight middle piece: Quickest would take the y=80 blueprint bypass, AsBuilt keeps built y=260 arc.
    let mid_built = edge_at(&a, 900.0, 0.0);
    assert!(a.w.net.edge_built[mid_built as usize]);
    assert_eq!(a.delete_edge(mid_built), 0, "{}", a.issues());
    a.w.rebuild_service();
    let quickest = CycleInput::line(&a.w.net, l, View::Quickest).and_then(|i| a.w.net.route_cycle(&i.runs())).expect("quickest route");
    assert!(quickest.runs.iter().flatten().any(|&p| bypass.contains(&path_edge(p))), "Quickest would take quicker blueprint bypass");
    assert!(a.w.svc.lines[l as usize].running && !a.w.net.line_broken[l as usize], "running line keeps running");
    assert!(a.w.net.line_constructed(l), "running line path is all built");
    assert!(bypass.iter().all(|&e| !a.w.net.edge_built[e as usize]), "blueprint bypass stays unbuilt");
    assert!(a.w.net.line_path(l).iter().all(|&p| !bypass.contains(&path_edge(p))), "running line stays off blueprint bypass");
}

fn t7334_delete_station_keeps_running_line_on_built_route() {
    use crate::track::net::{CycleInput, View};
    use crate::track::wasm::test_util::{api_rich, at_node, draw_xo, ends, scenes};
    let mut a = api_rich();
    // Draw both horizontal end pieces on y = 0 first so their tangents stay horizontal, then join with curved middle.
    assert_eq!(route(&mut a, (0.0, 0.0), (600.0, 0.0), 2), 0, "{}", a.issues());
    let n600 = a.route_end();
    assert_eq!(route(&mut a, (1800.0, 0.0), (2400.0, 0.0), 2), 0, "{}", a.issues());
    let n1800 = a.w.net.edge_a[edge_at(&a, 2100.0, 0.0) as usize];
    assert_eq!(a.add_route(&ends(at_node(&a, n600), at_node(&a, n1800)), &[1200.0, 220.0, 0.0, 0.0], 2, false), 0, "{}", a.issues());
    let e_first = edge_at(&a, 200.0, 0.0);
    assert_eq!(a.add_station_as(3, e_first, 200.0, 0.0, 80, "First".into(), scenes::TEMPLATE_SIDE, 2, 200.0, 0.0), 0, "{}", a.issues());
    let e_mid = edge_at(&a, 1200.0, 150.0);
    assert_eq!(a.add_station_as(3, e_mid, 1200.0, 150.0, 80, "Mid".into(), scenes::TEMPLATE_SIDE, 2, 1200.0, 150.0), 0, "{}", a.issues());
    let mid = a.last_stations()[0];
    let e_second = edge_at(&a, 2200.0, 0.0);
    assert_eq!(a.add_station_as(3, e_second, 2200.0, 0.0, 80, "Second".into(), scenes::TEMPLATE_SIDE, 2, 2200.0, 0.0), 0, "{}", a.issues());
    draw_xo(&mut a, 400.0, -2.0, 480.0, 2.0);
    draw_xo(&mut a, 1980.0, 2.0, 2060.0, -2.0);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let first = station_at(&a, 200.0, 0.0);
    let second = station_at(&a, 2200.0, 0.0);
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &[first, mid, second], 4, 2, 1, 4, 0xff0000, "Run".into()), 0, "{}", a.issues());
    assert!(a.w.svc.lines[l as usize].running);
    // Quicker straight blueprint bypass between n600 and n1800.
    let before = live(&a);
    assert_eq!(a.add_route(&ends(at_node(&a, n600), at_node(&a, n1800)), &[], 2, false), 0, "{}", a.issues());
    let bypass: Vec<u32> = live(&a).into_iter().filter(|&e| !before.contains(&e) && !a.w.net.edge_built[e as usize]).collect();
    assert!(!bypass.is_empty());
    // Deleting Mid reroutes [First, Second] through plan_removal_ops: Quickest would take bypass, AsBuilt keeps built route.
    assert_eq!(a.remove_station(mid), 0, "{}", a.issues());
    a.w.rebuild_service();
    let quickest = CycleInput::line(&a.w.net, l, View::Quickest).and_then(|i| a.w.net.route_cycle(&i.runs())).expect("quickest");
    assert!(quickest.runs.iter().flatten().any(|&p| bypass.contains(&path_edge(p))), "Quickest would take straight blueprint bypass");
    assert!(a.w.net.line_constructed(l) && a.w.svc.lines[l as usize].running, "deleting Mid keeps running line on built track");
    assert!(bypass.iter().all(|&e| !a.w.net.edge_built[e as usize]));
}

fn t7334_shunt_with_unbuilt_second_leg_not_taken() {
    use crate::track::net::{CycleRuns, LapMode, TurnCosts, View};
    use crate::track::wasm::test_util::{api_rich, draw_xo, ends};
    let mut a = api_rich();
    // Main built double track split at real nodes (4000, 0) and (4240, 0) so the shunt crosses 4240 into leg2.
    assert_eq!(route(&mut a, (0.0, 0.0), (4000.0, 0.0), 2), 0, "{}", a.issues());
    let n4000 = a.route_end();
    assert_eq!(a.add_route(&ends([1.0, n4000 as f64, 0.0, 0.0, 0.0], free(4240.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    let n4240 = a.route_end();
    assert_eq!(a.add_route(&ends([1.0, n4240 as f64, 0.0, 0.0, 0.0], free(4700.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    // Slower built branch off n4000 straightening at y = 180 with a built crossover far out.
    assert_eq!(a.add_route(&ends([1.0, n4000 as f64, 0.0, 0.0, 0.0], free(5200.0, 180.0)), &[4350.0, 180.0, 0.0, 0.0], 2, false), 0, "{}", a.issues());
    for (x, name) in [(2100.0, "W"), (3900.0, "E")] {
        let e = edge_at(&a, x, 0.0);
        assert_eq!(a.add_station(3, e, x, 0.0, 120, name.into()), 0, "{name}: {}", a.issues());
    }
    draw_xo(&mut a, 1940.0, 2.0, 1830.0, -2.0);
    // Shunt crossover at 4060..4170 (70 m before n4240, so shunt_m = 160 m runs 90 m onto leg2).
    draw_xo(&mut a, 4060.0, -2.0, 4170.0, 2.0);
    // Slower built crossover on the branch at y = 180.
    let br = edge_at(&a, 4700.0, 180.0);
    a.set_route_join(&[4650.0, 178.0, 4760.0, 182.0]);
    assert_eq!(
        a.add_route(&ends([2.0, br as f64, 4650.0, 178.0, 0.0], [2.0, br as f64, 4760.0, 182.0, 0.0]), &[], 1, false),
        0,
        "{}",
        a.issues(),
    );
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let w = station_at(&a, 2100.0, 0.0);
    let es = station_at(&a, 3900.0, 0.0);
    let leg2 = edge_at(&a, 4450.0, 0.0);
    assert!(a.w.net.edge_built[leg2 as usize]);
    // Mark leg2's tracks as still in blueprint on a built piece.
    for r in a.w.net.edge_recs[leg2 as usize].recs_mut() {
        r.planned = true;
    }
    let (r0, r1) = ([w, es], [es, w]);
    let cr = |view| CycleRuns {
        runs: [&r0, &r1],
        vias: [&[], &[]],
        one_way: false,
        tram: false, motion: Default::default(),
        line: None,
        turn_s: TurnCosts { terminus_s: 180.0, dwell_s: DEFAULT_DWELL_S as f64 },
        exact: [&[], &[]],
        lap: LapMode::Either,
        no_partway: false,
        is_exact: false,
        view,
        own: [&[], &[]],
    };
    let quickest = a.w.net.route_cycle(&cr(View::Quickest)).expect("quickest route");
    assert!(quickest.runs.iter().flatten().any(|&p| path_edge(p) == leg2), "Quickest takes the shorter 2-piece shunt over leg2");
    let built = a.w.net.route_cycle(&cr(View::AsBuilt)).expect("built route");
    assert!(!built.past, "AsBuilt finds a built route");
    assert!(built.runs.iter().flatten().all(|&p| a.w.net.entry_built(p)), "AsBuilt never takes shunt with unbuilt second leg");
}

fn t7334_blueprint_platform_not_taken_over_built_platform() {
    use crate::track::net::{CycleRuns, LapMode, PlatformAt, TurnCosts, View};
    use crate::track::wasm::test_util::{api_rich, draw_xo, scenes};
    let mut a = api_rich();
    assert_eq!(route(&mut a, (0.0, 0.0), (2000.0, 0.0), 2), 0, "{}", a.issues());
    let e_first = edge_at(&a, 200.0, 0.0);
    assert_eq!(a.add_station_as(3, e_first, 200.0, 0.0, 80, "First".into(), scenes::TEMPLATE_SIDE, 2, 200.0, 0.0), 0, "{}", a.issues());
    // Second has a single built platform on the south track (y = -2), so turning back requires wrong-way running to 1400..1480.
    let e_sec = edge_at(&a, 1600.0, 0.0);
    assert_eq!(a.add_station_as(3, e_sec, 1600.0, 0.0, 80, "Second".into(), scenes::TEMPLATE_SINGLE, 1, 1600.0, -2.0), 0, "{}", a.issues());
    draw_xo(&mut a, 400.0, -2.0, 480.0, 2.0);
    draw_xo(&mut a, 1400.0, -2.0, 1480.0, 2.0);
    draw_xo(&mut a, 1840.0, -2.0, 1920.0, 2.0);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let first = station_at(&a, 200.0, 0.0);
    let second = station_at(&a, 1600.0, 0.0);
    let e_sec = edge_at(&a, 1600.0, 0.0);
    let north_key = a.w.net.edge_recs[e_sec as usize]
        .recs()
        .iter()
        .map(|r| r.key)
        .find(|&k| !a.w.net.station_data(second).unwrap().at.all().any(|q| matches!(q, PlatformAt::On { key, .. } if *key == k)))
        .expect("north track without platform");
    // Add a blueprint platform on the north track at Second (0 wrong-way running, strictly quicker than built south).
    assert_eq!(a.add_station_platform(second, north_key, 1.0, 1, 1), 0, "{}", a.issues());
    assert!(a.w.net.has_blueprint_platforms(second), "Second has a blueprint platform");
    let (r0, r1) = ([first, second], [second, first]);
    let cr = |view| CycleRuns {
        runs: [&r0, &r1],
        vias: [&[], &[]],
        one_way: false,
        tram: false, motion: Default::default(),
        line: None,
        turn_s: TurnCosts { terminus_s: 120.0, dwell_s: DEFAULT_DWELL_S as f64 },
        exact: [&[], &[]],
        lap: LapMode::Either,
        no_partway: false,
        is_exact: false,
        view,
        own: [&[], &[]],
    };
    let quickest = a.w.net.route_cycle(&cr(View::Quickest)).expect("quickest");
    assert!(a.w.net.cycle_past(&cr(View::AsBuilt), &quickest.runs), "Quickest stops at the quicker blueprint platform");
    let built = a.w.net.route_cycle(&cr(View::AsBuilt)).expect("as built");
    assert!(!built.past && !a.w.net.cycle_past(&cr(View::AsBuilt), &built.runs), "AsBuilt keeps to the built platform at Second");
}

fn t7334_only_blueprint_way_left_waits_and_construct_starts() {
    use crate::track::wasm::test_util::{api_rich, at_node, draw_xo, ends, scenes};
    let mut a = api_rich();
    // Build three joined pieces so deleting the middle piece leaves the bypass endpoints intact.
    assert_eq!(route(&mut a, (0.0, 0.0), (600.0, 0.0), 2), 0, "{}", a.issues());
    let n600 = a.route_end();
    assert_eq!(a.add_route(&ends(at_node(&a, n600), free(1200.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    let n1200 = a.route_end();
    assert_eq!(a.add_route(&ends(at_node(&a, n1200), free(2000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    for (x, name) in [(200.0, "First"), (1600.0, "Second")] {
        let e = edge_at(&a, x, 0.0);
        assert_eq!(a.add_station_as(3, e, x, 0.0, 80, name.into(), scenes::TEMPLATE_SIDE, 2, x, 0.0), 0, "{}", a.issues());
    }
    draw_xo(&mut a, 400.0, -2.0, 480.0, 2.0);
    draw_xo(&mut a, 1400.0, 2.0, 1480.0, -2.0);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let first = station_at(&a, 200.0, 0.0);
    let second = station_at(&a, 1600.0, 0.0);
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &[first, second], 4, 2, 1, 4, 0xff0000, "Run".into()), 0, "{}", a.issues());
    assert!(a.w.svc.lines[l as usize].running);
    // Draw a blueprint bypass between n600 and n1200, then delete the built middle piece.
    assert_eq!(a.add_route(&ends(at_node(&a, n600), at_node(&a, n1200)), &[900.0, 140.0, 0.0, 0.0], 2, false), 0, "{}", a.issues());
    let mid_built = edge_at(&a, 900.0, 0.0);
    assert!(a.w.net.edge_built[mid_built as usize]);
    assert_eq!(a.delete_edge(mid_built), 0, "{}", a.issues());
    a.w.rebuild_service();
    assert!(!a.w.net.line_broken[l as usize], "line moves onto blueprint bypass instead of breaking");
    assert!(
        !a.w.net.line_constructed(l) && !a.w.svc.lines[l as usize].running,
        "line waits as planned on blueprint bypass: constructed={} running={}",
        a.w.net.line_constructed(l),
        a.w.svc.lines[l as usize].running,
    );
    assert_eq!(a.construct_line(l), 0, "{}", a.issues());
    a.w.rebuild_service();
    assert!(a.w.net.line_constructed(l) && a.w.svc.lines[l as usize].running, "constructing the line starts it");
}

/// The tracks line `l` runs along, out and back, as each way's track keys (a piece cut in two counts once).
fn ways_run(a: &TrackApi, l: u32) -> [Vec<u8>; 2] {
    let back = a.w.net.back_path(l).unwrap_or_default();
    [a.w.net.line_path(l), &back].map(|p| {
        let mut keys: Vec<u8> = p.iter().map(|&e| crate::track::net::path_key(e)).collect();
        keys.dedup();
        keys
    })
}

#[track_caller]
fn t7337_assert_runs_on_built_track(a: &mut TrackApi, l: u32) {
    a.w.rebuild_service();
    assert!(a.w.net.line_constructed(l) && a.w.svc.lines[l as usize].running, "the line keeps running");
    let back = a.w.net.back_path(l).unwrap_or_default();
    assert!(a.w.net.line_path(l).iter().chain(&back).all(|&p| a.w.net.entry_built(p)), "on built track both ways");
}

/// A running line from First (x = 200) to Second (x = 1600), with a crossover before Second and none at First.
fn t7337_scene() -> (TrackApi, u32) {
    use crate::track::wasm::test_util::{api_rich, auto_off, draw_xo, scenes};
    let mut a = api_rich();
    assert_eq!(route(&mut a, (0.0, 0.0), (2200.0, 0.0), 2), 0, "{}", a.issues());
    for (x, name) in [(200.0, "First"), (1600.0, "Second")] {
        let e = edge_at(&a, x, 0.0);
        assert_eq!(a.add_station_as(3, e, x, 0.0, 80, name.into(), scenes::TEMPLATE_SIDE, 2, x, 0.0), 0, "{}", a.issues());
    }
    let xo_far = draw_xo(&mut a, 1420.0, 2.0, 1500.0, -2.0);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let first = station_at(&a, 200.0, 0.0);
    let second = station_at(&a, 1600.0, 0.0);
    auto_off(&mut a);
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &[first, second], 4, 2, 1, 4, 0xff0000, "Run".into()), 0, "{}", a.issues());
    assert!(a.w.svc.lines[l as usize].running && a.w.net.line_crossovers(l).contains(&xo_far));
    (a, l)
}

/// Construct all, charging what the blueprint's rows said.
fn t7337_construct_all_as_quoted(a: &mut TrackApi) {
    let quote: f64 = a.blueprint_cost_items().chunks_exact(7).map(|r| r[6]).sum();
    let cash = a.cash();
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let spent = cash - a.cash();
    assert!((quote - spent).abs() < 1e-4, "quote {quote}, spent {spent}");
}

/// Construct all moves a running line onto a drawn crossover and buys its cars: it charges what the quote said.
fn t7337_construct_quote_counts_the_moved_line() {
    use crate::track::wasm::test_util::draw_xo;
    let (mut a, l) = t7337_scene();
    let mut d = a.w.net.line_data(l).unwrap();
    (d.trains, d.tph) = (None, [30.0; 3]);
    assert_eq!(a.run(Op::Line { id: l, data: Some(d) }), 0, "{}", a.issues());
    let drawn = draw_xo(&mut a, 380.0, 2.0, 460.0, -2.0);
    // (so Construct buys every car the line needs after it)
    a.fleet[0] = 0;
    t7337_construct_all_as_quoted(&mut a);
    assert!(a.w.net.line_crossovers(l).contains(&drawn) && a.fleet() > 0);
}

/// Scissors drawn at a running line's Terminal: it keeps turning on one platform, and turns on both once they are
/// constructed. A planned line does so as they are drawn (`t7326_line_planned_first_then_blueprint_scissors`).
fn t7337_running_terminal_line_takes_drawn_scissors_when_constructed() {
    use super::answer_tests::{built_terminal_corridor, draw_crossover};
    let (mut a, _, stops) = built_terminal_corridor(4000.0);
    let west = edge_under(&a, 500.0, 0.0);
    let plan = a.plan_crossover(west, [250.0, 400.0], [0, 1], 3, true, Fit::Normal).unwrap();
    assert_eq!(a.run_answered(Op::Batch(plan.ops)), 0, "{}", a.issues());
    a.settle_owed();
    crate::track::wasm::test_util::auto_off(&mut a);
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &stops, 4, 2, 2, 0, 0xd7263d, "Line".into()), 0, "{}", a.issues());
    crate::track::wasm::test_util::light_all_ends_bare(&mut a);
    let look = |a: &mut TrackApi| {
        a.settle_owed();
        let s = &a.w.svc.lines[l as usize];
        (s.running, s.ends[0].places())
    };
    let first = look(&mut a);
    let east = edge_under(&a, 3500.0, 0.0);
    let len = a.w.net.edge_len[east as usize];
    draw_crossover(&mut a, east, [len - 400.0, len - 250.0], [1, 0]);
    draw_crossover(&mut a, east, [len - 600.0, len - 450.0], [0, 1]);
    let drawn = look(&mut a);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert_eq!([first, drawn, look(&mut a)], [(true, 1), (true, 1), (true, 2)], "(runs, platforms at East): at first, drawn, constructed");
}

/// A quicker crossover drawn on a running line's track: the line stays on its route until the crossover is constructed,
/// also when the game is saved and loaded in between (`reload`), and never takes an automatic one (`auto`).
fn t7337_running_line_takes_drawn_crossover_when_constructed(reload: bool, auto: bool) {
    use crate::track::wasm::test_util::{api_rich, auto_off, draw_xo};
    let (mut a, l) = t7337_scene();
    let (ways, trip) = (ways_run(&a, l), a.w.svc.lines[l as usize].round_trip[0]);
    let mut drawn = draw_xo(&mut a, 380.0, 2.0, 460.0, -2.0);
    if auto {
        let end0 = a.w.net.edge_recs[drawn as usize].recs()[0].end[0];
        a.w.net.placed_turnbacks.insert((drawn, end0));
        assert!(a.w.net.is_auto_turnback(drawn));
    }
    if reload {
        let bytes = a.save();
        a = api_rich();
        assert!(a.load(&bytes), "{}", a.issues());
        auto_off(&mut a);
        let net = &a.w.net;
        drawn = live(&a).into_iter().find(|&e| net.is_crossover_single(e) && !net.edge_built[e as usize]).expect("the drawn crossover");
    }
    t7337_assert_runs_on_built_track(&mut a, l);
    assert_eq!(ways_run(&a, l), ways, "the same route while the crossover is planned");
    assert!((a.w.svc.lines[l as usize].round_trip[0] - trip).abs() < 1e-6, "the same round trip while it is planned");

    t7337_construct_all_as_quoted(&mut a);
    assert!(a.w.net.edge_built[drawn as usize]);
    t7337_assert_runs_on_built_track(&mut a, l);
    let trip_now = a.w.svc.lines[l as usize].round_trip[0];
    if auto {
        assert_eq!(ways_run(&a, l), ways, "an automatic crossover moves no line");
    } else {
        assert!(a.w.net.line_crossovers(l).contains(&drawn), "the line turns on the constructed crossover");
        assert!(trip_now < trip - 1.0, "round trip {trip} s before, {trip_now} s after");
    }
}

/// A running line whose segment gains a track keeps running, and is on built track once that is constructed.
fn t7337_running_line_keeps_running_when_its_segment_gains_a_track() {
    use crate::track::wasm::test_util::{api_rich, at_node, draw_xo, ends, scenes};
    let mut a = api_rich();
    assert_eq!(route(&mut a, (0.0, 0.0), (600.0, 0.0), 2), 0, "{}", a.issues());
    let n600 = a.route_end();
    assert_eq!(a.add_route(&ends(at_node(&a, n600), free(1200.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    let n1200 = a.route_end();
    assert_eq!(a.add_route(&ends(at_node(&a, n1200), free(2000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    for (x, name) in [(200.0, "First"), (1600.0, "Second")] {
        let e = edge_at(&a, x, 0.0);
        assert_eq!(a.add_station_as(3, e, x, 0.0, 80, name.into(), scenes::TEMPLATE_SIDE, 2, x, 0.0), 0, "{}", a.issues());
    }
    draw_xo(&mut a, 400.0, -2.0, 480.0, 2.0);
    draw_xo(&mut a, 1400.0, 2.0, 1480.0, -2.0);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let l = a.new_line_id();
    let stops = [station_at(&a, 200.0, 0.0), station_at(&a, 1600.0, 0.0)];
    assert_eq!(a.set_line_with_trains(l, &stops, 4, 2, 1, 4, 0xff0000, "Run".into()), 0, "{}", a.issues());
    t7337_assert_runs_on_built_track(&mut a, l);
    let mid = edge_at(&a, 900.0, 0.0);
    assert_eq!(a.add_track(&[mid], 1), 0, "{}", a.issues());
    assert_eq!((a.w.net.edge_tracks[mid as usize], a.w.net.built_tracks(mid)), (3, 2));
    t7337_assert_runs_on_built_track(&mut a, l);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert_eq!(a.w.net.built_tracks(mid), 3);
    t7337_assert_runs_on_built_track(&mut a, l);
}

/// Double track 0 to 2000 with a running line First to Second, a blueprint bypass (through y = `bypass_y`) round its middle
/// piece, and that piece then deleted; `arc` adds a slower built way round (y = 260). The line and the bypass's pieces.
fn t7380_bypass_scene(arc: bool, bypass_y: f64) -> (TrackApi, u32, Vec<u32>) {
    use crate::track::wasm::test_util::{api_rich, at_node, draw_xo, ends, scenes};
    let mut a = api_rich();
    assert_eq!(route(&mut a, (0.0, 0.0), (600.0, 0.0), 2), 0, "{}", a.issues());
    let n600 = a.route_end();
    assert_eq!(a.add_route(&ends(at_node(&a, n600), free(1200.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    let n1200 = a.route_end();
    assert_eq!(a.add_route(&ends(at_node(&a, n1200), free(2000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    if arc {
        assert_eq!(a.add_route(&ends(at_node(&a, n600), at_node(&a, n1200)), &[900.0, 260.0, 0.0, 0.0], 2, false), 0, "{}", a.issues());
    }
    for (x, name) in [(200.0, "First"), (1600.0, "Second")] {
        let e = edge_at(&a, x, 0.0);
        assert_eq!(a.add_station_as(3, e, x, 0.0, 80, name.into(), scenes::TEMPLATE_SIDE, 2, x, 0.0), 0, "{}", a.issues());
    }
    draw_xo(&mut a, 400.0, -2.0, 480.0, 2.0);
    draw_xo(&mut a, 1400.0, 2.0, 1480.0, -2.0);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let stops = [station_at(&a, 200.0, 0.0), station_at(&a, 1600.0, 0.0)];
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &stops, 4, 2, 1, 4, 0xff0000, "Run".into()), 0, "{}", a.issues());
    assert!(a.w.svc.lines[l as usize].running);
    let before = live(&a);
    assert_eq!(a.add_route(&ends(at_node(&a, n600), at_node(&a, n1200)), &[900.0, bypass_y, 0.0, 0.0], 2, false), 0, "{}", a.issues());
    let bypass: Vec<u32> = live(&a).into_iter().filter(|&e| !before.contains(&e) && !a.w.net.edge_built[e as usize]).collect();
    assert!(!bypass.is_empty(), "blueprint bypass drawn");
    let mid_built = edge_at(&a, 900.0, 0.0);
    assert!(a.w.net.edge_built[mid_built as usize]);
    assert_eq!(a.delete_edge(mid_built), 0, "{}", a.issues());
    a.w.rebuild_service();
    (a, l, bypass)
}

fn t7380_side_switch_keeps_running_line_on_built_route() {
    use crate::track::net::{CycleInput, View};
    let (mut a, l, bypass) = t7380_bypass_scene(true, 80.0);
    assert!(a.w.net.line_constructed(l) && a.w.svc.lines[l as usize].running, "runs on the slower built arc");
    let quickest = CycleInput::line(&a.w.net, l, View::Quickest).and_then(|i| a.w.net.route_cycle(&i.runs())).expect("quickest route");
    assert!(quickest.runs.iter().flatten().any(|&p| bypass.contains(&path_edge(p))), "Quickest would take the blueprint bypass");
    for _ in 0..2 {
        t7380_switch_moves_onto_built_track(&mut a, l);
        assert!(bypass.iter().all(|&e| a.w.net.edge_ok(e) && !a.w.net.edge_built[e as usize]), "the bypass stays blueprint");
    }
}

/// Switch sides and check that line `l` is moved, both its runs on constructed track, and still runs.
#[track_caller]
fn t7380_switch_moves_onto_built_track(a: &mut TrackApi, l: u32) {
    use super::flip::{FLIP_BROKEN, FLIP_MOVED};
    let side = a.right_hand();
    let sites: Vec<(f64, u32)> = a.flip_right_hand().chunks_exact(2).map(|c| (c[0], c[1] as u32)).collect();
    assert_ne!(a.right_hand(), side);
    let net = &a.w.net;
    assert!(!net.line_broken[l as usize]);
    let back = net.back_path(l).unwrap_or_default();
    assert!(!net.line_path(l).is_empty() && back.is_empty() == net.line_runs_once(l));
    assert!(net.line_path(l).iter().chain(&back).all(|&p| net.entry_built(p)), "both runs on constructed track: {sites:?}");
    assert!(net.line_constructed(l) && a.w.svc.lines[l as usize].running, "the line keeps running");
    assert!(sites.contains(&(FLIP_MOVED, l)) && !sites.contains(&(FLIP_BROKEN, l)), "{sites:?}");
}

/// The switch turns the segment's built track round, so the line's entry moves to its blueprint partner without breaking.
fn t7380_side_switch_avoids_blueprint_partner_track() {
    use crate::track::wasm::test_util::{ends, node_near, scenes};
    let scenes::DoubleRing { mut a, st_a, st_b, st_c, st_d } = scenes::double_ring();
    for st in [st_c, st_d] {
        assert_eq!(a.remove_station(st), 0, "{}", a.issues());
    }
    let e = scenes::piece_near(&a, -300.0, 1500.0);
    assert_eq!(a.add_station_as(3, e, -300.0, 1500.0, 120, "Mid".into(), scenes::TEMPLATE_SIDE, 2, -300.0, 1500.0), 0, "{}", a.issues());
    // The bypass leaves and joins past the segment's own joints, whose track ends are then free for the partner to join.
    let on = |a: &TrackApi, x: f64, y: f64| [2.0, scenes::piece_near(a, x, y) as f64, x, y, 0.0];
    assert_eq!(a.add_route(&ends(on(&a, 1000.0, -1500.0), on(&a, -2000.0, 600.0)), &[-3000.0, -2400.0, 0.0, 0.0], 2, false), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let l = a.new_line_id();
    let stops = [st_a, scenes::station_named(&a, "Mid"), st_b, st_a];
    assert_eq!(a.set_line_with_trains(l, &stops, 6, 4, 2, 0, 0, "Ring".into()), 0, "{}", a.issues());
    assert_eq!(a.set_line_one_way(l, true), 0, "{}", a.issues());
    let quick = scenes::piece_near(&a, -1000.0, -1500.0);
    assert_eq!(a.w.net.edge_a[quick as usize], node_near(&a, 0.0, -1500.0));
    let slot = crate::track::wasm::test_util::slot(&a, quick, crate::track::compile::WAY_BA);
    assert_eq!(a.delete_station_track(&[quick], &[slot], &[], u32::MAX), 0, "{}", a.issues());
    let quick = scenes::piece_near(&a, -1000.0, -1500.0);
    assert_eq!(a.add_track(&[quick], 1), 0, "{}", a.issues());
    assert!(a.w.net.edge_built[quick as usize] && a.w.net.edge_planned(quick), "one track built, its partner blueprint");
    assert!((0..2).all(|w| !a.w.net.linked_ends(quick << 1 | w, 0).is_empty()), "the blueprint track is joined at both ends");
    assert!(a.w.net.line_path(l).iter().any(|&p| path_edge(p) == quick), "runs on the segment's built track");
    assert!(a.w.net.line_constructed(l) && a.w.svc.lines[l as usize].running);
    t7380_switch_moves_onto_built_track(&mut a, l);
}

fn t7380_side_switch_waits_where_only_blueprint_is_left() {
    let (mut a, l, _) = t7380_bypass_scene(false, 140.0);
    assert!(!a.w.net.line_constructed(l) && !a.w.svc.lines[l as usize].running, "waits on the blueprint bypass");
    a.flip_right_hand();
    assert!(!a.w.net.line_broken[l as usize] && !a.w.net.line_constructed(l) && !a.w.svc.lines[l as usize].running, "still waits");
    assert_eq!(a.construct_line(l), 0, "{}", a.issues());
    a.w.rebuild_service();
    assert!(a.w.net.line_constructed(l) && a.w.svc.lines[l as usize].running, "constructing the line starts it");
}

/// Double track on west from the track end at x = 0 to -700, with a joint left at 0.
fn t7339_track_west(a: &mut TrackApi) {
    use crate::track::wasm::test_util::{at_node, ends, node_near};
    let west = node_near(a, 0.0, 0.0);
    assert_eq!(a.add_route(&ends(at_node(a, west), free(-700.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    assert_ne!(edge_at(a, -100.0, 0.0), edge_at(a, 100.0, 0.0), "a joint at 0");
}

/// A way to turn back beyond First: double track on west from x = 0, with a crossover. All its pieces.
fn t7339_turn_beyond_first(a: &mut TrackApi, xo: [f64; 2]) -> Vec<u32> {
    use crate::track::wasm::test_util::draw_xo;
    let before = live(a);
    t7339_track_west(a);
    draw_xo(a, xo[0], 2.0, xo[1], -2.0);
    live(a).into_iter().filter(|e| !before.contains(e)).collect()
}

/// A running line First (x = 200) to Second (x = 1600) that turns at First on a crossover past x = 460, where Mid goes.
/// With `built_turn`, there is a slower built way to turn beyond First too.
fn t7339_scene(built_turn: bool) -> (TrackApi, u32) {
    t7339_scene_at([640.0, 720.0], [1420.0, 1500.0], built_turn, true)
}

/// `t7339_scene` with the crossovers the line turns on at `near` and, for Second, `far`, and automatic crossovers on or off (`auto`).
fn t7339_scene_at(near: [f64; 2], far: [f64; 2], built_turn: bool, auto: bool) -> (TrackApi, u32) {
    use crate::track::wasm::test_util::{api_rich, draw_xo, scenes};
    let mut a = api_rich();
    assert_eq!(route(&mut a, (0.0, 0.0), (2000.0, 0.0), 2), 0, "{}", a.issues());
    for (x, name) in [(200.0, "First"), (1600.0, "Second")] {
        let e = edge_at(&a, x, 0.0);
        assert_eq!(a.add_station_as(3, e, x, 0.0, 80, name.into(), scenes::TEMPLATE_SIDE, 2, x, 0.0), 0, "{}", a.issues());
    }
    let near = draw_xo(&mut a, near[0], -2.0, near[1], 2.0);
    draw_xo(&mut a, far[0], 2.0, far[1], -2.0);
    if built_turn {
        t7339_turn_beyond_first(&mut a, [-520.0, -600.0]);
    }
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    if !auto {
        crate::track::wasm::test_util::auto_off(&mut a);
    }
    let stops = [station_at(&a, 200.0, 0.0), station_at(&a, 1600.0, 0.0)];
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &stops, 4, 2, 1, 4, 0xff0000, "Run".into()), 0, "{}", a.issues());
    t7337_assert_runs_on_built_track(&mut a, l);
    assert!(a.w.net.line_crossovers(l).contains(&near), "turns at First on the crossover past it");
    (a, l)
}

/// Place Mid in blueprint at x = 460: the station and the crossovers laid with it.
fn t7339_place_mid(a: &mut TrackApi) -> (u32, Vec<u32>) {
    use crate::track::wasm::test_util::scenes;
    let before = live(a);
    let e = edge_at(a, 460.0, 0.0);
    assert_eq!(a.add_station_as(3, e, 460.0, 0.0, 80, "Mid".into(), scenes::TEMPLATE_SIDE, 2, 460.0, 0.0), 0, "{}", a.issues());
    let laid = live(a).into_iter().filter(|&xo| !before.contains(&xo) && a.w.net.is_blueprint_turnback(xo)).collect();
    (station_at(a, 460.0, 0.0), laid)
}

/// Construct `edges` and `stations`, charged as quoted.
fn t7339_construct_as_quoted(a: &mut TrackApi, edges: &[u32], stations: &[u32]) -> f64 {
    let quote = a.construct_cost(edges, stations).expect("a quote");
    let cash = a.cash();
    assert_eq!(a.construct(edges, stations), 0, "{}", a.issues());
    let spent = cash - a.cash();
    assert!((quote - spent).abs() < 1e-4, "quote {quote}, spent {spent}");
    spent
}

fn t7339_construct_brings_the_crossover_a_drawn_bypass_hides() {
    for bypass_first in [true, false] {
        let (mut a, l) = t7339_scene(false);
        let mut bypass = vec![];
        if bypass_first {
            bypass = t7339_turn_beyond_first(&mut a, [-200.0, -280.0]);
        }
        let (mid, laid) = t7339_place_mid(&mut a);
        assert_eq!(laid.len(), 1, "one crossover waits between First and Mid (bypass first: {bypass_first})");
        if !bypass_first {
            bypass = t7339_turn_beyond_first(&mut a, [-200.0, -280.0]);
        }
        let xo_cost = a.w.net.edge_cost[laid[0] as usize];
        let spent = t7339_construct_as_quoted(&mut a, &[], &[mid]);
        assert!(a.w.net.edge_built[laid[0] as usize] && spent > xo_cost, "built and charged");
        t7337_assert_runs_on_built_track(&mut a, l);
        assert!(bypass.iter().all(|&e| a.w.net.edge_ok(e) && !a.w.net.edge_built[e as usize]), "the bypass stays blueprint");
    }
}

fn t7339_construct_leaves_a_quicker_drawn_crossover_not_needed() {
    use crate::track::wasm::test_util::draw_xo;
    let (mut plain, _) = t7339_scene(true);
    let (mid, _) = t7339_place_mid(&mut plain);
    let without = t7339_construct_as_quoted(&mut plain, &[], &[mid]);

    let (mut a, l) = t7339_scene(true);
    let drawn = draw_xo(&mut a, 280.0, -2.0, 360.0, 2.0);
    let (mid, laid) = t7339_place_mid(&mut a);
    assert!(laid.is_empty(), "nothing to lay: {laid:?}");
    let spent = t7339_construct_as_quoted(&mut a, &[], &[mid]);
    assert!(!a.w.net.edge_built[drawn as usize], "the drawn crossover stays blueprint");
    assert!((spent - without).abs() < 1e-4, "charged {spent}, and {without} with no crossover drawn");
    t7337_assert_runs_on_built_track(&mut a, l);
}

/// Whether the ground list `ground` (`selection_ground`, `blueprint_ground`) names piece `e`.
fn t7339_ground_lists(a: &TrackApi, ground: &[f64], e: u32) -> bool {
    let want: Vec<f64> = a.edge_render(e).chunks_exact(3).flat_map(|p| [p[0], p[1]]).collect();
    let mut i = 1 + ground[0] as usize;
    i += 1 + 2 * ground[i] as usize;
    while i < ground.len() {
        let end = i + 1 + 2 * ground[i] as usize;
        if ground[i + 1..end] == want[..] {
            return true;
        }
        i = end;
    }
    false
}

/// A blueprint station at `x` (80 m, both tracks).
fn t7339_place(a: &mut TrackApi, x: f64, name: &str) -> u32 {
    use crate::track::wasm::test_util::scenes;
    let e = edge_at(a, x, 0.0);
    assert_eq!(a.add_station_as(3, e, x, 0.0, 80, name.into(), scenes::TEMPLATE_SIDE, 2, x, 0.0), 0, "{}", a.issues());
    station_at(a, x, 0.0)
}

fn t7339_is_built(a: &TrackApi, e: u32) -> bool {
    a.w.net.edge_ok(e) && a.w.net.edge_built[e as usize]
}

/// A bypass constructed in the same act gives the line its way to turn, so the waiting crossover isn't brought.
fn t7339_bypass_in_the_same_act_brings_no_crossover() {
    let setup = || {
        let (mut a, l) = t7339_scene(false);
        let (mid, laid) = t7339_place_mid(&mut a);
        assert_eq!(laid.len(), 1);
        let bypass = t7339_turn_beyond_first(&mut a, [-200.0, -280.0]);
        (a, l, mid, laid[0], bypass)
    };
    let (mut a, l, mid, xo, bypass) = setup();
    t7339_construct_as_quoted(&mut a, &bypass, &[mid]);
    assert!(!t7339_is_built(&a, xo), "constructed together");
    t7337_assert_runs_on_built_track(&mut a, l);

    let (mut a, l, _, xo, _) = setup();
    assert_eq!(a.set_blueprint_off(&[xo], &[], true), 0, "{}", a.issues());
    t7337_construct_all_as_quoted(&mut a);
    assert!(!t7339_is_built(&a, xo), "Construct all with the crossover switched off");
    t7337_assert_runs_on_built_track(&mut a, l);

    let (mut a, l, mid, xo, _) = setup();
    let west = t7339_place(&mut a, -500.0, "West");
    let second = station_at(&a, 1600.0, 0.0);
    let over = a.new_line_id();
    assert_eq!(a.set_line_with_trains(over, &[west, mid, second], 4, 2, 1, 4, 0x00aa00, "Over".into()), 0, "{}", a.issues());
    assert_eq!(a.construct_line(over), 0, "{}", a.issues());
    assert!(a.w.net.station_built(mid) && !t7339_is_built(&a, xo), "a line constructed over both");
    t7337_assert_runs_on_built_track(&mut a, over);
    t7337_assert_runs_on_built_track(&mut a, l);
}

/// A drawn crossover leading to a blueprint platform is a last choice for a running line, though crossovers count as there.
fn t7339_drawn_crossover_to_a_blueprint_platform_is_a_last_choice() {
    use crate::track::net::{CycleInput, PlatformAt, View};
    use crate::track::wasm::test_util::{api_rich, auto_off, draw_xo, scenes};
    let mut a = api_rich();
    assert_eq!(route(&mut a, (0.0, 0.0), (2000.0, 0.0), 2), 0, "{}", a.issues());
    let first = t7339_place(&mut a, 200.0, "First");
    let e = edge_at(&a, 1600.0, 0.0);
    assert_eq!(a.add_station_as(3, e, 1600.0, 0.0, 80, "Second".into(), scenes::TEMPLATE_SINGLE, 1, 1600.0, -2.0), 0, "{}", a.issues());
    let second = station_at(&a, 1600.0, 0.0);
    draw_xo(&mut a, 400.0, -2.0, 480.0, 2.0);
    draw_xo(&mut a, 1840.0, -2.0, 1920.0, 2.0);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    auto_off(&mut a);
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &[first, second], 4, 2, 1, 4, 0xff0000, "Run".into()), 0, "{}", a.issues());
    t7337_assert_runs_on_built_track(&mut a, l);
    let drawn = draw_xo(&mut a, 1400.0, -2.0, 1480.0, 2.0);
    let e = edge_at(&a, 1600.0, 0.0);
    let at = a.w.net.station_data(second).unwrap().at;
    let north = a.w.net.edge_recs[e as usize].recs().iter().map(|r| r.key).find(|&k| !at.all().any(|q| matches!(q, PlatformAt::On { key, .. } if *key == k))).expect("the track with no platform");
    assert_eq!(a.add_station_platform(second, north, 1.0, 1, 1), 0, "{}", a.issues());
    assert!(a.w.net.has_blueprint_platforms(second));

    let view = View { planned_stations: false, ..View::Waiting };
    let quickest = CycleInput::line(&a.w.net, l, View::Quickest).and_then(|i| a.w.net.route_cycle(&i.runs())).expect("quickest");
    assert!(quickest.runs.iter().flatten().any(|&p| path_edge(p) == drawn), "the drawn crossover to the drawn platform is quickest");
    let input = CycleInput::line(&a.w.net, l, view).unwrap();
    assert!(a.w.net.cycle_past(&input.runs(), &quickest.runs), "and a last choice for the running line");
    assert!(!a.w.net.route_cycle(&input.runs()).expect("a way").past);
    assert!(a.w.net.needed_crossovers(l, &[second], view).is_empty(), "so it isn't brought");
}

/// T-7329's scene with a bypass drawn: the crossover Mid's platform takes the place of is laid again, and the line stays on
/// built track, also where the line itself is constructed in the same act.
fn t7339_moved_crossover_keeps_the_line_off_a_drawn_bypass() {
    use super::reach_tests::t7329_scene_at;
    for same_act in [false, true] {
        let (mut a, mid, _, l) = t7329_scene_at(360.0, 440.0, 520.0);
        let blk = t7339_place(&mut a, 760.0, "Blk");
        assert_eq!(a.construct(&[], &[blk]), 0, "{}", a.issues());
        let mut stations = vec![mid];
        if same_act {
            let x = t7339_place(&mut a, 1100.0, "X");
            let stops = a.w.net.line_stops(l).to_vec();
            assert_eq!(a.set_line_with_trains(l, &[stops[0], x, stops[1]], 4, 2, 1, 4, 0xff0000, "L".into()), 0, "{}", a.issues());
            assert!(!a.w.net.line_constructed(l), "the line is planned");
            stations.push(x);
        }
        assert_eq!(a.set_station_props(mid, 340, "Mid".into()), 0, "{}", a.issues());
        let bypass = t7339_turn_beyond_first(&mut a, [-200.0, -280.0]);
        t7339_construct_as_quoted(&mut a, &[], &stations);
        t7337_assert_runs_on_built_track(&mut a, l);
        assert!(bypass.iter().all(|&e| a.w.net.edge_ok(e) && !a.w.net.edge_built[e as usize]), "the bypass stays blueprint (same act: {same_act})");
    }
}

/// A built station lengthened over a running line's crossover: the line stays on built track beside a drawn bypass.
fn t7339_lengthened_station_keeps_the_line_off_a_drawn_bypass() {
    let (mut a, l) = t7339_scene(false);
    let turn_x = |a: &TrackApi| a.w.net.line_crossovers(l).into_iter().map(|x| a.crossover_spot(x)[0]).find(|&x| x < 1000.0);
    let was = turn_x(&a).unwrap();
    let bypass = t7339_turn_beyond_first(&mut a, [-200.0, -280.0]);
    // (built out of the line's way, then lengthened over its crossover)
    let blk = t7339_place(&mut a, 1150.0, "Blk");
    let past = t7339_place(&mut a, 900.0, "Past");
    assert_eq!(a.construct(&[], &[blk, past]), 0, "{}", a.issues());
    assert_eq!(a.set_station_props(past, 400, "Past".into()), 0, "{}", a.issues());
    t7337_assert_runs_on_built_track(&mut a, l);
    let now = turn_x(&a).expect("still turns on a crossover past First");
    assert!(now < was - 1.0, "laid again clear of the platform: {was} before, {now} after");
    assert!(bypass.iter().all(|&e| a.w.net.edge_ok(e) && !a.w.net.edge_built[e as usize]), "the bypass stays blueprint");
}

/// The same at a Terminal: the scissors leg it loses is laid again and built, though one is drawn further out.
fn t7339_lengthened_terminal_builds_its_leg_again_beside_a_drawn_one() {
    use crate::track::upgrades::TERMINAL;
    use crate::track::wasm::test_util::{api_rich, draw_xo};
    let mut a = api_rich();
    assert_eq!(route(&mut a, (195.0, 0.0), (2000.0, 0.0), 2), 0, "{}", a.issues());
    let term = t7339_place(&mut a, 300.0, "Term");
    let far = t7339_place(&mut a, 1600.0, "Far");
    let lost = draw_xo(&mut a, 390.0, -2.0, 450.0, 2.0);
    draw_xo(&mut a, 480.0, 2.0, 540.0, -2.0);
    draw_xo(&mut a, 1420.0, 2.0, 1500.0, -2.0);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let mut d = a.w.net.station_data(term).unwrap();
    d.upgrades |= TERMINAL;
    assert_eq!(a.commit(Op::Station { node: term, data: Some(d) }, EditMode::free(false)), 0, "{}", a.issues());
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &[far, term], 4, 2, 1, 4, 0xff0000, "T".into()), 0, "{}", a.issues());
    crate::track::wasm::test_util::light_all_ends(&mut a);
    let turns_on_two = |a: &TrackApi| a.w.svc.lines[l as usize].ends.iter().any(|e| e.places() == 2);
    t7337_assert_runs_on_built_track(&mut a, l);
    assert!(turns_on_two(&a), "both legs in use");
    // (another line on the platform it has at the end without a Terminal, so that the other one there is freer)
    let beside = a.new_line_id();
    assert_eq!(a.set_line_with_trains(beside, &[term, far], 1, 1, 1, 4, 0x00ff00, "B".into()), 0, "{}", a.issues());
    let its_ends = |a: &TrackApi| [0, 1].map(|r| *a.w.net.line_runs(l)[r].last().unwrap()).map(|e| if e.lit > 0 { e.lit } else { 1 << e.place.unwrap() });
    let had = its_ends(&a);
    let drawn = draw_xo(&mut a, 600.0, -2.0, 660.0, 2.0);
    assert_eq!(a.set_station_props(term, 200, "Term".into()), 0, "{}", a.issues());
    assert!(!a.w.net.edge_ok(lost), "the leg at 390 made room");
    assert_eq!(its_ends(&a), had, "a running line keeps its platforms");
    t7337_assert_runs_on_built_track(&mut a, l);
    assert!(a.w.net.edge_ok(drawn) && !a.w.net.edge_built[drawn as usize], "the drawn leg stays blueprint");
    assert!(turns_on_two(&a), "the leg laid again is built");
}

/// Two blueprint stations beside a built crossover, one constructed alone: the line runs on, also as the other is
/// shortened or deleted.
fn t7339_two_blueprint_stations_beside_a_built_crossover() {
    use super::reach_tests::t7329_scene_at;
    for delete in [false, true] {
        let (mut a, mid, _, l) = t7329_scene_at(620.0, 700.0, 480.0);
        let blk = t7339_place(&mut a, 1130.0, "Blk");
        assert_eq!(a.construct(&[], &[blk]), 0, "{}", a.issues());
        let other = t7339_place(&mut a, 880.0, "Other");
        assert_eq!(a.set_station_props(other, 400, "Other".into()), 0, "{}", a.issues());
        t7337_assert_runs_on_built_track(&mut a, l);
        t7339_construct_as_quoted(&mut a, &[], &[mid]);
        t7337_assert_runs_on_built_track(&mut a, l);
        let r = if delete { a.remove_station(other) } else { a.set_station_props(other, 80, "Other".into()) };
        assert_eq!(r, 0, "{}", a.issues());
        t7337_assert_runs_on_built_track(&mut a, l);
    }
}

/// A station no line turns past costs Construct and its ground list no route search.
fn t7339_construct_away_from_every_turn_searches_nothing() {
    use crate::track::scans::{take, Scan};
    let (mut a, _) = t7339_scene(false);
    let x = t7339_place(&mut a, 1100.0, "X");
    let ops = a.construct_ops(&[], &[x], &[]);
    let _ = take();
    assert!(a.construct_batch(ops).is_ok());
    let _ = a.selection_ground(&[], &[x]);
    assert_eq!(take()[Scan::RouteCycle as usize], 0);
}

fn t7339_ground_lists_the_waiting_crossover() {
    let (mut a, _) = t7339_scene(false);
    let (mid, laid) = t7339_place_mid(&mut a);
    let ground = a.selection_ground(&[], &[mid]);
    assert!(t7339_ground_lists(&a, &ground, laid[0]), "constructing Mid alone");
    assert_eq!(a.set_blueprint_off(&laid, &[], true), 0, "{}", a.issues());
    let ground = a.blueprint_ground();
    assert!(t7339_ground_lists(&a, &ground, laid[0]), "Construct all with the crossover switched off");
}

/// The ground list names the crossover Construct brings for a line constructed in the same act.
fn t7339_ground_lists_a_crossover_for_a_line_in_the_same_act() {
    use crate::track::wasm::test_util::{api_rich, auto_off, draw_xo};
    let mut a = api_rich();
    assert_eq!(route(&mut a, (0.0, 0.0), (2000.0, 0.0), 2), 0, "{}", a.issues());
    t7339_track_west(&mut a);
    let first = t7339_place(&mut a, 200.0, "First");
    let near = draw_xo(&mut a, 640.0, -2.0, 720.0, 2.0);
    draw_xo(&mut a, 1420.0, 2.0, 1500.0, -2.0);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    auto_off(&mut a);
    let second = t7339_place(&mut a, 1600.0, "Second");
    let drawn = draw_xo(&mut a, -520.0, 2.0, -600.0, -2.0);
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &[first, second], 4, 2, 1, 4, 0xff0000, "Plan".into()), 0, "{}", a.issues());
    let mid = t7339_place(&mut a, 460.0, "Mid");
    assert!(!a.w.net.line_constructed(l) && a.w.net.line_crossovers(l).contains(&near), "planned, turning on the crossover past Mid");
    let ground = a.selection_ground(&[], &[mid, second]);
    assert!(t7339_ground_lists(&a, &ground, drawn), "listed");
    t7339_construct_as_quoted(&mut a, &[], &[mid, second]);
    assert!(t7339_is_built(&a, drawn), "and built");
    t7337_assert_runs_on_built_track(&mut a, l);
}

/// And where another blueprint station stands between the turn and the crossover.
fn t7339_ground_lists_a_crossover_past_another_blueprint_station() {
    use crate::track::wasm::test_util::{auto_off, draw_xo};
    let (mut a, l) = t7339_scene_at([900.0, 980.0], [1420.0, 1500.0], false, true);
    auto_off(&mut a);
    let mid = t7339_place(&mut a, 760.0, "Mid");
    let drawn = draw_xo(&mut a, 580.0, -2.0, 660.0, 2.0);
    let between = t7339_place(&mut a, 440.0, "Between");
    let ground = a.selection_ground(&[], &[mid]);
    assert!(t7339_ground_lists(&a, &ground, drawn), "listed");
    t7339_construct_as_quoted(&mut a, &[], &[mid]);
    assert!(t7339_is_built(&a, drawn) && !a.w.net.station_built(between), "and built");
    t7337_assert_runs_on_built_track(&mut a, l);
}

/// Built track on west of `t7339_scene`'s First with a crossover drawn on it, past the joint at x = 0, and Mid in blueprint:
/// the crossover and Mid.
fn t7487_turn_past_the_joint(a: &mut TrackApi) -> (u32, u32) {
    use crate::track::wasm::test_util::{auto_off, draw_xo};
    t7339_track_west(a);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    auto_off(a);
    let drawn = draw_xo(a, -520.0, 2.0, -600.0, -2.0);
    (drawn, t7339_place(a, 460.0, "Mid"))
}

fn t7487_crossover_past_a_joint_is_brought() {
    let (mut a, l) = t7339_scene(false);
    let (drawn, mid) = t7487_turn_past_the_joint(&mut a);
    let ground = a.selection_ground(&[], &[mid]);
    assert!(t7339_ground_lists(&a, &ground, drawn), "listed");
    t7339_construct_as_quoted(&mut a, &[], &[mid]);
    assert!(t7339_is_built(&a, drawn), "and built");
    t7337_assert_runs_on_built_track(&mut a, l);
}

/// A quicker crossover drawn before Second, where the line can turn on a built one beyond it, isn't built or charged with First's.
fn t7487_the_other_ends_crossover_stays_blueprint() {
    use crate::track::net::{CycleInput, View};
    use crate::track::wasm::test_util::draw_xo;
    let scene = || t7339_scene_at([640.0, 720.0], [1920.0, 1840.0], false, false);
    let (mut plain, _) = scene();
    let (_, mid) = t7487_turn_past_the_joint(&mut plain);
    let without = t7339_construct_as_quoted(&mut plain, &[], &[mid]);

    let (mut a, l) = scene();
    let (drawn, mid) = t7487_turn_past_the_joint(&mut a);
    let other = draw_xo(&mut a, 1420.0, 2.0, 1500.0, -2.0);
    let quickest = CycleInput::line(&a.w.net, l, View::Quickest).and_then(|i| a.w.net.route_cycle(&i.runs())).expect("quickest");
    assert!(quickest.runs.iter().flatten().any(|&p| path_edge(p) == other), "Second's drawn crossover is quicker");
    let spent = t7339_construct_as_quoted(&mut a, &[], &[mid]);
    assert!(t7339_is_built(&a, drawn), "First's is built");
    assert!(a.w.net.edge_ok(other) && !a.w.net.edge_built[other as usize], "Second's stays blueprint");
    assert!((spent - without).abs() < 1e-4, "charged {spent}, and {without} with no crossover drawn at Second");
    t7337_assert_runs_on_built_track(&mut a, l);
}

/// A running line First to Second that turns at a track end beyond First, and End in blueprint before that track end:
/// the line and End. With `terminal`, First is a Terminal.
fn t7487_track_end_scene(terminal: bool) -> (TrackApi, u32, u32) {
    use crate::track::wasm::test_util::{api_rich, auto_off, draw_xo};
    let mut a = api_rich();
    assert_eq!(route(&mut a, (0.0, 0.0), (2000.0, 0.0), 2), 0, "{}", a.issues());
    t7339_track_west(&mut a);
    let first = t7339_place(&mut a, 200.0, "First");
    let second = t7339_place(&mut a, 1600.0, "Second");
    // (between First and the crossover at Second, which would turn the line at both ends)
    t7339_place(&mut a, 460.0, "Mid");
    draw_xo(&mut a, -520.0, 2.0, -600.0, -2.0);
    draw_xo(&mut a, 1420.0, 2.0, 1500.0, -2.0);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    auto_off(&mut a);
    if terminal {
        let mut d = a.w.net.station_data(first).unwrap();
        d.upgrades |= crate::track::upgrades::TERMINAL;
        assert_eq!(a.commit(Op::Station { node: first, data: Some(d) }, EditMode::free(false)), 0, "{}", a.issues());
    }
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &[first, second], 4, 2, 1, 4, 0xff0000, "Run".into()), 0, "{}", a.issues());
    t7337_assert_runs_on_built_track(&mut a, l);
    let net = &a.w.net;
    assert!(a.w.net.stored_paths(l).into_iter().flatten().any(|&p| net.node_x[net.path_nodes(p).1 as usize] < -690.0), "turns at the track end");
    let end = t7339_place(&mut a, -655.0, "End");
    (a, l, end)
}

fn t7487_a_turn_at_a_track_end_is_noticed_past_a_joint() {
    let (mut a, l, end) = t7487_track_end_scene(false);
    let drawn = crate::track::wasm::test_util::draw_xo(&mut a, 280.0, -2.0, 360.0, 2.0);
    let ops = a.construct_ops(&[], &[end], &[]);
    assert!(a.turned_past(&ops).iter().any(|t| t.0 == l), "the line turns past it");
    t7339_construct_as_quoted(&mut a, &[], &[end]);
    assert!(t7339_is_built(&a, drawn), "the crossover it turns on instead is built");
    t7337_assert_runs_on_built_track(&mut a, l);
}

/// The same with First a Terminal, both its platforms in the line's list: both legs drawn at it are built, though the line
/// could turn on one.
fn t7487_a_terminal_turned_past_gets_both_legs() {
    use crate::track::wasm::test_util::draw_xo;
    let (mut a, l, end) = t7487_track_end_scene(true);
    crate::track::wasm::test_util::light_all_ends_bare(&mut a);
    let legs = [draw_xo(&mut a, 270.0, -2.0, 330.0, 2.0), draw_xo(&mut a, 340.0, 2.0, 400.0, -2.0)];
    t7339_construct_as_quoted(&mut a, &[], &[end]);
    assert_eq!(legs.map(|x| t7339_is_built(&a, x)), [true, true], "both legs are built");
    t7337_assert_runs_on_built_track(&mut a, l);
}

/// More built double track from the track end at `from` to `to`, with a station at `x` and, given `xo`, a crossover.
fn t7352_extend(a: &mut TrackApi, [from, to]: [f64; 2], name: &str, x: f64, xo: Option<[f64; 2]>) -> u32 {
    use crate::track::wasm::test_util::{at_node, draw_xo, ends, node_near};
    let before = live(a);
    let end = node_near(a, from, 0.0);
    assert_eq!(a.add_route(&ends(at_node(a, end), free(to, 0.0)), &[], 2, false), 0, "{}", a.issues());
    let st = t7339_place(a, x, name);
    if let Some([x0, x1]) = xo {
        draw_xo(a, x0, 2.0, x1, -2.0);
    }
    let edges: Vec<u32> = live(a).into_iter().filter(|&e| !before.contains(&e) && !a.w.net.edge_built[e as usize]).collect();
    assert_eq!(a.construct(&edges, &[st]), 0, "{}", a.issues());
    st
}

/// A running line First (x = 200) to Second (1600) on a slower built arc beside a quicker blueprint bypass, and Third
/// (2600) not on it yet: the line, the bypass and Third.
fn t7352_scene(third_xo: bool) -> (TrackApi, u32, Vec<u32>, u32) {
    let (mut a, l, bypass) = t7380_bypass_scene(true, 80.0);
    let third = t7352_extend(&mut a, [2000.0, 3000.0], "Third", 2600.0, third_xo.then_some([2420.0, 2500.0]));
    t7352_assert_off_bypass(&mut a, l, &bypass);
    (a, l, bypass, third)
}

fn t7352_takes_bypass(a: &TrackApi, l: u32, bypass: &[u32]) -> bool {
    let back = a.w.net.back_path(l).unwrap_or_default();
    a.w.net.line_path(l).iter().chain(&back).any(|&p| bypass.contains(&path_edge(p)))
}

/// The bypass is quicker and stays blueprint, and the line doesn't take it: it runs on built track but for `waiting`,
/// crossovers its edits laid.
#[track_caller]
fn t7352_assert_off_bypass_but(a: &TrackApi, l: u32, bypass: &[u32], waiting: &[u32]) {
    use crate::track::net::{CycleInput, View};
    let net = &a.w.net;
    let quickest = CycleInput::line(net, l, View::Quickest).and_then(|i| net.route_cycle(&i.runs())).expect("quickest route");
    assert!(quickest.runs.iter().flatten().any(|&p| bypass.contains(&path_edge(p))), "Quickest takes the bypass");
    assert!(bypass.iter().all(|&e| net.edge_ok(e) && !net.edge_built[e as usize]), "the bypass stays blueprint");
    let back = net.back_path(l).unwrap_or_default();
    assert!(!net.line_broken[l as usize] && !net.line_path(l).is_empty());
    assert!(net.line_path(l).iter().chain(&back).all(|&p| net.entry_built(p) || waiting.contains(&path_edge(p))), "off drawn track both ways");
}

#[track_caller]
fn t7352_assert_off_bypass(a: &mut TrackApi, l: u32, bypass: &[u32]) {
    t7337_assert_runs_on_built_track(a, l);
    t7352_assert_off_bypass_but(a, l, bypass, &[]);
}

/// The crossovers laid automatically and not constructed.
fn t7352_waiting(a: &TrackApi) -> Vec<u32> {
    live(a).into_iter().filter(|&xo| a.w.net.is_blueprint_turnback(xo)).collect()
}

/// Hover then click: both give line `l` the same route.
#[track_caller]
fn t7352_click_as_hovered(a: &mut TrackApi, l: u32, hover: impl Fn(&mut TrackApi) -> Vec<f64>, click: impl Fn(&mut TrackApi) -> u32) {
    use super::lines::tail_rows;
    let hover = hover(a);
    assert_eq!(click(a), 0, "{}", a.issues());
    a.settle_owed();
    assert_eq!(tail_rows(&hover, 3), a.line_polylines_of(&[l]));
}

#[test]
fn t7352_stop_edits_keep_a_running_line_on_built_track() {
    t7352_adding_removing_and_moving_a_stop_stay_on_built_track();
    t7352_waypoint_and_one_way_stop_keep_a_running_line_on_built_track();
    t7352_second_click_keeps_the_crossover_the_first_laid();
    t7352_stop_edit_leaves_a_drawn_crossover_alone();
    t7352_new_end_past_a_blueprint_station_keeps_running();
    t7352_player_set_blueprint_and_new_lines_take_the_bypass();
    t7352_a_line_with_no_way_is_not_running();
    t7352_loop_turn_is_offered_on_the_track_it_is_routed_on();
    t7352_a_one_way_station_is_served_the_way_built_track_does();
    t7352_one_way_stop_with_a_stand_in_stays_on_built_track();
    crate::track::wasm::crossovers::detour::detour_tests::t7352_no_offer_for_a_crossover_onto_blueprint_track();
}

fn t7352_adding_removing_and_moving_a_stop_stay_on_built_track() {
    let (mut a, l, bypass, third) = t7352_scene(true);
    let stops = a.w.net.line_stops(l).to_vec();
    for _ in 0..2 {
        t7352_click_as_hovered(&mut a, l, |a| a.click_path(l, third), |a| a.toggle_stop(l, third));
        t7352_assert_off_bypass(&mut a, l, &bypass);
    }
    assert_eq!(a.w.net.line_stops(l), stops, "Third added, then taken out");
    assert_eq!(a.toggle_stop(l, third), 0, "{}", a.issues());
    assert_eq!(a.set_stops(l, &[stops[0], third, stops[1]]), 0, "{}", a.issues());
    assert_eq!(a.w.net.line_stops(l), [stops[0], third, stops[1]], "Third moved in the order");
    // (Second now ends the line from the other side, which may take a crossover of its own)
    t7352_assert_off_bypass_but(&a, l, &bypass, &t7352_waiting(&a));
    a.finalize_line_crossovers(l);
    t7352_assert_off_bypass(&mut a, l, &bypass);
}

fn t7352_waypoint_and_one_way_stop_keep_a_running_line_on_built_track() {
    let (mut a, l, bypass, third) = t7352_scene(true);
    assert_eq!(a.toggle_stop(l, third), 0, "{}", a.issues());
    let piece = edge_at(&a, 1300.0, 0.0);
    t7352_click_as_hovered(&mut a, l, |a| a.via_path(l, piece, 0, 0.5), |a| a.add_line_via(l, piece, 0, 0.5));
    t7352_assert_off_bypass(&mut a, l, &bypass);
    assert_eq!(a.take_place(l, via_at(&a, l, 0)), 0, "{}", a.issues());
    t7352_assert_off_bypass(&mut a, l, &bypass);
    let second = station_at(&a, 1600.0, 0.0);
    assert_eq!(a.one_way_stop(l, second), 0, "{}", a.issues());
    assert_eq!(a.line_one_stops(l), [second]);
    t7352_assert_off_bypass(&mut a, l, &bypass);
}

/// Two clicks in one visit to Edit stops: the crossover the first lays counts as the line's own at the second.
fn t7352_second_click_keeps_the_crossover_the_first_laid() {
    for terminal in [false, true] {
        let (mut a, l, bypass, third) = t7352_scene(false);
        if terminal {
            let mut d = a.w.net.station_data(third).unwrap();
            d.upgrades |= crate::track::upgrades::TERMINAL;
            assert_eq!(a.commit(Op::Station { node: third, data: Some(d) }, EditMode::free(false)), 0, "{}", a.issues());
        }
        assert_eq!(a.toggle_stop(l, third), 0, "{}", a.issues());
        let laid = t7352_waiting(&a);
        assert_eq!(laid.len(), if terminal { 2 } else { 1 }, "terminal {terminal}: {laid:?}");
        assert!(a.w.net.edit_from(l).running, "running, but for its own crossovers");
        t7352_assert_off_bypass_but(&a, l, &bypass, &laid);

        let second = station_at(&a, 1600.0, 0.0);
        assert_eq!(a.toggle_stop(l, second), 0, "{}", a.issues());
        assert_eq!(t7352_waiting(&a), laid, "nothing more laid (terminal {terminal})");
        t7352_assert_off_bypass_but(&a, l, &bypass, &laid);

        assert_eq!(a.finalize_line_crossovers(l)[0] as usize, laid.len());
        t7352_assert_off_bypass(&mut a, l, &bypass);
    }
}

/// A drawn crossover is not the line's own, however much quicker it is.
fn t7352_stop_edit_leaves_a_drawn_crossover_alone() {
    use crate::track::net::{CycleInput, View};
    use crate::track::wasm::test_util::draw_xo;
    let (mut a, l, bypass, third) = t7352_scene(true);
    let own = a.w.net.line_crossovers(l);
    // (longer than its own, so trains slow less on it)
    let drawn = draw_xo(&mut a, 265.0, -2.0, 385.0, 2.0);
    let quickest = CycleInput::line(&a.w.net, l, View::Quickest).and_then(|i| a.w.net.route_cycle(&i.runs())).unwrap();
    assert!(quickest.runs.iter().flatten().any(|&p| path_edge(p) == drawn), "Quickest turns on the drawn crossover");
    assert_eq!(a.toggle_stop(l, third), 0, "{}", a.issues());
    let first_turn = own.iter().copied().find(|&x| a.crossover_spot(x)[0] < 600.0).expect("its turn at First");
    let now = a.w.net.line_crossovers(l);
    assert!(now.contains(&first_turn) && !now.contains(&drawn));
    t7352_assert_off_bypass(&mut a, l, &bypass);
}

/// A new end whose turn passes an unbuilt station: the line runs, and the crossover it will need waits for the station.
fn t7352_new_end_past_a_blueprint_station_keeps_running() {
    for earlier_click in [false, true] {
        let (mut a, l, bypass) = t7380_bypass_scene(true, 80.0);
        let west = earlier_click.then(|| t7352_extend(&mut a, [0.0, -1000.0], "West", -600.0, None));
        let third = t7352_extend(&mut a, [2000.0, 3000.0], "Third", 2700.0, Some([2320.0, 2400.0]));
        let mid = t7339_place(&mut a, 2480.0, "Mid");
        let mut first_laid = vec![];
        if let Some(west) = west {
            assert_eq!(a.toggle_stop(l, west), 0, "{}", a.issues());
            first_laid = t7352_waiting(&a);
            assert_eq!(first_laid.len(), 1, "{first_laid:?}");
        }
        assert_eq!(a.toggle_stop(l, third), 0, "{}", a.issues());
        let waits: Vec<u32> = t7352_waiting(&a).into_iter().filter(|x| !first_laid.contains(x)).collect();
        assert_eq!(waits.len(), 1, "one crossover waits: {waits:?} (earlier click {earlier_click})");
        t7352_assert_off_bypass_but(&a, l, &bypass, &first_laid);
        if earlier_click {
            assert_eq!(a.finalize_line_crossovers(l)[0], 1.0, "the first click's is built");
            assert_eq!(t7352_waiting(&a), waits, "and the other still waits");
        }
        t7352_assert_off_bypass(&mut a, l, &bypass);
        t7339_construct_as_quoted(&mut a, &[], &[mid]);
        t7352_assert_off_bypass(&mut a, l, &bypass);
        assert!(t7339_is_built(&a, waits[0]), "built with the station");
    }
}

/// Where the player sets something unbuilt, or the line is new, the quickest route wins as before.
fn t7352_player_set_blueprint_and_new_lines_take_the_bypass() {
    let (mut a, l, bypass, _) = t7352_scene(true);
    assert_eq!(a.add_line_via(l, bypass[0], 0, 0.5), 0, "{}", a.issues());
    assert!(t7352_takes_bypass(&a, l, &bypass) && !a.w.net.line_constructed(l), "a waypoint on the bypass");

    let (mut a, l, bypass, _) = t7352_scene(true);
    let planned = t7339_place(&mut a, 1850.0, "Planned");
    assert_eq!(a.toggle_stop(l, planned), 0, "{}", a.issues());
    assert!(t7352_takes_bypass(&a, l, &bypass) && !a.w.net.line_constructed(l), "a blueprint stop");

    let (mut a, l, bypass, _) = t7352_scene(true);
    let stops = a.w.net.line_stops(l).to_vec();
    let new = a.new_line_id();
    assert_eq!(a.set_line_with_trains(new, &stops, 4, 2, 1, 4, 0x00ff00, "New".into()), 0, "{}", a.issues());
    assert!(t7352_takes_bypass(&a, new, &bypass), "a new line");
}

fn t7352_a_line_with_no_way_is_not_running() {
    use crate::track::wasm::test_util::scenes;
    let scenes::DoubleRing { mut a, st_a, st_b, st_c, st_d } = scenes::double_ring();
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &[st_a, st_b, st_c, st_d, st_a], 6, 4, 2, 0, 0, "Ring".into()), 0, "{}", a.issues());
    assert_eq!(a.set_line_one_way(l, true), 0, "{}", a.issues());
    assert!(a.w.net.edit_from(l).running);
    a.allow_invariant_breaks();
    a.w.net.line_path[l as usize] = Default::default();
    assert!(!a.w.net.edit_from(l).running, "a one-way loop with no stored path");

    let (mut a, l, bypass) = t7380_bypass_scene(true, 80.0);
    for e in bypass.into_iter().chain([edge_at(&a, 900.0, 260.0)]) {
        assert_eq!(a.delete_edge(e), 0, "{}", a.issues());
    }
    assert!(a.w.net.line_broken[l as usize] && !a.w.net.edit_from(l).running, "a broken line");
}

/// The turn round an end loop is offered on the track the click routes it on. The loop is quicker than turning back
/// where `quick`; otherwise only the blueprint bypass on the stem could make up for it.
fn t7352_loop_turn_is_offered_on_the_track_it_is_routed_on() {
    use crate::track::tests::{edge, edge_with, node, station, terminals_at_dead_ends, world};
    for quick in [true, false] {
        let mut w = world();
        let s = if quick { 0.5 } else { 1.0 };
        let n: Vec<u32> = [-6000.0, -4000.0, -3800.0, -1200.0, 1000.0 - 1000.0 * s, 1000.0].iter().map(|&x| node(&mut w, x, 0.0, 0)).collect();
        let k = node(&mut w, 1000.0 + 1000.0 * s, 750.0 * s, 0);
        edge(&mut w, n[0], n[1], &[], 0).unwrap();
        edge(&mut w, n[1], n[2], &[], 0).unwrap();
        edge(&mut w, n[2], n[3], &[(-3200.0, 0.0), (-3200.0, 2500.0), (-1800.0, 2500.0), (-1800.0, 0.0)], 0).unwrap();
        edge(&mut w, n[3], n[4], &[], 0).unwrap();
        edge(&mut w, n[4], n[5], &[], 0).unwrap();
        edge(&mut w, n[5], k, &[(1000.0 + 200.0 * s, 0.0)], 0).unwrap();
        edge(&mut w, k, n[5], &[(1000.0 + 1800.0 * s, 1500.0 * s), (1000.0 + 2500.0 * s, -750.0 * s), (1000.0 + 400.0 * s, 0.0)], 0).unwrap();
        for st in [n[0], n[1], n[4], k] {
            station(&mut w, st, 200);
        }
        terminals_at_dead_ends(&mut w);
        let mut a = crate::track::wasm::test_util::api_rich();
        a.w = w;
        let l = a.new_line_id();
        assert_eq!(a.set_line_with_trains(l, &[n[0], n[1], n[4]], 6, 4, 2, 0, 0, "L".into()), 0, "{}", a.issues());
        if a.blueprint_cost() > 0.0 {
            assert_eq!(a.construct_all(), 0, "{}", a.issues());
        }
        let bypass = [edge_with(&mut a.w, n[2], n[3], &[], 0, crate::track::tracks::Tracks::new(2), false).unwrap()];
        t7352_assert_off_bypass(&mut a, l, &bypass);
        let offered = a.stop_tiers(l).chunks_exact(3).any(|c| c[0] == n[4] as f64 && c[1] == 7.0);
        assert_eq!(offered, quick, "only a loop that saves time on built track");
        assert_eq!(a.turn_end(l, n[4]) == 0, quick, "{}", a.issues());
        t7352_assert_off_bypass(&mut a, l, &bypass);
    }
}

/// A one-way station both runs could serve: the way back passes it on slow built track, the way out only on quick
/// blueprint track.
fn t7352_a_one_way_station_is_served_the_way_built_track_does() {
    use crate::track::tests::{edge_with, node, single, station, world};
    let mut w = world();
    let n: Vec<u32> = [-2000.0, -400.0, 1000.0, 2000.0, 3400.0, 5000.0].iter().map(|&x| node(&mut w, x, 0.0, 0)).collect();
    let [s, mid, e] = [500.0, 1000.0, 1500.0].map(|y| node(&mut w, 1500.0, y, 0));
    for p in n.windows(2) {
        single(&mut w, p[0], p[1], &[], 0).unwrap();
    }
    let leg = [single(&mut w, s, mid, &[], 0).unwrap(), single(&mut w, mid, e, &[], 0).unwrap()];
    let slow = [
        single(&mut w, n[3], s, &[(1500.0, 0.0)], 0).unwrap(),
        single(&mut w, e, n[1], &[(1500.0, 1900.0), (200.0, 1900.0), (200.0, 0.0)], 0).unwrap(),
    ];
    for st in [n[0], mid, n[5]] {
        station(&mut w, st, 200);
    }
    let mut a = crate::track::wasm::test_util::api_no_auto();
    a.w = w;
    for x in leg {
        assert_eq!(a.set_edges_oneway(&[x], &[1]), 0, "{}", a.issues());
    }
    assert_eq!(a.set_edges_limit(&slow, 40), 0, "{}", a.issues());
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &[n[0], n[5]], 4, 2, 1, 0, 0, "L".into()), 0, "{}", a.issues());
    let one = || crate::track::tracks::Tracks::new(1);
    edge_with(&mut a.w, n[2], s, &[(1500.0, 0.0)], 0, one(), false).unwrap();
    edge_with(&mut a.w, e, n[4], &[(1500.0, 1900.0), (2800.0, 1900.0), (2800.0, 0.0)], 0, one(), false).unwrap();
    t7337_assert_runs_on_built_track(&mut a, l);
    let new = a.new_line_id();
    assert_eq!(a.set_line_with_trains(new, &[n[0], mid, n[5]], 4, 2, 1, 0, 0, "New".into()), 0, "{}", a.issues());
    let served = |a: &TrackApi, l: u32| [0, 1].map(|r| a.w.net.line_runs(l)[r].iter().any(|st| st.serves == mid));
    assert_eq!(served(&a, new), [true, false], "a new line takes the quicker drawn way");
    assert_eq!(a.add_stop(l, mid), 0, "{}", a.issues());
    assert_eq!(served(&a, l), [false, true], "served on the way back");
    t7337_assert_runs_on_built_track(&mut a, l);
}

/// A middle stop on one-way track whose way out stands at a joined station, all built, stays on built track through
/// `set_stops` (stops only) and a later edit (runs known). `[A, C]` on two built parts says no.
fn t7352_one_way_stop_with_a_stand_in_stays_on_built_track() {
    use crate::track::tests::{edge_with, node, single, station, world};
    let mut w = world();
    let n: Vec<u32> = [-2000.0, -400.0, 1000.0, 2000.0, 3400.0, 5000.0, 6600.0].iter().map(|&x| node(&mut w, x, 0.0, 0)).collect();
    let [s, mid, e] = [500.0, 1000.0, 1500.0].map(|y| node(&mut w, 1500.0, y, 0));
    let mate = node(&mut w, 1300.0, 1000.0, 0);
    for p in n.windows(2) {
        single(&mut w, p[0], p[1], &[], 0).unwrap();
    }
    let leg = [single(&mut w, s, mid, &[], 0).unwrap(), single(&mut w, mid, e, &[], 0).unwrap()];
    let slow = [
        single(&mut w, n[3], s, &[(1500.0, 0.0)], 0).unwrap(),
        single(&mut w, e, n[1], &[(1500.0, 1900.0), (200.0, 1900.0), (200.0, 0.0)], 0).unwrap(),
    ];
    let out = [
        single(&mut w, n[1], mate, &[(400.0, 0.0), (400.0, 1700.0), (1300.0, 1700.0)], 0).unwrap(),
        single(&mut w, mate, n[3], &[(1300.0, 0.0)], 0).unwrap(),
    ];
    for st in [n[0], mid, mate, n[5], n[6]] {
        station(&mut w, st, 200);
    }
    let mut a = crate::track::wasm::test_util::api_no_auto();
    a.w = w;
    for x in leg.into_iter().chain(out) {
        assert_eq!(a.set_edges_oneway(&[x], &[1]), 0, "{}", a.issues());
    }
    assert_eq!(a.set_edges_limit(&slow, 40), 0, "{}", a.issues());
    assert_eq!(a.join_station(mate, mid), 0, "{}", a.issues());
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &[n[0], n[5]], 4, 2, 1, 0, 0, "L".into()), 0, "{}", a.issues());
    let one = || crate::track::tracks::Tracks::new(1);
    edge_with(&mut a.w, n[2], s, &[(1500.0, 0.0)], 0, one(), false).unwrap();
    edge_with(&mut a.w, e, n[4], &[(1500.0, 1900.0), (2800.0, 1900.0), (2800.0, 0.0)], 0, one(), false).unwrap();
    t7337_assert_runs_on_built_track(&mut a, l);

    let stands_in = |a: &TrackApi| a.w.net.line_runs(l)[0].iter().any(|x| x.serves == mid && x.node == mate);
    assert_eq!(a.set_stops(l, &[n[0], mid, n[5]]), 0, "{}", a.issues());
    assert!(stands_in(&a), "the way out stands at the mate");
    t7337_assert_runs_on_built_track(&mut a, l);

    assert_eq!(a.toggle_stop(l, n[6]), 0, "{}", a.issues());
    assert!(stands_in(&a), "kept by a later edit");
    t7337_assert_runs_on_built_track(&mut a, l);

    // [A, C]: A' (joined to A) and C are on another built part
    let [a2, c] = [-2000.0, 1000.0].map(|x| node(&mut a.w, x, -200.0, 0));
    single(&mut a.w, a2, c, &[], 0).unwrap();
    for st in [a2, c] {
        station(&mut a.w, st, 200);
    }
    assert_eq!(a.join_station(a2, n[0]), 0, "{}", a.issues());
    let mut d = a.w.net.line_data(l).unwrap();
    d.stops = vec![n[0], c];
    d.circuit.set_runs(&a.w.net, [vec![], vec![]]);
    assert!(!a.w.net.edit_from(l).see(&a.w.net, &d).view.built_only, "[A, C]: no one built part");
}

/// `is_crossover_single` says no for a single-track bypass, which `stub_crossover` takes for one.
fn t7339_single_track_bypass_is_no_crossover() {
    use crate::track::wasm::test_util::{api_rich, at_node, draw_xo, ends};
    let mut a = api_rich();
    assert_eq!(route(&mut a, (0.0, 0.0), (600.0, 0.0), 1), 0, "{}", a.issues());
    let n600 = a.route_end();
    assert_eq!(a.add_route(&ends(at_node(&a, n600), free(1200.0, 0.0)), &[], 1, false), 0, "{}", a.issues());
    let n1200 = a.route_end();
    assert_eq!(a.add_route(&ends(at_node(&a, n1200), free(2000.0, 0.0)), &[], 1, false), 0, "{}", a.issues());
    let before = live(&a);
    assert_eq!(a.add_route(&ends(at_node(&a, n600), at_node(&a, n1200)), &[900.0, 140.0, 0.0, 0.0], 1, false), 0, "{}", a.issues());
    let bypass: Vec<u32> = live(&a).into_iter().filter(|e| !before.contains(e)).collect();
    assert!(!bypass.is_empty() && bypass.iter().all(|&e| !a.w.net.is_crossover_single(e)));

    let (mut a, _) = t7339_scene(false);
    let drawn = draw_xo(&mut a, 1000.0, -2.0, 1080.0, 2.0);
    assert!(a.w.net.is_crossover_single(drawn), "a drawn crossover is one");
}

#[test]
fn t7694_a_tram_curve_goes_down_to_15_m() {
    let mut a = api();
    a.set_route_kind(3);
    let (corner, corner_from) = ([0.0, 0.0, 0.0, 0.0], |leg: f64| [free(-leg, 0.0), free(0.0, 100.0)].concat());
    assert_ne!(a.add_route(&corner_from(14.0), &corner, 1, false), 0);
    assert_eq!(a.issue_kinds(), "Geom:RadiusTooSmall");
    assert_eq!(a.add_route(&corner_from(15.0), &corner, 1, false), 0, "{}", a.issues());
    super::crossover_tests::t8090_a_drawn_crossover_fits_the_kind_it_is_laid_as();
}

/// The game's planned crossovers.
fn planned(a: &TrackApi) -> Vec<u32> {
    live(a).into_iter().filter(|&xo| a.w.net.is_blueprint_turnback(xo)).collect()
}

/// `edit` leaves `left` of the game's planned crossovers, by a click and after its undo and redo, each byte as it was.
#[track_caller]
fn t8438_leaves(a: &mut TrackApi, left: usize, edit: impl Fn(&mut TrackApi) -> u32) {
    let bytes = |a: &TrackApi| crate::track::save::encode(&a.w.net);
    a.settle_owed();
    let (before, had) = (bytes(a), planned(a));
    assert_eq!(edit(a), 0, "{}", a.issues());
    let after = bytes(a);
    assert_eq!(planned(a).len(), left, "of {had:?}");
    assert!(a.w.net.unused_planned(&planned(a), None).is_empty());
    assert_eq!(a.undo(), 0, "{}", a.issues());
    assert!(bytes(a) == before && planned(a) == had, "one undo brings all back");
    assert_eq!(a.redo(), 0, "{}", a.issues());
    assert!(bytes(a) == after, "its redo takes them off");
}

/// `t8438_leaves`, and a hover shows the same.
#[track_caller]
fn t8438_leaves_on_hover_too(a: &mut TrackApi, left: usize, edit: impl Fn(&mut TrackApi) -> u32) {
    // (the map as shown: the numbers a hover gives new track ends differ)
    let shown = |a: &TrackApi| {
        let pieces: Vec<_> = live(a).into_iter().map(|e| (e, a.w.net.edge_len[e as usize], a.w.net.edge_built[e as usize])).collect();
        let lines = (0..a.w.net.line_count() as u32).filter(|&l| a.w.net.line_ok(l));
        (pieces, lines.map(|l| (l, a.w.net.stored_paths(l).map(<[_]>::to_vec), a.line_broken(l))).collect::<Vec<_>>(), a.w.net.blueprint_cost_items())
    };
    a.settle_owed();
    let before = crate::track::save::encode(&a.w.net);
    let hover = a.dry(true, |a| (edit(a), shown(a))).value;
    assert!(crate::track::save::encode(&a.w.net) == before, "the hover left something");
    t8438_leaves(a, left, edit);
    assert_eq!(hover, (0, shown(a)));
}

/// A planned crossover the game laid goes in the edit after which no line runs over it, turns back over it or waits for it.
fn t8438_unused_crossovers_go() {
    use crate::track::upgrades::TERMINAL;
    use crate::track::wasm::test_util::{api_rich, at_node, auto_off, draw_xo, free, node_near, scenes};
    // Built double track in three pieces with a station near each end, and lines between them whose crossovers are planned.
    let scene = |lines: usize| {
        let mut a = api_rich();
        assert_eq!(route(&mut a, (0.0, 0.0), (2400.0, 0.0), 2), 0, "{}", a.issues());
        for x in [2600.0, 5000.0] {
            let from = node_near(&a, if x < 3000.0 { 2400.0 } else { 2600.0 }, 0.0);
            assert_eq!(a.add_route(&[at_node(&a, from), free(x, 0.0)].concat(), &[], 2, false), 0, "{}", a.issues());
        }
        let stations = [500.0, 4500.0].map(|x| {
            let e = edge_at(&a, x, 0.0);
            assert_eq!(a.add_station_as(3, e, x, 0.0, 80, format!("S{x}"), scenes::TEMPLATE_SIDE, 2, x, 0.0), 0, "{}", a.issues());
            station_at(&a, x, 0.0)
        });
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        let lines: Vec<u32> = (0..lines).map(|i| {
            let l = a.new_line_id();
            assert_eq!(a.set_line_with_trains(l, &stations, 4, 2, 1, 4, 0xff4400, format!("L{i}")), 0, "{}", a.issues());
            l
        }).collect();
        assert_eq!(planned(&a).len(), if lines.is_empty() { 0 } else { 2 }, "one at each end");
        (a, stations, lines)
    };

    // Two lines share them: they go with the second. One the player drew stays.
    let (mut a, _, lines) = scene(2);
    let drawn = draw_xo(&mut a, 2700.0, -2.0, 2780.0, 2.0);
    t8438_leaves_on_hover_too(&mut a, 2, |a| a.remove_line(lines[0]));
    t8438_leaves_on_hover_too(&mut a, 0, |a| a.remove_line(lines[1]));
    assert!(a.w.net.edge_ok(drawn) && !a.w.net.edge_built[drawn as usize]);

    // New track that lets the line reach both stations from their other sides, over crossovers drawn there.
    let mut a = api_rich();
    assert_eq!(route(&mut a, (0.0, 0.0), (2000.0, 0.0), 2), 0, "{}", a.issues());
    let from = at_node(&a, node_near(&a, 2000.0, 0.0));
    let long = [6000.0, 0.0, 0.0, 0.0, 6000.0, 3000.0, 0.0, 0.0];
    assert_eq!(a.add_route(&[from, free(0.0, 3000.0)].concat(), &long, 2, false), 0, "{}", a.issues());
    let stations = [0.0, 3000.0].map(|y| {
        let e = edge_at(&a, 1000.0, y);
        assert_eq!(a.add_station_as(3, e, 1000.0, y, 80, format!("S{y}"), scenes::TEMPLATE_SIDE, 2, 1000.0, y), 0, "{}", a.issues());
        station_at(&a, 1000.0, y)
    });
    for y in [0.0, 3000.0] {
        for side in [-2.0, 2.0] {
            let x = 700.0 + 50.0 * side;
            let (e0, e1) = (edge_at(&a, x, y), edge_at(&a, x + 80.0, y));
            a.set_route_join(&[x, y - side, x + 80.0, y + side]);
            let ends = [2.0, e0 as f64, x, y - side, 0.0, 2.0, e1 as f64, x + 80.0, y + side, 0.0];
            assert_eq!(a.add_route(&ends, &[], 1, false), 0, "{}", a.issues());
        }
    }
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &stations, 4, 2, 1, 4, 0xff4400, "L".into()), 0, "{}", a.issues());
    let ends = [0.0, 3000.0].map(|y| at_node(&a, node_near(&a, 0.0, y))).concat();
    t8438_leaves_on_hover_too(&mut a, 0, |a| a.add_route(&ends, &[-1000.0, 0.0, 0.0, 0.0, -1000.0, 3000.0, 0.0, 0.0], 2, false));

    // The track between deleted and drawn again: laid again with automatic crossovers on, offered with them off.
    for on in [true, false] {
        let (mut a, _, lines) = scene(1);
        if !on {
            auto_off(&mut a);
        }
        t8438_leaves_on_hover_too(&mut a, 0, |a| a.delete_edge(edge_at(a, 2500.0, 0.0)));
        assert!(a.line_broken(lines[0]));
        let ends = [2400.0, 2600.0].map(|x| at_node(&a, node_near(&a, x, 0.0))).concat();
        t8438_leaves(&mut a, if on { 2 } else { 0 }, |a| a.add_route(&ends, &[], 2, false));
        assert_eq!(a.line_broken(lines[0]), !on);
    }

    // A Terminal turned off takes the second platform's crossover with it, at a station still planned.
    let (mut a, [_, east], _) = scene(0);
    let e = edge_at(&a, 1500.0, 0.0);
    assert_eq!(a.add_station_as(3, e, 1500.0, 0.0, 80, "End".into(), scenes::TEMPLATE_SIDE, 2, 1500.0, 0.0), 0, "{}", a.issues());
    let end = station_at(&a, 1500.0, 0.0);
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &[end, east], 4, 2, 1, 4, 0xff4400, "L".into()), 0, "{}", a.issues());
    let one = planned(&a).len();
    assert_eq!(a.set_station_upgrade(&[end], TERMINAL, true), 0, "{}", a.issues());
    crate::track::wasm::test_util::light_all_ends(&mut a);
    assert_eq!(planned(&a).len(), one + 1);
    t8438_leaves_on_hover_too(&mut a, one, |a| a.set_station_upgrade(&[end], TERMINAL, false));

    // A Terminal whose two tracks run apart for a stretch, each on its own, before they meet the double track: the line, its
    // own crossovers built, comes in and goes out over one, and only the other leads its second platform to the planned
    // crossover, which goes when the piece there that no train runs on is deleted.
    let mut a = api_rich();
    for x in [1000.0, 1650.0] {
        assert_eq!(route(&mut a, (x, 0.0), (if x < 1200.0 { 1400.0 } else { 5000.0 }, 0.0), 2), 0, "{}", a.issues());
    }
    let ends = [1400.0, 1650.0].map(|x| at_node(&a, node_near(&a, x, 0.0))).concat();
    for y in [2.0, -2.0] {
        a.set_route_join(&[1400.0, y, 1650.0, y]);
        assert_eq!(a.add_route(&ends, &[1525.0, 6.0 * y, 60.0, 0.0], 1, false), 0, "{}", a.issues());
    }
    a.set_route_join(&[]);
    let apart = [12.0, -12.0].map(|y| edge_at(&a, 1525.0, y));
    crate::track::wasm::test_util::set_ways_here(&mut a, &apart.map(|e| (e, 0, 3)));
    let stations = [1340.0, 4500.0].map(|x| {
        let e = edge_at(&a, x, 0.0);
        assert_eq!(a.add_station_as(3, e, x, 0.0, 80, format!("S{x}"), scenes::TEMPLATE_SIDE, 2, x, 0.0), 0, "{}", a.issues());
        station_at(&a, x, 0.0)
    });
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &stations, 4, 2, 1, 4, 0xff4400, "L".into()), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert!(planned(&a).is_empty());
    // (with them on, a Terminal turned on at a built station gets its crossovers built)
    auto_off(&mut a);
    assert_eq!(a.set_station_upgrade(&[stations[0]], TERMINAL, true), 0, "{}", a.issues());
    a.set_auto_crossovers(true);
    crate::track::wasm::test_util::light_all_ends(&mut a);
    let paths = a.w.net.stored_paths(l).map(|p| p.iter().map(|&p| path_edge(p)).collect::<Vec<_>>());
    let at_end = a.w.net.node_ports[node_near(&a, 1400.0, 0.0) as usize].ends().iter().map(|&c| c >> 1);
    let throat: Vec<u32> = at_end.filter(|e| !paths.concat().contains(e)).collect();
    assert_eq!((planned(&a).len(), throat.len()), (1, 1), "{paths:?}, throat {throat:?}, planned {:?}, crossovers {:?}, {:?}", planned(&a), a.w.net.line_crossovers(l), a.end_ways(l));
    t8438_leaves_on_hover_too(&mut a, 0, |a| a.delete_edge(throat[0]));

    // Construct charges what it quotes, once one has gone and the track it cut is whole.
    let (mut a, stations, lines) = scene(1);
    let quote = |a: &mut TrackApi| a.blueprint_quote()[1..].chunks(7).map(|r| r[6]).sum::<f64>();
    let with = quote(&mut a);
    let drawn = draw_xo(&mut a, 2700.0, -2.0, 2780.0, 2.0);
    t8438_leaves_on_hover_too(&mut a, 0, |a| a.remove_line(lines[0]));
    assert_eq!(a.delete_edge(drawn), 0, "{}", a.issues());
    assert!(with > 0.0 && quote(&mut a) == 0.0);
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &stations, 4, 2, 1, 4, 0xff4400, "L".into()), 0, "{}", a.issues());
    let (quoted, cash) = (quote(&mut a), a.cash());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert!((cash - a.cash() - quoted).abs() < 1e-6 && quoted > 0.0, "{quoted}");

    // A save that holds one no line needs: the load takes it off, and leaves the rest.
    let (mut a, ..) = scene(1);
    let left = draw_xo(&mut a, 2700.0, -2.0, 2780.0, 2.0);
    let own = draw_xo(&mut a, 2900.0, -2.0, 2980.0, 2.0);
    a.w.net.placed_turnbacks.insert((left, a.w.net.edge_recs[left as usize].recs()[0].end[0]));
    let bytes = a.save();
    let mut b = api_rich();
    assert!(b.load(&bytes));
    assert_eq!(planned(&b).len(), 2);
    assert!(live(&b).iter().any(|&e| (b.crossover_spot(e)[0] - a.crossover_spot(own)[0]).abs() < 1.0), "the player's own");
    assert!(!b.can_undo());

    // One that holds a line stopped by missing track: with automatic crossovers off its crossovers stay, and the line runs
    // once the track is drawn again. With them on they go, and are laid again with the track.
    let (mut a, ..) = scene(1);
    let marks = std::mem::take(&mut a.w.net.placed_turnbacks);
    assert_eq!(a.delete_edge(edge_at(&a, 2500.0, 0.0)), 0, "{}", a.issues());
    a.w.net.placed_turnbacks = marks;
    assert_eq!(planned(&a).len(), 2, "as an older version left it");
    let bytes = a.save();
    for on in [false, true] {
        let mut b = api_rich();
        if !on {
            auto_off(&mut b);
        }
        assert!(b.load(&bytes));
        assert_eq!((planned(&b).len(), b.line_broken(0)), (if on { 0 } else { 2 }, true));
        let ends = [2400.0, 2600.0].map(|x| at_node(&b, node_near(&b, x, 0.0))).concat();
        assert_eq!(b.add_route(&ends, &[], 2, false), 0, "{}", b.issues());
        assert_eq!((planned(&b).len(), b.line_broken(0)), (2, false));
    }
}

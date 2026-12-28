//! T-7505: a line that runs through an inactive city doesn't run, keeps its route, timetable and trains, and comes back.
//! T-7662: what is built there costs nothing to keep, in the whole upkeep and in the lines' shares alike.

use crate::track::inactive::ask;
use crate::track::params::{upkeep_rates, ECONOMY, UPKEEP_GROUND_KM};
use crate::track::upgrades::{UPKEEP_SHARE, WAITING_ROOM, WAITING_ROOM_COST};
use crate::track::wasm::test_util::{api_rich, scenes::{chain, double_line, station_named, straight}};
use crate::track::wasm::TrackApi;
use std::cell::RefCell;
use std::rc::Rc;

/// No later test on this thread keeps this one's inactive city.
struct Reset;
impl Drop for Reset {
    fn drop(&mut self) { ask(None); }
}

/// `save` loaded with everything east of `x` in an inactive city.
fn load(save: &[u8], x: Option<f64>) -> TrackApi {
    load_between(save, x.map(|x| [x, f64::INFINITY]))
}

/// `save` loaded with everything between two x in an inactive city.
fn load_between(save: &[u8], x: Option<[f64; 2]>) -> TrackApi {
    ask(x.map(|[from, to]| Box::new(move |at, _| at > from && at < to) as Box<dyn Fn(f64, f64) -> bool>));
    let mut a = api_rich();
    assert!(a.load(save));
    a
}

fn runs(a: &TrackApi, l: u32) -> [bool; 2] {
    let s = &a.w.svc.lines[l as usize];
    [s.built, s.running]
}

fn fleet(a: &mut TrackApi) -> Vec<u32> { a.fleet_needed() }

fn as_it_is(a: &TrackApi, l: u32) -> String {
    let (n, s, i) = (&a.w.net, &a.w.svc.lines[l as usize], l as usize);
    format!("{:?}", (n.line_stops(l), n.line_path(l), n.line_tph[i], n.line_trains[i], n.line_auto[i], s.trains, s.round_trip, s.cars))
}

fn stops_and_comes_back(a: TrackApi, l: u32, x: f64) {
    let save = a.save();
    let mut on = load(&save, None);
    let was = as_it_is(&on, l);
    assert_eq!(runs(&on, l), [true, true]);
    let whole = on.upkeep(); // (read before the next load changes what is inactive)
    let mut off = load(&save, Some(x));
    assert_eq!(runs(&off, l), [true, false]);
    assert_eq!(off.w.net.line_stops(l), on.w.net.line_stops(l));
    assert_eq!(off.w.net.line_path(l), on.w.net.line_path(l));
    assert!(off.upkeep()[0] < whole[0]);
    assert!(fleet(&mut off).iter().sum::<u32>() > 0);
    let mut back = load(&off.save(), None);
    assert_eq!(runs(&back, l), [true, true]);
    assert_eq!(as_it_is(&back, l), was);
    assert_eq!(back.upkeep(), whole);
}

#[test]
fn a_line_into_an_inactive_city_stops_and_comes_back_as_it_was() {
    let _r = Reset;
    let s = double_line();
    stops_and_comes_back(s.a, s.line, 2000.0);
}

#[test]
fn a_line_set_by_headway_comes_back_as_it_was() {
    let _r = Reset;
    let mut s = double_line();
    assert_eq!(s.a.set_auto_headway(s.line, 180, 300, 600), 0, "{}", s.a.issue_text());
    stops_and_comes_back(s.a, s.line, 2000.0);
}

#[test]
fn a_bus_and_a_ferry_stop_and_come_back() {
    let _r = Reset;
    let mut a = api_rich();
    let b = a.new_line_id();
    assert_eq!(a.set_bus_line(b, &[0.0, 0.0, 1.0, 5200.0, 0.0, 1.0, 6000.0, 0.0, 1.0], 480, 600, 1200, 30.0, 120.0, 0, "B".into()), 0, "{}", a.issue_text());
    assert_eq!(a.construct_line(b), 0, "{}", a.issue_text());
    stops_and_comes_back(a, b, 5000.0);

    ask(None);
    let mut a = api_rich();
    let ports = [0.0, 8000.0].map(|x| {
        assert_eq!(a.add_port(x, -100.0, x, 0.0, "P".into()), 0, "{}", a.issue_text());
        a.last_port()
    });
    let f = a.new_line_id();
    let port = crate::track::ferry::K_PORT as f64;
    assert_eq!(a.set_ferry_line(f, &ports, &[0.0, 0.0, port, 7.0, 8000.0, 0.0, port, 7.0], 900, 1200, 1800, 60.0, 300.0, 0, "F".into()), 0, "{}", a.issue_text());
    assert_eq!(a.construct_line(f), 0, "{}", a.issue_text());
    stops_and_comes_back(a, f, 5000.0);
}

#[test]
fn undoing_a_stop_in_an_inactive_city_leaves_the_line_running() {
    let _r = Reset;
    let mut s = double_line();
    let l = s.a.new_line_id();
    let set = |a: &mut TrackApi, stops: &[u32]| assert_eq!(a.set_line_with_trains(l, stops, 2, 2, 1, 30.0, 180.0, 0, 0, "Two".into()), 0, "{}", a.issue_text());
    set(&mut s.a, &[s.west, s.mid]);
    assert_eq!(s.a.construct_all(), 0, "{}", s.a.issue_text());
    let save = s.a.save();
    // (East's city, then one between Mid and East, so the added stop is beyond it)
    for city in [[2000.0, f64::INFINITY], [2000.0, 2690.0]] {
        let mut a = load_between(&save, Some(city));
        assert_eq!(runs(&a, l), [true, true], "{city:?}");
        let was = as_it_is(&a, l);
        // (a load numbers the nodes again)
        let stops = ["West", "Mid", "East"].map(|name| station_named(&a, name));
        set(&mut a, &stops);
        a.settle_owed(); // an edit answers before its services are worked out
        assert_eq!(runs(&a, l), [true, false], "{city:?}");
        assert_eq!(a.undo(), 0, "{}", a.issue_text());
        a.settle_owed();
        assert_eq!(runs(&a, l), [true, true]);
        assert_eq!(as_it_is(&a, l), was);
    }
}

/// Two lines fill one double track between them. While the long one is inactive the short one's trains wait less, so its
/// saved rate goes up; loaded active again, neither may be set to fewer trains or a longer headway than at the start.
/// The long one's trains stay reserved all through; the short one, on a headway, may need fewer meanwhile.
#[test]
fn two_lines_on_full_track_keep_their_trains_through_an_inactive_spell() {
    let _r = Reset;
    for by_headway in [false, true] {
        let mut s = straight(2, 18000.0, &[(500.0, "West"), (9000.0, "Mid"), (17000.0, "East")]);
        let [long, short] = [("Long", vec![0, 1, 2]), ("Short", vec![0, 1])].map(|(name, at)| {
            let (l, stops) = (s.a.new_line_id(), at.iter().map(|&k: &usize| s.stations[k]).collect::<Vec<u32>>());
            assert_eq!(s.a.set_line_with_trains(l, &stops, 1, 1, 1, 30.0, 180.0, 0, 0, name.into()), 0, "{}", s.a.issue_text());
            l
        });
        assert_eq!(s.a.construct_all(), 0, "{}", s.a.issue_text());
        // (the first headway only switches a line from counts, keeping its trains)
        for (l, trains, headway) in [(short, 3, 900), (long, 40, 120)] {
            for _ in 0..2 {
                let r = if by_headway { s.a.set_line_row_headways(l, vec![headway; 3]) } else { s.a.set_line_row_trains(l, vec![trains; 3]) };
                assert_eq!(r, 0, "{}", s.a.issue_text());
            }
        }
        s.a.settle_owed();
        let set = |a: &TrackApi| [long, short].map(|l| (a.line_row_trains(l), a.line_row_headways(l)));
        let start = set(&s.a);
        assert!(start.iter().all(|x| x.0[0] > 1), "both run: {start:?}");
        assert!(if by_headway { start[0].1[0] > 120 } else { start[0].0[0] < 40 }, "the track is full: {start:?}");
        let rates = |a: &TrackApi| [long, short].map(|l| a.w.net.line_tph[l as usize]);

        let off = load(&s.a.save(), Some(13000.0));
        assert_eq!([long, short].map(|l| runs(&off, l)), [[true, false], [true, true]]);
        let back = load(&off.save(), None);
        let again = load(&back.save(), None);
        let during = set(&off);
        assert_eq!(during[0], start[0], "inactive, by headway {by_headway}");
        assert_eq!(during[1].1, start[1].1, "the short line's headways, by headway {by_headway}");
        assert!(during[1].0[0] > 0 && (by_headway || during[1].0 == start[1].0), "{during:?}, at the start {start:?}");
        for (when, a) in [("active again", &back), ("loaded once more", &again)] {
            assert_eq!(set(a), start, "{when}, by headway {by_headway}: an hour {:?}, at the start {:?}", rates(a), rates(&s.a));
        }
    }
}

#[test]
fn an_inactive_line_takes_no_room_on_shared_track_and_keeps_its_trains() {
    let _r = Reset;
    let mut s = double_line();
    let l = s.a.new_line_id();
    assert_eq!(s.a.set_line_with_trains(l, &[s.west, s.mid], 2, 2, 1, 30.0, 180.0, 0, 0, "Two".into()), 0, "{}", s.a.issue_text());
    assert_eq!(s.a.construct_all(), 0, "{}", s.a.issue_text());
    let shared = s.a.save();
    let (mut on, mut off) = (load(&shared, None), load(&shared, Some(2000.0)));
    assert_eq!(fleet(&mut off), fleet(&mut on));
    // the same network with no trains on the line that stopped
    let mut alone = load(&shared, None);
    assert_eq!(alone.set_train_counts(s.line, 0, 0, 0), 0, "{}", alone.issue_text());
    let (got, want) = (&off.w.svc.lines[l as usize], &alone.w.svc.lines[l as usize]);
    assert_eq!((got.delay, got.round_trip, got.trains), (want.delay, want.round_trip, want.trains));
}

fn near(a: f64, b: f64) -> bool { (a - b).abs() < 1e-9 }

/// The upkeep, checked: every line's share and the rest add up to it, kept and worked out from nothing.
fn upkeep(a: &mut TrackApi) -> Vec<f64> {
    const HOURS: [f64; 5] = [4.0, 6.0, 4.0, 4.0, 6.0];
    a.settle_owed();
    let up = a.upkeep();
    for shares in [a.line_upkeep_periods(&HOURS), a.line_upkeep(&HOURS)] {
        let sum: f64 = shares.chunks_exact(2).map(|p| p[1]).sum();
        assert!(near(sum, up[0]), "{shares:?} {up:?}");
    }
    assert_eq!(a.kept_check(&HOURS), "");
    up
}

fn share(a: &mut TrackApi, l: u32) -> f64 {
    a.line_upkeep_periods(&[4.0, 6.0, 4.0, 4.0, 6.0]).chunks_exact(2).find(|p| p[0] == l as f64).map_or(0.0, |p| p[1])
}

#[test]
fn a_line_through_an_inactive_city_stops() {
    let _r = Reset;
    // (track in pieces 2 km long, a station at each end)
    let mut s = chain(api_rich(), None);
    let l = s.a.new_line_id();
    assert_eq!(s.a.set_line_with_trains(l, &s.stations, 4, 2, 1, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", s.a.issue_text());
    assert_eq!(s.a.construct_all(), 0, "{}", s.a.issue_text());
    let save = s.a.save();
    let mut on = load(&save, None);
    let (whole, own, was) = (upkeep(&mut on), share(&mut on, l), as_it_is(&on, l));
    assert_eq!(runs(&on, l), [true, true]);
    let mut off = load_between(&save, Some([2500.0, 5500.0]));
    assert_eq!(runs(&off, l), [true, false]);
    let up = upkeep(&mut off);
    let there = 4.0 * (UPKEEP_GROUND_KM - crate::track::params::TrackKind::Regular.spec().upkeep_cut) * ECONOMY / 1e6;
    assert!(own > 0.0 && share(&mut off, l) == 0.0 && near(whole[0] - up[0], there) && near(whole[3] - up[3], 4.0), "{own} {whole:?} {up:?}");
    let mut back = load(&off.save(), None);
    assert_eq!((runs(&back, l), as_it_is(&back, l), upkeep(&mut back)), ([true, true], was, whole));

    // a city that holds no piece's middle; the load asks once about each piece, though trains cross it both ways
    let asked = Rc::new(RefCell::new(Vec::new()));
    let seen = asked.clone();
    ask(Some(Box::new(move |x, _| { seen.borrow_mut().push(x); x > 3100.0 && x < 4900.0 })));
    let mut past = api_rich();
    assert!(past.load(&save));
    assert_eq!(runs(&past, l), [true, true]);
    // (clear of the crossovers at the ends)
    let mut middles: Vec<f64> = asked.borrow().iter().map(|x| x.round()).filter(|&x| x > 1000.0 && x < 7000.0).collect();
    middles.sort_by(f64::total_cmp);
    assert_eq!(middles, [1133.0, 3000.0, 5000.0, 6867.0], "{:?}", asked.borrow());

    ask(Some(Box::new(|x, _| x > 2500.0 && x < 5500.0)));
    let stop = off.w.net.line_stops(l)[0];
    assert_eq!(off.set_station_upgrade(&[stop], WAITING_ROOM, true), 0, "{}", off.issue_text());
    let room = WAITING_ROOM_COST * UPKEEP_SHARE;
    assert!(near(upkeep(&mut off)[0], up[0] + room) && share(&mut off, l) == 0.0);

    // a city with only the middle (2021) of the piece under Mid (1500): the line past it stops, one that ends at Mid runs
    let mut s = double_line();
    let short = s.a.new_line_id();
    assert_eq!(s.a.set_line_with_trains(short, &[s.west, s.mid], 2, 2, 1, 30.0, 180.0, 0, 0, "S".into()), 0, "{}", s.a.issue_text());
    assert_eq!(s.a.construct_all(), 0, "{}", s.a.issue_text());
    let border = load_between(&s.a.save(), Some([2010.0, 2030.0]));
    assert_eq!([s.line, short].map(|l| runs(&border, l)), [[true, false], [true, true]]);
}

#[test]
fn a_bus_through_an_inactive_city_pays_nothing_for_its_road_there() {
    let _r = Reset;
    let mut a = api_rich();
    let route = |xs: &[f64]| xs.iter().flat_map(|&x| [x, 0.0, 1.0]).collect::<Vec<f64>>();
    let bus = |a: &mut TrackApi, xs: &[f64]| {
        let l = a.new_line_id();
        assert_eq!(a.set_bus_line(l, &route(xs), 480, 600, 1200, 30.0, 120.0, 0, "B".into()), 0, "{}", a.issue_text());
        assert_eq!(a.set_bus_hand(l), 0, "{}", a.issue_text());
        l
    };
    // (by hand, so it stops only at its ends)
    let l = bus(&mut a, &[0.0, 3000.0, 5000.0, 8000.0]);
    assert_eq!(a.construct_line(l), 0, "{}", a.issue_text());
    let save = a.save();
    let mut on = load(&save, None);
    let (whole, own) = (upkeep(&mut on), share(&mut on, l));
    assert_eq!(on.bus_paid_share(l), 1.0);
    let mut off = load_between(&save, Some([3500.0, 4500.0]));
    assert_eq!(runs(&off, l), [true, true]);
    let up = upkeep(&mut off);
    assert!(near(off.bus_paid_share(l), 0.75) && near(share(&mut off, l), 0.75 * own), "{} {own}", off.bus_paid_share(l));
    assert!(near(up[5], 0.75 * whole[5]) && near(up[6], 0.75 * whole[6]), "{up:?} {whole:?}");
    let planned = bus(&mut off, &[0.0, 3000.0, 5000.0]);
    assert!(near(off.bus_paid_share(planned), 0.6), "a planned route's share is known for the Build tab");
    // the same road cut in other places: its long piece has its middle outside the city
    assert_eq!(off.set_bus_route(l, &route(&[0.0, 3000.0, 8000.0])), 0, "{}", off.issue_text());
    let up = upkeep(&mut off);
    assert!(near(up[5], whole[5]) && near(share(&mut off, l), own), "{up:?} {whole:?}");
}

#[test]
fn a_station_in_an_inactive_city_and_its_half_of_a_passage_cost_nothing() {
    let _r = Reset;
    let mut s = straight(2, 3000.0, &[(500.0, "West"), (1400.0, "East")]);
    assert_eq!(s.a.construct_all(), 0, "{}", s.a.issue_text());
    let [west, east] = [s.stations[0], s.stations[1]];
    assert_eq!(s.a.set_station_upgrade(&[east], WAITING_ROOM, true), 0, "{}", s.a.issue_text());
    let half = s.a.passage_cost(west, east) / 2.0 * UPKEEP_SHARE;
    assert_eq!(s.a.link_stations(west, east), 0, "{}", s.a.issue_text());
    let (room, station) = (WAITING_ROOM_COST * UPKEEP_SHARE, upkeep_rates().station * ECONOMY / 1e6);
    let save = s.a.save();
    let up = upkeep(&mut load(&save, None));
    assert!(up[4] == 2.0 && near(up[9], room + 2.0 * half) && near(up[2], 2.0 * station + up[9]), "{up:?}");
    let mut off = load(&save, Some(1000.0));
    let up = upkeep(&mut off);
    assert!(up[4] == 1.0 && near(up[9], half) && near(up[2], station + half), "{up:?}");
    let west = station_named(&off, "West");
    assert_eq!(off.set_station_upgrade(&[west], WAITING_ROOM, true), 0, "{}", off.issue_text());
    assert!(near(upkeep(&mut off)[9], half + room));
}

#[test]
fn a_building_with_no_constructed_station_costs_nothing_in_an_inactive_city() {
    let _r = Reset;
    let mut s = straight(2, 3000.0, &[(500.0, "West"), (1500.0, "East")]);
    assert_eq!(s.a.construct_all(), 0, "{}", s.a.issue_text());
    assert_eq!(s.a.add_building(&[1480.0, -40.0, 1520.0, -40.0, 1520.0, 40.0, 1480.0, 40.0], "Hall".into()), 0, "{}", s.a.issue_text());
    let hall = s.a.building_charge() * UPKEEP_SHARE;
    // (a building goes up only at a constructed station, and stays when the station goes)
    assert_eq!(s.a.remove_station(s.stations[1]), 0, "{}", s.a.issue_text());
    assert!(hall > 0.0);
    let save = s.a.save();
    assert!(near(upkeep(&mut load(&save, None))[9], hall));
    let mut off = load(&save, Some(1200.0));
    assert_eq!(upkeep(&mut off)[9], 0.0);
}

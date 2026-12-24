//! T-7505: a line that stops in an inactive city doesn't run, keeps its route, timetable and trains, and comes back.

use crate::track::inactive::ask;
use crate::track::wasm::test_util::{api_rich, scenes::{double_line, station_named, straight}};
use crate::track::wasm::TrackApi;

/// No later test on this thread keeps this one's inactive city.
struct Reset;
impl Drop for Reset {
    fn drop(&mut self) { ask(None); }
}

/// `save` loaded with everything east of `x` in an inactive city.
fn load(save: &[u8], x: Option<f64>) -> TrackApi {
    ask(x.map(|x| Box::new(move |at, _| at > x) as Box<dyn Fn(f64, f64) -> bool>));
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
    let mut off = load(&save, Some(x));
    assert_eq!(runs(&off, l), [true, false]);
    assert_eq!(off.w.net.line_stops(l), on.w.net.line_stops(l));
    assert_eq!(off.w.net.line_path(l), on.w.net.line_path(l));
    assert_eq!(off.upkeep(), on.upkeep());
    assert!(fleet(&mut off).iter().sum::<u32>() > 0);
    let back = load(&off.save(), None);
    assert_eq!(runs(&back, l), [true, true]);
    assert_eq!(as_it_is(&back, l), was);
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
    assert_eq!(a.set_bus_line(b, &[0.0, 0.0, 1.0, 6000.0, 0.0, 1.0], 480, 600, 1200, 30.0, 120.0, 0, "B".into()), 0, "{}", a.issue_text());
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
    let mut a = load(&s.a.save(), Some(2000.0));
    assert_eq!(runs(&a, l), [true, true]);
    let was = as_it_is(&a, l);
    // (a load numbers the nodes again)
    let stops = ["West", "Mid", "East"].map(|name| station_named(&a, name));
    set(&mut a, &stops);
    a.settle_owed(); // an edit answers before its services are worked out
    assert_eq!(runs(&a, l), [true, false]);
    assert_eq!(a.undo(), 0, "{}", a.issue_text());
    a.settle_owed();
    assert_eq!(runs(&a, l), [true, true]);
    assert_eq!(as_it_is(&a, l), was);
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

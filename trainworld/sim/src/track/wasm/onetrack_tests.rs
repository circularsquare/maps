use super::*;
use crate::track::capacity::ResKind;
use std::f64::consts::PI;

/// An 8 km straight run of `tracks` west to east, stations S0 and S1 1 km from its ends, and Mid at 4
/// km: one-track with its platform on the track nearer (4000, `side_y`) when `side_y` is set. Built
/// when `built`.
fn run(right_hand: bool, tracks: u8, side_y: Option<f64>, built: bool) -> (TrackApi, [u32; 3]) {
    let mut a = TrackApi::new(-73.985, 40.758, right_hand);
    a.set_auto_crossovers(false);
    a.set_cash(1e6);
    let ends = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 8000.0, 0.0, 0.0];
    assert_eq!(a.add_route(&ends, &[], tracks, false), 0, "{}", a.issues());
    let mut st = [0; 3];
    for (i, x) in [1000.0, 7000.0, 4000.0].into_iter().enumerate() {
        let edge = (0..a.w.net.edge_count() as u32)
            .find(|&e| {
                let n = &a.w.net;
                n.edge_ok(e) && n.node_x[n.edge_a[e as usize] as usize] < x && n.node_x[n.edge_b[e as usize] as usize] > x
            })
            .unwrap();
        match (i, side_y) {
            (2, Some(y)) => a.set_station_one(&[x, y]),
            _ => a.set_station_one(&[]),
        }
        assert_eq!(a.add_station(2, edge, x, 0.0, 200, ["S0", "S1", "Mid"][i].into()), 0, "{}", a.issues());
        st[i] = (0..a.w.net.node_count() as u32).find(|&n| a.w.net.platform_len(n) > 0 && a.w.net.node_x[n as usize] == x).unwrap();
    }
    a.set_station_one(&[]);
    if built {
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
    }
    (a, [st[0], st[2], st[1]])
}

fn line(a: &mut TrackApi, stops: &[u32]) -> u32 {
    let was_built = a.w.net.edge_built.iter().any(|&b| b);
    let id = a.new_line_id();
    assert_eq!(a.set_line_with_trains(id, stops, 4, 2, 0, 30.0, 180.0, 0, 0, "Line".into()), 0, "{}", a.issue_kinds());
    if was_built && a.blueprint_cost() > 0.0 {
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
    }
    id
}

/// Users of the platform resources at `n`: (line, run).
fn platform_users(a: &TrackApi, n: u32) -> Vec<(u32, u8)> {
    let cap = &a.w.svc.cap;
    (0..cap.res.len()).filter(|&r| cap.res[r].kind == ResKind::Platform && cap.res[r].node == n).flat_map(|r| cap.users_of(r).iter().map(|u| (u.line, u.run)).collect::<Vec<_>>()).collect()
}

fn singles(a: &TrackApi) -> usize {
    a.w.svc.cap.res.iter().filter(|r| r.kind == ResKind::SingleTrack).count()
}

/// On right-hand double track the platform south of an eastbound line's centre is on the eastbound
/// track; a line both ways stops there eastbound and runs past westbound, never standing; the station
/// is priced as a single-track one; its platform is the eastbound trains' alone.
#[test]
fn a_one_track_station_on_double_track_stops_one_way() {
    let (mut a, [s0, mid, s1]) = run(true, 2, Some(-10.0), true);
    assert_eq!(a.station_one(mid), 1);
    assert!(a.station_one_heading(mid).cos() > 0.99, "eastbound: {}", a.station_one_heading(mid));
    assert!(a.w.net.station_build_price(mid) < a.w.net.station_build_price(s0), "priced as single track");
    let l = line(&mut a, &[s0, mid, s1]);
    let ls = &a.w.svc.lines[l as usize];
    assert!(ls.running);
    assert_eq!(ls.runs[0].pass, Vec::<bool>::new(), "eastbound stops");
    assert_eq!(ls.runs[1].pass, vec![false, true, false], "westbound passes");
    for lev in [crate::track::params::HIGH, crate::track::params::MEDIUM] {
        let (p0, p1) = (&ls.runs[0].prof[lev], &ls.runs[1].prof[lev]);
        assert!(p0.dep[1] - p0.arr[1] >= 29.0, "a dwell eastbound");
        assert_eq!(p1.arr[1], p1.dep[1], "no stand westbound");
        assert!(p1.arr[1] > p1.arr[0] && p1.arr[1] < p1.arr[2]);
        // westbound passes at speed: well under the eastbound time with its stop
        assert!(p1.duration + 40.0 < p0.duration, "{} {}", p1.duration, p0.duration);
        assert!(crate::track::profile::speed_at(&ls.runs[1].free.phases, ls.runs[1].stop_s[1]) > 10.0, "running through");
    }
    assert!(platform_users(&a, mid).iter().all(|&(_, r)| r == 0), "{:?}", platform_users(&a, mid));
    assert!(!platform_users(&a, mid).is_empty());
    let ways = a.line_stop_ways(l);
    assert_eq!(ways.len(), 2);
    assert_eq!(ways[0] as u32, mid);
    assert!(ways[1].cos() > 0.99, "half dot eastbound");
    assert_eq!(a.line_dwell_split(l)[0], 30.0, "Mid, eastbound only");
}

/// The station panel's switch: to both tracks pays the difference on a constructed station, back to one
/// is free with nothing back; on blueprint both ways are free and undo. A terminal goes with the second
/// track and cannot be added back.
#[test]
fn switching_between_one_track_and_both() {
    let (mut a, [s0, mid, s1]) = run(true, 2, Some(-10.0), true);
    let l = line(&mut a, &[s0, mid, s1]);
    let cash = a.cash();
    assert_eq!(a.set_station_tracks(mid, false), 0, "{}", a.issue_kinds());
    assert!(cash - a.cash() > 1.0, "paid the difference: {}", cash - a.cash());
    assert!(a.w.svc.lines[l as usize].runs[1].pass.is_empty(), "both ways stop");
    assert_eq!(a.set_station_upgrade(&[mid], crate::track::upgrades::TERMINAL, true), 0);
    let cash = a.cash();
    assert_eq!(a.set_station_tracks(mid, true), 0, "{}", a.issue_kinds());
    assert_eq!(a.cash(), cash, "free, nothing back");
    assert_eq!(a.w.net.station_upgrades(mid) & crate::track::upgrades::TERMINAL, 0, "the terminal goes");
    assert_ne!(a.set_station_upgrade(&[mid], crate::track::upgrades::TERMINAL, true), 0);
    assert_eq!(a.station_one(mid), 1);
    // blueprint: free and undone
    let (mut b, [_, mid, _]) = run(true, 2, None, false);
    assert_eq!(b.set_station_tracks(mid, true), 0, "{}", b.issue_kinds());
    assert_eq!(b.station_one(mid), 1);
    assert_eq!(b.undo(), 0);
    assert_eq!(b.station_one(mid), 0);
}

/// Only a real loop cuts the single-track section, even with a platform each way.
#[test]
fn on_single_track_it_is_a_stop_with_no_passing() {
    let (mut a, [s0, mid, s1]) = run(true, 1, None, true);
    assert_eq!(a.w.net.node_tracks(mid), 2);
    line(&mut a, &[s0, mid, s1]);
    let passing = singles(&a);
    let (mut b, [s0, mid, s1]) = run(true, 1, Some(-10.0), true);
    assert_eq!(b.station_one(mid), 2, "no passing");
    line(&mut b, &[s0, mid, s1]);
    assert!(b.w.svc.lines[0].runs.iter().all(|r| r.pass.is_empty()), "both ways stop");
    assert_eq!(singles(&b), passing - 1, "one section the less");
    assert_eq!(platform_users(&b, mid).len(), 2);

    // As on load where a saved station's loop won't fit.
    let (mut c, [s0, mid, s1]) = run(true, 1, Some(-10.0), true);
    super::passloop_tests::drawn_loops(&mut c, &[mid]);
    line(&mut c, &[s0, mid, s1]);
    assert_eq!(c.w.net.node_tracks(mid), 1);
    assert_eq!(c.w.net.node_platforms(mid).count(), 2);
    assert_eq!(singles(&c), singles(&b));
}

/// A running side switched with track laid: the platform stays on its track, which now carries the
/// other way, and the station is listed.
#[test]
fn a_flip_keeps_the_platform_on_its_track() {
    let (mut a, [s0, mid, s1]) = run(true, 2, Some(-10.0), true);
    line(&mut a, &[s0, mid, s1]);
    let sites = a.flip_right_hand();
    assert!(sites.chunks(2).any(|c| c[0] == 6.0 && c[1] as u32 == mid), "{sites:?}");
    assert!(a.station_one_heading(mid).cos() < -0.99, "the south track is westbound on the left");
    // Re-lay the line after flipping running side so its turnback crossovers match left-hand running.
    assert_eq!(a.set_line_with_trains(0, &[s0, mid, s1], 4, 2, 0, 30.0, 180.0, 0, 0, "Line".into()), 0, "{}", a.issue_kinds());
    if a.blueprint_cost() > 0.0 {
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
    }
    assert_eq!(a.w.svc.lines[0].runs[1].pass, Vec::<bool>::new());
    assert_eq!(a.w.svc.lines[0].runs[0].pass, vec![false, true, false]);
    let _ = PI;
}

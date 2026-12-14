//! T-6441: removing selected track also removes the platforms and stations standing on it (and BRT stops on selected
//! busways), while `delete_parts` / Delete tool keeps stations.

use crate::track::wasm::test_util::{api_bare as api, free, live as live_edges};
use crate::track::wasm::test_util::scenes::{double_line, four_track, node_station, piece_near, straight};

#[test]
fn pick_removes_mid_station_while_delete_parts_keeps_it() {
    let mut s = double_line();
    let before_edges = live_edges(&s.a).len();
    assert_eq!(s.a.delete_pick(&[s.main], &[], &[]), 0, "{}", s.a.issues());
    assert!(s.a.w.net.station_data(s.mid).is_none(), "Mid station removed");
    assert!(!s.a.w.net.edge_ok(s.main), "main piece removed with no platform stub left");
    assert!(live_edges(&s.a).len() < before_edges, "no stub piece left behind");
    assert!(!s.a.w.net.line_stops(s.line).contains(&s.mid), "line L lost Mid");

    // In a fresh scene, `delete_parts` (the delete tool's path) still keeps Mid and its platform stub.
    let mut s2 = double_line();
    assert_eq!(s2.a.delete_parts(&[s2.main], &[], &[]), 0, "{}", s2.a.issues());
    assert!(s2.a.w.net.station_data(s2.mid).is_some(), "delete_parts still keeps Mid");
}

#[test]
fn pick_removal_undo_restores_blueprint_save() {
    let mut s = straight(2, 3000.0, &[(1500.0, "Mid")]);
    let main = piece_near(&s.a, 1500.0, 0.0);
    let mid = s.stations[0];
    let saved = s.a.save();
    assert_eq!(s.a.delete_pick(&[main], &[], &[]), 0, "{}", s.a.issues());
    assert!(s.a.w.net.station_data(mid).is_none());
    assert!(live_edges(&s.a).is_empty());
    assert_eq!(s.a.undo(), 0, "{}", s.a.issues());
    assert_eq!(s.a.save(), saved, "one undo restores save bytes");
}

#[test]
fn pick_of_adjacent_piece_without_platform_keeps_station() {
    let mut s = node_station();
    // Bowed single track X to Y meets Mid's stretch at both junctions but carries no platform.
    let bow = piece_near(&s.a, 4000.0, 400.0);
    let mid_before = s.a.w.net.station_data(s.mid).unwrap().at;
    assert!(s.a.pick_stations(&[bow], &[]).is_empty(), "bow carries no station");
    assert_eq!(s.a.delete_pick(&[bow], &[], &[]), 0, "{}", s.a.issues());
    assert_eq!(s.a.w.net.station_data(s.mid).unwrap().at, mid_before, "Mid keeps all platforms");
    assert!(!s.a.w.net.line_broken[s.line as usize], "line L still runs");
}

#[test]
fn pick_two_of_four_tracks_drops_platforms_and_keeps_station() {
    let mut s = four_track();
    // Slots 0-1 run one way and 2-3 the other; pick one of each way (1 and 2) so the remaining pair stays two-way.
    assert!(s.a.pick_stations(&[s.main, s.main], &[1, 2]).is_empty(), "B keeps two platforms so it stays");
    assert_eq!(s.a.pick_partial_stations(&[s.main, s.main], &[1, 2]), vec![s.st_b]);
    assert_eq!(s.a.delete_pick(&[s.main, s.main], &[1, 2], &[]), 0, "{}", s.a.issues());
    let b = s.a.w.net.station_data(s.st_b).expect("B stays with its other two platforms");
    assert_eq!(b.at.len(), 2, "B kept 2 platforms, got {:?}", b.at);
    let ways = s.a.w.net.slot_ways(s.main);
    assert_eq!(ways.len(), 2, "main has 2 tracks left");
    assert_ne!(ways[0], ways[1], "remaining two tracks run opposite ways: {ways:?}");
    assert!(!s.a.w.net.line_broken[s.local as usize], "Local still runs");
    assert!(!s.a.w.net.line_broken[s.express as usize], "Express still runs");
}

#[test]
fn pick_removes_node_station_whole_and_from_non_home_side() {
    let mut s = node_station();
    assert_eq!(s.a.pick_stations(&[s.xm, s.my], &[]), vec![s.mid]);
    assert_eq!(s.a.delete_pick(&[s.xm, s.my], &[], &[]), 0, "{}", s.a.issues());
    assert!(s.a.w.net.station_data(s.mid).is_none(), "Mid removed with xm and my");

    // Selecting only the non-home side of the node station still maps its platforms via platform_on.
    let mut s2 = node_station();
    let home = s2.a.w.net.home_of(s2.mid).map(|x| x.0).unwrap();
    let other = if home == s2.xm { s2.my } else { s2.xm };
    assert_eq!(s2.a.pick_stations(&[other], &[]), vec![s2.mid]);
    assert_eq!(s2.a.delete_pick(&[other], &[], &[]), 0, "{}", s2.a.issues());
    assert!(s2.a.w.net.station_data(s2.mid).is_none(), "Mid removed when non-home side is picked");
}

#[test]
fn pick_removal_report_and_pick_stations_on_double_line() {
    let mut s = double_line();
    assert_eq!(s.a.pick_stations(&[s.main], &[]), vec![s.mid]);
    let rep = s.a.pick_removal_report(&[s.main], &[], &[]);
    assert_eq!(rep[0], 0.0, "report ok: {rep:?}");
    // Row format: [line, loses, eff, vias, n, lost_0, ...]
    let mut found = false;
    let mut k = 1;
    while k + 5 <= rep.len() {
        let line = rep[k] as u32;
        let loses = rep[k + 1] != 0.0;
        let n = rep[k + 4] as usize;
        let lost: Vec<u32> = rep[k + 5..k + 5 + n].iter().map(|&v| v as u32).collect();
        if line == s.line {
            assert!(loses && lost.contains(&s.mid), "expected L to lose Mid, got {rep:?}");
            found = true;
        }
        k += 5 + n;
    }
    assert!(found, "line L not in pick_removal_report: {rep:?}");
}

#[test]
fn pick_busway_removes_its_brt_stop_only() {
    let mut a = api();
    a.set_route_kind(4); // busway
    let ends: Vec<f64> = free(0.0, 0.0).iter().chain(free(2000.0, 0.0).iter()).copied().collect();
    assert_eq!(a.add_route(&ends, &[], 2, false), 0, "{}", a.issues());
    let busway = live_edges(&a)[0];
    // BRT stop placed 10 m beside the busway, aligned along it (as stationTool.ts does)
    assert_eq!(a.add_brt_station(1000.0, 10.0, 0.0, "Along".into()), 0, "{}", a.issues());
    let along = a.last_brt_station();
    // Perpendicular BRT stop at a crossing street: must stay
    assert_eq!(a.add_brt_station(1000.0, 10.0, std::f64::consts::FRAC_PI_2, "Cross".into()), 0, "{}", a.issues());
    let cross = a.last_brt_station();
    // Unpicked parallel busway 12 m south with its own BRT stop 14 m south (2 m from it, 14 m from the picked busway): must stay
    let par_ends: Vec<f64> = free(0.0, -12.0).iter().chain(free(2000.0, -12.0).iter()).copied().collect();
    assert_eq!(a.add_route(&par_ends, &[], 2, false), 0, "{}", a.issues());
    assert_eq!(a.add_brt_station(1000.0, -14.0, 0.0, "Other".into()), 0, "{}", a.issues());
    let other = a.last_brt_station();

    assert_eq!(a.pick_stations(&[busway], &[]), vec![along]);
    let saved = a.save();
    assert_eq!(a.delete_pick(&[busway], &[], &[]), 0, "{}", a.issues());
    assert!(!a.w.net.edge_ok(busway));
    assert!(a.w.net.station_data(along).is_none(), "BRT stop along busway removed");
    assert!(a.w.net.station_data(cross).is_some(), "perpendicular BRT stop kept");
    assert!(a.w.net.station_data(other).is_some(), "BRT stop on unpicked parallel busway kept");
    assert_eq!(a.undo(), 0, "{}", a.issues());
    assert_eq!(a.save(), saved, "undo restores busway and BRT stop");
}

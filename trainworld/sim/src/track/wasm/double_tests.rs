//! T-3296: rebuilding single track as double track; T-3321: double track as single.

use crate::track::wasm::test_util::lay_piece;
use super::*;
use crate::track::capacity::ResKind;
use crate::track::wasm::test_util::{api_bare as api, ends, free, live, node_near};

/// A built 8 km run of `tracks`, a station 1 km from each end and a line over it.
fn run(tracks: u8) -> (TrackApi, [u32; 2], u32) {
    run_of(tracks, 0)
}

/// `run` with one-platform stations (Single platform): on single track they stand with no loop, so the track stays
/// one piece of single track.
fn run_one(tracks: u8) -> (TrackApi, [u32; 2], u32) {
    run_stations(tracks, 0, [true, true])
}

/// `run` of track kind `kind` (`TrackKind` number: 0 regular, 1 high speed, 3 tram).
fn run_of(tracks: u8, kind: u8) -> (TrackApi, [u32; 2], u32) {
    run_stations(tracks, kind, [false, false])
}

/// `run_of` with the stations marked in `one` one-platform ones.
fn run_stations(tracks: u8, kind: u8, one: [bool; 2]) -> (TrackApi, [u32; 2], u32) {
    let mut a = api();
    a.set_cash(1e6);
    a.set_route_hsr(kind == 1);
    a.set_route_kind(kind);
    let ends = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 8000.0, 0.0, 0.0];
    assert_eq!(a.add_route(&ends, &[], tracks, false), 0, "{}", a.issues());
    let platform = if kind == 3 { 60 } else { 200 };
    let mut st = [0; 2];
    for (i, x) in [1000.0, 7000.0].into_iter().enumerate() {
        let edge = (0..a.w.net.edge_count() as u32)
            .find(|&e| {
                let n = &a.w.net;
                n.edge_ok(e) && n.node_x[n.edge_a[e as usize] as usize] < x && n.node_x[n.edge_b[e as usize] as usize] > x
            })
            .unwrap();
        if one[i] {
            // each end takes its arriving trains on its own platform track
            a.set_station_one(&[x, if i == 0 { 10.0 } else { -10.0 }]);
        }
        assert_eq!(a.add_station(3, edge, x, 0.0, platform, format!("S{i}")), 0, "{}", a.issues());
        a.set_station_one(&[]);
        st[i] = (0..a.w.net.node_count() as u32).find(|&n| a.w.net.platform_len(n) > 0 && a.w.net.node_x[n as usize] == x).unwrap();
    }
    let line = a.new_line_id();
    assert_eq!(a.set_line_with_trains(line, &st, 2, 1, 0, 30.0, 180.0, 0, 0, "Test".into()), 0, "{}", a.issues());
    (a, st, line)
}

fn singles(a: &TrackApi) -> usize {
    a.w.svc.cap.res.iter().filter(|r| r.kind == ResKind::SingleTrack).count()
}

/// Built single track rebuilt as double costs the full double price and cannot be undone.
#[test]
fn built_single_track_rebuilds_as_double_for_its_full_price() {
    let (mut a, st, line) = run(1);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    // T-3971: the stations stand on their passing loops, double already; the single track between is what is rebuilt
    let all = live(&a);
    let edges: Vec<u32> = all.iter().copied().filter(|&e| a.w.net.edge_tracks[e as usize] == 1).collect();
    assert_eq!((edges.len(), all.len()), (3, 5), "single between and beyond two loops");
    let shared = singles(&a);
    let path = a.w.net.line_path(line).to_vec();
    let back = a.w.net.back_path(line);
    let keys: Vec<_> = edges.iter().map(|&e| a.w.net.edge_recs[e as usize].recs()[0].key).collect();
    assert!(shared > 0, "one shared track before");
    let q = a.rebuild_quote(&edges, &[], 99.0, 0, 2);
    // (q[2]: no station is charged, the stations stand on the doubled loops already)
    assert!(q[0] > 0.0 && q[1] as usize == edges.len() && q[2] == 0.0 && q[3] == 0.0, "{q:?} {}", a.issue_kinds());
    let cash = a.cash();
    assert_eq!(a.rebuild_pieces(&edges, &[], 99.0, 0, 2), 0, "{}", a.issue_kinds());
    assert!((cash - a.cash() - q[0]).abs() < 1e-9, "charged {} quoted {}", cash - a.cash(), q[0]);
    let full: f64 = edges.iter().map(|&e| a.w.net.edge_cost[e as usize]).sum::<f64>();
    assert!((q[0] - full).abs() < 1e-9, "full double price of the track");
    assert_eq!(live(&a), all, "no edge made or lost");
    assert!(edges.iter().all(|&e| a.w.net.edge_tracks[e as usize] == 2 && a.w.net.edge_built[e as usize]));
    assert!(st.iter().all(|&n| a.w.net.node_tracks(n) == 2), "double-track stations");
    for (&e, key) in edges.iter().zip(keys) {
        let new = 1 - a.w.net.edge_recs[e as usize].slot_of(key).unwrap() as usize;
        assert!((0..2).all(|w| !a.w.net.has_track_partner(e, w, new)), "piece {e} new track joined");
    }
    assert_eq!(a.w.net.line_path(line), path.as_slice());
    assert_eq!(a.w.net.back_path(line), back);
    // The margin stays while trains still share the original two-way track.
    assert_eq!(singles(&a), shared);
    assert_eq!(a.line_stops(line), st);
    assert!(a.w.svc.lines[line as usize].running && !a.w.net.line_broken[line as usize]);
    assert!(!a.can_undo(), "paid, so final");
    assert_eq!(a.set_line_with_trains(line, &st, 2, 1, 0, 30.0, 180.0, 0, 0, "Test".into()), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 1);
    assert_eq!(a.issue_kinds(), "NothingToConstruct");
    assert!(a.w.svc.lines[line as usize].running && !a.w.net.line_broken[line as usize]);
    // doubled already: nothing to do
    assert_eq!(a.rebuild_pieces(&edges, &[], 99.0, 0, 2), 1);
    assert_eq!(a.last_skipped(), 0);
}

/// Blueprint single track becomes double free, in one undoable edit.
#[test]
fn blueprint_single_track_becomes_double_and_undoes() {
    let (mut a, st, _) = run(1);
    let edges: Vec<u32> = live(&a).into_iter().filter(|&e| a.w.net.edge_tracks[e as usize] == 1).collect();
    assert_eq!(edges.len(), 3, "the stations stand on loops, double already");
    assert_eq!(a.set_edges_tracks(&edges, 2), 0, "{}", a.issue_kinds());
    assert!(edges.iter().all(|&e| a.w.net.edge_tracks[e as usize] == 2));
    assert!(st.iter().all(|&n| a.w.net.node_tracks(n) == 2));
    assert_eq!(a.set_edges_tracks(&edges, 2), 1, "nothing left to change");
    assert_eq!(a.undo(), 0);
    assert!(edges.iter().all(|&e| a.w.net.edge_tracks[e as usize] == 1));
}

/// Where doubled track meets single, the single end stays as it was (a plain double-to-single joint), and
/// T-5439: a plain one-way single piece goes double, its way kept. T-4518: the part from the west end to S0 made
/// double takes S0 with it, as a split station where double met single was a double-track station, the double
/// running on `loops::run_out` past its platform.
#[test]
fn the_stretch_ends_in_a_plain_join_and_a_plain_one_way_piece_goes_double() {
    let (mut a, st, line) = run_one(1);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert!(a.w.svc.lines[line as usize].running && !a.w.net.line_broken[line as usize]);
    assert_eq!(a.remove_line(line), 0, "{}", a.issues());
    let edges = live(&a);
    assert_eq!(edges.len(), 1);
    let k = a.part_at(edges[0], 500.0, 0.0);
    assert_eq!(a.rebuild_parts(&edges, &[k], &[], 99.0, 0, 2), 0, "{}", a.issue_kinds());
    assert_eq!(live(&a).len(), 2);
    let (west, east) = (edge_at(&a, 500.0, 0.0), edge_at(&a, 4000.0, 0.0));
    assert_eq!((a.w.net.edge_tracks[west as usize], a.w.net.edge_tracks[east as usize]), (2, 1));
    assert!((a.w.net.edge_len[west as usize] - 1120.0).abs() < 2.5, "{}", a.w.net.edge_len[west as usize]);
    assert_eq!((a.w.net.node_tracks(st[0]), a.w.net.node_tracks(st[1])), (2, 1));
    let l2 = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l2, &st, 2, 1, 0, 30.0, 180.0, 0, 0, "Test".into()), 0, "{}", a.issues());
    assert!(a.w.svc.lines[l2 as usize].running && !a.w.net.line_broken[l2 as usize]);
    assert_eq!(a.construct_all(), 1);
    assert_eq!(a.issue_kinds(), "NothingToConstruct");
    assert!(a.w.svc.lines[l2 as usize].running && !a.w.net.line_broken[l2 as usize]);
    // pinned one way (a piece no line runs on; set by force, as the switch spreads, T-3957), joined to single track
    // only: no leg, so it goes double
    let n = node_near(&a, 8000.0, 0.0);
    assert_eq!(a.add_route(&ends([1.0, n as f64, 0.0, 0.0, 0.0], free(9000.0, 0.0)), &[], 1, false), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let stub = edge_at(&a, 8500.0, 0.0);
    let mut d = a.w.net.edge_data(stub).unwrap();
    d.tracks.set_way(1);
    let key = d.tracks.recs()[0].key;
    a.w.apply(lay_piece(&a.w.net, stub, d)).unwrap();
    let q = a.rebuild_quote(&[stub], &[], 99.0, 0, 2);
    assert!(q[0] > 0.0 && (q[1], q[3]) == (1.0, 0.0), "{q:?} {}", a.issue_kinds());
    assert_eq!(a.rebuild_pieces(&[stub], &[], 99.0, 0, 2), 0, "{}", a.issue_kinds());
    assert_eq!(a.w.net.edge_tracks[stub as usize], 2);
    let slot = a.w.net.edge_recs[stub as usize].slot_of(key).unwrap();
    assert_eq!(a.w.net.slot_way(stub, slot as usize), 1, "the original track keeps its direction");
}

/// T-5439: a blueprint run of single pieces ending in a loose end goes double whole, the loose end too, and so does
/// one with the loose end set one way (as one track of a double left after its other is removed).
#[test]
fn a_loose_end_goes_double_one_way_or_not() {
    let mut a = api();
    a.set_cash(1e6);
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(3000.0, 0.0)), &[], 1, false), 0, "{}", a.issues());
    let n = node_near(&a, 3000.0, 0.0);
    assert_eq!(a.add_route(&ends([1.0, n as f64, 0.0, 0.0, 0.0], free(4500.0, 600.0)), &[], 1, false), 0, "{}", a.issues());
    let edges = live(&a);
    assert_eq!(edges.len(), 2);
    assert_eq!(a.set_edges_tracks(&edges, 2), 0, "{}", a.issue_kinds());
    assert_eq!((a.last_skipped(), tracks_of(&a, &edges)), (0, vec![2, 2]));
    assert_eq!(a.undo(), 0);
    let stub = edge_at(&a, 4500.0, 600.0);
    let mut d = a.w.net.edge_data(stub).unwrap();
    d.tracks.set_way(1);
    a.w.apply(lay_piece(&a.w.net, stub, d)).unwrap();
    assert_eq!(a.set_edges_tracks(&edges, 2), 0, "{}", a.issue_kinds());
    assert_eq!((a.last_skipped(), tracks_of(&a, &edges)), (0, vec![2, 2]));
    assert_eq!(a.set_edges_tracks(&edges, 2), 1, "nothing left to change");
    assert_eq!(a.last_skipped(), 0, "pieces already double are not counted");
}

/// T-5439: a one-way single leg joined to one track of double track (a lane beside it) stays single and says why,
/// once for any number of such legs, beside the pieces that change.
#[test]
fn a_one_way_leg_stays_single_and_says_why() {
    let mut a = api();
    main_and_branch(&mut a);
    assert_eq!(a.add_route(&ends(on_edge(&a, 4500.0, 0.0), free(5500.0, 1500.0)), &[], 1, false), 0, "{}", a.issues());
    let legs: Vec<u32> = live(&a).into_iter().filter(|&e| a.w.net.edge_tracks[e as usize] == 1).collect();
    assert_eq!(legs.len(), 2);
    assert_eq!(a.set_edges_oneway(&legs, &[1, 1]), 0, "{}", a.issue_kinds());
    assert!(legs.iter().all(|&e| matches!(a.w.net.oneway_of(e), 1 | 2)));
    assert_eq!(a.set_edges_tracks(&legs, 2), 1, "{}", a.issue_kinds());
    assert_eq!((a.last_skipped(), a.issue_kinds()), (2, "AddTrack:OneWay".to_string()));
    assert_eq!(tracks_of(&a, &legs), vec![1, 1]);
    // with a two-way single piece in the pick, that one changes and the legs' reason still comes back
    assert_eq!(a.add_route(&ends(free(0.0, 3000.0), free(2000.0, 3000.0)), &[], 1, false), 0, "{}", a.issues());
    let other = edge_at(&a, 1000.0, 3000.0);
    assert_eq!(a.set_edges_tracks(&[legs[0], legs[1], other], 2), 0, "{}", a.issue_kinds());
    assert_eq!((a.last_skipped(), a.issue_kinds()), (2, "AddTrack:OneWay".to_string()));
    assert_eq!(a.w.net.edge_tracks[other as usize], 2);
}

/// T-5439: a level change that would make a new flat crossing refuses that piece with `FlatCrossing` (not the ramp
/// clearance text of `Crossing`), and when the rest of the pick changes the reason still comes back.
#[test]
fn a_new_flat_crossing_says_so_beside_the_pieces_that_change() {
    let mut a = api();
    a.set_cash(1e6);
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(3000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    let lv = |x: f64, y: f64| [0.0, 0.0, x, y, 1.0];
    assert_eq!(a.add_route(&ends(lv(1500.0, -1500.0), lv(1500.0, 1500.0)), &[], 2, false), 0, "{}", a.issues());
    assert_eq!(a.add_route(&ends(lv(6000.0, -1500.0), lv(6000.0, 1500.0)), &[], 2, false), 0, "{}", a.issues());
    let (over, apart) = (edge_at(&a, 1500.0, 1000.0), edge_at(&a, 6000.0, 1000.0));
    assert_eq!(a.set_edges_level(&[over], 0.0), 1);
    assert_eq!((a.last_skipped(), a.issue_kinds()), (1, "FlatCrossing".to_string()));
    assert_eq!(a.set_edges_level(&[over, apart], 0.0), 0, "{}", a.issue_kinds());
    assert_eq!((a.last_skipped(), a.issue_kinds()), (1, "FlatCrossing".to_string()));
}

/// T-5439: a type change leaving a busway out says why while the rest changes (`set_edges_kind`).
#[test]
fn a_type_change_says_why_a_busway_stays() {
    let mut a = api();
    a.set_cash(1e6);
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(3000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    a.set_route_kind(4);
    assert_eq!(a.add_route(&ends(free(0.0, 3000.0), free(3000.0, 3000.0)), &[], 2, false), 0, "{}", a.issues());
    let (rail, bus) = (edge_at(&a, 1500.0, 0.0), edge_at(&a, 1500.0, 3000.0));
    assert!(a.w.net.edge_kind[bus as usize].is_busway());
    assert_eq!(a.set_edges_kind(&[rail, bus], 2), 0, "{}", a.issue_kinds());
    assert_eq!((a.last_skipped(), a.issue_kinds()), (1, "BuswayTrack".to_string()));
    assert_eq!(a.w.net.edge_kind[rail as usize], TrackKind::HighSpeed);
}

/// T-5439: double track at a station with passing tracks too short to go single past it stays double whole, and is
/// refused with that reason, so the notice never says it went single.
#[test]
fn a_piece_a_passing_station_keeps_double_is_refused_with_why() {
    let mut a = api();
    a.set_cash(1e6);
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(250.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    let e = edge_at(&a, 125.0, 0.0);
    assert_eq!(a.add_station(3, e, 125.0, 0.0, 200, "P".into()), 0, "{}", a.issues());
    let edges = live(&a);
    assert_eq!(a.set_edges_tracks(&edges, 1), 1, "{}", a.issue_kinds());
    assert_eq!((a.last_skipped() as usize, a.issue_kinds()), (edges.len(), "NoSingle:Passing".to_string()));
    assert!(tracks_of(&a, &edges).iter().all(|&t| t == 2));
}

/// T-5439: built track with a track added by Add a track, still in the blueprint, keeps its count and says why.
#[test]
fn a_piece_with_a_planned_track_keeps_its_count_and_says_why() {
    let mut a = api();
    a.set_cash(1e6);
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(3000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let e = edge_at(&a, 1500.0, 0.0);
    let mut d = a.w.net.edge_data(e).unwrap();
    let mut recs = d.tracks.recs().to_vec();
    recs[1].planned = true;
    d.tracks = crate::track::net::Tracks::from_recs(recs);
    a.w.apply(lay_piece(&a.w.net, e, d)).unwrap();
    assert_eq!(a.rebuild_pieces(&[e], &[], 99.0, 0, 1), 1);
    assert_eq!((a.last_skipped(), a.issue_kinds()), (1, "AddTrack:Planned".to_string()));
    let q = a.rebuild_quote(&[e], &[], 99.0, 0, 3);
    assert_eq!(q[3], 1.0, "{q:?}");
    assert!(a.issue_kinds().contains("AddTrack:Planned"), "{}", a.issue_kinds());
}

// ---- T-3321: double track rebuilt as single

fn edge_at(a: &TrackApi, x: f64, y: f64) -> u32 {
    (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e) && a.w.net.project(e, x, y).1 < 1.0).unwrap()
}
fn on_edge(a: &TrackApi, x: f64, y: f64) -> [f64; 5] {
    [2.0, edge_at(a, x, y) as f64, x, y, 0.0]
}
/// The live pieces of double track whose two ends both lie on y = `y` (within a metre).
fn on_line(a: &TrackApi, y: f64) -> Vec<u32> {
    let n = &a.w.net;
    live(a).into_iter().filter(|&e| [n.edge_a[e as usize], n.edge_b[e as usize]].iter().all(|&k| (n.node_y[k as usize] - y).abs() < 1.0)).collect()
}
fn tracks_of(a: &TrackApi, edges: &[u32]) -> Vec<u8> {
    edges.iter().map(|&e| a.w.net.edge_tracks[e as usize]).collect()
}
/// A double main west to east, (0, 0) to (6000, 0), built, with a single branch from (2000, 0) to (3500, 1500).
fn main_and_branch(a: &mut TrackApi) {
    a.set_cash(1e6);
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(6000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    assert_eq!(a.add_route(&ends(on_edge(a, 2000.0, 0.0), free(3500.0, 1500.0)), &[], 1, false), 0, "{}", a.issues());
}

/// Built double track rebuilt as single: free, nothing back, the same pieces, stations and line; the stations
/// become single-track stations and the stretch a shared single-track section. Final, as every built rebuild.
#[test]
fn built_double_track_rebuilds_as_single_for_free() {
    let (mut a, st, line) = run_stations(2, 0, [true, true]);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let edges: Vec<u32> = live(&a).into_iter().filter(|&e| a.w.net.edge_tracks[e as usize] == 2).collect();
    assert_eq!(singles(&a), 0);
    let q = a.rebuild_quote(&edges, &[], 99.0, 0, 1);
    assert_eq!((q[0], q[1] as usize, q[2], q[3]), (0.0, edges.len(), 0.0, 0.0), "free, every piece, no station charged: {q:?} {}", a.issue_kinds());
    let cash = a.cash();
    assert_eq!(a.rebuild_pieces(&edges, &[], 99.0, 0, 1), 0, "{}", a.issue_kinds());
    assert_eq!(a.cash(), cash, "nothing charged, nothing back");
    assert_eq!(a.last_charge(), 0.0);
    assert!(edges.iter().all(|&e| a.w.net.edge_ok(e)), "no edge lost");
    assert!(edges.iter().all(|&e| a.w.net.edge_tracks[e as usize] == 1 && a.w.net.edge_built[e as usize]));
    assert!(edges.iter().all(|&e| a.w.net.edge_way(e) == 0), "runs both ways");
    assert!(st.iter().all(|&n| a.w.net.node_tracks(n) == 1), "single-track stations");
    assert!(singles(&a) > 0, "one shared track now");
    assert_eq!(a.line_stops(line), st);
    assert!(a.w.svc.lines[line as usize].running && !a.w.net.line_broken[line as usize]);
    assert!(!a.can_undo(), "built: final");
    // single already: nothing to do
    assert_eq!(a.rebuild_pieces(&edges, &[], 99.0, 0, 1), 1);
    assert_eq!(a.last_skipped(), 0);
    // and back to double, at the full double price
    let q = a.rebuild_quote(&edges, &[], 99.0, 0, 2);
    assert!(q[0] > 0.0 && q[2] == 2.0, "{q:?}");
}

/// Part of a stretch made single: a station between a single and a double piece stays a double-track
/// station (its platform on the double side), and the line still runs. T-4518: the part from the west end to
/// S0, cut `loops::run_out` short of its platform.
#[test]
fn part_of_a_stretch_goes_single_and_its_station_keeps_the_double_side() {
    let (mut a, st, line) = run(2);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let e0 = edge_at(&a, 500.0, 0.0);
    let doubles_before = live(&a).iter().filter(|&&e| a.w.net.edge_tracks[e as usize] == 2).count();
    let k = a.part_at(e0, 500.0, 0.0);
    let q = a.rebuild_parts_quote(&[e0], &[k], &[], 99.0, 0, 1);
    assert!(q[0].abs() < 1e-9 && q[1] == 1.0, "making part of a double stretch single is free and changes only that part: {q:?}");
    let cash = a.cash();
    assert_eq!(a.rebuild_parts(&[e0], &[k], &[], 99.0, 0, 1), 0, "{}", a.issue_kinds());
    assert!((a.cash() - cash).abs() < 1e-9, "charged {} for making a part single", cash - a.cash());
    let first = edge_at(&a, 500.0, 0.0);
    assert_eq!(a.w.net.edge_tracks[first as usize], 1);
    assert!((a.w.net.edge_len[first as usize] - 880.0).abs() < 2.5, "{}", a.w.net.edge_len[first as usize]);
    assert_eq!(live(&a).iter().filter(|&&e| a.w.net.edge_tracks[e as usize] == 2).count(), doubles_before);
    assert_eq!(a.w.net.node_tracks(st[0]), 2);
    assert!(a.w.svc.lines[line as usize].running && !a.w.net.line_broken[line as usize]);
}

/// Blueprint double track becomes single at once, free, in one undoable edit.
#[test]
fn blueprint_double_track_becomes_single_and_undoes() {
    let (mut a, st, _) = run_stations(2, 0, [true, true]);
    let edges: Vec<u32> = live(&a).into_iter().filter(|&e| a.w.net.edge_tracks[e as usize] == 2).collect();
    let cash = a.cash();
    assert_eq!(a.set_edges_tracks(&edges, 1), 0, "{}", a.issue_kinds());
    assert_eq!(a.last_skipped(), 0);
    assert_eq!(a.cash(), cash);
    assert!(edges.iter().all(|&e| a.w.net.edge_tracks[e as usize] == 1));
    assert!(st.iter().all(|&n| a.w.net.node_tracks(n) == 1));
    assert_eq!(a.set_edges_tracks(&edges, 1), 1, "nothing left to change");
    assert_eq!(a.undo(), 0);
    assert!(edges.iter().all(|&e| a.w.net.edge_tracks[e as usize] == 2));
}

/// A level change with it pays as any level change does, for the single track it becomes.
#[test]
fn single_with_a_level_pays_the_single_price_at_the_level() {
    let (mut a, st, _) = run_stations(2, 0, [true, true]);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let edges = live(&a);
    let q = a.rebuild_quote(&edges, &st, 1.0, 0, 1);
    assert!(q[0] > 0.0 && q[3] == 0.0, "{q:?} {}", a.issue_kinds());
    let cash = a.cash();
    assert_eq!(a.rebuild_pieces(&edges, &st, 1.0, 0, 1), 0, "{}", a.issue_kinds());
    assert!((cash - a.cash() - q[0]).abs() < 1e-9);
    let full: f64 = edges.iter().map(|&e| a.w.net.edge_cost[e as usize]).sum::<f64>() + st.iter().map(|&n| a.w.net.station_build_price(n)).sum::<f64>();
    assert!((q[0] - full).abs() < 1e-6, "the full price of single track at level +1: {} {full}", q[0]);
    assert!(edges.iter().all(|&e| a.w.net.edge_tracks[e as usize] == 1));
}

/// T-3352: high-speed and tram track go single and back double, keeping their type; single regular track
/// becomes high-speed.
#[test]
fn high_speed_and_tram_track_go_single_and_back() {
    for (kind, which) in [(1u8, TrackKind::HighSpeed), (3, TrackKind::Tram)] {
        let (mut a, _, _) = run_stations(2, kind, [true, true]);
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        let edges = live(&a);
        let crossovers: Vec<_> = edges.iter().copied().filter(|&e| a.w.net.is_crossover_single(e))
            .map(|e| (e, a.w.net.edge_recs[e as usize].clone())).collect();
        assert!(!crossovers.is_empty());
        assert!(edges.iter().all(|&e| a.w.net.edge_kind[e as usize] == which));
        assert_eq!(a.rebuild_pieces(&edges, &[], 99.0, 0, 1), 0, "{}", a.issue_kinds());
        assert!(edges.iter().all(|&e| a.w.net.edge_tracks[e as usize] == 1 && a.w.net.edge_kind[e as usize] == which));
        for &(e, ref tracks) in &crossovers {
            assert_eq!(&a.w.net.edge_recs[e as usize], tracks);
        }
        assert_eq!(a.rebuild_pieces(&edges, &[], 99.0, 0, 2), 0, "{}", a.issue_kinds());
        assert_eq!(a.last_skipped() as usize, crossovers.len());
        for &e in &edges {
            assert_eq!(a.w.net.edge_kind[e as usize], which);
            if let Some((_, tracks)) = crossovers.iter().find(|&&(x, _)| x == e) {
                assert_eq!(a.w.net.edge_tracks[e as usize], 1);
                assert_eq!(&a.w.net.edge_recs[e as usize], tracks);
            } else {
                assert_eq!(a.w.net.edge_tracks[e as usize], 2);
            }
        }
    }
    let (mut a, _, _) = run_one(1);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let edges = live(&a);
    assert_eq!(a.rebuild_pieces(&edges, &[], 99.0, 2, 0), 0, "{}", a.issue_kinds());
    assert!(edges.iter().all(|&e| a.w.net.edge_tracks[e as usize] == 1 && a.w.net.edge_kind[e as usize].is_hsr()));
}

#[test]
fn t6611_a_crossover_alone_stays_single() {
    let (mut a, _, _) = run_stations(2, 1, [true, true]);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let e = live(&a).into_iter().find(|&e| a.w.net.is_crossover_single(e)).unwrap();
    let before = a.w.net.edge_recs.clone();
    let cash = a.cash();
    assert_eq!(a.rebuild_pieces(&[e], &[], 99.0, 0, 2), 1);
    assert_eq!((a.last_skipped(), a.issue_kinds()), (1, "AddTrack:Crossover".to_string()));
    assert_eq!(a.w.net.edge_recs, before);
    assert_eq!(a.cash(), cash);
}

#[test]
fn t6611_a_crossover_mark_survives_a_save() {
    use crate::track::save::{encode_at, OPEN_BODY_LEVEL};
    let (mut a, _, _) = run_stations(2, 1, [true, true]);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let marks = |api: &TrackApi| live(api).into_iter().map(|e| api.w.net.edge_recs[e as usize].is_crossover()).collect::<Vec<_>>();
    let expected: Vec<_> = live(&a).into_iter().map(|e| a.w.net.is_crossover_single(e)).collect();
    assert!(expected.contains(&true) && expected.contains(&false));
    assert_eq!(marks(&a), expected);
    for bytes in [a.save(), encode_at(&a.w.net, OPEN_BODY_LEVEL as u32)] {
        let mut b = api();
        assert!(b.load(&bytes));
        assert_eq!(marks(&b), expected);
    }
}

/// The y of edge `e`'s middle.
fn mid_y(a: &TrackApi, e: u32) -> f64 {
    crate::track::geom::pos_at(a.w.net.edge_pieces(e), a.w.net.edge_len[e as usize] / 2.0).1
}

/// A built quad run, (0, 0) to (6000, 0) doubled up, with a station 1 km from each end on the drawn pair and a line
/// between them.
fn quad_run() -> (TrackApi, [u32; 2], u32) {
    let mut a = api();
    a.set_cash(1e6);
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(6000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    assert_eq!(a.double_up(live(&a)[0]), 0, "{}", a.issue_kinds());
    let mut st = [0; 2];
    for (i, x) in [1000.0, 5000.0].into_iter().enumerate() {
        a.set_station_one(&[x, if i == 0 { 10.0 } else { -10.0 }]);
        assert_eq!(a.add_station(3, edge_at(&a, x, 0.0), x, 0.0, 200, format!("Q{i}")), 0, "{}", a.issues());
        a.set_station_one(&[]);
        st[i] = node_near(&a, x, 0.0);
    }
    let line = a.new_line_id();
    assert_eq!(a.set_line_with_trains(line, &st, 2, 1, 0, 30.0, 180.0, 0, 0, "Quad".into()), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    (a, st, line)
}

/// T-3339: quad track is two doubles. Picked whole it becomes two singles side by side, free, its stations
/// single-track stations and its line still running; one pair picked leaves single beside double.
#[test]
fn quad_track_goes_single_pair_by_pair() {
    let (mut a, st, line) = quad_run();
    let edges: Vec<u32> = live(&a).into_iter().filter(|&e| a.w.net.edge_tracks[e as usize] == 2).collect();
    let (express, drawn): (Vec<u32>, Vec<u32>) = edges.iter().partition(|&&e| mid_y(&a, e) > 4.0);
    assert!(!express.is_empty() && !drawn.is_empty());
    let q = a.rebuild_quote(&edges, &[], 99.0, 0, 1);
    assert_eq!((q[0], q[1] as usize, q[3]), (0.0, edges.len(), 0.0), "{q:?} {}", a.issue_kinds());
    let cash = a.cash();
    assert_eq!(a.rebuild_pieces(&edges, &[], 99.0, 0, 1), 0, "{}", a.issue_kinds());
    assert_eq!(a.cash(), cash);
    assert!(tracks_of(&a, &edges).iter().all(|&t| t == 1));
    assert!(st.iter().all(|&n| a.w.net.node_tracks(n) == 1));
    assert!(a.w.svc.lines[line as usize].running && !a.w.net.line_broken[line as usize]);

    let (mut a, _, line) = quad_run();
    let express: Vec<u32> = live(&a).into_iter().filter(|&e| mid_y(&a, e) > 4.0 && a.w.net.edge_tracks[e as usize] == 2).collect();
    let drawn: Vec<u32> = live(&a).into_iter().filter(|&e| mid_y(&a, e) < 4.0 && a.w.net.edge_tracks[e as usize] == 2).collect();
    assert_eq!(a.rebuild_pieces(&express, &[], 99.0, 0, 1), 0, "{}", a.issue_kinds());
    assert!(tracks_of(&a, &express).iter().all(|&t| t == 1));
    assert!(drawn.iter().all(|&e| a.w.net.edge_tracks[e as usize] == 2), "the drawn pair stays double");
    assert!(a.w.svc.lines[line as usize].running && !a.w.net.line_broken[line as usize]);
}

/// A one-way single branch joined to one track of the main (a stub runs one way, as a flyover's leg does) keeps
/// the main's piece it joins double. With a station at its end it runs both ways: the main goes single,
/// its join kept, counting again once the main is double.
#[test]
fn a_one_way_join_keeps_the_main_double_a_two_way_one_does_not() {
    let mut a = api();
    main_and_branch(&mut a);
    let j = node_near(&a, 2000.0, 0.0);
    let branch: Vec<u32> = live(&a).into_iter().filter(|&e| a.w.net.edge_tracks[e as usize] == 1).collect();
    assert!(branch.iter().all(|&e| a.w.net.edge_way(e) != 0), "the stub runs one way");
    let main = on_line(&a, 0.0);
    let at_j: Vec<u32> = main.iter().copied().filter(|&e| a.w.net.edge_a[e as usize] == j || a.w.net.edge_b[e as usize] == j).collect();
    assert_eq!(at_j.len(), 2);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    // the branch leaves eastward, so it is joined to a track of the west piece: that one stays, the east one goes
    let west = *at_j.iter().find(|&&e| a.w.net.node_x[a.w.net.edge_a[e as usize] as usize].min(a.w.net.node_x[a.w.net.edge_b[e as usize] as usize]) < 1.0).unwrap();
    let q = a.rebuild_quote(&main, &[], 99.0, 0, 1);
    assert_eq!((q[0], q[1], q[3], q[5]), (0.0, 1.0, 1.0, west as f64), "{q:?}");
    assert!(a.issue_kinds().contains("NoSingle:OneWay"), "{}", a.issue_kinds());
    // a station at the branch's end: both ways
    let end = node_near(&a, 3500.0, 1500.0);
    let (x, y) = (a.w.net.node_x[end as usize], a.w.net.node_y[end as usize]);
    assert_eq!(a.add_station(1, end, x, y, 200, "B".into()), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert!(branch.iter().all(|&e| a.w.net.edge_way(e) == 0));
    let joined = |a: &TrackApi| branch.iter().any(|&e| (0..2u32).any(|k| a.w.net.end_join(e << 1 | k) == Join::Link && a.w.net.join_applies(e << 1 | k)));
    assert!(joined(&a));
    assert_eq!(a.rebuild_pieces(&main, &[], 99.0, 0, 1), 0, "{}", a.issue_kinds());
    assert!(tracks_of(&a, &main).iter().all(|&t| t == 1));
    assert!(!joined(&a) && branch.iter().any(|&e| (0..2u32).any(|k| a.w.net.end_join(e << 1 | k) == Join::Link)), "the join is kept, not counted");
    assert_eq!(a.rebuild_pieces(&main, &[], 99.0, 0, 2), 0, "{}", a.issue_kinds());
    assert!(joined(&a), "and counts again");
}

/// A flying junction keeps the track at it double.
#[test]
fn a_flying_junction_keeps_its_track_double() {
    let mut a = api();
    a.set_cash(1e6);
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(6000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    assert_eq!(a.add_route(&ends(on_edge(&a, 2000.0, 0.0), free(3500.0, 1500.0)), &[], 2, false), 0, "{}", a.issues());
    let j = node_near(&a, 2000.0, 0.0);
    assert!(a.w.net.node_ports[j as usize].n >= 3);
    assert_eq!(a.set_flying(j, true), 0, "{}", a.issue_kinds());
    let at_j: Vec<u32> = live(&a).into_iter().filter(|&e| a.w.net.edge_a[e as usize] == j || a.w.net.edge_b[e as usize] == j).collect();
    assert_eq!(a.set_edges_tracks(&at_j, 1), 1);
    assert!(a.issue_kinds().contains("NoSingle:Flyover"), "{}", a.issue_kinds());
    assert!(tracks_of(&a, &at_j).iter().all(|&t| t == 2));
}


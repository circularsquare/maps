//! T-4038: one track of an intact double reversed or made two-way (`set_tracks_way`), spread along that track to the
//! branch points, its lines moved or the edit refused naming one, and undone exactly; the piece then drawn track by
//! track.

use crate::track::net::PathEntry;
use super::*;
use crate::track::compile::{WAY_AB, WAY_BA};
use crate::track::net::{path_dir, path_edge};

fn api(right_hand: bool) -> TrackApi {
    let mut a = TrackApi::new(-73.985, 40.758, right_hand);
    a.set_cash(1e9);
    a
}
fn free(x: f64, y: f64) -> [f64; 5] {
    [0.0, 0.0, x, y, 0.0]
}
fn ends(a: [f64; 5], b: [f64; 5]) -> Vec<f64> {
    a.iter().chain(b.iter()).copied().collect()
}
fn node_near(a: &TrackApi, x: f64, y: f64) -> u32 {
    let n = &a.w.net;
    let d = |k: u32| (n.node_x[k as usize] - x).hypot(n.node_y[k as usize] - y);
    (0..n.node_count() as u32).filter(|&k| n.node_ok(k)).min_by(|&p, &q| d(p).total_cmp(&d(q))).unwrap()
}
fn at_node(a: &TrackApi, n: u32) -> [f64; 5] {
    [1.0, n as f64, a.w.net.node_x[n as usize], a.w.net.node_y[n as usize], 0.0]
}
fn piece(a: &TrackApi, m: u32, n: u32, tracks: u8) -> u32 {
    let net = &a.w.net;
    (0..net.edge_count() as u32).find(|&e| net.edge_ok(e) && net.edge_a[e as usize] == m && net.edge_b[e as usize] == n && net.edge_tracks[e as usize] == tracks).unwrap()
}

struct Scene {
    a: TrackApi,
    w: u32,
    e: u32,
    /// the double X - M - Y, two pieces (a plain joint at M), between the junctions X and Y
    xm: u32,
    my: u32,
    bypass: u32,
}

/// Doubles W (0, 0) - X - M - Y - E (8000, 0), 2 km each, stations at W and E, and single track X - Y bowed 400 m
/// north, pinned both ways (so no join decides its way): X and Y are junctions, M a plain joint.
fn scene(right_hand: bool) -> Scene {
    let mut a = api(right_hand);
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(2000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    for k in 1..4 {
        let from = node_near(&a, 2000.0 * k as f64, 0.0);
        assert_eq!(a.add_route(&ends(at_node(&a, from), free(2000.0 * (k + 1) as f64, 0.0)), &[], 2, false), 0, "{}", a.issues());
    }
    let [w, x, m, y, e] = [0, 1, 2, 3, 4].map(|k| node_near(&a, 2000.0 * k as f64, 0.0));
    assert_eq!(a.add_route(&ends(at_node(&a, x), at_node(&a, y)), &[4000.0, 400.0, 0.0, 0.0], 1, false), 0, "{}", a.issues());
    for n in [w, e] {
        let (px, py) = (a.w.net.node_x[n as usize], a.w.net.node_y[n as usize]);
        assert_eq!(a.add_station(1, n, px, py, 200, "S".into()), 0, "{}", a.issues());
    }
    let bypass = piece(&a, x, y, 1);
    assert_eq!(a.set_edge_oneway(bypass, 3), 0, "{}", a.issues());
    let (xm, my) = (piece(&a, x, m, 2), piece(&a, m, y, 2));
    Scene { a, w, e, xm, my, bypass }
}

fn line(a: &mut TrackApi, stops: &[u32]) -> u32 {
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, stops, 4, 2, 0, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
    l
}

/// The slot of piece `e`'s track running `way`.
fn slot(a: &TrackApi, e: u32, way: u8) -> u8 {
    a.w.net.slot_ways(e).iter().position(|&w| w == way).unwrap() as u8
}

fn runs(a: &TrackApi, l: u32) -> bool {
    !a.w.net.line_broken[l as usize] && a.w.net.check_line(l).is_ok()
}

/// Whether `path` runs west (b to a) over piece `e`.
fn west_on(path: &[PathEntry], e: u32) -> bool {
    path.iter().any(|&p| path_edge(p) == e && path_dir(p) == 1)
}

/// The westbound track of X - M reversed: it spreads to M - Y (both pieces A A), the line out east keeps its path and
/// comes back over the bypass, the line out west is rerouted over it, each as planned, and both still run; the
/// pieces are drawn track by track; one undo puts back the records, paths and bytes.
#[test]
fn t4038_one_track_reversed_its_lines_moved_and_undone() {
    for rh in [true, false] {
        let Scene { mut a, w, e, xm, my, bypass } = scene(rh);
        let east = line(&mut a, &[w, e]);
        let west = line(&mut a, &[e, w]);
        assert!(runs(&a, east) && runs(&a, west));
        assert!(a.line_path_tracks(east).is_empty(), "a double by the running side keeps its lane stroke");
        let before = (a.w.net.edge_recs[xm as usize].clone(), a.w.net.edge_recs[my as usize].clone(), a.save());
        let paths = (a.w.net.line_path(east).to_vec(), a.w.net.line_path(west).to_vec());
        assert!(!paths.0.iter().any(|&p| path_edge(p) == bypass) && west_on(&paths.1, xm), "both on the double first");
        let s = slot(&a, xm, WAY_BA);
        let mut reach = a.track_way_reach(&[xm], &[s]);
        reach.sort_unstable();
        assert_eq!(reach, { let mut v = vec![xm, my]; v.sort_unstable(); v }, "out to the junctions X and Y");
        let fx = a.track_way_effects(&[xm], &[s], &[WAY_AB]);
        let named: Vec<(u32, bool)> = fx.chunks(2).map(|c| (c[0] as u32, c[1] == 1.0)).collect();
        assert!(named.contains(&(east, true)) && named.contains(&(west, true)), "both lines move, neither refuses: {named:?}");
        let (_, rows) = a.oneway_plan(&[(xm, s, WAY_AB)], true).unwrap();
        let planned = |l: u32| rows.iter().find(|r| r.0 == l).and_then(|r| r.1.clone());
        assert_eq!(a.set_tracks_way(&[xm], &[s], &[WAY_AB]), 0, "{}", a.issues());
        for p in [xm, my] {
            assert_eq!(a.w.net.slot_ways(p), [WAY_AB, WAY_AB], "both tracks east (rh {rh})");
            assert!(a.w.net.edge_recs[p as usize].recs().iter().all(|r| r.partner.is_none()), "A A has no pairs");
        }
        for l in [east, west] {
            assert_eq!(Some(a.w.net.line_path(l).to_vec()), planned(l).or(Some(if l == east { paths.0.clone() } else { paths.1.clone() })), "the stored path is the planned one");
            assert!(runs(&a, l), "line {l} runs (rh {rh})");
        }
        assert_eq!(a.w.net.line_path(east), &paths.0[..], "out east as before");
        let back = a.w.net.back_path(east).unwrap();
        assert!(!west_on(&back, xm) && back.iter().any(|&p| path_edge(p) == bypass), "back over the bypass: {back:?}");
        assert!(a.w.net.line_path(west).iter().any(|&p| path_edge(p) == bypass) && !west_on(a.w.net.line_path(west), xm), "out west over the bypass");
        let tracks = a.line_path_tracks(east);
        assert_eq!(tracks.len(), paths.0.len(), "the app is told each entry's track");
        a.undo();
        assert_eq!((a.w.net.edge_recs[xm as usize].clone(), a.w.net.edge_recs[my as usize].clone(), a.save()), before, "undone exactly (rh {rh})");
        assert_eq!((a.w.net.line_path(east).to_vec(), a.w.net.line_path(west).to_vec()), paths);
        assert!(runs(&a, east) && runs(&a, west));
    }
}

/// With the bypass pinned one way east, the westbound track reversed leaves the line no way back: refused naming
/// it, nothing changed.
#[test]
fn t4038_no_other_way_is_refused_naming_the_line() {
    for rh in [true, false] {
        let Scene { mut a, w, e, xm, bypass, .. } = scene(rh);
        assert_eq!(a.set_edge_oneway(bypass, 1), 0, "{}", a.issues());
        let l = line(&mut a, &[w, e]);
        let before = a.save();
        let s = slot(&a, xm, WAY_BA);
        let fx = a.track_way_effects(&[xm], &[s], &[WAY_AB]);
        assert_eq!(fx, [l as f64, 0.0], "named, with no way");
        assert_ne!(a.set_tracks_way(&[xm], &[s], &[WAY_AB]), 0);
        assert!(a.issues().contains(&format!("OneWayNoWay {{ line: {l} }}")), "{}", a.issues());
        assert_eq!(a.save(), before);
        assert!(runs(&a, l));
    }
}

/// One track made two-way (A and both: no station on X - M - Y, so it may share a way), then given back its default
/// way: the records come back exactly as laid by the running side, and two undos give back the first bytes.
#[test]
fn t4038_one_track_made_two_way_and_back() {
    for rh in [true, false] {
        let Scene { mut a, w, e, xm, my, .. } = scene(rh);
        let l = line(&mut a, &[w, e]);
        let first = (a.w.net.edge_recs[xm as usize].clone(), a.save());
        let s = slot(&a, xm, WAY_BA);
        assert_eq!(a.set_tracks_way(&[xm], &[s], &[3]), 0, "{}", a.issues());
        for p in [xm, my] {
            let ways = a.w.net.slot_ways(p);
            assert_eq!(ways.iter().filter(|&&x| x == (WAY_AB | WAY_BA)).count(), 1, "one track two-way on {p}: {ways:?}");
            assert!(a.w.net.edge_recs[p as usize].own_ways() && a.w.net.drawn_by_track(p));
        }
        let recs = a.w.net.edge_recs[xm as usize].recs().to_vec();
        assert_eq!(recs[s as usize].partner, Some(recs[s as usize].key), "a two-way track is its own partner");
        assert!(runs(&a, l));
        assert_eq!(a.set_tracks_way(&[xm], &[s], &[0]), 0, "{}", a.issues());
        assert_eq!(a.w.net.edge_recs[xm as usize], first.0, "its default way gives the running side's records back");
        assert!(!a.w.net.drawn_by_track(xm) && !a.w.net.drawn_by_track(my));
        assert!(runs(&a, l));
        a.undo();
        a.undo();
        assert_eq!((a.w.net.edge_recs[xm as usize].clone(), a.save()), first, "rh {rh}");
    }
}

/// A station on the traced segment refuses it (its platforms serve one track each way until they lie on tracks).
#[test]
fn t4038_a_station_on_the_segment_refuses() {
    let Scene { mut a, w, .. } = scene(true);
    let x = node_near(&a, 2000.0, 0.0);
    let wx = piece(&a, w, x, 2);
    let before = a.save();
    assert_ne!(a.set_tracks_way(&[wx], &[slot(&a, wx, WAY_BA)], &[WAY_AB]), 0);
    assert!(a.issues().contains(&format!("StationWays {{ node: {w} }}")), "{}", a.issues());
    assert_ne!(a.set_tracks_way(&[wx], &[0], &[3]), 0, "two-way shares a way too");
    assert_eq!(a.save(), before);
}

/// A A, mirrored (B A) and one track two-way, each saved and loaded: the same records, paths and bytes.
#[test]
fn t4038_own_ways_survive_a_save_and_load() {
    for rh in [true, false] {
        let Scene { mut a, w, e, xm, my, .. } = scene(rh);
        let (east, west) = (line(&mut a, &[w, e]), line(&mut a, &[e, w]));
        let (sw, se) = (slot(&a, xm, WAY_BA), slot(&a, xm, WAY_AB));
        for set in [vec![(sw, WAY_AB)], vec![(se, WAY_BA)], vec![(se, 3)]] {
            for (s, way) in set {
                assert_eq!(a.set_tracks_way(&[xm], &[s], &[way]), 0, "{}", a.issues());
            }
            let mut b = api(rh);
            assert!(b.load(&a.save()));
            for p in [xm, my] {
                assert_eq!(b.w.net.edge_recs[p as usize], a.w.net.edge_recs[p as usize], "rh {rh}, {:?}", a.w.net.slot_ways(p));
            }
            for l in [east, west] {
                assert_eq!(b.w.net.line_path(l), a.w.net.line_path(l));
                assert_eq!(b.w.net.back_path(l), a.w.net.back_path(l));
                assert!(runs(&b, l));
            }
            assert_eq!(b.save(), a.save());
        }
    }
}

/// One track of an A A double removed by its slot: the piece is single track running east with the kept track's
/// key, whichever of the two goes.
#[test]
fn t4038_one_track_of_an_aa_double_removed_by_slot() {
    for gone in [0u8, 1] {
        let Scene { mut a, xm, .. } = scene(true);
        let s = slot(&a, xm, WAY_BA);
        assert_eq!(a.set_tracks_way(&[xm], &[s], &[WAY_AB]), 0, "{}", a.issues());
        let kept = a.w.net.edge_recs[xm as usize].recs()[1 - gone as usize].key;
        assert_eq!(a.delete_tracks(&[xm], &[gone]), 0, "{}", a.issues());
        let recs = a.w.net.edge_recs[xm as usize].recs().to_vec();
        assert_eq!((recs.len(), recs[0].key, recs[0].way), (1, kept, 1), "the other track kept, running east");
    }
}

/// T-4520 (the branch review's 1): a way set on built track charges nothing, though the per-track price values the
/// same-way pair it makes above a double (`cost::tracks_share`): the built value follows the layout, the cash does not,
/// and undo and redo charge nothing either, however often.
#[test]
fn t4520_a_way_set_on_built_track_is_free() {
    let Scene { mut a, xm, bypass, .. } = scene(true);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let (cash, built) = (a.cash(), a.costs()[1]);
    let s = slot(&a, xm, WAY_BA);
    for _ in 0..3 {
        assert_eq!(a.set_tracks_way(&[xm], &[s], &[WAY_AB]), 0, "{}", a.issues());
        assert_eq!(a.w.net.slot_ways(xm), [WAY_AB, WAY_AB]);
        assert!(a.costs()[1] > built + 1e-6, "A A is valued above a double");
        assert_eq!(a.cash(), cash, "the way is free");
        assert_eq!(a.undo(), 0, "{}", a.issues());
        assert_eq!(a.cash(), cash, "and its undo");
        assert!((a.costs()[1] - built).abs() < 1e-6);
        assert_eq!(a.redo(), 0, "{}", a.issues());
        assert_eq!(a.cash(), cash, "and its redo");
        assert_eq!(a.undo(), 0, "{}", a.issues());
    }
    assert_eq!(a.set_edge_oneway(bypass, 1), 0, "{}", a.issues());
    assert_eq!(a.cash(), cash, "single track's way too");
}

/// T-4765: a station at M whose platforms name their tracks by slot, both pieces there losing a track: it goes by the
/// axis, both platforms on the one track, where it was refused (`Tracks`: the slot it named gone); undo gives back
/// every byte.
#[test]
fn t4765_a_station_by_slot_keeps_its_platforms_when_a_track_goes() {
    use crate::track::net::{PlatformAt, StationData};
    let Scene { mut a, xm, my, .. } = scene(true);
    let m = node_near(&a, 4000.0, 0.0);
    let at = [WAY_AB, WAY_BA].map(|w| Some(PlatformAt::Slot(slot(&a, xm, w))));
    let st = StationData { platform: 200, name: "M".into(), named: false, built: false, off: false, upgrades: 0, berth: None, day: 0, one: 0, fare: 0, own: String::new(), road: None, at: at.into(), id: None };
    assert_eq!(a.run(Op::Station { node: m, data: Some(st) }), 0, "{}", a.issues());
    assert!(a.w.net.by_track(m));
    let before = a.save();
    assert_eq!(a.delete_tracks(&[xm, my], &[0, 0]), 0, "{}", a.issues());
    assert_eq!((a.w.net.by_track(m), a.w.net.node_platforms(m).count()), (false, 2), "by the axis, both platforms kept");
    assert_eq!(a.undo(), 0, "{}", a.issues());
    assert_eq!(a.save(), before);
}

/// The anchor at `mid` on piece `e`, its platforms at `at` (`one` as `StationData::one`).
fn anchor(a: &mut TrackApi, e: u32, mid: f64, one: u8, at: [Option<crate::track::net::PlatformAt>; 2]) -> u32 {
    let (px, py, _) = crate::track::geom::pos_at(a.w.net.edge_pieces(e), mid);
    let s = a.w.net.alloc_node();
    assert_eq!(a.run(Op::Node { id: s, data: Some(crate::track::net::NodeData { x: px, y: py, level: 0, flying: false }) }), 0);
    let st = crate::track::net::StationData { platform: 200, name: "S".into(), named: false, built: false, off: false, upgrades: 0, berth: None, day: 0, one, fare: 0, own: String::new(), road: None, at: at.into(), id: None };
    assert_eq!(a.run(Op::Station { node: s, data: Some(st) }), 0, "{}", a.issues());
    s
}

/// T-4765: X - M made A A, an anchor on it with a platform on each track: trains running east stop at two platforms,
/// so passing tracks are refused there and ignored where bought anyway; and the double running one way has return
/// runs watched (`any_one_way`), which plain doubles do not.
#[test]
fn t4765_an_aa_anchor_takes_no_passing_tracks() {
    use crate::track::net::PlatformAt;
    use crate::track::upgrades::PASSING;
    let Scene { mut a, xm, .. } = scene(true);
    assert!(!a.w.net.any_one_way(), "two-way doubles and two-way single track");
    assert_eq!(a.set_tracks_way(&[xm], &[slot(&a, xm, WAY_BA)], &[WAY_AB]), 0, "{}", a.issues());
    assert!(a.w.net.any_one_way(), "a double running east on both tracks");
    let keys: Vec<u8> = a.w.net.edge_recs[xm as usize].recs().iter().map(|r| r.key).collect();
    let s = anchor(&mut a, xm, 1000.0, 0, [0, 1].map(|k| Some(PlatformAt::On { piece: xm, key: keys[k], mid: 1000.0 })));
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert_eq!((a.w.net.served_ways(s), a.w.net.two_platforms_a_way(s)), (1, true), "east only, at both platforms");
    assert_ne!(a.set_station_upgrade(&[s], PASSING, true), 0);
    assert!(a.issues().contains(&format!("PassingHere {{ node: {s} }}")), "{}", a.issues());
    let mut d = a.w.net.station_data(s).unwrap();
    d.upgrades |= PASSING;
    assert_eq!(a.run(Op::Station { node: s, data: Some(d) }), 0, "{}", a.issues());
    assert!(crate::track::capacity::active_node_tracks(&a.w.net, s) > 1);
    assert!(!crate::track::overtake::passing_at(&a.w.net, s), "bought anyway: no passing tracks to pool");
}

/// T-4765: a one-track anchor on the A A double near M, its platform on the track `anchor_at` would not pick, its
/// platform lengthened over the joint (X - M and M - Y joined): the platform stays on its track.
#[test]
fn t4765_a_lengthened_anchor_keeps_its_track() {
    use crate::track::net::PlatformAt;
    let Scene { mut a, xm, .. } = scene(true);
    assert_eq!(a.set_tracks_way(&[xm], &[slot(&a, xm, WAY_BA)], &[WAY_AB]), 0, "{}", a.issues());
    let mid = 1850.0;
    let laid = match a.w.net.anchor_at(xm, mid, 1)[0] {
        Some(PlatformAt::On { key, .. }) => key,
        x => panic!("{x:?}"),
    };
    let key = a.w.net.edge_recs[xm as usize].recs().iter().map(|r| r.key).find(|&k| k != laid).unwrap();
    let s = anchor(&mut a, xm, mid, 1, [Some(PlatformAt::On { piece: xm, key, mid }), None]);
    assert_eq!(a.set_station_props(s, 400, "S".into()), 0, "{}", a.issues());
    assert!(a.w.net.edge_len[xm as usize] > 3900.0, "joined over M");
    assert_eq!(a.w.net.station_data(s).unwrap().at.axis, [Some(PlatformAt::On { piece: xm, key, mid }), None]);
}

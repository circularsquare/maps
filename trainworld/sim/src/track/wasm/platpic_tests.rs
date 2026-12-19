use super::platpic::PICTURE_ROW;
use super::*;

/// The picture as (station, place kind, rows of (way, platform, lines)), groups and rows up first.
fn picture(a: &TrackApi, n: u32) -> (f64, Vec<(f64, f64, Vec<(u8, f64, Vec<u32>)>)>) {
    let v = a.station_picture(n);
    let mut k = 2;
    let mut groups = vec![];
    for _ in 0..v[1] as usize {
        let (st, kind, rows) = (v[k], v[k + 1], v[k + 4] as usize);
        k += 5;
        let mut rs = vec![];
        for _ in 0..rows {
            let nl = v[k + 7] as usize;
            rs.push((v[k + 2] as u8, v[k + 3], v[k + PICTURE_ROW..k + PICTURE_ROW + nl].iter().map(|&l| l as u32).collect()));
            k += PICTURE_ROW + nl;
        }
        groups.push((st, kind, rs));
    }
    assert_eq!(k, v.len());
    (v[0], groups)
}

/// The picture of `n`'s first group as `right` and its rows of (track key, platform, edges), top down.
fn key_rows(a: &TrackApi, n: u32) -> (f64, Vec<(u8, f64, u8)>) {
    let v = a.station_picture(n);
    let mut k = 7;
    let mut out = vec![];
    for _ in 0..v[6] as usize {
        out.push((v[k + 1] as u8, v[k + 3], v[k + 8] as u8));
        k += PICTURE_ROW + v[k + 7] as usize;
    }
    (v[0], out)
}

/// A station of `platform` m on the piece nearest (x, y), and its stop node.
fn station(a: &mut TrackApi, x: f64, y: f64, platform: u16, name: &str) -> u32 {
    let near = |a: &TrackApi, x: f64, y: f64| (0..a.w.net.edge_count() as u32).filter(|&e| a.w.net.edge_ok(e)).min_by(|&e, &f| a.w.net.project(e, x, y).1.total_cmp(&a.w.net.project(f, x, y).1)).unwrap();
    assert_eq!(a.add_station(2, near(a, x, y), x, y, platform, name.into()), 0, "{}", a.issues());
    (0..a.w.net.node_count() as u32)
        .filter(|&n| a.w.net.platform_len(n) > 0)
        .min_by(|&n, &m| {
            let dist = |k: u32| (a.w.net.node_x[k as usize] - x).hypot(a.w.net.node_y[k as usize] - y);
            dist(n).total_cmp(&dist(m))
        })
        .unwrap()
}

fn line(a: &mut TrackApi, stops: &[u32]) -> u32 {
    let id = a.new_line_id();
    assert_eq!(a.set_line_with_trains(id, stops, 4, 2, 0, 30.0, 180.0, 0, 0, "Line".into()), 0, "{}", a.issue_kinds());
    id
}

/// T-5229: adding a platform to an unplatformed 3rd track on a blueprint or constructed anchor station.
#[test]
fn t5229_add_platform_on_third_track() {
    let mut a = TrackApi::new(-73.985, 40.758, true);
    a.set_cash(1e6);
    let ends = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 4000.0, 0.0, 0.0];
    assert_eq!(a.add_route(&ends, &[], 2, false), 0, "{}", a.issues());
    let e = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e)).unwrap();
    let (x, y, _) = geom::pos_at(a.w.net.edge_pieces(e), 2000.0);
    assert_eq!(a.add_station_as(3, e, x, y, 200, "S".into(), super::stations::TEMPLATE_SIDE, 2, x, y), 0, "{}", a.issues());
    let m = (0..a.w.net.node_count() as u32).find(|&n| a.w.net.node_ok(n) && a.w.net.anchor_of(n).is_some()).unwrap();

    // Add a 3rd track on the right (south): existing 2 tracks keep their [+200, -200] offsets and the new track clears the right side platform (-1200)
    assert_eq!(a.add_track(&[e], -1), 0, "{}", a.issues());
    assert_eq!(super::addtrack_tests::base_cm(&a, e), vec![200, -200, -600]);
    assert_eq!(super::addtrack_tests::drawn_cm(&a, e, 2000.0), vec![200, -200, -1200]);

    let parse_rows = |a: &TrackApi| key_rows(a, m);

    let (right, rows) = parse_rows(&a);
    assert_eq!(rows.len(), 3);
    assert!(rows[0].1 >= 0.0 && rows[1].1 >= 0.0 && rows[2].1 < 0.0, "{rows:?}");
    let k2 = rows[2].0;

    // Refuses adding onto an already-platformed track or nonexistent key
    assert_ne!(a.add_station_platform(m, rows[0].0, right, 1, 0), 0);
    assert!(a.issue_kinds().contains("PlatformsThere"), "{}", a.issue_kinds());
    assert_ne!(a.add_station_platform(m, 250, right, 1, 0), 0);
    assert!(a.issue_kinds().contains("PlatformOffTrack"), "{}", a.issue_kinds());

    // Blueprint station: adding a platform below track 3 lands directly (not held)
    assert_eq!(a.add_station_platform(m, k2, right, 0, 1), 0, "{}", a.issues());
    let (_, rows) = parse_rows(&a);
    assert!(rows[2].1 >= 0.0 && rows[2].2 == 4, "blueprint platform on track 3 bottom edge: {rows:?}");

    // Undo, construct 2-track station + 3rd track, then add platform on track 3: lands held until Construct
    assert_eq!(a.undo(), 0);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let (right, rows) = parse_rows(&a);
    assert!(rows[2].1 < 0.0, "track 3 unplatformed after undo + construct: {rows:?}");
    assert_eq!(a.add_station_platform(m, rows[2].0, right, 0, 1), 0, "{}", a.issues());
    let (_, rows) = parse_rows(&a);
    assert!(rows[2].1 >= 0.0 && (rows[2].2 & 15) == 4 && (rows[2].2 >> 4) == 2, "built station platform held on track 3: {rows:?}");
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let (_, rows) = parse_rows(&a);
    assert!(rows[2].1 >= 0.0 && rows[2].2 == 4, "laid after construct: {rows:?}");
}

/// T-5860: at a count change (double into single), trains arriving off single track stop at the platform on the home
/// track running their way (`home_mate` way pick + `home_track`). Tested with both home orientations (`west` drawn
/// eastward into M, where slot 0 is westbound, and drawn westward from M, where slot 0 is eastbound so a naive
/// "first mate" fallback would pick the wrong platform).
#[test]
fn t5860_trains_off_single_track_stop_at_their_ways_platform() {
    use super::trackpaths_tests::{api, at_node, ends, free, node_near};
    use crate::track::compile::{WAY_AB, WAY_BA};
    use crate::track::net::{PlatformAt, PlatformsAt, StationData, Where};

    for flip in [false, true] {
        let mut a = api();
        assert_eq!(a.add_route(&ends(free(2000.0, 0.0), free(4000.0, 0.0)), &[], 1, false), 0, "{}", a.issues());
        let m = node_near(&a, 2000.0, 0.0);
        let joint = at_node(&a, m);
        let west_tip = free(0.0, 0.0);
        let route = if flip { ends(joint, west_tip) } else { ends(west_tip, joint) };
        assert_eq!(a.add_route(&route, &[], 2, false), 0, "{}", a.issues());
        let west_end = u8::from(!flip);
        let st = StationData { platform: 200, name: "M".into(), named: false, built: false, off: false, upgrades: 0, berth: None, day: 0, one: 0, fare: 0, own: String::new(), road: None, at: PlatformsAt::default(), id: None };
        assert_eq!(a.run(Op::Station { node: m, data: Some(st) }), 0, "{}", a.issues());
        let west = (0..a.w.net.edge_count() as u32)
            .find(|&e| a.w.net.edge_ok(e) && a.w.net.end_node(e, u32::from(west_end)) == m && a.w.net.edge_recs[e as usize].n() == 2)
            .expect("west 2-track piece");
        let east = a.w.net.node_ports[m as usize].ends().iter().map(|&c| c >> 1).find(|&e| e != west).expect("east 1-track piece");

        let at = a.w.net.anchor_laid(west, Where::End(west_end), 0, false);
        let d = a.w.net.station_data(m).unwrap();
        assert_eq!(a.run(Op::Station { node: m, data: Some(StationData { at, ..d }) }), 0, "flip={flip}: {}", a.issues());
        assert_eq!(a.w.net.home_of(m), Some((west, Where::End(west_end))), "flip={flip}");

        let w = station(&mut a, 500.0, 0.0, 200, "W");
        let e = station(&mut a, 3500.0, 0.0, 200, "E");
        let l = line(&mut a, &[w, m, e]);
        assert!(!a.line_broken(l) && a.w.net.check_line(l).is_ok(), "L runs (flip={flip})");
        // Refresh west after line() may split it to lay a crossover near W.
        let (west, w_where) = a.w.net.home_of(m).expect("home of m after line");
        assert_eq!(w_where, Where::End(west_end), "flip={flip}");
        assert_eq!(a.w.net.end_node(west, u32::from(west_end)), m, "home piece ends at m (flip={flip})");

        // On west: eastbound runs AB when !flip and BA when flip; westbound is the opposite (away from m).
        let (eb_bit, wb_bit) = if flip { (WAY_BA, WAY_AB) } else { (WAY_AB, WAY_BA) };
        let west_ways = a.w.net.slot_ways(west);
        let west_recs = a.w.net.edge_recs[west as usize].recs();
        let eb_key = west_recs.iter().enumerate().find(|&(i, _)| west_ways[i] & eb_bit != 0).map(|(_, r)| r.key).expect("eastbound key");
        let (wb_slot, wb_key) = west_recs.iter().enumerate().find(|&(i, _)| west_ways[i] & wb_bit != 0).map(|(i, r)| (i, r.key)).expect("westbound key");
        assert_ne!(eb_key, wb_key);
        if flip {
            assert_ne!(wb_slot, 0, "mirror fixture puts westbound in slot 1 so first-mate fallback would fail");
        }

        let single_t = a.w.net.piece_tracks(east).next().expect("single track on east");
        assert_eq!(a.w.net.home_track(m, single_t), Some(wb_key), "home_track of single track gives westbound key (flip={flip})");

        let svc = a.svc_line(l).expect("line L svc").clone();
        for (ri, r) in svc.runs.iter().enumerate() {
            assert!(a.w.net.run_passes(&r.piece_path(&a.w.net), &r.stop_idx, false).iter().all(|&p| !p), "run {ri} never passes (flip={flip})");
            let k = *r.stop_idx.iter().find(|&&k| r.nodes[k as usize] == m).expect("run stops at M");
            let p = r.segs[k as usize - 1];
            let side_in = a.w.net.d_arrive_side(p).unwrap_or(0);
            let sp = a.w.net.stop_point(m, side_in, a.w.net.d_track(p.edge())).expect("stop point at M");
            let Some(PlatformAt::On { key, .. }) = a.w.net.platform(sp.platform).and_then(|q| q.at()) else {
                panic!("expected On platform at M");
            };
            let want_key = if ri == 0 { eb_key } else { wb_key };
            assert_eq!(key, want_key, "run {ri} stops on its way's platform (flip={flip})");
        }

        let (eb_side, wb_side) = if flip { (1, 0) } else { (0, 1) };
        assert_eq!(a.w.net.side_places(m, eb_side), vec![eb_key], "eastbound side has eastbound key (flip={flip})");
        assert_eq!(a.w.net.side_places(m, wb_side), vec![wb_key], "westbound side has westbound key (flip={flip})");

        let (_, groups) = picture(&a, m);
        assert_eq!(groups.len(), 1);
        let rows = &groups[0].2;
        assert_eq!(rows.len(), 2, "both home tracks shown (flip={flip}): {rows:?}");
        assert!(rows.iter().all(|r| r.1 >= 0.0 && r.2 == vec![l]), "picture lists L beside both platforms (flip={flip}): {rows:?}");
    }
}

/// T-7120: on a constructed station, removing a platform edge held until Construct drops its use at once so map
/// chevrons go away immediately; undo restores the use and Construct leaves only the kept edge.
#[test]
fn t7120_an_edge_going_away_drops_its_use() {
    use crate::track::net::{face_use, ALIGHT_ONLY, FACE_LEFT, FACE_RIGHT, FACE_SIDES};

    let mut a = TrackApi::new(-73.985, 40.758, true);
    a.set_cash(1e6);
    let ends = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 4000.0, 0.0, 0.0];
    assert_eq!(a.add_route(&ends, &[], 2, false), 0, "{}", a.issues());
    let e = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e)).unwrap();
    let (x, y, _) = geom::pos_at(a.w.net.edge_pieces(e), 2000.0);
    assert_eq!(a.add_station_as(3, e, x, y, 200, "S".into(), super::stations::TEMPLATE_SIDE, 2, x, y), 0, "{}", a.issues());
    let m = (0..a.w.net.node_count() as u32).find(|&n| a.w.net.node_ok(n) && a.w.net.anchor_of(n).is_some()).unwrap();

    // Give track 0's platform an edge on each side while still a blueprint, then Construct.
    let (right, rows) = key_rows(&a, m);
    let p0 = rows[0].1 as u32;
    assert_eq!(a.set_platform_edges(m, p0, right, 1, 1), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert!(!a.w.net.station_planned(m));

    let down_right = a.w.net.up_is_piece_left(e, 2000.0, right);
    let slot0_face = |a: &TrackApi| {
        let f = a.station_faces(m);
        assert!(f.len() >= 2 && f[0] == 0, "slot 0 present: {f:?}");
        u16::from(f[1])
    };

    // Setting uses (both, disembarking only) applies at once and station_faces carries the disembarking use.
    assert_eq!(a.set_platform_edges(m, p0, right, 1, 3), 0, "{}", a.issues());
    assert!(!a.w.net.station_planned(m));
    let f0 = slot0_face(&a);
    assert_eq!(f0 & FACE_SIDES, FACE_SIDES);
    assert_eq!(face_use(f0, !down_right), 0);
    assert_eq!(face_use(f0, down_right), ALIGHT_ONLY);

    // Taking the disembarking edge away holds the side change until Construct but drops its use at once.
    assert_eq!(a.set_platform_edges(m, p0, right, 1, 0), 0, "{}", a.issues());
    assert!(a.w.net.station_planned(m));
    let (_, rows) = key_rows(&a, m);
    assert_eq!(rows[0].2 & 15, 1, "picture shows only the kept edge: {rows:?}");
    assert_eq!(rows[0].2 >> 4, 2, "picture marks the bottom edge held: {rows:?}");
    let f0 = slot0_face(&a);
    assert_eq!(f0 & FACE_SIDES, FACE_SIDES, "going-away side stays laid until Construct");
    assert_eq!(face_use(f0, down_right), 0, "going-away edge drops its use at once");
    assert_eq!(face_use(f0, !down_right), 0);

    // Undo brings the disembarking use back.
    assert_eq!(a.undo(), 0, "{}", a.issues());
    assert!(!a.w.net.station_planned(m));
    assert_eq!(face_use(slot0_face(&a), down_right), ALIGHT_ONLY);

    // Removing again and Constructing leaves only the kept edge.
    assert_eq!(a.set_platform_edges(m, p0, right, 1, 0), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert!(!a.w.net.station_planned(m));
    let (_, rows) = key_rows(&a, m);
    assert_eq!(rows[0].2, 1, "one edge left after Construct: {rows:?}");
    assert_eq!(slot0_face(&a), if down_right { FACE_LEFT } else { FACE_RIGHT });
}

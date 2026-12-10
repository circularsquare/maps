//! T-3964: the station panel's platform picture (`station_picture`).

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
            rs.push((v[k + 2] as u8, v[k + 3], v[k + 10..k + 10 + nl].iter().map(|&l| l as u32).collect()));
            k += 10 + nl;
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
        k += 10 + v[k + 7] as usize;
    }
    (v[0], out)
}

/// An 8 km straight run west to east of `tracks`, stations at 1, 4 and 7 km on the piece through y = 0.
fn run(tracks: u8) -> (TrackApi, [u32; 3]) {
    run_at(tracks, 0.0, [1000.0, 4000.0, 7000.0])
}

/// The same run heading `h` (radians), stations `at` m along it.
fn run_at(tracks: u8, h: f64, at: [f64; 3]) -> (TrackApi, [u32; 3]) {
    let mut a = TrackApi::new(-73.985, 40.758, true);
    a.set_auto_crossovers(false);
    a.old_quads = true;
    a.set_cash(1e6);
    let (c, s) = (h.cos(), h.sin());
    let ends = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 8000.0 * c, 8000.0 * s, 0.0];
    assert_eq!(a.add_route(&ends, &[], tracks, false), 0, "{}", a.issues());
    let mut st = [0; 3];
    for (i, d) in at.into_iter().enumerate() {
        let (x, y) = (d * c, d * s);
        st[i] = station(&mut a, x, y, 200, ["S0", "Mid", "S1"][i]);
    }
    (a, st)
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

/// Where the picture of `n` would place a twin on the pair beside: its place kind and id, and its first row's x, y.
fn twin_place(a: &TrackApi, n: u32) -> Option<(u32, f64, f64, f64)> {
    let v = a.station_picture(n);
    let mut k = 2;
    for _ in 0..v[1] as usize {
        let (st, kind, id, rows) = (v[k], v[k + 1], v[k + 2], v[k + 4] as usize);
        if st < 0.0 {
            return Some((kind as u32, id, v[k + 5 + 4], v[k + 5 + 5]));
        }
        k += 5;
        for _ in 0..rows {
            k += 10 + v[k + 7] as usize;
        }
    }
    None
}

/// The stations a picture shows, ascending.
fn shown(a: &TrackApi, n: u32) -> Vec<u32> {
    let mut s: Vec<u32> = picture(a, n).1.iter().filter(|g| g.0 >= 0.0).map(|g| g.0 as u32).collect();
    s.sort_unstable();
    s
}

fn line(a: &mut TrackApi, stops: &[u32]) -> u32 {
    let id = a.new_line_id();
    assert_eq!(a.set_line_with_trains(id, stops, 4, 2, 0, 30.0, 180.0, 0, 0, "Line".into()), 0, "{}", a.issue_kinds());
    id
}

/// Double track: north track westbound up top, its platform the one against the axis; a line on both; one platform
/// taken away leaves its track bare; a line ending there on that track names itself in the refusal.
#[test]
fn double_track_station() {
    let (mut a, [s0, mid, s1]) = run(2);
    let l = line(&mut a, &[s0, mid, s1]);
    let (right, g) = picture(&a, mid);
    assert!(right.cos() > 0.99, "east is right: {right}");
    assert_eq!(g.len(), 1);
    let rows = &g[0].2;
    assert_eq!(rows.iter().map(|r| r.0).collect::<Vec<_>>(), vec![2, 1], "westbound north (up), eastbound south");
    assert!(rows.iter().all(|r| r.1 >= 0.0 && r.2 == vec![l]), "{rows:?}");
    assert_ne!(rows[0].1, rows[1].1);
    // eastbound only
    assert_eq!(a.set_station_way(mid, 0.0), 0, "{}", a.issue_kinds());
    let (_, g) = picture(&a, mid);
    assert_eq!((g[0].2[0].1, g[0].2[0].2.clone()), (-1.0, vec![]), "the westbound track runs past");
    assert!(g[0].2[1].1 >= 0.0 && g[0].2[1].2 == vec![l]);
    // back on both, then a line ending at Mid from the east: removing the westbound platform succeeds
    // and drops Mid from `end`, with undo/redo restoring both the platform and the stop (T-5249).
    assert_eq!(a.set_station_tracks(mid, false), 0);
    let end = line(&mut a, &[s1, mid]);
    let (_, g) = picture(&a, mid);
    assert!(g[0].2[0].2.contains(&end) && !g[0].2[1].2.contains(&end), "it turns at the westbound platform: {g:?}");
    let before = a.save();
    assert_eq!(a.set_station_way(mid, 0.0), 0, "{}", a.issue_kinds());
    assert_eq!(a.line_stops(end), vec![s1], "end stop dropped when its platform is removed");
    assert_eq!(a.undo(), 0);
    assert_eq!(a.save(), before, "undo restores platform and dropped stop");
    assert_eq!(a.redo(), 0);
    assert_eq!(a.line_stops(end), vec![s1], "redo removes platform and stop again");
}

/// Track running at 110 degrees: right is that way (north by the nearest compass word) though `one_for_travel` calls
/// it the way against its axis; the switch to that way keeps the platform of the row whose trains head right.
#[test]
fn rotated_track_station() {
    let h = 110f64.to_radians();
    let (mut a, [_, mid, _]) = run_at(2, h, [1000.0, 4000.0, 7000.0]);
    let (right, g) = picture(&a, mid);
    assert!((right - h).abs() < 1e-6, "{right}");
    assert_eq!(g[0].2.iter().map(|r| r.0).collect::<Vec<_>>(), vec![2, 1]);
    assert_eq!(a.set_station_way(mid, h), 0, "{}", a.issue_kinds());
    let (_, g) = picture(&a, mid);
    assert!(g[0].2[1].1 >= 0.0 && g[0].2[0].1 < 0.0, "{g:?}");
}

/// At a line's end on double track every train has the one stop point, so the line shows on the track it arrives
/// on and the one it leaves by.
#[test]
fn end_station_on_double_track() {
    let (mut a, [s0, mid, s1]) = run_at(2, 0.0, [0.0, 4000.0, 8000.0]);
    assert_eq!(a.w.net.node_ports[s1 as usize].n, 1, "a track end");
    let l = line(&mut a, &[s0, mid, s1]);
    let (_, g) = picture(&a, s1);
    assert_eq!(g[0].2.len(), 2);
    assert_eq!(g[0].2.iter().filter(|r| r.1 >= 0.0 && r.2 == vec![l]).count(), 1, "{g:?}");
}

/// Single track: a passing loop is two rows, one each way; without it one two-way row.
#[test]
fn single_track_station() {
    let (mut a, [s0, mid, s1]) = run(1);
    let l = line(&mut a, &[s0, mid, s1]);
    let (_, g) = picture(&a, mid);
    let rows = &g[0].2;
    assert_eq!(rows.iter().map(|r| r.0).collect::<Vec<_>>(), vec![2, 1], "{rows:?}");
    assert!(rows.iter().all(|r| r.1 >= 0.0 && r.2 == vec![l]), "{rows:?}");
    // the loop is track now: a platform removed leaves the station on the loop's two tracks with one platform
    assert_eq!(a.set_station_tracks(mid, true), 0, "{}", a.issue_kinds());
    assert_eq!(a.station_one(mid), 1, "a stop one way");
    let (_, g) = picture(&a, mid);
    assert_eq!(g[0].2.len(), 2, "the loop's two tracks");
    assert_eq!(g[0].2.iter().filter(|r| r.1 >= 0.0).count(), 1, "one platform");
}

/// Quad: the pair beside shows with no station until one is placed there, then as the twin.
#[test]
fn quad_station_and_its_twin() {
    let (mut a, [_, mid, _]) = run(4);
    let (_, g) = picture(&a, mid);
    assert_eq!(g.len(), 2, "{g:?}");
    let other = g.iter().find(|x| x.0 != mid as f64).unwrap();
    assert_eq!((other.0, other.1 > 0.0, other.2.len()), (-1.0, true, 2));
    assert!(other.2.iter().all(|r| r.1 < 0.0));
    // place a station where the picture says, on the track of the first row
    let (kind, id, x, y) = twin_place(&a, mid).unwrap();
    a.set_station_one(&[x, y]);
    assert_eq!(a.add_station(kind, id as u32, x, y, 200, String::new()), 0, "{}", a.issues());
    a.set_station_one(&[]);
    let (_, g) = picture(&a, mid);
    assert_eq!(g.len(), 2);
    let twin = g.iter().find(|x| x.0 != mid as f64).unwrap();
    assert!(twin.0 >= 0.0 && twin.1 as u8 & 3 == 3, "a station on its home piece (T-5861): {g:?}");
    assert_eq!(a.w.net.station_name(twin.0 as u32), a.w.net.station_name(mid), "named alike");
    assert_eq!(twin.2.iter().filter(|r| r.1 >= 0.0).count(), 1, "one platform: {:?}", twin.2);
}

/// T-5227: a twin on quad with a shorter platform, its middle off Mid's but within Mid's platform: each station's
/// picture holds both, and is the same picture.
#[test]
fn t5227_short_twin_off_middle_shows_one_picture() {
    let (mut a, [_, mid, _]) = run(4);
    let (_, _, x, y) = twin_place(&a, mid).unwrap();
    // on the piece beside 60 m along: within half Mid's 200 m, beyond half its own 100 m
    let x = x + 60.0 * a.w.net.k_at(y);
    a.set_station_one(&[x, y]);
    let twin = station(&mut a, x, y, 100, "");
    a.set_station_one(&[]);
    let mut both = vec![mid, twin];
    both.sort_unstable();
    assert_eq!(shown(&a, mid), both);
    assert_eq!(a.station_picture(mid), a.station_picture(twin));
}

/// T-5227 (E Houston St): a third pair drawn beside quad shares its slot with the far pair, so the middle pair has two
/// pairs across, the empty one listed first. A station on an outer pair and its twin on the middle one show one
/// picture of the two, with no empty pair in it.
#[test]
fn t5227_twin_on_middle_of_three_pairs_shows_one_picture() {
    let mut a = TrackApi::new(-73.985, 40.758, true);
    a.set_cash(1e6);
    let k = a.w.net.k_at(0.0);
    let pitch = QUAD_SPACING * k;
    let mut pairs = vec![];
    for i in 0..3 {
        let y = i as f64 * pitch;
        let ends = [0.0, 0.0, 0.0, y, 0.0, 0.0, 0.0, 3000.0, y, 0.0];
        assert_eq!(a.add_route(&ends, &[], 2, false), 0, "{}", a.issues());
        pairs.push((0..a.w.net.edge_count() as u32).filter(|&e| a.w.net.edge_ok(e)).max().unwrap());
    }
    let b = a.w.net.new_bundle();
    for (p, slot) in [(pairs[2], 0), (pairs[0], 0), (pairs[1], 1)] {
        a.w.net.set_bundle_of(p, Bundle { id: b, slot });
    }
    a.set_station_one(&[1500.0, -10.0]);
    let q = station(&mut a, 1500.0, 0.0, 200, "Q");
    a.set_station_one(&[1500.0, pitch + 10.0]);
    let six = station(&mut a, 1500.0, pitch, 200, "6");
    a.set_station_one(&[]);
    let mut both = vec![q, six];
    both.sort_unstable();
    assert_eq!(shown(&a, six), both);
    assert!(twin_place(&a, six).is_none(), "no empty pair beside a station with a twin");
    assert_eq!(a.station_picture(q), a.station_picture(six));
}

/// T-5183: moving platforms of a 2-track station window on a 4-track piece to the outer tracks (outer side platforms)
/// clears the inner spread, keeps working on a constructed station, undoes cleanly, and refuses occupied/invalid keys.
#[test]
fn t5183_move_platform_to_outer_four_track_faces() {
    let mut a = TrackApi::new(-73.985, 40.758, true);
    a.set_cash(1e9);
    let ends = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 4000.0, 0.0, 0.0];
    assert_eq!(a.add_route(&ends, &[], 4, false), 0, "{}", a.issues());
    let e = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e)).unwrap();
    let (x, y, _) = geom::pos_at(a.w.net.edge_pieces(e), 2000.0);
    // 2-track Side platforms window near the middle of 4 tracks places platforms on inner slots 1 and 2
    assert_eq!(a.add_station_as(3, e, x, y, 200, "Local".into(), super::stations::TEMPLATE_SIDE, 2, x, y), 0, "{}", a.issues());
    let m = (0..a.w.net.node_count() as u32).find(|&n| a.w.net.node_ok(n) && a.w.net.anchor_of(n).is_some()).unwrap();
    assert_eq!(a.station_slots(m), vec![1, 2]);
    assert!(!a.spreads().is_empty(), "inner side platforms spread the outer tracks");

    let parse_rows = |a: &TrackApi| key_rows(a, m);

    let (right, rows) = parse_rows(&a);
    assert_eq!(rows.len(), 4);
    assert!(rows[0].1 < 0.0 && rows[1].1 >= 0.0 && rows[2].1 >= 0.0 && rows[3].1 < 0.0, "{rows:?}");
    let (k0, p1, p2, k3) = (rows[0].0, rows[1].1 as u32, rows[2].1 as u32, rows[3].0);

    // T-5431: onto a track with a platform of the station, the two trade tracks
    assert_eq!(a.move_platform(m, p1, rows[2].0, right, 0, 1), 0, "{}", a.issues());
    let (_, traded) = parse_rows(&a);
    assert_eq!((traded[1].1, traded[2].1), (p2 as f64, p1 as f64), "{traded:?}");
    assert_eq!(a.station_slots(m), vec![1, 2]);
    assert_eq!(a.undo(), 0);
    assert_eq!(parse_rows(&a).1, rows);
    // Refuses a nonexistent key
    assert_ne!(a.move_platform(m, p1, 250, right, 1, 0), 0);
    assert!(a.issue_kinds().contains("PlatformOffTrack"), "{}", a.issue_kinds());

    // Move inner platforms to outer faces (slot 0 up, slot 3 down)
    assert_eq!(a.move_platform(m, p1, k0, right, 1, 0), 0, "{}", a.issues());
    assert_eq!(a.move_platform(m, p2, k3, right, 0, 1), 0, "{}", a.issues());
    assert_eq!(a.station_slots(m), vec![0, 3]);
    assert!(a.spreads().is_empty(), "outer side platforms take no spread");
    let (_, rows) = parse_rows(&a);
    assert_eq!(rows.iter().map(|r| (r.1 >= 0.0, r.2)).collect::<Vec<_>>(), vec![(true, 1), (false, 0), (false, 0), (true, 4)]);

    // Undo restores inner slots, then construct and move again on a built station
    assert_eq!(a.undo(), 0);
    assert_eq!(a.undo(), 0);
    assert_eq!(a.station_slots(m), vec![1, 2]);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let (right, rows) = parse_rows(&a);
    let (k0, p1, p2, k3) = (rows[0].0, rows[1].1 as u32, rows[2].1 as u32, rows[3].0);
    assert_eq!(a.move_platform(m, p1, k0, right, 1, 0), 0, "{}", a.issues());
    assert_eq!(a.move_platform(m, p2, k3, right, 0, 1), 0, "{}", a.issues());
    assert_eq!(a.station_slots(m), vec![0, 3]);
    assert!(a.spreads().is_empty(), "built station outer side platforms take no spread");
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
    assert_eq!(a.w.net.edge_recs[e as usize].recs().iter().map(|r| (a.w.net.edge_recs[e as usize].slot_off_m(a.w.net.edge_recs[e as usize].slot_of(r.key).unwrap() as usize) * 100.0).round() as i16).collect::<Vec<_>>(), vec![200, -200, -1200]);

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

/// T-5431: a by-track node station's platform (`PlatformAt::Slot`) moves to another track's slot as the picture's drag
/// asks, trades slots with the station's platform already on the track it moves to, and undoes cleanly.
#[test]
fn t5431_move_slot_platform_to_another_track() {
    use super::trackpaths_tests::{api, ends, free, node_near};
    use crate::track::compile::{WAY_AB, WAY_BA};
    use crate::track::net::{Join, PlatformAt, PlatformsAt, StationData, Tracks, Where};
    use crate::track::tracks::TrackRec;
    for by_end in [false, true] {
        let mut a = api();
        assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(2000.0, 0.0)), &[], 4, false), 0, "{}", a.issues());
        let m = node_near(&a, 2000.0, 0.0);
        assert_eq!(a.add_route(&ends([1.0, m as f64, 0.0, 0.0, 0.0], free(4000.0, 0.0)), &[], 4, false), 0, "{}", a.issues());
        for e in (0..a.w.net.edge_count() as u32).filter(|&e| a.w.net.edge_ok(e)).collect::<Vec<_>>() {
            let mut d = a.w.net.edge_data(e).unwrap();
            d.tracks = Tracks::from_recs((0..4).map(|s| TrackRec { key: s as u8, way: [WAY_AB, WAY_AB, WAY_BA, WAY_BA][s], partner: None, join: [Join::Auto; 2], end: [0; 2], planned: false, held: false, set: true, off: None }).collect());
            assert_eq!(a.run(Op::Edge { id: e, data: Some(d) }), 0, "{}", a.issues());
        }
        let port0 = a.w.net.node_ports[m as usize].ends()[0];
        let piece = port0 >> 1;
        let end = (port0 & 1) as u8;
        let at = if by_end {
            PlatformsAt(vec![
                PlatformAt::On { piece, key: 0, along: Where::End(end), face: 0 },
                PlatformAt::On { piece, key: 3, along: Where::End(end), face: 0 },
            ])
        } else {
            PlatformsAt(vec![PlatformAt::Slot(0), PlatformAt::Slot(3)])
        };
        let st = StationData { platform: 200, name: "M".into(), named: false, built: false, off: false, upgrades: 0, berth: None, day: 0, one: 0, fare: 0, own: String::new(), road: None, at, id: None };
        assert_eq!(a.run(Op::Station { node: m, data: Some(st) }), 0, "{}", a.issues());
        let slots = |a: &TrackApi| a.w.net.station_data(m).unwrap().at.all().map(|q| q.place()).collect::<Vec<_>>();
        let key_at = |a: &TrackApi, slot: u8| a.w.net.piece_tracks(piece).find(|&t| a.w.net.axis_slot(m, t) == Some(slot)).map(|t| a.w.net.track(t).key).unwrap();
        let first = a.w.net.node_platforms(m).next().unwrap().0 .0;
        let right = a.station_picture(m)[0];

        assert_eq!(a.move_platform(m, first, key_at(&a, 1), right, 0, 0), 0, "by_end={by_end}: {}", a.issues());
        assert_eq!(slots(&a), vec![1, 3], "by_end={by_end}");
        assert_eq!(a.move_platform(m, first, key_at(&a, 3), right, 0, 0), 0, "by_end={by_end}: {}", a.issues());
        assert_eq!(slots(&a), vec![3, 1], "by_end={by_end}: the platform on slot 3 trades with it");
        assert_ne!(a.move_platform(m, first, 250, right, 0, 0), 0, "by_end={by_end}");
        assert!(a.issue_kinds().contains("PlatformOffTrack"), "by_end={by_end}: {}", a.issue_kinds());
        assert_eq!(a.undo(), 0, "by_end={by_end}");
        assert_eq!(a.undo(), 0, "by_end={by_end}");
        assert_eq!(slots(&a), vec![0, 3], "by_end={by_end}");
    }
}

/// T-5431: on a constructed station, a blueprint platform dragged onto a laid platform's track trades tracks with it, and
/// as that moves the laid platform now it is charged as any station edit: refused without the money, paid with it.
#[test]
fn t5431_blueprint_trading_with_laid_platform_is_charged() {
    let mut a = TrackApi::new(-73.985, 40.758, true);
    a.set_cash(1e9);
    let ends = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 4000.0, 0.0, 0.0];
    assert_eq!(a.add_route(&ends, &[], 4, false), 0, "{}", a.issues());
    let e = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e)).unwrap();
    let (x, y, _) = geom::pos_at(a.w.net.edge_pieces(e), 2000.0);
    assert_eq!(a.add_station_as(3, e, x, y, 200, "Local".into(), super::stations::TEMPLATE_SIDE, 2, x, y), 0, "{}", a.issues());
    let m = (0..a.w.net.node_count() as u32).find(|&n| a.w.net.node_ok(n) && a.w.net.anchor_of(n).is_some()).unwrap();
    // outer side platforms (no spread), constructed; then a blueprint platform on track 1
    let (right, rows) = key_rows(&a, m);
    assert_eq!(a.move_platform(m, rows[1].1 as u32, rows[0].0, right, 1, 0), 0, "{}", a.issues());
    assert_eq!(a.move_platform(m, rows[2].1 as u32, rows[3].0, right, 0, 1), 0, "{}", a.issues());
    assert!(a.spreads().is_empty());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let (right, laid) = key_rows(&a, m);
    assert_eq!(a.add_station_platform(m, laid[1].0, right, 0, 1), 0, "{}", a.issues());
    let (_, rows) = key_rows(&a, m);
    let (outer, blue) = (rows[0].1, rows[1].1);
    assert!(outer >= 0.0 && blue >= 0.0 && rows[1].2 >> 4 != 0, "a held blueprint platform on track 1: {rows:?}");

    // the blueprint one dragged above track 0: the laid one goes to track 1, its edge above it now between tracks
    a.set_cash(0.0);
    assert_ne!(a.move_platform(m, blue as u32, laid[0].0, right, 1, 0), 0, "a laid platform moves only with the money");
    assert!(a.issue_kinds().contains("Money"), "{}", a.issue_kinds());
    assert_eq!(key_rows(&a, m).1, rows, "nothing moved");
    a.set_cash(1e9);
    assert_eq!(a.move_platform(m, blue as u32, laid[0].0, right, 1, 0), 0, "{}", a.issues());
    let (_, traded) = key_rows(&a, m);
    assert_eq!((traded[0].1, traded[1].1), (blue, outer), "the two trade tracks: {traded:?}");
    assert!(a.cash() < 1e9, "the laid platform's move is paid: {}", a.cash());
}

/// T-5431: every free row the picture offers a one-track station by its node's axis is one `move_platform` takes (the
/// row's heading, `axis_heading`, is the station's new way), and back by undo. Its piece made two-way double then goes
/// ahead, the station put on its home piece by that edit (T-5861).
#[test]
fn t5431_move_one_track_platform_by_axis() {
    use super::trackpaths_tests::{api, ends, free, node_near};
    use crate::track::compile::{WAY_AB, WAY_BA};
    use crate::track::net::{PlatformsAt, StationData};
    let mut a = api();
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(2000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    let mid = node_near(&a, 2000.0, 0.0);
    assert_eq!(a.add_route(&ends([1.0, mid as f64, 0.0, 0.0, 0.0], free(4000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    let st = StationData { platform: 200, name: "Mid".into(), named: false, built: false, off: false, upgrades: 0, berth: None, day: 0, one: 1, fare: 0, own: String::new(), road: None, at: PlatformsAt(vec![]), id: None };
    assert_eq!(a.run(Op::Station { node: mid, data: Some(st) }), 0, "{}", a.issues());
    // (by its node's axis as an older save holds it, T-5861)
    crate::track::tests::unhome(&mut a.w, mid, false);
    assert_eq!(picture(&a, mid).1[0].1, 4.0, "a station by its node's axis whose platform may move");
    let (right, rows) = key_rows(&a, mid);
    let on = rows.iter().position(|r| r.1 >= 0.0).unwrap();
    assert!(rows[1 - on].1 < 0.0, "one platform, the other row free (a drop target): {rows:?}");

    assert_eq!(a.move_platform(mid, rows[on].1 as u32, rows[1 - on].0, right, 0, 0), 0, "{}", a.issue_kinds());
    let (_, moved) = key_rows(&a, mid);
    assert!(moved[on].1 < 0.0 && moved[1 - on].1 >= 0.0, "the platform is on the other track: {moved:?}");
    assert_eq!(a.w.net.station_data(mid).unwrap().one, 2, "serving the other way");
    assert_eq!(a.undo(), 0);
    assert_eq!(key_rows(&a, mid).1, rows);

    // its piece made two-way double goes ahead, the station on its home piece with its one platform (T-5861)
    let piece = a.w.net.node_ports[mid as usize].ends()[0] >> 1;
    let mut d = a.w.net.edge_data(piece).unwrap();
    let mut recs = d.tracks.recs().to_vec();
    for r in &mut recs {
        r.way = WAY_AB | WAY_BA;
    }
    d.tracks = crate::track::net::Tracks::from_recs(recs);
    assert_eq!(a.run(Op::Edge { id: piece, data: Some(d) }), 0, "{}", a.issues());
    assert!(a.w.net.home_end(mid).is_some(), "on its home piece");
    assert_eq!(a.w.net.node_platforms(mid).count(), 1, "its one platform");
}

/// T-5444: a node station at `m` (2000 m) between double track from the west and `east` tracks on east (0: the track's
/// end): one platform (`one`) or two by the node's axis where `at` is empty, else its platforms by track; placed by an
/// edit, which puts it on its home piece (T-5861).
fn node_station(east: u8, one: u8, at: Vec<crate::track::net::PlatformAt>) -> (TrackApi, u32) {
    let (mut a, m) = node_at(east);
    assert_eq!(a.run(Op::Station { node: m, data: Some(station_m(one, at)) }), 0, "{}", a.issues());
    (a, m)
}

/// `node_station` as an older save left it: by axis or by slot, set past the edit that would put it on its home piece.
fn old_node_station(east: u8, one: u8, at: Vec<crate::track::net::PlatformAt>) -> (TrackApi, u32) {
    let (mut a, m) = node_at(east);
    old_station(&mut a, m, station_m(one, at));
    (a, m)
}

/// `set_old_station` on the api's world.
fn old_station(a: &mut TrackApi, m: u32, st: crate::track::net::StationData) {
    crate::track::tests::set_old_station(&mut a.w, m, st);
}

/// `node_station`'s track, and its node `m`.
fn node_at(east: u8) -> (TrackApi, u32) {
    use super::trackpaths_tests::{api, ends, free, node_near};
    let mut a = api();
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(2000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    let m = node_near(&a, 2000.0, 0.0);
    if east > 0 {
        assert_eq!(a.add_route(&ends([1.0, m as f64, 0.0, 0.0, 0.0], free(4000.0, 0.0)), &[], east, false), 0, "{}", a.issues());
    }
    (a, m)
}

/// Station M of 200 m with `one` and platforms `at`.
fn station_m(one: u8, at: Vec<crate::track::net::PlatformAt>) -> crate::track::net::StationData {
    crate::track::net::StationData { platform: 200, name: "M".into(), named: false, built: false, off: false, upgrades: 0, berth: None, day: 0, one, fare: 0, own: String::new(), road: None, at: crate::track::net::PlatformsAt(at), id: None }
}

/// T-5978: `home_at` preserves a one-way station's served way on westward-drawn track (`th = pi`, `flip = true`)
/// and across a curved near-N/S joint where node heading and home piece straddle `one_for_travel`'s N/S boundary.
#[test]
fn t5978_home_at_keeps_one_way_on_westward_and_ns_track() {
    use super::trackpaths_tests::{api, ends, free, node_near};
    // (by axis as an older save loads it; then any edit at the station puts it on its home piece)
    let home = |a: &mut TrackApi, m: u32| {
        let d = a.w.net.station_data(m).unwrap();
        assert_eq!(a.run(Op::Station { node: m, data: Some(d) }), 0, "{}", a.issues());
        assert!(a.w.net.home_end(m).is_some(), "on its home piece");
    };
    for one in [1u8, 2] {
        // 1. Westward-drawn double track: node_axis points east (0), home piece points west (pi), flip = true.
        let mut a = api();
        assert_eq!(a.add_route(&ends(free(4000.0, 0.0), free(2000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
        let m = node_near(&a, 2000.0, 0.0);
        assert_eq!(a.add_route(&ends([1.0, m as f64, 0.0, 0.0, 0.0], free(0.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
        old_station(&mut a, m, station_m(one, vec![]));
        let before = a.w.net.served_ways(m);
        assert_eq!(before, one, "westward one={one}: before homing");
        assert!(a.w.net.home_at(m).expect("home_at").flip, "westward home piece is flipped against node_axis");
        home(&mut a, m);
        assert_eq!(a.w.net.served_ways(m), before, "westward one={one}: served way kept after homing");

        // 2. Curved near-N/S joint: piece 0 slightly east of north (1 track), piece 1 slightly west of north (2 tracks, home).
        let mut b = api();
        assert_eq!(b.add_route(&ends(free(0.0, 0.0), free(100.0, 2000.0)), &[], 1, false), 0, "{}", b.issues());
        let mn = node_near(&b, 100.0, 2000.0);
        assert_eq!(b.add_route(&ends([1.0, mn as f64, 0.0, 0.0, 0.0], free(0.0, 4000.0)), &[], 2, false), 0, "{}", b.issues());
        old_station(&mut b, mn, station_m(one, vec![]));
        let before_ns = b.w.net.served_ways(mn);
        assert_eq!(before_ns, one, "near-N/S one={one}: before homing");
        assert!(!b.w.net.home_at(mn).expect("home_at").flip, "near-N/S home piece aligns with node_axis");
        home(&mut b, mn);
        assert_eq!(b.w.net.served_ways(mn), before_ns, "near-N/S one={one}: served way kept after homing");
    }
}

/// T-5444: a Station-tool anchor of two platforms on `tracks` tracks.
fn anchor_station(tracks: u8) -> (TrackApi, u32) {
    let mut a = super::trackpaths_tests::api();
    assert_eq!(a.add_route(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 4000.0, 0.0, 0.0], &[], tracks, false), 0, "{}", a.issues());
    let e = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e)).unwrap();
    let (x, y, _) = geom::pos_at(a.w.net.edge_pieces(e), 2000.0);
    assert_eq!(a.add_station_as(3, e, x, y, 200, "S".into(), super::stations::TEMPLATE_SIDE, 2, x, y), 0, "{}", a.issues());
    let m = (0..a.w.net.node_count() as u32).find(|&n| a.w.net.node_ok(n) && a.w.net.anchor_of(n).is_some()).unwrap();
    (a, m)
}

/// T-5444: the picture's drag offers a platform another track (`moves`, kind bit 4) exactly where `move_platform` takes
/// it there, for every normal station shape: anchors, by-track node stations, and by-axis ones of one or two platforms
/// through double track, into single track and at the end of double track. Each move taken undoes to the picture before.
#[test]
fn t5444_drag_targets_match_move_platform_on_every_station_shape() {
    use crate::track::net::PlatformAt::Slot;
    let shapes: Vec<(&str, (TrackApi, u32), bool)> = vec![
        ("anchor on double track", anchor_station(2), true),
        ("anchor on quad track", anchor_station(4), true),
        ("by track at a joint", old_node_station(2, 0, vec![Slot(0), Slot(1)]), true),
        ("by track at the end of double track", old_node_station(0, 0, vec![Slot(0), Slot(1)]), true),
        ("two by axis at a joint", old_node_station(2, 0, vec![]), true),
        ("one by axis at a joint", old_node_station(2, 1, vec![]), true),
        ("two by axis, double into single", old_node_station(1, 0, vec![]), false),
        ("one by axis, double into single", old_node_station(1, 1, vec![]), false),
        ("two by axis at the end of double track", old_node_station(0, 0, vec![]), true),
        ("one by axis at the end of double track", old_node_station(0, 1, vec![]), false),
        ("home at a joint", node_station(2, 0, vec![]), true),
        ("home at the end of double track", node_station(0, 0, vec![]), true),
        ("home, double into single", node_station(1, 0, vec![]), true),
    ];
    for (label, (mut a, st), expect) in shapes {
        let v = a.station_picture(st);
        let moves = v[3] as u8 & 4 != 0;
        assert_eq!(moves, expect, "{label}: picture kind {}", v[3]);
        let (right, rows) = key_rows(&a, st);
        let mut tried = 0;
        for (i, &(_, p, edges)) in rows.iter().enumerate() {
            for (j, &(key, q, _)) in rows.iter().enumerate() {
                if p < 0.0 || j == i || q == p {
                    continue;
                }
                let r = a.move_platform(st, p as u32, key, right, edges & 3, (edges >> 2) & 3);
                assert_eq!(r == 0, moves, "{label}: row {i} to row {j}: {}", a.issue_kinds());
                if r == 0 {
                    assert_eq!(a.undo(), 0, "{label}");
                    assert_eq!(key_rows(&a, st).1, rows, "{label}: undone");
                }
                tried += 1;
            }
        }
        assert!(tried > 0, "{label}: {rows:?}");
    }
}

/// T-5444: a constructed station's two by-axis platforms dragged across take their tracks by slot, an edit a line
/// stopping there keeps running through. It moves no built track, so it costs nothing (an edit costing nothing is never
/// refused for money, `apply_paid`) and undoes to the station by axis.
#[test]
fn t5444_two_axis_platforms_trade_free_and_undoable_when_built() {
    let (mut a, m) = node_station(2, 0, vec![]);
    let w = station(&mut a, 500.0, 0.0, 200, "W");
    let e = station(&mut a, 3500.0, 0.0, 200, "E");
    let l = line(&mut a, &[w, m, e]);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert!(a.w.net.station_built(m));
    let (right, rows) = key_rows(&a, m);
    assert!(rows.iter().all(|r| r.1 >= 0.0), "{rows:?}");
    let before = a.w.net.station_data(m).unwrap();
    a.set_cash(0.0);
    assert_eq!(a.move_platform(m, rows[0].1 as u32, rows[1].0, right, 0, 0), 0, "{}", a.issue_kinds());
    assert_eq!(a.cash(), 0.0, "nothing paid");
    assert!(a.w.net.by_track(m), "its platforms name their tracks now");
    assert!(!a.w.net.line_broken[l as usize], "the line runs on");
    assert_eq!(key_rows(&a, m).1.iter().filter(|r| r.1 >= 0.0).count(), 2);
    assert_eq!(a.undo(), 0, "{}", a.issues());
    assert_eq!(a.w.net.station_data(m).unwrap().at, before.at, "undone to the station by axis");
    assert_eq!(key_rows(&a, m).1, rows);
}

/// T-5481: validate accepts a station stored on its home piece (`Where::End(i)`) at a terminus, an even joint or a
/// wider home, and rejects a wrong end, a piece not ending there, or a `Slot` mixed with an `End`.
#[test]
fn t5481_validate_takes_a_station_on_its_home_piece() {
    use super::trackpaths_tests::{ends, free};
    use crate::track::net::{Issue, PlatformAt, PlatformsAt, StationData, Where};

    let west_piece = |a: &TrackApi, m: u32| -> (u32, Vec<u8>) {
        let e = (0..a.w.net.edge_count() as u32)
            .find(|&e| a.w.net.edge_ok(e) && a.w.net.edge_b[e as usize] == m)
            .expect("west piece into M");
        let keys = a.w.net.edge_recs[e as usize].recs().iter().map(|r| r.key).collect();
        (e, keys)
    };

    for east in [0, 2, 1] {
        let (mut a, m) = node_station(east, 0, vec![]);
        let (w, keys) = west_piece(&a, m);
        let d = a.w.net.station_data(m).unwrap();
        let at = PlatformsAt(keys.iter().map(|&key| PlatformAt::On { piece: w, key, along: Where::End(1), face: 0 }).collect());
        assert_eq!(a.run(Op::Station { node: m, data: Some(StationData { at, ..d }) }), 0, "east={east}: {}", a.issues());
        assert_eq!(a.w.net.home_of(m), Some((w, Where::End(1))));
        assert_eq!(a.w.net.anchor_of(m), None);
    }

    let (mut a, m) = node_station(2, 0, vec![]);
    let (w, keys) = west_piece(&a, m);
    assert_eq!(a.add_route(&ends(free(0.0, 1000.0), free(2000.0, 1000.0)), &[], 2, false), 0, "{}", a.issues());
    let other = (0..a.w.net.edge_count() as u32)
        .find(|&e| a.w.net.edge_ok(e) && a.w.net.edge_a[e as usize] != m && a.w.net.edge_b[e as usize] != m)
        .expect("piece not ending at M");
    let ok0 = a.w.net.edge_recs[other as usize].recs()[0].key;
    let d = a.w.net.station_data(m).unwrap();

    for (label, at) in [
        ("wrong end (End(0))", vec![
            PlatformAt::On { piece: w, key: keys[0], along: Where::End(0), face: 0 },
            PlatformAt::On { piece: w, key: keys[1], along: Where::End(0), face: 0 },
        ]),
        ("piece not ending at M", vec![
            PlatformAt::On { piece: other, key: ok0, along: Where::End(1), face: 0 },
        ]),
        ("Slot mixed with End", vec![
            PlatformAt::On { piece: w, key: keys[0], along: Where::End(1), face: 0 },
            PlatformAt::Slot(1),
        ]),
    ] {
        let err = a.w.apply(Op::Station { node: m, data: Some(StationData { at: PlatformsAt(at), ..d.clone() }) }).unwrap_err();
        assert!(err.iter().any(|i| matches!(i, Issue::Tracks { .. })), "{label}: {err:?}");
    }
}

/// T-5914 (L1b of T-5481): deleting the home piece of an `End` station hands it to the piece in line with keys
/// matched through the joint. Line stops keep their physical track (flipping side once when the two pieces meet
/// end-to-end), `edit_impact()` stays empty, and undo restores the exact save bytes.
#[test]
fn t5481_deleting_the_home_piece_hands_the_station_on() {
    use super::trackpaths_tests::{api, ends, free, node_near};
    use crate::track::net::{PlatformAt, PlatformsAt, StationData, Where};

    let mut tested_flip = [false; 2];
    for east_from_east in [false, true] {
        let mut a = api();
        assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(2000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
        let m = node_near(&a, 2000.0, 0.0);
        if east_from_east {
            assert_eq!(a.add_route(&ends(free(4000.0, 0.0), [1.0, m as f64, 0.0, 0.0, 0.0]), &[], 2, false), 0, "{}", a.issues());
        } else {
            assert_eq!(a.add_route(&ends([1.0, m as f64, 0.0, 0.0, 0.0], free(4000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
        }
        let far = node_near(&a, 4000.0, 0.0);
        let west = (0..a.w.net.edge_count() as u32)
            .find(|&e| a.w.net.edge_ok(e) && a.w.net.edge_b[e as usize] == m && a.w.net.edge_a[e as usize] != far)
            .expect("west piece into M");
        let east0 = (0..a.w.net.edge_count() as u32)
            .find(|&e| a.w.net.edge_ok(e) && e != west)
            .expect("east piece");
        // Place a crossover well clear of M's 200 m terminus reach so deleting west does not hit PlatformJunction.
        a.set_route_join(&[2800.0, 2.0, 3000.0, -2.0]);
        assert_eq!(
            a.add_route(&ends([2.0, east0 as f64, 2800.0, 0.0, 0.0], [2.0, east0 as f64, 3000.0, 0.0, 0.0]), &[], 1, false),
            0,
            "{}",
            a.issues()
        );
        a.set_route_join(&[]);
        let (east, expected_end) = a.w.net.node_ports[m as usize]
            .ends()
            .iter()
            .map(|&c| (c >> 1, (c & 1) as u8))
            .find(|&(e, _)| e != west)
            .expect("east piece at M");
        let flip = expected_end == 1;
        tested_flip[usize::from(flip)] = true;

        let west_keys: Vec<u8> = a.w.net.edge_recs[west as usize].recs().iter().map(|r| r.key).collect();
        let m_st = StationData {
            platform: 200,
            name: "M".into(),
            named: false,
            built: false,
            off: false,
            upgrades: 0,
            berth: None,
            day: 0,
            one: 0,
            fare: 0,
            own: String::new(),
            road: None,
            at: PlatformsAt(west_keys.iter().map(|&key| PlatformAt::On { piece: west, key, along: Where::End(1), face: 0 }).collect()),
            id: None,
        };
        let far_st = StationData { name: "E".into(), at: PlatformsAt::default(), ..m_st.clone() };
        assert_eq!(a.run(Op::Station { node: m, data: Some(m_st) }), 0, "{}", a.issues());
        assert_eq!(a.run(Op::Station { node: far, data: Some(far_st) }), 0, "{}", a.issues());
        let l = line(&mut a, &[m, far]);
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        assert!(!a.line_broken(l) && a.w.net.check_line(l).is_ok(), "line valid before delete");

        let sides_before: Vec<u8> = a.w.net.line_runs(l).iter().flatten().filter(|r| r.node == m).map(|r| r.side).collect();
        assert!(!sides_before.is_empty(), "L stops at M");
        let north_offs = |a: &TrackApi, piece: u32, runs_west: bool| -> Vec<f32> {
            let sign = if runs_west { -1.0 } else { 1.0 };
            a.w.net
                .node_platforms(m)
                .filter_map(|p| match p.1.at() {
                    Some(PlatformAt::On { piece: pe, key, .. }) if pe == piece => {
                        a.w.net.piece_tracks(pe).map(|t| a.w.net.track(t)).find(|t| t.key == key).map(|t| t.off * sign)
                    }
                    _ => None,
                })
                .collect()
        };
        let offs_before = north_offs(&a, west, false);
        assert_eq!(offs_before.len(), 2, "two platforms on west: {offs_before:?}");
        assert_ne!(offs_before[0], offs_before[1], "distinct tracks before delete: {offs_before:?}");
        let before_at = a.w.net.station_data(m).unwrap().at;
        let before_bytes = a.save();

        // Delete the west (home) piece: M hands over to the east piece, keeping each platform on its physical track.
        assert_eq!(a.run(Op::DeleteEdge { id: west }), 0, "flip={flip}: {}", a.issues());
        assert_eq!(a.w.net.home_of(m), Some((east, Where::End(expected_end))), "flip={flip}");
        assert_eq!(north_offs(&a, east, flip), offs_before, "platforms stay on the same physical tracks (flip={flip})");
        assert!(!a.line_broken(l) && a.w.net.check_line(l).is_ok(), "line runs after delete (flip={flip})");
        let sides_after: Vec<u8> = a.w.net.line_runs(l).iter().flatten().filter(|r| r.node == m).map(|r| r.side).collect();
        let expected_sides: Vec<u8> = sides_before.iter().map(|&s| if flip && s < 2 { s ^ 1 } else { s }).collect();
        assert_eq!(sides_after, expected_sides, "sides after delete (flip={flip})");
        assert!(a.edit_impact().is_empty(), "impact (flip={flip}): {:?}", a.edit_impact());

        // Undo restores both the exact save bytes and the `Where::End` platforms.
        assert_eq!(a.undo(), 0, "undo (flip={flip}): {}", a.issues());
        assert_eq!(a.w.net.station_data(m).unwrap().at, before_at, "undo restores End platforms (flip={flip})");
        assert_eq!(a.save(), before_bytes, "undo restores exact bytes (flip={flip})");
    }
    assert_eq!(tested_flip, [true, true], "must cover both same-way and flipped hand-over");

    // Wider home (2 tracks) handed to single track: deleting the home re-lays both platforms as a passing place on east.
    let (mut a, m) = node_station(1, 0, vec![]);
    let west = (0..a.w.net.edge_count() as u32)
        .find(|&e| a.w.net.edge_ok(e) && a.w.net.edge_b[e as usize] == m)
        .expect("west 2-track home");
    let east = a.w.net.node_ports[m as usize].ends().iter().map(|&c| c >> 1).find(|&e| e != west).expect("east 1-track");
    let west_keys: Vec<u8> = a.w.net.edge_recs[west as usize].recs().iter().map(|r| r.key).collect();
    let d = a.w.net.station_data(m).unwrap();
    let at = PlatformsAt(west_keys.iter().map(|&key| PlatformAt::On { piece: west, key, along: Where::End(1), face: 0 }).collect());
    assert_eq!(a.run(Op::Station { node: m, data: Some(StationData { at, ..d }) }), 0, "{}", a.issues());
    assert_eq!(a.run(Op::DeleteEdge { id: west }), 0, "{}", a.issues());
    let single_key = a.w.net.edge_recs[east as usize].recs()[0].key;
    let relaid: Vec<_> = a.w.net.node_platforms(m).filter_map(|p| p.1.at()).collect();
    assert_eq!(relaid.len(), 2, "passing place on 1-track east: {relaid:?}");
    assert!(
        relaid.iter().all(|p| matches!(*p, PlatformAt::On { piece, key, along: Where::End(0), .. } if piece == east && key == single_key)),
        "both platforms on east's single track as End(0): {relaid:?}"
    );
}

/// T-5860: at a count change (double into single), trains arriving off single track stop at the platform on the home
/// track running their way (`home_mate` way pick + `home_track`). Tested with both home orientations (`west` drawn
/// eastward into M, where slot 0 is westbound, and drawn westward from M, where slot 0 is eastbound so a naive
/// "first mate" fallback would pick the wrong platform).
#[test]
fn t5860_trains_off_single_track_stop_at_their_ways_platform() {
    use super::trackpaths_tests::{api, ends, free, node_near};
    use crate::track::compile::{WAY_AB, WAY_BA};
    use crate::track::net::{PlatformAt, PlatformsAt, StationData, Where};

    for flip in [false, true] {
        let (mut a, m, west_end) = if !flip {
            let (a, m) = node_station(1, 0, vec![]);
            (a, m, 1u8)
        } else {
            let mut a = api();
            // Draw the double piece westward from M (2000, 0) to (0, 0) so slot 0 runs eastbound (toward M) and slot 1 runs westbound (away from M).
            assert_eq!(a.add_route(&ends(free(2000.0, 0.0), free(0.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
            let m = node_near(&a, 2000.0, 0.0);
            assert_eq!(a.add_route(&ends([1.0, m as f64, 0.0, 0.0, 0.0], free(4000.0, 0.0)), &[], 1, false), 0, "{}", a.issues());
            let st = StationData { platform: 200, name: "M".into(), named: false, built: false, off: false, upgrades: 0, berth: None, day: 0, one: 0, fare: 0, own: String::new(), road: None, at: PlatformsAt::default(), id: None };
            assert_eq!(a.run(Op::Station { node: m, data: Some(st) }), 0, "{}", a.issues());
            (a, m, 0u8)
        };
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

/// T-5860: edit tools (`add_track`, `set_station_way`, `move_platform`, `set_platform_edges`, `delete_tracks`) keep a
/// home-piece station on its home piece's tracks, with L running, empty `edit_impact()`, and undo restoring exact bytes.
#[test]
fn t5860_edit_tools_keep_a_home_station_on_its_tracks() {
    use crate::track::net::{PlatformAt, StationData, Where};

    let (mut a, m) = node_station(2, 0, vec![]);
    let west = (0..a.w.net.edge_count() as u32)
        .find(|&e| a.w.net.edge_ok(e) && a.w.net.edge_b[e as usize] == m)
        .expect("west 2-track piece");
    let at = a.w.net.anchor_laid(west, Where::End(1), 0, false);
    let d = a.w.net.station_data(m).unwrap();
    assert_eq!(a.run(Op::Station { node: m, data: Some(StationData { at, ..d }) }), 0, "{}", a.issues());
    let w = station(&mut a, 500.0, 0.0, 200, "W");
    let e = station(&mut a, 3500.0, 0.0, 200, "E");
    let l = line(&mut a, &[w, m, e]);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert!(!a.line_broken(l) && a.w.net.check_line(l).is_ok(), "L runs before edits");
    // Refresh west after line() splits it to lay a crossover near W.
    let (west, _) = a.w.net.home_of(m).expect("home of m after line");
    assert_eq!(a.w.net.edge_b[west as usize], m, "home piece ends at m");
    let eb_key = {
        let ways = a.w.net.slot_ways(west);
        a.w.net.edge_recs[west as usize]
            .recs()
            .iter()
            .enumerate()
            .find(|&(i, _)| ways[i] & crate::track::compile::WAY_AB != 0)
            .map(|(_, r)| r.key)
            .expect("eastbound key on west")
    };

    let plat_offs = |a: &TrackApi| -> Vec<u32> {
        let mut offs: Vec<f32> = a
            .w
            .net
            .node_platforms(m)
            .filter_map(|(_, q)| match q.at() {
                Some(PlatformAt::On { piece, key, .. }) if piece == west => {
                    a.w.net.piece_tracks(piece).map(|t| a.w.net.track(t)).find(|t| t.key == key).map(|t| t.off)
                }
                _ => None,
            })
            .collect();
        offs.sort_by(f32::total_cmp);
        offs.into_iter().map(f32::to_bits).collect()
    };
    let plat_keys = |a: &TrackApi| -> Vec<u8> {
        let mut ks: Vec<u8> = a
            .w
            .net
            .node_platforms(m)
            .filter_map(|(_, q)| match q.at() {
                Some(PlatformAt::On { key, .. }) => Some(key),
                _ => None,
            })
            .collect();
        ks.sort_unstable();
        ks
    };

    let orig_offs = plat_offs(&a);
    let orig_keys = plat_keys(&a);
    assert_eq!(orig_offs.len(), 2);

    // a. add_track on west: keys unchanged, no StationClear, undo restores exact bytes.
    let bytes_a = a.save();
    assert_eq!(a.add_track(&[west], 0), 0, "add_track: {}", a.issues());
    assert_eq!(a.w.net.home_of(m), Some((west, Where::End(1))));
    assert_eq!(plat_keys(&a), orig_keys, "keys unchanged after add_track");
    assert_eq!(plat_offs(&a), orig_offs, "physical tracks unchanged after add_track");
    assert!(!a.line_broken(l) && a.w.net.check_line(l).is_ok());
    assert!(a.edit_impact().is_empty(), "add_track impact: {:?}", a.edit_impact());
    assert_eq!(a.undo(), 0, "undo add_track: {}", a.issues());
    assert_eq!(a.save(), bytes_a, "undo add_track restores exact bytes");

    // b. set_station_way one way (undoable, restores exact bytes), then one way -> both (set_station_tracks(m, false), charged).
    let bytes_b = a.save();
    assert_eq!(a.set_station_way(m, 0.0), 0, "one-way: {}", a.issues());
    assert_eq!(a.w.net.home_of(m), Some((west, Where::End(1))));
    assert_eq!(plat_keys(&a), vec![eb_key], "one-way eastbound keeps the eastbound key");
    assert_eq!(a.w.net.station_one(m), 1, "eastbound is compass way 1");
    assert!(!a.line_broken(l) && a.w.net.check_line(l).is_ok());
    assert_eq!(a.undo(), 0, "undo one way: {}", a.issues());
    assert_eq!(a.save(), bytes_b, "undo set_station_way restores exact bytes");
    assert_eq!(a.set_station_way(m, 0.0), 0, "one-way again: {}", a.issues());
    assert_eq!(a.set_station_tracks(m, false), 0, "both ways: {}", a.issues());
    assert_eq!(a.w.net.home_of(m), Some((west, Where::End(1))));
    assert_eq!(plat_offs(&a), orig_offs, "both ways restores original physical tracks");
    assert!(!a.line_broken(l) && a.w.net.check_line(l).is_ok());
    assert!(a.edit_impact().is_empty(), "both ways impact: {:?}", a.edit_impact());

    // Re-add track for steps c and d.
    assert_eq!(a.add_track(&[west], 0), 0, "re-add track: {}", a.issues());
    let added_key = a
        .w
        .net
        .edge_recs[west as usize]
        .recs()
        .iter()
        .map(|r| r.key)
        .find(|k| !orig_keys.contains(k))
        .expect("added bare track key");
    let added_slot = a.w.net.edge_recs[west as usize].slot_of(added_key).expect("added slot");

    // c. move_platform to the added track, then undo; set_platform_edges on an End platform is refused.
    let bytes_c = a.save();
    let (right, rows) = key_rows(&a, m);
    let pid = rows.iter().find(|r| r.1 >= 0.0).map(|r| r.1 as u32).expect("a platform on M");
    assert_ne!(a.set_platform_edges(m, pid, right, 1, 0), 0, "set_platform_edges refused on End platform");
    assert_eq!(a.move_platform(m, pid, added_key, right, 1, 0), 0, "move_platform: {}", a.issues());
    assert_eq!(a.w.net.home_of(m), Some((west, Where::End(1))));
    assert!(plat_keys(&a).contains(&added_key), "platform moved to added track");
    assert!(!a.line_broken(l) && a.w.net.check_line(l).is_ok());
    assert_eq!(a.undo(), 0, "undo move_platform: {}", a.issues());
    assert_eq!(a.save(), bytes_c, "undo move_platform restores exact bytes");
    assert_eq!(plat_offs(&a), orig_offs);

    // d. Delete the added bare track: still by_track and End, undo restores exact bytes.
    let bytes_d = a.save();
    assert_eq!(a.delete_tracks(&[west], &[added_slot]), 0, "delete_tracks: {}", a.issues());
    assert!(a.w.net.by_track(m));
    assert_eq!(a.w.net.home_of(m), Some((west, Where::End(1))));
    assert_eq!(plat_offs(&a), orig_offs, "physical tracks unchanged after deleting bare track");
    assert!(!a.line_broken(l) && a.w.net.check_line(l).is_ok());
    assert!(a.edit_impact().is_empty(), "delete_tracks impact: {:?}", a.edit_impact());
    assert_eq!(a.undo(), 0, "undo delete_tracks: {}", a.issues());
    assert_eq!(a.save(), bytes_d, "undo delete_tracks restores exact bytes");

    // e. Westward home piece (`Where::End(0)`): `set_station_way` uses the compass meaning (Finding 6).
    {
        use super::trackpaths_tests::{api, ends, free, node_near};
        use crate::track::compile::{WAY_AB, WAY_BA};
        use crate::track::net::PlatformsAt;
        let mut a = api();
        assert_eq!(a.add_route(&ends(free(2000.0, 0.0), free(0.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
        let wm = node_near(&a, 2000.0, 0.0);
        assert_eq!(a.add_route(&ends([1.0, wm as f64, 0.0, 0.0, 0.0], free(4000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
        let st = StationData { platform: 200, name: "M".into(), named: false, built: false, off: false, upgrades: 0, berth: None, day: 0, one: 0, fare: 0, own: String::new(), road: None, at: PlatformsAt::default(), id: None };
        assert_eq!(a.run(Op::Station { node: wm, data: Some(st) }), 0, "{}", a.issues());
        let wh = (0..a.w.net.edge_count() as u32)
            .find(|&e| a.w.net.edge_ok(e) && a.w.net.edge_a[e as usize] == wm && a.w.net.node_x[a.w.net.edge_b[e as usize] as usize] < 1000.0)
            .expect("westward home piece");
        let at = a.w.net.anchor_laid(wh, Where::End(0), 0, false);
        let d = a.w.net.station_data(wm).unwrap();
        assert_eq!(a.run(Op::Station { node: wm, data: Some(StationData { at, ..d }) }), 0, "{}", a.issues());
        let ways = a.w.net.slot_ways(wh);
        let recs = a.w.net.edge_recs[wh as usize].recs();
        // wh runs westward (a=2000 -> b=0), so BA is eastbound and AB is westbound.
        let eb = recs.iter().enumerate().find(|&(i, _)| ways[i] & WAY_BA != 0).map(|(_, r)| r.key).expect("eastbound key on westward piece");
        let wb = recs.iter().enumerate().find(|&(i, _)| ways[i] & WAY_AB != 0).map(|(_, r)| r.key).expect("westbound key on westward piece");
        assert_eq!(a.set_station_way(wm, 0.0), 0, "westward home eastbound: {}", a.issues());
        let keys: Vec<u8> = a.w.net.node_platforms(wm).filter_map(|(_, q)| match q.at() { Some(PlatformAt::On { key, .. }) => Some(key), _ => None }).collect();
        assert_eq!(keys, vec![eb], "eastbound heading picks eastbound track on westward home piece");
        assert_eq!(a.w.net.station_one(wm), 1);
        assert_eq!(a.set_station_way(wm, std::f64::consts::PI), 0, "westward home westbound: {}", a.issues());
        let keys: Vec<u8> = a.w.net.node_platforms(wm).filter_map(|(_, q)| match q.at() { Some(PlatformAt::On { key, .. }) => Some(key), _ => None }).collect();
        assert_eq!(keys, vec![wb], "westbound heading picks westbound track on westward home piece");
        assert_eq!(a.w.net.station_one(wm), 2);
    }
}

/// T-5861: a station whose track was removed (its home piece running east or west at it) and then drawn back, toward it
/// or away from it, goes onto the new piece as its home, L's stops there arrive by that piece's end and L runs; undo
/// gives the saved bytes back. (The piece goes by the raw op: the delete tool keeps a stub under a staying station.)
#[test]
fn t5861_a_station_given_its_track_back_keeps_its_stops() {
    use super::trackpaths_tests::{api, ends, free, node_near};
    for westward_home in [false, true] {
        for toward_m in [true, false] {
            let label = format!("westward={westward_home} toward_m={toward_m}");
            let (mut a, m, wx) = if westward_home {
                let mut a = api();
                assert_eq!(a.add_route(&ends(free(2000.0, 0.0), free(0.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
                let m = node_near(&a, 0.0, 0.0);
                assert_eq!(a.run(Op::Station { node: m, data: Some(station_m(0, vec![])) }), 0, "{}", a.issues());
                (a, m, 1500.0)
            } else {
                let (a, m) = node_station(0, 0, vec![]);
                (a, m, 500.0)
            };
            let w = station(&mut a, wx, 0.0, 200, "W");
            let l = line(&mut a, &[w, m]);
            // (exact, so its stops at M are pinned: only the home step's flip can keep their side)
            assert_eq!(a.set_line_exact(l, true), 0, "{label}: {}", a.issues());
            assert!(!a.line_broken(l) && a.w.net.check_line(l).is_ok(), "{label}: L runs at start");
            let into_m = a.w.net.node_ports[m as usize].end[0] >> 1;
            let cut = a.w.net.end_node(into_m, u32::from(a.w.net.edge_a[into_m as usize] == m));
            assert_eq!(a.run(Op::DeleteEdge { id: into_m }), 0, "{}", a.issues());
            assert!(a.w.net.home_end(m).is_none(), "{label}: no home with no track");
            let before = a.save();
            let (from, to) = if toward_m { (cut, m) } else { (m, cut) };
            let at = |n: u32| [1.0, n as f64, 0.0, 0.0, 0.0];
            assert_eq!(a.add_route(&ends(at(from), at(to)), &[], 2, false), 0, "{label}: {}", a.issues());
            let piece = a.w.net.node_ports[m as usize].end[0] >> 1;
            assert_eq!(a.w.net.home_end(m), Some((piece, u8::from(a.w.net.edge_b[piece as usize] == m))), "{label}: home on the new piece");
            let end_side = a.w.net.node_ports[m as usize].side[0];
            assert!(a.w.net.line_runs(l).iter().flatten().filter(|r| r.node == m).all(|r| r.side == end_side), "{label}: L arrives by its end");
            assert!(!a.line_broken(l) && a.w.net.check_line(l).is_ok(), "{label}: L runs");
            assert_eq!(a.undo(), 0, "{label}: undo");
            assert_eq!(a.save(), before, "{label}: undone to the bit");
        }
    }
}

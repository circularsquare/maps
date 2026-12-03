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
    assert!(g[0].2.iter().all(|r| r.1 >= 0.0 && r.2 == vec![l]), "{g:?}");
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
    assert!(twin.0 >= 0.0 && twin.1 == 0.0, "a station by its axis: {g:?}");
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

    let parse_rows = |a: &TrackApi| -> (f64, Vec<(u8, f64, u8)>) {
        let v = a.station_picture(m);
        let right = v[0];
        let mut k = 7;
        let n = v[6] as usize;
        let mut out = vec![];
        for _ in 0..n {
            let nl = v[k + 7] as usize;
            out.push((v[k + 1] as u8, v[k + 3], v[k + 8] as u8));
            k += 10 + nl;
        }
        (right, out)
    };

    let (right, rows) = parse_rows(&a);
    assert_eq!(rows.len(), 4);
    assert!(rows[0].1 < 0.0 && rows[1].1 >= 0.0 && rows[2].1 >= 0.0 && rows[3].1 < 0.0, "{rows:?}");
    let (k0, p1, p2, k3) = (rows[0].0, rows[1].1 as u32, rows[2].1 as u32, rows[3].0);

    // Refuses moving onto an already-occupied track or a nonexistent key
    assert_ne!(a.move_platform(m, p1, rows[2].0, right, 1, 0), 0);
    assert!(a.issue_kinds().contains("PlatformsThere"), "{}", a.issue_kinds());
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

    let parse_rows = |a: &TrackApi| -> (f64, Vec<(u8, f64, u8)>) {
        let v = a.station_picture(m);
        let right = v[0];
        let mut k = 7;
        let n = v[6] as usize;
        let mut out = vec![];
        for _ in 0..n {
            let nl = v[k + 7] as usize;
            out.push((v[k + 1] as u8, v[k + 3], v[k + 8] as u8));
            k += 10 + nl;
        }
        (right, out)
    };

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

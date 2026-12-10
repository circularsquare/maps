use super::*;
use crate::track::net::{entry_part, PlatformAt, FACE_LEFT, FACE_RIGHT};
use crate::track::runs::{Pin, RunStop};
use crate::track::tracks::MAX_TRACKS;
use crate::track::vias::Via;

fn join_part(piece: u32, flip: bool, len: f64, off: f64, base: u32, swap_01: bool, stations: Vec<u32>) -> JoinPart {
    let mut keys = std::array::from_fn(|i| i as u8);
    if swap_01 {
        keys[0] = 1;
        keys[1] = 0;
    }
    let cuts = stations.len() as u32;
    JoinPart { piece, flip, len, off, base, keys, cuts, stations }
}

#[test]
fn split_and_cut_share_the_part_rule() {
    let other = entry_part(99, 0, 0, 0);
    let fwd = [other, entry_part(5, 1, 0, 0), entry_part(5, 1, 1, 0), entry_part(5, 1, 2, 0)];
    let rev = [entry_part(5, 0, 2, 1), entry_part(5, 0, 1, 1), entry_part(5, 0, 0, 1), other];

    let split = TrackRemap::Split { edge: 5, new_edge: 12, len1: 100.0, c: 1 };
    assert_eq!(
        split.path(&fwd),
        vec![other, entry_part(5, 1, 0, 0), entry_part(5, 1, 1, 0), entry_part(12, 1, 0, 0), entry_part(12, 1, 1, 0)]
    );
    assert_eq!(
        split.path(&rev),
        vec![entry_part(12, 0, 1, 1), entry_part(12, 0, 0, 1), entry_part(5, 0, 1, 1), entry_part(5, 0, 0, 1), other]
    );

    let cut = TrackRemap::Cut { edge: 5, k: 1 };
    assert_eq!(
        cut.path(&fwd),
        vec![other, entry_part(5, 1, 0, 0), entry_part(5, 1, 1, 0), entry_part(5, 1, 2, 0), entry_part(5, 1, 3, 0)]
    );
    assert_eq!(
        cut.path(&rev),
        vec![entry_part(5, 0, 3, 1), entry_part(5, 0, 2, 1), entry_part(5, 0, 1, 1), entry_part(5, 0, 0, 1), other]
    );
}

#[test]
fn cut_then_uncut_gives_the_path_back() {
    let fwd = vec![entry_part(3, 0, 0, 0), entry_part(3, 0, 1, 0)];
    let rev = vec![entry_part(3, 1, 1, 1), entry_part(3, 1, 0, 1)];

    let c1 = TrackRemap::Cut { edge: 3, k: 1 };
    let c0 = TrackRemap::Cut { edge: 3, k: 0 };
    let u1 = TrackRemap::Uncut { edge: 3, k: 2 };
    let u0 = TrackRemap::Uncut { edge: 3, k: 0 };

    for orig in [&fwd, &rev] {
        let cut_once = c1.path(orig);
        assert_eq!(TrackRemap::Uncut { edge: 3, k: 1 }.path(&cut_once), *orig);

        // Two cuts (k=1 then k=0 leaves cuts at 0 and 2); descending uncuts (2 then 0) restore the original.
        let cut_twice = c0.path(&cut_once);
        let restored = [u1.path(&cut_twice)].into_iter().fold(cut_twice, |_, p| u0.path(&p));
        assert_eq!(restored, *orig);
    }
}

#[test]
fn join_flipped_maps_part_key_dir_and_merges_the_joint() {
    // Part 10 (flipped, cuts=2, base=0, keys 0<->1) followed by part 20 (not flipped, cuts=1, base=2, identity keys).
    let join = TrackRemap::Join {
        onto: 20,
        parts: vec![
            join_part(10, true, 300.0, 0.0, 0, true, vec![101, 102]),
            join_part(20, false, 200.0, 300.0, 2, false, vec![201]),
        ],
    };
    // Running along joined edge (dir 0) means dir 1 on flipped part 10 (parts 2 -> 1 -> 0), then dir 0 on part 20 (parts 0 -> 1).
    // Part 10 part 0 and part 20 part 0 both map to (onto=20, key=0, part=2, dir=0) and merge across the joint.
    let path = [
        entry_part(10, 1, 2, 1),
        entry_part(10, 1, 1, 1),
        entry_part(10, 1, 0, 1),
        entry_part(20, 0, 0, 0),
        entry_part(20, 0, 1, 0),
    ];
    assert_eq!(
        join.path(&path),
        vec![
            entry_part(20, 0, 0, 0),
            entry_part(20, 0, 1, 0),
            entry_part(20, 0, 2, 0),
            entry_part(20, 0, 3, 0),
        ]
    );
}

#[test]
fn place_moves_waypoints_and_platforms() {
    let split = TrackRemap::Split { edge: 7, new_edge: 8, len1: 120.0, c: 0 };

    let mut v_below = Via { piece: 7, key: 1, s: 50.0, hop: (1, 2), hop_idx: 0, run: 0 };
    assert!(!split.via(&mut v_below));
    assert_eq!((v_below.piece, v_below.s), (7, 50.0));

    let mut v_at = Via { piece: 7, key: 1, s: 120.0, hop: (1, 2), hop_idx: 0, run: 0 };
    assert!(split.via(&mut v_at));
    assert_eq!((v_at.piece, v_at.key, v_at.s), (8, 1, 0.0));

    let mut v_above = Via { piece: 7, key: 1, s: 175.0, hop: (1, 2), hop_idx: 0, run: 0 };
    assert!(split.via(&mut v_above));
    assert_eq!((v_above.piece, v_above.key, v_above.s), (8, 1, 55.0));

    let mut p_above = PlatformAt::On { piece: 7, key: 0, along: Where::Mid(150.0), face: FACE_LEFT };
    assert!(split.platform(&mut p_above));
    assert_eq!(p_above, PlatformAt::On { piece: 8, key: 0, along: Where::Mid(30.0), face: FACE_LEFT });

    let join = TrackRemap::Join {
        onto: 20,
        parts: vec![join_part(10, true, 300.0, 50.0, 0, true, vec![101])],
    };
    let mut p_join = PlatformAt::On { piece: 10, key: 0, along: Where::Mid(80.0), face: FACE_LEFT };
    assert!(join.platform(&mut p_join));
    assert_eq!(p_join, PlatformAt::On { piece: 20, key: 1, along: Where::Mid(270.0), face: FACE_RIGHT });

    let mut v_join = Via { piece: 10, key: 1, s: 80.0, hop: (1, 2), hop_idx: 0, run: 0 };
    assert!(join.via(&mut v_join));
    assert_eq!((v_join.piece, v_join.key, v_join.s), (20, 0, 270.0));
}

#[test]
fn join_turns_stops_at_its_stations() {
    let join = TrackRemap::Join {
        onto: 20,
        parts: vec![join_part(10, true, 300.0, 0.0, 0, true, vec![101])],
    };

    let mut s0 = RunStop { node: 101, side: 0, place: Some(0), pin: Pin::Pinned, one: false, serves: 101 };
    assert!(join.stop(&mut s0));
    assert_eq!((s0.side, s0.place), (1, Some(1)));

    let mut s1 = RunStop { node: 101, side: 1, place: Some(1), pin: Pin::Auto, one: false, serves: 101 };
    assert!(join.stop(&mut s1));
    assert_eq!((s1.side, s1.place), (0, Some(0)));

    let mut s2 = RunStop { node: 101, side: 2, place: Some(0), pin: Pin::Pinned, one: false, serves: 101 };
    assert!(!join.stop(&mut s2));
    assert_eq!((s2.side, s2.place), (2, Some(0)));

    let mut other = RunStop { node: 999, side: 0, place: Some(0), pin: Pin::Pinned, one: false, serves: 999 };
    assert!(!join.stop(&mut other));
    assert_eq!((other.side, other.place), (0, Some(0)));

    // Out-of-bounds u8 key stays untouched rather than panicking.
    let mut oob = RunStop { node: 101, side: 0, place: Some(MAX_TRACKS as u8), pin: Pin::Pinned, one: false, serves: 101 };
    assert!(join.stop(&mut oob));
    assert_eq!((oob.side, oob.place), (1, Some(MAX_TRACKS as u8)));
}

#[test]
fn end_station_carried_by_split_and_join() {
    let split = TrackRemap::Split { edge: 7, new_edge: 8, len1: 120.0, c: 0 };

    let mut p0 = PlatformAt::On { piece: 7, key: 0, along: Where::End(0), face: FACE_LEFT };
    assert!(!split.platform(&mut p0));
    assert_eq!(p0, PlatformAt::On { piece: 7, key: 0, along: Where::End(0), face: FACE_LEFT });

    let mut p1 = PlatformAt::On { piece: 7, key: 1, along: Where::End(1), face: FACE_RIGHT };
    assert!(split.platform(&mut p1));
    assert_eq!(p1, PlatformAt::On { piece: 8, key: 1, along: Where::End(1), face: FACE_RIGHT });

    // Join of two parts: part 10 (not flipped, first) + part 20 (flipped, last, keys 0<->1, end station 201 at End(0)).
    // Part 20's End(0) is at the outer b-end of onto (j = 0 ^ 1 = 1), so it becomes End(1) on onto with key mapped,
    // face swapped, and a stop at 201 flipped once.
    let mut p20 = join_part(20, true, 200.0, 300.0, 0, true, vec![201]);
    p20.cuts = 0;
    let join = TrackRemap::Join {
        onto: 10,
        parts: vec![join_part(10, false, 300.0, 0.0, 0, false, vec![]), p20],
    };

    let mut end_plat = PlatformAt::On { piece: 20, key: 0, along: Where::End(0), face: FACE_LEFT };
    assert!(join.platform(&mut end_plat));
    assert_eq!(end_plat, PlatformAt::On { piece: 10, key: 1, along: Where::End(1), face: FACE_RIGHT });

    let mut stop = RunStop { node: 201, side: 0, place: Some(0), pin: Pin::Pinned, one: false, serves: 201 };
    assert!(join.stop(&mut stop));
    assert_eq!((stop.side, stop.place), (1, Some(1)));
}

#[test]
fn hand_maps_keys_and_flips_once() {
    let mut keys_same = [None; MAX_TRACKS];
    keys_same[0] = Some(2);
    keys_same[1] = Some(3);
    let hand_same = TrackRemap::Hand { node: 50, from: 10, end: 1, to: Some((20, 0)), flip: false, keys: keys_same };

    let mut p = PlatformAt::On { piece: 10, key: 0, along: Where::End(1), face: FACE_LEFT };
    assert!(hand_same.platform(&mut p));
    assert_eq!(p, PlatformAt::On { piece: 20, key: 2, along: Where::End(0), face: FACE_LEFT });

    let mut unmapped = PlatformAt::On { piece: 10, key: 4, along: Where::End(1), face: FACE_LEFT };
    assert!(!hand_same.platform(&mut unmapped));

    let mut s = RunStop { node: 50, side: 0, place: Some(1), pin: Pin::Pinned, one: false, serves: 50 };
    assert!(hand_same.stop(&mut s));
    assert_eq!((s.side, s.place), (0, Some(3)));

    let mut dropped = RunStop { node: 50, side: 1, place: Some(4), pin: Pin::Auto, one: false, serves: 50 };
    assert!(hand_same.stop(&mut dropped));
    assert_eq!((dropped.side, dropped.place), (1, None));

    // Path and via are left untouched by Hand.
    let path = [entry_part(10, 0, 0, 0)];
    assert_eq!(hand_same.path(&path), path);
    let mut v = Via { piece: 10, key: 0, s: 50.0, hop: (1, 2), hop_idx: 0, run: 0 };
    assert!(!hand_same.via(&mut v));

    // Flipped hand-over: both pieces end at node 50 (end=1, to_end=1), so side flips once and face swaps.
    let mut keys_flip = [None; MAX_TRACKS];
    keys_flip[0] = Some(1);
    keys_flip[1] = Some(0);
    let hand_flip = TrackRemap::Hand { node: 50, from: 10, end: 1, to: Some((20, 1)), flip: true, keys: keys_flip };

    let mut pf = PlatformAt::On { piece: 10, key: 0, along: Where::End(1), face: FACE_LEFT };
    assert!(hand_flip.platform(&mut pf));
    assert_eq!(pf, PlatformAt::On { piece: 20, key: 1, along: Where::End(1), face: FACE_RIGHT });

    let mut sf = RunStop { node: 50, side: 0, place: Some(0), pin: Pin::Pinned, one: false, serves: 50 };
    assert!(hand_flip.stop(&mut sf));
    assert_eq!((sf.side, sf.place), (1, Some(1)));

    let mut sf2 = RunStop { node: 50, side: 2, place: Some(0), pin: Pin::Pinned, one: false, serves: 50 };
    assert!(!hand_flip.stop(&mut sf2));
    assert_eq!((sf2.side, sf2.place), (2, Some(0)));
}

#[test]
fn t5862_blueprint_end_station_takes_its_home() {
    use crate::track::wasm::test_util::scenes;
    let mut a = scenes::straight(2, 3000.0, &[]).a;
    let track_bp = a.blueprint_cost();
    let e = scenes::piece_near(&a, 1500.0, 0.0);
    let east = a.w.net.edge_b[e as usize];
    let (x, y) = (a.w.net.node_x[east as usize], a.w.net.node_y[east as usize]);
    assert_eq!(a.add_station(1, east, x, y, 120, "East".into()), 0, "{}", a.issue_text());

    let home_before = a.w.net.home_end(east);
    assert_eq!(home_before, Some((e, 1)), "blueprint end station takes its home piece right after placing");
    let keys_before: Vec<u8> = a
        .w
        .net
        .station_data(east)
        .unwrap()
        .at
        .all()
        .map(|p| match *p {
            PlatformAt::On { piece, key, .. } => {
                assert_eq!(piece, e);
                key
            }
            other => panic!("expected PlatformAt::On, got {other:?}"),
        })
        .collect();
    assert_eq!(keys_before.len(), 2, "platforms name the two blueprint tracks");

    let bp_station_price = a.blueprint_cost() - track_bp;
    let cash_before = a.cash();
    assert_eq!(a.construct_all(), 0, "{}", a.issue_text());
    let charged = cash_before - a.cash();
    assert!((charged - track_bp - bp_station_price).abs() < 1e-4, "blueprint station price {bp_station_price} vs construct charge {}", charged - track_bp);
    assert_eq!(a.w.net.home_end(east), home_before, "same home after Construct");
    let keys_after: Vec<u8> = a
        .w
        .net
        .station_data(east)
        .unwrap()
        .at
        .all()
        .map(|p| match *p {
            PlatformAt::On { piece, key, .. } => {
                assert_eq!(piece, e);
                key
            }
            other => panic!("expected PlatformAt::On, got {other:?}"),
        })
        .collect();
    assert_eq!(keys_after, keys_before, "same platform keys after Construct");

    // Verify home_at and anchor_followed share the planned-track fallback on an all-planned piece.
    let mut ed = a.w.net.edge_data(e).unwrap();
    for r in ed.tracks.recs_mut() {
        r.planned = true;
    }
    let _ = a.w.net.set_edge(e, Some(ed));
    crate::track::tests::unhome(&mut a.w, east, false);
    assert!(a.w.net.home_end(east).is_none());
    let pick = a.w.net.home_at(east).expect("home_at falls back to planned tracks on a constructed piece");
    assert_eq!((pick.piece, pick.end), (e, 1));
    assert_eq!(pick.at.0.len(), 2);

    // anchor_followed with dropped keys re-lays onto the planned tracks (never drops to empty).
    let stale = crate::track::net::PlatformsAt(vec![PlatformAt::On { piece: e, key: 99, along: crate::track::net::Where::End(1), face: 0 }]);
    let relaid = a.w.net.anchor_followed(e, crate::track::net::Where::End(1), 0, &stale, false).expect("re-lays dropped keys");
    assert_eq!(relaid.0.len(), 2, "re-laid onto both planned tracks");

    // anchor_followed spreads a doubled single-track passing place onto two planned tracks.
    let doubled = crate::track::net::PlatformsAt(vec![
        PlatformAt::On { piece: e, key: keys_before[0], along: crate::track::net::Where::End(1), face: 0 },
        PlatformAt::On { piece: e, key: keys_before[0], along: crate::track::net::Where::End(1), face: 0 },
    ]);
    let spread = a.w.net.anchor_followed(e, crate::track::net::Where::End(1), 0, &doubled, false).expect("spreads doubled passing place");
    let spread_keys: Vec<u8> = spread.all().map(|p| match *p { PlatformAt::On { key, .. } => key, _ => panic!() }).collect();
    assert_eq!(spread_keys.len(), 2);
    assert_ne!(spread_keys[0], spread_keys[1], "spread onto both planned tracks");

    // Built/blueprint joint: a station between built single track and blueprint double track homes onto the built piece.
    let mut b = scenes::straight(1, 2000.0, &[]).a;
    assert_eq!(b.construct_all(), 0, "{}", b.issue_text());
    let built_e = scenes::piece_near(&b, 1000.0, 0.0);
    let joint = b.w.net.edge_b[built_e as usize];
    let (jx, jy) = (b.w.net.node_x[joint as usize], b.w.net.node_y[joint as usize]);
    assert_eq!(b.add_route(&[1.0, joint as f64, jx, jy, 0.0, 0.0, 0.0, 4000.0, 0.0, 0.0], &[], 2, false), 0, "{}", b.issue_text());
    let bp_e = scenes::piece_near(&b, 3000.0, 0.0);
    assert!(b.w.net.edge_built[built_e as usize] && !b.w.net.edge_built[bp_e as usize]);
    assert_eq!(b.add_station(1, joint, jx, jy, 120, "Joint".into()), 0, "{}", b.issue_text());
    assert_eq!(b.w.net.home_end(joint), Some((built_e, 1)), "built/blueprint joint homes onto the built side, not blueprint double");
}

//! T-4771 (stage 2a of notes/T-4758.md): a line's platform picks (`LineData::plats`), set here by hand since nothing
//! sets one yet: they follow their platforms where an edit renames those (pieces joined giving an anchor's tracks other
//! keys), save by slot and load on the same tracks, and undo with the line.

use crate::track::wasm::test_util::lay_piece;
use super::*;
use crate::track::net::{PlatformAt, StationData};
use crate::track::save;
use crate::track::wasm::test_util::{api_rich as api, at_node, auto_off, ends, free, node_near, ones_at, plat_of};
use super::platforms::ANY_PLACE;
use crate::track::wasm::test_util::scenes;

fn any_button(a: &TrackApi, l: u32, n: u32) -> Option<(u32, bool)> {
    a.line_platforms(l).chunks_exact(7).find(|p| p[0] as u32 == n && p[4] as u32 == ANY_PLACE)
        .map(|p| (p[1] as u32, p[3] == 1.0))
}

#[test]
fn t6543_exact_end_uses_all_turning_room() {
    let scenes::DoubleLine { mut a, line: l, east, mid, .. } = scenes::double_line();
    assert_eq!(a.set_line_exact(l, true), 0);
    let (side, lit) = any_button(&a, l, east).unwrap();
    assert!(!lit);
    let open = |a: &mut TrackApi| {
        a.w.settle_owed();
        assert_eq!(any_button(a, l, east), Some((side, true)));
        assert_eq!(a.line_platforms(l).chunks_exact(7).filter(|p| p[0] as u32 == east && p[3] == 1.0).count(), 1);
        assert!(a.line_platform_visits(l).chunks_exact(5).any(|p| p[0] as u32 == east && p[2] as u32 == ANY_PLACE));
        assert_eq!(a.w.svc.lines[l as usize].end_places(&a.w.net, l as usize)[0], 2);
    };
    assert_eq!(a.platform_stop(l, east, side, ANY_PLACE), 0, "{}", a.issues());
    open(&mut a);
    assert_eq!(a.drop_stop(l, 1), 0, "{}", a.issues());
    assert!(!a.w.net.line_stops(l).contains(&mid));
    open(&mut a);
    assert_eq!(a.undo(), 0);
    open(&mut a);
    assert_eq!(a.redo(), 0);
    open(&mut a);
    let mut b = api();
    assert!(b.load(&a.save()));
    open(&mut b);
    let p = b.w.net.line_runs(l)[0].last().unwrap().place.unwrap();
    assert_eq!(b.platform_stop(l, east, side, p as u32), 0, "{}", b.issues());
    b.w.settle_owed();
    assert_eq!(any_button(&b, l, east), Some((side, false)));
    assert_eq!(b.w.svc.lines[l as usize].end_places(&b.w.net, l as usize)[0], 1);
}

#[test]
fn t6543_normal_end_clears_pick_then_removes() {
    let scenes::DoubleLine { mut a, line: l, east, .. } = scenes::double_line();
    let (side, lit) = any_button(&a, l, east).unwrap();
    assert!(lit);
    let simple = |a: &TrackApi| super::platforms::routes_simply(&a.w.net.line_data(l).unwrap());
    let place = a.w.net.line_runs(l)[0].last().unwrap().place.unwrap();
    assert_eq!(a.platform_stop(l, east, side, place as u32), 0);
    assert!(!simple(&a));
    assert_eq!(a.platform_stop(l, east, side, ANY_PLACE), 0);
    assert!(simple(&a));
    assert_eq!(a.platform_stop(l, east, side, ANY_PLACE), 0);
    assert!(!a.w.net.line_stops(l).contains(&east));
}

#[test]
fn t6543_only_turning_ends_with_extra_room() {
    let scenes::DoubleRing { mut a, st_a: w, st_b: b, st_c: c, st_d: d } = scenes::double_ring();
    let l = line(&mut a, &[w, b, c]);
    assert_eq!(any_button(&a, l, w), None);
    assert_eq!(a.set_station_upgrade(&[w, b, d], crate::track::upgrades::TERMINAL, true), 0);
    assert!(any_button(&a, l, w).is_some());
    assert_eq!(any_button(&a, l, b), None);
    assert_eq!(any_button(&a, l, d), None);
    assert_eq!(a.set_stops(l, &[w, b, c, d, w]), 0);
    assert_eq!(a.line_loop(l), 1);
    assert_eq!(any_button(&a, l, w), None);
}

#[test]
fn t6543_extension_pins_the_old_end() {
    let scenes::DoubleLine { mut a, line: l, mid, east, .. } = scenes::double_line();
    assert_eq!(a.drop_stop(l, 2), 0);
    assert_eq!(a.set_station_upgrade(&[mid], crate::track::upgrades::TERMINAL, true), 0);
    assert_eq!(a.set_line_exact(l, true), 0);
    let side = any_button(&a, l, mid).unwrap().0;
    assert_eq!(a.platform_stop(l, mid, side, ANY_PLACE), 0);
    let rows = a.line_platforms(l);
    let button = rows.chunks_exact(7).find(|p| p[0] as u32 == east && p[1] as u32 == side).unwrap();
    assert_eq!(a.platform_stop(l, east, side, button[4] as u32), 0, "{}", a.issues());
    let run = &a.w.net.line_runs(l)[0];
    assert!(run.iter().find(|s| s.node == mid).unwrap().is_pinned());
    assert_eq!(run.last().unwrap().plat_key(), (east, side as u8, Some(button[4] as u8)));
}

#[test]
fn t6543_open_and_picked_share_station_room() {
    let scenes::DoubleLine { mut a, line: l, west, mid, east, .. } = scenes::double_line();
    let picked = line(&mut a, &[west, mid, east]);
    for id in [l, picked] {
        assert_eq!(a.set_line_exact(id, true), 0);
    }
    let side = any_button(&a, l, east).unwrap().0;
    assert_eq!(a.platform_stop(l, east, side, ANY_PLACE), 0);
    a.w.settle_owed();
    let cap = &a.w.svc.cap;
    let mut rooms: Vec<Vec<u32>> = cap.res.iter().enumerate()
        .filter(|(_, r)| r.node == east && r.kind == crate::track::capacity::ResKind::Terminus)
        .map(|(r, _)| {
            let mut ids: Vec<_> = cap.users_of(r).iter().map(|u| u.line).collect();
            ids.sort();
            ids
        }).collect();
    rooms.sort_by_key(Vec::len);
    assert_eq!(rooms, [vec![picked], vec![l, picked]]);
}

fn piece(a: &TrackApi, m: u32, n: u32) -> u32 {
    let net = &a.w.net;
    (0..net.edge_count() as u32).find(|&e| net.edge_ok(e) && net.edge_a[e as usize] == m && net.edge_b[e as usize] == n).unwrap()
}
fn station(a: &mut TrackApi, n: u32) {
    let (px, py) = (a.w.net.node_x[n as usize], a.w.net.node_y[n as usize]);
    assert_eq!(a.add_station(1, n, px, py, 200, "S".into()), 0, "{}", a.issues());
}
fn line(a: &mut TrackApi, stops: &[u32]) -> u32 {
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, stops, 4, 2, 0, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
    l
}
/// An anchor at `mid` on piece `e`, its platforms where `anchor_at` lays them.
fn anchor(a: &mut TrackApi, e: u32, mid: f64) -> u32 {
    let (px, py, _) = crate::track::geom::pos_at(a.w.net.edge_pieces(e), mid);
    let s = a.w.net.alloc_node();
    assert_eq!(a.run(Op::Node { id: s, data: Some(crate::track::net::NodeData { x: px, y: py, level: Lv::of(0), flying: false }) }), 0);
    let at = a.w.net.anchor_at(e, mid, 0);
    let st = StationData { platform: 200, name: "A".into(), named: false, built: false, off: false, upgrades: 0, berth: None, day: 0, one: 0, fare: 0, own: String::new(), road: None, at, id: None };
    assert_eq!(a.run(Op::Station { node: s, data: Some(st) }), 0, "{}", a.issues());
    s
}
/// The places stop node `n`'s two platforms name, by side `[side 0, side 1]`.
fn places(a: &TrackApi, n: u32) -> [u8; 2] {
    [a.w.net.side_places(n, 0)[0], a.w.net.side_places(n, 1)[0]]
}
/// Line `l`'s stops at `n` given the platform of the side each arrives on (`places`), set by hand as a pick was
/// (T-5416: picks are the runs' places).
fn pin_places(a: &mut TrackApi, l: u32, n: u32, by_side: [u8; 2]) -> crate::track::runs::Runs {
    for s in a.w.net.line_runs[l as usize].iter_mut().flatten().filter(|s| s.node == n && s.side < 2) {
        s.place = Some(by_side[s.side as usize]);
    }
    let runs = a.w.net.line_runs[l as usize].clone();
    assert!(runs.iter().flatten().any(|s| s.node == n && s.side < 2), "the line stops at {n} on a side: {runs:?}");
    runs
}
/// Each of `runs`' stops at `n` on a side, as `(side, place)`.
fn placed(runs: &crate::track::runs::Runs, n: u32) -> Vec<(u8, Option<u8>)> {
    runs.iter().flatten().filter(|s| s.node == n && s.side < 2).map(|s| (s.side, s.place)).collect()
}

/// Doubles W (0, 0) - X - M - Y - E (8000, 0), 2 km each, stations at W, M and E, single track X - Y bowed north (so X
/// and Y are junctions), a line W - M - E, and one Add a track on X - M: M's platforms on three tracks (on its home
/// piece since T-5861; by slot before).
fn by_slot() -> (TrackApi, [u32; 5], u32) {
    let mut a = api();
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(2000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    for k in 1..4 {
        let from = node_near(&a, 2000.0 * k as f64, 0.0);
        assert_eq!(a.add_route(&ends(at_node(&a, from), free(2000.0 * (k + 1) as f64, 0.0)), &[], 2, false), 0, "{}", a.issues());
    }
    let nodes = [0, 1, 2, 3, 4].map(|k| node_near(&a, 2000.0 * k as f64, 0.0));
    let [w, x, m, y, e] = nodes;
    assert_eq!(a.add_route(&ends(at_node(&a, x), at_node(&a, y)), &[4000.0, 400.0, 0.0, 0.0], 1, false), 0, "{}", a.issues());
    for n in [w, m, e] {
        station(&mut a, n);
    }
    let l = line(&mut a, &[w, m, e]);
    assert_eq!(a.add_track(&[piece(&a, x, m)], 0), 0, "{}", a.issue_kinds());
    assert!(a.w.net.by_track(m));
    (a, nodes, l)
}

/// An older save's picks are read by slot: at an anchor on X - M, whose keys are out of slot order since Add a track
/// (the new track slot 0, key 2), and at M on its home piece, saved by slot in `LPF2`, loaded on the same tracks, and written
/// again byte for byte; a game with none writes no `LPF2`.
#[test]
fn t4771_picks_save_by_slot_and_load_on_the_same_tracks() {
    let (mut a, [w, x, m, _, e], _) = by_slot();
    let xm = piece(&a, x, m);
    let s = anchor(&mut a, xm, 1000.0);
    let l = line(&mut a, &[w, s, m, e]);
    assert!(!save::encode(&a.w.net).windows(4).any(|x| x == b"LPF2"), "none: no block");
    let keys = places(&a, s);
    let recs = &a.w.net.edge_recs[xm as usize];
    assert!(keys.iter().any(|&k| recs.slot_of(k) != Some(k)), "a key out of slot order: {keys:?} on {recs:?}");
    let want = vec![(s, 0, keys[0]), (s, 1, keys[1]), (m, 1, places(&a, m)[1])];
    a.w.net.load_table.lines.resize(l as usize + 1, Default::default());
    a.w.net.load_table.lines[l as usize].plats = want.clone();
    let bytes = save::encode(&a.w.net);
    assert!(bytes.windows(4).any(|x| x == b"LPF2"));
    let (back, unread) = save::decode_read(&bytes).unwrap();
    assert_eq!(unread, 0);
    // (M's places are keys on its home piece too, T-5861)
    let slots = |net: &crate::track::net::Network, plats: &[(u32, u8, u8)]| -> Vec<(u32, u8, Option<u8>)> {
        plats.iter().map(|&(n, side, p)| (n, side, match net.home_of(n) { Some((e, _)) => net.edge_recs[e as usize].slot_of(p), None => Some(p) })).collect()
    };
    assert_eq!(slots(&back, &back.load_table.lines[l as usize].plats), slots(&a.w.net, &want), "the same tracks");
    assert_eq!(save::encode(&back), bytes);
}

/// W - M drawn east and C - M drawn west, an anchor on C - M with picks on both its platforms, the pieces joined across
/// M (`unjoin_near`, as a platform lengthened over the joint): the anchor's tracks take the joined piece's keys and run
/// against their old way, and its picks name the same platforms, each on the other side; the undo puts them back.
#[test]
fn t4771_pieces_joined_rename_an_anchor_s_picks() {
    let mut a = api();
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(2000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    let m = node_near(&a, 2000.0, 0.0);
    assert_eq!(a.add_route(&ends(free(4000.0, 0.0), at_node(&a, m)), &[], 2, false), 0, "{}", a.issues());
    let (w, c) = (node_near(&a, 0.0, 0.0), node_near(&a, 4000.0, 0.0));
    station(&mut a, w);
    station(&mut a, c);
    let (wm, cm) = (piece(&a, w, m), piece(&a, c, m));
    let s = anchor(&mut a, cm, 1000.0);
    let l = line(&mut a, &[w, s, c]);
    let was = places(&a, s);
    let seeded = pin_places(&mut a, l, s, was);
    // `line` laid turnbacks near W and C, splitting the ends off; look up the piece reaching M from the west.
    let wm = (0..a.w.net.edge_count() as u32)
        .find(|&e| a.w.net.edge_ok(e) && a.w.net.edge_b[e as usize] == m && a.w.net.node_x[a.w.net.edge_a[e as usize] as usize] < 2000.0)
        .unwrap();
    let wm_len = a.w.net.edge_len[wm as usize];
    let (mut ops, _) = a.w.unjoin_near(wm, wm_len - 10.0, 50.0).expect("W - M and C - M join across M");
    let planned = crate::track::world::last_line_mut(&mut ops, l).and_then(|d| d.clone()).map(|d| placed(&d.runs, s));
    assert_eq!(a.run(Op::Batch(ops)), 0, "{}", a.issues());
    let joined = a.w.net.station_data(s).unwrap().at;
    assert!(joined.iter().all(|p| matches!(p, PlatformAt::On { piece, .. } if *piece == wm)), "on the joined piece: {joined:?}");
    let now = places(&a, s);
    // (each platform kept, now named from the other side)
    let renamed: Vec<(u8, Option<u8>)> = placed(&seeded, s).into_iter().map(|(side, _)| (1 - side, Some(now[1 - side as usize]))).collect();
    assert_eq!(planned, Some(renamed), "from {seeded:?}");
    assert_eq!(a.undo(), 0, "{}", a.issues());
    assert_eq!(a.w.net.line_runs[l as usize], seeded);
}

/// A pick whose slot no wasm32 usize holds, or whose slot at a node station has no platform, is left unread, not read as
/// another track or platform.
#[test]
fn t4771_a_pick_on_no_track_or_platform_is_unread() {
    let (mut a, [w, x, m, _, e], _) = by_slot();
    let xm = piece(&a, x, m);
    let s = anchor(&mut a, xm, 1000.0);
    let l = line(&mut a, &[w, s, m, e]);
    // (M by saved bundle-0 slots in load_table as an older save leaves it, T-5861/T-5862)
    let e_m = a.w.net.node_ports[m as usize].ends()[0] >> 1;
    let m_slots: Vec<u8> = a
        .w
        .net
        .station_data(m)
        .unwrap()
        .at
        .all()
        .map(|&at| a.w.net.slot_on(m, e_m, at).and_then(|s| a.w.net.axis_swap(m, e_m, s)).unwrap())
        .collect();
    crate::track::tests::unhome(&mut a.w, m);
    a.w.net.load_table.stations.insert(m, m_slots.clone());
    let keys = places(&a, s);
    a.w.net.load_table.lines.resize(l as usize + 1, Default::default());
    a.w.net.load_table.lines[l as usize].plats = vec![(s, 0, keys[0])];
    let mut bytes = save::encode(&a.w.net);
    // (the line's turnback crossovers are eased, so LTE2 can follow the pick block too)
    let after = |tag: &[u8]| bytes.windows(4).rposition(|w| w == tag);
    if let Some(pos) = after(b"LTE2").or_else(|| after(b"LRS1")) {
        bytes.truncate(pos);
    }
    let last = bytes.pop().unwrap();
    assert!(last < 0x80, "the slot is the block's last byte");
    bytes.extend([0x80, 0x80, 0x80, 0x80, 0x10]); // 1 << 32 reads as slot 0 through a 32-bit cast
    let (back, unread) = save::decode_read(&bytes).unwrap();
    assert_eq!((unread, back.load_table.lines[l as usize].plats.len()), (1, 0), "an anchor pick past usize");
    let none = (0..crate::track::tracks::MAX_TRACKS as u8).find(|k| !m_slots.contains(k)).unwrap();
    a.w.net.load_table.lines[l as usize].plats = vec![(m, 0, none)];
    let (back, unread) = save::decode_read(&save::encode(&a.w.net)).unwrap();
    assert_eq!((unread, back.load_table.lines[l as usize].plats.len()), (1, 0), "a node pick with no platform at slot {none}");
}

/// T-4772: an anchor at `mid` on piece `e` with a platform on every track: the two `anchor_at` lays, then one on each other
/// track (as stage C's track count will lay them).
pub(super) fn anchor_on_every_track(a: &mut TrackApi, e: u32, mid: f64) -> u32 {
    let s = anchor(a, e, mid);
    let mut d = a.w.net.station_data(s).unwrap();
    let held: Vec<u8> = d.at.all().map(|p| p.place()).collect();
    let s_mid = match d.at.first() { Some(PlatformAt::On { along: Where::Mid(m), .. }) => *m, _ => mid };
    let keys: Vec<u8> = a.w.net.edge_recs[e as usize].recs().iter().map(|r| r.key).collect();
    d.at.extend(keys.into_iter().filter(|k| !held.contains(k)).map(|key| PlatformAt::On { piece: e, key, along: Where::Mid(s_mid), face: 0 }));
    assert_eq!(a.run(Op::Station { node: s, data: Some(d) }), 0, "{}", a.issues());
    assert_eq!(a.w.net.node_platforms(s).count(), a.w.net.edge_recs[e as usize].n() as usize, "a platform on every track");
    s
}

fn runs(a: &TrackApi, l: u32) -> bool {
    !a.w.net.line_broken[l as usize] && a.w.net.check_line(l).is_ok()
}

/// T-4772 (notes/T-4758.md, stage 2b): W (0, 0) - J a double, J - T (4000, 0) four two-way tracks, a spur at J
/// (so the double meets every one there), and an anchor with a platform on each of the four. Two lines W - T end on two
/// of its platforms (the second on one no line uses), and each leaves T on the platform it arrives at, its pick there.
#[test]
fn t4772_two_lines_end_on_two_platforms_of_a_four_track_terminal() {
    use crate::track::net::{path_edge, path_key};
    let (mut a, w, anchors) = quad_stations(&[1600.0]);
    let t = anchors[0];
    let l1 = line(&mut a, &[w, t]);
    let from_w = a.w.net.arrive_side(*a.w.net.line_path(l1).last().unwrap()).unwrap();
    assert_eq!(a.w.net.side_places(t, from_w).len(), 4, "four platforms serve trains from W");
    let l2 = line(&mut a, &[w, t]);
    let ends_on = |a: &TrackApi, l: u32| {
        let net = &a.w.net;
        let last = *net.line_path(l).last().unwrap();
        let first = net.back_run(l).expect("a return run").1[0];
        assert_eq!((path_edge(first), path_key(first)), (path_edge(last), path_key(last)), "line {l} leaves T on the track it arrives on");
        path_key(last)
    };
    let (k1, k2) = (ends_on(&a, l1), ends_on(&a, l2));
    assert_ne!(k1, k2, "the second line ends on another platform");
    for (l, k) in [(l1, k1), (l2, k2)] {
        assert!(runs(&a, l), "line {l} runs");
        assert!(plat_of(&a.w.net, l).contains(&(t, from_w, k)), "line {l}'s pick is where it stops: {:?}", plat_of(&a.w.net, l));
    }
}

/// T-4772 (b4): a loop from an anchor on a double whose tracks both run one way (A A), round a triangle A, B, C of single
/// track (a station at C): it arrives at its first stop on the platform it leaves from, and the same loop closing on the other track (a
/// move the track has) is refused.
#[test]
fn t4772_a_loop_from_an_aa_anchor_closes_on_its_own_platform() {
    use crate::track::compile::WAY_AB;
    use crate::track::net::{path_edge, path_key, with_key, Join, Tracks};
    use crate::track::tests::{edge_with, node, single, station as node_station, world};
    use crate::track::tracks::TrackRec;
    let mut w = world();
    let n = [node(&mut w, 0.0, 0.0, 0), node(&mut w, 3000.0, 0.0, 0), node(&mut w, 1500.0, 3000.0, 0)];
    let aa = Tracks::from_recs((0..2).map(|s| TrackRec { key: s, way: WAY_AB, partner: None, join: [Join::Auto; 2], end: [0; 2], planned: false, held: false, set: true, opened: 0, off: None }).collect());
    let e = [
        edge_with(&mut w, n[0], n[1], &[], 0, aa, true).unwrap(),
        single(&mut w, n[1], n[2], &[(5000.0, 0.0), (5000.0, 3000.0)], 0).unwrap(),
        single(&mut w, n[2], n[0], &[(-2000.0, 3000.0), (-2000.0, 0.0)], 0).unwrap(),
    ];
    node_station(&mut w, n[2], 200);
    let mut a = api();
    a.w = w;
    let s = anchor(&mut a, e[0], 1500.0);
    let stops = [s, n[2], s];
    let l = line(&mut a, &stops);
    assert!(runs(&a, l), "{:?}", a.w.net.check_line(l));
    let path = a.w.net.line_path(l).to_vec();
    let (first, k) = (path[0], path.len() - 1);
    assert_eq!((path_edge(first), path_edge(path[k])), (e[0], e[0]), "from S and back into S on A - B");
    let side = a.w.net.arrive_side(path[k]).unwrap();
    assert_eq!(a.w.net.side_places(s, side).len(), 2, "two platforms serve the loop's way at S");
    assert_eq!(path_key(path[k]), path_key(first), "arrives on the platform it leaves from");
    let mut other = path.clone();
    other[k] = with_key(path[k], 1 - path_key(path[k]));
    assert!(a.w.net.move_ok(other[k - 1], other[k]), "C - A meets both tracks at A");
    let once = a.w.net.runs_once(l, &stops, &other);
    assert!(a.w.net.check_route_with(l, &stops, &other, once, None, a.w.net.line_rules(l), a.w.net.line_runs(l)).is_err(), "closing on the other platform is refused");
}

/// T-4773: W (0, 0) - J a double, J - E (4000, 0) four two-way tracks (a spur at J, so the double meets every one), W a
/// station and an anchor with a platform on each track at each of `mids` on the four. Returns the api, W, the anchors.
/// Not yet on `scenes::straight(4, ..)` with `set_tracks_way` (T-5806): there, t5199's Exact click on s[1]'s other
/// platform is taken by laying track past s[1] with auto crossovers off, where this layout refuses it.
fn quad_stations(mids: &[f64]) -> (TrackApi, u32, Vec<u32>) {
    let mut a = api();
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(2000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    let j = node_near(&a, 2000.0, 0.0);
    assert_eq!(a.add_route(&ends(at_node(&a, j), free(4000.0, 0.0)), &[], 4, false), 0, "{}", a.issues());
    assert_eq!(a.add_route(&ends(at_node(&a, j), free(3000.0, 1500.0)), &[], 1, false), 0, "{}", a.issues());
    let (w, end) = (node_near(&a, 0.0, 0.0), node_near(&a, 4000.0, 0.0));
    // T-6150: fan (two-way W-J plus crossover so trains reach all 4 platforms of q and reverse via J through Auto's 4x2 fan).
    let wj = piece(&a, w, j);
    assert_eq!(a.set_tracks_way(&[wj, wj], &[0, 1], &[3, 3]), 0, "{}", a.issues());
    TrackApi::lay_test_turnback(&mut a.w, wj, false);
    let q = piece(&a, j, end);
    let mut d = a.w.net.edge_data(q).unwrap();
    for r in d.tracks.recs_mut() {
        r.way = 3;
        r.set = true;
    }
    assert_eq!(a.run(lay_piece(&a.w.net, q, d)), 0, "{}", a.issues());
    station(&mut a, w);
    let anchors = mids.iter().map(|&m| anchor_on_every_track(&mut a, q, m)).collect();
    (a, w, anchors)
}

/// The `line_platforms` rows of line `l` at station `n`: side, on, place, across.
fn plat_rows(a: &TrackApi, l: u32, n: u32) -> Vec<(u8, bool, u8, f64)> {
    a.line_platforms(l).chunks(7).filter(|c| c[0] as u32 == n).map(|c| (c[1] as u8, c[3] == 1.0, c[4] as u8, c[5])).collect()
}

/// The platform key line `l` stops at at `n` for the trains arriving by `side`: its pick.
fn pick_at(a: &TrackApi, l: u32, n: u32, side: u8) -> Option<u8> {
    plat_of(&a.w.net, l).iter().find(|x| (x.0, x.1) == (n, side)).map(|x| x.2)
}

/// T-4773 (notes/T-4758.md, stage 3): at the end of a line on four tracks there is one button per platform, on the side
/// its trains arrive by, the one its pick names on. A click on another moves the line to it, its return leaving from there.
#[test]
fn t4773_a_click_on_another_platform_moves_the_line_s_end_to_it() {
    use crate::track::net::{path_edge, path_key};
    let (mut a, w, t) = quad_stations(&[1600.0]);
    let t = t[0];
    let l = line(&mut a, &[w, t]);
    let side = a.w.net.arrive_side(*a.w.net.line_path(l).last().unwrap()).unwrap();
    let was = pick_at(&a, l, t, side).expect("a pick where four platforms serve the way");
    let rows = plat_rows(&a, l, t);
    assert_eq!(rows.len(), 4, "one button per platform, on the arrival side alone: {rows:?}");
    assert!(rows.iter().all(|r| r.0 == side));
    assert_eq!(rows.iter().filter(|r| r.1).map(|r| r.2).collect::<Vec<_>>(), vec![was], "only its pick on");
    let mut across: Vec<f64> = rows.iter().map(|r| r.3).collect();
    across.sort_by(|x, y| x.total_cmp(y));
    assert_eq!(across, vec![0.0, 1.0, 2.0, 3.0], "across the four tracks");
    let to = rows.iter().find(|r| r.2 != was).unwrap().2;
    let to_reach = a.platform_reach(l, t).chunks_exact(REACH_STRIDE).find(|c| c[0] as u8 == side && c[1] as u8 == to).map(|c| (c[2] as u8, c[5] as u8));
    assert_eq!(to_reach, Some((1, 1)), "hover over another platform at the end says Ok and Move");
    assert_eq!(a.platform_stop(l, t, side as u32, to as u32), 0, "{}", a.issues());
    let last = *a.w.net.line_path(l).last().unwrap();
    assert_eq!(path_key(last), to, "ends on the platform clicked");
    assert_eq!(pick_at(&a, l, t, side), Some(to));
    let first = a.w.net.back_run(l).expect("a return run").1[0];
    assert_eq!((path_edge(first), path_key(first)), (path_edge(last), to), "and leaves it from there");
    assert!(runs(&a, l));
    assert_eq!(plat_rows(&a, l, t).iter().filter(|r| r.1).map(|r| r.2).collect::<Vec<_>>(), vec![to]);
    assert_eq!(a.undo(), 0, "{}", a.issues());
    assert_eq!(pick_at(&a, l, t, side), Some(was), "undone");
}

/// T-4773: a line stopping at two anchors on four tracks keeps its track between them, so a click on the second's other
/// platform moves the first's pick with it (tried with the first's pick as it was, it has no way there).
#[test]
fn t4773_a_pick_the_line_s_other_stops_leave_no_way_to_takes_them_along() {
    let (mut a, w, s) = quad_stations(&[800.0, 1500.0]);
    let l = line(&mut a, &[w, s[0], s[1]]);
    let side = a.w.net.arrive_side(*a.w.net.line_path(l).last().unwrap()).unwrap();
    let was = pick_at(&a, l, s[1], side).unwrap();
    assert_eq!(pick_at(&a, l, s[0], side), Some(was), "no crossovers: the same track at both");
    let to = plat_rows(&a, l, s[1]).iter().find(|r| r.2 != was).unwrap().2;
    assert_eq!(a.platform_stop(l, s[1], side as u32, to as u32), 0, "{}", a.issues());
    assert_eq!((pick_at(&a, l, s[1], side), pick_at(&a, l, s[0], side)), (Some(to), Some(to)), "both on the clicked track");
    assert!(runs(&a, l));
}

/// T-5195: `platform_reach` matches whether `platform_stop` accepts or refuses each platform of an unvisited
/// 4-track station past the end of a line (no false "Add a stop at this platform" promise on unreachable platforms).
/// T-5237: and a refused one names the click's own reason.
#[test]
fn t5195_platform_reach_matches_platform_stop_on_four_tracks() {
    let (mut a, w, s) = quad_stations(&[600.0, 1400.0]);
    let l = line(&mut a, &[w, s[0]]);
    let reach = reach_rows(&mut a, l, s[1]);
    assert!(!reach.is_empty(), "4-track station lists platforms");
    assert!(reach.iter().any(|r| r.2 == 1), "at least one arriving platform is reachable");
    assert!(reach.iter().all(|r| r.2 == 1), "all platforms at s[1] are reachable (westbound by turning back at the dead end): {reach:?}");
    for row in reach {
        assert_click_meets(&mut a, l, s[1], row);
    }
    // and in Exact stops, every platform of the line's end and of the station past it (sweep3 bug 2: an end's
    // platforms of the other way, reached only by turning back past the station)
    assert_eq!(a.set_line_exact(l, true), 0, "{}", a.issues());
    for st in [s[0], s[1]] {
        let on: Vec<(u8, u8)> = a.line_platforms(l).chunks_exact(7).filter(|c| c[0] as u32 == st && c[3] == 1.0).map(|c| (c[1] as u8, c[4] as u8)).collect();
        let rows: Vec<_> = reach_rows(&mut a, l, st).into_iter().filter(|r| !on.contains(&(r.0, r.1))).collect();
        assert!(!rows.is_empty(), "exact rows at {st}");
        for row in rows {
            assert_click_meets(&mut a, l, st, row);
        }
    }
}

/// T-5237: `platform_reach` rows of line `l` at station `s`: `(side, place, why, from, to)`.
fn reach_rows(a: &mut TrackApi, l: u32, s: u32) -> Vec<(u8, u8, u8, u32, u32)> {
    a.platform_reach(l, s).chunks_exact(REACH_STRIDE).map(|c| (c[0] as u8, c[1] as u8, c[2] as u8, c[3] as u32, c[4] as u32)).collect()
}

/// T-5237: a click on platform `(side, place)` of `s` is taken exactly where `platform_reach` said 1, and refused with
/// the reason it named otherwise; the world is left as it was.
fn assert_click_meets(a: &mut TrackApi, l: u32, s: u32, (side, place, why, from, to): (u8, u8, u8, u32, u32)) {
    let code = a.platform_stop(l, s, side as u32, place as u32);
    let offered = a.crossover_offer.is_some();
    let kinds = a.issue_kinds();
    let at = format!("side={side} place={place} why={why} but platform_stop returned {code} ({kinds})");
    match why {
        1 => assert!(code == 0 || offered, "{at}"),
        0 => assert!(code != 0 && !offered && (code == 2 || kinds.starts_with("LinePath")), "{at}"),
        2 => assert!(code != 0 && kinds.starts_with("NoRoomForCrossovers:") && kinds.ends_with(&format!(":{from}:{to}")), "{at}"),
        3 => assert!(code != 0 && kinds.starts_with("TramTrack"), "{at}"),
        _ => panic!("{at}"),
    }
    if code == 0 {
        assert_eq!(a.undo(), 0, "{}", a.issues());
    } else if offered {
        a.clear_crossover_offer();
    }
}

/// T-5199: clicking an explicit platform (exact mode OR Pick platforms) must stay on that exact side/platform
/// (never silently snapping back onto the opposite track) or refuse / offer a crossover when unreachable.
#[test]
fn t5199_explicit_platform_pick_never_overrides_terminus_or_other_picks() {
    use crate::track::tests::{edge, node, station, world};

    // 1. 2-track corridor e0 - A - B - C - e1 (tail past C allows arriving at C on the opposite side via turnback).
    // Removing terminus C and clicking C's opposite platform must arrive on that opposite side in both Pick platforms
    // (!exact) and Exact mode (exact), never snapping back to the incoming side.
    for exact in [false, true] {
        let mut w = world();
        let e0 = node(&mut w, 0.0, 0.0, 0);
        let na = node(&mut w, 1000.0, 0.0, 0);
        let nb = node(&mut w, 2000.0, 0.0, 0);
        let nc = node(&mut w, 3000.0, 0.0, 0);
        let e1 = node(&mut w, 4000.0, 0.0, 0);
        for (u, v) in [(e0, na), (na, nb), (nb, nc)] {
            edge(&mut w, u, v, &[], 0).unwrap();
        }
        let e_tail = edge(&mut w, nc, e1, &[], 0).unwrap();
        for s in [na, nb, nc] {
            station(&mut w, s, 200);
        }
        let mut a = api();
        a.set_cash(1e9);
        a.w = w;
        let l = a.new_line_id();
        assert_eq!(a.set_line_with_trains(l, &[na, nb, nc], 6, 4, 2, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
        if exact {
            assert_eq!(a.set_line_exact(l, true), 0, "{}", a.issues());
        }
        let orig_side = a.w.net.arrive_side(*a.w.net.line_path(l).last().unwrap()).unwrap();
        let opp_side = 1 - orig_side;

        // Without a crossover on the tail, clicking C's opposite platform must NOT snap back to orig_side;
        // it offers a crossover (NeedCrossovers) instead.
        assert_eq!(a.take_stop(l, nc), 0, "{}", a.issues());
        assert_ne!(a.platform_stop(l, nc, opp_side as u32, 255), 0, "exact={exact}: unreachable without crossover must not snap back");
        assert!(!a.w.net.line_stops(l).contains(&nc), "exact={exact}: C was not silently added on orig_side");
        a.clear_crossover_offer();

        // With a crossover on the tail past C, clicking C's opposite platform succeeds and stays on opp_side.
        TrackApi::lay_test_turnback(&mut a.w, e_tail, false);
        assert_eq!(a.platform_stop(l, nc, opp_side as u32, 255), 0, "exact={exact}: {}", a.issues());
        let got_side = a.w.net.arrive_side(*a.w.net.line_path(l).last().unwrap()).unwrap();
        assert_eq!(got_side, opp_side, "exact={exact}: terminus C must stay on clicked opposite side, not snap back");
        // (a shared end is no one-way stop: run 0's end is held on the clicked side)
        let end = *a.w.net.line_runs(l)[0].last().unwrap();
        assert!(end.node == nc && end.side == opp_side && end.is_pinned(), "exact={exact}: the end keeps the clicked side: {end:?}");
        if exact {
            let on: Vec<u8> = a.line_platforms(l).chunks(7).filter(|c| c[0] as u32 == nc && c[3] == 1.0).map(|c| c[1] as u8).collect();
            assert_eq!(on, vec![opp_side], "exact: only clicked opposite platform lit at terminus C");
            // Clicking the original side directly on an existing exact terminus moves it back cleanly
            assert_eq!(a.platform_stop(l, nc, orig_side as u32, 255), 0, "{}", a.issues());
            assert_eq!(a.w.net.arrive_side(*a.w.net.line_path(l).last().unwrap()), Some(orig_side));
        }
    }

    // 2. Exact mode on 4-track with no crossovers between s[0] and s[1]: clicking s[1]'s other platform must NOT
    // silently clear/shift s[0]'s platform pick; with `fits` removed (T-6019 row 4), the line keeps s[0] pinned and
    // reaches s[1]'s clicked platform on existing track by reversing partway via junction `j`.
    let (mut a, w, s) = quad_stations(&[800.0, 1500.0]);
    let l = line(&mut a, &[w, s[0], s[1]]);
    assert_eq!(a.set_line_exact(l, true), 0, "{}", a.issues());
    auto_off(&mut a);
    let side = a.w.net.arrive_side(*a.w.net.line_path(l).last().unwrap()).unwrap();
    let was = pick_at(&a, l, s[1], side).unwrap();
    assert_eq!(pick_at(&a, l, s[0], side), Some(was));
    let to = plat_rows(&a, l, s[1]).iter().find(|r| r.2 != was).unwrap().2;
    let r = a.platform_stop(l, s[1], side as u32, to as u32);
    assert_eq!(r, 0, "exact mode reaches s[1]'s other platform via partway reversal at junction j: {}", a.issues());
    assert_eq!(pick_at(&a, l, s[0], side), Some(was), "s[0]'s pick stays untouched");
    assert_eq!(pick_at(&a, l, s[1], side), Some(to), "s[1] moves to the clicked platform");
    let back = a.w.net.back_path(l).unwrap_or_default();
    assert!(
        a.w.net.runs_partway_reversals(a.w.net.line_runs(l), [a.w.net.line_path(l), &back], false) > 0,
        "reaches s[1]'s other platform via partway reversal at junction j"
    );
}

/// T-5244 (Stage 1): interior `ones` stops belong to whichever run naturally arrives on that side,
/// never forcing the outbound run to detour or fail when the return run serves the clicked platform.
#[test]
fn t5244_interior_return_side_ones_never_forces_outbound_run() {
    // 1. Madara shape (no turnaround loop) & 2. Kaubamaja shape (one-way turnaround loop past E).
    // Straight 2-track bypass W - X - Y - E is faster than bowed 2-track branch X - M - Y.
    for with_loop in [false, true] {
        for exact in [false, true] {
            let mut a = api();
            assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(2000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
            for k in 1..4 {
                let from = node_near(&a, 2000.0 * k as f64, 0.0);
                assert_eq!(a.add_route(&ends(at_node(&a, from), free(2000.0 * (k + 1) as f64, 0.0)), &[], 2, false), 0, "{}", a.issues());
            }
            let [nw, nx, _, ny, ne] = [0, 1, 2, 3, 4].map(|k| node_near(&a, 2000.0 * k as f64, 0.0));
            let edges_before = a.w.net.edge_count() as u32;
            assert_eq!(a.add_route(&ends(at_node(&a, nx), at_node(&a, ny)), &[4000.0, 400.0, 0.0, 0.0], 2, false), 0, "{}", a.issues());
            let branch_e = (edges_before..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e)).unwrap();
            let branch_mid = a.w.net.edge_len[branch_e as usize] * 0.5;
            let nm = anchor(&mut a, branch_e, branch_mid);
            for n in [nw, ne] {
                station(&mut a, n);
            }

            let nk = if with_loop {
                // One-way turnaround loop past E around K, letting a train reverse direction without a switchback
                // if the outbound run tried to arrive at M on the return side.
                let e_start = a.w.net.edge_count() as u32;
                assert_eq!(a.add_route(&ends(at_node(&a, ne), free(9000.0, 500.0)), &[], 1, false), 0, "{}", a.issues());
                let k1 = node_near(&a, 9000.0, 500.0);
                assert_eq!(
                    a.add_route(&ends(at_node(&a, k1), at_node(&a, ne)), &[9600.0, 0.0, 0.0, 0.0, 9000.0, -500.0, 0.0, 0.0], 1, false),
                    0,
                    "{}",
                    a.issues()
                );
                a.unchecked(|a| {
                    for e in e_start..a.w.net.edge_count() as u32 {
                        if a.w.net.edge_ok(e) {
                            let mut d = a.w.net.edge_data(e).unwrap();
                            d.tracks = crate::track::tracks::Tracks::single(1, Default::default());
                            // T-6583: The return fixture replaces the tracks with a single.
                            a.w.apply(Op::Edge { id: e, data: Some(d) }).unwrap();
                        }
                    }
                });
                station(&mut a, k1);
                Some(k1)
            } else {
                None
            };

            let l = line(&mut a, &[nw, ne]);
            if exact {
                assert_eq!(a.set_line_exact(l, true), 0, "{}", a.issues());
            }

            // Determine M's return-direction arrival side (heading E -> Y -> M -> X -> W).
            let ret_path = a.w.net.fixture_path(&[ne, nm, nw]).unwrap();
            let ret_entry = *ret_path.iter().find(|&&p| a.w.net.path_nodes(p).1 == nm).unwrap();
            let ret_side = a.w.net.arrive_side(ret_entry).unwrap();

            assert_eq!(
                a.platform_stop(l, nm, ret_side as u32, 255),
                0,
                "with_loop={with_loop} exact={exact}: clicking interior return-side platform must succeed: {}",
                a.issues()
            );
            assert!(ones_at(&a.w.net, l).contains(&(nm, ret_side)), "with_loop={with_loop} exact={exact}: ones keeps return side");

            // Run 0 must stay on the straight bypass (never detouring around the loop to reach M from the return side).
            let fwd = a.w.net.line_path(l);
            assert!(
                !fwd.iter().any(|&p| a.w.net.path_nodes(p).1 == nm),
                "with_loop={with_loop} exact={exact}: outbound run must not detour through return-only interior stop M"
            );
            if let Some(k) = nk {
                let k_visits = fwd.iter().filter(|&&p| a.w.net.path_nodes(p).1 == k).count();
                assert_eq!(k_visits, 0, "exact={exact}: outbound run must not loop through Kaubamaja");
            }

            // Run 1 must serve M on the clicked return side.
            let (_, back) = a.w.net.back_run(l).expect("return run");
            assert!(
                a.w.net.path_serves(&back, nm, &[(nm, ret_side)]),
                "with_loop={with_loop} exact={exact}: return run must serve M on clicked side {ret_side}"
            );
        }
    }
}

/// T-5280: on a long 20-stop 4-track line, fast prefix/suffix `stop_tiers` and memoized `platform_reach`
/// match the uncached scan and actual `platform_stop` clicks in both Pick platforms and Exact stops mode.
#[test]
fn t5280_long_line_stop_tiers_and_platform_reach_match() {
    use crate::track::net::{Join, Tracks};
    use crate::track::tracks::TrackRec;
    let mut a = api();
    let mut prev = None;
    let mut stations = vec![];
    for seg in 0..11 {
        let x0 = seg as f64 * 2000.0;
        let x1 = x0 + 2000.0;
        let start = match prev {
            None => free(x0, 0.0),
            Some(n) => at_node(&a, n),
        };
        assert_eq!(a.add_route(&ends(start, free(x1, 0.0)), &[], 4, false), 0, "{}", a.issues());
        let n0 = prev.unwrap_or_else(|| node_near(&a, x0, 0.0));
        let n1 = node_near(&a, x1, 0.0);
        let e = piece(&a, n0, n1);
        let mut d = a.w.net.edge_data(e).unwrap();
        d.tracks = Tracks::from_recs((0..4).map(|key| TrackRec { key, way: 3, partner: None, join: [Join::Auto; 2], end: [0; 2], planned: false, held: false, set: true, opened: 0, off: None }).collect());
        // T-6583: The stop fixture replaces the four track records.
        assert_eq!(a.run(Op::Edge { id: e, data: Some(d) }), 0, "{}", a.issues());
        stations.push(anchor_on_every_track(&mut a, e, 600.0));
        stations.push(anchor_on_every_track(&mut a, e, 1400.0));
        prev = Some(n1);
    }
    // 20 stops: stations[0..18] + stations[19], leaving stations[18] (interior skip) and stations[20..22] (past end) unvisited
    let mut stops = stations[..18].to_vec();
    stops.push(stations[19]);
    let l = line(&mut a, &stops);
    for exact in [false, true] {
        if exact {
            assert_eq!(a.set_line_exact(l, true), 0, "{}", a.issues());
        }
        for st in [stations[18], stations[20]] {
            let on: Vec<(u8, u8)> = a.line_platforms(l).chunks_exact(7).filter(|c| c[0] as u32 == st && c[3] == 1.0).map(|c| (c[1] as u8, c[4] as u8)).collect();
            let rows: Vec<_> = reach_rows(&mut a, l, st).into_iter().filter(|r| !on.contains(&(r.0, r.1))).collect();
            assert!(!rows.is_empty(), "exact={exact} rows at {st}");
            for row in rows {
                assert_click_meets(&mut a, l, st, row);
            }
        }
    }
}

/// T-6144 (R67): on Anita's Tallinn Line 51 quad loop (`trainsworld-helsinki-day-108.save`), clicking a platform
/// the route already passes that way without stopping adds a stop at that pass instead of moving an existing stop,
/// keeps every earlier stop and the route unchanged, and `platform_reach` reports Ok (1) and Move 0.
/// `T6144_SAVE` names the save (default: `artifacts/trainworld/scratch/t6144/fetched/trainsworld-helsinki-day-108.save`).
/// `python trainworld/tools/agent_cargo.py test t6144_her_quad_loop_adds_a_stop_per_passed_platform -- --ignored --nocapture`
#[test]
#[ignore]
fn t6144_her_quad_loop_adds_a_stop_per_passed_platform() {
    use crate::track::runs::{stand_at, RunStop};
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/..");
    let path = std::env::var("T6144_SAVE").unwrap_or_else(|_| format!("{root}/../../../artifacts/trainworld/scratch/t6144/fetched/trainsworld-helsinki-day-108.save"));
    let mut a = crate::track::wasm::mend::mend_tests::load_real(&path).unwrap_or_else(|| panic!("T6144: no save at {path}"));
    let l = a
        .rail_lines()
        .find(|&l| a.w.net.line_name[l as usize].contains("51"))
        .expect("T6144: Line 51 not found in save");
    let d = a.w.net.line_data(l).expect("T6144: line_data");
    eprintln!("T6144: line {l} name={:?} exact={} one_way={} path_len={} back_len={:?}", a.w.net.line_name[l as usize], d.exact, d.one_way, d.path.len(), a.w.net.back_path(l).map(|b| b.len()));
    for r in 0..2 {
        eprintln!("  run[{r}] ({} stops):", d.runs[r].len());
        for (i, s) in d.runs[r].iter().enumerate() {
            eprintln!("    [{i}] node={} ({:?}) side={} place={:?} pin={:?}", s.node, a.w.net.station_name(s.node), s.side, s.place, s.pin);
        }
    }

    let passed_plats = |a: &TrackApi, st: u32| -> Vec<(u8, Option<u8>)> {
        let stand = RunStop::auto(st).stand();
        let mut out = vec![];
        let back = a.w.net.back_path(l).unwrap_or_default();
        for &entry in a.w.net.line_path(l).iter().chain(&back) {
            if let Some((_, side, place)) = stand_at(&a.w.net, &stand, entry) {
                if !out.contains(&(side, place)) {
                    out.push((side, place));
                }
            }
        }
        out
    };
    let stopped_plats = |a: &TrackApi, st: u32| -> Vec<(u8, Option<u8>)> {
        let mut out = vec![];
        for s in a.w.net.line_runs(l).iter().flatten() {
            if s.node == st && !out.contains(&(s.side, s.place)) {
                out.push((s.side, s.place));
            }
        }
        out
    };

    // Interior stations Line 51 stops at (excluding line ends, where opposite-side clicks move the terminus).
    let line_ends = [d.runs[0][0].node, d.runs[0].last().unwrap().node];
    let mut interior: Vec<u32> = vec![];
    for s in d.runs.iter().flatten() {
        if !line_ends.contains(&s.node) && !interior.contains(&s.node) {
            interior.push(s.node);
        }
    }
    eprintln!("T6144: interior stopped stations:");
    for &st in &interior {
        let passed = passed_plats(&a, st);
        let stopped = stopped_plats(&a, st);
        eprintln!("  station {st} ({:?}): passed={passed:?} stopped={stopped:?}", a.w.net.station_name(st));
    }

    let initial_runs = a.w.net.line_runs(l).clone();
    let mut targets: Vec<(u32, Vec<(u8, Option<u8>)>)> = vec![];
    for &st in &interior {
        let stopped = stopped_plats(&a, st);
        let unstopped: Vec<(u8, Option<u8>)> = passed_plats(&a, st).into_iter().filter(|p| !stopped.contains(p)).collect();
        if !unstopped.is_empty() {
            targets.push((st, unstopped));
        }
    }
    eprintln!("T6144: targets (unstopped passed platforms): {targets:?}");
    assert!(!targets.is_empty(), "T6144: save has no interior station passed on an unstopped platform");

    let mut clicks = 0usize;
    for &(st, ref unstopped) in &targets {
        for &(side, place) in unstopped {
            let place_u32 = place.map_or(255u32, |p| p as u32);
            let reach = a
                .platform_reach(l, st)
                .chunks_exact(REACH_STRIDE)
                .find(|c| c[0] as u8 == side && c[1] as u32 == place_u32)
                .map(|c| (c[2] as u8, c[5] as u8));
            assert_eq!(reach, Some((1, 0)), "st={st} side={side} place={place:?}: reach must say Ok and not Move");
            let before_runs = a.w.net.line_runs(l).clone();
            let before_path = a.w.net.line_path(l).to_vec();
            let before_back = a.w.net.back_path(l);
            assert_eq!(a.platform_stop(l, st, side as u32, place_u32), 0, "st={st} side={side} place={place:?}: {}", a.issue_text());
            clicks += 1;
            let after_runs = a.w.net.line_runs(l).clone();
            assert_eq!(a.w.net.line_path(l), before_path.as_slice(), "st={st} side={side} place={place:?}: line_path unchanged");
            assert_eq!(a.w.net.back_path(l), before_back, "st={st} side={side} place={place:?}: back_path unchanged");
            let mut gained = 0usize;
            for r in 0..2 {
                let b: Vec<_> = before_runs[r].iter().map(|s| s.plat_key()).collect();
                let f: Vec<_> = after_runs[r].iter().map(|s| s.plat_key()).collect();
                if f.len() == b.len() {
                    assert_eq!(f, b, "run {r} unchanged");
                } else {
                    assert_eq!(f.len(), b.len() + 1, "run {r} gained more than one stop");
                    let mut removed = false;
                    let mut stripped = Vec::with_capacity(b.len());
                    let mut bi = 0;
                    for &k in &f {
                        if !removed && bi < b.len() && k != b[bi] && k == (st, side, place) {
                            removed = true;
                        } else if !removed && bi == b.len() && k == (st, side, place) {
                            removed = true;
                        } else {
                            stripped.push(k);
                            bi += 1;
                        }
                    }
                    assert!(removed, "run {r} did not gain stop ({st}, {side}, {place:?}): before={b:?} after={f:?}");
                    assert_eq!(stripped, b, "run {r} earlier stops kept in order");
                    gained += 1;
                }
            }
            assert_eq!(gained, 1, "exactly one run gained a stop");
        }
    }
    for &(st, _) in &targets {
        let passed = passed_plats(&a, st);
        let stopped = stopped_plats(&a, st);
        for p in &passed {
            assert!(stopped.contains(p), "station {st} missing stop on passed platform {p:?}");
        }
        assert_eq!(stopped.len(), passed.len(), "station {st} stops at every distinct passed platform: stopped={stopped:?} passed={passed:?}");
    }
    for _ in 0..clicks {
        assert_eq!(a.undo(), 0, "undo click");
    }
    assert_eq!(a.w.net.line_runs(l), &initial_runs, "undo restores initial runs");
}

/// T-6205: a one-way loop opened by taking stops off keeps `one_way = true` (documented rule), and when reduced to
/// 1 stop and clicked at a second station, pairs both runs `[A, B]` / `[B, A]` and lists both runs in `line_visits`.
#[test]
fn t6205_reopened_one_way_loop_pairs_second_stop_both_ways() {
    let (s, b) = super::turn_tests::teardrop();
    let (mut a, a0, m, k) = (s.a, s.first, s.mid, s.k);
    a.set_auto_crossovers(true);
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &[a0, b, m, k, a0], 6, 4, 2, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
    if a.blueprint_cost() > 0.0 {
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
    }
    assert_eq!(a.set_line_one_way(l, true), 0, "{}", a.issues());
    assert_eq!(a.set_line_exact(l, true), 0, "{}", a.issues());
    // Take stops off until only `a0` remains: open 1-stop line still carrying `one_way = true`.
    for st in [k, m, b] {
        assert_eq!(a.toggle_stop(l, st), 0, "remove {st}: {}", a.issues());
    }
    let d = a.w.net.line_data(l).expect("line_data");
    assert!(d.one_way, "premise: one_way flag carries over opening");
    assert_eq!(d.runs[0].len(), 1, "premise: 1 stop in run 0");
    assert!(d.runs[1].is_empty(), "premise: run 1 empty");

    // Click a platform at `b`: must pair both runs `[a0, b]` and `[b, a0]` despite leftover `one_way`.
    let (side, place) = a
        .line_platforms(l)
        .chunks_exact(7)
        .find(|c| c[0] as u32 == b)
        .map(|c| (c[1] as u32, c[4] as u32))
        .expect("platform row at B");
    assert_eq!(a.platform_stop(l, b, side, place), 0, "click B: {}", a.issues());
    let d2 = a.w.net.line_data(l).expect("line_data after click");
    let r0: Vec<u32> = d2.runs[0].iter().map(|s| s.node).collect();
    let r1: Vec<u32> = d2.runs[1].iter().map(|s| s.node).collect();
    assert!(
        (r0 == vec![a0, b] && r1 == vec![b, a0]) || (r0 == vec![b, a0] && r1 == vec![a0, b]),
        "expected paired runs [a0, b]/[b, a0], got r0={r0:?} r1={r1:?}"
    );
    let visits: Vec<(u8, u32)> = a.line_visits(l).chunks_exact(7).map(|c| (c[0] as u8, c[2] as u32)).collect();
    assert_eq!(visits.len(), r0.len() + r1.len(), "line_visits emits every made stop");
    assert!(visits.iter().any(|&(r, _)| r == 1), "line_visits includes run 1");
}

/// T-6205: on Anita's Helsinki day-113 save, line 39 is a reopened one-way loop whose `one_way` flag stayed true.
/// `line_visits` must emit run-1 stops at 805 and 806 and one row per `made` stop, and line 39 must load unbroken
/// with its stored return intact and `stops` matching `sync_stops` of its runs.
/// `python trainworld/tools/agent_cargo.py test t6205_her_reopened_one_way_loop_lists_way_back_stops -- --ignored --nocapture`
#[test]
#[ignore]
fn t6205_her_reopened_one_way_loop_lists_way_back_stops() {
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/..");
    let path = std::env::var("T6205_SAVE")
        .unwrap_or_else(|_| format!("{root}/../../../artifacts/trainworld/scratch/exactstops/fetched/trainsworld-helsinki-day-113.save"));
    let a = crate::track::wasm::mend::mend_tests::load_real(&path).unwrap_or_else(|| panic!("T6205: no save at {path}"));
    let l = 39u32;
    let d = a.w.net.line_data(l).expect("T6205: line 39 missing");
    assert!(d.one_way, "premise: line 39 carries leftover one_way flag");
    assert!(!crate::track::runs::exact_closed(&d.runs[0]), "premise: line 39 is open");
    assert!(!a.line_broken(l), "line 39 must not be broken after load");
    assert!(a.w.net.line_back[l as usize].is_some(), "line 39 must keep its stored return after load");
    let mut synced = d.clone();
    synced.sync_stops(&a.w.net);
    assert_eq!(d.stops, synced.stops, "line 39 loaded stops must match sync_stops(runs)");
    let [m0, m1] = crate::track::net::made(&d);
    let visits: Vec<(u8, u32)> = a.line_visits(l).chunks_exact(7).map(|c| (c[0] as u8, c[2] as u32)).collect();
    assert_eq!(visits.len(), m0.len() + m1.len(), "line_visits must emit one row per made stop");
    assert!(visits.contains(&(1, 805)), "run 1 must list 805: visits={visits:?}");
    assert!(visits.contains(&(1, 806)), "run 1 must list 806: visits={visits:?}");
}

/// T-6205 (I-N, sim side): on real saves (Helsinki day-113 and NYC), for every exact rail line:
/// 1) every lit row of `line_platforms` is matched (`runs::matches_plat`) by some `line_visits` row;
/// 2) every `made` stop is a `line_visits` row;
/// 3) no two-way closed loop has an empty stored run 1 (path E).
/// `python trainworld/tools/agent_cargo.py test t6205_real_saves_invariant_every_lit_platform_has_visit -- --ignored --nocapture`
#[test]
#[ignore]
fn t6205_real_saves_invariant_every_lit_platform_has_visit() {
    use crate::track::runs::{exact_closed, matches_plat, Pin, RunStop};
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/..");
    let helsinki = std::env::var("T6205_SAVE")
        .unwrap_or_else(|_| format!("{root}/../../../artifacts/trainworld/scratch/exactstops/fetched/trainsworld-helsinki-day-113.save"));
    let nyc = format!("{root}/T-007-real-nyc.save");
    for (label, path) in [("Helsinki-113", helsinki), ("NYC", nyc)] {
        let a = crate::track::wasm::mend::mend_tests::load_real(&path).unwrap_or_else(|| panic!("T6205: no save at {path}"));
        let mut checked = 0usize;
        let mut path_e: Vec<u32> = vec![];
        for l in a.rail_lines() {
            let Some(d) = a.w.net.line_data(l).filter(|d| d.exact) else { continue };
            checked += 1;
            if exact_closed(&d.runs[0]) && !crate::track::net::line_runs_once(&d) && d.runs[1].is_empty() {
                path_e.push(l);
            }
            let [m0, m1] = crate::track::net::made(&d);
            let visits_raw = a.line_visits(l);
            let visits: Vec<(u8, RunStop)> = visits_raw
                .chunks_exact(7)
                .map(|c| {
                    let place = if c[5] >= 255.0 { None } else { Some(c[5] as u8) };
                    let pin = if c[6] > 0.5 { Pin::Pinned } else { Pin::Auto };
                    (c[0] as u8, RunStop { node: c[2] as u32, side: c[4] as u8, place, pin, one: false, serves: c[2] as u32 })
                })
                .collect();
            let made_count = m0.len() + m1.len();
            assert_eq!(visits.len(), made_count, "{label} line {l}: line_visits len {} != made len {made_count}", visits.len());
            for (r, slice) in [(0u8, m0), (1u8, m1)] {
                let got: Vec<(u32, u8, Option<u8>)> = visits.iter().filter(|(vr, _)| *vr == r).map(|(_, s)| (s.node, s.side, s.place)).collect();
                let want: Vec<(u32, u8, Option<u8>)> = slice.iter().map(|s| (s.node, s.side, s.place)).collect();
                assert_eq!(got, want, "{label} line {l} run {r}: visits differ from made");
            }
            let mut first_place: std::collections::HashMap<(u32, u8), Option<u8>> = std::collections::HashMap::new();
            for c in a.line_platforms(l).chunks_exact(7) {
                let (st, side, on, place) = (c[0] as u32, c[1] as u8, c[3] == 1.0, c[4] as u32);
                let fp = *first_place.entry((st, side)).or_insert_with(|| (place < 255).then_some(place as u8));
                if !on {
                    continue;
                }
                assert!(
                    visits.iter().any(|(_, vs)| matches_plat(&a.w.net, vs, st, side, place, fp)),
                    "{label} line {l}: lit platform (st={st}, side={side}, place={place}) has no matching visit"
                );
            }
        }
        eprintln!("T6205 {label}: checked {checked} exact rail lines, path_e={path_e:?}");
        assert!(path_e.is_empty(), "{label}: two-way closed loop(s) with empty stored run 1 (path E): {path_e:?}");
    }
}

/// T-6207 (I-L, sim side): on her Helsinki day-113 save, line 45's ring start circle (863, side 0, place 1) is paired
/// with run 0's closing copy `(0, last)` by `line_platform_visits`, and across every exact line each lit platform row
/// has at least one pair while every pair names a lit row and a non-leave-copy `made` stop.
/// `python trainworld/tools/agent_cargo.py test t6207_her_ring_start_circle_has_its_number -- --ignored --nocapture`
#[test]
#[ignore]
fn t6207_her_ring_start_circle_has_its_number() {
    use crate::track::runs::exact_closed;
    use crate::track::wasm::platforms::PLAT_VISIT_STRIDE;
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/..");
    let helsinki = std::env::var("T6205_SAVE")
        .unwrap_or_else(|_| format!("{root}/../../../artifacts/trainworld/scratch/exactstops/fetched/trainsworld-helsinki-day-113.save"));
    let a = crate::track::wasm::mend::mend_tests::load_real(&helsinki).unwrap_or_else(|| panic!("T6207: no save at {helsinki}"));

    // Premise asserts on line 45 (path D: departing copy is on side 1 place 0, skipped by `lights`, while closing copy lights 863/0/1).
    let d45 = a.w.net.line_data(45).expect("line 45 exists");
    assert!(d45.exact, "line 45 is exact");
    let made45 = crate::track::net::made(&d45);
    assert!(exact_closed(made45[0]), "line 45 run 0 is closed");
    let last = made45[0].len() - 1;
    assert_eq!((made45[0][0].node, made45[0][0].side, made45[0][0].place), (863, 1, Some(0)), "line 45 departing copy");
    assert_eq!((made45[0][last].node, made45[0][last].side, made45[0][last].place), (863, 0, Some(1)), "line 45 closing copy");

    let pairs45_raw = a.line_platform_visits(45);
    let pairs45: Vec<(u32, u8, u32, usize, usize)> = pairs45_raw
        .chunks_exact(PLAT_VISIT_STRIDE)
        .map(|c| (c[0] as u32, c[1] as u8, c[2] as u32, c[3] as usize, c[4] as usize))
        .collect();
    assert!(pairs45.contains(&(863, 0, 1, 0, last)), "line 45 pairs must include (863, 0, 1, 0, {last}): got {pairs45:?}");

    let visits45 = a.line_visits(45);
    eprintln!("T6207 line 45 visits (len {}): {:?}", visits45.len(), visits45);
    eprintln!("T6207 line 45 pairs (len {}): {:?}", pairs45_raw.len(), pairs45_raw);

    let mut checked = 0usize;
    for l in a.rail_lines() {
        let Some(d) = a.w.net.line_data(l).filter(|d| d.exact) else { continue };
        checked += 1;
        let made = crate::track::net::made(&d);
        let balloon = d.balloon();
        let lit: std::collections::HashSet<(u32, u8, u32)> = a
            .line_platforms(l)
            .chunks_exact(7)
            .filter(|c| c[3] == 1.0)
            .map(|c| (c[0] as u32, c[1] as u8, c[4] as u32))
            .collect();
        let pairs_raw = a.line_platform_visits(l);
        assert_eq!(pairs_raw.len() % PLAT_VISIT_STRIDE, 0, "line {l}: stride mismatch");
        let mut paired: std::collections::HashSet<(u32, u8, u32)> = Default::default();
        for c in pairs_raw.chunks_exact(PLAT_VISIT_STRIDE) {
            let key = (c[0] as u32, c[1] as u8, c[2] as u32);
            let (r, i) = (c[3] as usize, c[4] as usize);
            assert!(lit.contains(&key), "line {l}: pair {key:?} not in lit line_platforms");
            assert!(r < 2 && i < made[r].len(), "line {l}: pair ({r}, {i}) out of made bounds");
            let is_leave = i == 0 && !balloon && exact_closed(made[r]);
            assert!(!is_leave, "line {l}: pair ({r}, {i}) is a leave copy");
            paired.insert(key);
        }
        assert_eq!(paired, lit, "line {l}: lit platforms without pairs or vice versa");
    }
    eprintln!("T6207 Helsinki-113: checked {checked} exact rail lines");
}

use super::*;
use crate::track::compile::{WAY_AB, WAY_BA};
use crate::track::net::PlatformAt;
use crate::track::wasm::test_util::{api_rich_side as api, ends, free, mid_of, node_near, tool_station};

#[test]
fn t6491_added_tracks_join_free_tracks_they_line_up_with() {
    use super::offset_tests::{assert_rails_kept, snapshot_rails};
    for rh in [true, false] {
        for station in [false, true] {
            let Scene { mut a, nodes: [w, x, _, y, _], xm, my, .. } =
                test_util::scenes::chain_with_tracks(api(rh), [4, 2, 2, 4], None);
            let wx = piece(&a, w, x, 4);
            if station {
                let sx = 2500.0;
                assert_eq!(a.add_station_as(3, xm, sx, 0.0, 200, "Near X".into(), super::stations::TEMPLATE_ISLAND, 2, sx, 0.0), 0, "{}", a.issues());
            }
            for slot in [0, 3] {
                assert!(!a.w.net.has_track_partner(wx, 1, slot));
            }
            let fan = a.w.net.conns_at(y).to_vec();
            for (side, slot) in [(1, 0), (-1, 3)] {
                let rails = snapshot_rails(&a.w.net, 1.0);
                let old = a.w.net.conns_at(x).to_vec();
                let way = a.w.net.slot_way(wx, slot);
                let before = a.blueprint_cost();
                let price = a.preview_add_track(&[xm], side);
                assert_eq!(a.add_track(&[xm], side), 0, "{}", a.issues());
                assert!((a.blueprint_cost() - before - price[0]).abs() < 1e-6);
                let net = &a.w.net;
                assert_rails_kept("Add a track", net, &rails, 1.0);
                assert_eq!(net.track_partner(xm, 0, slot), Some((wx, 1, slot)));
                assert_eq!(net.slot_way(xm, slot), way);
                assert_eq!(net.slot_way(my, slot), way);
                assert_eq!(net.edge_recs[my as usize].recs()[slot].join[1], Join::Loose);
                assert_eq!(net.conns_at(y), fan.as_slice());
                assert_eq!(net.conns_at(x).len(), old.len() + 1);
                assert!(old.iter().all(|pair| net.conns_at(x).contains(pair)));
            }
        }
    }
}

#[test]
fn t6491_an_added_track_never_merges() {
    use crate::track::loops::on_loop;
    let s = test_util::scenes::single_loop();
    let (mut a, e, station) = (s.a, s.loop_piece, s.loop_station);
    let pairs = |a: &TrackApi| [0, 1].map(|end| a.w.net.conns_at(a.w.net.end_node(e, end)).to_vec());
    let old = pairs(&a);
    let price = a.w.net.station_build_price(station);
    assert!(on_loop(&a.w.net, station, false));
    assert_eq!(a.add_track(&[e], 1), 0, "{}", a.issues());
    assert_eq!(a.w.net.edge_recs[e as usize].recs()[0].join, [Join::Loose; 2]);
    assert_eq!(pairs(&a), old);
    assert!(on_loop(&a.w.net, station, false));
    assert_eq!(a.w.net.station_build_price(station), price);
}

#[test]
fn t6491_added_tracks_join_each_other_in_any_order() {
    for rh in [true, false] {
        let Scene { mut a, nodes: [w, x, _, y, e], stations: [_, st_e], xm, my } =
            test_util::scenes::chain_with_tracks(api(rh), [4, 2, 2, 2], Some(400.0));
        let wx = piece(&a, w, x, 4);
        let ye = piece(&a, y, e, 2);
        // E's outward platform would put the added rail 6 m out of line at Y.
        assert_eq!(a.remove_station(st_e), 0, "{}", a.issues());
        // A track added first on Y-E must already run the quad's way. Later edits keep placed ways.
        let mut reversed = a.w.net.slot_ways(ye);
        reversed.reverse();
        assert_eq!(a.set_tracks_way(&[ye, ye], &[0, 1], &reversed), 0, "{}", a.issues());
        let before = a.save();
        let way = a.w.net.slot_way(wx, 3);
        let check = |a: &TrackApi| {
            let net = &a.w.net;
            assert_eq!(net.track_partner(xm, 0, 2), Some((wx, 1, 3)));
            assert_eq!(net.track_partner(my, 1, 2), Some((ye, 0, 2)));
            assert_eq!(net.edge_recs[ye as usize].recs()[2].join, [Join::Auto, Join::Loose]);
            for p in [xm, my, ye] {
                assert_eq!(net.slot_way(p, 2), way, "piece {p}");
            }
        };
        assert_eq!(a.add_track(&[ye], -1), 0, "{}", a.issues());
        assert_eq!(a.w.net.edge_recs[ye as usize].recs()[2].join[0], Join::Loose);
        assert_eq!(a.add_track(&[xm], -1), 0, "{}", a.issues());
        check(&a);
        assert_eq!(a.undo(), 0);
        assert_eq!(a.undo(), 0);
        assert_eq!(a.save(), before);
        assert_eq!(a.undo(), 0);
        assert_eq!(a.w.net.slot_way(ye, 1), way, "the combined pick must override the opposite-neighbour default");
        assert_eq!(a.add_track(&[ye, xm], -1), 0, "{}", a.issues());
        check(&a);
    }
}

fn piece(a: &TrackApi, m: u32, n: u32, tracks: u8) -> u32 {
    let net = &a.w.net;
    (0..net.edge_count() as u32).find(|&e| net.edge_ok(e) && net.edge_a[e as usize] == m && net.edge_b[e as usize] == n && net.edge_tracks[e as usize] == tracks).unwrap()
}
pub(super) use crate::track::wasm::test_util::scenes::Chain as Scene;

pub(super) fn scene(right_hand: bool) -> (Scene, u32) {
    let mut s = crate::track::wasm::test_util::scenes::chain(api(right_hand), Some(400.0));
    let m = s.nodes[2];
    let st_m = tool_station(&mut s.a, m, 200, "S");
    (s, st_m)
}

fn line(a: &mut TrackApi, stops: &[u32]) -> u32 {
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, stops, 4, 2, 0, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
    l
}

fn relay(a: &mut TrackApi, l: u32) {
    let stops = a.w.net.line_stops(l).to_vec();
    assert_eq!(a.set_line_with_trains(l, &stops, 4, 2, 0, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
}

fn relay_built(a: &mut TrackApi, l: u32) {
    assert!(a.w.svc.lines[l as usize].running && runs(a, l));
    relay(a, l);
    assert_eq!(a.construct_all(), 1);
    assert_eq!(a.issue_kinds(), "NothingToConstruct");
    assert!(a.w.svc.lines[l as usize].running && runs(a, l));
}

fn runs(a: &TrackApi, l: u32) -> bool {
    !a.w.net.line_broken[l as usize] && a.w.net.check_line(l).is_ok()
}

#[test]
fn t6612_add_track_beside_a_single_keeps_its_joins() {
    use super::offset_tests::{assert_rails_kept, snapshot_rails};

    for panel in [false, true] {
        let sc = test_util::scenes::single_off_double(None);
        let (mut a, e, j, l) = (sc.a, sc.single, sc.joint, sc.line);
        let label = if panel { "panel" } else { "Add a track" };
        let net = &a.w.net;
        let rails = snapshot_rails(net, 1.0);
        let path = net.line_path(l).to_vec();
        let old = net.node_ends(j).into_iter().find(|x| x.edge == e).unwrap().at.id;
        let key = net.edge_recs[e as usize].recs()[0].key;
        let pairs = net.conns_at(j).to_vec();
        assert_eq!(pairs.len(), 2);
        assert!(pairs.iter().all(|&(u, v)| u == old || v == old));

        let result = if panel { a.rebuild_pieces(&[e], &[], 99.0, 0, 2) } else { a.add_track(&[e], 0) };
        assert_eq!(result, 0, "{label}: {}", a.issues());
        let check = |a: &TrackApi| {
            let net = &a.w.net;
            let ends = net.node_ends(j);
            let slot = net.edge_recs[e as usize].slot_of(key).unwrap() as usize;
            assert!(ends.iter().any(|x| x.edge == e && x.slot == slot && x.at.id == old), "{label}");
            assert_eq!(net.slot_way(e, slot), WAY_AB | WAY_BA, "{label}");
            let new = ends.iter().find(|x| x.edge == e && x.at.id != old).unwrap().at.id;
            assert_ne!(new, 0, "{label}");
            assert_eq!(net.conns_at(j), pairs.as_slice(), "{label}");
            assert!(net.conns_at(j).iter().all(|&(u, v)| u != new && v != new), "{label}");
            assert!(net.off_track_pairs(j).is_empty(), "{label}");
            assert_rails_kept(label, net, &rails, 1.0);
            assert!(runs(a, l), "{label}");
            assert_eq!(net.line_path(l), path.as_slice(), "{label}");
        };
        check(&a);
        if !panel {
            assert_eq!(a.construct_all(), 0, "{}", a.issues());
            check(&a);
        }
    }
}

/// The keys of piece `e`'s tracks not among `old`, with their slots.
fn new_keys(a: &TrackApi, e: u32, old: &[u8]) -> Vec<(u8, usize)> {
    a.w.net.edge_recs[e as usize].recs().iter().enumerate().filter(|(_, r)| !old.contains(&r.key)).map(|(s, r)| (r.key, s)).collect()
}

/// The right side, asked for, puts the new track in the right slot; past the model's 16 tracks it is refused as not
/// fitting (T-4085: no limit of the game's own to name).
#[test]
fn t4024_side_and_refusals() {
    let (Scene { mut a, nodes, stations: [st_w, _], xm, my }, _) = scene(true);
    let [w, x, ..] = nodes;
    assert_eq!(a.add_track(&[xm], -1), 0, "{}", a.issue_kinds());
    assert_eq!(new_keys(&a, xm, &[0, 1]), vec![(2, 2)], "on the right: the last slot");
    assert_eq!(new_keys(&a, my, &[0, 1]), vec![(2, 2)]);
    for n in 3..crate::track::tracks::MAX_TRACKS {
        // Alternate sides to keep the original pair in the middle.
        let side = if n % 2 == 1 { 1 } else { -1 };
        assert_eq!(a.add_track(&[xm], side), 0, "adding to {n}: {}", a.issues());
    }
    assert_ne!(a.add_track(&[xm], 0), 0);
    assert_eq!(a.issue_kinds(), "AddTrack:NoFit");
    let p = a.preview_add_track(&[xm], 0);
    assert_eq!(p[0], -1.0);
    // a pick of a segment that cannot and one that can (W - X, its terminus station pinned): one done of two, the
    // reason kept
    let wx = piece(&a, w, x, 2);
    let p = a.preview_add_track(&[wx], 0);
    assert_eq!(p[0] > 0.0, true, "{p:?} {} {:?}", a.issue_kinds(), a.w.net.station_data(st_w).map(|s| s.at));
    assert_eq!(p.len(), 3, "{p:?}");
    let before = a.blueprint_cost();
    let _ = crate::track::scans::take_steps();
    let p = a.preview_add_track(&[xm, wx], 0);
    let (trials, _) = trial_stats();
    assert_eq!(&p[1..3], &[1.0, 2.0], "{p:?} {}", a.issue_kinds());
    let xm_pieces: Vec<f64> = a.w.net.track_segment(xm).0.into_iter().map(|(e, _)| e as f64).collect();
    assert_eq!(&p[3..], &xm_pieces[..], "{p:?}");
    assert_eq!(a.issue_kinds(), "AddTrack:NoFit");
    assert_eq!(trials, 1);
    assert_eq!(a.add_track(&[xm, wx], 0), 0, "{}", a.issue_kinds());
    assert!((a.blueprint_cost() - before - p[0]).abs() < 1e-6);
    assert_eq!(a.w.net.edge_recs[wx as usize].n(), 3);
    assert!(a.w.net.by_track(st_w));
    t7157_a_bent_stretch_keeps_its_side();
    t7157_same_side_branches_do_not_carry_side();
}

#[test]
fn t4520_built_single_keeps_running_until_construct() {
    for rh in [true, false] {
        let mut a = api(rh);
        assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(6000.0, 0.0)), &[], 1, false), 0, "{}", a.issues());
        let (w, e) = (node_near(&a, 0.0, 0.0), node_near(&a, 6000.0, 0.0));
        let mut stops = vec![];
        for n in [w, e] {
            let (px, py) = (a.w.net.node_x[n as usize], a.w.net.node_y[n as usize]);
            a.set_station_one(&[px, py]);
            stops.push(tool_station(&mut a, n, 200, "S"));
            a.set_station_one(&[]);
        }
        let l = line(&mut a, &stops);
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        assert!(a.w.svc.lines[l as usize].running);
        let p = (0..a.w.net.edge_count() as u32).find(|&x| a.w.net.edge_ok(x)).unwrap();
        let (cash, built, bytes0) = (a.cash(), a.costs()[1], a.save());
        let (path, back) = (a.w.net.line_path(l).to_vec(), a.w.net.back_path(l));
        let price = a.preview_add_track(&[p], 0)[0];
        assert_eq!(a.add_track(&[p], 0), 0, "{}", a.issue_kinds());
        assert_eq!(a.cash(), cash, "nothing paid, the stations' price included");
        assert!((a.costs()[1] - built).abs() < 1e-6);
        assert!((a.blueprint_cost() - price).abs() < 1e-6, "{} of {price}", a.blueprint_cost());
        let t = a.w.net.edge_recs[p as usize].clone();
        let old = t.slot_of(0).unwrap() as usize;
        assert!(!t.holds(old) && t.recs()[1 - old].planned, "{t:?}");
        assert_eq!(a.w.net.slot_ways(p)[old], WAY_AB | WAY_BA, "the old track runs both ways");
        assert_eq!(a.w.net.line_path(l), &path[..], "the line keeps its path");
        assert_eq!(a.w.net.back_path(l), back, "and its return");
        assert!(a.w.svc.lines[l as usize].running && runs(&a, l), "the line keeps running (rh {rh})");

        let bytes = a.save();
        let mut b = api(rh);
        assert!(b.load(&bytes));
        assert!(!b.w.net.edge_recs[p as usize].holds(old));
        assert_eq!(b.w.net.slot_way(p, old), WAY_AB | WAY_BA);
        assert_eq!(b.save(), bytes);
        assert!(b.w.svc.lines[l as usize].running);

        // one undo, then Construct all
        assert_eq!(a.undo(), 0, "{}", a.issues());
        assert_eq!(a.save(), bytes0);
        assert_eq!(a.add_track(&[p], 0), 0, "{}", a.issue_kinds());
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        assert!((cash - a.cash() - price).abs() < 1e-6, "paid {} of {price}", cash - a.cash());
        let t = &a.w.net.edge_recs[p as usize];
        assert!(!t.any_held() && !t.any_planned());
        let ways = a.w.net.slot_ways(p);
        assert_eq!(ways[old], WAY_AB | WAY_BA);
        assert_eq!(ways[1 - old], crate::track::compile::default_way(2, 1 - old, rh));
        assert_eq!(a.w.net.line_path(l), &path[..]);
        assert_eq!(a.w.net.back_path(l), back);
        relay_built(&mut a, l);
    }
}

/// Built two-way single track from W to E with the one-track anchor M at 3000 m on it (Single platform, so no loop),
/// stations at both ends, and a line over all three: the piece and M, and the line.
fn anchor_on_built_single() -> (TrackApi, u32, u32, u32) {
    let mut a = api(true);
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(6000.0, 0.0)), &[], 1, false), 0, "{}", a.issues());
    let mut stops = vec![];
    for x in [0.0, 6000.0] {
        let n = node_near(&a, x, 0.0);
        let (px, py) = (a.w.net.node_x[n as usize], a.w.net.node_y[n as usize]);
        a.set_station_one(&[px, py]);
        let st = tool_station(&mut a, n, 200, "S");
        a.set_station_one(&[]);
        stops.push(st);
    }
    let p = (0..a.w.net.edge_count() as u32).find(|&x| a.w.net.edge_ok(x)).unwrap();
    a.set_station_one(&[3000.0, -10.0]);
    assert_eq!(a.add_station(2, p, 3000.0, 0.0, 200, "M".into()), 0, "{}", a.issues());
    a.set_station_one(&[]);
    let m = a.last_stations()[0];
    stops.insert(1, m);
    let l = line(&mut a, &stops);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert!(a.w.svc.lines[l as usize].running && runs(&a, l));
    (a, p, m, l)
}

fn platform_keys(a: &TrackApi, m: u32) -> Vec<u8> {
    a.w.net.station_data(m).unwrap().at.all().map(|&PlatformAt::On { key, .. }| key).collect()
}

/// T-4628, T-5041: a one-track anchor on built single track keeps its platform on its original track through Add a track
/// and Construct, whichever side the new track went.
#[test]
fn t4628_a_one_track_anchor_takes_the_track_of_its_way_at_construct() {
    for side in [1, -1] {
        let (mut a, p, m, l) = anchor_on_built_single();
        assert_eq!(platform_keys(&a, m), vec![0]);
        assert_eq!(a.add_track(&[p], side), 0, "side {side}: {}", a.issue_kinds());
        assert_eq!(a.construct_all(), 0, "side {side}: {}", a.issue_kinds());
        let keys = platform_keys(&a, m);
        assert_eq!(keys, vec![0], "side {side}: platform stays on its original track");
        let slot = a.w.net.edge_recs[p as usize].slot_of(keys[0]).unwrap() as usize;
        assert_eq!(a.w.net.slot_way(p, slot), WAY_AB | WAY_BA, "side {side}");
        relay_built(&mut a, l);
    }
}

/// T-4444: the capacity an update for the records an edit touched gives (`Capacity::update`, finding what to drop by the
/// sections' pieces) is the whole build's on a piece of 4 tracks, whose track ids come from a block past the double's:
/// the line W - M - E running over it with its rates moved, the station M between two such pieces touched, then
/// everything its runs pass.
#[test]
fn t4444_capacity_update_is_whole_on_four_tracks() {
    let (Scene { mut a, stations: [st_w, st_e], xm, my, .. }, st_m) = scene(true);
    let l = line(&mut a, &[st_w, st_m, st_e]);
    assert_eq!(a.add_track(&[xm], 0), 0, "{}", a.issue_kinds());
    assert_eq!(a.add_track(&[my], 0), 0, "{}", a.issue_kinds());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert_eq!(a.w.net.edge_tracks[xm as usize], 4);
    assert!(a.w.svc.lines[l as usize].running);
    assert!(a.w.net.piece_tracks(xm).all(|t| t.0 / 2 != xm), "no track of the piece keyed as edge * 2 + dir");
    crate::track::capacity::update_is_whole(&mut a.w, &[l], Some((&[xm], &[st_m])));
    crate::track::capacity::update_is_whole(&mut a.w, &[l], None);
}

pub(super) fn base_cm(a: &TrackApi, e: u32) -> Vec<i16> {
    let recs = &a.w.net.edge_recs[e as usize];
    (0..recs.n() as usize).map(|s| (recs.slot_off_m(s) * 100.0).round() as i16).collect()
}

pub(super) fn drawn_cm(a: &TrackApi, e: u32, mid: f64) -> Vec<i16> {
    a.w.net.edge_recs[e as usize].recs().iter()
        .map(|r| (a.w.net.track_off_at(e, r.key, mid) * 100.0).round() as i16).collect()
}

/// T-5591, T-5600: a point added on the piece whose end at M is M's lowest renames that end, which leaves M's axis as
/// it was (it is from where M's ends run). M, on its home piece (T-5861), keeps each platform beside the track it was on, and the line through M keeps standing at its stops (I2). Undoes to the bit.
#[test]
fn t5591_split_turning_station_round_keeps_its_platforms() {
    let Scene { mut a, nodes, stations: [st_w, st_e], xm, my } = test_util::scenes::chain(api(true), Some(400.0));
    let [_, _, m, _, _] = nodes;
    let st = StationData { platform: 200, name: "S".into(), named: false, built: false, off: false, upgrades: 0, berth: None, day: 0, one: 0, fare: 0, own: String::new(), road: None, at: Default::default(), id: None };
    crate::track::tests::set_old_station(&mut a.w, m, st);
    a.w.reload();
    let l = line(&mut a, &[st_w, m, st_e]);
    assert_eq!(a.add_track(&[xm], 0), 0, "{}", a.issue_kinds());
    let net = &a.w.net;
    assert!(net.by_track(m) && net.home_end(m).is_some(), "M on its home piece");
    let side = |c: u32, p: &crate::track::net::Ports| p.side[p.ends().iter().position(|&x| x == c).unwrap()];
    let my_side = side(my << 1, &net.node_ports[m as usize]);
    // the keys on M - Y (not cut) of the tracks M's platforms are beside
    let keys = |a: &TrackApi| {
        let net = &a.w.net;
        let mut k: Vec<u8> = net.node_platforms(m).filter_map(|x| net.slot_on(m, my, x.1.at()?)).map(|s| net.edge_recs[my as usize].recs()[s as usize].key).collect();
        k.sort_unstable();
        k
    };
    let before = keys(&a);
    assert!(before.len() >= 2, "{before:?}");
    let start = a.save();
    let (px, py) = mid_of(&a, xm);
    assert_eq!(a.add_point(xm, px, py), 0, "{}", a.issues());
    assert_eq!(side(my << 1, &a.w.net.node_ports[m as usize]), my_side, "cutting X - M, M's lowest end, does not turn M round (T-5600)");
    assert_eq!(keys(&a), before, "M's platforms stay beside their tracks");
    assert!(a.w.net.line_breaks(l).is_empty(), "{:?}", a.w.net.line_breaks(l));
    assert!(runs(&a, l));
    assert_eq!(a.undo(), 0, "{}", a.issues());
    assert_eq!(a.save(), start, "undone to the bit");
}

fn trial_stats() -> (u64, f64) {
    crate::track::scans::take_steps()
        .into_iter()
        .find(|s| s.name == "tw.trial")
        .map_or((0, 0.0), |s| (s.calls, s.ms))
}

fn t7157_a_bent_stretch_keeps_its_side() {
    use crate::track::wasm::test_util::{at_node, scenes::piece_between};
    let mut a = api(true);
    // U-shaped stretch: south arm east, curved bend drawn reversed (b1 -> b0) so the walk exercises end_i == end_j flips,
    // north arm west, with spurs at both bend nodes so each is its own segment.
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(2000.0, 0.0)), &[], 1, false), 0, "{}", a.issues());
    let (a0, b0) = (node_near(&a, 0.0, 0.0), node_near(&a, 2000.0, 0.0));
    assert_eq!(a.add_route(&ends(free(2000.0, 1200.0), free(0.0, 1200.0)), &[], 1, false), 0, "{}", a.issues());
    let (b1, a2) = (node_near(&a, 2000.0, 1200.0), node_near(&a, 0.0, 1200.0));
    assert_eq!(a.add_route(&ends(at_node(&a, b1), at_node(&a, b0)), &[2600.0, 600.0, 0.0, 0.0], 1, false), 0, "{}", a.issues());
    assert_eq!(a.add_route(&ends(at_node(&a, b0), free(3500.0, -400.0)), &[], 1, false), 0, "{}", a.issues());
    assert_eq!(a.add_route(&ends(at_node(&a, b1), free(3500.0, 1600.0)), &[], 1, false), 0, "{}", a.issues());
    let (arm1, bend, arm2) = (piece_between(&a, a0, b0), piece_between(&a, b1, b0), piece_between(&a, b1, a2));
    assert!(!a.same_way(arm1, arm2), "arms run opposite ways so the heading rule would flip");

    for order in [[arm1, bend, arm2], [arm2, bend, arm1]] {
        let before = a.blueprint_cost();
        let preview = a.preview_add_track(&order, 1);
        assert_eq!(&preview[1..3], &[3.0, 3.0], "{preview:?} {}", a.issues());
        assert_eq!(a.add_track(&order, 1), 0, "{}", a.issues());
        assert!((a.blueprint_cost() - before - preview[0]).abs() < 1e-6, "preview equals edit cost (R36)");
        assert_eq!(new_keys(&a, arm1, &[0]), vec![(1, 0)], "arm1 keeps left/inside (order {order:?})");
        assert_eq!(new_keys(&a, bend, &[0]), vec![(1, 1)], "reversed bend flips to right/inside (order {order:?})");
        assert_eq!(new_keys(&a, arm2, &[0]), vec![(1, 0)], "arm2 keeps left/inside (order {order:?})");
        assert_eq!(a.undo(), 0, "{}", a.issues());
    }
}

fn t7157_same_side_branches_do_not_carry_side() {
    use crate::track::wasm::test_util::{at_node, scenes::piece_between};
    let mut a = api(true);
    // Y-junction: trunk west->j, two branches leaving j on the same port side (east-northeast and east-southeast).
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(2000.0, 0.0)), &[], 1, false), 0, "{}", a.issues());
    let j = node_near(&a, 2000.0, 0.0);
    assert_eq!(a.add_route(&ends(at_node(&a, j), free(4000.0, 400.0)), &[], 1, false), 0, "{}", a.issues());
    assert_eq!(a.add_route(&ends(at_node(&a, j), free(4000.0, -400.0)), &[], 1, false), 0, "{}", a.issues());
    let (na, nb) = (node_near(&a, 4000.0, 400.0), node_near(&a, 4000.0, -400.0));
    let (br_a, br_b) = (piece_between(&a, j, na), piece_between(&a, j, nb));
    let p = a.w.net.ports_at(j);
    let side_of = |e: u32| p.side[p.ends().iter().position(|&c| c == (e << 1)).unwrap()];
    assert_eq!(side_of(br_a), side_of(br_b), "both branches leave j on the same port side");

    // Walk must not carry/flip side across same-side branches; both keep left (slot 0) via heading fallback.
    let preview = a.preview_add_track(&[br_a, br_b], 1);
    assert_eq!(&preview[1..3], &[2.0, 2.0], "{preview:?} {}", a.issues());
    assert_eq!(a.add_track(&[br_a, br_b], 1), 0, "{}", a.issues());
    assert_eq!(new_keys(&a, br_a, &[0]), vec![(1, 0)], "branch A gets left (slot 0)");
    assert_eq!(new_keys(&a, br_b, &[0]), vec![(1, 0)], "branch B keeps left (slot 0), not flipped inside the V");
}

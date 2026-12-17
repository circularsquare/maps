//! T-4024: Add a track. A double made 4 tracks in two edits (A B A B, the old pair kept), the new tracks loose at the
//! segment's ends and carried on at its plain joint, the station inside pinned to slots, lines untouched; saved,
//! loaded and undone exactly; priced by the per-track rule; and connected by hand (raw joins: no tool joins a track of
//! a 3+ track piece yet) without moving a line.

use crate::track::wasm::test_util::lay_piece;
use super::*;
use crate::track::compile::{WAY_AB, WAY_BA};
use crate::track::net::{entry, path_edge, PlatformAt};
use crate::track::wasm::test_util::{api_rich_side as api, at_node, ends, free, mid_of, node_near};

#[test]
fn t6491_added_tracks_join_free_tracks_they_line_up_with() {
    use super::offset_tests::{assert_rails_kept, snapshot_rails};
    for rh in [true, false] {
        for station in [false, true] {
            let Scene { mut a, nodes: [w, x, _, y, _], xm, my } =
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
        let Scene { mut a, nodes: [w, x, _, y, e], xm, my } =
            test_util::scenes::chain_with_tracks(api(rh), [4, 2, 2, 2], Some(400.0));
        let wx = piece(&a, w, x, 4);
        let ye = piece(&a, y, e, 2);
        // E's outward platform would put the added rail 6 m out of line at Y.
        assert_eq!(a.remove_station(e), 0, "{}", a.issues());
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

#[test]
fn t6583_laid_ends_are_what_a_piece_gains() {
    let single = test_util::scenes::straight(1, 3000.0, &[]).a;
    let mut double = test_util::scenes::straight(2, 3000.0, &[]).a;
    let net = &double.w.net;
    let e = test_util::edge_at(&double, 1500.0);
    let mut d = net.edge_data(e).unwrap();
    let new = net.edge_count() as u32;
    assert_eq!(LaidEnds::gained(net, new, &d), LaidEnds::of(&[new]));
    let p = test_util::scenes::piece_near(&single, 1500.0, 0.0);
    let mut wider = single.w.net.edge_data(p).unwrap();
    wider.tracks = Tracks::new(2);
    assert_eq!(LaidEnds::gained(&single.w.net, p, &wider), LaidEnds::of(&[p]));

    d.tracks.set_slot_way(0, WAY_AB | WAY_BA, net.right_hand);
    assert!(LaidEnds::gained(net, e, &d).is_empty());
    d.tracks = Tracks::new(3);
    assert_eq!(LaidEnds::gained(net, e, &d), LaidEnds::tracks(e, &[2]));
    let mut curve = net.edge_data(e).unwrap();
    curve.pis.push(Pi::new(1500.0, 100.0, 0.0, Lv::of(0)));
    double.w.apply(lay_piece(net, e, curve)).unwrap();
    let mut raised = double.w.net.edge_data(e).unwrap();
    raised.pis[0].level = Lv::of(1);
    assert_eq!(LaidEnds::gained(&double.w.net, e, &raised), LaidEnds::of(&[e]));
}

fn piece(a: &TrackApi, m: u32, n: u32, tracks: u8) -> u32 {
    let net = &a.w.net;
    (0..net.edge_count() as u32).find(|&e| net.edge_ok(e) && net.edge_a[e as usize] == m && net.edge_b[e as usize] == n && net.edge_tracks[e as usize] == tracks).unwrap()
}
/// The entries from `m` to `n` along the straight y = 0 over pieces of `tracks` tracks: a line's turnback crossovers
/// split a piece between stations.
fn chain(a: &TrackApi, m: u32, n: u32, tracks: u8) -> Vec<crate::track::net::PathEntry> {
    let net = &a.w.net;
    let (mut at, to_x, mut out) = (m, net.node_x[n as usize], vec![]);
    while at != n {
        let x = net.node_x[at as usize];
        let (e, dir, next) = (0..net.edge_count() as u32)
            .filter(|&e| net.edge_ok(e) && net.edge_tracks[e as usize] == tracks)
            .filter_map(|e| {
                let (ea, eb) = (net.edge_a[e as usize], net.edge_b[e as usize]);
                if ea == at { Some((e, 0, eb)) } else if eb == at { Some((e, 1, ea)) } else { None }
            })
            .find(|&(_, _, o)| net.node_y[o as usize].abs() < 1.0 && (net.node_x[o as usize] - x) * (to_x - x) > 0.0)
            .unwrap();
        out.push(net.entry_for(e, dir));
        at = next;
    }
    out
}

pub(super) use crate::track::wasm::test_util::scenes::Chain as Scene;

pub(super) fn scene(right_hand: bool) -> Scene {
    let mut s = crate::track::wasm::test_util::scenes::chain(api(right_hand), Some(400.0));
    let m = s.nodes[2];
    let (x, y) = (s.a.w.net.node_x[m as usize], s.a.w.net.node_y[m as usize]);
    assert_eq!(s.a.add_station(1, m, x, y, 200, "S".into()), 0, "{}", s.a.issues());
    s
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

#[test]
fn t6612_widened_single_keeps_its_fan_at_a_junction_on_reload() {
    let mut a = api(true);
    assert_eq!(a.add_route(&ends(free(1000.0, 0.0), free(0.0, 0.0)), &[], 1, false), 0, "{}", a.issues());
    let j = node_near(&a, 0.0, 0.0);
    let s1 = piece(&a, node_near(&a, 1000.0, 0.0), j, 1);
    assert_eq!(a.add_route(&ends(at_node(&a, j), free(-1000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    let fan = a.w.net.conns_at(j).to_vec();
    assert_eq!(fan.len(), 2);
    assert_eq!(a.add_route(&ends(at_node(&a, j), free(1000.0, 400.0)), &[], 1, false), 0, "{}", a.issues());
    // Drawing a second single splits the Auto fan. A stored junction can still have both joins.
    let conns = a.w.net.conns_at(j).iter().chain(&fan).copied().collect();
    assert_eq!(a.run(Op::Conns { node: j, conns }), 0, "{}", a.issues());
    let pairs = a.w.net.conns_at(j).to_vec();
    assert!(fan.iter().all(|p| pairs.contains(p)));
    assert_eq!(a.set_edges_tracks(&[s1], 2), 0, "{}", a.issues());
    let check = |a: &TrackApi| {
        let net = &a.w.net;
        assert_eq!(net.port_count(j), 3);
        assert_eq!(net.edge_tracks[s1 as usize], 2);
        assert_eq!(net.conns_at(j), pairs.as_slice());
        assert!(net.off_track_pairs(j).is_empty());
    };
    check(&a);
    let mut b = api(true);
    assert!(b.load(&a.save()));
    assert!(b.w.net.drop_cross_pairs().is_empty());
    check(&b);
}

/// The keys of piece `e`'s tracks not among `old`, with their slots.
fn new_keys(a: &TrackApi, e: u32, old: &[u8]) -> Vec<(u8, usize)> {
    a.w.net.edge_recs[e as usize].recs().iter().enumerate().filter(|(_, r)| !old.contains(&r.key)).map(|(s, r)| (r.key, s)).collect()
}

/// Two edits make the double A B A B: 3 tracks with ways of their own, then 4 by the running side with the old pair
/// still each other's partner. The new tracks end loose at X and Y and carry on at M; the station at M takes its
/// platforms by slot; the line W - M - E keeps its path. Saved and loaded the same; two undos give the first bytes.
#[test]
fn t4024_double_to_four_tracks_in_two_adds() {
    for rh in [true, false] {
        let Scene { mut a, nodes, xm, my } = scene(rh);
        let [w, _, m, _, e] = nodes;
        let l = line(&mut a, &[w, m, e]);
        let (path, bytes0) = (a.w.net.line_path(l).to_vec(), a.save());
        let outside = |a: &TrackApi| [w, e].map(|n| a.w.net.station_data(n));
        let outside0 = outside(&a);
        let price = a.preview_add_track(&[xm], 0);
        assert_eq!(&price[1..], &[1.0, 1.0], "one segment");
        let before = a.w.net.edge_cost[xm as usize] + a.w.net.edge_cost[my as usize];
        assert!((price[0] - 0.4 * before).abs() < 1e-6, "a third track is 0.4 of a double: {} of {before}", price[0]);

        assert_eq!(a.add_track(&[xm], 0), 0, "{}", a.issue_kinds());
        for p in [xm, my] {
            let t = &a.w.net.edge_recs[p as usize];
            assert_eq!(t.n(), 3);
            assert!(t.own_ways(), "A B A is not the running side's 3");
            let ways = a.w.net.slot_ways(p);
            assert_eq!(ways[0] | ways[1], WAY_AB | WAY_BA, "the new track (slot 0, the left: nothing near) runs the other way from its neighbour: {ways:?}");
            assert_eq!(t.recs()[0].key, 2);
        }
        let joins = |p: u32| a.w.net.edge_recs[p as usize].recs()[0].join;
        assert_eq!(joins(xm), [Join::Loose, Join::Auto], "loose at X, carried on at M");
        assert_eq!(joins(my), [Join::Auto, Join::Loose], "carried on at M, loose at Y");
        assert!(a.w.net.by_track(m), "M's platforms by slot, a way having two tracks there");
        assert_eq!(outside(&a), outside0, "the stations outside the segment are untouched");
        assert_eq!(a.w.net.line_path(l), &path[..], "the line keeps its tracks");
        assert!(runs(&a, l));
        let bytes1 = a.save();
        let after_one = a.preview_add_track(&[my], 0);
        assert!((after_one[0] - 0.4 * before).abs() < 1e-6, "a fourth track another 0.4: {} of {before}", after_one[0]);

        assert_eq!(a.add_track(&[my], 0), 0, "{}", a.issue_kinds());
        for p in [xm, my] {
            let t = &a.w.net.edge_recs[p as usize];
            assert_eq!(t.n(), 4);
            assert!(t.own_ways(), "A B A B differs from the running side's A A B B 4-track default (T-5186)");
            let by_key = |k: u8| t.recs().iter().find(|r| r.key == k).unwrap().partner;
            assert_eq!((by_key(0), by_key(1)), (Some(1), Some(0)), "the old pair kept");
            assert_eq!((by_key(2), by_key(3)), (Some(3), Some(2)), "the new tracks pair up");
            for k in [2u8, 3] {
                let r = t.recs().iter().find(|r| r.key == k).unwrap();
                assert_eq!(r.join, if p == xm { [Join::Loose, Join::Auto] } else { [Join::Auto, Join::Loose] });
            }
        }
        assert_eq!(a.w.net.line_path(l), &path[..]);
        assert!(runs(&a, l));
        let expect = (a.w.net.edge_cost[xm as usize] + a.w.net.edge_cost[my as usize]) / before;
        assert!((expect - 1.8).abs() < 1e-9, "4 tracks side by side cost 1.8 times double: {expect}");

        // saved and loaded: the same records and bytes
        let bytes = a.save();
        let mut b = api(rh);
        assert!(b.load(&bytes));
        // (a load gives each key its slot)
        let by_slot = |a: &TrackApi, p: u32| {
            let t = &a.w.net.edge_recs[p as usize];
            t.recs().iter().map(|r| (r.way, r.join, r.partner.and_then(|k| t.slot_of(k)))).collect::<Vec<_>>()
        };
        for p in [xm, my] {
            assert_eq!(by_slot(&b, p), by_slot(&a, p));
        }
        assert_eq!(b.save(), bytes);
        assert!(runs(&b, l));

        // loose at X and Y, joined by hand (raw joins at X and Y)
        let mut ops = vec![];
        for p in [xm, my] {
            let mut d = a.w.net.edge_data(p).unwrap();
            for r in d.tracks.recs_mut() {
                r.join = [Join::Auto; 2];
            }
            ops.push(lay_piece(&a.w.net, p, d));
        }
        assert_eq!(a.run(Op::Batch(ops)), 0, "{}", a.issues());
        assert_eq!(a.w.net.line_path(l), &path[..], "connecting moves nothing");

        // undone back past the joins to the second add's bytes, then each add is one undo
        let mut undos = 0;
        while a.save() != bytes && undos < 8 {
            assert_eq!(a.undo(), 0, "{}", a.issues());
            undos += 1;
        }
        assert_eq!(a.save(), bytes, "back to 4 tracks");
        assert_eq!(a.undo(), 0, "{}", a.issues());
        assert_eq!(a.save(), bytes1, "back to 3 tracks");
        assert_eq!(a.undo(), 0, "{}", a.issues());
        assert_eq!(a.save(), bytes0, "right hand {rh}");
    }
}

/// The right side, asked for, puts the new track in the right slot; past the model's 16 tracks it is refused as not
/// fitting (T-4085: no limit of the game's own to name).
#[test]
fn t4024_side_and_refusals() {
    let Scene { mut a, nodes, xm, my } = scene(true);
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
    assert_eq!(p[0] > 0.0, true, "{p:?} {} {:?}", a.issue_kinds(), a.w.net.station_data(w).map(|s| s.at));
    let p = a.preview_add_track(&[xm, wx], 0);
    assert_eq!(&p[1..3], &[1.0, 2.0], "{p:?} {}", a.issue_kinds());
    assert_eq!(a.issue_kinds(), "AddTrack:NoFit");
    assert_eq!(a.add_track(&[xm, wx], 0), 0, "{}", a.issue_kinds());
    assert_eq!(a.w.net.edge_recs[wx as usize].n(), 3);
    assert!(a.w.net.by_track(w));
}

#[test]
fn t4024_single_with_a_line_both_ways() {
    for (junctions, built) in [(true, false), (false, false), (true, true)] {
        let mut a = api(true);
        let xs = if junctions { vec![0.0, 2000.0, 4000.0, 6000.0] } else { vec![0.0, 6000.0] };
        assert_eq!(a.add_route(&ends(free(xs[0], 0.0), free(xs[1], 0.0)), &[], 1, false), 0, "{}", a.issues());
        for k in 1..xs.len() - 1 {
            let from = node_near(&a, xs[k], 0.0);
            assert_eq!(a.add_route(&ends(at_node(&a, from), free(xs[k + 1], 0.0)), &[], 1, false), 0, "{}", a.issues());
        }
        for k in 1..xs.len() - 1 {
            // a stub north makes it a junction
            let from = node_near(&a, xs[k], 0.0);
            assert_eq!(a.add_route(&ends(at_node(&a, from), free(xs[k] + 600.0, 800.0)), &[], 1, false), 0, "{}", a.issues());
        }
        let (w, e) = (node_near(&a, 0.0, 0.0), node_near(&a, 6000.0, 0.0));
        for n in [w, e] {
            let (px, py) = (a.w.net.node_x[n as usize], a.w.net.node_y[n as usize]);
            a.set_station_one(&[px, py]);
            assert_eq!(a.add_station(1, n, px, py, 200, "S".into()), 0, "{}", a.issues());
            a.set_station_one(&[]);
        }
        let l = line(&mut a, &[w, e]);
        if built {
            assert_eq!(a.construct_all(), 0, "{}", a.issues());
        }
        let bytes = a.save();
        let (fx, tx) = if junctions { (2000.0, 4000.0) } else { (0.0, 6000.0) };
        let (m, n) = (node_near(&a, fx, 0.0), node_near(&a, tx, 0.0));
        let p = (0..a.w.net.edge_count() as u32).find(|&x| a.w.net.edge_ok(x) && [a.w.net.edge_a[x as usize], a.w.net.edge_b[x as usize]] == [m, n]).unwrap();
        let back = a.w.net.back_path(l);
        assert_eq!(a.add_track(&[p], 0), 0, "{}", a.issues());
        assert_eq!(a.w.net.edge_recs[p as usize].n(), 2);
        assert!(runs(&a, l));
        assert!(a.edit_impact().is_empty());
        assert_eq!(a.w.net.back_path(l), back);
        if junctions {
            assert_eq!(a.undo(), 0);
            assert_eq!(a.save(), bytes);
        } else {
            relay(&mut a, l);
            assert_eq!(a.construct_all(), 0, "{}", a.issues());
        }
        assert!(runs(&a, l));
    }
}

/// T-4085: on constructed track the new track waits in the blueprint: nothing paid, the built value unchanged, the
/// blueprint total up by the preview's price, the line on the built tracks running, saved and loaded with it, undone
/// in one step; Construct all pays the price and builds it.
#[test]
fn t4085_built_double_takes_a_blueprint_track() {
    for rh in [true, false] {
        let Scene { mut a, nodes, xm, my } = scene(rh);
        let [w, _, m, _, e] = nodes;
        let l = line(&mut a, &[w, m, e]);
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        assert!(a.w.svc.lines[l as usize].running);
        let (cash, built, bytes0, path) = (a.cash(), a.costs()[1], a.save(), a.w.net.line_path(l).to_vec());
        assert!(a.blueprint_cost().abs() < 1e-6);
        let price = a.preview_add_track(&[xm], 0)[0];
        let before = a.w.net.edge_cost[xm as usize] + a.w.net.edge_cost[my as usize];
        assert!((price - 0.4 * before).abs() < 1e-6, "{price} of {before}");

        assert_eq!(a.add_track(&[xm], 0), 0, "{}", a.issue_kinds());
        assert_eq!(a.cash(), cash, "nothing paid");
        assert!((a.costs()[1] - built).abs() < 1e-6, "the built value unchanged");
        assert!((a.blueprint_cost() - price).abs() < 1e-6, "in the blueprint: {} of {price}", a.blueprint_cost());
        for p in [xm, my] {
            let recs = a.w.net.edge_recs[p as usize].recs();
            assert_eq!(recs.iter().map(|r| r.planned).collect::<Vec<_>>(), [true, false, false], "the new track (slot 0) planned");
            assert!(a.w.net.edge_built[p as usize] && a.w.net.edge_planned(p) && a.w.net.drawn_by_track(p));
            assert!(!a.w.net.entry_built(entry(p, recs[0].key, 0)) && !a.w.net.entry_built(entry(p, recs[0].key, 1)));
            assert_eq!(a.w.net.built_tracks(p), 2);
        }
        let rows = a.blueprint_piece_costs();
        let sum: f64 = rows.chunks(5).filter(|r| r[0] == 0.0).map(|r| r[3]).sum();
        assert!((sum - price).abs() < 1e-6, "the breakdown has it: {rows:?}");
        let planned = a.planned_tracks();
        assert_eq!(planned.len(), 6, "one track on each piece: {planned:?}");
        assert_eq!(a.w.net.line_path(l), &path[..]);
        assert!(a.w.svc.lines[l as usize].running, "the line on the built tracks keeps running");

        // saved and loaded with it
        let bytes = a.save();
        let mut b = api(rh);
        assert!(b.load(&bytes));
        assert_eq!(b.w.net.edge_recs[xm as usize].recs().iter().map(|r| r.planned).collect::<Vec<_>>(), [true, false, false]);
        assert_eq!(b.save(), bytes);
        assert!((b.blueprint_cost() - price).abs() < 1e-6);

        // undone in one step, then Construct all pays it
        assert_eq!(a.undo(), 0, "{}", a.issues());
        assert_eq!(a.save(), bytes0);
        assert_eq!(a.add_track(&[xm], 0), 0, "{}", a.issue_kinds());
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        assert!((cash - a.cash() - price).abs() < 1e-6, "paid {} of {price}", cash - a.cash());
        assert!(a.blueprint_cost().abs() < 1e-6 && !a.w.net.edge_planned(xm) && !a.w.net.edge_planned(my));
        assert!((a.costs()[1] - built - price).abs() < 1e-6);
        assert!(a.w.svc.lines[l as usize].running);
        assert!(a.planned_tracks().is_empty());
    }
}

#[test]
fn t4520_built_single_keeps_running_until_construct() {
    for rh in [true, false] {
        let mut a = api(rh);
        assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(6000.0, 0.0)), &[], 1, false), 0, "{}", a.issues());
        let (w, e) = (node_near(&a, 0.0, 0.0), node_near(&a, 6000.0, 0.0));
        for n in [w, e] {
            let (px, py) = (a.w.net.node_x[n as usize], a.w.net.node_y[n as usize]);
            a.set_station_one(&[px, py]);
            assert_eq!(a.add_station(1, n, px, py, 200, "S".into()), 0, "{}", a.issues());
            a.set_station_one(&[]);
        }
        let l = line(&mut a, &[w, e]);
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
        assert_eq!(a.add_station(1, n, px, py, 200, "S".into()), 0, "{}", a.issues());
        a.set_station_one(&[]);
        stops.push(n);
    }
    let p = (0..a.w.net.edge_count() as u32).find(|&x| a.w.net.edge_ok(x)).unwrap();
    a.set_station_one(&[3000.0, -10.0]);
    assert_eq!(a.add_station(2, p, 3000.0, 0.0, 200, "M".into()), 0, "{}", a.issues());
    a.set_station_one(&[]);
    let m = (0..a.w.net.node_count() as u32).find(|&k| a.w.net.node_ok(k) && a.w.net.anchor_of(k).is_some()).unwrap();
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

/// A line ending at a terminus whose station takes its platforms by slot (W - X, W a terminus) keeps its path and
/// runs.
#[test]
fn t4024_terminus_with_a_line() {
    for rh in [true, false] {
        let Scene { mut a, nodes, .. } = scene(rh);
        let [w, x, m, _y, e] = nodes;
        let l = line(&mut a, &[w, m, e]);
        let (path, back) = (a.w.net.line_path(l).to_vec(), a.w.net.back_path(l));
        // (the line's turnback splits W - X: the piece from W)
        let wx = path_edge(chain(&a, w, x, 2)[0]);
        assert_eq!(a.add_track(&[wx], 0), 0, "{}", a.issue_kinds());
        assert!(a.w.net.by_track(w), "W pinned by slot");
        assert_eq!(a.w.net.line_path(l), &path[..]);
        assert_eq!(a.w.net.back_path(l), back);
        assert!(runs(&a, l), "{:?}", a.w.net.check_line(l));

    }
}

/// T-4444: the capacity an update for the records an edit touched gives (`Capacity::update`, finding what to drop by the
/// sections' pieces) is the whole build's on a piece of 4 tracks, whose track ids come from a block past the double's:
/// the line W - M - E running over it with its rates moved, the station M between two such pieces touched, then
/// everything its runs pass.
#[test]
fn t4444_capacity_update_is_whole_on_four_tracks() {
    let Scene { mut a, nodes, xm, my } = scene(true);
    let [w, _, m, _, e] = nodes;
    let l = line(&mut a, &[w, m, e]);
    assert_eq!(a.add_track(&[xm], 0), 0, "{}", a.issue_kinds());
    assert_eq!(a.add_track(&[my], 0), 0, "{}", a.issue_kinds());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert_eq!(a.w.net.edge_tracks[xm as usize], 4);
    assert!(a.w.svc.lines[l as usize].running);
    assert!(a.w.net.piece_tracks(xm).all(|t| t.0 / 2 != xm), "no track of the piece keyed as edge * 2 + dir");
    crate::track::capacity::update_is_whole(&mut a.w, &[l], Some((&[], &[m])));
    crate::track::capacity::update_is_whole(&mut a.w, &[l], None);
}

/// T-4624: a second Add a track on a held single (3 tracks, the stations' platforms pinned by slot) charges nothing until Construct, the stations' upgrade
/// included, and the built value stays.
#[test]
fn t4624_second_add_a_track_pays_on_construct() {
    for rh in [true, false] {
        let mut a = api(rh);
        assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(6000.0, 0.0)), &[], 1, false), 0, "{}", a.issues());
        let (w, e) = (node_near(&a, 0.0, 0.0), node_near(&a, 6000.0, 0.0));
        for n in [w, e] {
            let (px, py) = (a.w.net.node_x[n as usize], a.w.net.node_y[n as usize]);
            assert_eq!(a.add_station(1, n, px, py, 200, "S".into()), 0, "{}", a.issues());
        }
        let l = line(&mut a, &[w, e]);
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        let p = (0..a.w.net.edge_count() as u32).find(|&x| a.w.net.edge_ok(x)).unwrap();
        let (cash, built) = (a.cash(), a.costs()[1]);
        assert_eq!(a.add_track(&[p], 0), 0, "{}", a.issue_kinds());
        let rows = |a: &mut TrackApi| a.blueprint_cost_items().chunks_exact(7).map(|r| r[6]).sum::<f64>();
        // T-4668: the Build tab's total (its rows) holds the stations' tracks Construct will charge, as the quote does
        let one = a.blueprint_cost();
        assert!((rows(&mut a) - one).abs() < 1e-6, "rows {} of the quote {one}", rows(&mut a));
        assert_eq!(a.add_track(&[p], 0), 0, "{}", a.issue_kinds());
        assert_eq!(a.cash(), cash, "nothing paid");
        assert!((a.costs()[1] - built).abs() < 1e-6, "the built value unchanged");
        let quote = a.blueprint_cost();
        assert!((rows(&mut a) - quote).abs() < 1e-6, "rows {} of the quote {quote}", rows(&mut a));
        let pieces: f64 = a.blueprint_piece_costs().chunks_exact(5).filter(|r| r[4] == 1.0).map(|r| r[3]).sum();
        assert!((pieces - quote).abs() < 1e-6, "pieces {pieces} of the quote {quote}");
        assert!(a.w.svc.lines[l as usize].running && runs(&a, l));
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        assert!((cash - a.cash() - quote).abs() < 1e-6, "paid {} of the blueprint's {quote}", cash - a.cash());
    }
}

/// T-4635: a through-station pinned by slot between two pieces given a track each: Construct of one piece charges the
/// station's upgrade (any end built counts), and deleting the other, still planned, piece then charges nothing more.
#[test]
fn t4635_deleting_a_planned_end_charges_no_upgrade() {
    for rh in [true, false] {
        let Scene { mut a, nodes, xm, my } = scene(rh);
        let [w, _, m, _, e] = nodes;
        let _l = line(&mut a, &[w, m, e]);
        assert_eq!(a.add_track(&[xm], 0), 0, "{}", a.issue_kinds());
        assert_eq!(a.add_track(&[my], 0), 0, "{}", a.issue_kinds());
        assert!(a.w.net.by_track(m), "M pinned by slot");
        let (cash0, built0) = (a.cash(), a.costs()[1]);
        assert_eq!(a.construct(&[xm], &[]), 0, "{}", a.issues());
        let (cash1, built1) = (a.cash(), a.costs()[1]);
        eprintln!("T4635 rh={rh} construct xm: paid {} built +{}", cash0 - cash1, built1 - built0);
        assert_eq!(a.delete_edge(my), 0, "{}", a.issues());
        let (cash2, built2) = (a.cash(), a.costs()[1]);
        eprintln!("T4635 rh={rh} delete my: paid {} built +{}", cash1 - cash2, built2 - built1);
        assert!((cash1 - cash2).abs() < 1e-6, "deleting the planned end paid {}", cash1 - cash2);
    }
}

pub(super) fn base_cm(a: &TrackApi, e: u32) -> Vec<i16> {
    let recs = &a.w.net.edge_recs[e as usize];
    (0..recs.n() as usize).map(|s| (recs.slot_off_m(s) * 100.0).round() as i16).collect()
}

pub(super) fn drawn_cm(a: &TrackApi, e: u32, mid: f64) -> Vec<i16> {
    a.w.net.edge_recs[e as usize].recs().iter()
        .map(|r| (a.w.net.track_off_at(e, r.key, mid) * 100.0).round() as i16).collect()
}

/// T-5240: Add a track beside a station places the new track clear of the station platform box without moving
/// existing tracks, allows same-level overlap with nearby track, and does not stretch subsequent track pitch.
#[test]
fn t5240_add_track_beside_station_clears_platform_without_shifting() {
    // 1. 2-track Side-platform station: left clears at +1200, 4th track on left lands at +1600, right clears at -1200
    let mut a = api(true);
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(4000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    let e = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e)).unwrap();
    let (mx, my, _) = geom::pos_at(a.w.net.edge_pieces(e), 2000.0);
    assert_eq!(a.add_station_as(3, e, mx, my, 200, "Side".into(), super::stations::TEMPLATE_SIDE, 2, mx, my), 0, "{}", a.issues());
    assert_eq!(drawn_cm(&a, e, 2000.0), vec![200, -200]);

    assert_eq!(a.add_track(&[e], 1), 0, "{}", a.issue_kinds());
    assert_eq!(base_cm(&a, e), vec![600, 200, -200]);
    assert_eq!(drawn_cm(&a, e, 2000.0), vec![1200, 200, -200], "3rd track clears left side platform; existing tracks unmoved");

    assert_eq!(a.add_track(&[e], 1), 0, "{}", a.issue_kinds());
    assert_eq!(drawn_cm(&a, e, 2000.0), vec![1600, 1200, 200, -200], "4th track uses 4 m pitch outside bare 3rd track");

    assert_eq!(a.add_track(&[e], -1), 0, "{}", a.issue_kinds());
    assert_eq!(drawn_cm(&a, e, 2000.0), vec![1600, 1200, 200, -200, -1200], "right side clears right side platform");

    // Save/load round-trip preserves exact offsets
    let bytes = a.save();
    let mut loaded = api(true);
    assert!(loaded.load(&bytes));
    assert_eq!(base_cm(&loaded, e), vec![1000, 600, 200, -200, -600]);
    assert_eq!(drawn_cm(&loaded, e, 2000.0), vec![1600, 1200, 200, -200, -1200]);

    // 2. Same-level parallel track right where the new outer track lands (+12 m north) must NOT refuse Add a track
    let mut b = api(true);
    assert_eq!(b.add_route(&ends(free(0.0, 0.0), free(4000.0, 0.0)), &[], 2, false), 0, "{}", b.issues());
    let eb = (0..b.w.net.edge_count() as u32).find(|&e| b.w.net.edge_ok(e)).unwrap();
    let (bx, by, _) = geom::pos_at(b.w.net.edge_pieces(eb), 2000.0);
    assert_eq!(b.add_station_as(3, eb, bx, by, 200, "Side".into(), super::stations::TEMPLATE_SIDE, 2, bx, by), 0, "{}", b.issues());
    let k = b.w.net.k_at(0.0);
    assert_eq!(b.add_route(&ends(free(0.0, 12.0 * k), free(4000.0, 12.0 * k)), &[], 1, false), 0, "{}", b.issues());
    assert_eq!(b.add_track(&[eb], 1), 0, "same-level nearby track must not block Add a track: {}", b.issue_kinds());
    assert_eq!(drawn_cm(&b, eb, 2000.0), vec![1200, 200, -200]);

    // 3. 2-track Island-platform station: existing tracks keep [+200, -200] base offsets and island spread
    let mut c = api(true);
    assert_eq!(c.add_route(&ends(free(0.0, 0.0), free(4000.0, 0.0)), &[], 2, false), 0, "{}", c.issues());
    let ec = (0..c.w.net.edge_count() as u32).find(|&e| c.w.net.edge_ok(e)).unwrap();
    let (cx, cy, _) = geom::pos_at(c.w.net.edge_pieces(ec), 2000.0);
    assert_eq!(c.add_station_as(3, ec, cx, cy, 200, "Island".into(), super::stations::TEMPLATE_ISLAND, 2, cx, cy), 0, "{}", c.issues());
    assert_eq!(c.add_track(&[ec], 1), 0, "{}", c.issue_kinds());
    assert_eq!(base_cm(&c, ec), vec![600, 200, -200], "island existing tracks unmoved; 3rd track spreads around island");
    let mc = (0..c.w.net.node_count() as u32).find(|&n| c.w.net.node_ok(n) && c.w.net.anchor_of(n).is_some()).unwrap();
    assert_eq!(c.w.net.station_spread(mc).unwrap().len(), 3, "all 3 tracks spread cleanly around island");

    // 4. Curved 2-track Side-platform station (R=32 m right turn): adding on outside (left) succeeds despite 12 m offset
    let mut d = api(true);
    let kd = d.w.net.k_at(0.0);
    assert_eq!(d.add_route(&ends(free(0.0, 0.0), free(1000.0, -1000.0)), &[500.0, 0.0, 32.0 * kd, 0.0], 2, false), 0, "{}", d.issues());
    let ed = (0..d.w.net.edge_count() as u32).find(|&e| d.w.net.edge_ok(e)).unwrap();
    let (dx, dy, _) = geom::pos_at(d.w.net.edge_pieces(ed), 200.0);
    assert_eq!(d.add_station_as(3, ed, dx, dy, 200, "CurveSide".into(), super::stations::TEMPLATE_SIDE, 2, dx, dy), 0, "{}", d.issues());
    assert_eq!(d.add_track(&[ed], 1), 0, "outside of right turn must not refuse Tight: {}", d.issue_kinds());
    assert_eq!(drawn_cm(&d, ed, 200.0), vec![1200, 200, -200]);
}

#[test]
fn t6672_passing_refused_where_add_a_track_is_tight() {
    for (corner, inside) in [(500.0, true), (1500.0, false)] {
        let mut a = api(true);
        let route = ends(free(0.0, 0.0), free(corner + 500.0, -1000.0));
        assert_eq!(a.add_route(&route, &[corner, 0.0, 29.0, 0.0], 2, false), 0, "{}", a.issues());
        let e = test_util::edge_at(&a, 300.0);
        let (x, y, _) = geom::pos_at(a.w.net.edge_pieces(e), 340.0);
        assert_eq!(a.add_station_as(3, e, x, y, 200, "Side".into(), super::stations::TEMPLATE_SIDE, 2, x, y), 0, "{}", a.issues());
        let n = a.w.net.anchors_near(&[e])[0];
        assert_ne!(a.add_track(&[e], -1), 0);
        assert_eq!(a.issue_kinds(), "AddTrack:Tight");
        if inside {
            assert!(a.passing_cost(&[n]).is_nan());
            assert_ne!(a.add_passing_tracks(&[n]), 0);
            assert_eq!(a.issue_kinds(), "AddTrack:Tight");
        } else {
            assert!(a.passing_cost(&[n]).is_finite());
            assert_eq!(a.add_passing_tracks(&[n]), 0, "{}", a.issues());
        }
    }
}

/// T-5429: a node station (track ends at it) whose platforms take slots once a way has more tracks exposes the piece
/// its slots count on and every slot it has a platform on, an added track's too, built or not, so its box covers them.
#[test]
fn t5429_node_station_slots_cover_added_tracks() {
    for built in [false, true] {
        let Scene { mut a, nodes, xm, my } = scene(true);
        let [w, _, m, _, _] = nodes;
        if built {
            assert_eq!(a.construct_all(), 0, "{}", a.issues());
        }
        // (W as an older save leaves it, T-5861)
        crate::track::tests::unhome(&mut a.w, w);
        assert!(a.station_slot_place(w).is_empty() && a.station_slots(w).is_empty(), "a station by the node's axis names no tracks");
        assert_eq!(a.add_track(&[xm], 0), 0, "{}", a.issue_kinds());
        assert!(a.w.net.node_ports[m as usize].n > 0 && a.w.net.by_track(m));
        let place = a.station_slot_place(m);
        let e = place[0] as u32;
        assert!(e == xm || e == my, "{place:?}");
        let new_key = new_keys(&a, e, &[0, 1])[0].0;
        assert!(!a.station_slots(m).contains(&a.w.net.edge_recs[e as usize].slot_of(new_key).unwrap()), "no platform on the new track yet");
        assert_eq!(a.add_station_platform(m, new_key, 1.0, 1, 1), 0, "{}", a.issues());
        assert_eq!(a.station_slots(m), vec![0, 1, 2], "built {built}");
        let slot = a.w.net.edge_recs[e as usize].slot_of(new_key).unwrap() as f64;
        assert!(a.station_slot_place(m)[2..].chunks(2).any(|c| c[1] == slot), "a platform's place maps to the new track's slot");
        assert!(a.station_planned_slots(m).is_empty());
    }
}

/// T-5430: the added track removed at legacy station M, on its home piece X - M since the add (T-5861), on X - M
/// (`delete_station_track` with `at`, the delete tool's One track click there), blueprint or built: it goes through M,
/// bare or with a platform of its own, on X - M alone, leaving M between 2 tracks and 3 (her 12-09: no equal counts at
/// a joint), and M keeps its other platforms. Without `at` a bare track goes the same; one with a platform keeps a stub
/// at M. Each undoes to the bit.
#[test]
fn t5430_added_track_at_node_station_goes_through() {
    for built in [false, true] {
        let Scene { mut a, nodes, xm, my } = scene(true);
        let [w, _, m, _, e] = nodes;
        if built {
            assert_eq!(a.construct_all(), 0, "{}", a.issues());
        }
        let l = line(&mut a, &[w, m, e]);
        let plats = a.w.net.node_platforms(m).count();
        assert_eq!(a.add_track(&[xm], 0), 0, "{}", a.issue_kinds());
        assert!(a.w.net.by_track(m));
        let plats_by_track = a.w.net.node_platforms(m).count();
        let len = |a: &TrackApi, e: u32| a.w.net.edge_len[e as usize];
        assert_eq!(a.w.net.home_end(m).map(|h| h.0), Some(xm), "built {built}: M on its home piece X - M");
        // (all of X - M: M on its home piece, the track goes straight through it as at an anchor, T-5164)
        let whole = |a: &TrackApi, sp: &[f64]| sp.len() == 3 && sp[0] as u32 == xm && sp[1] < 1.0 && (sp[2] - len(a, xm)).abs() < 1.0;
        // (M stays on its home piece between 2 tracks and 3: a joint needs no equal counts, her 12-09)
        let after = |a: &TrackApi| [xm, my].map(|e| a.w.net.edge_tracks[e as usize]) == [2, 3] && a.w.net.home_end(m).is_some();
        let start = a.save();

        // bare, the click at M or not: it goes on X - M alone, M keeps its platforms and the line runs
        let short = a.track_removal_spans(&[xm], &[0], &[]);
        assert!(whole(&a, &short), "built {built}: without M: {short:?}");
        let sp = a.station_track_removal_spans(&[xm], &[0], &[], m);
        assert!(whole(&a, &sp), "built {built}: at M: {sp:?} {}", a.issues());
        for at in [m, u32::MAX] {
            assert_eq!(a.delete_station_track(&[xm], &[0], &[], at), 0, "{}", a.issues());
            assert!(after(&a), "built {built}, at {at}");
            assert_eq!(a.w.net.node_platforms(m).count(), plats, "M intact");
            assert!(runs(&a, l) && a.w.net.line_breaks(l).is_empty(), "built {built}: {:?}", a.w.net.line_breaks(l));
            assert_eq!(a.undo(), 0, "{}", a.issues());
            assert_eq!(a.save(), start, "undone to the bit");
        }

        // with a platform of its own on M
        assert_eq!(a.add_station_platform(m, 2, 0.0, 1, 0), 0, "{}", a.issues());
        assert_eq!(a.w.net.node_platforms(m).count(), plats_by_track + 1);
        let start = a.save();
        let kept = a.track_removal_spans(&[xm], &[0], &[]);
        assert!(kept.len() == 3 && kept[2] < len(&a, xm) - 50.0, "built {built}: without M its platform keeps a stub: {kept:?}");
        let sp = a.station_track_removal_spans(&[xm], &[0], &[], m);
        assert!(whole(&a, &sp), "built {built}: {sp:?} {}", a.issues());
        // (the question's lines, as the edit: the line keeps its own tracks and platform, so nothing breaks)
        let fx = a.station_track_removal_lines(&[xm], &[0], &[], m);
        assert!(fx.chunks(4).all(|c| c[2] != 1.0), "built {built}: {fx:?}");
        assert_eq!(a.save(), start, "asking changes nothing");
        assert_eq!(a.delete_station_track(&[xm], &[0], &[], m), 0, "{}", a.issues());
        assert!(after(&a), "built {built}");
        assert_eq!(a.w.net.node_platforms(m).count(), plats, "M keeps the platforms it had");
        assert!(runs(&a, l), "built {built}: the line runs");
        assert_eq!(a.undo(), 0, "{}", a.issues());
        assert_eq!(a.save(), start, "undone to the bit");
    }
}

/// T-5441: the blueprint quote's rows, their total and what Construct all then takes from the cash.
fn quote_then_paid(a: &mut TrackApi) -> (Vec<f64>, f64, f64) {
    let rows = a.blueprint_cost_items();
    let quote = rows.chunks_exact(7).map(|r| r[6]).sum::<f64>();
    let cash = a.cash();
    assert_eq!(a.construct_all(), 0, "{}", a.issue_kinds());
    (rows, quote, cash - a.cash())
}

/// T-5441 (Anita 12-04: quoted $39B, charged $44B): the quote is the edit Construct all makes, to the cent: a built single
/// given a held second track with a line moved by its way, planned passing tracks at a station a through line passes,
/// a pending move group beside blueprint, and a running line made longer by Construct, whose extra cars it buys.
#[test]
fn t5441_the_quote_is_what_construct_all_charges() {
    // a held track: the line's return moves onto the new track in the edit's own line pass
    let mut a = api(true);
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(6000.0, 0.0)), &[], 1, false), 0, "{}", a.issues());
    let (w, e) = (node_near(&a, 0.0, 0.0), node_near(&a, 6000.0, 0.0));
    for n in [w, e] {
        let (px, py) = (a.w.net.node_x[n as usize], a.w.net.node_y[n as usize]);
        a.set_station_one(&[px, py]);
        assert_eq!(a.add_station(1, n, px, py, 200, "S".into()), 0, "{}", a.issues());
        a.set_station_one(&[]);
    }
    line(&mut a, &[w, e]);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let p = (0..a.w.net.edge_count() as u32).find(|&x| a.w.net.edge_ok(x)).unwrap();
    assert_eq!(a.add_track(&[p], 0), 0, "{}", a.issue_kinds());
    test_util::legacy_held_single(&mut a, p);
    assert!(a.w.net.edge_recs[p as usize].any_held());
    let (rows, quote, paid) = quote_then_paid(&mut a);
    assert!(paid > 1.0 && (quote - paid).abs() < 1e-6, "held: quoted {quote}, paid {paid}: {rows:?}");

    // planned passing tracks at M, a through line passing it (`outer_plat_ops`)
    let Scene { mut a, nodes: [w, _, m, _, e], .. } = scene(true);
    line(&mut a, &[w, e]);
    line(&mut a, &[w, m, e]);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert_eq!(a.set_station_upgrade(&[m], crate::track::upgrades::PASSING, true), 0, "{}", a.issues());
    assert_eq!(a.w.net.station_passing_state(m), 1, "passing tracks planned");
    let (rows, quote, paid) = quote_then_paid(&mut a);
    assert!(paid > 1.0 && (quote - paid).abs() < 1e-6, "passing: quoted {quote}, paid {paid}: {rows:?}");

    // a move group of built track beside a blueprint extension, kind 18
    let mut a = api(true);
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(3000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let nb = node_near(&a, 3000.0, 0.0);
    assert_eq!(a.add_route(&ends(at_node(&a, nb), free(5000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    assert_eq!(a.move_node(nb, 3000.0, 200.0), 0, "{}", a.issues());
    assert!(a.has_move_plan());
    let (rows, quote, paid) = quote_then_paid(&mut a);
    assert!(rows.chunks_exact(7).any(|r| r[0] == 18.0), "{rows:?}");
    assert!(paid > 1.0 && (quote - paid).abs() < 1e-6, "moves: quoted {quote}, paid {paid}: {rows:?}");

    // a line extended onto a blueprint station is Planned until Construct builds it and buys its cars
    let Scene { mut a, nodes: [w, _, m, _, e], .. } = scene(true);
    let l = line(&mut a, &[w, m]);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let mut se = a.w.net.station_data(e).unwrap();
    se.built = false;
    a.w.apply(Op::Station { node: e, data: Some(se) }).unwrap();
    assert_eq!(a.set_line_with_trains(l, &[w, m, e], 4, 2, 0, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
    // (by headway, so the trains follow the run's length)
    assert_eq!(a.set_auto_headway(l, 180, 450, 900), 0, "{}", a.issues());
    assert!(!a.w.svc.lines[l as usize].running, "extended onto blueprint station: Planned until Construct");
    let (rows, quote, paid) = quote_then_paid(&mut a);
    assert!(a.w.svc.lines[l as usize].running, "runs once Construct builds station e");
    assert!(rows.chunks_exact(7).any(|r| r[0] == 5.0), "the cars the longer run needs: {rows:?}");
    assert!((quote - paid).abs() < 1e-6, "running line: quoted {quote}, paid {paid}: {rows:?}");
}

/// T-5441: a built route with a blueprint extension, its joint node moved along the extension (shortening it).
fn moved_beside_blueprint(to_x: f64) -> TrackApi {
    let mut a = api(true);
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(3000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let nb = node_near(&a, 3000.0, 0.0);
    assert_eq!(a.add_route(&ends(at_node(&a, nb), free(5000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    assert_eq!(a.move_node(nb, to_x, 0.0), 0, "{}", a.issues());
    assert!(a.has_move_plan());
    a
}

/// T-5441: a move group shortening the blueprint edge on it still quotes what Construct all charges (the kind-18 row
/// signed when the charge falls under the blueprint's own price), so the rows never overquote.
#[test]
fn t5441_a_move_shortening_attached_blueprint_quotes_the_charge() {
    for to_x in [3600.0, 4500.0, 4950.0] {
        let mut a = moved_beside_blueprint(to_x);
        let (rows, quote, paid) = quote_then_paid(&mut a);
        assert!(rows.chunks_exact(7).any(|r| r[0] == 18.0), "{rows:?}");
        assert!((quote - paid).abs() < 1e-6, "to {to_x}: quoted {quote}, paid {paid}: {rows:?}");
    }
}

/// T-5441: Construct all refused with only a move group pending still quotes its kind-18 row, so Construct stays
/// pressable and the refusal reaches the player.
#[test]
fn t5441_a_refused_move_only_blueprint_keeps_its_row() {
    let mut a = api(true);
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(3000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let nb = node_near(&a, 3000.0, 0.0);
    assert_eq!(a.move_node(nb, 3000.0, 200.0), 0, "{}", a.issues());
    assert!(a.w.net.blueprint_cost_items().is_empty(), "no blueprint besides the move");
    // (a plan that no longer holds: the moved end put on the other end, a piece of no length)
    a.w.net.move_plan.nodes.insert(nb, (0.0, 0.0, a.w.net.node_level[nb as usize]));
    let rows = a.blueprint_cost_items();
    assert!(rows.chunks_exact(7).any(|r| r[0] == 18.0), "{rows:?}");
    assert_ne!(a.construct_all(), 0, "refused");
    assert!(!a.issue_kinds().is_empty());
}

/// T-5591, T-5600: a point added on the piece whose end at M is M's lowest renames that end, which leaves M's axis as
/// it was (it is from where M's ends run). M, on its home piece (T-5861), keeps each platform beside the track it was on, and the line through M keeps standing at its stops (I2). Undoes to the bit.
#[test]
fn t5591_split_turning_station_round_keeps_its_platforms() {
    let Scene { mut a, nodes, xm, my } = scene(true);
    let [w, _, m, _, e] = nodes;
    let l = line(&mut a, &[w, m, e]);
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

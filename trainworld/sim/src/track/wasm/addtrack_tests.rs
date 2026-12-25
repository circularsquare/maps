use super::*;
use crate::track::compile::{WAY_AB, WAY_BA};
use crate::track::net::PlatformAt;
use crate::track::wasm::test_util::{api_rich, api_rich_side as api, at_node, draw_xo, ends, free, mid_of, node_near, scenes, tool_station};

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
    // Built case with a blueprint crossover on xm, then on my (T-7227).
    use crate::track::wasm::test_util::draw_xo;
    for rh in [true, false] {
        for host_idx in [0, 1] {
            let Scene { mut a, nodes: [w, x, _, y, _], xm, my, .. } =
                test_util::scenes::chain_with_tracks(api(rh), [4, 2, 2, 4], None);
            let wx = piece(&a, w, x, 4);
            assert_eq!(a.construct_all(), 0, "{}", a.issues());
            let host = [xm, my][host_idx];
            let (mx, _, _) = geom::pos_at(a.w.net.edge_pieces(host), a.w.net.edge_len[host as usize] * 0.5);
            draw_xo(&mut a, mx - 60.0, 2.0, mx + 60.0, -2.0);
            assert_eq!(a.w.net.edge_recs[host as usize].blueprint_nodes().len(), 2, "blueprint crossover on host");
            let mut twin = split_bp_twin(&a, rh);
            let fan = a.w.net.conns_at(y).to_vec();
            for (side, slot) in [(1, 0), (-1, 3)] {
                let way = a.w.net.slot_way(wx, slot);
                let old = a.w.net.conns_at(x).to_vec();
                let pick_a = stretches_between(&a, x, y);
                let pick_t = stretches_between(&twin, x, y);
                let price = a.preview_add_track(&pick_a, side);
                let t_price = twin.preview_add_track(&pick_t, side);
                assert!((price[0] - t_price[0]).abs() < 1e-6, "rh={rh} host={host_idx} side={side}: price {price:?} vs twin {t_price:?}");
                assert_eq!(a.add_track(&pick_a, side), 0, "{}", a.issues());
                assert_eq!(twin.add_track(&pick_t, side), 0, "{}", twin.issues());
                let net = &a.w.net;
                let stretches = stretches_between(&a, x, y);
                assert!(stretches.len() >= 4, "rh={rh} host={host_idx}: host split at crossover");
                for &e in &stretches {
                    assert_eq!(net.slot_way(e, slot), way, "rh={rh} host={host_idx} side={side}: piece {e} way");
                }
                let at_y = stretches.iter().copied().find(|&e| net.edge_b[e as usize] == y).expect("stretch at y");
                assert_eq!(net.edge_recs[at_y as usize].recs()[slot].join[1], Join::Loose, "rh={rh} host={host_idx} side={side}: far end loose");
                assert_eq!(net.conns_at(y), fan.as_slice(), "rh={rh} host={host_idx} side={side}: fan at y unchanged");
                assert_eq!(net.conns_at(x).len(), old.len() + 1, "rh={rh} host={host_idx} side={side}: one new join at x");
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
    // Built case with a blueprint crossover on a double between singles (T-7227).
    use crate::track::wasm::test_util::draw_xo;
    let Scene { mut a, nodes: [_, x, _, y, _], my, .. } =
        test_util::scenes::chain_with_tracks(api(true), [1, 2, 2, 1], None);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let (mx, _, _) = geom::pos_at(a.w.net.edge_pieces(my), a.w.net.edge_len[my as usize] * 0.5);
    draw_xo(&mut a, mx - 60.0, 2.0, mx + 60.0, -2.0);
    assert_eq!(a.w.net.edge_recs[my as usize].blueprint_nodes().len(), 2);
    let mut twin = split_bp_twin(&a, true);
    let old_x = a.w.net.conns_at(x).to_vec();
    let old_y = a.w.net.conns_at(y).to_vec();
    let pick_a = stretches_between(&a, x, y);
    let pick_t = stretches_between(&twin, x, y);
    assert_eq!(a.add_track(&pick_a, 1), 0, "{}", a.issues());
    assert_eq!(twin.add_track(&pick_t, 1), 0, "{}", twin.issues());
    let stretches = stretches_between(&a, x, y);
    let at_x = stretches.iter().copied().find(|&e| a.w.net.edge_a[e as usize] == x).unwrap();
    let at_y = stretches.iter().copied().find(|&e| a.w.net.edge_b[e as usize] == y).unwrap();
    assert_eq!(a.w.net.edge_recs[at_x as usize].recs()[0].join[0], Join::Loose, "near outer end loose");
    assert_eq!(a.w.net.edge_recs[at_y as usize].recs()[0].join[1], Join::Loose, "far outer end loose");
    assert_eq!(a.w.net.conns_at(x), old_x.as_slice(), "near joint pairs kept");
    assert_eq!(a.w.net.conns_at(y), old_y.as_slice(), "far joint pairs kept");
    assert_eq!(a.w.net.conns_at(x), twin.w.net.conns_at(x));
    assert_eq!(a.w.net.conns_at(y), twin.w.net.conns_at(y));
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
    t7345_crossovers_left_alone();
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
    (0..recs.n() as usize).map(|s| (recs.slot_off_m(s).own_line_m() * 100.0).round() as i16).collect()
}

pub(super) fn drawn_cm(a: &TrackApi, e: u32, mid: f64) -> Vec<i16> {
    a.w.net.edge_recs[e as usize].recs().iter()
        .map(|r| (a.w.net.track_off_at(e, r.key, mid).own_line_m() * 100.0).round() as i16).collect()
}

/// T-5591, T-5600: a point added on the piece whose end at M is M's lowest renames that end, which leaves M's axis as
/// it was (it is from where M's ends run). M, on its home piece (T-5861), keeps each platform beside the track it was on, and the line through M keeps standing at its stops (I2). Undoes to the bit.
#[test]
fn t5591_split_turning_station_round_keeps_its_platforms() {
    let Scene { mut a, nodes, stations: [st_w, st_e], xm, my } = test_util::scenes::chain(api(true), Some(400.0));
    let [_, _, m, _, _] = nodes;
    let st = StationData { platform: 200, name: "S".into(), named: false, built: false, off: false, upgrades: 0, berth: None, day: 0, one: 0, fare: 0, own: String::new(), road: None, at: Default::default(), id: None };
    crate::track::tests::set_old_station(&mut a.w, m, st);
    a.w.reload_with(false, true);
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

#[test]
fn t7175_platform_plus_lays_the_box() {
    use crate::track::addtrack::STATION_TRIM_MARGIN_M;
    let mut a = api(true);
    let r = a.add_route(&ends(free(0.0, 0.0), free(4000.0, 0.0)), &[], 2, false);
    assert_eq!(r, 0, "{}", a.issues());
    let e = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e)).unwrap();
    let (x0, y0, _) = geom::pos_at(a.w.net.edge_pieces(e), 400.0);
    let (xm, ym, _) = geom::pos_at(a.w.net.edge_pieces(e), 2000.0);
    let (x1, y1, _) = geom::pos_at(a.w.net.edge_pieces(e), 3600.0);
    assert_eq!(a.add_station_as(3, e, x0, y0, 200, "A".into(), super::stations::TEMPLATE_SIDE, 2, x0, y0), 0, "{}", a.issues());
    assert_eq!(a.add_station_as(3, e, xm, ym, 200, "M".into(), super::stations::TEMPLATE_SIDE, 2, xm, ym), 0, "{}", a.issues());
    assert_eq!(a.add_station_as(3, e, x1, y1, 200, "B".into(), super::stations::TEMPLATE_SIDE, 2, x1, y1), 0, "{}", a.issues());
    let st = |a: &TrackApi, name: &str| {
        (0..a.w.net.node_count() as u32).find(|&n| a.w.net.node_ok(n) && a.w.net.station_data(n).is_some_and(|d| d.name == name)).unwrap()
    };
    let (sa, sm, sb) = (st(&a, "A"), st(&a, "M"), st(&a, "B"));
    let l = line(&mut a, &[sa, sm, sb]);
    assert!(a.w.net.check_line(l).is_ok());

    let reach = a.w.net.platform_reach(sm);
    let want_len = 2.0 * (reach + STATION_TRIM_MARGIN_M);
    let saved_before = a.save();
    let before = a.blueprint_cost();
    let _ = a.w.svc.take_changed();
    let preview = a.preview_add_platform_track(sm, -1);
    assert!(a.w.svc.take_changed().is_empty(), "preview must not mark lines changed");
    assert_eq!(&preview[1..3], &[1.0, 1.0], "{preview:?} {}", a.issues());
    assert_eq!(a.add_platform_track(sm, -1), 0, "{}", a.issues());
    assert!((a.blueprint_cost() - before - preview[0]).abs() < 1e-6, "preview equals edit cost (R36)");

    let net = &a.w.net;
    let (mid_e, _) = net.anchor_of(sm).unwrap();
    assert!((net.edge_len[mid_e as usize] - want_len).abs() < 1e-3, "box length {}, want {want_len}", net.edge_len[mid_e as usize]);
    assert_eq!(net.edge_tracks[mid_e as usize], 3);
    // New track is on the right (slot 2): both ends loose with no partner.
    let new_rec = net.edge_recs[mid_e as usize].recs()[2];
    assert_eq!(new_rec.join, [Join::Loose; 2]);
    assert!(!net.has_track_partner(mid_e, 0, 2));
    assert!(!net.has_track_partner(mid_e, 1, 2));
    // Original two tracks stay joined across both cuts, and the line still routes cleanly.
    for slot in 0..2 {
        assert!(net.has_track_partner(mid_e, 0, slot), "orig slot {slot} joined at a");
        assert!(net.has_track_partner(mid_e, 1, slot), "orig slot {slot} joined at b");
    }
    assert!(net.check_line(l).is_ok());
    assert_eq!(a.undo(), 0, "{}", a.issues());
    assert_eq!(a.save(), saved_before, "undo restores exact state");
}

#[test]
fn t7175_node_station_box_joins_its_halves() {
    use crate::track::addtrack::STATION_TRIM_MARGIN_M;
    let mut s = test_util::scenes::joint_station();
    let mid = s.mid;
    let joint = s.a.w.net.edge_b[s.xm as usize];
    let reach = s.a.w.net.platform_reach(mid);
    let want_half = reach + STATION_TRIM_MARGIN_M;
    let before = s.a.blueprint_cost();
    let preview = s.a.preview_add_platform_track(mid, 1);
    assert_eq!(&preview[1..3], &[1.0, 1.0], "{preview:?} {}", s.a.issues());
    assert_eq!(s.a.add_platform_track(mid, 1), 0, "{}", s.a.issues());
    assert!((s.a.blueprint_cost() - before - preview[0]).abs() < 1e-6, "preview equals edit cost (R36)");

    let net = &s.a.w.net;
    let ports = net.node_ports[joint as usize].ends();
    assert_eq!(ports.len(), 2);
    let (e0, w0) = (ports[0] >> 1, (ports[0] & 1) as usize);
    let (e1, w1) = (ports[1] >> 1, (ports[1] & 1) as usize);
    assert!((net.edge_len[e0 as usize] - want_half).abs() < 1e-3, "e0 len {}", net.edge_len[e0 as usize]);
    assert!((net.edge_len[e1 as usize] - want_half).abs() < 1e-3, "e1 len {}", net.edge_len[e1 as usize]);
    assert_eq!(net.edge_tracks[e0 as usize], 4);
    assert_eq!(net.edge_tracks[e1 as usize], 4);
    // New track (slot 0 on both) joins across `joint`, and its outer ends are loose.
    assert_eq!(net.track_partner(e0, w0, 0), Some((e1, w1, 0)));
    assert_eq!(net.edge_recs[e0 as usize].recs()[0].join[1 - w0], Join::Loose);
    assert_eq!(net.edge_recs[e1 as usize].recs()[0].join[1 - w1], Join::Loose);
    assert!(!net.has_track_partner(e0, 1 - w0, 0));
    assert!(!net.has_track_partner(e1, 1 - w1, 0));
    assert!(net.check_line(s.line).is_ok());

    // Reversed joint (b-to-b at M): both anchor-at-joint and ported old_node_station keep the same physical side
    // across M, join their halves at M, leave outer ends loose, and match preview cost (R36).
    use crate::track::wasm::test_util::{at_node, old_node_station, scenes::piece_between};
    for as_ported in [false, true] {
        let mut a = api(true);
        assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(1000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
        let m = node_near(&a, 1000.0, 0.0);
        assert_eq!(a.add_route(&ends(free(2000.0, 0.0), at_node(&a, m)), &[], 2, false), 0, "{}", a.issues());
        let st = if as_ported {
            old_node_station(&mut a, m, 200, "Rev");
            m
        } else {
            tool_station(&mut a, m, 200, "Rev")
        };
        let e0 = piece_between(&a, node_near(&a, 0.0, 0.0), m);
        let e1 = piece_between(&a, node_near(&a, 2000.0, 0.0), m);
        assert_eq!(a.w.net.edge_b[e0 as usize], m);
        assert_eq!(a.w.net.edge_b[e1 as usize], m);

        let before = a.blueprint_cost();
        let preview = a.preview_add_platform_track(st, 1);
        assert_eq!(&preview[1..3], &[1.0, 1.0], "as_ported={as_ported}: {preview:?} {}", a.issues());
        assert_eq!(a.add_platform_track(st, 1), 0, "as_ported={as_ported}: {}", a.issues());
        assert!((a.blueprint_cost() - before - preview[0]).abs() < 1e-6, "as_ported={as_ported}: preview equals edit cost (R36)");
        let net = &a.w.net;
        let ports = net.node_ports[m as usize].ends();
        assert_eq!(ports.len(), 2);
        let (p0, w0) = (ports[0] >> 1, (ports[0] & 1) as usize);
        let (p1, w1) = (ports[1] >> 1, (ports[1] & 1) as usize);
        assert_eq!(net.edge_tracks[p0 as usize], 3);
        assert_eq!(net.edge_tracks[p1 as usize], 3);
        let (north0, north1) = if net.node_x[net.edge_a[p0 as usize] as usize] < net.node_x[m as usize] { (0, 2) } else { (2, 0) };
        assert_eq!(net.track_partner(p0, w0, north0), Some((p1, w1, north1)), "as_ported={as_ported}: reversed halves must join on the same physical side");
        assert_eq!(net.edge_recs[p0 as usize].recs()[north0].join[1 - w0], Join::Loose);
        assert_eq!(net.edge_recs[p1 as usize].recs()[north1].join[1 - w1], Join::Loose);
    }
}

#[test]
fn t7175_cut_too_near_an_end_goes_to_it() {
    use crate::track::addtrack::STATION_TRIM_MARGIN_M;
    let mut a = api(true);
    // Two double pieces meeting at a plain joint at x = 1000. Place a 200 m anchor so its right box end
    // (mid + 100 + 4) lands 3 m before the joint (< CUT_ROOM_M = 7 m), so it snaps to the joint with no refusal.
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(1000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    let j = node_near(&a, 1000.0, 0.0);
    assert_eq!(a.add_route(&ends(test_util::at_node(&a, j), free(2000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    let e0 = test_util::scenes::piece_between(&a, node_near(&a, 0.0, 0.0), j);
    let mid_s = 1000.0 - (100.0 + STATION_TRIM_MARGIN_M + 3.0);
    let (x, y, _) = geom::pos_at(a.w.net.edge_pieces(e0), mid_s);
    assert_eq!(a.add_station_as(3, e0, x, y, 200, "Near".into(), super::stations::TEMPLATE_SIDE, 2, x, y), 0, "{}", a.issues());
    let sm = (0..a.w.net.node_count() as u32).find(|&n| a.w.net.node_ok(n) && a.w.net.anchor_of(n).is_some()).unwrap();

    assert_eq!(a.add_platform_track(sm, 1), 0, "{}", a.issues());
    let net = &a.w.net;
    let (box_e, _) = net.anchor_of(sm).unwrap();
    assert_eq!(net.edge_b[box_e as usize], j, "box end within CUT_ROOM_M snaps to joint j");
    assert_eq!(net.edge_recs[box_e as usize].recs()[0].join, [Join::Loose; 2]);
}

#[test]
fn t7175_short_hop_past_joint_does_not_spread_whole_piece() {
    use crate::track::wasm::test_util::{at_node, scenes::piece_between};
    let mut a = api(true);
    // Two 1000 m double pieces meeting at plain joint j (x=1000). A 200 m anchor sits 100.5 m before j, so its
    // platform walk crosses onto e1 with hop window (0, 3.5) (< CUT_ROOM_M = 7 m). That short hop must be dropped
    // rather than spilling across all of e1.
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(1000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    let j = node_near(&a, 1000.0, 0.0);
    assert_eq!(a.add_route(&ends(at_node(&a, j), free(2000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    let e0 = piece_between(&a, node_near(&a, 0.0, 0.0), j);
    let e1 = piece_between(&a, j, node_near(&a, 2000.0, 0.0));
    let (x, y, _) = geom::pos_at(a.w.net.edge_pieces(e0), 1000.0 - 100.5);
    assert_eq!(a.add_station_as(3, e0, x, y, 200, "Hop".into(), super::stations::TEMPLATE_SIDE, 2, x, y), 0, "{}", a.issues());
    let sm = (0..a.w.net.node_count() as u32).find(|&n| a.w.net.node_ok(n) && a.w.net.anchor_of(n).is_some()).unwrap();

    assert_eq!(a.add_platform_track(sm, 1), 0, "{}", a.issues());
    let net = &a.w.net;
    assert_eq!(net.edge_tracks[e1 as usize], 2, "next piece e1 must stay 2 tracks (short hop dropped)");
    let (box_e, _) = net.anchor_of(sm).unwrap();
    assert_eq!(net.edge_b[box_e as usize], j, "box ends cleanly at joint j");
    assert_eq!(net.edge_tracks[box_e as usize], 3);
    assert_eq!(net.edge_recs[box_e as usize].recs()[0].join, [Join::Loose; 2]);
}

#[test]
fn t7175_ramp_box_end_uses_nudged_cut() {
    use crate::track::addtrack::STATION_TRIM_MARGIN_M;
    let mut a = api(true);
    // 2000 m double piece with a level transition (underground -> ground) at its right end: a 200 m anchor placed so
    // its right box end (mid + 104 m) falls right on the ramp edge where split_plan refuses, while nudging 1-2.5 m
    // toward the platform splits cleanly instead of running to the piece end.
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(2000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    let e = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e)).unwrap();
    let nb = a.w.net.edge_b[e as usize];
    // Raise node B to elevated (level 1), creating a ramp at the right end of `e`.
    let (bx, by) = (a.w.net.node_x[nb as usize], a.w.net.node_y[nb as usize]);
    assert_eq!(a.set_node(nb, bx, by, 1.0, false), 0, "{}", a.issues());
    // Find the start of the ramp (first chainage s where split_plan refuses) and place the anchor so mid + 104 lands
    // 1.5 m inside the ramp (refused at exact s, accepted when nudged back 2.0 m).
    let ramp_start = (200..1950).map(|s| s as f64).find(|&s| a.w.net.split_plan(e, s).is_err()).expect("ramp on e");
    let mid_s = ramp_start + 1.5 - (100.0 + STATION_TRIM_MARGIN_M);
    let (x, y, _) = geom::pos_at(a.w.net.edge_pieces(e), mid_s);
    assert_eq!(a.add_station_as(3, e, x, y, 200, "Ramp".into(), super::stations::TEMPLATE_SIDE, 2, x, y), 0, "{}", a.issues());
    let sm = (0..a.w.net.node_count() as u32).find(|&n| a.w.net.node_ok(n) && a.w.net.anchor_of(n).is_some()).unwrap();
    assert!(a.w.net.split_plan(e, mid_s + 100.0 + STATION_TRIM_MARGIN_M).is_err(), "exact box end is on ramp");

    assert_eq!(a.add_platform_track(sm, -1), 0, "{}", a.issues());
    let net = &a.w.net;
    let (box_e, _) = net.anchor_of(sm).unwrap();
    let want_len = 2.0 * (100.0 + STATION_TRIM_MARGIN_M);
    assert!((net.edge_len[box_e as usize] - want_len).abs() <= 2.5 + 1e-3, "box len {} should be nudged within 2.5 m of {want_len}, not run to piece end", net.edge_len[box_e as usize]);
    assert_eq!(net.edge_tracks[box_e as usize], 3);
}

fn t7345_crossovers_left_alone() {
    use crate::track::wasm::test_util::{draw_xo, scenes};

    for (built, built_xo) in [(false, false), (true, true), (true, false)] {
        let scenes::Straight { mut a, stations } = scenes::straight(2, 4000.0, &[(800.0, "W"), (3200.0, "E")]);
        a.set_auto_crossovers(false);
        if built && !built_xo {
            assert_eq!(a.construct_all(), 0, "{}", a.issues());
        }
        draw_xo(&mut a, 1080.0, 2.0, 1200.0, -2.0);
        draw_xo(&mut a, 2800.0, 2.0, 2920.0, -2.0);
        let id = line(&mut a, &stations);
        if built_xo {
            assert_eq!(a.construct_all(), 0, "{}", a.issues());
        }
        let status0 = (a.line_broken(id), a.w.svc.lines[id as usize].running);
        assert!(!status0.0, "built={built}: line should start unbroken");

        let mut all: Vec<u32> = (0..a.w.net.edge_count() as u32).filter(|&e| a.w.net.edge_ok(e)).collect();
        let (xos, mut main): (Vec<u32>, Vec<u32>) = all.iter().copied().partition(|&e| a.w.net.edge_recs[e as usize].is_crossover());
        assert_eq!(xos.len(), 2, "built={built}: two crossovers");
        if built && !built_xo {
            assert_eq!(main.len(), 1, "built={built}: blueprint crossovers leave built host unsplit");
            assert_eq!(a.w.net.edge_recs[main[0] as usize].blueprint_nodes().len(), 4, "built={built}: 4 blueprint nodes on host");
        } else {
            assert!(main.len() >= 3, "built={built}: main pieces split at crossovers");
        }

        let xo_before: Vec<_> = xos.iter().map(|&e| (e, a.w.net.edge_recs[e as usize].clone(), a.w.net.edge_cost[e as usize])).collect();

        // Picked alone: refused with Crossover and nothing changes.
        let xo0 = xos[0];
        let p_xo = a.preview_add_track(&[xo0], 0);
        assert_eq!(p_xo, vec![-1.0, 0.0, 0.0], "built={built}");
        assert_eq!(a.issue_kinds(), "AddTrack:Crossover", "built={built}");
        assert_ne!(a.add_track(&[xo0], 0), 0, "built={built}");
        assert_eq!(a.issue_kinds(), "AddTrack:Crossover", "built={built}");
        assert_eq!(a.w.net.edge_recs[xo0 as usize], xo_before[0].1, "built={built}");

        // Two adds with crossovers in the pick: crossovers untouched and uncharged, line status kept.
        let main_double: f64 = main.iter().map(|&e| a.w.net.edge_cost[e as usize]).sum();
        let check_marks = |a: &TrackApi, main: &[u32]| {
            assert!(xos.iter().all(|&e| a.edge_crossover(e)));
            assert!(main.iter().all(|&e| !a.edge_crossover(e)));
        };
        check_marks(&a, &main);
        for want in [3u8, 4] {
            let main_cost0: f64 = main.iter().map(|&e| a.w.net.edge_cost[e as usize]).sum();
            let bp0 = a.blueprint_cost();
            let p_main = a.preview_add_track(&main, 0);
            let p = a.preview_add_track(&all, 0);
            assert_eq!(p, p_main, "built={built} want={want}: crossovers add nothing to preview");
            assert_eq!(p.len(), 3, "built={built} want={want}: {p:?}");
            assert!(p[0] > 0.0, "built={built} want={want}: {p:?}");
            assert_eq!(&p[1..3], &[main.len() as f64, main.len() as f64], "built={built} want={want}: {p:?}");
            assert_eq!(a.add_track(&all, 0), 0, "built={built} want={want}: {}", a.issues());
            if built && !built_xo {
                all = (0..a.w.net.edge_count() as u32).filter(|&e| a.w.net.edge_ok(e)).collect();
                main = all.iter().copied().filter(|&e| !a.w.net.edge_recs[e as usize].is_crossover()).collect();
                assert!(main.len() >= 3, "built={built} want={want}: add_track splits host at blueprint nodes");
            }
            check_marks(&a, &main);
            for &e in &main {
                assert_eq!(a.w.net.edge_tracks[e as usize], want, "built={built} edge {e}");
            }
            for (e, rec0, cost0) in &xo_before {
                assert_eq!(&a.w.net.edge_recs[*e as usize], rec0, "built={built} want={want} xo {e} record changed");
                assert_eq!(a.w.net.edge_cost[*e as usize], *cost0, "built={built} want={want} xo {e} cost changed");
                let net = &a.w.net;
                for end in [0, 1] {
                    let node = net.end_node(*e, end);
                    let mut added = net.node_ports[node as usize].ends().iter().copied().filter(|p| main.contains(&(p >> 1))).map(|p| {
                        let edge = p >> 1;
                        let slot = net.edge_recs[edge as usize].slot_of(want - 1).unwrap() as usize;
                        (edge, (p & 1) as usize, slot)
                    });
                    let (edge, at, slot) = added.next().unwrap();
                    assert_eq!(net.track_partner(edge, at, slot), Some(added.next().unwrap()), "xo {e} end {end} want={want}");
                }
            }
            let main_rise: f64 = main.iter().map(|&e| a.w.net.edge_cost[e as usize]).sum::<f64>() - main_cost0;
            assert!((main_rise - 0.4 * main_double).abs() < 1e-5, "built={built} want={want}: main rise {main_rise} vs 0.4 * {main_double}");
            assert!((a.blueprint_cost() - bp0 - p[0]).abs() < 1e-5, "built={built} want={want}: bp rise vs preview");
            assert_eq!((a.line_broken(id), a.w.svc.lines[id as usize].running), status0, "built={built} want={want}: line status changed");
        }
    }

    // Crossover picked first: side follows the first picked piece's direction (both same-way and reversed).
    for (rev_xo, want_slot) in [(false, 0usize), (true, 2usize)] {
        let scenes::Straight { mut a, .. } = scenes::straight(2, 4000.0, &[]);
        a.set_auto_crossovers(false);
        if rev_xo {
            draw_xo(&mut a, 1200.0, -2.0, 1080.0, 2.0);
        } else {
            draw_xo(&mut a, 1080.0, 2.0, 1200.0, -2.0);
        }
        let xo = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e) && a.w.net.edge_recs[e as usize].is_crossover()).unwrap();
        let main = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e) && !a.w.net.edge_recs[e as usize].is_crossover()).unwrap();
        assert_eq!(a.same_way(xo, main), !rev_xo, "rev_xo={rev_xo}");
        assert_eq!(a.add_track(&[xo, main], 1), 0, "rev_xo={rev_xo}: {}", a.issues());
        assert_eq!(new_keys(&a, main, &[0, 1]), vec![(2, want_slot)], "rev_xo={rev_xo}: side should follow leading crossover");
        assert!(a.w.net.edge_recs[xo as usize].is_crossover() && a.w.net.edge_tracks[xo as usize] == 1);
    }
}

fn split_bp_twin(a: &TrackApi, rh: bool) -> TrackApi {
    let mut twin = api(rh);
    assert!(twin.load(&a.save()), "{}", twin.issues());
    twin.set_cash(a.cash());
    let nodes: Vec<u32> = twin.w.net.dedges.bp_hosts.keys().copied().collect();
    if !nodes.is_empty() {
        let ops = twin.w.net.planned_splits(nodes);
        assert!(twin.w.commit_local(Op::Batch(ops)).is_ok(), "twin planned_splits");
        twin.settle_owed();
    }
    twin
}

fn stretches_between(a: &TrackApi, x: u32, y: u32) -> Vec<u32> {
    let net = &a.w.net;
    let lo = net.node_x[x as usize].min(net.node_x[y as usize]);
    let hi = net.node_x[x as usize].max(net.node_x[y as usize]);
    (0..net.edge_count() as u32)
        .filter(|&e| {
            net.edge_ok(e) && !net.edge_recs[e as usize].is_crossover() && {
                let mx = 0.5 * (net.node_x[net.edge_a[e as usize] as usize] + net.node_x[net.edge_b[e as usize] as usize]);
                mx > lo && mx < hi
            }
        })
        .collect()
}

fn rail_samples(a: &TrackApi) -> Vec<(i64, i64)> {
    let net = &a.w.net;
    let mut pts = vec![];
    for e in 0..net.edge_count() as u32 {
        if !net.edge_ok(e) || net.edge_recs[e as usize].is_crossover() { continue; }
        for r in net.edge_recs[e as usize].recs() {
            let rail = net.rail(e, r.key);
            let len = rail.len();
            let steps = (len / 25.0).ceil().max(1.0) as usize;
            for i in 0..=steps {
                let (x, y, _) = rail.pos_at(len * i as f64 / steps as f64);
                pts.push(((x * 100.0).round() as i64, (y * 100.0).round() as i64));
            }
        }
    }
    pts.sort_unstable();
    pts.dedup();
    pts
}

#[test]
fn t7227_a_cut_host_edits_as_its_split_twin() {
    use crate::track::wasm::test_util::{draw_xo, scenes};

    // 1. Straight built track with island stations on each side of a drawn crossover and a running line.
    let scenes::Straight { mut a, stations } = scenes::straight(2, 4000.0, &[(300.0, "W"), (3700.0, "E")]);
    let h0 = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e)).unwrap();
    assert_eq!(a.add_station_as(3, h0, 1300.0, 0.0, 200, "M1".into(), super::stations::TEMPLATE_ISLAND, 2, 1300.0, 0.0), 0, "{}", a.issues());
    let st_w = a.last_stations()[0];
    assert_eq!(a.add_station_as(3, h0, 2700.0, 0.0, 200, "M2".into(), super::stations::TEMPLATE_ISLAND, 2, 2700.0, 0.0), 0, "{}", a.issues());
    let st_e = a.last_stations()[0];
    let l = line(&mut a, &[stations[0], st_w, st_e, stations[1]]);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    a.settle_owed();
    assert!(a.w.svc.lines[l as usize].running && !a.line_broken(l), "running line before crossover");
    a.set_auto_crossovers(false);
    draw_xo(&mut a, 1940.0, 2.0, 2060.0, -2.0);
    let host = (0..a.w.net.edge_count() as u32)
        .find(|&e| a.w.net.edge_ok(e) && !a.w.net.edge_recs[e as usize].blueprint_nodes().is_empty())
        .expect("host with blueprint nodes");
    assert_eq!(a.w.net.edge_recs[host as usize].blueprint_nodes().len(), 2);
    assert_eq!(a.w.net.anchor_of(st_w).map(|x| x.0), Some(host), "near island on host");
    assert_eq!(a.w.net.anchor_of(st_e).map(|x| x.0), Some(host), "far island on host");
    let before_save = a.save();
    let mut twin = split_bp_twin(&a, true);

    // Add track: drawn rails and edit_impact equal the twin's.
    let pick_a: Vec<u32> = (0..a.w.net.edge_count() as u32).filter(|&e| a.w.net.edge_ok(e) && !a.w.net.edge_recs[e as usize].is_crossover()).collect();
    let pick_t: Vec<u32> = (0..twin.w.net.edge_count() as u32).filter(|&e| twin.w.net.edge_ok(e) && !twin.w.net.edge_recs[e as usize].is_crossover()).collect();
    assert_eq!(a.add_track(&pick_a, 1), 0, "{}", a.issues());
    assert_eq!(twin.add_track(&pick_t, 1), 0, "{}", twin.issues());
    assert_eq!(a.edit_impact(), twin.edit_impact(), "edit_impact matches twin");
    assert_eq!(rail_samples(&a), rail_samples(&twin), "drawn rails after add_track match twin");
    let edited_save = a.save();

    // Undo gives the first save with its nodes on the host; redo gives the edited save.
    assert_eq!(a.undo(), 0, "{}", a.issues());
    assert_eq!(a.save(), before_save, "undo restores save with blueprint nodes on host");
    assert_eq!(a.redo(), 0, "{}", a.issues());
    assert_eq!(a.save(), edited_save, "redo restores edited save");

    // Remove the far station from the unsplit-host state: rails equal the twin's.
    assert_eq!(a.undo(), 0, "{}", a.issues());
    let mut twin_rm = split_bp_twin(&a, true);
    assert_eq!(a.remove_station(st_e), 0, "{}", a.issues());
    assert_eq!(twin_rm.remove_station(st_e), 0, "{}", twin_rm.issues());
    assert_eq!(rail_samples(&a), rail_samples(&twin_rm), "drawn rails after remove_station match twin");

    // 2. Built single with a blueprint branch, made double: the line's routes equal the twin's.
    let scenes::Straight { mut a, stations } = scenes::straight(1, 3000.0, &[(500.0, "W"), (2500.0, "E")]);
    let l1 = line(&mut a, &stations);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    a.settle_owed();
    let h1 = (0..a.w.net.edge_count() as u32)
        .find(|&e| a.w.net.edge_ok(e) && a.w.net.project(e, 1500.0, 0.0).1 < 1.0 && a.w.net.edge_len[e as usize] > 500.0)
        .expect("single piece at 1500");
    let (h1_a, h1_b) = (a.w.net.edge_a[h1 as usize], a.w.net.edge_b[h1 as usize]);
    let br = [2.0, h1 as f64, 1500.0, 0.0, 0.0, 0.0, 0.0, 2100.0, 600.0, 0.0];
    assert_eq!(a.add_route(&br, &[], 1, false), 0, "{}", a.issues());
    assert_eq!(a.w.net.edge_recs[h1 as usize].blueprint_nodes().len(), 1);
    let mut twin1 = split_bp_twin(&a, true);
    let save1 = a.save();
    assert!(a.load(&save1), "{}", a.issues());
    let pick_t1: Vec<u32> = stretches_between(&twin1, h1_a, h1_b)
        .into_iter()
        .filter(|&e| twin1.w.net.node_y[twin1.w.net.edge_a[e as usize] as usize].abs() < 1.0
            && twin1.w.net.node_y[twin1.w.net.edge_b[e as usize] as usize].abs() < 1.0)
        .collect();
    assert_eq!(pick_t1.len(), 2, "both halves of h1 only");
    assert_eq!(a.add_track(&[h1], 1), 0, "{}", a.issues());
    assert_eq!(twin1.add_track(&pick_t1, 1), 0, "{}", twin1.issues());
    for &e in &pick_t1 {
        assert_eq!(a.w.net.edge_tracks[e as usize], 2, "cut world doubled piece {e}");
        assert_eq!(twin1.w.net.edge_tracks[e as usize], 2, "twin doubled piece {e}");
    }
    assert_eq!(a.w.net.line_path(l1), twin1.w.net.line_path(l1), "forward path matches twin");
    assert_eq!(a.w.net.back_path(l1), twin1.w.net.back_path(l1), "back path matches twin");
    assert_eq!(a.w.net.line_runs(l1), twin1.w.net.line_runs(l1), "line runs match twin");

    // 3. Moved built crossing past a blueprint crossover is not charged twice (MovePlanBefore.old_crossings_built).
    let mut a = api(true);
    let r_h: Vec<f64> = free(0.0, 0.0).iter().chain(free(4000.0, 0.0).iter()).copied().collect();
    let r_v: Vec<f64> = free(2500.0, -1000.0).iter().chain(free(2500.0, 1000.0).iter()).copied().collect();
    assert_eq!(a.add_route(&r_h, &[], 2, false), 0, "{}", a.issues());
    assert_eq!(a.add_route(&r_v, &[], 2, false), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    a.settle_owed();
    draw_xo(&mut a, 1200.0, 2.0, 1320.0, -2.0);
    let ns = node_near(&a, 2500.0, -1000.0);
    let mut twin_mp = split_bp_twin(&a, true);
    assert_eq!(a.move_node(ns, 2510.0, -1000.0), 0, "{}", a.issues());
    assert_eq!(twin_mp.move_node(ns, 2510.0, -1000.0), 0, "{}", twin_mp.issues());
    let cash_a0 = a.cash();
    let cash_t0 = twin_mp.cash();
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert_eq!(twin_mp.construct_all(), 0, "{}", twin_mp.issues());
    let spent_a = cash_a0 - a.cash();
    let spent_t = cash_t0 - twin_mp.cash();
    assert!((spent_a - spent_t).abs() < 1e-4, "moved built crossing charge {spent_a} vs twin {spent_t}");

    // 4. Direct check of a b-to-a added run and joints past / at the cut.
    use crate::track::ends::LaidEnds;
    use crate::track::world::TrackRemap;
    let mut laid = LaidEnds {
        added: vec![vec![(5, true, 2)]],
        joints: vec![(5, 120.0, 0), (5, 300.0, 0), (5, 300.0, 1), (5, 450.0, 1)],
        ..Default::default()
    };
    let cut2 = TrackRemap::Split { edge: 5, new_edge: 12, len1: 300.0, c: 0, before: 1, shift: 1 };
    let cut1 = TrackRemap::Split { edge: 5, new_edge: 11, len1: 200.0, c: 0, before: 0, shift: 0 };
    laid.follow_cut(&cut2);
    laid.follow_cut(&cut1);
    assert_eq!(laid.added, vec![vec![(12, true, 2), (11, true, 2), (5, true, 2)]]);
    assert_eq!(laid.joints, vec![(5, 120.0, 0), (12, 0.0, 0), (11, 100.0, 1), (12, 150.0, 1)]);
}

/// The pieces along y = 0, west to east.
fn mains(a: &TrackApi) -> Vec<u32> {
    let net = &a.w.net;
    let on_axis = |n: u32| net.node_y[n as usize].abs() < 1.0;
    let mut v: Vec<u32> = (0..net.edge_count() as u32)
        .filter(|&e| net.edge_ok(e) && !net.edge_recs[e as usize].is_crossover() && on_axis(net.edge_a[e as usize]) && on_axis(net.edge_b[e as usize]))
        .collect();
    let mid = |e: u32| net.node_x[net.edge_a[e as usize] as usize] + net.node_x[net.edge_b[e as usize] as usize];
    v.sort_by(|&p, &q| mid(p).total_cmp(&mid(q)));
    v
}

#[track_caller]
fn edits_as_split_twin(mut a: TrackApi, undoable: bool, edit: impl Fn(&mut TrackApi) -> u32) {
    let save = a.save();
    assert!(a.load(&save), "{}", a.issues());
    a.set_cash(1e9);
    assert!(!a.w.net.dedges.bp_hosts.is_empty(), "a host left whole at its blueprint node");
    let before = a.save();
    let mut twin = split_bp_twin(&a, true);
    assert_eq!(edit(&mut twin), 0, "split twin: {}", twin.issue_kinds());
    // (kept for the end, so a lost track shows by its rails first)
    let (r, breaks) = TrackApi::collect_breaks(|| edit(&mut a));
    assert_eq!(r, 0, "whole host: {}", a.issue_kinds());
    let (got, want) = (rail_samples(&a), rail_samples(&twin));
    let only = |p: &[(i64, i64)], q: &[(i64, i64)]| p.iter().filter(|v| !q.contains(v)).take(6).copied().collect::<Vec<_>>();
    assert!(got == want, "drawn rails differ from the split twin's: only here {:?}, only there {:?} (cm), {} and {} pieces refused", only(&got, &want), only(&want, &got), a.last_skipped(), twin.last_skipped());
    if undoable {
        let after = a.save();
        assert_eq!(a.undo(), 0, "{}", a.issues());
        assert!(a.save() == before, "undo restores the whole host");
        assert_eq!(a.redo(), 0, "{}", a.issues());
        assert!(a.save() == after, "redo restores the edit");
    }
    assert!(breaks.is_empty(), "rails as the split twin's, but: {breaks:?}");
}

/// A built double 0..4000 with stations at 1000 and 3000 on one piece.
fn built_double() -> (TrackApi, Vec<u32>) {
    let scenes::Straight { mut a, stations } = scenes::straight(2, 4000.0, &[(1000.0, "W"), (3000.0, "E")]);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    a.settle_owed();
    a.set_auto_crossovers(false);
    (a, stations)
}

fn double_with_crossover() -> (TrackApi, Vec<u32>) {
    let (mut a, stations) = built_double();
    draw_xo(&mut a, 1940.0, 2.0, 2060.0, -2.0);
    (a, stations)
}

/// A blueprint single leaving the built track along y = 0 at `x`.
fn draw_branch(a: &mut TrackApi, x: f64) {
    let host = scenes::piece_near(a, x, 0.0);
    let route = ends([2.0, host as f64, x, 0.0, 0.0], free(x + 600.0, 600.0));
    assert_eq!(a.add_route(&route, &[], 1, false), 0, "{}", a.issues());
}

fn single_with_branch(x: f64) -> TrackApi {
    let scenes::Straight { mut a, .. } = scenes::straight(1, 3000.0, &[]);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    draw_branch(&mut a, x);
    a
}

fn place_side_station(a: &mut TrackApi) -> u32 {
    let e = scenes::piece_near(a, 1000.0, 0.0);
    a.add_station_as(3, e, 1000.0, 0.0, 120, "M".into(), super::stations::TEMPLATE_SIDE, 2, 1000.0, 0.0)
}

/// A flyover drawn south off a built double at 1000, a branch leaving north at `branch`; how many stayed flat. The main
/// can stay whole here, so only the rails off it are compared with the split twin's.
fn flyover_as_split_twin(branch: f64) -> u32 {
    let scenes::Straight { mut a, .. } = scenes::straight(2, 5000.0, &[]);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    draw_branch(&mut a, branch);
    assert!(!a.w.net.dedges.bp_hosts.is_empty(), "a host left whole at its blueprint node");
    let mut twin = split_bp_twin(&a, true);
    let draw = |a: &mut TrackApi| {
        let host = scenes::piece_near(a, 1000.0, 0.0);
        a.set_route_ramp(true);
        let r = a.add_route(&ends([2.0, host as f64, 1000.0, 0.0, 0.0], free(3500.0, -1500.0)), &[], 2, true);
        a.set_route_ramp(false);
        assert_eq!(r, 0, "{}", a.issues());
        let off_main: Vec<_> = rail_samples(a).into_iter().filter(|p| p.1.abs() > 300).collect();
        (a.route_flyovers_flat(), off_main)
    };
    let (got, want) = (draw(&mut a), draw(&mut twin));
    assert!(got == want, "{} and {} flat, {} and {} samples off the main", got.0, want.0, got.1.len(), want.1.len());
    got.0
}

#[test]
fn t7389_edits_near_blueprint_node_keep_all_track() {
    let cases: [(&str, fn()); 16] = [
        ("windows neither snap nor merge across a branch", || {
            let kept = |x: f64, windows: fn(f64) -> Vec<(f64, f64)>| {
                let a = single_with_branch(x);
                let e = scenes::piece_near(&a, 1000.0, 0.0);
                let (_, at) = a.w.net.next_blueprint_node(e, 0.0, true).expect("a host left whole");
                assert!((at - x).abs() < 0.5, "branch at {at}");
                assert_eq!(crate::track::loops::merge_windows(&a.w.net, e, windows(at)), windows(at), "branch at {at}");
            };
            kept(1500.0, |n| vec![(n - 100.0, n), (n + 8.0, n + 100.0)]);
            kept(2994.0, |n| vec![(n - 100.0, n)]);
            kept(6.0, |n| vec![(n, n + 100.0)]);
        }),
        ("platform track", || {
            let (a, st) = double_with_crossover();
            edits_as_split_twin(a, true, |a| a.add_platform_track(st[0], 1));
        }),
        ("passing tracks", || {
            let (a, st) = double_with_crossover();
            edits_as_split_twin(a, true, |a| a.add_passing_tracks(&st));
        }),
        ("passing tracks reaching a crossover", || {
            let (mut a, st) = built_double();
            draw_xo(&mut a, 1090.0, 2.0, 1190.0, -2.0);
            edits_as_split_twin(a, true, |a| a.add_passing_tracks(&st[..1]));
        }),
        ("passing tracks stopping between a crossover and a branch", || {
            let (mut a, st) = built_double();
            draw_xo(&mut a, 1120.0, 2.0, 1220.0, -2.0);
            draw_branch(&mut a, 1230.0);
            edits_as_split_twin(a, true, |a| a.add_passing_tracks(&st[..1]));
        }),
        ("rebuild between stations", || {
            let (a, _) = double_with_crossover();
            edits_as_split_twin(a, false, |a| {
                let (mut edges, mut parts) = (vec![], vec![]);
                for e in mains(a) {
                    let from = a.w.net.node_x[a.w.net.edge_a[e as usize] as usize];
                    let marks = a.part_marks(e);
                    let mut at: Vec<f64> = marks[1..].iter().map(|s| from + s).collect();
                    at.insert(0, from);
                    at.push(from + marks[0]);
                    for (k, w) in at.windows(2).enumerate() {
                        if (1000.0..3000.0).contains(&((w[0] + w[1]) / 2.0)) {
                            edges.push(e);
                            parts.push(k as u32);
                        }
                    }
                }
                a.rebuild_parts(&edges, &parts, &[], 99.0, 2, 0)
            });
        }),
        ("double to single past passing stations", || {
            let (mut a, _) = built_double();
            // (away from the middle, where the track beside a piece chooses the side it keeps, `roomier_left`)
            draw_branch(&mut a, 2400.0);
            // (a one-way branch would keep the split twin's west half double, `single_refusal`)
            let branch = a.route_pieces[0];
            assert_eq!(a.set_edge_oneway(branch, 3), 0, "{}", a.issues());
            edits_as_split_twin(a, false, |a| a.rebuild_pieces(&mains(a), &[], 99.0, 0, 1));
        }),
        ("one track of a stretch deleted", || {
            let (a, _) = double_with_crossover();
            edits_as_split_twin(a, false, |a| a.delete_track_parts(&[scenes::piece_near(a, 500.0, 0.0)], &[0], &[0]));
        }),
        ("passing loop far from a branch", || edits_as_split_twin(single_with_branch(1500.0), true, place_side_station)),
        ("passing loop reaching past a branch", || edits_as_split_twin(single_with_branch(1083.0), true, place_side_station)),
        ("passing loop ending just short of a branch", || edits_as_split_twin(single_with_branch(1088.0), true, place_side_station)),
        ("passing loop lengthened to a branch", || {
            let scenes::Straight { mut a, .. } = scenes::straight(1, 3000.0, &[]);
            assert_eq!(place_side_station(&mut a), 0, "{}", a.issues());
            let m = a.last_stations()[0];
            assert_eq!(a.construct_all(), 0, "{}", a.issues());
            draw_branch(&mut a, 1110.0);
            edits_as_split_twin(a, false, |a| a.set_station_props(m, 200, "M".into()));
        }),
        ("platform lengthened on a loop with a branch", || {
            use super::offset_tests::{assert_rails_kept, snapshot_rails};
            let mut a = api_rich();
            for (from, to) in [(0.0, 900.0), (1300.0, 3000.0)] {
                assert_eq!(a.add_route(&ends(free(from, 0.0), free(to, 0.0)), &[], 1, false), 0, "{}", a.issues());
            }
            let [west, east] = [900.0, 1300.0].map(|x| at_node(&a, node_near(&a, x, 0.0)));
            assert_eq!(a.add_route(&ends(west, east), &[], 2, false), 0, "{}", a.issues());
            assert_eq!(place_side_station(&mut a), 0, "{}", a.issues());
            let m = a.last_stations()[0];
            assert_eq!(a.construct_all(), 0, "{}", a.issues());
            draw_branch(&mut a, 1200.0);
            assert!(crate::track::loops::on_loop(&a.w.net, m, false) && !a.w.net.dedges.bp_hosts.is_empty());
            let before = snapshot_rails(&a.w.net, 2.0);
            // The west end wants more loop. A piece with a branch on it takes no joins, so the loop stays as it is,
            // whether the longer platform is laid or refused.
            let (_, breaks) = TrackApi::collect_breaks(|| a.set_station_props(m, 180, "M".into()));
            assert_rails_kept("longer platform", &a.w.net, &before, 1.0);
            assert!(breaks.is_empty(), "{breaks:?}");
        }),
        ("flyover off built track", || assert_eq!(flyover_as_split_twin(4500.0), 0, "laid, not flat")),
        ("flyover with a branch just ahead", || { flyover_as_split_twin(1300.0); }),
        ("single merged onto a tail", || {
            let scenes::Chain { mut a, nodes, .. } = scenes::chain_with_tracks(api_rich(), [2, 1, 1, 1], None);
            assert_eq!(a.construct_all(), 0, "{}", a.issues());
            a.set_route_join(&[]);
            draw_branch(&mut a, 3000.0);
            edits_as_split_twin(a, true, |a| {
                let tail = scenes::piece_near(a, 2400.0, 0.0);
                a.add_route(&ends(at_node(a, nodes[1]), [2.0, tail as f64, 2400.0, 0.0, 0.0]), &[], 1, false)
            });
        }),
    ];
    // Each on its own thread, so one lost track doesn't hide the others.
    let failed: Vec<&str> = cases.into_iter().filter(|c| std::thread::spawn(c.1).join().is_err()).map(|c| c.0).collect();
    assert!(failed.is_empty(), "{failed:?}");
}

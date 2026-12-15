//! T-4038: one track of an intact double reversed or made two-way (`set_tracks_way`), spread along that track to the
//! branch points, its lines moved or the edit refused naming one, and undone exactly; the piece then drawn track by
//! track.

use crate::track::wasm::test_util::lay_piece;
use crate::track::net::PathEntry;
use super::*;
use crate::track::compile::{WAY_AB, WAY_BA};
use crate::track::net::{path_dir, path_edge};
use crate::track::wasm::test_util::{api_rich_side as api, at_node, ends, free, node_near, plat_of, scenes};

fn check_flip(a: &mut TrackApi, edge: u32, slots: &[u8], ways: &[u8], expected: &[(u32, u32)]) -> Vec<f64> {
    check_ways(a, &vec![edge; slots.len()], slots, ways, expected)
}

fn check_ways(a: &mut TrackApi, edges: &[u32], slots: &[u8], ways: &[u8], expected: &[(u32, u32)]) -> Vec<f64> {
    let before: Vec<_> = (0..a.w.net.line_count() as u32).map(|l| a.w.net.line_runs(l).clone()).collect();
    let rows = a.track_way_effects(edges, slots, ways);
    assert_eq!(a.set_tracks_way(edges, slots, ways), 0, "{}", a.issues());
    let mut named: Vec<_> = rows.chunks_exact(3).filter(|r| r[1] == 2.0).map(|r| (r[0] as u32, r[2] as u32)).collect();
    named.sort_unstable();
    let mut actual = vec![];
    for (i, old) in before.iter().enumerate() {
        let l = i as u32;
        let new = a.w.net.line_runs(l);
        for st in crate::track::runs::stops_moved(old, new) {
            actual.push((l, st));
        }
    }
    actual.sort_unstable();
    assert_eq!(named, actual, "{before:?} -> {:?}", a.w.net.line_runs);
    let mut wanted = expected.to_vec();
    wanted.sort_unstable();
    assert_eq!(named, wanted, "slots {slots:?} ways {ways:?}: {before:?} -> {:?}", a.w.net.line_runs);
    rows
}

#[test]
fn t6474_double_permissions() {
    let s = scenes::double_line();
    let mut a = s.a;
    let ways = a.w.net.slot_ways(s.main);
    for (slot, way) in [(0, 3), (1, 3), (1, ways[1]), (0, ways[0])] {
        check_flip(&mut a, s.main, &[slot], &[way], &[]);
    }
}

#[test]
fn t6474_platform_swaps() {
    let mut d = scenes::double_line();
    let ways = d.a.w.net.slot_ways(d.main);
    check_flip(&mut d.a, d.main, &[0, 1], &[ways[1], ways[0]], &[]);

    let mut q = scenes::four_track();
    let platforms = |a: &TrackApi| a.w.net.line_runs(q.local).each_ref().map(|run| {
        run.iter().find(|s| s.serves == q.st_b).unwrap().place.unwrap()
    });
    let [p, r] = platforms(&q.a);
    assert_ne!(p, r);
    // Reversing just the middle piece leaves the turnbacks facing the wrong way.
    let net = &q.a.w.net;
    let (mut edges, mut slots, mut ways) = (vec![], vec![], vec![]);
    for e in (0..net.edge_count() as u32).filter(|&e| net.edge_ok(e)) {
        for (slot, way) in net.slot_ways(e).into_iter().enumerate() {
            if way == 3 { continue; }
            edges.push(e);
            slots.push(slot as u8);
            ways.push(3 - way);
        }
    }
    let rows = check_ways(&mut q.a, &edges, &slots, &ways, &[]);
    assert!(runs(&q.a, q.local) && runs(&q.a, q.express), "{rows:?} {edges:?} {ways:?}");
    assert_eq!(platforms(&q.a), [r, p], "{rows:?} {ways:?}");
    assert!(rows.chunks_exact(3).any(|row| row == [q.local as f64, 1.0, 0.0]), "{rows:?}");
}

#[test]
fn t6474_ring_moves() {
    for together in [true, false] {
        let mut s = scenes::double_ring();
        let stops = [s.st_a, s.st_b, s.st_c, s.st_d, s.st_a];
        let l = line(&mut s.a, &stops);
        assert_eq!(s.a.set_line_one_way(l, true), 0);
        let e = scenes::piece_near(&s.a, 0.0, 1500.0);
        let ways = s.a.w.net.slot_ways(e);
        if !together {
            let path = s.a.w.net.line_path(l).iter().find(|&&p| path_edge(p) == e).unwrap();
            let used = s.a.w.net.edge_recs[e as usize].slot_of(crate::track::net::path_key(*path)).unwrap();
            check_flip(&mut s.a, e, &[1 - used], &[3], &[]);
        }
        let old = s.a.w.net.line_runs(l).clone();
        let mut expected = vec![(l, s.st_b), (l, s.st_c), (l, s.st_d)];
        // The closing station occurs twice. An unknown place there can match either platform.
        let ends: Vec<_> = old[0].iter().filter(|x| x.serves == s.st_a).map(|x| x.place).collect();
        if ends.iter().all(Option::is_some) && ends.first() == ends.last() {
            expected.push((l, s.st_a));
        }
        check_flip(&mut s.a, e, &[0, 1], &[ways[1], ways[0]], &expected);
    }
}

#[test]
fn t6474_express_track() {
    let mut s = scenes::four_track();
    let a = &mut s.a;
    let net = &a.w.net;
    let key = |l| crate::track::net::path_key(*net.line_path(l).last().unwrap());
    let express = key(s.express);
    let recs = &net.edge_recs[s.main as usize];
    let slot = recs.slot_of(express).unwrap();
    let way = net.slot_way(s.main, slot as usize);
    if key(s.local) == express {
        let side = net.arrive_side(*net.line_path(s.local).last().unwrap()).unwrap();
        let other = recs.recs()[(slot ^ 1) as usize].key;
        assert_eq!(a.platform_stop(s.local, s.st_c, side as u32, other as u32), 0, "{}", a.issues());
    }
    let report = a.removal_report(&[s.main], &[slot], &[], &[], u32::MAX);
    assert_eq!(report[0], 0.0);
    let mut i = 1;
    while i < report.len() {
        assert_ne!(report[i] as u32, s.local, "{report:?}");
        i += 5 + report[i + 4] as usize;
    }
    check_flip(a, s.main, &[slot], &[3 - way], &[(s.express, s.st_a), (s.express, s.st_c)]);
}

#[test]
fn t6474_platform_edit() {
    use crate::track::world::Impact;
    let mut s = scenes::four_track();
    let mid = s.st_b;
    let net = &mut s.a.w.net;
    let path = net.line_path(s.local).to_vec();
    let at = net.line_runs(s.local)[0].iter().position(|x| x.node == mid).unwrap();
    let stop = net.line_runs(s.local)[0][at];
    // A stale Auto pick, as in t5676: removing it settles the stop onto the track the line already uses.
    let stale = net.side_places(mid, stop.side).into_iter().find(|&p| Some(p) != stop.place).unwrap();
    net.line_runs[s.local as usize][0][at].place = Some(stale);
    let mut d = net.station_data(mid).unwrap();
    d.at.0.retain(|p| p.place() != stale);
    assert_eq!(s.a.run_station_platform_edit(mid, d, false), 0, "{}", s.a.issues());
    assert_eq!(s.a.w.net.line_path(s.local), path);
    assert_eq!(s.a.w.net.line_runs(s.local)[0][at].place, stop.place);
    assert_eq!(s.a.edit_impact(), [s.local as f64, Impact::StopMoved as u8 as f64, mid as f64]);
}

#[test]
fn t6474_removed_stop() {
    let mut s = scenes::four_track();
    let mid = s.st_b;
    let mut d = s.a.w.net.station_data(mid).unwrap();
    let place = s.a.w.net.line_runs(s.local)[0].iter().find(|s| s.node == mid).unwrap().place.unwrap();
    d.at.0.retain(|p| p.place() != place);
    assert_eq!(s.a.run_station_platform_edit(mid, d, false), 0, "{}", s.a.issues());
    assert!(!s.a.w.net.line_stops(s.local).contains(&mid));
    assert_eq!(s.a.edit_impact(), [s.local as f64, crate::track::world::Impact::LostStop as u8 as f64, mid as f64]);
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
    a.set_auto_crossovers(false);
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(2000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    for k in 1..4 {
        let from = node_near(&a, 2000.0 * k as f64, 0.0);
        assert_eq!(a.add_route(&ends(at_node(&a, from), free(2000.0 * (k + 1) as f64, 0.0)), &[], 2, false), 0, "{}", a.issues());
    }
    let [w, x, m, y, e] = [0, 1, 2, 3, 4].map(|k| node_near(&a, 2000.0 * k as f64, 0.0));
    let bow_y = if right_hand { 400.0 } else { -400.0 };
    assert_eq!(a.add_route(&ends(at_node(&a, x), at_node(&a, y)), &[4000.0, bow_y, 0.0, 0.0], 1, false), 0, "{}", a.issues());
    for n in [w, e] {
        let (px, py) = (a.w.net.node_x[n as usize], a.w.net.node_y[n as usize]);
        assert_eq!(a.add_station(1, n, px, py, 200, "S".into()), 0, "{}", a.issues());
    }
    let bypass = piece(&a, x, y, 1);
    assert_eq!(a.set_edge_oneway(bypass, 3), 0, "{}", a.issues());
    let (xm, my) = (piece(&a, x, m, 2), piece(&a, m, y, 2));
    Scene { a, w, e, xm, my, bypass }
}

/// T-6146: the bypass meets one track; crossovers on W - X and Y - E plus two-way approaches carry the other direction.
fn scene_with_crossovers(right_hand: bool) -> Scene {
    let mut s = scene(right_hand);
    let x = s.a.w.net.end_node(s.xm, 0);
    let y = s.a.w.net.end_node(s.my, 1);
    let (wx, ye) = (piece(&s.a, s.w, x, 2), piece(&s.a, y, s.e, 2));
    for (edge, x1, x2) in [(wx, 1000.0, 1200.0), (ye, 6800.0, 7000.0)] {
        s.a.set_route_join(&[x1, 2.0, x2, -2.0]);
        assert_eq!(s.a.add_route(&ends([2.0, edge as f64, x1, 2.0, 0.0], [2.0, edge as f64, x2, -2.0, 0.0]), &[], 1, false), 0, "{}", s.a.issues());
        let (n1, n2) = (node_near(&s.a, x1, 0.0), node_near(&s.a, x2, 0.0));
        s.a.set_route_join(&[x1, -2.0, x2, 2.0]);
        assert_eq!(s.a.add_route(&ends(at_node(&s.a, n1), at_node(&s.a, n2)), &[], 1, false), 0, "{}", s.a.issues());
    }
    s.a.set_route_join(&[]);
    let (x_in, y_out) = (piece(&s.a, node_near(&s.a, 1200.0, 0.0), x, 2), piece(&s.a, y, node_near(&s.a, 6800.0, 0.0), 2));
    for app in [x_in, y_out] {
        let west_s = slot(&s.a, app, WAY_BA);
        assert_eq!(s.a.set_tracks_way(&[app], &[west_s], &[3]), 0, "{}", s.a.issues());
    }
    s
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
        let named: Vec<(u32, bool)> = fx.chunks(3).map(|c| (c[0] as u32, c[1] == 1.0)).collect();
        assert!(named.contains(&(east, true)) && named.contains(&(west, true)), "both lines move, neither refuses: {named:?}");
        let rows = a.dry(true, |a| a.set_tracks_way(&[xm], &[s], &[WAY_AB])).rows;
        assert_eq!(a.set_tracks_way(&[xm], &[s], &[WAY_AB]), 0, "{}", a.issues());
        assert_eq!(a.edit_impact(), crate::track::world::impact_triples(&rows), "trial impact matches committed impact");
        for p in [xm, my] {
            assert_eq!(a.w.net.slot_ways(p), [WAY_AB, WAY_AB], "both tracks east (rh {rh})");
            assert!(a.w.net.edge_recs[p as usize].recs().iter().all(|r| r.partner.is_none()), "A A has no pairs");
        }
        for l in [east, west] {
            assert!(runs(&a, l), "line {l} runs (rh {rh})");
        }
        let edges_of = |p: &[PathEntry]| p.iter().map(|&e| path_edge(e)).collect::<Vec<_>>();
        assert_eq!(edges_of(a.w.net.line_path(east)), edges_of(&paths.0), "out east as before");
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

/// T-6111 (replaces T-4949): the westbound track of X - M reversed pairs at junction X only with its own rank across
/// (no cross-rank pair or compiled move between W - X and X - M, and no lead along either); the other track keeps what
/// it had; an undo gives back every byte.
#[test]
fn t6111_a_track_reversed_past_a_junction_pairs_rank_to_rank() {
    for rh in [true, false] {
        let Scene { mut a, w, xm, .. } = scene(rh);
        let x = a.w.net.end_node(xm, 0);
        let wx = piece(&a, w, x, 2);
        let mine = |a: &TrackApi, s: usize| a.w.net.edge_recs[xm as usize].recs()[s].end[0];
        let across = |a: &TrackApi| -> Vec<u32> {
            let p = &a.w.net.node_ports[x as usize];
            let side = p.side[p.find(xm, 0).unwrap()];
            a.w.net.node_ends(x).into_iter().filter(|e| p.side[e.at.port as usize] != side).map(|e| e.at.id).collect()
        };
        let paired = |a: &TrackApi, id: u32| across(a).into_iter().filter(|&o| a.w.net.conns_at(x).contains(&(id.min(o), id.max(o)))).count();
        let (west, east) = (slot(&a, xm, WAY_BA) as usize, slot(&a, xm, WAY_AB) as usize);
        assert_eq!(across(&a).len(), 2);
        assert!(mine(&a, west) != 0, "X has ids since the bypass was drawn");
        let before = (a.save(), paired(&a, mine(&a, east)));
        assert_eq!(paired(&a, mine(&a, west)), 1, "drawn to one track across (rh {rh})");
        assert_eq!(a.set_tracks_way(&[xm], &[west as u8], &[WAY_AB]), 0, "{}", a.issues());
        assert_eq!(paired(&a, mine(&a, west)), 1, "the reversed track pairs with its own rank across only (rh {rh})");
        assert_eq!(paired(&a, mine(&a, east)), before.1, "the other keeps its pairs");
        // No compiled move at X joins different ranks of W-X and X-M.
        let p = &a.w.net.node_ports[x as usize];
        let nt = a.w.net.node_compiled(x);
        let rank_of = |port: u8, pos: f32| nt.ends.iter().filter(|e| e.port == port && e.pos < pos).count();
        for &(ia, ib) in &nt.moves {
            let (ea, eb) = (nt.ends[ia as usize], nt.ends[ib as usize]);
            let (pa, pb) = (p.end[ea.port as usize] >> 1, p.end[eb.port as usize] >> 1);
            if (pa == wx && pb == xm) || (pa == xm && pb == wx) {
                assert_eq!(rank_of(ea.port, ea.pos), rank_of(eb.port, eb.pos), "no cross-rank move between W-X and X-M (rh {rh})");
            }
        }
        // `leads_at` at X returns no lead along W-X or X-M between the two doubles.
        let leads: Vec<_> = a.w.net.leads_at(&[wx, xm]).into_iter().filter(|l| l.node == x && (l.piece == wx || l.piece == xm) && (l.single == wx || l.single == xm)).collect();
        assert!(leads.is_empty(), "no crossing lead between W-X and X-M at X (rh {rh}): {leads:?}");
        assert_eq!(a.undo(), 0, "{}", a.issues());
        assert_eq!(a.save(), before.0, "undone exactly (rh {rh})");
    }
}

/// T-6146 (R13): reversing or making two-way the far track of W - X past an unlinked bypass branch at X (both `Auto`
/// and `Join::Left`) reaches `branch_track` through `way_conns` -> `connector(.., false)` and leaves the bypass paired
/// with only the one track of W - X it was drawn on; no compiled move or lead connects the far track to the bypass,
/// I6 stays clean, and undo gives back every byte.
#[test]
fn t6146_a_track_reversed_past_a_branch_keeps_the_single_on_its_track() {
    use crate::track::tracks::Join;
    for rh in [true, false] {
        let side_join = if rh { Join::Left } else { Join::Right };
        for join in [Join::Auto, side_join] {
            let Scene { mut a, w, xm, bypass, .. } = scene(rh);
            let x = a.w.net.end_node(xm, 0);
            let wx = piece(&a, w, x, 2);
            let bid = a.w.net.edge_recs[bypass as usize].recs()[0].end[0];
            let paired_wx = |a: &TrackApi| -> Vec<usize> {
                (0..2)
                    .filter(|&s| {
                        let oid = a.w.net.edge_recs[wx as usize].recs()[s].end[1];
                        a.w.net.conns_at(x).contains(&(bid.min(oid), bid.max(oid)))
                    })
                    .collect()
            };
            let initial = paired_wx(&a);
            assert_eq!(initial.len(), 1, "drawn onto one track of W-X (rh {rh}): {initial:?}");
            let met = initial[0];
            let other = 1 - met;
            // Clear Join::Link so Auto's connector reaches `off_track` -> `branch_track`.
            let mut bd = a.w.net.edge_data(bypass).unwrap();
            bd.tracks.recs_mut()[0].join[0] = join;
            assert_eq!(a.run(lay_piece(&a.w.net, bypass, bd)), 0, "{}", a.issues());
            assert_ne!(a.w.net.end_join(bypass << 1), Join::Link, "reaches branch_track (rh {rh}, {join:?})");
            // Stop rule: Auto (`branch_track`) must agree with T-5121's drawn track `met`.
            {
                let net = &a.w.net;
                let p = &net.node_ports[x as usize];
                let ends = net.node_ends(x);
                let at: Vec<_> = ends.iter().map(|e| e.at).collect();
                let auto = net.connector(x, p, &at, false);
                let bi = ends.iter().position(|e| e.edge == bypass).unwrap();
                let auto_wx: Vec<usize> = (0..2)
                    .filter(|&s| auto(bi, ends.iter().position(|e| e.edge == wx && e.slot == s).unwrap()))
                    .collect();
                assert_eq!(auto_wx, vec![met], "branch_track matches T-5121's pair (rh {rh}, {join:?})");
            }
            let other_key = a.w.net.edge_recs[wx as usize].recs()[other].key;
            let before = a.save();
            let check = |a: &TrackApi, step: &str| {
                assert_eq!(paired_wx(a), vec![met], "{step}: bypass keeps only its drawn track (rh {rh}, {join:?})");
                assert_eq!(a.w.net.joined_ends(bypass, 0, 0), vec![(wx, 1, met)], "{step}: joined_ends sees only the drawn track (rh {rh}, {join:?})");
                let p = &a.w.net.node_ports[x as usize];
                let nt = a.w.net.node_compiled(x);
                for &(ia, ib) in &nt.moves {
                    let (ea, eb) = (nt.ends[ia as usize], nt.ends[ib as usize]);
                    let (pa, pb) = (p.end[ea.port as usize] >> 1, p.end[eb.port as usize] >> 1);
                    let is_other = |e: u32, t: crate::track::compile::TrackId| e == wx && a.w.net.track(t).key == other_key;
                    assert!(
                        !((is_other(pa, ea.track) && pb == bypass) || (pa == bypass && is_other(pb, eb.track))),
                        "{step}: no compiled move between W-X's far track and bypass (rh {rh}, {join:?})"
                    );
                }
                let leads: Vec<_> = a.w.net.leads_at(&[wx, xm, bypass]).into_iter().filter(|l| l.node == x && (l.piece == bypass || l.single == bypass)).collect();
                assert!(leads.is_empty(), "{step}: no lead on bypass at X (rh {rh}, {join:?}): {leads:?}");
                assert!(a.w.net.off_track_pairs(x).is_empty(), "{step}: I6 clean at X (rh {rh}, {join:?})");
            };
            let cur = a.w.net.slot_ways(wx)[other];
            let rev = if cur == WAY_AB { WAY_BA } else { WAY_AB };
            assert_eq!(a.set_tracks_way(&[wx], &[other as u8], &[rev]), 0, "{}", a.issues());
            check(&a, "reversed");
            assert_eq!(a.set_tracks_way(&[wx], &[other as u8], &[3]), 0, "{}", a.issues());
            check(&a, "two-way");
            assert_eq!(a.undo(), 0, "{}", a.issues());
            assert_eq!(a.undo(), 0, "{}", a.issues());
            assert_eq!(a.save(), before, "undone exactly (rh {rh}, {join:?})");
        }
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
        assert_eq!(fx, [l as f64, 0.0, 0.0], "named, with no way");
        // T-5417: succeeds and reports Broken; undo restores
        assert_eq!(a.set_tracks_way(&[xm], &[s], &[WAY_AB]), 0, "{}", a.issues());
        assert!(a.line_broken(l));
        assert_eq!(a.edit_impact(), vec![l as f64, 1.0, 0.0]);
        assert_eq!(a.undo(), 0);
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

/// T-4770: a station on the traced segment, the terminus W, takes its platforms by slot on the tracks they served
/// (it was refused while platforms by the axis served one track each way); two-way shares a way too.
#[test]
fn t4038_a_station_on_the_segment_takes_its_platforms_by_slot() {
    let Scene { mut a, w, .. } = scene(true);
    let x = node_near(&a, 2000.0, 0.0);
    let wx = piece(&a, w, x, 2);
    let before = a.save();
    assert_eq!(a.set_tracks_way(&[wx], &[slot(&a, wx, WAY_BA)], &[WAY_AB]), 0, "{}", a.issues());
    assert!(a.w.net.by_track(w) && a.w.net.node_platforms(w).count() == 2);
    assert_eq!(a.undo(), 0, "{}", a.issues());
    assert_eq!(a.save(), before);
    assert_eq!(a.set_tracks_way(&[wx], &[0], &[3]), 0, "{}", a.issues());
    assert!(a.w.net.by_track(w));
}

/// A A, mirrored (B A) and one track two-way, each saved and loaded: the same records, paths and bytes.
#[test]
fn t4038_own_ways_survive_a_save_and_load() {
    for rh in [true, false] {
        let Scene { mut a, w, e, xm, my, .. } = scene_with_crossovers(rh);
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

/// Direction changes preserve cash and built value through undo and redo.
#[test]
fn t4520_a_way_set_on_built_track_is_free() {
    let Scene { mut a, xm, bypass, .. } = scene(true);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let (cash, built) = (a.cash(), a.costs()[1]);
    let s = slot(&a, xm, WAY_BA);
    for _ in 0..3 {
        assert_eq!(a.set_tracks_way(&[xm], &[s], &[WAY_AB]), 0, "{}", a.issues());
        assert_eq!(a.w.net.slot_ways(xm), [WAY_AB, WAY_AB]);
        assert!((a.costs()[1] - built).abs() < 1e-6, "A A has the same value as A B");
        assert_eq!(a.cash(), cash, "the way is free");
        assert_eq!(a.undo(), 0, "{}", a.issues());
        assert_eq!(a.cash(), cash, "and its undo");
        assert!((a.costs()[1] - built).abs() < 1e-6);
        assert_eq!(a.redo(), 0, "{}", a.issues());
        assert_eq!(a.cash(), cash, "and its redo");
        assert!((a.costs()[1] - built).abs() < 1e-6);
        assert_eq!(a.undo(), 0, "{}", a.issues());
    }
    assert_eq!(a.set_edge_oneway(bypass, 1), 0, "{}", a.issues());
    assert_eq!(a.cash(), cash, "single track's way too");
}

/// T-4765, T-5164: a home-end station at M, both pieces there losing a track:
/// under the unified per-track removal rule, M keeps its platform tracks on a 4 m stub each side while the outer
/// track drops to single track; undo gives back every byte.
#[test]
fn t4765_a_home_end_station_keeps_its_platforms_when_a_track_goes() {
    use crate::track::net::{PlatformAt, StationData, Where};
    let Scene { mut a, xm, my, .. } = scene(true);
    let m = node_near(&a, 4000.0, 0.0);
    let at: crate::track::net::PlatformsAt = [WAY_AB, WAY_BA]
        .into_iter()
        .map(|w| {
            let s = slot(&a, xm, w);
            let key = a.w.net.edge_recs[xm as usize].recs()[s as usize].key;
            PlatformAt::On { piece: xm, key, along: Where::End(1), face: 0 }
        })
        .collect();
    let st = StationData { platform: 200, name: "M".into(), named: false, built: false, off: false, upgrades: 0, berth: None, day: 0, one: 0, fare: 0, own: String::new(), road: None, at, id: None };
    assert_eq!(a.run(Op::Station { node: m, data: Some(st) }), 0, "{}", a.issues());
    assert!(a.w.net.by_track(m));
    let before = a.save();
    assert_eq!(a.delete_tracks(&[xm, my], &[0, 0]), 0, "{}", a.issues());
    assert_eq!((a.w.net.by_track(m), a.w.net.node_platforms(m).count()), (true, 2), "both platforms kept on 2-track stub");
    for &c in a.w.net.node_ports[m as usize].ends() {
        let e = c >> 1;
        assert_eq!(a.w.net.edge_tracks[e as usize], 2, "stub at M stays 2-track");
        assert!((a.w.net.edge_len[e as usize] - 104.0).abs() < 3.0, "stub length ~104 m: {}", a.w.net.edge_len[e as usize]);
    }
    assert_eq!(a.undo(), 0, "{}", a.issues());
    assert_eq!(a.save(), before);
}

/// The anchor at `mid` on piece `e`, its platforms at `at` (`one` as `StationData::one`).
fn anchor(a: &mut TrackApi, e: u32, mid: f64, one: u8, at: crate::track::net::PlatformsAt) -> u32 {
    let (px, py, _) = crate::track::geom::pos_at(a.w.net.edge_pieces(e), mid);
    let s = a.w.net.alloc_node();
    assert_eq!(a.run(Op::Node { id: s, data: Some(crate::track::net::NodeData { x: px, y: py, level: Lv::of(0), flying: false }) }), 0);
    let st = crate::track::net::StationData { platform: 200, name: "S".into(), named: false, built: false, off: false, upgrades: 0, berth: None, day: 0, one, fare: 0, own: String::new(), road: None, at, id: None };
    assert_eq!(a.run(Op::Station { node: s, data: Some(st) }), 0, "{}", a.issues());
    s
}

/// T-4765, T-4796: X - M made A A, an anchor on it with a platform on each track: trains running east stop at two
/// platforms, and passing tracks still go there (her 11-29: "if someone wants to add passing tracks they should be able
/// to"), one more track east outside the outermost east track; and the double running one way has return runs watched
/// (`any_one_way`), which plain doubles do not.
#[test]
fn t4765_an_aa_anchor_takes_passing_tracks() {
    use crate::track::net::{PlatformAt, Where};
    use crate::track::upgrades::PASSING;
    let Scene { mut a, xm, .. } = scene(true);
    assert!(!a.w.net.any_one_way(), "two-way doubles and two-way single track");
    assert_eq!(a.set_tracks_way(&[xm], &[slot(&a, xm, WAY_BA)], &[WAY_AB]), 0, "{}", a.issues());
    assert!(a.w.net.any_one_way(), "a double running east on both tracks");
    let keys: Vec<u8> = a.w.net.edge_recs[xm as usize].recs().iter().map(|r| r.key).collect();
    let s = anchor(&mut a, xm, 1000.0, 0, [0, 1].into_iter().map(|k| PlatformAt::On { piece: xm, key: keys[k], along: Where::Mid(1000.0), face: 0 }).collect());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert_eq!((a.w.net.served_ways(s), a.w.net.two_platforms_a_way(s)), (1, true), "east only, at both platforms");
    assert!(a.station_upgrade_cost(s, PASSING) > 0.0, "offered");
    assert_eq!(a.set_station_upgrade(&[s], PASSING, true), 0, "{}", a.issues());
    let e = a.w.net.anchor_of(s).unwrap().0;
    assert_eq!(a.w.net.slot_ways(e), vec![WAY_AB; 3], "one more east");
    assert_eq!(a.w.net.node_platforms(s).count(), 3, "a platform on it");
}

/// T-4765 / T-5773 (R41): a one-track anchor on the A A double near M, its platform on the track `anchor_at` would not
/// pick, its platform lengthened across the joint M (pieces stay separate): the platform stays on its track.
#[test]
fn t4765_a_lengthened_anchor_keeps_its_track() {
    use crate::track::net::{PlatformAt, PlatformsAt, Where};
    let Scene { mut a, xm, .. } = scene(true);
    assert_eq!(a.set_tracks_way(&[xm], &[slot(&a, xm, WAY_BA)], &[WAY_AB]), 0, "{}", a.issues());
    let s_mid = 1850.0;
    let laid = match a.w.net.anchor_at(xm, s_mid, 1).first() {
        Some(PlatformAt::On { key, .. }) => *key,
        x => panic!("{x:?}"),
    };
    let key = a.w.net.edge_recs[xm as usize].recs().iter().map(|r| r.key).find(|&k| k != laid).unwrap();
    let s = anchor(&mut a, xm, s_mid, 1, PlatformsAt(vec![PlatformAt::On { piece: xm, key, along: Where::Mid(s_mid), face: 0 }]));
    let len_before = a.w.net.edge_len[xm as usize];
    assert_eq!(a.set_station_props(s, 400, "S".into()), 0, "{}", a.issues());
    assert!((a.w.net.edge_len[xm as usize] - len_before).abs() < 1e-6, "R41: xm stays unjoined across M");
    assert_eq!(a.w.net.station_data(s).unwrap().at, PlatformsAt(vec![PlatformAt::On { piece: xm, key, along: Where::Mid(s_mid), face: 0 }]));
}

/// A station placed at M, the joint of X - M - Y, with what each of its platforms serves: on its home piece (T-5861).
fn station_at_m(a: &mut TrackApi, one: u8) -> u32 {
    use crate::track::net::StationData;
    let m = node_near(a, 4000.0, 0.0);
    let st = StationData { platform: 200, name: "M".into(), named: false, built: false, off: false, upgrades: 0, berth: None, day: 0, one, fare: 0, own: String::new(), road: None, at: Default::default(), id: None };
    assert_eq!(a.run(Op::Station { node: m, data: Some(st) }), 0, "{}", a.issues());
    assert!(a.w.net.home_end(m).is_some());
    m
}

/// T-4770: X - M - Y made A A through a station at M: its platforms stay by track, each on the track it served, the
/// station one way; undo gives back every byte.
#[test]
fn t4770_a_way_change_pins_a_node_station_and_undo_gives_it_back() {
    for rh in [true, false] {
        let Scene { mut a, xm, .. } = scene(rh);
        let m = station_at_m(&mut a, 0);
        let served = a.w.net.platform_ways(m);
        let before = a.save();
        assert_eq!(a.set_tracks_way(&[xm], &[slot(&a, xm, WAY_BA)], &[WAY_AB]), 0, "{}", a.issues());
        assert!(a.w.net.by_track(m), "by track (rh {rh})");
        let ids: Vec<_> = a.w.net.node_platforms(m).map(|x| x.0).collect();
        assert_eq!(ids, served.iter().map(|x| x.0).collect::<Vec<_>>(), "the same two platforms");
        assert_eq!((a.w.net.served_ways(m), a.w.net.two_platforms_a_way(m)), (1, true), "east only, at both");
        assert!(a.w.net.leg_stop(m) && a.w.net.way_limited(m), "a one-way station");
        // (T-4796: passing tracks are offered where a way stops at two platforms too; the quote leaves nothing behind)
        assert!(a.station_upgrade_cost(m, crate::track::upgrades::PASSING) > 0.0, "passing tracks offered");
        assert_eq!(a.undo(), 0, "{}", a.issues());
        assert_eq!(a.save(), before, "rh {rh}");
    }
}

/// T-4770: an anchor on X - M with a two-way line W - S - E stopping there, X - M - Y made A A: the line comes back
/// over the bypass, still running, and S is a one-way station with both platforms on their tracks.
#[test]
fn t4770_aa_through_an_anchor_with_a_two_way_line() {
    let Scene { mut a, w, e, xm, .. } = scene(true);
    let at = a.w.net.anchor_at(xm, 1000.0, 0);
    let s = anchor(&mut a, xm, 1000.0, 0, at.clone());
    let l = line(&mut a, &[w, s, e]);
    assert!(runs(&a, l) && !a.w.net.leg_stop(s));
    assert_eq!(a.set_tracks_way(&[xm], &[slot(&a, xm, WAY_BA)], &[WAY_AB]), 0, "{}", a.issues());
    assert!(runs(&a, l), "the line still runs");
    assert!(a.w.net.leg_stop(s) && a.w.net.way_limited(s), "every track east: a one-way station");
    assert_eq!(a.w.net.station_data(s).unwrap().at, at, "both platforms where they were");
}

/// T-4770 (choice 3): a one-track station on the westbound track, at M (on its home piece) and as an anchor, that track
/// reversed: its platform stays on its track, now serving trains east.
#[test]
fn t4770_a_one_track_platform_stays_through_a_way_change() {
    use crate::track::net::PlatformAt;
    for kind in ["node", "anchor"] {
        let Scene { mut a, xm, .. } = scene(true);
        let west = slot(&a, xm, WAY_BA);
        let west_key = a.w.net.edge_recs[xm as usize].recs()[west as usize].key;
        // one: the axis way (1 east, 2 west) its platform serves
        let s = if kind == "node" { station_at_m(&mut a, 2) } else {
            let at = a.w.net.anchor_at(xm, 1000.0, 2);
            anchor(&mut a, xm, 1000.0, 2, at)
        };
        assert_eq!(a.w.net.served_ways(s), 2, "{kind}: west");
        let before: Vec<_> = a.w.net.node_platforms(s).map(|x| x.0).collect();
        assert_eq!(a.set_tracks_way(&[xm], &[west], &[WAY_AB]), 0, "{}", a.issues());
        let d = a.w.net.station_data(s).unwrap();
        assert_eq!(d.one, 1, "{kind}: named for the way its track runs");
        assert_eq!(a.w.net.served_ways(s), 1, "{kind}: east");
        assert_eq!(a.w.net.node_platforms(s).map(|x| x.0).collect::<Vec<_>>(), before, "{kind}: the same platform");
        assert!(matches!(d.at.as_slice(), [PlatformAt::On { .. }]), "{kind}: {:?}", d.at);
        let t = a.w.net.piece_tracks(xm).find(|&t| a.w.net.track(t).key == west_key).unwrap();
        assert_eq!(a.w.net.platform_on(s, t), Some(before[0]), "{kind}: on its track");
    }
}

/// T-5861 (her 12-09 rule, in place of T-4877's move onto the wider piece): single track laid on west from W (it carries
/// on as double a little way, so J is where the double meets the single). A station placed on J stays on J, on its home
/// piece the double; with a line from a station west of J through J to E, W - X given a track that runs both ways, and
/// a track added on W - X up to J, each leave J on the joint on its home piece with both platforms, the line still
/// stopping there and running; undo gives back every byte.
#[test]
fn t5861_a_station_where_the_count_changes_stays_on_the_joint() {
    for rh in [true, false] {
        let Scene { mut a, w, .. } = scene(rh);
        assert_eq!(a.add_route(&ends(at_node(&a, w), free(-2000.0, 0.0)), &[], 1, false), 0, "{}", a.issues());
        let j = (0..a.w.net.node_count() as u32).find(|&k| a.w.net.node_ok(k) && counts_of(&a.w.net, k) == [1, 2]).unwrap();
        assert_eq!(a.run(Op::Station { node: w, data: None }), 0, "{}", a.issues());
        let before = a.save();
        let (px, py) = (a.w.net.node_x[j as usize], a.w.net.node_y[j as usize]);
        assert_eq!(a.add_station(1, j, px, py, 200, "J".into()), 0, "{}", a.issues());
        assert_eq!(a.last_stations(), [j], "placed on the joint (rh {rh})");
        let (h, _) = a.w.net.home_end(j).expect("on its home piece");
        assert_eq!(a.w.net.edge_tracks[h as usize], 2, "its home piece the double (rh {rh})");
        assert_eq!(a.undo(), 0, "{}", a.issues());
        assert_eq!(a.save(), before, "rh {rh}");

        let (mut a, _, e, j, wx) = station_at_count_change(rh);
        let west_end = node_near(&a, -2000.0, 0.0);
        let (wx0, wy0) = (a.w.net.node_x[west_end as usize], a.w.net.node_y[west_end as usize]);
        a.set_station_one(&[wx0, wy0]);
        assert_eq!(a.add_station(1, west_end, wx0, wy0, 200, "S".into()), 0, "{}", a.issues());
        a.set_station_one(&[]);
        let l = line(&mut a, &[west_end, j, e]);
        let before = a.save();
        let nodes = alive(&a);
        for edit in ["two-way", "add a track"] {
            let r = match edit {
                "two-way" => a.set_tracks_way(&[wx], &[slot(&a, wx, WAY_BA)], &[WAY_AB | WAY_BA]),
                _ => a.add_track(&[wx], 1),
            };
            assert_eq!(r, 0, "{edit}: {}", a.issues());
            let net = &a.w.net;
            assert!(net.anchor_of(j).is_none() && net.home_end(j).is_some(), "{edit}: J stays on the joint on its home piece (rh {rh})");
            assert_eq!(net.node_platforms(j).count(), 2, "{edit}: both platforms kept");
            assert!(net.line_stops(l).contains(&j) && runs(&a, l), "{edit}: the line still stops at J and runs");
            assert_eq!(a.undo(), 0, "{}", a.issues());
            assert_eq!(a.save(), before, "{edit}: rh {rh}");
            assert_eq!(alive(&a), nodes, "{edit}: no node left over");
        }
    }
}

/// The scene with single track laid on west from W (it carries on as double a little way) and a station J on its home
/// piece where the double meets the single; W's own station gone, its platforms would reach J's. The scene's W and E,
/// J, and the double piece W - X.
fn station_at_count_change(rh: bool) -> (TrackApi, u32, u32, u32, u32) {
    use crate::track::net::StationData;
    let Scene { mut a, w, e, .. } = scene(rh);
    assert_eq!(a.add_route(&ends(at_node(&a, w), free(-2000.0, 0.0)), &[], 1, false), 0, "{}", a.issues());
    let j = (0..a.w.net.node_count() as u32).find(|&k| a.w.net.node_ok(k) && counts_of(&a.w.net, k) == [1, 2]).unwrap();
    assert_eq!(a.run(Op::Station { node: w, data: None }), 0, "{}", a.issues());
    let st = StationData { platform: 200, name: "J".into(), named: false, built: false, off: false, upgrades: 0, berth: None, day: 0, one: 0, fare: 0, own: String::new(), road: None, at: Default::default(), id: None };
    assert_eq!(a.run(Op::Station { node: j, data: Some(st) }), 0, "{}", a.issues());
    let x = node_near(&a, 2000.0, 0.0);
    let wx = piece(&a, w, x, 2);
    (a, w, e, j, wx)
}

fn alive(a: &TrackApi) -> usize {
    (0..a.w.net.node_count() as u32).filter(|&k| a.w.net.node_ok(k)).count()
}

fn counts_of(net: &crate::track::net::Network, k: u32) -> Vec<u8> {
    let mut c: Vec<u8> = net.node_ports[k as usize].ends().iter().map(|&c| net.edge_tracks[(c >> 1) as usize]).collect();
    c.sort_unstable();
    c
}

/// T-4770 (T-4758 b9): X - M - Y made 4 tracks (Add a track each side), the game switched to the other running side:
/// every track turns its way, an entry east on the outer pair takes the outer pair's other track (its partner, which
/// runs east now), and the line W - E on the middle pair still runs.
#[test]
fn t4770_a_quad_switched_side_keeps_an_entry_on_its_pair() {
    use crate::track::net::{entry, path_key};
    let Scene { mut a, w, e, xm, .. } = scene(true);
    assert_eq!(a.add_track(&[xm], 1), 0, "{}", a.issues());
    assert_eq!(a.add_track(&[xm], -1), 0, "{}", a.issues());
    let l = line(&mut a, &[w, e]);
    let recs = a.w.net.edge_recs[xm as usize].recs().to_vec();
    assert_eq!((recs.len(), recs[0].partner), (4, Some(recs[3].key)), "the outer two are a pair");
    let ways = a.w.net.slot_ways(xm);
    let east = [0, 3].into_iter().find(|&s| ways[s] == WAY_AB).unwrap();
    let p = entry(xm, recs[east].key, 0);
    assert!(a.w.net.track_of(p).is_some());
    a.flip_right_hand();
    let turned: Vec<u8> = ways.iter().map(|&w| if w == WAY_AB { WAY_BA } else if w == WAY_BA { WAY_AB } else { w }).collect();
    assert_eq!(a.w.net.slot_ways(xm), turned, "each track turned");
    assert_eq!(a.w.net.rekeyed(p).map(path_key), Some(recs[3 - east].key), "to its partner on the outer pair");
    assert_eq!(a.set_stops(l, &[w, e]), 0, "{}", a.issues());
    assert!(runs(&a, l));
}

/// T-4772 (notes/T-4758.md "The path wins"): an A B anchor made A A with a line already stopping there keeps that
/// line's platform as its pick; a second line added takes the other (the one fewest lines' picks use, within the
/// leeway); a stop added elsewhere routes the first line fresh, still to its own platform.
#[test]
fn t4772_lines_keep_their_platforms_at_an_aa_station() {
    let Scene { mut a, w, e, xm, .. } = scene(true);
    a.set_auto_crossovers(true);
    let at = a.w.net.anchor_at(xm, 1000.0, 0);
    let s = anchor(&mut a, xm, 1000.0, 0, at);
    let k1 = a.w.net.edge_recs[xm as usize].recs()[slot(&a, xm, WAY_AB) as usize].key;
    let k2 = a.w.net.edge_recs[xm as usize].recs()[slot(&a, xm, WAY_BA) as usize].key;
    let x = node_near(&a, 2000.0, 0.0);
    let wx = piece(&a, w, x, 2);
    let at = a.w.net.anchor_at(wx, 1000.0, 0);
    let t = anchor(&mut a, wx, 1000.0, 0, at);
    let l1 = line(&mut a, &[w, s, e]);
    assert!(plat_of(&a.w.net,l1).is_empty(), "one platform each way: no pick");
    assert_eq!(a.set_tracks_way(&[xm], &[slot(&a, xm, WAY_BA)], &[WAY_AB]), 0, "{}", a.issues());
    assert!(runs(&a, l1));
    assert_eq!(plat_of(&a.w.net,l1), &[(s, 0, k1)], "line 1 keeps the platform it stopped at, as its pick");
    // T-6111: k2 needs crossovers; an Auto stop doesn't buy them, a clicked platform does
    let l2 = line(&mut a, &[w, s, e]);
    assert!(runs(&a, l2));
    assert_eq!(plat_of(&a.w.net, l2), &[(s, 0, k1)], "automatic stop takes the cheapest existing-track platform k1");
    let edges_before = a.w.net.edge_count();
    let rc = a.platform_stop(l2, s, 0, k2 as u32);
    if !a.crossover_offer_info().is_empty() {
        assert_eq!(a.accept_crossover_offer(), 0, "{}", a.issues());
    } else {
        assert_eq!(rc, 0, "platform_stop to k2: {}", a.issues());
    }
    assert!(runs(&a, l2), "line 2 runs at k2");
    assert!(a.w.net.edge_count() > edges_before, "a crossover was laid for k2");
    let other = plat_of(&a.w.net,l2).to_vec();
    assert!(matches!(other[..], [(x, 0, k)] if x == s && k == k2), "line 2 takes the other platform k2: {other:?}");
    assert_eq!(a.add_stop(l1, t), 0, "{}", a.issues());
    assert!(a.w.net.line_stops(l1).contains(&t) && runs(&a, l1));
    assert_eq!(plat_of(&a.w.net,l1), &[(s, 0, k1)], "line 1 still at its own platform");
    assert_eq!(plat_of(&a.w.net,l2), &other[..], "line 2 untouched");
}

/// T-4797: X - M - Y as two pieces of 4 tracks running A A B B, a home-end station at M on all four tracks.
/// One track taken out of both pieces leaves 3 on the outer stretches with the keys of the others and their ways,
/// M keeping its 4-track stubs and all 4 platforms, and an undo gives back every byte; a bare track removed on both
/// sides goes straight through M, keeping the surviving platforms' keys; two out at once leaves two tracks.
#[test]
fn t4797_one_track_of_four_removed_a_station_keeps_the_rest() {
    use crate::track::net::{Join, PlatformAt, PlatformsAt, StationData, Tracks};
    use crate::track::tracks::TrackRec;
    for gone in [1u8, 0, 3] {
        let mut a = api(true);
        assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(2000.0, 0.0)), &[], 4, false), 0, "{}", a.issues());
        let from = node_near(&a, 2000.0, 0.0);
        assert_eq!(a.add_route(&ends(at_node(&a, from), free(4000.0, 0.0)), &[], 4, false), 0, "{}", a.issues());
        let (x, m, y) = (node_near(&a, 0.0, 0.0), node_near(&a, 2000.0, 0.0), node_near(&a, 4000.0, 0.0));
        let (xm, my) = (piece(&a, x, m, 4), piece(&a, m, y, 4));
        for e in [xm, my] {
            let mut d = a.w.net.edge_data(e).unwrap();
            d.tracks = Tracks::from_recs((0..4).map(|s| TrackRec { key: s as u8, way: [WAY_AB, WAY_AB, WAY_BA, WAY_BA][s], partner: None, join: [Join::Auto; 2], end: [0; 2], planned: false, held: false, set: true, opened: 0, off: None }).collect());
            // T-6583: Both station setups replace four track records.
            assert_eq!(a.run(Op::Edge { id: e, data: Some(d) }), 0, "{}", a.issues());
        }
        let at = PlatformsAt([0, 3, 1, 2].into_iter().map(|key| PlatformAt::On { piece: xm, key, along: crate::track::net::Where::End(1), face: 0 }).collect());
        let st = StationData { platform: 200, name: "M".into(), named: false, built: false, off: false, upgrades: 0, berth: None, day: 0, one: 0, fare: 0, own: String::new(), road: None, at, id: None };
        assert_eq!(a.run(Op::Station { node: m, data: Some(st) }), 0, "{}", a.issues());
        assert_eq!(a.w.net.node_platforms(m).count(), 4);
        let before = a.save();
        let keys = |a: &TrackApi, e: u32| a.w.net.edge_recs[e as usize].recs().iter().map(|r| (r.key, r.way)).collect::<Vec<_>>();
        let was = keys(&a, xm);
        assert_eq!(a.delete_tracks(&[xm, my], &[gone, gone]), 0, "slot {gone}: {}", a.issues());
        let left: Vec<_> = was.iter().enumerate().filter(|x| x.0 != gone as usize).map(|x| *x.1).collect();
        // T-5164: M has platforms on all 4 tracks, so M keeps 4-track stubs (+4 m) and all 4 platforms, while the
        // outer stretches drop to 3 tracks with the remaining keys.
        let outer: Vec<u32> = (0..a.w.net.edge_count() as u32).filter(|&e| a.w.net.edge_ok(e) && a.w.net.edge_tracks[e as usize] == 3).collect();
        assert_eq!(outer.len(), 2, "slot {gone}: both outer stretches drop to 3 tracks");
        for e in outer {
            assert_eq!(keys(&a, e), left, "slot {gone}: outer stretch keeps the other 3 tracks");
        }
        assert_eq!(a.w.net.node_platforms(m).count(), 4, "slot {gone}: all 4 platforms kept on stub");
        for &c in a.w.net.node_ports[m as usize].ends() {
            assert_eq!(a.w.net.edge_tracks[(c >> 1) as usize], 4, "slot {gone}: stub at M stays 4-track");
        }
        assert_eq!(a.undo(), 0, "{}", a.issues());
        assert_eq!(a.save(), before, "slot {gone}: undone");
    }
    // T-5164: a bare track (without a platform at M) removed on both sides goes straight through M, keeping platform keys
    {
        let mut a = api(true);
        assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(2000.0, 0.0)), &[], 4, false), 0, "{}", a.issues());
        let from = node_near(&a, 2000.0, 0.0);
        assert_eq!(a.add_route(&ends(at_node(&a, from), free(4000.0, 0.0)), &[], 4, false), 0, "{}", a.issues());
        let (x, m, y) = (node_near(&a, 0.0, 0.0), node_near(&a, 2000.0, 0.0), node_near(&a, 4000.0, 0.0));
        let (xm, my) = (piece(&a, x, m, 4), piece(&a, m, y, 4));
        for e in [xm, my] {
            let mut d = a.w.net.edge_data(e).unwrap();
            d.tracks = Tracks::from_recs((0..4).map(|s| TrackRec { key: s as u8, way: [WAY_AB, WAY_AB, WAY_BA, WAY_BA][s], partner: None, join: [Join::Auto; 2], end: [0; 2], planned: false, held: false, set: true, opened: 0, off: None }).collect());
            // T-6583: Both station setups replace four track records.
            assert_eq!(a.run(Op::Edge { id: e, data: Some(d) }), 0, "{}", a.issues());
        }
        let at = PlatformsAt([0, 3].into_iter().map(|key| PlatformAt::On { piece: xm, key, along: crate::track::net::Where::End(1), face: 0 }).collect());
        let st = StationData { platform: 200, name: "M".into(), named: false, built: false, off: false, upgrades: 0, berth: None, day: 0, one: 0, fare: 0, own: String::new(), road: None, at, id: None };
        assert_eq!(a.run(Op::Station { node: m, data: Some(st) }), 0, "{}", a.issues());
        assert_eq!(a.delete_tracks(&[xm, my], &[1, 1]), 0, "bare track 1 goes straight through: {}", a.issues());
        assert_eq!((a.w.net.edge_tracks[xm as usize], a.w.net.edge_tracks[my as usize]), (3, 3), "no splits");
        let mut slots: Vec<u8> = a.w.net.node_platforms(m).filter_map(|p| p.1.at()).filter_map(|at| a.w.net.slot_on(m, xm, at)).collect();
        slots.sort();
        assert_eq!(slots, [0, 2], "key 3 sits at slot 2 after bare track 1 goes");
    }
    // two at once, the station and the pieces still valid
    let mut a = api(true);
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(2000.0, 0.0)), &[], 4, false), 0, "{}", a.issues());
    let e = piece(&a, node_near(&a, 0.0, 0.0), node_near(&a, 2000.0, 0.0), 4);
    assert_eq!(a.delete_tracks(&[e, e], &[0, 2]), 0, "{}", a.issues());
    assert_eq!(a.w.net.edge_recs[e as usize].recs().len(), 2);
    assert_ne!(a.delete_tracks(&[e, e], &[0, 0]), 0, "the same track twice is refused");
}

/// T-5041: removing the sole reverse-direction track from a 3-platform anchor station keeps
/// both surviving platforms instead of dropping the second one (old `at.extra.clear()` bug), round-trips through save,
/// and undoes to the bit.
#[test]
fn t5041_removing_track_from_three_platform_station_keeps_other_two() {
    use crate::track::net::{Join, PlatformAt, PlatformsAt, Tracks};
    use crate::track::tracks::TrackRec;
    // Anchor station on 3 tracks [WAY_AB, WAY_AB, WAY_BA]: removing slot 2 keeps the other 2 platforms
    let mut b = api(true);
    assert_eq!(b.add_route(&ends(free(0.0, 0.0), free(4000.0, 0.0)), &[], 3, false), 0, "{}", b.issues());
    let e = piece(&b, node_near(&b, 0.0, 0.0), node_near(&b, 4000.0, 0.0), 3);
    let mut d = b.w.net.edge_data(e).unwrap();
    d.tracks = Tracks::from_recs((0..3).map(|s| TrackRec { key: s as u8, way: [WAY_AB, WAY_AB, WAY_BA][s], partner: None, join: [Join::Auto; 2], end: [0; 2], planned: false, held: false, set: true, opened: 0, off: None }).collect());
    // T-6583: Narrowing changes the retained offset.
    assert_eq!(b.run(Op::Edge { id: e, data: Some(d) }), 0, "{}", b.issues());
    let s = anchor(&mut b, e, 2000.0, 0, PlatformsAt((0..3).map(|k| PlatformAt::On { piece: e, key: k, along: crate::track::net::Where::Mid(2000.0), face: 0 }).collect()));
    assert_eq!(b.w.net.node_platforms(s).count(), 3);
    let before = b.save();
    {
        let mut d = b.w.net.edge_data(e).unwrap();
        d.tracks = d.tracks.without(&[2], b.w.net.right_hand);
        // T-6583: Narrowing changes the retained offset.
        assert_eq!(b.run(Op::Edge { id: e, data: Some(d) }), 0, "{}", b.issues());
    }
    assert_eq!(b.w.net.node_platforms(s).count(), 2, "anchor keeps both surviving platforms");
    let mut keys: Vec<u8> = b.w.net.station_data(s).unwrap().at.iter().map(|p| p.place()).collect();
    keys.sort();
    assert_eq!(keys, [0, 1]);
    let saved = b.save();
    let (back, unread) = crate::track::save::decode_read(&saved).unwrap();
    assert_eq!(unread, 0);
    assert_eq!(back.node_platforms(s).count(), 2);
    assert_eq!(b.undo(), 0, "{}", b.issues());
    assert_eq!(b.save(), before);
}

/// T-5041: removing one track at a double-track anchor station keeps it as a passing place (two platforms on the
/// surviving single track, `!no_passing`, matching node stations), adding a track back spreads platforms onto both
/// tracks again, and a 1-platform anchor stays non-passing. Also checks `set_station` refuses `one != 0` with 2+ tracks.
#[test]
fn t5041_removing_track_at_double_track_anchor_keeps_passing_place() {
    use crate::track::net::{Issue, PlatformAt, PlatformsAt, StationData};
    // 1. Double-track anchor: removing 1 track leaves 2 platforms on the surviving track (passing place); adding a track back restores 2 distinct tracks
    let mut a = api(true);
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(4000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    let e = piece(&a, node_near(&a, 0.0, 0.0), node_near(&a, 4000.0, 0.0), 2);
    let at = a.w.net.anchor_at(e, 2000.0, 0);
    let s = anchor(&mut a, e, 2000.0, 0, at);
    assert_eq!(a.w.net.node_platforms(s).count(), 2);
    assert_eq!(a.w.net.station_one(s), 0);
    let before = a.save();

    {
        let mut d = a.w.net.edge_data(e).unwrap();
        let kept_key = d.tracks.recs()[0].key;
        d.tracks = d.tracks.keep_one(kept_key, 3).unwrap();
        // T-6583: Narrowing changes the retained offset.
        assert_eq!(a.run(Op::Edge { id: e, data: Some(d) }), 0, "{}", a.issues());
    }
    assert_eq!(a.w.net.node_tracks(s), 1);
    assert_eq!(a.w.net.node_platforms(s).count(), 2, "double-track anchor keeps two platforms on surviving single track");
    assert_eq!(a.w.net.station_one(s), 0);
    assert!(!a.w.net.no_passing(s), "anchor stays a passing place");
    let kept_key = a.w.net.edge_recs[e as usize].recs()[0].key;
    let keys_single: Vec<u8> = a.w.net.station_data(s).unwrap().at.iter().map(|p| p.place()).collect();
    assert_eq!(keys_single, vec![kept_key, kept_key]);
    // Save/load round-trips as a passing place
    let saved = a.save();
    let (back, unread) = crate::track::save::decode_read(&saved).unwrap();
    assert_eq!(unread, 0);
    assert_eq!(back.node_platforms(s).count(), 2);
    assert!(!back.no_passing(s));
    // Adding a track back spreads the passing loop onto both tracks
    assert_eq!(a.add_track(&[e], 1), 0, "{}", a.issue_kinds());
    let mut keys_double: Vec<u8> = a.w.net.station_data(s).unwrap().at.iter().map(|p| p.place()).collect();
    keys_double.sort();
    let mut rec_keys: Vec<u8> = a.w.net.edge_recs[e as usize].recs().iter().map(|r| r.key).collect();
    rec_keys.sort();
    assert_eq!(keys_double, rec_keys, "adding track back restores platforms on both tracks");
    // Undo twice restores bit-exact pre-delete state
    assert_eq!(a.undo(), 0, "{}", a.issues());
    assert_eq!(a.undo(), 0, "{}", a.issues());
    assert_eq!(a.save(), before);

    // 2. Single-platform anchor on double track: removing either track leaves a 1-platform non-passing stop
    for del_slot in [0u8, 1] {
        let mut b = api(true);
        assert_eq!(b.add_route(&ends(free(0.0, 0.0), free(4000.0, 0.0)), &[], 2, false), 0, "{}", b.issues());
        let eb = piece(&b, node_near(&b, 0.0, 0.0), node_near(&b, 4000.0, 0.0), 2);
        let at1 = b.w.net.anchor_at(eb, 2000.0, 1);
        assert_eq!(at1.len(), 1);
        let sb = anchor(&mut b, eb, 2000.0, 1, at1);
        {
            let mut d = b.w.net.edge_data(eb).unwrap();
            let kept_key = d.tracks.recs()[1 - del_slot as usize].key;
            d.tracks = d.tracks.keep_one(kept_key, 3).unwrap();
            // T-6583: Narrowing changes the retained offset.
            assert_eq!(b.run(Op::Edge { id: eb, data: Some(d) }), 0, "slot {del_slot}: {}", b.issues());
        }
        assert_eq!(b.w.net.node_platforms(sb).count(), 1, "slot {del_slot}: 1-track anchor keeps 1 platform");
        assert!(b.w.net.no_passing(sb), "slot {del_slot}: 1-track anchor stays non-passing");
    }

    // 3. `set_station` refuses a non-zero `one` when `at` lists more than one platform
    let bad = StationData {
        at: PlatformsAt(vec![
            PlatformAt::On { piece: e, key: 0, along: crate::track::net::Where::Mid(2000.0), face: 0 },
            PlatformAt::On { piece: e, key: 1, along: crate::track::net::Where::Mid(2000.0), face: 0 },
        ]),
        one: 1,
        ..a.w.net.station_data(s).unwrap()
    };
    assert_eq!(a.w.net.set_station(s, Some(bad)), Err(Issue::OneTrackHere { node: s }));
}

/// T-4039: a legacy `Join::Left`/`Join::Right` single joined to a double reads the joined track's real way
/// (`join_away`), not the running side alone: flipping the joined track reverses the single's inferred way, making it
/// two-way makes the single infer two-way while keeping `side_join_applies` true (still drawn joined and listed in
/// `join_edges`), and `set_edge_oneway` on a single meeting a mirrored double moves its join to the track that
/// actually carries the set way (`join_for_end`).
#[test]
fn t4039_legacy_joined_single_follows_doubles_own_ways() {
    use crate::track::net::Join;
    for rh in [true, false] {
        let mut a = api(rh);
        assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(2000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
        let x = node_near(&a, 2000.0, 0.0);
        assert_eq!(a.add_route(&ends(at_node(&a, x), free(4000.0, 400.0)), &[], 1, false), 0, "{}", a.issues());
        let wx = piece(&a, node_near(&a, 0.0, 0.0), x, 2);
        let s = piece(&a, x, node_near(&a, 4000.0, 400.0), 1);
        // Convert to a legacy pre-T-4826 save with `Join::Left` on `s`'s end at X (the north track, slot 0 of WX).
        super::conns_tests::as_old_save(&mut a);
        assert_eq!(a.w.net.end_join(s << 1), Join::Left, "rh {rh}: north track is left looking east out of X");
        // Slot 0 of WX runs west (WAY_BA) when rh=true, east (WAY_AB) when rh=false.
        let init_away = !rh;
        let init_way = if init_away { 1 } else { 2 };
        assert_eq!(a.w.net.join_away(s << 1), Some(init_away), "rh {rh}");
        assert_eq!(a.w.net.edge_way(s), init_way, "rh {rh}");
        let before = a.save();

        // 1. Flip slot 0 of WX: the single's inferred way reverses in the same edit, and undo restores it.
        let opp_slot0 = if rh { WAY_AB } else { WAY_BA };
        assert_eq!(a.set_tracks_way(&[wx], &[0], &[opp_slot0]), 0, "rh {rh}: {}", a.issues());
        assert_eq!(a.w.net.join_away(s << 1), Some(!init_away), "rh {rh}: flipped join_away");
        assert_eq!(a.w.net.edge_way(s), 3 - init_way, "rh {rh}: single inferred way flipped");
        assert_eq!(a.undo(), 0, "{}", a.issues());
        assert_eq!(a.save(), before, "rh {rh}: undo exact");

        // 2. Make slot 0 of WX two-way: single infers two-way, while `side_join_applies` and `join_edges` stay true.
        assert_eq!(a.set_tracks_way(&[wx], &[0], &[3]), 0, "rh {rh}: {}", a.issues());
        assert_eq!(a.w.net.join_away(s << 1), None, "rh {rh}: two-way joined track gives no one-way vote");
        assert_eq!(a.w.net.edge_way(s), 0, "rh {rh}: single infers two-way");
        assert!(a.w.net.side_join_applies(s << 1), "rh {rh}: still joined for drawing and join_edges");
        assert!(a.join_edges().chunks(2).any(|c| c[0] == s && c[1] == 1), "rh {rh}: join_edges still lists Left");
        assert_eq!(a.undo(), 0, "{}", a.issues());

        // 3. Mirror WX (swap both tracks' ways): `set_edge_oneway` moves `s`'s join to the track carrying the set way.
        let opp_slot1 = if rh { WAY_BA } else { WAY_AB };
        assert_eq!(a.set_tracks_way(&[wx], &[0], &[opp_slot0]), 0, "{}", a.issues());
        assert_eq!(a.set_tracks_way(&[wx], &[1], &[opp_slot1]), 0, "{}", a.issues());
        // Now slot 0 (Left) carries east (away = true) when rh=true, and slot 1 (Right) carries east when rh=false.
        assert_eq!(a.set_edge_oneway(s, 1), 0, "rh {rh}: {}", a.issues());
        let want_join = if rh { Join::Left } else { Join::Right };
        assert_eq!(a.w.net.end_join(s << 1), want_join, "rh {rh}: join_for_end picks the mirrored track carrying east");
    }
}

/// T-4039: flipping a double's track that changes a joined single's inferred way checks lines on that single in the
/// same edit: `track_way_effects` names them, `set_tracks_way` handles a line with no other way, and reroutes it when
/// another way exists. Tested for both legacy `Join::Left`/`Join::Right` and modern `Join::Link`, on both running sides.
#[test]
fn t4039_flip_double_checks_lines_on_joined_single() {
    for legacy in [false, true] {
        for rh in [true, false] {
            let mut a = api(rh);
            a.set_auto_crossovers(false);
            // Double D: W(0, 0) - X(4000, 0)
            assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(4000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
            let (w, x) = (node_near(&a, 0.0, 0.0), node_near(&a, 4000.0, 0.0));
            let d = piece(&a, w, x, 2);
            // Single loop S joining D's north track (slot 0) from outside at both W (west side) and X (east side):
            // X -> (5000, 1000) -> N(2000, 1500) -> (-1000, 1000) -> W
            assert_eq!(
                a.add_route(&ends(at_node(&a, x), free(2000.0, 1500.0)), &[5000.0, 1000.0, 0.0, 0.0], 1, false),
                0,
                "{}",
                a.issues()
            );
            let n = node_near(&a, 2000.0, 1500.0);
            assert_eq!(
                a.add_route(&ends(at_node(&a, n), at_node(&a, w)), &[-1000.0, 1000.0, 0.0, 0.0], 1, false),
                0,
                "{}",
                a.issues()
            );
            let s_xn = piece(&a, x, n, 1);
            let s_nw = piece(&a, n, w, 1);
            if legacy {
                super::conns_tests::as_old_save(&mut a);
            }
            // Slot 0 of D runs b->a (X->W) when rh=true, so S infers W->N->X (way 2 on s_xn and s_nw).
            // When rh=false, slot 0 runs a->b (W->X), so S infers X->N->W (way 1 on s_xn and s_nw).
            let init_s_way = if rh { 2 } else { 1 };
            assert_eq!(a.w.net.edge_way(s_xn), init_s_way, "legacy {legacy} rh {rh}");
            assert_eq!(a.w.net.edge_way(s_nw), init_s_way, "legacy {legacy} rh {rh}");

            // Stations on S at N and on D (anchor at 2000 m), and a line running between them.
            assert_eq!(a.add_station(1, n, 2000.0, 1500.0, 200, "N".into()), 0, "{}", a.issues());
            let at = a.w.net.anchor_at(d, 2000.0, 0);
            let st_d = anchor(&mut a, d, 2000.0, 0, at);
            // A second station on S (anchor on s_nw) so a line running N -> st_s2 runs on S alone.
            let at_s2 = a.w.net.anchor_at(s_nw, 1000.0, 0);
            let st_s2 = anchor(&mut a, s_nw, 1000.0, 0, at_s2);
            let l = line(&mut a, &[n, st_d]);
            assert!(runs(&a, l), "legacy {legacy} rh {rh}");
            assert!(a.w.net.line_path(l).iter().any(|&p| path_edge(p) == s_xn || path_edge(p) == s_nw));

            // Flipping slot 0 of D makes D A A (both tracks the same way) AND flips S the opposite way.
            // First check a line that only runs between N and st_s2 (Wait: N -> st_d -> N is a one-way loop that can
            // reverse direction on D+S!). To force a refusal, add a second pinned-one-way bypass only going the old way,
            // or pin D's OTHER track so flipping slot 0 leaves no return!
            // Here: D has slot 0 (old way) and slot 1 (opposite way). Flipping slot 0 to match slot 1 leaves BOTH
            // tracks of D running the same way, and S running the opposite way — so the loop N <-> st_d STILL has a
            // way (just reversed!), meaning `track_way_effects` names `l` as rerouted (1.0) and `set_tracks_way`
            // reroutes `l` in the same edit!
            let opp_slot0 = if rh { WAY_AB } else { WAY_BA };
            let before = a.save();
            let fx = a.track_way_effects(&[d], &[0], &[opp_slot0]);
            let named: Vec<(u32, f64)> = fx.chunks(3).map(|c| (c[0] as u32, c[1])).collect();
            assert!(named.contains(&(l, 1.0)), "legacy {legacy} rh {rh}: line on S named as moved: {named:?}");
            assert_eq!(a.set_tracks_way(&[d], &[0], &[opp_slot0]), 0, "legacy {legacy} rh {rh}: {}", a.issues());
            assert_eq!(a.w.net.edge_way(s_xn), 3 - init_s_way, "legacy {legacy} rh {rh}: S flipped");
            assert_eq!(a.w.net.edge_way(s_nw), 3 - init_s_way, "legacy {legacy} rh {rh}: S flipped");
            assert!(runs(&a, l), "legacy {legacy} rh {rh}: line rerouted and still runs");
            assert_eq!(a.undo(), 0, "{}", a.issues());
            assert_eq!(a.save(), before, "legacy {legacy} rh {rh}: undo restores exact bytes");

            // Now pin D's slot 1 to match slot 0's OLD way first (so D is A A running old way, S runs opposite),
            // then test a line N -> st_s2 -> st_d -> N (3 stops in order, so reversing the loop would visit them
            // out of order? No, it can still go round the other way through N -> st_d -> st_s2? Let's make a
            // 1-way refusal by deleting st_d's line and adding a pinned one-way piece on D's other track? No,
            // simpler: pin s_nw to `init_s_way`? No, we want S's INFERRED way to cause the refusal!).
            // Make a refusal where S's inferred way alone breaks the line: remove `l`, put a line on [n, st_s2]
            // where `s_xn` is NOT used? No, [n, st_s2] loops via D! If D's slot 1 is ALSO flipped to two-way?
            // No: if `l_refuse` is [n, st_s2, st_d] and `s_nw` is pinned? No, `l_refuse` has 3 stops [n, st_s2, st_d]:
            // with D A A (slot 0 flipped to slot 1's way) and S flipped, a loop CAN still visit [n, st_s2, st_d] by
            // going round twice. Instead, test refusal by setting `n` to a one-way station? No, even simpler:
            // keep `l` on [n, st_d], and make `D` have a third piece? No: if `D`'s slot 1 is closed to `l`, or if
            // `l` has only S's old way to return: delete `st_s2` and add a second single `S2` from W to X pinned to
            // `init_s_way` — wait, `S` flipping while `D` is A A leaves `D` running the OTHER way from `S` so the
            // loop STILL works! To have NO way when `S` flips, put `S` on a branch where `S`'s OTHER end is joined
            // to a second double that is NOT flipped? No, then `S` becomes two-way.
            // To have NO way when `S` flips: `D` has slot 1 set to `init_s_way`'s direction... wait: when `D` is
            // already A A (`slot 0 == slot 1 == WAY_BA`), `S` runs `W->N->X` (`WAY_AB` along loop), and `D` runs
            // `X->W` (`WAY_BA`). Now flip BOTH tracks of `D`? Still a loop!
            // What breaks when a one-way track flips? A line that goes from a one-way piece `P` (pinned `W -> N`)
            // into `S` (`N -> X`): when `S` flips to `X -> N`, `P` and `S` collide head-on at `N`!
            // Let's test that! Pin `s_xn` to `init_s_way` (leaving `s_nw` automatic, joined to `D` at `W`!).
            // Before flip: `s_xn` is pinned `init_s_way`, `s_nw` infers `init_s_way` from `D` at `W` (and at `N`,
            // `s_xn` is a 2-end single node, so `s_nw` and `s_xn` are one run, with `s_xn` pinned and `s_nw` auto!).
            // When `D` slot 0 flips: `s_nw` infers `3 - init_s_way`, colliding head-on with pinned `s_xn` at `N`!
            // So `l` (which passes through `N`) has NO way through `N` -> refused with `OneWayNoWay`!
            assert_eq!(a.set_edge_oneway(s_xn, init_s_way), 0, "{}", a.issues());
            // (spread_ways sets both s_xn and s_nw; reset s_nw back to auto so only s_xn is pinned)
            {
                let mut dn = a.w.net.edge_data(s_nw).unwrap();
                dn.tracks.set_way(0);
                assert_eq!(a.run(lay_piece(&a.w.net, s_nw, dn)), 0, "{}", a.issues());
            }
            assert_eq!(a.w.net.oneway_of(s_nw), 0);
            assert_eq!(a.w.net.edge_way(s_nw), init_s_way);
            let before_refuse = a.save();
            let fx_ref = a.track_way_effects(&[d], &[0], &[opp_slot0]);
            assert_eq!(fx_ref, [l as f64, 0.0, 0.0], "legacy {legacy} rh {rh}: reports Broken naming l");
            assert_eq!(a.set_tracks_way(&[d], &[0], &[opp_slot0]), 0, "legacy {legacy} rh {rh}: {}", a.issues());
            assert!(a.line_broken(l));
            assert_eq!(a.edit_impact(), vec![l as f64, 1.0, 0.0]);
            assert_eq!(a.undo(), 0);
            assert_eq!(a.save(), before_refuse, "legacy {legacy} rh {rh}: undo restores");
            assert!(runs(&a, l));
            let _ = st_s2;
        }
    }
}

/// T-6111: an old clip carrying a full X between two doubles at a junction pastes at an old save level with only
/// rank-to-rank pairs and no I6 break.
#[test]
fn t6111_old_clip_with_full_x_pastes_rank_to_rank() {
    let Scene { mut a, w, xm, .. } = scene(true);
    let x = a.w.net.end_node(xm, 0);
    let wx = piece(&a, w, x, 2);
    let (xx, xy) = (a.w.net.node_x[x as usize], a.w.net.node_y[x as usize]);
    // Inject an old build's full-X pairs directly on the network (not through an edit).
    let wx_ids: Vec<u32> = (0..2).map(|s| a.w.net.edge_recs[wx as usize].recs()[s].end[1]).collect();
    let xm_ids: Vec<u32> = (0..2).map(|s| a.w.net.edge_recs[xm as usize].recs()[s].end[0]).collect();
    let mut conns = a.w.net.conns_at(x).to_vec();
    for &i in &wx_ids {
        for &j in &xm_ids {
            conns.push((i.min(j), i.max(j)));
        }
    }
    a.w.net.set_conns(x, conns);
    assert!(!a.w.net.off_track_pairs(x).is_empty(), "precondition: full X has off_track_pairs");
    // An old build's clip bytes (same format as `clip`, without running a current-build edit on the injected full X).
    let clip = a.save();
    let mut b = api(true);
    assert_eq!(b.paste(&clip, crate::track::save::STORED_JOINS_LEVEL - 1), 0, "{}", b.issues());
    let px = node_near(&b, xx, xy);
    assert!(b.w.net.off_track_pairs(px).is_empty(), "pasted old clip has no off_track_pairs");
    let double_pairs = b
        .w
        .net
        .conns_at(px)
        .iter()
        .filter(|&&(i, j)| {
            let ends = b.w.net.node_ends(px);
            let is_dbl = |id: u32| ends.iter().find(|e| e.at.id == id).is_some_and(|e| b.w.net.edge_tracks[e.edge as usize] == 2);
            is_dbl(i) && is_dbl(j)
        })
        .count();
    assert_eq!(double_pairs, 2, "only the 2 rank-to-rank pairs between doubles survive: {:?}", b.w.net.conns_at(px));
}

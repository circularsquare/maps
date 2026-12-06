//! T-4067: an added track connected manually. A double made 4 tracks (Add a track twice on its left, the new pair
//! loose at the junctions X and Y); a single drawn from each new track's end there, the pointer on that track, to the
//! double beyond is linked to that track alone (`Join::Link`), so lines set on the new tracks run, each way on its
//! own new track. Saved and loaded the same, undone exactly; a deleted single leaves its track connected to nothing;
//! a second single drawn from a linked end shares its link; the pointer on a connected track links nothing.

use super::*;
use crate::track::compile::{WAY_AB, WAY_BA};
use crate::track::net::{path_edge, path_key, PathEntry};

fn api(right_hand: bool) -> TrackApi {
    let mut a = TrackApi::new(-73.985, 40.758, right_hand);
    a.set_auto_crossovers(false);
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
/// The point on track nearest (x, y), as a route end there.
fn on_track(a: &TrackApi, x: f64, y: f64) -> [f64; 5] {
    let n = &a.w.net;
    let e = (0..n.edge_count() as u32).filter(|&e| n.edge_ok(e)).min_by(|&p, &q| n.project(p, x, y).1.total_cmp(&n.project(q, x, y).1)).unwrap();
    [2.0, e as f64, x, y, 0.0]
}
fn piece(a: &TrackApi, m: u32, n: u32) -> u32 {
    let net = &a.w.net;
    (0..net.edge_count() as u32).find(|&e| net.edge_ok(e) && [net.edge_a[e as usize], net.edge_b[e as usize]] == [m, n] && net.edge_tracks[e as usize] >= 2).unwrap()
}

pub(super) struct Scene {
    pub(super) a: TrackApi,
    pub(super) nodes: [u32; 5],
    pub(super) xm: u32,
    pub(super) my: u32,
}

/// Doubles W (0, 0) - X - M - Y - E (8000, 0), 2 km each, stations at W, M and E, single track X - Y bowed 400 m
/// north, and X - M - Y given two tracks on its left (north): from the north the new pair then the old, W E W E.
pub(super) fn scene(right_hand: bool) -> Scene {
    let mut a = api(right_hand);
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(2000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    for k in 1..4 {
        let from = node_near(&a, 2000.0 * k as f64, 0.0);
        assert_eq!(a.add_route(&ends(at_node(&a, from), free(2000.0 * (k + 1) as f64, 0.0)), &[], 2, false), 0, "{}", a.issues());
    }
    let nodes = [0, 1, 2, 3, 4].map(|k| node_near(&a, 2000.0 * k as f64, 0.0));
    let [w, x, m, y, e] = nodes;
    assert_eq!(a.add_route(&ends(at_node(&a, x), at_node(&a, y)), &[4000.0, 400.0, 0.0, 0.0], 1, false), 0, "{}", a.issues());
    for n in [w, m, e] {
        let (px, py) = (a.w.net.node_x[n as usize], a.w.net.node_y[n as usize]);
        assert_eq!(a.add_station(1, n, px, py, 200, "S".into()), 0, "{}", a.issues());
    }
    let xm = piece(&a, x, m);
    for _ in 0..2 {
        assert_eq!(a.add_track(&[xm], 1), 0, "{}", a.issue_kinds());
    }
    let my = piece(&a, m, y);
    Scene { a, nodes, xm, my }
}

/// The key of the new track (key 2 or 3) of piece `p` running `way`.
pub(super) fn new_key(a: &TrackApi, p: u32, way: u8) -> u8 {
    let net = &a.w.net;
    net.edge_recs[p as usize].recs().iter().zip(net.slot_ways(p)).find(|(r, w)| r.key >= 2 && *w == way).unwrap().0.key
}

/// The join at node `n` of piece `p`'s track keyed `key`.
fn join_at(a: &TrackApi, p: u32, key: u8, n: u32) -> Join {
    let net = &a.w.net;
    let end = if net.edge_a[p as usize] == n { 0 } else { 1 };
    net.edge_recs[p as usize].recs().iter().find(|r| r.key == key).unwrap().join[end]
}

/// Entries from `start` (included) over the network's moves to the first that `goal` takes, fewest first.
fn reach(a: &TrackApi, start: PathEntry, goal: impl Fn(PathEntry) -> bool) -> Option<Vec<PathEntry>> {
    let net = &a.w.net;
    let mut from = std::collections::HashMap::new();
    let mut queue = std::collections::VecDeque::from([start]);
    from.insert(start, start);
    while let Some(p) = queue.pop_front() {
        if goal(p) {
            let mut path = vec![p];
            while *path.last().unwrap() != start {
                path.push(from[path.last().unwrap()]);
            }
            path.reverse();
            return Some(path);
        }
        for (q, _) in net.moves_from(p) {
            if !from.contains_key(&q) {
                from.insert(q, p);
                queue.push_back(q);
            }
        }
    }
    None
}

/// A path from station `from` onto piece `p`'s track keyed `key` (its way `dir`).
fn path_to(a: &TrackApi, from: u32, p: u32, key: u8, dir: u32) -> Option<Vec<PathEntry>> {
    let net = &a.w.net;
    let out = net.node_ports[from as usize].ends()[0];
    let start = net.port_entries(out).next()?;
    reach(a, start, |q| path_edge(q) == p && path_key(q) == key && crate::track::net::path_dir(q) == dir)
}

/// `path_to`, then on to station `to`.
fn path_on(a: &TrackApi, from: u32, to: u32, p: u32, key: u8, dir: u32) -> Option<Vec<PathEntry>> {
    let mut path = path_to(a, from, p, key, dir)?;
    let rest = reach(a, *path.last().unwrap(), |q| a.w.net.path_nodes(q).1 == to)?;
    path.extend(&rest[1..]);
    Some(path)
}

fn line(a: &mut TrackApi, stops: &[u32]) -> u32 {
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, stops, 4, 2, 0, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
    l
}

fn runs(a: &TrackApi, l: u32) -> bool {
    !a.w.net.line_broken[l as usize] && a.w.net.check_line(l).is_ok()
}

/// A single from junction `j` (the pointer `lift` north of it, on the new track there) to the double beyond at
/// (`tx`, its track on the side `ty` names), bowed `bow` north at `cx`.
/// Its piece at the junction.
pub(super) fn connect(a: &mut TrackApi, j: u32, lift: f64, tx: f64, ty: f64, cx: f64, bow: f64) -> u32 {
    let (jx, jy) = (a.w.net.node_x[j as usize], a.w.net.node_y[j as usize]);
    a.set_route_join(&[jx, jy + lift, tx, ty]);
    let to = on_track(a, tx, 0.0);
    assert_eq!(a.add_route(&ends(at_node(a, j), to), &[cx, bow, 0.0, 0.0], 1, false), 0, "{}", a.issues());
    a.route_pieces[0]
}

#[test]
fn t4067_four_tracks_connected_by_singles() {
    for rh in [true, false] {
        let Scene { mut a, nodes, xm, my } = scene(rh);
        let [w, x, m, y, e] = nodes;
        let l = line(&mut a, &[w, m, e]);
        let (east, west) = (new_key(&a, xm, WAY_AB), new_key(&a, xm, WAY_BA));
        assert_eq!((new_key(&a, my, WAY_AB), new_key(&a, my, WAY_BA)), (east, west), "the segment's new tracks carry on at M");
        // (the pair's slots from the north: on the right-hand side the new eastbound one is the inner, slot 1)
        let k = kk(a.w.net.frame().scaled(), a.w.net.node_y[x as usize]);
        let off = |p: u32, key: u8| {
            let net = &a.w.net;
            net.piece_tracks(p).map(|t| net.track(t)).find(|t| t.key == key).unwrap().off as f64 * k
        };
        let (oe, ow) = (off(xm, east), off(xm, west));
        assert!(oe > 0.0 && ow > 0.0, "both north of the centre line: {oe} {ow}");
        for (p, key) in [(xm, east), (xm, west)] {
            assert_eq!(join_at(&a, p, key, x), Join::Loose);
        }
        assert!(path_to(&a, w, xm, east, 0).is_none(), "nothing reaches a loose track");
        let bytes0 = a.save();

        // each new track's end at X and Y to the double's track running its way beyond: eastbound onto the south one
        // west of X, off it east of Y; westbound the north one
        let (s, n) = if rh { (-2.0, 2.0) } else { (2.0, -2.0) };
        let singles = [
            (connect(&mut a, x, oe, 1300.0, s, 1700.0, 60.0), x, xm, east),
            (connect(&mut a, x, ow, 900.0, n, 1400.0, 150.0), x, xm, west),
            (connect(&mut a, y, oe, 6700.0, s, 6300.0, 60.0), y, my, east),
            (connect(&mut a, y, ow, 7100.0, n, 6600.0, 150.0), y, my, west),
        ];
        // each single runs the way of the track it is linked to, and is drawn meeting it at the junction
        let drawn = super::offset_tests::stored_ends(&a.w.net);
        for &(sp, j, p, key) in &singles {
            let net = &a.w.net;
            let end = if net.edge_a[sp as usize] == j { 0 } else { 1 };
            // trains leave the junction on the eastbound track at X and come in on it at Y; the westbound the other way
            let out_of_single = (key == east) == (j == x);
            assert_eq!(net.edge_way(sp), if out_of_single == (end == 1) { 1 } else { 2 }, "single {sp} one way, into or out of its junction");
            let t = net.piece_tracks(sp).next().unwrap();
            let linked = net.piece_tracks(p).map(|u| net.track(u)).find(|u| u.key == key).unwrap();
            assert_eq!(drawn[t.0 as usize][end].abs(), linked.off.abs(), "drawn meeting its track");
        }
        let links: Vec<Join> = [(xm, east, x), (xm, west, x), (my, east, y), (my, west, y)].iter().map(|&(p, k, n)| join_at(&a, p, k, n)).collect();
        assert!(links.iter().all(|j| j.is_link()), "{links:?}");
        // each junction holds its pairs: the node's ends all have ids, the four new ones paired with their single
        for n in [x, y] {
            assert!(a.w.net.node_ends(n).iter().all(|e| e.at.id != 0) && a.w.net.conns_at(n).len() >= 2, "{:?}", a.w.net.conns_at(n));
        }
        // the old tracks keep their moves: the line through M (its path cut at the singles' turnouts) still runs on them
        assert!(runs(&a, l));
        assert!(a.w.net.line_path(l).iter().all(|&p| ![xm, my].contains(&path_edge(p)) || path_key(p) < 2));

        // lines set on the new tracks run, each way on its own new track (closing the cycle over l's turnbacks at W and E)
        let l_fwd = a.w.net.line_path(l).to_vec();
        let l_bwd = a.w.net.back_path(l).unwrap();
        let via = |base: &[PathEntry], p: u32, key: u8, dir: u32| -> Option<Vec<PathEntry>> {
            let end = *base.last()?;
            for i in 0..base.len() {
                if let Some(mut leg) = reach(&a, base[i], |q| path_edge(q) == p && path_key(q) == key && crate::track::net::path_dir(q) == dir) {
                    if let Some(rest) = reach(&a, *leg.last().unwrap(), |q| q == end) {
                        leg.extend(&rest[1..]);
                        let mut full = base[..i].to_vec();
                        full.extend(leg);
                        return Some(full);
                    }
                }
            }
            None
        };
        let east_path = via(&l_fwd, xm, east, 0).expect("eastbound on the new track");
        let west_path = via(&l_bwd, my, west, 1).expect("westbound on the new track");
        for (stops, p, back, key) in [([w, e], east_path.clone(), west_path.clone(), east), ([e, w], west_path, east_path, west)] {
            let l2 = line(&mut a, &stops);
            let mut d = a.w.net.line_data(l2).unwrap();
            d.path = p;
            let back_stops: Vec<u32> = stops.iter().rev().copied().collect();
            assert_eq!(a.run(Op::Batch(vec![Op::Line { id: l2, data: Some(d) }, Op::Back { id: l2, back: Some(crate::track::net::RoutedBack { stops: back_stops, path: back }) }])), 0, "{}", a.issues());
            assert!(runs(&a, l2), "{:?}", a.w.net.check_line(l2));
            for q in [xm, my] {
                assert!(a.w.net.line_path(l2).iter().any(|&p| path_edge(p) == q && path_key(p) == key), "on the new track");
            }
            assert!(!a.w.svc.lines[l2 as usize].runs.is_empty(), "with runs");
        }

        // saved and loaded the same, the links kept (keys become slots; links name neither)
        let bytes = a.save();
        let mut b = api(rh);
        assert!(b.load(&bytes));
        assert_eq!(b.save(), bytes);
        let lines = a.w.net.line_count() as u32;
        for l in 0..lines {
            if a.w.net.line_ok(l) {
                assert!(runs(&b, l), "line {l} after a load");
            }
        }

        // undone back to before the singles, bytes and all
        let mut undos = 0;
        while a.save() != bytes0 && undos < 8 {
            assert_eq!(a.undo(), 0, "{}", a.issues());
            undos += 1;
        }
        assert_eq!(a.save(), bytes0, "right hand {rh}");
    }
}

/// A single deleted leaves the track it was linked to connected to nothing; a second single drawn from a linked end
/// shares its link (a turnout); the pointer on a track already connected (an old one) links nothing.
#[test]
fn t4067_delete_share_and_old_tracks() {
    let Scene { mut a, nodes, xm, .. } = scene(true);
    let [w, x, ..] = nodes;
    let east = new_key(&a, xm, WAY_AB);
    let k = kk(a.w.net.frame().scaled(), a.w.net.node_y[x as usize]);
    let net = &a.w.net;
    let oe = net.piece_tracks(xm).map(|t| net.track(t)).find(|t| t.key == east).unwrap().off as f64 * k;
    let (ends_at_x, next) = (a.w.net.node_ends(x).len() as u32, a.w.net.next_end);
    connect(&mut a, x, oe, 1300.0, -2.0, 1700.0, 60.0);
    assert_eq!(a.w.net.next_end - next, ends_at_x + 1, "an id for each end at X and the new one, none given twice");
    let link = join_at(&a, xm, east, x);
    assert!(link.is_link());
    let single = a.route_pieces[0];
    assert_eq!(a.w.net.edge_recs[single as usize].single_join(if a.w.net.edge_a[single as usize] == x { 0 } else { 1 }), link);
    // a second single from the same end: the same link
    connect(&mut a, x, oe, 1000.0, -2.0, 1500.0, 30.0);
    let second = a.route_pieces[0];
    assert_eq!(a.w.net.edge_recs[second as usize].single_join(if a.w.net.edge_a[second as usize] == x { 0 } else { 1 }), link, "a turnout");
    assert_eq!(join_at(&a, xm, east, x), link);
    // (and the first single is not linked to the second, which leaves X on the same side)
    let first_end = single << 1 | (a.w.net.edge_a[single as usize] != x) as u32;
    assert!(a.w.net.linked_ends(first_end, 0).iter().all(|e| e.0 >> 1 == xm), "{:?}", a.w.net.linked_ends(first_end, 0));
    // T-5121: the pointer on an already-connected track of a 3+ bundle links to that track too (merging onto it),
    // leaving the bundle's own records unchanged
    let before: Vec<_> = a.w.net.edge_recs[xm as usize].recs().to_vec();
    let old = a.w.net.piece_tracks(xm).map(|t| a.w.net.track(t)).find(|t| t.key < 2 && t.way == WAY_AB).unwrap().off as f64 * k;
    connect(&mut a, x, old, 700.0, -2.0, 1200.0, -120.0);
    let third = a.route_pieces[0];
    assert!(a.w.net.edge_recs[third as usize].single_join(if a.w.net.edge_a[third as usize] == x { 0 } else { 1 }).is_link());
    assert_eq!(a.w.net.edge_recs[xm as usize].recs(), &before[..]);
    // both singles deleted: the track's end holds its link, which no other end at X holds, so nothing reaches it
    assert!(path_to(&a, w, xm, east, 0).is_some());
    for p in [single, second] {
        assert_eq!(a.delete_edge(p), 0, "{}", a.issues());
    }
    assert_eq!(join_at(&a, xm, east, x), link);
    assert!(path_to(&a, w, xm, east, 0).is_none(), "connected to nothing");
}

/// T-4772 (notes/T-4758.md, "A feeder removed"): an anchor S on X - M with a platform on each of its four tracks, the new
/// eastbound track fed by singles linked at X and Y. Two lines W - S - E stop on the two eastbound platforms, the second
/// on the new track (no line uses it); the single at X deleted, the second line can no longer reach its pick, so it stops
/// on the platform it reaches, still runs, and its pick follows.
#[test]
fn t4772_a_feeder_deleted_moves_a_line_to_the_platform_it_reaches() {
    let Scene { mut a, nodes, xm, .. } = scene(true);
    let [w, x, _, y, e] = nodes;
    let east = new_key(&a, xm, WAY_AB);
    let k = kk(a.w.net.frame().scaled(), a.w.net.node_y[x as usize]);
    let oe = {
        let net = &a.w.net;
        net.piece_tracks(xm).map(|t| net.track(t)).find(|t| t.key == east).unwrap().off as f64 * k
    };
    let feeder = connect(&mut a, x, oe, 1300.0, -2.0, 1700.0, 60.0);
    connect(&mut a, y, oe, 6700.0, -2.0, 6300.0, 60.0);
    let s = super::plats_tests::anchor_on_every_track(&mut a, xm, 1000.0);
    let old = a.w.net.edge_recs[xm as usize].recs().iter().zip(a.w.net.slot_ways(xm)).find(|(r, w)| r.key < 2 && *w == WAY_AB).unwrap().0.key;
    let pick = |a: &TrackApi, l: u32| a.w.net.line_plats(l).iter().find(|p| p.0 == s && p.1 == 0).map(|p| p.2);
    let l1 = line(&mut a, &[w, s, e]);
    let l2 = line(&mut a, &[w, s, e]);
    assert!(runs(&a, l1) && runs(&a, l2));
    assert_eq!((pick(&a, l1), pick(&a, l2)), (Some(old), Some(east)), "one line on each eastbound platform: {:?} {:?}", a.w.net.line_plats(l1), a.w.net.line_plats(l2));
    assert!(a.w.net.line_path(l2).iter().any(|&p| path_edge(p) == feeder), "the second line comes in over the single");
    assert_eq!(a.delete_edge(feeder), 0, "{}", a.issues());
    assert!(runs(&a, l2), "the second line still runs");
    assert_eq!(pick(&a, l2), Some(old), "on the eastbound platform it reaches: {:?}", a.w.net.line_plats(l2));
    assert!(a.w.net.line_path(l2).iter().all(|&p| path_edge(p) != feeder));
    assert_eq!(pick(&a, l1), Some(old), "the first line untouched");
}

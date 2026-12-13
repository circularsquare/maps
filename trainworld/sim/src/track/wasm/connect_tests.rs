//! T-4067: an added track connected manually. A double made 4 tracks (Add a track twice on its left, the new pair
//! loose at the junctions X and Y); a single drawn from each new track's end there, the pointer on that track, to the
//! double beyond is linked to that track alone (`Join::Link`), so lines set on the new tracks run, each way on its
//! own new track. Saved and loaded the same, undone exactly; a deleted single leaves its track connected to nothing;
//! a second single drawn from a linked end shares its link; the pointer on a connected track links nothing.

use super::*;
use crate::track::compile::{WAY_AB, WAY_BA};
use crate::track::net::{path_edge, path_key, PathEntry};
use crate::track::wasm::test_util::{api_rich_side as api, at_node, ends, free, node_near, plat_of};

#[test]
fn t6416_four_singles_between_quads_cross_nothing() {
    let mut a = api(true);
    for x in [0.0, 2100.0] {
        assert_eq!(a.add_route(&ends(free(x, 0.0), free(x + 1500.0, 0.0)), &[], 4, false), 0, "{}", a.issues());
    }
    let (l, r) = (node_near(&a, 1500.0, 0.0), node_near(&a, 2100.0, 0.0));
    let left = piece(&a, node_near(&a, 0.0, 0.0), l);
    let right = piece(&a, r, node_near(&a, 3600.0, 0.0));
    let targets = [0, 3, 2, 1].map(|slot: usize| {
        [(left, a.w.net.edge_len[left as usize]), (right, 0.0)].map(|(e, s)| {
            let key = a.w.net.edge_recs[e as usize].recs()[slot].key;
            a.w.net.rail(e, key).point(s)
        })
    });
    for [[x, y, _], [u, v, _]] in targets {
        a.set_route_join(&[x, y, u, v]);
        assert_eq!(a.add_route(&ends(at_node(&a, l), at_node(&a, r)), &[], 1, false), 0, "{}", a.issues());
        a.set_route_join(&[]);
    }
    let n = &a.w.net;
    assert!(n.crossings.is_empty(), "{:?}", n.crossings);
    for v in [l, r] {
        assert!(!crate::track::capacity::junction_crosses(n, v), "false junction at {v}");
    }
    let mut rails = vec![];
    for i in 0..n.edge_count() {
        let e = i as u32;
        if !n.edge_ok(e) || e == left || e == right {
            continue;
        }
        for rec in n.edge_recs[i].recs() {
            let rail = n.rail(e, rec.key);
            rails.push([l, r].map(|node| rail.point(if n.edge_a[i] == node { 0.0 } else { rail.len() })));
        }
    }
    assert_eq!(rails.len(), 4);
    for pair in targets {
        assert!(rails.iter().any(|ends| ends.iter().zip(pair).all(|(p, q)| (p[0] - q[0]).hypot(p[1] - q[1]) < 0.001)), "{pair:?} vs {rails:?}");
    }
    assert_eq!(a.add_route(&ends(free(1600.0, -1000.0), free(2000.0, 1000.0)), &[], 2, false), 0, "{}", a.issues());
    assert_eq!(a.w.net.crossings.len(), 2, "{:?}", a.w.net.crossings);
    for pair in [(2, 4), (3, 4)] {
        let c = a.w.net.crossings.iter().find(|c| (c.e1, c.e2) == pair).unwrap_or_else(|| panic!("missing crossing {pair:?}"));
        assert!(matches!(c.kind, crate::track::net::CrossKind::Flat(_)), "{c:?}");
        assert!((c.x - 1800.0).hypot(c.y) < 0.001, "{c:?}");
    }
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

#[test]
fn t6422_a_double_off_a_bundle_eases_like_a_single() {
    use crate::track::lateral::{ease_value, Shape};
    let mut a = api(true);
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(1500.0, 0.0)), &[], 8, false), 0, "{}", a.issues());
    assert_eq!(a.add_route(&ends(free(2100.0, 0.0), free(4000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    let (l, r) = (node_near(&a, 1500.0, 0.0), node_near(&a, 2100.0, 0.0));
    let far = piece(&a, r, node_near(&a, 4000.0, 0.0));
    a.set_route_join(&[1500.0, -12.0 * kk(a.w.net.frame().scaled(), 0.0), 2100.0, 0.0]);
    assert_eq!(a.add_route(&ends(at_node(&a, l), at_node(&a, r)), &[], 2, false), 0, "{}", a.issues());

    let p = piece(&a, l, r);
    let net = &a.w.net;
    let len = net.edge_len[p as usize];
    let tracks = &net.edge_recs[p as usize];
    assert_eq!(tracks.eases().len(), 2);
    for rec in tracks.eases() {
        assert_eq!(rec.shape, Shape::Smooth);
        assert_eq!(rec.len_m()[1], 160.0_f64.min(len));
    }
    let slope_change = |offset: &dyn Fn(f64) -> f64| {
        (1..len as usize).map(|i| {
            let s = i as f64;
            (offset(s + 1.0) - 2.0 * offset(s) + offset(s - 1.0)).abs()
        }).fold(0.0, f64::max)
    };
    let single = slope_change(&|s| ease_value(Shape::Smooth, [0.0, 6.0], [0.0, len], [0.0, 80.0], s));
    assert_eq!(tracks.recs().len(), 2);
    for (slot, rail) in tracks.recs().iter().enumerate() {
        let change = slope_change(&|s| net.track_laid_at(p, rail.key, s));
        assert!(change <= single, "slot {slot}: slope change {change} exceeds {single}");
        let (x, y, _) = net.track_pos_at(p, rail.key, len);
        let (u, v, _) = net.track_pos_at(far, net.edge_recs[far as usize].recs()[slot].key, 0.0);
        assert!((x - u).hypot(y - v) / net.k_at(y) < 0.001, "slot {slot} misses the far rail");
    }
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
            d.back = Some(crate::track::net::RoutedBack { stops: back_stops, path: back });
            assert_eq!(a.run(Op::Line { id: l2, data: Some(d) }), 0, "{}", a.issues());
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
    let pick = |a: &TrackApi, l: u32| plat_of(&a.w.net,l).iter().find(|p| p.0 == s && p.1 == 0).map(|p| p.2);
    let l1 = line(&mut a, &[w, s, e]);
    let l2 = line(&mut a, &[w, s, e]);
    assert_eq!(a.platform_stop(l2, s, 0, east as u32), 0, "{}", a.issues());
    assert_eq!(a.set_line_exact(l2, true), 0, "{}", a.issues());
    assert_eq!(a.set_line_exact(l2, false), 0, "{}", a.issues());
    assert!(runs(&a, l1) && runs(&a, l2));
    assert_eq!((pick(&a, l1), pick(&a, l2)), (Some(old), Some(east)), "one line on each eastbound platform: {:?} {:?}", plat_of(&a.w.net,l1), plat_of(&a.w.net,l2));
    assert!(a.w.net.line_path(l2).iter().any(|&p| path_edge(p) == feeder), "the second line comes in over the single");
    assert_eq!(a.delete_edge(feeder), 0, "{}", a.issues());
    assert!(runs(&a, l2), "the second line still runs");
    assert_eq!(pick(&a, l2), Some(old), "on the eastbound platform it reaches: {:?}", plat_of(&a.w.net,l2));
    assert!(a.w.net.line_path(l2).iter().all(|&p| path_edge(p) != feeder));
    assert_eq!(pick(&a, l1), Some(old), "the first line untouched");
}

/// T-6186 (R70): two corner-free singles from a double's end node D to a quad's end node Q (both her short-stroke
/// 60 m gap and a 600 m gap longer than two `EASE_M`) join into one double piece in either drawing order, with no
/// overlap refusal, no crossing, monotone >= pitch separation, kept rail and way untouched, exact end pairings, clean
/// preview, and clean undo.
#[test]
fn t6186_two_singles_double_to_quad_make_one_double() {
    use crate::track::params::TRACK_PITCH_M;

    for gap_m in [60.0_f64, 600.0] {
        for (order, first_pair, second_pair) in [
            ("left-then-right", (0usize, 1usize), (1usize, 2usize)),
            ("right-then-left", (1usize, 2usize), (0usize, 1usize)),
        ] {
            let label = format!("gap={gap_m:.0}m {order}");
            let label = label.as_str();
            let qx = 1500.0 + gap_m;
            let mut a = api(true);
            assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(1500.0, 0.0)), &[], 2, false), 0, "{label}: {}", a.issues());
            assert_eq!(a.add_route(&ends(free(qx, 0.0), free(qx + 1900.0, 0.0)), &[], 4, false), 0, "{label}: {}", a.issues());
            let d_node = node_near(&a, 1500.0, 0.0);
            let q_node = node_near(&a, qx, 0.0);
        let e_dbl = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e) && a.w.net.edge_tracks[e as usize] == 2).unwrap();
        let e_quad = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e) && a.w.net.edge_tracks[e as usize] == 4).unwrap();

        let slot_pt = |a: &TrackApi, e: u32, slot: usize, s: f64| -> (f64, f64) {
            let key = a.w.net.edge_recs[e as usize].recs()[slot].key;
            let (x, y, _) = a.w.net.track_pos_at(e, key, s);
            (x, y)
        };

        // Lay first single.
        let (x0, y0) = slot_pt(&a, e_dbl, first_pair.0, a.w.net.edge_len[e_dbl as usize]);
        let (x1, y1) = slot_pt(&a, e_quad, first_pair.1, 0.0);
        a.set_route_join(&[x0, y0, x1, y1]);
        assert_eq!(a.add_route(&ends(at_node(&a, d_node), at_node(&a, q_node)), &[], 1, false), 0, "{label} first: {}", a.issues());
        a.set_route_join(&[]);

        let p = (0..a.w.net.edge_count() as u32)
            .find(|&e| a.w.net.edge_ok(e) && ((a.w.net.edge_a[e as usize] == d_node && a.w.net.edge_b[e as usize] == q_node) || (a.w.net.edge_a[e as usize] == q_node && a.w.net.edge_b[e as usize] == d_node)))
            .unwrap();
        let kept_key = a.w.net.edge_recs[p as usize].recs()[0].key;
        let kept_way = a.w.net.slot_ways(p)[0];
        let kept_set = a.w.net.edge_recs[p as usize].recs()[0].set;
        let p_len = a.w.net.edge_len[p as usize];
        let kept_pts: Vec<[f64; 2]> = (0..=(p_len / 5.0).ceil() as usize)
            .map(|i| {
                let s = (i as f64 * 5.0).min(p_len);
                let (x, y, _) = a.w.net.track_pos_at(p, kept_key, s);
                [x, y]
            })
            .collect();
        let before = vec![(p, kept_key, kept_pts)];

        // Preview and lay second single.
        let (sx0, sy0) = slot_pt(&a, e_dbl, second_pair.0, a.w.net.edge_len[e_dbl as usize]);
        let (sx1, sy1) = slot_pt(&a, e_quad, second_pair.1, 0.0);
        let route_ends = ends(at_node(&a, d_node), at_node(&a, q_node));
        a.set_route_join(&[sx0, sy0, sx1, sy1]);
        let prev = a.preview_route(&route_ends, &[], 1, false);
        assert_eq!(prev[0], 1.0, "{label} preview refused: {}", a.issues());
        let (dx, dy) = (a.w.net.node_x[d_node as usize], a.w.net.node_y[d_node as usize]);
        assert!((prev[5] - dx).hypot(prev[6] - dy) < 0.05, "{label} preview verts start off clicked node: ({}, {}) vs ({dx}, {dy})", prev[5], prev[6]);

        a.set_route_join(&[sx0, sy0, sx1, sy1]);
        assert_eq!(a.add_route(&route_ends, &[], 1, false), 0, "{label} second: {}", a.issues());
        a.set_route_join(&[]);

        // Exactly one live piece joins D and Q, with 2 tracks and no crossings.
        let between: Vec<u32> = (0..a.w.net.edge_count() as u32)
            .filter(|&e| a.w.net.edge_ok(e) && ((a.w.net.edge_a[e as usize] == d_node && a.w.net.edge_b[e as usize] == q_node) || (a.w.net.edge_a[e as usize] == q_node && a.w.net.edge_b[e as usize] == d_node)))
            .collect();
        assert_eq!(between, vec![p], "{label}: expected single piece between D and Q");
        assert_eq!(a.w.net.edge_tracks[p as usize], 2, "{label}: expected 2 tracks on P");
        assert!(a.w.net.crossings.iter().all(|c| c.e1 != p && c.e2 != p), "{label}: unexpected crossing on P: {:?}", a.w.net.crossings);

        // Two rails stay at least TRACK_PITCH_M - 1 mm apart every 5 m.
        let recs = a.w.net.edge_recs[p as usize].recs();
        let (k0, k1) = (recs[0].key, recs[1].key);
        let len_after = a.w.net.edge_len[p as usize];
        for i in 0..=(len_after / 5.0).ceil() as usize {
            let s = (i as f64 * 5.0).min(len_after);
            let (ax, ay, _) = a.w.net.track_pos_at(p, k0, s);
            let (bx, by, _) = a.w.net.track_pos_at(p, k1, s);
            let gap = (ax - bx).hypot(ay - by) / a.w.net.k_at((ay + by) * 0.5);
            assert!(gap >= TRACK_PITCH_M - 0.001, "{label}: rails pinch to {gap:.4} m at s={s:.1}");
        }

        // First single's rail, way, and `set` untouched.
        super::offset_tests::assert_rails_kept(label, &a.w.net, &before, 1.0);
        let kept_slot = a.w.net.edge_recs[p as usize].slot_of(kept_key).unwrap() as usize;
        assert_eq!(a.w.net.slot_ways(p)[kept_slot], kept_way, "{label}: kept way changed");
        assert_eq!(a.w.net.edge_recs[p as usize].recs()[kept_slot].set, kept_set, "{label}: kept set changed");

        // Each new end is paired only with its picked track at D and Q.
        let new_slot = 1 - kept_slot;
        let new_rec = a.w.net.edge_recs[p as usize].recs()[new_slot];
        assert_eq!(new_rec.join, [Join::Link; 2], "{label}: new track joins");
        let w_d = if a.w.net.edge_a[p as usize] == d_node { 0 } else { 1 };
        let w_q = 1 - w_d;
        let dbl_end_id = a.w.net.edge_recs[e_dbl as usize].recs()[second_pair.0].end[1];
        let quad_end_id = a.w.net.edge_recs[e_quad as usize].recs()[second_pair.1].end[0];
        let peers = |node: u32, id: u32| -> Vec<u32> {
            a.w.net.conns_at(node).iter().filter_map(|&(u, v)| if u == id { Some(v) } else if v == id { Some(u) } else { None }).collect()
        };
        assert_eq!(peers(d_node, new_rec.end[w_d]), vec![dbl_end_id], "{label}: D pairing");
        assert_eq!(peers(q_node, new_rec.end[w_q]), vec![quad_end_id], "{label}: Q pairing");

        // Undo leaves one single again.
        assert_eq!(a.undo(), 0, "{label}: undo failed: {}", a.issues());
        assert_eq!(a.w.net.edge_tracks[p as usize], 1, "{label}: after undo");
        }
    }
}

/// T-6186 (R70): two corner-free singles between two offset, angled doubles (Shape B), the first set one way with the
/// arrow tool and the second drawn backwards (Q -> D) with a picked direction, merge into one double with no flat
/// crossing, end ids/joins on P's true ends, kept track's rail/way/set untouched, and picked way flipped into P's frame.
#[test]
fn t6186_two_singles_double_to_double_make_one_double() {
    use crate::track::params::TRACK_PITCH_M;

    let mut a = api(true);
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(1500.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    let ang = 10.0_f64.to_radians();
    let (qx, qy) = (2100.0, 150.0);
    assert_eq!(a.add_route(&ends(free(qx, qy), free(qx + 1500.0 * ang.cos(), qy + 1500.0 * ang.sin())), &[], 2, false), 0, "{}", a.issues());
    let d_node = node_near(&a, 1500.0, 0.0);
    let q_node = node_near(&a, qx, qy);
    let e_d = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e) && a.w.net.edge_b[e as usize] == d_node).unwrap();
    let e_q = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e) && a.w.net.edge_a[e as usize] == q_node).unwrap();

    let slot_pt = |a: &TrackApi, e: u32, slot: usize, s: f64| -> (f64, f64) {
        let key = a.w.net.edge_recs[e as usize].recs()[slot].key;
        let (x, y, _) = a.w.net.track_pos_at(e, key, s);
        (x, y)
    };

    // First single: D slot 0 -> Q slot 0, then set one way with the arrow tool.
    let (x0, y0) = slot_pt(&a, e_d, 0, a.w.net.edge_len[e_d as usize]);
    let (x1, y1) = slot_pt(&a, e_q, 0, 0.0);
    a.set_route_join(&[x0, y0, x1, y1]);
    assert_eq!(a.add_route(&ends(at_node(&a, d_node), at_node(&a, q_node)), &[], 1, false), 0, "first: {}", a.issues());
    a.set_route_join(&[]);

    let p = (0..a.w.net.edge_count() as u32)
        .find(|&e| a.w.net.edge_ok(e) && a.w.net.edge_a[e as usize] == d_node && a.w.net.edge_b[e as usize] == q_node)
        .unwrap();
    assert_eq!(a.set_tracks_way(&[p], &[0], &[WAY_BA]), 0, "arrow tool: {}", a.issues());

    let kept_key = a.w.net.edge_recs[p as usize].recs()[0].key;
    let kept_way = a.w.net.slot_ways(p)[0];
    let kept_set = a.w.net.edge_recs[p as usize].recs()[0].set;
    let p_len = a.w.net.edge_len[p as usize];
    let kept_pts: Vec<[f64; 2]> = (0..=(p_len / 5.0).ceil() as usize)
        .map(|i| {
            let s = (i as f64 * 5.0).min(p_len);
            let (x, y, _) = a.w.net.track_pos_at(p, kept_key, s);
            [x, y]
        })
        .collect();
    let before = vec![(p, kept_key, kept_pts)];

    // Second single: drawn backwards from Q slot 1 to D slot 1 with picked direction back in stroke (D -> Q, distinct from kept WAY_BA).
    let (sx0, sy0) = slot_pt(&a, e_q, 1, 0.0);
    let (sx1, sy1) = slot_pt(&a, e_d, 1, a.w.net.edge_len[e_d as usize]);
    let route_ends = ends(at_node(&a, q_node), at_node(&a, d_node));
    a.set_route_ways(&[WAY_BA]);
    a.set_route_join(&[sx0, sy0, sx1, sy1]);
    let prev = a.preview_route(&route_ends, &[], 1, false);
    assert_eq!(prev[0], 1.0, "preview refused: {}", a.issues());
    assert!((prev[5] - qx).hypot(prev[6] - qy) < 0.05, "preview verts start off Q: ({}, {}) vs ({qx}, {qy})", prev[5], prev[6]);
    assert_eq!(a.route_slot_ways(), vec![WAY_BA], "preview slot_ways reports new track only in stroke order");

    a.set_route_join(&[sx0, sy0, sx1, sy1]);
    assert_eq!(a.add_route(&route_ends, &[], 1, false), 0, "second: {}", a.issues());
    a.set_route_join(&[]);
    a.set_route_ways(&[]);

    // One live piece between D and Q with 2 tracks and no flat crossing.
    let between: Vec<u32> = (0..a.w.net.edge_count() as u32)
        .filter(|&e| a.w.net.edge_ok(e) && ((a.w.net.edge_a[e as usize] == d_node && a.w.net.edge_b[e as usize] == q_node) || (a.w.net.edge_a[e as usize] == q_node && a.w.net.edge_b[e as usize] == d_node)))
        .collect();
    assert_eq!(between, vec![p], "expected one piece between D and Q");
    assert_eq!(a.w.net.edge_tracks[p as usize], 2, "expected 2 tracks on P");
    assert!(a.w.net.crossings.iter().all(|c| c.e1 != p && c.e2 != p), "unexpected crossing: {:?}", a.w.net.crossings);
    assert!(a.w.net.crossings.iter().all(|c| !matches!(c.kind, crate::track::net::CrossKind::Flat(_))), "flat crossing stored: {:?}", a.w.net.crossings);

    // Rails stay at least TRACK_PITCH_M - 1 mm apart every 5 m; kept rail, way, and `set` untouched.
    let recs = a.w.net.edge_recs[p as usize].recs();
    let (k0, k1) = (recs[0].key, recs[1].key);
    let len_after = a.w.net.edge_len[p as usize];
    for i in 0..=(len_after / 5.0).ceil() as usize {
        let s = (i as f64 * 5.0).min(len_after);
        let (ax, ay, _) = a.w.net.track_pos_at(p, k0, s);
        let (bx, by, _) = a.w.net.track_pos_at(p, k1, s);
        let gap = (ax - bx).hypot(ay - by) / a.w.net.k_at((ay + by) * 0.5);
        assert!(gap >= TRACK_PITCH_M - 0.001, "rails pinch to {gap:.4} m at s={s:.1}");
    }
    super::offset_tests::assert_rails_kept("shape B", &a.w.net, &before, 1.0);
    let kept_slot = a.w.net.edge_recs[p as usize].slot_of(kept_key).unwrap() as usize;
    assert_eq!(a.w.net.slot_ways(p)[kept_slot], kept_way, "kept way changed");
    assert_eq!(a.w.net.edge_recs[p as usize].recs()[kept_slot].set, kept_set, "kept set changed");

    // New track has Link joins and exact pairings on P's true ends (a = D, b = Q), and runs WAY_AB (D -> Q) with set = true.
    let new_slot = 1 - kept_slot;
    let new_rec = a.w.net.edge_recs[p as usize].recs()[new_slot];
    assert_eq!(new_rec.join, [Join::Link; 2]);
    assert_ne!(new_rec.end[0], 0);
    assert_ne!(new_rec.end[1], 0);
    assert_eq!(a.w.net.slot_ways(p)[new_slot], WAY_AB, "picked back (D->Q) direction must flip to WAY_AB in P's a->b frame");
    assert!(new_rec.set, "picked direction must be marked set = true");
    let d_end_id = a.w.net.edge_recs[e_d as usize].recs()[1].end[1];
    let q_end_id = a.w.net.edge_recs[e_q as usize].recs()[1].end[0];
    let peers = |node: u32, id: u32| -> Vec<u32> {
        a.w.net.conns_at(node).iter().filter_map(|&(u, v)| if u == id { Some(v) } else if v == id { Some(u) } else { None }).collect()
    };
    assert_eq!(peers(d_node, new_rec.end[0]), vec![d_end_id], "P.a (D) pairing");
    assert_eq!(peers(q_node, new_rec.end[1]), vec![q_end_id], "P.b (Q) pairing");

    assert_eq!(a.undo(), 0, "undo failed: {}", a.issues());
    assert_eq!(a.w.net.edge_tracks[p as usize], 1);
}

/// T-6186 (R70): unequal-end singles and a third track beside a ramped double copy the adjacent kept track's stored
/// ramps under the new key and add a Smooth remainder ramp for any extra end widening, so rails never pinch below `TRACK_PITCH_M`.
#[test]
fn t6186_ramped_singles_and_third_track_never_pinch() {
    use crate::track::params::TRACK_PITCH_M;

    let slot_pt = |a: &TrackApi, e: u32, slot: usize, s: f64| -> (f64, f64) {
        let key = a.w.net.edge_recs[e as usize].recs()[slot].key;
        let (x, y, _) = a.w.net.track_pos_at(e, key, s);
        (x, y)
    };
    let assert_no_pinch = |label: &str, a: &TrackApi, p: u32| {
        let recs = a.w.net.edge_recs[p as usize].recs();
        let len = a.w.net.edge_len[p as usize];
        for pair in recs.windows(2) {
            for i in 0..=(len / 5.0).ceil() as usize {
                let s = (i as f64 * 5.0).min(len);
                let (ax, ay, _) = a.w.net.track_pos_at(p, pair[0].key, s);
                let (bx, by, _) = a.w.net.track_pos_at(p, pair[1].key, s);
                let gap = (ax - bx).hypot(ay - by) / a.w.net.k_at((ay + by) * 0.5);
                assert!(gap >= TRACK_PITCH_M - 0.001, "{label}: rails pinch to {gap:.4} m at s={s:.1}");
            }
        }
    };

    // 1. Double (0..1500) to quad (2100..4000): first single D0 (+2) -> Q0 (+6) carries Smooth EASE_M ramps;
    // second single D1 (-2) -> Q2 (-2) (same-sign d) and D1 (-2) -> Q3 (-6) (opposite-sign d=[+2, -2]) both match it.
    for (label, q_slot) in [("unequal-same-sign", 2usize), ("unequal-opposite-sign", 3usize)] {
        let mut a = api(true);
        assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(1500.0, 0.0)), &[], 2, false), 0, "{label}: {}", a.issues());
        assert_eq!(a.add_route(&ends(free(2100.0, 0.0), free(4000.0, 0.0)), &[], 4, false), 0, "{label}: {}", a.issues());
        let d_node = node_near(&a, 1500.0, 0.0);
        let q_node = node_near(&a, 2100.0, 0.0);
        let e_dbl = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e) && a.w.net.edge_tracks[e as usize] == 2).unwrap();
        let e_quad = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e) && a.w.net.edge_tracks[e as usize] == 4).unwrap();

        let (x0, y0) = slot_pt(&a, e_dbl, 0, a.w.net.edge_len[e_dbl as usize]);
        let (x1, y1) = slot_pt(&a, e_quad, 0, 0.0);
        a.set_route_join(&[x0, y0, x1, y1]);
        assert_eq!(a.add_route(&ends(at_node(&a, d_node), at_node(&a, q_node)), &[], 1, false), 0, "{label} first: {}", a.issues());
        a.set_route_join(&[]);

        let p = (0..a.w.net.edge_count() as u32)
            .find(|&e| a.w.net.edge_ok(e) && a.w.net.edge_a[e as usize] == d_node && a.w.net.edge_b[e as usize] == q_node)
            .unwrap();
        assert!(!a.w.net.edge_recs[p as usize].eases().is_empty(), "{label}: first single must carry stored ramps");
        let kept_key = a.w.net.edge_recs[p as usize].recs()[0].key;
        let p_len = a.w.net.edge_len[p as usize];
        let before = vec![(
            p,
            kept_key,
            (0..=(p_len / 5.0).ceil() as usize)
                .map(|i| {
                    let (x, y, _) = a.w.net.track_pos_at(p, kept_key, (i as f64 * 5.0).min(p_len));
                    [x, y]
                })
                .collect(),
        )];

        let (sx0, sy0) = slot_pt(&a, e_dbl, 1, a.w.net.edge_len[e_dbl as usize]);
        let (sx1, sy1) = slot_pt(&a, e_quad, q_slot, 0.0);
        a.set_route_join(&[sx0, sy0, sx1, sy1]);
        assert_eq!(a.add_route(&ends(at_node(&a, d_node), at_node(&a, q_node)), &[], 1, false), 0, "{label} second: {}", a.issues());
        a.set_route_join(&[]);

        assert_eq!(a.w.net.edge_tracks[p as usize], 2, "{label}: merged into P");
        assert!(a.w.net.crossings.iter().all(|c| c.e1 != p && c.e2 != p), "{label}: no crossing");
        assert_no_pinch(label, &a, p);
        super::offset_tests::assert_rails_kept(label, &a.w.net, &before, 1.0);
    }

    // 2. Third track beside a ramped double (quad 0..1500 to quad 2100..4000, double slots 0,1 -> 1,2, then single 2 -> 3).
    let mut a = api(true);
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(1500.0, 0.0)), &[], 4, false), 0, "q1: {}", a.issues());
    assert_eq!(a.add_route(&ends(free(2100.0, 0.0), free(4000.0, 0.0)), &[], 4, false), 0, "q2: {}", a.issues());
    let n1 = node_near(&a, 1500.0, 0.0);
    let n2 = node_near(&a, 2100.0, 0.0);
    let q1 = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e) && a.w.net.edge_b[e as usize] == n1).unwrap();
    let q2 = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e) && a.w.net.edge_a[e as usize] == n2).unwrap();

    // Double from q1 slots 0,1 (midpoint +4) to q2 slots 1,2 (midpoint 0): carries Smooth ramps.
    let (d0x, d0y) = (1500.0, 4.0 * kk(a.w.net.frame().scaled(), 0.0));
    let (d1x, d1y) = (2100.0, 0.0);
    a.set_route_join(&[d0x, d0y, d1x, d1y]);
    assert_eq!(a.add_route(&ends(at_node(&a, n1), at_node(&a, n2)), &[], 2, false), 0, "double: {}", a.issues());
    a.set_route_join(&[]);

    let p = (0..a.w.net.edge_count() as u32)
        .find(|&e| a.w.net.edge_ok(e) && a.w.net.edge_a[e as usize] == n1 && a.w.net.edge_b[e as usize] == n2)
        .unwrap();
    assert!(!a.w.net.edge_recs[p as usize].eases().is_empty(), "double must carry stored Smooth ramps");
    let p_len = a.w.net.edge_len[p as usize];
    let before: Vec<_> = a.w.net.edge_recs[p as usize]
        .recs()
        .iter()
        .map(|r| {
            let pts = (0..=(p_len / 5.0).ceil() as usize)
                .map(|i| {
                    let (x, y, _) = a.w.net.track_pos_at(p, r.key, (i as f64 * 5.0).min(p_len));
                    [x, y]
                })
                .collect();
            (p, r.key, pts)
        })
        .collect();

    let (sx0, sy0) = slot_pt(&a, q1, 2, a.w.net.edge_len[q1 as usize]);
    let (sx1, sy1) = slot_pt(&a, q2, 3, 0.0);
    a.set_route_join(&[sx0, sy0, sx1, sy1]);
    assert_eq!(a.add_route(&ends(at_node(&a, n1), at_node(&a, n2)), &[], 1, false), 0, "third track: {}", a.issues());
    a.set_route_join(&[]);

    assert_eq!(a.w.net.edge_tracks[p as usize], 3, "third track merged into P");
    assert!(a.w.net.crossings.iter().all(|c| c.e1 != p && c.e2 != p), "no crossing on 3-track P");
    assert_no_pinch("third-beside-double", &a, p);
    super::offset_tests::assert_rails_kept("third-beside-double", &a.w.net, &before, 1.0);
}

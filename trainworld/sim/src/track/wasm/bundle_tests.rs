//! T-3949: bundles as saved records (notes/T-3949.md).
use super::*;

fn live(a: &TrackApi) -> Vec<u32> {
    (0..a.w.net.edge_count() as u32).filter(|&e| a.w.net.edge_ok(e)).collect()
}
fn route(a: &mut TrackApi, from: [f64; 5], x: f64, y: f64, tracks: u8) -> u32 {
    let ends: Vec<f64> = from.iter().copied().chain([0.0, 0.0, x, y, 0.0]).collect();
    assert_eq!(a.add_route(&ends, &[], tracks, false), 0, "{}", a.issues());
    a.route_end()
}
/// Each live piece's bundle and slot, by piece.
fn bundles(a: &TrackApi) -> Vec<(u32, Bundle)> {
    live(a).into_iter().map(|e| (e, a.w.net.edge_bundle[e as usize])).collect()
}
/// The pieces grouped by bundle, each group split by slot, sorted: what two networks with the same pieces must share
/// whatever their bundle ids and slot numbers.
fn grouping(a: &TrackApi) -> Vec<Vec<Vec<u32>>> {
    let mut by: std::collections::BTreeMap<u32, std::collections::BTreeMap<u8, Vec<u32>>> = Default::default();
    for (e, b) in bundles(a) {
        if b.is_some() {
            by.entry(b.id).or_default().entry(b.slot).or_default().push(e);
        }
    }
    let mut out: Vec<Vec<Vec<u32>>> = by.into_values().map(|s| {
        let mut v: Vec<Vec<u32>> = s.into_values().collect();
        v.sort();
        v
    }).collect();
    out.sort();
    out
}
/// The save as a build from before bundles wrote it: no `LBN1`.
fn old_save(a: &mut TrackApi) -> Vec<u8> {
    a.w.net.bundles_known = false;
    let bytes = a.save();
    a.w.net.bundles_known = true;
    assert!(!bytes.windows(4).any(|w| w == b"LBN1"));
    bytes
}
fn loaded(bytes: &[u8]) -> TrackApi {
    let mut b = TrackApi::new(-73.985, 40.758, true);
    assert!(b.load(bytes));
    b
}

/// Quad drawn in one stroke is one bundle, the drawn pair in one slot and the express pair in the other; a station on
/// one pair splits a piece and both halves stay; the save carries it all, loads it as it was and writes the same bytes;
/// undo puts back the bundles each step had.
#[test]
fn drawn_quad_is_one_saved_bundle() {
    let mut a = TrackApi::new(-73.985, 40.758, true);
    a.old_quads = true;
    a.set_route_tangent(true);
    route(&mut a, [0.0, 0.0, 0.0, 0.0, 0.0], 3000.0, 0.0, 4);
    let g = grouping(&a);
    assert_eq!(g.len(), 1, "{g:?}");
    assert_eq!(g[0].len(), 2, "two slots");
    let drawn = a.route_pieces.clone();
    assert!(drawn.iter().all(|&e| g[0].iter().any(|s| s.contains(&e))));
    let first = bundles(&a);
    let e = drawn[0];
    let (x, y, _) = geom::pos_at(a.w.net.edge_pieces(e), a.w.net.edge_len[e as usize] / 2.0);
    assert_eq!(a.add_station(2, e, x, y, 200, "Mid".into()), 0, "{}", a.issues());
    let g2 = grouping(&a);
    assert_eq!((g2.len(), g2[0].len()), (1, 2), "{g2:?}");
    assert_eq!(g2[0].iter().map(|s| s.len()).sum::<usize>(), live(&a).len(), "every piece in it");
    let bytes = a.save();
    let b = loaded(&bytes);
    assert_eq!(bundles(&b), bundles(&a));
    assert_eq!(b.save(), bytes);
    assert_eq!(a.undo(), 0);
    assert_eq!(bundles(&a), first);
    assert_eq!(a.undo(), 0);
    assert!(live(&a).is_empty());
}

/// The beside piece at a point is the other slot's, level with it: from the drawn pair the express pair, never the
/// drawn pair's own next piece (the geometry rule before bundles could take that one within 8 m of a joint).
#[test]
fn the_pair_beside_is_the_bundles_other_slot() {
    let mut a = TrackApi::new(-73.985, 40.758, true);
    a.old_quads = true;
    a.set_route_tangent(true);
    let j = route(&mut a, [0.0, 0.0, 0.0, 0.0, 0.0], 1000.0, 0.0, 4);
    route(&mut a, [1.0, j as f64, 0.0, 0.0, 0.0], 2000.0, 0.0, 4);
    let at = |a: &TrackApi, x: f64, y: f64| live(a).into_iter().find(|&e| a.w.net.project(e, x, y).1 < 0.5).unwrap();
    let e = at(&a, 500.0, 0.0);
    let (f, _) = a.pair_beside(e, 500.0).unwrap();
    assert!((a.w.net.project(f, 500.0, 0.0).1 - QUAD_SPACING).abs() < 0.1);
    assert_ne!(a.w.net.edge_bundle[f as usize].slot, a.w.net.edge_bundle[e as usize].slot);
    // carried on from the loose quad end: one bundle, each pair in its own slot on
    let g = grouping(&a);
    assert_eq!((g.len(), g[0].len()), (1, 2), "{g:?}");
    // 6 m from the joint at 1000 m, on the first piece
    let e = at(&a, 994.0, 0.0);
    let beside = a.pair_beside(e, a.w.net.project(e, 994.0, 0.0).0);
    assert!(beside.is_some_and(|(f, _)| f == u32::MAX || a.w.net.edge_bundle[f as usize].slot != a.w.net.edge_bundle[e as usize].slot), "{beside:?}");
}

/// Two doubles drawn apart 8 m off each other are no bundle, and load as none. The same bytes without `LBN1` (a save
/// from before bundles) find them as one by the old rule; that save written again carries the bundle.
#[test]
fn old_saves_find_bundles_once() {
    let mut a = TrackApi::new(-73.985, 40.758, true);
    route(&mut a, [0.0, 0.0, 0.0, 0.0, 0.0], 2000.0, 0.0, 2);
    route(&mut a, [0.0, 0.0, 0.0, QUAD_SPACING, 0.0], 2000.0, QUAD_SPACING, 2);
    assert!(grouping(&a).is_empty());
    let b = loaded(&a.save());
    assert!(grouping(&b).is_empty(), "the save's none stand");
    let old = old_save(&mut a);
    let c = loaded(&old);
    let g = grouping(&c);
    assert_eq!(g, vec![vec![vec![live(&c)[0]], vec![live(&c)[1]]]]);
    assert!(c.save().windows(4).any(|w| w == b"LBN1"));
    assert_eq!(grouping(&loaded(&c.save())), g);
    // drawn quad loses nothing through a save from before bundles
    let mut q = TrackApi::new(-73.985, 40.758, true);
    q.old_quads = true;
    q.set_route_tangent(true);
    let j = route(&mut q, [0.0, 0.0, 0.0, 0.0, 0.0], 1500.0, 0.0, 4);
    route(&mut q, [1.0, j as f64, 0.0, 0.0, 0.0], 2500.0, 600.0, 4);
    let old = old_save(&mut q);
    assert_eq!(grouping(&loaded(&old)), grouping(&q));
    // and quad drawn as by default, its pairs meeting at both ends' nodes: a node of the two pairs' ends is no joint of
    // one pair (the twin links are joined first, and that link would put both in one slot)
    let mut d = TrackApi::new(-73.985, 40.758, true);
    d.old_quads = true;
    let j = route(&mut d, [0.0, 0.0, 0.0, 0.0, 0.0], 2000.0, 0.0, 4);
    route(&mut d, [1.0, j as f64, 0.0, 0.0, 0.0], 4000.0, 500.0, 4);
    let g = grouping(&d);
    assert_eq!(g.len(), 2, "a stroke each: {g:?}");
    let old = old_save(&mut d);
    assert_eq!(grouping(&loaded(&old)), g);
}

/// Doubling up puts the run and its new pair in one bundle, in an edit that undoes; a second time is refused from the
/// bundle, and the pair's removal lets the run double up again.
#[test]
fn doubling_up_makes_a_bundle() {
    let mut a = TrackApi::new(-73.985, 40.758, true);
    a.set_route_tangent(true);
    let j = route(&mut a, [0.0, 0.0, 0.0, 0.0, 0.0], 1000.0, 0.0, 2);
    route(&mut a, [1.0, j as f64, 0.0, 0.0, 0.0], 2000.0, 0.0, 2);
    let run = live(&a);
    assert_eq!(a.double_up(run[0]), 0, "{}", a.issues());
    let g = grouping(&a);
    assert_eq!(g.len(), 1, "{g:?}");
    assert!(g[0].contains(&run), "the run in one slot: {g:?}");
    assert_eq!(g[0].iter().map(|s| s.len()).sum::<usize>(), live(&a).len());
    assert_ne!(a.double_up(run[1]), 0);
    assert!(a.issue_kinds().contains("Alongside"), "{}", a.issue_kinds());
    assert_eq!(grouping(&loaded(&a.save())), g);
    assert_eq!(a.undo(), 0);
    assert!(grouping(&a).is_empty(), "undo takes the bundle off the run too");
    assert_eq!(a.double_up(run[0]), 0, "{}", a.issues());
    let ex: Vec<u32> = live(&a).into_iter().filter(|e| !run.contains(e)).collect();
    assert_eq!(a.delete_pieces(&ex, &[]), 0, "{}", a.issues());
    assert_eq!(a.double_up(run[0]), 0, "nothing beside it any more: {}", a.issues());
}

/// T-3949: what the old saves' rule finds and what it costs, on network bytes (a save's track part) named in
/// `T3949_NETS` (separated by `;`): `cargo test --profile agent bundles_found_on_saves -- --ignored --nocapture`.
#[test]
#[ignore]
fn bundles_found_on_saves() {
    for path in std::env::var("T3949_NETS").expect("T3949_NETS: network bytes, ;-separated").split(';') {
        let net = crate::track::save::decode(&std::fs::read(path).unwrap()).unwrap();
        assert!(!net.bundles_known);
        let mut w = crate::track::world::TrackWorld::new(net);
        let t = std::time::Instant::now();
        crate::track::legacy::find_bundles(&mut w.net);
        let ms = t.elapsed().as_secs_f64() * 1e3;
        let n = &w.net;
        let live = (0..n.edge_count() as u32).filter(|&e| n.edge_ok(e)).count();
        let pieces = (0..n.edge_count()).filter(|&e| n.edge_bundle[e].is_some()).count();
        let largest = n.bundle_members.values().map(|m| m.len()).max().unwrap_or(0);
        eprintln!("{path}: {live} pieces, {} bundles holding {pieces}, the largest {largest}; found in {ms:.1} ms", n.bundle_members.len());
        let t = std::time::Instant::now();
        let scan = crate::track::legacy::twins_by_scan(n);
        eprintln!("  the rule by scanning every piece: {:.1} ms, {} twins", t.elapsed().as_secs_f64() * 1e3, scan.len());
        assert_eq!(crate::track::legacy::twins_by_grid(n), scan, "the grid finds what the scan does");
        let mut a = TrackApi::new(-73.985, 40.758, true);
        assert!(a.load(&std::fs::read(path).unwrap()));
        let t = std::time::Instant::now();
        let rows = a.edge_bundles();
        eprintln!("  edge_bundles: {:.2} ms, {} rows", t.elapsed().as_secs_f64() * 1e3, rows.len() / 3);
    }
}

/// Doubling up constructed track under a settled line puts the run in a bundle with an op per piece: the line's path,
/// rates and runs are the same to the bit after it and after its undo.
#[test]
fn doubling_up_under_a_line_moves_nothing() {
    let mut a = TrackApi::new(-73.985, 40.758, true);
    a.set_route_tangent(true);
    let j = route(&mut a, [0.0, 0.0, 0.0, 0.0, 0.0], 1500.0, 0.0, 2);
    let end = route(&mut a, [1.0, j as f64, 0.0, 0.0, 0.0], 3000.0, 0.0, 2);
    let start = (0..a.w.net.node_count() as u32).find(|&n| a.w.net.node_ok(n) && n != j && n != end).unwrap();
    for (n, name) in [(start, "W"), (end, "E")] {
        assert_eq!(a.add_station(1, n, 0.0, 0.0, 160, name.into()), 0, "{}", a.issues());
    }
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &[start, end], 6, 4, 2, 30.0, 180.0, 0, 0xd7263d, "Rail".into()), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let figures = |a: &TrackApi| {
        let (n, s) = (&a.w.net, &a.w.svc.lines[l as usize]);
        format!("{:?} {:?} {:?} {:?} {:?}", n.line_data(l), n.line_tph[l as usize], s.round_trip, s.trains, s.running)
    };
    let before = figures(&a);
    let run = live(&a);
    assert_eq!(a.double_up(run[0]), 0, "{}", a.issues());
    assert_eq!(grouping(&a).len(), 1);
    assert_eq!(figures(&a), before, "the line as it was");
    assert_eq!(a.undo(), 0);
    assert!(grouping(&a).is_empty());
    assert_eq!(figures(&a), before, "and after the undo");
}

/// Track drawn beside double track 12 m off shares a bundle with the piece it runs along, in the other slot: a station
/// on it takes the name of the one level with it on the first, and the first no longer doubles up (its pair would lie
/// on the beside track). The save keeps it.
#[test]
fn track_drawn_beside_shares_a_bundle() {
    let mut a = TrackApi::new(-73.985, 40.758, true);
    a.set_route_tangent(true);
    route(&mut a, [0.0, 0.0, 0.0, 0.0, 0.0], 3000.0, 0.0, 2);
    let local = live(&a);
    let (x, y, _) = geom::pos_at(a.w.net.edge_pieces(local[0]), 1500.0);
    assert_eq!(a.add_station(2, local[0], x, y, 200, "Mid".into()), 0, "{}", a.issues());
    let local = live(&a);
    a.set_route_beside(local[0], local[0]);
    assert_eq!(a.add_route(&[0.0, 0.0, 200.0, 14.0, 0.0, 0.0, 0.0, 2800.0, 14.0, 0.0], &[], 2, false), 0, "{}", a.issues());
    a.set_route_beside(u32::MAX, u32::MAX);
    let beside: Vec<u32> = live(&a).into_iter().filter(|e| !local.contains(e)).collect();
    assert!((a.w.net.project(beside[0], 1000.0, 0.0).1 - beside::BESIDE_SPACING).abs() < 0.01);
    let g = grouping(&a);
    assert_eq!(g, vec![{ let mut s = vec![local.clone(), beside.clone()]; s.sort(); s }], "both pieces of the run and the route");
    assert_ne!(a.double_up(local[0]), 0);
    assert!(a.issue_kinds().contains("Alongside"), "{}", a.issue_kinds());
    let e = beside[0];
    let s = a.w.net.project(e, 1500.0, 12.0).0;
    let (x, y, _) = geom::pos_at(a.w.net.edge_pieces(e), s);
    assert_eq!(a.add_station(2, e, x, y, 200, String::new()), 0, "{}", a.issues());
    let named = (0..a.w.net.node_count() as u32).filter(|&n| a.w.net.is_station(n) && a.w.net.station_name(n) == "Mid").count();
    assert_eq!(named, 2, "the station beside takes its name");
    assert_eq!(grouping(&loaded(&a.save())), grouping(&a));
}

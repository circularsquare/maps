//! T-3949: bundles as saved records (notes/T-3949.md).
use super::*;
use crate::track::wasm::test_util::live;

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
fn loaded(bytes: &[u8]) -> TrackApi {
    let mut b = TrackApi::new(-73.985, 40.758, true);
    assert!(b.load(bytes));
    b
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

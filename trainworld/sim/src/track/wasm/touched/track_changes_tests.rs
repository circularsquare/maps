use super::TrackApi;
use crate::track::wasm::test_util::{at_node, ends, free, node_near, scenes::{double_line, four_track, piece_near, station_named, TEMPLATE_ISLAND}};
use std::collections::BTreeMap;

type Rows = BTreeMap<u32, [Vec<f64>; 8]>;

fn rows(a: &TrackApi, ids: Option<&[u32]>) -> Rows {
    let mut out = Rows::new();
    macro_rules! read {
        ($whole:ident, $part:ident) => {
            match ids { Some(pieces) => a.$part(pieces), None => a.$whole() }
        };
    }
    macro_rules! group {
        ($table:expr, $data:expr, $stride:expr, $key:expr) => {
            for row in $data.chunks_exact($stride) {
                out.entry(row[$key] as u32).or_default()[$table].extend(row.iter().copied().map(f64::from));
            }
        };
    }
    let tracks = read!(track_rows, track_rows_of);
    let end = 1 + tracks[0] as usize * 7;
    if ids.is_some() { assert_eq!(tracks.len(), end); }
    group!(0, tracks[1..end], 7, 1);
    group!(1, read!(loose_track_ends, loose_track_ends_of), 3, 0);
    let own = read!(own_way_pieces, own_way_pieces_of);
    let mut i = 0;
    while i < own.len() {
        let n = 2 + own[i + 1] as usize;
        group!(2, own[i..i + n], n, 0);
        i += n;
    }
    group!(3, read!(set_way_tracks, set_way_tracks_of), 2, 0);
    group!(4, read!(platform_continues, platform_continues_of), 3, 0);
    group!(5, read!(planned_tracks, planned_tracks_of), 3, 0);
    group!(6, read!(edge_bundles, edge_bundles_of), 3, 0);
    group!(7, read!(spreads, spreads_of), 9, 1);
    out
}

fn step(a: &mut TrackApi, label: &str, edit: impl FnOnce(&mut TrackApi) -> u32) {
    let before = rows(a, None);
    assert_eq!(edit(a), 0, "{label}: {}", a.issues());
    let ids = a.take_track_changes();
    assert!(!ids.contains(&u32::MAX) && ids.windows(2).all(|p| p[0] < p[1]), "{label}: {ids:?}");
    assert!(a.take_track_changes().is_empty());
    let mut after = rows(a, None);
    for e in before.keys().chain(after.keys()) {
        if before.get(e) != after.get(e) {
            assert!(ids.binary_search(e).is_ok(), "{label}: missing piece {e} in {ids:?}");
        }
    }
    after.retain(|e, _| ids.binary_search(e).is_ok());
    assert_eq!(rows(a, Some(&ids)), after, "{label}");
}

#[test]
fn t6556_track_changes_match_whole_reads() {
    let s = double_line();
    let mut a = s.a;
    assert_eq!(a.take_track_changes(), [u32::MAX]);
    let ext = ends(at_node(&a, s.east_end), free(5000.0, 0.0));
    step(&mut a, "extend", |a| a.add_route(&ext, &[], 2, false));
    let e = piece_near(&a, 4000.0, 0.0);
    step(&mut a, "delete neighbour", |a| a.delete_edge(e));
    step(&mut a, "restore neighbour", TrackApi::undo);
    step(&mut a, "bundle", |a| {
        a.set_route_beside(e, e);
        a.add_route(&ends(free(3300.0, 10.0), free(4700.0, 10.0)), &[], 2, false)
    });
    assert!(a.w.net.edge_bundle[e as usize].is_some());
    step(&mut a, "undo bundle", TrackApi::undo);
    step(&mut a, "undo extension", TrackApi::undo);
    step(&mut a, "redo extension", TrackApi::redo);
    let joint = node_near(&a, 5000.0, 0.0);
    let more = ends(at_node(&a, joint), free(7000.0, 0.0));
    step(&mut a, "extend past joint", |a| a.add_route(&more, &[], 2, false));
    step(&mut a, "construct", TrackApi::construct_all);
    step(&mut a, "station at joint", |a| a.add_station(1, s.east_end, 3000.0, 0.0, 120, "Joint".into()));
    step(&mut a, "remove", |a| a.remove_station(s.east_end));
    for label in ["undo removal", "undo station"] {
        step(&mut a, label, TrackApi::undo);
    }
    let across = ends(free(1600.0, -600.0), free(1600.0, 600.0));
    step(&mut a, "hover", |a| { a.preview_route(&across, &[], 2, false); 0 });
    step(&mut a, "cross", |a| a.add_route(&across, &[], 2, false));
    assert!(a.w.net.crossings.iter().any(|c| c.e1 == s.main || c.e2 == s.main));
    step(&mut a, "undo crossing", TrackApi::undo);

    let next = piece_near(&a, 5150.0, 0.0);
    step(&mut a, "island near joint", |a| a.add_station_as(3, next, 5150.0, 0.0, 200, "Island".into(), TEMPLATE_ISLAND, 2, 5150.0, 0.0));
    let island = station_named(&a, "Island");
    assert!(a.w.net.stored_spread(island).iter().any(|p| p.piece == e));
    step(&mut a, "construct island", TrackApi::construct_all);

    let s = four_track();
    let mut a = s.a;
    assert_eq!(a.take_track_changes(), [u32::MAX]);
    // Constructing or lengthening a built platform clears undo history.
    step(&mut a, "planned islands", |a| a.add_station_as(3, s.main, 1250.0, 0.0, 120, "Extra".into(), TEMPLATE_ISLAND, 4, 1250.0, 0.0));
    let extra = station_named(&a, "Extra");
    let pushes = a.spreads();
    step(&mut a, "lengthen islands", |a| a.set_station_props(extra, 200, "Extra".into()));
    assert_ne!(a.spreads(), pushes);
    step(&mut a, "undo lengthening", TrackApi::undo);
    assert_eq!(a.spreads(), pushes);
    step(&mut a, "undo islands", TrackApi::undo);
}

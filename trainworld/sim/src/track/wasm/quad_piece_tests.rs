//! T-4776: the 4 button's one piece of 4 tracks (T-4758 stage F).

use super::*;
use crate::track::wasm::test_util::{api_rich, live};

fn api() -> TrackApi {
    let mut a = api_rich();
    a.set_route_tangent(true);
    a
}

fn free(x0: f64, y0: f64, x1: f64, y1: f64) -> [f64; 10] {
    [0.0, 0.0, x0, y0, 0.0, 0.0, 0.0, x1, y1, 0.0]
}

/// The Advanced row lays a single piece at the price shown by the ghost.
#[test]
fn any_count_lays_one_piece_priced_per_track() {
    let ends = free(0.0, 0.0, 3000.0, 0.0);
    let mut d = api();
    assert_eq!(d.add_route(&ends, &[], 2, false), 0, "{}", d.issues());
    for n in [3u8, 6, 16] {
        let mut a = api();
        let ghost = a.preview_route(&ends, &[], n, false);
        assert_eq!(ghost[0], 1.0, "{n}: {}", a.issues());
        assert_eq!(a.add_route(&ends, &[], n, false), 0, "{n}: {}", a.issues());
        let p = live(&a);
        assert_eq!(p.len(), 1, "{n}: one piece");
        assert_eq!(a.w.net.edge_tracks[p[0] as usize], n);
        let want = crate::track::cost::tracks_share(n) * d.total_cost();
        assert!((a.total_cost() - want).abs() < 1e-6 * want, "{n} tracks cost {} against {want}", a.total_cost());
        assert!((ghost[1] - a.total_cost()).abs() < 1e-6 * want, "{n}: the ghost's {} against {}", ghost[1], a.total_cost());
    }
}

/// From the loose end of an old two-pair quad (a save's, laid here by `old_quads`) the 4 button lays two pairs, each
/// carrying on its own pair; from open ground it lays one piece.
#[test]
fn an_old_quad_carries_on_as_two_pairs() {
    let mut a = api();
    a.old_quads = true;
    assert_eq!(a.add_route(&free(0.0, 0.0, 600.0, 0.0), &[], 4, false), 0, "{}", a.issues());
    a.old_quads = false;
    let old = live(&a);
    assert_eq!(old.len(), 2, "two pairs");
    let bundle = a.w.net.edge_bundle[old[0] as usize];
    assert!(bundle.is_some());
    let end = a.route_end();
    let (x0, y0) = (a.w.net.node_x[end as usize], a.w.net.node_y[end as usize]);
    assert_eq!(a.add_route(&[1.0, end as f64, 0.0, 0.0, 0.0, 0.0, 0.0, x0 + 600.0, y0, 0.0], &[], 4, false), 0, "{}", a.issues());
    assert_eq!(a.route_tracks(), 2);
    let new: Vec<u32> = live(&a).into_iter().filter(|e| !old.contains(e)).collect();
    assert_eq!(new.len(), 2, "{new:?}");
    for &e in &new {
        assert_eq!(a.w.net.edge_tracks[e as usize], 2);
        assert_eq!(a.w.net.edge_bundle[e as usize].id, bundle.id);
    }
    let loose: Vec<f64> = (0..a.w.net.node_count() as u32).filter(|&k| a.w.net.node_ok(k) && a.w.net.node_ports[k as usize].n == 1).map(|k| a.w.net.node_x[k as usize]).collect();
    assert!(loose.iter().all(|&x| x < 100.0 || x > 1100.0), "both pairs carried on: loose ends at {loose:?}");
}

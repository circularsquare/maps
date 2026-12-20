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
    let extension = [1.0, end as f64, 0.0, 0.0, 0.0, 0.0, 0.0, x0 + 600.0, y0, 0.0];
    let preview = a.preview_route(&extension, &[], 4, false);
    assert_eq!(preview[0], 1.0, "{}", a.issues());
    assert!(a.preview_off_line() && a.preview_start_rows().is_empty());
    assert_eq!(a.add_route(&extension, &[], 4, false), 0, "{}", a.issues());
    assert_eq!(a.route_tracks(), 2);
    let new: Vec<u32> = live(&a).into_iter().filter(|e| !old.contains(e)).collect();
    assert_eq!(new.len(), 2, "{new:?}");
    for &e in &new {
        assert_eq!(a.w.net.edge_tracks[e as usize], 2);
        assert_eq!(a.w.net.edge_bundle[e as usize].id, bundle.id);
    }
    let loose: Vec<f64> = (0..a.w.net.node_count() as u32).filter(|&k| a.w.net.node_ok(k) && a.w.net.node_ports[k as usize].n == 1).map(|k| a.w.net.node_x[k as usize]).collect();
    assert!(loose.iter().all(|&x| x < 100.0 || x > 1100.0), "both pairs carried on: loose ends at {loose:?}");

    // At 5 m track spacing, carrying on two side-by-side doubles lays the express pair 10 m (2 x 5) out.
    let mut b = api();
    b.set_track_spacing(5.0);
    assert_eq!(b.add_route(&free(0.0, 0.0, 3000.0, 0.0), &[], 2, false), 0, "{}", b.issues());
    let first = live(&b)[0];
    let end = b.route_end();
    b.set_route_beside(first, first);
    assert_eq!(b.add_route(&free(0.0, 14.0, 3000.0, 14.0), &[], 2, false), 0, "{}", b.issues());
    b.set_route_beside(u32::MAX, u32::MAX);
    let before = live(&b);
    assert_eq!(before.len(), 2);
    let (x0, y0) = (b.w.net.node_x[end as usize], b.w.net.node_y[end as usize]);
    assert_eq!(b.add_route(&[1.0, end as f64, 0.0, 0.0, 0.0, 0.0, 0.0, x0 + 600.0, y0, 0.0], &[], 4, false), 0, "{}", b.issues());
    let added: Vec<u32> = live(&b).into_iter().filter(|e| !before.contains(e)).collect();
    assert_eq!(added.len(), 2, "two pairs carried on: {added:?}");
    let (p1, p2) = if b.w.net.edge_a[added[0] as usize] == end || b.w.net.edge_b[added[0] as usize] == end {
        (added[0], added[1])
    } else {
        (added[1], added[0])
    };
    let len = b.w.net.edge_len[p1 as usize];
    for s in [len / 2.0, len] {
        let (px, py, _) = geom::pos_at(b.w.net.edge_pieces(p1), s);
        let d = b.w.net.project(p2, px, py).1;
        assert!((d - 10.0).abs() < 0.05, "at s={s}: gap {d} m, want 10 m");
    }

    // An old 8 m pair carried straight at 6 m spacing swings over QUAD_TAPER: 8 m at the joint with no kink, 12 m after.
    let mut c = api();
    c.old_quads = true;
    assert_eq!(c.add_route(&free(0.0, 0.0, 600.0, 0.0), &[], 4, false), 0, "{}", c.issues());
    c.old_quads = false;
    c.set_track_spacing(6.0);
    let old_c = live(&c);
    let end_c = c.route_end();
    let (cx0, cy0) = (c.w.net.node_x[end_c as usize], c.w.net.node_y[end_c as usize]);
    assert_eq!(c.add_route(&[1.0, end_c as f64, 0.0, 0.0, 0.0, 0.0, 0.0, cx0 + 600.0, cy0, 0.0], &[], 4, false), 0, "{}", c.issues());
    let added_c: Vec<u32> = live(&c).into_iter().filter(|e| !old_c.contains(e)).collect();
    assert_eq!(added_c.len(), 2, "two pairs carried on: {added_c:?}");
    let (c1, c2) = if c.w.net.edge_a[added_c[0] as usize] == end_c || c.w.net.edge_b[added_c[0] as usize] == end_c {
        (added_c[0], added_c[1])
    } else {
        (added_c[1], added_c[0])
    };
    let (jx, jy, _) = geom::pos_at(c.w.net.edge_pieces(c1), 0.0);
    let d0 = c.w.net.project(c2, jx, jy).1;
    assert!((d0 - 8.0).abs() < 0.05, "at joint: gap {d0} m, want 8 m");
    let (_, _, h2) = geom::pos_at(c.w.net.edge_pieces(c2), 0.0);
    assert!(geom::wrap(h2).abs() < 0.005, "no kink at joint: heading {h2} rad");
    let clen = c.w.net.edge_len[c1 as usize];
    for s in [300.0, clen] {
        let (px, py, _) = geom::pos_at(c.w.net.edge_pieces(c1), s);
        let d = c.w.net.project(c2, px, py).1;
        assert!((d - 12.0).abs() < 0.05, "after taper at s={s}: gap {d} m, want 12 m");
    }

    // At 6 m spacing, a 37 m inside turn gives the express pair a 25 m centre but a 22 m inner track: refused.
    let mut d = api();
    d.old_quads = true;
    assert_eq!(d.add_route(&free(0.0, 0.0, 600.0, 0.0), &[], 4, false), 0, "{}", d.issues());
    d.old_quads = false;
    d.set_track_spacing(6.0);
    let end_d = d.route_end();
    let (dx0, dy0) = (d.w.net.node_x[end_d as usize], d.w.net.node_y[end_d as usize]);
    let ends_d = [1.0, end_d as f64, 0.0, 0.0, 0.0, 0.0, 0.0, dx0 + 300.0, dy0 + 300.0, 0.0];
    let pis_d = [dx0 + 300.0, dy0, 37.0, 0.0];
    assert_ne!(d.add_route(&ends_d, &pis_d, 4, false), 0, "express inner track under 25 m must be refused");
    assert!(d.issue_kinds().contains("RadiusTooSmall"), "{}", d.issue_kinds());
}

//! T-4776: the 4 button's one piece of 4 tracks (T-4758 stage F).

use super::*;
use crate::track::net::PlatformAt;

fn api() -> TrackApi {
    let mut a = TrackApi::new(-73.985, 40.758, true);
    a.set_cash(1e9);
    a.set_route_tangent(true);
    a
}

fn live(a: &TrackApi) -> Vec<u32> {
    (0..a.w.net.edge_count() as u32).filter(|&e| a.w.net.edge_ok(e)).collect()
}

fn free(x0: f64, y0: f64, x1: f64, y1: f64) -> [f64; 10] {
    [0.0, 0.0, x0, y0, 0.0, 0.0, 0.0, x1, y1, 0.0]
}

/// The 4 button lays one piece of 4 tracks, priced as two doubles; a station on open ground has a platform on each track.
#[test]
fn the_4_button_lays_one_piece() {
    let (mut a, mut d) = (api(), api());
    let ends = free(0.0, 0.0, 3000.0, 0.0);
    assert_eq!(a.add_route(&ends, &[], 4, false), 0, "{}", a.issues());
    assert_eq!(a.route_tracks(), 4);
    let p = live(&a);
    assert_eq!(p.len(), 1, "one piece");
    assert_eq!(a.w.net.edge_tracks[p[0] as usize], 4);
    assert!(!a.w.net.edge_bundle[p[0] as usize].is_some(), "no bundle: nothing beside it");
    assert_eq!(d.add_route(&ends, &[], 2, false), 0, "{}", d.issues());
    assert!((a.total_cost() - 2.2 * d.total_cost()).abs() < 1e-6 * a.total_cost(), "{} against 2.2x double's {}", a.total_cost(), 2.2 * d.total_cost());

    let mut s = api();
    assert_eq!(s.add_free_station(&free(0.0, 0.0, 220.0, 0.0), 4, 200, "F".into()), 0, "{}", s.issues());
    let m = *s.last_stations().last().unwrap();
    let e = live(&s)[0];
    assert_eq!(s.w.net.edge_tracks[e as usize], 4);
    let keys: Vec<u8> = s.w.net.station_data(m).unwrap().at.all().filter_map(|p| match p { PlatformAt::On { key, .. } => Some(*key), _ => None }).collect();
    assert_eq!(keys.len(), 4, "a platform on every track: {keys:?}");
}

/// T-3968: the Advanced row's track count: one stroke lays one piece of any count, each track half a double's price, the
/// ghost's price the same.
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
        let want = n as f64 / 2.0 * d.total_cost();
        assert!((a.total_cost() - want).abs() < 1e-6 * want, "{n} tracks cost {} against {want}", a.total_cost());
        assert!((ghost[1] - a.total_cost()).abs() < 1e-6 * want, "{n}: the ghost's {} against {}", ghost[1], a.total_cost());
    }
}

/// On a corner the inner track of a piece of 4 keeps to the kind's least radius: a corner 4 m wider than that is refused
/// on 4 tracks and laid on 2, one 6 m wider laid on 4.
#[test]
fn the_inner_track_keeps_the_least_radius() {
    let min = TrackKind::Regular.spec().min_radius;
    let ends = free(0.0, 0.0, 1000.0, 1000.0);
    let pis = |r: f64| vec![1000.0, 0.0, r, 0.0];
    let mut a = api();
    assert_ne!(a.add_route(&ends, &pis(min + 4.0), 4, false), 0);
    assert!(a.issue_kinds().contains("RadiusTooSmall"), "{}", a.issue_kinds());
    assert_eq!(a.add_route(&ends, &pis(min + 4.0), 2, false), 0, "{}", a.issues());
    let mut b = api();
    assert_eq!(b.add_route(&ends, &pis(min + 6.0), 4, false), 0, "{}", b.issues());
}

/// Drawn beside track, the nearest tracks keep 8 m apart: 20 m centre to centre for two quads, 16 for a quad and a double,
/// and two doubles 12 m as before.
#[test]
fn beside_track_keeps_8_m_between_the_nearest_tracks() {
    for (near, tracks, want) in [(4u8, 4u8, 20.0), (2, 4, 16.0), (4, 2, 16.0), (2, 2, 12.0), (1, 1, 12.0)] {
        let mut a = api();
        assert_eq!(a.add_route(&free(0.0, 0.0, 3000.0, 0.0), &[], near, false), 0, "{}", a.issues());
        let local = live(&a);
        a.set_route_beside(u32::MAX, local[0]);
        assert_eq!(a.add_route(&free(300.0, 30.0, 2700.0, 30.0), &[], tracks, false), 0, "{near} beside {tracks}: {}", a.issues());
        let mut n = 0;
        for p in live(&a).into_iter().filter(|e| !local.contains(e)) {
            for q in a.edge_render(p).chunks(3).filter(|q| q[0] > 600.0 && q[0] < 2400.0) {
                let off = a.w.net.project(local[0], q[0], q[1]).1;
                assert!((off - want).abs() < 0.05, "{tracks} beside {near}: {off} m, not {want}");
                n += 1;
            }
        }
        assert!(n > 0);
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

/// The slots of piece `e` (from the left looking a to b) station `m` has a platform on.
fn slots(a: &TrackApi, m: u32, e: u32) -> Vec<usize> {
    let recs = a.w.net.edge_recs[e as usize].recs();
    let mut v: Vec<usize> = a.w.net.station_data(m).unwrap().at.all().filter_map(|p| match p { PlatformAt::On { key, .. } => recs.iter().position(|r| r.key == *key), _ => None }).collect();
    v.sort();
    v
}

/// A two-way station of two platforms on a piece of 4, at its middle two tracks (Side 2 clicked at the middle) or its
/// outer two (Add station's), is stopped at both ways: where the return run's partner tracks have no platform, it is
/// routed to the platforms.
#[test]
fn a_line_stops_both_ways_at_two_platforms_on_a_piece_of_4() {
    for pointer in [true, false] {
        for xs in [&[1000.0, 5000.0][..], &[1000.0, 3000.0, 5000.0]] {
            let mut a = api();
            a.set_auto_crossovers(false);
            assert_eq!(a.add_route(&free(0.0, 0.0, 6000.0, 0.0), &[], 4, false), 0, "{}", a.issues());
            let e = live(&a)[0];
            let mut stops = vec![];
            for (k, &x) in xs.iter().enumerate() {
                let r = if pointer {
                    a.add_station_as(3, e, x, 0.0, 200, format!("S{k}"), draw::TEMPLATE_SIDE, 2, x, 0.0)
                } else {
                    a.add_station(3, e, x, 0.0, 200, format!("S{k}"))
                };
                assert_eq!(r, 0, "{}", a.issues());
                let m = *a.last_stations().last().unwrap();
                assert_eq!(slots(&a, m, e), if pointer { vec![1, 2] } else { vec![0, 3] });
                stops.push(m);
            }
            let id = a.new_line_id();
            assert_eq!(a.set_line_with_trains(id, &stops, 6, 4, 2, 30.0, 180.0, 0, 0, "L".into()), 0, "pointer {pointer}, {} stops: {}", xs.len(), a.issues());
        }
    }
}

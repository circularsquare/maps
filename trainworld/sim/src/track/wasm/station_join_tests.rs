//! T-5034: a station click on free tracks beside a station joins it, level with its middle, whichever piece of the tracks
//! side by side it is on; the pointer picks the tracks as they are drawn there, pushed aside at stations.

use super::draw::{TEMPLATE_SIDE, TEMPLATE_SINGLE};
use super::*;
use crate::track::geom;
use crate::track::net::PlatformAt;

fn api() -> TrackApi {
    let mut a = TrackApi::new(-73.985, 40.758, true);
    a.set_cash(1e9);
    a
}
/// A straight piece of `tracks` along y = `y` (ground m left of y = 0) from x = 0 to 4,000, its id.
fn route(a: &mut TrackApi, tracks: u8, y: f64) -> u32 {
    let y = y * a.w.net.k_at(0.0);
    assert_eq!(a.add_route(&[0.0, 0.0, 0.0, y, 0.0, 0.0, 0.0, 4000.0, y, 0.0], &[], tracks, false), 0, "{}", a.issues());
    let net = &a.w.net;
    (0..net.edge_count() as u32).filter(|&e| net.edge_ok(e)).min_by(|&p, &q| net.project(p, 2000.0, y).1.total_cmp(&net.project(q, 2000.0, y).1)).unwrap()
}
/// Side platforms on 2 tracks of piece `e` with the pointer `left` ground m left of y = 0 at x.
fn side(a: &mut TrackApi, e: u32, x: f64, left: f64, name: &str) -> u32 {
    let k = a.w.net.k_at(0.0);
    a.add_station_as(3, e, x, 0.0, 200, name.into(), TEMPLATE_SIDE, 2, x, left * k)
}
/// What the station tool's preview gives each track of piece `e` for that pick: 0 nothing, 1 a new platform, 2 one the
/// station it joins has.
fn states(a: &TrackApi, e: u32, x: f64, left: f64) -> Vec<f64> {
    let k = a.w.net.k_at(0.0);
    a.station_pick(e, x, 0.0, 200, TEMPLATE_SIDE, 2, x, left * k)[2..].chunks(7).map(|r| r[5]).collect()
}
fn anchors(a: &TrackApi) -> Vec<u32> {
    let n = &a.w.net;
    (0..n.node_count() as u32).filter(|&m| n.node_ok(m) && n.anchor_of(m).is_some() && n.platform_len(m) > 0).collect()
}
/// The slots of anchor `m`'s platforms on its piece, ascending.
fn slots(a: &TrackApi, m: u32) -> Vec<usize> {
    let net = &a.w.net;
    let mut v: Vec<usize> = net.station_data(m).unwrap().at.all().filter_map(|p| match p { PlatformAt::On { piece, key, .. } => net.edge_recs[*piece as usize].slot_of(*key).map(|s| s as usize), _ => None }).collect();
    v.sort();
    v
}

/// Her case (11-30): Side platforms on the left 2 of 5 tracks, then on the right 2: the second goes where clicked, into
/// the first station. Its spread moves the right 3 tracks 6 m out, drawn at -6, -10 and -14 m; the pointer between the
/// drawn 2 and 3 picks those two (read on the unmoved tracks it picked 3 and 4), 20 m along (within 12% of 200 m) too.
#[test]
fn t5034_a_second_pick_on_five_tracks_goes_on_the_tracks_clicked() {
    let mut a = api();
    let e = route(&mut a, 5, 0.0);
    assert_eq!(side(&mut a, e, 2000.0, 6.0, "A"), 0, "{}", a.issues());
    assert_eq!(states(&a, e, 2000.0, -8.0), vec![2.0, 2.0, 1.0, 1.0, 0.0]);
    assert_eq!(states(&a, e, 2020.0, -12.0), vec![2.0, 2.0, 0.0, 1.0, 1.0]);
    assert_eq!(side(&mut a, e, 2020.0, -12.0, "B"), 0, "{}", a.issues());
    let m = anchors(&a);
    assert_eq!(m.len(), 1, "one station");
    assert_eq!(slots(&a, m[0]), vec![0, 1, 3, 4]);
    assert!(a.w.net.station_spread(m[0]).is_ok_and(|p| !p.is_empty()));
}

/// On a curve (R 1,000 m) the pointer is read where it is, not at the station's middle: 20 m along (within 12% of
/// 200 m), between the drawn tracks 2 and 3, it picks those two.
#[test]
fn t5034_on_a_curve_the_pointer_is_read_where_it_is() {
    let mut a = api();
    assert_eq!(a.add_route(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 4000.0, 4000.0, 0.0], &[4000.0, 0.0, 1000.0, 0.0], 5, false), 0, "{}", a.issues());
    let e = (0..a.w.net.edge_count() as u32).filter(|&e| a.w.net.edge_ok(e)).max_by(|&p, &q| a.w.net.edge_len[p as usize].total_cmp(&a.w.net.edge_len[q as usize])).unwrap();
    let sm = a.w.net.project(e, 3707.1, 292.9).0;
    let at = |a: &TrackApi, s: f64, left: f64| {
        let (x, y, th) = geom::pos_at(a.w.net.edge_pieces(e), s);
        let k = a.w.net.k_at(y);
        (x, y, x - left * k * th.sin(), y + left * k * th.cos())
    };
    let (x, y, px, py) = at(&a, sm, 6.0);
    assert_eq!(a.add_station_as(3, e, x, y, 200, "A".into(), TEMPLATE_SIDE, 2, px, py), 0, "{}", a.issues());
    let (x, y, px, py) = at(&a, sm + 20.0, -8.0);
    let v = a.station_pick(e, x, y, 200, TEMPLATE_SIDE, 2, px, py);
    assert_eq!(v[2..].chunks(7).map(|r| r[5]).collect::<Vec<_>>(), vec![2.0, 2.0, 1.0, 1.0, 0.0]);
}

/// A double with a station, and a piece of 3 beside it 8 m off: a pick on the 3's right 2, 20 m along (within 12% of
/// 200 m), is a stop of the same station, its platforms level with the first's.
#[test]
fn t5034_a_pick_beside_a_station_on_another_piece_joins_it_level() {
    let mut a = api();
    let d = route(&mut a, 2, 0.0);
    let t = route(&mut a, 3, -14.0);
    assert_ne!(d, t);
    assert_eq!(side(&mut a, d, 2000.0, 0.0, "A"), 0, "{}", a.issues());
    // (A's platform between the double and the 3 moves the 3 out 2 m: its tracks drawn at -12, -16 and -20)
    assert_eq!(side(&mut a, t, 2020.0, -18.0, "B"), 0, "{}", a.issues());
    let m = anchors(&a);
    assert_eq!(m.len(), 2, "an anchor on each piece");
    assert_eq!(a.w.net.station_of(m[0]), a.w.net.station_of(m[1]), "one station");
    let on_t = *m.iter().find(|&&n| a.w.net.anchor_of(n).unwrap().0 == t).unwrap();
    assert_eq!(slots(&a, on_t), vec![1, 2]);
    let xs: Vec<f64> = m.iter().map(|&n| a.w.net.node_x[n as usize]).collect();
    assert!((xs[0] - xs[1]).abs() < 1.0, "level: {xs:?}");
}

/// T-5034: a Single platform on the other track of a double beside a one-platform station (within 12% of 200 m) makes
/// it a two-way one.
#[test]
fn t5034_a_single_platform_on_a_doubles_other_track_joins_the_station() {
    let mut a = api();
    let e = route(&mut a, 2, 0.0);
    let k = a.w.net.k_at(0.0);
    assert_eq!(a.add_station_as(3, e, 2000.0, 0.0, 200, "A".into(), TEMPLATE_SINGLE, 2, 2000.0, 2.0 * k), 0, "{}", a.issues());
    assert_eq!(slots(&a, anchors(&a)[0]), vec![0]);
    assert_eq!(a.add_station_as(3, e, 2020.0, 0.0, 200, "B".into(), TEMPLATE_SINGLE, 2, 2020.0, -2.0 * k), 0, "{}", a.issues());
    let m = anchors(&a);
    assert_eq!(m.len(), 1);
    assert_eq!(slots(&a, m[0]), vec![0, 1]);
    assert_eq!(a.w.net.station_data(m[0]).unwrap().one, 0, "both ways");
}

/// T-5067: stations merge only when aligned within 12% of platform length (24 m for 200 m); further offset stays a
/// separate station, both on disjoint tracks of one piece and on pieces beside. Within 12%, `station_pick` snaps the
/// platform ends to the existing station's actual position rather than the cursor.
#[test]
fn t5067_merge_only_within_twelve_percent_and_snap_pick_to_station() {
    let mut a = api();
    let e = route(&mut a, 2, 0.0);
    let k = a.w.net.k_at(0.0);
    // Outer face on track 0 at x = 2000 (200 m platform -> 12% window is 24 m)
    assert_eq!(a.add_station_as(3, e, 2000.0, 0.0, 200, "A".into(), TEMPLATE_SINGLE, 2, 2000.0, 3.0 * k), 0, "{}", a.issues());
    let s0 = anchors(&a)[0];
    let x0 = a.w.net.node_x[s0 as usize];
    // At 24 m (12%): merges, and station_pick's platform ends are centred on x0 rather than the cursor at x0 + 24*k
    let x_in = x0 + 24.0 * k;
    let pick_in = a.station_pick(e, x_in, 0.0, 200, TEMPLATE_SINGLE, 2, x_in, -3.0 * k);
    assert_eq!(pick_in[0], s0 as f64, "merges at 12%");
    let mid_in = (pick_in[2 + 7] + pick_in[2 + 7 + 2]) / 2.0;
    assert!((mid_in - x0).abs() < 1e-3, "pick snaps to existing station {x0}, got {mid_in}");
    // At 25 m (12.5%): does not merge; stays a separate station on track 1 at the cursor
    let x_out = x0 + 25.0 * k;
    let pick_out = a.station_pick(e, x_out, 0.0, 200, TEMPLATE_SINGLE, 2, x_out, -3.0 * k);
    assert_eq!(pick_out[0], -1.0, "no merge past 12%");
    let mid_out = (pick_out[2 + 7] + pick_out[2 + 7 + 2]) / 2.0;
    assert!((mid_out - x_out).abs() < 1.0, "pick stays at cursor {x_out}, got {mid_out}");
    assert_eq!(a.add_station_as(3, e, x_out, 0.0, 200, "B".into(), TEMPLATE_SINGLE, 2, x_out, -3.0 * k), 0, "{}", a.issues());
    let m = anchors(&a);
    assert_eq!(m.len(), 2, "two separate stations on disjoint tracks");
    assert_ne!(a.w.net.station_of(m[0]), a.w.net.station_of(m[1]));
}

/// T-5067: beside-piece placement within 12% snaps and merges; past 12% stays a separate station at the cursor.
#[test]
fn t5067_beside_piece_past_twelve_percent_stays_separate() {
    let mut a = api();
    let d = route(&mut a, 1, 0.0);
    let t = route(&mut a, 1, -8.0);
    assert_ne!(d, t);
    let k = a.w.net.k_at(0.0);
    assert_eq!(a.add_station_as(3, d, 2000.0, 0.0, 200, "A".into(), TEMPLATE_SINGLE, 1, 2000.0, 1.0 * k), 0, "{}", a.issues());
    let s0 = anchors(&a)[0];
    let x0 = a.w.net.node_x[s0 as usize];
    // Within 12% (20 m): pick merges and snaps to x0
    let x_in = x0 + 20.0 * k;
    let pick_in = a.station_pick(t, x_in, -8.0 * k, 200, TEMPLATE_SINGLE, 1, x_in, -9.0 * k);
    assert_eq!(pick_in[0], s0 as f64);
    assert!(((pick_in[2] + pick_in[4]) / 2.0 - x0).abs() < 1e-3);
    // Past 12% (30 m): separate station at x_out
    let x_out = x0 + 30.0 * k;
    let pick_out = a.station_pick(t, x_out, -8.0 * k, 200, TEMPLATE_SINGLE, 1, x_out, -9.0 * k);
    assert_eq!(pick_out[0], -1.0);
    assert_eq!(a.add_station_as(3, t, x_out, -8.0 * k, 200, "B".into(), TEMPLATE_SINGLE, 1, x_out, -9.0 * k), 0, "{}", a.issues());
    let m = anchors(&a);
    assert_eq!(m.len(), 2);
    assert_ne!(a.w.net.station_of(m[0]), a.w.net.station_of(m[1]), "separate stations past 12%");
    let on_t = *m.iter().find(|&&n| a.w.net.anchor_of(n).unwrap().0 == t).unwrap();
    assert!((a.w.net.node_x[on_t as usize] - x_out).abs() < 1.0, "placed at cursor, not snapped");
}

//! T-4727 (notes/T-4727.md): a single drawn off one track of a double runs on that track's line, so a branch drawn
//! straight along the track is straight.

use super::*;
use crate::track::wasm::test_util::{api_rich, at_node, dist_to, ends, free, node_near};

fn api() -> TrackApi {
    let mut a = api_rich();
    a.set_route_tangent(true);
    a
}
/// The single piece with an end nearest (x, y).
fn single_near(a: &TrackApi, x: f64, y: f64) -> u32 {
    let n = &a.w.net;
    let d = |e: u32| [n.edge_a[e as usize], n.edge_b[e as usize]].iter().map(|&k| (n.node_x[k as usize] - x).hypot(n.node_y[k as usize] - y)).fold(f64::INFINITY, f64::min);
    (0..n.edge_count() as u32).filter(|&e| n.edge_ok(e) && n.edge_tracks[e as usize] == 1).min_by(|&p, &q| d(p).total_cmp(&d(q))).unwrap()
}
#[test]
fn t6233_single_between_tracks_runs_straight() {
    use crate::track::ends::LaidEnds;
    use crate::track::lateral::{ramp_lens, Shape, TrackEase};

    for target in [6.0, 2.0] {
        let mut a = api();
        assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(1500.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
        assert_eq!(a.add_route(&ends(free(2100.0, 0.0), free(4000.0, 0.0)), &[], 4, false), 0, "{}", a.issues());
        let d = node_near(&a, 1500.0, 0.0);
        let q = node_near(&a, 2100.0, 0.0);
        let k = a.w.net.k_at(0.0);
        a.set_route_join(&[1500.0, 2.0 * k, 2100.0, target * k]);
        assert_eq!(a.add_route(&ends(at_node(&a, d), at_node(&a, q)), &[], 1, false), 0, "{}", a.issues());
        a.set_route_join(&[]);
        let e = single_near(&a, 1500.0, 0.0);
        let key = a.w.net.edge_recs[e as usize].recs()[0].key;
        let len = a.w.net.edge_len[e as usize];
        let check = |net: &Network, eases: usize| {
            let mut prev = 2.0;
            for i in 0..=(len / 5.0).ceil() as usize {
                let s = (i as f64 * 5.0).min(len);
                let off = net.track_pos_at(e, key, s).1 / k;
                assert!(off >= 1.999 && off <= target + 0.001 && off >= prev - 1e-9, "target {target}, s={s}, {prev} -> {off}");
                prev = off;
            }
            assert!((prev - target).abs() < 0.001);
            assert_eq!(net.edge_recs[e as usize].eases().len(), eases);
        };
        check(&a.w.net, 0);
        assert_eq!(a.w.net.edge_recs[e as usize].recs()[0].off, None);
        if target == 6.0 {
            // Rebuild an end_eases fixture on a line between the nodes, as older track has, to test folding an existing
            // ramp at end a with a newly laid ramp at end b.
            let mut data = a.w.net.edge_data(e).unwrap();
            data.shift = Default::default();
            data.pis.clear();
            let delta = [2.0, 0.0].map(crate::track::lateral::LineOff::left);
            data.tracks.set_eases(vec![TrackEase::slide_to_end(key, delta, [0.0, len], ramp_lens([2.0, 0.0], len, |_| true), Shape::Smooth)]);
            a.w.net.set_edge(e, Some(data)).unwrap();
            a.w.reload();
            let laid = LaidEnds { ends: vec![e << 1 | 1], ..Default::default() };
            let changes = a.w.net.end_eases(&laid);
            assert_eq!(changes.len(), 1);
            let (piece, records) = changes.into_iter().next().unwrap();
            assert_eq!(piece, e);
            assert_eq!(records.len(), 1);
            let mut data = a.w.net.edge_data(e).unwrap();
            data.tracks.set_eases(records);
            a.w.net.set_edge(e, Some(data)).unwrap();
            a.w.reload();
            check(&a.w.net, 1);
        }
    }
}

/// T-5230: extending a spread 4-track station end auto-matches the spread track positions (and continues matching on
/// subsequent extensions), deleting an outer track preserves every surviving track's position, and connecting a spread
/// end to an unspread end never shifts the spread station tracks.
#[test]
fn t5230_spread_quad_extend_and_outer_delete_preserve_positions() {
    let mut a = api();
    // 1. Shifted 4-track piece ending at (400, 0) with stored offsets [12.0, 8.0, -2.0, -6.0] (midpoint +3 m)
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(400.0, 0.0)), &[], 4, false), 0, "{}", a.issues());
    let e1 = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e)).unwrap();
    {
        let mut d = a.w.net.edge_data(e1).unwrap();
        for (r, off) in d.tracks.recs_mut().iter_mut().zip([1200i16, 800, -200, -600]) {
            r.off = Some(crate::track::lateral::LineOff::from_cm(off));
        }
        // T-6583: The preview sets explicit offsets.
        assert!(a.w.apply_and_derive_trial(Op::Edge { id: e1, data: Some(d) }).is_ok());
    }
    let len1 = a.w.net.edge_len[e1 as usize];
    let spread_offs = a.w.net.slot_offs_m(e1, len1);
    assert_eq!(spread_offs.len(), 4);
    assert!(
        (spread_offs[0] - 12.0).abs() < 0.05 && (spread_offs[1] - 8.0).abs() < 0.05 && (spread_offs[2] + 2.0).abs() < 0.05 && (spread_offs[3] + 6.0).abs() < 0.05,
        "expected spread [+12, +8, -2, -6] at dead end, got {spread_offs:?}"
    );

    // 2. Extend a 4-track piece e2 at 4 m spacing from the spread dead end: e1 stays fixed at [+12, +8, -2, -6],
    // while e2 meets e1 at its start and tapers back to 4 m spacing around its line, which ends where it was clicked (T-5343).
    let j1 = node_near(&a, 400.0, 0.0);
    assert_eq!(a.add_route(&ends(at_node(&a, j1), free(1000.0, 0.0)), &[], 4, false), 0, "{}", a.issues());
    let e2 = a.route_pieces[0];
    let e1_after = a.w.net.slot_offs_m(e1, len1);
    let e2_start = north_m(&a.w.net, e2, 0.0);
    let e2_end = north_m(&a.w.net, e2, a.w.net.edge_len[e2 as usize]);
    for (got, want) in e1_after.iter().zip(&spread_offs) {
        assert!((got - want).abs() < 0.02, "e1 shifted: {e1_after:?} vs {spread_offs:?}");
    }
    for (got, want) in e2_start.iter().zip(&spread_offs) {
        assert!((got - want).abs() < 0.02, "e2 start mismatch: {e2_start:?} vs {spread_offs:?}");
    }
    let want_4m = [6.0, 2.0, -2.0, -6.0];
    for (got, want) in e2_end.iter().zip(want_4m) {
        assert!((got - want).abs() < 0.02, "e2 did not taper back to 4 m spacing: {e2_end:?} vs {want_4m:?}");
    }
    let e2_stored: Vec<Option<i16>> = a.w.net.edge_recs[e2 as usize].recs().iter().map(|r| r.off.map(|o| o.cm())).collect();
    assert_eq!(e2_stored, vec![None; 4], "e2 stores plain 4 m spacing around its line");

    // 3. Continuing a 2nd 4-track piece e3 from e2's far end keeps the same 4 m spacing
    let j2 = node_near(&a, 1000.0, 0.0);
    assert_eq!(a.add_route(&ends(at_node(&a, j2), free(1600.0, 0.0)), &[], 4, false), 0, "{}", a.issues());
    let e3 = a.route_pieces[0];
    assert_eq!(a.w.net.edge_recs[e3 as usize].recs().iter().map(|r| r.off.map(|o| o.cm())).collect::<Vec<_>>(), e2_stored, "e3 continues the 4 m spacing");

    // 4. Delete the outermost north track (slot 0, +6 m) of e3: surviving 3 tracks stay at [+2, -2, -6] (zero shift)
    assert_eq!(a.delete_station_track(&[e3], &[0], &[], u32::MAX), 0, "{}", a.issues());
    assert_eq!(a.w.net.edge_tracks[e3 as usize], 3);
    assert_eq!(
        a.w.net.edge_recs[e3 as usize].recs().iter().map(|r| r.off.map(|o| o.cm())).collect::<Vec<_>>(),
        vec![Some(200), Some(-200), Some(-600)],
        "outer delete keeps remaining 3 tracks' offsets"
    );
    let e3_drawn = north_m(&a.w.net, e3, 0.0);
    for (got, want) in e3_drawn.iter().zip([2.0, -2.0, -6.0]) {
        assert!((got - want).abs() < 0.02, "e3 remaining 3 shifted: {e3_drawn:?}");
    }
    let e2_after_del = north_m(&a.w.net, e2, a.w.net.edge_len[e2 as usize]);
    for (got, want) in e2_after_del.iter().zip(want_4m) {
        assert!((got - want).abs() < 0.02, "e2 shifted after deleting e3 outer track: {e2_after_del:?}");
    }

    // 5. Save/load round-trip preserves both spread-matched quad and 3-track remainder
    let bytes = a.save();
    let mut b = TrackApi::new(-73.985, 40.758, true);
    assert!(b.load(&bytes));
    assert_eq!(b.save(), bytes, "spread quad + outer-deleted 3-track save round-trip");

    // 6. Default 4-track piece [+6, +2, -2, -6]: deleting slot 0 keeps [+2, -2, -6], deleting [0, 3] returns [None, None]
    let mut c = api();
    assert_eq!(c.add_route(&ends(free(0.0, 0.0), free(1000.0, 0.0)), &[], 4, false), 0, "{}", c.issues());
    let q = (0..c.w.net.edge_count() as u32).find(|&e| c.w.net.edge_ok(e)).unwrap();
    assert_eq!(c.delete_station_track(&[q], &[0], &[], u32::MAX), 0, "{}", c.issues());
    assert_eq!(c.w.net.edge_recs[q as usize].recs().iter().map(|r| r.off.map(|o| o.cm())).collect::<Vec<_>>(), vec![Some(200), Some(-200), Some(-600)]);
    assert_eq!(c.delete_station_track(&[q], &[2], &[], u32::MAX), 0, "{}", c.issues());
    assert_eq!(c.w.net.edge_recs[q as usize].recs().iter().map(|r| r.off.map(|o| o.cm())).collect::<Vec<_>>(), vec![None, None]);

    // 7. Connecting a spread 4-track station end to an existing unspread 4-track end keeps placed rails put
    // and both pieces joined, with no lower speed limit (E1 + R59)
    let mut d = api();
    assert_eq!(d.add_route(&ends(free(0.0, 0.0), free(400.0, 0.0)), &[], 4, false), 0, "{}", d.issues());
    let ds = (0..d.w.net.edge_count() as u32).find(|&e| d.w.net.edge_ok(e)).unwrap();
    assert_eq!(d.add_station_as(3, ds, 290.0, 0.0, 200, "S".into(), 2, 4, 290.0, 0.0), 0, "{}", d.issues());
    let st_d = d.last_stations()[0];
    assert_eq!(d.add_route(&ends(free(1000.0, 0.0), free(1600.0, 0.0)), &[], 4, false), 0, "{}", d.issues());
    let snap_d = snapshot_rails(&d.w.net, 2.0);
    let cap_d = d.w.net.v_cap(ds);
    let keys_d: Vec<u8> = d.w.net.edge_recs[ds as usize].recs().iter().map(|r| r.key).collect();
    let min_v_d: Vec<f64> = keys_d.iter().map(|&k| d.w.net.track_limits(ds, k, cap_d).iter().map(|l| l.v).fold(cap_d, f64::min)).collect();
    let na = node_near(&d, 400.0, 0.0);
    let nb = node_near(&d, 1000.0, 0.0);
    assert_eq!(d.add_route(&ends(at_node(&d, na), at_node(&d, nb)), &[], 4, false), 0, "{}", d.issues());
    let conn = d.route_pieces[0];
    assert_rails_kept("t5230", &d.w.net, &snap_d, 1.0);
    assert_connector_meets(&d, ds, conn);
    for (i, &k) in keys_d.iter().enumerate() {
        let v_after = d.w.net.track_limits(ds, k, cap_d).iter().map(|l| l.v).fold(cap_d, f64::min);
        assert!(v_after >= min_v_d[i] - 1e-6, "t5230 slot {i} speed dropped: {v_after} < {}", min_v_d[i]);
    }
    assert_eq!(d.set_station_props(st_d, 220, "S".into()), 0, "{}", d.issues());
    assert_connector_meets(&d, ds, conn);
    // 8. The connector must stay flat beneath the longer platform.
    lengthen_onto_connector(&mut d, st_d, ds, &[conn]);
}

/// How far north of y = 0 each track of piece `e` lies at chainage `s`, m.
fn north_m(net: &Network, e: u32, s: f64) -> Vec<f64> {
    net.edge_recs[e as usize].recs().iter().map(|r| net.track_pos_at(e, r.key, s).1 / net.k_at(0.0)).collect()
}

fn assert_connector_meets(a: &TrackApi, e: u32, conn: u32) {
    let net = &a.w.net;
    let rails = |e: u32, s: f64| net.edge_recs[e as usize].recs().iter().map(|r| net.track_pos_at(e, r.key, s)).collect::<Vec<_>>();
    let (near, far) = (rails(e, net.edge_len[e as usize]), rails(conn, 0.0));
    assert_eq!(near.len(), far.len());
    for (p, q) in near.iter().zip(&far) {
        assert!((p.0 - q.0).hypot(p.1 - q.1) / net.k_at(p.1) < 1e-3, "pieces did not meet: {near:?} vs {far:?}");
    }
}

fn lengthen_onto_connector(a: &mut TrackApi, st: u32, e: u32, pieces: &[u32]) {
    let conn = pieces[0];
    let tail = *pieces.last().unwrap();
    let len_tail = a.w.net.edge_len[tail as usize] as usize;
    let before: Vec<_> = (0..=len_tail).map(|s| a.w.net.slot_offs_m(tail, s as f64)).collect();
    let reach = |net: &Network| {
        let ramps = net.edge_recs[tail as usize].eases().iter().filter(|r| r.d_units()[0] != 0)
            .map(|r| (r.pos_m()[0] + r.len_m()[0]).min(r.win_m()[1]));
        ramps.chain(net.stored_spread(st).iter().filter(|p| p.piece == tail).map(|p| p.s[1] + p.l[1])).fold(0.0, f64::max)
    };
    let old = reach(&a.w.net);
    assert_eq!(a.set_station_props(st, 280, "S".into()), 0, "{}", a.issues());
    assert_connector_meets(a, e, conn);
    let net = &a.w.net;
    let past = old.max(reach(net)).ceil() as usize;
    assert!(past <= len_tail);
    for s in past..=len_tail {
        let now = net.slot_offs_m(tail, s as f64);
        for (x, y) in now.iter().zip(&before[s]) {
            assert!((x - y).abs() < 1e-3, "past ramps at {s}: {now:?} vs {:?}", before[s]);
        }
    }
    let len = net.edge_len[e as usize];
    let onto_conn = |off| net.off_across(net.edge_b[e as usize], e << 1 | 1, off, conn << 1);
    for (r, t) in net.edge_recs[e as usize].recs().iter().zip(net.edge_recs[conn as usize].recs()) {
        let x = onto_conn(net.track_laid_at(e, r.key, len)).own_line_m();
        let y = net.track_laid_at(conn, t.key, 0.0).own_line_m();
        assert!((x - y).abs() < 1e-3, "station-free offsets {x} vs {y}");
    }
    // The connector's line, and that of the pieces after it, may run beside the station piece's.
    let beside = onto_conn(crate::track::lateral::LineOff::ZERO).own_line_m();
    let mid = net.slot_offs_m(e, 290.0);
    let mut left = 30;
    let mut spans = vec![(e, 150, 400)];
    for &piece in pieces {
        let end = left.min(net.edge_len[piece as usize].round() as usize);
        spans.push((piece, 0, end));
        left -= end;
    }
    assert_eq!(left, 0);
    for (piece, start, end) in spans {
        for s in (start..=end).step_by(5) {
            let offsets = net.slot_offs_m(piece, s as f64);
            let by = if piece == e { 0.0 } else { beside };
            for (x, y) in offsets.iter().zip(&mid) {
                assert!((x - y - by).abs() < 1e-3, "piece {piece} at {s}: {offsets:?} vs {mid:?}");
            }
        }
    }
    let fresh = net.compute_station_spread(st, crate::track::net::SpreadAsk::default()).1.unwrap();
    let stored = net.stored_spread(st);
    assert_eq!(stored.len(), fresh.len());
    for p in stored {
        let q = fresh.iter().find(|q| (q.piece, q.key) == (p.piece, p.key)).unwrap();
        for (x, y) in [(p.d.own_line_m(), q.d.own_line_m()), (p.s[0], q.s[0]), (p.s[1], q.s[1]), (p.l[0], q.l[0]), (p.l[1], q.l[1])] {
            assert!((x - y).abs() < 1e-3, "stored {p:?}, fresh {q:?}");
        }
    }
}

#[test]
fn t6647_lengthening_onto_track_drawn_off_the_curve() {
    use super::stations::{TEMPLATE_SIDE as SIDE, TEMPLATE_ISLAND as ISLAND, TEMPLATE_SINGLE as SINGLE};
    for (template, tracks, click) in [
        (SIDE, 2, None), (SIDE, 4, None), (ISLAND, 2, None), (ISLAND, 4, None),
        (SINGLE, 4, None), (ISLAND, 2, Some(420.0)), (ISLAND, 2, Some(430.0)),
    ] {
        let (mut a, st, e, pieces) = connector_scene(template, tracks, click);
        let before = snapshot_rails(&a.w.net, 2.0);
        lengthen_onto_connector(&mut a, st, e, &pieces);
        assert_eq!(a.undo(), 0, "{}", a.issues());
        assert_rails_kept("t6647", &a.w.net, &before, 1.0);
        assert_eq!(a.redo(), 0, "{}", a.issues());
        assert_eq!(a.set_station_props(st, 200, "S".into()), 0, "{}", a.issues());
        assert_connector_meets(&a, e, pieces[0]);
    }
}

pub(in crate::track::wasm) fn connector_scene(template: u8, tracks: u8, click: Option<f64>) -> (TrackApi, u32, u32, Vec<u32>) {
    let mut a = api();
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(400.0, 0.0)), &[], tracks, false), 0, "{}", a.issues());
    let e = a.route_pieces[0];
    assert_eq!(a.add_station_as(3, e, 290.0, 0.0, 200, "S".into(), template, tracks, 290.0, 0.0), 0, "{}", a.issues());
    let st = a.last_stations()[0];
    let mut pieces = vec![];
    let mut from = 400.0;
    for x in click.into_iter().chain([1000.0]) {
        let n = node_near(&a, from, 0.0);
        assert_eq!(a.add_route(&ends(at_node(&a, n), free(x, 0.0)), &[], tracks, false), 0, "{}", a.issues());
        pieces.extend_from_slice(&a.route_pieces);
        from = x;
    }
    assert_eq!(pieces.len(), 1 + usize::from(click.is_some()));
    (a, st, e, pieces)
}

#[test]
fn t6566_held_island_keeps_the_built_connectors_ease() {
    let (mut a, st, e, pieces) = connector_scene(super::stations::TEMPLATE_ISLAND, 2, None);
    let conn = pieces[0];
    assert_eq!(a.construct(&[e, conn], &[]), 0, "{}", a.issues());
    let before = snapshot_rails(&a.w.net, 2.0);
    let record = a.w.net.edge_data(conn);
    assert!(!a.w.net.edge_recs[conn as usize].eases().is_empty());
    assert_eq!(a.set_station_props(st, 280, "S".into()), 0, "{}", a.issues());
    assert!(a.w.net.fully_held(st));
    assert_eq!(a.w.net.edge_data(conn), record);
    assert_rails_kept("held connector", &a.w.net, &before, 1.0);
    constructs_as_drawn("held connector", &mut a);
    assert_connector_meets(&a, e, conn);
}

#[test]
fn t6762_a_track_beside_the_connector_is_not_refused() {
    let (mut a, st, e, pieces) = connector_scene(super::stations::TEMPLATE_ISLAND, 2, None);
    let net = &a.w.net;
    let p = net.stored_spread(st).iter().find(|p| p.piece == e && p.d.own_line_m() > 0.0).unwrap();
    let y = net.track_off_at(e, p.key, 290.0).own_line_m() + crate::track::net::CLEAR_OTHER_M + p.d.out() / 2.0;
    assert_eq!(a.add_route(&ends(free(410.0, y), free(1000.0, y)), &[], 1, false), 0, "{}", a.issues());
    lengthen_onto_connector(&mut a, st, e, &pieces);
}

/// R4: a stored end that drifted 6 mm short of its piece's end still holds to it, whole or cut. Where two stations'
/// pushes meet inside a piece, a track is moved once.
#[test]
fn r4_a_push_that_stops_millimetres_short_holds_to_the_end() {
    use crate::track::lateral::slice_push;
    use crate::track::net::{push_at, Push};
    let mut a = api();
    // 10 m past each end of the platforms leave no room to close up, so the tracks stay apart to both ends.
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(220.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    let e = a.route_pieces[0];
    assert_eq!(a.add_station_as(3, e, 110.0, 0.0, 200, "S".into(), super::stations::TEMPLATE_ISLAND, 2, 110.0, 0.0), 0, "{}", a.issues());
    let st = a.last_stations()[0];
    let len = a.w.net.edge_len[e as usize];
    let pushes = a.w.net.stored_spread(st).to_vec();
    assert!(pushes.len() == 2 && pushes.iter().all(|p| p.piece == e && p.l == [0.0; 2] && p.d.out() > 1.0), "{pushes:?}");
    let rails = |a: &TrackApi| [0.0, 0.003, 0.1, len / 2.0, len - 0.1, len - 0.003, len].map(|s| a.w.net.slot_offs_m(e, s));
    let laid = rails(&a);
    let short = |by: f64| pushes.iter().map(|p| Push { s: [by, len - by], ..*p }).collect::<Vec<_>>();
    a.w.net.set_station_spread(st, short(0.006));
    assert_eq!(rails(&a), laid);
    assert_eq!(a.check_invariants_pushes(), "");

    for p in short(0.006) {
        // Each half also runs on 10 m past the old end.
        let cut = 80.0;
        let mut halves = vec![];
        slice_push(p, [0, 1], cut, len, [10.0; 2], &mut halves);
        assert_eq!(halves.len(), 2);
        for (half, len) in halves.iter().zip([cut + 10.0, len - cut + 10.0]) {
            for s in [0.0, 0.1, 40.0, len - 0.1, len] {
                assert_eq!(push_at(half, s, len), p.d, "{half:?} at {s} of {len}");
            }
        }
        let [left, right] = [[p.s[0], cut], [cut, p.s[1]]].map(|s| Push { s, ..p });
        for s in [0.0, cut - 0.1, cut - 0.003, cut, cut + 0.003, cut + 0.1, len] {
            assert_eq!(push_at(&left, s, len) + push_at(&right, s, len), p.d, "at {s}");
        }
    }

    // Further in, a push stops where it says, and the check sees the rail jump.
    a.w.net.set_station_spread(st, short(0.06));
    assert_eq!(a.check_invariants_pushes().matches(r#""inv":"I8""#).count(), 4);

    // The same halfway along, where nothing holds the tracks on. With another push from there on they run straight.
    let half = |w: usize| pushes.iter().map(move |p| Push { s: if w == 0 { [0.0, len / 2.0] } else { [len / 2.0, len] }, ..*p });
    a.w.net.set_station_spread(st, half(0).collect());
    assert_eq!(a.check_invariants_pushes().matches(r#""inv":"I8""#).count(), 2);
    a.w.net.set_station_spread(st, half(0).chain(half(1)).collect());
    assert_eq!(a.check_invariants_pushes(), "");

    // T-8365: `[piece, 160 m platform's middle, push from, push to]`, m. A push that stops where the station's own platform
    // does, on a piece too short to close up, is let through as a game opens (two old stations have it) but not after an
    // edit; one that stops anywhere else on the piece is reported by both.
    for ([len, mid, from, to], opening, edit) in [
        ([163.0, 81.55, 0.0, 161.55], 0, 2),
        ([168.0, 84.0, 4.0, 168.0], 0, 2),
        ([163.0, 81.55, 0.0, 161.3], 2, 2),
        ([1000.0, 694.0, 500.0, 1000.0], 2, 2),
    ] {
        let mut a = api();
        assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(len, 0.0)), &[], 2, false), 0, "{}", a.issues());
        let e = a.route_pieces[0];
        let j = a.w.net.edge_b[e as usize];
        assert_eq!(a.add_route(&ends(at_node(&a, j), free(len + 166.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
        let next = a.route_pieces[0];
        assert_eq!(a.add_station(3, e, mid, 0.0, 160, "S".into()), 0, "{}", a.issues());
        let st = a.last_stations()[0];
        let on = |piece: u32, s: [f64; 2]| pushes.iter().map(|p| Push { piece, s, ..*p }).collect::<Vec<_>>();
        a.w.net.set_station_spread(st, on(e, [from, to]));
        let found = |a: &TrackApi, piece: u32| (a.check_invariants_pushes().matches(r#""inv":"I8""#).count(), a.w.net.push_end_breaks([piece], false).len());
        assert_eq!(found(&a, e), (opening, edit), "{len} m, {from} to {to}");
        if to == 161.55 {
            // The same place on the next piece, where the station has no platform.
            a.w.net.set_station_spread(st, on(next, [0.0, 161.55]));
            assert_eq!(found(&a, next), (2, 2), "on the next piece");
        }
    }
}

/// T-5401: snapshot dense world rail polylines for every track of every live piece in `net`,
/// including exact taper/ease/spread corner chainages so sharp linear taper corners aren't chord-cut.
pub(in crate::track::wasm) fn snapshot_rails(net: &crate::track::net::Network, step_m: f64) -> Vec<(u32, u8, Vec<[f64; 2]>)> {
    let spreads = net.spread_all();
    let mut out = vec![];
    for e in 0..net.edge_count() as u32 {
        if !net.edge_ok(e) || net.edge_pieces(e).is_empty() {
            continue;
        }
        let len = net.edge_len[e as usize];
        let steps = (len / step_m).ceil().max(2.0) as usize;
        let mut ss: Vec<f64> = (0..=steps).map(|j| len * j as f64 / steps as f64).collect();
        let lt = crate::track::params::TAPER_M.min(len / 2.0);
        if lt > 1e-6 && lt < len - 1e-6 {
            ss.push(lt);
            ss.push(len - lt);
        }
        for te in net.edge_recs[e as usize].eases() {
            let (p, l) = (te.pos_m(), te.len_m());
            for z in [p[0], p[0] + l[0], p[1] - l[1], p[1]] {
                if z > 1e-6 && z < len - 1e-6 {
                    ss.push(z);
                }
            }
        }
        if spreads.pieces.contains(&e) {
            for &(_, p) in &spreads.pushes {
                if p.piece == e {
                    for z in [p.s[0] - p.l[0], p.s[0], p.s[1], p.s[1] + p.l[1]] {
                        if z > 1e-6 && z < len - 1e-6 {
                            ss.push(z);
                        }
                    }
                }
            }
        }
        ss.sort_by(f64::total_cmp);
        ss.dedup_by(|a, b| (*a - *b).abs() < 1e-6);
        for r in net.edge_recs[e as usize].recs() {
            let mut pts = Vec::with_capacity(ss.len());
            for &s in &ss {
                let (x, y, _) = net.track_pos_at(e, r.key, s);
                pts.push([x, y]);
            }
            out.push((e, r.key, pts));
        }
    }
    out
}

/// T-5401: assert every pre-existing rail sample in `before` still lies within `max_mm` ground mm of some rail in `net`.
pub(in crate::track::wasm) fn assert_rails_unchanged(label: &str, net: &crate::track::net::Network, before: &[(u32, u8, Vec<[f64; 2]>)], max_mm: f64) {
    let after = snapshot_rails(net, 2.0);
    let mut worst_mm = 0.0f64;
    let mut worst_info = String::new();
    for (e, key, pts) in before {
        for &[px, py] in pts {
            let mut best = f64::INFINITY;
            for (_, _, apts) in &after {
                let d = dist_to([px, py], apts);
                if d < best {
                    best = d;
                }
            }
            let mm = best / net.k_at(py) * 1000.0;
            if mm > worst_mm {
                worst_mm = mm;
                worst_info = format!("edge {e} key {key} at ({px:.2}, {py:.2})");
            }
        }
    }
    assert!(
        worst_mm <= max_mm,
        "{label}: existing rail moved by {worst_mm:.3} mm > {max_mm} mm ({worst_info})"
    );
}

/// T-5418b: `assert_rails_unchanged` measured exactly: each earlier rail point against the rail drawn now at the
/// chainage it projects to on each piece (no polyline between samples, whose chords sag on an ease and cut the corner
/// where a hold meets its ease, by millimetres once a split moves the sample grid).
pub(in crate::track::wasm) fn assert_rails_kept(label: &str, net: &crate::track::net::Network, before: &[(u32, u8, Vec<[f64; 2]>)], max_mm: f64) {
    let live: Vec<u32> = (0..net.edge_count() as u32).filter(|&e| net.edge_ok(e) && !net.edge_pieces(e).is_empty()).collect();
    let (mut worst_mm, mut worst_info) = (0.0f64, String::new());
    for (e, key, pts) in before {
        let own = net.live_track(*e, *key);
        for &[px, py] in pts {
            let mm = net.rail_gap([px, py], own, &live, max_mm / 1000.0) * 1000.0;
            assert!(mm.is_finite(), "{label}: a rail position is not finite while checking edge {e} key {key} at ({px:.2}, {py:.2})");
            if mm > worst_mm {
                (worst_mm, worst_info) = (mm, format!("edge {e} key {key} at ({px:.2}, {py:.2})"));
            }
        }
    }
    assert!(worst_mm <= max_mm, "{label}: existing rail moved by {worst_mm:.3} mm > {max_mm} mm ({worst_info})");
}

/// R118: Construct lays every rail where it was drawn before.
pub(in crate::track::wasm) fn constructs_as_drawn(label: &str, a: &mut TrackApi) {
    let drawn = a.w.net.in_construct_layout(|net| snapshot_rails(net, 2.0));
    assert_eq!(a.construct_all(), 0, "{label}: {}", a.issues());
    assert_rails_kept(label, &a.w.net, &drawn, 1.0);
}

/// Split `preview_route` output polyline into disconnected rail polylines using `preview_speeds` (`< 0` breaks).
pub(in crate::track::wasm) fn preview_polylines(pv: &[f64], speeds: &[f32]) -> Vec<Vec<[f64; 2]>> {
    let n_verts = pv[3] as usize;
    let pts: Vec<[f64; 2]> = pv[5 + 4 * n_verts..].chunks_exact(3).map(|c| [c[0], c[1]]).collect();
    if pts.is_empty() {
        return vec![];
    }
    let mut out = vec![vec![pts[0]]];
    for (i, &p) in pts.iter().enumerate().skip(1) {
        if speeds.get(i - 1).copied().unwrap_or(0.0) < 0.0 {
            out.push(vec![p]);
        } else {
            out.last_mut().unwrap().push(p);
        }
    }
    out
}

/// Assert `preview_route` + `add_route` both anchor at `want_start` (and optionally `want_end`) within 1 cm
/// AND never move any pre-existing rail (T-5400 + T-5401).
fn assert_anchored_route(
    label: &str,
    a: &mut TrackApi,
    route_ends: &[f64],
    pick: Option<[f64; 8]>,
    tracks: u8,
    want_starts: &[[f64; 2]],
    want_ends: Option<&[[f64; 2]]>,
) {
    let snap = snapshot_rails(&a.w.net, 2.0);
    if let Some(pk) = pick {
        a.set_route_pick(&pk);
    } else {
        a.set_route_pick(&[-1.0, -1.0, f64::NAN, -1.0, -1.0, -1.0, f64::NAN, -1.0]);
    }
    let pv = a.preview_route(route_ends, &[], tracks, false);
    assert_eq!(pv[0], 1.0, "{label}: preview failed: {}", a.issues());
    assert_rails_unchanged(&format!("{label} (preview)"), &a.w.net, &snap, 0.001);
    let polys = preview_polylines(&pv, &a.preview_speeds);
    assert!(!polys.is_empty(), "{label}: preview emitted no polylines");
    let check_pts = |tag: &str, got: &[[f64; 2]], want: &[[f64; 2]], tol_cm: f64| {
        if a.preview_member() || tracks == 1 {
            for w in want {
                let d = got.iter().map(|g| (g[0] - w[0]).hypot(g[1] - w[1])).fold(f64::INFINITY, f64::min);
                let cm = d / a.w.net.k_at(w[1]) * 100.0;
                assert!(cm <= tol_cm, "{label} {tag}: preview rail missed anchor ({:.2}, {:.2}) by {cm:.2} cm (got {got:?})", w[0], w[1]);
            }
        } else {
            let mid = [
                want.iter().map(|w| w[0]).sum::<f64>() / want.len() as f64,
                want.iter().map(|w| w[1]).sum::<f64>() / want.len() as f64,
            ];
            let d = got.iter().map(|g| (g[0] - mid[0]).hypot(g[1] - mid[1])).fold(f64::INFINITY, f64::min);
            let cm = d / a.w.net.k_at(mid[1]) * 100.0;
            assert!(cm <= tol_cm, "{label} {tag}: preview double missed midpoint ({:.2}, {:.2}) by {cm:.2} cm (got {got:?})", mid[0], mid[1]);
        }
    };
    let pv_starts: Vec<[f64; 2]> = polys.iter().map(|p| p[0]).collect();
    let pv_ends: Vec<[f64; 2]> = polys.iter().map(|p| *p.last().unwrap()).collect();
    check_pts("start", &pv_starts, want_starts, 1.5);
    if let Some(we) = want_ends {
        // `render_chainages` may dedup the final sample within ~0.5 m along-track; lateral jumps are metres.
        check_pts("end", &pv_ends, we, 10.0);
    }

    if let Some(pk) = pick {
        a.set_route_pick(&pk);
    } else {
        a.set_route_pick(&[-1.0, -1.0, f64::NAN, -1.0, -1.0, -1.0, f64::NAN, -1.0]);
    }
    assert_eq!(a.add_route(route_ends, &[], tracks, false), 0, "{label}: add_route failed: {}", a.issues());
    assert_rails_unchanged(&format!("{label} (add)"), &a.w.net, &snap, 1.0);
    let e0 = a.route_pieces[0];
    let e_last = *a.route_pieces.last().unwrap();
    let built_starts: Vec<[f64; 2]> = a.w.net.edge_recs[e0 as usize]
        .recs()
        .iter()
        .map(|r| {
            let (x, y, _) = a.w.net.track_pos_at(e0, r.key, 0.0);
            [x, y]
        })
        .collect();
    for w in want_starts {
        let d = built_starts.iter().map(|g| (g[0] - w[0]).hypot(g[1] - w[1])).fold(f64::INFINITY, f64::min);
        let cm = d / a.w.net.k_at(w[1]) * 100.0;
        assert!(cm <= 1.5, "{label} built start: missed anchor ({:.2}, {:.2}) by {cm:.2} cm (got {built_starts:?})", w[0], w[1]);
    }
    if let Some(we) = want_ends {
        let len_last = a.w.net.edge_len[e_last as usize];
        let built_ends: Vec<[f64; 2]> = a.w.net.edge_recs[e_last as usize]
            .recs()
            .iter()
            .map(|r| {
                let (x, y, _) = a.w.net.track_pos_at(e_last, r.key, len_last);
                [x, y]
            })
            .collect();
        for w in we {
            let d = built_ends.iter().map(|g| (g[0] - w[0]).hypot(g[1] - w[1])).fold(f64::INFINITY, f64::min);
            let cm = d / a.w.net.k_at(w[1]) * 100.0;
            assert!(cm <= 1.5, "{label} built end: missed anchor ({:.2}, {:.2}) by {cm:.2} cm (got {built_ends:?})", w[0], w[1]);
        }
    }
}

/// T-5399: Standing invariant — connecting two spread/wide double ends (equal or unequal spreads, straight or curved,
/// short or long, anchor or dead-end stations) aligns cleanly with both existing rail
/// pairs in preview and placed track without pinching short pieces or moving existing rails.
#[test]
fn t5399_spread_double_to_spread_double_invariant() {
    let rail_pts = |a: &TrackApi, e: u32, s: f64| -> Vec<[f64; 2]> {
        a.w.net.edge_recs[e as usize]
            .recs()
            .iter()
            .map(|r| {
                let (x, y, _) = a.w.net.track_pos_at(e, r.key, s);
                [x, y]
            })
            .collect()
    };

    // 1. Two spread island-station doubles (symmetric TEMPLATE_ISLAND and asymmetric TEMPLATE_SINGLE), across short
    //    (35 m, 65 m) and long (140 m) gaps, straight and curved S-bend, at 4 m and 5 m selected spacing.
    for &(gap_m, dy_m, pitch, tpl, seamed, label) in &[
        (400.0, 0.0, 4.0, super::stations::TEMPLATE_ISLAND, false, "island-to-island very long 400m"),
        (140.0, 0.0, 4.0, super::stations::TEMPLATE_ISLAND, true, "island-to-island long straight 4m"),
        (140.0, 18.0, 4.0, super::stations::TEMPLATE_ISLAND, true, "island-to-island long S-curve 4m"),
        (140.0, 0.0, 5.0, super::stations::TEMPLATE_ISLAND, true, "island-to-island long straight 5m"),
        (35.0, 0.0, 4.0, super::stations::TEMPLATE_ISLAND, true, "island-to-island short 35m"),
        (65.0, 0.0, 4.0, super::stations::TEMPLATE_ISLAND, true, "island-to-island short 65m"),
        (140.0, 0.0, 4.0, super::stations::TEMPLATE_SINGLE, true, "asymmetric-spread long 140m"),
        (45.0, 0.0, 4.0, super::stations::TEMPLATE_SINGLE, true, "asymmetric-spread short 45m"),
    ] {
        let mut a = api();
        // Station A on [0..400], spread station near east loose end so end B is spread wide.
        assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(400.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
        let stn_a = a.route_pieces[0];
        assert_eq!(a.add_station_as(3, stn_a, 290.0, 0.0, 200, "IslandA".into(), tpl, 2, 290.0, 0.0), 0, "{}", a.issues());
        // Station B on [400+gap .. 800+gap], spread station near west loose end so end A is spread wide.
        let xb = 400.0 + gap_m;
        assert_eq!(a.add_route(&ends(free(xb, dy_m), free(xb + 400.0, dy_m)), &[], 2, false), 0, "{}", a.issues());
        let stn_b = a.route_pieces[0];
        assert_eq!(a.add_station_as(3, stn_b, xb + 110.0, dy_m, 200, "IslandB".into(), tpl, 2, xb + 110.0, dy_m), 0, "{}", a.issues());

        let len_a = a.w.net.edge_len[stn_a as usize];
        let offs_a = a.w.net.slot_offs_m(stn_a, len_a);
        let offs_b = a.w.net.slot_offs_m(stn_b, 0.0);
        let spread_w = offs_a[0] - offs_a[1];
        assert!(spread_w > 5.0 && (offs_b[0] - offs_b[1] - spread_w).abs() < 0.02, "{label}: both ends spread wide");

        let na = node_near(&a, 400.0, 0.0);
        let nb = node_near(&a, xb, dy_m);
        let want_a = rail_pts(&a, stn_a, len_a);
        let want_b = rail_pts(&a, stn_b, 0.0);
        a.set_track_spacing(pitch);
        let r_ends = ends(at_node(&a, na), at_node(&a, nb));
        if seamed {
            assert_anchored_route(label, &mut a, &r_ends, None, 2, &want_a, Some(&want_b));
        } else {
            let pv = a.preview_route(&r_ends, &[], 2, false);
            assert_eq!(pv[0], 1.0, "{label}: preview failed: {}", a.issues());
            assert_eq!(a.add_route(&r_ends, &[], 2, false), 0, "{label}: add_route failed: {}", a.issues());
            let conn = a.route_pieces[0];
            let clen = a.w.net.edge_len[conn as usize];
            for (g, w) in a.w.net.slot_offs_m(conn, 0.0).iter().zip(a.w.net.slot_offs_m(stn_a, len_a)) {
                assert!((g - w).abs() < 1e-3, "{label}: start mismatch {g} vs {w}");
            }
            for (g, w) in a.w.net.slot_offs_m(conn, clen).iter().zip(a.w.net.slot_offs_m(stn_b, 0.0)) {
                assert!((g - w).abs() < 1e-3, "{label}: end mismatch {g} vs {w}");
            }
        }
        assert!(a.preview_member(), "{label}: preview emits separate member rails");

        let conn = a.route_pieces[0];
        let conn_len = a.w.net.edge_len[conn as usize];
        let mid_offs = a.w.net.slot_offs_m(conn, conn_len * 0.5);
        let mid_w = mid_offs[0] - mid_offs[1];
        if seamed {
            assert!(
                (mid_w - spread_w).abs() < 0.02,
                "{label}: short piece midpoint width {mid_w:.3} vs expected {spread_w:.3}"
            );
            // Splitting the short piece mid-span must preserve all rail coordinates.
            let snap_split = snapshot_rails(&a.w.net, 2.0);
            let sn = a.w.net.alloc_node();
            let se = a.w.net.alloc_edge();
            assert!(a.w.apply(crate::track::world::Op::Split { edge: conn, s: conn_len * 0.5, node: sn, new_edge: se }).is_ok());
            assert_rails_kept(&format!("{label} (split)"), &a.w.net, &snap_split, 1.0);
        } else {
            // Long piece tapers smoothly to selected spacing in the flat middle.
            assert!(
                (mid_w - pitch).abs() < 0.02,
                "{label}: long piece midpoint width {mid_w:.3} expected {pitch:.3}"
            );
        }
    }

    // 2. Unequal spreads (wide 12 m double to spread island ~10 m, and 12 m to 8 m) across short (40 m) & long (160 m).
    for &(w_a, w_b, gap_m, label) in &[
        (12.0, 8.0, 40.0, "unequal 12m->8m short 40m"),
        (12.0, 8.0, 160.0, "unequal 12m->8m long 160m"),
        (6.0, 14.0, 50.0, "unequal 6m->14m short 50m"),
        (6.0, 14.0, 160.0, "unequal 6m->14m long 160m"),
    ] {
        let mut a = api();
        a.set_track_spacing(w_a);
        assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(200.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
        let ea = a.route_pieces[0];
        let xb = 200.0 + gap_m;
        a.set_track_spacing(w_b);
        assert_eq!(a.add_route(&ends(free(xb, 0.0), free(xb + 200.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
        let eb = a.route_pieces[0];

        let na = node_near(&a, 200.0, 0.0);
        let nb = node_near(&a, xb, 0.0);
        let want_a = rail_pts(&a, ea, a.w.net.edge_len[ea as usize]);
        let want_b = rail_pts(&a, eb, 0.0);
        a.set_track_spacing(4.0);
        let r_ends = ends(at_node(&a, na), at_node(&a, nb));
        assert_anchored_route(label, &mut a, &r_ends, None, 2, &want_a, Some(&want_b));
        assert!(a.preview_member(), "{label}: preview emits separate member rails");

        let conn = a.route_pieces[0];
        let conn_len = a.w.net.edge_len[conn as usize];
        let mid_offs = a.w.net.slot_offs_m(conn, conn_len * 0.5);
        let mid_w = mid_offs[0] - mid_offs[1];
        let want_mid = (w_a + w_b) * 0.5;
        assert!((mid_w - want_mid).abs() < 0.02, "{label}: midpoint width {mid_w:.3} vs {want_mid:.3}");
    }

    // 3. Dead-end node station (`end_station_shift`) connected to a spread island station:
    //    preview and placed track align cleanly at both ends without moving existing station rails.
    {
        let mut a = api();
        assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(400.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
        let stn_a = a.route_pieces[0];
        let na = node_near(&a, 400.0, 0.0);
        crate::track::wasm::test_util::old_node_station(&mut a, na, 200, "DeadEnd");
        assert!(a.w.net.platform_len(na) > 0 && a.w.net.node_ports[na as usize].n == 1, "dead-end node station");

        assert_eq!(a.add_route(&ends(free(600.0, 0.0), free(1000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
        let stn_b = a.route_pieces[0];
        assert_eq!(a.add_station_as(3, stn_b, 710.0, 0.0, 200, "IslandB".into(), super::stations::TEMPLATE_ISLAND, 2, 710.0, 0.0), 0, "{}", a.issues());
        let st_b = a.last_stations()[0];
        let nb = node_near(&a, 600.0, 0.0);
        let snap_b: Vec<_> = snapshot_rails(&a.w.net, 2.0).into_iter().filter(|(e, _, _)| *e == stn_b).collect();
        let cap_b = a.w.net.v_cap(stn_b);
        let keys_b: Vec<u8> = a.w.net.edge_recs[stn_b as usize].recs().iter().map(|r| r.key).collect();
        let min_v_b: Vec<f64> = keys_b.iter().map(|&k| a.w.net.track_limits(stn_b, k, cap_b).iter().map(|l| l.v).fold(cap_b, f64::min)).collect();

        a.set_track_spacing(4.0);
        let r_ends = ends(at_node(&a, na), at_node(&a, nb));
        let pv = a.preview_route(&r_ends, &[], 2, false);
        assert_eq!(pv[0], 1.0, "dead-end -> island preview failed: {}", a.issues());
        assert!(a.preview_member(), "dead-end -> island preview emits separate member rails");
        assert_eq!(a.add_route(&r_ends, &[], 2, false), 0, "{}", a.issues());

        let stub = a.w.net.node_ports[na as usize]
            .ends()
            .iter()
            .map(|&c| c >> 1)
            .find(|&e| e != stn_a && a.w.net.edge_ok(e))
            .expect("stub edge created by end_station_shift");
        let conn = a.route_pieces[0];
        assert_ne!(stub, conn, "end_station_shift created distinct stub before conn");
        let conn_start = rail_pts(&a, conn, 0.0);
        let stub_end = rail_pts(&a, stub, a.w.net.edge_len[stub as usize]);
        for w in &stub_end {
            let d = conn_start.iter().map(|g| (g[0] - w[0]).hypot(g[1] - w[1])).fold(f64::INFINITY, f64::min);
            assert!(d / a.w.net.k_at(w[1]) * 100.0 <= 1.5, "conn start missed stub end: {conn_start:?} vs {stub_end:?}");
        }
        let conn_end = rail_pts(&a, conn, a.w.net.edge_len[conn as usize]);
        let stn_b_after = rail_pts(&a, stn_b, 0.0);
        for w in &stn_b_after {
            let d = conn_end.iter().map(|g| (g[0] - w[0]).hypot(g[1] - w[1])).fold(f64::INFINITY, f64::min);
            assert!(d / a.w.net.k_at(w[1]) * 100.0 <= 1.5, "conn end missed island B at joint: {conn_end:?} vs {stn_b_after:?}");
        }
        assert_rails_kept("t5399 island B", &a.w.net, &snap_b, 1.0);
        for (i, &k) in keys_b.iter().enumerate() {
            let v_after = a.w.net.track_limits(stn_b, k, cap_b).iter().map(|l| l.v).fold(cap_b, f64::min);
            assert!(v_after >= min_v_b[i] - 1e-6, "t5399 island B slot {i} speed dropped: {v_after} < {}", min_v_b[i]);
        }
        assert_eq!(a.set_station_props(st_b, 220, "IslandB".into()), 0, "{}", a.issues());
        let conn_end_edit = rail_pts(&a, conn, a.w.net.edge_len[conn as usize]);
        let stn_b_edit = rail_pts(&a, stn_b, 0.0);
        for w in &stn_b_edit {
            let d = conn_end_edit.iter().map(|g| (g[0] - w[0]).hypot(g[1] - w[1])).fold(f64::INFINITY, f64::min);
            assert!(d / a.w.net.k_at(w[1]) * 100.0 <= 1.5, "after platform edit conn missed island B: {conn_end_edit:?} vs {stn_b_edit:?}");
        }
    }
}

/// R3 (I3): Add a track keeps every rail where it lay, from every count from 1 to 3 to every higher one up to 4, either
/// running side, on a chain whose middle piece runs the other way (so an odd new track
/// lands on one side of the whole chain, with no zigzag for the ends to be eased across).
#[test]
fn r3_track_count_edits_keep_placed_rails() {
    use crate::track::net::{face_blueprint, face_plan, PlatformAt, FACE_LEFT, FACE_RIGHT, FACE_SIDES};

    let mut a = api_rich();
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(1000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    let first = a.route_pieces[0];
    let joint = node_near(&a, 1000.0, 0.0);
    assert_eq!(a.add_route(&ends(free(2000.0, 0.0), at_node(&a, joint)), &[], 2, false), 0, "{}", a.issues());
    let back = a.route_pieces[0];
    let joint = node_near(&a, 2000.0, 0.0);
    // Add follows a double through plain joints, stopping at a change of kind.
    a.set_route_hsr(true);
    assert_eq!(a.add_route(&ends(at_node(&a, joint), free(3000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    a.set_route_hsr(false);
    let pieces = [first, back, a.route_pieces[0]];
    for side in [1, -1] {
        assert_eq!(a.add_track(&pieces[..2], side), 0, "{}", a.issues());
    }
    assert_eq!(a.add_station_as(3, first, 500.0, 0.0, 120, "B".into(), super::stations::TEMPLATE_OUTER, 4, 500.0, 0.0), 0, "{}", a.issues());
    let station = node_near(&a, 500.0, 0.0);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let keys = |a: &TrackApi, e: u32| a.w.net.edge_recs[e as usize].recs().iter().map(|r| r.key).collect::<Vec<_>>();
    let [f, b, end] = pieces.map(|e| keys(&a, e));
    let before = [&f, &b, &end];
    assert_eq!(before.map(Vec::len), [4, 4, 2], "{pieces:?}: {before:?}");
    let snap = snapshot_rails(&a.w.net, 2.0);
    for (side, last) in [(1, 4), (-1, 3)] {
        let original = a.w.net.station_data(station).unwrap().at;
        let report = a.outer_track_report(&pieces, side);
        assert_eq!(&report[..2], &[0.0, 2.0], "station stays and only the widest two lose a track");
        assert_eq!(a.w.net.station_data(station).unwrap().at, original);
        let result = a.remove_outer_track(&pieces, side);
        let after = pieces.map(|e| keys(&a, e));
        let context = format!("{pieces:?}: {before:?} -> {after:?}, side {side}");
        assert_eq!(result, 0, "{context}: {}", a.issues());
        assert_eq!(keys(&a, first), f[1..last], "{context}");
        assert_eq!(keys(&a, back), b[4 - last..3], "{context}");
        assert_eq!(keys(&a, pieces[2]), end);
        let data = a.w.net.station_data(station).unwrap();
        assert_eq!(data.at.0.len(), 2);
        for (k, outward) in [(f[1], FACE_LEFT), (f[last - 1], FACE_RIGHT)] {
            assert!(data.at.all().any(|&PlatformAt::On { piece, key, face, .. }| piece == first && key == k && face == outward));
        }
    }
    let kept: Vec<_> = snap.into_iter().filter(|r| keys(&a, r.0).contains(&r.1)).collect();
    assert_rails_kept("narrow a quad", &a.w.net, &kept, 1.0);
    for n in [3, 4] {
        assert_eq!(a.undo(), 0);
        assert_eq!(keys(&a, first).len(), n);
    }
    assert_eq!(a.add_track(&pieces, 1), 0, "{}", a.issues());
    assert_eq!(keys(&a, first)[1..], f);
    assert_eq!(keys(&a, back)[..4], b);

    {
        let mut a = api_rich();
        assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(4000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
        let e = a.route_pieces[0];
        assert_eq!(a.add_station_as(3, e, 2000.0, 0.0, 200, "B".into(), super::stations::TEMPLATE_SIDE, 2, 2000.0, 0.0), 0, "{}", a.issues());
        let m = node_near(&a, 2000.0, 0.0);
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        for _ in 0..2 {
            assert_eq!(a.add_track(&[e], -1), 0, "{}", a.issues());
        }
        let quad = keys(&a, e);
        let right = a.station_picture(m)[0];
        assert_eq!(a.add_station_platform(m, quad[3], right, 0, 1), 0, "{}", a.issues());
        // Construct just the rails so trying to lay between them would move built track.
        assert_eq!(a.construct(&[e], &[]), 0, "{}", a.issues());
        assert_eq!(a.station_planned_slots(m), vec![3]);
        let original = a.w.net.station_data(m).unwrap().at;
        assert_eq!(&a.outer_track_report(&[e], -1)[..2], &[0.0, 1.0]);
        assert_eq!(a.w.net.station_data(m).unwrap().at, original);
        assert_eq!(a.remove_outer_track(&[e], -1), 0, "{}", a.issues());
        assert_eq!(keys(&a, e), quad[..3]);
        let moved = a.w.net.station_data(m).unwrap().at;
        let &PlatformAt::On { face, .. } = moved.all().find(|p| p.place() == quad[2]).unwrap();
        assert!(face_blueprint(face));
        assert_eq!(face_plan(face), FACE_RIGHT);
        assert_eq!(face & FACE_SIDES, FACE_RIGHT);
        assert_eq!(a.undo(), 0);
        assert_eq!(keys(&a, e), quad);
        assert_eq!(a.w.net.station_data(m).unwrap().at, original);
    }

    for rh in [true, false] {
        for from in 1..=3u8 {
            for to in from + 1..=4 {
                let label = format!("{from} -> {to}, right hand {rh}");
                let mut a = TrackApi::new(-73.985, 40.758, rh);
                a.set_cash(1e9);
                assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(1000.0, 0.0)), &[], from, false), 0, "{label}: {}", a.issues());
                let n1 = node_near(&a, 1000.0, 0.0);
                assert_eq!(a.add_route(&ends(free(2000.0, 0.0), at_node(&a, n1)), &[], from, false), 0, "{label}: {}", a.issues());
                let n2 = node_near(&a, 2000.0, 0.0);
                assert_eq!(a.add_route(&ends(at_node(&a, n2), free(3000.0, 0.0)), &[], from, false), 0, "{label}: {}", a.issues());
                assert_eq!(a.construct_all(), 0, "{label}: {}", a.issues());
                let net = &a.w.net;
                let pieces: Vec<u32> = (0..net.edge_count() as u32).filter(|&e| net.edge_ok(e)).collect();
                let x = |n: u32| net.node_x[n as usize];
                assert!(pieces.iter().any(|&e| x(net.edge_a[e as usize]) > x(net.edge_b[e as usize])), "{label}: a reversed piece");
                let snap = snapshot_rails(net, 2.0);
                for _ in from..to {
                    assert_eq!(a.add_track(&pieces, 0), 0, "{label}: {}", a.issue_kinds());
                }
                let net = &a.w.net;
                assert!(pieces.iter().all(|&e| net.edge_tracks[e as usize] == to), "{label}");
                let kept: Vec<_> = snap.into_iter().filter(|r| net.edge_ok(r.0) && net.edge_recs[r.0 as usize].slot_of(r.1).is_some()).collect();
                assert!(!kept.is_empty(), "{label}");
                assert_rails_kept(&label, net, &kept, 1.0);
            }
        }
    }
}

#[test]
fn t6114_a_refused_turnout_ghost_starts_on_a_drawn_rail() {
    let mut b = api_rich();
    assert_eq!(b.add_route(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 4000.0, 0.0, 0.0], &[], 2, false), 0, "{}", b.issues());
    let eb = b.route_pieces[0];
    let len_b = b.w.net.edge_len[eb as usize];
    let nb = b.w.net.edge_b[eb as usize];
    assert_eq!(b.add_station_as(1, nb, 0.0, 0.0, 200, "End".into(), super::stations::TEMPLATE_ISLAND, 2, len_b, 0.0), 0, "{}", b.issues());
    let keys: Vec<u8> = b.w.net.edge_recs[eb as usize].recs().iter().map(|r| r.key).collect();
    assert!(b.w.net.spread_push_at(eb, keys[0], len_b, &[]).own_line_m().abs() > 0.1, "dead end must have push > 0.1 m");
    let (bx, by) = (b.w.net.node_x[nb as usize], b.w.net.node_y[nb as usize]);
    let drawn_pts: Vec<[f64; 2]> = keys.iter().map(|&k| { let p = b.w.net.rail(eb, k).point(len_b); [p[0], p[1]] }).collect();
    let snap = snapshot_rails(&b.w.net, 2.0);
    let single_ext = [1.0, nb as f64, bx, by, 0.0, 0.0, 0.0, bx + 400.0, by, 0.0];
    let pick = [drawn_pts[0][0], drawn_pts[0][1], f64::NAN, f64::NAN];
    b.set_route_join(&pick);
    let pv = b.preview_route(&single_ext, &[], 1, false);
    assert!(b.issues().is_empty(), "{}", b.issues());
    assert_rails_unchanged("t6114 1-track dead-end preview", &b.w.net, &snap, 0.001);
    let polys = preview_polylines(&pv, &b.preview_speeds);
    assert!(!polys.is_empty(), "1-track dead-end ghost emitted no polylines");
    let p0 = polys[0][0];
    let k_by = b.w.net.k_at(by);
    let min_drawn_cm = drawn_pts.iter().map(|&w| (p0[0] - w[0]).hypot(p0[1] - w[1]) / k_by * 100.0).fold(f64::INFINITY, f64::min);
    let from_centre_m = (p0[0] - bx).hypot(p0[1] - by) / k_by;
    assert!(min_drawn_cm <= 0.1, "turnout ghost started {min_drawn_cm:.2} cm off drawn rails (p0={p0:?}, drawn={drawn_pts:?})");
    assert!(from_centre_m > 1.0, "turnout ghost started only {from_centre_m:.2} m from centre line (p0={p0:?}, centre=({bx}, {by}))");
    b.set_route_join(&pick);
    assert_eq!(b.add_route(&single_ext, &[], 1, false), 0, "{}", b.issues());
    let br = b.route_pieces[0];
    let p = b.w.net.rail(br, b.w.net.edge_recs[br as usize].recs()[0].key).point(0.0);
    assert!((p[0] - p0[0]).hypot(p[1] - p0[1]) / k_by < 1e-3);
    assert_rails_kept("turnout", &b.w.net, &snap, 1.0);
}

/// T-6571: Add a track at a side-platform station (2, 4, 6 tracks, each side) with a plain joint 30 m past the
/// platforms keeps its spacing along the whole platform, bends past the joint, and meets across it.
#[test]
fn t6571_add_track_beside_side_platform_bends_past_joint() {
    for tracks in [2u8, 4, 6] {
        for side in [-1i32, 1] {
            let mut a = api_rich();
            assert_eq!(a.add_route(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1130.0, 0.0, 0.0], &[], tracks, false), 0, "{tracks}t side {side}: {}", a.issues());
            let e1 = a.route_pieces[0];
            let nj = a.w.net.edge_b[e1 as usize];
            let (jx, jy) = (a.w.net.node_x[nj as usize], a.w.net.node_y[nj as usize]);
            assert_eq!(a.add_route(&[1.0, nj as f64, jx, jy, 0.0, 0.0, 0.0, jx + 1000.0, jy, 0.0], &[], tracks, false), 0, "{tracks}t side {side}: {}", a.issues());
            let e2 = a.route_pieces[0];
            let st_x = a.w.net.edge_len[e1 as usize] - 130.0;
            let (sx, sy, _) = crate::track::geom::pos_at(a.w.net.edge_pieces(e1), st_x);
            assert_eq!(
                a.add_station_as(3, e1, sx, sy, 200, "S".into(), super::stations::TEMPLATE_SIDE, tracks, sx, sy),
                0,
                "{tracks}t side {side}: {}",
                a.issues()
            );
            let old_k1: Vec<u8> = a.w.net.edge_recs[e1 as usize].recs().iter().map(|r| r.key).collect();
            let old_k2: Vec<u8> = a.w.net.edge_recs[e2 as usize].recs().iter().map(|r| r.key).collect();
            assert_eq!(a.add_track(&[e1, e2], side), 0, "{tracks}t side {side}: {}", a.issues());
            let new_k1 = a.w.net.edge_recs[e1 as usize].recs().iter().map(|r| r.key).find(|k| !old_k1.contains(k)).unwrap();
            let new_k2 = a.w.net.edge_recs[e2 as usize].recs().iter().map(|r| r.key).find(|k| !old_k2.contains(k)).unwrap();
            let slot1 = a.w.net.edge_recs[e1 as usize].slot_of(new_k1).unwrap() as usize;
            let own1 = a.w.net.edge_recs[e1 as usize].slot_off_m(slot1).own_line_m();
            let len1 = a.w.net.edge_len[e1 as usize];
            let (p_lo, p_hi) = (st_x - 100.0, st_x + 100.0);
            for i in 0..=20 {
                let s = p_lo + (p_hi - p_lo) * (i as f64 / 20.0);
                let laid = a.w.net.track_laid_at(e1, new_k1, s).own_line_m();
                assert!(
                    (laid - own1).abs() <= 1e-3,
                    "{tracks}t side {side}: new track bent beside platform at s={s:.1}: laid={laid:.3} own={own1:.3}"
                );
                if tracks == 2 {
                    let adj_slot = if slot1 == 0 { 1 } else { slot1 - 1 };
                    let adj_k = a.w.net.edge_recs[e1 as usize].recs()[adj_slot].key;
                    let gap = (a.w.net.track_off_at(e1, new_k1, s).own_line_m() - a.w.net.track_off_at(e1, adj_k, s).own_line_m()).abs();
                    assert!((gap - 10.0).abs() <= 1e-2, "{tracks}t side {side}: 2t gap beside platform at s={s:.1} is {gap:.3} m, want 10.0 m");
                }
            }
            let end1 = a.w.net.track_off_at(e1, new_k1, len1).own_line_m();
            let end2 = a.w.net.track_off_at(e2, new_k2, 0.0).own_line_m();
            assert!((end1 - end2).abs() <= 1e-3, "{tracks}t side {side}: ends do not meet at joint: {end1:.4} vs {end2:.4}");
            assert!(
                a.w.net.spread_push_at(e2, new_k2, 0.0, &[]).own_line_m().abs() > 0.0,
                "{tracks}t side {side}: new track should bend past the joint on e2"
            );
            let cap = a.w.net.edge_kind[e1 as usize].v_cap();
            let lim1 = a.w.net.track_limits(e1, new_k1, cap);
            let lim2 = a.w.net.track_limits(e2, new_k2, cap);
            let min_kmh = |lims: &[crate::track::geom::Limit], lo: f64, hi: f64| {
                lims.iter()
                    .filter(|l| l.s1 > lo && l.s0 < hi)
                    .map(|l| l.v * 3.6)
                    .fold(f64::INFINITY, f64::min)
            };
            let ease_kmh = a.w.net.edge_recs[e2 as usize]
                .eases()
                .iter()
                .filter(|r| r.key == new_k2)
                .flat_map(|r| {
                    let (dm, lm) = (r.d_m(), r.len_m());
                    (0..2).filter_map(move |w| {
                        (dm[w].out() > 1e-4 && lm[w] > 1e-6).then(|| {
                            let rad = lm[w] * lm[w] / (6.0 * dm[w].out());
                            crate::track::geom::curve_speed(rad).min(cap) * 3.6
                        })
                    })
                })
                .fold(cap * 3.6, f64::min);
            eprintln!(
                "T-6571 add_track {tracks}t side {side}: track_limits beside={:.1} past={:.1} km/h, ease_curve={ease_kmh:.1} km/h",
                min_kmh(&lim1, p_lo, p_hi),
                min_kmh(&lim2, 0.0, 200.0)
            );
        }
    }
}

fn passing_line(tram: bool, joints: &[f64]) -> TrackApi {
    let mut a = api_rich();
    if tram {
        a.set_route_kind(crate::track::params::TrackKind::Tram as u8);
    }
    let mut from = free(0.0, 0.0);
    for x in joints.iter().copied().chain([3000.0]) {
        assert_eq!(a.add_route(&ends(from, free(x, 0.0)), &[], 2, false), 0, "{}", a.issues());
        from = at_node(&a, a.w.net.edge_b[a.route_pieces[0] as usize]);
    }
    a
}

fn passing_station(a: &mut TrackApi, length: u16, template: u8) -> u32 {
    let e = crate::track::wasm::test_util::edge_at(a, 1500.0);
    assert_eq!(a.add_station_as(3, e, 1500.0, 0.0, length, "S".into(), template, 2, 1500.0, 0.0), 0, "{}", a.issues());
    (0..a.w.net.node_count() as u32).find(|&n| a.w.net.platform_len(n) == length).unwrap()
}

fn lay_passing(a: &mut TrackApi, st: u32) {
    let before = snapshot_rails(&a.w.net, 2.0);
    let cost = a.blueprint_cost();
    let quote = a.w.net.passing_quote(st);
    assert_eq!(a.add_passing_tracks(&[st]), 0, "{}", a.issues());
    let charge = a.blueprint_cost() - cost;
    assert!((charge - quote).abs() < 0.01, "quote {quote}, charge {charge}");
    assert_rails_kept("passing", &a.w.net, &before, 1.0);
    let gaps = super::polylines::polylines_tests::i5_breaks(a).1;
    assert!(gaps.is_empty(), "{gaps:?}");
}

fn assert_passing_spacing(a: &TrackApi, length: u16, template: u8) {
    use crate::track::wasm::test_util::edge_at;
    let net = &a.w.net;
    let want = if template == super::stations::TEMPLATE_SIDE { 10.0 } else { 4.0 };
    let half = f64::from(length) / 2.0;
    for i in (0..=length).step_by(5) {
        let x = 1500.0 - half + f64::from(i);
        let e = edge_at(a, x);
        let keys = net.edge_recs[e as usize].recs();
        assert_eq!(keys.len(), 4);
        let s = net.project(e, x, 0.0).0;
        for pair in keys.chunks_exact(2) {
            let gap = (net.track_off_at(e, pair[0].key, s).own_line_m() - net.track_off_at(e, pair[1].key, s).own_line_m()).abs();
            assert!((gap - want).abs() <= 0.01, "piece {e} x={x} gap={gap} expected {want}");
        }
    }
}

fn passing_shape(tram: bool, length: u16, template: u8, joints: &[f64]) -> f64 {
    use crate::track::wasm::test_util::edge_at;
    let mut a = passing_line(tram, joints);
    let st = passing_station(&mut a, length, template);
    lay_passing(&mut a, st);
    assert_passing_spacing(&a, length, template);
    let net = &a.w.net;
    let half = f64::from(length) / 2.0;
    for e in (0..net.edge_count()).filter(|&e| net.edge_ok(e as u32) && net.edge_tracks[e] == 4) {
        let least = net.edge_kind[e].spec().min_radius;
        for r in net.edge_recs[e].eases() {
            for w in 0..2 {
                let min = crate::track::lateral::min_ramp_len(r.d_m()[w].out(), least);
                assert!(r.len_m()[w] + 0.001 >= min, "piece {e} end {w} needs {min} m for radius {least}");
            }
        }
    }
    let last = joints.last().copied().unwrap_or(1500.0 + half).max(1500.0 + half);
    let e = edge_at(&a, last + 2.0) as usize;
    assert_eq!(net.edge_tracks[e], 4);
    net.node_x[net.edge_b[e] as usize] - last
}

#[test]
fn t6579_passing_tracks_part_past_plain_joints() {
    for tram in [false, true] {
        let length = if tram { 80 } else { 200 };
        let end = 1500.0 + f64::from(length) / 2.0;
        for template in [super::stations::TEMPLATE_SIDE, super::stations::TEMPLATE_ISLAND] {
            let reach = passing_shape(tram, length, template, &[]);
            for joints in [&[end + 15.0][..], &[end + 30.0], &[end + 45.0], &[end + 60.0], &[end + 30.0, end + 60.0]] {
                let last = passing_shape(tram, length, template, joints);
                assert!((last - reach).abs() <= 0.001, "tram={tram} template={template} joints={joints:?} last={last} reach={reach}");
            }
        }
    }
}

#[test]
fn t6752_passing_tracks_run_the_whole_platform_across_a_kind_change() {
    use super::test_util::edge_at;
    use crate::track::params::TrackKind;
    for (template, joint) in [(super::stations::TEMPLATE_SIDE, 1560.0), (super::stations::TEMPLATE_ISLAND, 1560.0),
                              (super::stations::TEMPLATE_SIDE, 1600.5)] {
        let mut a = passing_line(false, &[joint]);
        let east = edge_at(&a, 1700.0);
        assert_eq!(a.set_edges_kind(&[east], 2), 0, "{}", a.issues());
        let st = passing_station(&mut a, 200, template);
        lay_passing(&mut a, st);
        assert_passing_spacing(&a, 200, template);
        let net = &a.w.net;
        let (west, east) = (edge_at(&a, 1395.0), edge_at(&a, 1605.0));
        for (piece, kind) in [(west, TrackKind::Regular), (east, TrackKind::HighSpeed)] {
            assert_eq!(net.edge_kind[piece as usize], kind);
            assert_eq!(net.edge_tracks[piece as usize], 4);
        }
        let keys = net.anchor_keys(st, west);
        assert_eq!(keys.len(), 4);
        let walk = net.platform_walk(st).unwrap();
        let hop = &walk[1].hops[0];
        assert_eq!(hop.piece, east);
        assert_eq!(hop.keys.len(), keys.len());
        assert!(hop.keys.iter().all(|&key| net.edge_recs[east as usize].slot_of(key).is_some()));
    }
}

fn passing_count_joint(one_way: bool) -> (TrackApi, u32) {
    use super::test_util::edge_at;
    use crate::track::compile::WAY_AB;
    use crate::track::params::{PLATFORM_STRIP_M, TRACK_PITCH_M};
    let mut a = api_rich();
    // Leave room for the island without pushing a through rail into the loose third rail.
    a.set_track_spacing(TRACK_PITCH_M + PLATFORM_STRIP_M);
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(3000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    let e = a.route_pieces[0];
    assert_eq!(a.add_point(e, 1500.0, 0.0), 0, "{}", a.issues());
    let west = edge_at(&a, 1450.0);
    let east = edge_at(&a, 1550.0);
    // Limit the third track to the east piece, on the left of the through tracks.
    assert_eq!(a.set_edges_kind(&[east], 2), 0, "{}", a.issues());
    assert_eq!(a.add_track(&[east], 1), 0, "{}", a.issues());
    assert_eq!(a.set_edges_kind(&[east], 1), 0, "{}", a.issues());
    assert_eq!(a.w.net.edge_tracks[east as usize], 3);
    assert!(a.w.net.tracks_into(east, 0, 0).is_empty());
    if one_way {
        assert_eq!(a.set_tracks_way(&[west, west, east, east, east], &[0, 1, 0, 1, 2], &[WAY_AB; 5]), 0, "{}", a.issues());
    }
    assert_eq!(a.add_station_as(3, west, 1450.0, 0.0, 200, "S".into(), super::stations::TEMPLATE_ISLAND, 2, 1450.0, 0.0), 0, "{}", a.issues());
    let st = (0..a.w.net.node_count() as u32).find(|&n| a.w.net.platform_len(n) == 200).unwrap();
    (a, st)
}

#[test]
fn t6752_passing_tracks_cross_a_count_change_on_their_far_side() {
    use super::test_util::edge_at;
    let (mut a, st) = passing_count_joint(true);
    lay_passing(&mut a, st);
    let net = &a.w.net;
    let (west, east) = (edge_at(&a, 1345.0), edge_at(&a, 1555.0));
    assert_eq!(net.edge_tracks[west as usize], 3);
    assert_eq!(net.edge_tracks[east as usize], 4);
    assert_eq!(net.track_on(west, 1, 2), Some((east, 0, 3)));
    assert_eq!(net.platform_walk(st).unwrap()[1].hops[0].keys.len(), 3);
}

#[test]
fn t6752_passing_tracks_continue_past_an_earlier_single_port() {
    use crate::track::compile::WAY_AB;
    use super::test_util::scenes::station_named;
    let mut a = api();
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(1500.0, 0.0)), &[], 3, false), 0, "{}", a.issues());
    let west = a.route_pieces[0];
    let j = node_near(&a, 1500.0, 0.0);
    // Lay the single first so it can claim a free rail before the through pair in port order.
    let k = a.w.net.k_at(0.0);
    a.set_route_join(&[1500.0, 4.0 * k, f64::NAN, f64::NAN]);
    assert_eq!(a.add_route(&ends(at_node(&a, j), free(3000.0, 400.0)), &[], 1, false), 0, "{}", a.issues());
    let single = a.route_pieces[0];
    a.set_route_join(&[1500.0, -2.0 * k, f64::NAN, f64::NAN]);
    assert_eq!(a.add_route(&ends(at_node(&a, j), free(3000.0, -2.0 * k)), &[], 2, false), 0, "{}", a.issues());
    let east = a.route_pieces[0];
    assert_eq!(a.set_tracks_way(&[west, west, west, single, east, east], &[0, 1, 2, 0, 0, 1], &[WAY_AB; 6]), 0, "{}", a.issues());
    assert_eq!(a.w.net.track_on(west, 1, 0), Some((single, 0, 0)));
    assert_eq!(a.w.net.track_on(west, 1, 1), Some((east, 0, 0)));
    assert_eq!(a.w.net.track_on(west, 1, 2), Some((east, 0, 1)));
    assert_eq!(a.add_station_as(3, west, 1450.0, 0.0, 200, "S".into(), super::stations::TEMPLATE_ISLAND, 2, 1450.0, -2.0 * k), 0, "{}", a.issues());
    let st = station_named(&a, "S");
    lay_passing(&mut a, st);
    let net = &a.w.net;
    let (west, _) = net.anchor_of(st).unwrap();
    let east = net.platform_walk(st).unwrap()[1].hops[0].piece;
    assert!(single < east);
    assert_eq!(net.track_on(west, 1, 3), Some((east, 0, 2)));
    assert_eq!(net.track_on(west, 1, 0), Some((single, 0, 0)));
}

/// Nothing laid at `st`; `no_room` where the button stays, greyed, since only the room to join the line is missing.
pub(crate) fn assert_passing_refused(mut a: TrackApi, st: u32, no_room: bool) {
    let before = a.save();
    assert!(a.w.net.passing_quote(st).is_nan());
    let cost = a.passing_cost(&[st]);
    assert!(if no_room { cost == f64::INFINITY } else { cost.is_nan() }, "cost {cost}");
    assert_ne!(a.add_passing_tracks(&[st]), 0);
    assert_eq!(a.issue_kinds().trim(), "PassingHere");
    assert!(a.save() == before);
}

#[test]
fn t6752_passing_tracks_refused_where_a_track_starts_beside_the_platform() {
    let (a, st) = passing_count_joint(false);
    assert_passing_refused(a, st, false);
}

#[test]
fn t6752_passing_tracks_refused_where_their_ways_meet_head_on() {
    use super::test_util::edge_at;
    use crate::track::compile::{WAY_AB, WAY_BA};
    let mut a = passing_line(false, &[1560.0]);
    let (west, east) = (edge_at(&a, 1450.0), edge_at(&a, 1650.0));
    assert_eq!(a.set_tracks_way(&[west, west, east, east], &[0, 1, 0, 1], &[WAY_AB, WAY_BA, 3, 3]), 0, "{}", a.issues());
    let st = passing_station(&mut a, 200, super::stations::TEMPLATE_ISLAND);
    assert_passing_refused(a, st, false);
}

/// `passing_line` with a double branch leaving it at the last of `joints`.
fn passing_line_with_branch(joints: &[f64]) -> TrackApi {
    let mut a = passing_line(false, joints);
    let x = *joints.last().unwrap();
    let j = node_near(&a, x, 0.0);
    assert_eq!(a.add_route(&ends(at_node(&a, j), free(x + 600.0, 300.0)), &[], 2, false), 0, "{}", a.issues());
    a
}

/// Passing tracks laid at `st`, each joined to the line at both ends; their piece ends.
fn lay_joined_passing(a: &mut TrackApi, st: u32, template: u8) -> Vec<u32> {
    lay_passing(a, st);
    assert_passing_spacing(a, 200, template);
    let net = &a.w.net;
    let wide = (0..net.edge_count() as u32).filter(|&e| net.edge_ok(e) && net.edge_tracks[e as usize] == 4);
    let wide_ends: Vec<u32> = wide.flat_map(|e| [e << 1, e << 1 | 1]).collect();
    for &c in &wide_ends {
        for slot in [0, 3] {
            assert!(!net.linked_ends(c, slot).is_empty(), "track {slot} loose at {}", at_x(a, c));
        }
    }
    assert_eq!(net.station_passing_state(st), 1);
    wide_ends
}

fn check_passing_obstacle(dist: f64, crossover: bool, template: u8) {
    let x = 1600.0 + dist;
    let mut a = if crossover {
        let mut a = passing_line(false, &[]);
        crate::track::wasm::test_util::draw_xo(&mut a, x, 2.0, x + 100.0, -2.0);
        a
    } else {
        passing_line_with_branch(&[x])
    };
    let st = passing_station(&mut a, 200, template);
    let wide_ends = lay_joined_passing(&mut a, st, template);
    let left = 1400.0 - wide_ends.iter().map(|&c| at_x(&a, c)).fold(f64::INFINITY, f64::min);
    let right = wide_ends.iter().map(|&c| at_x(&a, c)).fold(0.0, f64::max) - 1600.0;
    assert!(left > 50.0, "opposite side shortened to {left}");
    let want = if crossover && dist < left { dist + 100.0 + left } else { dist.min(left) };
    assert!((right - want).abs() < 0.001, "distance {dist}, left {left}, right {right}");
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert_eq!(a.w.net.station_passing_state(st), 2);
}

/// Single `xo`, drawn from one of its host's rails to another, is a crossover whose ends lie on them.
fn assert_rail_to_rail_crossover(a: &TrackApi, xo: u32) {
    let net = &a.w.net;
    let run = net.crossover(xo).expect("a single drawn between two tracks of a line is a crossover");
    assert!(a.edge_crossover(xo), "and marked as one");
    let spans = run.spans(net).0;
    for (w, h) in [(0, &spans[0]), (1, spans.last().unwrap())] {
        let (x, y) = net.line_end(xo, w);
        let (off, gap) = (h.off_in_host(run.offs[w]).own_line_m(), net.project(h.piece, x, y).1);
        assert!((off.abs() - gap).abs() < 0.05, "end {w}: {off} from its host's line, drawn {gap} away");
    }
}

fn at_x(a: &TrackApi, c: u32) -> f64 {
    a.w.net.node_x[a.w.net.end_node(c >> 1, c & 1) as usize]
}

#[test]
fn t6571_passing_tracks_with_branch_keep_spacing_along_platform() {
    use super::test_util::edge_at;
    let side = super::stations::TEMPLATE_SIDE;
    check_passing_obstacle(45.0, false, side);
    // Side platforms leave the new tracks 10 m out, which takes 39 m to bend in.
    let mut a = passing_line_with_branch(&[1630.0]);
    let st = passing_station(&mut a, 200, side);
    assert_passing_refused(a, st, true);

    // Add a track stops loose at a branch. (far enough out that the station no longer pushes the new tracks there)
    let x = 2000.0;
    let mut a = passing_line_with_branch(&[x]);
    let st = passing_station(&mut a, 200, side);
    let c = edge_at(&a, 1500.0) << 1 | 1;
    assert!((at_x(&a, c) - x).abs() < 1.0);
    for left in [1, -1] {
        assert_eq!(a.add_track(&[c >> 1], left), 0, "{}", a.issues());
    }
    assert_eq!(a.w.net.station_passing_state(st), 1);
    for (slot, y) in [(0, 2.0), (3, -2.0)] {
        let net = &a.w.net;
        assert!(net.linked_ends(c, slot).is_empty(), "track {slot} is loose");
        let line = edge_at(&a, x + 100.0);
        let from = [(c >> 1) as f64, slot as f64, net.port_s(net.end_node(c >> 1, c & 1), c)];
        let onto = [line as f64, if y > 0.0 { 0.0 } else { 1.0 }, net.project(line, x + 100.0, 0.0).0];
        let (loose, on_line) = (at_node(&a, net.end_node(c >> 1, c & 1)), [2.0, line as f64, x + 100.0, y, 0.0]);
        // one drawn away from the station, one towards it
        let (pick, route) = if y > 0.0 { ([from, onto], ends(loose, on_line)) } else { ([onto, from], ends(on_line, loose)) };
        a.set_route_pick(&pick.concat());
        assert_eq!(a.add_route(&route, &[], 1, false), 0, "{}", a.issues());
        assert!(!a.w.net.linked_ends(c, slot).is_empty(), "the single joins loose track {slot}");
        assert_rail_to_rail_crossover(&a, a.route_pieces[0]);
    }
    assert_eq!(a.w.net.station_passing_state(st), 1, "singles joining the loose ends are no more tracks");
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert_eq!(a.w.net.station_passing_state(st), 2);
}

#[test]
fn t7631_passing_tracks_join_before_a_branch_with_room() {
    use super::stations::{TEMPLATE_ISLAND, TEMPLATE_SIDE};
    check_passing_obstacle(50.0, false, TEMPLATE_SIDE);
    // An island leaves the new tracks 4 m out, which takes 25 m.
    check_passing_obstacle(30.0, false, TEMPLATE_ISLAND);
    // The platform's wider gap carries on over a joint, so the piece past it needs the 39 m too.
    let mut a = passing_line_with_branch(&[1610.0, 1640.0]);
    let st = passing_station(&mut a, 200, TEMPLATE_SIDE);
    assert_passing_refused(a, st, true);
}

#[test]
fn t7631_a_single_between_two_lines_is_no_crossover() {
    // Onto a double alongside, and onto one that leaves the line past it, where the line runs on into both its ends.
    for joined in [false, true] {
        let mut a = passing_line(false, &[1600.0]);
        let from = if joined { at_node(&a, node_near(&a, 1600.0, 0.0)) } else { free(1600.0, 300.0) };
        assert_eq!(a.add_route(&ends(from, free(2400.0, 300.0)), &[], 2, false), 0, "{}", a.issues());
        let other = a.route_pieces[0];
        let line = crate::track::wasm::test_util::edge_at(&a, 1200.0);
        let net = &a.w.net;
        let (x, y, _) = crate::track::geom::pos_at(net.edge_pieces(other), 0.8 * net.edge_len[other as usize]);
        let pick = [line as f64, 0.0, net.project(line, 1200.0, 0.0).0, other as f64, 1.0, net.project(other, x, y).0];
        a.set_route_pick(&pick);
        assert_eq!(a.add_route(&ends([2.0, line as f64, 1200.0, 2.0, 0.0], [2.0, other as f64, x, y, 0.0]), &[], 1, false), 0, "{}", a.issues());
        let single = a.route_pieces[0];
        let net = &a.w.net;
        assert_eq!(net.merges_tail(single), Some(false), "joined to a double at each end");
        assert!(net.host_run(single).is_none() && net.orphan_host(single).is_none(), "joined {joined}");
        assert!(!a.edge_crossover(single), "joined {joined}: no mark");
    }
    // Between two tracks of one line, 800 m apart, bent after it is drawn: drawing one with two corners cuts it between them.
    let cases = [
        ("across", 0, 3, vec![[1400.0, 1.0]], true),
        ("an S swinging out both ways", 0, 3, vec![[1240.0, 28.0], [1560.0, -28.0]], false),
        ("a loop on the wrong side", 0, 1, vec![[1400.0, -4.0]], false),
    ];
    for (shape, from, to, corners, crossover) in cases {
        for back in [false, true] {
            let mut a = api_rich();
            assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(3000.0, 0.0)), &[], 4, false), 0, "{}", a.issues());
            let line = a.route_pieces[0];
            let net = &a.w.net;
            let mut at = [(1000.0, from), (1800.0, to)].map(|(x, slot)| {
                let y = net.edge_recs[line as usize].slot_off_m(slot).own_line_m();
                ([2.0, line as f64, x, y, 0.0], [line as f64, slot as f64, x])
            });
            let mut corners = corners.clone();
            if back {
                at.reverse();
                corners.reverse();
            }
            a.set_route_pick(&[at[0].1, at[1].1].concat());
            assert_eq!(a.add_route(&ends(at[0].0, at[1].0), &[1400.0, 0.0, 0.0, 0.0], 1, false), 0, "{shape}: {}", a.issues());
            let single = a.route_pieces[0];
            let mut data = a.w.net.edge_data(single).unwrap();
            let clicked = data.pis.iter().position(|p| (p.x - 1400.0).abs() < 1.0).unwrap();
            data.pis.splice(clicked..=clicked, corners.iter().map(|c| Corner::new(c[0], c[1], 0.0)));
            a.w.apply(crate::track::wasm::test_util::lay_piece(&a.w.net, single, data)).unwrap();
            assert_eq!(a.w.net.merges_tail(single), Some(false), "{shape}: joined to the line at each end");
            assert_eq!(a.w.net.host_run(single).is_some(), crossover, "{shape}, back {back}");
        }
    }
}

#[test]
fn t6579_passing_tracks_end_joined_past_crossovers() {
    let side = super::stations::TEMPLATE_SIDE;
    check_passing_obstacle(30.0, true, side);
    for crossover in [false, true] {
        check_passing_obstacle(250.0, crossover, side);
    }
    // The 10 m between the crossover and a branch are too few to join in.
    let mut a = passing_line_with_branch(&[1770.0]);
    crate::track::wasm::test_util::draw_xo(&mut a, 1660.0, 2.0, 1760.0, -2.0);
    let st = passing_station(&mut a, 200, side);
    let wide_ends = lay_joined_passing(&mut a, st, side);
    let right = wide_ends.iter().map(|&c| at_x(&a, c)).fold(0.0, f64::max);
    assert!(right < 1769.0, "reaches the branch: {right}");
}

#[test]
fn t7631_a_tail_merge_counts_as_a_track() {
    for back in [false, true] {
        let mut a = api_rich();
        assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(1700.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
        let wide = a.route_pieces[0];
        let j = node_near(&a, 1700.0, 0.0);
        a.set_route_join(&[1700.0, 2.0, f64::NAN, f64::NAN]);
        assert_eq!(a.add_route(&ends(at_node(&a, j), free(3000.0, 2.0)), &[], 1, false), 0, "{}", a.issues());
        a.set_route_join(&[]);
        let tail = a.route_pieces[0];
        let st = passing_station(&mut a, 200, super::stations::TEMPLATE_SIDE);
        assert_eq!(a.w.net.station_passing_state(st), 1, "a double fed by a single");
        let net = &a.w.net;
        let slot = 1 - net.linked_slot(tail << 1, 0, wide << 1 | 1).expect("the tail carries on one track");
        let ways = net.slot_ways(tail);
        assert!(ways == [1] || ways == [2], "the tail runs one way: {ways:?}");
        let mut at = [
            (at_node(&a, j), [wide as f64, slot as f64, net.port_s(j, wide << 1 | 1)]),
            ([2.0, tail as f64, 1850.0, 2.0, 0.0], [tail as f64, 0.0, net.project(tail, 1850.0, 2.0).0]),
        ];
        if back {
            at.reverse();
        }
        a.set_route_pick(&[at[0].1, at[1].1].concat());
        assert_eq!(a.add_route(&ends(at[0].0, at[1].0), &[], 1, false), 0, "{}", a.issues());
        let merge = a.route_pieces[0];
        let net = &a.w.net;
        assert_eq!(net.merges_tail(merge), Some(true), "laid as a merge");
        assert_eq!(net.station_passing_state(st), 0);
        assert_eq!(net.slot_ways(tail), ways, "back {back}: the tail keeps its direction");
        let on_tail: Vec<u32> = net.node_ports[net.end_node(merge, u32::from(!back)) as usize].ends().iter().copied().filter(|c| c >> 1 != merge).collect();
        assert_eq!(on_tail.len(), 2, "back {back}: the tail is cut at the merge");
        for c in on_tail {
            assert_eq!(net.edge_recs[(c >> 1) as usize].recs()[0].join[(c & 1) as usize], Join::Auto, "back {back}: the tail's joins stay automatic");
        }
    }
}

#[test]
fn t6579_passing_tracks_stop_at_a_change_of_count_or_kind() {
    use crate::track::params::TrackKind;
    for (count, kind) in [(1, TrackKind::Regular), (2, TrackKind::HighSpeed)] {
        let mut a = api_rich();
        assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(1700.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
        // A double fed only by a single already counts as having passing tracks.
        let west = node_near(&a, 0.0, 0.0);
        assert_eq!(a.add_route(&ends(at_node(&a, west), free(-1000.0, 0.0)), &[], 4, false), 0, "{}", a.issues());
        let j = node_near(&a, 1700.0, 0.0);
        a.set_route_hsr(kind == TrackKind::HighSpeed);
        if count == 1 { a.set_route_join(&[1700.0, 2.0, f64::NAN, f64::NAN]); }
        assert_eq!(a.add_route(&ends(at_node(&a, j), free(3000.0, 0.0)), &[], count, false), 0, "{}", a.issues());
        let far = a.route_pieces[0] as usize;
        assert_eq!(a.w.net.edge_kind[far], kind);
        assert_eq!(a.w.net.node_ports[j as usize].n, 2);
        let st = passing_station(&mut a, 200, super::stations::TEMPLATE_SIDE);
        assert_eq!(a.w.net.station_passing_state(st), 0);
        lay_passing(&mut a, st);
        assert_passing_spacing(&a, 200, super::stations::TEMPLATE_SIDE);
        let net = &a.w.net;
        let (e, mid) = net.anchor_of(st).unwrap();
        assert!(mid - 100.0 > 50.0);
        assert!((net.edge_len[e as usize] - mid - 200.0).abs() < 0.001);
        assert_eq!(net.edge_tracks[far] as usize, count as usize);
    }
}

#[test]
fn t6579_node_station_shortens_at_a_slope() {
    let mut a = api_rich();
    a.set_design_speed(160.0);
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(1500.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    let st = a.w.net.edge_b[a.route_pieces[0] as usize];
    assert_eq!(a.add_route(&ends(at_node(&a, st), [0.0, 0.0, 2100.0, 0.0, 1.0]), &[], 2, false), 0, "{}", a.issues());
    let e = a.route_pieces[0];
    crate::track::wasm::test_util::old_node_station(&mut a, st, 200, "S");
    assert!(a.w.net.anchor_of(st).is_none());
    let full = 100.0 + crate::track::lateral::ramp_lens([10.0, 0.0], f64::INFINITY, |_| false)[0].ceil();
    assert!(a.w.net.split_plan(e, full).is_err());
    lay_passing(&mut a, st);
    assert!(a.w.net.edge_len[e as usize] < full);
    assert_eq!(a.w.net.edge_tracks[e as usize], 4);
}

#[test]
fn t6579_anchor_station_at_joint_shortens_at_a_slope() {
    let mut a = api_rich();
    a.set_design_speed(160.0);
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(1500.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    let st = a.w.net.edge_b[a.route_pieces[0] as usize];
    assert_eq!(a.add_route(&ends(at_node(&a, st), [0.0, 0.0, 2100.0, 0.0, 1.0]), &[], 2, false), 0, "{}", a.issues());
    let e = a.route_pieces[0];
    assert_eq!(a.add_station_as(1, st, 1500.0, 0.0, 200, "S".into(), super::stations::TEMPLATE_SIDE, 2, 1500.0, 0.0), 0, "{}", a.issues());
    let st = a.last_stations()[0];
    assert!(a.w.net.anchor_of(st).is_some());
    let full = 100.0 + crate::track::lateral::ramp_lens([10.0, 0.0], f64::INFINITY, |_| false)[0].ceil();
    assert!(a.w.net.split_plan(e, full).is_err());
    lay_passing(&mut a, st);
    assert!(a.w.net.edge_len[e as usize] < full);
    assert_eq!(a.w.net.edge_tracks[e as usize], 4);
}

/// T-6571: two stations with platform ends 60 m apart bend only in the room between/outside platforms, never beside one.
#[test]
fn t6571_two_stations_close_together_bend_between_platforms() {
    // 1. Two stations on one piece (platform ends 60 m apart), meeting wider track at both ends: each end bends in
    //    its own room before its platform, with no whole-piece blend.
    let mut a = api_rich();
    assert_eq!(a.add_route(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 500.0, 0.0, 0.0], &[], 4, false), 0, "{}", a.issues());
    let n1 = a.w.net.edge_b[a.route_pieces[0] as usize];
    let (x1, y1) = (a.w.net.node_x[n1 as usize], a.w.net.node_y[n1 as usize]);
    a.set_route_join(&[x1, y1, f64::NAN, f64::NAN]);
    assert_eq!(a.add_route(&[1.0, n1 as f64, x1, y1, 0.0, 0.0, 0.0, x1 + 320.0, y1, 0.0], &[], 2, false), 0, "{}", a.issues());
    let mid_e = a.route_pieces[0];
    let n2 = a.w.net.edge_b[mid_e as usize];
    let (x2, y2) = (a.w.net.node_x[n2 as usize], a.w.net.node_y[n2 as usize]);
    assert_eq!(a.add_route(&[1.0, n2 as f64, x2, y2, 0.0, 0.0, 0.0, x2 + 500.0, y2, 0.0], &[], 4, false), 0, "{}", a.issues());
    let len = a.w.net.edge_len[mid_e as usize];
    let (s1, s2) = (80.0, len - 80.0);
    // Platforms [30, 130] and [len-130, len-30]: ends are len - 260 ~= 60 m apart.
    assert!((s2 - s1 - 100.0 - 60.0).abs() < 3.0, "platform gap ~= 60 m (len={len:.1})");
    let (ax, ay, _) = crate::track::geom::pos_at(a.w.net.edge_pieces(mid_e), s1);
    let (bx, by, _) = crate::track::geom::pos_at(a.w.net.edge_pieces(mid_e), s2);
    assert_eq!(a.add_station_as(3, mid_e, ax, ay, 100, "A".into(), super::stations::TEMPLATE_SIDE, 2, ax, ay), 0, "{}", a.issues());
    assert_eq!(a.add_station_as(3, mid_e, bx, by, 100, "B".into(), super::stations::TEMPLATE_SIDE, 2, bx, by), 0, "{}", a.issues());
    assert_eq!(a.add_track(&[mid_e], 1), 0, "{}", a.issues());
    let new_k = a.w.net.edge_recs[mid_e as usize].recs()[0].key;
    let own = a.w.net.edge_recs[mid_e as usize].slot_off_m(0).own_line_m();
    for (p_lo, p_hi) in [(s1 - 50.0, s1 + 50.0), (s2 - 50.0, s2 + 50.0)] {
        for i in 0..=10 {
            let s = p_lo + (p_hi - p_lo) * (i as f64 / 10.0);
            let laid = a.w.net.track_laid_at(mid_e, new_k, s).own_line_m();
            assert!((laid - own).abs() <= 1e-3, "bent beside platform at s={s:.1}: laid={laid:.3} own={own:.3}");
        }
    }

    // 2. Two passing-loop stations on single track with platform ends 60 m apart: both inner bends sit in the 60 m
    //    between them, neither beside a platform.
    let mut b = api_rich();
    assert_eq!(b.add_route(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 3000.0, 0.0, 0.0], &[], 1, false), 0, "{}", b.issues());
    let e0 = b.route_pieces[0];
    let (p1x, p1y, _) = crate::track::geom::pos_at(b.w.net.edge_pieces(e0), 1000.0);
    assert_eq!(b.add_station(2, e0, p1x, p1y, 100, "L1".into()), 0, "{}", b.issues());
    let (p2x, p2y) = (p1x + 160.0 * b.w.net.k_at(p1y), p1y);
    let e_right = (0..b.w.net.edge_count() as u32)
        .filter(|&e| b.w.net.edge_ok(e))
        .min_by(|&p, &q| b.w.net.project(p, p2x, p2y).1.total_cmp(&b.w.net.project(q, p2x, p2y).1))
        .unwrap();
    assert_eq!(b.add_station(2, e_right, p2x, p2y, 100, "L2".into()), 0, "{}", b.issues());
    for name in ["L1", "L2"] {
        let m = (0..b.w.net.node_count() as u32).find(|&n| b.w.net.node_ok(n) && b.w.net.station_name(n) == name).unwrap();
        let (e, mid) = b.w.net.anchor_of(m).unwrap();
        let recs = b.w.net.edge_recs[e as usize].recs();
        assert_eq!(recs.len(), 2, "{name} is a loop");
        let (k0, k1) = (recs[0].key, recs[1].key);
        for i in 0..=10 {
            let s = mid - 50.0 + 100.0 * (i as f64 / 10.0);
            let gap = (b.w.net.track_off_at(e, k0, s).own_line_m() - b.w.net.track_off_at(e, k1, s).own_line_m()).abs();
            assert!(gap >= 3.6, "{name} s={s:.1}: gap {gap:.3} m < 3.6 m");
        }
    }
}

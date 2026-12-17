//! T-4727 (notes/T-4727.md): a single drawn off one track of a double runs on that track's line, its centre line moved
//! off it by the track's offset (`TrackRec::off`), so a branch drawn straight along the track is straight.

use crate::track::wasm::test_util::lay_piece;
use super::*;
use crate::track::compile::TrackId;
use crate::track::wasm::test_util::{api_rich, at_node, dist_to, ends, free, node_near};

fn api() -> TrackApi {
    let mut a = api_rich();
    a.set_route_tangent(true);
    a
}
fn on_edge(a: &TrackApi, x: f64, y: f64) -> [f64; 5] {
    let e = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e) && a.w.net.project(e, x, y).1 < 1.0).unwrap();
    [2.0, e as f64, x, y, 0.0]
}
/// The single piece with an end nearest (x, y).
fn single_near(a: &TrackApi, x: f64, y: f64) -> u32 {
    let n = &a.w.net;
    let d = |e: u32| [n.edge_a[e as usize], n.edge_b[e as usize]].iter().map(|&k| (n.node_x[k as usize] - x).hypot(n.node_y[k as usize] - y)).fold(f64::INFINITY, f64::min);
    (0..n.edge_count() as u32).filter(|&e| n.edge_ok(e) && n.edge_tracks[e as usize] == 1).min_by(|&p, &q| d(p).total_cmp(&d(q))).unwrap()
}
fn track_of(a: &TrackApi, e: u32) -> TrackId {
    a.w.net.piece_tracks(e).next().unwrap()
}
/// Per track id, its stored offsets at its piece's a and b (`Network::track_end_offs`).
pub(super) fn stored_ends(net: &Network) -> Vec<[f32; 2]> {
    (0..net.track_id_count() as u32).map(|t| net.track_end_offs(TrackId(t)).map(|v| v as f32)).collect()
}
/// Piece `e` is straight, with no speed limit under its kind's top, and its track is drawn at `off` all along.
fn straight_at(a: &TrackApi, e: u32, off: f32, case: &str) {
    let net = &a.w.net;
    assert!(net.edge_pieces(e).iter().all(|p| p.k == 0.0), "{case}: straight");
    let cap = net.v_cap(e);
    assert!(net.edge_limits(e, cap).iter().all(|l| l.v >= cap - 1e-9), "{case}: no limit under the top speed");
    let t = track_of(a, e);
    assert_eq!(net.track(t).off, off, "{case}: its own offset");
    assert_eq!(stored_ends(net)[t.0 as usize], [off; 2], "{case}: drawn there at both ends, no ease");
}
/// Node `m`'s moves between piece `s` and the others, as (other piece's slot) for each, sorted and deduplicated.
fn slots_met(a: &TrackApi, m: u32, s: u32) -> Vec<(u32, usize)> {
    let net = &a.w.net;
    let nt = net.node_compiled(m);
    let at = |i: u8| {
        let tr = net.track(nt.ends[i as usize].track);
        (tr.piece, net.edge_recs[tr.piece as usize].slot_of(tr.key).unwrap() as usize)
    };
    let mut v: Vec<(u32, usize)> = nt.moves.iter().flat_map(|&(i, j)| [(at(i), at(j)), (at(j), at(i))]).filter(|(x, y)| x.0 == s && y.0 != s).map(|(_, y)| y).collect();
    v.sort();
    v.dedup();
    v
}

/// Her done check: a double east from (0, 0) to (1000, 0), a single on from its end joined to its north track, the
/// pointer on that track's line 30 m out: no circle, straight, no speed limit, drawn on the track; a second segment from
/// its end straight on, the same; the south track the same mirrored; drawn from open ground into the north track, the
/// same. The junction's single meets that one track alone. A save and load keep it; an undo gives back the bytes.
#[test]
fn t4727_a_single_off_one_track_of_a_double_runs_straight_on_its_line() {
    for (side, y) in [("north", 2.0), ("south", -2.0)] {
        let mut a = api();
        assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(1000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
        let j = node_near(&a, 1000.0, 0.0);
        let before = a.save();
        a.set_route_join(&[1000.0, y, f64::NAN, f64::NAN]);
        assert_eq!(a.add_route(&ends(at_node(&a, j), free(1030.0, y)), &[], 1, false), 0, "{side}: {}", a.issues());
        assert!(a.route_arc().is_empty(), "{side}: no circle: {:?}", a.route_arc());
        let s = single_near(&a, 1030.0, 0.0);
        let net = &a.w.net;
        assert_eq!(net.edge_a[s as usize], j, "{side}: from the double's end");
        let f = net.edge_b[s as usize];
        assert!((net.node_x[f as usize] - 1030.0).abs() < 1e-3 && net.node_y[f as usize].abs() < 1e-3, "{side}: its end node the track's offset off the click");
        assert_eq!(net.edge_recs[s as usize].recs()[0].off, Some((y * 100.0) as i16));
        straight_at(&a, s, y as f32, side);
        let met = slots_met(&a, j, s);
        let want = if y > 0.0 { 0 } else { 1 };
        assert!(!met.is_empty() && met.iter().all(|m| m.1 == want), "{side}: the single meets its own track alone: {met:?}");
        // a second segment straight on from its end
        a.set_route_join(&[f64::NAN; 4]);
        assert_eq!(a.add_route(&ends(at_node(&a, f), free(1100.0, y)), &[], 1, false), 0, "{side}: {}", a.issues());
        assert!(a.route_arc().is_empty(), "{side}: the second has no circle either");
        let s2 = single_near(&a, 1100.0, 0.0);
        straight_at(&a, s2, y as f32, &format!("{side}, second"));
        let bytes = a.save();
        let mut b = TrackApi::new(-73.985, 40.758, true);
        assert!(b.load(&bytes));
        assert_eq!(b.save(), bytes, "{side}: saved again the same");
        assert_eq!(b.w.net.edge_recs[s2 as usize].recs()[0].off, Some((y * 100.0) as i16), "{side}: loaded with its offset");
        assert_eq!((a.undo(), a.undo()), (0, 0), "{}", a.issues());
        assert_eq!(a.save(), before, "{side}: undone to the bytes");
        // drawn the other way: from open ground into the same track
        a.set_route_join(&[f64::NAN, f64::NAN, 1000.0, y]);
        a.set_route_tangent(false);
        assert_eq!(a.add_route(&ends(free(1300.0, y), at_node(&a, j)), &[], 1, false), 0, "{side}: {}", a.issues());
        let s = single_near(&a, 1300.0, 0.0);
        let net = &a.w.net;
        let start = net.edge_a[s as usize];
        assert!((net.node_x[start as usize] - 1300.0).abs() < 1e-3 && net.node_y[start as usize].abs() < 1e-3, "{side}: drawn in, its start off the click");
        straight_at(&a, s, -y as f32, &format!("{side}, drawn in"));
    }
}

#[test]
fn t6396_a_branch_with_ends_on_different_lines_leaves_its_track() {
    use crate::track::lateral::{smooth_unit, Shape};
    let check = |a: &TrackApi, from: u32, offset: f64| {
        let net = &a.w.net;
        let e = (0..net.edge_count() as u32).find(|&e| net.edge_ok(e) && net.edge_tracks[e as usize] == 1 && net.edge_a[e as usize] == from).unwrap();
        let rec = &net.edge_recs[e as usize].recs()[0];
        assert_eq!(rec.off, Some((offset * 100.0) as i16));
        let eases = net.edge_recs[e as usize].eases();
        assert_eq!(eases.len(), 1);
        assert_eq!(eases[0].shape, Shape::Smooth);
        let len = net.edge_len[e as usize];
        for i in 0..=(len / 5.0).ceil() as usize {
            let s = (i as f64 * 5.0).min(len);
            let drawn = net.track_off_at(e, rec.key, s);
            let want = offset * (1.0 - smooth_unit(s / len));
            assert!((drawn - want).abs() < 0.001, "at {s} m expected {want} m, got {drawn} m");
        }
        // The ease position rounds to 0.1 mm while the drawn rail ends at the unrounded length.
        let drawn = stored_ends(net)[track_of(a, e).0 as usize];
        for (actual, expected) in drawn.into_iter().zip([offset as f32, 0.0]) {
            assert!((actual - expected).abs() < 1e-6, "expected [{offset}, 0], got {drawn:?}");
        }
    };
    let mut a = api();
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(1000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    assert_eq!(a.add_route(&ends(free(2000.0, 100.0), free(3000.0, 100.0)), &[], 1, false), 0, "{}", a.issues());
    let (j, p) = (node_near(&a, 1000.0, 0.0), node_near(&a, 2000.0, 100.0));
    a.set_route_join(&[1000.0, 2.0, f64::NAN, f64::NAN]);
    assert_eq!(a.add_route(&ends(at_node(&a, j), free(1200.0, 2.0)), &[], 1, false), 0, "{}", a.issues());
    let s1 = single_near(&a, 1200.0, 0.0);
    let f = a.w.net.edge_b[s1 as usize];
    assert_eq!(a.w.net.edge_recs[s1 as usize].recs()[0].off, Some(200));
    a.set_route_join(&[f64::NAN; 4]);
    assert_eq!(a.add_route(&ends(at_node(&a, f), at_node(&a, p)), &[], 1, false), 0, "{}", a.issues());
    check(&a, f, 2.0);
    let drawn = stored_ends(&a.w.net);
    assert_eq!(drawn[track_of(&a, s1).0 as usize], [2.0, 2.0], "existing rail stays immutable at 2 m");

    let mut a = api();
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(1500.0, 0.0)), &[], 4, false), 0, "{}", a.issues());
    assert_eq!(a.add_route(&ends(free(2100.0, 0.0), free(4000.0, 0.0)), &[], 1, false), 0, "{}", a.issues());
    let (q, p) = (node_near(&a, 1500.0, 0.0), node_near(&a, 2100.0, 0.0));
    let quad = on_edge(&a, 750.0, 0.0)[1] as u32;
    let quad_ends = |net: &Network| net.piece_tracks(quad).map(|t| net.track_end_offs(t)).collect::<Vec<_>>();
    let before = quad_ends(&a.w.net);
    assert_eq!(before.len(), 4);
    a.set_route_join(&[1500.0, 6.0 * a.w.net.k_at(0.0), 2100.0, 0.0]);
    assert_eq!(a.add_route(&ends(at_node(&a, q), at_node(&a, p)), &[], 1, false), 0, "{}", a.issues());
    check(&a, q, 6.0);
    assert_eq!(quad_ends(&a.w.net), before, "all four existing rails stay put");
}

#[test]
fn t6397_a_squeezed_lead_in_keeps_its_track() {
    for pinned in [false, true] {
        let mut a = api();
        assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(1500.0, 0.0)), &[], 4, false), 0, "{}", a.issues());
        let q = node_near(&a, 1500.0, 0.0);
        let quad = on_edge(&a, 750.0, 0.0)[1] as u32;
        let mut existing = vec![quad];
        let (end, clicks, join): (_, &[f64], _) = if pinned {
            assert_eq!(a.add_route(&ends(free(2100.0, 0.0), free(4000.0, 0.0)), &[], 1, false), 0, "{}", a.issues());
            existing.push(on_edge(&a, 3000.0, 0.0)[1] as u32);
            (at_node(&a, node_near(&a, 2100.0, 0.0)), &[1800.0, 0.0, 0.0, 0.0], [2100.0, 0.0])
        } else {
            (free(2500.0, -14.0), &[], [f64::NAN; 2])
        };
        let old_ends = |net: &Network| existing.iter().flat_map(|&e| net.piece_tracks(e)).map(|t| net.track_end_offs(t)).collect::<Vec<_>>();
        let before = old_ends(&a.w.net);
        assert_eq!(before.len(), 4 + usize::from(pinned));
        a.set_design_speed(20.0);
        a.set_route_join(&[1500.0, 6.0 * a.w.net.k_at(0.0), join[0], join[1]]);
        assert_eq!(a.add_route(&ends(at_node(&a, q), end), clicks, 1, false), 0, "{}", a.issues());
        let net = &a.w.net;
        let last = *a.route_pieces.last().unwrap();
        let total_len: f64 = a.route_pieces.iter().map(|&e| net.edge_len[e as usize]).sum();
        let mut s0 = 0.0;
        for &e in &a.route_pieces {
            let rec = &net.edge_recs[e as usize].recs()[0];
            assert_eq!(rec.off, Some(600), "piece {e}, pinned {pinned}");
            let len = net.edge_len[e as usize];
            for i in 0..=(len / 5.0).ceil() as usize {
                let s = (i as f64 * 5.0).min(len);
                let drawn = net.track_off_at(e, rec.key, s);
                let want = if pinned { 6.0 * (1.0 - crate::track::lateral::smooth_unit((s0 + s) / total_len)) } else { 6.0 };
                assert!((drawn - want).abs() < 0.001, "piece {e} at {s} m expected {want} m, got {drawn} m");
            }
            s0 += len;
        }
        if pinned {
            let first_e = a.route_pieces[0];
            assert!((stored_ends(net)[track_of(&a, first_e).0 as usize][0] - 6.0).abs() < 1e-6);
            assert!(stored_ends(net)[track_of(&a, last).0 as usize][1].abs() < 1e-6);
        } else {
            let key = net.edge_recs[last as usize].recs()[0].key;
            let (x, y, _) = net.track_pos_at(last, key, net.edge_len[last as usize]);
            assert!((x - 2500.0).hypot(y + 14.0) / net.k_at(-14.0) <= 0.015, "{x}, {y}");
        }
        assert_eq!(old_ends(net), before);
    }
}

/// A branch at an angle off the north track: its circle is the one tangent to that track at the junction.
#[test]
fn t4727_the_circle_is_tangent_to_the_track() {
    let mut a = api();
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(2000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    a.set_route_join(&[1000.0, 2.0, f64::NAN, f64::NAN]);
    assert_eq!(a.add_route(&ends(on_edge(&a, 1000.0, 0.0), free(1300.0, 100.0)), &[], 1, false), 0, "{}", a.issues());
    let c = a.route_arc();
    assert_eq!(c.len(), 3, "{c:?}");
    // centre north of the junction's point on the track, the circle through it
    assert!((c[0] - 1000.0).abs() < 1e-6, "{c:?}");
    assert!(((c[1] - 2.0) - c[2]).abs() < 1e-6, "tangent to y = 2 at x 1000: {c:?}");
    let s = single_near(&a, 1300.0, 100.0);
    assert_eq!(a.w.net.edge_recs[s as usize].recs()[0].off, Some(200));
    let f = a.w.net.edge_b[s as usize];
    let (fx, fy) = (a.w.net.node_x[f as usize], a.w.net.node_y[f as usize]);
    assert!(((fx - 1300.0).hypot(fy - 100.0) - 2.0).abs() < 2e-3, "its end node 2 m off the click: {fx} {fy}");
}

/// Zoomed out (no join point named) a single on from a double's end along its north track's line joins that track, the
/// one its offset is on (Gemini's review: the join was read on the moved centre line). Ending at a node with no track,
/// which stays where it is, it keeps its centre line.
#[test]
fn t4727_no_join_point_and_a_bare_node() {
    let mut a = api();
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(1000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    let j = node_near(&a, 1000.0, 0.0);
    a.set_route_join(&[f64::NAN; 4]);
    assert_eq!(a.add_route(&ends(at_node(&a, j), free(1030.0, 2.0)), &[], 1, false), 0, "{}", a.issues());
    let s = single_near(&a, 1030.0, 0.0);
    assert_eq!(a.w.net.edge_recs[s as usize].recs()[0].off, Some(200));
    assert_eq!(a.w.net.end_join(s << 1), Join::Link, "linked to the north track, left looking out");
    assert_eq!(a.w.net.linked_ends(s << 1, 0)[0].1, 0, "linked to slot 0");
    // a bare node: the route ends on it, unshifted
    let bare = a.w.net.alloc_node();
    a.w.apply(Op::Node { id: bare, data: Some(NodeData { x: 2000.0, y: 300.0, level: Lv::of(0), flying: false }) }).unwrap();
    let f = a.w.net.edge_b[s as usize];
    assert_eq!(a.add_route(&ends(at_node(&a, f), at_node(&a, bare)), &[], 1, false), 0, "{}", a.issues());
    let net = &a.w.net;
    let s2 = (0..net.edge_count() as u32).find(|&e| net.edge_ok(e) && net.edge_tracks[e as usize] == 1 && (net.edge_a[e as usize] == bare || net.edge_b[e as usize] == bare)).unwrap();
    assert_eq!(net.edge_recs[s2 as usize].recs()[0].off, Some(200), "starts on the 2 m rail and blends to 0 at the bare node");
    let drawn = stored_ends(net)[track_of(&a, s2).0 as usize];
    assert!((drawn[0] - 2.0).abs() < 1e-6 && drawn[1].abs() < 1e-6, "expected [2, 0], got {drawn:?}");
}

/// T-4865: a quad or double drawn with 6 m track spacing stores each track's offset (`TrackRec::off`),
/// round-trips through save/load, preserves its spacing on Add a track, and eases smoothly into a 4 m quad.
#[test]
fn t4865_track_spacing() {
    let mut a = api();
    a.set_track_spacing(6.0);
    assert_eq!(a.route_pitch(), 6.0);
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(1000.0, 0.0)), &[], 4, false), 0, "{}", a.issues());
    let q6 = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e)).unwrap();
    let offs: Vec<Option<i16>> = a.w.net.edge_recs[q6 as usize].recs().iter().map(|r| r.off).collect();
    assert_eq!(offs, vec![Some(900), Some(300), Some(-300), Some(-900)], "6 m quad offsets in cm");
    // save / load round-trip
    let bytes = a.save();
    let mut b = TrackApi::new(-73.985, 40.758, true);
    assert!(b.load(&bytes));
    assert_eq!(b.save(), bytes, "6 m quad saved again the same");
    let offs_b: Vec<Option<i16>> = b.w.net.edge_recs[q6 as usize].recs().iter().map(|r| r.off).collect();
    assert_eq!(offs_b, offs, "loaded with 6 m offsets");
    // 4 m quad continuing from the 6 m quad's end: existing 6 m quad stays fixed and newly placed 4 m quad tapers to meet it (T-5343)
    let j = node_near(&a, 1000.0, 0.0);
    a.set_track_spacing(4.0);
    assert_eq!(a.add_route(&ends(at_node(&a, j), free(2000.0, 0.0)), &[], 4, false), 0, "{}", a.issues());
    let q4 = a.route_pieces[0];
    let drawn = stored_ends(&a.w.net);
    let mut q6_end: Vec<f32> = a.w.net.piece_tracks(q6).map(|t| drawn[t.0 as usize][1]).collect();
    q6_end.sort_by(|x, y| y.total_cmp(x));
    assert_eq!(q6_end, vec![9.0, 3.0, -3.0, -9.0], "existing 6 m quad stays fixed");
    let mut q4_start: Vec<f32> = a.w.net.piece_tracks(q4).map(|t| drawn[t.0 as usize][0]).collect();
    q4_start.sort_by(|x, y| y.total_cmp(x));
    assert_eq!(q4_start, vec![9.0, 3.0, -3.0, -9.0], "newly placed 4 m quad tapers at start to meet 6 m quad");
    let mut q4_end: Vec<f32> = a.w.net.piece_tracks(q4).map(|t| drawn[t.0 as usize][1]).collect();
    q4_end.sort_by(|x, y| y.total_cmp(x));
    assert_eq!(q4_end, vec![6.0, 2.0, -2.0, -6.0], "newly placed 4 m quad returns to 4 m spacing");
    // 6 m double + Add a track preserves 6 m spacing
    a.set_track_spacing(6.0);
    assert_eq!(a.add_route(&ends(free(0.0, 200.0), free(1000.0, 200.0)), &[], 2, false), 0, "{}", a.issues());
    let d6 = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e) && a.w.net.edge_tracks[e as usize] == 2).unwrap();
    let offs_d: Vec<Option<i16>> = a.w.net.edge_recs[d6 as usize].recs().iter().map(|r| r.off).collect();
    assert_eq!(offs_d, vec![Some(300), Some(-300)], "6 m double offsets");
    assert_eq!(a.add_track(&[d6], 0), 0, "{}", a.issues());
    let offs_3: Vec<Option<i16>> = a.w.net.edge_recs[d6 as usize].recs().iter().map(|r| r.off).collect();
    assert_eq!(offs_3, vec![Some(900), Some(300), Some(-300)], "Add a track keeps 6 m spacing without shifting existing tracks");
    // Station passing loop on a shifted single (T-4727, off = +200): the single stays at +2 m and the loop's new track
    // goes beside it (R3)
    let mut b = api();
    assert_eq!(b.add_route(&ends(free(0.0, 0.0), free(1000.0, 0.0)), &[], 2, false), 0, "{}", b.issues());
    let jb = node_near(&b, 1000.0, 0.0);
    b.set_route_join(&[1000.0, 2.0, f64::NAN, f64::NAN]);
    assert_eq!(b.add_route(&ends(at_node(&b, jb), free(1800.0, 2.0)), &[], 1, false), 0, "{}", b.issues());
    let s = single_near(&b, 1800.0, 0.0);
    assert_eq!(b.w.net.edge_recs[s as usize].recs()[0].off, Some(200));
    assert_eq!(b.set_edge_oneway(s, 3), 0, "{}", b.issues());
    assert_eq!(b.add_station(2, s, 1400.0, 0.0, 120, "Loop".into()), 0, "{}", b.issues());
    let lp = (0..b.w.net.edge_count() as u32).find(|&e| b.w.net.edge_ok(e) && b.w.net.edge_tracks[e as usize] == 2 && b.w.net.project(e, 1400.0, 0.0).1 < 1.0).unwrap();
    let lp_offs: Vec<Option<i16>> = b.w.net.edge_recs[lp as usize].recs().iter().map(|r| r.off).collect();
    assert_eq!(lp_offs, vec![Some(600), Some(200)], "station loop on shifted single keeps its rail");
}

/// T-5091: extending any adjacent k tracks from a wider bundle (including even from odd and odd from even) lays them
/// straight on those tracks' own line with no ghost offset or taper, saves/reloads cleanly (including a 0 cm shifted
/// track), and continues straight on subsequent segments.
#[test]
fn t5091_extend_adjacent_tracks_from_wider_bundle() {
    // 1. Even from odd: 2 tracks from a 5-track end (+8, +4, 0, -4, -8)
    for (aim, want_cm, label) in [
        (6.0, vec![Some(800), Some(400)], "5->2 outer north"),
        (2.0, vec![Some(400), Some(0)], "5->2 inner north (includes 0 cm)"),
        (-2.0, vec![Some(0), Some(-400)], "5->2 inner south (includes 0 cm)"),
        (-6.0, vec![Some(-400), Some(-800)], "5->2 outer south"),
    ] {
        let mut a = api();
        assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(1000.0, 0.0)), &[], 5, false), 0, "{label}: {}", a.issues());
        let j = node_near(&a, 1000.0, 0.0);
        let mid = (want_cm[0].unwrap() + want_cm[1].unwrap()) as f64 / 200.0;
        a.set_route_join(&[1000.0, aim, f64::NAN, f64::NAN]);
        // preview ghost must sit on `mid` all along (no offset/taper)
        let pv = a.preview_route(&ends(at_node(&a, j), free(1200.0, mid)), &[], 2, false);
        assert!(pv[0] == 1.0, "{label}: preview ok");
        let n_verts = pv[3] as usize;
        let pts = &pv[5 + 4 * n_verts..];
        assert!(pts.len() >= 6, "{label}: preview has points");
        for pt in pts.chunks_exact(3) {
            assert!((pt[1] - mid).abs() < 1e-3, "{label}: ghost y={} expected {mid}", pt[1]);
        }
        // build it
        a.set_route_join(&[1000.0, aim, f64::NAN, f64::NAN]);
        assert_eq!(a.add_route(&ends(at_node(&a, j), free(1200.0, mid)), &[], 2, false), 0, "{label}: {}", a.issues());
        assert!(a.route_arc().is_empty(), "{label}: straight, no arc");
        let d = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e) && a.w.net.edge_tracks[e as usize] == 2).unwrap();
        let offs: Vec<Option<i16>> = a.w.net.edge_recs[d as usize].recs().iter().map(|r| r.off).collect();
        assert_eq!(offs, want_cm, "{label}: stored offsets");
        let drawn = stored_ends(&a.w.net);
        let mut got_drawn: Vec<[f32; 2]> = a.w.net.piece_tracks(d).map(|t| drawn[t.0 as usize]).collect();
        got_drawn.sort_by(|x, y| y[0].total_cmp(&x[0]));
        let want_f: Vec<[f32; 2]> = want_cm.iter().map(|c| [c.unwrap() as f32 / 100.0; 2]).collect();
        assert_eq!(got_drawn, want_f, "{label}: drawn straight with no taper");
        // save/load round-trip (especially important for Some(0)!)
        let bytes = a.save();
        let mut b = TrackApi::new(-73.985, 40.758, true);
        assert!(b.load(&bytes), "{label}: load");
        assert_eq!(b.save(), bytes, "{label}: save round-trip identical");
        let offs_b: Vec<Option<i16>> = b.w.net.edge_recs[d as usize].recs().iter().map(|r| r.off).collect();
        assert_eq!(offs_b, want_cm, "{label}: loaded offsets");
        // continue a 2nd segment straight from the shifted double
        let f = a.w.net.edge_b[d as usize];
        a.set_route_join(&[f64::NAN; 4]);
        assert_eq!(a.add_route(&ends(at_node(&a, f), free(1400.0, mid)), &[], 2, false), 0, "{label} cont: {}", a.issues());
        assert!(a.route_arc().is_empty(), "{label} cont: straight");
        let d2 = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e) && e != d && a.w.net.edge_tracks[e as usize] == 2).unwrap();
        let offs2: Vec<Option<i16>> = a.w.net.edge_recs[d2 as usize].recs().iter().map(|r| r.off).collect();
        assert_eq!(offs2, want_cm, "{label} cont: keeps offsets");
    }

    // 2. Any adjacent 2 or 3 tracks from a 6-track end (+10, +6, +2, -2, -6, -10)
    for (k, aim, want_f) in [
        (2u8, 8.0, vec![10.0f32, 6.0]),
        (2, 4.0, vec![6.0, 2.0]),
        (2, 0.0, vec![2.0, -2.0]),
        (2, -4.0, vec![-2.0, -6.0]),
        (2, -8.0, vec![-6.0, -10.0]),
        (3, 6.0, vec![10.0, 6.0, 2.0]),
        (3, 2.0, vec![6.0, 2.0, -2.0]),
        (3, -2.0, vec![2.0, -2.0, -6.0]),
        (3, -6.0, vec![-2.0, -6.0, -10.0]),
    ] {
        let mut a = api();
        assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(1000.0, 0.0)), &[], 6, false), 0, "6->{k}@{aim}: {}", a.issues());
        let j = node_near(&a, 1000.0, 0.0);
        let mid = (want_f[0] + want_f[want_f.len() - 1]) as f64 / 2.0;
        a.set_route_join(&[1000.0, aim, f64::NAN, f64::NAN]);
        assert_eq!(a.add_route(&ends(at_node(&a, j), free(1200.0, mid)), &[], k, false), 0, "6->{k}@{aim}: {}", a.issues());
        assert!(a.route_arc().is_empty(), "6->{k}@{aim}: straight");
        let e = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e) && a.w.net.edge_tracks[e as usize] == k).unwrap();
        let drawn = stored_ends(&a.w.net);
        let mut got: Vec<[f32; 2]> = a.w.net.piece_tracks(e).map(|t| drawn[t.0 as usize]).collect();
        got.sort_by(|x, y| y[0].total_cmp(&x[0]));
        let want: Vec<[f32; 2]> = want_f.iter().map(|&v| [v; 2]).collect();
        assert_eq!(got, want, "6->{k}@{aim}: drawn straight on picked tracks");
    }
}

/// T-5117, T-5229: Add a track on a shifted bundle (T-5091) or shifted single (T-4727) keeps existing tracks at their
/// exact offsets (standing invariant: adding a track never shifts placed tracks), places the new track one pitch
/// outside, keeps `Some(0)` where a shifted track sits on the centre line, and round-trips through save/load.
#[test]
fn t5117_add_track_preserves_shifted_bundle_offset() {
    // 1. 5->2 outer north (+800, +400) -> 3 tracks on left (+1200, +800, +400)
    let mut a = api();
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(1000.0, 0.0)), &[], 5, false), 0, "{}", a.issues());
    let j = node_near(&a, 1000.0, 0.0);
    a.set_route_join(&[1000.0, 6.0, f64::NAN, f64::NAN]);
    assert_eq!(a.add_route(&ends(at_node(&a, j), free(1200.0, 6.0)), &[], 2, false), 0, "{}", a.issues());
    let d = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e) && a.w.net.edge_tracks[e as usize] == 2).unwrap();
    assert_eq!(a.w.net.edge_recs[d as usize].recs().iter().map(|r| r.off).collect::<Vec<_>>(), vec![Some(800), Some(400)]);
    assert_eq!(a.add_track(&[d], 0), 0, "{}", a.issue_kinds());
    let want3 = vec![Some(1200), Some(800), Some(400)];
    assert_eq!(a.w.net.edge_recs[d as usize].recs().iter().map(|r| r.off).collect::<Vec<_>>(), want3);
    let bytes = a.save();
    let mut b = TrackApi::new(-73.985, 40.758, true);
    assert!(b.load(&bytes));
    assert_eq!(b.save(), bytes, "5->2+1 save round-trip");
    assert_eq!(b.w.net.edge_recs[d as usize].recs().iter().map(|r| r.off).collect::<Vec<_>>(), want3);

    // 2. 5->2 inner north (+400, 0) -> +1 left (+800, +400, 0) -> +1 left (+1200, +800, +400, 0)
    let mut a = api();
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(1000.0, 0.0)), &[], 5, false), 0, "{}", a.issues());
    let j = node_near(&a, 1000.0, 0.0);
    a.set_route_join(&[1000.0, 2.0, f64::NAN, f64::NAN]);
    assert_eq!(a.add_route(&ends(at_node(&a, j), free(1200.0, 2.0)), &[], 2, false), 0, "{}", a.issues());
    let d = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e) && a.w.net.edge_tracks[e as usize] == 2).unwrap();
    assert_eq!(a.add_track(&[d], 0), 0, "{}", a.issue_kinds());
    assert_eq!(a.w.net.edge_recs[d as usize].recs().iter().map(|r| r.off).collect::<Vec<_>>(), vec![Some(800), Some(400), Some(0)]);
    assert_eq!(a.add_track(&[d], 0), 0, "{}", a.issue_kinds());
    let want4 = vec![Some(1200), Some(800), Some(400), Some(0)];
    assert_eq!(a.w.net.edge_recs[d as usize].recs().iter().map(|r| r.off).collect::<Vec<_>>(), want4);
    let bytes = a.save();
    let mut b = TrackApi::new(-73.985, 40.758, true);
    assert!(b.load(&bytes));
    assert_eq!(b.save(), bytes, "5->2+2 (with Some(0)) save round-trip");
    assert_eq!(b.w.net.edge_recs[d as usize].recs().iter().map(|r| r.off).collect::<Vec<_>>(), want4);

    // 3. T-4727 shifted single (+200) -> +1 left (+600, +200)
    let mut a = api();
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(1000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    let j = node_near(&a, 1000.0, 0.0);
    a.set_route_join(&[1000.0, 2.0, f64::NAN, f64::NAN]);
    assert_eq!(a.add_route(&ends(at_node(&a, j), free(1200.0, 2.0)), &[], 1, false), 0, "{}", a.issues());
    let s = single_near(&a, 1200.0, 0.0);
    assert_eq!(a.w.net.edge_recs[s as usize].recs()[0].off, Some(200));
    assert_eq!(a.add_track(&[s], 0), 0, "{}", a.issue_kinds());
    let want2 = vec![Some(600), Some(200)];
    assert_eq!(a.w.net.edge_recs[s as usize].recs().iter().map(|r| r.off).collect::<Vec<_>>(), want2);
    let bytes = a.save();
    let mut b = TrackApi::new(-73.985, 40.758, true);
    assert!(b.load(&bytes));
    assert_eq!(b.save(), bytes, "shifted single +1 save round-trip");
    assert_eq!(b.w.net.edge_recs[s as usize].recs().iter().map(|r| r.off).collect::<Vec<_>>(), want2);
}

/// T-5128: extending a double off a quad side or from a shifted double produces clean geometry without O(world) preview
/// work or refused-preview double sketches.
#[test]
fn t5128_quad_side_and_shifted_double_preview() {
    let mut a = api();
    a.set_route_ramp(true);
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(1000.0, 0.0)), &[], 4, true), 0, "quad: {}", a.issues());
    let q = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e)).unwrap();
    assert_eq!(a.set_tracks_way(&[q, q], &[1, 2], &[1, 2]), 0, "{}", a.issues());
    let q_end = node_near(&a, 1000.0, 0.0);

    // 1. Previewing adjacent double off quad side (valid and refused tight curve) stays aligned at y = +4 m
    a.set_route_join(&[1000.0, 4.0, f64::NAN, f64::NAN]);
    let pv = a.preview_route(&ends(at_node(&a, q_end), free(1300.0, 4.0)), &[], 2, true);
    assert_eq!(pv[0], 1.0, "straight quad-side preview: {}", a.issue_kinds());
    let nv = pv[3] as usize;
    let p0 = 5 + 4 * nv;
    assert!((pv[p0 + 1] - 4.0).abs() < 0.05 && (pv[pv.len() - 2] - 4.0).abs() < 0.05, "ghost on y=+4: {:?}", &pv[p0..]);

    // Refused tight curve still returns a valid preview polyline starting on y = +4
    a.set_route_join(&[1000.0, 4.0, f64::NAN, f64::NAN]);
    let ref_pv = a.preview_route(&ends(at_node(&a, q_end), free(1005.0, 14.0)), &[], 2, true);
    assert_eq!(ref_pv[0], 0.0, "tight curve refused");
    assert!(ref_pv.len() > 5, "refused preview still draws ghost");
    let rnv = ref_pv[3] as usize;
    let rp0 = 5 + 4 * rnv;
    assert!((ref_pv[rp0 + 1] - 4.0).abs() < 0.1, "refused ghost starts on y=+4: {:?}", &ref_pv[rp0..rp0 + 3]);

    // 2. Build a shifted double
    a.set_route_join(&[1000.0, 4.0, f64::NAN, f64::NAN]);
    assert_eq!(a.add_route(&ends(at_node(&a, q_end), free(1400.0, 4.0)), &[], 2, true), 0, "shift: {}", a.issues());

    // 3. Extending from the shifted double across angles and distances produces clean geometry
    let shift_end = node_near(&a, 1400.0, 0.0);
    for &dist in &[80.0, 150.0, 300.0, 600.0] {
        for deg in (-150i32..=150).step_by(30) {
            let rad = (deg as f64).to_radians();
            let (tx, ty) = (1400.0 + dist * rad.cos(), 4.0 + dist * rad.sin());
            a.set_route_join(&[1400.0, 4.0, f64::NAN, f64::NAN]);
            let pv = a.preview_route(&ends(at_node(&a, shift_end), free(tx, ty)), &[], 2, true);
            if pv.len() > 5 {
                let nv = pv[3] as usize;
                let p0 = 5 + 4 * nv;
                assert!((pv[p0] - 1400.0).hypot(pv[p0 + 1] - 4.0) < 0.2, "d={dist} deg={deg} start at (1400,4)");
                let mut max_r = 0.0f64;
                for k in (p0..pv.len()).step_by(3) {
                    max_r = max_r.max((pv[k] - 1400.0).hypot(pv[k + 1] - 4.0));
                }
                if deg.abs() < 120 {
                    assert!(max_r <= dist * 4.0, "d={dist} deg={deg} wild max_r={max_r}");
                }
            }
        }
    }
}

/// T-5006: removing one track of a double keeps the remaining single track on its slot's offset (no ease back to the
/// centre line), for default and custom spacing, saves/loads cleanly, and restores on undo; leaving the centre track
/// of a 3-track piece clears `off` to `None`.
#[test]
fn t5006_deleting_one_track_of_a_double_keeps_the_other_in_place() {
    for right_hand in [true, false] {
        for (gone, want_cm) in [(0u8, -200i16), (1, 200)] {
            let mut a = TrackApi::new(-73.985, 40.758, right_hand);
            a.set_cash(1e9);
            assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(1000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
            let j = node_near(&a, 1000.0, 0.0);
            assert_eq!(a.add_route(&ends(at_node(&a, j), free(2000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
            let e = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e) && a.w.net.edge_a[e as usize] == j).unwrap();
            let before = a.save();
            assert_eq!(a.delete_tracks(&[e], &[gone]), 0, "rh={right_hand} gone={gone}: {}", a.issues());
            assert_eq!(a.w.net.edge_recs[e as usize].recs()[0].off, Some(want_cm));
            straight_at(&a, e, want_cm as f32 / 100.0, &format!("rh={right_hand} gone={gone}"));
            let bytes = a.save();
            let mut b = TrackApi::new(-73.985, 40.758, right_hand);
            assert!(b.load(&bytes));
            assert_eq!(b.save(), bytes);
            assert_eq!(b.w.net.edge_recs[e as usize].recs()[0].off, Some(want_cm));
            assert_eq!(a.undo(), 0, "{}", a.issues());
            assert_eq!(a.save(), before);
        }
    }
    // Custom 6 m spacing: remaining track keeps +-3 m offset
    let mut a = api();
    a.set_track_spacing(6.0);
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(1000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    let j = node_near(&a, 1000.0, 0.0);
    assert_eq!(a.add_route(&ends(at_node(&a, j), free(2000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    let e = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e) && a.w.net.edge_a[e as usize] == j).unwrap();
    assert_eq!(a.delete_tracks(&[e], &[0]), 0, "{}", a.issues());
    assert_eq!(a.w.net.edge_recs[e as usize].recs()[0].off, Some(-300));
    straight_at(&a, e, -3.0, "6m double keep slot 1");
    // 3-track piece losing both outer tracks keeps the middle track on the centre line (off = None)
    let mut c = api();
    assert_eq!(c.add_route(&ends(free(0.0, 0.0), free(1000.0, 0.0)), &[], 3, false), 0, "{}", c.issues());
    let e3 = (0..c.w.net.edge_count() as u32).find(|&e| c.w.net.edge_ok(e)).unwrap();
    assert_eq!(c.delete_tracks(&[e3, e3], &[0, 2]), 0, "{}", c.issues());
    assert_eq!(c.w.net.edge_recs[e3 as usize].recs()[0].off, None);
    straight_at(&c, e3, 0.0, "3-track keep centre");
}

/// T-5147 / T-5171: every route preview comes directly from the trial network via `preview_route_pieces` (no
/// `joinedGhost` / `route_join_out` double-offsetting): shifted extensions, unshifted singles easing from a double's
/// track to a bare centreline node, 4-track outer extensions, crossovers, double-meeting-single tapers, and custom
/// spacing doubles all match built track and preserve `route_ways()` for one-way chevrons.
#[test]
fn t5147_t5171_unified_preview_matches_built_track() {
    let mut a = api();
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(1000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    let j = node_near(&a, 1000.0, 0.0);
    let k = a.w.net.k_at(0.0);
    for (side, y_m) in [("north", 2.0), ("south", -2.0)] {
        let y = y_m * k;
        a.set_route_join(&[1000.0, y, f64::NAN, f64::NAN]);
        let pv = a.preview_route(&ends(at_node(&a, j), free(1200.0, y)), &[], 1, false);
        assert_eq!(pv[0], 1.0, "{side}: preview ok");
        let p0 = 5 + 4 * pv[3] as usize;
        assert!((pv[p0] - 1000.0).abs() < 0.2 && (pv[p0 + 1] - y).abs() < 0.2, "{side}: ghost starts on outer track, got ({}, {}) want (1000, {y})", pv[p0], pv[p0 + 1]);
        let ways = a.route_ways();
        assert!(!ways.is_empty() && ways[0] != 0, "{side}: one-way chevron way preserved: {ways:?}");
        // drawn the other way: open ground into outer track
        a.set_route_join(&[f64::NAN, f64::NAN, 1000.0, y]);
        let pv_in = a.preview_route(&ends(free(1200.0, y), at_node(&a, j)), &[], 1, false);
        assert_eq!(pv_in[0], 1.0, "{side} in: preview ok");
        let n = pv_in.len();
        assert!((pv_in[n - 3] - 1000.0).abs() < 0.2 && (pv_in[n - 2] - y).abs() < 0.2, "{side} in: ghost ends on outer track");
    }
    // 2-track station placed on open ground: extending a single track starts on outer track
    let mut st = api();
    assert_eq!(st.add_free_station(&ends(free(0.0, 0.0), free(220.0, 0.0)), 2, 200, "Free".into()), 0, "{}", st.issues());
    let sj = node_near(&st, 220.0, 0.0);
    let sk = st.w.net.k_at(0.0);
    let sj_edge = st.w.net.node_ports[sj as usize].ends()[0] >> 1;
    let north_m = st.w.net.slot_offs_at(sj_edge, st.w.net.edge_len[sj_edge as usize]).into_iter().map(f64::abs).fold(0.0, f64::max);
    st.set_route_join(&[220.0, north_m * sk, f64::NAN, f64::NAN]);
    let pv_st = st.preview_route(&ends(at_node(&st, sj), free(420.0, north_m * sk)), &[], 1, false);
    assert_eq!(pv_st[0], 1.0, "station preview ok: {}", st.issues());
    let p0 = 5 + 4 * pv_st[3] as usize;
    assert!((pv_st[p0 + 1] - north_m * sk).abs() < 0.2, "station ghost starts on outer track: {} vs {}", pv_st[p0 + 1], north_m * sk);
    // Unshifted single (ends on different lines: double north track to bare node on centre line) eases directly in preview
    let bare = a.w.net.alloc_node();
    a.w.apply(Op::Node { id: bare, data: Some(NodeData { x: 1400.0, y: 0.0, level: Lv::of(0), flying: false }) }).unwrap();
    a.set_route_join(&[1000.0, 2.0 * k, f64::NAN, f64::NAN]);
    let pv_un = a.preview_route(&ends(at_node(&a, j), at_node(&a, bare)), &[], 1, false);
    assert_eq!(pv_un[0], 1.0, "unshifted preview ok");
    let up0 = 5 + 4 * pv_un[3] as usize;
    assert!((pv_un[up0 + 1] - 2.0 * k).abs() < 0.05, "unshifted preview starts on north rail: {}", pv_un[up0 + 1]);
    assert!(pv_un[pv_un.len() - 2].abs() < 0.05, "unshifted preview eases onto bare centreline node: {}", pv_un[pv_un.len() - 2]);
    // 4-track piece outer track extension starts on +6 m rail
    let mut q = api();
    assert_eq!(q.add_route(&ends(free(0.0, 0.0), free(1000.0, 0.0)), &[], 4, false), 0, "{}", q.issues());
    let qj = node_near(&q, 1000.0, 0.0);
    let qk = q.w.net.k_at(0.0);
    q.set_route_join(&[1000.0, 6.0 * qk, f64::NAN, f64::NAN]);
    let pv_q = q.preview_route(&ends(at_node(&q, qj), free(1200.0, 6.0 * qk)), &[], 1, false);
    assert_eq!(pv_q[0], 1.0, "4-track outer extension preview ok");
    let qp0 = 5 + 4 * pv_q[3] as usize;
    assert!((pv_q[qp0 + 1] - 6.0 * qk).abs() < 0.2, "4-track outer ghost starts on track 0: {}", pv_q[qp0 + 1]);
    // Crossover preview immediately after a shifted preview matches slot 0 -> slot 1 cleanly without stale shift or hold warp
    let qe = (0..q.w.net.edge_count() as u32).find(|&e| q.w.net.edge_ok(e)).unwrap();
    q.set_route_join(&[300.0, 6.0 * qk, 500.0, 2.0 * qk]);
    let pv_xo = q.preview_route(&ends([2.0, qe as f64, 300.0, 0.0, 0.0], [2.0, qe as f64, 500.0, 0.0, 0.0]), &[], 1, false);
    assert_eq!(pv_xo[0], 1.0, "crossover preview ok");
    let xp0 = 5 + 4 * pv_xo[3] as usize;
    assert!((pv_xo[xp0 + 1] - 6.0 * qk).abs() < 0.2, "crossover starts on slot 0: {}", pv_xo[xp0 + 1]);
    assert!((pv_xo[pv_xo.len() - 2] - 2.0 * qk).abs() < 0.2, "crossover ends on slot 1: {}", pv_xo[pv_xo.len() - 2]);
    // Double meeting single tapers lanes in preview directly (replacing `onlySingle`)
    let mut dm = api();
    assert_eq!(dm.add_route(&ends(free(0.0, 0.0), free(500.0, 0.0)), &[], 1, false), 0, "{}", dm.issues());
    let sn = node_near(&dm, 500.0, 0.0);
    let pv_dm = dm.preview_route(&ends(at_node(&dm, sn), free(1000.0, 0.0)), &[], 2, false);
    assert_eq!(pv_dm[0], 1.0, "double-from-single preview ok");
    let dm_lanes = dm.preview_render_lanes();
    assert!(dm_lanes[0] < 64 && *dm_lanes.last().unwrap() == 255, "double-from-single tapers lane from near 0 to 255: {dm_lanes:?}");
    // Custom-spacing double (6 m) emits 2 individual track polylines at +-3 m with preview_member() == true
    let mut ws = api();
    ws.set_track_spacing(6.0);
    let pv_ws = ws.preview_route(&ends(free(0.0, 0.0), free(500.0, 0.0)), &[], 2, false);
    assert_eq!(pv_ws[0], 1.0, "6 m double preview ok");
    assert!(ws.preview_member(), "wide double sets F_MEMBER");
    let ws_sp = ws.preview_render_speeds();
    assert_eq!(ws_sp.iter().filter(|&&s| s < 0.0).count(), 1, "6 m double emits 2 track polylines");
    let wsp0 = 5 + 4 * pv_ws[3] as usize;
    let wsk = ws.w.net.k_at(0.0);
    assert!((pv_ws[wsp0 + 1].abs() - 3.0 * wsk).abs() < 0.05, "wide double track at +-3 m: {}", pv_ws[wsp0 + 1] / wsk);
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
        let check = |net: &Network| {
            let mut prev = 2.0;
            for i in 0..=(len / 5.0).ceil() as usize {
                let s = (i as f64 * 5.0).min(len);
                let off = net.track_pos_at(e, key, s).1 / k;
                assert!(off >= 1.999 && off <= target + 0.001 && off >= prev - 1e-9, "target {target}, s={s}, {prev} -> {off}");
                prev = off;
            }
            assert!((prev - target).abs() < 0.001);
            if target == 6.0 {
                assert_eq!(net.edge_recs[e as usize].eases().len(), 1);
            }
        };
        check(&a.w.net);
        if target == 6.0 {
            // Rebuild an end_eases fixture on a zero base (`off: None`) to test folding an existing ramp at end a
            // with a newly laid ramp at end b (T-6452 sets `off: Some(200)` at lay time).
            let mut data = a.w.net.edge_data(e).unwrap();
            data.tracks.recs_mut()[0].off = None;
            let delta = [2.0, 0.0];
            data.tracks.set_eases(vec![TrackEase::from_m(key, delta, [0.0, len], ramp_lens(delta, len, |_| true), Shape::Smooth)]);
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
            check(&a.w.net);
        }
    }
}

/// T-5171 (Slice 2): golden-vector contract for shared rail-drawing constants (`draw_params`) and evaluator
/// (a stored end record as `ends.rs` lays it, `push_at`) matching `network.ts`.
#[test]
fn t5171_draw_params_and_golden_vectors() {
    use crate::track::lateral::{ease_value, ramp_lens, Shape};
    use crate::track::net::{push_at, Push};
    assert_eq!(TrackApi::draw_params(), vec![TRACK_PITCH_M, EASE_M, TAPER_M, OFFSET_STEP_M, LEG_REACH_M]);
    // a track of a piece of `n` with base `own` laid to meet `ea` and `eb`, at `s` on a piece `len` m long
    let eased = |n: usize, own: f64, ea: f64, eb: f64, s: f64, len: f64| {
        let d = [ea - own, eb - own];
        own + ease_value(Shape::Smooth, d, [0.0, len], ramp_lens(d.map(f64::abs), len, |_| n == 1), s)
    };
    // 1. Single track easing from +2 m at a to own 0 over EASE_M = 80 m (len = 400 m)
    assert!((eased(1, 0.0, 2.0, 0.0, 0.0, 400.0) - 2.0).abs() < 1e-12);
    assert!((eased(1, 0.0, 2.0, 0.0, 20.0, 400.0) - 1.6875).abs() < 1e-12);
    assert!((eased(1, 0.0, 2.0, 0.0, 40.0, 400.0) - 1.0).abs() < 1e-12);
    assert!((eased(1, 0.0, 2.0, 0.0, 80.0, 400.0) - 0.0).abs() < 1e-12);
    // 2. Full-S crossover (own = +1.0, end_a = +4.0, end_b = -2.0 -> monotonic S over len = 100 m)
    assert_eq!(ramp_lens([3.0; 2], 100.0, |_| true), [100.0, 100.0]);
    assert!((eased(1, 0.0, 2.0, 6.0, 200.0, 400.0) - 4.0).abs() < 1e-12);
    assert!((eased(1, 1.0, 4.0, -2.0, 0.0, 100.0) - 4.0).abs() < 1e-12);
    assert!((eased(1, 1.0, 4.0, -2.0, 25.0, 100.0) - 3.0625).abs() < 1e-12);
    assert!((eased(1, 1.0, 4.0, -2.0, 50.0, 100.0) - 1.0).abs() < 1e-12);
    assert!((eased(1, 1.0, 4.0, -2.0, 100.0, 100.0) - (-2.0)).abs() < 1e-12);
    // 3. Multi-track smoothstep over EASE_M = 80 m (len = 200 m)
    assert!((eased(2, 2.0, 0.0, 2.0, 0.0, 200.0) - 0.0).abs() < 1e-12);
    assert!((eased(2, 2.0, 0.0, 2.0, 10.0, 200.0) - 0.0859375).abs() < 1e-12);
    assert!((eased(2, 2.0, 0.0, 2.0, 40.0, 200.0) - 1.0).abs() < 1e-12);
    assert!((eased(2, 2.0, 0.0, 2.0, 80.0, 200.0) - 2.0).abs() < 1e-12);
    // 4. Station spread S-curve (`push_at`: platform [400..600], d = +3.0, l = [100, 100])
    let p = Push { piece: 0, key: 0, s: [400.0, 600.0], d: 3.0, l: [100.0, 100.0], v: [44.44, 44.44] };
    assert!((push_at(&p, 300.0, 1000.0) - 0.0).abs() < 1e-12);
    assert!((push_at(&p, 350.0, 1000.0) - 1.5).abs() < 1e-12);
    assert!((push_at(&p, 400.0, 1000.0) - 3.0).abs() < 1e-12);
    assert!((push_at(&p, 650.0, 1000.0) - 1.5).abs() < 1e-12);
    assert!((push_at(&p, 700.0, 1000.0) - 0.0).abs() < 1e-12);
    // 5. A crossover in both directions (N->S and S->N) is stored as one full-length S
    for (y0, y1) in [(2.0, -2.0), (-2.0, 2.0)] {
        let mut a = api();
        assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(1000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
        let e = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e)).unwrap();
        let k = a.w.net.k_at(0.0);
        a.set_route_join(&[300.0, y0 * k, 500.0, y1 * k]);
        assert_eq!(a.add_route(&ends([2.0, e as f64, 300.0, 0.0, 0.0], [2.0, e as f64, 500.0, 0.0, 0.0]), &[], 1, false), 0, "{}", a.issues());
        let xo = a.route_pieces[0];
        let t = a.w.net.piece_tracks(xo).next().unwrap();
        let (tr, drawn) = (a.w.net.track(t), a.w.net.track_end_offs(t));
        assert!((drawn[0] - y0).abs() < 1e-3 && (drawn[1] - y1).abs() < 1e-3, "crossover ({y0}->{y1}) meets both tracks: {drawn:?}");
        // Quarter-point must match symmetric smoothstep
        let len = a.w.net.edge_len[xo as usize];
        let q = a.w.net.track_off_at(xo, tr.key, len * 0.25);
        let want = eased(1, tr.off as f64, drawn[0], drawn[1], len * 0.25, len);
        assert!((q - want).abs() < 1e-6, "crossover ({y0}->{y1}) quarter off {q} vs {want}");
    }
}

/// T-5172 (Slices 4 & 5): exact track identity via `set_route_pick` (piece, slot, chainage) and `Join::Link` + saved
/// connections for standard doubles, manual crossovers, splayed island stations, and legacy Left/Right save loading.
#[test]
fn t5172_set_route_pick_identity_and_standard_double_link() {
    // 1. Standard double mid-piece branch via `set_route_pick` -> Join::Link + Op::Conns + exact slot
    let mut a = api();
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(3000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    let main = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e)).unwrap();
    a.set_route_pick(&[main as f64, 0.0, 1500.0, -1.0, -1.0, -1.0, f64::NAN, -1.0]);
    assert_eq!(a.add_route(&ends([2.0, main as f64, 1500.0, 0.0, 0.0], free(2500.0, 800.0)), &[], 1, false), 0, "{}", a.issues());
    let br = a.route_pieces[0];
    assert_eq!(a.w.net.end_join(br << 1), Join::Link, "standard double branch uses Join::Link");
    assert_eq!(a.w.net.linked_ends(br << 1, 0).len(), 1, "paired with picked track alone");
    assert_eq!(a.w.net.linked_ends(br << 1, 0)[0].1, 0, "paired with slot 0");
    assert_eq!(a.w.net.edge_recs[br as usize].recs()[0].off, Some(200), "shifted onto north rail");

    // 2. Manual crossover on standard double via `set_route_pick` (slot 0 -> slot 1, no point-to-slot guessing)
    let mut b = api();
    assert_eq!(b.add_route(&ends(free(0.0, 0.0), free(2000.0, 0.0)), &[], 2, false), 0, "{}", b.issues());
    let e = (0..b.w.net.edge_count() as u32).find(|&e| b.w.net.edge_ok(e)).unwrap();
    b.set_route_pick(&[e as f64, 0.0, 800.0, -1.0, e as f64, 1.0, 1000.0, -1.0]);
    assert_eq!(b.add_route(&ends([2.0, e as f64, 800.0, 0.0, 0.0], [2.0, e as f64, 1000.0, 0.0, 0.0]), &[], 1, false), 0, "{}", b.issues());
    let xo = b.route_pieces[0];
    assert!(b.w.net.is_crossover_single(xo), "crossover built via exact identity");
    assert_eq!(b.w.net.linked_ends(xo << 1, 0)[0].1, 0);
    assert_eq!(b.w.net.linked_ends(xo << 1 | 1, 0)[0].1, 1);

    // 4. Legacy save with `Join::Left`/`Join::Right` still loads, infers way, and draws cleanly
    super::conns_tests::as_old_save(&mut a);
    assert_eq!(a.w.net.end_join(br << 1), Join::Left, "legacy save holds Join::Left");
    let bytes = a.save();
    let mut loaded = api();
    assert!(loaded.load(&bytes), "legacy Left/Right save loads");
    assert_eq!(loaded.w.net.end_join(br << 1), Join::Left);
    assert_ne!(loaded.w.net.edge_way(br), 0, "legacy Left/Right still infers one-way");
    let drawn = stored_ends(&loaded.w.net);
    let t = loaded.w.net.piece_tracks(br).next().unwrap();
    assert!((drawn[t.0 as usize][0] - 2.0).abs() < 1e-3, "legacy Left/Right still draws at +2 m");
}

/// T-5207: connecting a curve from a shifted single track's loose end to another double track's rail
/// (including near-perpendicular mid-edge splits where `on_track` and `end_leads` could otherwise flip)
/// lays a smooth curve without a 25 m / 18 km/h kink at `lead_b`.
#[test]
fn t5207_shifted_single_connecting_curve_has_no_kink() {
    let mut a = api();
    // Double track D1 east along y = 0, and D2 north-south / parallel at y = 200
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(1000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    assert_eq!(a.add_route(&ends(free(1000.0, 200.0), free(2000.0, 200.0)), &[], 2, false), 0, "{}", a.issues());
    let j = node_near(&a, 1000.0, 0.0);
    // Shifted single off D1's north rail (+2 m) to loose end f at (1200, 0)
    a.set_route_join(&[1000.0, 2.0, f64::NAN, f64::NAN]);
    assert_eq!(a.add_route(&ends(at_node(&a, j), free(1200.0, 2.0)), &[], 1, false), 0, "{}", a.issues());
    let s1 = single_near(&a, 1200.0, 0.0);
    let f = a.w.net.edge_b[s1 as usize];
    assert_eq!(a.w.net.edge_recs[s1 as usize].recs()[0].off, Some(200));
    // Connect f (shifted +2 m) curving into D2's north rail (+2 m) at (1210, 200) — nearly due north of f
    // so `ra` is west of `rb` while `lead_a` extends east of `rb` (the 2-dir flip trap).
    let d2 = (0..a.w.net.edge_count() as u32)
        .find(|&e| a.w.net.edge_ok(e) && a.w.net.edge_tracks[e as usize] == 2 && a.w.net.project(e, 1210.0, 200.0).1 < 1.0)
        .unwrap();
    a.set_route_join(&[f64::NAN; 4]);
    a.set_route_pick(&[-1.0, -1.0, f64::NAN, -1.0, d2 as f64, 0.0, 210.0, -1.0]);
    assert_eq!(a.add_route(&ends(at_node(&a, f), [2.0, d2 as f64, 1210.0, 200.0, 0.0]), &[], 1, false), 0, "{}", a.issues());
    let conn = a.route_pieces[0];
    let min_kmh = a.w.net.edge_limits(conn, a.w.net.v_cap(conn)).iter().map(|l| l.v * 3.6).fold(f64::INFINITY, f64::min);
    assert!(min_kmh > 22.0, "near-perpendicular connecting curve must not have an 18 km/h kink: min_kmh={min_kmh:.1}");
    // Undo and connect smoothly at (1500, 200) -> wide curve well above 60 km/h
    assert_eq!(a.undo(), 0, "{}", a.issues());
    a.set_route_join(&[f64::NAN; 4]);
    a.set_route_pick(&[-1.0, -1.0, f64::NAN, -1.0, d2 as f64, 0.0, 500.0, -1.0]);
    assert_eq!(a.add_route(&ends(at_node(&a, f), [2.0, d2 as f64, 1500.0, 200.0, 0.0]), &[], 1, false), 0, "{}", a.issues());
    let conn2 = a.route_pieces[0];
    let min_kmh2 = a.w.net.edge_limits(conn2, a.w.net.v_cap(conn2)).iter().map(|l| l.v * 3.6).fold(f64::INFINITY, f64::min);
    assert!(min_kmh2 > 40.0, "connecting curve must be smooth: min_kmh2={min_kmh2:.1}");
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
            r.off = Some(off);
        }
        // T-6583: The preview sets explicit offsets.
        assert!(a.w.sketch(Op::Edge { id: e1, data: Some(d) }, false).is_ok());
    }
    let len1 = a.w.net.edge_len[e1 as usize];
    let spread_offs = a.w.net.slot_offs_at(e1, len1);
    assert_eq!(spread_offs.len(), 4);
    assert!(
        (spread_offs[0] - 12.0).abs() < 0.05 && (spread_offs[1] - 8.0).abs() < 0.05 && (spread_offs[2] + 2.0).abs() < 0.05 && (spread_offs[3] + 6.0).abs() < 0.05,
        "expected spread [+12, +8, -2, -6] at dead end, got {spread_offs:?}"
    );

    // 2. Extend a 4-track piece e2 at 4 m spacing from the spread dead end: e1 stays fixed at [+12, +8, -2, -6],
    // while e2 meets e1 at its start and tapers back to 4 m spacing centered on midpoint +3 m -> [+9, +5, +1, -3] (T-5343).
    let j1 = node_near(&a, 400.0, 0.0);
    assert_eq!(a.add_route(&ends(at_node(&a, j1), free(1000.0, 0.0)), &[], 4, false), 0, "{}", a.issues());
    let e2 = a.route_pieces[0];
    let e1_after = a.w.net.slot_offs_at(e1, len1);
    let e2_start = a.w.net.slot_offs_at(e2, 0.0);
    let e2_end = a.w.net.slot_offs_at(e2, a.w.net.edge_len[e2 as usize]);
    for (got, want) in e1_after.iter().zip(&spread_offs) {
        assert!((got - want).abs() < 0.02, "e1 shifted: {e1_after:?} vs {spread_offs:?}");
    }
    for (got, want) in e2_start.iter().zip(&spread_offs) {
        assert!((got - want).abs() < 0.02, "e2 start mismatch: {e2_start:?} vs {spread_offs:?}");
    }
    let want_4m = [9.0, 5.0, 1.0, -3.0];
    for (got, want) in e2_end.iter().zip(want_4m) {
        assert!((got - want).abs() < 0.02, "e2 did not taper back to 4 m spacing: {e2_end:?} vs {want_4m:?}");
    }
    let e2_stored: Vec<Option<i16>> = a.w.net.edge_recs[e2 as usize].recs().iter().map(|r| r.off).collect();
    assert_eq!(e2_stored, vec![Some(900), Some(500), Some(100), Some(-300)], "e2 stores 4 m spacing about midpoint +3 m");

    // 3. Continuing a 2nd 4-track piece e3 from e2's far end keeps the same shifted 4 m offsets
    let j2 = node_near(&a, 1000.0, 0.0);
    assert_eq!(a.add_route(&ends(at_node(&a, j2), free(1600.0, 0.0)), &[], 4, false), 0, "{}", a.issues());
    let e3 = a.route_pieces[0];
    assert_eq!(a.w.net.edge_recs[e3 as usize].recs().iter().map(|r| r.off).collect::<Vec<_>>(), e2_stored, "e3 continues shifted 4 m offsets");

    // 4. Delete the outermost north track (slot 0, +9 m) of e3: surviving 3 tracks stay at [+5, +1, -3] (zero shift)
    assert_eq!(a.delete_tracks(&[e3], &[0]), 0, "{}", a.issues());
    assert_eq!(a.w.net.edge_tracks[e3 as usize], 3);
    assert_eq!(
        a.w.net.edge_recs[e3 as usize].recs().iter().map(|r| r.off).collect::<Vec<_>>(),
        vec![Some(500), Some(100), Some(-300)],
        "outer delete keeps remaining 3 tracks' offsets"
    );
    let e3_drawn = a.w.net.slot_offs_at(e3, 0.0);
    for (got, want) in e3_drawn.iter().zip([5.0, 1.0, -3.0]) {
        assert!((got - want).abs() < 0.02, "e3 remaining 3 shifted: {e3_drawn:?}");
    }
    let e2_after_del = a.w.net.slot_offs_at(e2, a.w.net.edge_len[e2 as usize]);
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
    assert_eq!(c.delete_tracks(&[q], &[0]), 0, "{}", c.issues());
    assert_eq!(c.w.net.edge_recs[q as usize].recs().iter().map(|r| r.off).collect::<Vec<_>>(), vec![Some(200), Some(-200), Some(-600)]);
    assert_eq!(c.delete_tracks(&[q], &[2]), 0, "{}", c.issues());
    assert_eq!(c.w.net.edge_recs[q as usize].recs().iter().map(|r| r.off).collect::<Vec<_>>(), vec![None, None]);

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
    let ds_offs_after = d.w.net.slot_offs_at(ds, d.w.net.edge_len[ds as usize]);
    let conn_start = d.w.net.slot_offs_at(conn, 0.0);
    for (got, want) in ds_offs_after.iter().zip(&conn_start) {
        assert!((got - want).abs() < 1e-3, "pieces did not meet at joint: {ds_offs_after:?} vs {conn_start:?}");
    }
    for (i, &k) in keys_d.iter().enumerate() {
        let v_after = d.w.net.track_limits(ds, k, cap_d).iter().map(|l| l.v).fold(cap_d, f64::min);
        assert!(v_after >= min_v_d[i] - 1e-6, "t5230 slot {i} speed dropped: {v_after} < {}", min_v_d[i]);
    }
    assert_eq!(d.set_station_props(st_d, 220, "S".into()), 0, "{}", d.issues());
    let ds_offs_edit = d.w.net.slot_offs_at(ds, d.w.net.edge_len[ds as usize]);
    let conn_start_edit = d.w.net.slot_offs_at(conn, 0.0);
    for (got, want) in ds_offs_edit.iter().zip(&conn_start_edit) {
        assert!((got - want).abs() < 1e-3, "after platform edit pieces did not meet: {ds_offs_edit:?} vs {conn_start_edit:?}");
    }
    // 8. The connector's whole-stroke blend must stay flat beneath the longer platform.
    lengthen_onto_connector(&mut d, st_d, ds, &[conn]);
}

fn assert_connector_meets(a: &TrackApi, e: u32, conn: u32) {
    let net = &a.w.net;
    let near = net.slot_offs_at(e, net.edge_len[e as usize]);
    let far = net.slot_offs_at(conn, 0.0);
    assert_eq!(near.len(), far.len());
    for (x, y) in near.iter().zip(&far) {
        assert!((x - y).abs() < 1e-3, "after platform edit pieces did not meet: {near:?} vs {far:?}");
    }
}

fn lengthen_onto_connector(a: &mut TrackApi, st: u32, e: u32, pieces: &[u32]) {
    let conn = pieces[0];
    let tail = *pieces.last().unwrap();
    let len_tail = a.w.net.edge_len[tail as usize] as usize;
    let before: Vec<_> = (0..=len_tail).map(|s| a.w.net.slot_offs_at(tail, s as f64)).collect();
    let reach = |net: &Network| {
        let ramps = net.edge_recs[tail as usize].eases().iter().filter(|r| r.d[0] != 0)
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
        let now = net.slot_offs_at(tail, s as f64);
        for (x, y) in now.iter().zip(&before[s]) {
            assert!((x - y).abs() < 1e-3, "past ramps at {s}: {now:?} vs {:?}", before[s]);
        }
    }
    let len = net.edge_len[e as usize];
    for (r, t) in net.edge_recs[e as usize].recs().iter().zip(net.edge_recs[conn as usize].recs()) {
        let x = net.track_laid_at(e, r.key, len);
        let y = net.track_laid_at(conn, t.key, 0.0);
        assert!((x - y).abs() < 1e-3, "station-free offsets {x} vs {y}");
    }
    let mid = net.slot_offs_at(e, 290.0);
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
            let offsets = net.slot_offs_at(piece, s as f64);
            for (x, y) in offsets.iter().zip(&mid) {
                assert!((x - y).abs() < 1e-3, "piece {piece} at {s}: {offsets:?} vs {mid:?}");
            }
        }
    }
    let fresh = net.compute_station_spread_full(st, false).1.unwrap();
    let stored = net.stored_spread(st);
    assert_eq!(stored.len(), fresh.len());
    for p in stored {
        let q = fresh.iter().find(|q| (q.piece, q.key) == (p.piece, p.key)).unwrap();
        for (x, y) in [(p.d, q.d), (p.s[0], q.s[0]), (p.s[1], q.s[1]), (p.l[0], q.l[0]), (p.l[1], q.l[1])] {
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

fn connector_scene(template: u8, tracks: u8, click: Option<f64>) -> (TrackApi, u32, u32, Vec<u32>) {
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
fn t6762_a_track_beside_the_connector_is_not_refused() {
    let (mut a, st, e, pieces) = connector_scene(super::stations::TEMPLATE_ISLAND, 2, None);
    let net = &a.w.net;
    let p = net.stored_spread(st).iter().find(|p| p.piece == e && p.d > 0.0).unwrap();
    let y = net.track_off_at(e, p.key, 290.0) + crate::track::net::CLEAR_OTHER_M + p.d.abs() / 2.0;
    assert_eq!(a.add_route(&ends(free(410.0, y), free(1000.0, y)), &[], 1, false), 0, "{}", a.issues());
    lengthen_onto_connector(&mut a, st, e, &pieces);
}

/// T-5261: drawing a single track from an island station's left rail to merge onto a single tail track on the right
/// merges cleanly in one segment (smooth full-length S-curve) without moving or teleporting the existing tail blueprint,
/// in both draw directions, across save/load and undo, and also in 2-segment merges.
#[test]
fn t5261_single_track_tail_merge_without_teleporting_blueprint() {
    for reverse in [false, true] {
        let mut a = api();
        // 1. Wide 2-track piece (10 m spacing) ending at N1 (x = 400).
        a.set_track_spacing(10.0);
        assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(400.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
        a.set_track_spacing(4.0);
        let stn_e = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e)).unwrap();
        let n1 = node_near(&a, 400.0, 0.0);
        let stn_offs = a.w.net.slot_offs_at(stn_e, a.w.net.edge_len[stn_e as usize]);
        assert_eq!(stn_offs.len(), 2);
        let (left_off, right_off) = (stn_offs[0], stn_offs[1]);
        assert!(left_off > 1.5 && right_off < -1.5, "island station rails apart at N1: {stn_offs:?}");

        // 2. Draw single tail track from N1's right rail (slot 1) straight east to x = 700.
        a.set_route_pick(&[stn_e as f64, 1.0, a.w.net.edge_len[stn_e as usize], -1.0, -1.0, -1.0, f64::NAN, -1.0]);
        assert_eq!(a.add_route(&ends(at_node(&a, n1), free(700.0, right_off)), &[], 1, false), 0, "{}", a.issues());
        let tail = a.route_pieces[0];
        let tail_key = a.w.net.edge_recs[tail as usize].recs()[0].key;
        let tail_off_before = a.w.net.track_off_at(tail, tail_key, 150.0);
        assert!((tail_off_before - right_off).abs() < 0.05, "tail on right rail: {tail_off_before} vs {right_off}");

        let before_merge = a.save();

        // 3. Same-rail merge (right rail -> tail) must refuse as overlap; too-short merge must refuse with NoRoomForCrossover.
        a.set_route_pick(&[stn_e as f64, 1.0, a.w.net.edge_len[stn_e as usize], -1.0, tail as f64, 0.0, 150.0, -1.0]);
        assert_ne!(a.add_route(&ends(at_node(&a, n1), on_edge(&a, 550.0, 0.0)), &[], 1, false), 0, "same rail must refuse");
        a.set_route_pick(&[stn_e as f64, 0.0, a.w.net.edge_len[stn_e as usize], -1.0, tail as f64, 0.0, 10.0, -1.0]);
        assert_ne!(a.add_route(&ends(at_node(&a, n1), on_edge(&a, 410.0, 0.0)), &[], 1, false), 0, "too short must refuse");

        // 4. 1-segment merge from left rail (slot 0) onto tail mid-piece at x = 560 (160 m S-curve).
        let (e_from, e_to, pick) = if !reverse {
            (
                at_node(&a, n1),
                on_edge(&a, 560.0, 0.0),
                [stn_e as f64, 0.0, a.w.net.edge_len[stn_e as usize], -1.0, tail as f64, 0.0, 160.0, -1.0],
            )
        } else {
            (
                on_edge(&a, 560.0, 0.0),
                at_node(&a, n1),
                [tail as f64, 0.0, 160.0, -1.0, stn_e as f64, 0.0, a.w.net.edge_len[stn_e as usize], -1.0],
            )
        };
        a.set_route_pick(&pick);
        let prev = a.preview_route(&ends(e_from, e_to), &[], 1, false);
        assert_eq!(prev[0], 1.0, "reverse={reverse}: preview ok: {}", a.issues());
        a.set_route_pick(&pick);
        assert_eq!(a.add_route(&ends(e_from, e_to), &[], 1, false), 0, "reverse={reverse}: {}", a.issues());
        let merge_e = a.route_pieces[0];

        // 5. Existing tail halves stay completely untouched on the right rail (never teleported).
        let tail_bot = (0..a.w.net.edge_count() as u32)
            .find(|&e| a.w.net.edge_ok(e) && e != tail && e != merge_e && a.w.net.edge_tracks[e as usize] == 1)
            .unwrap();
        for (label, pe) in [("tail_top", tail), ("tail_bot", tail_bot)] {
            let key = a.w.net.edge_recs[pe as usize].recs()[0].key;
            let len = a.w.net.edge_len[pe as usize];
            for s in [0.0, len * 0.5, len] {
                let got = a.w.net.track_off_at(pe, key, s);
                assert!((got - right_off).abs() < 0.05, "reverse={reverse} {label} at s={s} moved: {got} vs {right_off}");
            }
        }

        // 6. Merge piece is a full-length smooth S from left rail to right rail with S-curve speed cap and no false crossing.
        assert!(a.w.net.host_run(merge_e).is_some_and(|r| r.tail), "reverse={reverse}: tail merge host_run");
        assert!(a.w.net.s_cap(merge_e).is_some(), "reverse={reverse}: s_cap present");
        assert!(!crate::track::capacity::junction_crosses(&a.w.net, n1), "reverse={reverse}: no false crossing at N1");
        let merge_tr = track_of(&a, merge_e);
        let merge_own = a.w.net.track(merge_tr).off as f64;
        let merge_ends = a.w.net.track_end_offs(merge_tr);
        assert!((merge_ends[0] - merge_own) * (merge_ends[1] - merge_own) < -1e-6, "reverse={reverse}: full S: own={merge_own}, ends={merge_ends:?}");
        let (want_a, want_b) = if !reverse { (left_off, right_off) } else { (-right_off, -left_off) };
        assert!((merge_ends[0] - want_a).abs() < 0.05, "reverse={reverse}: end_a {} vs {want_a}", merge_ends[0]);
        assert!((merge_ends[1] - want_b).abs() < 0.05, "reverse={reverse}: end_b {} vs {want_b}", merge_ends[1]);

        // 7. Save/load and undo round-trip cleanly.
        let bytes = a.save();
        let mut b = TrackApi::new(-73.985, 40.758, true);
        assert!(b.load(&bytes));
        assert_eq!(b.save(), bytes, "reverse={reverse}: save round-trip");
        assert_eq!(a.undo(), 0, "{}", a.issues());
        assert_eq!(a.save(), before_merge, "reverse={reverse}: undo restores bytes");
    }

    // 8. 2-segment merge onto a shifted single tail also never moves the existing tail blueprint.
    let mut c = api();
    assert_eq!(c.add_route(&ends(free(0.0, 0.0), free(400.0, 0.0)), &[], 2, false), 0, "{}", c.issues());
    let stn_e = (0..c.w.net.edge_count() as u32).find(|&e| c.w.net.edge_ok(e)).unwrap();
    let n1 = node_near(&c, 400.0, 0.0);
    c.set_route_pick(&[stn_e as f64, 1.0, c.w.net.edge_len[stn_e as usize], -1.0, -1.0, -1.0, f64::NAN, -1.0]);
    assert_eq!(c.add_route(&ends(at_node(&c, n1), free(900.0, -2.0)), &[], 1, false), 0, "{}", c.issues());
    let tail = c.route_pieces[0];
    // Leg 1 from left rail out north-east to (550, 40)
    c.set_route_pick(&[stn_e as f64, 0.0, c.w.net.edge_len[stn_e as usize], -1.0, -1.0, -1.0, f64::NAN, -1.0]);
    assert_eq!(c.add_route(&ends(at_node(&c, n1), free(550.0, 40.0)), &[], 1, false), 0, "{}", c.issues());
    let p = c.route_end();
    // Leg 2 from P merging onto tail at x = 750
    c.set_route_pick(&[-1.0, -1.0, f64::NAN, -1.0, tail as f64, 0.0, 350.0, -1.0]);
    assert_eq!(c.add_route(&ends(at_node(&c, p), on_edge(&c, 750.0, 0.0)), &[], 1, false), 0, "{}", c.issues());
    let leg2 = c.route_pieces[0];
    let tail_bot = (0..c.w.net.edge_count() as u32)
        .find(|&e| c.w.net.edge_ok(e) && e != tail && e != leg2 && c.w.net.edge_tracks[e as usize] == 1 && c.w.net.edge_a[e as usize] == c.w.net.edge_b[tail as usize])
        .unwrap();
    for (label, pe) in [("tail_top", tail), ("tail_bot", tail_bot)] {
        let key = c.w.net.edge_recs[pe as usize].recs()[0].key;
        let len = c.w.net.edge_len[pe as usize];
        for s in [0.0, len * 0.5, len] {
            let got = c.w.net.track_off_at(pe, key, s);
            assert!((got - (-2.0)).abs() < 0.05, "2-seg {label} at s={s} moved: {got}");
        }
    }
    let leg2_key = c.w.net.edge_recs[leg2 as usize].recs()[0].key;
    let leg2_end = c.w.net.track_off_at(leg2, leg2_key, c.w.net.edge_len[leg2 as usize]);
    assert!((leg2_end - (-2.0)).abs() < 0.05, "2-seg leg2 eases to tail rail at S: {leg2_end}");
}

/// T-5343: newly placed track tapers to meet existing rails without moving already-placed track:
/// 1) 4 m double meeting or extending from a spread island station tapers back to 4 m (just like 5 m) and emits
///    separate member polylines in preview so the widened end renders seamlessly;
/// 2) 4 m double meeting 12 m double in either placement order keeps the earlier piece fixed and tapers only the
///    second-placed piece, across preview, placement, and save/load.
#[test]
fn t5343_taper_placed_track_spacing_to_existing_rails() {
    // 1. Extending from a spread 2-track island station at 4 m vs 5 m: both taper back to their selected spacing,
    //    the station rails stay fixed, and preview emits separate tracks (`preview_member() == true`).
    for pitch in [4.0, 5.0] {
        let mut a = api();
        assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(400.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
        let stn = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e)).unwrap();
        {
            let mut d = a.w.net.edge_data(stn).unwrap();
            for (r, off) in d.tracks.recs_mut().iter_mut().zip([800i16, -200]) {
                r.off = Some(off);
            }
            // T-6583: The preview sets explicit offsets.
            assert!(a.w.sketch(Op::Edge { id: stn, data: Some(d) }, false).is_ok());
        }
        let len_s = a.w.net.edge_len[stn as usize];
        let spread_end = a.w.net.slot_offs_at(stn, len_s);
        assert!(spread_end[0] - spread_end[1] > 5.0, "island station end is spread wide: {spread_end:?}");

        let n1 = node_near(&a, 400.0, 0.0);
        a.set_track_spacing(pitch);
        let pv = a.preview_route(&ends(at_node(&a, n1), free(800.0, 0.0)), &[], 2, false);
        assert!(pv[0] == 1.0, "pitch={pitch}: preview ok");
        assert!(a.preview_member(), "pitch={pitch}: tapered 2-track preview emits separate member rails");
        assert_eq!(a.add_route(&ends(at_node(&a, n1), free(800.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
        let ext = a.route_pieces[0];

        let stn_after = a.w.net.slot_offs_at(stn, len_s);
        for (got, want) in stn_after.iter().zip(&spread_end) {
            assert!((got - want).abs() < 0.02, "pitch={pitch}: station shifted: {stn_after:?} vs {spread_end:?}");
        }
        let ext_start = a.w.net.slot_offs_at(ext, 0.0);
        for (got, want) in ext_start.iter().zip(&spread_end) {
            assert!((got - want).abs() < 0.02, "pitch={pitch}: extension start mismatch: {ext_start:?} vs {spread_end:?}");
        }
        let ext_end = a.w.net.slot_offs_at(ext, a.w.net.edge_len[ext as usize]);
        let mid = (spread_end[0] + spread_end[1]) / 2.0;
        let half = pitch / 2.0;
        assert!(
            ((ext_end[0] - ext_end[1]) - pitch).abs() < 0.02
                && (ext_end[0] - (mid + half)).abs() < 0.02
                && (ext_end[1] - (mid - half)).abs() < 0.02,
            "pitch={pitch}: extension did not taper back to {pitch} m about midpoint {mid}: {ext_end:?}"
        );
    }

    // 2. 4 m double drawn up to meet a spread island station's loose end (approaching end B): preview & placed
    //    taper the 4 m track's end to meet the spread rails without moving the station.
    {
        let mut a = api();
        assert_eq!(a.add_route(&ends(free(400.0, 0.0), free(800.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
        let stn = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e)).unwrap();
        {
            let mut d = a.w.net.edge_data(stn).unwrap();
            for (r, off) in d.tracks.recs_mut().iter_mut().zip([800i16, -200]) {
                r.off = Some(off);
            }
            // T-6583: The preview sets explicit offsets.
            assert!(a.w.sketch(Op::Edge { id: stn, data: Some(d) }, false).is_ok());
        }
        let spread_a = a.w.net.slot_offs_at(stn, 0.0);
        assert!(spread_a[0] - spread_a[1] > 5.0, "island station start is spread wide: {spread_a:?}");

        let n0 = node_near(&a, 400.0, 0.0);
        a.set_track_spacing(4.0);
        let pv = a.preview_route(&ends(free(0.0, 0.0), at_node(&a, n0)), &[], 2, false);
        assert!(pv[0] == 1.0, "approach preview ok");
        assert!(a.preview_member(), "approaching 4 m double emits separate member rails in preview");
        assert_eq!(a.add_route(&ends(free(0.0, 0.0), at_node(&a, n0)), &[], 2, false), 0, "{}", a.issues());
        let app = a.route_pieces[0];
        let stn_after = a.w.net.slot_offs_at(stn, 0.0);
        let app_end = a.w.net.slot_offs_at(app, a.w.net.edge_len[app as usize]);
        let app_start = a.w.net.slot_offs_at(app, 0.0);
        for (got, want) in stn_after.iter().zip(&spread_a) {
            assert!((got - want).abs() < 0.02, "station shifted on approach: {stn_after:?} vs {spread_a:?}");
        }
        for (got, want) in app_end.iter().zip(&spread_a) {
            assert!((got - want).abs() < 0.02, "approach end did not widen to station: {app_end:?} vs {spread_a:?}");
        }
        let mid_a = (spread_a[0] + spread_a[1]) / 2.0;
        assert!(
            ((app_start[0] - app_start[1]) - 4.0).abs() < 0.02
                && (app_start[0] - (mid_a + 2.0)).abs() < 0.02
                && (app_start[1] - (mid_a - 2.0)).abs() < 0.02,
            "approach start stays 4 m about midpoint {mid_a}: {app_start:?}"
        );
    }

    // 3. 4 m double meeting 12 m double in both placement orders: whichever is placed first stays fixed,
    //    and whichever is placed second tapers to meet it; save/load preserves the geometry.
    for (first_pitch, second_pitch) in [(12.0, 4.0), (4.0, 12.0)] {
        let mut a = api();
        a.set_track_spacing(first_pitch);
        assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(400.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
        let e1 = a.route_pieces[0];
        let j = node_near(&a, 400.0, 0.0);
        a.set_track_spacing(second_pitch);
        let pv = a.preview_route(&ends(at_node(&a, j), free(800.0, 0.0)), &[], 2, false);
        assert!(pv[0] == 1.0, "{first_pitch}->{second_pitch}: preview ok");
        assert!(a.preview_member(), "{first_pitch}->{second_pitch}: preview emits separate member rails");
        assert_eq!(a.add_route(&ends(at_node(&a, j), free(800.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
        let e2 = a.route_pieces[0];

        let h1 = first_pitch / 2.0;
        let h2 = second_pitch / 2.0;
        let e1_end = a.w.net.slot_offs_at(e1, a.w.net.edge_len[e1 as usize]);
        let e2_start = a.w.net.slot_offs_at(e2, 0.0);
        let e2_end = a.w.net.slot_offs_at(e2, a.w.net.edge_len[e2 as usize]);
        assert!((e1_end[0] - h1).abs() < 0.02 && (e1_end[1] + h1).abs() < 0.02, "{first_pitch}->{second_pitch}: first piece moved: {e1_end:?}");
        assert!((e2_start[0] - h1).abs() < 0.02 && (e2_start[1] + h1).abs() < 0.02, "{first_pitch}->{second_pitch}: second piece did not meet first: {e2_start:?}");
        assert!((e2_end[0] - h2).abs() < 0.02 && (e2_end[1] + h2).abs() < 0.02, "{first_pitch}->{second_pitch}: second piece did not taper to own spacing: {e2_end:?}");

        let bytes = a.save();
        let mut b = TrackApi::new(-73.985, 40.758, true);
        assert!(b.load(&bytes));
        let e1_b = b.w.net.slot_offs_at(e1, b.w.net.edge_len[e1 as usize]);
        let e2_b = b.w.net.slot_offs_at(e2, 0.0);
        assert!((e1_b[0] - h1).abs() < 0.02 && (e2_b[0] - h1).abs() < 0.02, "{first_pitch}->{second_pitch}: save/load preserved taper");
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

/// T-5401: Hard invariant — no track placement, crossover placement, split, branch, extension, construction,
/// or preview may EVER move any already-placed rail by > 1 mm.
#[test]
fn t5401_immutable_existing_rails_invariant() {
    let max_mm = 1.0;

    // 1. Spread-to-spread 4-track piece between two spread stations (exact T-5401 scenario):
    //    hovering crossover ghosts, placing crossovers mid-taper, placing a crossover right at a station joint (k == 3),
    //    repeatedly splitting an already-split tapered sub-piece, and undo/redo must never move any existing rail.
    {
        let mut a = api();
        // Station A on 4-track piece [0..300] (inner island platform between slots 1 and 2)
        assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(300.0, 0.0)), &[], 4, false), 0, "{}", a.issues());
        let e_a = a.route_pieces[0];
        assert_eq!(a.add_station_as(3, e_a, 180.0, 0.0, 200, "StnA".into(), 4, 2, 180.0, 0.0), 0, "{}", a.issues());
        // Station B on 4-track piece [440..740] (two island platforms on outer/inner pairs)
        assert_eq!(a.add_route(&ends(free(440.0, 0.0), free(740.0, 0.0)), &[], 4, false), 0, "{}", a.issues());
        let e_b = a.route_pieces[0];
        assert_eq!(a.add_station_as(3, e_b, 560.0, 0.0, 200, "StnB".into(), 4, 3, 560.0, 0.0), 0, "{}", a.issues());
        // Connect Station A (x=300) to Station B (x=440) with a 140 m tapered 4-track piece
        let n_a = node_near(&a, 300.0, 0.0);
        let n_b = node_near(&a, 440.0, 0.0);
        let snap_stations = snapshot_rails(&a.w.net, 2.0);
        let pv_conn = a.preview_route(&ends(at_node(&a, n_a), at_node(&a, n_b)), &[], 4, false);
        assert_eq!(pv_conn[0], 1.0, "connect preview ok: {}", a.issues());
        assert_rails_unchanged("4-track connect preview", &a.w.net, &snap_stations, 0.001);
        assert_eq!(a.add_route(&ends(at_node(&a, n_a), at_node(&a, n_b)), &[], 4, false), 0, "{}", a.issues());
        assert_rails_kept("4-track connect add", &a.w.net, &snap_stations, max_mm);
        let e_mid = a.route_pieces[0];

        // 1a. Hover & place crossover mid-taper (s = 22 m -> 70 m, slot 0 -> slot 1)
        let snap_before_xo = snapshot_rails(&a.w.net, 2.0);
        a.set_route_pick(&[e_mid as f64, 0.0, 22.0, -1.0, e_mid as f64, 1.0, 70.0, -1.0]);
        let xo_ends = ends([2.0, e_mid as f64, 22.0, 0.0, 0.0], [2.0, e_mid as f64, 70.0, 0.0, 0.0]);
        let pv_xo = a.preview_route(&xo_ends, &[], 1, false);
        assert_eq!(pv_xo[0], 1.0, "crossover mid-taper preview ok: {}", a.issues());
        assert_rails_unchanged("4-track crossover mid-taper preview", &a.w.net, &snap_before_xo, 0.001);

        a.set_route_pick(&[e_mid as f64, 0.0, 22.0, -1.0, e_mid as f64, 1.0, 70.0, -1.0]);
        assert_eq!(a.add_route(&xo_ends, &[], 1, false), 0, "crossover mid-taper add: {}", a.issues());
        assert_rails_kept("4-track crossover mid-taper add", &a.w.net, &snap_before_xo, max_mm);

        // 1b. Place a second crossover starting right at Station B's joint node n_b (k == 3!) into the remaining piece
        let snap_before_node_xo = snapshot_rails(&a.w.net, 2.0);
        let right_piece = (0..a.w.net.edge_count() as u32)
            .find(|&e| a.w.net.edge_ok(e) && a.w.net.edge_tracks[e as usize] == 4 && a.w.net.edge_b[e as usize] == n_b)
            .expect("right tapered piece meeting n_b");
        let rlen = a.w.net.edge_len[right_piece as usize];
        let s_start = 22.0_f64.min(rlen * 0.35);
        a.set_route_pick(&[right_piece as f64, 2.0, s_start, -1.0, right_piece as f64, 3.0, rlen, -1.0]);
        let xo_node_ends = ends([2.0, right_piece as f64, s_start, 0.0, 0.0], at_node(&a, n_b));
        let pv_xo2 = a.preview_route(&xo_node_ends, &[], 1, false);
        assert_eq!(pv_xo2[0], 1.0, "crossover at station joint preview ok: {}", a.issues());
        assert_rails_unchanged("4-track crossover at station joint preview", &a.w.net, &snap_before_node_xo, 0.001);

        a.set_route_pick(&[right_piece as f64, 2.0, s_start, -1.0, right_piece as f64, 3.0, rlen, -1.0]);
        assert_eq!(a.add_route(&xo_node_ends, &[], 1, false), 0, "crossover at station joint add: {}", a.issues());
        assert_rails_kept("4-track crossover at station joint add", &a.w.net, &snap_before_node_xo, max_mm);

        // 1c. Undo restores exact pre-crossover rails
        assert_eq!(a.undo(), 0, "undo node crossover: {}", a.issues());
        assert_rails_kept("4-track undo node crossover", &a.w.net, &snap_before_node_xo, max_mm);
        assert_eq!(a.undo(), 0, "undo mid-taper crossover: {}", a.issues());
        assert_rails_kept("4-track undo mid-taper crossover", &a.w.net, &snap_before_xo, max_mm);
    }

    // 2. Tapered 2-track (12 m -> 4 m) split within its ease,
    //    crossover at joint (k == 3), and single-track branch inside taper.
    {
        let mut a = api();
        a.set_track_spacing(12.0);
        assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(300.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
        let n_j = node_near(&a, 300.0, 0.0);
        a.set_track_spacing(4.0);
        let snap1 = snapshot_rails(&a.w.net, 2.0);
        assert_eq!(a.add_route(&ends(at_node(&a, n_j), free(420.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
        assert_rails_kept("12m->4m extension", &a.w.net, &snap1, max_mm);
        let e_taper = a.route_pieces[0];

        // Both crossover ends fall inside the 80 m ease.
        let snap2 = snapshot_rails(&a.w.net, 2.0);
        a.set_route_pick(&[e_taper as f64, 0.0, 22.0, -1.0, e_taper as f64, 1.0, 75.0, -1.0]);
        let xo = ends([2.0, e_taper as f64, 22.0, 0.0, 0.0], [2.0, e_taper as f64, 75.0, 0.0, 0.0]);
        assert_eq!(a.preview_route(&xo, &[], 1, false)[0], 1.0, "2-track tapered xo preview: {}", a.issues());
        assert_rails_unchanged("2-track tapered xo preview", &a.w.net, &snap2, 0.001);
        a.set_route_pick(&[e_taper as f64, 0.0, 22.0, -1.0, e_taper as f64, 1.0, 75.0, -1.0]);
        assert_eq!(a.add_route(&xo, &[], 1, false), 0, "2-track tapered xo add: {}", a.issues());
        assert_rails_kept("2-track tapered xo add", &a.w.net, &snap2, max_mm);

        // Undo and instead branch a single track out of the middle of the taper (s = 25 m)
        assert_eq!(a.undo(), 0, "{}", a.issues());
        assert_rails_kept("2-track tapered undo", &a.w.net, &snap2, max_mm);
        a.set_route_pick(&[e_taper as f64, 0.0, 25.0, -1.0, -1.0, -1.0, f64::NAN, -1.0]);
        let br = ends([2.0, e_taper as f64, 25.0, 0.0, 0.0], free(520.0, 120.0));
        assert_eq!(a.preview_route(&br, &[], 1, false)[0], 1.0, "2-track branch mid-taper preview: {}", a.issues());
        assert_rails_unchanged("2-track branch mid-taper preview", &a.w.net, &snap2, 0.001);
        a.set_route_pick(&[e_taper as f64, 0.0, 25.0, -1.0, -1.0, -1.0, f64::NAN, -1.0]);
        assert_eq!(a.add_route(&br, &[], 1, false), 0, "2-track branch mid-taper add: {}", a.issues());
        assert_rails_kept("2-track branch mid-taper add", &a.w.net, &snap2, max_mm);
    }

    // 3. Reused edge IDs & construction order: extending 4 m off 12 m after deleting an earlier edge
    //    (so new edge id < existing edge id) and constructing the newer edge first must never move the 12 m piece.
    {
        let mut a = api();
        assert_eq!(a.add_route(&ends(free(0.0, 500.0), free(300.0, 500.0)), &[], 2, false), 0, "{}", a.issues());
        let dummy = a.route_pieces[0];
        a.set_track_spacing(12.0);
        assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(300.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
        let wide = a.route_pieces[0];
        assert_eq!(a.delete_edge(dummy), 0, "{}", a.issues());
        let snap = snapshot_rails(&a.w.net, 2.0);
        let j = node_near(&a, 300.0, 0.0);
        a.set_track_spacing(4.0);
        assert_eq!(a.add_route(&ends(at_node(&a, j), free(600.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
        let narrow = a.route_pieces[0];
        assert!(narrow < wide, "reused edge id {narrow} < {wide}");
        assert_rails_kept("reused edge id extension", &a.w.net, &snap, max_mm);
        // Construct ONLY `narrow` while `wide` stays blueprint
        let snap_after = snapshot_rails(&a.w.net, 2.0);
        assert_eq!(a.construct(&[narrow], &[]), 0, "{}", a.issues());
        assert_rails_kept("construct newer tapered edge first", &a.w.net, &snap_after, max_mm);
    }

    // 4. Single-track ease split: single track easing off double track over EASE_M = 40 m, split mid-ease at s = 25 m.
    {
        let mut a = api();
        assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(300.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
        let dbl = a.route_pieces[0];
        let j = node_near(&a, 300.0, 0.0);
        a.set_route_pick(&[dbl as f64, 0.0, 300.0, -1.0, -1.0, -1.0, f64::NAN, -1.0]);
        assert_eq!(a.add_route(&ends(at_node(&a, j), free(600.0, 0.0)), &[], 1, false), 0, "{}", a.issues());
        let sgl = a.route_pieces[0];
        let snap = snapshot_rails(&a.w.net, 2.0);
        // Branch another single off `sgl` at s = 25 m (inside its 40 m ease)
        let br = ends([2.0, sgl as f64, 25.0, 0.0, 0.0], free(550.0, 140.0));
        assert_eq!(a.preview_route(&br, &[], 1, false)[0], 1.0, "single ease split preview: {}", a.issues());
        assert_rails_unchanged("single ease split preview", &a.w.net, &snap, 0.001);
        assert_eq!(a.add_route(&br, &[], 1, false), 0, "single ease split add: {}", a.issues());
        assert_rails_kept("single ease split add", &a.w.net, &snap, max_mm);
    }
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

/// T-5400: Standing invariant — drawing from any clicked outer track, inner track, shifted loose end, or dead-end
/// station aiming at open ground, a station platform, or an existing track at a different offset ALWAYS anchors both
/// preview and built track at the exact clicked rail end(s) without moving any existing rail.
#[test]
fn t5400_clicked_track_anchor_invariant() {
    // 1. Outer & inner tracks of a 4-track bundle (+6, +2, -2, -6) aiming at open ground, a station platform, and
    //    existing tracks at different offsets; plus continuing from newly drawn shifted loose ends!
    for (slot, label) in [(0usize, "outer-north"), (1, "inner-north"), (3, "outer-south")] {
        let mut a = api();
        // 4-track bundle [0..300]
        assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(300.0, 0.0)), &[], 4, false), 0, "{}", a.issues());
        let q = a.route_pieces[0];
        let j = node_near(&a, 300.0, 0.0);
        let key = a.w.net.edge_recs[q as usize].recs()[slot].key;
        let (qx, qy, _) = a.w.net.track_pos_at(q, key, a.w.net.edge_len[q as usize]);

        // Station on a separate 2-track piece [700..1100] at y=120 (node station at x=900 -> branch_end splits piece)
        assert_eq!(a.add_route(&ends(free(700.0, 120.0), free(1100.0, 120.0)), &[], 2, false), 0, "{}", a.issues());
        let e_stn = a.route_pieces[0];
        assert_eq!(a.add_station(2, e_stn, 900.0, 120.0, 120, "Stn".into()), 0, "{}", a.issues());
        let stn = node_near(&a, 900.0, 120.0);
        // Collinear 2-track station piece [800..1200] at y=0 (approaching its west loose end at x=800)
        assert_eq!(a.add_route(&ends(free(800.0, 0.0), free(1200.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
        let e_col = a.route_pieces[0];
        let col_left = node_near(&a, 800.0, 0.0);
        let col_k1 = a.w.net.edge_recs[e_col as usize].recs()[1].key;
        let (cx, cy, _) = a.w.net.track_pos_at(e_col, col_k1, 0.0);

        // 1a. Outer/inner track -> open ground (straight & angled)
        let r_open = ends(at_node(&a, j), free(500.0, qy));
        assert_anchored_route(
            &format!("{label} -> open ground straight"),
            &mut a,
            &r_open,
            Some([q as f64, key as f64, 300.0, -1.0, -1.0, -1.0, f64::NAN, -1.0]),
            1,
            &[[qx, qy]],
            Some(&[[500.0, qy]]),
        );
        let s1 = a.route_pieces[0];
        let f = a.w.net.edge_b[s1 as usize];
        let s1_key = a.w.net.edge_recs[s1 as usize].recs()[0].key;
        let s1_len = a.w.net.edge_len[s1 as usize];
        let (fx, fy, _) = a.w.net.track_pos_at(s1, s1_key, s1_len);

        // 1b. Newly drawn shifted loose end `f` -> station platform `stn` (exact reported T-5400 bug!)
        let stn_k0 = a.w.net.edge_recs[e_stn as usize].recs()[0].key;
        let r_f_stn = ends(at_node(&a, f), at_node(&a, stn));
        assert_anchored_route(
            &format!("{label} loose end -> station platform"),
            &mut a,
            &r_f_stn,
            Some([s1 as f64, s1_key as f64, s1_len, -1.0, e_stn as f64, stn_k0 as f64, 200.0, -1.0]),
            1,
            &[[fx, fy]],
            None,
        );
        assert_eq!(a.undo(), 0, "{}", a.issues());

        // 1b2. Newly drawn shifted loose end `f` -> collinear opposite-side track at x=800
        let r_f_col = ends(at_node(&a, f), at_node(&a, col_left));
        assert_anchored_route(
            &format!("{label} loose end -> collinear track"),
            &mut a,
            &r_f_col,
            Some([s1 as f64, s1_key as f64, s1_len, -1.0, e_col as f64, col_k1 as f64, 0.0, -1.0]),
            1,
            &[[fx, fy]],
            Some(&[[cx, cy]]),
        );
        assert_eq!(a.undo(), 0, "{}", a.issues());

        // 1c. Newly drawn shifted loose end `f` -> existing centered single track at a different offset
        assert_eq!(a.add_route(&ends(free(700.0, -80.0), free(900.0, -80.0)), &[], 1, false), 0, "{}", a.issues());
        let c_node = node_near(&a, 700.0, -80.0);
        let r_f_c = ends(at_node(&a, f), at_node(&a, c_node));
        assert_anchored_route(
            &format!("{label} loose end -> centered single"),
            &mut a,
            &r_f_c,
            None,
            1,
            &[[fx, fy]],
            Some(&[[700.0, -80.0]]),
        );
        assert_eq!(a.undo(), 0, "{}", a.issues());

        // 1d. Newly drawn shifted loose end `f` -> open ground (angled)
        let r_f_ang = ends(at_node(&a, f), free(650.0, fy + 40.0));
        assert_anchored_route(
            &format!("{label} loose end -> open ground angled"),
            &mut a,
            &r_f_ang,
            None,
            1,
            &[[fx, fy]],
            Some(&[[650.0, fy + 40.0]]),
        );
        assert_eq!(a.undo(), 0, "{}", a.issues());

        // 1e. Undo s1 and draw directly from bundle outer/inner track `j` -> station platform `stn`
        assert_eq!(a.undo(), 0, "{}", a.issues()); // undo centered single
        assert_eq!(a.undo(), 0, "{}", a.issues()); // undo s1
        let r_j_stn = ends(at_node(&a, j), at_node(&a, stn));
        assert_anchored_route(
            &format!("{label} direct -> station platform"),
            &mut a,
            &r_j_stn,
            Some([q as f64, key as f64, 300.0, -1.0, e_stn as f64, stn_k0 as f64, 200.0, -1.0]),
            1,
            &[[qx, qy]],
            None,
        );
    }

    // 2. Multi-track (2-track) from outer pair of a 4-track bundle (+6, +2) -> open ground, then shifted loose end ->
    //    2-track station at (+2, -2), AND direct 4-track outer pair -> 2-track station.
    {
        let mut a = api();
        assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(300.0, 0.0)), &[], 4, false), 0, "{}", a.issues());
        let q = a.route_pieces[0];
        let j = node_near(&a, 300.0, 0.0);
        let (k0, k1) = (a.w.net.edge_recs[q as usize].recs()[0].key, a.w.net.edge_recs[q as usize].recs()[1].key);
        let (q0x, q0y, _) = a.w.net.track_pos_at(q, k0, 300.0);
        let (q1x, q1y, _) = a.w.net.track_pos_at(q, k1, 300.0);

        assert_eq!(a.add_route(&ends(free(700.0, 0.0), free(1100.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
        let e_stn = a.route_pieces[0];
        let stn_left = node_near(&a, 700.0, 0.0);
        let (sk0, sk1) = (a.w.net.edge_recs[e_stn as usize].recs()[0].key, a.w.net.edge_recs[e_stn as usize].recs()[1].key);
        let (s0x, s0y, _) = a.w.net.track_pos_at(e_stn, sk0, 0.0);
        let (s1x, s1y, _) = a.w.net.track_pos_at(e_stn, sk1, 0.0);

        // 2a. 4->2 outer pair -> open ground
        let r_42_open = ends(at_node(&a, j), free(500.0, (q0y + q1y) * 0.5));
        assert_anchored_route(
            "4->2 outer pair -> open ground",
            &mut a,
            &r_42_open,
            Some([q as f64, k0 as f64, 300.0, k1 as f64, -1.0, -1.0, f64::NAN, -1.0]),
            2,
            &[[q0x, q0y], [q1x, q1y]],
            None,
        );
        let d1 = a.route_pieces[0];
        let f = a.w.net.edge_b[d1 as usize];
        let (dk0, dk1) = (a.w.net.edge_recs[d1 as usize].recs()[0].key, a.w.net.edge_recs[d1 as usize].recs()[1].key);
        let (f0x, f0y, _) = a.w.net.track_pos_at(d1, dk0, a.w.net.edge_len[d1 as usize]);
        let (f1x, f1y, _) = a.w.net.track_pos_at(d1, dk1, a.w.net.edge_len[d1 as usize]);

        // 2b. Shifted 2-track loose end -> centered 2-track piece at different offset
        let r_d1_stn = ends(at_node(&a, f), at_node(&a, stn_left));
        assert_anchored_route(
            "shifted 2-track loose end -> centered 2-track",
            &mut a,
            &r_d1_stn,
            None,
            2,
            &[[f0x, f0y], [f1x, f1y]],
            Some(&[[s0x, s0y], [s1x, s1y]]),
        );
        assert_eq!(a.undo(), 0, "{}", a.issues());
        assert_eq!(a.undo(), 0, "{}", a.issues());

        // 2c. Direct 4->2 outer pair -> centered 2-track piece
        let r_42_stn = ends(at_node(&a, j), at_node(&a, stn_left));
        assert_anchored_route(
            "4->2 outer pair direct -> centered 2-track",
            &mut a,
            &r_42_stn,
            Some([q as f64, k0 as f64, 300.0, k1 as f64, -1.0, -1.0, f64::NAN, -1.0]),
            2,
            &[[q0x, q0y], [q1x, q1y]],
            Some(&[[s0x, s0y], [s1x, s1y]]),
        );
    }

    // 3. Dead-end station (`end_station_shift`) outer track -> open ground & existing track
    {
        let mut a = api();
        assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(300.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
        let e = a.route_pieces[0];
        let end_n = node_near(&a, 300.0, 0.0);
        assert_eq!(a.add_station(1, end_n, 300.0, 0.0, 120, "Term".into()), 0, "{}", a.issues());
        let k0 = a.w.net.edge_recs[e as usize].recs()[0].key;
        let (_, q0y, _) = a.w.net.track_pos_at(e, k0, a.w.net.edge_len[e as usize]);
        // Preview & build single track off slot 0 of the dead-end station to open ground
        a.set_route_pick(&[e as f64, k0 as f64, 300.0, -1.0, -1.0, -1.0, f64::NAN, -1.0]);
        let pv = a.preview_route(&ends(at_node(&a, end_n), free(500.0, q0y)), &[], 1, false);
        assert_eq!(pv[0], 1.0, "dead-end station preview: {}", a.issues());
        let polys = preview_polylines(&pv, &a.preview_speeds);
        let y_start = polys[0][0][1];
        assert!((y_start - q0y).abs() / a.w.net.k_at(q0y) * 100.0 <= 1.5, "dead-end station preview start y={y_start} expected {q0y}");
        a.set_route_pick(&[e as f64, k0 as f64, 300.0, -1.0, -1.0, -1.0, f64::NAN, -1.0]);
        assert_eq!(a.add_route(&ends(at_node(&a, end_n), free(500.0, q0y)), &[], 1, false), 0, "{}", a.issues());
        let s_out = a.route_pieces[0];
        let sk = a.w.net.edge_recs[s_out as usize].recs()[0].key;
        let (_, by, _) = a.w.net.track_pos_at(s_out, sk, 0.0);
        assert!((by - q0y).abs() / a.w.net.k_at(q0y) * 100.0 <= 1.5, "dead-end station built start y={by} expected {q0y}");
    }
}

/// T-5403: Save/reload and frame-conversion round-trip invariant — split and tapered rails with stored `TrackEase`
/// stay within 1 mm across save/reload (and idempotently re-encode byte-for-byte with 0 unread).
#[test]
fn t5403_track_ease_save_reload_invariant() {
    let max_mm = 1.0;

    let assert_roundtrip = |label: &str, a: &TrackApi| -> Vec<u8> {
        let before = snapshot_rails(&a.w.net, 2.0);
        let bytes = a.save();
        assert!(bytes.windows(4).any(|w| w == b"LTE2"), "{label}: LTE2 block must be written");
        assert_eq!(TrackApi::save_unread(&bytes), 0, "{label}: 0 unread on reload");
        let mut b = api();
        assert!(b.load(&bytes), "{label}: reload succeeded");
        assert_rails_unchanged(&format!("{label} save/reload"), &b.w.net, &before, max_mm);
        assert_eq!(b.save(), bytes, "{label}: re-save is byte-identical");
        // Coordinate frame round-trip orig -> Lcc -> Merc -> orig preserves tapered/split rails within 2 mm (1 mm node quant).
        let orig_frame = a.w.net.frame_kind;
        let lcc = crate::track::save::convert_frame(&bytes, crate::track::frame::FrameKind::Lcc).unwrap();
        let merc = crate::track::save::convert_frame(&lcc, crate::track::frame::FrameKind::Merc).unwrap();
        let back_frame = crate::track::save::convert_frame(&merc, orig_frame).unwrap();
        let mut c = api();
        assert!(c.load(&back_frame), "{label}: frame round-trip reload succeeded");
        assert_rails_unchanged(&format!("{label} convert_frame round-trip"), &c.w.net, &before, 2.0);
        bytes
    };

    // 1. Wide-to-narrow 4-track piece split mid-taper by two crossovers (including at joint k == 3).
    {
        let mut a = api();
        a.set_track_spacing(10.0);
        assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(300.0, 0.0)), &[], 4, false), 0, "{}", a.issues());
        a.set_track_spacing(8.0);
        assert_eq!(a.add_route(&ends(free(440.0, 0.0), free(740.0, 0.0)), &[], 4, false), 0, "{}", a.issues());
        a.set_track_spacing(4.0);
        let n_a = node_near(&a, 300.0, 0.0);
        let n_b = node_near(&a, 440.0, 0.0);
        assert_eq!(a.add_route(&ends(at_node(&a, n_a), at_node(&a, n_b)), &[], 4, false), 0, "{}", a.issues());
        let e_mid = a.route_pieces[0];
        a.set_route_pick(&[e_mid as f64, 0.0, 22.0, -1.0, e_mid as f64, 1.0, 70.0, -1.0]);
        let xo1 = ends([2.0, e_mid as f64, 22.0, 0.0, 0.0], [2.0, e_mid as f64, 70.0, 0.0, 0.0]);
        assert_eq!(a.add_route(&xo1, &[], 1, false), 0, "{}", a.issues());
        let right_piece = (0..a.w.net.edge_count() as u32)
            .find(|&e| a.w.net.edge_ok(e) && a.w.net.edge_tracks[e as usize] == 4 && a.w.net.edge_b[e as usize] == n_b)
            .expect("right tapered piece meeting n_b");
        let rlen = a.w.net.edge_len[right_piece as usize];
        let s_start = 22.0_f64.min(rlen * 0.35);
        a.set_route_pick(&[right_piece as f64, 2.0, s_start, -1.0, right_piece as f64, 3.0, rlen, -1.0]);
        let xo2 = ends([2.0, right_piece as f64, s_start, 0.0, 0.0], at_node(&a, n_b));
        assert_eq!(a.add_route(&xo2, &[], 1, false), 0, "{}", a.issues());

        let bytes = assert_roundtrip("4-track split tapered", &a);

        // Sanity: stripping the stored records (`LTE2`; simulating a LEVEL 69 load) still loads cleanly with 0 unread,
        // and would have moved the split mid-taper rails by > 10 mm without them.
        let lte_pos = bytes.windows(4).rposition(|w| w == b"LTE2").unwrap();
        let legacy = &bytes[..lte_pos];
        assert_eq!(TrackApi::save_unread(legacy), 0, "stripped LEVEL 69 save has 0 unread");
        let mut old = api();
        assert!(old.load(legacy), "stripped LEVEL 69 save loads cleanly");
        let before = snapshot_rails(&a.w.net, 2.0);
        let after_old = snapshot_rails(&old.w.net, 2.0);
        let mut worst_mm = 0.0f64;
        for (_, _, pts) in &before {
            for &[px, py] in pts {
                let best = after_old.iter().map(|(_, _, apts)| dist_to([px, py], apts)).fold(f64::INFINITY, f64::min);
                worst_mm = worst_mm.max(best / old.w.net.k_at(py) * 1000.0);
            }
        }
        assert!(worst_mm > 10.0, "test must genuinely depend on the stored records (got {worst_mm:.2} mm without LTE2)");
    }

    // 2. Tapered 2-track (12 m -> 4 m) split mid-taper by a crossover and a single-track branch.
    {
        let mut a = api();
        a.set_track_spacing(12.0);
        assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(300.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
        let n_j = node_near(&a, 300.0, 0.0);
        a.set_track_spacing(4.0);
        assert_eq!(a.add_route(&ends(at_node(&a, n_j), free(420.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
        let e_taper = a.route_pieces[0];
        a.set_route_pick(&[e_taper as f64, 0.0, 22.0, -1.0, e_taper as f64, 1.0, 75.0, -1.0]);
        let xo = ends([2.0, e_taper as f64, 22.0, 0.0, 0.0], [2.0, e_taper as f64, 75.0, 0.0, 0.0]);
        assert_eq!(a.add_route(&xo, &[], 1, false), 0, "{}", a.issues());
        assert_roundtrip("2-track 12m->4m split tapered", &a);
    }

    // 3. Reused lower edge ID extension + out-of-order construction (pinned TrackEase on newer piece).
    {
        let mut a = api();
        assert_eq!(a.add_route(&ends(free(0.0, 500.0), free(300.0, 500.0)), &[], 2, false), 0, "{}", a.issues());
        let dummy = a.route_pieces[0];
        a.set_track_spacing(12.0);
        assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(300.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
        assert_eq!(a.delete_edge(dummy), 0, "{}", a.issues());
        let j = node_near(&a, 300.0, 0.0);
        a.set_track_spacing(4.0);
        assert_eq!(a.add_route(&ends(at_node(&a, j), free(600.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
        let narrow = a.route_pieces[0];
        assert_eq!(a.construct(&[narrow], &[]), 0, "{}", a.issues());
        assert_roundtrip("reused edge id pinned ease", &a);
    }

    // 4. Single-track ease split mid-ease (s = 25 m < EASE_M): single track easing from double's north rail (+2 m)
    //    onto a bare node on the centre line (0 m) over EASE_M = 40 m, then split mid-ease at x = 325 m (s = 25 m).
    {
        let mut a = api();
        assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(300.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
        let j = node_near(&a, 300.0, 0.0);
        let k = a.w.net.k_at(0.0);
        let bare = a.w.net.alloc_node();
        a.w.apply(Op::Node { id: bare, data: Some(NodeData { x: 600.0, y: 0.0, level: Lv::of(0), flying: false }) }).unwrap();
        a.set_route_join(&[300.0, 2.0 * k, f64::NAN, f64::NAN]);
        assert_eq!(a.add_route(&ends(at_node(&a, j), at_node(&a, bare)), &[], 1, false), 0, "{}", a.issues());
        let sgl = a.route_pieces[0];
        let br = ends([2.0, sgl as f64, 325.0, 0.0, 0.0], free(550.0, 140.0));
        assert_eq!(a.add_route(&br, &[], 1, false), 0, "{}", a.issues());
        assert_roundtrip("single-track mid-ease split", &a);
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
        let offs_a = a.w.net.slot_offs_at(stn_a, len_a);
        let offs_b = a.w.net.slot_offs_at(stn_b, 0.0);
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
            for (g, w) in a.w.net.slot_offs_at(conn, 0.0).iter().zip(a.w.net.slot_offs_at(stn_a, len_a)) {
                assert!((g - w).abs() < 1e-3, "{label}: start mismatch {g} vs {w}");
            }
            for (g, w) in a.w.net.slot_offs_at(conn, clen).iter().zip(a.w.net.slot_offs_at(stn_b, 0.0)) {
                assert!((g - w).abs() < 1e-3, "{label}: end mismatch {g} vs {w}");
            }
        }
        assert!(a.preview_member(), "{label}: preview emits separate member rails");

        let conn = a.route_pieces[0];
        let conn_len = a.w.net.edge_len[conn as usize];
        let mid_offs = a.w.net.slot_offs_at(conn, conn_len * 0.5);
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
        let mid_offs = a.w.net.slot_offs_at(conn, conn_len * 0.5);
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
        assert_eq!(a.add_station(1, na, 400.0, 0.0, 200, "DeadEnd".into()), 0, "{}", a.issues());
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

/// T-5418b: a network for the split properties: 0 a 12 m double tapering to 4 m, 1 a single
/// easing off the end of a double (its join's end stored when set), 2 a shallow ~400 m single branching off a double,
/// 3 a 4-track piece under a spread station, 4 a single easing off the end of a double into a 150 m curve.
/// Returns the piece the case is about.
fn t5418_scene(kind: usize) -> (TrackApi, u32) {
    let mut a = api();
    let e = match kind {
        1 | 4 => {
            assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(300.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
            let dbl = a.route_pieces[0];
            let j = node_near(&a, 300.0, 0.0);
            a.set_route_pick(&[dbl as f64, 0.0, 300.0, -1.0, -1.0, -1.0, f64::NAN, -1.0]);
            let (to, pis) = if kind == 1 { (free(600.0, 0.0), vec![]) } else { (free(560.0, 260.0), vec![420.0, 0.0, 150.0, 0.0]) };
            assert_eq!(a.add_route(&ends(at_node(&a, j), to), &pis, 1, false), 0, "{}", a.issues());
            let sgl = a.route_pieces[0];
            t5418_side_joined(&mut a, sgl, j, crate::track::tracks::Join::Left);
            sgl
        }
        0 => {
            a.set_track_spacing(12.0);
            assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(300.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
            let j = node_near(&a, 300.0, 0.0);
            a.set_track_spacing(4.0);
            assert_eq!(a.add_route(&ends(at_node(&a, j), free(420.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
            a.route_pieces[0]
        }
        2 => {
            // a single leaving the middle of a double, its end joined to the south track (right, looking out along it as it
            // heads south-east)
            assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(1000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
            let main = a.route_pieces[0];
            assert_eq!(t5418_split(&mut a, main, 500.0), 0, "{}", a.issues());
            let m = node_near(&a, 500.0, 0.0);
            assert_eq!(a.add_route(&ends(at_node(&a, m), free(900.0, -22.0)), &[], 1, false), 0, "{}", a.issues());
            let br = a.route_pieces[0];
            t5418_side_joined(&mut a, br, m, crate::track::tracks::Join::Right);
            br
        }
        _ => {
            assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(300.0, 0.0)), &[], 4, false), 0, "{}", a.issues());
            let e = a.route_pieces[0];
            assert_eq!(a.add_station_as(3, e, 150.0, 0.0, 200, "StnA".into(), 4, 2, 150.0, 0.0), 0, "{}", a.issues());
            (0..a.w.net.edge_count() as u32).filter(|&x| a.w.net.edge_ok(x)).max_by(|&p, &q| a.w.net.edge_len[p as usize].total_cmp(&a.w.net.edge_len[q as usize])).unwrap()
        }
    };
    (a, e)
}

/// Single `e` on its centre line, its end at node `n` joined to the `side` track of the double across (`Join::Left` /
/// `Join::Right`), set as an edit, which stores that end where it meets the double.
fn t5418_side_joined(a: &mut TrackApi, e: u32, n: u32, side: crate::track::tracks::Join) {
    let mut d = a.w.net.edge_data(e).unwrap();
    d.tracks.recs_mut()[0].off = None;
    d.tracks.set_join(if d.a == n { 0 } else { 1 }, side);
    // (clearing `off` moves the laid single onto its centre line on purpose, 136.7 cm in scene 1; `set_join` alone moves no rail)
    a.unchecked(|a| a.w.apply(Op::Batch(Op::lay(e, d).to_vec())).unwrap());
}

/// Add a point on piece `e` at chainage `s` (an `Op::Split`, one undoable edit).
fn t5418_split(a: &mut TrackApi, e: u32, s: f64) -> u32 {
    let (x, y, _) = crate::track::geom::pos_at(a.w.net.edge_pieces(e), s);
    a.add_point(e, x, y)
}

fn t5418_records(a: &TrackApi) -> Vec<(u32, Vec<crate::track::tracks::TrackEase>)> {
    (0..a.w.net.edge_count() as u32).filter(|&e| a.w.net.edge_ok(e)).map(|e| (e, a.w.net.edge_recs[e as usize].eases().to_vec())).collect()
}

/// T-5418b property (notes/T-5418.md §4 b1, b2): on tapered doubles, eased singles, a branch single and a spread 4-track
/// piece, any sequence of splits at random chainage moves no rail by more than 1 mm; the halves' records joined back
/// (`lateral::concat`) give the drawn profile before the split with no more records; undo restores every record bitwise.
#[test]
fn t5418_split_join_never_moves_rails() {
    use crate::track::lateral::{concat, ease_sum, Part};
    let mut seed = 0x5418u64;
    let mut rnd = move || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (seed >> 33) as f64 / (1u64 << 31) as f64
    };
    let scenes: Vec<(TrackApi, u32)> = (0..4).map(t5418_scene).collect();
    for case in 0..48 {
        let kind = case % 4;
        let (mut a, focus) = if case < 4 { (TrackApi::new(-73.985, 40.758, true), scenes[kind].1) } else { t5418_scene(kind) };
        if case < 4 {
            a.set_cash(1e9);
            assert!(a.load(&scenes[kind].0.save()), "scene {kind} reloads");
        }
        let (recs0, snap0) = (t5418_records(&a), snapshot_rails(&a.w.net, 2.0));
        let mut done = 0;
        for step in 0..1 + (rnd() * 3.0) as usize {
            let live: Vec<u32> = (0..a.w.net.edge_count() as u32).filter(|&e| a.w.net.edge_ok(e) && a.w.net.edge_len[e as usize] > 6.0).collect();
            // (every other step on the piece the case is about, or a half of it)
            let e = if step % 2 == 0 && a.w.net.edge_ok(focus) { focus } else { live[(rnd() * live.len() as f64) as usize % live.len()] };
            let len = a.w.net.edge_len[e as usize];
            let s = 2.0 + rnd() * (len - 4.0);
            let (before, eff) = (snapshot_rails(&a.w.net, 2.0), a.w.net.edge_recs[e as usize].eases().to_vec());
            let was: Vec<u32> = (0..a.w.net.edge_count() as u32).filter(|&x| a.w.net.edge_ok(x)).collect();
            if t5418_split(&mut a, e, s) != 0 {
                continue;
            }
            done += 1;
            let label = format!("case {case} (scene {kind}) step {step}: split {e} at {s:.2} of {len:.2}");
            assert_rails_kept(&label, &a.w.net, &before, 1.0);
            let net = &a.w.net;
            let Some(e2) = (0..net.edge_count() as u32).find(|&x| net.edge_ok(x) && !was.contains(&x)) else { continue };
            let (l1, l2) = (net.edge_len[e as usize], net.edge_len[e2 as usize]);
            let joined = concat(&[
                Part { eases: net.edge_recs[e as usize].eases(), len: l1, start: 0.0, flip: false, keys: vec![] },
                Part { eases: net.edge_recs[e2 as usize].eases(), len: l2, start: l1, flip: net.edge_b[e2 as usize] == net.edge_b[e as usize], keys: vec![] },
            ]);
            assert!(joined.len() <= eff.len(), "{label}: joined back to {joined:?} from {eff:?}");
            for r in net.edge_recs[e as usize].recs() {
                for k in 0..=(l1 + l2) as usize {
                    let s = k as f64;
                    let (got, want) = (ease_sum(&joined, r.key, s), ease_sum(&eff, r.key, s));
                    assert!((got - want).abs() < 1e-3, "{label}: key {} at {s}: joined {got} vs before {want}", r.key);
                }
            }
        }
        for _ in 0..done {
            assert_eq!(a.undo(), 0, "{}", a.issues());
        }
        assert_eq!(t5418_records(&a), recs0, "case {case}: undo restores the records bitwise");
        assert_rails_kept(&format!("case {case}: undo"), &a.w.net, &snap0, 1.0);
    }
}

/// Piece `e` drawn the other way (one edit): its ends and PIs swapped, its tracks seen from the other end and their
/// records flipped (`TrackEase::flipped`), so no rail moves.
fn t5427_reverse(a: &mut TrackApi, e: u32) {
    let len = a.w.net.edge_len[e as usize];
    let mut d = a.w.net.edge_data(e).unwrap();
    let eases: Vec<_> = d.tracks.eases().iter().map(|r| r.flipped(len)).collect();
    d.pis.reverse();
    std::mem::swap(&mut d.a, &mut d.b);
    d.tracks = d.tracks.reversed();
    d.tracks.set_eases(eases);
    assert_eq!(a.run(lay_piece(&a.w.net, e, d)), 0, "{}", a.issues());
}

/// T-5427 property: a split is undone by a join. On every `t5418_scene` (tapered double, eased single, held single,
/// spread 4-track piece, eased single into a curve), after 1-3 splits at random chainage and some halves drawn the other
/// way, every joint a split made is joinable whatever records its halves store and whichever ways they run; the joins
/// (`unjoin_near`, one joint at a time or the whole run in one call) give the network its pieces again, every earlier
/// rail sample within 1 mm of a rail, no piece storing more records than it drew before; undoing the joins restores
/// every record bitwise and redoing them gives the joined records again.
#[test]
fn t5427_eased_split_then_join_is_the_piece() {
    let live = |a: &TrackApi| (0..a.w.net.edge_count() as u32).filter(|&e| a.w.net.edge_ok(e)).collect::<Vec<u32>>();
    let ending_at = |a: &TrackApi, n: u32| live(a).into_iter().find_map(|e| (0..2).find(|&k| a.w.net.end_node(e, k) == n).map(|k| (e, k as usize)));
    let (mut eased_joins, mut flipped_joins, mut runs_joined) = (0, 0, 0);
    for case in 0..40 {
        let mut seed = 0x5427u64 ^ ((case as u64) << 16);
        let mut rnd = move || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 33) as f64 / (1u64 << 31) as f64
        };
        let kind = case % 5;
        let (mut a, focus) = t5418_scene(kind);
        let (pieces, snap) = (live(&a).len(), snapshot_rails(&a.w.net, 2.0));
        let drawn: usize = live(&a).iter().map(|&e| a.w.net.edge_recs[e as usize].eases().len()).sum();
        let (nodes0, edges0) = ((0..a.w.net.node_count() as u32).filter(|&n| a.w.net.node_ok(n)).collect::<Vec<u32>>(), live(&a));
        for step in 0..1 + (rnd() * 3.0) as usize {
            let long: Vec<u32> = live(&a).into_iter().filter(|&e| a.w.net.edge_len[e as usize] > 6.0).collect();
            let e = if step % 2 == 0 && a.w.net.edge_ok(focus) { focus } else { long[(rnd() * long.len() as f64) as usize % long.len()] };
            let s = 2.0 + rnd() * (a.w.net.edge_len[e as usize] - 4.0);
            // (a split refused, as one too near a node, leaves nothing to join)
            t5418_split(&mut a, e, s);
        }
        let label = format!("case {case} (scene {kind})");
        // halves the splits made, drawn the other way (none by a platform, whose sides go by the piece's direction)
        let net = &a.w.net;
        let clear = |e: u32| net.platforms_on(e, 0.0).is_empty() && (0..2).all(|k| net.platform_len(net.end_node(e, k)) == 0);
        let turn: Vec<u32> = live(&a).into_iter().filter(|&e| !edges0.contains(&e) && clear(e)).filter(|_| rnd() < 0.5).collect();
        for e in turn {
            t5427_reverse(&mut a, e);
        }
        assert_rails_kept(&format!("{label}: halves turned"), &a.w.net, &snap, 1.0);
        let joints = |a: &TrackApi| (0..a.w.net.node_count() as u32).filter(|&n| a.w.net.node_ok(n) && !nodes0.contains(&n)).collect::<Vec<u32>>();
        let (split_recs, split_snap) = (t5418_records(&a), snapshot_rails(&a.w.net, 2.0));
        let mut edits = 0;
        // every other case joins a whole run of joints in one call, reaching past all of them from a piece's middle
        if case % 2 == 1 {
            if let Some((e, _)) = joints(&a).first().and_then(|&n| ending_at(&a, n)) {
                let before = joints(&a).len();
                let (ops, _) = a.w.unjoin_near(e, a.w.net.edge_len[e as usize] / 2.0, 1e6).unwrap_or_else(|| panic!("{label}: the run joins"));
                assert_eq!(a.run(Op::Batch(ops)), 0, "{label}: {}", a.issues());
                edits += 1;
                runs_joined += usize::from(before - joints(&a).len() > 1);
                assert!(nodes0.iter().all(|&n| a.w.net.node_ok(n)), "{label}: a run joins only the joints the splits made");
            }
        }
        for n in joints(&a) {
            let (e, end) = ending_at(&a, n).expect("a piece ends at the joint");
            let net = &a.w.net;
            let (o, which) = net.joint_joinable(e, end).unwrap_or_else(|| panic!("{label}: the split joint {n} is joinable"));
            eased_joins += usize::from(!net.edge_recs[e as usize].eases().is_empty() || !net.edge_recs[o as usize].eases().is_empty());
            flipped_joins += usize::from(end == which as usize);
            let s = if end == 0 { 0.0 } else { net.edge_len[e as usize] };
            let (ops, _) = a.w.unjoin_near(e, s, 0.01).unwrap_or_else(|| panic!("{label}: joint {n} joins"));
            assert_eq!(a.run(Op::Batch(ops)), 0, "{label}: {}", a.issues());
            edits += 1;
        }
        let joined = format!("{label} joined back");
        assert_eq!(live(&a).len(), pieces, "{joined}: the pieces are those before the splits");
        assert_rails_kept(&joined, &a.w.net, &snap, 1.0);
        let stored: usize = live(&a).iter().map(|&e| a.w.net.edge_recs[e as usize].eases().len()).sum();
        assert!(stored <= drawn, "{joined}: {stored} records stored, {drawn} drawn before");
        let joined_recs = t5418_records(&a);
        for _ in 0..edits {
            assert_eq!(a.undo(), 0, "{}", a.issues());
        }
        assert_eq!(t5418_records(&a), split_recs, "{label}: undoing the joins restores the records bitwise");
        assert_rails_kept(&format!("{label}: joins undone"), &a.w.net, &split_snap, 1.0);
        for _ in 0..edits {
            assert_eq!(a.redo(), 0, "{}", a.issues());
        }
        assert_eq!(t5418_records(&a), joined_recs, "{label}: redoing the joins gives the joined records");
    }
    assert!(eased_joins > 0 && flipped_joins > 0 && runs_joined > 0, "joins across eased halves {eased_joins}, head to head {flipped_joins}, runs in one call {runs_joined}");
}

pub(super) fn t5427_bumps(a: &mut TrackApi, e: u32, per: usize, k: usize) {
    use crate::track::lateral::{q, Shape, TrackEase};
    let mut d = a.w.net.edge_data(e).unwrap();
    let eases = d.tracks.recs().iter().flat_map(|r| (0..per).map(move |i| {
        let x = 100.0 + 35.0 * i as f64;
        TrackEase { win: [q(x), q(x + 30.0)], ..TrackEase::from_m(r.key, [0.001 * (1 + i + k * per) as f64, 0.0], [x + 10.0, 0.0], [10.0, 0.0], Shape::Smooth) }
    })).collect();
    d.tracks.set_eases(eases);
    // T-6583: The fixture replaces stored eases.
    assert_eq!(a.run(Op::Edge { id: e, data: Some(d) }), 0, "{}", a.issues());
}

/// T-5427: a joint whose pieces' records would not fit on one piece (`lateral::MAX_RECS`) is not joinable, so
/// `unjoin_near` leaves it and a station is still placed across it (no `PlatformRoom`); with one record fewer a track
/// the joint is joinable and the station joins it away.
#[test]
fn t5427_overfull_joint_is_not_joinable() {
    use crate::track::lateral::MAX_RECS;
    for per in [MAX_RECS / 2, MAX_RECS / 2 + 1] {
        let mut a = api();
        a.allow_invariant_breaks();
        assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(1000.0, 0.0)), &[], 1, false), 0, "{}", a.issues());
        let e = a.route_pieces[0];
        assert_eq!(t5418_split(&mut a, e, 500.0), 0, "{}", a.issues());
        let halves: Vec<u32> = (0..a.w.net.edge_count() as u32).filter(|&x| a.w.net.edge_ok(x)).collect();
        assert_eq!(halves.len(), 2);
        // small distinct bumps in each half's middle, clear of the station and of each other
        for (k, &h) in halves.iter().enumerate() {
            t5427_bumps(&mut a, h, per, k);
        }
        let fits = 2 * per <= MAX_RECS;
        let n = node_near(&a, 500.0, 0.0);
        let (h, end) = halves.iter().find_map(|&h| (0..2).find(|&k| a.w.net.end_node(h, k) == n).map(|k| (h, k as usize))).unwrap();
        assert_eq!(a.w.net.joint_joinable(h, end).is_some(), fits, "{per} records a track on each half");
        assert_eq!(a.w.unjoin_near(h, if end == 0 { 0.0 } else { a.w.net.edge_len[h as usize] }, 0.01).is_some(), fits, "{per} records");
        // single-platform so `with_loops` does not cut the eases off into outer pieces before the joint check
        a.set_station_one(&[500.0, 0.0]);
        assert_eq!(a.add_station(2, h, 500.0, 0.0, 100, "S".into()), 0, "{per} records: {}", a.issues());
        assert!(!a.issue_kinds().contains("PlatformRoom"), "{per} records: {}", a.issue_kinds());
        // R1: station placement never joins pieces, so the joint stays in both cases while `joint_joinable`/`unjoin_near` above distinguish `fits`
        let net = &a.w.net;
        let joint = (0..net.node_count() as u32).any(|m| net.node_ok(m) && net.node_ports[m as usize].n == 2 && (net.node_x[m as usize] - 500.0).hypot(net.node_y[m as usize]) < 1.0);
        assert!(joint, "{per} records: the joint stays under the platform (R1)");
    }
}

/// T-5474 (R7): an edit that sets a piece's records itself (here half its end's ease) stores them as given, nothing laid
/// on top (it marks nothing laid, `Op::Laid`), and the single keeps its rail wherever it is split.
#[test]
fn t5474_set_records_are_stored_as_given() {
    use crate::track::lateral::{Shape, TrackEase};
    let (mut a, sgl) = t5418_scene(1);
    a.allow_invariant_breaks();
    let t = a.w.net.piece_tracks(sgl).next().unwrap();
    let (own, ends) = (a.w.net.track(t).off as f64, a.w.net.track_end_offs(t));
    let near_a = a.w.net.edge_a[sgl as usize] == node_near(&a, 300.0, 0.0);
    let d0 = ends[if near_a { 0 } else { 1 }] - own;
    assert!(d0.abs() > 0.5, "the single's end is drawn onto the double's track: {ends:?} off {own}");
    let mut d = a.w.net.edge_data(sgl).unwrap();
    let len = a.w.net.edge_len[sgl as usize];
    let half = if near_a {
        TrackEase::from_m(d.tracks.recs()[0].key, [d0 / 2.0, 0.0], [0.0, len], [40.0, 0.0], Shape::Smooth)
    } else {
        TrackEase::from_m(d.tracks.recs()[0].key, [0.0, d0 / 2.0], [0.0, len], [0.0, 40.0], Shape::Smooth)
    };
    d.tracks.set_eases(vec![half]);
    // T-6583: The fixture replaces stored eases.
    a.w.apply(Op::Edge { id: sgl, data: Some(d) }).unwrap();
    let net = &a.w.net;
    let len = net.edge_len[sgl as usize];
    assert_eq!(net.edge_recs[sgl as usize].eases(), &[half][..], "stored as given");
    assert!((net.track_end_offs(t)[if near_a { 0 } else { 1 }] - own - d0 / 2.0).abs() < 1e-3, "half way to the double's track");
    let snap = snapshot_rails(&a.w.net, 2.0);
    for s in [10.0, 30.0, 60.0] {
        assert_eq!(t5418_split(&mut a, sgl, if near_a { s } else { len - s }), 0, "{}", a.issues());
        assert_rails_kept(&format!("extra split at {s}"), &a.w.net, &snap, 1.0);
        assert_eq!(a.undo(), 0, "{}", a.issues());
    }
}

/// T-5578 (R4, R6): every end an edit lays meets the rail across its node (`end_eases` over every piece owes nothing),
/// also where the edit cuts a piece and lays its parts again in one batch, the parts carrying the records the cut sliced
/// off the piece's eased end: passing tracks on either double of a joint where one double eases into the other's
/// spacing, the station 40 to 80 m from the joint.
#[test]
fn t5578_cut_and_laid_parts_meet_at_every_end() {
    let all = |a: &TrackApi| (0..a.w.net.edge_count() as u32).collect::<Vec<u32>>();
    let meets = |a: &TrackApi, label: &str| {
        let owed = a.w.net.end_eases(&crate::track::ends::LaidEnds::of(&all(a)));
        assert!(owed.is_empty(), "{label}: ends left unmet: {owed:?}");
    };
    let station = |a: &TrackApi| (0..a.w.net.node_count() as u32).find(|&n| a.w.net.node_ok(n) && a.w.net.platform_len(n) > 0);
    // passing tracks laid; a cut part laid again carrying records sliced off its piece
    let scene = || {
        let mut a = api();
        a.set_track_spacing(12.0);
        assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(300.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
        let j = node_near(&a, 300.0, 0.0);
        a.set_track_spacing(4.0);
        assert_eq!(a.add_route(&ends(at_node(&a, j), free(540.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
        a
    };
    let (mut laid, mut carried, mut refused) = (0, false, vec![]);
    let a0 = scene();
    let j = node_near(&a0, 300.0, 0.0);
    let eased: Vec<u32> = all(&a0).into_iter().filter(|&e| a0.w.net.edge_ok(e) && !a0.w.net.edge_recs[e as usize].eases().is_empty()).collect();
    assert!(!eased.is_empty(), "a piece's end is eased");
    for &e in &eased {
        for s in [40.0, 50.0, 60.0, 80.0] {
            if s > a0.w.net.edge_len[e as usize] / 2.0 {
                continue;
            }
            let place = |a: &mut TrackApi| {
                let len = a.w.net.edge_len[e as usize];
                let from_a = a.w.net.edge_a[e as usize] == j;
                let (x, y, _) = crate::track::geom::pos_at(a.w.net.edge_pieces(e), if from_a { s } else { len - s });
                (a.add_station(2, e, x, y, 60, "Stn".into()) == 0).then(|| station(a)).flatten()
            };
            let label = format!("piece {e}, station {s} m from the joint");
            let mut a = scene();
            meets(&a, &format!("{label}, before"));
            let Some(m) = place(&mut a) else {
                refused.push(format!("{label}: {}", a.issues()));
                continue;
            };
            meets(&a, &format!("{label}, station placed"));
            // the reproduction: the passing tracks' edit lays a cut part again with its sliced records
            let mut b = scene();
            let n = place(&mut b).unwrap();
            let (ops, _) = b.w.passing_ops(n, false).unwrap();
            let cut: Vec<u32> = ops.iter().flat_map(|o| if let Op::Split { edge, new_edge, .. } = o { vec![*edge, *new_edge] } else { vec![] }).collect();
            carried |= ops.iter().any(|o| matches!(o, Op::Edge { id, data: Some(d) } if cut.contains(id) && d.tracks.n() == 4 && !d.tracks.eases().is_empty()));
            if a.add_passing_tracks(&[m]) != 0 {
                refused.push(format!("{label}, passing tracks: {}", a.issues()));
                continue;
            }
            laid += 1;
            meets(&a, &format!("{label}, passing tracks"));
        }
    }
    assert!(carried, "a cut part laid again carries the records sliced off its piece");
    assert!(laid >= 2, "passing tracks laid {laid}: {refused:?}");
}

/// T-5596 (R6): lengthening a loop station doubles the single beyond the loop's ends and joins those stretches into the
/// loop's piece in one edit. The loop's new ends meet the single across them (`end_eases` over every piece owes
/// nothing), and its rails run on unbroken through where its old ends were: the ramps there that met the single go, and
/// the new ends' ramps replace, not stack on, any at those ends. By less than a ramp's length each side (80 and 120 m)
/// and by more (200 m).
#[test]
fn t5596_lengthened_loop_meets_at_its_new_ends_and_runs_on_unbroken() {
    let meets = |a: &TrackApi, label: &str| {
        let all: Vec<u32> = (0..a.w.net.edge_count() as u32).collect();
        let owed = a.w.net.end_eases(&crate::track::ends::LaidEnds::of(&all));
        assert!(owed.is_empty(), "{label}: ends left unmet: {owed:?}");
    };
    for platform in [80, 120, 200] {
        let mut s = crate::track::wasm::test_util::scenes::single_loop();
        meets(&s.a, "the loop the station tool laid");
        let was = s.a.w.net.edge_len[s.loop_piece as usize];
        let name = s.a.w.net.station_name(s.loop_station).to_string();
        assert_eq!(s.a.set_station_props(s.loop_station, platform, name), 0, "lengthened to {platform} m: {}", s.a.issues());
        let net = &s.a.w.net;
        let (e, _) = net.anchor_of(s.loop_station).expect("Loop stands on its piece");
        let len = net.edge_len[e as usize];
        assert!(net.edge_tracks[e as usize] == 2 && len > was + 10.0, "{platform} m: the loop's double took in the doubled single ({was} -> {len} m)");
        meets(&s.a, &format!("the loop lengthened to {platform} m"));
        // (a min-radius smoothstep moves a rail at most ~0.25 m per m: sample every 0.25 m so a step over 0.1 m is a jump)
        let offs: Vec<Vec<f64>> = (0..=(len * 4.0) as usize).map(|i| net.slot_offs_at(e, (i as f64 / 4.0).min(len))).collect();
        for (i, w) in offs.windows(2).enumerate() {
            for (k, (x, y)) in w[0].iter().zip(&w[1]).enumerate() {
                assert!((x - y).abs() <= 0.1, "{platform} m: slot {k} jumps {x:.2} -> {y:.2} m at {:.2} of {len:.1} m: {:?}", i as f64 / 4.0, net.edge_recs[e as usize].eases());
            }
        }
    }
}

/// T-5724 (R4): the code that lays track marks it on the edit (`Op::Laid`), so every end the player's tools lay meets
/// the rail across its node (`end_eases` over every piece owes nothing), also after the two edits whose laid track was
/// once guessed wrong: passing tracks cut out of `double_line`'s Mid and laid wider, and `single_loop`'s loop lengthened
/// to 200 m, joining its newly doubled stretches into the loop's piece.
#[test]
fn t5724_laid_ends_meet_after_passing_tracks_and_a_lengthened_loop() {
    use crate::track::wasm::test_util::scenes::{double_line, single_loop};
    let meets = |a: &TrackApi, label: &str| {
        let all: Vec<u32> = (0..a.w.net.edge_count() as u32).collect();
        let owed = a.w.net.end_eases(&crate::track::ends::LaidEnds::of(&all));
        assert!(owed.is_empty(), "{label}: ends left unmet: {owed:?}");
    };
    let mut d = double_line();
    meets(&d.a, "double_line");
    assert_eq!(d.a.add_passing_tracks(&[d.mid]), 0, "{}", d.a.issues());
    meets(&d.a, "double_line, passing tracks at Mid");
    let mut s = single_loop();
    meets(&s.a, "single_loop");
    let name = s.a.w.net.station_name(s.loop_station).to_string();
    assert_eq!(s.a.set_station_props(s.loop_station, 200, name), 0, "{}", s.a.issues());
    meets(&s.a, "single_loop, the loop lengthened");
}

/// T-5578 (R4, R6), on the `single_curve` scene: the loop the station tool lays on a two-way single running into a
/// 150 m curve off a double's eased end, the station 40 to 80 m from the joint: every end meets the rail across its
/// node.
#[test]
fn t5578_station_loop_on_a_curve_off_a_double_meets_at_every_end() {
    t5578_loop(Some(150.0), false);
}

/// T-5578 (R4, R6): as above on a single running straight on (`single_off_double(None)`), laid and then lengthened.
#[test]
fn t5578_station_loop_on_a_straight_single_off_a_double_meets_at_every_end() {
    t5578_loop(None, false);
}

#[test]
fn t5578_loop_lengthened_on_a_straight_single_off_a_double_meets_at_every_end() {
    t5578_loop(None, true);
}

#[test]
fn t5578_loop_lengthened_on_a_curve_off_a_double_meets_at_every_end() {
    t5578_loop(Some(150.0), true);
}

fn t5578_loop(curve: Option<f64>, lengthen: bool) {
    use crate::track::params::PLATFORM_MIN;
    use crate::track::wasm::stations::TEMPLATE_SIDE;
    use crate::track::wasm::test_util::scenes::{single_off_double, station_named};
    let meets = |a: &TrackApi, label: &str| {
        let all: Vec<u32> = (0..a.w.net.edge_count() as u32).collect();
        let owed = a.w.net.end_eases(&crate::track::ends::LaidEnds::of(&all));
        assert!(owed.is_empty(), "{label}: ends left unmet: {owed:?}");
    };
    let (mut looped, mut lengthened, mut refused) = (0, 0, vec![]);
    for s in [40.0, 50.0, 60.0, 80.0] {
        let label = format!("station {s} m from the joint");
        let sc = single_off_double(curve);
        let (mut a, e) = (sc.a, sc.single);
        meets(&a, &format!("{label}, before"));
        let len = a.w.net.edge_len[e as usize];
        let at = if a.w.net.edge_a[e as usize] == sc.joint { s } else { len - s };
        let (x, y, _) = crate::track::geom::pos_at(a.w.net.edge_pieces(e), at);
        if a.add_station_as(3, e, x, y, PLATFORM_MIN, "Stn".into(), TEMPLATE_SIDE, 2, x, y) != 0 {
            refused.push(format!("{label}: {}", a.issues()));
            continue;
        }
        meets(&a, &format!("{label}, station placed"));
        let m = station_named(&a, "Stn");
        let on_loop = a.w.net.anchor_of(m).is_some_and(|(p, _)| a.w.net.edge_tracks[p as usize] == 2);
        assert!(on_loop, "{label}: the station tool laid a loop");
        looped += 1;
        if !lengthen {
            continue;
        }
        if a.set_station_props(m, 120, "Stn".into()) != 0 {
            refused.push(format!("{label}, lengthened: {}", a.issues()));
            continue;
        }
        lengthened += 1;
        meets(&a, &format!("{label}, loop lengthened"));
    }
    assert!(looped >= 2, "loops laid {looped}: {refused:?}");
    if lengthen {
        assert!(lengthened > 1, "lengthened {lengthened}: {refused:?}");
        assert!(refused.iter().all(|r| r.contains("PlatformRoom")), "the rest are refused at the joint: {refused:?}");
    }
}

/// R3 (I3): Rebuild changing a stretch's track count keeps every rail that stays where it lay, for every count from 1
/// to 4 to every other, either running side, on a chain whose middle piece runs the other way (so an odd new track or a
/// single's kept track lands on one side of the whole chain, with no zigzag for the ends to be eased across).
#[test]
fn r3_track_count_edits_keep_placed_rails() {
    for rh in [true, false] {
        for from in 1..=4u8 {
            for to in (1..=4u8).filter(|&t| t != from) {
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
                let r = a.rebuild_pieces(&pieces, &[], 99.0, 0, i32::from(to));
                assert_eq!(r, 0, "{label}: {}", a.issue_kinds());
                let net = &a.w.net;
                assert!(pieces.iter().all(|&e| net.edge_tracks[e as usize] == to), "{label}");
                // (a track the edit took off took its rail with it, E3)
                let kept: Vec<_> = snap.into_iter().filter(|r| net.edge_ok(r.0) && net.edge_recs[r.0 as usize].slot_of(r.1).is_some()).collect();
                assert!(!kept.is_empty(), "{label}");
                assert_rails_kept(&label, net, &kept, 1.0);
            }
        }
    }
}

/// T-5474 (R3, R12): a double drawn on from the loose end of a one-way single leaves the single where it was; only the
/// double is eased to meet it.
#[test]
fn t5474_double_from_a_one_way_single_keeps_the_single() {
    let mut a = api();
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(1000.0, 0.0)), &[], 1, false), 0, "{}", a.issues());
    let s = single_near(&a, 0.0, 0.0);
    assert_eq!(a.set_edge_oneway(s, 1), 0, "{}", a.issues());
    let t = track_of(&a, s);
    let (recs, offs) = (a.w.net.edge_recs[s as usize].eases().to_vec(), a.w.net.track_end_offs(t));
    let snap: Vec<_> = snapshot_rails(&a.w.net, 2.0).into_iter().filter(|r| r.0 == s).collect();
    let j = node_near(&a, 1000.0, 0.0);
    assert_eq!(a.add_route(&ends(at_node(&a, j), free(2000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    assert!(a.w.net.edge_ok(s), "the single is still its piece");
    assert_eq!(a.w.net.edge_recs[s as usize].eases(), &recs[..], "no record laid on the single");
    assert_eq!(a.w.net.track_end_offs(t), offs, "the single's ends stay");
    assert_rails_kept("double from a one-way single", &a.w.net, &snap, 1.0);
    let (net, d) = (&a.w.net, a.route_pieces[0]);
    let at_j = |e: u32| if net.edge_a[e as usize] == j { 0 } else { 1 };
    let near: Vec<f64> = net.piece_tracks(d).map(|u| net.track_end_offs(u)[at_j(d)]).collect();
    assert!(near.iter().any(|v| (v.abs() - offs[at_j(s)].abs()).abs() < 1e-3), "a track of the double meets the single: {near:?} vs {offs:?}");
}

/// T-5418b (§2.3): a ~400 m branch single split at 100 m or 350 m draws as it did, each half's drawn polyline on its
/// stored rail.
#[test]
fn t5418_branch_split_invariant() {
    let (mut a, br) = t5418_scene(2);
    let snap = snapshot_rails(&a.w.net, 2.0);
    for s in [100.0, 350.0] {
        assert_eq!(t5418_split(&mut a, br, s), 0, "{}", a.issues());
        assert_rails_kept(&format!("branch single split at {s}"), &a.w.net, &snap, 1.0);
        let halves: Vec<u32> = (0..a.w.net.edge_count() as u32).filter(|&e| a.w.net.edge_ok(e) && a.w.net.edge_tracks[e as usize] == 1).collect();
        assert_eq!(halves.len(), 2);
        let rails = snapshot_rails(&a.w.net, 2.0);
        for &h in &halves {
            let (pts, ..) = super::draw::preview_route_pieces(&a.w.net, &[h]);
            let line: Vec<[f64; 2]> = pts.chunks(3).map(|p| [p[0], p[1]]).collect();
            let worst = rails.iter().filter(|r| r.0 == h).flat_map(|r| r.2.iter()).map(|&[x, y]| dist_to([x, y], &line) / a.w.net.k_at(y)).fold(0.0, f64::max);
            assert!(worst < 0.05, "split at {s}: half {h} drawn {worst:.3} m off its rail");
        }
        assert_eq!(a.undo(), 0, "{}", a.issues());
        assert_rails_kept(&format!("branch single split at {s} undone"), &a.w.net, &snap, 1.0);
    }
}

/// T-5418b (§2.5): deleting one track of a tapered double keeps the other where it was drawn: its records keep their
/// original shape on the single.
#[test]
fn t5418_keep_one_keeps_the_kept_rail() {
    for gone in [0u8, 1] {
        let (mut a, e) = t5418_scene(0);
        let kept = a.w.net.edge_recs[e as usize].recs()[1 - gone as usize].key;
        assert!(a.w.net.edge_recs[e as usize].has_ease(kept), "the 4 m double tapers to the 12 m one");
        let shapes: Vec<_> = a.w.net.edge_recs[e as usize].eases().iter().filter(|r| r.key == kept).map(|r| r.shape).collect();
        let before: Vec<_> = snapshot_rails(&a.w.net, 2.0).into_iter().filter(|r| r.0 == e && r.1 == kept).collect();
        assert_eq!(a.delete_tracks(&[e], &[gone]), 0, "{}", a.issues());
        assert_eq!(a.w.net.edge_tracks[e as usize], 1);
        assert_eq!(a.w.net.edge_recs[e as usize].eases().iter().map(|r| r.shape).collect::<Vec<_>>(), shapes);
        assert_rails_kept(&format!("keep_one slot {}", 1 - gone), &a.w.net, &before, 1.0);
    }
}

/// T-5418b (§2.5): the stub split (`end_station_shift`) through `slice_lateral`: the half lengthened at its a end has its
/// records moved on by the lengthening and runs flat before it; the one lengthened at its b end keeps its records and
/// runs flat past its old end; each half otherwise draws as the piece did.
#[test]
fn t5418_stub_extend_shifts_and_extends_eases() {
    use crate::track::lateral::ease_sum;
    let (a, e) = t5418_scene(0);
    let net = &a.w.net;
    let (len, cut, on) = (net.edge_len[e as usize], 30.0, 7.5);
    let eff = net.edge_recs[e as usize].eases().to_vec();
    assert!(!eff.is_empty());
    let keys: Vec<u8> = net.edge_recs[e as usize].recs().iter().map(|r| r.key).collect();
    let ([first, _], _) = net.slice_lateral(e, [u32::MAX - 1, e], cut, len, [on, 0.0]);
    let ([_, second], _) = net.slice_lateral(e, [e, u32::MAX - 1], cut, len, [0.0, on]);
    for &k in &keys {
        for j in 0..=200 {
            let s = j as f64 * 0.25;
            let want_first = ease_sum(&eff, k, (s - on).max(0.0));
            assert!((ease_sum(&first.eases, k, s) - want_first).abs() < 1e-3, "a end lengthened: key {k} at {s}");
            let s2 = s * (len - cut + on) / 50.0;
            let want_second = ease_sum(&eff, k, (cut + s2).min(len));
            assert!((ease_sum(&second.eases, k, s2) - want_second).abs() < 1e-3, "b end lengthened: key {k} at {s2}");
        }
    }
}

/// T-5447: the class T-5400 pins for rail, over every kind and shape of end: `k` tracks drawn off any run of `k` tracks
/// of a wider rail, tram or busway piece, straight on or through corners (a snapped or street route's `tram_ends`
/// leads), each start on a rail of the piece they were drawn from, no existing rail moved.
#[test]
fn t5447_tracks_off_any_run_of_any_kind_start_on_their_rails() {
    for kind in [0u8, TrackKind::Tram as u8, TrackKind::Busway as u8] {
        for n in 2u8..=4 {
            for k in 1..n {
                for slot in 0..=(n - k) as usize {
                    for corners in [false, true] {
                        let tag = format!("kind {kind}, {k} off {n} tracks at slot {slot}, corners {corners}");
                        let mut a = api();
                        a.set_route_kind(kind);
                        assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(300.0, 0.0)), &[], n, false), 0, "{tag}: {}", a.issues());
                        let q = a.route_pieces[0];
                        let len = a.w.net.edge_len[q as usize];
                        let j = node_near(&a, 300.0, 0.0);
                        let recs = a.w.net.edge_recs[q as usize].recs().to_vec();
                        let want: Vec<(f64, f64)> = recs
                            .iter()
                            .map(|r| {
                                let (x, y, _) = a.w.net.track_pos_at(q, r.key, len);
                                (x, y)
                            })
                            .collect();
                        let qy = want[slot..slot + k as usize].iter().map(|w| w.1).sum::<f64>() / k as f64;
                        let snap = snapshot_rails(&a.w.net, 5.0);
                        let pis: Vec<f64> = if corners { vec![600.0, qy, 0.0, 0.0, 800.0, qy + 200.0, 0.0, 0.0] } else { vec![] };
                        let off_by = |a: &TrackApi, (x, y): (f64, f64)| want.iter().map(|w| (x - w.0).hypot(y - w.1)).fold(f64::INFINITY, f64::min) / a.w.net.k_at(qy) * 100.0;
                        let route = ends(at_node(&a, j), free(900.0, qy + 400.0));
                        let pick = [q as f64, recs[slot].key as f64, len, -1.0, -1.0, -1.0, f64::NAN, -1.0];
                        // (a busway's preview is checked by its built lanes only: see notes/T-5447.md)
                        if k == 1 && kind != TrackKind::Busway as u8 {
                            a.set_route_pick(&pick);
                            let pv = a.preview_route(&route, &pis, k, false);
                            assert_eq!(pv[0], 1.0, "{tag}: preview refused: {}", a.issues());
                            let p0 = preview_polylines(&pv, &a.preview_speeds)[0][0];
                            let cm = off_by(&a, (p0[0], p0[1]));
                            assert!(cm <= 1.5, "{tag}: the preview starts {cm:.2} cm off the rails it was drawn from");
                        }
                        a.set_route_pick(&pick);
                        assert_eq!(a.add_route(&route, &pis, k, false), 0, "{tag}: {}", a.issues());
                        assert_rails_unchanged(&tag, &a.w.net, &snap, 1.0);
                        let e0 = a.route_pieces[0];
                        assert!(kind == 0 || a.w.net.edge_kind[e0 as usize] as u8 == kind, "{tag}: drawn as {:?}", a.w.net.edge_kind[e0 as usize]);
                        let s0 = if a.w.net.edge_a[e0 as usize] == j { 0.0 } else { a.w.net.edge_len[e0 as usize] };
                        for r in a.w.net.edge_recs[e0 as usize].recs() {
                            let (x, y, _) = a.w.net.track_pos_at(e0, r.key, s0);
                            let cm = off_by(&a, (x, y));
                            assert!(cm <= 1.5, "{tag}: a track starts {cm:.2} cm off the rails it was drawn from");
                        }
                    }
                }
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
    assert!(b.w.net.spread_push_at(eb, keys[0], len_b, &[]).abs() > 0.1, "dead end must have push > 0.1 m");
    let (bx, by) = (b.w.net.node_x[nb as usize], b.w.net.node_y[nb as usize]);
    let drawn_pts: Vec<[f64; 2]> = keys.iter().map(|&k| { let p = b.w.net.rail(eb, k).point(len_b); [p[0], p[1]] }).collect();
    let snap = snapshot_rails(&b.w.net, 2.0);
    let single_ext = [1.0, nb as f64, bx, by, 0.0, 0.0, 0.0, bx + 400.0, by, 0.0];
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
            let own1 = a.w.net.edge_recs[e1 as usize].slot_off_m(slot1);
            let len1 = a.w.net.edge_len[e1 as usize];
            let (p_lo, p_hi) = (st_x - 100.0, st_x + 100.0);
            for i in 0..=20 {
                let s = p_lo + (p_hi - p_lo) * (i as f64 / 20.0);
                let laid = a.w.net.track_laid_at(e1, new_k1, s);
                assert!(
                    (laid - own1).abs() <= 1e-3,
                    "{tracks}t side {side}: new track bent beside platform at s={s:.1}: laid={laid:.3} own={own1:.3}"
                );
                if tracks == 2 {
                    let adj_slot = if slot1 == 0 { 1 } else { slot1 - 1 };
                    let adj_k = a.w.net.edge_recs[e1 as usize].recs()[adj_slot].key;
                    let gap = (a.w.net.track_off_at(e1, new_k1, s) - a.w.net.track_off_at(e1, adj_k, s)).abs();
                    assert!((gap - 10.0).abs() <= 1e-2, "{tracks}t side {side}: 2t gap beside platform at s={s:.1} is {gap:.3} m, want 10.0 m");
                }
            }
            let end1 = a.w.net.track_off_at(e1, new_k1, len1);
            let end2 = a.w.net.track_off_at(e2, new_k2, 0.0);
            assert!((end1 - end2).abs() <= 1e-3, "{tracks}t side {side}: ends do not meet at joint: {end1:.4} vs {end2:.4}");
            assert!(
                a.w.net.spread_push_at(e2, new_k2, 0.0, &[]).abs() > 0.0,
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
                        (dm[w].abs() > 1e-4 && lm[w] > 1e-6).then(|| {
                            let rad = lm[w] * lm[w] / (6.0 * dm[w].abs());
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
            let gap = (net.track_off_at(e, pair[0].key, s) - net.track_off_at(e, pair[1].key, s)).abs();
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
                let min = crate::track::lateral::min_ramp_len(r.d_m()[w].abs(), least);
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
fn t6579_paulstrasse_rebuilt() {
    passing_shape(true, 80, super::stations::TEMPLATE_ISLAND, &[1432.0, 1585.0]);
}

#[test]
fn t6579_platform_on_short_piece() {
    passing_shape(false, 200, super::stations::TEMPLATE_ISLAND, &[1580.0, 1610.0]);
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

fn assert_passing_refused(mut a: TrackApi, st: u32) {
    let before = a.save();
    assert!(a.w.net.passing_quote(st).is_nan());
    assert_ne!(a.add_passing_tracks(&[st]), 0);
    assert_eq!(a.issue_kinds().trim(), "PassingHere");
    assert!(a.save() == before);
}

#[test]
fn t6752_passing_tracks_refused_where_a_track_starts_beside_the_platform() {
    let (a, st) = passing_count_joint(false);
    assert_passing_refused(a, st);
}

#[test]
fn t6752_passing_tracks_refused_where_their_ways_meet_head_on() {
    use super::test_util::edge_at;
    use crate::track::compile::{WAY_AB, WAY_BA};
    let mut a = passing_line(false, &[1560.0]);
    let (west, east) = (edge_at(&a, 1450.0), edge_at(&a, 1650.0));
    assert_eq!(a.set_tracks_way(&[west, west, east, east], &[0, 1, 0, 1], &[WAY_AB, WAY_BA, 3, 3]), 0, "{}", a.issues());
    let st = passing_station(&mut a, 200, super::stations::TEMPLATE_ISLAND);
    assert_passing_refused(a, st);
}

fn check_passing_obstacle(dist: f64, crossover: bool) {
    let x = 1600.0 + dist;
    let mut a = if crossover {
        let mut a = passing_line(false, &[]);
        crate::track::wasm::test_util::draw_xo(&mut a, x, 2.0, x + 100.0, -2.0);
        a
    } else {
        let mut a = passing_line(false, &[x]);
        let j = node_near(&a, x, 0.0);
        assert_eq!(a.add_route(&ends(at_node(&a, j), free(x + 600.0, 300.0)), &[], 2, false), 0, "{}", a.issues());
        a
    };
    let st = passing_station(&mut a, 200, super::stations::TEMPLATE_SIDE);
    lay_passing(&mut a, st);
    assert_passing_spacing(&a, 200, super::stations::TEMPLATE_SIDE);
    let net = &a.w.net;
    let (pe, mid) = net.anchor_of(st).unwrap();
    let left = mid - 100.0;
    let right = net.edge_len[pe as usize] - mid - 100.0;
    assert!(left > 50.0, "opposite side shortened to {left}");
    assert!((right - dist.min(left)).abs() < 0.001, "distance {dist}, left {left}, right {right}");
}

#[test]
fn t6571_passing_tracks_with_branch_keep_spacing_along_platform() {
    for dist in [30.0, 50.0] {
        check_passing_obstacle(dist, false);
    }
}

#[test]
fn t6579_passing_tracks_stop_at_a_branch_or_crossover() {
    check_passing_obstacle(30.0, true);
    for crossover in [false, true] {
        check_passing_obstacle(250.0, crossover);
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
fn t6579_the_line_keeps_its_speed() {
    let slowest = |a: &TrackApi| {
        let net = &a.w.net;
        let mut speeds = [f64::INFINITY; 2];
        for e in (0..net.edge_count() as u32).filter(|&e| net.edge_ok(e)) {
            let recs = net.edge_recs[e as usize].recs();
            for (i, r) in recs.iter().skip((recs.len() - 2) / 2).take(2).enumerate() {
                let cap = net.v_cap(e);
                speeds[i] = net.track_limits(e, r.key, cap).iter().map(|l| l.v).fold(cap.min(speeds[i]), f64::min);
            }
        }
        speeds
    };
    for dist in [30.0, 37.0] {
        let mut a = passing_line(false, &[1600.0 + dist]);
        let st = passing_station(&mut a, 200, super::stations::TEMPLATE_ISLAND);
        let before = slowest(&a);
        lay_passing(&mut a, st);
        assert_eq!(slowest(&a), before);
    }
}

#[test]
fn t6579_short_ring_cut_once() {
    passing_ring(88.5, |len| len < 268.0);
}

#[test]
fn t6579_ring_gap_too_short_to_split() {
    let far_len = passing_ring(94.0, |len| 268.0 < len && len < 273.0);
    let gap = far_len - 2.0 * crate::track::lateral::ramp_lens([10.0, 0.0], f64::INFINITY, |_| false)[0].ceil();
    assert!(gap > 0.0 && gap < crate::track::net::SPLIT_ROOM, "gap {gap} m");
}

fn passing_ring(height: f64, expected: impl FnOnce(f64) -> bool) -> f64 {
    let mut a = api_rich();
    a.set_auto_crossovers(false);
    // Tangent joints avoid lead-ins. The larger curve covers the midpoint between clicks so mid_cuts leaves each half whole.
    let width = 130.0;
    let top = [0.0, height, 70.0, 0.0, width, height, 40.0, 0.0];
    let bottom = [width, -height, 40.0, 0.0, 0.0, -height, 70.0, 0.0];
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(width, 0.0)), &top, 2, false), 0, "{}", a.issues());
    assert_eq!(a.route_pieces.len(), 1);
    let e = a.route_pieces[0];
    let (w, b) = (at_node(&a, a.w.net.edge_a[e as usize]), at_node(&a, a.w.net.edge_b[e as usize]));
    assert_eq!(a.add_route(&ends(b, w), &bottom, 2, false), 0, "{}", a.issues());
    assert_eq!(a.route_pieces.len(), 1);
    let far_len = a.w.net.edge_len[a.route_pieces[0] as usize];
    assert!(expected(far_len), "far piece {far_len} m");
    let (x, y, _) = crate::track::geom::pos_at(a.w.net.edge_pieces(e), a.w.net.edge_len[e as usize] / 2.0);
    assert_eq!(a.add_station_as(3, e, x, y, 80, "Ring".into(), super::stations::TEMPLATE_SIDE, 2, x, y), 0, "{}", a.issues());
    let st = (0..a.w.net.node_count() as u32).find(|&n| a.w.net.platform_len(n) == 80).unwrap();
    lay_passing(&mut a, st);
    let live: Vec<_> = (0..a.w.net.edge_count() as u32).filter(|&e| a.w.net.edge_ok(e)).collect();
    assert_eq!(live.len(), 2);
    assert!(live.iter().all(|&e| a.w.net.edge_tracks[e as usize] == 4));
    far_len
}

#[test]
fn t6579_node_station_shortens_at_a_slope() {
    let mut a = api_rich();
    a.set_design_speed(160.0);
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(1500.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    let st = a.w.net.edge_b[a.route_pieces[0] as usize];
    assert_eq!(a.add_route(&ends(at_node(&a, st), [0.0, 0.0, 2100.0, 0.0, 1.0]), &[], 2, false), 0, "{}", a.issues());
    let e = a.route_pieces[0];
    assert_eq!(a.add_station_as(1, st, 1500.0, 0.0, 200, "S".into(), super::stations::TEMPLATE_SIDE, 2, 1500.0, 0.0), 0, "{}", a.issues());
    assert!(a.w.net.anchor_of(st).is_none());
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
    let own = a.w.net.edge_recs[mid_e as usize].slot_off_m(0);
    for (p_lo, p_hi) in [(s1 - 50.0, s1 + 50.0), (s2 - 50.0, s2 + 50.0)] {
        for i in 0..=10 {
            let s = p_lo + (p_hi - p_lo) * (i as f64 / 10.0);
            let laid = a.w.net.track_laid_at(mid_e, new_k, s);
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
            let gap = (b.w.net.track_off_at(e, k0, s) - b.w.net.track_off_at(e, k1, s)).abs();
            assert!(gap >= 3.6, "{name} s={s:.1}: gap {gap:.3} m < 3.6 m");
        }
    }
}

/// T-6571: on pieces with no platform (and joints with one new side), stored eases match `ramp_lens` byte for byte.
#[test]
fn t6571_no_platform_keeps_exact_stored_eases() {
    use crate::track::lateral::{ramp_lens, Shape, TrackEase};

    // Double into four, four into double: new piece has no platform, stored eases equal `ramp_lens` exactly.
    for (first, second, label) in [(2u8, 4u8, "double_into_four"), (4u8, 2u8, "four_into_double")] {
        let mut a = api_rich();
        assert_eq!(a.add_route(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 500.0, 0.0, 0.0], &[], first, false), 0, "{label}: {}", a.issues());
        let j = a.w.net.edge_b[a.route_pieces[0] as usize];
        let (jx, jy) = (a.w.net.node_x[j as usize], a.w.net.node_y[j as usize]);
        assert_eq!(a.add_route(&[1.0, j as f64, jx, jy, 0.0, 0.0, 0.0, jx + 500.0, jy, 0.0], &[], second, false), 0, "{label}: {}", a.issues());
        let e = a.route_pieces[0];
        let len = a.w.net.edge_len[e as usize];
        assert_eq!(a.w.net.end_room(e), ([len, len], false, [0.0; 2]), "{label}: no platform");
        let eases = a.w.net.edge_recs[e as usize].eases();
        let jump = eases.iter().fold([0.0_f64; 2], |acc, r| [acc[0].max(r.d_m()[0].abs()), acc[1].max(r.d_m()[1].abs())]);
        let want_rlen = ramp_lens(jump, len, |_| false);
        for r in eases {
            let expected = TrackEase::from_m(r.key, r.d_m(), [0.0, len], want_rlen, Shape::Smooth);
            assert_eq!(*r, expected, "{label}: stored ease differs from master ramp_lens");
        }
    }

    // Passing loop scene: single-track pieces without platforms keep exact `ramp_lens` stored eases (none on straight).
    let s = crate::track::wasm::test_util::scenes::single_loop();
    for e in 0..s.a.w.net.edge_count() as u32 {
        if !s.a.w.net.edge_ok(e) {
            continue;
        }
        let (room, has_plat, _) = s.a.w.net.end_room(e);
        if has_plat {
            continue;
        }
        let len = s.a.w.net.edge_len[e as usize];
        assert_eq!(room, [len, len]);
        let eases = s.a.w.net.edge_recs[e as usize].eases();
        let jump = eases.iter().fold([0.0_f64; 2], |acc, r| [acc[0].max(r.d_m()[0].abs()), acc[1].max(r.d_m()[1].abs())]);
        let n = s.a.w.net.edge_tracks[e as usize] as usize;
        let want_rlen = ramp_lens(jump, len, |_| n == 1);
        for r in eases {
            let expected = TrackEase::from_m(r.key, r.d_m(), [0.0, len], want_rlen, Shape::Smooth);
            assert_eq!(*r, expected, "single_loop piece {e}: stored ease differs from master ramp_lens");
        }
    }
}

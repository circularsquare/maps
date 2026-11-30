//! T-4727 (notes/T-4727.md): a single drawn off one track of a double runs on that track's line, its centre line moved
//! off it by the track's offset (`TrackRec::off`), so a branch drawn straight along the track is straight.

use super::*;
use crate::track::compile::TrackId;

fn api() -> TrackApi {
    let mut a = TrackApi::new(-73.985, 40.758, true);
    a.set_cash(1e9);
    a.set_route_tangent(true);
    a
}
fn free(x: f64, y: f64) -> [f64; 5] {
    [0.0, 0.0, x, y, 0.0]
}
fn ends(a: [f64; 5], b: [f64; 5]) -> Vec<f64> {
    a.iter().chain(b.iter()).copied().collect()
}
fn on_edge(a: &TrackApi, x: f64, y: f64) -> [f64; 5] {
    let e = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e) && a.w.net.project(e, x, y).1 < 1.0).unwrap();
    [2.0, e as f64, x, y, 0.0]
}
fn at_node(a: &TrackApi, n: u32) -> [f64; 5] {
    [1.0, n as f64, a.w.net.node_x[n as usize], a.w.net.node_y[n as usize], 0.0]
}
fn node_near(a: &TrackApi, x: f64, y: f64) -> u32 {
    let n = &a.w.net;
    let d = |k: u32| (n.node_x[k as usize] - x).hypot(n.node_y[k as usize] - y);
    (0..n.node_count() as u32).filter(|&k| n.node_ok(k)).min_by(|&p, &q| d(p).total_cmp(&d(q))).unwrap()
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
/// Piece `e` is straight, with no speed limit under its kind's top, and its track is drawn at `off` all along.
fn straight_at(a: &TrackApi, e: u32, off: f32, case: &str) {
    let net = &a.w.net;
    assert!(net.edge_pieces(e).iter().all(|p| p.k == 0.0), "{case}: straight");
    let cap = net.v_cap(e);
    assert!(net.edge_limits(e, cap).iter().all(|l| l.v >= cap - 1e-9), "{case}: no limit under the top speed");
    let t = track_of(a, e);
    assert_eq!(net.track(t).off, off, "{case}: its own offset");
    let (drawn, _) = net.drawn_tracks();
    assert_eq!(drawn[t.0 as usize], [off; 2], "{case}: drawn there at both ends, no ease");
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

/// Ends on different lines: a single on from the north track of a double's end to open ground (its base offset 2 m), then
/// on from its end to the end of single track on its centre line. The second's ends' tracks differ, so it keeps its centre
/// line (no base offset), and the first meets it on the node's point, with no step.
#[test]
fn t4727_ends_on_different_lines_keep_the_centre_line() {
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
    let net = &a.w.net;
    let s2 = (0..net.edge_count() as u32).find(|&e| net.edge_ok(e) && net.edge_tracks[e as usize] == 1 && net.edge_a[e as usize] == f).unwrap();
    assert_eq!(net.edge_recs[s2 as usize].recs()[0].off, None, "on its centre line");
    let (drawn, _) = net.drawn_tracks();
    assert_eq!(drawn[track_of(&a, s1).0 as usize], [2.0, 0.0], "the first meets the second on the node's point");
    assert_eq!(drawn[track_of(&a, s2).0 as usize], [0.0, 0.0]);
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
    assert_eq!(a.route_joins()[0], 1, "joined to the north track, left looking out");
    assert_eq!(a.w.net.join_codes(s)[0], 1);
    // a bare node: the route ends on it, unshifted
    let bare = a.w.net.alloc_node();
    a.w.apply(Op::Node { id: bare, data: Some(NodeData { x: 2000.0, y: 300.0, level: Lv::of(0), flying: false }) }).unwrap();
    let f = a.w.net.edge_b[s as usize];
    assert_eq!(a.add_route(&ends(at_node(&a, f), at_node(&a, bare)), &[], 1, false), 0, "{}", a.issues());
    let net = &a.w.net;
    let s2 = (0..net.edge_count() as u32).find(|&e| net.edge_ok(e) && net.edge_tracks[e as usize] == 1 && (net.edge_a[e as usize] == bare || net.edge_b[e as usize] == bare)).unwrap();
    assert_eq!(net.edge_recs[s2 as usize].recs()[0].off, None, "on its centre line");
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
    // 4 m quad continuing from the 6 m quad's end: tracks ease smoothly to the midpoint at the node
    let j = node_near(&a, 1000.0, 0.0);
    a.set_track_spacing(4.0);
    assert_eq!(a.add_route(&ends(at_node(&a, j), free(2000.0, 0.0)), &[], 4, false), 0, "{}", a.issues());
    let (drawn, _) = a.w.net.drawn_tracks();
    let q6_end: Vec<f32> = a.w.net.piece_tracks(q6).map(|t| drawn[t.0 as usize][1]).collect();
    let mut sorted = q6_end.clone();
    sorted.sort_by(|x, y| y.total_cmp(x));
    assert_eq!(sorted, vec![7.5, 2.5, -2.5, -7.5], "6 m quad eases to midpoint with 4 m quad");
    // 6 m double + Add a track preserves 6 m spacing
    a.set_track_spacing(6.0);
    assert_eq!(a.add_route(&ends(free(0.0, 200.0), free(1000.0, 200.0)), &[], 2, false), 0, "{}", a.issues());
    let d6 = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e) && a.w.net.edge_tracks[e as usize] == 2).unwrap();
    let offs_d: Vec<Option<i16>> = a.w.net.edge_recs[d6 as usize].recs().iter().map(|r| r.off).collect();
    assert_eq!(offs_d, vec![Some(300), Some(-300)], "6 m double offsets");
    assert_eq!(a.add_track(&[d6], 0), 0, "{}", a.issues());
    let offs_3: Vec<Option<i16>> = a.w.net.edge_recs[d6 as usize].recs().iter().map(|r| r.off).collect();
    assert_eq!(offs_3, vec![Some(600), None, Some(-600)], "Add a track keeps 6 m spacing");
    // Station passing loop on a shifted single (T-4727, off = +200) clears off so both tracks don't overlap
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
    assert_eq!(lp_offs, vec![None, None], "station loop on shifted single clears off");
}

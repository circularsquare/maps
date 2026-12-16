//! T-4929: rail waypoints. A waypoint moves a line's route onto its track with its stops as they were, a stop put in its
//! hop keeps it, the save carries it, the track's removal drops it, and on a pair the run the other way takes it.

use crate::track::wasm::test_util::lay_piece;
use super::*;
use crate::track::net::{path_edge, path_key};
use crate::track::tests::{edge, node, station, world};

/// `exact_tests::detour`: A - JA, a direct stretch to JB (10 km) and a long way round through X1 and X2, JB - B, stations
/// at A, X1, X2 and B; a line A - B on the direct stretch. Returns the api, the line, the stations and the X1 - X2 piece.
fn detour_line() -> (TrackApi, u32, [u32; 4], u32) {
    let mut w = world();
    let a = node(&mut w, 0.0, 0.0, 0);
    let ja = node(&mut w, 1000.0, 0.0, 0);
    let jb = node(&mut w, 11000.0, 0.0, 0);
    let b = node(&mut w, 12000.0, 0.0, 0);
    let x1 = node(&mut w, 4000.0, 15000.0, 0);
    let x2 = node(&mut w, 8000.0, 15000.0, 0);
    edge(&mut w, a, ja, &[], 0).unwrap();
    edge(&mut w, ja, jb, &[], 0).unwrap();
    edge(&mut w, jb, b, &[], 0).unwrap();
    edge(&mut w, ja, x1, &[(2500.0, 0.0), (2500.0, 15000.0)], 0).unwrap();
    edge(&mut w, x1, x2, &[], 0).unwrap();
    edge(&mut w, x2, jb, &[(9500.0, 15000.0), (9500.0, 0.0)], 0).unwrap();
    for n in [a, b, x1, x2] {
        station(&mut w, n, 200);
    }
    let mut t = TrackApi::new(-73.985, 40.758, true);
    t.set_cash(1e9);
    t.w = w;
    let l = t.new_line_id();
    assert_eq!(t.set_line_with_trains(l, &[a, b], 6, 4, 2, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", t.issues());
    let far = (0..t.w.net.edge_count() as u32).find(|&e| t.w.net.edge_ok(e) && [t.w.net.edge_a[e as usize], t.w.net.edge_b[e as usize]] == [x1, x2]).unwrap();
    (t, l, [a, x1, x2, b], far)
}

fn detour_leg(t: &TrackApi, n: u32, middle: u32) -> u32 {
    let net = &t.w.net;
    (0..net.edge_count() as u32).find(|&e| {
        let k = e as usize;
        e != middle && net.edge_ok(e) && [net.edge_a[k], net.edge_b[k]].contains(&n)
    }).unwrap()
}

#[test]
fn waypoint_row_insertion() {
    for exact in [false, true] {
        for run in [0, 1] {
            let (mut t, l, [a, x1, x2, b], middle) = detour_line();
            if exact {
                assert_eq!(t.set_line_exact(l, true), 0);
            }
            let edge_at = |n| detour_leg(&t, n, middle);
            let (from, first, stop, last, to) = if run == 0 {
                (a, edge_at(x1), x1, edge_at(x2), b)
            } else {
                (b, edge_at(x2), x2, edge_at(x1), a)
            };
            let add = |t: &mut TrackApi, edge, slot| {
                assert_eq!(t.add_line_via_at(l, edge, 0, 0.5, run, 0, from as i32, to as i32, slot), 0, "{}", t.issues());
            };
            // A flipped list can put the next displayed waypoint before the first in running order.
            add(&mut t, last, None);
            add(&mut t, first, Some(0));
            add(&mut t, middle, Some(1));
            let vias = t.w.net.line_vias(l);
            assert_eq!(vias.iter().map(|v| v.piece).collect::<Vec<_>>(), [first, middle, last]);
            assert_eq!(t.undo(), 0);
            // The free search could fit middle between first and last, but that is not the requested slot.
            let before = t.w.net.line_vias(l).to_vec();
            if t.add_line_via_at(l, middle, 0, 0.5, run, 0, -1, -1, Some(0)) == 0 {
                assert_eq!(t.w.net.line_vias(l).iter().map(|v| v.piece).collect::<Vec<_>>(), [middle, first, last]);
                assert_eq!(t.undo(), 0);
            }
            assert_eq!(t.w.net.line_vias(l), before);
            // Distance would put first before stop. Slot zero puts both waypoints after it.
            if t.add_exact_stop_after(l, run, 0, stop, 2, 255, Some(0)) == 0 {
                assert_eq!(t.w.net.line_vias(l).iter().map(|v| v.hop).collect::<Vec<_>>(), [(stop, to); 2]);
                assert_eq!(t.undo(), 0);
            }
            assert_eq!(t.w.net.line_vias(l), before);
            assert_eq!(t.w.net.line_stops(l), &[a, b]);
            assert_eq!(t.add_exact_stop_after(l, run, 0, stop, 2, 255, Some(1)), 0, "{}", t.issues());
            let vias = t.w.net.line_vias(l);
            assert_eq!(vias.iter().map(|v| (v.run as u32, v.hop)).collect::<Vec<_>>(), [(run, (from, stop)), (run, (stop, to))]);
        }
    }
}

#[test]
fn waypoint_row_stale_slots_and_mixed_runs() {
    let (mut t, l, [a, x1, x2, b], middle) = detour_line();
    let first = detour_leg(&t, x1, middle);
    let last = detour_leg(&t, x2, middle);
    assert_ne!(t.add_line_via_at(l, first, 0, 0.5, 0, 0, -1, -1, Some(0)), 0);
    assert_ne!(t.add_exact_stop_after(l, 0, 0, x1, 2, 255, Some(0)), 0);
    assert_eq!(t.add_line_via_at(l, first, 0, 0.5, 0, 0, -1, -1, None), 0);
    assert_eq!(t.add_line_via_at(l, last, 0, 0.5, 1, 0, -1, -1, None), 0);
    // Only one waypoint belongs to each run even though both appear in the same plain gap.
    assert_ne!(t.add_line_via_at(l, middle, 0, 0.5, 0, 0, -1, -1, Some(2)), 0);
    assert_ne!(t.add_exact_stop_after(l, 0, 0, x1, 2, 255, Some(2)), 0);
    assert_eq!(t.add_exact_stop_after(l, 0, 0, x1, 2, 255, Some(1)), 0, "{}", t.issues());
    assert_eq!(t.w.net.line_stops(l), &[a, x1, b]);
    let vias = t.w.net.line_vias(l);
    assert_eq!(vias.iter().map(|v| (v.run, v.hop)).collect::<Vec<_>>(), [(0, (a, x1)), (1, (b, x1))]);
}

#[test]
fn waypoint_row_keeps_plain_stop_order() {
    let (mut t, l, [a, x1, x2, b], middle) = detour_line();
    let first = detour_leg(&t, x1, middle);
    let old = [a, x1, b];
    assert_eq!(order_table::with_order(false, || t.set_stops(l, &old)), 0, "{}", t.issues());
    assert_eq!(t.add_line_via_at(l, first, 0, 0.5, 0, 0, a as i32, x1 as i32, None), 0);
    // The order from t6283_waypoint_stays_on_a_reordered_line doubles back from X2 to X1.
    let requested = [a, x2, x1, b];
    let result = t.add_exact_stop_after(l, 0, 0, x2, 2, 255, Some(1));
    if result == 0 {
        assert_eq!(t.w.net.line_stops(l), requested);
        assert_eq!(t.w.net.line_vias(l)[0].hop, (a, x2));
    } else {
        assert_eq!(t.w.net.line_stops(l), old);
        assert_eq!(t.w.net.line_vias(l)[0].hop, (a, x1));
    }
}

fn on(a: &TrackApi, l: u32, e: u32) -> bool {
    a.w.net.line_path(l).iter().any(|&p| path_edge(p) == e)
}

#[test]
fn t6283_waypoint_stays_on_a_reordered_line() {
    let (mut a, l, [sa, x1, x2, sb], far) = detour_line();
    assert_eq!(a.add_line_via(l, far, 0, 0.5), 0, "{}", a.issues());
    let order = [sa, x2, x1, sb];
    assert_eq!(a.set_stops(l, &order), 0, "{}", a.issues());
    assert_ne!(a.line_stops(l), order);
    // A new turnback can split the piece under the waypoint.
    let vias = a.line_vias(l);
    assert_eq!(vias.len(), 6);
    let piece = vias[0] as u32;
    let net = &a.w.net;
    for end in 0..2 {
        let n = net.end_node(piece, end) as usize;
        assert_eq!(net.node_y[n], 15000.0, "{vias:?}");
        assert!((4000.0..=8000.0).contains(&net.node_x[n]), "{vias:?}");
    }
    assert!(on(&a, l, piece) || net.back_path(l).is_some_and(|p| p.iter().any(|&e| path_edge(e) == piece)), "{vias:?}");
}

/// A waypoint on the long way round takes the line there through X1 and X2 without stopping; its stops stay A and B.
/// The save carries it and writes it back; with the block cut off the line has none. Removing its track drops it, and the
/// line runs the direct way again.
#[test]
fn a_waypoint_moves_the_route_and_the_save_keeps_it() {
    let (mut a, l, [sa, x1, x2, sb], far) = detour_line();
    assert!(!on(&a, l, far), "the direct way first");
    assert!(!a.save().windows(4).any(|w| w == b"LRW1"), "no waypoint: no block");
    assert_eq!(a.add_line_via(l, far, 0, 0.5), 0, "{}", a.issues());
    assert!(on(&a, l, far), "round by the waypoint");
    assert_eq!(a.w.net.line_stops(l), &[sa, sb], "its stops as they were");
    assert!(a.w.svc.lines[l as usize].ok, "and it runs");
    let vias = a.line_vias(l);
    assert_eq!(vias.len(), 6);
    assert_eq!((vias[0], vias[1], vias[3], vias[4], vias[5]), (far as f64, 0.0, 0.0, 0.0, 0.0));
    assert!((vias[2] - 0.5).abs() < 1e-3, "{vias:?}");
    assert_eq!(a.w.net.line_vias(l)[0].hop, (sa, sb));
    assert_eq!(a.removal_lines(&[far], &[]), vec![l as f64, 0.0, 0.0, 1.0], "removal asks about losing the waypoint");
    let nodes: Vec<u32> = a.w.net.line_path(l).iter().map(|&p| a.w.net.path_nodes(p).1).collect();
    assert!(nodes.contains(&x1) && nodes.contains(&x2), "it passes X1 and X2");
    a.settle_owed();
    let bytes = a.save();
    let at = bytes.windows(4).rposition(|w| w == b"LRW1").expect("LRW1 written");
    let mut b = TrackApi::new(-73.985, 40.758, true);
    assert!(b.load(&bytes));
    assert_eq!(b.w.net.line_vias(l), a.w.net.line_vias(l));
    assert_eq!(b.w.net.line_path(l), a.w.net.line_path(l));
    assert_eq!(b.save(), bytes, "and writes it back");
    assert!(save::decode(&bytes[..at]).map(|n| n.line_vias.iter().all(|v| v.is_empty())).unwrap(), "without the block none has one");
    // the track's removal drops it, the line back on the direct way
    assert_eq!(a.delete_edge(far), 0, "{}", a.issues());
    assert!(a.w.net.line_vias(l).is_empty(), "dropped with its track");
    assert!(a.w.svc.lines[l as usize].ok && !on(&a, l, far));
    assert_eq!(a.undo(), 0);
    assert_eq!(a.w.net.line_vias(l).len(), 1, "undo puts it back");
    // a click on it takes it out
    assert_eq!(a.drop_line_via(l, 0), 0, "{}", a.issues());
    assert!(a.w.net.line_vias(l).is_empty() && !on(&a, l, far));
}

/// A stop put in the waypoint's hop keeps it, on the hop its path passes it in; an end stop taken out keeps it too.
#[test]
fn a_stop_in_its_hop_keeps_the_waypoint() {
    let (mut a, l, [sa, x1, _, sb], far) = detour_line();
    assert_eq!(a.add_line_via(l, far, 0, 0.5), 0, "{}", a.issues());
    assert_eq!(a.add_stop(l, x1), 0, "{}", a.issues());
    assert_eq!(a.w.net.line_stops(l), &[sa, x1, sb]);
    assert!(on(&a, l, far), "still round by it");
    assert_eq!(a.w.net.line_vias(l).iter().map(|v| v.hop).collect::<Vec<_>>(), vec![(x1, sb)], "on the hop past X1");
    assert_eq!(a.take_stop(l, sa), 0, "{}", a.issues());
    assert_eq!(a.w.net.line_stops(l), &[x1, sb]);
    assert!(on(&a, l, far));
    assert_eq!(a.w.net.line_vias(l).iter().map(|v| v.hop).collect::<Vec<_>>(), vec![(x1, sb)]);
}

/// `trackdraw_tests::four_tracks`: a waypoint on the west-running track of the first four-track piece for L0 (east on
/// slot 0) moves its run east onto that track's partner, slot 2, and its run back onto slot 3 itself.
#[test]
fn on_a_pair_the_run_the_other_way_takes_the_waypoint_s_track() {
    let (mut a, quads, lines) = super::trackdraw_tests::four_tracks();
    let l = lines[0];
    // Only the westbound waypoint should choose the pair in this test.
    assert_eq!(a.drop_line_via(l, 0), 0, "{}", a.issues());
    assert_eq!(a.add_line_via(l, quads[0], 3, 0.5), 0, "{}", a.issues());
    let keys = |p: &[crate::track::net::PathEntry]| p.iter().filter(|&&p| path_edge(p) == quads[0]).map(|&p| path_key(p)).collect::<Vec<u8>>();
    assert_eq!(keys(a.w.net.line_path(l)), vec![2], "east on slot 3's partner");
    let back = a.w.net.back_run(l).expect("a way back").1;
    assert_eq!(keys(&back), vec![3], "and back on slot 3");
    assert!(a.w.svc.lines[l as usize].ok);
    assert_ne!(a.add_line_via(lines[0], quads[0], 9, 0.5), 0, "no such track");
}

/// Pieces joined across a plain joint (`unjoin_near`) carry the waypoints along: one on the piece that goes, and one on
/// the piece that stays when another comes in ahead of its end a.
#[test]
fn joined_pieces_carry_their_waypoints() {
    for keep_first in [true, false] {
        let (mut a, l, _, far) = detour_line();
        assert_eq!(a.add_line_via(l, far, 0, 0.75), 0, "{}", a.issues());
        let (len, was) = (a.w.net.edge_len[far as usize], a.w.net.line_vias(l)[0].s);
        let (node, new_edge) = (a.w.net.alloc_node(), a.w.net.alloc_edge());
        a.w.apply(Op::Split { edge: far, s: len / 2.0, node, new_edge }).unwrap();
        assert_eq!(a.w.net.line_vias(l)[0].piece, new_edge, "the second half holds it");
        let (kept, gone) = if keep_first { (far, new_edge) } else { (new_edge, far) };
        let (ops, _) = a.w.unjoin_near(kept, len / 4.0, len).expect("the halves join");
        a.w.apply(Op::Batch(ops)).unwrap();
        assert!(!a.w.net.edge_ok(gone) && a.w.net.edge_ok(kept));
        let v = a.w.net.line_vias(l)[0];
        assert_eq!(v.piece, kept, "on the joined piece");
        assert!((v.s - was).abs() < 0.2, "{} at {} of {len}, was {was}", v.s, if keep_first { "far first" } else { "far second" });
        assert!(a.w.net.via_live(&v));
    }
}

/// A save with a waypoint no live track or hop can hold (a piece or stop index too big for a 32-bit id, or to add to)
/// loads with it counted as unread.
#[test]
fn a_waypoint_block_of_numbers_too_big_loads_without_it() {
    let (mut a, l, _, far) = detour_line();
    assert_eq!(a.add_line_via(l, far, 0, 0.5), 0, "{}", a.issues());
    let bytes = a.save();
    let at = bytes.windows(4).rposition(|w| w == b"LRW1").unwrap();
    let varint = |mut v: u64| {
        let mut out = vec![];
        loop {
            let b = (v & 0x7f) as u8;
            v >>= 7;
            if v == 0 {
                out.push(b);
                return out;
            }
            out.push(b | 0x80);
        }
    };
    for (e, k) in [(far as u64 + (1 << 32), 0), (far as u64, u64::MAX - 1), (far as u64, u64::MAX)] {
        let mut b = bytes[..at].to_vec();
        b.extend_from_slice(b"LRW1");
        for n in [1, l as u64, 1, e, 0, 5, k] {
            b.extend(varint(n));
        }
        let net = save::decode(&b).expect("it loads");
        assert!(net.line_vias.iter().all(|v| v.is_empty()), "e {e}, k {k}");
    }
}

/// T-4984: moving a waypoint is one undoable edit, and a refused move leaves the old waypoint as it was.
#[test]
fn moving_a_waypoint_is_one_edit_and_refusal_keeps_the_old() {
    let (mut a, l, _, far) = detour_line();
    assert_eq!(a.add_line_via(l, far, 0, 0.25), 0, "{}", a.issues());
    assert_eq!(a.move_line_via(l, 0, far, 0, 0.75), 0, "{}", a.issues());
    assert!((a.line_vias(l)[2] - 0.75).abs() < 1e-3);
    // refused (no such track slot) keeps the waypoint at 0.75
    assert_ne!(a.move_line_via(l, 0, far, 9, 0.5), 0);
    assert_eq!(a.line_vias(l).len(), 6);
    assert!((a.line_vias(l)[2] - 0.75).abs() < 1e-3);
    // one undo moves it back to 0.25
    assert_eq!(a.undo(), 0);
    assert!((a.line_vias(l)[2] - 0.25).abs() < 1e-3);
}

fn has_repeat_seg(path: &[crate::track::net::PathEntry]) -> bool {
    use crate::track::net::{path_dir, path_part};
    let mut seen: Vec<(u32, u32, u32)> = vec![];
    for &p in path {
        let seg = (path_edge(p), path_part(p), path_dir(p));
        if seen.contains(&seg) {
            return true;
        }
        seen.push(seg);
    }
    false
}

fn single_edge(w: &mut crate::track::world::TrackWorld, a: u32, b: u32, pts: &[(f64, f64)]) -> u32 {
    let id = w.net.alloc_edge();
    let pis = pts.iter().map(|&(x, y)| Pi::new(x, y, 0.0, Lv::of(0))).collect();
    w.apply(lay_piece(&w.net, id, EdgeData {
        a, b, tracks: crate::track::tracks::Tracks::new(1), pis, built: true, off: false, thru: vec![],
        kind: TrackKind::Regular, sep: false, day: 0, limit: 0, ramp: 0, bundle: Default::default(),
    }))
    .unwrap();
    id
}

/// `detour_line`, except the bypass `ja - x1 - x2 - jb` is single-track (so `set_edges_oneway` can set it to 1-way
/// with no partner track). Returns `(api, line, [a, x1, x2, b], far, detour_edges)`.
fn single_bypass_line() -> (TrackApi, u32, [u32; 4], u32, Vec<u32>) {
    let mut w = world();
    let a = node(&mut w, 0.0, 0.0, 0);
    let ja = node(&mut w, 1000.0, 0.0, 0);
    let jb = node(&mut w, 11000.0, 0.0, 0);
    let b = node(&mut w, 12000.0, 0.0, 0);
    let x1 = node(&mut w, 4000.0, 15000.0, 0);
    let x2 = node(&mut w, 8000.0, 15000.0, 0);
    single_edge(&mut w, a, ja, &[]);
    edge(&mut w, ja, jb, &[], 0).unwrap();
    single_edge(&mut w, jb, b, &[]);
    let d1 = single_edge(&mut w, ja, x1, &[(2500.0, 0.0), (2500.0, 15000.0)]);
    let far = single_edge(&mut w, x1, x2, &[]);
    let d3 = single_edge(&mut w, x2, jb, &[(9500.0, 15000.0), (9500.0, 0.0)]);
    for n in [a, b] {
        crate::track::tests::single_platform_terminus(&mut w, n, 200);
    }
    for n in [x1, x2] {
        station(&mut w, n, 200);
    }
    let mut t = TrackApi::new(-73.985, 40.758, true);
    t.set_cash(1e9);
    t.w = w;
    let l = t.new_line_id();
    assert_eq!(t.set_line_with_trains(l, &[a, b], 6, 4, 2, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", t.issues());
    (t, l, [a, x1, x2, b], far, vec![d1, far, d3])
}

/// T-5175: on a stop-twice line (`[A, B, A, B]`), a waypoint pinned to the second `A -> B` hop (index 2) routes only
/// hop 2 via the detour while keeping hop 0 direct, and round-trips through `LRW1`.
#[test]
fn stop_twice_line_binds_waypoint_to_exact_hop_occurrence() {
    let mut w = world();
    let a = node(&mut w, 0.0, 0.0, 0);
    let ja = node(&mut w, 1000.0, 0.0, 0);
    let jb = node(&mut w, 11000.0, 0.0, 0);
    let b = node(&mut w, 12000.0, 0.0, 0);
    let x1 = node(&mut w, 4000.0, 15000.0, 0);
    let x2 = node(&mut w, 8000.0, 15000.0, 0);
    single_edge(&mut w, a, ja, &[]);
    single_edge(&mut w, ja, jb, &[]);
    single_edge(&mut w, jb, b, &[]);
    single_edge(&mut w, ja, x1, &[(2500.0, 0.0), (2500.0, 15000.0)]);
    let far = single_edge(&mut w, x1, x2, &[]);
    single_edge(&mut w, x2, jb, &[(9500.0, 15000.0), (9500.0, 0.0)]);
    for n in [a, b] {
        crate::track::tests::single_platform_terminus(&mut w, n, 200);
    }
    let mut t = TrackApi::new(-73.985, 40.758, true);
    t.set_cash(1e9);
    t.w = w;
    let l = t.new_line_id();
    assert_eq!(t.set_line_with_trains(l, &[a, b], 6, 4, 2, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", t.issues());
    let (mut a_api, sa, sb) = (t, a, b);
    assert_eq!(a_api.set_stops(l, &[sa, sb, sa, sb]), 0, "{}", a_api.issues());
    assert_eq!(a_api.set_line_exact(l, true), 0, "{}", a_api.issues());
    assert!(!on(&a_api, l, far));

    // Pin waypoint to hop 2 (the second `A -> B` occurrence, run 0).
    assert_eq!(a_api.add_line_via_at(l, far, 0, 0.5, 0, 2, -1, -1, None), 0, "{}", a_api.issues());
    let lv = a_api.line_vias(l);
    assert_eq!(lv.len(), 6);
    assert_eq!((lv[0], lv[1], lv[3], lv[4], lv[5]), (far as f64, 0.0, 0.0, 2.0, 0.0));
    let v = a_api.w.net.line_vias(l)[0];
    assert_eq!((v.hop, v.hop_idx, v.run), ((sa, sb), 2, 0));

    // Hop 0 (`A -> B` first time) stays direct; hop 2 (`A -> B` second time) detours through `far`.
    let target = a_api.w.net.via_target(v.hop_via());
    let rules = a_api.w.net.line_rules(l);
    let path = a_api.w.net.line_path(l);
    let stops = a_api.w.net.line_stops(l);
    assert!(!a_api.w.net.path_hits_via_in_hop(stops, path, rules, 0, target), "hop 0 stays direct");
    assert!(a_api.w.net.path_hits_via_in_hop(stops, path, rules, 2, target), "hop 2 detours via far");

    // Save/load round-trip keeps exact hop_idx = 2.
    a_api.settle_owed();
    let bytes = a_api.save();
    let mut b_api = TrackApi::new(-73.985, 40.758, true);
    assert!(b_api.load(&bytes));
    assert_eq!(b_api.w.net.line_vias(l), a_api.w.net.line_vias(l));
    assert_eq!(b_api.w.net.line_path(l), a_api.w.net.line_path(l));
    assert_eq!(b_api.save(), bytes);
}

/// T-5175: a 1-way bypass track with no partner routes ONLY the matching direction (forward or return), never flips
/// onto the opposite run, never traverses a segment twice in a loop, and round-trips `run = 1` vias in `LRW2`.
#[test]
fn one_way_bypass_routes_matching_direction_only_and_never_loops() {
    let (mut a, l, [sa, _, _, sb], far, detour_edges) = single_bypass_line();

    // 1. Make detour 1-way WEST (`B -> A`, dir = 2 on each edge `ja->x1`, `x1->x2`, `x2->jb`).
    assert_eq!(a.set_edges_oneway(&detour_edges, &[2, 2, 2]), 0, "{}", a.issues());
    assert!(!a.w.net.via_has_partner(&crate::track::vias::Via { piece: far, key: 0, s: 0.0, hop: (sb, sa), hop_idx: 0, run: 1 }));

    // Trying to pin the westbound 1-way bypass onto forward (`run = 0`) must refuse rather than loop.
    assert_ne!(a.add_line_via_at(l, far, 0, 0.5, 0, 0, -1, -1, None), 0, "wrong-way 1-way bypass refused on run 0");
    assert!(a.w.net.line_vias(l).is_empty());

    // Unpinned `add_line_via` searches both forward and return hops and binds to `run = 1`.
    assert_eq!(a.add_line_via(l, far, 0, 0.5), 0, "{}", a.issues());
    assert_eq!(a.w.net.line_vias(l).len(), 1);
    let v = a.w.net.line_vias(l)[0];
    assert_eq!((v.hop, v.hop_idx, v.run), ((sb, sa), 0, 1));
    assert!(!on(&a, l, far), "forward stays direct");
    assert!(a.w.net.path_reversals(a.w.net.line_path(l)).is_empty());
    let (_, back) = a.w.net.back_run(l).expect("return run");
    assert!(back.iter().any(|&p| path_edge(p) == far), "return uses 1-way bypass");
    assert!(a.w.net.path_reversals(&back).is_empty(), "return has no reversals");
    assert!(!has_repeat_seg(&back), "return never repeats a segment");
    let lv = a.line_vias(l);
    assert_eq!(lv.len(), 6);
    assert_eq!((lv[0], lv[1], lv[3], lv[4], lv[5]), (far as f64, 0.0, 0.0, 0.0, 1.0));

    // Save writes `LRW2` (not `LRW1`) and reloads identically.
    a.settle_owed();
    let bytes = a.save();
    assert!(!bytes.windows(4).any(|w| w == b"LRW1"), "no run-0 via: no LRW1");
    let at = bytes.windows(4).rposition(|w| w == b"LRW2").expect("LRW2 written");
    let mut b = TrackApi::new(-73.985, 40.758, true);
    assert!(b.load(&bytes));
    assert_eq!(b.w.net.line_vias(l), a.w.net.line_vias(l));
    assert_eq!(b.w.net.line_path(l), a.w.net.line_path(l));
    assert_eq!(b.w.net.back_run(l), a.w.net.back_run(l));
    assert_eq!(b.save(), bytes, "LRW2 round-trips byte-identically");
    assert!(save::decode(&bytes[..at]).map(|n| n.line_vias.iter().all(|v| v.is_empty())).unwrap());

    // Corrupt `LRW2` (bad piece / out-of-range hop) loads cleanly with it skipped.
    let varint = |mut n: u64| {
        let mut out = vec![];
        loop {
            let byte = (n & 0x7f) as u8;
            n >>= 7;
            if n == 0 { out.push(byte); return out; }
            out.push(byte | 0x80);
        }
    };
    for (e, k) in [(far as u64 + (1 << 32), 0), (far as u64, u64::MAX)] {
        let mut bad = bytes[..at].to_vec();
        bad.extend_from_slice(b"LRW2");
        for n in [1, l as u64, 1, e, 0, 5, k] {
            bad.extend(varint(n));
        }
        let net = save::decode(&bad).expect("corrupt LRW2 loads");
        assert!(net.line_vias.iter().all(|v| v.is_empty()), "e {e}, k {k}");
    }

    // Undo restores direct return and drops the waypoint.
    assert_eq!(a.undo(), 0, "{}", a.issues());
    assert!(a.w.net.line_vias(l).is_empty());
    assert!(!a.w.net.back_run(l).unwrap().1.iter().any(|&p| path_edge(p) == far));

    // 2. Flip detour to 1-way EAST (`A -> B`, dir = 1): unpinned `add_line_via` binds to `run = 0`, and return stays
    //    direct (never flipped onto the opposite direction when no partner exists).
    assert_eq!(a.set_edges_oneway(&detour_edges, &[1, 1, 1]), 0, "{}", a.issues());
    assert_eq!(a.add_line_via(l, far, 0, 0.5), 0, "{}", a.issues());
    let v = a.w.net.line_vias(l)[0];
    assert_eq!((v.hop, v.hop_idx, v.run), ((sa, sb), 0, 0));
    assert!(on(&a, l, far), "forward uses 1-way east bypass");
    assert!(!has_repeat_seg(a.w.net.line_path(l)));
    let (_, back) = a.w.net.back_run(l).expect("return run");
    assert!(!back.iter().any(|&p| path_edge(p) == far), "return stays direct without flipping 1-way via");
    assert!(a.w.net.path_reversals(&back).is_empty());
    assert!(!has_repeat_seg(&back));
}

/// T-5175: in Exact Stops, pinning a waypoint on a 2-way detour to `run = 1, hop_idx = 0` routes only the return run
/// via the detour while keeping the forward run direct.
#[test]
fn exact_return_hop_via_on_two_way_detour_moves_only_return() {
    let (mut a, l, [sa, _, _, sb], far) = detour_line();
    assert_eq!(a.add_line_via_at(l, far, 0, 0.5, 1, 0, -1, -1, None), 0, "{}", a.issues());
    let v = a.w.net.line_vias(l)[0];
    assert_eq!((v.hop, v.hop_idx, v.run), ((sb, sa), 0, 1));
    assert!(!on(&a, l, far), "forward stays direct");
    let (_, back) = a.w.net.back_run(l).expect("return run");
    assert!(back.iter().any(|&p| path_edge(p) == far), "return takes detour");
    let bytes = a.save();
    assert!(bytes.windows(4).any(|w| w == b"LRW2"));
    let mut b = TrackApi::new(-73.985, 40.758, true);
    assert!(b.load(&bytes));
    assert_eq!(b.w.net.line_vias(l), a.w.net.line_vias(l));
    assert!(!on(&b, l, far));
    assert!(b.w.net.back_run(l).unwrap().1.iter().any(|&p| path_edge(p) == far));
}

/// T-5175 (Finding 1): a return-run (`run == 1`) waypoint next to a picked stand-in station on a line whose partner
/// return stops at the stand-in (run 1's own stops != `stops.rev()`) must not be dropped by `LRW2` and must round-trip
/// with identical `line_vias`, `Via::hop`, and saved bytes.
#[test]
fn lrw2_round_trips_return_via_beside_picked_station() {
    let mut a = TrackApi::new(-73.985, 40.758, true);
    a.set_auto_crossovers(false);
    a.set_cash(1e9);
    a.set_route_tangent(true);
    let ends = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 4000.0, 0.0, 0.0];
    assert_eq!(a.add_route(&ends, &[], 2, false), 0, "{}", a.issues());
    let near_node = |a: &TrackApi, x: f64| {
        (0..a.w.net.node_count() as u32)
            .filter(|&n| a.w.net.node_ok(n))
            .min_by(|&i, &j| {
                let d = |k: u32| (a.w.net.node_x[k as usize] - x).hypot(a.w.net.node_y[k as usize]);
                d(i).total_cmp(&d(j))
            })
            .unwrap()
    };
    let (p, q) = (near_node(&a, 0.0), near_node(&a, 4000.0));
    assert_eq!(a.add_station(1, p, 0.0, 0.0, 200, "P".into()), 0, "{}", a.issues());
    assert_eq!(a.add_station(1, q, 0.0, 0.0, 200, "Q".into()), 0, "{}", a.issues());
    let piece = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e)).unwrap();
    a.set_station_one(&[1500.0, -5.0]);
    assert_eq!(a.add_station(3, piece, 1500.0, 0.0, 200, "E".into()), 0, "{}", a.issues());
    let e = near_node(&a, 1500.0);
    a.set_station_one(&[1650.0, 5.0]);
    assert_eq!(a.add_station(3, piece, 1650.0, 0.0, 200, "W".into()), 0, "{}", a.issues());
    let w = near_node(&a, 1650.0);
    a.set_station_one(&[]);
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &[p, q], 4, 2, 0, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
    assert_eq!(a.add_stop(l, e), 0, "{}", a.issues());
    assert_eq!(crate::track::wasm::test_util::stand_in_of(&a.w.net, l), &[(e, w)]);
    let (back_stops, back_path) = a.w.net.back_run(l).expect("return run");
    assert_eq!(back_stops, vec![q, w, p], "return stops at picked stand-in W");

    // Pin a return-run waypoint on the return track in hop 0 (`Q -> W`, adjacent to picked stop `W`).
    let first_back = back_path[0];
    let back_edge = path_edge(first_back);
    let back_slot = a.w.net.edge_recs[back_edge as usize].slot_of(path_key(first_back)).unwrap() as u32;
    assert_eq!(a.add_line_via_at(l, back_edge, back_slot, 0.75, 1, 0, q as i32, w as i32, None), 0, "{}", a.issues());
    assert_eq!(a.w.net.line_vias(l).len(), 1);
    let v = a.w.net.line_vias(l)[0];
    assert_eq!((v.hop, v.hop_idx, v.run), ((q, w), 0, 1));
    let before = a.line_vias(l);
    assert_eq!(before.len(), 6);
    assert_eq!((before[4], before[5]), (0.0, 1.0));

    // Save and reload must keep the return-run waypoint intact in LRW2.
    a.settle_owed();
    let bytes = a.save();
    assert!(bytes.windows(4).any(|x| x == b"LRW2"), "LRW2 must be written");
    let mut b = TrackApi::new(-73.985, 40.758, true);
    assert!(b.load(&bytes));
    assert_eq!(b.line_vias(l), before, "line_vias matches after reload");
    assert_eq!(b.w.net.line_vias(l), a.w.net.line_vias(l), "Via::hop and hop_idx restored after reload");
    assert_eq!(b.save(), bytes, "LRW2 round-trips byte-identically");
}

/// T-5175 (Finding 2): on a stop-twice line `[A, B, A, B]` with a waypoint pinned to hop 2 (second `A -> B`),
/// inserting a stop `C` into hop 2 (`[A, B, A, C, B]`), dropping `C` back (`[A, B, A, B]`), or inserting `C` into
/// hop 0 (`[A, C, B, A, B]`) keeps the detour on the second `A -> B` occurrence and never moves it to the first.
#[test]
fn stop_twice_stop_insert_keeps_waypoint_on_second_occurrence() {
    let mut w = world();
    let a = node(&mut w, 0.0, 0.0, 0);
    let c = node(&mut w, 500.0, 0.0, 0);
    let ja = node(&mut w, 1000.0, 0.0, 0);
    let jb = node(&mut w, 11000.0, 0.0, 0);
    let b = node(&mut w, 12000.0, 0.0, 0);
    let x1 = node(&mut w, 4000.0, 15000.0, 0);
    let x2 = node(&mut w, 8000.0, 15000.0, 0);
    single_edge(&mut w, a, c, &[]);
    single_edge(&mut w, c, ja, &[]);
    single_edge(&mut w, ja, jb, &[]);
    single_edge(&mut w, jb, b, &[]);
    single_edge(&mut w, ja, x1, &[(2500.0, 0.0), (2500.0, 15000.0)]);
    let far = single_edge(&mut w, x1, x2, &[]);
    single_edge(&mut w, x2, jb, &[(9500.0, 15000.0), (9500.0, 0.0)]);
    for n in [a, c, b] {
        station(&mut w, n, 200);
    }
    let mut t = TrackApi::new(-73.985, 40.758, true);
    t.set_cash(1e9);
    t.w = w;
    let l = t.new_line_id();
    assert_eq!(t.set_line_with_trains(l, &[a, b], 6, 4, 2, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", t.issues());
    assert_eq!(t.set_stops(l, &[a, b, a, b]), 0, "{}", t.issues());
    assert_eq!(t.set_line_exact(l, true), 0, "{}", t.issues());
    assert_eq!(t.add_line_via_at(l, far, 0, 0.5, 0, 2, a as i32, b as i32, None), 0, "{}", t.issues());
    let target = t.w.net.via_target(t.w.net.line_vias(l)[0].hop_via());

    // 1. Insert `C` inside the second `A -> B` hop: `[A, B, A, C, B]`.
    assert_eq!(t.set_stops(l, &[a, b, a, c, b]), 0, "{}", t.issues());
    assert_eq!(t.w.net.line_vias(l).len(), 1);
    let v = t.w.net.line_vias(l)[0];
    assert_eq!((v.hop, v.hop_idx, v.run), ((c, b), 3, 0), "stays on second occurrence (C -> B), never jumps to hop 0");
    let rules = t.w.net.line_rules(l);
    let path = t.w.net.line_path(l);
    let stops = t.w.net.line_stops(l);
    assert!(!t.w.net.path_hits_via_in_hop(stops, path, rules, 0, target), "first A -> B stays direct");
    assert!(t.w.net.path_hits_via_in_hop(stops, path, rules, 3, target), "second occurrence (C -> B) detours via far");

    // 2. Drop `C` again: back to `[A, B, A, B]`, waypoint stays on hop 2.
    assert_eq!(t.drop_stop(l, 3), 0, "{}", t.issues());
    let v = t.w.net.line_vias(l)[0];
    assert_eq!((v.hop, v.hop_idx, v.run), ((a, b), 2, 0));
    let rules = t.w.net.line_rules(l);
    let path = t.w.net.line_path(l);
    let stops = t.w.net.line_stops(l);
    assert!(!t.w.net.path_hits_via_in_hop(stops, path, rules, 0, target), "first A -> B stays direct after drop");
    assert!(t.w.net.path_hits_via_in_hop(stops, path, rules, 2, target), "second A -> B still detours via far");

    // 3. Insert `C` inside the FIRST `A -> B` hop: `[A, C, B, A, B]`, waypoint shifts cleanly from hop 2 to hop 3.
    assert_eq!(t.set_stops(l, &[a, c, b, a, b]), 0, "{}", t.issues());
    let v = t.w.net.line_vias(l)[0];
    assert_eq!((v.hop, v.hop_idx, v.run), ((a, b), 3, 0));
    let rules = t.w.net.line_rules(l);
    let path = t.w.net.line_path(l);
    let stops = t.w.net.line_stops(l);
    assert!(!t.w.net.path_hits_via_in_hop(stops, path, rules, 0, target));
    assert!(!t.w.net.path_hits_via_in_hop(stops, path, rules, 1, target));
    assert!(t.w.net.path_hits_via_in_hop(stops, path, rules, 3, target), "shifted second A -> B detours via far");
}

/// T-5175 (r2 Finding 1): two-way single track pairs with itself at compile time (`via_has_partner == true`), so an
/// unpinned waypoint binds to the forward run (moving both ways together) and survives reversing stop order.
#[test]
fn two_way_single_track_unpinned_via_binds_forward_and_survives_reverse() {
    let mut w = world();
    let a = node(&mut w, 0.0, 0.0, 0);
    let ja = node(&mut w, 1000.0, 0.0, 0);
    let jb = node(&mut w, 11000.0, 0.0, 0);
    let b = node(&mut w, 12000.0, 0.0, 0);
    let x1 = node(&mut w, 4000.0, 15000.0, 0);
    let x2 = node(&mut w, 8000.0, 15000.0, 0);
    single_edge(&mut w, a, ja, &[]);
    single_edge(&mut w, ja, jb, &[]);
    single_edge(&mut w, jb, b, &[]);
    single_edge(&mut w, ja, x1, &[(2500.0, 0.0), (2500.0, 15000.0)]);
    let far = single_edge(&mut w, x1, x2, &[]);
    single_edge(&mut w, x2, jb, &[(9500.0, 15000.0), (9500.0, 0.0)]);
    for n in [a, b] {
        station(&mut w, n, 200);
    }
    let mut t = TrackApi::new(-73.985, 40.758, true);
    t.set_cash(1e9);
    t.w = w;
    let l = t.new_line_id();
    assert_eq!(t.set_line_with_trains(l, &[a, b], 6, 4, 2, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", t.issues());

    assert!(t.w.net.via_has_partner(&crate::track::vias::Via { piece: far, key: 0, s: 0.0, hop: (a, b), hop_idx: 0, run: 0 }), "two-way single track pairs with itself");

    // Unpinned `add_line_via` binds to forward (`run = 0`), moving both outbound and return together.
    assert_eq!(t.add_line_via(l, far, 0, 0.5), 0, "{}", t.issues());
    assert_eq!(t.w.net.line_vias(l).len(), 1);
    let v = t.w.net.line_vias(l)[0];
    assert_eq!((v.hop, v.hop_idx, v.run), ((a, b), 0, 0), "binds to forward run");
    assert!(on(&t, l, far), "forward takes two-way single-track detour");
    let (_, back) = t.w.net.back_run(l).expect("return run");
    assert!(back.iter().any(|&p| path_edge(p) == far), "return mirrors two-way single-track detour");

    // Reversing stop order (`[B, A]`) keeps the single-track waypoint instead of deleting it.
    assert_eq!(t.set_stops(l, &[b, a]), 0, "{}", t.issues());
    assert_eq!(t.w.net.line_vias(l).len(), 1, "waypoint survives stop-order reversal");
    let v = t.w.net.line_vias(l)[0];
    assert_eq!((v.hop, v.hop_idx, v.run), ((b, a), 0, 0));
    assert!(on(&t, l, far), "reversed forward still takes detour");
    let (_, back) = t.w.net.back_run(l).expect("return run after reverse");
    assert!(back.iter().any(|&p| path_edge(p) == far), "reversed return still takes detour");
}

/// T-5175 (r2 Finding 1): a forward waypoint on two-way single track stays active on a routed return (`line_back`
/// present, e.g. when part of the line uses 1-way single tracks so `partner_back` falls back to `routed_back`).
#[test]
fn two_way_single_track_via_preserved_on_routed_return() {
    let mut w = world();
    let a = node(&mut w, 0.0, 0.0, 0);
    let js = node(&mut w, 1000.0, 0.0, 0);
    let m1 = node(&mut w, 4000.0, 15000.0, 0);
    let m2 = node(&mut w, 6000.0, 15000.0, 0);
    let ja = node(&mut w, 9000.0, 0.0, 0);
    let jb = node(&mut w, 19000.0, 0.0, 0);
    let b = node(&mut w, 20000.0, 0.0, 0);
    let x1 = node(&mut w, 12000.0, 15000.0, 0);
    let x2 = node(&mut w, 16000.0, 15000.0, 0);
    // 1-way single-track split between js and ja forces `routed_back` (`partner_entry` is None there).
    single_edge(&mut w, a, js, &[]);
    let e_out1 = single_edge(&mut w, js, m1, &[(2500.0, 0.0), (2500.0, 15000.0)]);
    let e_out2 = single_edge(&mut w, m1, m2, &[]);
    let e_out3 = single_edge(&mut w, m2, ja, &[(7500.0, 15000.0), (7500.0, 0.0)]);
    let e_in = single_edge(&mut w, js, ja, &[]);
    // Two-way single-track main + detour between ja and B.
    single_edge(&mut w, ja, jb, &[]);
    single_edge(&mut w, jb, b, &[]);
    single_edge(&mut w, ja, x1, &[(10500.0, 0.0), (10500.0, 15000.0)]);
    let far = single_edge(&mut w, x1, x2, &[]);
    single_edge(&mut w, x2, jb, &[(17500.0, 15000.0), (17500.0, 0.0)]);
    for n in [a, b] {
        station(&mut w, n, 200);
    }
    let mut t = TrackApi::new(-73.985, 40.758, true);
    t.set_cash(1e9);
    t.w = w;
    assert_eq!(t.set_edges_oneway(&[e_out1, e_out2, e_out3], &[1, 1, 1]), 0, "{}", t.issues());
    assert_eq!(t.set_edges_oneway(&[e_in], &[2]), 0, "{}", t.issues());
    let l = t.new_line_id();
    assert_eq!(t.set_line_with_trains(l, &[a, b], 6, 4, 2, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", t.issues());
    assert!(t.w.net.line_back[l as usize].is_some(), "return run is routed, not partner-mirrored");

    // Unpinned waypoint on two-way single-track `far` binds to run 0 and is carried onto the routed return.
    assert_eq!(t.add_line_via(l, far, 0, 0.5), 0, "{}", t.issues());
    let v = t.w.net.line_vias(l)[0];
    assert_eq!((v.hop, v.hop_idx, v.run), ((a, b), 0, 0));
    assert!(on(&t, l, far), "forward takes detour");
    assert!(t.w.net.line_back[l as usize].is_some(), "return stays routed");
    let (_, back) = t.w.net.back_run(l).expect("routed return");
    assert!(back.iter().any(|&p| path_edge(p) == far), "routed return carries over two-way single-track forward via");

    // Save/load round-trip keeps the routed return passing `far`.
    let bytes = t.save();
    let mut u = TrackApi::new(-73.985, 40.758, true);
    assert!(u.load(&bytes));
    let (_, back2) = u.w.net.back_run(l).expect("routed return after reload");
    assert!(back2.iter().any(|&p| path_edge(p) == far), "routed return still passes far after reload");
}

/// T-5175 (r2 Finding 2): `add_line_via_at` with expected `(from, to)` stop endpoints re-finds a hop shifted by an
/// earlier queued stop edit, and refuses cleanly if that hop no longer exists.
#[test]
fn exact_stops_add_via_at_refinds_shifted_hop_or_refuses_stale() {
    let mut w = world();
    let x = node(&mut w, -2000.0, 0.0, 0);
    let a = node(&mut w, 0.0, 0.0, 0);
    let c = node(&mut w, 500.0, 0.0, 0);
    let ja = node(&mut w, 1000.0, 0.0, 0);
    let jb = node(&mut w, 11000.0, 0.0, 0);
    let b = node(&mut w, 12000.0, 0.0, 0);
    let x1 = node(&mut w, 4000.0, 15000.0, 0);
    let x2 = node(&mut w, 8000.0, 15000.0, 0);
    edge(&mut w, x, a, &[], 0).unwrap();
    edge(&mut w, a, c, &[], 0).unwrap();
    edge(&mut w, c, ja, &[], 0).unwrap();
    edge(&mut w, ja, jb, &[], 0).unwrap();
    edge(&mut w, jb, b, &[], 0).unwrap();
    edge(&mut w, ja, x1, &[(2500.0, 0.0), (2500.0, 15000.0)], 0).unwrap();
    let far = edge(&mut w, x1, x2, &[], 0).unwrap();
    edge(&mut w, x2, jb, &[(9500.0, 15000.0), (9500.0, 0.0)], 0).unwrap();
    for n in [x, a, c, b] {
        station(&mut w, n, 200);
    }
    let mut t = TrackApi::new(-73.985, 40.758, true);
    t.set_cash(1e9);
    t.w = w;
    let l = t.new_line_id();
    assert_eq!(t.set_line_with_trains(l, &[x, a, b], 6, 4, 2, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", t.issues());

    // 1. Stale forward hop index 0 (armed when stops were [A, B], now [X, A, B]): re-finds shifted hop 1 (A -> B).
    assert_eq!(t.add_line_via_at(l, far, 0, 0.5, 0, 0, a as i32, b as i32, None), 0, "{}", t.issues());
    let v = t.w.net.line_vias(l)[0];
    assert_eq!((v.hop, v.hop_idx, v.run), ((a, b), 1, 0), "re-found shifted forward hop (A, B) at index 1");

    // 2. Stale return hop index 1 (return is [B, A, X] so (B, A) is at index 0): re-finds shifted return hop 0 (B -> A).
    assert_eq!(t.drop_line_via(l, 0), 0, "{}", t.issues());
    assert_eq!(t.add_line_via_at(l, far, 0, 0.5, 1, 1, b as i32, a as i32, None), 0, "{}", t.issues());
    let v = t.w.net.line_vias(l)[0];
    assert_eq!((v.hop, v.hop_idx, v.run), ((b, a), 0, 1), "re-found shifted return hop (B, A) at index 0");

    // 3. Stop C inserted between A and B (`[A, C, B]`): hop (A, B) is gone, so stale (A, B) is refused cleanly.
    assert_eq!(t.drop_line_via(l, 0), 0, "{}", t.issues());
    assert_eq!(t.set_stops(l, &[a, c, b]), 0, "{}", t.issues());
    assert_ne!(t.add_line_via_at(l, far, 0, 0.5, 0, 0, a as i32, b as i32, None), 0, "gone hop (A, B) must refuse");
    assert!(t.w.net.line_vias(l).is_empty(), "refused stale edit adds no waypoint");
}

/// Helper: unpack `[flags, n0, rows0..., n1, rows1...]` from `line_run_rows` into `(flags, own_edges, back_edges)`.
fn run_row_edges(rows: &[f64]) -> (u32, Vec<u32>, Vec<u32>) {
    let flags = rows[0] as u32;
    let n0 = rows[1] as usize;
    let o0 = 2;
    let own = (0..n0).map(|i| rows[o0 + i * runrows::ROW] as u32).collect();
    let n1_at = o0 + n0 * runrows::ROW;
    let n1 = rows[n1_at] as usize;
    let o1 = n1_at + 1;
    let back = (0..n1).map(|i| rows[o1 + i * runrows::ROW] as u32).collect();
    assert_eq!(o1 + n1 * runrows::ROW, rows.len());
    (flags, own, back)
}

/// T-5209: placing an unpinned waypoint on a 1-way eastbound passaround loop off a double-track corridor keeps the
/// straight westbound return path running and displayed on linear lines, asymmetric 3-stop loops (`dist(A,C) > dist(A,B)+dist(B,C)`),
/// and 2-stop circle loops (`[A, B, A]`) — never flipping a two-way loop one-way or erasing `back` in `line_run_rows`.
#[test]
fn one_way_passaround_via_keeps_straight_return_on_linear_and_loop_lines() {
    let mut w = world();
    // South straight double-track corridor: A (0,0) - JA (1000,0) - JB (5000,0) - B (6000,0)
    // Passaround (1-way eastbound single track): JA -> P1 (2000,-1000) -> P2 (4000,-1000) -> JB
    // Asymmetric north return arc for loops: B -> C (6800, 1500) -> (6800, 8000) -> (-800, 8000) -> A
    // so dist(A, C) via north arc (~16 km) >> dist(A, B) + dist(B, C) (~8 km).
    let a = node(&mut w, 0.0, 0.0, 0);
    let ja = node(&mut w, 1000.0, 0.0, 0);
    let jb = node(&mut w, 5000.0, 0.0, 0);
    let b = node(&mut w, 6000.0, 0.0, 0);
    let c = node(&mut w, 6800.0, 1500.0, 0);
    let p1 = node(&mut w, 2000.0, -1000.0, 0);
    let p2 = node(&mut w, 4000.0, -1000.0, 0);
    edge(&mut w, a, ja, &[], 0).unwrap();
    let straight = edge(&mut w, ja, jb, &[], 0).unwrap();
    edge(&mut w, jb, b, &[], 0).unwrap();
    let d1 = single_edge(&mut w, ja, p1, &[(1500.0, 0.0), (1500.0, -1000.0)]);
    let pass = single_edge(&mut w, p1, p2, &[]);
    let d3 = single_edge(&mut w, p2, jb, &[(4500.0, -1000.0), (4500.0, 0.0)]);
    edge(&mut w, b, c, &[(6800.0, 0.0)], 0).unwrap();
    edge(&mut w, c, a, &[(6800.0, 8000.0), (-800.0, 8000.0), (-800.0, 0.0)], 0).unwrap();
    for n in [a, b, c] {
        station(&mut w, n, 200);
    }
    let mut t = TrackApi::new(-73.985, 40.758, true);
    t.set_cash(1e9);
    t.w = w;
    assert_eq!(t.set_edges_oneway(&[d1, pass, d3], &[1, 1, 1]), 0, "{}", t.issues());

    // 1. Linear line A -> B (eastbound forward): run 0 takes passaround, run 1 stays on straight westbound track.
    let l_lin = t.new_line_id();
    assert_eq!(t.set_line_with_trains(l_lin, &[a, b], 6, 4, 2, 30.0, 180.0, 0, 0, "Lin".into()), 0, "{}", t.issues());
    assert_eq!(t.add_line_via(l_lin, pass, 0, 0.5), 0, "{}", t.issues());
    t.settle_owed();
    assert!(on(&t, l_lin, pass) && !on(&t, l_lin, straight), "linear forward takes passaround");
    let (_, back_lin) = t.w.net.back_run(l_lin).expect("linear return");
    assert!(back_lin.iter().any(|&p| path_edge(p) == straight) && !back_lin.iter().any(|&p| path_edge(p) == pass), "linear return stays on straight track");
    let (flags, own_e, back_e) = run_row_edges(&t.line_run_rows(l_lin));
    assert_eq!(flags & 1, 0, "not mirror");
    assert!(own_e.contains(&pass) && back_e.contains(&straight), "run rows carry straight return");
    assert!(!t.line_back_path(l_lin).is_empty());

    // 2. Asymmetric 3-stop loop [A, B, C, A] (eastbound forward on A -> B): stays two-way with straight westbound return.
    let l_cw = t.new_line_id();
    assert_eq!(t.set_line_with_trains(l_cw, &[a, b, c, a], 6, 4, 2, 30.0, 180.0, 0, 0, "CW".into()), 0, "{}", t.issues());
    assert!(!t.line_one_way(l_cw), "starts two-way");
    assert_eq!(t.add_line_via(l_cw, pass, 0, 0.5), 0, "{}", t.issues());
    t.settle_owed();
    assert!(!t.line_one_way(l_cw), "asymmetric loop must NOT flip one-way");
    assert!(!t.w.svc.lines[l_cw as usize].one_way && t.w.svc.lines[l_cw as usize].ok);
    assert!(on(&t, l_cw, pass) && !on(&t, l_cw, straight), "loop forward takes passaround");
    let (_, back_cw) = t.w.net.back_run(l_cw).expect("loop return");
    assert!(back_cw.iter().any(|&p| path_edge(p) == straight) && !back_cw.iter().any(|&p| path_edge(p) == pass), "loop return stays on straight westbound track");
    assert!(t.w.net.path_reversals(&back_cw).is_empty(), "loop return has zero reversals");
    let (flags, own_e, back_e) = run_row_edges(&t.line_run_rows(l_cw));
    assert_eq!(flags & 1, 0);
    assert!(own_e.contains(&pass) && back_e.contains(&straight), "loop run rows send straight return");
    assert!(!t.line_back_path(l_cw).is_empty());

    // 3. Asymmetric 3-stop loop [C, B, A, C] (westbound forward on B -> A, eastbound return on A -> B): binds run = 1.
    let l_ccw = t.new_line_id();
    assert_eq!(t.set_line_with_trains(l_ccw, &[c, b, a, c], 6, 4, 2, 30.0, 180.0, 0, 0, "CCW".into()), 0, "{}", t.issues());
    assert_eq!(t.set_line_exact(l_ccw, true), 0, "{}", t.issues());
    assert_eq!(t.set_stops(l_ccw, &[c, b, a, c]), 0, "{}", t.issues());
    assert_eq!(t.add_line_via(l_ccw, pass, 0, 0.5), 0, "{}", t.issues());
    assert!(!t.line_one_way(l_ccw), "CCW loop stays two-way");
    assert_eq!(t.w.net.line_vias(l_ccw)[0].run, 1, "binds to eastbound return run");
    assert!(on(&t, l_ccw, straight) && !on(&t, l_ccw, pass), "CCW forward stays straight westbound");
    let (_, back_ccw) = t.w.net.back_run(l_ccw).expect("CCW return");
    assert!(back_ccw.iter().any(|&p| path_edge(p) == pass) && !back_ccw.iter().any(|&p| path_edge(p) == straight), "CCW return takes eastbound passaround");
    assert!(t.w.net.path_reversals(&back_ccw).is_empty(), "CCW return has zero reversals");

    // 4. 2-stop circle loop [A, B, A]: forward takes eastbound passaround + north arc; return runs counterclockwise via north arc + straight westbound.
    let l_two = t.new_line_id();
    assert_eq!(t.set_line_with_trains(l_two, &[a, b], 6, 4, 2, 30.0, 180.0, 0, 0, "Two".into()), 0, "{}", t.issues());
    assert_eq!(t.set_stops(l_two, &[a, b, a]), 0, "{}", t.issues());
    assert!(!t.line_one_way(l_two));
    assert_eq!(t.add_line_via(l_two, pass, 0, 0.5), 0, "{}", t.issues());
    t.settle_owed();
    assert!(!t.line_one_way(l_two), "2-stop circle stays two-way");
    let (_, back_two) = t.w.net.back_run(l_two).expect("2-stop circle return");
    assert!(back_two.iter().any(|&p| path_edge(p) == straight) && !back_two.iter().any(|&p| path_edge(p) == pass));
    // Verify straight edge is traversed westbound (dir == 1, jb -> ja), not eastbound!
    let straight_dir = back_two.iter().find(|&&p| path_edge(p) == straight).map(|&p| crate::track::net::path_dir(p));
    assert_eq!(straight_dir, Some(1), "2-stop circle return traverses straight track westbound");
    let (_, own_e, back_e) = run_row_edges(&t.line_run_rows(l_two));
    assert!(own_e.contains(&pass) && back_e.contains(&straight));
}

/// T-5660: adding a waypoint on an exact line's return run clears its stale kept return rather than preserving it.
#[test]
fn t5660_return_via_drops_stale_kept_return() {
    let (mut a, l, _, far) = detour_line();
    assert_eq!(a.set_line_exact(l, true), 0, "{}", a.issues());
    let b0 = a.w.net.line_back[l as usize].clone().expect("setup: line has kept return");
    assert!(!b0.path.iter().any(|&p| path_edge(p) == far), "setup: B0 does not use detour");
    assert!(a.runs_join(l) && !a.placed_turnbacks.is_empty(), "setup: turnbacks already laid");
    let mut tb_before: Vec<(u32, u32)> = a.placed_turnbacks.keys().copied().collect();
    tb_before.sort_unstable();
    assert_eq!(a.add_line_via_at(l, far, 0, 0.5, 1, 0, -1, -1, None), 0, "{}", a.issues());
    let mut tb_after: Vec<(u32, u32)> = a.placed_turnbacks.keys().copied().collect();
    tb_after.sort_unstable();
    assert_eq!(tb_after, tb_before, "funnel commits without laying new turnbacks");
    assert_ne!(a.w.net.line_back[l as usize].as_ref(), Some(&b0), "stale kept return dropped");
    assert!(!on(&a, l, far), "forward stays direct");
    let (_, back) = a.w.net.back_run(l).expect("return run");
    assert!(back.iter().any(|&p| path_edge(p) == far), "return passes detour");
    assert_eq!(a.undo(), 0, "{}", a.issues());
    assert_eq!(a.w.net.line_back[l as usize].as_ref(), Some(&b0), "undo restores original kept return");
}

/// T-5670: placing a waypoint on double track routes the full cycle and stores a joined return.
#[test]
fn a_waypoint_on_double_track_stores_a_joined_return() {
    let crate::track::wasm::test_util::scenes::DoubleLine { mut a, line: l, main, .. } =
        crate::track::wasm::test_util::scenes::double_line();
    assert!(!a.line_broken(l), "premise: L not broken");
    assert!(a.w.net.back_run(l).is_some(), "premise: back_run Some");
    assert!(a.runs_join(l), "premise: runs_join");

    let key = a.w.net.line_path(l).iter().copied().find(|&p| path_edge(p) == main).map(crate::track::net::path_key).expect("premise: run 0 uses main");
    let slot = a.w.net.edge_recs[main as usize].slot_of(key).expect("premise: slot on main") as u32;
    assert_eq!(a.add_line_via(l, main, slot, 0.25), 0, "{}", a.issues());
    assert!(a.w.net.line_back[l as usize].is_some(), "line_back stored");
    assert!(a.runs_join(l), "runs join");
    assert_eq!(a.w.net.line_vias(l).len(), 1);
    assert_eq!(a.w.net.line_vias(l)[0].run, 0);
    assert!(!a.line_broken(l), "L not broken");
}

/// T-6022 Guard C: an unreachable waypoint stays in `line_vias` and leaves the line broken instead of vanishing;
/// adding a waypoint or stop that cannot honour it is refused; dropping one of two unreachable waypoints on a broken
/// line succeeds (R35).
#[test]
fn t6022_unreachable_waypoint_breaks_line() {
    let (mut a, l, _, far, detour_edges) = single_bypass_line();
    assert_eq!(a.set_edges_oneway(&detour_edges, &[1, 1, 1]), 0, "{}", a.issues());
    assert_eq!(a.add_line_via(l, far, 0, 0.5), 0, "{}", a.issues());
    assert_eq!(a.w.net.line_vias(l).len(), 1);
    assert_eq!(a.w.net.line_vias(l)[0].run, 0);
    assert!(on(&a, l, far));

    // Flipping only the entry leg `d1` west makes `far` unreachable (`d1` exits `x1`, `far` exits `x1`): the waypoint
    // stays in `line_vias` and the line breaks.
    let ja = a.w.net.edge_a[detour_edges[0] as usize];
    let jb = a.w.net.edge_b[detour_edges[2] as usize];
    let direct = (0..a.w.net.edge_count() as u32)
        .find(|&e| a.w.net.edge_ok(e) && [a.w.net.edge_a[e as usize], a.w.net.edge_b[e as usize]] == [ja, jb])
        .unwrap();
    assert_eq!(a.add_station(3, direct, 6000.0, 0.0, 200, "M".into()), 0, "{}", a.issues());
    let mid = a.w.net.anchors_by_record(direct)[0].0;
    assert_eq!(a.set_edges_oneway(&detour_edges, &[2, 1, 1]), 0, "{}", a.issues());
    assert_eq!(a.w.net.line_vias(l).len(), 1, "unreachable waypoint stays in line_vias");
    assert!(a.line_broken(l), "unreachable waypoint leaves line broken");

    // A stop edit on the direct way cannot honour the unreachable waypoint and is refused without dropping it.
    let vias_broken = a.w.net.line_vias(l).to_vec();
    let stops_broken = a.w.net.line_stops(l).to_vec();
    assert_ne!(a.add_stop(l, mid), 0, "add_stop refused while waypoint is unreachable");
    assert_ne!(a.set_stops(l, &[stops_broken[0], mid, stops_broken[1]]), 0, "set_stops refused while waypoint is unreachable");
    assert_eq!(a.w.net.line_vias(l), vias_broken.as_slice(), "refused stop edit keeps unreachable waypoint");
    assert_eq!(a.w.net.line_stops(l), stops_broken.as_slice());

    // Dropping it makes the line run again, direct.
    assert_eq!(a.drop_line_via(l, 0), 0, "{}", a.issues());
    assert!(a.w.net.line_vias(l).is_empty());
    assert!(!a.line_broken(l) && !on(&a, l, far), "line runs direct again");

    // Two unreachable waypoints: adding another on the broken line is refused, and dropping one of two returns 0.
    assert_eq!(a.set_edges_oneway(&detour_edges, &[1, 1, 1]), 0, "{}", a.issues());
    assert_eq!(a.add_line_via(l, far, 0, 0.25), 0, "{}", a.issues());
    assert_eq!(a.add_line_via(l, far, 0, 0.75), 0, "{}", a.issues());
    assert_eq!(a.w.net.line_vias(l).len(), 2);
    assert_eq!(a.set_edges_oneway(&detour_edges, &[2, 1, 1]), 0, "{}", a.issues());
    assert!(a.line_broken(l));
    assert_eq!(a.w.net.line_vias(l).len(), 2);

    let vias_before = a.w.net.line_vias(l).to_vec();
    let runs_before = a.w.net.line_runs(l).clone();
    assert_ne!(a.add_line_via(l, far, 0, 0.5), 0, "adding waypoint on unreachable bypass is refused");
    assert_eq!(a.w.net.line_vias(l), vias_before.as_slice());
    assert_eq!(a.w.net.line_runs(l), &runs_before);

    assert_eq!(a.drop_line_via(l, 0), 0, "dropping one of two unreachable waypoints succeeds: {}", a.issues());
    assert_eq!(a.w.net.line_vias(l).len(), 1);
    assert!(a.line_broken(l));
    assert_eq!(a.drop_line_via(l, 0), 0, "{}", a.issues());
    assert!(a.w.net.line_vias(l).is_empty());
    assert!(!a.line_broken(l) && !on(&a, l, far));

    // `vias_now` keeps a live waypoint even when the running path misses it (no E5 drop).
    let missed = crate::track::vias::Via {
        piece: far,
        key: 0,
        s: (a.w.net.edge_len[far as usize] * 0.5) as f32,
        hop: (stops_broken[0], stops_broken[1]),
        hop_idx: 0,
        run: 0,
    };
    a.w.net.line_vias[l as usize].push(missed);
    assert_eq!(a.w.net.vias_now(l), vec![missed], "vias_now keeps live waypoint missed by path");
    a.w.net.line_vias[l as usize].clear();
}

/// T-6146: lay real crossovers + two-way south approaches on `a - ja` and `jb - b` so westbound trains can reach a
/// south-side bypass off a continuing double without hidden switches.
fn add_bypass_crossovers(t: &mut TrackApi, a_ja: u32, jb_b: u32, ja: u32, jb: u32) {
    use crate::track::wasm::test_util::{at_node, ends, node_near};
    for (e, x1, x2) in [(a_ja, 300.0, 500.0), (jb_b, 5500.0, 5700.0)] {
        t.set_route_join(&[x1, 2.0, x2, -2.0]);
        assert_eq!(t.add_route(&ends([2.0, e as f64, x1, 2.0, 0.0], [2.0, e as f64, x2, -2.0, 0.0]), &[], 1, false), 0, "{}", t.issues());
        let (n1, n2) = (node_near(t, x1, 0.0), node_near(t, x2, 0.0));
        t.set_route_join(&[x1, -2.0, x2, 2.0]);
        assert_eq!(t.add_route(&ends(at_node(t, n1), at_node(t, n2)), &[], 1, false), 0, "{}", t.issues());
    }
    t.set_route_join(&[]);
    let (n500, n5500) = (node_near(t, 500.0, 0.0), node_near(t, 5500.0, 0.0));
    for (m, n) in [(n500, ja), (jb, n5500)] {
        let app = (0..t.w.net.edge_count() as u32)
            .find(|&e| t.w.net.edge_ok(e) && t.w.net.edge_a[e as usize] == m && t.w.net.edge_b[e as usize] == n && t.w.net.edge_tracks[e as usize] == 2)
            .unwrap();
        let south_s = t.w.net.slot_ways(app).iter().position(|&w| w == crate::track::compile::WAY_AB).unwrap() as u8;
        assert_eq!(t.set_tracks_way(&[app], &[south_s], &[3]), 0, "{}", t.issues());
    }
}

/// T-6022 (Opus fix 1): on a runs-once line, a live `run == 1` waypoint either moves onto run 0 when run 0 can pass it
/// or the edit is refused; a track edit that breaks lap 1 breaks the line rather than running one-way past it.
#[test]
fn t6022_runs_once_moves_or_refuses_return_via() {
    let mut w = world();
    let a = node(&mut w, 0.0, 0.0, 0);
    let ja = node(&mut w, 1000.0, 0.0, 0);
    let jb = node(&mut w, 5000.0, 0.0, 0);
    let b = node(&mut w, 6000.0, 0.0, 0);
    let c = node(&mut w, 6800.0, 1500.0, 0);
    let p1 = node(&mut w, 2000.0, -1000.0, 0);
    let p2 = node(&mut w, 4000.0, -1000.0, 0);
    let a_ja = edge(&mut w, a, ja, &[], 0).unwrap();
    edge(&mut w, ja, jb, &[], 0).unwrap();
    let jb_b = edge(&mut w, jb, b, &[], 0).unwrap();
    let d1 = single_edge(&mut w, ja, p1, &[(1500.0, 0.0), (1500.0, -1000.0)]);
    let pass = single_edge(&mut w, p1, p2, &[]);
    let d3 = single_edge(&mut w, p2, jb, &[(4500.0, -1000.0), (4500.0, 0.0)]);
    // T-6146: bypass lies on the double's centre line past RANK_D; record its south (eastbound) side joins as drawn.
    for (e, end, join) in [(d1, 0, crate::track::tracks::Join::Right), (d3, 1, crate::track::tracks::Join::Left)] {
        let mut d = w.net.edge_data(e).unwrap();
        d.tracks.recs_mut()[0].join[end] = join;
        w.apply(lay_piece(&w.net, e, d)).unwrap();
    }
    edge(&mut w, b, c, &[(6800.0, 0.0)], 0).unwrap();
    edge(&mut w, c, a, &[(6800.0, 8000.0), (-800.0, 8000.0), (-800.0, 0.0)], 0).unwrap();
    for n in [a, b, c] {
        station(&mut w, n, 200);
    }
    let mut t = TrackApi::new(-73.985, 40.758, true);
    t.set_cash(1e9);
    t.w = w;
    add_bypass_crossovers(&mut t, a_ja, jb_b, ja, jb);
    assert_eq!(t.set_edges_oneway(&[d1, pass, d3], &[1, 1, 1]), 0, "{}", t.issues());

    // 1. Unpaired 1-way eastbound waypoint on run 1 of CCW loop [C, B, A, C]: making it one-way (CCW only) is refused.
    let l = t.new_line_id();
    assert_eq!(t.set_line_with_trains(l, &[c, b, a, c], 6, 4, 2, 30.0, 180.0, 0, 0, "CCW".into()), 0, "{}", t.issues());
    assert_eq!(t.set_line_exact(l, true), 0, "{}", t.issues());
    assert_eq!(t.set_stops(l, &[c, b, a, c]), 0, "{}", t.issues());
    assert_eq!(t.add_line_via(l, pass, 0, 0.5), 0, "{}", t.issues());
    assert_eq!(t.w.net.line_vias(l)[0].run, 1);

    let vias_before = t.w.net.line_vias(l).to_vec();
    assert_ne!(t.set_line_one_way(l, true), 0, "one-way refused when unpaired run-1 via cannot move to run 0");
    assert!(!t.line_one_way(l));
    assert_eq!(t.w.net.line_vias(l), vias_before.as_slice());
    assert!(!t.line_broken(l));

    // Breaking lap 1's access to `pass` breaks the line rather than falling back to one-way-by-track.
    assert_eq!(t.set_edges_oneway(&[d1, pass, d3], &[2, 1, 1]), 0, "{}", t.issues());
    assert!(t.line_broken(l), "unreachable run-1 via breaks two-way loop instead of running one-way past it");
    assert_eq!(t.w.net.line_vias(l).len(), 1);
    assert_eq!(t.undo(), 0, "{}", t.issues());
    assert!(!t.line_broken(l));

    // 2. When `pass` is two-way (has a partner), making the loop one-way moves the run-1 waypoint onto run 0.
    assert_eq!(t.set_edges_oneway(&[d1, pass, d3], &[3, 3, 3]), 0, "{}", t.issues());
    assert_eq!(t.set_line_one_way(l, true), 0, "{}", t.issues());
    assert!(t.line_one_way(l));
    assert!(!t.line_broken(l));
    assert_eq!(t.w.net.line_vias(l).len(), 1);
    assert_eq!(t.w.net.line_vias(l)[0].run, 0, "paired run-1 via moved to run 0");
    assert!(on(&t, l, pass), "run 0 passes the moved waypoint");
}

/// T-6022 / T-6122: a loop set One way with a forward (`run == 0`) waypoint on two-way track keeps running when
/// the arc goes one way; the both-ways version breaks with `NoLapBack`.
#[test]
fn t6022_one_way_by_track_loop_with_forward_via_stays_running() {
    let mut w = world();
    let a = node(&mut w, 0.0, 0.0, 0);
    let ja = node(&mut w, 1000.0, 0.0, 0);
    let jb = node(&mut w, 5000.0, 0.0, 0);
    let b = node(&mut w, 6000.0, 0.0, 0);
    let c = node(&mut w, 6800.0, 1500.0, 0);
    let p1 = node(&mut w, 2000.0, -1000.0, 0);
    let p2 = node(&mut w, 4000.0, -1000.0, 0);
    let a_ja = edge(&mut w, a, ja, &[], 0).unwrap();
    edge(&mut w, ja, jb, &[], 0).unwrap();
    let jb_b = edge(&mut w, jb, b, &[], 0).unwrap();
    let d1 = single_edge(&mut w, ja, p1, &[(1500.0, 0.0), (1500.0, -1000.0)]);
    let pass = single_edge(&mut w, p1, p2, &[]);
    let d3 = single_edge(&mut w, p2, jb, &[(4500.0, -1000.0), (4500.0, 0.0)]);
    // T-6146: bypass lies on the double's centre line past RANK_D; record its south (eastbound) side joins as drawn,
    // pinned two-way so the side joins don't infer one-way.
    for (e, end) in [(d1, Some((0, crate::track::tracks::Join::Right))), (pass, None), (d3, Some((1, crate::track::tracks::Join::Left)))] {
        let mut d = w.net.edge_data(e).unwrap();
        d.tracks.recs_mut()[0].way = 3;
        if let Some((k, join)) = end {
            d.tracks.recs_mut()[0].join[k] = join;
        }
        w.apply(lay_piece(&w.net, e, d)).unwrap();
    }
    edge(&mut w, b, c, &[(6800.0, 0.0)], 0).unwrap();
    let arc = single_edge(&mut w, c, a, &[(6800.0, 8000.0), (-800.0, 8000.0), (-800.0, 0.0)]);
    for n in [a, b, c] {
        station(&mut w, n, 200);
    }
    let mut t = TrackApi::new(-73.985, 40.758, true);
    t.set_cash(1e9);
    t.w = w;
    add_bypass_crossovers(&mut t, a_ja, jb_b, ja, jb);

    let l = t.new_line_id();
    assert_eq!(t.set_line_with_trains(l, &[a, b, c, a], 6, 4, 2, 30.0, 180.0, 0, 0, "CW".into()), 0, "{}", t.issues());
    assert!(!t.line_one_way(l));
    assert_eq!(t.add_line_via(l, pass, 0, 0.5), 0, "{}", t.issues());
    assert_eq!(t.w.net.line_vias(l)[0].run, 0);
    assert!(t.w.net.via_has_partner(&t.w.net.line_vias(l)[0]), "two-way single track is its own partner");

    // Both-ways loop: making the north arc 1-way CW (`c -> a`) breaks it with NoLapBack.
    assert_eq!(t.set_edges_oneway(&[arc], &[1]), 0, "{}", t.issues());
    assert!(t.line_broken(l), "both-ways loop without return lap is broken");
    assert_eq!(t.w.net.check_line(l), Err(crate::track::net::Issue::NoLapBack { line: l }));

    // Restore arc, set loop One way, then make the arc 1-way CW: keeps running and passes `pass` on run 0.
    assert_eq!(t.set_edges_oneway(&[arc], &[0]), 0, "{}", t.issues());
    assert_eq!(t.set_line_one_way(l, true), 0, "{}", t.issues());
    assert_eq!(t.set_edges_oneway(&[arc], &[1]), 0, "{}", t.issues());
    assert!(!t.line_broken(l), "one-way loop with forward via stays running");
    assert!(t.line_one_way(l));
    assert_eq!(t.w.net.line_vias(l).len(), 1);
    assert_eq!(t.w.net.line_vias(l)[0].run, 0);
    assert!(on(&t, l, pass), "run 0 still passes the forward waypoint");
}

/// T-6040 Guard W: reversing a line's stops moves an unpaired one-way waypoint to the run passing its stops in order
/// (open line and two-way loop), or refuses the reorder when neither run passes them in order (one-way loop).
#[test]
fn t6040_one_way_waypoint_moves_on_reverse_or_refuses() {
    let (mut a, l, [sa, _, _, sb], far, detour_edges) = single_bypass_line();
    assert_eq!(a.set_edges_oneway(&detour_edges, &[1, 1, 1]), 0, "{}", a.issues());
    assert_eq!(a.add_line_via_at(l, far, 0, 0.5, 0, 0, -1, -1, None), 0, "{}", a.issues());
    assert_eq!(a.w.net.line_vias(l).len(), 1);
    assert_eq!(a.w.net.line_vias(l)[0].run, 0);
    assert!(on(&a, l, far));

    assert_eq!(a.set_stops(l, &[sb, sa]), 0, "{}", a.issues());
    assert_eq!(a.w.net.line_vias(l).len(), 1);
    assert_eq!(a.w.net.line_vias(l)[0].run, 1, "one-way waypoint moved to return run");
    assert!(!a.line_broken(l), "line stays running");
    let (_, back) = a.w.net.back_run(l).expect("return run");
    assert!(back.iter().any(|&p| path_edge(p) == far), "return path passes the waypoint's track");

    // Loop fixture: reversing a one-way loop is refused with stops and waypoint unchanged; reversing a two-way loop
    // moves the unpaired one-way waypoint to run 1 and keeps `[na, nc, nb, na]`.
    let make_loop = |one_way: bool| {
        let mut w = world();
        let na = node(&mut w, 0.0, 0.0, 0);
        let ja = node(&mut w, 1000.0, 0.0, 0);
        let jb = node(&mut w, 5000.0, 0.0, 0);
        let nb = node(&mut w, 6000.0, 0.0, 0);
        let nc = node(&mut w, 6800.0, 1500.0, 0);
        let p1 = node(&mut w, 2000.0, -1000.0, 0);
        let p2 = node(&mut w, 4000.0, -1000.0, 0);
        edge(&mut w, na, ja, &[], 0).unwrap();
        edge(&mut w, ja, jb, &[], 0).unwrap();
        edge(&mut w, jb, nb, &[], 0).unwrap();
        let d1 = single_edge(&mut w, ja, p1, &[(1500.0, 0.0), (1500.0, -1000.0)]);
        let pass = single_edge(&mut w, p1, p2, &[]);
        let d3 = single_edge(&mut w, p2, jb, &[(4500.0, -1000.0), (4500.0, 0.0)]);
        edge(&mut w, nb, nc, &[(6800.0, 0.0)], 0).unwrap();
        edge(&mut w, nc, na, &[(6800.0, 8000.0), (-800.0, 8000.0), (-800.0, 0.0)], 0).unwrap();
        for n in [na, nb, nc] {
            station(&mut w, n, 200);
        }
        let mut t = TrackApi::new(-73.985, 40.758, true);
        t.set_cash(1e9);
        t.w = w;
        assert_eq!(t.set_edges_oneway(&[d1, pass, d3], &[1, 1, 1]), 0, "{}", t.issues());
        let l2 = t.new_line_id();
        assert_eq!(t.set_line_with_trains(l2, &[na, nb, nc, na], 6, 4, 2, 30.0, 180.0, 0, 0, "CW".into()), 0, "{}", t.issues());
        if one_way {
            assert_eq!(t.set_line_one_way(l2, true), 0, "{}", t.issues());
        }
        assert_eq!(t.add_line_via_at(l2, pass, 0, 0.5, 0, 0, -1, -1, None), 0, "{}", t.issues());
        assert!(on(&t, l2, pass));
        (t, l2, [na, nb, nc], pass)
    };

    let (mut t, l2, [na, nb, nc], pass) = make_loop(true);
    assert_ne!(t.set_stops(l2, &[na, nc, nb, na]), 0, "reversing one-way loop against unpaired waypoint is refused");
    assert_eq!(t.w.net.line_stops(l2), &[na, nb, nc, na], "refused reorder leaves stored stops unchanged");
    assert_eq!(t.w.net.line_vias(l2).len(), 1);
    assert_eq!(t.w.net.line_vias(l2)[0].run, 0);
    assert!(!t.line_broken(l2));
    assert!(on(&t, l2, pass), "original one-way loop still passes waypoint on run 0");

    let (mut t3, l3, [na3, nb3, nc3], pass3) = make_loop(false);
    assert_eq!(t3.set_stops(l3, &[na3, nc3, nb3, na3]), 0, "{}", t3.issues());
    assert_eq!(t3.w.net.line_stops(l3), &[na3, nc3, nb3, na3], "two-way loop keeps reversed order without extra stop");
    assert_eq!(t3.w.net.line_vias(l3).len(), 1);
    assert_eq!(t3.w.net.line_vias(l3)[0].run, 1, "two-way loop reversal moves one-way waypoint to run 1");
    assert!(!t3.line_broken(l3));
    let (_, back3) = t3.w.net.back_run(l3).expect("two-way loop return run");
    assert!(back3.iter().any(|&p| path_edge(p) == pass3), "return lap passes the moved waypoint");
}

/// T-6040 (from T-6022): `route_cycle` refuses to reach a wrong-way one-way waypoint by repeating a directed segment.
#[test]
fn t6040_route_cycle_blocks_wrong_way_via_loop() {
    let (mut a, l, _, far, detour_edges) = single_bypass_line();
    assert_eq!(a.set_edges_oneway(&detour_edges, &[1, 1, 1]), 0, "{}", a.issues());
    assert_eq!(a.add_line_via_at(l, far, 0, 0.5, 0, 0, -1, -1, None), 0, "{}", a.issues());
    assert!(on(&a, l, far));

    // Flipping all three bypass legs west makes `far` wrong-way for run 0: `route_cycle` must not loop over `ja - jb`
    // twice to reach it, so the line breaks and keeps the live waypoint.
    assert_eq!(a.set_edges_oneway(&detour_edges, &[2, 2, 2]), 0, "{}", a.issues());
    assert!(a.line_broken(l), "wrong-way one-way waypoint breaks line instead of looping");
    assert_eq!(a.w.net.line_vias(l).len(), 1, "live waypoint stays in line_vias");
}

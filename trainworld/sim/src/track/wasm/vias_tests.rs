//! T-4929: rail waypoints. A waypoint moves a line's route onto its track with its stops as they were, a stop put in its
//! hop keeps it, the save carries it, the track's removal drops it, and on a pair the run the other way takes it.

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

fn on(a: &TrackApi, l: u32, e: u32) -> bool {
    a.w.net.line_path(l).iter().any(|&p| path_edge(p) == e)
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
    assert_eq!(vias.len(), 5);
    assert_eq!((vias[0], vias[1], vias[3], vias[4]), (far as f64, 0.0, 0.0, 0.0));
    assert!((vias[2] - 0.5).abs() < 1e-3, "{vias:?}");
    assert_eq!(a.w.net.line_vias(l)[0].hop, (sa, sb));
    assert_eq!(a.removal_lines(&[far], &[]), vec![l as f64, 0.0, 0.0, 1.0], "removal asks about losing the waypoint");
    let nodes: Vec<u32> = a.w.net.line_path(l).iter().map(|&p| a.w.net.path_nodes(p).1).collect();
    assert!(nodes.contains(&x1) && nodes.contains(&x2), "it passes X1 and X2");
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
        let (ops, _) = a.unjoin_near(kept, len / 4.0, len).expect("the halves join");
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

/// A hidden twin's data holds no waypoints, as `set_line` stores it: the twin is not rewritten on every edit.
#[test]
fn a_twin_holds_no_waypoints() {
    let (mut a, l, _, far) = detour_line();
    assert_eq!(a.add_line_via(l, far, 0, 0.5), 0, "{}", a.issues());
    let d = a.w.net.line_data(l).unwrap();
    assert_eq!(d.vias.len(), 1);
    assert!(crate::track::twin::twin_data(l, &d, d.stops.clone(), d.path.clone(), vec![], None).vias.is_empty());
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
    assert_eq!(a.line_vias(l).len(), 5);
    assert!((a.line_vias(l)[2] - 0.75).abs() < 1e-3);
    // one undo moves it back to 0.25
    assert_eq!(a.undo(), 0);
    assert!((a.line_vias(l)[2] - 0.25).abs() < 1e-3);
}

use super::*;
use crate::track::tests::{edge, node, single, station, world};
use crate::track::wasm::test_util::api_bare as api;

use super::stop_edit_tests::detour_fixture as detour;

/// T-2895: an order the player set stays through later stop edits, a click fits a new stop in
/// without moving the others, Sort stops gives the order back to the game, and undo and a save
/// carry the bit.
#[test]
fn a_hand_order_is_kept_until_sorted() {
    let (w, [sa, x1, x2, sb]) = detour();
    let mut a = api();
    a.set_auto_crossovers(true);
    a.set_cash(1e9);
    a.w = w;
    for &c in a.w.net.node_ports[x1 as usize].ends().to_vec().iter() {
        let e = c >> 1;
        if a.w.net.edge_tracks[e as usize] == 2 {
            assert_eq!(a.set_tracks_way(&[e, e], &[0, 1], &[3, 3]), 0, "{}", a.issues());
        }
    }
    let id = a.new_line_id();
    assert_eq!(a.set_line_with_trains(id, &[sa, sb], 6, 4, 2, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
    if a.blueprint_cost() > 0.0 {
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
    }
    assert!(!a.line_hand(id));
    assert!(!a.save().windows(4).any(|w| w == b"LHO1"), "no hand order: no block");
    // set_stops keeps this order too; order_stops also marks it the player's
    assert_eq!(a.order_stops(id, &[x1, sa, sb]), 0, "{}", a.issues());
    assert_eq!(a.w.net.line_stops(id), &[x1, sa, sb]);
    assert!(a.line_hand(id));
    assert_eq!(a.line_reversals(id), [1.0], "trains reverse at A");
    // a click adds X2 where it costs least, the rest as they were
    assert_eq!(a.add_stop(id, x2), 0, "{}", a.issues());
    let got = a.w.net.line_stops(id).to_vec();
    assert_eq!(got.iter().filter(|&&s| s != x2).copied().collect::<Vec<_>>(), [x1, sa, sb], "{got:?}");
    assert!(a.line_hand(id));
    // a copy keeps the order and the bit
    let copy = a.new_line_id();
    assert_eq!(a.copy_line(id, copy, "L copy".into()), 0, "{}", a.issues());
    assert!(a.line_hand(copy));
    assert_eq!(a.undo(), 0);
    // the save carries it; without the block the line loads as any other
    let bytes = a.save();
    let at = bytes.windows(4).rposition(|w| w == b"LHO1").expect("LHO1 written");
    let mut b = api();
    assert!(b.load(&bytes));
    assert!(b.line_hand(0));
    assert_eq!(b.w.net.line_stops(0).len(), got.len());
    assert!(save::decode(&bytes[..at]).map(|n| n.line_hand.iter().all(|&h| !h)).unwrap());
    // Sort stops: quickest round trip (never slower than before) and the bit off
    let before_cost = super::route_search::line_cycle_cost(&a.w.net, id, &a.w.net.line_data(id).unwrap()).unwrap();
    assert_eq!(a.sort_stops(id), 0, "{}", a.issues());
    assert!(!a.line_hand(id));
    let after_cost = super::route_search::line_cycle_cost(&a.w.net, id, &a.w.net.line_data(id).unwrap()).unwrap();
    assert!(after_cost <= before_cost + 0.001, "sorted {after_cost:.3} s > before {before_cost:.3} s");
    assert!(!a.save().windows(4).any(|w| w == b"LHO1"));
    // one undo each: the sort, the click, the order
    assert_eq!(a.undo(), 0);
    assert_eq!((a.w.net.line_stops(id).to_vec(), a.line_hand(id)), (got, true));
    assert_eq!(a.undo(), 0);
    assert_eq!(a.undo(), 0);
    assert_eq!((a.w.net.line_stops(id), a.line_hand(id)), (&[sa, sb][..], false));
}

/// T-2895: S0 - T - J - M along x, a branch J - B leaving J towards M, and two stations on track
/// of their own. From B a train reaches M only by turning at the junction, which no train does
/// (S0 - T is one-way single track toward T, so no train turns at S0's track end, T-3595).
#[test]
fn an_order_with_no_route_names_its_hop() {
    let mut w = world();
    let s0 = node(&mut w, -3000.0, 0.0, 0);
    let t = node(&mut w, 0.0, 0.0, 0);
    let j = node(&mut w, 3000.0, 0.0, 0);
    let m = node(&mut w, 6000.0, 0.0, 0);
    let b = node(&mut w, 5000.0, 1500.0, 0);
    let z0 = node(&mut w, 0.0, 9000.0, 0);
    let z1 = node(&mut w, 3000.0, 9000.0, 0);
    let id = w.net.alloc_edge();
    w.apply(Op::Edge { id, data: Some(EdgeData { a: s0, b: t, tracks: crate::track::tracks::Tracks::single(1, Default::default()), pis: vec![], built: true, off: false, thru: vec![], kind: TrackKind::Regular, sep: false, day: 0, limit: 0, ramp: 0, bundle: Default::default() }) }).unwrap();
    single(&mut w, t, j, &[], 0).unwrap();
    edge(&mut w, j, m, &[], 0).unwrap();
    edge(&mut w, j, b, &[(3400.0, 0.0)], 0).unwrap();
    edge(&mut w, z0, z1, &[], 0).unwrap();
    for n in [s0, t, m, b, z0, z1] {
        station(&mut w, n, 200);
    }
    let mut a = api();
    a.set_auto_crossovers(true);
    a.set_cash(1e9);
    a.w = w;
    let id = a.new_line_id();
    assert_eq!(a.set_line_with_trains(id, &[b, t, m], 6, 4, 2, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
    if a.blueprint_cost() > 0.0 {
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
    }
    assert_eq!(a.line_reversals(id), [1.0], "B, T, M reverses at T");
    assert_ne!(a.order_stops(id, &[t, b, m]), 0);
    assert_eq!(a.issue_kinds(), "OneWayReach");
    assert!(a.order_fault(&[t, b, m]).is_empty(), "OneWayReach keeps the LinePath wording back");
    assert_eq!((a.w.net.line_stops(id), a.line_hand(id)), (&[b, t, m][..], false), "a refused order changes nothing");
    assert_ne!(a.order_stops(id, &[s0, t, z1]), 0);
    assert_eq!(a.issue_kinds(), "LinePath");
    assert_eq!(a.order_fault(&[s0, t, z1]), [0.0, t as f64, z1 as f64]);
    assert_ne!(a.order_stops(id, &[z0, j]), 0);
    assert_eq!(a.issue_kinds(), "LinePath");
    assert!(a.order_fault(&[z0, j]).is_empty(), "a junction is no stop: no hop to name");
    // T-2920 stage 2 / T-6024: order_gap marks refused gaps as 0 before the drop
    // stops = [b, t, m], dragging t (from = 1): gap 0 -> [t, b, m] refused, gap 3 -> [b, m, t] refused
    assert_eq!((0..=3).map(|g| a.order_gap(id, 1, g)).collect::<Vec<_>>(), [0.0, 0.0, 0.0, 0.0]);
}

/// T-6024: on ordinary double track with no bare-end turnaround, a Y-junction order `[t, b, m]`
/// fails with `LinePath` (never a false `OneWayReach`) and `order_fault` names `[1, b, m]`.
#[test]
fn t6024_junction_fault_on_double_track_y() {
    let mut w = world();
    let s0 = node(&mut w, -3000.0, 0.0, 0);
    let t = node(&mut w, 0.0, 0.0, 0);
    let j = node(&mut w, 3000.0, 0.0, 0);
    let m = node(&mut w, 6000.0, 0.0, 0);
    let b = node(&mut w, 5000.0, 1500.0, 0);
    edge(&mut w, s0, t, &[], 0).unwrap();
    edge(&mut w, t, j, &[], 0).unwrap();
    edge(&mut w, j, m, &[], 0).unwrap();
    edge(&mut w, j, b, &[(3400.0, 0.0)], 0).unwrap();
    for n in [t, m, b] {
        station(&mut w, n, 200);
    }
    let mut a = api();
    a.set_auto_crossovers(false);
    a.set_cash(1e9);
    a.w = w;
    let id = a.new_line_id();
    assert_eq!(a.set_line_with_trains(id, &[t, m], 6, 4, 2, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
    assert_ne!(a.order_stops(id, &[t, b, m]), 0);
    assert_eq!(a.issue_kinds(), "LinePath");
    assert_eq!(a.order_fault(&[t, b, m]), [1.0, b as f64, m as f64]);
}

/// T-5683 / T-6024: with default settings (auto crossovers on), dragging into the Y-junction order
/// `[t, b, m]` still fails with `LinePath` and `order_fault` still reports `[1, b, m]`.
#[test]
fn t6024_junction_fault_on_double_track_y_default_settings() {
    let mut w = world();
    let s0 = node(&mut w, -3000.0, 0.0, 0);
    let t = node(&mut w, 0.0, 0.0, 0);
    let j = node(&mut w, 3000.0, 0.0, 0);
    let m = node(&mut w, 6000.0, 0.0, 0);
    let b = node(&mut w, 5000.0, 1500.0, 0);
    edge(&mut w, s0, t, &[], 0).unwrap();
    edge(&mut w, t, j, &[], 0).unwrap();
    edge(&mut w, j, m, &[], 0).unwrap();
    edge(&mut w, j, b, &[(3400.0, 0.0)], 0).unwrap();
    for n in [t, m, b] {
        station(&mut w, n, 200);
    }
    let mut a = api();
    assert!(a.auto_crossovers(), "default game has auto-crossovers on");
    a.set_cash(1e9);
    a.w = w;
    let id = a.new_line_id();
    assert_eq!(a.set_line_with_trains(id, &[t, m], 6, 4, 2, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
    assert_ne!(a.order_stops(id, &[t, b, m]), 0);
    assert_eq!(a.issue_kinds(), "LinePath");
    assert_eq!(a.order_fault(&[t, b, m]), [1.0, b as f64, m as f64]);
}

/// T-5683: on plain double track where no slot reaches `b`, `add_stop` refuses `LinePath` and
/// `click_path` sends tier 3 (not 11 / `OneWayReach`).
#[test]
fn t5683_no_slot_on_double_track_refuses_line_path_tier_3() {
    let mut w = world();
    let t = node(&mut w, 0.0, 0.0, 0);
    let j = node(&mut w, 3000.0, 0.0, 0);
    let m = node(&mut w, 6000.0, 0.0, 0);
    let m2 = node(&mut w, 9000.0, 0.0, 0);
    let b = node(&mut w, 5000.0, 1500.0, 0);
    edge(&mut w, t, j, &[], 0).unwrap();
    edge(&mut w, j, m, &[], 0).unwrap();
    edge(&mut w, m, m2, &[], 0).unwrap();
    edge(&mut w, j, b, &[(3400.0, 0.0)], 0).unwrap();
    for n in [m, m2, b] {
        station(&mut w, n, 200);
    }
    let mut a = api();
    a.set_cash(1e9);
    a.w = w;
    let id = a.new_line_id();
    assert_eq!(a.set_line_with_trains(id, &[m, m2], 6, 4, 2, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
    a.set_auto_crossovers(false);
    a.auto_turnbacks = false;
    assert_eq!(a.click_path(id, b)[0], 3.0, "click_path must send tier 3 (LinePath), not 11");
    assert_ne!(a.add_stop(id, b), 0);
    assert_eq!(a.issue_kinds(), "LinePath");
}

/// T-2920 stage 2 / T-6024: order_gap marks gaps that add a reversal (2) vs clean moves (1) and no-ops (0).
#[test]
fn order_gaps_marks_reversing_gaps() {
    let (w, [sa, x1, x2, sb]) = detour();
    let mut a = api();
    a.w = w;
    let id = a.new_line_id();
    assert_eq!(a.set_line_with_trains(id, &[sa, x1, x2, sb], 6, 4, 2, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
    // dragging sa (from = 0): gaps 0 and 1 are no-ops (0); gap 2 -> [x1, sa, x2, sb] reverses at sa (2)
    let gaps: Vec<f64> = (0..=4).map(|g| a.order_gap(id, 0, g)).collect();
    assert_eq!(gaps.len(), 5);
    assert_eq!(gaps[0], 0.0);
    assert_eq!(gaps[1], 0.0);
    assert_eq!(gaps[2], 2.0, "moving A between X1 and X2 adds a reversal");
}

/// T-6024 (R36): `order_gap` agrees with `order_stops` (accepted or crossover offer) for every
/// `(from, gap)` and leaves the line's stops, path, and `hand` untouched.
#[test]
fn t6024_drag_hint_is_the_drop() {
    let (w, [sa, x1, x2, sb]) = detour();
    let mut a = api();
    a.w = w;
    let id = a.new_line_id();
    assert_eq!(a.set_line_with_trains(id, &[sa, x1, x2, sb], 6, 4, 2, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
    let stops0 = a.w.net.line_stops(id).to_vec();
    let path0 = a.w.net.line_path(id).to_vec();
    let hand0 = a.line_hand(id);
    let n = stops0.len();
    let mut hints = vec![];
    for from in 0..n {
        for gap in 0..=n {
            hints.push((from, gap, a.order_gap(id, from as u32, gap as u32)));
        }
    }
    assert_eq!(a.w.net.line_stops(id), stops0.as_slice(), "order_gap leaves stops unchanged");
    assert_eq!(a.w.net.line_path(id), path0.as_slice(), "order_gap leaves path unchanged");
    assert_eq!(a.line_hand(id), hand0, "order_gap leaves hand unchanged");
    for (from, gap, hint) in hints {
        if gap == from || gap == from + 1 {
            assert_eq!(hint, 0.0, "no-op ({from}, {gap})");
            continue;
        }
        let mut trial: Vec<u32> = stops0.iter().enumerate().filter(|&(k, _)| k != from).map(|(_, &s)| s).collect();
        let to = if gap > from { gap - 1 } else { gap };
        trial.insert(to, stops0[from]);
        let r = a.order_stops(id, &trial);
        let offered = !a.crossover_offer_info().is_empty();
        let ok = r == 0 || offered;
        assert_eq!(hint != 0.0, ok, "({from}, {gap}) trial={trial:?} hint={hint} r={r} offered={offered}");
        if r == 0 {
            assert_eq!(a.undo(), 0);
        }
    }
}

/// T-2920 stage 3: a station already stopped at once is still offered in passed_stations when the
/// path passes it a second time, and stop_passed / set_stops add the second stop keeping the path.
#[test]
fn passed_stations_and_stop_passed_allow_stopping_twice() {
    // A - Y - J along x, plus branch from junction near Y to B: line [A, Y, J, B] runs A -> Y -> J,
    // reverses at J, then runs back through Y to B.
    let mut w = world();
    let sa = node(&mut w, 0.0, 0.0, 0);
    let y = node(&mut w, 3000.0, 0.0, 0);
    let j = node(&mut w, 6000.0, 0.0, 0);
    let jb = node(&mut w, 1500.0, 0.0, 0);
    let sb = node(&mut w, 0.0, 3000.0, 0);
    edge(&mut w, sa, jb, &[], 0).unwrap();
    edge(&mut w, jb, y, &[], 0).unwrap();
    single(&mut w, y, j, &[], 0).unwrap();
    edge(&mut w, jb, sb, &[(1000.0, 0.0), (500.0, 1500.0)], 0).unwrap();
    for n in [sa, y, j, sb] {
        station(&mut w, n, 200);
    }
    let mut a = api();
    a.w = w;
    let id = a.new_line_id();
    assert_eq!(a.set_line_with_trains(id, &[sa, y, j, sb], 6, 4, 2, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
    assert_eq!(a.w.net.line_stops(id), &[sa, y, j, sb]);
    let path0 = a.w.net.line_path(id).to_vec();
    // gap 2 (between J and B) passes Y again even though Y is already stop 1
    assert_eq!(a.passed_stations(id), [2.0, y as f64]);
    // stop_passed adds the second stop at Y, keeping the path untouched
    assert_eq!(a.stop_passed(id, y), 0, "{}", a.issues());
    assert_eq!(a.w.net.line_stops(id), &[sa, y, j, y, sb]);
    assert_eq!(a.w.net.line_path(id), path0.as_slice());
    assert!(a.passed_stations(id).is_empty());
    assert_ne!(a.stop_passed(id, y), 0, "no unstopped pass of Y left");
    // undo and test via set_stops (as the panel's Add passed button does)
    assert_eq!(a.undo(), 0);
    assert_eq!(a.set_stops(id, &[sa, y, j, y, sb]), 0, "{}", a.issues());
    assert_eq!(a.w.net.line_stops(id), &[sa, y, j, y, sb]);
    assert!(a.passed_stations(id).is_empty());
    // T-2920: dragging a stop so two identical stops sit side by side is refused rather than dropping one
    assert_eq!((0..=5).map(|g| a.order_gap(id, 2, g)).collect::<Vec<_>>(), [0.0; 6], "moving J out of [A, Y, J, Y, B] always leaves Y, Y adjacent");
    assert_eq!((a.order_gap(id, 1, 3), a.order_gap(id, 1, 4)), (0.0, 0.0), "dropping the first Y next to the second is refused");
    assert_ne!(a.order_stops(id, &[sa, y, y, j, sb]), 0);
    assert_ne!(a.order_stops(id, &[sa, j, y, y, sb]), 0);
    assert_eq!(a.w.net.line_stops(id), &[sa, y, j, y, sb], "refused repeat-stop drop keeps both stops");
}

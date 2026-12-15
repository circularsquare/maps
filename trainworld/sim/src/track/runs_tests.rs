//! T-5416: unit and property tests for `runs.rs`, `autofill`, `settle_auto`, `sync_stops`,
//! one-run clicks, removals, `LRS1` save/migration, and Group B unification invariants.

use super::*;
use crate::track::net::PlatformAt;
use crate::track::save::{decode_read, encode};
use crate::track::wasm::test_util::{api_rich as api, draw_xo, ones_at, plat_of, saved_row, scenes};
use crate::track::wasm::{PlatReach, TrackApi, REACH_STRIDE};

#[test]
fn t6348_return_rows_keep_platform_visits_in_travel_order() {
    let s = scenes::double_line();
    let net = &s.a.w.net;
    let mut d = net.line_data(s.line).unwrap();
    let [a, b, c] = [d.stops[0], s.mid, *d.stops.last().unwrap()];
    d.runs[1] = vec![RunStop::auto(c), RunStop::pinned(b, 1, Some(0)), RunStop::pinned(b, 0, Some(1)), RunStop::auto(a)];
    d.exact = true;
    let (nodes, rows) = d.return_rows(net);
    assert_eq!(nodes, [c, b, a]);
    assert_eq!(rows, [0..1, 1..3, 3..4]);
    let (_, padded) = service_rows(&d.runs[1], &[a, b, u32::MAX, c], true);
    assert!(padded[2].is_empty());
    assert_eq!(padded.into_iter().rev().flatten().collect::<Vec<_>>(), [0, 1, 2, 3]);
}

#[test]
fn t6392_a_stop_in_neither_run_fails_the_line_check() {
    let mut s = scenes::double_line();
    let net = &mut s.a.w.net;
    for run in &mut net.line_runs[s.line as usize] {
        run.retain(|stop| stop.serves != s.mid);
    }
    assert!(matches!(net.check_line(s.line), Err(crate::track::net::Issue::StopsOffPath { line }) if line == s.line));
}

fn has_offer(t: &TrackApi) -> bool {
    !t.crossover_offer_info().is_empty()
}

fn corridor(tracks: u8, xs: &[(f64, &str)]) -> (TrackApi, Vec<u32>) {
    let s = scenes::straight(tracks, xs[xs.len() - 1].0 + 600.0, xs);
    (s.a, s.stations)
}

#[test]
fn t5416_click_edits_one_run() {
    let (mut t, st) = corridor(2, &[(500.0, "A"), (1500.0, "B"), (2500.0, "C"), (3500.0, "D")]);
    let (a, b, c, d) = (st[0], st[1], st[2], st[3]);
    let l = t.new_line_id();
    assert_eq!(t.set_line_with_trains(l, &[a, d], 6, 4, 2, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", t.issue_text());
    assert_eq!(t.set_line_exact(l, true), 0, "{}", t.issue_text());

    // Click B's side-1 platform: adds a Pinned stop to run 1 only; run 0 is untouched element-for-element.
    let r0_before = t.w.net.line_runs(l)[0].clone();
    let b_s1 = t.w.net.side_places(b, 1)[0];
    assert_eq!(t.platform_stop(l, b, 1, b_s1 as u32), 0, "{}", t.issue_text());
    assert_eq!(t.w.net.line_runs(l)[0], r0_before, "run 0 untouched when clicking B side 1");
    assert_eq!(t.w.net.line_runs(l)[1].len(), 3, "run 1 gained B");
    assert!(t.w.net.line_runs(l)[1].iter().any(|s| s.node == b && s.side == 1 && s.is_pinned()));

    // On a line whose return run is already asymmetric (manual), clicking C side 0 edits only run 0.
    let r1_before = t.w.net.line_runs(l)[1].clone();
    let c_s0 = t.w.net.side_places(c, 0)[0];
    assert_eq!(t.platform_stop(l, c, 0, c_s0 as u32), 0, "{}", t.issue_text());
    assert_eq!(t.w.net.line_runs(l)[1], r1_before, "manual return run untouched when clicking C side 0");
    assert!(t.w.net.line_runs(l)[0].iter().any(|s| s.node == c && s.side == 0 && s.is_pinned()));
}

#[test]
fn t5416_auto_not_wiped_and_pinned_stays() {
    let (mut t, st) = corridor(4, &[(600.0, "A"), (1800.0, "B"), (3000.0, "C")]);
    let (a, b, c) = (st[0], st[1], st[2]);
    let l = t.new_line_id();
    assert_eq!(t.set_line_with_trains(l, &[a, b, c], 4, 2, 0, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", t.issue_text());
    assert!(t.w.net.line_runs(l)[0].iter().all(|s| !s.is_pinned()), "simple line starts all Auto");

    let b0_before = t.w.net.line_runs(l)[0][1];
    let c0_before = t.w.net.line_runs(l)[0][2];
    let places_b0 = t.w.net.side_places(b, 0);
    assert!(places_b0.len() >= 2, "4-track station has >=2 eastbound platforms");
    let alt_b0 = places_b0.iter().copied().find(|&p| Some(p) != b0_before.place).unwrap();

    // Pick-platform click at B pins B to alt_b0 while leaving A and C Auto.
    let code = t.platform_stop(l, b, 0, alt_b0 as u32);
    if code != 0 && has_offer(&t) {
        assert_eq!(t.accept_crossover_offer(), 0, "{}", t.issue_text());
    } else {
        assert_eq!(code, 0, "{}", t.issue_text());
    }
    let runs = t.w.net.line_runs(l);
    let b_stop = runs[0].iter().find(|s| s.node == b).unwrap();
    assert!(b_stop.is_pinned() && b_stop.place == Some(alt_b0), "B pinned to clicked platform");
    let c_stop = runs[0].iter().find(|s| s.node == c).unwrap();
    assert!(!c_stop.is_pinned(), "C stays Auto");
    // Auto may re-settle to another platform (staying on B's track and crossing at C is faster than a mid-run
    // 55 km/h crossover back), so only require it was settled rather than wiped.
    assert_eq!(c_stop.side, c0_before.side, "Auto stop at C keeps its side");
    assert!(c_stop.place.is_some(), "Auto stop at C not wiped");
}

#[test]
fn t5416_stops_at_pick_after_add() {
    let (mut t, st) = corridor(4, &[(600.0, "A"), (1800.0, "B"), (3000.0, "C")]);
    let (a, b, c) = (st[0], st[1], st[2]);
    let l = t.new_line_id();
    assert_eq!(t.set_line_with_trains(l, &[a, c], 4, 2, 0, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", t.issue_text());
    assert_eq!(t.set_line_exact(l, true), 0, "{}", t.issue_text());
    let b_s0 = t.w.net.side_places(b, 0)[0];
    let code = t.platform_stop(l, b, 0, b_s0 as u32);
    if code != 0 && has_offer(&t) {
        assert_eq!(t.accept_crossover_offer(), 0, "{}", t.issue_text());
    } else {
        assert_eq!(code, 0, "{}", t.issue_text());
    }
    let places = plat_of(&t.w.net, l);
    assert!(places.contains(&(b, 0, b_s0)), "routed path actually stops at ({b}, 0, {b_s0}): {places:?}");
}

#[test]
fn t5416_can_equals_click_and_dry_is_clean() {
    let layouts: &[(u8, bool, bool)] = &[
        (2, false, false),
        (2, true, false),
        (2, true, true),
        (4, false, false),
        (4, true, false),
    ];
    for &(tracks, exact, break_first) in layouts {
        let (mut t, st) = corridor(tracks, &[(500.0, "A"), (1500.0, "B"), (2500.0, "C"), (3500.0, "D")]);
        let l = t.new_line_id();
        assert_eq!(t.set_line_with_trains(l, &[st[0], st[1], st[3]], 4, 2, 0, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", t.issue_text());
        if exact {
            assert_eq!(t.set_line_exact(l, true), 0, "{}", t.issue_text());
        }
        if break_first {
            assert_eq!(t.remove_exact_stop(l, 0, 2), 0, "{}", t.issue_text());
        }
        let rows = t.line_platforms(l);
        for c in rows.chunks_exact(7) {
            let (s, side, on, place) = (c[0] as u32, c[1] as u8, c[3] == 1.0, c[4] as u32);
            let issues_before = t.issue_text();
            let offer_before = has_offer(&t);
            let reach = if on { PlatReach::Ok } else { t.can_platform_stop(l, s, side, place) };
            assert_eq!(t.issue_text(), issues_before, "dry run must not touch issues");
            assert_eq!(has_offer(&t), offer_before, "dry run must not touch crossover_offer");

            // Replay on a fresh clone to verify `can_platform_stop == Ok` <=> click succeeds or opens an offer.
            let snap = t.save();
            let mut probe = api();
            assert!(probe.load(&snap));
            probe.set_cash(1e9);
            let code = probe.platform_stop(l, s, side as u32, place);
            let accepted = code == 0 || has_offer(&probe);
            assert_eq!(
                reach == PlatReach::Ok,
                accepted,
                "tracks={tracks} exact={exact} break={break_first} s={s} side={side} place={place} on={on}: reach={reach:?} code={code} offer={}",
                has_offer(&probe)
            );
        }
    }
}

#[test]
fn t5475_previews_leave_the_game_as_it_was() {
    for tracks in [1u8, 2] {
        let (mut t, st, l, x_mid) = if tracks == 1 {
            let s = scenes::single_loop();
            (s.a, vec![s.west, s.loop_station, s.east], s.line, 1500.0)
        } else {
            let (mut t, st) = corridor(2, &[(500.0, "A"), (1500.0, "B"), (2500.0, "C"), (3500.0, "D")]);
            let l = t.new_line_id();
            assert_eq!(t.set_line_with_trains(l, &[st[0], st[1], st[3]], 4, 2, 0, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", t.issue_text());
            // A second line broken before the previews so mending trials and `line_broken` restore are exercised.
            let broken = t.new_line_id();
            assert_eq!(t.add_route(&crate::track::wasm::test_util::ends(crate::track::wasm::test_util::free(0.0, 1000.0), crate::track::wasm::test_util::free(2000.0, 1000.0)), &[], 2, false), 0, "{}", t.issue_text());
            let b_edge = scenes::piece_near(&t, 1000.0, 1000.0);
            assert_eq!(t.add_station_as(3, b_edge, 400.0, 1000.0, 120, "X".into(), 0, 2, 400.0, 1000.0), 0, "{}", t.issue_text());
            assert_eq!(t.add_station_as(3, b_edge, 1600.0, 1000.0, 120, "Y".into(), 0, 2, 1600.0, 1000.0), 0, "{}", t.issue_text());
            let (sx, sy) = (scenes::station_named(&t, "X"), scenes::station_named(&t, "Y"));
            assert_eq!(t.set_line_with_trains(broken, &[sx, sy], 4, 2, 0, 30.0, 180.0, 0, 0, "B".into()), 0, "{}", t.issue_text());
            assert_eq!(t.set_line_exact(broken, true), 0, "{}", t.issue_text());
            let b_mid = scenes::piece_near(&t, 1000.0, 1000.0);
            assert_eq!(t.delete_track(b_mid, 0), 0, "{}", t.issue_text());
            assert!(t.line_broken(broken), "second line must be broken before previews");
            (t, st, l, 2000.0)
        };
        assert_eq!(t.set_line_exact(l, true), 0, "{}", t.issue_text());
        // Leave a real edit on the redo stack so any preview that clears redo is caught.
        assert_eq!(t.remove_exact_stop(l, 0, 2), 0, "{}", t.issue_text());
        assert_eq!(t.undo(), 0, "{}", t.issue_text());
        assert!(t.can_redo(), "redo stack non-empty before previews");

        // Prime kept so any preview that dirties `kept` (including `kept.extras`) bumps `kept_gen()`.
        let _ = t.kept_gen();
        let snap = |t: &mut TrackApi| {
            (t.save(), t.can_undo(), t.can_redo(), t.issue_text(), has_offer(t), t.removal_done(), t.kept_gen(), t.w.net.line_broken.clone())
        };
        let before = snap(&mut t);
        let check = |t: &mut TrackApi, what: &str| assert_eq!(snap(t), before, "tracks={tracks}: {what} changed game state");

        let mut any_off_line_reachable = false;
        for &s in &st {
            let reach = t.platform_reach(l, s);
            if !t.w.net.line_stops(l).contains(&s) && reach.chunks_exact(REACH_STRIDE).any(|c| c[2] == 1.0) {
                any_off_line_reachable = true;
            }
            check(&mut t, "platform_reach");
            let _ = t.click_path(l, s);
            check(&mut t, "click_path");
        }
        if tracks == 2 {
            assert!(any_off_line_reachable, "at least one off-line platform must be reachable");
        }
        let e = scenes::piece_near(&t, x_mid, 0.0);
        let rem_piece = t.removal_report(&[e], &[], &[], &[], u32::MAX);
        assert!(rem_piece.first() == Some(&0.0) && rem_piece.len() > 1, "tracks={tracks}: whole-piece removal_report should succeed and name affected lines: {rem_piece:?}");
        check(&mut t, "removal_report whole piece");
        let rem_station = t.removal_report(&[], &[], &[], &[st[1]], u32::MAX);
        assert!(rem_station.first() == Some(&0.0) && rem_station.len() > 1, "tracks={tracks}: station removal_report should succeed and name affected lines: {rem_station:?}");
        check(&mut t, "removal_report station");
        let rem_slot = t.removal_report(&[e], &[0], &[], &[], u32::MAX);
        if tracks == 2 {
            assert!(rem_slot.first() == Some(&0.0) && rem_slot.len() > 1, "slot removal_report should succeed and name affected lines: {rem_slot:?}");
        }
        check(&mut t, "removal_report slot");
        if tracks == 2 {
            let way = t.track_way_effects(&[e], &[0], &[1]);
            assert!(!way.is_empty(), "track_way_effects should name affected lines");
            check(&mut t, "track_way_effects");
        } else {
            let ow = t.oneway_effects_many(&[e], &[1]);
            assert!(!ow.is_empty(), "oneway_effects_many should name affected lines");
            check(&mut t, "oneway_effects_many");
        }
        assert_eq!(t.redo(), 0, "tracks={tracks}: redo still works after previews: {}", t.issue_text());
    }
}

#[test]
fn t5416_removal_never_refuses() {
    for &exact in &[false, true] {
        let (mut t, st) = corridor(2, &[(500.0, "A"), (1500.0, "B"), (2500.0, "C")]);
        let l = t.new_line_id();
        assert_eq!(t.set_line_with_trains(l, &st, 4, 2, 0, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", t.issue_text());
        if exact {
            assert_eq!(t.set_line_exact(l, true), 0, "{}", t.issue_text());
        }
        // Remove stops one by one via drop_stop (by stop index): never refuses, line is valid or has empty path.
        for idx in [1u32, 1, 0] {
            assert_eq!(t.drop_stop(l, idx), 0, "drop_stop never refuses: {}", t.issue_text());
            assert!(
                t.w.net.line_path(l).is_empty() || t.w.net.check_line(l).is_ok(),
                "after drop_stop({idx}), line either passes check_line or has empty path"
            );
        }
    }

    // Station delete never refuses even on an exact line.
    let (mut t, st) = corridor(2, &[(500.0, "A"), (1500.0, "B"), (2500.0, "C")]);
    let l = t.new_line_id();
    assert_eq!(t.set_line_with_trains(l, &st, 4, 2, 0, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", t.issue_text());
    assert_eq!(t.set_line_exact(l, true), 0, "{}", t.issue_text());
    assert_eq!(t.remove_station(st[1]), 0, "remove_station never refuses: {}", t.issue_text());
    assert!(t.w.net.line_path(l).is_empty() || t.w.net.check_line(l).is_ok());
}

#[test]
fn t5416_views_derive_from_runs_and_edge_cases() {
    let (mut t, st) = corridor(2, &[(500.0, "A"), (1500.0, "B"), (2500.0, "C")]);
    let (a, b, c) = (st[0], st[1], st[2]);
    let l = t.new_line_id();
    assert_eq!(t.set_line_with_trains(l, &[a, b, c], 4, 2, 0, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", t.issue_text());
    let d = t.w.net.line_data(l).unwrap();
    let mut expected = d.clone();
    expected.sync_stops(&t.w.net);
    assert_eq!(d.stops, expected.stops);

    // Run-1-only station keeps its entry in `ones`.
    assert_eq!(t.set_line_exact(l, true), 0, "{}", t.issue_text());
    assert_eq!(t.remove_exact_stop(l, 0, 1), 0, "{}", t.issue_text());
    let d2 = t.w.net.line_data(l).unwrap();
    assert!(!d2.runs[0].iter().any(|s| s.node == b));
    assert!(d2.runs[1].iter().any(|s| s.node == b));
    let ones2 = t.w.net.line_ones(l);
    assert_eq!(ones2, ones_at(&t.w.net, l).as_slice());
    assert!(ones2.iter().any(|&(n, _)| n == b), "run-1-only station kept in ones: {ones2:?}");

    // One-way line has empty `ones`.
    let mut d_ow = d.clone();
    d_ow.one_way = true;
    d_ow.runs[1].clear();
    d_ow.sync_stops(&t.w.net);
    assert!(d_ow.run_rules(&t.w.net).ones.is_empty(), "one-way line has empty ones");
}

#[test]
fn t5416_autofill_promotes_end_and_drop_station_dedups() {
    let (t, st) = corridor(2, &[(500.0, "A"), (1500.0, "B"), (2500.0, "C")]);
    let (a, b, c) = (st[0], st[1], st[2]);
    // Old runs: A - B(one-way, only in run 0) - C. Removing C promotes B to terminus of both runs -> run 1 = [B, A].
    let old: Runs = [
        vec![RunStop::auto(a), RunStop::auto(b), RunStop::auto(c)],
        vec![RunStop::auto(c), RunStop::auto(a)],
    ];
    let next = autofill(&t.w.net, &old, &[a, b], false, None);
    assert_eq!(next[0].iter().map(|s| s.node).collect::<Vec<_>>(), vec![a, b]);
    assert_eq!(next[1].iter().map(|s| s.node).collect::<Vec<_>>(), vec![b, a], "B promoted to run 1 terminus");

    // drop_station collapses adjacent stops at the same node on different platforms into one.
    let mut r: Runs = [
        vec![RunStop::pinned(a, 0, Some(0)), RunStop::pinned(b, 0, Some(0)), RunStop::pinned(a, 1, Some(1))],
        vec![],
    ];
    drop_station(&mut r, |s| s.node != b);
    assert_eq!(r[0].len(), 1, "adjacent A stops collapse to one after dropping B: {:?}", r[0]);
}

#[test]
fn t5416_exact_off_all_auto_and_lrs1_roundtrip() {
    let (mut t, st) = corridor(2, &[(500.0, "A"), (1500.0, "B"), (2500.0, "C")]);
    let l = t.new_line_id();
    assert_eq!(t.set_line_with_trains(l, &st, 4, 2, 0, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", t.issue_text());
    assert_eq!(t.set_line_exact(l, true), 0, "{}", t.issue_text());
    assert_eq!(t.remove_exact_stop(l, 0, 1), 0, "{}", t.issue_text());
    assert!(!t.w.net.line_runs(l)[0][0].is_pinned() && t.w.net.line_runs(l)[0][1..].iter().all(RunStop::is_pinned));

    let bytes = encode(&t.w.net);
    let (net2, unread) = decode_read(&bytes).unwrap();
    assert_eq!(unread, 0);
    assert_eq!(net2.line_runs(l), t.w.net.line_runs(l));
    let bytes2 = encode(&net2);
    assert_eq!(bytes, bytes2, "LRS1 encode/decode is byte-for-byte stable");

    // Turning Exact off converts Pinned -> Auto while keeping asymmetric runs intact (Q2).
    let r0_nodes: Vec<u32> = t.w.net.line_runs(l)[0].iter().map(|s| s.node).collect();
    let r1_nodes: Vec<u32> = t.w.net.line_runs(l)[1].iter().map(|s| s.node).collect();
    assert_eq!(t.set_line_exact(l, false), 0, "{}", t.issue_text());
    assert!(!t.w.net.line_exact[l as usize]);
    assert!(t.w.net.line_runs(l)[0].iter().all(|s| !s.is_pinned()));
    assert!(t.w.net.line_runs(l)[1].iter().all(|s| !s.is_pinned()));
    assert_eq!(t.w.net.line_runs(l)[0].iter().map(|s| s.node).collect::<Vec<_>>(), r0_nodes);
    assert_eq!(t.w.net.line_runs(l)[1].iter().map(|s| s.node).collect::<Vec<_>>(), r1_nodes);
}

#[test]
fn t5416_delete_platform_drops_pinned_and_keeps_auto() {
    let (mut t, st) = corridor(4, &[(600.0, "A"), (1800.0, "B"), (3000.0, "C")]);
    let (a, b, c) = (st[0], st[1], st[2]);
    let l_pin = t.new_line_id();
    assert_eq!(t.set_line_with_trains(l_pin, &[a, b, c], 4, 2, 0, 30.0, 180.0, 0, 0, "Pin".into()), 0, "{}", t.issue_text());
    assert_eq!(t.set_line_exact(l_pin, true), 0, "{}", t.issue_text());
    let l_auto = t.new_line_id();
    assert_eq!(t.set_line_with_trains(l_auto, &[a, b, c], 4, 2, 0, 30.0, 180.0, 0, 0, "Auto".into()), 0, "{}", t.issue_text());

    let pin_b0 = t.w.net.line_runs(l_pin)[0].iter().find(|s| s.node == b).unwrap().place.unwrap();
    let alt_b0 = t.w.net.side_places(b, 0).into_iter().find(|&p| p != pin_b0).unwrap();
    let y_of = |a: &TrackApi, x: f64, key: u8| {
        let e = scenes::piece_near(a, x, 0.0);
        let (s, _) = a.w.net.project(e, x, 0.0);
        a.w.net.track_pos_at(e, key, s).1
    };
    let (y0, y1) = (y_of(&t, 1100.0, pin_b0), y_of(&t, 1300.0, alt_b0));
    draw_xo(&mut t, 1100.0, y0, 1300.0, y1);
    let (y2, y3) = (y_of(&t, 2300.0, alt_b0), y_of(&t, 2500.0, pin_b0));
    draw_xo(&mut t, 2300.0, y2, 2500.0, y3);
    let pin_before = t.w.net.line_runs(l_pin).clone();
    let auto_before = t.w.net.line_runs(l_auto).clone();

    // Remove the platform at B that `l_pin` is Pinned to.
    let plat_id = t.w.net.node_platforms(b).find_map(|(id, p)| {
        matches!(p.at(), Some(PlatformAt::On { key, .. }) if key == pin_b0).then_some(id.0)
    }).unwrap();
    assert_eq!(t.set_platform_edges(b, plat_id, 0.0, 0, 0), 0, "{}", t.issue_text());

    assert!(!t.w.net.line_runs(l_pin)[0].iter().any(|s| s.node == b && s.place == Some(pin_b0)), "Pinned stop at deleted platform was dropped");
    assert!(t.w.net.line_runs(l_auto)[0].iter().any(|s| s.node == b && s.place == Some(alt_b0)), "Auto stop at B stayed and re-settled to alt platform");
    assert!(t.w.net.line_breaks(l_auto).is_empty(), "Auto line holds I1/I2 after re-settling: {:?}", t.w.net.line_breaks(l_auto));

    // One undo restores the platform and both lines.
    assert_eq!(t.undo(), 0, "{}", t.issue_text());
    assert_eq!(t.w.net.line_runs(l_pin), &pin_before);
    assert_eq!(t.w.net.line_runs(l_auto), &auto_before);

    // Without crossovers to the other eastbound track, removing B's platform has no route to re-settle onto, so the
    // Auto stop at B is dropped cleanly with no I1/I2 breaks, and one undo restores it.
    let (mut t2, st2) = corridor(4, &[(600.0, "A"), (1800.0, "B"), (3000.0, "C")]);
    let (a2, b2, c2) = (st2[0], st2[1], st2[2]);
    let l2 = t2.new_line_id();
    assert_eq!(t2.set_line_with_trains(l2, &[a2, b2, c2], 4, 2, 0, 30.0, 180.0, 0, 0, "AutoNoXo".into()), 0, "{}", t2.issue_text());
    let b2_place = t2.w.net.line_runs(l2)[0].iter().find(|s| s.node == b2).unwrap().place.unwrap();
    let l2_before = t2.w.net.line_runs(l2).clone();
    let plat2 = t2.w.net.node_platforms(b2).find_map(|(id, p)| {
        matches!(p.at(), Some(PlatformAt::On { key, .. }) if key == b2_place).then_some(id.0)
    }).unwrap();
    assert_eq!(t2.set_platform_edges(b2, plat2, 0.0, 0, 0), 0, "{}", t2.issue_text());
    assert!(!t2.w.net.line_runs(l2)[0].iter().any(|s| s.node == b2), "Auto stop at B dropped when no route reaches alt platform");
    assert!(t2.w.net.line_breaks(l2).is_empty(), "Auto line holds I1/I2 after dropping B: {:?}", t2.w.net.line_breaks(l2));
    assert_eq!(t2.undo(), 0, "{}", t2.issue_text());
    assert_eq!(t2.w.net.line_runs(l2), &l2_before);
}

#[test]
fn t5416_group_b_asymmetric_exact_and_stop_tiers() {
    let (mut t, st) = corridor(2, &[(500.0, "A"), (1500.0, "B"), (2500.0, "C"), (3500.0, "D")]);
    let (a, b, c, d) = (st[0], st[1], st[2], st[3]);
    let l = t.new_line_id();
    assert_eq!(t.set_line_with_trains(l, &[a, b, c, d], 4, 2, 0, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", t.issue_text());
    assert_eq!(t.set_line_exact(l, true), 0, "{}", t.issue_text());
    // Make B run-1-only by removing B from run 0.
    assert_eq!(t.remove_exact_stop(l, 0, 1), 0, "{}", t.issue_text());
    assert!(!t.w.net.line_runs(l)[0].iter().any(|s| s.node == b));
    assert!(t.w.net.line_runs(l)[1].iter().any(|s| s.node == b));

    // Group B #2: stop_tiers includes Run-1-only station B as tier 0.0 (stopping).
    let tiers = t.stop_tiers(l);
    let b_tier = tiers.chunks_exact(3).find(|r| r[0] as u32 == b).map(|r| r[1]);
    assert_eq!(b_tier, Some(0.0), "run-1-only stop B must appear in stop_tiers as tier 0.0: {tiers:?}");
    assert_eq!(t.click_path(l, b)[0], -1.0, "click_path on run-1-only stop B keeps bulk tier 0");

    // Group B #1: dropping C (index 1 in run 0 = [A, C, D]) preserves asymmetric B in run 1.
    let c_idx = t.w.net.line_runs(l)[0].iter().position(|s| s.node == c).unwrap() as u32;
    assert_eq!(t.drop_stop(l, c_idx), 0, "{}", t.issue_text());
    assert!(!t.w.net.line_runs(l)[0].iter().any(|s| s.node == b), "run 0 still skips B after drop_stop(C)");
    assert!(t.w.net.line_runs(l)[1].iter().any(|s| s.node == b), "run 1 still stops at B after drop_stop(C)");

    // T-6006: plain click on run-1-only stop B takes it out of both runs.
    assert_eq!(t.toggle_stop(l, b), 0, "{}", t.issue_text());
    assert!(!stops_at(t.w.net.line_runs(l), b), "B must be in neither run after toggle_stop");
}

#[test]
fn t5416_remove_lone_run0_stop_keeps_run0_first() {
    let s = 7;
    let mut r: Runs = [vec![RunStop::pinned(s, 0, Some(0))], vec![RunStop::pinned(s, 1, Some(1))]];
    assert!(remove_at(&mut r, 0, 0));
    assert_eq!(r, [vec![RunStop::pinned(s, 1, Some(1))], vec![]], "the stop left moves to run 0");
}

#[test]
fn t5416_migrated_one_way_stop_sets_one_as_auto() {
    let (mut t, st) = corridor(2, &[(500.0, "A"), (1500.0, "B"), (2500.0, "C")]);
    let b = st[1];
    let l = t.new_line_id();
    assert_eq!(t.set_line_with_trains(l, &st, 4, 2, 0, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", t.issue_text());
    let b_s1 = t.w.net.side_places(b, 1)[0];
    assert_eq!(t.platform_stop(l, b, 1, b_s1 as u32), 0, "{}", t.issue_text());
    assert!(ones_at(&t.w.net, l).iter().any(|&(n, sd)| n == b && sd == 0), "B one way: {:?}", ones_at(&t.w.net, l));

    // A pre-LRS1 save puts its stop blocks in `load_table`: fill the row from the views and derive runs again.
    let i = l as usize;
    let row = saved_row(&t.w.net, l);
    t.w.net.load_table.lines.resize_with(i + 1, Default::default);
    t.w.net.load_table.lines[i] = row;
    t.w.net.line_runs[i] = [vec![], vec![]];
    t.w.net.migrate_runs();
    let kept: Vec<&RunStop> = t.w.net.line_runs(l).iter().flatten().filter(|s| s.serves == b).collect();
    assert_eq!(kept.len(), 1, "{:?}", t.w.net.line_runs(l));
    assert!(kept[0].pin == Pin::Auto && kept[0].one && kept[0].place.is_none() && kept[0].side == 0, "{:?}", kept[0]);
}

fn migrated_ring_with_one_way_stops() -> (TrackApi, u32, [u32; 5]) {
    let s = scenes::double_ring();
    let (mut t, a, b, c, d) = (s.a, s.st_a, s.st_b, s.st_c, s.st_d);
    let l = t.new_line_id();
    let stops = [a, b, c, d, a];
    assert_eq!(t.set_line_with_trains(l, &stops, 6, 4, 2, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", t.issue_text());
    assert_eq!(t.set_line_one_way(l, false), 0, "{}", t.issue_text());
    let net = &mut t.w.net;
    let arrival = |path: &[PathEntry], st| {
        let sn = net.stop_nodes_for(path, &stops);
        let k = sn.nodes.iter().position(|&n| n == st).unwrap();
        net.arrive_side(sn.arr[k - 1]).unwrap()
    };
    let mut row = saved_row(net, l);
    row.ones = vec![(b, arrival(net.line_path(l), b)), (c, arrival(&net.back_path(l).unwrap(), c))];
    let i = l as usize;
    net.load_table.lines.resize_with(i + 1, Default::default);
    net.load_table.lines[i] = row;
    net.line_runs[i] = [vec![], vec![]];
    net.line_back[i] = None;
    t.w.reload();
    (t, l, stops)
}

#[test]
fn t6419_old_one_way_mark_on_a_ring_keeps_it_in_one_lap() {
    let (t, l, [a, b, c, d, _]) = migrated_ring_with_one_way_stops();
    let net = &t.w.net;
    let runs = net.line_runs(l);
    let laps = runs.each_ref().map(|run| run.iter().map(|s| (s.serves, s.one)).collect::<Vec<_>>());
    assert_eq!(laps, [
        vec![(a, false), (b, true), (d, false), (a, false)],
        vec![(a, false), (d, false), (c, true), (a, false)],
    ]);
    assert!(!net.runs_off_path(runs, [net.line_path(l), &net.back_path(l).unwrap()], net.line_balloon(l)));
}

#[test]
fn t6423_a_ring_lap_made_again_keeps_its_one_way_stop() {
    let (mut t, l, [_, b, ..]) = migrated_ring_with_one_way_stops();
    let check = |runs: &Runs, b: u32| {
        assert!(runs[0].iter().any(|s| s.serves == b && s.one), "{runs:?}");
        assert!(!runs[1].is_empty() && !runs[1].iter().any(|s| s.serves == b), "{runs:?}");
    };
    let net = &mut t.w.net;
    let i = l as usize;
    net.line_runs[i][1].clear();
    net.line_back[i] = None;
    let path = net.line_path(l);
    let filled = autofill_in(net, net.line_runs(l), net.line_stops(l), false, Some(PathHint::Run0(path)), &ComplexesOnce::new());
    check(&filled, b);
    // Without a partner on one piece, keep_backs leaves the empty return for the load fill.
    let piece = crate::track::net::path_edge(path[0]);
    for track in net.edge_recs[piece as usize].recs_mut() {
        track.partner = None;
    }
    t.w.reload();
    let net = &t.w.net;
    check(net.line_runs(l), b);
    assert!(!t.line_broken(l), "{:?}", net.check_line(l));
    assert!(!net.runs_off_path(net.line_runs(l), [net.line_path(l), &net.back_path(l).unwrap()], net.line_balloon(l)));

    let (mut t, l, [_, b, ..]) = migrated_ring_with_one_way_stops();
    assert_eq!(t.set_line_one_way(l, true), 0, "{}", t.issue_text());
    assert_eq!(t.set_line_one_way(l, false), 0, "{}", t.issue_text());
    check(t.w.net.line_runs(l), b);
}

#[test]
fn t6128_old_one_way_mark_on_an_end_keeps_it_in_both_runs() {
    let (mut t, st) = corridor(2, &[(500.0, "A"), (1500.0, "B"), (2500.0, "C")]);
    let a = st[0];
    let l = t.new_line_id();
    assert_eq!(t.set_line_with_trains(l, &st, 4, 2, 0, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", t.issue_text());
    assert_eq!(t.set_line_exact(l, true), 0, "{}", t.issue_text());
    assert!(t.w.net.can_one_stop(a), "end station A can hold a one-way mark");

    let back = t.w.net.back_path(l).unwrap();
    let arr = t.w.net.arrive_side(*back.last().unwrap()).unwrap();
    let mut row = saved_row(&t.w.net, l);
    row.ones.push((a, 1 - arr));

    let i = l as usize;
    t.w.net.load_table.lines.resize_with(i + 1, Default::default);
    t.w.net.load_table.lines[i] = row;
    t.w.net.line_runs[i] = [vec![], vec![]];
    t.w.net.migrate_runs();

    let runs = t.w.net.line_runs(l);
    assert_eq!(runs[0].first().map(|s| s.node), Some(a), "A stays run 0's first stop: {runs:?}");
    assert_eq!(runs[1].last().map(|s| s.node), Some(a), "A stays run 1's last stop: {runs:?}");
    let back = t.w.net.back_path(l).unwrap_or_default();
    assert!(!t.w.net.runs_off_path(runs, [t.w.net.line_path(l), &back], t.w.net.line_balloon(l)), "runs stand on path: {:?}", t.w.net.line_breaks(l));
}

#[test]
fn t6392_migration_keeps_partner_when_neither_run_serves_a_stop() {
    use crate::track::net::{path_key, with_part};
    let (mut a, stops) = corridor(4, &[(500.0, "West"), (2000.0, "Mid"), (3500.0, "East")]);
    let (west, mid, east) = (stops[0], stops[1], stops[2]);
    let l = a.w.net.alloc_line();
    let i = l as usize;
    let mut line = crate::track::tests::line_data(&a.w, &[], l, None);
    let net = &mut a.w.net;
    // A pre-cycle save has a straight outward path without today's terminal crossovers.
    let (piece, cut) = net.cut_at(mid).unwrap();
    let outward = net.entry_for(piece, 0);
    line.path = vec![with_part(outward, cut), with_part(outward, cut + 1)];
    line.stops = stops;
    line.legacy_ends = vec![west, east];
    net.set_line(l, Some(line)).unwrap();
    // The old one-way mark skips Mid on the return, but the outward track lost its platform.
    let mut station = net.station_data(mid).unwrap();
    station.at.retain(|at| at.place() != path_key(outward));
    net.set_station(mid, Some(station)).unwrap();
    net.load_table.lines.resize_with(i + 1, Default::default);
    net.load_table.lines[i].ones.push((mid, 0));
    net.line_runs[i] = [vec![], vec![]];

    assert!(net.migrate_runs());
    let runs = net.line_runs(l);
    assert!(!runs[0].iter().any(|stop| stop.serves == mid));
    assert_eq!(runs[1].get(1), Some(&RunStop::auto(mid)));
    assert_eq!(net.line_back[i].as_ref().unwrap().stops, [east, mid, west]);
    assert!(net.line_breaks(l).is_empty(), "{:?}", net.line_breaks(l));
}

/// T-5677: a pre-LRS1 line with no stored return takes its partner return as both run 1 and `line_back` during
/// `migrate_runs`, before `keep_backs` runs.
#[test]
fn t5677_migrate_runs_fills_partner_return_before_keep_backs() {
    let mut t = api();
    assert_eq!(t.add_route(&[0.0, 0.0, 200.0, 0.0, 0.0, 0.0, 0.0, 800.0, 0.0, 0.0], &[], 1, false), 0, "{}", t.issue_text());
    let e = (0..t.w.net.edge_count() as u32).find(|&e| t.w.net.edge_ok(e)).unwrap();
    let (a, b) = (t.w.net.edge_a[e as usize], t.w.net.edge_b[e as usize]);
    assert_eq!(t.add_station_as(1, a, 200.0, 0.0, 120, "A".into(), 2, 1, 200.0, 0.0), 0, "{}", t.issue_text());
    assert_eq!(t.add_station_as(1, b, 800.0, 0.0, 120, "B".into(), 2, 1, 800.0, 0.0), 0, "{}", t.issue_text());
    let l = t.new_line_id();
    assert_eq!(t.set_line_with_trains(l, &[a, b], 4, 2, 0, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", t.issue_text());
    let i = l as usize;
    let fwd = run_nodes(t.w.net.line_runs(l), t.w.net.line_stops(l), 0);
    let mut bwd = run_nodes(t.w.net.line_runs(l), t.w.net.line_stops(l), 1);
    bwd.reverse();
    assert!(
        t.w.net.partner_back(t.w.net.line_stops(l), t.w.net.line_path(l), t.w.net.line_rules(l), [&fwd, &bwd]).is_ok(),
        "single-track line has a partner return"
    );
    let row = saved_row(&t.w.net, l);
    t.w.net.load_table.lines.resize_with(i + 1, Default::default);
    t.w.net.load_table.lines[i] = row;
    t.w.net.line_runs[i] = [vec![], vec![]];
    t.w.net.line_back[i] = None;
    assert!(t.w.net.migrate_runs(), "migrate_runs reports conversion");
    assert!(t.w.net.load_table.lines.is_empty(), "load_table emptied");
    assert!(t.w.net.line_back[i].is_some(), "partner return stored by migrate_runs before keep_backs");
    assert!(!t.w.net.line_runs[i][1].is_empty(), "run 1 derived from partner return");
    let _ = t.w.net.keep_backs();
    assert!(t.w.net.check_line(l).is_ok(), "line runs after keep_backs");
}

/// T-5416b: what the app reads while an exact line is built by platform clicks from 0 stops (A side 0, A side 1, then
/// B): each hover (`platform_reach`) says Ok before its click, each click adds one `line_visits` row with pin 1, an `on`
/// circle's click takes its stop off, and Exact off turns every row's pin to 0.
#[test]
fn t5416_exact_clicks_from_zero_stops_as_the_app_reads_them() {
    let (mut t, st) = corridor(2, &[(500.0, "A"), (2500.0, "B")]);
    let (a, b) = (st[0], st[1]);
    t.set_auto_crossovers(true);
    let l = t.new_line_id();
    assert_eq!(t.set_line_with_trains(l, &[], 4, 2, 0, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", t.issue_text());
    assert_eq!(t.set_line_exact(l, true), 0, "{}", t.issue_text());
    // The shared terminus ends run 0 and starts run 1, so `line_visits` lists it twice; `exactRows.ts` shows it once.
    let rows = |t: &TrackApi| {
        let mut r = t.line_visits(l).chunks_exact(7).map(|v| (v[2] as u32, v[4] as u8, v[6] as u8)).collect::<Vec<_>>();
        r.dedup();
        r
    };
    let reach = |t: &mut TrackApi, s: u32, side: u8, place: u8| {
        t.platform_reach(l, s).chunks_exact(REACH_STRIDE).find(|r| r[0] as u8 == side && r[1] as u8 == place).map(|r| r[2])
    };
    for (k, (s, side)) in [(a, 0u8), (a, 1), (b, 0)].into_iter().enumerate() {
        let place = t.w.net.side_places(s, side)[0];
        assert_eq!(reach(&mut t, s, side, place), Some(1.0), "click {k}: hover says Ok");
        let code = t.platform_stop(l, s, side as u32, place as u32);
        if code != 0 && has_offer(&t) {
            assert_eq!(t.accept_crossover_offer(), 0, "{}", t.issue_text());
        } else {
            assert_eq!(code, 0, "click {k}: {}", t.issue_text());
        }
        let got = rows(&t);
        assert_eq!(got.len(), k + 1, "click {k} adds one row: {got:?}");
        assert!(got.contains(&(s, side, 1)), "click {k} is a Pinned row: {got:?}");
    }
    // the hover on an `on` circle and its click: the stop goes, never refused
    let place = t.w.net.side_places(b, 0)[0];
    assert_eq!(reach(&mut t, b, 0, place), Some(1.0));
    assert_eq!(t.platform_stop(l, b, 0, place as u32), 0, "{}", t.issue_text());
    assert_eq!(rows(&t), vec![(a, 1, 1)], "shared end A stays one stop after B goes: {:?}", rows(&t));
    assert_eq!(t.set_line_exact(l, false), 0, "{}", t.issue_text());
    assert!(rows(&t).iter().all(|r| r.2 == 0), "Exact off: every row Auto: {:?}", rows(&t));
}

/// T-5467: exact line `A - B - C` on double track ending `tail` m past C, with a crossover at `xo` (m along the
/// corridor). Checks its end C, run 1's first stop: one stop with run 0's last, standing where run 0 arrives, the only
/// platform of C lit. `one_y`: C has one platform, on the track nearer that y. Returns run 1's path and C's stop.
pub(crate) fn end_line(tail: f64, xo: [f64; 2], one_y: Option<f64>) -> (TrackApi, u32, Vec<u32>, Vec<PathEntry>, RunStop) {
    let scenes::Straight { a: mut t, stations: mut st } = scenes::straight(2, 2500.0 + tail, &[(500.0, "S0"), (1500.0, "S1")]);
    let (count, py) = one_y.map_or((2, 0.0), |y| (1, y));
    let e = scenes::piece_near(&t, 2500.0, 0.0);
    assert_eq!(t.add_station_as(3, e, 2500.0, 0.0, 120, "S2".into(), scenes::TEMPLATE_SIDE, count, 2500.0, py), 0, "{}", t.issue_text());
    st.push(scenes::station_named(&t, "S2"));
    draw_xo(&mut t, xo[0], 2.0, xo[1], -2.0);
    let l = t.new_line_id();
    assert_eq!(t.set_line_with_trains(l, &st, 4, 2, 1, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", t.issue_text());
    assert_eq!(t.set_line_exact(l, true), 0, "{}", t.issue_text());
    let (net, c) = (&t.w.net, st[2]);
    let runs = net.line_runs(l).clone();
    let end = runs[1][0];
    assert_eq!(end.node, c);
    assert!(end.same_plat(runs[0].last().unwrap()), "shared end C is one stop: {runs:?}");
    let came_in = *net.line_path(l).last().unwrap();
    assert_eq!(net.arrive_side(came_in), Some(end.side), "C stands where run 0 arrives");
    let lit: Vec<(u8, u8)> = t.line_platforms(l).chunks(7).filter(|x| x[0] as u32 == c && x[3] == 1.0).map(|x| (x[1] as u8, x[4] as u8)).collect();
    assert_eq!(lit, vec![(end.side, end.place.expect("C names its tracks"))], "only the platform the train stands at is lit");
    let visits: Vec<(f64, f64)> = t.line_visits(l).chunks(7).filter(|x| x[2] as u32 == c).map(|x| (x[4], x[5])).collect();
    assert_eq!(visits.len(), 2, "C ends both runs: {visits:?}");
    assert_eq!(visits[0], visits[1], "both copies of C name one platform: {visits:?}");
    let back = net.back_path(l).expect("return run");
    assert_eq!(net.start_stand(Some(came_in), &back), Some((end.side, end.place)));
    (t, l, st, back, end)
}

/// T-5467: at an end station whose track runs on past it to a crossover (Tallinn's Vineeri), the train arrives, stands,
/// and runs on past to turn: the return run's first stop is where it stands as it arrived, never the platform across
/// that it leaves by. Removing that stop drops both copies and leaves a route that closes.
#[test]
fn t5467_run_on_end_stands_where_it_arrives() {
    let (mut t, l, st, back, end) = end_line(200.0, [2580.0, 2650.0], None);
    assert_ne!(t.w.net.leave_side(back[0]), Some(end.side), "the train runs on past C to turn");
    assert_ne!(t.w.net.start_stand(None, &back), Some((end.side, end.place)), "turning at the platform would stand elsewhere");

    assert_eq!(t.remove_exact_stop(l, 1, 0), 0, "{}", t.issue_text());
    let runs = t.w.net.line_runs(l);
    assert!(runs.iter().flatten().all(|s| s.node != st[2]), "C gone from both runs: {runs:?}");
    assert_eq!(runs[0].last().map(|s| s.node), runs[1].first().map(|s| s.node), "the route still closes: {runs:?}");
    assert!(!t.w.net.line_path(l).is_empty(), "the line still runs: {}", t.issue_text());
}

/// T-5467: a plain terminus, track ending at its platform with the crossover ahead of it: the train reverses at the
/// platform, so standing as it arrived is where it leaves from, as before.
#[test]
fn t5467_terminus_turning_at_platform_is_unchanged() {
    let (t, l, _, back, end) = end_line(70.0, [2350.0, 2420.0], None);
    let came_in = *t.w.net.line_path(l).last().unwrap();
    assert_eq!(t.w.net.leave_side(back[0]), Some(end.side), "the train turns at the platform");
    assert_eq!(t.w.net.start_stand(Some(came_in), &back), t.w.net.start_stand(None, &back), "arriving and leaving agree");
}

/// T-5467: a legacy save (no `LRS1`) migrates the run-on end the same way: the return run keeps its first stop,
/// standing where the train arrived, though no platform lies on the side it leaves by.
#[test]
fn t5467_legacy_run_on_end_keeps_return_first_stop() {
    let (t, l, _, _, end) = end_line(200.0, [2580.0, 2650.0], Some(10.0));
    let net = &t.w.net;
    let (own, b) = net.back_run(l).expect("return run");
    let came_in = net.line_path(l).last().copied();
    let r1 = net.derive_run_exact_stops(&own, &b, net.line_rules(l).for_run(1), Pin::Pinned, &[], came_in);
    assert_eq!(r1.first().map(|s| (s.node, s.side, s.place)), Some((end.node, end.side, end.place)), "{r1:?}");
}

/// Helper: `kerbside` scene (two parallel single-track legs between double-track ends) with N and S linked into one complex.
fn kerbside_complex(right_hand: bool) -> (TrackApi, [u32; 4]) {
    use crate::track::wasm::test_util::{api_rich_side, at_node, ends, free, node_near};
    let mut a = api_rich_side(right_hand);
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(2000.0, 0.0)), &[], 2, false), 0, "{}", a.issue_text());
    assert_eq!(a.add_route(&ends(free(4000.0, 0.0), free(6000.0, 0.0)), &[], 2, false), 0, "{}", a.issue_text());
    a.set_auto_crossovers(true);
    let (j0, j1) = (node_near(&a, 2000.0, 0.0), node_near(&a, 4000.0, 0.0));
    for y in [40.0, -40.0] {
        assert_eq!(a.add_route(&ends(at_node(&a, j0), at_node(&a, j1)), &[3000.0, y, 0.0, 0.0], 1, false), 0, "{}", a.issue_text());
    }
    let end_station = |a: &mut TrackApi, x: f64, y: f64| -> u32 {
        let n = node_near(a, x, y);
        assert_eq!(a.add_station(1, n, x, y, 200, "T".into()), 0, "{}", a.issue_text());
        n
    };
    let station_on = |a: &mut TrackApi, x: f64, y: f64| -> u32 {
        let e = scenes::piece_near(a, x, y);
        let n = &a.w.net;
        let (px, py, _) = crate::track::geom::pos_at(n.edge_pieces(e), n.project(e, x, y).0);
        assert_eq!(a.add_station(2, e, px, py, 120, "S".into()), 0, "{}", a.issue_text());
        node_near(a, px, py)
    };
    let (p, q) = (end_station(&mut a, 0.0, 0.0), end_station(&mut a, 6000.0, 0.0));
    let (n, s) = (station_on(&mut a, 3000.0, 40.0), station_on(&mut a, 3000.0, -40.0));
    assert_eq!(a.link_stations(n, s), 0, "{}", a.issue_text());
    let cx = ComplexesOnce::new();
    let mut mem: Vec<u32> = a.w.net.complexes_in(&cx).members(n).collect();
    mem.sort_unstable();
    let mut want = vec![n, s];
    want.sort_unstable();
    assert_eq!(mem, want, "rh={right_hand}: premise members(N) == {{N, S}}");
    (a, [p, q, n, s])
}

/// T-5674 (Round 2) / T-5529 (E20): on `kerbside` (both running hands, N and S in one complex), P-N-Q stands at S for
/// the opposite run while N's leg is one-way, keeps S when flipped to two-way where reaching N needs a partway reversal
/// (E20), holds through the flip back, and passes N in the other run when the complex is separated; every line stays
/// unbroken and `resplit_routed` is None at every step.
#[test]
fn t5674_resplit_invariant_across_leg_flips() {
    for right_hand in [true, false] {
        let (mut a, [p, q, n, s]) = kerbside_complex(right_hand);
        let mk = |a: &mut TrackApi, stops: &[u32]| {
            let l = a.new_line_id();
            assert_eq!(a.set_line_with_trains(l, stops, 4, 2, 0, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issue_text());
            l
        };
        let l_pnq = mk(&mut a, &[p, n, q]);
        let lines = [l_pnq, mk(&mut a, &[p, q]), mk(&mut a, &[p, n, s, q]), mk(&mut a, &[p, n]), mk(&mut a, &[s, q])];
        let check_all = |a: &TrackApi, tag: &str| {
            let cx = ComplexesOnce::new();
            for &l in &lines {
                let net = &a.w.net;
                assert!(!net.line_broken[l as usize], "rh={right_hand} {tag} line {l} broken: {:?}", net.check_line(l));
                let d = net.line_data(l).expect("live line");
                let bp = net.back_path(l).unwrap_or_default();
                let stale = resplit_routed(net, l, &d, Some([&d.path, &bp]), &cx, |trial| {
                    let mut t = trial.clone();
                    crate::track::net::CycleInput::on_track(net, l, &mut t)
                        .then(|| ([t.path.clone(), t.back.as_ref().map_or_else(Vec::new, |b| b.path.clone())], ()))
                });
                assert!(stale.is_none(), "rh={right_hand} {tag} line {l} resplit_routed not None: {:?}\nstored={:?}", stale.map(|x| x.0), net.line_runs(l));
            }
            // T-5675: readers agree with stored runs — chip `at` matches stored stand-in, service run 0's stop node equals `run_nodes`.
            let runs = a.w.net.line_runs(l_pnq);
            let stops = a.w.net.line_stops(l_pnq);
            let fwd_expected = run_nodes(runs, stops, 0);
            let svc_run0 = &a.w.svc.lines[l_pnq as usize].runs[0];
            assert_eq!(svc_run0.stop_idx.len(), fwd_expected.len(), "rh={right_hand} {tag}: service run 0 stop count");
            for (j, &exp) in fwd_expected.iter().enumerate() {
                if !svc_run0.passes(j) {
                    assert_eq!(svc_run0.nodes[svc_run0.stop_idx[j] as usize], exp, "rh={right_hand} {tag}: service run 0 stop {j} == run_nodes");
                }
            }
            let chip = a.line_stop_picks(l_pnq);
            let has_si = runs.iter().flatten().any(|rs| rs.node == s && rs.serves == n);
            if has_si {
                assert!(chip.len() >= 4, "rh={right_hand} {tag}: chip present when stand-in stored: {chip:?}");
                let (at0, at1) = (chip[2] as u32, chip[3] as u32);
                let mut pair = [at0, at1];
                pair.sort_unstable();
                let mut want = [n, s];
                want.sort_unstable();
                assert_eq!(pair, want, "rh={right_hand} {tag}: chip at = [N, S] when stand-in stored: {chip:?}");
            }
        };
        let has_stand_in = |a: &TrackApi| {
            let runs = a.w.net.line_runs(l_pnq);
            let own = runs.iter().filter(|r| r.iter().any(|rs| rs.node == n && rs.serves == n)).count();
            let alt = runs.iter().filter(|r| r.iter().any(|rs| rs.node == s && rs.serves == n)).count();
            (own, alt)
        };
        check_all(&a, "initial");
        assert_eq!(has_stand_in(&a), (1, 1), "rh={right_hand}: initial one-way leg uses S as stand-in");

        let piece = scenes::piece_near(&a, 2500.0, 30.0);
        let orig_way = a.w.net.edge_way(piece);
        let before_two_way = a.w.net.line_runs(l_pnq).clone();
        assert_eq!(a.set_edge_oneway(piece, 3), 0, "rh={right_hand}: {}", a.issue_text());
        check_all(&a, "two-way");
        assert_eq!(has_stand_in(&a), (1, 1), "rh={right_hand}: E20 cost gate keeps stand-in S where reaching N is slower");
        assert_eq!(a.w.net.line_runs(l_pnq), &before_two_way, "rh={right_hand}: E20 cost gate keeps stored runs unchanged across two-way toggle");

        let before_back = a.w.net.line_runs(l_pnq).clone();
        assert_eq!(a.set_edge_oneway(piece, orig_way), 0, "rh={right_hand}: {}", a.issue_text());
        check_all(&a, "back-to-one-way");
        assert_eq!(a.w.net.line_runs(l_pnq), &before_back, "rh={right_hand}: flipped back keeps runs unchanged");
        assert_eq!(has_stand_in(&a), (1, 1), "rh={right_hand}: one-way leg keeps stand-in S");

        assert_eq!(a.separate(n, s, &[n, s]), 0, "rh={right_hand}: {}", a.issue_text());
        check_all(&a, "separated");
        assert_eq!(has_stand_in(&a), (1, 0), "rh={right_hand}: unlinked complex drops stand-in, other run passes N");
    }
}

/// T-5674 / T-5807 (R23): an Auto stop whose own platform does not serve its run's way stands at the station of its
/// complex that does, written by `autofill` via `serving_station`, routed on existing track with clean cost and I2;
/// a Pinned stop on `E` is never moved to `W` by `autofill_in`.
#[test]
fn an_auto_stop_stands_at_the_complex_station_serving_its_way() {
    use crate::track::net::CycleInput;
    for right_hand in [true, false] {
        let mut s = scenes::double_line();
        if !right_hand {
            let _ = s.a.flip_right_hand();
        }
        let (east_y, west_y) = if right_hand { (-10.0, 10.0) } else { (10.0, -10.0) };
        let e_edge = scenes::piece_near(&s.a, 900.0, 0.0);
        s.a.set_station_one(&[900.0, east_y]);
        assert_eq!(s.a.add_station(2, e_edge, 900.0, 0.0, 60, "E".into()), 0, "{}", s.a.issue_text());
        let e_st = scenes::station_named(&s.a, "E");
        let w_edge = scenes::piece_near(&s.a, 1050.0, 0.0);
        s.a.set_station_one(&[1050.0, west_y]);
        assert_eq!(s.a.add_station(2, w_edge, 1050.0, 0.0, 60, "W".into()), 0, "{}", s.a.issue_text());
        s.a.set_station_one(&[]);
        let w_st = scenes::station_named(&s.a, "W");
        assert_eq!(s.a.link_stations(e_st, w_st), 0, "{}", s.a.issue_text());
        assert_eq!(s.a.construct_all(), 0, "{}", s.a.issue_text());

        // Premise assertions.
        let net = &s.a.w.net;
        assert!(net.way_limited(e_st), "rh={right_hand}: E is way-limited");
        let cx = ComplexesOnce::new();
        let mut members: Vec<u32> = net.complexes_in(&cx).members(e_st).collect();
        members.sort_unstable();
        let mut want = vec![e_st, w_st];
        want.sort_unstable();
        assert_eq!(members, want, "rh={right_hand}: complex is {{E, W}}");
        assert!(net.serves_heading(w_st, PI) && !net.serves_heading(e_st, PI), "rh={right_hand}: westbound served at W, not E");

        let l = s.a.new_line_id();
        assert_eq!(s.a.set_line_with_trains(l, &[s.west, e_st, s.east], 4, 2, 0, 30.0, 180.0, 0, 0, "EW".into()), 0, "rh={right_hand}: {}", s.a.issue_text());
        let net = &s.a.w.net;
        let runs = net.line_runs(l);
        assert!(runs[1].iter().any(|rs| rs.node == w_st && rs.serves == e_st), "rh={right_hand}: run 1 lists node W, serves E: {runs:?}");

        let mut d = net.line_data(l).unwrap();
        assert!(CycleInput::on_track(net, l, &mut d), "rh={right_hand}: routes on existing track");
        let ci = CycleInput::of(net, l, &d, true).unwrap();
        let cr = ci.runs();
        let cy = net.route_cycle(&cr).expect("cycle");
        let cost = net.cycle_cost(&cr, &cy.runs).expect("cycle_cost");
        // `Pass::stops` adds a 0.01 s stand-in tie-break when an Auto stand-in stops at its stand-in (`serves != node`).
        assert!((cost + 0.01 - cy.cost_s).abs() < 1e-6, "rh={right_hand}: cycle_cost+0.01 {} != cost_s {}", cost + 0.01, cy.cost_s);
        let violations = net.line_breaks(l);
        assert!(violations.is_empty(), "rh={right_hand}: I2 clean, got {violations:?}");

        // With E Pinned in run 1, `autofill_in` keeps node E so W does not come back.
        let mut pinned_runs = d.runs.clone();
        for rs in &mut pinned_runs[1] {
            if rs.serves == e_st {
                rs.node = e_st;
                rs.pin = Pin::Pinned;
            }
        }
        let refilled = autofill_in(net, &pinned_runs, &d.stops, d.one_way, Some(PathHint::Run0(&cy.runs[0])), &cx);
        assert!(refilled[1].iter().any(|rs| rs.node == e_st && rs.serves == e_st), "rh={right_hand}: Pinned E kept by autofill_in: {refilled:?}");
        assert!(refilled[1].iter().all(|rs| rs.node != w_st), "rh={right_hand}: W does not come back: {refilled:?}");
    }
}

/// T-5674 (Finding 1): a saved P-N-Q line whose runs predate the rule (N in both runs while its leg is one-way) is
/// re-split and routed on reload, leaving it unbroken with `resplit` None.
#[test]
fn t5674_reload_resplits_and_routes_predating_line() {
    for right_hand in [true, false] {
        let (mut a, [p, q, n, s]) = kerbside_complex(right_hand);
        let l = a.new_line_id();
        assert_eq!(a.set_line_with_trains(l, &[p, n, q], 4, 2, 0, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issue_text());
        // Simulate a predating save: N listed in both runs (no stand-in at S) while N's leg is one-way.
        let saved_runs = a.w.net.line_runs[l as usize].clone();
        a.w.net.line_runs[l as usize] = [
            vec![RunStop::auto(p), RunStop::auto(n), RunStop::auto(q)],
            vec![RunStop::auto(q), RunStop::auto(n), RunStop::auto(p)],
        ];
        let bytes = encode(&a.w.net);
        a.w.net.line_runs[l as usize] = saved_runs;
        let (net2, _) = decode_read(&bytes).expect("decode");
        let w2 = crate::track::world::TrackWorld::loaded(net2, true);
        assert!(!w2.net.line_broken[l as usize], "rh={right_hand}: reloaded line is not broken: {:?}", w2.net.check_line(l));
        assert!(!w2.net.line_path(l).is_empty(), "rh={right_hand}: reloaded line is routed");
        assert!(w2.net.line_runs(l).iter().flatten().any(|rs| rs.node == s && rs.serves == n), "rh={right_hand}: reloaded line stands at S: {:?}", w2.net.line_runs(l));
        let cx = ComplexesOnce::new();
        let stale = resplit(&w2.net, w2.net.line_runs(l), w2.net.line_exact[l as usize], w2.net.line_stops(l), w2.net.line_one_way[l as usize], Some(w2.net.line_path(l)), &cx);
        assert!(stale.is_none(), "rh={right_hand}: resplit is None after reload: {stale:?}");
    }
}

/// T-5674 (Finding 2): when a complex member serving the missing way sits on a separate unconnected track, an edit
/// touching the stop proposes a stand-in whose route fails; `resplit_routed` refuses it, keeping the old runs and
/// route without breaking the line.
#[test]
fn t5674_refused_resplit_keeps_old_runs_and_route() {
    use crate::track::wasm::test_util::{ends, free};
    let mut s = scenes::double_line();
    let e_edge = scenes::piece_near(&s.a, 900.0, 0.0);
    s.a.set_station_one(&[900.0, -10.0]);
    assert_eq!(s.a.add_station(2, e_edge, 900.0, 0.0, 60, "E".into()), 0, "{}", s.a.issue_text());
    s.a.set_station_one(&[]);
    let e_st = scenes::station_named(&s.a, "E");
    assert_eq!(s.a.construct_all(), 0, "{}", s.a.issue_text());

    let l = s.a.new_line_id();
    assert_eq!(s.a.set_line_with_trains(l, &[s.west, e_st, s.east], 4, 2, 0, 30.0, 180.0, 0, 0, "EW".into()), 0, "{}", s.a.issue_text());
    let before_runs = s.a.w.net.line_runs(l).clone();
    let before_path = s.a.w.net.line_path(l).to_vec();
    let before_back = s.a.w.net.back_path(l);
    assert!(!before_runs[1].iter().any(|rs| rs.serves == e_st), "run 1 initially passes E: {before_runs:?}");

    // Build a separate, unconnected double track 200 m north with a westbound-serving station `Far`, then link it into E's complex.
    assert_eq!(s.a.add_route(&ends(free(500.0, 200.0), free(1500.0, 200.0)), &[], 2, false), 0, "{}", s.a.issue_text());
    let far_edge = scenes::piece_near(&s.a, 900.0, 200.0);
    s.a.set_station_one(&[900.0, 210.0]);
    assert_eq!(s.a.add_station(2, far_edge, 900.0, 200.0, 60, "Far".into()), 0, "{}", s.a.issue_text());
    s.a.set_station_one(&[]);
    let far = scenes::station_named(&s.a, "Far");
    assert_eq!(s.a.construct_all(), 0, "{}", s.a.issue_text());
    assert!(s.a.w.net.serves_heading(far, PI), "premise: Far serves westbound");

    // Linking E and Far via Op::Link touches E and proposes Far as a stand-in; routing fails, so old runs and route stay put.
    s.a.w.apply(crate::track::world::Op::Link { pair: [e_st, far], on: true }).expect("link applies");
    assert!(!s.a.w.net.line_broken[l as usize], "line stays unbroken: {:?}", s.a.w.net.check_line(l));
    assert_eq!(s.a.w.net.line_runs(l), &before_runs, "old runs kept when stand-in is unreachable");
    assert_eq!(s.a.w.net.line_path(l), before_path.as_slice(), "old forward path kept");
    assert_eq!(s.a.w.net.back_path(l), before_back, "old return path kept");
    let impact = s.a.w.take_impact();
    assert!(impact.is_empty(), "no line impact emitted for refused re-split: {impact:?}");
}

#[test]
fn t5676_load_settles_auto_stops() {
    let mut s = scenes::four_track();
    let b_places = s.a.w.net.side_places(s.st_b, 0);
    assert!(b_places.len() >= 2, "four_track B side 0 has >= 2 platforms: {b_places:?}");

    let express_runs = s.a.w.net.line_runs(s.express).clone();
    let express_path = s.a.w.net.line_path(s.express).to_vec();
    let express_back = s.a.w.net.back_path(s.express);

    // Move Local's Auto stop at B to the other platform on its side and flip run 0's first-stop side (T-5527 shape).
    let (b_idx, b_side, b_place) = {
        let r0 = &s.a.w.net.line_runs(s.local)[0];
        let idx = r0.iter().position(|rs| rs.node == s.st_b).expect("Local stops at B");
        assert!(!r0[idx].is_pinned(), "Local's B stop is Auto");
        assert!(!r0[0].is_pinned() && r0[0].side < 2, "run 0 first stop is Auto with side");
        (idx, r0[idx].side, r0[idx].place)
    };
    let b_side_places = s.a.w.net.side_places(s.st_b, b_side);
    let alt = b_side_places.iter().copied().find(|&p| Some(p) != b_place).expect("alt platform at B");
    {
        let r0 = &mut s.a.w.net.line_runs[s.local as usize][0];
        r0[b_idx].place = Some(alt);
        r0[0].side ^= 1;
    }

    s.a.w.reload();

    let net = &s.a.w.net;
    let runs = net.line_runs(s.local);
    let back = net.back_path(s.local).unwrap_or_default();
    let paths: [&[PathEntry]; 2] = [net.line_path(s.local), &back];
    let ins = run_ins(runs, paths, net.line_balloon(s.local)).map(|x| x.map(|(_, p)| p));
    for r in 0..2 {
        let path = paths[r];
        let run = &runs[r];
        let (side0, place0) = net.start_stand(ins[r], path).expect("start_stand");
        assert_eq!((run[0].side, run[0].place), (side0, place0), "run {r} stop 0 matches start_stand");
        let mut pi = 0usize;
        for k in 1..run.len() {
            let rs = &run[k];
            let stand = rs.stand();
            let (idx, (node, side, place)) = if k + 1 == run.len() {
                let p = *path.last().unwrap();
                stand_at(net, &stand, p).map(|at| (path.len() - 1, at))
            } else {
                (pi..path.len()).find_map(|idx| stand_at(net, &stand, path[idx]).map(|at| (idx, at)))
            }
            .unwrap_or_else(|| panic!("run {r} stop {k} stands on path"));
            pi = idx + 1;
            assert_eq!((rs.node, rs.side, rs.place), (node, side, place), "run {r} stop {k} matches stand_at");
        }
    }
    assert!(net.line_breaks(s.local).is_empty(), "no breaks on Local: {:?}", net.line_breaks(s.local));
    assert_eq!(net.line_runs(s.express), &express_runs, "Express runs unchanged");
    assert_eq!(net.line_path(s.express), express_path.as_slice(), "Express path unchanged");
    assert_eq!(net.back_path(s.express), express_back, "Express back unchanged");
    assert!(!s.a.w.settle_lines(), "second settle_lines is a no-op");
}

/// T-6029 (Guard B): on a normal line, a circle pick on run 0's B survives clicking run 1's B platform off
/// and shift-clicking B back to both ways.
#[test]
fn t6029_one_way_keeps_picked_platform() {
    let (mut t, st) = corridor(4, &[(600.0, "A"), (1800.0, "B"), (3000.0, "C")]);
    let (a, b, c) = (st[0], st[1], st[2]);
    let l = t.new_line_id();
    assert_eq!(t.set_line_with_trains(l, &[a, b, c], 4, 2, 0, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", t.issue_text());

    let b0_before = t.w.net.line_runs(l)[0][1];
    let places_b0 = t.w.net.side_places(b, 0);
    assert!(places_b0.len() >= 2, "4-track station has >=2 side-0 platforms");
    let alt_b0 = places_b0.iter().copied().find(|&p| Some(p) != b0_before.place).unwrap();

    // Circle pick pins run 0's B to alt_b0.
    let code = t.platform_stop(l, b, 0, alt_b0 as u32);
    if code != 0 && has_offer(&t) {
        assert_eq!(t.accept_crossover_offer(), 0, "{}", t.issue_text());
    } else {
        assert_eq!(code, 0, "{}", t.issue_text());
    }
    let b1 = t.w.net.line_runs(l)[1].iter().find(|s| s.node == b).copied().expect("B in run 1");
    let b1_place = b1.place.map_or(255u32, u32::from);

    // Click run 1's B platform off: run 0's B keeps its side, platform and pin.
    assert_eq!(t.platform_stop(l, b, b1.side as u32, b1_place), 0, "{}", t.issue_text());
    let runs_one = t.w.net.line_runs(l);
    assert!(!runs_one[1].iter().any(|s| s.serves == b), "B removed from run 1");
    let b0_one = runs_one[0].iter().find(|s| s.node == b).copied().expect("B stays in run 0");
    assert_eq!((b0_one.side, b0_one.place, b0_one.pin, b0_one.one), (0, Some(alt_b0), Pin::Pinned, true), "run 0 B keeps picked platform and sets one");

    // Shift-click B back to both ways: one clears, run 0's B is still Pinned on alt_b0.
    let code = t.one_way_stop(l, b);
    if code != 0 && has_offer(&t) {
        assert_eq!(t.accept_crossover_offer(), 0, "{}", t.issue_text());
    } else {
        assert_eq!(code, 0, "{}", t.issue_text());
    }
    let runs_both = t.w.net.line_runs(l);
    assert!(runs_both[1].iter().any(|s| s.serves == b), "B back in run 1");
    let b0_both = runs_both[0].iter().find(|s| s.node == b).copied().expect("B in run 0");
    assert_eq!((b0_both.side, b0_both.place, b0_both.pin, b0_both.one), (0, Some(alt_b0), Pin::Pinned, false), "run 0 B clears one and stays pinned on alt_b0");
}

#[test]
fn t6030_share_ends_one_stop_collapses_same_plat() {
    let a_pin = RunStop::pinned(1, 0, Some(0));
    let a_auto = RunStop { pin: Pin::Auto, ..a_pin };
    let a_other_side = RunStop::pinned(1, 1, Some(0));

    let mut r = [vec![a_auto], vec![a_pin]];
    share_ends(&mut r, crate::track::net::LoopKind::None);
    assert_eq!(r, [vec![a_pin], vec![]], "[[A Auto], [A Pinned]] collapses to [[A Pinned], []]");

    let mut r2 = [vec![a_pin], vec![a_pin]];
    share_ends(&mut r2, crate::track::net::LoopKind::None);
    assert_eq!(r2, [vec![a_pin], vec![]], "[[A Pinned], [A Pinned]] collapses to [[A Pinned], []]");

    let mut r3 = [vec![a_pin], vec![a_other_side]];
    share_ends(&mut r3, crate::track::net::LoopKind::None);
    assert_eq!(r3, [vec![a_pin], vec![a_other_side]], "[[A side 0], [A side 1]] stays untouched");
}

#[test]
fn t6474_platform_sets() {
    let stop = |node, place| RunStop { serves: 7, place, ..RunStop::auto(node) };
    let (a, b, c) = (stop(7, Some(0)), stop(7, Some(1)), stop(7, Some(2)));
    let both = [vec![a], vec![b]];
    assert!(stops_moved(&both, &[vec![b], vec![a]]).is_empty());
    assert!(stops_moved(&both, &[vec![], vec![b]]).is_empty());
    assert!(stops_moved(&[vec![a], vec![]], &[vec![a], vec![b]]).is_empty());
    assert!(stops_moved(&both, &[vec![stop(7, None)], vec![b]]).is_empty());
    assert!(stops_moved(&[vec![a, b], vec![a]], &[vec![a, b], vec![b]]).is_empty());
    assert_eq!(stops_moved(&both, &[vec![b], vec![c]]), [7]);
    let beside = [vec![stop(8, Some(0))], vec![stop(9, Some(1))]];
    assert_eq!(stops_moved(&both, &beside), [7]);
    assert_eq!(stops_moved(&beside, &[beside[0].clone(), vec![stop(10, Some(1))]]), [7]);
}

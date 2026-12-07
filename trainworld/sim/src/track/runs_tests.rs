//! T-5416: unit and property tests for `runs.rs`, `autofill`, `settle_auto`, `sync_views`,
//! one-run clicks, removals, `LRS1` save/migration, and Group B unification invariants.

use super::*;
use crate::track::net::PlatformAt;
use crate::track::save::{decode_read, encode};
use crate::track::wasm::test_util::{api_rich as api, ones_at, plat_of};
use crate::track::wasm::{PlatReach, TrackApi};

const TEMPLATE_SIDE: u8 = 0;

fn has_offer(t: &TrackApi) -> bool {
    !t.crossover_offer_info().is_empty()
}

fn corridor(tracks: u8, xs: &[(f64, &str)]) -> (TrackApi, Vec<u32>) {
    let mut t = api();
    let max_x = xs.last().map_or(3000.0, |x| x.0 + 600.0);
    assert_eq!(t.add_route(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, max_x, 0.0, 0.0], &[], tracks, false), 0, "{}", t.issue_text());
    let e = (0..t.w.net.edge_count() as u32).find(|&e| t.w.net.edge_ok(e)).unwrap();
    for &(x, name) in xs {
        assert_eq!(t.add_station_as(3, e, x, 0.0, 120, name.into(), TEMPLATE_SIDE, tracks, x, 0.0), 0, "{}", t.issue_text());
    }
    let nodes = xs
        .iter()
        .map(|&(_, name)| {
            (0..t.w.net.node_count() as u32)
                .find(|&n| t.w.net.node_ok(n) && t.w.net.is_station(n) && t.w.net.station_name(n) == name)
                .unwrap()
        })
        .collect();
    (t, nodes)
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
#[ignore = "T-5545: pinned first stop stored on the other side"]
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
        for c in rows.chunks_exact(6) {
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
    expected.sync_views(&t.w.net);
    assert_eq!(d.stops, expected.stops);
    assert_eq!(d.ones, expected.ones);
    assert_eq!(d.picks, expected.picks);
    assert_eq!(d.plats, expected.plats);

    // Run-1-only station keeps its entry in `ones`.
    assert_eq!(t.set_line_exact(l, true), 0, "{}", t.issue_text());
    assert_eq!(t.remove_exact_stop(l, 0, 1), 0, "{}", t.issue_text());
    let d2 = t.w.net.line_data(l).unwrap();
    assert!(!d2.runs[0].iter().any(|s| s.node == b));
    assert!(d2.runs[1].iter().any(|s| s.node == b));
    assert!(d2.ones.iter().any(|&(n, _)| n == b), "run-1-only station kept in ones: {:?}", d2.ones);

    // One-way line has empty `ones`.
    let mut d_ow = d.clone();
    d_ow.one_way = true;
    d_ow.runs[1].clear();
    d_ow.sync_views(&t.w.net);
    assert!(d_ow.ones.is_empty(), "one-way line has empty ones");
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
    let next = autofill(&t.w.net, &old, &[a, b], false);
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
    assert!(t.w.net.line_runs(l)[0].iter().all(RunStop::is_pinned));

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
    let pin_before = t.w.net.line_runs(l_pin).clone();
    let auto_before = t.w.net.line_runs(l_auto).clone();

    // Remove the platform at B that `l_pin` is Pinned to.
    let plat_id = t.w.net.node_platforms(b).find_map(|(id, p)| {
        matches!(p.at(), Some(PlatformAt::On { key, .. }) if key == pin_b0).then_some(id.0)
    }).unwrap();
    assert_eq!(t.set_platform_edges(b, plat_id, 0.0, 0, 0), 0, "{}", t.issue_text());

    assert!(!t.w.net.line_runs(l_pin)[0].iter().any(|s| s.node == b && s.place == Some(pin_b0)), "Pinned stop at deleted platform was dropped");
    assert!(t.w.net.line_runs(l_auto)[0].iter().any(|s| s.node == b), "Auto stop at B stayed and re-settled");

    // One undo restores the platform and both lines.
    assert_eq!(t.undo(), 0, "{}", t.issue_text());
    assert_eq!(t.w.net.line_runs(l_pin), &pin_before);
    assert_eq!(t.w.net.line_runs(l_auto), &auto_before);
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

    // Group B #2: stop_tiers_with includes Run-1-only station B as tier 0.0 (stopping).
    let tiers = t.stop_tiers(l);
    let b_tier = tiers.chunks_exact(3).find(|r| r[0] as u32 == b).map(|r| r[1]);
    assert_eq!(b_tier, Some(0.0), "run-1-only stop B must appear in stop_tiers as tier 0.0: {tiers:?}");

    // Group B #1: dropping C (index 1 in run 0 = [A, C, D]) preserves asymmetric B in run 1.
    let c_idx = t.w.net.line_runs(l)[0].iter().position(|s| s.node == c).unwrap() as u32;
    assert_eq!(t.drop_stop(l, c_idx), 0, "{}", t.issue_text());
    assert!(!t.w.net.line_runs(l)[0].iter().any(|s| s.node == b), "run 0 still skips B after drop_stop(C)");
    assert!(t.w.net.line_runs(l)[1].iter().any(|s| s.node == b), "run 1 still stops at B after drop_stop(C)");
}

#[test]
fn t5416_remove_lone_run0_stop_keeps_run0_first() {
    let s = 7;
    let mut r: Runs = [vec![RunStop::pinned(s, 0, Some(0))], vec![RunStop::pinned(s, 1, Some(1))]];
    assert!(remove_at(&mut r, 0, 0));
    assert_eq!(r, [vec![RunStop::pinned(s, 1, Some(1))], vec![]], "the stop left moves to run 0");
}

#[test]
fn t5416_migrated_one_way_stop_is_pinned_without_place() {
    let (mut t, st) = corridor(2, &[(500.0, "A"), (1500.0, "B"), (2500.0, "C")]);
    let b = st[1];
    let l = t.new_line_id();
    assert_eq!(t.set_line_with_trains(l, &st, 4, 2, 0, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", t.issue_text());
    let b_s1 = t.w.net.side_places(b, 1)[0];
    assert_eq!(t.platform_stop(l, b, 1, b_s1 as u32), 0, "{}", t.issue_text());
    assert!(ones_at(&t.w.net, l).iter().any(|&(n, sd)| n == b && sd == 0), "B one way: {:?}", ones_at(&t.w.net, l));

    // A pre-LRS1 save keeps only the views (`stops`/`ones`/`plats`/`path`): derive the runs from them again.
    t.w.net.line_runs[l as usize] = [vec![], vec![]];
    t.w.net.migrate_runs();
    let kept: Vec<&RunStop> = t.w.net.line_runs(l).iter().flatten().filter(|s| s.serves == b).collect();
    assert_eq!(kept.len(), 1, "{:?}", t.w.net.line_runs(l));
    assert!(kept[0].pin == Pin::Pinned && kept[0].place.is_none() && kept[0].side == 0, "{:?}", kept[0]);
}

/// T-5416b: what the app reads while an exact line is built by platform clicks from 0 stops (A side 0, A side 1, then
/// B): each hover (`platform_reach`) says Ok before its click, each click adds one `line_visits` row with pin 1, an `on`
/// circle's click takes its stop off, and Exact off turns every row's pin to 0.
#[test]
#[ignore = "T-5545: pinned first stop stored on the other side"]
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
        t.platform_reach(l, s).chunks_exact(5).find(|r| r[0] as u8 == side && r[1] as u8 == place).map(|r| r[2])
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
    assert_eq!(rows(&t).len(), 2, "{:?}", rows(&t));
    assert_eq!(t.set_line_exact(l, false), 0, "{}", t.issue_text());
    assert!(rows(&t).iter().all(|r| r.2 == 0), "Exact off: every row Auto: {:?}", rows(&t));
}

/// T-5467: exact line `A - B - C` on double track ending `tail` m past C, with a crossover at `xo` (m along the
/// corridor). Checks its end C, run 1's first stop: one stop with run 0's last, standing where run 0 arrives, the only
/// platform of C lit. `one_y`: C has one platform, on the track nearer that y. Returns run 1's path and C's stop.
pub(crate) fn end_line(tail: f64, xo: [f64; 2], one_y: Option<f64>) -> (TrackApi, u32, Vec<u32>, Vec<PathEntry>, RunStop) {
    let mut t = api();
    t.set_auto_crossovers(true);
    let xs = [500.0, 1500.0, 2500.0];
    assert_eq!(t.add_route(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, xs[2] + tail, 0.0, 0.0], &[], 2, false), 0, "{}", t.issue_text());
    let e = (0..t.w.net.edge_count() as u32).find(|&e| t.w.net.edge_ok(e)).unwrap();
    let mut st = vec![];
    for (i, &x) in xs.iter().enumerate() {
        let name = format!("S{i}");
        let (count, py) = if i == 2 { one_y.map_or((2, 0.0), |y| (1, y)) } else { (2, 0.0) };
        assert_eq!(t.add_station_as(3, e, x, 0.0, 120, name.clone(), TEMPLATE_SIDE, count, x, py), 0, "{}", t.issue_text());
        st.push((0..t.w.net.node_count() as u32).find(|&n| t.w.net.node_ok(n) && t.w.net.is_station(n) && t.w.net.station_name(n) == name).unwrap());
    }
    t.lay_test_crossover(e, xo);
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
    let lit: Vec<(u8, u8)> = t.line_platforms(l).chunks(6).filter(|x| x[0] as u32 == c && x[3] == 1.0).map(|x| (x[1] as u8, x[4] as u8)).collect();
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
#[ignore = "T-5545: pinned first stop stored on the other side"]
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

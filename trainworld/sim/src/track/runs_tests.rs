use super::*;
use crate::track::save::{decode_read, encode};
use crate::track::wasm::test_util::{api_rich as api, draw_xo, saved_row, scenes};
use crate::track::wasm::{PlatReach, TrackApi, REACH_STRIDE};

#[test]
fn t6392_a_stop_in_neither_run_fails_the_line_check() {
    let mut s = scenes::double_line();
    let net = &mut s.a.w.net;
    for run in &mut net.line_runs[s.line as usize] {
        run.retain(|stop| stop.serves != s.mid);
    }
    assert!(matches!(net.check_line(s.line), Err(crate::track::net::Issue::StopsOffPath { line }) if line == s.line));
}

/// R18: each way of a line runs down its own branch, past a stop only the other way makes.
#[test]
fn t7508_a_run_passes_by_a_stop_only_the_other_run_makes() {
    let scenes::SplitDoubles { mut a, w: [_, west], east, .. } = scenes::split_doubles(api());
    let [out, back] = [("Out", 2800.0, -400.0, -410.0), ("Back", 2800.0, 400.0, 410.0)].map(|(name, x, y, platform_y)| {
        a.set_station_one(&[x, platform_y]);
        assert_eq!(a.add_station(2, scenes::piece_near(&a, x, y), x, y, 60, name.into()), 0, "{}", a.issue_text());
        scenes::station_named(&a, name)
    });
    a.set_station_one(&[]);
    assert_eq!(a.construct_all(), 0, "{}", a.issue_text());

    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &[west, out, back, east], 4, 2, 0, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issue_text());
    let runs_both_ways = |a: &TrackApi| {
        let net = &a.w.net;
        let served = net.line_runs(l).each_ref().map(|run| run.iter().map(|x| x.serves).collect::<Vec<_>>());
        assert_eq!(served, [vec![west, out, east], vec![east, back, west]]);
        assert_eq!(net.line_stops(l), [west, out, back, east]);
        let paths = [net.line_path(l).to_vec(), net.back_path(l).unwrap()];
        for (path, other) in paths.iter().zip([back, out]) {
            assert!(path.iter().all(|&p| net.path_nodes(p).1 != other), "premise: this way never passes the other's stop");
        }
        assert!(net.check_line(l).is_ok(), "{:?}", net.check_line(l));
        let rows = [run_nodes(net.line_runs(l), net.line_stops(l), 0), net.back_run(l).unwrap().0];
        for r in 0..2 {
            assert!(net.stop_places(l, r as u8, &rows[r], &paths[r]).is_some(), "the map draws way {r}");
        }
        assert!(a.w.svc.lines[l as usize].runs.iter().all(|run| !run.stop_s.is_empty()), "trains run both ways");
    };
    runs_both_ways(&a);
    let mut b = api();
    assert!(b.load(&a.save()));
    runs_both_ways(&b);

    // A platform on the outward branch's other track, listed for the outward run: that run passes it and the return
    // never comes by, so no train stops there.
    a.set_station_one(&[3200.0, -390.0]);
    assert_eq!(a.add_station(2, scenes::piece_near(&a, 3200.0, -400.0), 3200.0, -400.0, 60, "Missed".into()), 0, "{}", a.issue_text());
    assert_eq!(a.construct_all(), 0, "{}", a.issue_text());
    let (missed, i, net) = (scenes::station_named(&a, "Missed"), l as usize, &mut a.w.net);
    assert!(net.check_line(l).is_ok(), "premise: {:?}", net.check_line(l));
    net.line_runs[i][0].insert(2, RunStop::auto(missed));
    net.line_stops[i] = net.stops.replace(net.line_stops[i], &[west, out, missed, back, east]);
    net.line_back[i].as_mut().unwrap().stops = vec![east, back, missed, out, west];
    assert!(matches!(net.check_line(l), Err(crate::track::net::Issue::OneTrackStop { node, .. }) if node == missed), "{:?}", net.check_line(l));
}

/// D3: both laps of a loop list the same stops in the same places, and a lap passes the stop only the other lap makes.
#[test]
fn t7554_both_laps_of_a_loop_list_every_stop() {
    let s = scenes::double_ring();
    let mut a = s.a;
    a.set_station_one(&[300.0, 1490.0]);
    assert_eq!(a.add_station(2, scenes::piece_near(&a, 300.0, 1500.0), 300.0, 1500.0, 60, "Side".into()), 0, "{}", a.issue_text());
    a.set_station_one(&[]);
    assert_eq!(a.construct_all(), 0, "{}", a.issue_text());
    let side = scenes::station_named(&a, "Side");
    let l = a.new_line_id();
    let stops = [s.st_a, side, s.st_b, s.st_c, s.st_d, s.st_a];
    assert_eq!(a.set_line_with_trains(l, &stops, 4, 2, 2, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issue_text());
    assert_eq!(a.w.net.line_stops(l), stops);
    let made = a.w.net.line_runs(l).each_ref().map(|run| run.iter().any(|x| x.serves == side));
    assert_eq!(made, [true, false], "premise: only the way out stops at Side");

    let every_stop_listed = |a: &TrackApi| {
        let ls = &a.w.svc.lines[l as usize];
        assert!(ls.running && !ls.asymmetric, "{}", a.line_issue(l));
        for r in 0..2 {
            let mut want = stops;
            if r == 1 { want.reverse(); }
            let rows: Vec<_> = (0..ls.runs[r].stop_s.len()).map(|k| ls.stop_node(r, k)).collect();
            assert_eq!(rows, want.map(Some), "lap {r}");
            let passed: Vec<_> = (0..want.len()).filter(|&k| ls.runs[r].passes(k)).map(|k| want[k]).collect();
            assert_eq!(passed, if r == 1 { vec![side] } else { vec![] }, "lap {r}");
            // riders board and leave a lap at the listed stop its row stands for
            for k in (0..want.len()).filter(|&k| ls.runs[r].stops_at(k)) {
                assert_eq!(ls.stop_index(r, k).map(|i| ls.stops[i]), Some(want[k]), "lap {r} row {k}");
            }
        }
    };
    every_stop_listed(&a);

    // A save up to 0.5.1 lists only the stops the way back makes.
    a.w.net.line_back[l as usize].as_mut().unwrap().stops.retain(|&n| n != side);
    let mut b = api();
    assert!(b.load(&a.save()));
    every_stop_listed(&b);
    assert_eq!(b.w.net.line_back[l as usize].as_ref().unwrap().stops.len(), stops.len());
}

/// R18: one-sided stops staggered along a street, alternately out and back, stay in street order on the list.
#[test]
fn t7500_staggered_one_sided_stops_keep_street_order() {
    let mut s = scenes::double_line();
    let mut street = vec![s.west];
    for (x, y, name) in [(600.0, -10.0, "Out1"), (800.0, 10.0, "Back1"), (1000.0, -10.0, "Out2"), (1200.0, 10.0, "Back2")] {
        let piece = scenes::piece_near(&s.a, x, 0.0);
        s.a.set_station_one(&[x, y]);
        assert_eq!(s.a.add_station(2, piece, x, 0.0, 60, name.into()), 0, "{}", s.a.issue_text());
        street.push(scenes::station_named(&s.a, name));
    }
    s.a.set_station_one(&[]);
    street.push(s.east);
    assert_eq!(s.a.construct_all(), 0, "{}", s.a.issue_text());

    let l = s.a.new_line_id();
    assert_eq!(s.a.set_line_with_trains(l, &street, 4, 2, 0, 30.0, 180.0, 0, 0, "Street".into()), 0, "{}", s.a.issue_text());
    let net = &s.a.w.net;
    let served = net.line_runs(l).each_ref().map(|run| run.iter().map(|x| x.serves).collect::<Vec<_>>());
    assert_eq!(served, [
        vec![street[0], street[1], street[3], street[5]],
        vec![street[5], street[4], street[2], street[0]],
    ]);
    assert_eq!(net.line_stops(l), street);
    assert!(net.check_line(l).is_ok(), "{:?}", net.check_line(l));

    // Line L with Mid the return's alone and Next the outward's alone, and a waypoint each way, its lists in the order
    // an earlier build stored: a rename puts them in street order with each waypoint still on its own stretch.
    let (l, i) = (s.line, s.line as usize);
    assert_eq!(s.a.add_station(2, scenes::piece_near(&s.a, 2000.0, 0.0), 2000.0, 0.0, 60, "Next".into()), 0, "{}", s.a.issue_text());
    assert_eq!(s.a.construct_all(), 0, "{}", s.a.issue_text());
    let next = scenes::station_named(&s.a, "Next");
    let order = [s.west, s.mid, next, s.east];
    assert_eq!(s.a.set_line_with_trains(l, &order, 4, 2, 0, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", s.a.issue_text());
    for (r, x) in [(0, 2300.0), (1, 1750.0)] {
        let net = &s.a.w.net;
        let e = scenes::piece_near(&s.a, x, 0.0);
        let path = if r == 0 { net.line_path(l).to_vec() } else { net.back_path(l).unwrap() };
        let key = path.iter().copied().find(|&p| crate::track::net::path_edge(p) == e).map(crate::track::net::path_key).unwrap();
        let (slot, at) = (net.edge_recs[e as usize].slot_of(key).unwrap() as u32, net.project(e, x, 0.0).0 / net.edge_len[e as usize]);
        assert_eq!(s.a.add_line_via(l, e, slot, at), 0, "{}", s.a.issue_text());
    }
    let mut d = s.a.w.net.line_data(l).unwrap();
    for (r, gone) in [(0, s.mid), (1, next)] {
        d.runs[r].retain(|x| x.serves != gone);
        d.runs[1 - r].iter_mut().find(|x| x.serves == gone).unwrap().one = true;
    }
    assert!(crate::track::net::CycleInput::on_track(&s.a.w.net, l, &mut d, crate::track::net::View::Planned));
    s.a.w.apply(crate::track::world::Op::Line { id: l, data: Some(d) }).unwrap();
    let net = &mut s.a.w.net;
    net.line_stops[i] = net.stops.replace(net.line_stops[i], &[s.west, next, s.mid, s.east]);
    net.line_back[i].as_mut().unwrap().stops = vec![s.east, s.mid, next, s.west];
    net.line_vias[i] = net.vias_now(l);
    let state = |a: &TrackApi| {
        let net = &a.w.net;
        assert!(net.check_line(l).is_ok(), "{:?}", net.check_line(l));
        let served = net.line_runs(l).each_ref().map(|run| run.iter().map(|x| x.serves).collect::<Vec<_>>());
        let vias: Vec<_> = net.line_vias(l).iter().map(|v| (v.run, v.hop, v.hop_idx, v.piece, v.s)).collect();
        (net.line_stops(l).to_vec(), net.line_back[i].clone().unwrap(), served, net.line_path(l).to_vec(), vias)
    };
    let load = |bytes: Vec<u8>| {
        let mut a = api();
        assert!(a.load(&bytes));
        a
    };
    let old = s.a.save();
    let mut a = load(old.clone());
    let before = state(&a);
    assert_eq!(before.0, [s.west, next, s.mid, s.east], "loading leaves the stored order");
    assert_eq!(a.set_line_look(l, "Renamed".into(), 1), 0, "{}", a.issue_text());
    let after = state(&a);
    assert_eq!(after.0, order);
    assert_eq!(after.1.stops, order.iter().rev().copied().collect::<Vec<_>>());
    assert_eq!((&after.1.path, &after.2, &after.3), (&before.1.path, &before.2, &before.3), "nothing it runs over moves");
    let hops: Vec<_> = after.4.iter().map(|v| (v.0, v.1, v.2)).collect();
    assert_eq!(hops, [(0, (next, s.east), 2), (1, (next, s.mid), 1)]);
    assert_eq!(state(&load(a.save())), after, "and a save gives it all back");

    // Each waypoint is past a stop only the other way makes. Clicked in again, both go back where they were.
    let clicks: Vec<_> = a.line_vias(l).chunks(6).map(|v| (v[0] as u32, v[1] as u32, v[2])).collect();
    for _ in 0..2 {
        assert_eq!(a.drop_line_via(l, 0), 0, "{}", a.issue_text());
    }
    for (e, slot, at) in clicks {
        assert_eq!(a.add_line_via(l, e, slot, at), 0, "{}", a.issue_text());
    }
    assert_eq!(state(&a), after);

    // The same line with no route keeps the stored order, and takes the street's when it is routed again.
    let mut a = load(old);
    let mut d = a.w.net.line_data(l).unwrap();
    (d.path, d.back) = (vec![], None);
    a.w.apply(crate::track::world::Op::Line { id: l, data: Some(d) }).unwrap();
    assert_eq!((a.w.net.line_stops(l), a.w.net.line_vias(l).len()), (&before.0[..], 2));
    let mut d = a.w.net.line_data(l).unwrap();
    assert!(crate::track::net::CycleInput::on_track(&a.w.net, l, &mut d, crate::track::net::View::Planned));
    a.w.apply(crate::track::world::Op::Line { id: l, data: Some(d) }).unwrap();
    assert_eq!(state(&a), after);
}

fn has_offer(t: &mut TrackApi) -> bool {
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
            let offer_before = has_offer(&mut t);
            let reach = if on { PlatReach::Ok } else { t.can_platform_stop(l, s, side, place) };
            assert_eq!(t.issue_text(), issues_before, "dry run must not touch issues");
            assert_eq!(has_offer(&mut t), offer_before, "dry run must not touch crossover_offer");

            // Replay on a fresh clone to verify `can_platform_stop == Ok` <=> click succeeds or opens an offer.
            let snap = t.save();
            let mut probe = api();
            assert!(probe.load(&snap));
            probe.set_cash(1e9);
            let code = probe.platform_stop(l, s, side as u32, place);
            let accepted = code == 0 || has_offer(&mut probe);
            assert_eq!(
                reach == PlatReach::Ok,
                accepted,
                "tracks={tracks} exact={exact} break={break_first} s={s} side={side} place={place} on={on}: reach={reach:?} code={code} offer={}",
                has_offer(&mut probe)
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
            for c in reach.chunks_exact(REACH_STRIDE) {
                let _ = t.platform_reach_at(l, s, c[0] as u8, c[1] as u32, true);
                check(&mut t, "platform_reach_at(path)");
            }
            let _ = t.click_path(l, s);
            check(&mut t, "click_path");
        }
        if tracks == 2 {
            assert!(any_off_line_reachable, "at least one off-line platform must be reachable");
        }
        let e = scenes::piece_near(&t, x_mid, 0.0);
        let _ = t.via_path(l, e, 0, 0.5);
        check(&mut t, "via_path");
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
fn t5416_autofill_promotes_end_and_drop_station_dedups() {
    let (t, st) = corridor(2, &[(500.0, "A"), (1500.0, "B"), (2500.0, "C")]);
    let (a, b, c) = (st[0], st[1], st[2]);
    // Old runs: A - B(one-way, only in run 0) - C. Removing C promotes B to terminus of both runs -> run 1 = [B, A].
    let old: Runs = [
        vec![RunStop::auto(a), RunStop::auto(b), RunStop::auto(c)],
        vec![RunStop::auto(c), RunStop::auto(a)],
    ];
    let next = autofill(&t.w.net, &old, &[a, b], false, PathHint::Search(crate::track::net::View::Planned.into()));
    assert_eq!(next[0].iter().map(|s| s.node).collect::<Vec<_>>(), vec![a, b]);
    assert_eq!(next[1].iter().map(|s| s.node).collect::<Vec<_>>(), vec![b, a], "B promoted to run 1 terminus");

    // drop_station collapses adjacent stops at the same node on different platforms into one.
    let mut r: Runs = [
        vec![RunStop::pinned(a, 0, Some(0)), RunStop::pinned(b, 0, Some(0)), RunStop::pinned(a, 1, Some(1))],
        vec![],
    ];
    drop_station(&mut r, false, |s| s.node != b);
    assert_eq!(r[0].len(), 1, "adjacent A stops collapse to one after dropping B: {:?}", r[0]);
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
    let mut one_stops: Vec<u32> = net.line_ones(l).iter().map(|&(st, _)| st).collect();
    one_stops.sort_unstable();
    let mut want = vec![b, c];
    want.sort_unstable();
    assert_eq!(one_stops, want, "closed ring line_ones names both marked stops");
    assert!(t.line_one_stops(l).is_empty(), "hover feed stays empty on closed loops");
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
    let filled = autofill_in(net, net.line_runs(l), net.line_stops(l), false, PathHint::Run0(path),&ComplexesOnce::new());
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
    net.set_line(l, Some(line)).unwrap();
    // The old one-way mark skips Mid on the return, but the outward track lost its platform.
    let mut station = net.station_data(mid).unwrap();
    station.at.retain(|at| at.place() != path_key(outward));
    net.set_station(mid, Some(station)).unwrap();
    net.load_table.lines.resize_with(i + 1, Default::default);
    net.load_table.lines[i].ones.push((mid, 0));
    net.line_runs[i] = [vec![], vec![]];
    net.cycle_lenient = true;

    assert!(net.migrate_runs());
    let runs = net.line_runs(l);
    assert!(!runs[0].iter().any(|stop| stop.serves == mid));
    assert_eq!(runs[1].get(1), Some(&RunStop::auto(mid)));
    assert_eq!(net.line_back[i].as_ref().unwrap().stops, [east, mid, west]);
    assert!(!net.stops_off_path(l));
}

/// T-5467: exact line `A - B - C` on double track ending `tail` m past C, with a crossover at `xo` (m along the
/// corridor) and one past A, and no automatic ones. Checks its end C, run 1's first stop: one stop with run 0's last,
/// standing where run 0 arrives, the only platform of C lit. `one_y`: C has one platform, on the track nearer that y.
/// Returns run 1's path and C's stop.
pub(crate) fn end_line(tail: f64, xo: [f64; 2], one_y: Option<f64>) -> (TrackApi, u32, Vec<u32>, Vec<PathEntry>, RunStop) {
    let empty = crate::track::wasm::test_util::api_no_auto();
    let scenes::Straight { a: mut t, stations: mut st } = scenes::straight_on(empty, 2, 2500.0 + tail, &[(500.0, "S0"), (1500.0, "S1")]);
    let (count, py) = one_y.map_or((2, 0.0), |y| (1, y));
    let e = scenes::piece_near(&t, 2500.0, 0.0);
    assert_eq!(t.add_station_as(3, e, 2500.0, 0.0, 120, "S2".into(), scenes::TEMPLATE_SIDE, count, 2500.0, py), 0, "{}", t.issue_text());
    st.push(scenes::station_named(&t, "S2"));
    draw_xo(&mut t, 420.0, -2.0, 350.0, 2.0);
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

/// Helper: `kerbside` scene (two parallel single-track legs between double-track ends) with N and S linked into one complex.
fn kerbside_complex(right_hand: bool) -> (TrackApi, [u32; 4]) {
    use crate::track::wasm::test_util::{api_rich_side, at_node, ends, free, node_near};
    let mut a = api_rich_side(right_hand);
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(2000.0, 0.0)), &[], 2, false), 0, "{}", a.issue_text());
    assert_eq!(a.add_route(&ends(free(4000.0, 0.0), free(6000.0, 0.0)), &[], 2, false), 0, "{}", a.issue_text());
    a.set_auto_crossovers(true);
    let (j0, j1) = (node_near(&a, 2000.0, 0.0), node_near(&a, 4000.0, 0.0));
    for y in [40.0, -40.0] {
        scenes::pick_leg(&mut a, j0, j1, y);
        assert_eq!(a.add_route(&ends(at_node(&a, j0), at_node(&a, j1)), &[3000.0, y, 0.0, 0.0], 1, false), 0, "{}", a.issue_text());
    }
    let end_station = |a: &mut TrackApi, x: f64, y: f64| -> u32 {
        let n = node_near(a, x, y);
        crate::track::wasm::test_util::tool_station(a, n, 200, "T")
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
                let stale = resplit_routed(net, l, &d, Some([&d.path, &bp]), crate::track::net::View::Planned, &cx, |trial| {
                    let mut t = trial.clone();
                    crate::track::net::CycleInput::on_track(net, l, &mut t, crate::track::net::View::Planned)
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
/// complex that does, written by `autofill` via `serving_members`, routed on existing track with clean cost and I2;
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
        assert!(CycleInput::on_track(net, l, &mut d, crate::track::net::View::Planned), "rh={right_hand}: routes on existing track");
        let ci = CycleInput::of(net, l, &d, crate::track::net::View::Planned).unwrap();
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
        let refilled = autofill_in(net, &pinned_runs, &d.stops, d.one_way, PathHint::Run0(&cy.runs[0]),&cx);
        assert!(refilled[1].iter().any(|rs| rs.node == e_st && rs.serves == e_st), "rh={right_hand}: Pinned E kept by autofill_in: {refilled:?}");
        assert!(refilled[1].iter().all(|rs| rs.node != w_st), "rh={right_hand}: W does not come back: {refilled:?}");

        // With both halves listed, a third platform serving the return adds no second stop there.
        let t_edge = scenes::piece_near(&s.a, 1200.0, 0.0);
        s.a.set_station_one(&[1200.0, west_y]);
        assert_eq!(s.a.add_station(2, t_edge, 1200.0, 0.0, 60, "T".into()), 0, "{}", s.a.issue_text());
        s.a.set_station_one(&[]);
        let t_st = scenes::station_named(&s.a, "T");
        assert_eq!(s.a.link_stations(w_st, t_st), 0, "{}", s.a.issue_text());
        assert_eq!(s.a.construct_all(), 0, "{}", s.a.issue_text());
        let net = &s.a.w.net;
        assert!(net.serving_members(e_st, PI, &[], &ComplexesOnce::new()).contains(&t_st), "rh={right_hand}: T could serve E's return");
        let both = s.a.new_line_id();
        assert_eq!(s.a.set_line_with_trains(both, &[s.west, e_st, w_st, s.east], 4, 2, 0, 30.0, 180.0, 0, 0, "Both".into()), 0, "rh={right_hand}: {}", s.a.issue_text());
        let net = &s.a.w.net;
        let runs = net.line_runs(both);
        let nodes = |r: usize| runs[r].iter().map(|rs| rs.node).collect::<Vec<_>>();
        assert_eq!([nodes(0), nodes(1)], [vec![s.west, e_st, s.east], vec![s.east, w_st, s.west]], "rh={right_hand}: one stop there each way");
        assert!(net.check_line(both).is_ok(), "rh={right_hand}: {:?}", net.check_line(both));

        // A third platform already stored for the stop stays.
        let mut stored = runs.clone();
        stored[1].insert(2, RunStop { serves: e_st, ..RunStop::auto(t_st) });
        let refilled = autofill_in(net, &stored, net.line_stops(both), false, PathHint::Run0(net.line_path(both)), &ComplexesOnce::new());
        assert!(refilled[1].iter().any(|rs| rs.node == t_st && rs.serves == e_st), "rh={right_hand}: stored T kept: {refilled:?}");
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
        let stale = resplit(&w2.net, w2.net.line_runs(l), w2.net.line_exact[l as usize], w2.net.line_stops(l), w2.net.line_one_way[l as usize], Some(w2.net.line_path(l)), crate::track::net::View::Planned, &cx);
        assert!(stale.is_none(), "rh={right_hand}: resplit is None after reload: {stale:?}");
    }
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
    if code != 0 && has_offer(&mut t) {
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
    if code != 0 && has_offer(&mut t) {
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
fn t7155_turn_stop_removal_keeps_runs_joined() {
    let a = RunStop::pinned(1, 0, Some(0));
    let t_out = RunStop::pinned(2, 0, Some(0));
    let t_back = RunStop { side: crate::track::net::EXACT_ONLY, place: None, pin: Pin::Auto, ..t_out };
    let n = RunStop::pinned(3, 1, Some(2));
    let m = RunStop::pinned(4, 1, Some(0));
    let a_back = RunStop::pinned(1, 1, Some(0));

    // Asymmetric line: way out [A, T], way back [T, N, M, A], T stored on different sides.
    // Removing T by either copy keeps runs joined at N and preserves N's pick.
    for (run, idx) in [(0, 1), (1, 0)] {
        let mut r = [vec![a, t_out], vec![t_back, n, m, a_back]];
        assert!(remove_at(&mut r, run, idx));
        assert_eq!(r[0].iter().map(|s| s.node).collect::<Vec<_>>(), vec![1, 3], "remove ({run}, {idx}) way out");
        assert_eq!(r[1].iter().map(|s| s.node).collect::<Vec<_>>(), vec![3, 4, 1], "remove ({run}, {idx}) way back");
        assert_eq!((r[0][1].side, r[0][1].place, r[0][1].pin, r[0][1].one), (1, Some(2), Pin::Pinned, false), "N arriving copy keeps pick");
        assert_eq!((r[1][0].side, r[1][0].place, r[1][0].pin, r[1][0].one), (1, Some(2), Pin::Auto, false), "N departing copy mirrors pick");
    }

    // Symmetric A B C B A: removing C gives [A, B], [B, A].
    let b0 = RunStop::pinned(2, 0, Some(0));
    let b1 = RunStop::pinned(2, 1, Some(0));
    let c0 = RunStop::pinned(3, 0, Some(0));
    let c1 = RunStop { pin: Pin::Auto, ..c0 };
    let mut sym = [vec![a, b0, c0], vec![c1, b1, a_back]];
    assert!(remove_at(&mut sym, 0, 2));
    assert_eq!(sym[0].iter().map(|s| s.node).collect::<Vec<_>>(), vec![1, 2]);
    assert_eq!(sym[1].iter().map(|s| s.node).collect::<Vec<_>>(), vec![2, 1]);

    // Her Tashkent Line 2 stored shape: way out [Bukhara], way back starting and ending at Mirabad.
    let bukhara = RunStop::pinned(10, 0, Some(0));
    let mirabad = RunStop::pinned(11, 1, Some(0));
    let mid = RunStop::pinned(12, 1, Some(0));
    let mut tash = [vec![bukhara], vec![mirabad, mid, mirabad]];
    share_ends(&mut tash, crate::track::net::LoopKind::None);
    assert_eq!(tash[0].iter().map(|s| s.node).collect::<Vec<_>>(), vec![10, 11]);
    assert_eq!(tash[1].iter().map(|s| s.node).collect::<Vec<_>>(), vec![11, 12, 11, 10]);

    // 1-stop "other side" state: removing either copy leaves the other side's copy.
    let a0 = RunStop::pinned(1, 0, Some(0));
    let a1 = RunStop::pinned(1, 1, Some(0));
    for (run, expected) in [(0, a1), (1, a0)] {
        let mut one = [vec![a0], vec![a1]];
        assert!(remove_at(&mut one, run, 0));
        assert_eq!(one, [vec![expected], vec![]], "removing ({run}, 0) from 1-stop other-side leaves the other");
    }

    // Pinned one-way stop promoted to shared end keeps side/place/pin and clears `one`.
    let one_way_n = RunStop { one: true, ..n };
    let mut promo = [vec![a], vec![one_way_n, a_back]];
    share_ends(&mut promo, crate::track::net::LoopKind::None);
    assert_eq!(promo[0].iter().map(|s| s.node).collect::<Vec<_>>(), vec![1, 3]);
    assert_eq!((promo[0][1].side, promo[0][1].place, promo[0][1].pin, promo[0][1].one), (1, Some(2), Pin::Pinned, false));
    assert_eq!((promo[1][0].side, promo[1][0].place, promo[1][0].pin, promo[1][0].one), (1, Some(2), Pin::Auto, false));
}

#[test]
fn t7155_reload_syncs_and_routes_unjoined_line() {
    let (mut t, st) = corridor(2, &[(600.0, "Bukhara"), (1800.0, "Mirabad"), (3000.0, "Turn")]);
    let (bukhara, mirabad, turn) = (st[0], st[1], st[2]);
    let l = t.new_line_id();
    assert_eq!(t.set_line_with_trains(l, &[bukhara, mirabad, turn], 2, 2, 0, 30.0, 180.0, 0, 0, "L2".into()), 0, "{}", t.issue_text());

    // Simulate a saved unjoined exact line: stops=[Bukhara], empty path, runs=[Bukhara] / [Mirabad, Turn, Mirabad].
    let orig_runs = t.w.net.line_runs(l).clone();
    let mut d = t.w.net.line_data(l).expect("line_data");
    d.exact = true;
    d.stops = vec![bukhara];
    d.runs = [
        vec![orig_runs[1][2]],
        vec![RunStop::pinned(mirabad, crate::track::net::EXACT_ONLY, None), orig_runs[0][2], orig_runs[1][1]],
    ];
    d.path.clear();
    d.back = None;
    let saved = t.w.net.put_line_with_service(l, Some(d), false).expect("put_line_with_service");
    let bytes = encode(&t.w.net);
    t.w.net.put_line_with_service(l, saved, false).expect("restore");

    let (net2, _) = decode_read(&bytes).expect("decode");
    let w2 = crate::track::world::TrackWorld::loaded(net2, true);
    let r0_stations: Vec<u32> = w2.net.line_runs(l)[0].iter().map(|s| s.serves).collect();
    assert_eq!(w2.net.line_stops(l), r0_stations.as_slice(), "line_stops matches run 0's stations");
    assert_eq!(r0_stations, vec![bukhara, mirabad], "run 0 joined with Mirabad");
    let runs2 = w2.net.line_runs(l);
    assert_eq!(runs2[1].iter().map(|s| s.node).collect::<Vec<_>>(), vec![mirabad, turn, mirabad, bukhara], "run 1 joined with Bukhara");
    assert!(!w2.net.line_path(l).is_empty(), "reloaded line routes on existing track");
    assert!(!w2.net.line_broken[l as usize], "reloaded line is not broken: {:?}", w2.net.check_line(l));
}

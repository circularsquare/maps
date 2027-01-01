use super::*;
use crate::track::save::{decode_read, encode};
use crate::track::service::edge_use_tests::picture_rows;
use crate::track::wasm::test_util::{api_rich as api, draw_xo, saved_row, scenes, place_of, via_at};
use crate::track::wasm::{PlatReach, TrackApi, REACH_STRIDE};

#[test]
fn t6392_a_stop_in_neither_run_fails_the_line_check() {
    let mut s = scenes::double_line();
    let net = &mut s.a.w.net;
    net.update_line_runs(s.line, |runs| for run in runs {
        run.retain(|stop| stop.serves != s.mid);
    });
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
    assert_eq!(a.set_line_with_trains(l, &[west, out, back, east], 4, 2, 0, 0, 0, "L".into()), 0, "{}", a.issue_text());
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
        let rows = [run_nodes(net.line_runs(l), net.line_stops(l), 0), net.back_rows(l)];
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
    net.update_line_runs(l, |runs| runs[0].insert(2, RunStop::auto(missed)));
    net.line_stops[i] = net.stops.replace(net.line_stops[i], &[west, out, missed, back, east]);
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
    assert_eq!(a.set_line_with_trains(l, &stops, 4, 2, 2, 0, 0, "L".into()), 0, "{}", a.issue_text());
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
        }
    };
    every_stop_listed(&a);

    // A stop only the way back makes, past the closing stop, the first station's other visit or two platforms in a row.
    let [x, b, c, f] = [s.st_a, s.st_b, s.st_c, side];
    for (runs, want) in [
        ([vec![x, b, x, c, x], vec![x, c, f, x, b, x]], vec![x, b, x, f, c, x]),
        ([vec![x, b, c, b, x], vec![x, b, b, f, c, b, x]], vec![x, b, c, f, b, x]),
    ] {
        let mut d = a.w.net.line_data(l).unwrap();
        (d.path, d.back) = (vec![], None);
        d.circuit.set_runs(&a.w.net, runs.map(|run| run.into_iter().map(RunStop::auto).collect()));
        d.sync_stops(&a.w.net);
        assert_eq!(d.stops, want);
    }

    // A save up to 0.5.1 lists only the stops the way back makes.
    let old: Vec<u32> = a.w.net.back_rows(l).into_iter().filter(|&n| n != side).collect();
    let mut b = api();
    assert!(b.load(&crate::track::wasm::test_util::save_with_back_list(&mut a, l, &old)));
    // (written out again before it is loaded, as `convert_frame` does, it keeps that list)
    a.w.net.load_table.lines.resize_with(l as usize + 1, Default::default);
    a.w.net.load_table.lines[l as usize].back = Some(old.clone());
    let bytes = encode(&a.w.net);
    a.w.net.load_table.lines.clear();
    let unloaded = decode_read(&bytes).unwrap().0;
    assert_eq!(unloaded.load_table.lines[l as usize].back.as_ref(), Some(&old));
    assert!(encode(&unloaded) == bytes, "the same bytes");
    every_stop_listed(&b);
    assert_eq!(b.w.net.back_rows(l).len(), stops.len());
}

/// R18: one-sided stops staggered along a street, alternately out and back, stay in street order on the list.
#[test]
fn t7500_staggered_one_sided_stops_keep_street_order() {
    #[track_caller]
    fn with_runs(a: &mut TrackApi, l: u32, stops: [Vec<u32>; 2]) {
        let mut d = a.w.net.line_data(l).unwrap();
        d.circuit.set_runs(&a.w.net, stops.map(|run| run.into_iter().map(RunStop::auto).collect()));
        assert!(crate::track::net::CycleInput::on_track(&a.w.net, l, &mut d, crate::track::net::View::Planned));
        assert_eq!(a.run(crate::track::world::Op::Line { id: l, data: Some(d) }), 0, "{}", a.issue_text());
    }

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
    assert_eq!(s.a.set_line_with_trains(l, &street, 4, 2, 0, 0, 0, "Street".into()), 0, "{}", s.a.issue_text());
    let net = &s.a.w.net;
    let served = net.line_runs(l).each_ref().map(|run| run.iter().map(|x| x.serves).collect::<Vec<_>>());
    assert_eq!(served, [
        vec![street[0], street[1], street[3], street[5]],
        vec![street[5], street[4], street[2], street[0]],
    ]);
    assert_eq!(net.line_stops(l), street);
    assert!(net.check_line(l).is_ok(), "{:?}", net.check_line(l));

    assert_eq!(s.a.set_line_exact(l, true), 0);
    assert_eq!(s.a.set_line_exact(l, false), 0);
    assert!(!s.a.w.net.line_runs(l)[0][1].one);
    assert_eq!(s.a.set_station_tracks(street[1], false), 0, "{}", s.a.issue_text());
    assert!(s.a.w.net.line_run_stops(l).iter().all(|run| run.contains(&street[1])));

    // Line L with Mid the return's alone and Next the outward's alone, and a waypoint each way, its lists in the order
    // an earlier build stored: a rename puts them in street order with each waypoint still on its own stretch.
    let (l, i) = (s.line, s.line as usize);
    assert_eq!(s.a.add_station(2, scenes::piece_near(&s.a, 2000.0, 0.0), 2000.0, 0.0, 60, "Next".into()), 0, "{}", s.a.issue_text());
    assert_eq!(s.a.construct_all(), 0, "{}", s.a.issue_text());
    let next = scenes::station_named(&s.a, "Next");
    let order = [s.west, s.mid, next, s.east];
    assert_eq!(s.a.set_line_with_trains(l, &order, 4, 2, 0, 0, 0, "L".into()), 0, "{}", s.a.issue_text());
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
        d.circuit.update_runs(&s.a.w.net, |runs| runs[r].retain(|x| x.serves != gone));
        let i = d.circuit.runs()[1 - r].iter().position(|x| x.serves == gone).unwrap();
        d.circuit.change_stop(1 - r, i, |s| s.one = true);
    }
    assert!(crate::track::net::CycleInput::on_track(&s.a.w.net, l, &mut d, crate::track::net::View::Planned));
    s.a.w.apply(crate::track::world::Op::Line { id: l, data: Some(d) }).unwrap();
    let net = &mut s.a.w.net;
    net.line_stops[i] = net.stops.replace(net.line_stops[i], &[s.west, next, s.mid, s.east]);
    let state = |a: &TrackApi| {
        let net = &a.w.net;
        assert!(net.check_line(l).is_ok(), "{:?}", net.check_line(l));
        let served = net.line_runs(l).each_ref().map(|run| run.iter().map(|x| x.serves).collect::<Vec<_>>());
        let vias: Vec<_> = net.line_vias(l).iter().map(|v| (v.run, v.hop, v.hop_idx, v.piece, v.s)).collect();
        (net.line_stops(l).to_vec(), (net.back_rows(l), net.back_path(l).unwrap()), served, net.line_path(l).to_vec(), vias)
    };
    let load = |bytes: Vec<u8>| {
        let mut a = api();
        assert!(a.load(&bytes));
        a
    };
    let old = s.a.save();
    let mut a = load(old.clone());
    let before = state(&a);
    assert_eq!(before.0, order, "loading puts the stored order right");
    assert_eq!(before.1.0, order.iter().rev().copied().collect::<Vec<_>>());
    assert_eq!(a.set_line_look(l, "Renamed".into(), 1), 0, "{}", a.issue_text());
    let after = state(&a);
    assert_eq!(after, before, "and a rename moves nothing");
    let hops: Vec<_> = after.4.iter().map(|v| (v.0, v.1, v.2)).collect();
    assert_eq!(hops, [(0, (next, s.east), 1), (1, (s.east, s.mid), 0)]);
    assert_eq!(state(&load(a.save())), after, "and a save gives it all back");

    // Each waypoint is past a stop only the other way makes. Clicked in again, both go back where they were.
    let clicks: Vec<_> = a.line_vias(l).chunks(6).map(|v| (v[0] as u32, v[1] as u32, v[2])).collect();
    for _ in 0..2 {
        assert_eq!(a.take_place(l, via_at(&a, l, 0)), 0, "{}", a.issue_text());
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
    let stored = [s.west, next, s.mid, s.east];
    a.w.net.line_stops[i] = a.w.net.stops.replace(a.w.net.line_stops[i], &stored);
    let d = a.w.net.line_data(l).unwrap();
    a.w.apply(crate::track::world::Op::Line { id: l, data: Some(d) }).unwrap();
    assert_eq!((a.w.net.line_stops(l), a.w.net.line_vias(l).len()), (&stored[..], 2));
    let mut d = a.w.net.line_data(l).unwrap();
    assert!(crate::track::net::CycleInput::on_track(&a.w.net, l, &mut d, crate::track::net::View::Planned));
    a.w.apply(crate::track::world::Op::Line { id: l, data: Some(d) }).unwrap();
    assert_eq!(state(&a), after);

    let load_old = |a: &mut TrackApi| {
        let mut b = api();
        b.set_load_level(crate::track::save::ONE_WAY_MARKS_LEVEL - 1);
        assert!(b.load(&a.save()));
        b
    };

    // Older lists sometimes omitted a return stop that the outward track never passed.
    let s = scenes::double_ring();
    let mut a = s.a;
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &[s.st_a, s.st_c], 4, 2, 2, 0, 0, "L".into()), 0, "{}", a.issue_text());
    let passes = |a: &TrackApi, l, n: u32| a.w.net.line_path(l).iter().any(|&p| { let (x, y) = a.w.net.path_nodes(p); x == n || y == n });
    let other = if passes(&a, l, s.st_b) { s.st_d } else { s.st_b };
    let ways = [vec![s.st_a, s.st_c], vec![s.st_c, other, s.st_a]];
    with_runs(&mut a, l, ways.clone());
    let list = [s.st_a, other, s.st_c];
    let kept = |b: &TrackApi| {
        assert!(!passes(b, l, other) && !b.line_exact_asymmetric(l), "the way back has its own track but shares the list");
        assert_eq!(b.w.net.line_stops(l), list);
        assert_eq!(b.w.net.line_run_stops(l), ways);
        assert!(b.w.net.line_runs(l)[1][1].one);
        assert!(b.w.net.back_rows(l).contains(&other));
        assert!(b.w.net.check_line(l).is_ok(), "{:?}", b.w.net.check_line(l));
    };
    for stored in [&list[..], &ways[0][..]] {
        let (net, i) = (&mut a.w.net, l as usize);
        assert!(net.check_line(l).is_ok(), "premise: {:?}", net.check_line(l));
        net.line_stops[i] = net.stops.replace(net.line_stops[i], stored);
        let mut b = load_old(&mut a);
        kept(&b);
        assert_eq!(b.set_line_look(l, "M".into(), 0), 0, "{}", b.issue_text());
        kept(&b);
        assert_eq!(b.set_line_exact(l, true), 0);
        assert_eq!(b.set_line_exact(l, false), 0);
        kept(&b);
    }

    let s = scenes::double_ring();
    let mut a = s.a;
    let l = a.new_line_id();
    let laps = [vec![s.st_a, s.st_b, s.st_c, s.st_a], vec![s.st_d, s.st_c, s.st_b, s.st_d]];
    assert_eq!(a.set_line_with_trains(l, &laps[0], 4, 2, 2, 0, 0, "L".into()), 0, "{}", a.issue_text());
    assert_eq!(a.set_line_one_way(l, false), 0);
    with_runs(&mut a, l, laps.clone());
    let b = load_old(&mut a);
    assert_eq!(b.w.net.line_run_stops(l), laps);
    assert!(b.line_exact_asymmetric(l) && b.w.net.check_line(l).is_ok());

    let (mut a, st) = corridor(2, &[(500.0, "A"), (1500.0, "B"), (2500.0, "C")]);
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &[st[0], st[2]], 4, 2, 0, 0, 0, "L".into()), 0);
    assert_eq!(a.set_line_exact(l, true), 0);
    with_runs(&mut a, l, [vec![st[0], st[2]], vec![st[2], st[1], st[0]]]);
    assert!(!a.w.net.station_built(st[1]));
    assert_eq!(a.set_line_exact(l, false), 0);
    assert!(a.w.net.line_runs(l)[1][1].one);
    // The way out already passes B. A first settle without the mark could add B at no cost.
    a.w.net.update_line_runs(l, |runs| runs[1][1].one = false);
    let b = load_old(&mut a);
    assert_eq!(b.w.net.line_run_stops(l), [vec![st[0], st[2]], vec![st[2], st[1], st[0]]]);
    assert!(b.w.net.line_runs(l)[1][1].one);

    let lost = |a: &TrackApi, l: u32| {
        a.edit_impact().chunks_exact(3)
            .filter(|row| row[0] as u32 == l && row[1] as u8 == crate::track::world::Impact::LostStop as u8)
            .map(|row| row[2] as u32).collect::<Vec<_>>()
    };
    let (mut a, st) = corridor(2, &[(500.0, "A"), (1500.0, "B"), (2500.0, "C")]);
    draw_xo(&mut a, 2200.0, 2.0, 2300.0, -2.0);
    assert_eq!(a.construct_all(), 0);
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &st[..2], 4, 2, 0, 0, 0, "L".into()), 0);
    assert_eq!(a.set_line_exact(l, true), 0);
    with_runs(&mut a, l, [vec![st[0], st[2]], vec![st[2], st[1], st[0]]]);
    assert!(!a.w.net.line_stops(l).contains(&st[1]));
    assert!(a.w.net.line_run_stops(l)[1].contains(&st[1]));
    assert!(lost(&a, l).is_empty(), "the return still calls at the former end");
    assert_eq!(a.remove_station(st[1]), 0, "{}", a.issue_text());
    assert_eq!(lost(&a, l), [st[1]]);

    // The two arcs of the ring have no shared trunk. Here both ways can take a new stop.
    let scenes::SplitDoubles { mut a, w: [west, _], east, north, south, .. } = scenes::split_doubles(api());
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &[west, east], 4, 2, 0, 0, 0, "L".into()), 0);
    let other = if passes(&a, l, north) { south[0] } else { north };
    assert_eq!(a.set_line_exact(l, true), 0);
    with_runs(&mut a, l, [vec![west, east], vec![east, other, west]]);
    assert!(!a.w.net.line_runs(l)[1][1].one);
    assert_eq!(a.set_line_exact(l, false), 0);
    let mut old = load(a.save());
    old.w.net.update_line_runs(l, |runs| runs[1][1].one = false);
    let migrated = load_old(&mut old);
    for mut b in [migrated, a] {
        assert!(b.w.net.line_runs(l)[1][1].one);
        let piece = scenes::piece_near(&b, 950.0, 0.0);
        assert_eq!(b.add_station(2, piece, 950.0, 0.0, 60, "New".into()), 0, "{}", b.issue_text());
        assert_eq!(b.construct_all(), 0, "{}", b.issue_text());
        let new = scenes::station_named(&b, "New");
        assert_eq!(b.add_stop(l, new), 0, "{}", b.issue_text());
        assert_eq!(b.w.net.line_run_stops(l), [vec![west, new, east], vec![east, other, new, west]]);
        assert!(b.w.net.check_line(l).is_ok(), "{:?}", b.w.net.check_line(l));
    }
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
    assert_eq!(t.set_line_with_trains(l, &[a, d], 6, 4, 2, 0, 0, "L".into()), 0, "{}", t.issue_text());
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
        assert_eq!(t.set_line_with_trains(l, &[st[0], st[1], st[3]], 4, 2, 0, 0, 0, "L".into()), 0, "{}", t.issue_text());
        if exact {
            assert_eq!(t.set_line_exact(l, true), 0, "{}", t.issue_text());
        }
        if break_first {
            assert_eq!(t.take_place(l, place_of(&t, l, 0, 2)), 0, "{}", t.issue_text());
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
            assert_eq!(t.set_line_with_trains(l, &[st[0], st[1], st[3]], 4, 2, 0, 0, 0, "L".into()), 0, "{}", t.issue_text());
            // A second line broken before the previews so mending trials and `line_broken` restore are exercised.
            let broken = t.new_line_id();
            assert_eq!(t.add_route(&crate::track::wasm::test_util::ends(crate::track::wasm::test_util::free(0.0, 1000.0), crate::track::wasm::test_util::free(2000.0, 1000.0)), &[], 2, false), 0, "{}", t.issue_text());
            let b_edge = scenes::piece_near(&t, 1000.0, 1000.0);
            assert_eq!(t.add_station_as(3, b_edge, 400.0, 1000.0, 120, "X".into(), 0, 2, 400.0, 1000.0), 0, "{}", t.issue_text());
            assert_eq!(t.add_station_as(3, b_edge, 1600.0, 1000.0, 120, "Y".into(), 0, 2, 1600.0, 1000.0), 0, "{}", t.issue_text());
            let (sx, sy) = (scenes::station_named(&t, "X"), scenes::station_named(&t, "Y"));
            assert_eq!(t.set_line_with_trains(broken, &[sx, sy], 4, 2, 0, 0, 0, "B".into()), 0, "{}", t.issue_text());
            assert_eq!(t.set_line_exact(broken, true), 0, "{}", t.issue_text());
            let b_mid = scenes::piece_near(&t, 1000.0, 1000.0);
            let slot = crate::track::wasm::test_util::slot(&t, b_mid, crate::track::compile::WAY_AB);
            assert_eq!(t.delete_station_track(&[b_mid], &[slot], &[], u32::MAX), 0, "{}", t.issue_text());
            assert!(t.line_broken(broken), "second line must be broken before previews");
            (t, st, l, 2000.0)
        };
        assert_eq!(t.set_line_exact(l, true), 0, "{}", t.issue_text());
        // Leave a real edit on the redo stack so any preview that clears redo is caught.
        assert_eq!(t.take_place(l, place_of(&t, l, 0, 2)), 0, "{}", t.issue_text());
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
    let next = autofill(&t.w.net, &old, &[a, b], false, PathHint::Search(crate::track::net::View::Planned.with_pick(crate::track::params::TrainType::Train)));
    assert_eq!(next[0].iter().map(|s| s.node).collect::<Vec<_>>(), vec![a, b]);
    assert_eq!(next[1].iter().map(|s| s.node).collect::<Vec<_>>(), vec![b, a], "B promoted to run 1 terminus");

    // drop_stops_where collapses adjacent stops at the same node on different platforms into one.
    let mut r: Runs = [
        vec![RunStop::pinned(a, 0, Some(0)), RunStop::pinned(b, 0, Some(0)), RunStop::pinned(a, 1, Some(1))],
        vec![],
    ];
    drop_stops_where(&mut r, false, |_, _, s| s.node != b);
    assert_eq!(r[0].len(), 1, "adjacent A stops collapse to one after dropping B: {:?}", r[0]);
}

fn migrated_ring_with_one_way_stops() -> (TrackApi, u32, [u32; 5]) {
    let s = scenes::double_ring();
    let (mut t, a, b, c, d) = (s.a, s.st_a, s.st_b, s.st_c, s.st_d);
    let l = t.new_line_id();
    let stops = [a, b, c, d, a];
    assert_eq!(t.set_line_with_trains(l, &stops, 6, 4, 2, 0, 0, "L".into()), 0, "{}", t.issue_text());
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
    net.set_line_runs(l, [vec![], vec![]]);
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
    one_stops = t.line_one_stops(l);
    one_stops.sort_unstable();
    assert_eq!(one_stops, want, "the hover offers both ways again there");
    assert!(!net.runs_off_path(runs, [net.line_path(l), &net.back_path(l).unwrap()]));
}

/// T-7256: on a loop run both ways a shift-click does what it does on an open line. Put back both ways, a stop goes between
/// the stops it was between, beside another one way stop too.
#[test]
fn t7256_shift_click_on_a_two_way_ring() {
    let rows = |t: &TrackApi, l: u32| t.w.net.line_runs(l).each_ref().map(|run| run.iter().map(|s| s.serves).collect::<Vec<u32>>());
    let click = |t: &mut TrackApi, l: u32, st: u32| {
        assert_eq!(t.one_way_stop(l, st), 0, "{}", t.issue_text());
        t.settle_owed();
        assert!(!t.line_broken(l), "{:?}", t.w.net.line_runs(l));
    };
    let new_line = |t: &mut TrackApi, stops: &[u32]| {
        let l = t.new_line_id();
        assert_eq!(t.set_line_with_trains(l, stops, 6, 4, 2, 0, 0, "L".into()), 0, "{}", t.issue_text());
        l
    };
    // `mid`'s stops made one way, then both ways again, in every order.
    const ORDERS: [[usize; 3]; 6] = [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]];
    let there_and_back = |t: &mut TrackApi, l: u32, mid: [u32; 3]| {
        let start = rows(t, l);
        for (out, back) in ORDERS.iter().flat_map(|out| ORDERS.iter().map(move |back| (out, back))) {
            for (k, st) in out.iter().chain(back).map(|&i| mid[i]).enumerate() {
                let was = rows(t, l);
                click(t, l, st);
                let now = rows(t, l);
                assert_eq!([0, 1].map(|r| now[r].contains(&st)) == [true; 2], k > 2, "{now:?}");
                let ones: Vec<u32> = mid.into_iter().filter(|s| !now.iter().all(|run| run.contains(s))).collect();
                let mut offered = t.line_one_stops(l);
                offered.sort_unstable_by_key(|s| mid.iter().position(|m| m == s));
                assert_eq!(offered, ones);
                for r in [0, 1] {
                    let rest = |v: &[u32]| v.iter().copied().filter(|&s| s != st).collect::<Vec<_>>();
                    assert_eq!(rest(&now[r]), rest(&was[r]), "the other stops stay as they are");
                    assert!(now[r].len() >= 3 || start[r][0] != *start[r].last().unwrap(), "a lap keeps a stop besides its first: {now:?}");
                }
            }
            assert_eq!(rows(t, l), start, "{out:?}, {back:?}");
        }
    };

    let s = scenes::double_ring();
    let (mut t, [a, b, c, d]) = (s.a, [s.st_a, s.st_b, s.st_c, s.st_d]);
    let l = new_line(&mut t, &[a, b, c, d, a]);
    assert_eq!(t.set_line_one_way(l, false), 0, "{}", t.issue_text());
    assert_eq!(rows(&t, l), [vec![a, b, c, d, a], vec![a, d, c, b, a]]);
    there_and_back(&mut t, l, [b, c, d]);
    // the first stop stays both ways
    let before = t.w.net.line_data(l);
    click(&mut t, l, a);
    assert_eq!(t.w.net.line_data(l), before);
    // a station off the line goes in one lap
    assert_eq!(t.set_stops(l, &[a, b, d, a]), 0, "{}", t.issue_text());
    t.settle_owed();
    click(&mut t, l, c);
    assert_eq!(rows(&t, l).iter().filter(|run| run.contains(&c)).count(), 1, "{:?}", rows(&t, l));
    // nothing to do with one stop besides the first, nor with one lap
    for (stops, one_way) in [(vec![a, b, a], false), (vec![a, b, c, d, a], true)] {
        let l = new_line(&mut t, &stops);
        assert_eq!(t.set_line_one_way(l, one_way), 0, "{}", t.issue_text());
        let before = t.w.net.line_data(l);
        click(&mut t, l, b);
        assert_eq!(t.w.net.line_data(l), before);
    }

    let s = scenes::straight(2, 6000.0, &[(500.0, "A"), (1800.0, "B"), (3100.0, "C"), (4400.0, "D"), (5500.0, "E")]);
    let (mut t, st) = (s.a, s.stations);
    let l = new_line(&mut t, &st);
    there_and_back(&mut t, l, [st[1], st[2], st[3]]);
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
    net.update_line_runs(l, |runs| runs[1].clear());
    net.line_back[i] = None;
    let path = net.line_path(l);
    let filled = autofill_in(net, net.line_runs(l), net.line_stops(l), false, PathHint::Run0(path, None), &ComplexesOnce::new());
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
    assert!(!net.runs_off_path(net.line_runs(l), [net.line_path(l), &net.back_path(l).unwrap()]));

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
    assert_eq!(t.set_line_with_trains(l, &st, 4, 2, 0, 0, 0, "L".into()), 0, "{}", t.issue_text());
    assert_eq!(t.set_line_exact(l, true), 0, "{}", t.issue_text());
    assert!(t.w.net.can_one_stop(a), "end station A can hold a one-way mark");

    let back = t.w.net.back_path(l).unwrap();
    let arr = t.w.net.arrive_side(*back.last().unwrap()).unwrap();
    let mut row = saved_row(&t.w.net, l);
    row.ones.push((a, 1 - arr));

    let i = l as usize;
    t.w.net.load_table.lines.resize_with(i + 1, Default::default);
    t.w.net.load_table.lines[i] = row;
    t.w.net.set_line_runs(l, [vec![], vec![]]);
    t.w.net.migrate_runs();

    let runs = t.w.net.line_runs(l);
    assert_eq!(runs[0].first().map(|s| s.node), Some(a), "A stays run 0's first stop: {runs:?}");
    assert_eq!(runs[1].last().map(|s| s.node), Some(a), "A stays run 1's last stop: {runs:?}");
    let back = t.w.net.back_path(l).unwrap_or_default();
    assert!(!t.w.net.runs_off_path(runs, [t.w.net.line_path(l), &back]), "runs stand on path: {:?}", t.w.net.line_breaks(l));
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
    net.set_line_runs(l, [vec![], vec![]]);
    net.cycle_lenient = true;

    assert!(!net.migrate_runs().is_empty());
    let runs = net.line_runs(l);
    assert!(!runs[0].iter().any(|stop| stop.serves == mid));
    assert_eq!(runs[1].get(1), Some(&RunStop::auto(mid)));
    assert_eq!(net.back_rows(l), [east, mid, west]);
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
    assert_eq!(t.set_line_with_trains(l, &st, 4, 2, 1, 0, 0, "L".into()), 0, "{}", t.issue_text());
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
/// that it leaves by. The station panel lists the line at that platform only; with exact off its trains stand again at
/// the platform across on the way back, so at both. Removing that stop drops both copies and leaves a route that closes.
#[test]
fn t5467_run_on_end_stands_where_it_arrives() {
    let (mut t, l, st, back, end) = end_line(200.0, [2580.0, 2650.0], None);
    assert_ne!(t.w.net.leave_side(back[0]), Some(end.side), "the train runs on past C to turn");
    assert_ne!(t.w.net.start_stand(None, &back), Some((end.side, end.place)), "turning at the platform would stand elsewhere");

    let c = st[2];
    let listed = |t: &TrackApi| -> Vec<u32> {
        picture_rows(t, c).1.into_iter().filter(|(_, _, lines)| lines.contains(&l)).map(|(plat, ..)| plat).collect()
    };
    let stands: Vec<u32> = t.w.net.node_platforms(c).filter(|(_, p)| p.at().map(|at| at.place()) == end.place).map(|(id, _)| id.0).collect();
    assert_eq!(listed(&t), stands, "the panel lists the line where its trains stand");
    assert_eq!(t.set_line_exact(l, false), 0, "{}", t.issue_text());
    assert_eq!(listed(&t).len(), 2, "with exact off its trains stand at both platforms");
    assert_eq!(t.undo(), 0, "{}", t.issue_text());

    assert_eq!(t.take_place(l, place_of(&t, l, 1, 0)), 0, "{}", t.issue_text());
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
            assert_eq!(a.set_line_with_trains(l, stops, 4, 2, 0, 0, 0, "L".into()), 0, "{}", a.issue_text());
            l
        };
        let l_pnq = mk(&mut a, &[p, n, q]);
        crate::track::wasm::test_util::store_stand_in(&mut a, l_pnq, n, s);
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
        assert_eq!(a.set_edges_oneway(&[piece], &[3]), 0, "rh={right_hand}: {}", a.issue_text());
        check_all(&a, "two-way");
        assert_eq!(has_stand_in(&a), (1, 1), "rh={right_hand}: E20 cost gate keeps stand-in S where reaching N is slower");
        assert_eq!(a.w.net.line_runs(l_pnq), &before_two_way, "rh={right_hand}: E20 cost gate keeps stored runs unchanged across two-way toggle");

        let before_back = a.w.net.line_runs(l_pnq).clone();
        assert_eq!(a.set_edges_oneway(&[piece], &[orig_way]), 0, "rh={right_hand}: {}", a.issue_text());
        check_all(&a, "back-to-one-way");
        assert_eq!(a.w.net.line_runs(l_pnq), &before_back, "rh={right_hand}: flipped back keeps runs unchanged");
        assert_eq!(has_stand_in(&a), (1, 1), "rh={right_hand}: one-way leg keeps stand-in S");

        assert_eq!(a.separate(n, s, &[n, s]), 0, "rh={right_hand}: {}", a.issue_text());
        check_all(&a, "separated");
        assert_eq!(has_stand_in(&a), (1, 0), "rh={right_hand}: unlinked complex drops stand-in, other run passes N");
    }
}

/// R44: a one-way station that was the line's end is stopped at one way once the line goes on past it, whether it was
/// clicked in as the end of a new line or of a running one.
#[test]
fn t7764_a_line_drawn_on_past_a_one_way_end_stops_there_one_way() {
    let mut wrong = vec![];
    for case in 0..32 {
        let [right_hand, eastbound, from_west, mid_too, auto] = [16, 8, 4, 2, 1].map(|bit| case & bit != 0);
        let mut s = scenes::double_line();
        (s.a.w.net.auto_crossovers, s.a.w.net.auto_turnbacks) = (auto, auto);
        if !right_hand {
            let _ = s.a.flip_right_hand();
        }
        let x = if from_west { 2100.0 } else { 900.0 };
        let edge = scenes::piece_near(&s.a, x, 0.0);
        s.a.set_station_one(&[x, if eastbound == right_hand { -10.0 } else { 10.0 }]);
        assert_eq!(s.a.add_station(2, edge, x, 0.0, 60, "One".into()), 0, "{}", s.a.issue_text());
        s.a.set_station_one(&[]);
        let st = scenes::station_named(&s.a, "One");
        assert_eq!(s.a.construct_all(), 0, "{}", s.a.issue_text());
        let (near, far) = if from_west { (s.west, s.east) } else { (s.east, s.west) };
        let l = s.a.new_line_id();
        let start = &[near, s.mid][..1 + mid_too as usize];
        assert_eq!(s.a.set_line_with_trains(l, start, 4, 2, 0, 0, 0, "X".into()), 0, "{}", s.a.issue_text());
        let first = s.a.toggle_stop(l, st);
        // (without Auto-build trains can't turn back at One, so the click is refused and the line stays as it was)
        let want = if auto { [start, &[st]].concat() } else { start.to_vec() };
        let after = s.a.w.net.line_stops(l).to_vec();
        let second = s.a.toggle_stop(l, far);
        let net = &s.a.w.net;
        let ways = net.line_runs(l).iter().filter(|r| r.iter().any(|x| x.serves == st)).count();
        let stops = net.line_stops(l);
        let inside = stops.first() != Some(&st) && stops.last() != Some(&st);
        if (first == 0) != auto || after != want || second != 0 || ways != auto as usize || !inside || net.line_broken[l as usize] {
            wrong.push(format!(
                "rh={right_hand} eastbound={eastbound} from_west={from_west} auto={auto} One={st}: {first} {after:?}, want {want:?}; {second} {:?}",
                net.line_runs(l)
            ));
        }
    }
    assert!(wrong.is_empty(), "{} wrong: {wrong:#?}", wrong.len());
}

/// T-5674 / T-5807 (R23): an Auto stop whose own platform does not serve its run's way stands at the station of its
/// complex that does only where a stand-in is stored (R44), routed on existing track with clean cost and I2;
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
        assert_eq!(s.a.set_line_with_trains(l, &[s.west, e_st, s.east], 4, 2, 0, 0, 0, "EW".into()), 0, "rh={right_hand}: {}", s.a.issue_text());
        // R44: clicking/listing one-way E adds only E (no automatic stand-in at linked W).
        let runs = s.a.w.net.line_runs(l);
        assert!(runs[0].iter().any(|rs| rs.node == e_st && rs.serves == e_st), "rh={right_hand}: run 0 stops at E: {runs:?}");
        assert!(runs[1].iter().all(|rs| rs.serves != e_st), "rh={right_hand}: run 1 passes E: {runs:?}");
        // G (`passed_stations`) and `marker_tiers` (col 2 == 1 for one-way stations).
        let passed = s.a.passed_stations(l);
        assert!(passed.chunks_exact(2).any(|c| c[1] as u32 == w_st), "rh={right_hand}: G passed_stations includes return-track one-way W: {passed:?}");
        let tiers = s.a.marker_tiers(l);
        let col2 = |st: u32| tiers.chunks_exact(3).find(|c| c[0] as u32 == st).map(|c| c[2]);
        assert_eq!(col2(e_st), Some(1.0), "rh={right_hand}: E marked one-way in marker_tiers");
        assert_eq!(col2(w_st), Some(1.0), "rh={right_hand}: W marked one-way in marker_tiers");
        assert_eq!(col2(s.west), Some(-1.0), "rh={right_hand}: two-way station marked -1");

        // T-7869: with the other platform picked for the other way, the pair is one stop and neither is a station passed.
        for (stop, other, way) in [(e_st, w_st, PI), (w_st, e_st, 0.0)] {
            let l = s.a.new_line_id();
            assert_eq!(s.a.set_line_with_trains(l, &[s.west, stop, s.east], 4, 2, 0, 0, 0, "Pair".into()), 0, "rh={right_hand}: {}", s.a.issue_text());
            let offers = |a: &TrackApi| a.passed_stations(l).chunks_exact(2).map(|c| (c[0] as u32, c[1] as u32)).collect::<Vec<_>>();
            assert!(offers(&s.a).iter().any(|x| x.1 == other), "rh={right_hand}: offered until picked: {:?}", offers(&s.a));
            assert_eq!(s.a.set_stop_pick(l, stop, way, other), 0, "rh={right_hand}: {}", s.a.issue_text());
            let after = offers(&s.a);
            assert!(after.iter().all(|x| x.1 != other && x.1 != stop), "rh={right_hand}: {after:?}");
            assert!(after.iter().any(|x| x.1 == s.mid), "rh={right_hand}: Mid still offered: {after:?}");
            assert_eq!((s.a.undo(), s.a.undo()), (0, 0));
        }
        // An end's platform picked at the station the line's other end stands at makes a loop, whose laps start at their own ends.
        let lap = s.a.new_line_id();
        assert_eq!(s.a.set_line_with_trains(lap, &[e_st, s.east, w_st], 4, 2, 0, 0, 0, "Loop".into()), 0, "rh={right_hand}: {}", s.a.issue_text());
        assert_eq!(s.a.w.net.circuit(lap).arrival(0, 0), (1, 2), "rh={right_hand}: open: {:?}", s.a.w.net.line_runs(lap));
        assert_eq!(s.a.set_stop_pick(lap, e_st, PI, w_st), 0, "rh={right_hand}: {}", s.a.issue_text());
        let c = s.a.w.net.circuit(lap);
        assert!(crate::track::runs::exact_closed(&c.runs()[0]), "rh={right_hand}: {:?}", c.runs());
        assert_eq!([c.arrival(0, 0), c.arrival(1, 0)], [(0, 2), (1, 2)], "rh={right_hand}: {:?}", c.runs());
        assert_eq!((s.a.undo(), s.a.undo()), (0, 0));
        // A station only the way back passes stands in its place along the way out, between two both ways pass.
        let (mut a, [p, q, n, south]) = kerbside_complex(right_hand);
        for (x, name) in [(1000.0, "Near"), (5000.0, "Far")] {
            let e = scenes::piece_near(&a, x, 0.0);
            assert_eq!(a.add_station(2, e, x, 0.0, 120, name.into()), 0, "{}", a.issue_text());
        }
        let (near, far) = (scenes::station_named(&a, "Near"), scenes::station_named(&a, "Far"));
        let l_pq = a.new_line_id();
        assert_eq!(a.set_line_with_trains(l_pq, &[p, q], 4, 2, 0, 0, 0, "PQ".into()), 0, "{}", a.issue_text());
        let (out, back) = if a.w.net.serves_heading(n, 0.0) { (n, south) } else { (south, n) };
        let got = a.passed_stations(l_pq);
        assert!(got.chunks_exact(2).any(|c| c[1] as u32 == out), "rh={right_hand}: {got:?}");
        let order: Vec<u32> = got.chunks_exact(2).map(|c| c[1] as u32).filter(|&x| x != out).collect();
        assert_eq!(order, [near, back, far], "rh={right_hand}: {got:?}");

        // Stored stand-in (as from a save) routes cleanly on existing track with I2 clean, and survives edits + save/load.
        crate::track::wasm::test_util::store_stand_in(&mut s.a, l, e_st, w_st);
        let net = &s.a.w.net;
        let mut d = net.line_data(l).unwrap();
        assert!(CycleInput::on_track(net, l, &mut d, crate::track::net::View::Planned), "rh={right_hand}: routes on existing track");
        let ci = CycleInput::of(net, l, &d, crate::track::net::View::Planned).unwrap();
        let cr = ci.runs();
        let cy = net.route_cycle(&cr).expect("cycle");
        let cost = net.cycle_cost(&cr, &cy.runs).expect("cycle_cost");
        assert!((cost + 0.01 - cy.cost_s).abs() < 1e-6, "rh={right_hand}: cycle_cost+0.01 {} != cost_s {}", cost + 0.01, cy.cost_s);
        assert!(net.line_breaks(l).is_empty(), "rh={right_hand}: I2 clean");

        // With E Pinned in run 1, `autofill_in` keeps node E so W does not come back.
        let mut pinned_runs = d.circuit.runs().clone();
        for rs in &mut pinned_runs[1] {
            if rs.serves == e_st {
                rs.node = e_st;
                rs.pin = Pin::Pinned;
            }
        }
        let refilled = autofill_in(net, &pinned_runs, &d.stops, d.one_way, PathHint::Run0(&cy.runs[0], Some(&cy.runs[1])), &cx);
        assert!(refilled[1].iter().any(|rs| rs.node == e_st && rs.serves == e_st), "rh={right_hand}: Pinned E kept by autofill_in: {refilled:?}");
        assert!(refilled[1].iter().all(|rs| rs.node != w_st), "rh={right_hand}: W does not come back: {refilled:?}");

        // Stored stand-in survives another stop added, a track edit elsewhere, and save/load.
        assert_eq!(s.a.toggle_stop(l, s.mid), 0, "rh={right_hand}: {}", s.a.issue_text());
        assert!(s.a.w.net.line_runs(l)[1].iter().any(|rs| rs.node == w_st && rs.serves == e_st), "rh={right_hand}: stand-in kept after adding Mid");
        let stub_e = scenes::piece_near(&s.a, 2400.0, 0.0);
        use crate::track::wasm::test_util::{ends, free};
        assert_eq!(s.a.add_route(&ends([2.0, stub_e as f64, 2400.0, 0.0, 0.0], free(2400.0, 200.0)), &[], 2, false), 0, "{}", s.a.issue_text());
        assert!(s.a.w.net.line_runs(l)[1].iter().any(|rs| rs.node == w_st && rs.serves == e_st), "rh={right_hand}: stand-in kept after track edit elsewhere");
        let saved_si = encode(&s.a.w.net);
        let (net_si, _) = decode_read(&saved_si).expect("decode");
        let w_si = crate::track::world::TrackWorld::loaded(net_si, true);
        assert!(w_si.net.line_runs(l)[1].iter().any(|rs| rs.node == w_st && rs.serves == e_st), "rh={right_hand}: stand-in kept after save/load");

        // Clicking a stored stand-in (alone, in a batch of two clicks, and via platform button) promotes it to its own stop (one platform on double track).
        for mode in ["click", "batch", "platform", "shift"] {
            let ls = s.a.new_line_id();
            assert_eq!(s.a.set_line_with_trains(ls, &[s.west, e_st, s.east], 4, 2, 0, 0, 0, "SI".into()), 0, "{}", s.a.issue_text());
            crate::track::wasm::test_util::store_stand_in(&mut s.a, ls, e_st, w_st);
            match mode {
                "click" => assert_eq!(s.a.toggle_stop(ls, w_st), 0, "rh={right_hand} {mode}: {}", s.a.issue_text()),
                "batch" => assert_eq!(s.a.toggle_stops(ls, &[w_st, s.mid]), 0, "rh={right_hand} {mode}: {}", s.a.issue_text()),
                "platform" => {
                    let plats = s.a.line_platforms(ls);
                    let row = plats.chunks_exact(7).find(|r| r[0] as u32 == w_st).expect("W platform");
                    assert_eq!((row[3], row[6]), (1.0, 3.0), "rh={right_hand}: W's button is lit and its click adds a stop");
                    assert_eq!(s.a.platform_stop(ls, w_st, row[1] as u32, row[4] as u32), 0, "rh={right_hand} {mode}: {}", s.a.issue_text());
                    let plats = s.a.line_platforms(ls);
                    let row = plats.chunks_exact(7).find(|r| r[0] as u32 == w_st).expect("W platform");
                    assert_eq!((row[3], row[6]), (1.0, 1.0), "rh={right_hand}: W is a stop of its own, its next click takes it off");
                }
                "shift" => assert_eq!(s.a.one_way_stop(ls, w_st), 0, "rh={right_hand} {mode}: {}", s.a.issue_text()),
                _ => unreachable!(),
            }
            let r = s.a.w.net.line_runs(ls);
            assert!(r[0].iter().any(|rs| rs.node == e_st && rs.serves == e_st), "rh={right_hand} {mode}: E kept in run 0: {r:?}");
            assert!(r[1].iter().any(|rs| rs.node == w_st && rs.serves == w_st), "rh={right_hand} {mode}: W promoted to own stop in run 1: {r:?}");
            assert_eq!(s.a.remove_line(ls), 0, "{}", s.a.issue_text());
        }

        // Shift-click table on one-way station (double track single platform):
        // - off line -> adds it one way; on line in 1 run -> refused (OneTrackStop); on line in 2 runs (stand-in) -> drops stand-in.
        let lsh = s.a.new_line_id();
        assert_eq!(s.a.set_line_with_trains(lsh, &[s.west, s.east], 4, 2, 0, 0, 0, "Sh".into()), 0, "{}", s.a.issue_text());
        assert_eq!(s.a.one_way_stop(lsh, e_st), 0, "rh={right_hand}: shift-click off-line one-way adds it: {}", s.a.issue_text());
        assert!(s.a.w.net.line_runs(lsh)[0].iter().any(|rs| rs.node == e_st) && s.a.w.net.line_runs(lsh)[1].iter().all(|rs| rs.serves != e_st));
        assert_ne!(s.a.one_way_stop(lsh, e_st), 0, "rh={right_hand}: shift-click one-run one-way refused");
        assert!(s.a.issue_kinds().starts_with("OneTrackStop"), "{}", s.a.issue_kinds());
        crate::track::wasm::test_util::store_stand_in(&mut s.a, lsh, e_st, w_st);
        assert_eq!(s.a.one_way_stop(lsh, e_st), 0, "rh={right_hand}: shift-click stand-in drops stand-in: {}", s.a.issue_text());
        assert!(s.a.w.net.line_runs(lsh)[1].iter().all(|rs| rs.serves != e_st));
        assert_eq!(s.a.remove_line(lsh), 0, "{}", s.a.issue_text());

        // Same click-on-stored-stand-in test for one-way track (kerbside_complex).
        let (mut ka, [kp, kq, kn, ks]) = kerbside_complex(right_hand);
        for mode in ["click", "platform"] {
            let kl = ka.new_line_id();
            assert_eq!(ka.set_line_with_trains(kl, &[kp, kn, kq], 4, 2, 0, 0, 0, "K".into()), 0, "{}", ka.issue_text());
            crate::track::wasm::test_util::store_stand_in(&mut ka, kl, kn, ks);
            if mode == "click" {
                assert_eq!(ka.toggle_stop(kl, ks), 0, "rh={right_hand} {mode}: {}", ka.issue_text());
            } else {
                let plats = ka.line_platforms(kl);
                let row = plats.chunks_exact(7).find(|r| r[0] as u32 == ks).expect("S platform");
                assert_eq!(ka.platform_stop(kl, ks, row[1] as u32, row[4] as u32), 0, "rh={right_hand} {mode}: {}", ka.issue_text());
            }
            let r = ka.w.net.line_runs(kl);
            assert!(r.iter().flatten().any(|rs| rs.node == kn && rs.serves == kn) && r.iter().flatten().any(|rs| rs.node == ks && rs.serves == ks), "rh={right_hand} one-way {mode}: both own stops: {r:?}");
            assert_eq!(ka.remove_line(kl), 0, "{}", ka.issue_text());
        }

        // Track made one way under a stop on kerbside_complex: line breaks without crossovers at P/Q, then mends to 1 run at N once crossovers are laid.
        let (mut tw, [twp, twq, twn, _tws]) = kerbside_complex(right_hand);
        let leg_e = scenes::piece_near(&tw, 2500.0, 30.0);
        let orig_w = tw.w.net.edge_way(leg_e);
        assert_eq!(tw.set_edges_oneway(&[leg_e], &[3]), 0, "rh={right_hand}: {}", tw.issue_text());
        let twl = tw.new_line_id();
        assert_eq!(tw.set_line_with_trains(twl, &[twp, twn, twq], 4, 2, 0, 0, 0, "TW".into()), 0, "{}", tw.issue_text());
        assert_eq!(tw.w.net.line_runs(twl).iter().filter(|r| r.iter().any(|s| s.serves == twn)).count(), 2, "rh={right_hand}: two-way leg serves both runs");
        assert_eq!(tw.set_edges_oneway(&[leg_e], &[orig_w]), 0, "rh={right_hand}: {}", tw.issue_text());
        assert!(tw.w.net.line_broken[twl as usize], "rh={right_hand}: kerbside line breaks without end crossovers");
        let twl2 = tw.new_line_id();
        assert_eq!(tw.set_line_with_trains(twl2, &[twp, twq], 4, 2, 0, 0, 0, "XO".into()), 0, "rh={right_hand}: {}", tw.issue_text());
        assert!(!tw.w.net.line_broken[twl as usize], "rh={right_hand}: kerbside line mends once crossovers exist: {:?}", tw.w.net.check_line(twl));
        assert_eq!(tw.w.net.line_runs(twl).iter().filter(|r| r.iter().any(|s| s.serves == twn)).count(), 1, "rh={right_hand}: mended kerbside line stops at N in 1 run");

        // Track made one way under a stop on single-track split legs (stations inside their track pieces): drops the unserving run immediately.
        {
            use crate::track::wasm::test_util::{api_rich_side, at_node, node_near};
            let mut a = api_rich_side(right_hand);
            assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(2000.0, 0.0)), &[], 1, false), 0, "{}", a.issue_text());
            assert_eq!(a.add_route(&ends(free(4000.0, 0.0), free(6000.0, 0.0)), &[], 1, false), 0, "{}", a.issue_text());
            let (j0, j1) = (node_near(&a, 2000.0, 0.0), node_near(&a, 4000.0, 0.0));
            for y in [400.0, -400.0] {
                assert_eq!(
                    a.add_route(&ends(at_node(&a, j0), at_node(&a, j1)), &[2700.0, y, 300.0, 0.0, 3300.0, y, 300.0, 0.0], 1, false),
                    0, "{}", a.issue_text(),
                );
            }
            let ep = scenes::piece_near(&a, 500.0, 0.0);
            let eq = scenes::piece_near(&a, 5500.0, 0.0);
            let north_e = scenes::piece_near(&a, 3000.0, 400.0);
            let south_e = scenes::piece_near(&a, 3000.0, -400.0);
            assert_eq!(a.add_station_as(2, ep, 500.0, 0.0, 60, "P".into(), scenes::TEMPLATE_SINGLE, 1, 500.0, 0.0), 0, "{}", a.issue_text());
            assert_eq!(a.add_station_as(2, eq, 5500.0, 0.0, 60, "Q".into(), scenes::TEMPLATE_SINGLE, 1, 5500.0, 0.0), 0, "{}", a.issue_text());
            assert_eq!(a.add_station_as(2, north_e, 3000.0, 400.0, 60, "N".into(), scenes::TEMPLATE_SINGLE, 1, 3000.0, 400.0), 0, "{}", a.issue_text());
            let (p, q, n) = (scenes::station_named(&a, "P"), scenes::station_named(&a, "Q"), scenes::station_named(&a, "N"));
            let north_e = a.w.net.anchor_of(n).expect("N anchor").0;
            assert_eq!(a.set_edges_oneway(&[north_e], &[3]), 0, "{}", a.issue_text());
            assert_eq!(a.set_edges_oneway(&[south_e], &[3]), 0, "{}", a.issue_text());
            assert_eq!(a.construct_all(), 0, "{}", a.issue_text());
            let sl = a.new_line_id();
            assert_eq!(a.set_line_with_trains(sl, &[p, n, q], 4, 2, 0, 0, 0, "L".into()), 0, "{}", a.issue_text());
            assert!(!a.w.net.one_way_station(n), "rh={right_hand}: N is not one-way before edit");
            assert_eq!(a.w.net.line_runs(sl).iter().filter(|r| r.iter().any(|s| s.serves == n)).count(), 2, "rh={right_hand}: both runs stop at N before edit");
            let (u, v) = (a.w.net.edge_a[north_e as usize], a.w.net.edge_b[north_e as usize]);
            let w2e = if a.w.net.node_x[u as usize] < a.w.net.node_x[v as usize] { 1 } else { 2 };
            assert_eq!(a.set_edges_oneway(&[north_e], &[w2e]), 0, "rh={right_hand}: {}", a.issue_text());
            assert!(a.w.net.one_way_station(n), "rh={right_hand}: N is one-way after edit");
            assert!(!a.w.net.line_broken[sl as usize], "rh={right_hand}: line not broken: {:?}", a.w.net.check_line(sl));
            assert!(a.w.net.line_runs(sl)[0].iter().any(|s| s.serves == n), "rh={right_hand}: run toward Q stops at N");
            assert!(a.w.net.line_runs(sl)[1].iter().all(|s| s.serves != n), "rh={right_hand}: run toward P drops N");
        }

        // The same where the station has a stop on each leg: the run that loses its track moves to the other leg's (T-7906),
        // but not off a platform the player set. A quicker track past the station doesn't tempt it there.
        for (lost, bypass, pinned) in [(0, false, false), (1, false, false), (0, true, false), (1, true, false), (0, false, true), (1, false, true)] {
            use crate::track::wasm::test_util::{api_rich_side, at_node, node_near};
            let tag = format!("rh={right_hand}, run {lost} loses its track, bypass {bypass}, pinned {pinned}");
            let mut a = api_rich_side(right_hand);
            assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(2000.0, 0.0)), &[], 1, false), 0, "{}", a.issue_text());
            assert_eq!(a.add_route(&ends(free(4000.0, 0.0), free(6000.0, 0.0)), &[], 1, false), 0, "{}", a.issue_text());
            let (j0, j1) = (node_near(&a, 2000.0, 0.0), node_near(&a, 4000.0, 0.0));
            if bypass {
                assert_eq!(a.add_route(&ends(at_node(&a, j0), at_node(&a, j1)), &[], 1, false), 0, "{}", a.issue_text());
            }
            let mid = if bypass { 100.0 } else { 0.0 };
            for y in [mid + 2.0, mid - 2.0] {
                assert_eq!(a.add_route(&ends(at_node(&a, j0), at_node(&a, j1)), &[2400.0, y, 300.0, 0.0, 3600.0, y, 300.0, 0.0], 1, false), 0, "{}", a.issue_text());
            }
            let [ep, eq, north, south] = [(500.0, 0.0), (5500.0, 0.0), (3000.0, mid + 2.0), (3000.0, mid - 2.0)].map(|(x, y)| scenes::piece_near(&a, x, y));
            assert_ne!(north, south, "premise: two parallel single tracks");
            assert_eq!(a.add_station_as(2, ep, 500.0, 0.0, 60, "P".into(), scenes::TEMPLATE_SINGLE, 1, 500.0, 0.0), 0, "{}", a.issue_text());
            assert_eq!(a.add_station_as(2, eq, 5500.0, 0.0, 60, "Q".into(), scenes::TEMPLATE_SINGLE, 1, 5500.0, 0.0), 0, "{}", a.issue_text());
            assert_eq!(a.add_station_as(3, north, 3000.0, mid, 60, "N".into(), scenes::TEMPLATE_SIDE, 2, 3000.0, mid), 0, "{}", a.issue_text());
            let (p, q, n) = (scenes::station_named(&a, "P"), scenes::station_named(&a, "Q"), scenes::station_named(&a, "N"));
            let nodes = a.w.net.station_nodes(a.w.net.station_of(n).unwrap()).to_vec();
            assert_eq!(nodes.len(), 2, "premise: one station, a stop on each track");
            let other = nodes[usize::from(nodes[0] == n)];
            for m in [n, other] {
                assert_eq!(a.set_edges_oneway(&[a.w.net.anchor_of(m).unwrap().0], &[3]), 0, "{}", a.issue_text());
            }
            assert_eq!(a.construct_all(), 0, "{}", a.issue_text());
            let l = a.new_line_id();
            assert_eq!(a.set_line_with_trains(l, &[p, n, q], 4, 2, 0, 0, 0, "L".into()), 0, "{}", a.issue_text());
            let at_n = |a: &TrackApi| a.w.net.line_runs(l).each_ref().map(|r| r.iter().find(|s| s.serves == n).map(|s| s.node));
            assert_eq!(at_n(&a), [Some(n); 2], "{tag}: premise: both runs stop on one track");
            if pinned {
                let stop = *a.w.net.line_runs(l)[lost].iter().find(|s| s.serves == n).unwrap();
                // (off, then on again as the player's pick)
                for _ in 0..2 {
                    assert_eq!(a.platform_stop(l, n, stop.side as u32, stop.place.unwrap() as u32), 0, "{tag}: {}", a.issue_text());
                }
                assert_eq!(at_n(&a), [Some(n); 2], "{tag}: premise: both runs still stop there");
                assert!(a.w.net.line_runs(l)[lost].iter().any(|s| s.node == n && s.is_pinned()), "{tag}: premise: the player set it: {:?}", a.w.net.line_runs(l));
            }
            let track = a.w.net.anchor_of(n).unwrap().0;
            let way = |a: &TrackApi, e: u32| {
                let net = &a.w.net;
                let eastward = net.node_x[net.edge_a[e as usize] as usize] < net.node_x[net.edge_b[e as usize] as usize];
                if eastward == (lost == 1) { 1 } else { 2 }
            };
            if bypass {
                // all three tracks one way at once leaves no way back; the line gets its route once the others run both ways
                let edges = [track, a.w.net.anchor_of(other).unwrap().0, scenes::piece_near(&a, 3000.0, 0.0)];
                let ways = edges.map(|e| way(&a, e));
                assert_eq!(a.set_edges_oneway(&edges, &ways), 0, "{tag}: {}", a.issue_text());
                assert!(a.w.net.line_broken[l as usize], "{tag}: premise: no way back");
                assert_eq!(a.set_edges_oneway(&edges[1..], &[3, 3]), 0, "{tag}: {}", a.issue_text());
            } else {
                assert_eq!(a.set_edges_oneway(&[track], &[way(&a, track)]), 0, "{tag}: {}", a.issue_text());
            }
            let mut want = [Some(n); 2];
            if !pinned {
                want[lost] = Some(other);
                assert!(!a.w.net.line_broken[l as usize], "{tag}: {:?}", a.w.net.check_line(l));
            }
            assert_eq!(at_n(&a), want, "{tag}: {:?}", a.w.net.check_line(l));
        }

        // Stored both-ways stop (detour) on a one-way station survives adding a stop, track edit elsewhere, and save/load;
        // shift-clicking it drops the slower run.
        let mut det = scenes::double_line();
        if !right_hand { let _ = det.a.flip_right_hand(); }
        crate::track::wasm::test_util::draw_xo(&mut det.a, 750.0, 2.0, 810.0, -2.0);
        crate::track::wasm::test_util::draw_xo(&mut det.a, 750.0, -2.0, 810.0, 2.0);
        crate::track::wasm::test_util::draw_xo(&mut det.a, 1050.0, 2.0, 1110.0, -2.0);
        crate::track::wasm::test_util::draw_xo(&mut det.a, 1050.0, -2.0, 1110.0, 2.0);
        let de_edge = scenes::piece_near(&det.a, 900.0, 0.0);
        det.a.set_station_one(&[900.0, east_y]);
        assert_eq!(det.a.add_station(2, de_edge, 900.0, 0.0, 60, "DE".into()), 0, "{}", det.a.issue_text());
        det.a.set_station_one(&[]);
        let de = scenes::station_named(&det.a, "DE");
        assert_eq!(det.a.construct_all(), 0, "{}", det.a.issue_text());
        let dl = det.a.new_line_id();
        assert_eq!(det.a.set_line_with_trains(dl, &[det.west, de, det.east], 4, 2, 0, 0, 0, "Det".into()), 0, "{}", det.a.issue_text());
        crate::track::wasm::test_util::store_stand_in(&mut det.a, dl, de, de);
        assert_eq!(det.a.w.net.line_runs(dl).iter().filter(|r| r.iter().any(|s| s.serves == de && s.node == de)).count(), 2, "rh={right_hand}: detour stored in both runs");
        assert_eq!(det.a.toggle_stop(dl, det.mid), 0, "rh={right_hand}: {}", det.a.issue_text());
        assert_eq!(det.a.w.net.line_runs(dl).iter().filter(|r| r.iter().any(|s| s.serves == de)).count(), 2, "rh={right_hand}: detour kept after adding Mid");
        let dstub = scenes::piece_near(&det.a, 2400.0, 0.0);
        assert_eq!(det.a.add_route(&ends([2.0, dstub as f64, 2400.0, 0.0, 0.0], free(2400.0, 200.0)), &[], 2, false), 0, "{}", det.a.issue_text());
        assert_eq!(det.a.w.net.line_runs(dl).iter().filter(|r| r.iter().any(|s| s.serves == de)).count(), 2, "rh={right_hand}: detour kept after track edit elsewhere");
        let dbytes = encode(&det.a.w.net);
        let (dnet2, _) = decode_read(&dbytes).expect("decode");
        let dw2 = crate::track::world::TrackWorld::loaded(dnet2, true);
        assert_eq!(dw2.net.line_runs(dl).iter().filter(|r| r.iter().any(|s| s.serves == de)).count(), 2, "rh={right_hand}: detour kept after save/load");
        assert_eq!(det.a.one_way_stop(dl, de), 0, "rh={right_hand}: shift-click detour makes it one way: {}", det.a.issue_text());
        assert_eq!(det.a.w.net.line_runs(dl).iter().filter(|r| r.iter().any(|s| s.serves == de)).count(), 1, "rh={right_hand}: shift-click kept one run");

        // Two-way loop on double_ring(): RE and RM in either order, two-way X, removals/re-adds, track edit beside loop, and save/load.
        for rm_first in [false, true] {
            let mut ring = scenes::double_ring();
            if !right_hand {
                let _ = ring.a.flip_right_hand();
            }
            let re_edge = scenes::piece_near(&ring.a, 0.0, 1500.0);
            ring.a.set_station_one(&[0.0, 1500.0 + east_y]);
            assert_eq!(ring.a.add_station(2, re_edge, 0.0, 1500.0, 60, "RE".into()), 0, "{}", ring.a.issue_text());
            let re = scenes::station_named(&ring.a, "RE");
            let rm_edge = scenes::piece_near(&ring.a, 150.0, 1500.0);
            ring.a.set_station_one(&[150.0, 1500.0 + west_y]);
            assert_eq!(ring.a.add_station(2, rm_edge, 150.0, 1500.0, 60, "RM".into()), 0, "{}", ring.a.issue_text());
            ring.a.set_station_one(&[]);
            let rm = scenes::station_named(&ring.a, "RM");
            let x_edge = scenes::piece_near(&ring.a, 0.0, -1500.0);
            assert_eq!(ring.a.add_station(2, x_edge, 0.0, -1500.0, 60, "X".into()), 0, "{}", ring.a.issue_text());
            let st_x = scenes::station_named(&ring.a, "X");
            assert_eq!(ring.a.construct_all(), 0, "{}", ring.a.issue_text());
            let rl = ring.a.new_line_id();
            assert_eq!(ring.a.set_line_with_trains(rl, &[ring.st_a, ring.st_b, ring.st_c, ring.st_d, ring.st_a], 4, 2, 0, 0, 0, "Ring".into()), 0, "{}", ring.a.issue_text());
            assert!(!ring.a.w.net.line_runs(rl)[1].is_empty(), "rh={right_hand}: ring runs two ways");
            if !rm_first {
                Network::take_search_counts();
                let _ = ring.a.click_path(rl, re);
                let unlinked_counts = Network::take_search_counts();
                assert_eq!(ring.a.link_stations(re, rm), 0, "{}", ring.a.issue_text());
                Network::take_search_counts();
                let _ = ring.a.click_path(rl, re);
                let linked_counts = Network::take_search_counts();
                assert_eq!(linked_counts, unlinked_counts, "rh={right_hand}: loop hover search counts linked {linked_counts:?} != unlinked {unlinked_counts:?}");
            } else {
                assert_eq!(ring.a.link_stations(re, rm), 0, "{}", ring.a.issue_text());
            }
            let check_loop = |a: &TrackApi, step: &str, has_re: bool, has_rm: bool, has_x: bool, n0: usize, n1: usize| {
                let net = &a.w.net;
                assert!(!net.line_broken[rl as usize], "rh={right_hand} rm_first={rm_first} {step}: broken {:?}", net.check_line(rl));
                let r = net.line_runs(rl);
                assert!(exact_closed(&r[0]) && exact_closed(&r[1]), "rh={right_hand} rm_first={rm_first} {step}: both laps closed: {r:?}");
                assert_eq!((r[0].len(), r[1].len()), (n0, n1), "rh={right_hand} rm_first={rm_first} {step}: once round lengths: {r:?}");
                assert_eq!(r[0].iter().any(|s| s.node == re && s.serves == re), has_re, "rh={right_hand} rm_first={rm_first} {step}: lap 0 RE: {r:?}");
                assert!(r[1].iter().all(|s| s.serves != re), "rh={right_hand} rm_first={rm_first} {step}: lap 1 no RE: {r:?}");
                assert_eq!(r[1].iter().any(|s| s.node == rm && s.serves == rm), has_rm, "rh={right_hand} rm_first={rm_first} {step}: lap 1 RM: {r:?}");
                assert!(r[0].iter().all(|s| s.serves != rm), "rh={right_hand} rm_first={rm_first} {step}: lap 0 no RM: {r:?}");
                assert_eq!(r[0].iter().any(|s| s.node == st_x) && r[1].iter().any(|s| s.node == st_x), has_x, "rh={right_hand} rm_first={rm_first} {step}: both laps X: {r:?}");
            };
            if !rm_first {
                assert_eq!(ring.a.toggle_stop(rl, re), 0, "{}", ring.a.issue_text());
                check_loop(&ring.a, "add RE", true, false, false, 6, 5);
                assert_eq!(ring.a.toggle_stop(rl, rm), 0, "{}", ring.a.issue_text());
                check_loop(&ring.a, "add RM", true, true, false, 6, 6);
            } else {
                assert_eq!(ring.a.toggle_stop(rl, rm), 0, "{}", ring.a.issue_text());
                check_loop(&ring.a, "add RM first", false, true, false, 5, 6);
                // its first stop off: the way back starts at B too, though RM comes after it there
                assert_eq!(ring.a.take_stop(rl, ring.st_a), 0, "{}", ring.a.issue_text());
                check_loop(&ring.a, "first stop off", false, true, false, 4, 5);
                assert_eq!(ring.a.w.net.line_runs(rl).each_ref().map(|r| r[0].serves), [ring.st_b; 2], "rh={right_hand}: both ways start at B");
                assert_eq!(ring.a.undo(), 0);
                assert_eq!(ring.a.toggle_stop(rl, re), 0, "{}", ring.a.issue_text());
                check_loop(&ring.a, "add RE second", true, true, false, 6, 6);
            }
            assert_eq!(ring.a.toggle_stop(rl, st_x), 0, "{}", ring.a.issue_text());
            check_loop(&ring.a, "add X", true, true, true, 7, 7);
            assert_eq!(ring.a.toggle_stop(rl, re), 0, "{}", ring.a.issue_text());
            check_loop(&ring.a, "drop RE", false, true, true, 6, 7);
            assert_eq!(ring.a.toggle_stop(rl, re), 0, "{}", ring.a.issue_text());
            check_loop(&ring.a, "re-add RE", true, true, true, 7, 7);
            assert_eq!(ring.a.toggle_stop(rl, rm), 0, "{}", ring.a.issue_text());
            check_loop(&ring.a, "drop RM", true, false, true, 7, 6);
            assert_eq!(ring.a.toggle_stop(rl, rm), 0, "{}", ring.a.issue_text());
            check_loop(&ring.a, "re-add RM", true, true, true, 7, 7);
            assert_eq!(ring.a.toggle_stop(rl, st_x), 0, "{}", ring.a.issue_text());
            check_loop(&ring.a, "drop X", true, true, false, 6, 6);
            assert_eq!(ring.a.toggle_stop(rl, ring.st_c), 0, "{}", ring.a.issue_text());
            check_loop(&ring.a, "drop C", true, true, false, 5, 5);
            assert_eq!(ring.a.toggle_stop(rl, ring.st_c), 0, "{}", ring.a.issue_text());
            check_loop(&ring.a, "re-add C", true, true, false, 6, 6);
            assert_eq!(ring.a.toggle_stop(rl, ring.st_a), 0, "{}", ring.a.issue_text());
            check_loop(&ring.a, "drop A (first stop)", true, true, false, 5, 5);
            // Step 3: track edit beside the loop (splits the ring edge near RE/RM, triggering resplit).
            let rstub = scenes::piece_near(&ring.a, -350.0, 1500.0);
            assert_eq!(ring.a.add_route(&ends([2.0, rstub as f64, -350.0, 1500.0, 0.0], free(-350.0, 1800.0)), &[], 2, false), 0, "{}", ring.a.issue_text());
            check_loop(&ring.a, "track edit beside loop", true, true, false, 5, 5);
            let runs_before = ring.a.w.net.line_runs(rl).clone();
            let rbytes = encode(&ring.a.w.net);
            let (rnet2, _) = decode_read(&rbytes).expect("decode");
            let rw2 = crate::track::world::TrackWorld::loaded(rnet2, true);
            assert_eq!(rw2.net.line_runs(rl), &runs_before, "rh={right_hand} rm_first={rm_first}: loop runs unchanged after save/load");
        }
    }
}

/// T-5674 (Finding 1): a saved P-N-Q line whose runs predate the rule (N in both runs while its leg is one-way) is
/// re-split and routed on reload, leaving it unbroken with `resplit` None.
#[test]
fn t5674_reload_resplits_and_routes_predating_line() {
    for right_hand in [true, false] {
        let (mut a, [p, q, n, s]) = kerbside_complex(right_hand);
        let l = a.new_line_id();
        assert_eq!(a.set_line_with_trains(l, &[p, n, q], 4, 2, 0, 0, 0, "L".into()), 0, "{}", a.issue_text());
        // Simulate a predating save: N listed in both runs (no stand-in at S) while N's leg is one-way.
        let saved_runs = a.w.net.line_runs(l).clone();
        a.w.net.set_line_runs(l, [
            vec![RunStop::auto(p), RunStop::auto(n), RunStop::auto(q)],
            vec![RunStop::auto(q), RunStop::auto(n), RunStop::auto(p)],
        ]);
        let bytes = encode(&a.w.net);
        a.w.net.set_line_runs(l, saved_runs);
        let (net2, _) = decode_read(&bytes).expect("decode");
        let w2 = crate::track::world::TrackWorld::loaded(net2, true);
        assert!(!w2.net.line_broken[l as usize], "rh={right_hand}: reloaded line is not broken: {:?}", w2.net.check_line(l));
        assert!(!w2.net.line_path(l).is_empty(), "rh={right_hand}: reloaded line is routed");
        assert!(w2.net.line_runs(l).iter().flatten().any(|rs| rs.node == s && rs.serves == n), "rh={right_hand}: reloaded line stands at S: {:?}", w2.net.line_runs(l));
        let cx = ComplexesOnce::new();
        let bp = w2.net.back_path(l).unwrap_or_default();
        let stale = resplit(&w2.net, w2.net.line_runs(l), w2.net.line_exact[l as usize], w2.net.line_stops(l), w2.net.line_one_way[l as usize], Some([w2.net.line_path(l), &bp]), crate::track::net::View::Planned.with_pick(crate::track::params::TrainType::Train), &cx);
        assert!(stale.is_none(), "rh={right_hand}: resplit is None after reload: {stale:?}");

        // A new save where a run passes a neighbor it never listed still passes it after load.
        let bytes_one = encode(&a.w.net);
        let (net_one, _) = decode_read(&bytes_one).expect("decode");
        let w_one = crate::track::world::TrackWorld::loaded(net_one, true);
        assert!(w_one.net.line_runs(l).iter().flatten().all(|rs| rs.node != s), "rh={right_hand}: unclicked neighbor stays passed on reload");

        // Saved without runs, with a stored return (one platform on each track of a pair).
        let mut dp = scenes::double_line();
        if !right_hand { let _ = dp.a.flip_right_hand(); }
        let (east_y, west_y) = if right_hand { (-10.0, 10.0) } else { (10.0, -10.0) };
        let ee = scenes::piece_near(&dp.a, 900.0, 0.0);
        dp.a.set_station_one(&[900.0, east_y]);
        assert_eq!(dp.a.add_station(2, ee, 900.0, 0.0, 60, "PE".into()), 0, "{}", dp.a.issue_text());
        let pe = scenes::station_named(&dp.a, "PE");
        let we = scenes::piece_near(&dp.a, 1050.0, 0.0);
        dp.a.set_station_one(&[1050.0, west_y]);
        assert_eq!(dp.a.add_station(2, we, 1050.0, 0.0, 60, "PW".into()), 0, "{}", dp.a.issue_text());
        dp.a.set_station_one(&[]);
        let pw = scenes::station_named(&dp.a, "PW");
        assert_eq!(dp.a.link_stations(pe, pw), 0, "{}", dp.a.issue_text());
        assert_eq!(dp.a.construct_all(), 0, "{}", dp.a.issue_text());
        let dl = dp.a.new_line_id();
        assert_eq!(dp.a.set_line_with_trains(dl, &[dp.west, pe, dp.east], 4, 2, 0, 0, 0, "Pair".into()), 0, "{}", dp.a.issue_text());
        let saved_r = dp.a.w.net.line_runs(dl).clone();
        let saved_b = dp.a.w.net.line_back[dl as usize].clone();
        let listed = dp.a.w.net.back_rows(dl);
        dp.a.w.net.set_line_runs(dl, Default::default());
        let raw = crate::track::wasm::test_util::save_with_back_list(&mut dp.a, dl, &listed);
        dp.a.w.net.set_line_runs(dl, saved_r);
        dp.a.w.net.line_back[dl as usize] = saved_b;
        let mut b = TrackApi::new(0.0, 0.0, right_hand);
        assert!(b.load(&raw));
        b.settle_owed();
        let dl2 = (0..b.w.net.line_count() as u32).rfind(|&id| b.w.net.line_ok(id)).unwrap();
        assert!(!b.w.net.line_broken[dl2 as usize], "rh={right_hand} drop_back=false: broken {:?}", b.w.net.check_line(dl2));
        assert!(b.w.net.line_runs(dl2)[1].iter().any(|rs| rs.node == pw && rs.serves == pe), "rh={right_hand} drop_back=false: keeps PW stand-in on reload: {:?}", b.w.net.line_runs(dl2));
        assert_eq!(dp.a.remove_line(dl), 0, "{}", dp.a.issue_text());

        // A 0.4 line whose one-way stop only the way back stands at keeps both ways as the file's way out has them.
        let rev_l = dp.a.new_line_id();
        assert_eq!(dp.a.set_line_with_trains(rev_l, &[dp.east, pe, dp.west], 4, 2, 0, 0, 0, "Rev04".into()), 0, "{}", dp.a.issue_text());
        let saved_r = dp.a.w.net.line_runs(rev_l).clone();
        let saved_b = dp.a.w.net.line_back[rev_l as usize].clone();
        dp.a.w.net.set_line_runs(rev_l, Default::default());
        dp.a.w.net.line_back[rev_l as usize] = None;
        let raw_rev = dp.a.save();
        dp.a.w.net.set_line_runs(rev_l, saved_r);
        dp.a.w.net.line_back[rev_l as usize] = saved_b;
        let mut b_rev = TrackApi::new(0.0, 0.0, right_hand);
        b_rev.set_load_level(crate::track::save::LEGACY_04_LEVEL);
        assert!(b_rev.load(&raw_rev));
        b_rev.settle_owed();
        let rev2 = (0..b_rev.w.net.line_count() as u32).rfind(|&id| b_rev.w.net.line_ok(id)).unwrap();
        assert!(!b_rev.w.net.line_broken[rev2 as usize], "rh={right_hand} rev04: broken {:?}", b_rev.w.net.check_line(rev2));
        assert!(b_rev.w.net.line_runs(rev2)[0].iter().any(|rs| rs.node == pw && rs.serves == pe), "rh={right_hand} rev04: way out keeps PW stand-in: {:?}", b_rev.w.net.line_runs(rev2));
        assert!(b_rev.w.net.line_runs(rev2)[1].iter().any(|rs| rs.node == pe && rs.serves == pe), "rh={right_hand} rev04: way back stops at PE: {:?}", b_rev.w.net.line_runs(rev2));
    }
}

/// T-6029 (Guard B): on a normal line, a circle pick on run 0's B survives clicking run 1's B platform off
/// and shift-clicking B back to both ways.
#[test]
fn t6029_one_way_keeps_picked_platform() {
    let (mut t, st) = corridor(4, &[(600.0, "A"), (1800.0, "B"), (3000.0, "C")]);
    let (a, b, c) = (st[0], st[1], st[2]);
    let l = t.new_line_id();
    assert_eq!(t.set_line_with_trains(l, &[a, b, c], 4, 2, 0, 0, 0, "L".into()), 0, "{}", t.issue_text());

    assert_eq!(t.construct_all(), 0);
    assert_eq!(t.set_line_daily_mode(l, true), 0);
    assert_eq!(t.set_stop_time(l, 0, 1, 240), 0);
    assert_eq!(t.set_stops(l, &[a, b]), 0);
    t.settle_owed();
    assert_eq!(t.set_stops(l, &[a, b, c]), 0);
    t.settle_owed();
    assert_eq!(t.w.net.line_runs(l)[0][1].stop_s, Some(240));
    assert_eq!(t.w.net.line_runs(l)[1][1].stop_s, None);
    assert_eq!(t.set_stop_time(l, 1, 1, 90), 0);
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
    assert_eq!(b0_both.stop_s, Some(240));
    assert_eq!(runs_both[1][1].stop_s, None);
    assert_eq!((b0_both.side, b0_both.place, b0_both.pin, b0_both.one), (0, Some(alt_b0), Pin::Pinned, false), "run 0 B clears one and stays pinned on alt_b0");
    assert_eq!(t.set_stops(l, &[c, b, a]), 0);
    assert_eq!(t.w.net.line_runs(l)[1][1].stop_s, Some(240));
}

/// The lists a line is given, as they come back: an end is one stop, with the platform the player chose on the copy trains
/// arrive at.
#[test]
fn t6030_share_ends_one_stop_collapses_same_plat() {
    let at = |node: u32, side: u8| RunStop::pinned(node, side, Some(0));
    let auto = |s: RunStop| RunStop { pin: Pin::Auto, ..s };
    let blank = |node: u32| RunStop { side: crate::track::net::EXACT_ONLY, place: None, ..auto(at(node, 0)) };
    let any = RunStop { lit: 3, ..at(3, 0) };
    let one = RunStop { one: true, ..at(2, 0) };
    let read = |runs: &Runs| crate::track::net::Circuit::new(runs.clone()).runs().clone();

    let kept: [(&str, Runs); 7] = [
        ("open line", [vec![auto(at(1, 1)), at(2, 0), at(3, 0)], vec![auto(at(3, 0)), at(2, 1), at(1, 1)]]),
        ("two stops", [vec![auto(at(1, 1)), at(2, 0)], vec![auto(at(2, 0)), at(1, 1)]]),
        ("one stop", [vec![at(1, 0)], vec![]]),
        ("one stop, both sides", [vec![at(1, 0)], vec![at(1, 1)]]),
        ("no way back yet", [vec![at(1, 0), at(2, 0)], vec![]]),
        ("an end open to any platform", [vec![auto(at(1, 1)), at(2, 0), any], vec![auto(any), at(1, 1)]]),
        ("a one-way stop next to an end", [vec![auto(at(1, 1)), one, at(3, 0)], vec![auto(at(3, 0)), at(1, 1)]]),
    ];
    for (what, runs) in kept {
        assert_eq!(read(&runs), runs, "{what}");
    }

    let joined: [(&str, Runs, Runs); 5] = [
        ("one stop twice, the pick kept", [vec![auto(at(1, 0))], vec![at(1, 0)]], [vec![at(1, 0)], vec![]]),
        ("one pick twice", [vec![at(1, 0)], vec![at(1, 0)]], [vec![at(1, 0)], vec![]]),
        (
            "Tashkent's way out of one stop",
            [vec![at(1, 0)], vec![at(2, 1), at(3, 1), at(2, 1)]],
            [vec![auto(at(1, 0)), at(2, 1)], vec![auto(at(2, 1)), at(3, 1), at(2, 1), at(1, 0)]],
        ),
        (
            "each end in the middle of the other run",
            [vec![at(1, 0), at(2, 0), at(3, 0)], vec![at(2, 1), at(1, 1), at(3, 1)]],
            [vec![auto(at(1, 0)), at(2, 0), at(3, 0)], vec![auto(at(3, 0)), at(2, 1), at(1, 1), at(3, 1), at(1, 0)]],
        ),
        (
            "a way out of the one stop at both ends",
            [vec![at(1, 0)], vec![at(1, 1), at(2, 1), at(1, 1)]],
            [vec![auto(at(1, 1)), at(2, 1)], vec![auto(at(2, 1)), at(1, 1)]],
        ),
    ];
    for (what, runs, want) in joined {
        assert_eq!(read(&runs), want, "{what}");
        assert_eq!(read(&want), want, "{what}, read again");
        assert!(!exact_closed(&want[0]), "{what}: not a loop");
    }

    // A loop's lap starts at its closing stop.
    let (out, back) = ([at(2, 0), at(3, 0), at(1, 0)], [at(3, 1), at(2, 1), at(1, 1)]);
    let lap = |start: RunStop, stops: &[RunStop]| [&[start], stops].concat();
    let both = [lap(auto(blank(1)), &out), lap(auto(blank(1)), &back)];
    assert_eq!(read(&both), [lap(at(1, 0), &out), lap(at(1, 1), &back)], "loop both ways");
    let [once, _] = both;
    assert_eq!(read(&[once, vec![]]), [lap(at(1, 0), &out), vec![]], "loop one way");
}

#[test]
fn t7155_turn_stop_removal_keeps_runs_joined() {
    let a = RunStop::pinned(1, 0, Some(0));
    let t_out = RunStop::pinned(2, 0, Some(0));
    let t_back = RunStop { side: crate::track::net::EXACT_ONLY, place: None, pin: Pin::Auto, ..t_out };
    let n = RunStop::pinned(3, 1, Some(2));
    let m = RunStop::pinned(4, 1, Some(0));
    let a_back = RunStop::pinned(1, 1, Some(0));
    // (off a normal line: an exact one keeps a station's two platforms as two stops)
    let without = |runs: Runs, run: usize, idx: usize| {
        let ring = crate::track::ring::ring(&crate::track::net::Circuit::new(runs)).unwrap();
        let gone = ring.places[run][idx];
        let edit = ring.without(false, |i| i != gone);
        crate::track::ring::cut(&edit.stops, edit.ends).0
    };

    // Asymmetric line: way out [A, T], way back [T, N, M, A], T stored on different sides.
    // Removing T by either copy keeps runs joined at N and preserves N's pick.
    for (run, idx) in [(0, 1), (1, 0)] {
        let r = without([vec![a, t_out], vec![t_back, n, m, a_back]], run, idx);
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
    let sym = without([vec![a, b0, c0], vec![c1, b1, a_back]], 0, 2);
    assert_eq!(sym[0].iter().map(|s| s.node).collect::<Vec<_>>(), vec![1, 2]);
    assert_eq!(sym[1].iter().map(|s| s.node).collect::<Vec<_>>(), vec![2, 1]);

    // Her Tashkent Line 2 stored shape: way out [Bukhara], way back starting and ending at Mirabad.
    let bukhara = RunStop::pinned(10, 0, Some(0));
    let mirabad = RunStop::pinned(11, 1, Some(0));
    let mid = RunStop::pinned(12, 1, Some(0));
    let tash = crate::track::net::Circuit::new([vec![bukhara], vec![mirabad, mid, mirabad]]).runs().clone();
    assert_eq!(tash[0].iter().map(|s| s.node).collect::<Vec<_>>(), vec![10, 11]);
    assert_eq!(tash[1].iter().map(|s| s.node).collect::<Vec<_>>(), vec![11, 12, 11, 10]);

    // 1-stop "other side" state: removing either copy leaves the other side's copy.
    let a0 = RunStop::pinned(1, 0, Some(0));
    let a1 = RunStop::pinned(1, 1, Some(0));
    for (run, expected) in [(0, a1), (1, a0)] {
        assert_eq!(without([vec![a0], vec![a1]], run, 0), [vec![expected], vec![]], "removing ({run}, 0) from 1-stop other-side leaves the other");
    }

    // Pinned one-way stop promoted to shared end keeps side/place/pin and clears `one`.
    let one_way_n = RunStop { one: true, ..n };
    let promo = crate::track::net::Circuit::new([vec![a], vec![one_way_n, a_back]]).runs().clone();
    assert_eq!(promo[0].iter().map(|s| s.node).collect::<Vec<_>>(), vec![1, 3]);
    assert_eq!((promo[0][1].side, promo[0][1].place, promo[0][1].pin, promo[0][1].one), (1, Some(2), Pin::Pinned, false));
    assert_eq!((promo[1][0].side, promo[1][0].place, promo[1][0].pin, promo[1][0].one), (1, Some(2), Pin::Auto, false));
}

/// Exact line L2, no path, runs [Bukhara] / [Mirabad, Turn, Mirabad], at save level 123: master a3478e756's code wrote it with
/// `set_runs`, which joins the two lists now.
const UNJOINED_LINE: &str = "\
    54575437d7a3703d0a7f52c01b2fdd2406614440120201090000000080bab703000000ff9aee0200000080be920100000080be9201000000\
    d7840f000000a48c07000000978b9502000000a48c07000000030200000742756b68617261010000074d697261626164010000045475726e\
    0600020100c0cf247800030101c0cf247801020600d4dc417800030601d4dc4178010203009afc0378000303019afc03780007000e800202\
    4280050d2180050f00000a0280020242c007080421c0070a060000020980020242c0020321c0020500000001800a0123c007010200000202\
    80020242c0070e1221c00710140000020580020242c007110721c007130900000102800a0123c0070b0c000004050302070708090a060301\
    050304050607030b0d0d0e0f1008030c131112131401024c32000000000102020000000001040100004c5549310101004c5254310100fedf\
    fd8804fedffd880400004c424e31004c58533101004c464331030202000101020302000101020402000101024c535331004c544532020301\
    00c0b802bfb80200e8fa46b4bd23b4bd23ffffffff0ffeffffff0f00060100c0b802bfb80200e8fa46b4bd23b4bd23ffffffff0ffeffffff\
    0f004c525331010001020100030306ff010400010301004c454b3100\
";

#[test]
fn t7155_reload_syncs_and_routes_unjoined_line() {
    let bytes: Vec<u8> = (0..UNJOINED_LINE.len()).step_by(2).map(|i| u8::from_str_radix(&UNJOINED_LINE[i..i + 2], 16).unwrap()).collect();
    let net2 = crate::track::save::decode_at(&bytes, 123).expect("decode");
    let named = |name: &str| (0..net2.node_count() as u32).find(|&n| net2.node_ok(n) && net2.is_station(n) && net2.station_name(n) == name).unwrap();
    let (bukhara, mirabad, turn) = (named("Bukhara"), named("Mirabad"), named("Turn"));
    let l = (0..net2.line_count() as u32).find(|&l| net2.line_ok(l) && net2.line_name[l as usize] == "L2").unwrap();
    let w2 = crate::track::world::TrackWorld::loaded(net2, true);
    let r0_stations: Vec<u32> = w2.net.line_runs(l)[0].iter().map(|s| s.serves).collect();
    assert_eq!(w2.net.line_stops(l), r0_stations.as_slice(), "line_stops matches run 0's stations");
    assert_eq!(r0_stations, vec![bukhara, mirabad, turn], "its ends are where trains turn");
    let runs2 = w2.net.line_runs(l);
    assert_eq!(runs2[1].iter().map(|s| s.node).collect::<Vec<_>>(), vec![turn, mirabad, bukhara], "run 1 joined with Bukhara");
    assert!(!w2.net.line_path(l).is_empty(), "reloaded line routes on existing track");
    assert!(!w2.net.line_broken[l as usize], "reloaded line is not broken: {:?}", w2.net.check_line(l));
}

//! T-3971: a station on two-way single track stands on a real passing loop (`track::loops`): the station tool lays it, a
//! load lays a saved station's drawn one, and only the figures part 5 names move (notes/T-3444-design/05-sim.md 4).

use crate::track::wasm::test_util::{from_old_save, lay_piece};
use super::*;
use crate::track::capacity::ResKind;
use crate::track::loops::{wants_loop, RUN_OUT_M};
use crate::track::upgrades;

#[test]
#[ignore]
fn t6617_polska_drawn_loops_laid_on_load() {
    let path = std::env::var("T6179_SAVE").expect("pass Polska day 15922 with --save");
    let a = super::super::mend::mend_tests::load_real(&path).unwrap();
    let net = &a.w.net;
    for (n, expected) in [
        (539, [120.0, 120.0]), (577, [104.0, 120.0]), (580, [120.0, 120.0]), (581, [120.0, 120.0]),
        (2305, [60.0, 60.0]), (2317, [58.4, 60.0]), (2375, [60.0, 60.0]), (2377, [53.5, 60.0]),
        (2391, [60.0, 60.0]), (2392, [60.0, 60.0]), (2393, [60.1, 63.7]), (2394, [51.7, 60.0]),
        (2423, [58.6, 60.0]), (3542, [120.0, 120.0]),
    ] {
        let mut sides: Vec<_> = net.node_ports[n as usize].ends().iter().map(|&c| (c >> 1) as usize)
            .filter(|&i| net.edge_recs[i].n() == 2).map(|i| net.edge_len[i]).collect();
        sides.sort_by(f64::total_cmp);
        assert_eq!(sides.len(), 2, "node {n}: {sides:?}");
        for (got, want) in sides.into_iter().zip(expected) {
            assert!((got - want).abs() <= 0.1, "node {n}: {got} m, expected {want} m");
        }
        assert!(net.off_track_pairs(n).is_empty(), "off track at {n}");
    }
    let metres: f64 = (0..net.edge_count()).filter(|&i| net.edge_ok(i as u32)).map(|i| net.edge_len[i] * net.edge_recs[i].n() as f64).sum();
    assert!((metres - (6_549_372.6 + 1_242.7)).abs() <= 0.1, "{metres} m");
    for l in (0..=2).chain([5]).chain(12..=37).chain(39..=51).chain(53..=69) {
        assert!(a.w.svc.lines[l].running, "line {l} stopped");
    }
}

#[test]
fn t6617_widened_single_rekeys_off_stub_legs() {
    use crate::track::loops::{loop_plans, passing_loop_end};
    use crate::track::net::{path_dir, path_edge, path_part};

    let mut a = TrackApi::new(-73.985, 40.758, true);
    a.set_cash(1e6);
    let first = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2000.0, 0.0, 0.0];
    assert_eq!(a.add_route(&first, &[], 1, false), 0, "{}", a.issues());
    let mid = a.w.net.edge_b[piece_at(&a, 1000.0) as usize];
    let second = [1.0, mid as f64, 0.0, 0.0, 0.0, 0.0, 0.0, 4000.0, 0.0, 0.0];
    assert_eq!(a.add_route(&second, &[], 1, false), 0, "{}", a.issues());
    a.set_station_one(&[2000.0, -10.0]);
    assert_eq!(a.add_station(1, mid, 2000.0, 0.0, 200, "Mid".into()), 0, "{}", a.issues());
    a.set_station_one(&[]);
    for x in [400.0, 3600.0] {
        assert_eq!(a.add_station(2, piece_at(&a, x), x, 0.0, 200, x.to_string()), 0, "{}", a.issues());
    }
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let (home, end) = a.w.net.home_of(mid).unwrap();
    let mut d = a.w.net.station_data(mid).unwrap();
    d.one = 0;
    d.at = a.w.net.anchor_laid(home, end, 0, false);
    assert_eq!(a.run(Op::Station { node: mid, data: Some(d) }), 0, "{}", a.issues());
    let stops = [station_near(&a, 400.0), mid, station_near(&a, 3600.0)];
    let l = line(&mut a, &stops);
    let plan = loop_plans(&a.w.net, &[mid]).into_iter().find(|p| p.edge == home).unwrap();
    let (splits, parts, _) = a.w.loop_splits(&plan);
    a.w.apply_rerouted(Op::Batch(splits), true).unwrap();
    let before = a.w.net.line_data(l).unwrap();
    let edges = a.w.loop_edges(&parts, &|_, _| true);
    // Stop at rekeying because routing the line afresh can hide a wrong-way entry.
    let undo_edges = a.w.sketch(Op::Batch(edges.clone()), false).unwrap();
    let nodes = [0, 1].map(|w| a.w.net.end_node(parts[0], w));
    let joins = a.w.store_joins_ops(&nodes, &[]);
    let undo_joins = a.w.sketch(Op::Batch(joins), false).unwrap();
    let rekey = a.w.rekey_edges(&parts, &parts);
    let undo_rekey = a.w.sketch(Op::Batch(rekey), false).unwrap();
    let route = |path: &[PathEntry]| path.iter().map(|&p| (path_edge(p), path_dir(p), path_part(p))).collect::<Vec<_>>();
    let check = |net: &Network| {
        assert!(passing_loop_end(net, parts[0]));
        let after = net.line_data(l).unwrap();
        for (old, new) in [(&before.path, &after.path), (&before.back.as_ref().unwrap().path, &after.back.unwrap().path)] {
            assert_eq!(route(old), route(new));
            let on_part: Vec<_> = new.iter().copied().filter(|&p| parts.contains(&path_edge(p))).collect();
            assert!(!on_part.is_empty());
            for p in on_part {
                assert!(net.track_of(p).is_some(), "{p:?}");
            }
        }
    };
    check(&a.w.net);
    for inv in [undo_rekey, undo_joins, undo_edges] {
        a.w.unsketch(inv);
    }
    a.w.apply_rerouted(Op::Batch(edges), true).unwrap();
    check(&a.w.net);
}

fn piece_at(a: &TrackApi, x: f64) -> u32 {
    let net = &a.w.net;
    (0..net.edge_count() as u32).filter(|&e| net.edge_ok(e)).min_by(|&p, &q| net.project(p, x, 0.0).1.total_cmp(&net.project(q, x, 0.0).1)).unwrap()
}

fn station_near(a: &TrackApi, x: f64) -> u32 {
    (0..a.w.net.node_count() as u32).find(|&n| a.w.net.platform_len(n) > 0 && (a.w.net.node_x[n as usize] - x).abs() < 1.0).unwrap()
}

/// An 8 km straight single track west to east, stations 200 m long at 1, 4 and 7 km; `one`: placed with one platform
/// (no loop laid). Constructed when `built`.
fn single_run(one: bool, built: bool) -> (TrackApi, [u32; 3]) {
    let mut a = TrackApi::new(-73.985, 40.758, true);
    a.set_cash(1e6);
    let ends = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 8000.0, 0.0, 0.0];
    assert_eq!(a.add_route(&ends, &[], 1, false), 0, "{}", a.issues());
    let mut st = [0; 3];
    for (i, x) in [1000.0, 4000.0, 7000.0].into_iter().enumerate() {
        let edge = piece_at(&a, x);
        let pt = [x, -10.0];
        a.set_station_one(if one { &pt } else { &[] });
        assert_eq!(a.add_station(2, edge, x, 0.0, 200, format!("S{i}")), 0, "{}", a.issues());
        st[i] = station_near(&a, x);
    }
    a.set_station_one(&[]);
    if built {
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
    }
    (a, st)
}

/// Stations `st` given both platforms on their one track, as a station on single track was saved before its loop was
/// track (the loop only drawn).
fn drawn_loops(a: &mut TrackApi, st: &[u32]) {
    for &m in st {
        let mut d = a.w.net.station_data(m).unwrap();
        let (e, mid) = a.w.net.anchor_of(m).unwrap();
        d.one = 0;
        d.at = a.w.net.anchor_at(e, mid, 0);
        assert_eq!(a.run(Op::Station { node: m, data: Some(d) }), 0, "{}", a.issues());
        assert!(wants_loop(&a.w.net, m));
    }
}

fn line(a: &mut TrackApi, stops: &[u32]) -> u32 {
    let id = a.new_line_id();
    assert_eq!(a.set_line_with_trains(id, stops, 4, 2, 0, 30.0, 180.0, 0, 0, "Line".into()), 0, "{}", a.issue_kinds());
    id
}

fn reload(a: &TrackApi) -> TrackApi {
    let mut b = TrackApi::new(-73.985, 40.758, true);
    assert!(b.load(&a.save()));
    b
}

fn singles(a: &TrackApi) -> Vec<u32> {
    let net = &a.w.net;
    (0..net.edge_count() as u32).filter(|&e| net.edge_ok(e) && net.edge_recs[e as usize].n() == 1).collect()
}

/// Each resource of `kind`: its users' (line, run, occupancy s).
fn users(a: &TrackApi, kind: ResKind) -> Vec<Vec<(u32, u8, f64)>> {
    let cap = &a.w.svc.cap;
    (0..cap.res.len()).filter(|&r| cap.res[r].kind == kind).map(|r| cap.users_of(r).iter().map(|u| (u.line, u.run, u.occ)).collect()).collect()
}

/// The station tool lays each station's loop: on two tracks along its platform and `RUN_OUT_M` past it, a platform on
/// each, single track between.
#[test]
fn the_station_tool_lays_the_loop() {
    let (a, st) = single_run(false, false);
    let net = &a.w.net;
    for m in st {
        let (e, mid) = net.anchor_of(m).expect("an anchor");
        let len = net.edge_len[e as usize];
        assert_eq!(net.edge_recs[e as usize].n(), 2, "two tracks");
        assert!((len - (200.0 + 2.0 * RUN_OUT_M)).abs() < 2.5, "platform and run-out: {len}");
        assert!((mid - len / 2.0).abs() < 2.5, "{mid} of {len}");
        let keys: Vec<u8> = net.station_data(m).unwrap().at.all().map(|p| p.place()).collect();
        assert!(keys.len() == 2 && keys[0] != keys[1], "a platform on each track: {keys:?}");
        assert!(!wants_loop(net, m));
    }
    assert_eq!(singles(&a).len(), 4, "single track between the loops");
}

/// On constructed track the loop's second track waits in the blueprint, the old one running both ways with both
/// platforms until Construct, which gives each track its platform.
#[test]
fn on_built_track_the_loop_waits_for_construct() {
    let mut a = TrackApi::new(-73.985, 40.758, true);
    a.set_cash(1e6);
    let ends = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 4000.0, 0.0, 0.0];
    assert_eq!(a.add_route(&ends, &[], 1, false), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert_eq!(a.add_station(2, piece_at(&a, 2000.0), 2000.0, 0.0, 200, "Mid".into()), 0, "{}", a.issues());
    let m = station_near(&a, 2000.0);
    let (e, _) = a.w.net.anchor_of(m).unwrap();
    let recs = a.w.net.edge_recs[e as usize].recs().to_vec();
    assert!(a.w.net.edge_built[e as usize] && recs.len() == 2 && recs.iter().filter(|r| r.planned).count() == 1, "{recs:?}");
    assert!(a.w.net.edge_recs[e as usize].holds(recs.iter().position(|r| !r.planned).unwrap()));
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let (e, _) = a.w.net.anchor_of(m).unwrap();
    assert!(!a.w.net.edge_recs[e as usize].any_planned());
    let keys: Vec<u8> = a.w.net.station_data(m).unwrap().at.all().map(|p| p.place()).collect();
    assert!(keys.len() == 2 && keys[0] != keys[1], "{keys:?}");
}

/// Undo takes the loop away with the station.
#[test]
fn undo_takes_the_loop_back() {
    let mut a = TrackApi::new(-73.985, 40.758, true);
    a.set_cash(1e6);
    let ends = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 4000.0, 0.0, 0.0];
    assert_eq!(a.add_route(&ends, &[], 1, false), 0, "{}", a.issues());
    let before = singles(&a);
    assert_eq!(a.add_station(2, piece_at(&a, 2000.0), 2000.0, 0.0, 200, "Mid".into()), 0, "{}", a.issues());
    assert_eq!(singles(&a).len(), 2);
    assert_eq!(a.undo(), 0, "{}", a.issues());
    assert_eq!(singles(&a), before);
    assert_eq!((0..a.w.net.edge_count() as u32).filter(|&e| a.w.net.edge_ok(e)).count(), 1);
}

/// A save whose stations on single track have their loops only drawn loads with the loops laid, free; a line over them
/// keeps its run lengths and each single-track section is held from station to station as before (05-sim 4, held
/// fixed), and its round trip loses only the wait its two runs had at the one shared platform track. The save written
/// then loads with nothing more to lay.
#[test]
fn a_saved_drawn_loop_is_laid_on_load_with_its_figures() {
    let (mut a, st) = single_run(true, true);
    drawn_loops(&mut a, &st);
    let l = line(&mut a, &st);
    let b = reload(&a);
    for m in st {
        assert!(!wants_loop(&b.w.net, m), "laid");
        let (e, _) = b.w.net.anchor_of(m).unwrap();
        assert!(b.w.net.edge_built[e as usize] && b.w.net.edge_recs[e as usize].n() == 2 && !b.w.net.edge_recs[e as usize].any_planned());
    }
    let (la, lb) = (&a.w.svc.lines[l as usize], &b.w.svc.lines[l as usize]);
    for r in 0..2 {
        assert!((la.runs[r].len - lb.runs[r].len).abs() < 0.01, "run {r} length {} {}", la.runs[r].len, lb.runs[r].len);
        assert_eq!(la.runs[r].stop_idx.len(), lb.runs[r].stop_idx.len());
    }
    // the one change: each way stops at its own platform track, so the two runs no longer wait for each other there
    let wait = |a: &TrackApi| {
        let cap = &a.w.svc.cap;
        (0..cap.res.len()).filter(|&r| cap.res[r].kind == ResKind::Platform && cap.res[r].node == st[1]).map(|r| cap.delay[r][0] * cap.users_of(r).len() as f64).sum::<f64>()
    };
    assert!(wait(&a) > 1.0 && wait(&b) < 0.01, "{} {}", wait(&a), wait(&b));
    assert!((la.round_trip[0] - lb.round_trip[0] - wait(&a)).abs() < 0.5, "round trip {} {}, the shared platform's wait {}", la.round_trip[0], lb.round_trip[0], wait(&a));
    let occ = |a: &TrackApi| {
        let mut v: Vec<f64> = users(a, ResKind::SingleTrack).iter().flatten().map(|u| (u.2 * 100.0).round() / 100.0).collect();
        v.sort_by(f64::total_cmp);
        v
    };
    assert_eq!(occ(&a), occ(&b), "single-track sections held as before");
    let c = reload(&b);
    assert_eq!(singles(&c), singles(&b), "nothing more to lay");
}

/// Two lines through a loop station: before, both ways shared one platform track; on the loop each way has its own.
#[test]
fn each_way_stops_at_its_own_platform() {
    let (mut a, st) = single_run(true, true);
    drawn_loops(&mut a, &st);
    line(&mut a, &st);
    line(&mut a, &st);
    let b = reload(&a);
    let at = |a: &TrackApi, n: u32| {
        let cap = &a.w.svc.cap;
        (0..cap.res.len()).filter(|&r| cap.res[r].kind == ResKind::Platform && cap.res[r].node == n).map(|r| cap.users_of(r).len()).collect::<Vec<_>>()
    };
    assert_eq!(at(&a, st[1]), vec![4], "one shared platform track");
    assert_eq!(at(&b, st[1]), vec![2, 2], "a platform track each way");
}

/// A terminal at a loop station turns trains on both its platform tracks: 30 an hour where its drawn loop turned 15.
#[test]
fn a_terminal_on_a_loop_turns_on_both_tracks() {
    let (mut a, st) = single_run(true, true);
    drawn_loops(&mut a, &st);
    let mut d = a.w.net.station_data(st[2]).unwrap();
    d.upgrades |= upgrades::TERMINAL;
    assert_eq!(a.run(Op::Station { node: st[2], data: Some(d) }), 0, "{}", a.issues());
    line(&mut a, &st);
    assert_eq!(crate::track::capacity::turn_places(&a.w.net, st[2], false), 1);
    let b = reload(&a);
    assert_eq!(crate::track::capacity::turn_places(&b.w.net, st[2], false), 2);
}

/// Double track rebuilt single keeps each two-way station on its loop (as passing tracks keep theirs, T-3339); a
/// one-track station goes single with the rest.
#[test]
fn double_rebuilt_single_keeps_the_loops() {
    let mut a = TrackApi::new(-73.985, 40.758, true);
    a.set_cash(1e6);
    let ends = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 8000.0, 0.0, 0.0];
    assert_eq!(a.add_route(&ends, &[], 2, false), 0, "{}", a.issues());
    assert_eq!(a.add_station(2, piece_at(&a, 2000.0), 2000.0, 0.0, 200, "Two".into()), 0, "{}", a.issues());
    a.set_station_one(&[6000.0, -10.0]);
    assert_eq!(a.add_station(2, piece_at(&a, 6000.0), 6000.0, 0.0, 200, "One".into()), 0, "{}", a.issues());
    a.set_station_one(&[]);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let (two, one) = (station_near(&a, 2000.0), station_near(&a, 6000.0));
    let edges: Vec<u32> = (0..a.w.net.edge_count() as u32).filter(|&e| a.w.net.edge_ok(e)).collect();
    assert_eq!(a.rebuild_pieces(&edges, &[], 99.0, 0, 1), 0, "{}", a.issue_kinds());
    let net = &a.w.net;
    let (e, _) = net.anchor_of(two).unwrap();
    assert_eq!(net.edge_recs[e as usize].n(), 2, "the two-way station keeps its loop");
    assert!((net.edge_len[e as usize] - (200.0 + 2.0 * RUN_OUT_M)).abs() < 2.5, "{}", net.edge_len[e as usize]);
    assert_eq!(net.node_tracks(one), 1, "the one-track station goes single");
}

/// A new station on single track: Side platforms costs the single-track station plus the loop's second track (240 m for a
/// 200 m platform), Single platform the single-track station alone (Anita 2026-11-30; notes/T-3971.md, the price).
#[test]
fn a_new_station_on_single_track_is_priced_as_one_track_plus_the_loop() {
    use crate::track::cost::station_cost;
    let mut a = TrackApi::new(-73.985, 40.758, true);
    a.set_cash(1e6);
    let ends = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 8000.0, 0.0, 0.0];
    assert_eq!(a.add_route(&ends, &[], 1, false), 0, "{}", a.issues());
    let e = piece_at(&a, 4000.0);
    let one = station_cost(crate::track::lv::Lv::GROUND, 200, 1, false);
    a.set_station_one(&[4000.0, -10.0]);
    assert_eq!(a.preview_station(2, e, 4000.0, 0.0, 200), 0, "{}", a.issues());
    assert!((a.station_cost() - one).abs() < 1e-9, "Single platform: {}", a.station_cost());
    a.set_station_one(&[]);
    assert_eq!(a.preview_station(2, e, 4000.0, 0.0, 200), 0, "{}", a.issues());
    let side = a.station_cost();
    assert!((side - one - 3.6).abs() < 0.05, "Side platforms: the station {one} and 3.6 of track, not {side}");
    assert_eq!(a.add_station(2, e, 4000.0, 0.0, 200, "S".into()), 0, "{}", a.issues());
    let n = station_near(&a, 4000.0);
    assert!(wants_loop_laid(&a, n));
    assert!((a.w.net.station_build_price(n) - one).abs() < 1e-9, "the station on its loop is priced as one track");
}

fn wants_loop_laid(a: &TrackApi, n: u32) -> bool {
    crate::track::loops::on_loop(&a.w.net, n, false) && a.w.net.node_tracks(n) == 2
}

#[test]
fn t6792_last_single_reprices_the_built_stations_and_starts_the_line() {
    let (mut a, stops) = single_run(false, false);
    let single = piece_at(&a, 2500.0);
    let others: Vec<_> = a.w.net.blueprint_edges().into_iter().filter(|&e| e != single).collect();
    assert_eq!(a.construct(&others, &stops), 0, "{}", a.issues());
    let id = line(&mut a, &stops);
    let costs = a.line_costs(id);
    let piece = a.piece_construct_cost(single);
    let cash = a.cash();
    assert_eq!(a.construct_line(id), 0, "{}", a.issues());
    let paid = cash - a.cash();
    assert!(costs[1] > 0.0 && (costs.iter().sum::<f64>() - paid).abs() < 1e-8, "{costs:?}, paid {paid}");
    assert!((piece - paid).abs() < 1e-8, "piece {piece}, paid {paid}");
}

#[test]
fn t6788_construct_all_after_one_piece() {
    // The double only becomes a passing loop once it meets a built single.
    for first in [4000.0, 2500.0] {
        let (mut a, [_, mid, _]) = single_run(false, false);
        let piece = piece_at(&a, first);
        assert_eq!(a.construct(&[piece], &[mid]), 0, "{}", a.issues());
        let station = |a: &TrackApi| a.w.net.node_cost_parts(mid as usize).1[0];
        let before = station(&a);
        let rows = a.blueprint_cost_items();
        let quote: f64 = rows.chunks_exact(7).map(|r| r[6]).sum();
        let cash = a.cash();
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        let paid = cash - a.cash();
        assert!((quote - paid).abs() < 1e-8, "first at {first}: quoted {quote}, paid {paid}, rows {rows:?}");
        if first == 4000.0 {
            assert!(rows.chunks_exact(7).any(|r| r[0] == 8.0 && r[6] < 0.0), "{rows:?}");
        }
        let change = rows.chunks_exact(7).filter(|r| r[0] == 8.0).map(|r| r[6]).sum::<f64>();
        assert!((change - (station(&a) - before)).abs() < 1e-8, "{rows:?}");
        assert!(!rows.chunks_exact(7).any(|r| r[0] == 18.0), "{rows:?}");
    }
}

#[test]
fn t6788_construct_all_never_refunds_the_excess_station_credit() {
    let (mut a, [west, mid, east]) = single_run(false, false);
    let double = piece_at(&a, 1000.0);
    let single = piece_at(&a, 500.0);
    assert_eq!(a.construct(&[double], &[west]), 0, "{}", a.issues());
    let off: Vec<_> = a.w.net.blueprint_edges().into_iter().filter(|&e| e != single).collect();
    assert_eq!(a.set_blueprint_off(&off, &[mid, east], true), 0, "{}", a.issues());
    let rows = a.blueprint_cost_items();
    assert!(rows.chunks_exact(7).any(|r| r[0] == 0.0 && r[6] > 0.0), "{rows:?}");
    assert!(rows.chunks_exact(7).map(|r| r[6]).sum::<f64>().abs() < 1e-8, "{rows:?}");
    let cash = a.cash();
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert_eq!(a.cash(), cash);
}

/// The Build tab's breakdown (by kind and by stretch) quotes what Construct charges: a loop station as one track.
#[test]
fn the_breakdowns_price_a_loop_station_as_charged() {
    use crate::track::cost::station_cost;
    let (mut a, _) = single_run(false, false);
    let total = a.blueprint_cost();
    let items: f64 = a.blueprint_cost_items().chunks(7).map(|r| r[6]).sum();
    let pieces: f64 = a.blueprint_piece_costs().chunks(5).filter(|r| r[4] == 1.0).map(|r| r[3]).sum();
    assert!((items - total).abs() < 1e-6, "by kind {items}, the blueprint {total}");
    assert!((pieces - total).abs() < 1e-6, "by stretch {pieces}, the blueprint {total}");
    let rows = a.blueprint_cost_items();
    let station_rows: Vec<&[f64]> = rows.chunks(7).filter(|r| r[0] == 1.0).collect();
    assert!(station_rows.iter().all(|r| r[2] == 1.0 && (r[6] - station_cost(crate::track::lv::Lv::GROUND, 200, 1, false) * r[5]).abs() < 1e-6), "{station_rows:?}");
}

/// A short piece of double track that is not beside single track at all is plain double track, priced as on master.
#[test]
fn double_track_with_no_single_track_beside_it_is_no_loop() {
    use crate::track::cost::station_cost;
    use crate::track::loops::on_loop;
    let mut a = TrackApi::new(-73.985, 40.758, true);
    a.set_cash(1e6);
    let ends = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 250.0, 0.0, 0.0];
    assert_eq!(a.add_route(&ends, &[], 2, false), 0, "{}", a.issues());
    assert_eq!(a.add_station(2, piece_at(&a, 125.0), 125.0, 0.0, 200, "D".into()), 0, "{}", a.issues());
    let n = station_near(&a, 125.0);
    assert!(!on_loop(&a.w.net, n, false) && !on_loop(&a.w.net, n, true));
    assert!((a.w.net.station_build_price(n) - station_cost(crate::track::lv::Lv::GROUND, 200, 2, false)).abs() < 1e-9, "{}", a.w.net.station_build_price(n));
}

/// A neighbour's track count moves a loop station's price, and the kept totals follow it (`costs` is what
/// `total_and_built_cost` says): a track planned on the single piece beside the loop is no double track built yet.
#[test]
fn a_neighbour_given_a_second_track_moves_the_station_price_in_the_kept_totals() {
    let (mut a, st) = single_run(false, true);
    let before = a.costs();
    assert_eq!(before, { let (t, b) = a.w.net.total_and_built_cost(); vec![t, b] });
    let (e, _) = a.w.net.anchor_of(st[1]).unwrap();
    let nb = (0..2u32).map(|w| a.w.net.end_node(e, w)).flat_map(|k| a.w.net.node_ports[k as usize].ends().iter().map(|&c| c >> 1).collect::<Vec<_>>()).find(|&x| x != e).unwrap();
    assert_eq!(a.w.net.edge_recs[nb as usize].n(), 1);
    assert_eq!(a.add_track(&[nb], 0), 0, "{}", a.issue_kinds());
    let kept = a.costs();
    let (t, b) = a.w.net.total_and_built_cost();
    assert!((kept[0] - t).abs() < 1e-6 && (kept[1] - b).abs() < 1e-6, "kept {kept:?}, net {t} {b}");
    assert!((b - before[1]).abs() < 1e-6 + 0.0, "the loop station stays priced as built: built {b}, before {}", before[1]);
    assert!(t > before[0] + 22.0, "the station is on two tracks beside it in the blueprint: {t}, before {}", before[0]);
}

/// Going back to platforms on both tracks on a loop costs nothing, and is quoted so.
#[test]
fn a_loop_station_switched_back_to_both_platforms_is_free() {
    let (mut a, st) = single_run(false, true);
    assert_eq!(a.set_station_tracks(st[1], true), 0, "{}", a.issue_kinds());
    assert!(a.w.net.one_track(st[1]));
    assert!(a.station_tracks_cost(st[1]).abs() < 1e-9, "quoted {}", a.station_tracks_cost(st[1]));
    let cash = a.cash();
    assert_eq!(a.set_station_tracks(st[1], false), 0, "{}", a.issue_kinds());
    assert!((cash - a.cash()).abs() < 1e-9);
}

/// A loop station pays a one-track station's upkeep, as a drawn loop did, and a loop laid on load changes none.
#[test]
fn a_loop_station_keeps_the_upkeep_of_a_single_track_station() {
    let (mut a, st) = single_run(false, true);
    let up = |a: &TrackApi, n: u32| a.w.net.one_platform(n);
    assert!(up(&a, st[1]));
    a.set_station_tracks(st[1], true);
    assert!(up(&a, st[1]));
    let (mut c, st) = single_run(true, true);
    drawn_loops(&mut c, &st);
    let d = reload(&c);
    assert!(d.w.net.one_platform(st[1]) && c.w.net.one_platform(st[1]));
}

/// A platform made shorter on its loop leaves the station on it, priced and upkept as it was.
#[test]
fn a_shorter_platform_leaves_the_station_on_its_loop() {
    let (mut a, st) = single_run(false, true);
    let (cost, cash) = (a.built_cost(), a.cash());
    assert_eq!(a.set_station_props(st[1], 120, "S1".into()), 0, "{}", a.issue_kinds());
    assert!(crate::track::loops::on_loop(&a.w.net, st[1], false) && a.w.net.one_platform(st[1]));
    assert!(a.built_cost() <= cost + 1e-9 && a.cash() >= cash - 1e-9, "no charge for a shorter platform: cost {} cash {}", a.built_cost() - cost, cash - a.cash());
}

/// A blueprint station on built track is laid its loop on load in the blueprint, to be paid with the station.
#[test]
fn a_blueprint_station_on_built_track_gets_a_loop_in_the_blueprint_on_load() {
    let mut a = TrackApi::new(-73.985, 40.758, true);
    a.set_cash(1e6);
    let ends = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 4000.0, 0.0, 0.0];
    assert_eq!(a.add_route(&ends, &[], 1, false), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    a.set_station_one(&[2000.0, -10.0]);
    assert_eq!(a.add_station(2, piece_at(&a, 2000.0), 2000.0, 0.0, 200, "Mid".into()), 0, "{}", a.issues());
    let m = station_near(&a, 2000.0);
    drawn_loops(&mut a, &[m]);
    assert!(!a.w.net.station_built(m));
    let b = reload(&a);
    let m = station_near(&b, 2000.0);
    let (e, _) = b.w.net.anchor_of(m).unwrap();
    assert!(b.w.net.edge_recs[e as usize].n() == 2 && b.w.net.edge_recs[e as usize].any_planned(), "{:?}", b.w.net.edge_recs[e as usize].recs());
}

/// T-4977: a platform lengthened past its loop extends the loop's double track into the adjacent single pieces in the
/// same edit (keeping `RUN_OUT_M` past each end), charges for both platform and extra track as `platform_cost` quotes,
/// keeps running lines intact, stays on its loop, and survives a save/reload round-trip.
#[test]
fn a_platform_lengthened_past_its_loop_extends_the_loop() {
    let (mut a, st) = single_run(false, true);
    let l = line(&mut a, &st);
    assert!(a.w.net.check_line(l).is_ok());
    for target in [220u16, 300, 400] {
        let quote = a.platform_cost(&[st[1]], target);
        let cash = a.cash();
        assert_eq!(a.set_station_props(st[1], target, "S1".into()), 0, "{target}: {}", a.issue_kinds());
        let paid = cash - a.cash();
        assert!((paid - quote).abs() < 1e-6, "{target}: paid {paid} != quote {quote}");
        assert_eq!(a.w.net.platform_len(st[1]), target);
        let (e, mid) = a.w.net.anchor_of(st[1]).expect("still an anchor");
        let len = a.w.net.edge_len[e as usize];
        assert_eq!(a.w.net.edge_recs[e as usize].n(), 2);
        assert!((len - (target as f64 + 2.0 * RUN_OUT_M)).abs() < 2.5, "{target}: loop len {len}");
        assert!((mid - len / 2.0).abs() < 2.5, "{target}: mid {mid} of {len}");
        assert!(crate::track::loops::on_loop(&a.w.net, st[1], true) && a.w.net.one_platform(st[1]));
        assert!(a.w.net.check_line(l).is_ok(), "{target}: line broken: {:?}", a.w.net.check_line(l));
        kept_agrees(&mut a, "after loop extension");
    }
    let b = reload(&a);
    let s1 = station_near(&b, 4000.0);
    assert_eq!(b.w.net.platform_len(s1), 400);
    let (e, _) = b.w.net.anchor_of(s1).unwrap();
    assert!((b.w.net.edge_len[e as usize] - (400.0 + 2.0 * RUN_OUT_M)).abs() < 2.5);
    assert!(crate::track::loops::on_loop(&b.w.net, s1, true) && b.w.net.one_platform(s1));
    assert!(b.w.net.check_line(l).is_ok());
}

/// `costs()` (the kept totals) is `total_and_built_cost`.
fn kept_agrees(a: &mut TrackApi, what: &str) {
    let kept = a.costs();
    let (t, b) = a.w.net.total_and_built_cost();
    assert!((kept[0] - t).abs() < 1e-6 && (kept[1] - b).abs() < 1e-6, "{what}: kept {kept:?}, net {t} {b}");
}

/// A constructed station on a short piece of double track, constructed, with nothing beside it.
fn double_stub() -> (TrackApi, u32, u32) {
    let mut a = TrackApi::new(-73.985, 40.758, true);
    a.set_cash(1e6);
    let ends = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 250.0, 0.0, 0.0];
    assert_eq!(a.add_route(&ends, &[], 2, false), 0, "{}", a.issues());
    assert_eq!(a.add_station(2, piece_at(&a, 125.0), 125.0, 0.0, 200, "D".into()), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let n = station_near(&a, 125.0);
    let (e, _) = a.w.net.anchor_of(n).unwrap();
    let tip = (0..2u32).map(|w| a.w.net.end_node(e, w)).max_by(|&p, &q| a.w.net.node_x[p as usize].total_cmp(&a.w.net.node_x[q as usize])).unwrap();
    (a, n, tip)
}

/// Blueprint track drawn from a constructed station's piece moves nothing built until Construct: a double extension of
/// plain double track leaves it plain double track (its quote and built cost as before), and so does a single one, which
/// would make it a loop once built.
#[test]
fn blueprint_track_beside_a_built_station_moves_nothing_built() {
    use crate::track::loops::on_loop;
    for tracks in [2u8, 1] {
        let (mut a, n, tip) = double_stub();
        let (t0, b0) = a.w.net.total_and_built_cost();
        assert!(a.w.net.one_platform(n) == false);
        let ext = [1.0, tip as f64, 0.0, 0.0, 0.0, 0.0, 0.0, 3000.0, 0.0, 0.0];
        assert_eq!(a.add_route(&ext, &[], tracks, false), 0, "{}", a.issues());
        let (t1, b1) = a.w.net.total_and_built_cost();
        assert!((b1 - b0).abs() < 1e-9, "{tracks} tracks: built {b0} -> {b1}");
        assert!(!on_loop(&a.w.net, n, true), "built, it is plain double track");
        assert!(!a.w.net.one_platform(n), "upkeep is a double-track station's until Construct");
        if tracks == 2 {
            assert!(!on_loop(&a.w.net, n, false));
            assert!(t1 > t0);
        } else {
            assert!(on_loop(&a.w.net, n, false), "in the blueprint it is a loop");
        }
        kept_agrees(&mut a, "after the extension");
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        kept_agrees(&mut a, "constructed");
    }
}

/// Blueprint double track drawn from a constructed loop's end leaves the loop station as built: its built cost and upkeep.
#[test]
fn a_blueprint_branch_at_a_built_loop_moves_nothing_built() {
    let (mut a, st) = single_run(false, true);
    let (e, _) = a.w.net.anchor_of(st[1]).unwrap();
    let k = a.w.net.end_node(e, 1);
    let (_, b0) = a.w.net.total_and_built_cost();
    let ext = [1.0, k as f64, 0.0, 0.0, 0.0, 0.0, 0.0, a.w.net.node_x[k as usize], 900.0, 0.0];
    assert_eq!(a.add_route(&ext, &[], 2, false), 0, "{}", a.issues());
    let (_, b1) = a.w.net.total_and_built_cost();
    assert!((b1 - b0).abs() < 1e-9, "built {b0} -> {b1}");
    assert!(a.w.net.one_platform(st[1]), "its upkeep is the loop's still");
    kept_agrees(&mut a, "after the branch");
}

/// A station removed from a loop piece two stations shared (so one is left on a piece past its own length) moves the
/// other's kept price, with no edge edited.
#[test]
fn a_station_removed_beside_another_moves_its_kept_price() {
    let mut a = TrackApi::new(-73.985, 40.758, true);
    a.set_cash(1e6);
    let ends = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 4000.0, 0.0, 0.0];
    assert_eq!(a.add_route(&ends, &[], 1, false), 0, "{}", a.issues());
    for x in [2000.0, 2245.0] {
        assert_eq!(a.add_station(2, piece_at(&a, x), x, 0.0, 200, "S".into()), 0, "{}", a.issues());
    }
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let (s1, s2) = (station_near(&a, 2000.0), station_near(&a, 2245.0));
    kept_agrees(&mut a, "two stations");
    assert_eq!(a.remove_station(s2), 0, "{}", a.issue_kinds());
    kept_agrees(&mut a, "one removed");
    assert_eq!(a.w.net.one_platform(s1), crate::track::loops::on_loop(&a.w.net, s1, true) || a.w.net.node_tracks(s1) == 1);
}

/// Blueprint track drawn from the end node of a built station on its own loop leaves it on its loop as built: its built
/// cost and upkeep are the loop's until Construct.
#[test]
fn blueprint_track_at_a_built_end_station_moves_nothing_built() {
    use crate::track::loops::on_loop;
    for tracks in [2u8, 1] {
        let mut a = TrackApi::new(-73.985, 40.758, true);
        a.set_cash(1e6);
        let ends = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 3000.0, 0.0, 0.0];
        assert_eq!(a.add_route(&ends, &[], 1, false), 0, "{}", a.issues());
        let end = (0..a.w.net.node_count() as u32).find(|&n| a.w.net.node_ok(n) && a.w.net.node_x[n as usize] == 0.0).unwrap();
        a.set_station_one(&[0.0, 0.0]);
        assert_eq!(a.add_station(1, end, 0.0, 0.0, 200, "End".into()), 0, "{}", a.issues());
        a.set_station_one(&[]);
        assert_eq!(a.set_station_tracks(end, false), 0, "{}", a.issue_kinds());
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        assert!(on_loop(&a.w.net, end, true) && a.w.net.one_platform(end), "built, on its loop");
        let (_, b0) = a.w.net.total_and_built_cost();
        // (drawn raw: the route tool would lay a built lead under the station's platform first)
        let (m, c) = (a.w.net.alloc_node(), a.w.net.alloc_edge());
        let d = a.w.net.edge_data(piece_at(&a, 1500.0)).unwrap();
        let ops = vec![
            Op::Node { id: m, data: Some(crate::track::net::NodeData { x: -500.0, y: 0.0, level: crate::track::lv::Lv::GROUND, flying: false }) },
            lay_piece(&a.w.net, c, EdgeData { a: end, b: m, tracks: Tracks::new(tracks), pis: vec![], built: false, ..d }),
        ];
        assert_eq!(a.run(Op::Batch(ops)), 0, "{tracks}: {}", a.issues());
        assert!(!a.w.net.edge_built[c as usize] && a.w.net.node_ports[end as usize].n == 2);
        let (_, b1) = a.w.net.total_and_built_cost();
        assert!((b1 - b0).abs() < 1e-9, "{tracks} tracks: built {b0} -> {b1}");
        assert!(on_loop(&a.w.net, end, true) && a.w.net.one_platform(end), "{tracks}: still its built loop's upkeep");
        kept_agrees(&mut a, "blueprint at the station");
    }
}

/// A station placed in the blueprint on a built double piece longer than one station's own room (plain double track as
/// built) leaves the built station there as it was: the blueprint one adds no room until Construct.
#[test]
fn a_blueprint_station_on_a_built_long_piece_moves_nothing_built() {
    use crate::track::loops::on_loop;
    let mut a = TrackApi::new(-73.985, 40.758, true);
    a.set_cash(1e6);
    assert_eq!(a.add_route(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 600.0, 0.0, 0.0], &[], 2, false), 0, "{}", a.issues());
    let at = |a: &TrackApi, x: f64| (0..a.w.net.node_count() as u32).find(|&n| a.w.net.node_ok(n) && a.w.net.node_x[n as usize] == x).unwrap();
    let (n0, n1) = (at(&a, 0.0), at(&a, 600.0));
    assert_eq!(a.add_route(&[1.0, n1 as f64, 0.0, 0.0, 0.0, 0.0, 0.0, 3000.0, 0.0, 0.0], &[], 1, false), 0, "{}", a.issues());
    assert_eq!(a.add_route(&[1.0, n0 as f64, 0.0, 0.0, 0.0, 0.0, 0.0, -3000.0, 0.0, 0.0], &[], 1, false), 0, "{}", a.issues());
    assert_eq!(a.add_station(2, piece_at(&a, 250.0), 250.0, 0.0, 200, "S1".into()), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let s1 = station_near(&a, 250.0);
    assert!(!on_loop(&a.w.net, s1, true) && !a.w.net.one_platform(s1), "alone on its long piece it is plain double track");
    let (_, b0) = a.w.net.total_and_built_cost();
    assert_eq!(a.add_station(2, piece_at(&a, 520.0), 520.0, 0.0, 100, "S2".into()), 0, "{}", a.issues());
    let s2 = station_near(&a, 520.0);
    let (e1, _) = a.w.net.anchor_of(s1).unwrap();
    assert!(a.w.net.stops_cut_on(e1).count() == 2 && !a.w.net.station_built(s2), "the new station is on the piece, in the blueprint");
    let (_, b1) = a.w.net.total_and_built_cost();
    assert!((b1 - b0).abs() < 1e-9, "built {b0} -> {b1}");
    assert!(!on_loop(&a.w.net, s1, true) && !a.w.net.one_platform(s1));
    kept_agrees(&mut a, "a blueprint station beside it");
}

/// Helper: assert that every end node of loop piece `e` (where `ports.n >= 2`) has explicit non-zero track end ids
/// on every track meeting there and `node_conns` pairing the single track's end with both loop tracks' ends.
fn assert_loop_ends_linked(net: &crate::track::net::Network, e: u32) {
    assert_eq!(net.edge_recs[e as usize].n(), 2, "loop piece {e} has 2 tracks");
    for w in 0..2u32 {
        let k = net.end_node(e, w);
        let p = &net.node_ports[k as usize];
        if p.n < 2 {
            continue;
        }
        let ends = net.node_ends(k);
        assert!(ends.iter().all(|x| x.at.id != 0), "node {k} has unlinked ends: {ends:?}");
        let loop_ids: Vec<u32> = ends.iter().filter(|x| x.edge == e).map(|x| x.at.id).collect();
        let other_ids: Vec<u32> = ends.iter().filter(|x| x.edge != e).map(|x| x.at.id).collect();
        assert_eq!(loop_ids.len(), 2, "node {k}: {loop_ids:?}");
        assert_eq!(other_ids.len(), 1, "node {k}: {other_ids:?}");
        let s = other_ids[0];
        let mut expected = vec![(s.min(loop_ids[0]), s.max(loop_ids[0])), (s.min(loop_ids[1]), s.max(loop_ids[1]))];
        expected.sort_unstable();
        assert_eq!(net.conns_at(k), expected.as_slice(), "node {k} pairs");
    }
}

/// T-4932: placing a station on single track (blueprint or constructed), constructing it, and saving/reloading
/// joins both loop ends with explicit track end ids and `node_conns` pairs.
#[test]
fn t4932_station_loop_ends_have_saved_links_and_round_trip() {
    for built in [false, true] {
        let (mut a, st) = single_run(false, built);
        for m in st {
            let (e, _) = a.w.net.anchor_of(m).unwrap();
            assert_loop_ends_linked(&a.w.net, e);
        }
        if !built {
            assert_eq!(a.construct_all(), 0, "{}", a.issues());
            for m in st {
                let (e, _) = a.w.net.anchor_of(m).unwrap();
                assert_loop_ends_linked(&a.w.net, e);
            }
        }
        let l = line(&mut a, &st);
        let rt_before = a.w.svc.lines[l as usize].round_trip[0];
        let b = reload(&a);
        for m in st {
            let (e, _) = b.w.net.anchor_of(m).unwrap();
            assert_loop_ends_linked(&b.w.net, e);
        }
        assert!((b.w.svc.lines[l as usize].round_trip[0] - rt_before).abs() < 1e-6);
    }
}

/// T-4932: loading an old save with drawn loops, or an old save with real loops whose end ids/pairs were Auto,
/// links every loop end with explicit saved pairs; a second save/reload keeps them unchanged.
#[test]
fn t4932_old_drawn_and_auto_loops_get_saved_links_on_load() {
    // 1. Drawn loops laid on load
    let (mut a, st) = single_run(true, true);
    drawn_loops(&mut a, &st);
    let l = line(&mut a, &st);
    let b = reload(&a);
    for m in st {
        let (e, _) = b.w.net.anchor_of(m).unwrap();
        assert_loop_ends_linked(&b.w.net, e);
    }
    let rt = b.w.svc.lines[l as usize].round_trip[0];

    // 2. Real loops saved with Auto joins (pre-T-4932 save): clear end ids and node_conns, then reload
    let mut c = b;
    let mut clear_ops = vec![];
    for e in 0..c.w.net.edge_count() as u32 {
        if let Some(mut d) = c.w.net.edge_data(e) {
            if d.tracks.max_end() != 0 {
                for r in d.tracks.recs_mut() {
                    r.end = [0; 2];
                }
                clear_ops.push(from_old_save(e, d));
            }
        }
    }
    for n in 0..c.w.net.node_count() as u32 {
        if !c.w.net.conns_at(n).is_empty() {
            clear_ops.push(Op::Conns { node: n, conns: vec![] });
        }
    }
    assert_eq!(c.run(Op::Batch(clear_ops)), 0, "{}", c.issues());
    let d = reload(&c);
    for m in st {
        let (e, _) = d.w.net.anchor_of(m).unwrap();
        assert_loop_ends_linked(&d.w.net, e);
    }
    assert!((d.w.svc.lines[l as usize].round_trip[0] - rt).abs() < 1e-6, "figures unchanged");
    // second reload is idempotent
    let saved = d.save();
    let e_api = reload(&d);
    assert_eq!(e_api.save(), saved, "second reload changes nothing");
}

/// T-4932: double track rebuilt single keeps a two-way station's loop with explicit saved links at its cut ends,
/// and rebuilding an adjacent single track back to double pairs slot-to-slot.
#[test]
fn t4932_rebuild_double_to_single_links_loop_ends_and_back_to_double_pairs_slots() {
    let mut a = TrackApi::new(-73.985, 40.758, true);
    a.set_cash(1e6);
    let ends = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 8000.0, 0.0, 0.0];
    assert_eq!(a.add_route(&ends, &[], 2, false), 0, "{}", a.issues());
    assert_eq!(a.add_station(2, piece_at(&a, 4000.0), 4000.0, 0.0, 200, "Mid".into()), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let mid = station_near(&a, 4000.0);
    let edges: Vec<u32> = (0..a.w.net.edge_count() as u32).filter(|&e| a.w.net.edge_ok(e)).collect();
    assert_eq!(a.rebuild_pieces(&edges, &[], 99.0, 0, 1), 0, "{}", a.issue_kinds());
    let (loop_e, _) = a.w.net.anchor_of(mid).unwrap();
    assert_loop_ends_linked(&a.w.net, loop_e);

    // Round-trip save/load preserves the rebuild loop's saved links
    let b = reload(&a);
    let (loop_b, _) = b.w.net.anchor_of(mid).unwrap();
    assert_loop_ends_linked(&b.w.net, loop_b);

    // Rebuilding one adjacent single piece back to double pairs slot-to-slot (2 pairs, not 4)
    let k = a.w.net.end_node(loop_e, 1);
    let nb = a.w.net.node_ports[k as usize].ends().iter().map(|&c| c >> 1).find(|&x| x != loop_e).unwrap();
    assert_eq!(a.rebuild_pieces(&[nb], &[], 99.0, 0, 2), 0, "{}", a.issue_kinds());
    assert_eq!(a.w.net.conns_at(k).len(), 2, "slot-to-slot pairs at {k}: {:?}", a.w.net.conns_at(k));
    assert!(a.w.net.joint_slot(loop_e, 1, nb, 0, 0).is_some() && a.w.net.joint_slot(loop_e, 1, nb, 0, 1).is_some());
}

/// T-4932: a node station at a converted joint where both sides get a loop (same or opposite piece orientation)
/// pairs straight-through only (2 pairs, no diagonals), and a line runs cleanly both ways.
#[test]
fn t4932_node_station_both_sides_loop_pairs_straight_through_only() {
    for opposite in [false, true] {
        let mut a = TrackApi::new(-73.985, 40.758, true);
        a.set_cash(1e6);
        // First stretch from x=0 to x=2000 (or x=2000 to x=0 so both pieces start at the middle node)
        let first = if opposite {
            [0.0, 0.0, 2000.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        } else {
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2000.0, 0.0, 0.0]
        };
        assert_eq!(a.add_route(&first, &[], 1, false), 0, "{}", a.issues());
        let mid = (0..a.w.net.node_count() as u32).find(|&n| a.w.net.node_ok(n) && (a.w.net.node_x[n as usize] - 2000.0).abs() < 1.0).unwrap();
        let second = [1.0, mid as f64, 0.0, 0.0, 0.0, 0.0, 0.0, 4000.0, 0.0, 0.0];
        assert_eq!(a.add_route(&second, &[], 1, false), 0, "{}", a.issues());
        // T-6551: `mid` already stores its explicit end ids and 1 pair on lay.
        let mut next = a.w.net.next_end;
        assert!(a.w.net.convert_node(mid, &mut next).is_none());
        assert_eq!(a.w.net.conns_at(mid).len(), 1, "converted joint before station");
        assert_eq!(a.add_station(1, mid, 2000.0, 0.0, 200, "Mid".into()), 0, "opposite={opposite}: {}", a.issues());
        assert!(a.w.net.anchor_of(mid).is_none(), "station stands on the node itself");
        assert_eq!(a.add_station(2, piece_at(&a, 400.0), 400.0, 0.0, 200, "W".into()), 0, "{}", a.issues());
        assert_eq!(a.add_station(2, piece_at(&a, 3600.0), 3600.0, 0.0, 200, "E".into()), 0, "{}", a.issues());
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        // Both sides of `mid` are doubled; `mid` must have exactly 2 straight-through pairs (never 4 with diagonals)
        assert_eq!(a.w.net.conns_at(mid).len(), 2, "opposite={opposite}: {:?}", a.w.net.conns_at(mid));
        let st = [station_near(&a, 400.0), mid, station_near(&a, 3600.0)];
        let l = line(&mut a, &st);
        assert!(a.w.svc.lines[l as usize].running && !a.w.net.line_broken[l as usize], "opposite={opposite}: line broken");
    }
}

/// T-4932: `passing_cuts` reserves the end ids it hands out so `next_end` advances past them and no id collides.
#[test]
fn t4932_passing_cuts_reserves_end_ids() {
    let mut a = TrackApi::new(-73.985, 40.758, true);
    a.set_cash(1e6);
    let ends = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 8000.0, 0.0, 0.0];
    assert_eq!(a.add_route(&ends, &[], 2, false), 0, "{}", a.issues());
    assert_eq!(a.add_station(2, piece_at(&a, 4000.0), 4000.0, 0.0, 200, "Mid".into()), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let edges: Vec<u32> = (0..a.w.net.edge_count() as u32).filter(|&e| a.w.net.edge_ok(e)).collect();
    let before = a.w.net.next_end;
    let q = a.rebuild_quote(&edges, &[], 99.0, 0, 1);
    assert!(q[0].abs() < 1e-9, "double-to-single rebuild is free: {q:?}");
    assert!(a.w.net.next_end > before, "passing_cuts reserved its end ids: before={before} after={}", a.w.net.next_end);
    assert_eq!(a.rebuild_pieces(&edges, &[], 99.0, 0, 1), 0, "{}", a.issue_kinds());
    let mut seen = std::collections::HashSet::new();
    for e in 0..a.w.net.edge_count() as u32 {
        if !a.w.net.edge_ok(e) {
            continue;
        }
        for r in a.w.net.edge_recs[e as usize].recs() {
            for &id in &r.end {
                if id != 0 {
                    assert!(seen.insert(id), "duplicate TrackRec::end id {id} on edge {e}");
                }
            }
        }
    }
}

/// T-4977: lengthening a blueprint loop station extends the blueprint loop in one undoable edit; undo restores both
/// platform and loop length.
#[test]
fn blueprint_loop_lengthen_undoes_whole() {
    let (mut a, st) = single_run(false, false);
    let (e0, _) = a.w.net.anchor_of(st[1]).unwrap();
    let len0 = a.w.net.edge_len[e0 as usize];
    assert_eq!(a.set_station_props(st[1], 340, "S1".into()), 0, "{}", a.issue_kinds());
    let (e1, _) = a.w.net.anchor_of(st[1]).unwrap();
    assert!((a.w.net.edge_len[e1 as usize] - (340.0 + 2.0 * RUN_OUT_M)).abs() < 2.5);
    assert_eq!(a.w.net.platform_len(st[1]), 340);
    assert_eq!(a.undo(), 0, "{}", a.issue_kinds());
    let (e2, _) = a.w.net.anchor_of(st[1]).unwrap();
    assert_eq!(a.w.net.platform_len(st[1]), 200);
    assert!((a.w.net.edge_len[e2 as usize] - len0).abs() < 1e-6);
}

/// T-4977: a blueprint station on constructed single track (loop's second track planned/held) extends its planned loop
/// cleanly when lengthened before Construct, and Construct lays both tracks.
#[test]
fn blueprint_station_on_built_track_extends_planned_loop() {
    let mut a = TrackApi::new(-73.985, 40.758, true);
    a.set_cash(1e6);
    let ends = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 4000.0, 0.0, 0.0];
    assert_eq!(a.add_route(&ends, &[], 1, false), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert_eq!(a.add_station(2, piece_at(&a, 2000.0), 2000.0, 0.0, 200, "Mid".into()), 0, "{}", a.issues());
    let m = station_near(&a, 2000.0);
    let (_, b0) = a.w.net.total_and_built_cost();
    assert_eq!(a.set_station_props(m, 340, "Mid".into()), 0, "{}", a.issue_kinds());
    let (e, _) = a.w.net.anchor_of(m).unwrap();
    assert!((a.w.net.edge_len[e as usize] - (340.0 + 2.0 * RUN_OUT_M)).abs() < 2.5);
    assert!(a.w.net.edge_recs[e as usize].any_planned(), "extended loop still planned");
    let (_, b1) = a.w.net.total_and_built_cost();
    assert!((b1 - b0).abs() < 1e-9, "built cost unchanged before Construct: {b0} -> {b1}");
    kept_agrees(&mut a, "planned loop extended");
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let (e, _) = a.w.net.anchor_of(m).unwrap();
    assert!(!a.w.net.edge_recs[e as usize].any_planned());
    assert_eq!(a.w.net.platform_len(m), 340);
    kept_agrees(&mut a, "planned loop constructed");
}

/// T-4977: a loop station at a bare end of single track (node station, not anchor) extends its loop into the single
/// track beyond its far end when lengthened.
#[test]
fn end_node_loop_station_extends_its_loop() {
    let mut a = TrackApi::new(-73.985, 40.758, true);
    a.set_cash(1e6);
    let ends = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 3000.0, 0.0, 0.0];
    assert_eq!(a.add_route(&ends, &[], 1, false), 0, "{}", a.issues());
    let end = (0..a.w.net.node_count() as u32).find(|&n| a.w.net.node_ok(n) && a.w.net.node_x[n as usize] == 0.0).unwrap();
    assert_eq!(a.add_station(1, end, 0.0, 0.0, 200, "End".into()), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert_eq!(a.set_station_props(end, 340, "End".into()), 0, "{}", a.issue_kinds());
    assert_eq!(a.w.net.platform_len(end), 340);
    let e = a.w.net.node_ports[end as usize].ends()[0] >> 1;
    assert_eq!(a.w.net.edge_recs[e as usize].n(), 2);
    assert!((a.w.net.edge_len[e as usize] - (340.0 + RUN_OUT_M)).abs() < 2.5);
    assert!(crate::track::loops::on_loop(&a.w.net, end, true));
    kept_agrees(&mut a, "end node loop extended");
}

/// T-4977: when a loop station cannot extend because a bare end (or junction) stops it, the edit is refused whole with
/// nothing charged or changed.
#[test]
fn a_loop_blocked_by_an_end_is_refused_whole() {
    let mut a = TrackApi::new(-73.985, 40.758, true);
    a.set_cash(1e6);
    let ends = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 260.0, 0.0, 0.0];
    assert_eq!(a.add_route(&ends, &[], 1, false), 0, "{}", a.issues());
    assert_eq!(a.add_station(2, piece_at(&a, 130.0), 130.0, 0.0, 200, "Short".into()), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let m = station_near(&a, 130.0);
    let (save, cash) = (a.save(), a.cash());
    assert_ne!(a.set_station_props(m, 300, "Short".into()), 0);
    assert_eq!(a.w.net.platform_len(m), 200);
    assert!(a.save() == save && (a.cash() - cash).abs() < 1e-9);
}

/// T-4977: lengthening a loop whose ends have explicit end-id pairs from both loop tracks to the adjacent single
/// track (as from Rebuild double to single or T-4932) still joins cleanly, and extending across consecutive single
/// pieces with opposite orientations works too.
#[test]
fn loop_extends_across_paired_ends_and_reversed_single_pieces() {
    // 1. Rebuild double to single leaves a loop whose two tracks both carry end ids paired with the single pieces.
    let mut a = TrackApi::new(-73.985, 40.758, true);
    a.set_cash(1e6);
    assert_eq!(a.add_route(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 4000.0, 0.0, 0.0], &[], 2, false), 0, "{}", a.issues());
    assert_eq!(a.add_station(2, piece_at(&a, 2000.0), 2000.0, 0.0, 200, "M".into()), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let e0 = piece_at(&a, 2000.0);
    assert_eq!(a.rebuild_pieces(&[e0], &[], 99.0, 0, 1), 0, "{}", a.issue_kinds());
    let m = station_near(&a, 2000.0);
    assert!(crate::track::loops::on_loop(&a.w.net, m, true));
    assert_eq!(a.set_station_props(m, 340, "M".into()), 0, "rebuilt loop: {}", a.issue_kinds());
    let (e, _) = a.w.net.anchor_of(m).unwrap();
    assert!((a.w.net.edge_len[e as usize] - (340.0 + 2.0 * RUN_OUT_M)).abs() < 2.5);
    kept_agrees(&mut a, "rebuilt loop extended");

    // 2. Two consecutive single pieces on one side with opposite orientations (a short 25 m piece + a reversed piece).
    let mut b = TrackApi::new(-73.985, 40.758, true);
    b.set_cash(1e6);
    assert_eq!(b.add_route(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2145.0, 0.0, 0.0], &[], 1, false), 0, "{}", b.issues());
    let join_x = (0..b.w.net.node_count() as u32).find(|&n| b.w.net.node_ok(n) && (b.w.net.node_x[n as usize] - 2145.0).abs() < 1.0).unwrap();
    // Draw from 4000.0 back to join_x so the second single piece runs opposite to the first.
    assert_eq!(b.add_route(&[0.0, 0.0, 4000.0, 0.0, 0.0, 1.0, join_x as f64, 0.0, 0.0, 0.0], &[], 1, false), 0, "{}", b.issues());
    assert_eq!(b.add_station(2, piece_at(&b, 2000.0), 2000.0, 0.0, 200, "M".into()), 0, "{}", b.issues());
    assert_eq!(b.construct_all(), 0, "{}", b.issues());
    let m = station_near(&b, 2000.0);
    assert_eq!(b.set_station_props(m, 340, "M".into()), 0, "reversed pieces: {}", b.issue_kinds());
    let (e, _) = b.w.net.anchor_of(m).unwrap();
    assert!((b.w.net.edge_len[e as usize] - (340.0 + 2.0 * RUN_OUT_M)).abs() < 2.5);
    kept_agrees(&mut b, "reversed single pieces extended");
}

/// T-6571: a passing loop on single track (tram and rail, through and terminus) bends only past its platform
/// (within the track kind's least radius), keeping full spacing on tram (4 m within 0.05 m) and at least 3.6 m on
/// rail, without lengthening the loop.
#[test]
fn t6571_passing_loop_keeps_spacing_along_platform() {
    use crate::track::params::TrackKind;
    let cases: &[(TrackKind, &str, &[u16], f64)] = &[
        (TrackKind::Tram, "tram", &[60, 80], 3.95),
        (TrackKind::Regular, "rail", &[60, 100, 200], 3.6),
    ];
    for &(kind, label, lens, min_gap) in cases {
        for &plat in lens {
            let mut a = TrackApi::new(-73.985, 40.758, true);
            a.set_cash(1e6);
            a.set_route_kind(kind as u8);
            assert_eq!(a.add_route(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 4000.0, 0.0, 0.0], &[], 1, false), 0, "{label} {plat}: {}", a.issues());
            let host = piece_at(&a, 2000.0);
            assert_eq!(a.add_station(2, host, 2000.0, 0.0, plat, "S".into()), 0, "{label} {plat}: {}", a.issues());
            let m = station_near(&a, 2000.0);
            let (e, mid) = a.w.net.anchor_of(m).unwrap();
            let len = a.w.net.edge_len[e as usize];
            assert_eq!(a.w.net.edge_recs[e as usize].n(), 2, "{label} {plat}: loop is double");
            assert!(
                len <= plat as f64 + 2.0 * RUN_OUT_M + 2.5,
                "{label} {plat}: loop grew to {len:.1} m (max {:.1} m)",
                plat as f64 + 2.0 * RUN_OUT_M + 2.5
            );
            let recs = a.w.net.edge_recs[e as usize].recs();
            let (k0, k1) = (recs[0].key, recs[1].key);
            let (lo, hi) = (mid - plat as f64 / 2.0, mid + plat as f64 / 2.0);
            let mut worst = f64::INFINITY;
            for i in 0..=20 {
                let s = lo + (hi - lo) * (i as f64 / 20.0);
                let gap = (a.w.net.track_off_at(e, k0, s) - a.w.net.track_off_at(e, k1, s)).abs();
                worst = worst.min(gap);
                assert!(
                    gap >= min_gap,
                    "{label} {plat}: gap at s={s:.1} (platform [{lo:.1}, {hi:.1}]) is {gap:.3} m < {min_gap} m"
                );
            }
            let cap = kind.v_cap();
            let ease_kmh = a.w.net.edge_recs[e as usize]
                .eases()
                .iter()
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
            eprintln!("T-6571 loop {label} {plat} m: len={len:.1} m, min_gap={worst:.3} m, ease_speed={ease_kmh:.1} km/h");
        }
    }

    // Terminus passing loop (station standing on a loose end node, finding 1): bends only past its platform.
    for &(kind, label, plat, min_gap) in &[(TrackKind::Tram, "tram", 60u16, 3.95), (TrackKind::Regular, "rail", 200u16, 3.6)] {
        let mut a = TrackApi::new(-73.985, 40.758, true);
        a.set_cash(1e6);
        a.set_route_kind(kind as u8);
        assert_eq!(a.add_route(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 3000.0, 0.0, 0.0], &[], 1, false), 0, "term {label}: {}", a.issues());
        let end = (0..a.w.net.node_count() as u32).find(|&n| a.w.net.node_ok(n) && a.w.net.node_x[n as usize] == 0.0).unwrap();
        assert_eq!(a.add_station(1, end, 0.0, 0.0, plat, "Term".into()), 0, "term {label}: {}", a.issues());
        let e = a.w.net.node_ports[end as usize].ends()[0] >> 1;
        let len = a.w.net.edge_len[e as usize];
        assert_eq!(a.w.net.edge_recs[e as usize].n(), 2, "term {label}: loop is double");
        assert!(len <= plat as f64 + RUN_OUT_M + 2.5, "term {label}: len={len:.1} m");
        let recs = a.w.net.edge_recs[e as usize].recs();
        let (k0, k1) = (recs[0].key, recs[1].key);
        let from_a = a.w.net.edge_a[e as usize] == end;
        let (lo, hi) = if from_a { (0.0, plat as f64) } else { (len - plat as f64, len) };
        for i in 0..=20 {
            let s = lo + (hi - lo) * (i as f64 / 20.0);
            let gap = (a.w.net.track_off_at(e, k0, s) - a.w.net.track_off_at(e, k1, s)).abs();
            assert!(
                gap >= min_gap,
                "term {label} {plat}: gap at s={s:.1} (platform [{lo:.1}, {hi:.1}]) is {gap:.3} m < {min_gap} m"
            );
        }
    }
}

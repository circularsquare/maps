//! T-5415 Stage 1 (`T-5415a`): Option B stub turns (`stubturn.rs`) on one-way double track: built from drawn
//! crossovers, run by the route search and the line check, read by the path readers and capacity.

use super::*;
use crate::track::net::{path_edge, path_key, path_part, Candidate, Candidates, Cycle, CycleRuns, Network, PathEntry, Proposal, TurnCosts};
pub(crate) use crate::track::wasm::test_util::{api_no_auto as api, draw_xo, edge_at};
use crate::track::wasm::test_util::{scenes, place_of};

pub(crate) fn node_near(a: &TrackApi, x: f64) -> u32 {
    let n = &a.w.net;
    let d = |k: u32| (n.node_x[k as usize] - x).hypot(n.node_y[k as usize]);
    (0..n.node_count() as u32).filter(|&k| n.node_ok(k)).min_by(|&p, &q| d(p).total_cmp(&d(q))).unwrap()
}

/// A straight double (0, 0) to (`len`, 0); its tracks one way each (right-hand: the south one, y -2, eastbound) unless
/// `two_way`.
pub(crate) fn double(len: f64, two_way: bool) -> TrackApi {
    let mut a = scenes::straight(2, len, &[]).a;
    a.set_auto_crossovers(false);
    if two_way {
        let e = edge_at(&a, 1.0);
        assert_eq!(a.set_tracks_way(&[e, e], &[0, 1], &[3, 3]), 0, "{}", a.issues());
    }
    a
}

/// A station across the double at x (an anchor): its node.
pub(crate) fn station(a: &mut TrackApi, x: f64, name: &str) -> u32 {
    let e = edge_at(a, x);
    assert_eq!(a.add_station(3, e, x, 0.0, 120, name.into()), 0, "{}", a.issues());
    node_near(a, x)
}

/// The cheapest cycle out over `stops` and back on existing track.
pub(crate) fn cycle(a: &TrackApi, stops: &[u32]) -> Option<Cycle> {
    let back: Vec<u32> = stops.iter().rev().copied().collect();
    cycle_back(a, stops, &back)
}

/// `cycle` with run 1 over `back` (its travel order), as a line serving a one-way stop on one run only has it.
pub(crate) fn cycle_back(a: &TrackApi, stops: &[u32], back: &[u32]) -> Option<Cycle> {
    let c = CycleRuns { runs: [stops, back], vias: [&[], &[]], one_way: false, tram: false, motion: Default::default(), line: None, turn_s: TurnCosts { terminus_s: 180.0, dwell_s: 30.0 }, exact: [&[], &[]], lap: Default::default(), no_partway: false, is_exact: false, view: crate::track::net::View::Planned, own: [&[], &[]] };
    a.w.net.route_cycle(&c)
}

/// The cheapest proposed cycle out over `stops` and back with candidate crossovers.
pub(crate) fn propose(a: &TrackApi, stops: &[u32]) -> Option<Proposal> {
    let back: Vec<u32> = stops.iter().rev().copied().collect();
    propose_back(a, stops, &back)
}

/// `propose` with run 1 over `back` (its travel order).
pub(crate) fn propose_back(a: &TrackApi, stops: &[u32], back: &[u32]) -> Option<Proposal> {
    propose_with(a, stops, back, Candidates::default())
}

pub(crate) fn propose_with(a: &TrackApi, stops: &[u32], back: &[u32], mut cands: Candidates) -> Option<Proposal> {
    let c = CycleRuns { runs: [stops, back], vias: [&[], &[]], one_way: false, tram: false, motion: Default::default(), line: None, turn_s: TurnCosts { terminus_s: 180.0, dwell_s: 30.0 }, exact: [&[], &[]], lap: Default::default(), no_partway: false, is_exact: false, view: crate::track::net::View::Planned, own: [&[], &[]] };
    a.w.net.propose_cycle(&c, &mut cands)
}

/// Every step of the cycle a move, turn or stub turn a train makes, or a crossing of a candidate in `laid` (two entries
/// of that candidate's piece and part, on its two tracks), the cycle closing onto its first entry.
pub(crate) fn continuous(net: &Network, cy: &Cycle, laid: &[Candidate]) -> bool {
    let crosses = |p: PathEntry, q: PathEntry| {
        let keys = [path_key(p), path_key(q)];
        laid.iter().any(|c| [p, q].iter().all(|&x| path_edge(x) == c.piece && path_part(x) == c.part) && (keys == [c.a_key, c.b_key] || keys == [c.b_key, c.a_key]))
    };
    let all: Vec<PathEntry> = cy.runs.iter().flatten().copied().collect();
    !all.is_empty()
        && (1..all.len()).all(|k| net.steps_on_at(&all, k) || crosses(all[k - 1], all[k]))
        && (net.steps_on(*all.last().unwrap(), all[0]) || crosses(*all.last().unwrap(), all[0]))
}

/// A stub turn's wrong-way leg.
pub(crate) fn wrong_way(net: &Network, p: PathEntry) -> bool {
    net.track_of(p).is_none() && net.entry_track(p).is_some()
}

pub(super) fn all_ways(a: &TrackApi) -> Vec<(u32, Vec<u8>)> {
    let n = &a.w.net;
    (0..n.edge_count() as u32).filter(|&e| n.edge_ok(e)).map(|e| (e, n.slot_ways(e))).collect()
}

#[test]
fn t6822_split_singles_turn_at_a_drawn_crossover() {
    use super::test_util::{ends, free};
    let mut a = api();
    for (x, y) in [(0.0, 200.0), (1200.0, 3000.0)] {
        assert_eq!(a.add_route(&ends(free(x, 0.0), free(y, 0.0)), &[], 2, false), 0, "{}", a.issues());
    }
    let (left, right) = (node_near(&a, 200.0), node_near(&a, 1200.0));
    scenes::one_way_legs(&mut a, left, right, 700.0, 12.0);
    let stops = [station(&mut a, 100.0, "W"), station(&mut a, 2600.0, "E")];
    // Beyond E, its own crossover cannot also supply a long stub to W.
    draw_xo(&mut a, 2750.0, -2.0, 2900.0, 2.0);
    let without = cycle(&a, &stops);
    assert!(without.is_none(), "{without:?}");

    // draw_xo picks a double under both clicks. These ends lie on separate curves.
    let draw = |a: &mut TrackApi, from, to| {
        let click = |(x, y)| {
            let e = scenes::piece_near(a, x, y);
            let n = &a.w.net;
            let (px, py, _) = crate::track::geom::pos_at(n.edge_pieces(e), n.project(e, x, y).0);
            [2.0, e as f64, px, py, 0.0]
        };
        let (near, far) = (click(from), click(to));
        a.set_route_join(&[near[2], near[3], far[2], far[3]]);
        assert_eq!(a.add_route(&ends(near, far), &[], 1, false), 0, "{}", a.issues());
        scenes::piece_between(a, node_near(a, near[2]), node_near(a, far[2]))
    };
    let first = draw(&mut a, (340.0, -4.0), (550.0, 8.0));
    let cy = cycle(&a, &stops).expect("turn across the drawn single");
    let net = &a.w.net;
    assert!(continuous(net, &cy, &[]), "{cy:?}");
    assert!(cy.runs.iter().flatten().any(|&p| net.line_slots(path_edge(p), false).len() == 1 && wrong_way(net, p)));

    // The two crossovers share a short approach. It must not chain their wrong-way walks.
    let second = draw(&mut a, (730.0, 12.0), (940.0, -6.0));
    assert_eq!(a.set_edge_oneway(second, 1), 0, "{}", a.issues());
    let net = &a.w.net;
    let approach = scenes::piece_between(&a, net.end_node(first, 1), net.end_node(second, 0));
    assert!(net.edge_len[approach as usize] < crate::track::throat::THROAT_MAX_M);
    assert!(!net.is_crossover_single(second) && net.edge_way(second) != 0);
    let target = (second, 0, 0);
    assert!(net.tracks_into(approach, 1, 0).contains(&target));
    assert!(!crate::track::pair_walk::turn_step_clear(net, approach, 1, 0, target));
}

/// W at 800 and E at 3000 on a one-way double, each with a crossover drawn on its arrival side (behind the platform as a
/// train reverses): at W from the westbound north track at 1000 to the south one at 1150, at E from the eastbound south
/// track at 2750 to the north one at 2600.
fn arrival_pair() -> (TrackApi, u32, u32) {
    let mut a = double(4000.0, false);
    let (w, es) = (station(&mut a, 800.0, "W"), station(&mut a, 3000.0, "E"));
    draw_xo(&mut a, 1000.0, 2.0, 1150.0, -2.0);
    draw_xo(&mut a, 2750.0, -2.0, 2600.0, 2.0);
    (a, w, es)
}

/// Test 1: reversing through the stub behind the terminus platform: no track's way changes, the line is accepted with
/// auto crossovers off, and the cycle's return run stands at its first stop rather than passing it.
#[test]
fn t5415_stub_turn_arrival_side() {
    let (mut a, w, es) = arrival_pair();
    let ways = all_ways(&a);
    assert!(!a.w.net.stub_moves().is_empty(), "both crossovers make stub turns");
    let cy = cycle(&a, &[w, es]).expect("a cycle over the stubs");
    assert!(continuous(&a.w.net, &cy, &[]), "{cy:?}");
    assert!(cy.runs[1].iter().any(|&p| wrong_way(&a.w.net, p)), "run 1 starts back down E's stub");
    assert!(cy.runs[0].iter().any(|&p| wrong_way(&a.w.net, p)), "run 0 starts back down W's stub");
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &[w, es], 4, 2, 0, 0, 0, "L".into()), 0, "{}", a.issues());
    assert!(!a.line_broken(l) && a.w.net.check_line(l).is_ok(), "{:?}", a.w.net.check_line(l));
    assert_eq!(all_ways(&a), ways, "no track set two-way");
    // (the line's own return run is still the partner lookup until T-5415b writes the cycle's runs)
    assert_eq!(a.w.net.run_passes(&cy.runs[1], &[0], false), vec![false], "run 1 stops at its first stop, not passes it");
    // T-5852: stub-turn legs are spine rows, so line `l` emits no turn branch rows (bit 16) and I5 holds.
    let lv = a.line_polylines_of(&[l]);
    let n = lv[0] as usize;
    let stride = crate::track::wasm::polylines::LINE_STRIDE;
    let turn = crate::track::wasm::polylines::LINE_TURN;
    assert!((0..n).all(|i| lv[1 + i * stride + 8] as u32 & turn == 0), "stub-turn line has no turn branch rows");
    crate::track::wasm::polylines::polylines_tests::check_i5(&a, "t5415-stub-turn");
    no_run_between_two_crossovers();
    a_crossover_drawn_nearer_keeps_a_far_turn();
    a_shunt_ends_at_its_own_switch();
}

/// T-8370: a run against a track's way from one crossover to another without a turn breaks the rule, and one to where the
/// train turns keeps it: between two stations 400 m apart, where trains of either could turn over both crossovers, or before one alone.
fn no_run_between_two_crossovers() {
    let mut refused = 0;
    for stations in [&[(1800.0, "P"), (2200.0, "Q")][..], &[(1800.0, "P")], &[(2200.0, "Q")]] {
        for (first, second) in [(false, false), (false, true), (true, false), (true, true)] {
            let mut a = double(4000.0, false);
            stations.iter().for_each(|&(x, name)| _ = station(&mut a, x, name));
            for (x, down) in [(1920.0, first), (2020.0, second)] {
                let y = if down { 2.0 } else { -2.0 };
                draw_xo(&mut a, x, y, x + 60.0, -y);
            }
            assert_eq!(a.construct_all(), 0, "{}", a.issues());
            let net = &a.w.net;
            let single = |p: PathEntry| net.edge_tracks[path_edge(p) as usize] == 1;
            // every run onto a track against its way from a crossover, as far as steps with no turn take it
            let into = net.stub_moves().iter().filter(|&&(p, q)| single(p) && wrong_way(net, q));
            let mut runs: Vec<Vec<PathEntry>> = into.map(|&(p, q)| vec![p, q]).collect();
            assert_eq!(runs.is_empty(), first && second);
            while let Some(run) = runs.pop() {
                let p = *run.last().unwrap();
                for q in net.stub_from(p).filter(|q| !run.contains(q)) {
                    let on = [&run[..], &[q]].concat();
                    if net.turns_back(p, q) || !single(q) {
                        assert!(net.ways_hold(on.iter().copied()), "{stations:?} {first} {second}: {on:?}");
                    } else {
                        assert!(!net.ways_hold(on.iter().copied()), "{stations:?} {first} {second}: from one crossover to the other with no turn");
                        refused += 1;
                        continue;
                    }
                    if !net.turns_back(p, q) {
                        runs.push(on);
                    }
                }
            }
        }
    }
    assert!(refused > 0, "premise: the table joins such runs");
}

/// T-8370: a line that runs and turns over a crossover 600 m before its last station keeps that way while a crossover is
/// only drawn 300 m from it, and runs once that is built.
fn a_crossover_drawn_nearer_keeps_a_far_turn() {
    for down in [false, true] {
        let mut a = double(4000.0, false);
        let (w, e) = (station(&mut a, 800.0, "W"), station(&mut a, 3000.0, "E"));
        draw_xo(&mut a, 1000.0, 2.0, 1150.0, -2.0);
        draw_xo(&mut a, 2400.0, -2.0, 2300.0, 2.0);
        let l = a.new_line_id();
        assert_eq!(a.set_line_with_trains(l, &[w, e], 4, 2, 0, 0, 0, "L".into()), 0, "{}", a.issues());
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        a.set_auto_crossovers(true);
        let way = |a: &TrackApi| (a.w.net.line_path(l).to_vec(), a.w.net.back_path(l));
        let was = way(&a);
        assert!(a.line_running(l));
        let y = if down { 2.0 } else { -2.0 };
        draw_xo(&mut a, 2700.0, y, 2600.0, -y);
        assert!(way(&a) == was && a.line_running(l), "{down}: {}", a.line_issue(l));
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        a.w.settle_owed();
        assert_eq!((a.line_running(l), a.line_issue(l).as_str()), (true, ""), "{down}");
        let singles = (0..a.w.net.edge_count() as u32).filter(|&e| a.w.net.edge_ok(e) && a.w.net.crossover(e).is_some()).count();
        assert_eq!(singles, 3, "{down}: only those drawn");
    }
}

/// T-8370: a train that shunts backs out at the switch it shunted past, not on past it to a crossover farther out: the line
/// check would call that shunt too short. A quad's Terminal end with crossovers between its tracks, one more drawn.
fn a_shunt_ends_at_its_own_switch() {
    use crate::track::wasm::test_util::{api_rich, scenes};
    let scenes::Straight { mut a, stations } = scenes::straight_on(api_rich(), 4, 6000.0, &[(800.0, "W"), (5200.0, "E")]);
    let draw = |a: &mut TrackApi, x: f64, from: f64, to: f64| {
        let ends = [[x, from], [x + 60.0, to]].map(|[x, y]| [2.0, scenes::piece_near(a, x, y) as f64, x, y, 0.0]);
        a.set_route_join(&[x, from, x + 60.0, to]);
        assert_eq!(a.add_route(&ends.concat(), &[], 1, false), 0, "{x}: {}", a.issues());
        a.set_route_join(&[]);
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        a.w.settle_owed();
    };
    draw(&mut a, 4964.0, 2.0, 6.0);
    draw(&mut a, 4766.0, 6.0, 2.0);
    assert_eq!(a.set_station_upgrade(&stations[1..], crate::track::upgrades::TERMINAL, true), 0, "{}", a.issues());
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &stations, 4, 2, 0, 0, 0, "Line".into()), 0, "{}", a.issues());
    for key in [3, 2, 1, 0] {
        let end = *a.w.net.line_runs(l)[0].last().unwrap();
        if end.keys() >> key & 1 == 0 && a.platform_stop(l, stations[1], end.side as u32, key) != 0 {
            assert_eq!(a.apply_crossover_offer(), 0, "{}", a.issues());
        }
    }
    a.finalize_line_crossovers(l);
    a.construct_all();
    a.w.settle_owed();
    draw(&mut a, 4832.0, -2.0, 2.0);
    // (a search compares its price with the found trip's as the line check measures it)
    (0..4).for_each(|key| _ = a.on_platform_alone(l, 0, 1 << key, &a.w.net.edit_from(l)));
    assert!(a.line_running(l) && a.line_issue(l).is_empty(), "{}", a.line_issue(l));
}

/// Test 12: a stub used both ways is terminal throat (250 m to its crossover), so capacity holds its turns as a
/// terminus, not a single-track section; a one-way track used both ways that is not throat is single track; and a
/// crossover 600 m back still makes a stub (T-5424), whose leg used both ways is single track (past the throat).
#[test]
fn t5415_stub_capacity_single() {
    use crate::track::throat::section_directed;
    for (x, throat) in [(2750.0, true), (2400.0, false)] {
        let mut a = double(4000.0, false);
        station(&mut a, 800.0, "W");
        let es = station(&mut a, 3000.0, "E");
        draw_xo(&mut a, x, -2.0, x - 150.0, 2.0);
        let net = &a.w.net;
        assert!(net.stub_moves().iter().any(|&(p, q)| net.path_nodes(p).1 == es && net.turns_back(p, q)), "{x}");
        let leg = net.stub_moves().iter().map(|m| m.1).find(|&p| wrong_way(net, p) && net.node_x[net.path_nodes(p).0 as usize] > 2000.0).expect("E's leg");
        let d = net.entry_d(leg).unwrap();
        assert!(net.stub_leg_d(d));
        assert_eq!(section_directed(net, d, 3), throat, "{x}: throat only inside THROAT_MAX_M");
        if throat {
            assert!(section_directed(net, d, 0), "a short stub is throat whichever use is known");
        }
        let main = net.entry_d(net.entry_for(edge_at(&a, 1500.0), 0)).unwrap();
        assert!(!net.stub_leg_d(main) && !section_directed(net, main, 3), "one-way main line used both ways is single track");
    }
}

/// T-5800: a short turnback beside a through line counts in the station's Turning resource (owners only), with
/// `CROSS_TURN_S` once per turn where it stands on another line's platform track, and no single-track section on its
/// short stub leg. With a Terminal: 120 + 25 = 145 s (24.8 tph); without: 240 + 25 = 265 s (13.6 tph); with the
/// through line gone: 240 s (15 tph).
#[test]
fn t5800_short_turn_beside_through_line() {
    use crate::track::capacity::{self, ResKind};
    use crate::track::params::{CROSS_TURN_S, HIGH, TERMINUS_MARGIN_S};
    use crate::track::upgrades::{pooled_turn_s, TERMINAL};
    use crate::track::wasm::test_util::scenes::double_line;

    let mut s = double_line();
    let t = s.a.new_line_id();
    assert_eq!(s.a.set_line_with_trains(t, &[s.west, s.mid], 4, 2, 1, 0, 0, "T".into()), 0, "{}", s.a.issues());
    s.a.finalize_line_crossovers(t);
    s.a.w.settle_owed();
    assert!(!s.a.line_broken(t) && !s.a.line_broken(s.line));

    // Premise: T stub-turns at Mid over a one-way track that L runs through its own way.
    let net = &s.a.w.net;
    assert!(net.stub_moves().iter().any(|&(p, q)| net.path_nodes(p).1 == s.mid && net.turns_back(p, q)), "stub turn at Mid");
    let t_runs = &s.a.w.svc.lines[t as usize].runs;
    let l_runs = &s.a.w.svc.lines[s.line as usize].runs;
    let wrong_leg = t_runs.iter().flat_map(|r| r.segs.iter().copied()).find(|&p| !net.d_way_ok(p)).expect("T has a wrong-way stub leg");
    assert!(l_runs.iter().flat_map(|r| r.segs.iter().copied()).any(|p| p.edge() == wrong_leg.edge() && net.d_way_ok(p)), "L uses the stub leg its own way");

    let check = |w: &crate::track::world::TrackWorld, want_occ: f64, l_present: bool, label: &str| {
        let cap = &w.svc.cap;
        assert!(!cap.res.iter().enumerate().any(|(r, _)| cap.wire_kind(r) == 1 && cap.users_of(r).iter().any(|u| u.line == t)), "{label}: no single-track section for T");
        assert!(!cap.res.iter().enumerate().any(|(r, res)| res.kind == ResKind::Section && cap.users_of(r).iter().filter(|u| u.line == t).count() > 1), "{label}: no section holds T twice");
        if l_present {
            let stub_e = w.net.d_piece(wrong_leg.edge());
            let shared = (0..cap.res.len()).find(|&r| matches!(cap.wire_kind(r), 7 | 12) && cap.res[r].kind == ResKind::Section && cap.track_edges(&w.net, r).contains(&stub_e));
            if label == "plain beside L" {
                assert!(shared.is_some(), "{label}: T's arrival leg must join L's shared approach section");
            }
            if let Some(sr) = shared {
                let su = cap.users_of(sr);
                assert_eq!(su.iter().filter(|u| u.line == t).count(), 1, "{label}: T once on shared approach: {su:?}");
                assert_eq!(su.iter().filter(|u| u.line == s.line).count(), 1, "{label}: L once on shared approach: {su:?}");
            }
        }
        let r = cap.res.iter().position(|r| r.node == s.mid && r.kind == ResKind::Terminus).expect("Terminus at Mid");
        let users = cap.users_of(r);
        assert_eq!(users.len(), 1, "{label}: owners only: {users:?}");
        assert!(users[0].owner && users[0].line == t, "{label}: {users:?}");
        assert!((users[0].occ - want_occ).abs() < 1e-9, "{label}: occ {} != {want_occ}", users[0].occ);
        assert_eq!(cap.cross_turn(r), l_present, "{label}: cross_turn");
        let mut tph_t_only = w.net.line_tph.clone();
        if l_present {
            tph_t_only[s.line as usize] = [0.0; crate::track::params::SLOTS];
        }
        let (t_lim, t_res) = cap.line_limits_at(&w.net, crate::track::net::LineSchedule { line_tph: &tph_t_only, ..w.net.schedule() }, false)[t as usize][HIGH];
        assert!(t_res == r as u32 || cap.res[t_res as usize].kind == ResKind::Terminus, "{label}: a Terminus sets T's limit with L light ({t_lim} at {t_res} vs {r})");
        assert!((t_lim - 3600.0 / want_occ).abs() < 1e-9, "{label}: T limit {t_lim}");
        if l_present {
            assert_ne!(cap.line_limits_lone(&w.net, false)[s.line as usize][HIGH].1, r as u32, "{label}: L is not limited by T's turn");
        }
        let fresh = capacity::build(&w.net, &w.svc.lines);
        let fr = fresh.res.iter().position(|r| r.node == s.mid && r.kind == ResKind::Terminus).unwrap();
        assert_eq!(fresh.users_of(fr).len(), 1, "{label}: global parity");
        assert!((fresh.users_of(fr)[0].occ - want_occ).abs() < 1e-9, "{label}: global occ parity");
        assert_eq!(fresh.cross_turn(fr), l_present, "{label}: global cross_turn parity");
    };

    check(&s.a.w, pooled_turn_s(180.0, TERMINUS_MARGIN_S, 1.0) + CROSS_TURN_S, true, "plain beside L");

    assert_eq!(s.a.set_station_upgrade(&[s.mid], TERMINAL, true), 0, "{}", s.a.issues());
    crate::track::wasm::test_util::light_all_ends(&mut s.a);
    s.a.w.settle_owed();
    check(&s.a.w, pooled_turn_s(180.0, TERMINUS_MARGIN_S, 2.0) + CROSS_TURN_S, true, "Terminal beside L");

    assert_eq!(s.a.set_station_upgrade(&[s.mid], TERMINAL, false), 0, "{}", s.a.issues());
    assert_eq!(s.a.remove_line(s.line), 0, "{}", s.a.issues());
    s.a.w.settle_owed();
    check(&s.a.w, pooled_turn_s(180.0, TERMINUS_MARGIN_S, 1.0), false, "plain after L deleted");

    s.a.w.undo().unwrap().unwrap();
    s.a.w.settle_owed();
    check(&s.a.w, pooled_turn_s(180.0, TERMINUS_MARGIN_S, 1.0) + CROSS_TURN_S, true, "plain after L restored");
}

/// T-6018: removing another platform at a station where an exact line is pinned to a stub-turn arrival platform keeps
/// that pinned stop (`adjust_lines_for_platform_change` checks `reachable_places`, not `side_places`). Taken off, the
/// stop can be picked again and the line runs as it did.
#[test]
fn t6018_platform_edit_keeps_stub_turn_pinned_stop() {
    let mut a = double(4000.0, false);
    let (w, es) = (station(&mut a, 800.0, "W"), station(&mut a, 3000.0, "E"));
    draw_xo(&mut a, 1000.0, 2.0, 1150.0, -2.0);
    draw_xo(&mut a, 2600.0, -2.0, 2750.0, 2.0);
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &[w, es], 4, 2, 0, 0, 0, "L".into()), 0, "{}", a.issues());
    assert_eq!(a.set_line_exact(l, true), 0, "{}", a.issues());
    let pinned = a.w.net.line_runs(l)[0].iter().find(|s| s.node == es).expect("pinned stop at E");
    let (side, place) = (pinned.side, pinned.place.expect("pinned place at E"));
    let other_plat = a.w.net.node_platforms(es)
        .find(|(_, p)| p.at().map(|at| at.place()) != Some(place))
        .expect("E has a second platform on the own-way track")
        .0;
    assert_eq!(a.set_platform_edges(es, other_plat.0, 0.0, 0, 0), 0, "{}", a.issues());
    assert!(a.w.net.side_places(es, side).is_empty(), "own-way platform removed");
    assert!(a.w.net.reachable_places(es, side).contains(&place), "stub-turn platform still reachable");
    assert!(!a.line_broken(l) && a.w.net.check_line(l).is_ok(), "{:?}", a.w.net.check_line(l));
    let kept = a.w.net.line_runs(l)[0].iter().find(|s| s.node == es).expect("stop at E kept after platform edit");
    assert!(kept.is_pinned() && kept.side == side && kept.place == Some(place), "pinned stop at E kept: {kept:?}");

    let route = |a: &TrackApi| (a.w.net.line_path(l).to_vec(), a.w.net.back_path(l));
    let circle = |rows: Vec<f64>| rows.chunks_exact(7).any(|r| (r[0] as u32, r[1] as u8, r[4] as u8) == (es, side, place));
    let before = route(&a);
    let at = a.w.net.line_runs(l)[0].iter().position(|s| s.node == es).unwrap();
    assert_eq!(a.take_place(l, place_of(&a, l, 0, at as u32)), 0, "{}", a.issues());
    assert!(a.w.net.line_runs(l).iter().flatten().all(|s| s.node != es), "E taken off");
    assert!(circle(a.line_platforms(l)) && !circle(a.line_platforms_against(l)), "E's platform still offered");
    let hover = a.platform_reach_at(l, es, side, place as u32, true);
    assert_eq!(hover[2], 1.0, "the hover offers it: {hover:?}");
    assert_eq!(a.platform_stop(l, es, side as u32, place as u32), 0, "{}", a.issues());
    assert!(!a.line_broken(l));
    assert_eq!(route(&a), before);
    a.settle_owed();
    assert_eq!(crate::track::wasm::lines::tail_rows(&hover, 6), a.line_polylines_of(&[l]).as_slice(), "the hover draws the click's route");
}

/// T-6141: two-way crossovers on a one-way double (both trailing and facing) show no unusable badge.
#[test]
fn t6141_crossovers_show_no_unusable_badge() {
    let (a, _, _) = arrival_pair();
    let net = &a.w.net;
    let xos: Vec<u32> = (0..net.edge_count() as u32)
        .filter(|&e| net.edge_ok(e) && net.edge_tracks[e as usize] == 1)
        .collect();
    assert_eq!(xos.len(), 2, "arrival_pair has two drawn crossovers: {xos:?}");
    for e in xos {
        assert_eq!(net.slot_ways(e), vec![3], "trailing crossover {e} is two-way");
    }
    let badged: Vec<(u32, u8)> = (0..net.node_count() as u32)
        .filter(|&n| net.node_ok(n))
        .filter_map(|n| {
            let u = net.node_unusable(n);
            (u != 0).then_some((n, u))
        })
        .collect();
    assert!(badged.is_empty(), "arrival_pair has unusable badges: {badged:?}");

    let mut b = double(4000.0, false);
    station(&mut b, 800.0, "W");
    station(&mut b, 3000.0, "E");
    let trail = draw_xo(&mut b, 1000.0, 2.0, 1150.0, -2.0);
    let facing = draw_xo(&mut b, 2600.0, -2.0, 2750.0, 2.0);
    assert_eq!(b.w.net.slot_ways(trail), vec![3], "trailing crossover {trail} is two-way");
    assert_eq!(b.w.net.slot_ways(facing), vec![3], "facing crossover {facing} is two-way");
    let badged: Vec<(u32, u8)> = (0..b.w.net.node_count() as u32)
        .filter(|&n| b.w.net.node_ok(n))
        .filter_map(|n| {
            let u = b.w.net.node_unusable(n);
            (u != 0).then_some((n, u))
        })
        .collect();
    assert!(badged.is_empty(), "facing crossover shape has unusable badges: {badged:?}");
}

/// T-6141: a crossover set one way in the direction trains reverse over it (trailing or facing) gets no unusable badge,
/// because a stub turn starts or ends on its reversing end.
#[test]
fn t6141_one_way_crossover_used_by_stub_turn_shows_no_badge() {
    let mut a = double(4000.0, false);
    station(&mut a, 800.0, "W");
    station(&mut a, 3000.0, "E");
    let trail = draw_xo(&mut a, 1000.0, 2.0, 1150.0, -2.0);
    let facing = draw_xo(&mut a, 2600.0, -2.0, 2750.0, 2.0);
    // Both crossovers run a -> b (way 1) in the direction trains reverse over them.
    assert_eq!(a.set_tracks_way(&[trail, facing], &[0, 0], &[1, 1]), 0, "{}", a.issues());
    assert_eq!(a.w.net.slot_ways(trail), vec![1]);
    assert_eq!(a.w.net.slot_ways(facing), vec![1]);
    let badged: Vec<(u32, u8)> = (0..a.w.net.node_count() as u32)
        .filter(|&n| a.w.net.node_ok(n))
        .filter_map(|n| {
            let u = a.w.net.node_unusable(n);
            (u != 0).then_some((n, u))
        })
        .collect();
    assert!(badged.is_empty(), "one-way crossovers used by stub turns show unusable badges: {badged:?}");
}

/// T-8370's count on a save (`--save`): the table's rows with a built crossover ending each walk, as in landing 6, and
/// now; the lines whose way differs on opening; and each stored way the old check and the new one judge differently.
#[test]
#[ignore]
fn t8370_count() {
    use crate::track::stubturn::{flip, Way, COUNT_NEW, COUNT_OLD};
    use std::sync::atomic::Ordering::Relaxed;
    let path = std::env::var("T6179_SAVE").expect("pass a save with --save");
    let run = move || {
        TrackApi::disable_reuse_check_for_timing();
        let load = |old: bool| {
            COUNT_OLD.store(old, Relaxed);
            crate::track::wasm::mend::mend_tests::load_real(&path).expect("the save")
        };
        let ways = |a: &TrackApi| -> Vec<_> {
            let net = &a.w.net;
            (0..net.line_path.len() as u32)
                .map(|l| net.line_ok(l).then(|| (net.line_path(l).to_vec(), net.back_path(l), a.line_broken(l))))
                .collect()
        };
        let before = ways(&load(true));
        let a = load(false);
        let (net, after) = (&a.w.net, ways(&a));
        let rows = [true, false].map(|old| {
            COUNT_OLD.store(old, Relaxed);
            net.compile_stub_turns().rows()
        });
        println!("table rows: {} as in landing 6, {} now ({:+.1}%)", rows[0], rows[1], 100.0 * (rows[1] as f64 / rows[0] as f64 - 1.0));
        let moved: Vec<usize> = (0..before.len().max(after.len())).filter(|&l| before.get(l) != after.get(l)).collect();
        println!("lines whose way differs on opening: {} of {} {moved:?}", moved.len(), after.iter().flatten().count());
        // X a single, W against its track's way, B both ways, O its own way; a turn is |, a station it passes *
        let kind = |p: PathEntry| {
            if net.track_of(p).is_none() { 'W' } else if net.way_onto(Way::Own, p) == Some(Way::Over) { 'X' } else if net.track_of(flip(p)).is_some() { 'B' } else { 'O' }
        };
        let (mut same, mut single, mut other) = (0, 0, 0);
        let mut asked = None;
        for (l, (out, back, broken)) in after.iter().enumerate().filter_map(|(l, x)| Some((l, x.as_ref()?))) {
            let mut paths: Vec<(&str, Vec<PathEntry>)> = vec![("out", out.clone())];
            paths.extend(back.clone().map(|b| ("back", b)));
            for k in 0..paths.len() {
                // (a loop's join, as the line check looks at it)
                let path = &paths[k].1;
                if path.is_empty() || net.path_nodes(path[0]).0 != net.path_nodes(*path.last().unwrap()).1 {
                    continue;
                }
                if let Some(i) = path.iter().position(|&p| net.track_of(p).is_some()) {
                    let round = [&path[i..], &path[..=i]].concat();
                    paths.push(("round", round));
                }
            }
            for (what, path) in paths {
                let (old, new) = (net.stubs_use_single(path.iter().rev().copied()), net.ways_hold(path.iter().copied()));
                if old == new {
                    same += 1;
                    continue;
                }
                // where the new check stops: the first entry the way may not go on to, or the end
                let stop = (1..=path.len()).find(|&k| net.way_onto(Way::Own, path[0]).and_then(|w| net.way_along(w, path[0], path[1..k].iter().copied())).is_none());
                let way = |k: usize| net.way_onto(Way::Own, path[0]).and_then(|w| net.way_along(w, path[0], path[1..k].iter().copied()));
                let two = old && stop.is_some_and(|k| way(k - 1) == Some(Way::Crossed) && kind(path[k - 1]) == 'X');
                if two { single += 1 } else { other += 1 }
                let at = stop.map_or(path.len(), |k| k - 1);
                let mut text = String::new();
                for k in at.saturating_sub(12)..path.len().min(at + 5) {
                    if k > 0 {
                        let n = net.path_nodes(path[k - 1]).1;
                        text += if net.turns_back(path[k - 1], path[k]) { "|" } else if net.platform_len(n) > 0 { "*" } else { "-" };
                    }
                    if k == at {
                        text += ">";
                    }
                    text += &format!("{}{}", kind(path[k]), path_edge(path[k]));
                }
                println!("line {l}{} {what}: old {old}, new {new}, {} at {at} of {}: {text}", if *broken { " (stopped)" } else { "" }, if two { "single to single" } else { "OTHER" }, path.len());
                if !two && asked != Some(l) {
                    asked = Some(l);
                    let ends = net.line_runs(l as u32).each_ref().map(|r| {
                        r.last().map_or(String::new(), |s| format!("{} {}", net.station_name(s.node), if s.picked() { "pinned to one platform" } else if s.is_pinned() { "pinned to a list" } else { "auto" }))
                    });
                    COUNT_NEW.store(true, Relaxed);
                    let input = crate::track::net::CycleInput::line(net, l as u32, crate::track::net::View::Planned);
                    let found = input.and_then(|x| net.route_cycle(&x.runs()));
                    COUNT_NEW.store(false, Relaxed);
                    let says = found.map_or("no way found, though there may be one: the search meets the new rule only at its end".to_string(), |c| format!("a way the new rule takes, {:.0} s round", c.cost_s));
                    println!("    ends: {}; the route searched anew: {says}", ends.join(", "));
                }
            }
        }
        println!("stored ways: {same} judged the same, {single} single to single, {other} OTHER");
    };
    std::thread::Builder::new().stack_size(256 << 20).spawn(run).unwrap().join().unwrap();
}

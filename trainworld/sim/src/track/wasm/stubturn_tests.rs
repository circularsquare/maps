//! T-5415 Stage 1 (`T-5415a`): Option B stub turns (`stubturn.rs`) on one-way double track: built from drawn
//! crossovers, run by the route search and the line check, read by the path readers and capacity.

use super::*;
use crate::track::net::{path_dir, path_edge, path_key, path_part, Candidate, Candidates, Cycle, CycleRuns, Network, PathEntry, Proposal, TurnCosts};
pub(crate) use crate::track::wasm::test_util::{api_no_auto as api, draw_xo, edge_at};
use crate::track::wasm::test_util::{auto_off, scenes, place_of};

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
fn t8476_turn_beside_another_pair() {
    use crate::track::wasm::test_util::place;
    fn quad(other: Option<f64>, first: bool) -> (TrackApi, [u32; 2]) {
        let mut a = scenes::straight(4, 20000.0, &[]).a;
        a.set_cash(1e12);
        if let Some(x) = other.filter(|_| first) {
            place(&mut a, x, 14.0, 300, "West");
        }
        let end = place(&mut a, 153.0, -14.0, 300, "East");
        if let Some(x) = other.filter(|_| !first) {
            place(&mut a, x, 14.0, 300, "West");
        }
        let start = place(&mut a, 19000.0, -14.0, 300, "North");
        (a, [start, end])
    }
    #[track_caller]
    fn line(a: &mut TrackApi, stops: &[u32]) -> u32 {
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        let l = a.new_line_id();
        assert_eq!(a.set_line_with_trains(l, stops, 6, 6, 6, 8, 255, "L".into()), 0, "{}", a.issues());
        assert!(!a.line_broken(l) && a.w.net.check_line(l).is_ok(), "{:?}", a.w.net.check_line(l));
        assert!(!a.w.net.line_path(l).is_empty() && a.w.net.back_path(l).is_some_and(|back| !back.is_empty()));
        l
    }
    let planned = |other, first| {
        let (mut a, stops) = quad(other, first);
        a.set_auto_crossovers(true);
        line(&mut a, &stops);
        let net = &a.w.net;
        (0..net.edge_count() as u32).filter(|&e| net.is_crossover_single(e)).count()
    };
    let base = planned(None, false);
    assert!(base > 0);
    for x in [153.0, 203.0, 303.0] {
        for first in [false, true] {
            assert_eq!(planned(Some(x), first), base, "West at {x}, first {first}");
        }
    }

    fn manual(other: Option<f64>) -> (TrackApi, [u32; 2], u32) {
        let (mut a, stops) = quad(other, false);
        auto_off(&mut a);
        let xo = draw_xo(&mut a, 1100.0, -2.0, 1250.0, -6.0);
        draw_xo(&mut a, 1450.0, 6.0, 1600.0, 2.0);
        draw_xo(&mut a, 18750.0, -6.0, 18600.0, -2.0);
        (a, stops, xo)
    }
    let (mut a, stops, _) = manual(Some(153.0));
    line(&mut a, &stops);

    let (mut a, stops, _) = manual(None);
    let l = line(&mut a, &stops);
    place(&mut a, 203.0, 14.0, 300, "West");
    for built in [false, true] {
        if built {
            assert_eq!(a.construct_all(), 0, "{}", a.issues());
        }
        assert!(a.w.net.line_constructed(l) && !a.line_broken(l) && a.w.net.check_line(l).is_ok());
    }

    let (mut a, stops, _) = manual(None);
    place(&mut a, 600.0, -14.0, 300, "Between");
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert!(cycle(&a, &stops).is_none());

    let (mut a, stops, xo) = manual(Some(203.0));
    place(&mut a, 600.0, 14.0, 300, "West 2");
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert!(cycle(&a, &stops).is_some());
    assert_eq!(a.remove_station(stops[1]), 0, "{}", a.issues());
    assert_eq!(a.delete_edge(xo), 0, "{}", a.issues());

    let planned_xos = |net: &Network| {
        (0..net.edge_count() as u32).filter(|&e| net.is_crossover_single(e) && !net.edge_built[e as usize]).collect::<Vec<_>>()
    };
    for (panel, auto) in [(false, true), (true, true), (false, false)] {
        let (mut a, stops, _) = manual(Some(750.0));
        let l = line(&mut a, &stops);
        let west = scenes::station_named(&a, "West");
        let running = |a: &TrackApi| {
            assert!(a.w.net.line_constructed(l) && !a.line_broken(l) && a.w.net.check_line(l).is_ok(), "panel {panel}, auto {auto}: {:?}", a.w.net.check_line(l));
        };
        a.set_auto_crossovers(auto);
        a.w.net.auto_turnbacks = auto;
        if panel {
            for slot in [2, 3] {
                let e = a.w.net.home_of(west).unwrap().0;
                let key = a.w.net.edge_recs[e as usize].recs()[slot].key;
                let right = a.station_picture(west)[0];
                assert_eq!(a.add_station_platform(west, key, right, u8::from(slot == 2), u8::from(slot == 3)), 0, "{}", a.issues());
            }
        } else {
            assert_eq!(place(&mut a, 750.0, -14.0, 300, "West"), west);
        }
        assert!(a.w.net.has_blueprint_platforms(west));
        running(&a);
        if auto {
            let net = &a.w.net;
            let planned = planned_xos(net);
            assert_eq!(planned.len(), 1, "panel {panel}");
            let xo = planned[0] as usize;
            for n in [net.edge_a[xo], net.edge_b[xo]] {
                assert!((153.0..750.0).contains(&net.node_x[n as usize]));
            }
            assert_eq!(a.construct(&[], &[west]), 0, "{}", a.issues());
            running(&a);
            assert!(a.w.net.edge_built[xo]);
            assert_eq!(a.remove_station(west), 0, "{}", a.issues());
            running(&a);
        }
    }

    let mut left = vec![];
    for edit in ["panel", "station", "drag"] {
        let (mut a, stops, _) = manual(Some(750.0));
        let l = line(&mut a, &stops);
        let west = scenes::station_named(&a, "West");
        a.set_auto_crossovers(true);
        a.w.net.auto_turnbacks = true;
        assert_eq!(place(&mut a, 750.0, -14.0, 300, "West"), west);
        assert_eq!(planned_xos(&a.w.net).len(), 1);
        let key = |a: &TrackApi, slot: usize| {
            let e = a.w.net.home_of(west).unwrap().0;
            a.w.net.edge_recs[e as usize].recs()[slot].key
        };
        let platform = |a: &TrackApi, slot| {
            let k = key(a, slot);
            a.w.net.node_platforms(west).find(|(_, p)| matches!(p.at(), Some(crate::track::net::PlatformAt::On { key, .. }) if key == k)).unwrap().0.0
        };
        let remove = |a: &mut TrackApi, slot| {
            assert_eq!(a.set_platform_edges(west, platform(a, slot), a.station_picture(west)[0], 0, 0), 0, "{}", a.issues());
        };
        if edit == "station" {
            assert_eq!(a.remove_station(west), 0, "{}", a.issues());
        } else {
            remove(&mut a, 3);
            if edit == "drag" {
                remove(&mut a, 1);
                assert_eq!(planned_xos(&a.w.net).len(), 1);
                assert_eq!(a.move_platform(west, platform(&a, 2), key(&a, 1), a.station_picture(west)[0], 0, 1), 0, "{}", a.issues());
            } else {
                remove(&mut a, 2);
            }
        }
        assert!(a.w.net.line_constructed(l) && !a.line_broken(l) && a.w.net.check_line(l).is_ok(), "{edit}");
        if !planned_xos(&a.w.net).is_empty() {
            left.push(edit);
        }
    }
    assert!(left.is_empty(), "unused planned crossover after {left:?}");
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
    assert_eq!(a.set_edges_oneway(&[second], &[1]), 0, "{}", a.issues());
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
    the_rule_on_every_run_the_steps_offer();
    a_run_owes_its_crossover_until_its_own_track();
    a_shunt_keeps_the_rule_over_all_its_legs();
    a_lap_closes_as_it_set_out();
    the_router_and_the_line_check_agree();
    an_old_save_moves_a_line_off_a_refused_way();
    a_line_with_a_drawn_stop_runs_once_it_is_built();
    a_stand_ins_trains_start_anew_where_they_stand();
    each_crossover_a_line_lays_passes_its_check();
    no_line_runs_from_crossover_to_crossover();
    a_crossover_on_both_ways_track_takes_no_turn();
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
                        assert!(net.ways_hold(&on, [&[]; 2]), "{stations:?} {first} {second}: {on:?}");
                    } else {
                        assert!(!net.ways_hold(&on, [&[]; 2]), "{stations:?} {first} {second}: from one crossover to the other with no turn");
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
            assert_eq!(a.accept_crossover_offer(), 0, "{}", a.issues());
        }
    }
    a.finalize_line_crossovers(l);
    a.construct_all();
    a.w.settle_owed();
    draw(&mut a, 4832.0, -2.0, 2.0);
    // (a search compares its price with the found trip's as the line check measures it)
    (0..4).for_each(|key| _ = a.w.net.on_platform_alone(l, 0, 1 << key, &a.w.net.edit_from(l)));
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
    // (the platform's one circle is its track's own arrow)
    let arrow = 1 - side;
    let circle = |rows: Vec<f64>, side: u8| rows.chunks_exact(7).any(|r| (r[0] as u32, r[1] as u8, r[4] as u8) == (es, side, place));
    let before = route(&a);
    let at = a.w.net.line_runs(l)[0].iter().position(|s| s.node == es).unwrap();
    assert_eq!(a.take_place(l, place_of(&a, l, 0, at as u32)), 0, "{}", a.issues());
    assert!(a.w.net.line_runs(l).iter().flatten().all(|s| s.node != es), "E taken off");
    assert!(circle(a.line_platforms(l), arrow) && !circle(a.line_platforms(l), side) && circle(a.line_platforms_against(l), side), "E's platform still offered");
    let hover = a.platform_reach_at(l, es, arrow, place as u32, true);
    assert_eq!(hover[2], 1.0, "the hover offers it: {hover:?}");
    assert_eq!(a.platform_stop(l, es, arrow as u32, place as u32), 0, "{}", a.issues());
    assert!(!a.line_broken(l));
    assert_eq!(route(&a), before);
    assert!(a.w.net.line_runs(l)[0].iter().any(|s| (s.node, s.side, s.place) == (es, side, Some(place))), "{:?}", a.w.net.line_runs(l));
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

/// Every run of up to nine pieces over the steps trains have on `net`, from where a train sets out: as X for a single, W for
/// track against its way, B for both-ways track beside other track, O for its own way beside other track, with | for a turn
/// and * for a station that ends a run.
fn runs_as_kinds(net: &Network) -> std::collections::BTreeMap<String, bool> {
    use crate::track::net::{ShuntRule, StepKind, StepRules, View};
    use crate::track::shunt::FarTurn;
    const SHUNT_M: f64 = 60.0;
    let kind = |p: PathEntry| match () {
        _ if net.track_of(p).is_none() => 'W',
        _ if net.line_slots(path_edge(p), false).len() == 1 => 'X',
        _ if net.track_of(crate::track::stubturn::flip(p)).is_some() => 'B',
        _ => 'O',
    };
    let mut out = std::collections::BTreeMap::new();
    let first = (0..net.edge_count() as u32).filter(|&e| net.edge_ok(e)).flat_map(|e| net.piece_tracks(e).collect::<Vec<_>>());
    let mut open: Vec<(Vec<PathEntry>, String)> = first.flat_map(|t| [0, 1].map(|d| net.track_entry(t, d)))
        .flat_map(|p| net.windows_ahead(p).collect::<Vec<_>>()).filter(|&p| net.entry_track(p).is_some()).map(|p| (vec![p], kind(p).to_string())).collect();
    while let Some((path, kinds)) = open.pop() {
        let p = *path.last().unwrap();
        // (setting out anew)
        let holds = net.ways_along(path[0], path[1..].iter().copied(), [&[]; 2])[net.way_turned(path[0]) as usize].is_some_and(|way| way.clear().is_some());
        assert_eq!(*out.entry(kinds.clone()).or_insert(holds), holds, "{kinds}");
        // (its own one-way track ends a run)
        if path.len() >= 9 || kinds.len() > 1 && kinds.ends_with('O') {
            continue;
        }
        let shunts = net.shunts_from(p).filter_map(|h| {
            let mut legs = net.shunt_walk(h, SHUNT_M, &[], |_| false)?.0;
            legs.extend(legs.clone().into_iter().rev().map(|h| net.shunt_back(h).unwrap()));
            Some(legs)
        });
        let shunts: Vec<Vec<PathEntry>> = shunts.collect();
        // (the router takes a shunt as one step)
        for way in net.ways_on(p) {
            let rules = StepRules {
                may_turn: false, shunt: Some(ShuntRule { slot: 0, shunt_m: SHUNT_M, stops: &[] }), from_shunt: false, way,
                stops: [&[]; 2],
                far: FarTurn { shunt_m: SHUNT_M, tram: false, mirror: &[] }, view: View::AsBuilt.with_pick(TrainType::Train),
            };
            let mut took = vec![];
            net.train_steps(&mut Default::default(), p, rules, |s| if matches!(s.kind, StepKind::Shunt { .. }) { took.push((s.q, s.way)) });
            let mut may: Vec<_> = shunts.iter().filter_map(|legs| Some((*legs.last().unwrap(), net.ways_along(p, legs.iter().copied(), [&[]; 2])[way as usize]?))).collect();
            took.sort_unstable();
            may.sort_unstable();
            assert_eq!(took, may, "{kinds} shunting as {way:?}");
        }
        let steps = net.moves_from(p).chain(net.turns_from(p)).map(|x| x.0).chain(net.stub_from(p)).chain(net.stub_shunt_out(p)).map(|q| vec![q]);
        let mut next: Vec<Vec<PathEntry>> = steps.chain(shunts).collect();
        next.sort_unstable();
        next.dedup();
        for legs in next {
            let (mut path, mut kinds) = (path.clone(), kinds.clone());
            for q in legs {
                let p = *path.last().unwrap();
                kinds.push_str(if net.turns_back(p, q) { "|" } else if net.at_station(p) { "*" } else { "" });
                kinds.push(kind(q));
                path.push(q);
            }
            open.push((path, kinds));
        }
    }
    out
}

/// The rule on every run the steps offer between two crossovers with stations beyond them, both-ways track lying before,
/// between or after the track against its way: said here once more, from the kinds alone.
fn the_rule_on_every_run_the_steps_offer() {
    use crate::track::wasm::crossovers::turns::turns_tests::jointed_double;
    for (both_ways, drawn, kinds) in [
        (&[][..], false, &[("XWWWWWX", false), ("XWWWWWWW|O", true), ("O|WX", true)][..]),
        (&[], true, &[("XWWWWWWX", false)]),
        (&[0], false, &[("XBWWWWX", false)]),
        (&[4], false, &[("XWWWWBX", false)]),
        (&[0, 1], false, &[("XBBWWWX", false), ("XBBWWWWW|O", true)]),
        (&[3, 4], false, &[("XWWWBBX", false)]),
        (&[0, 1, 3], false, &[("XBBWBWX", false), ("XBBWBWWW|O", true)]),
    ] {
        let mut a = jointed_double(&[0.0, 300.0, 350.0, 450.0, 480.0, 1000.0], both_ways);
        station(&mut a, 100.0, "P");
        station(&mut a, 680.0, "Q");
        draw_xo(&mut a, 200.0, -2.0, 260.0, 2.0);
        draw_xo(&mut a, 500.0, 2.0, 560.0, -2.0);
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        if drawn {
            let x = station(&mut a, 400.0, "Drawn");
            assert!(!a.w.net.station_built(x));
        }
        let runs = runs_as_kinds(&a.w.net);
        for (run, holds) in &runs {
            let by_hand = run.split(['|', '*', 'O']).all(|run| {
                let parts: Vec<&str> = run.split('X').collect();
                parts.iter().enumerate().all(|(i, part)| !part.contains('W') || (i > 0) != (i + 1 < parts.len()))
            });
            assert_eq!(*holds, by_hand, "{both_ways:?} {run}");
        }
        for (run, holds) in kinds {
            assert_eq!(runs.get(*run), Some(holds), "{both_ways:?} drawn {drawn}: {run} in {:?}", runs.keys().filter(|x| x.starts_with(&run[..3])).collect::<Vec<_>>());
        }
    }
}

/// The rule on a chain no turn offers here, asked entry by entry: a train turns, runs against its track's way, over both-ways track
/// and on along another track's own way. A crossover after that comes too late.
fn a_run_owes_its_crossover_until_its_own_track() {
    let mut a = crate::track::wasm::crossovers::turns::turns_tests::jointed_double(&[0.0, 500.0, 700.0, 1500.0], &[1]);
    draw_xo(&mut a, 1000.0, -2.0, 1100.0, 2.0);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let net = &a.w.net;
    let x_of = |n: u32| net.node_x[n as usize];
    // the entry at `x` on the track keyed `key` (0 for westbound trains, 1 for eastbound)
    let on = |e: u32, key: u8, east: bool| {
        let t = net.piece_tracks(e).find(|&t| net.track(t).key == key).unwrap();
        [0, 1].map(|d| net.track_entry(t, d)).into_iter().find(|&p| (x_of(net.path_nodes(p).1) > x_of(net.path_nodes(p).0)) == east).unwrap()
    };
    let at = |x: f64, key: u8, east: bool| on(edge_at(&a, x), key, east);
    let single = (0..net.edge_count() as u32).find(|&e| net.edge_ok(e) && net.crossover(e).is_some()).unwrap();
    let start = [at(100.0, 0, false), at(100.0, 0, true), at(600.0, 0, true)];
    let (own, single) = (at(850.0, 1, true), on(single, 0, true));
    let its_way = [start[1], start[2], own].map(|p| net.track_of(p).is_some());
    assert!(net.turns_back(start[0], start[1]) && its_way == [false, true, true], "premise");
    let holds = |then: &[PathEntry]| net.ways_hold(&[&start[..], then].concat(), [&[]; 2]);
    assert!(!holds(&[own]) && !holds(&[own, single]), "onto its own track with nothing crossed");
    assert!(holds(&[single]) && holds(&[single, own]), "over a crossover");
}

/// Every kind of crossover a line lays for itself makes a way the line check takes: the train turns and crosses, crosses in
/// behind the platform and turns, crosses on its way, or crosses past its stop and turns there.
fn each_crossover_a_line_lays_passes_its_check() {
    use crate::track::net::Place;
    use crate::track::wasm::test_util::{ends, free};
    // (a station's platforms: beside both tracks, or beside the one at `y` alone)
    let place = |a: &mut TrackApi, (x, len, y): (f64, u16, Option<f64>)| {
        a.set_station_one(&y.map_or(vec![], |y| vec![x, y]));
        assert_eq!(a.add_station(3, edge_at(a, x), x, 0.0, len, format!("S{x}")), 0, "{}", a.issues());
        a.set_station_one(&[]);
        node_near(a, x)
    };
    let w = (1500.0, 120, None);
    for (what, two_way, stations, laid) in [
        ("turn and cross", false, &[w, (3000.0, 120, None)][..], (Place::OnPart, [0, 1])),
        ("cross in and turn", false, &[w, (3000.0, 120, Some(2.0))], (Place::OnPart, [1, 0])),
        ("cross on the way", true, &[w, (3000.0, 120, Some(2.0)), (4500.0, 120, Some(-2.0))], (Place::OnPart, [0, 1])),
        ("cross past the stop and turn", false, &[w, (3000.0, 400, None)], (Place::PastStop(0), [1, 0])),
    ] {
        let mut a = double(6000.0, two_way);
        stations.iter().for_each(|&at| _ = place(&mut a, at));
        if matches!(laid.0, Place::PastStop(_)) {
            // (a station so close before the last one that no crossover fits between them, and a branch past it)
            place(&mut a, (2685.0, 200, None));
            let fork = [2.0, edge_at(&a, 3700.0) as f64, 3700.0, 0.0, 0.0];
            assert_eq!(a.add_route(&ends(fork, free(5500.0, 900.0)), &[], 2, false), 0, "{}", a.issues());
        }
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        let stops: Vec<u32> = stations.iter().map(|at| node_near(&a, at.0)).collect();
        let p = propose(&a, &stops).unwrap();
        let of = |place: Place| std::mem::discriminant(&place);
        assert!(p.laid.iter().any(|c| of(c.place) == of(laid.0) && [c.a_key, c.b_key] == laid.1), "{what}: {:?}", p.laid);
        a.set_auto_crossovers(true);
        let l = a.new_line_id();
        assert_eq!(a.set_line_with_trains(l, &stops, 4, 2, 0, 0, 0, "L".into()), 0, "{what}: {}", a.issues());
        for built in [false, true] {
            if built && !a.w.net.line_constructed(l) {
                assert_eq!(a.construct_all(), 0, "{}", a.issues());
            }
            assert!(a.w.net.check_line(l).is_ok() && !a.line_broken(l), "{what}, built {built}: {:?}", a.w.net.check_line(l));
        }
        assert!((0..a.w.net.edge_count() as u32).any(|e| a.w.net.edge_ok(e) && a.w.net.crossover(e).is_some()), "{what}: laid");
    }
}

/// T-8370: a waypoint on a line's way west lies between two crossovers that lead onto the eastbound track and off it again. With
/// the waypoint there the line has no way, also where a station's branch leaves between the two or a station is drawn there.
fn no_line_runs_from_crossover_to_crossover() {
    use crate::track::wasm::crossovers::turns::turns_tests::jointed_double;
    use crate::track::wasm::test_util::{at_node, ends, free, scenes};
    for (branch, near) in [(true, 2280.0), (false, 2280.0), (false, 1700.0)] {
        let mut a = jointed_double(&[0.0, 2050.0, 4000.0], &[]);
        let stops = [station(&mut a, 400.0, "W"), station(&mut a, 3600.0, "E")];
        station(&mut a, near, "Near");
        if branch {
            let joint = node_near(&a, 2050.0);
            assert_eq!(a.add_route(&ends(at_node(&a, joint), free(1750.0, -150.0)), &[], 2, false), 0, "{}", a.issues());
            let e = scenes::piece_near(&a, 1900.0, -75.0);
            assert_eq!(a.add_station(3, e, 1900.0, -75.0, 60, "Branch".into()), 0, "{}", a.issues());
        }
        // (the line turns past its last stops)
        for [x0, y0, x1] in [[100.0, 2.0, 200.0], [3900.0, -2.0, 3800.0], [2150.0, 2.0, 2080.0], [1930.0, -2.0, 1860.0]] {
            draw_xo(&mut a, x0, y0, x1, -y0);
        }
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        if !branch {
            station(&mut a, 2000.0, "Drawn");
        }
        for (key, found) in [(0, true), (1, false)] {
            assert_eq!(by_waypoint(&a, stops, 1945.0, key).is_some(), found, "branch {branch}, a station at {near}, the waypoint on track {key}");
        }
    }
}

/// The built way of trains between `stops` that pass `x` on the track keyed `key` on their way back.
fn by_waypoint(a: &TrackApi, stops: [u32; 2], x: f64, key: u8) -> Option<Cycle> {
    let net = &a.w.net;
    let e = edge_at(a, x);
    let vias = [(0, (e, key, (net.project(e, x, 0.0).0 * 10.0) as u32))];
    net.route_cycle(&CycleRuns {
        runs: [&stops, &[stops[1], stops[0]]], vias: [&[], &vias], one_way: false, tram: false, motion: Default::default(), line: None,
        turn_s: TurnCosts { terminus_s: 180.0, dwell_s: 30.0 }, exact: [&[], &[]], lap: Default::default(), no_partway: false, is_exact: false,
        view: crate::track::net::View::AsBuilt, own: [&[], &[]],
    })
}

/// T-8370: trains turn at a platform on track that runs both ways and come back over a crossover on the one-way track before it.
/// One more crossover built between the two, either way round and with a station within its reach, takes that way from no train.
fn a_crossover_on_both_ways_track_takes_no_turn() {
    use crate::track::wasm::crossovers::turns::turns_tests::jointed_double;
    for y in [-2.0, 2.0] {
        let mut a = jointed_double(&[0.0, 2400.0, 3000.0], &[1]);
        let stops = [station(&mut a, 400.0, "W"), station(&mut a, 2700.0, "R")];
        station(&mut a, 2130.0, "Next");
        draw_xo(&mut a, 100.0, 2.0, 200.0, -2.0);
        draw_xo(&mut a, 2300.0, -2.0, 2230.0, 2.0);
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        // (the waypoint is on the track against its way before the further crossover)
        let way = |a: &TrackApi| by_waypoint(a, stops, 2350.0, 1).map(|c| c.cost_s);
        let was = way(&a);
        assert!(was.is_some(), "premise");
        draw_xo(&mut a, 2600.0, y, 2530.0, -y);
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        assert!(way(&a).is_some_and(|s| s <= was.unwrap() + 1e-3), "{y}: {was:?}, then {:?}", way(&a));
    }
}

/// The rule on shunts over several short pieces, each as the router takes it, in one step, and leg by leg (`runs_as_kinds`):
/// over both-ways track and on along track whose way back is against it, and in over a single first.
fn a_shunt_keeps_the_rule_over_all_its_legs() {
    use crate::track::tests::{edge, node, single, world};
    use crate::track::wasm::crossovers::turns::turns_tests::jointed_double;
    let mut a = jointed_double(&[0.0, 300.0, 600.0, 640.0, 700.0, 1100.0], &[2]);
    draw_xo(&mut a, 500.0, 2.0, 580.0, -2.0);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let mut w = world();
    let [west, switch, joint, east] = [-240.0, 0.0, 40.0, 600.0].map(|x| node(&mut w, x, 0.0, 0));
    edge(&mut w, west, switch, &[], 0).unwrap();
    single(&mut w, switch, joint, &[], 0).unwrap();
    edge(&mut w, joint, east, &[], 0).unwrap();
    for (net, kinds) in [
        (&a.w.net, &[("OOB|BW", false), ("OOB|BWX", true), ("OOB|BWXO", true)][..]),
        (&w.net, &[("OXO|WXO", true)]),
    ] {
        let runs = runs_as_kinds(net);
        for (run, holds) in kinds {
            assert_eq!(runs.get(*run), Some(holds), "{run} in {:?}", runs.keys().collect::<Vec<_>>());
        }
    }
}

/// T-8370: a trip closes with its run standing as it set out. So does a loop line whose trains leave their first stop against the
/// track's way, over both-ways track and only then a crossover, and a circle from a stop only drawn on built both-ways track,
/// that comes round to it off a single.
fn a_lap_closes_as_it_set_out() {
    use crate::track::net::{LapMode, Tracks};
    use crate::track::wasm::crossovers::turns::turns_tests::jointed_double;
    let mut a = jointed_double(&[0.0, 600.0, 900.0, 4000.0], &[1]);
    let stops = [station(&mut a, 300.0, "S"), station(&mut a, 3000.0, "E")];
    draw_xo(&mut a, 930.0, 2.0, 1010.0, -2.0);
    draw_xo(&mut a, 2700.0, -2.0, 2600.0, 2.0);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &[stops[0], stops[1], stops[0]], 4, 2, 0, 0, 0, "L".into()), 0, "{}", a.issues());
    let net = &a.w.net;
    let path = net.line_path(l);
    let crossed = path.iter().position(|&p| net.crossover(path_edge(p)).is_some());
    assert!(wrong_way(net, path[0]) && net.track_of(path[1]).is_some() && crossed > Some(1), "premise");
    assert!(net.check_line(l).is_ok() && a.line_running(l), "{}", a.line_issue(l));

    let (mut w, n, e) = crate::track::tests::triangle_ab(Tracks::new(2));
    for node in [n[0], n[1]] {
        w.apply(crate::track::world::Op::Station { node, data: None }).unwrap();
    }
    let mut a = TrackApi::of_world(w);
    assert_eq!(a.set_tracks_way(&[e[0], e[0]], &[0, 1], &[3, 3]), 0, "{}", a.issues());
    let drawn = station(&mut a, 1500.0, "Drawn");
    assert!(!a.w.net.station_built(drawn) && a.w.net.edge_built[e[0] as usize], "premise");
    let mut circles = vec![];
    for lap in [[drawn, n[2], drawn], [n[2], drawn, n[2]]] {
        let mut b = api();
        assert!(b.load(&a.save()));
        circles.push((b, lap));
    }
    // (and from one drawn where built track ends and only drawn track goes on, which trains set out on)
    use crate::track::tests::{edge_with, node, single, station_data, world};
    let mut w = world();
    let [west, joint, east, north] = [(0.0, 0.0), (1500.0, 0.0), (3000.0, 0.0), (1500.0, 3000.0)].map(|(x, y)| node(&mut w, x, y, 0));
    let doubles = [(west, joint, true), (joint, east, false)].map(|(a, b, built)| edge_with(&mut w, a, b, &[], 0, Tracks::new(2), built).unwrap());
    let on = single(&mut w, east, north, &[(5000.0, 0.0), (5000.0, 3000.0)], 0).unwrap();
    single(&mut w, north, west, &[(-2000.0, 3000.0), (-2000.0, 0.0)], 0).unwrap();
    crate::track::tests::station(&mut w, north, 200);
    let data = crate::track::net::StationData { built: false, ..station_data(joint, 200) };
    w.apply(crate::track::world::Op::Station { node: joint, data: Some(data) }).unwrap();
    let mut a = TrackApi::of_world(w);
    let [slots, ways] = [[0, 1, 0, 1], [3; 4]];
    assert_eq!(a.set_tracks_way(&[doubles[0], doubles[0], doubles[1], doubles[1]], &slots, &ways), 0, "{}", a.issues());
    assert_eq!(a.set_edges_oneway(&[on], &[1]), 0, "{}", a.issues());
    assert_eq!(doubles.map(|e| a.w.net.edge_built[e as usize]), [true, false], "premise");
    circles.push((a, [joint, north, joint]));
    for (a, lap) in circles {
        let c = CycleRuns {
            runs: [&lap, &[]], vias: [&[], &[]], one_way: true, tram: false, motion: Default::default(), line: None,
            turn_s: TurnCosts { terminus_s: 180.0, dwell_s: 30.0 }, exact: [&[], &[]], lap: LapMode::Circle, no_partway: false,
            is_exact: false, view: crate::track::net::View::Planned, own: [&[], &[]],
        };
        let lap = a.w.net.route_cycle(&c).map(|c| c.runs[0].clone());
        assert!(lap.is_some_and(|lap| a.w.net.ways_hold(&lap, c.runs)), "from {}", a.w.net.station_name(c.runs[0][0]));
    }
}

/// The router and the line check agree on trips between two stops: whatever the router finds holds, and where a trip that turns
/// only at the two stops holds, the router finds one. P only drawn gives the answer it does built, and Construct stops no trip.
fn the_router_and_the_line_check_agree() {
    use crate::track::wasm::crossovers::turns::turns_tests::jointed_double;
    let (mut found, mut none) = (0, 0);
    for both_ways in [&[][..], &[0, 1], &[1, 2, 3], &[0, 1, 2, 3, 4]] {
        for crossovers in [&[][..], &[(200.0, -2.0)], &[(200.0, 2.0)], &[(500.0, 2.0)], &[(500.0, -2.0)], &[(200.0, -2.0), (500.0, 2.0)]] {
            let [with, without] = [true, false].map(|built| {
                let mut a = jointed_double(&[0.0, 300.0, 350.0, 450.0, 480.0, 1000.0], both_ways);
                station(&mut a, 680.0, "Q");
                if built {
                    station(&mut a, 100.0, "P");
                }
                for &(x, y) in crossovers {
                    draw_xo(&mut a, x, y, x + 60.0, -y);
                }
                assert_eq!(a.construct_all(), 0, "{}", a.issues());
                let p = if built { node_near(&a, 100.0) } else { station(&mut a, 100.0, "P") };
                let stops = [p, node_near(&a, 680.0)];
                let what = format!("both ways {both_ways:?}, crossovers {crossovers:?}, P built {built}");
                let holds = |lap: &[PathEntry]| a.w.net.ways_hold(lap, [&stops, &[]]);
                let trip = cycle(&a, &stops);
                assert!(trip.as_ref().is_none_or(|c| holds(&c.runs.concat())), "{what}");
                assert_eq!(trip.is_some(), trips(&a.w.net, stops).any(|lap| holds(&lap)), "{what}: the router finds a trip, and the check holds one");
                if trip.is_some() {
                    let l = a.new_line_id();
                    assert_eq!(a.set_line_with_trains(l, &stops, 4, 2, 0, 0, 0, "L".into()), 0, "{what}: {}", a.issues());
                    assert!(a.w.net.check_line(l).is_ok() && !a.line_broken(l), "{what}");
                    assert_eq!(a.construct_all(), u32::from(built), "{what}: {}", a.issues());
                    assert!(!a.line_broken(l), "{what}: {}", a.line_issue(l));
                }
                trip.is_some()
            });
            assert_eq!(with, without, "both ways {both_ways:?}, crossovers {crossovers:?}: P built, and only drawn");
            *if with { &mut found } else { &mut none } += 1;
        }
    }
    assert!(found > 0 && none > 0, "premise: {found} {none}");
}

/// Every round trip by the steps of trains that turn at `stops` alone and run on no entry twice.
fn trips(net: &Network, stops: [u32; 2]) -> impl Iterator<Item = Vec<PathEntry>> + '_ {
    let ends = move |p: PathEntry| net.path_nodes(p).1;
    let on = move |p: PathEntry| {
        let steps = net.moves_from(p).chain(net.turns_from(p)).map(|x| x.0).chain(net.stub_from(p));
        let mut on: Vec<PathEntry> = steps.filter(|&q| !net.turns_back(p, q) || stops.contains(&ends(p))).collect();
        on.sort_unstable();
        on.dedup();
        on
    };
    let mut open: Vec<Vec<PathEntry>> = net.cycle_starts(stops[0]).into_iter().map(|p| vec![p]).collect();
    std::iter::from_fn(move || loop {
        let path = open.pop()?;
        let next = on(path[path.len() - 1]);
        open.extend(next.iter().filter(|q| !path.contains(q)).map(|&q| [&path[..], &[q]].concat()));
        if next.contains(&path[0]) && ends(path[path.len() - 1]) == stops[0] && path.iter().any(|&p| ends(p) == stops[1]) {
            return Some(path);
        }
    })
}

/// T-8370: a save from before the rule holds a line whose way out or back runs from crossover to crossover against the track.
/// Opened, the line takes the way it may; one stored coming over a crossover and on against the track into its last station,
/// where it turns, stays on that.
fn an_old_save_moves_a_line_off_a_refused_way() {
    for out in [false, true] {
        let mut a = double(4000.0, false);
        let stops = [station(&mut a, 400.0, "W"), station(&mut a, 3600.0, "E")];
        for (x, name) in [(1700.0, "P"), (2310.0, "Q")] {
            station(&mut a, x, name);
        }
        // (the two partway lead westbound trains onto the other track and back, or eastbound ones)
        let y = if out { -2.0 } else { 2.0 };
        for [x0, y0, x1] in [[700.0, 2.0, 600.0], [3900.0, -2.0, 3800.0], [2150.0, y, 2080.0], [1930.0, -y, 1860.0]] {
            draw_xo(&mut a, x0, y0, x1, -y0);
        }
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        let l = a.new_line_id();
        assert_eq!(a.set_line_with_trains(l, &stops, 4, 2, 0, 0, 0, "L".into()), 0, "{}", a.issues());
        let way = |a: &TrackApi| [a.w.net.line_path(l).to_vec(), a.w.net.back_path(l).unwrap()];
        let was = way(&a);
        let net = &a.w.net;
        let x_of = |n: u32| net.node_x[n as usize].round();
        let last = &was[1][was[1].len() - 2..];
        assert!(net.crossover(path_edge(last[0])).is_some() && wrong_way(net, last[1]), "premise");
        // The refused way: the same, but for the stretch between the two crossovers partway.
        let single = |ends: (f64, f64)| {
            let mut all = (0..net.edge_count() as u32).filter(|&e| net.edge_ok(e) && net.crossover(e).is_some()).flat_map(|e| net.piece_tracks(e)).flat_map(|t| [0, 1].map(|d| net.track_entry(t, d)));
            all.find(|&p| (x_of(net.path_nodes(p).0), x_of(net.path_nodes(p).1)) == ends).unwrap()
        };
        let refused: Vec<PathEntry> = was[usize::from(!out)].iter().map(|&p| {
            let ends = (x_of(net.path_nodes(p).0), x_of(net.path_nodes(p).1));
            match (ends.0.min(ends.1), ends.0.max(ends.1)) {
                (1860.0, 1930.0) | (2080.0, 2150.0) => single(ends),
                (1930.0, 2080.0) => net.track_entry(net.piece_tracks(path_edge(p)).find(|&t| net.track(t).key != path_key(p)).unwrap(), path_dir(p)),
                _ => p,
            }
        }).collect();
        assert!(refused != was[usize::from(!out)], "premise");
        assert!((1..refused.len()).all(|k| net.steps_on(refused[k - 1], refused[k])), "premise: no step of it is refused");
        let opened = |a: &TrackApi, level: u32| {
            let mut b = api();
            b.set_load_level(level);
            assert!(b.load(&a.save()));
            b
        };
        let (before, now) = (crate::track::save::ONE_CROSSOVER_LEVEL - 1, crate::track::save::LEVEL);
        assert!(way(&opened(&a, before)) == was, "a way that keeps the rule stays");
        if out {
            let old = a.w.net.line_path[l as usize];
            a.w.net.line_path[l as usize] = a.w.net.paths.replace(old, &refused);
        } else {
            a.w.net.line_back[l as usize].as_mut().unwrap().path = refused;
        }
        // (opening any save finds a new way back; a way out waits for the step)
        assert_eq!(opened(&a, now).line_broken(l), out, "premise: the check refuses it");
        let b = opened(&a, before);
        assert!(b.line_running(l) && b.line_issue(l).is_empty() && way(&b) == was, "way out {out}: {}", b.line_issue(l));
    }
}

/// T-8370: a line with a drawn stop that has a route in blueprint has one after Construct, for the drawn stop counts as built for
/// it. Here S is drawn between the crossovers, and trains could use its other platform only by a way that breaks the rule once S is
/// built: on the way back it owes a crossover at S, on the way out it runs on against the track after S. So the click there
/// offers the crossover that is missing.
fn a_line_with_a_drawn_stop_runs_once_it_is_built() {
    use crate::track::wasm::crossovers::turns::turns_tests::jointed_double;
    for (out, crossovers) in [(false, &[(700.0, 2.0), (1400.0, -2.0), (2250.0, -2.0)][..]), (true, &[(700.0, 2.0), (2250.0, 2.0)])] {
        let mut a = jointed_double(&[0.0, 1000.0, 2400.0, 4000.0], &[1]);
        let [w, e] = [(500.0, "W"), (2700.0, "E")].map(|(x, name)| station(&mut a, x, name));
        for &(x, y) in crossovers {
            draw_xo(&mut a, x, y, x - 60.0, -y);
        }
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        let s = station(&mut a, 1800.0, "S");
        let l = a.new_line_id();
        assert_eq!(a.set_line_with_trains(l, &[w, s, e], 4, 2, 0, 0, 0, "L".into()), 0, "{}", a.issues());
        assert!(!a.line_broken(l), "{}", a.line_issue(l));
        let (_, side, place) = *a.w.net.line_plats(l).iter().find(|x| x.0 == s && x.1 == u8::from(!out)).unwrap();
        assert_eq!(a.platform_stop(l, s, side as u32, 1 - place as u32), 1);
        assert!(a.issue_text().contains("NeedCrossovers"), "{}", a.issues());
        assert_eq!(a.accept_crossover_offer(), 0, "{}", a.issues());
        let runs_there = |a: &TrackApi| assert!(a.w.net.line_plats(l).contains(&(s, side, 1 - place)) && !a.line_broken(l), "{}", a.line_issue(l));
        runs_there(&a);
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        runs_there(&a);
    }
}

/// T-8370: a train starts its run anew at the station it stops at, also where its line's stop is stored at another that stands in
/// for it (X, on track no train gets to). With S only drawn the line runs as it does with S built: not at all where
/// trains would come to S owing a crossover, and straight through where they cross before S and again after it.
fn a_stand_ins_trains_start_anew_where_they_stand() {
    use crate::track::runs::RunStop;
    use crate::track::wasm::crossovers::turns::turns_tests::jointed_double;
    use crate::track::net::LapMode;
    use crate::track::wasm::test_util::{ends, free};
    for (north_only, crossovers, runs) in [(false, &[(700.0, 2.0), (1400.0, -2.0)][..], false), (true, &[(500.0, -2.0), (700.0, 2.0), (2500.0, -2.0)], true)] {
        let at_s = |a: &mut TrackApi| {
            if !north_only {
                return station(a, 1800.0, "S");
            }
            let e = edge_at(a, 1800.0);
            assert_eq!(a.add_station_as(3, e, 1800.0, 0.0, 120, "S".into(), scenes::TEMPLATE_SINGLE, 1, 1800.0, 2.0), 0, "{}", a.issues());
            a.last_stations()[0]
        };
        let [built, drawn] = [true, false].map(|built| {
            let mut a = jointed_double(&[0.0, 1000.0, 2400.0, 4000.0], &[1]);
            let [w, e] = [(300.0, "W"), (2700.0, "E")].map(|(x, name)| station(&mut a, x, name));
            for &(x, y) in crossovers {
                draw_xo(&mut a, x, y, x - 60.0, -y);
            }
            assert_eq!(a.add_route(&ends(free(6000.0, 0.0), free(7000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
            let x = station(&mut a, 6500.0, "X");
            let of_x = a.construct_all();
            let s = at_s(&mut a);
            assert_eq!((of_x, if built { a.construct_all() } else { 0 }), (0, 0), "{}", a.issues());
            let node = if built { s } else { x };
            let at = |n: u32| if n == node { RunStop { serves: s, ..RunStop::auto(node) } } else { RunStop::auto(n) };
            let [out, back] = [[w, node, e], [e, node, w]];
            let exact = [out.map(at), back.map(at)];
            let trip = a.w.net.route_cycle(&CycleRuns {
                runs: [&out, &back], vias: [&[], &[]], one_way: false, tram: false, motion: Default::default(), line: None,
                turn_s: TurnCosts { terminus_s: 180.0, dwell_s: 30.0 }, exact: [&exact[0], &exact[1]], lap: LapMode::Either, no_partway: false,
                is_exact: false, view: crate::track::net::View::Planned, own: [&[], &[]],
            });
            assert!(trip.iter().flat_map(|c| &c.runs).all(|run| a.w.net.ways_hold(run, [&[w, s, e], &[]])), "S built {built}");
            trip.map(|c| c.cost_s.round())
        });
        assert!(built.is_some() == runs && drawn == built, "S built {built:?} s, S drawn {drawn:?} s");
    }
}

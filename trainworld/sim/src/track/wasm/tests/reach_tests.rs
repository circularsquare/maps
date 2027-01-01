use super::*;
use crate::track::wasm::test_util::{api_rich, auto_off, draw_xo, hover_is_click, scenes};

fn terminus_track(first: f64) -> (TrackApi, Vec<u32>) {
    let mut a = api_rich();
    let mut ends = free_at(0.0, 0.0, 0);
    ends.extend(free_at(first, 0.0, 0));
    assert_eq!(a.add_route(&ends, &[], 2, false), 0, "{}", a.issues());
    let mut drawn = a.route_pieces.clone();
    if first < 3000.0 {
        let mut next = vec![1.0, a.route_end() as f64, 0.0, 0.0, 0.0];
        next.extend(free_at(3000.0, 0.0, 0));
        assert_eq!(a.add_route(&next, &[], 2, false), 0, "{}", a.issues());
        drawn.extend_from_slice(&a.route_pieces);
    }
    (a, drawn)
}

#[test]
fn t6424_a_single_track_into_a_double_end_station_has_passing_tracks() {
    for two_way in [false, true] {
        let mut a = api_rich();
        let mut feeder = free_at(3000.0, 0.0, 0);
        feeder.extend(free_at(6000.0, 0.0, 0));
        assert_eq!(a.add_route(&feeder, &[], 1, false), 0, "{}", a.issues());
        let mid = a.w.net.edge_a[a.route_pieces[0] as usize];
        let mut dbl = free_at(0.0, 0.0, 0);
        dbl.extend([1.0, mid as f64, 3000.0, 0.0, 0.0]);
        assert_eq!(a.add_route(&dbl, &[], 2, false), 0, "{}", a.issues());
        let e = edge_under(&a, 40.0, 0.0);
        assert_eq!(a.add_station_as(3, e, 40.0, 0.0, 200, "End".into(), scenes::TEMPLATE_SIDE, 2, 40.0, 0.0), 0, "{}", a.issues());
        let n = a.last_stations()[0];
        if two_way {
            assert_eq!(a.set_tracks_way(&[e, e], &[0, 1], &[3, 3]), 0, "{}", a.issues());
        }
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        if two_way {
            assert_eq!(a.w.net.slot_ways(e), vec![3, 3]);
        }
        assert_eq!(a.station_passing_state(n), 2, "two_way={two_way}");
        assert!(a.passing_cost(&[n]).is_nan());
        assert_ne!(a.add_passing_tracks(&[n]), 0);
        assert_eq!(a.w.net.node_tracks(n), 2);
    }
}

#[test]
fn t6418_end_station_passing_tracks_count_once() {
    for built in [false, true] {
        let (mut a, _) = terminus_track(3000.0);
        let e = edge_under(&a, 40.0, 0.0);
        assert_eq!(a.add_station_as(3, e, 40.0, 0.0, 200, "End".into(), scenes::TEMPLATE_SIDE, 2, 40.0, 0.0), 0, "{}", a.issues());
        let n = a.last_stations()[0];
        if built {
            assert_eq!(a.construct_all(), 0, "{}", a.issues());
        }
        assert_eq!(a.station_passing_state(n), 0);
        assert!(a.passing_cost(&[n]).is_finite());
        assert_eq!(a.add_passing_tracks(&[n]), 0, "{}", a.issues());
        assert_eq!(a.station_passing_state(n), 1, "state after the first click");
        assert!(a.passing_cost(&[n]).is_nan());
        assert_ne!(a.add_passing_tracks(&[n]), 0);
        let home = a.w.net.anchor_of(n).unwrap().0;
        assert_eq!(a.w.net.piece_tracks(home).count(), 4);
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        assert_eq!(a.station_passing_state(n), 2);
        assert!(a.passing_cost(&[n]).is_nan());
        assert_ne!(a.add_passing_tracks(&[n]), 0);
    }
}

#[test]
fn t6315_click_short_of_a_loose_end_places_an_end_station() {
    for (first, x, pointer_x) in [(3000.0, 40.0, 40.0), (30.0, 60.0, 60.0), (3000.0, 0.0, -20.0)] {
        let (mut a, _) = terminus_track(first);
        let e = edge_under(&a, x, 0.0);
        let preview = a.preview_station_pick(e, x, 0.0, 200, scenes::TEMPLATE_SIDE, 2, pointer_x, 0.0);
        assert_eq!(preview[0], 1.0, "{}", a.issue_kinds());
        assert_eq!(a.add_station_as(3, e, x, 0.0, 200, "End".into(), scenes::TEMPLATE_SIDE, 2, pointer_x, 0.0), 0, "{}", a.issues());
        let n = a.nodes_info().chunks(10).find(|c| c[7] > 0.0).unwrap()[0] as u32;
        let (home, mid) = a.w.net.anchor_of(n).unwrap();
        let (_, end, covered) = a.w.net.loose_end_reached(home, mid, &a.w.net.anchor_keys(n, home), 104.0, false).unwrap();
        assert!(a.w.net.node_x[end as usize].abs() < 0.001 && (covered - 103.0).abs() < 0.001);
        if first == 3000.0 {
            assert!(((preview[4] + preview[6]) / 2.0 - mid).abs() < 0.001, "{preview:?} vs {mid}");
        }
        assert_eq!(a.undo(), 0);
        assert!(a.nodes_info().chunks(10).all(|c| c[7] == 0.0));
    }
}

#[test]
fn t6315_end_station_spans_a_short_piece_with_a_speed_limit() {
    let (mut a, drawn) = terminus_track(30.0);
    assert_eq!(a.set_edges_limit(&drawn[..1], 40), 0, "{}", a.issues());
    assert_eq!(a.add_station_as(3, drawn[0], 10.0, 0.0, 200, "S".into(), scenes::TEMPLATE_SIDE, 2, 10.0, 0.0), 0, "{}", a.issues());
    let n = a.last_stations()[0];
    assert_eq!(a.w.net.anchor_of(n).unwrap().0, drawn[1]);
    assert!((a.w.net.node_x[n as usize] - 103.0).abs() < 0.001);
    assert_eq!(a.edge_limits(), vec![drawn[0], 40]);
}

#[test]
fn t6315_bay_ghost_and_placement_choose_the_end_before_a_station_beside_it() {
    let (mut a, main) = terminus_track(4000.0);
    let y = -10.0 * a.w.net.k_at(0.0);
    assert_eq!(a.add_route(&[free(0.0, y), free(2060.0, y)].concat(), &[], 2, false), 0, "{}", a.issues());
    let bay = a.route_pieces[0];
    assert_eq!(a.add_station_as(3, main[0], 2000.0, 0.0, 200, "Main".into(), scenes::TEMPLATE_SIDE, 2, 2000.0, 0.0), 0, "{}", a.issues());
    let m = a.last_stations()[0];
    assert!(a.beside_level(bay, 2000.0, 200).is_some());
    let (at_b, end, distance) = a.bare_end_at(bay, 2000.0, 200).unwrap();
    assert!(at_b && end == a.w.net.edge_b[bay as usize] && (distance - 60.0).abs() < 0.001);
    let blocked = a.preview_station_pick(bay, 2000.0, y, 200, scenes::TEMPLATE_SIDE, 2, 2000.0, y);
    assert_eq!(blocked[0], 0.0);
    assert!(a.issue_kinds().contains("NoRoomToSpread"));
    assert!(((blocked[4] + blocked[6]) / 2.0 - 1957.0).abs() < 0.001, "{blocked:?}");
    // The outside face leaves the occupied main tracks where they are.
    let py = y - 5.0 * a.w.net.k_at(y);
    let preview = a.preview_station_pick(bay, 2000.0, y, 200, scenes::TEMPLATE_SINGLE, 1, 2000.0, py);
    assert_eq!(preview[0], 1.0, "{}", a.issue_kinds());
    assert_eq!(a.add_station_as(3, bay, 2000.0, y, 200, "Bay".into(), scenes::TEMPLATE_SINGLE, 1, 2000.0, py), 0, "{}", a.issues());
    let n = a.last_stations()[0];
    assert_ne!(a.w.net.station_of(n), a.w.net.station_of(m));
    let x = a.w.net.node_x[n as usize];
    assert!((x - 1957.0).abs() < 0.001 && ((preview[4] + preview[6]) / 2.0 - x).abs() < 0.001, "{x} {preview:?}");
}

fn terminus_line(built: bool) -> (TrackApi, u32, u32, u32) {
    let (mut a, drawn) = terminus_track(150.0);
    let [home, e] = drawn[..] else { panic!("expected two drawn pieces: {drawn:?}") };
    let end = a.w.net.edge_a[home as usize];
    assert_eq!(a.add_station_as(1, end, 0.0, 0.0, 100, "End".into(), scenes::TEMPLATE_SIDE, 2, 0.0, 0.0), 0, "{}", a.issues());
    let n = a.nodes_info().chunks(10).find(|c| c[7] > 0.0).unwrap()[0] as u32;
    assert_eq!(a.add_station_as(3, e, 2000.0, 0.0, 100, "Other".into(), scenes::TEMPLATE_SIDE, 2, 2000.0, 0.0), 0, "{}", a.issues());
    let other = a.nodes_info().chunks(10).find(|c| c[7] > 0.0 && c[1] > 1000.0).unwrap()[0] as u32;
    if built {
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
    }
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &[other, n], 4, 2, 1, 0, 0, "Line".into()), 0, "{}", a.issues());
    (a, n, other, l)
}

#[test]
fn t6315_automatic_crossovers_off_keeps_the_planned_junction() {
    let (mut a, n, _, l) = terminus_line(false);
    let before = a.w.net.line_crossovers(l);
    auto_off(&mut a);
    assert_eq!(a.platform_cost(&[n], 300), [0.0, n as f64], "the quote names the station the edit refuses");
    assert_ne!(a.set_station_props(n, 300, "End".into()), 0);
    assert_eq!(meets_of(&a.issue_kinds()), "Junction");
    assert_eq!(before, a.w.net.line_crossovers(l));
}

#[test]
fn t6437_terminal_scissors_move() {
    let (mut a, n, _, l) = terminus_line(false);
    assert_eq!(a.set_station_upgrade(&[n], crate::track::upgrades::TERMINAL, true), 0, "{}", a.issues());
    let before = a.w.net.line_crossovers(l);
    assert!(before.len() >= 3, "{before:?}");
    assert_eq!(a.set_station_props(n, 300, "End".into()), 0, "{}", a.issues());
    let after = crossover_spots(&a, l);
    assert!(after.len() >= 3 && after.iter().all(|p| p[0] > 304.0), "{after:?}");
    assert!(a.runs_join(l));
}

#[test]
fn t6315_relay_cost_matches_the_charge_and_leaves_no_unused_blueprints() {
    use crate::track::net::{Candidates, CycleInput, Network, View};
    let (mut a, n, _, l) = terminus_line(true);
    let before = a.w.net.line_crossovers(l);
    assert!(before.iter().any(|&xo| a.w.net.is_blueprint_turnback(xo) && a.crossover_spot(xo)[0] < 304.0));
    let cash = a.cash();
    let price = a.platform_cost(&[n], 300)[0];
    assert!(price > 0.0);
    assert_eq!(before, a.w.net.line_crossovers(l));
    assert_eq!(a.set_station_props(n, 300, "End".into()), 0, "{}", a.issues());
    assert!((cash - a.cash() - price).abs() < 1e-6, "charged {} quoted {price}", cash - a.cash());
    let used = a.w.net.line_crossovers(l);
    assert!(!used.is_empty() && used.iter().all(|&xo| a.crossover_spot(xo)[0] > 304.0));
    assert!(live_edges(&a).into_iter().all(|e| !a.w.net.is_blueprint_turnback(e) || used.contains(&e)));

    // An edit lays both crossovers of the trip one search found and searches once more. A repair searches after each and
    // lays the same. On short track the first leaves no room for the second, which the next search settles for both.
    for (len, laid_n) in [(2400.0, 2), (300.0, 1)] {
        let mut s = scenes::straight(2, len, &[(10.0, "A"), (len - 10.0, "B")]);
        assert_eq!(s.a.construct_all(), 0, "{}", s.a.issues());
        let l = s.a.new_line_id();
        assert_eq!(s.a.set_line_with_trains(l, &[], 4, 2, 1, 4, 0xff0000, "L".into()), 0, "{}", s.a.issues());
        for &st in &s.stations {
            assert_eq!(s.a.add_stop(l, st), 0, "{}", s.a.issues());
        }
        let (clicked, price) = (crossover_spots(&s.a, l), s.a.blueprint_cost());
        // The last click again, before anything is laid for it.
        let mut d = s.a.w.net.line_data(l).unwrap();
        assert_eq!(s.a.undo(), 0, "{}", s.a.issues());
        d.path.clear();
        d.back.iter_mut().for_each(|b| b.path.clear());
        s.a.w.apply_and_derive_trial(crate::track::world::Op::Line { id: l, data: Some(d) }).unwrap();
        let inp = CycleInput::line(&s.a.w.net, l, View::Planned).unwrap();
        let trip = s.a.w.net.propose_cycle(&inp.runs(), &mut Candidates::default()).unwrap().laid;
        assert_eq!(trip.len(), 2, "{len}: {trip:?}");
        let mut lay = |mid| {
            let mut laid = crossovers::Laid::default();
            Network::take_search_counts();
            s.a.lay_line(l, false, mid, true, false, View::Planned, &mut laid, None).unwrap();
            let searches = Network::take_search_counts().2;
            assert_eq!(laid.singles.len(), laid_n, "{len}");
            assert_eq!(crossover_spots(&s.a, l), clicked, "{len}");
            assert!((s.a.blueprint_cost() - price).abs() < 1e-6, "{len}: {} not {price}", s.a.blueprint_cost());
            s.a.unsketch_laid(&mut laid);
            searches
        };
        assert_eq!([lay(crossovers::MidRun::Lay), lay(crossovers::MidRun::UntilClosed)], [2, laid_n + 1], "{len}");
    }

    // A second try that loses leaves the first laying as it was, and nothing is asked for again. The try is made to
    // lose here: the first laying adds a crossover nothing runs over and changes the line, and the second lays
    // another crossover and says the line can't run.
    for writes_line in [false, true] {
        let mut s = scenes::straight(2, 2400.0, &[(200.0, "A"), (1800.0, "B")]);
        draw_xo(&mut s.a, 360.0, -2.0, 440.0, 2.0);
        draw_xo(&mut s.a, 1620.0, 2.0, 1700.0, -2.0);
        let mut a = s.a;
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        let l = a.new_line_id();
        assert_eq!(a.set_line_with_trains(l, &s.stations, 4, 2, 1, 4, 0xff0000, "L".into()), 0, "{}", a.issues());
        let e = edge_under(&a, 1000.0, 0.0);
        let keys = [0, 1].map(|x| a.w.net.edge_recs[e as usize].recs()[x].key);
        let spec = |x: f64| crossovers::CrossoverSpec { ends: [[x, -1.9], [x + 100.0, 1.9]], keys, way: 3, turn: false, node: None, alongside: false };
        let before = crate::track::save::encode(&a.w.net);
        let (mut laid, mut asked, mut first) = (crossovers::Laid::default(), 0, None);
        let kept = a.lay_used(l, false, &mut laid, |a, laid, again| {
            asked += 1;
            if again {
                assert!(a.lay_specs(&[spec(1200.0)], false, laid));
                return false;
            }
            assert!(a.lay_specs(&[spec(1000.0)], false, laid));
            // As an op of the laying, or sketched only, as an offer's line is.
            let mut d = a.w.net.line_data(l).unwrap();
            d.colour = 0x00ff00;
            let op = crate::track::world::Op::Line { id: l, data: Some(d) };
            laid.sketched.push(a.w.sketch(op.clone(), false).unwrap());
            if writes_line {
                laid.ops.push(op);
            }
            first = Some((laid.ops.clone(), laid.placed.clone(), laid.mark(), a.w.net.line_data(l)));
            true
        });
        assert!(kept);
        assert_eq!(asked, 2);
        let (ops, placed, mut mark, line) = first.unwrap();
        // (the sketches come back as one batch, so only their count may differ)
        mark[1] = laid.mark()[1];
        assert_eq!((&laid.ops, &laid.placed, laid.mark(), a.w.net.line_data(l)), (&ops, &placed, mark, line), "writes_line={writes_line}");
        a.unsketch_laid(&mut laid);
        assert_eq!(crate::track::save::encode(&a.w.net), before);
        assert_eq!(a.run(crate::track::world::Op::Batch(laid.ops)), 0, "{}", a.issues());
        assert_eq!(a.undo(), 0, "{}", a.issues());
        assert_eq!(crate::track::save::encode(&a.w.net), before);
    }

    // Nor does a second try stay that leaves a platform without the way it had, made to here by taking its crossover off.
    let scenes::Straight { mut a, stations } = scenes::straight_on(test_util::api_rich(), 4, 4000.0, &[(800.0, "W"), (3200.0, "E")]);
    assert_eq!(a.set_station_upgrade(&[stations[1]], crate::track::upgrades::TERMINAL, true), 0, "{}", a.issues());
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &stations, 4, 2, 0, 0, 0, "Line".into()), 0, "{}", a.issues());
    let mut d = a.w.net.line_data(l).unwrap();
    d.circuit.change_stop(0, 1, |s| s.light(0b1111));
    let listed = a.w.sketch(crate::track::world::Op::Line { id: l, data: Some(d) }, false).unwrap();
    let e = edge_under(&a, 2000.0, 0.0);
    let keys = [0, 1].map(|x| a.w.net.edge_recs[e as usize].recs()[x].key);
    let mut laid = crossovers::Laid::default();
    let kept = a.lay_used(l, false, &mut laid, |a, laid, again| {
        if again {
            let xo = laid.singles.pop().unwrap();
            laid.specs.pop();
            laid.sketched.push(a.w.sketch(crate::track::world::Op::DeleteEdge { id: xo }, false).unwrap());
            return true;
        }
        a.lay_lit_turns(l, |_| true, false, View::Planned, laid);
        a.lay_specs(&[crossovers::CrossoverSpec { ends: [[2000.0, 0.0], [2100.0, 0.0]], keys, way: 3, turn: false, node: None, alongside: false }], false, laid)
    });
    assert!(kept && a.end_ways(l)[0].is_some_and(|end| (end.keys, end.work) == (0b1111, 0b1111)), "{:?}", a.end_ways(l));

    // Where the crossovers are built at once, a second try that wins drops the one too many and builds the others too.
    a.unsketch_laid(&mut laid);
    a.w.unsketch(listed);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let mut laid = crossovers::Laid::default();
    let mut d = a.w.net.line_data(l).unwrap();
    d.circuit.change_stop(0, 1, |s| s.light(0b1111));
    laid.sketched.push(a.w.sketch(crate::track::world::Op::Line { id: l, data: Some(d) }, false).unwrap());
    let mut first = 0;
    let kept = a.lay_used(l, true, &mut laid, |a, laid, again| {
        a.lay_lit_turns(l, |_| true, true, View::AsBuilt, laid);
        if !again {
            assert!(a.lay_specs(&[crossovers::CrossoverSpec { ends: [[2000.0, 0.0], [2100.0, 0.0]], keys, way: 3, turn: false, node: None, alongside: false }], true, laid));
            first = laid.singles.len();
        }
        true
    });
    let net = &a.w.net;
    assert!(kept && first > 1 && laid.singles.len() == first - 1, "{first} then {:?}", laid.singles);
    assert!(laid.singles.iter().all(|&x| net.edge_built[x as usize] && net.node_x[net.edge_a[x as usize] as usize] > 2200.0), "built, and not the one at 2000");
    assert_eq!(a.end_ways(l)[0].map(|end| end.work), Some(0b1111));
}

#[test]
fn t6340_built_automatic_crossover_moves_charged_as_new() {
    fn reload(a: &TrackApi) -> TrackApi {
        let mut b = api_rich();
        assert!(b.load(&a.save()));
        // The game restores owned cars separately from the network, from the save header.
        b.set_fleets(&a.fleets());
        b
    }
    let (mut twin, n, _, l) = terminus_line(true);
    let cash = twin.cash();
    assert_eq!(twin.set_station_props(n, 340, "End".into()), 0, "{}", twin.issues());
    assert_eq!(twin.last_trains, 0.0);
    let platform = cash - twin.cash();
    assert!(platform > 0.0);
    let planned: Vec<_> = twin.w.net.line_crossovers(l).into_iter().filter(|&xo| twin.w.net.is_blueprint_turnback(xo)).collect();
    let finalized = twin.finalize_line_crossovers(l);
    let mut total = 0.0;
    let mut built = 0.0;
    let mut count = 0;
    // Finalizing buys cars and builds both ends. Only the crossover near End moves.
    for xo in planned.into_iter().filter(|&xo| twin.w.net.edge_built[xo as usize]) {
        let value = twin.w.net.crossover_built_parts(xo).0;
        total += value;
        count += 1;
        if twin.crossover_spot(xo)[0] < 1000.0 {
            built += value;
        }
    }
    assert_eq!(finalized[0], count as f64);
    assert!((finalized[1] - total).abs() < 1e-6, "finalized {finalized:?}, trains {}, crossovers {total}", twin.last_trains);
    assert!(built > 0.0);

    // cash for the crossovers' own track but not their junctions builds nothing; the figure asked for is what it takes
    let (mut poor, n, _, l) = terminus_line(true);
    assert_eq!(poor.set_station_props(n, 340, "End".into()), 0, "{}", poor.issues());
    let used = poor.w.net.line_crossovers(l);
    let track: f64 = used.iter().filter(|&&xo| poor.w.net.is_blueprint_turnback(xo)).map(|&xo| poor.w.net.edge_cost[xo as usize]).sum();
    let short = (track + total) / 2.0;
    assert!(track < short && short < total, "track {track}, price {total}");
    poor.set_cash(short);
    let refused = poor.finalize_line_crossovers(l);
    assert_eq!(refused[..3], [0.0, 0.0, count as f64], "{refused:?}");
    assert!(refused[3] > short, "{refused:?}");
    assert_eq!(poor.cash(), short);
    assert!(used.iter().all(|&xo| !poor.w.net.edge_built[xo as usize]));
    poor.set_cash(refused[3]);
    assert_eq!(poor.finalize_line_crossovers(l)[0], count as f64, "{}", poor.issues());
    assert!(poor.cash().abs() < 1e-6, "{}", poor.cash());

    let (mut a, _, _, l) = terminus_line(true);
    a.finalize_line_crossovers(l);
    let mut a = reload(&a);
    a.set_cash(cash);
    let cap = a.line_held(l)[service::HELD_CAP] as u32;
    assert_eq!(a.fleet(), 5 * cap.min(4));
    let n = a.line_stops(l)[1];
    let automatic = |a: &TrackApi, xo| a.w.net.is_auto_turnback(xo) && a.w.net.edge_built[xo as usize];
    assert!(a.w.net.line_crossovers(l).iter().any(|&xo| automatic(&a, xo) && a.crossover_spot(xo)[0] < 344.0));
    let quote = a.platform_cost(&[n], 340)[0];
    assert_eq!(a.set_station_props(n, 340, "End".into()), 0, "{}", a.issues());
    assert_eq!(a.last_trains, 0.0);
    assert!((quote - (cash - a.cash())).abs() < 1e-6, "quoted {quote}, charged {}", cash - a.cash());
    assert!((quote - platform - built).abs() < 1e-6, "quoted {quote}, platform {platform}, new crossovers {built}");
    let expected = crossover_spots(&twin, l);
    assert!(!expected.is_empty() && expected.iter().all(|p| p[0] > 344.0));
    for game in [&a, &reload(&a)] {
        assert_eq!(crossover_spots(game, l), expected);
        assert!(game.w.net.line_crossovers(l).iter().all(|&xo| automatic(game, xo)));
        assert!(game.runs_join(l) && !game.line_broken(l));
    }
    undo_takes_back_the_crossover_built_for_its_edit();
}

/// T-8352, docs/track-and-service.md "Blueprint, trains and running costs": a crossover the game builds for a stop edit goes with
/// it on undo and its price comes back; one an earlier edit still needs stays built and paid.
fn undo_takes_back_the_crossover_built_for_its_edit() {
    // a constructed double line with stations at `xs`, and a line over the first, the third and the last
    let scene = || {
        let mut a = api_rich();
        let mut ends = free_at(0.0, 0.0, 0);
        ends.extend(free_at(9000.0, 0.0, 0));
        assert_eq!(a.add_route(&ends, &[], 2, false), 0, "{}", a.issues());
        let mut at = vec![];
        for (name, x) in [("A", 300.0), ("D", 2500.0), ("B", 5000.0), ("C", 8500.0)] {
            assert_eq!(a.add_station_as(3, edge_under(&a, x, 0.0), x, 0.0, 200, name.into(), scenes::TEMPLATE_SIDE, 2, x, 0.0), 0, "{}", a.issues());
            at.push(a.last_stations()[0]);
        }
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        let l = a.new_line_id();
        assert_eq!(a.set_line_with_trains(l, &[at[0], at[2], at[3]], 4, 2, 1, 0, 0, "Line".into()), 0, "{}", a.issues());
        a.finalize_line_crossovers(l);
        (a, l, at)
    };
    let state = |a: &TrackApi| (a.save(), a.cash());
    let same = |a: &TrackApi, was: &(Vec<u8>, f64), what: &str| {
        assert!((a.cash() - was.1).abs() < 1e-6, "{what}: cash {} for {}", a.cash(), was.1);
        assert!(a.save() == was.0, "{what}: the save");
    };
    let built = |a: &TrackApi, l: u32| a.w.net.line_crossovers(l).into_iter().filter(|&x| a.w.net.edge_built[x as usize]).count();
    // undone and made again three times over
    let there_and_back = |a: &mut TrackApi, start: &(Vec<u8>, f64), done: &(Vec<u8>, f64), what: &str| {
        for _ in 0..3 {
            assert_eq!(a.undo(), 0, "{what}: {}", a.issues());
            same(a, start, what);
            assert_eq!(a.redo(), 0, "{what}: {}", a.issues());
            same(a, done, what);
        }
    };

    // the end stop taken off: the crossover goes with the undo and its price comes back
    let (mut a, l, at) = scene();
    let (short, shorter) = ([at[0], at[2]], [at[0], at[1], at[2]]);
    let before = state(&a);
    assert_eq!(a.add_route(&[free_at(0.0, 3000.0, 0), free_at(2000.0, 3000.0, 0)].concat(), &[], 2, false), 0, "{}", a.issues());
    let start = state(&a);
    assert_eq!(a.set_stops(l, &short), 0, "{}", a.issues());
    let was = built(&a, l);
    let fin = a.finalize_line_crossovers(l);
    assert!(fin[0] == 1.0 && fin[1] > 1.0 && built(&a, l) == was + 1, "{fin:?}");
    assert!((start.1 - a.cash() - fin[1]).abs() < 1e-6);
    let done = state(&a);
    there_and_back(&mut a, &start, &done, "one edit");
    assert_eq!(a.undo(), 0, "{}", a.issues());
    assert!((a.last_charge() + fin[1]).abs() < 1e-6, "the price paid back is the step's charge, {}", a.last_charge());
    // a redo the cash is short for changes nothing
    a.set_cash(fin[1] / 2.0);
    let poor = state(&a);
    assert_eq!(a.redo(), 1);
    assert!(a.issue_kinds().starts_with("Money"), "{}", a.issue_kinds());
    same(&a, &poor, "a refused redo");
    a.set_cash(start.1);
    assert_eq!(a.redo(), 0, "a refused redo can be made later: {}", a.issues());
    same(&a, &done, "the redo after a refused one");
    assert_eq!(a.undo(), 0, "{}", a.issues());
    assert!(a.can_redo() && a.can_undo());
    assert_eq!(a.undo(), 0, "an edit from before still undoes");
    same(&a, &before, "the edit before");

    // two stop edits: only the first needs the crossover, so the undo of the second leaves it built and paid
    let (mut a, l, _) = scene();
    let start = state(&a);
    assert_eq!(a.set_stops(l, &short), 0, "{}", a.issues());
    assert_eq!(a.set_stops(l, &shorter), 0, "{}", a.issues());
    a.finalize_line_crossovers(l);
    let done = state(&a);
    assert_eq!(a.undo(), 0, "{}", a.issues());
    assert!((a.cash() - done.1).abs() < 1e-6 && built(&a, l) == was + 1 && !a.line_broken(l));
    let first = state(&a);
    there_and_back(&mut a, &start, &first, "the first of two");
    assert_eq!(a.undo(), 0, "{}", a.issues());

    // the second undone before the crossover is built: its redo keeps it built and paid
    assert_eq!(a.set_stops(l, &short), 0, "{}", a.issues());
    assert_eq!(a.set_stops(l, &shorter), 0, "{}", a.issues());
    assert_eq!(a.undo(), 0, "{}", a.issues());
    assert_eq!(a.finalize_line_crossovers(l)[0], 1.0, "{}", a.issues());
    let first = state(&a);
    assert_eq!(a.redo(), 0, "{}", a.issues());
    assert!((a.cash() - done.1).abs() < 1e-6 && built(&a, l) == was + 1 && !a.line_broken(l), "built between the undo and the redo");
    let done = state(&a);
    there_and_back(&mut a, &first, &done, "the second");
    assert_eq!((a.undo(), a.undo()), (0, 0));
    same(&a, &start, "and all of it undone");

    // a terminal's crossovers, of which some share a junction
    let (mut a, l, at) = scene();
    assert_eq!(a.set_station_upgrade(&[at[2]], crate::track::upgrades::TERMINAL, true), 0, "{}", a.issues());
    let start = state(&a);
    assert_eq!(a.set_stops(l, &short), 0, "{}", a.issues());
    let new: Vec<u32> = a.w.net.line_crossovers(l).into_iter().filter(|&x| a.w.net.is_blueprint_turnback(x)).collect();
    let ends = |x: u32| { let mut v = [a.w.net.edge_a[x as usize], a.w.net.edge_b[x as usize]]; v.sort_unstable(); v };
    assert!(new.len() == 2 && ends(new[0]) == ends(new[1]), "{new:?}");
    a.finalize_line_crossovers(l);
    let done = state(&a);
    there_and_back(&mut a, &start, &done, "a terminal");
}

#[test]
fn t7198_short_room_lengthens_and_breaks_the_line() {
    let (mut a, n, _, l) = terminus_line(true);
    a.finalize_line_crossovers(l);
    let least = geom::s_len(TRACK_PITCH_M, S_LEAST_V);
    let full = geom::s_len(TRACK_PITCH_M, AUTO_XO_V);
    let room = least + (full - least) / 3.0;
    let x = 343.0 + 2.0 * draw::PLAT_TURNOUT_CLEAR + room + 50.0;
    let e = edge_under(&a, x, 0.0);
    assert_eq!(a.add_station_as(3, e, x, 0.0, 100, "Near".into(), scenes::TEMPLATE_SIDE, 2, x, 0.0), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert_eq!(a.set_station_props(n, 340, "End".into()), 0, "{}", a.issues());
    let before = a.w.net.line_crossovers(l);
    let xo = *before.iter().min_by(|&&p, &&q| a.crossover_spot(p)[0].total_cmp(&a.crossover_spot(q)[0])).unwrap();
    let net = &a.w.net;
    let span = (net.node_x[net.edge_a[xo as usize] as usize] - net.node_x[net.edge_b[xo as usize] as usize]).abs();
    assert!(a.w.net.is_auto_turnback(xo) && net.edge_built[xo as usize]);
    assert!((least..full).contains(&span), "{least} <= {span} < {full}");
    assert_eq!(a.set_station_props(n, 380, "End".into()), 0, "{}", a.issues());
    assert_eq!(a.w.net.platform_len(n), 380);
    assert!(a.line_broken(l) && a.w.net.line_path(l).is_empty());
    assert_eq!(a.undo(), 1, "lengthening a built station is final");
}

fn crossover_spots(a: &TrackApi, l: u32) -> Vec<[f64; 2]> {
    let mut v: Vec<_> = a.w.net.line_crossovers(l).into_iter().map(|xo| a.crossover_spot(xo)).collect();
    v.sort_by(|a, b| a[0].total_cmp(&b[0]));
    v
}

#[test]
fn t6728_end_station_follows_its_tracks_across_joints() {
    let (mut a, drawn) = terminus_track(80.0);
    assert_eq!(a.set_edges_kind(&drawn[1..], 2, &[]), 0, "{}", a.issues());
    assert_eq!(a.add_point(drawn[1], 130.0, 0.0), 0, "{}", a.issues());
    let pieces = live_edges(&a);
    let middle = edge_under(&a, 103.0, 0.0);
    let far = edge_under(&a, 153.0, 0.0);
    assert_ne!(middle, far);
    assert_eq!(a.add_station_as(3, drawn[0], 10.0, 0.0, 100, "End".into(), scenes::TEMPLATE_SIDE, 2, 10.0, 0.0), 0, "{}", a.issues());
    let n = a.last_stations()[0];
    assert_eq!(a.w.net.anchor_of(n).unwrap().0, drawn[0]);
    for (size, home) in [(200, middle), (300, far), (100, drawn[0]), (300, far)] {
        assert_eq!(a.set_station_props(n, size, "End".into()), 0, "{}", a.issues());
        assert_eq!(a.w.net.anchor_of(n).unwrap().0, home);
        assert!((a.w.net.node_x[n as usize] - size as f64 / 2.0 - 3.0).abs() < 0.5);
        assert_eq!(live_edges(&a), pieces);
    }
}

#[test]
fn t6728_reversed_joint_keeps_the_exact_lines_platform() {
    use crate::track::net::{spread_face_swap, PlatformAt};
    let mut a = api_rich();
    auto_off(&mut a);
    let mut ends = free_at(0.0, 0.0, 0);
    ends.extend(free_at(80.0, 0.0, 0));
    assert_eq!(a.add_route(&ends, &[], 2, false), 0, "{}", a.issues());
    let first = a.route_pieces[0];
    let mut next = free_at(3000.0, 0.0, 0);
    next.extend([1.0, a.route_end() as f64, 0.0, 0.0, 0.0]);
    assert_eq!(a.add_route(&next, &[], 2, false), 0, "{}", a.issues());
    let second = a.route_pieces[0];
    assert_eq!(a.add_station_as(3, first, 10.0, 0.0, 100, "End".into(), scenes::TEMPLATE_SIDE, 2, 10.0, 0.0), 0, "{}", a.issues());
    let n = a.last_stations()[0];
    assert_eq!(a.add_station_as(3, second, 2000.0, 0.0, 100, "Other".into(), scenes::TEMPLATE_SIDE, 2, 2000.0, 0.0), 0, "{}", a.issues());
    let other = a.last_stations()[0];
    draw_xo(&mut a, 400.0, 2.0, 550.0, -2.0);
    draw_xo(&mut a, 1800.0, -2.0, 1650.0, 2.0);
    let second = edge_under(&a, 153.0, 0.0);
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &[other, n], 4, 2, 1, 0, 0, "Line".into()), 0, "{}", a.issues());
    assert_eq!(a.set_line_exact(l, true), 0, "{}", a.issues());
    let pick = |a: &TrackApi| {
        let stop = a.w.net.line_runs(l).iter().flatten().find(|s| s.node == n && s.is_pinned()).unwrap();
        let key = stop.place.unwrap();
        let (piece, slot, _) = a.w.net.place_track(n, stop.side, key).unwrap();
        let face = a.w.net.station_data(n).unwrap().at.all().find_map(|&PlatformAt::On { key: k, face, .. }| (k == key).then_some(face)).unwrap();
        (piece, slot, stop.side, face)
    };
    let before = pick(&a);
    assert_eq!(before.0, first);
    assert_eq!(a.set_station_props(n, 300, "End".into()), 0, "{}", a.issues());
    assert_eq!(pick(&a), (second, 1 - before.1, 1 - before.2, spread_face_swap(before.3)));
    assert!(!a.line_broken(l));
    assert_eq!(a.undo(), 0);
    assert_eq!(pick(&a), before);
    assert!(!a.line_broken(l));
}

#[test]
fn t6315_end_station_keeps_its_end_when_lengthened_or_shortened() {
    let (mut a, n, other, l) = terminus_line(false);
    let spots = |a: &TrackApi| crossover_spots(a, l);
    let length = |a: &TrackApi| live_edges(a).into_iter().filter(|&e| a.w.net.edge_tracks[e as usize] == 2)
        .map(|e| a.w.net.edge_len[e as usize]).sum::<f64>();
    let before = length(&a);
    let original = spots(&a);
    assert!(original.iter().any(|p| p[0] < 304.0), "{original:?}");
    let mut moved = vec![];
    for size in [300, 100] {
        assert_eq!(a.set_station_props(n, size, "End".into()), 0, "{}", a.issues());
        let (piece, mid) = a.w.net.anchor_of(n).unwrap();
        let x = geom::pos_at(a.w.net.edge_pieces(piece), mid).0;
        let west = edge_under(&a, 40.0, 0.0);
        let at = a.w.net.project(west, 40.0, 0.0).0;
        assert!(a.w.net.platform_cover(n).iter().any(|c| c.piece == west && (c.from..=c.to).contains(&at)));
        assert!((x - size as f64 / 2.0 - 3.0).abs() < 0.001);
        assert!((a.w.net.node_x[n as usize] - x).abs() < 0.001);
        assert!((length(&a) - before).abs() < 1.0);
        assert_eq!(a.line_stops(l), vec![other, n]);
        assert!(!a.line_broken(l));
        if size == 300 {
            moved = spots(&a);
            assert!(!moved.is_empty() && moved.iter().all(|p| p[0] > 304.0), "{moved:?}");
            assert_eq!(a.undo(), 0);
            assert_eq!(a.w.net.platform_len(n), 100);
            assert_eq!(spots(&a), original);
            assert_eq!(a.redo(), 0);
        } else {
            assert_eq!(spots(&a), moved);
        }
    }
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    a.finalize_line_crossovers(l);
    assert_eq!(spots(&a), moved);
    assert!(a.w.net.line_crossovers(l).iter().all(|&xo| a.w.net.edge_built[xo as usize]));

    let (mut a, _) = terminus_track(6000.0);
    let e = edge_under(&a, 3000.0, 0.0);
    for x in [40.0, 3000.0] {
        assert_eq!(a.add_station_as(3, e, x, 0.0, 100, "S".into(), scenes::TEMPLATE_SIDE, 2, x, 0.0), 0, "{}", a.issues());
    }
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let stations: Vec<_> = a.nodes_info().chunks(10).filter(|c| c[7] > 0.0).map(|c| c[0] as u32).collect();
    let _ = crate::track::scans::take();
    let price = a.platform_cost(&stations[..1], 300);
    assert!(price[0] > 0.0);
    assert_eq!(price, a.platform_cost(&stations[1..], 300));
    assert_eq!(crate::track::scans::take()[crate::track::scans::Scan::TotalCost as usize], 0, "a longer platform is priced from what it touches");
    let cash = a.cash();
    assert_eq!(a.set_station_props(stations[1], 300, "S".into()), 0, "{}", a.issues());
    assert!((price[0] - (cash - a.cash())).abs() < 1e-6, "quoted {}, charged {}", price[0], cash - a.cash());
}

/// A station refused for room names what its platform would reach (T-1870): a loose end, a
/// junction or another station; clicking a junction node with the station tool refuses with `StationPorts`.
#[test]
fn platform_room_refusals_name_what_is_reached() {
    let mut a = api();
    let ends: Vec<f64> = free(0.0, 0.0).iter().chain(free(6000.0, 0.0).iter()).copied().collect();
    assert_eq!(a.add_route(&ends, &[], 2, false), 0);
    let e = a.edges_info()[0];
    let ends = [2.0, e, 3000.0, 5.0, 0.0, 0.0, 0.0, 5000.0, 2500.0, 0.0];
    assert_eq!(a.add_route(&ends, &[], 2, false), 0, "{}", a.issues());
    let j = a.nodes_info().chunks(10).find(|c| c[4] == 3.0).unwrap()[0] as u32;
    // T-6067: and the node it reaches
    let near = |a: &TrackApi, x: f64| (0..a.w.net.node_count() as u32).find(|&n| a.w.net.node_ok(n) && (a.w.net.node_x[n as usize] - x).hypot(a.w.net.node_y[n as usize]) < 1.0).unwrap() as i64;
    let room = |a: &TrackApi| {
        let r = room_kind(&a.issue_kinds()).unwrap_or_else(|| panic!("{}", a.issue_kinds()));
        assert_eq!(a.issue_kinds().lines().count(), 1, "{}", a.issue_kinds());
        r
    };
    let e = edge_under(&a, 60.0, 0.0);
    assert_eq!(a.add_station(2, e, 60.0, 0.0, 200, "End".into()), 0, "{}", a.issues());
    assert_eq!(a.w.net.platform_len(a.last_stations()[0]), 200);
    let e = edge_under(&a, 3050.0, 0.0);
    assert_ne!(a.add_station(2, e, 3050.0, 0.0, 200, "Junction".into()), 0);
    let (meets, at, _) = room(&a);
    assert_eq!((meets.as_str(), at), ("Junction", j as i64));
    let (jx, jy) = (a.w.net.node_x[j as usize], a.w.net.node_y[j as usize]);
    assert_ne!(a.add_station_as(1, j, jx, jy, 200, "On it".into(), scenes::TEMPLATE_SIDE, 2, jx, jy), 0);
    assert_eq!(a.issue_kinds(), "StationPorts");
    let e = edge_under(&a, 1500.0, 0.0);
    assert_eq!(a.add_station(2, e, 1500.0, 0.0, 200, "First".into()), 0, "{}", a.issues());
    // (T-5067: 150 m offset is past the 12% merge window, so it does not join and is refused for overlapping the station)
    let e = edge_under(&a, 1650.0, 0.0);
    assert_ne!(a.add_station(2, e, 1650.0, 0.0, 200, "Second".into()), 0);
    // (both stations are checked, so each names the other: First's node is among them)
    let kinds = a.issue_kinds();
    let named: Vec<_> = kinds.lines().map(|k| room_kind(k).unwrap_or_else(|| panic!("{kinds}"))).collect();
    assert!(named.iter().all(|(m, ..)| m == "Station") && named.iter().any(|&(_, at, _)| at == near(&a, 1500.0)), "{kinds}");
}

/// T-6932 / T-7162: a stop click, platform button, `one_way_stop`, or platform move whose crossover is dropped by the
/// proposer's room gate now commits unrouted with the line broken and the stop kept (reversing the old NoRoom refusal).
#[test]
fn t6932_short_crossover_room_refusal_names_stations() {
    use crate::track::net::{Candidates, CycleInput};
    let s = scenes::straight(3, 666.0, &[(10.0, "A"), (656.0, "C")]);
    let mut a = s.a;
    let [st_a, st_c] = [s.stations[0], s.stations[1]];
    let e = edge_under(&a, 333.0, 0.0);
    // Middle station B has platforms on 2 of the 3 tracks; track without a platform at B carries the express line.
    assert_eq!(a.add_station_as(3, e, 333.0, 0.0, 120, "B".into(), scenes::TEMPLATE_SIDE, 2, 333.0, -10.0), 0, "{}", a.issues());
    let st_b = scenes::station_named(&a, "B");
    let e_mid = edge_under(&a, 333.0, 0.0);
    let express_slot = (0..3u8).find(|&slot| {
        let key = a.w.net.edge_recs[e_mid as usize].recs()[slot as usize].key;
        let t = a.w.net.track_of(crate::track::net::entry(e_mid, key, 0))
            .or_else(|| a.w.net.track_of(crate::track::net::entry(e_mid, key, 1)))
            .unwrap();
        a.w.net.platform_on(st_b, t).is_none()
    }).expect("one track has no platform at B");
    assert_eq!(a.set_tracks_way(&[e_mid], &[express_slot], &[3]), 0, "{}", a.issues());
    let key = a.w.net.edge_recs[e_mid as usize].recs()[express_slot as usize].key;
    // Build the line from empty by pinning A and C onto the express track so stopping at B must cross over.
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &[], 4, 2, 1, 0, 0, "Express".into()), 0, "{}", a.issues());
    assert_eq!(a.platform_stop(l, st_a, 1, key as u32), 0, "{}", a.issues());
    assert_eq!(a.platform_stop(l, st_c, 0, key as u32), 0, "{}", a.issues());
    assert_eq!(a.line_stops(l), vec![st_a, st_c]);
    // Control: at B's first length (120 m, ~150 m room either side), adding B succeeds and routes.
    assert_eq!(a.add_stop(l, st_b), 0, "control click should succeed: {}", a.issues());
    assert!(!a.line_broken(l), "control click should route");
    assert_eq!(a.undo(), 0);
    // Lengthen B until less than the proposer's tightest S remains on either side.
    assert_eq!(a.set_station_props(st_b, 400, "B".into()), 0, "{}", a.issues());
    let tight = geom::s_len(TRACK_PITCH_M, geom::curve_speed(crate::track::params::MIN_RADIUS));
    let xa = a.w.net.node_x[st_a as usize];
    let xb = a.w.net.node_x[st_b as usize];
    let xc = a.w.net.node_x[st_c as usize];
    let room_ab = (xb - xa) - a.w.net.platform_reach(st_a) - a.w.net.platform_reach(st_b);
    let room_bc = (xc - xb) - a.w.net.platform_reach(st_b) - a.w.net.platform_reach(st_c);
    assert!(room_ab < tight && room_bc < tight, "room_ab={room_ab} room_bc={room_bc} must be < tight={tight}");
    // Step 1 check: normal propose_cycle returns None (room gate drops candidate); any_room closes with a short candidate.
    let mut ld = a.w.net.line_data(l).unwrap();
    ld.circuit.set_runs(&a.w.net, crate::track::runs::autofill(&a.w.net, ld.circuit.runs(), &[st_a, st_b, st_c], false, crate::track::runs::PathHint::Search(crate::track::net::View::Planned.with_pick(TrainType::Train))));
    crate::track::wasm::platforms::settle_edit(&a.w.net, l, &mut ld, false);
    let inp = CycleInput::of(&a.w.net, l, &ld, crate::track::net::View::Planned).expect("cycle input");
    assert!(a.w.net.propose_cycle(&inp.runs(), &mut Candidates::default()).is_none(), "room gate drops short crossover");
    let relaxed = a.w.net.propose_cycle(&inp.runs(), &mut Candidates { any_room: true, ..Candidates::default() }).expect("any_room closes");
    assert!(relaxed.laid.iter().any(|c| c.short), "relaxed cycle lays a short candidate");
    // Station click commits unrouted, keeping B with the line broken.
    assert_eq!(a.add_stop(l, st_b), 0, "{}", a.issues());
    assert!(a.line_broken(l), "station click with no crossover room must leave line broken");
    assert!(a.line_stops(l).contains(&st_b), "added stop B must be kept");
    assert_eq!(a.undo(), 0);
    // Platform buttons at B report why 1 (Ok: click commits unrouted), checked per (side, place).
    let ways = a.w.net.slot_ways(e_mid);
    let recs = a.w.net.edge_recs[e_mid as usize].recs();
    let two_way_key = (0..3usize).find(|&s| s != express_slot as usize && ways[s] == 3).map(|s| recs[s].key).unwrap();
    let reach = a.platform_reach(l, st_b);
    let rows: Vec<_> = reach.chunks_exact(platforms::REACH_STRIDE).collect();
    assert_eq!(rows.len(), 3, "B has 3 platform buttons (two-way sides 0 & 1, one-way side 0): {rows:?}");
    for r in rows {
        assert_eq!(r[2] as u8, 1, "platform_reach why should be 1 (Ok), got {r:?}");
    }
    // Shift-click one-way stop path (`one_way_stop`) commits unrouted, broken.
    assert_eq!(a.one_way_stop(l, st_b), 0, "one_way_stop: {}", a.issues());
    assert!(a.line_broken(l), "one_way_stop with no crossover room must leave line broken");
    assert!(a.line_stops(l).contains(&st_b), "one_way_stop must keep B");
    assert_eq!(a.undo(), 0);
    // Platform move branch: moving existing stop A onto two_way_key commits unrouted, broken.
    assert_eq!(a.platform_stop(l, st_a, 1, two_way_key as u32), 0, "move A: {}", a.issues());
    assert!(a.line_broken(l), "moving A with no crossover room must leave line broken");
}

/// T-6934: a 3-track piece with a mid-piece station whose platform leaves `room >= tight` (passing the old gate)
/// but `xo_room < xo_least` at each end must yield no strict `propose_cycle` proposal; adding the stop commits
/// unrouted with the line broken and the stop kept (T-7162).
#[test]
fn t6934_platform_filled_part_offers_no_through_crossover() {
    use crate::track::net::{Candidates, CycleInput};
    let s = scenes::straight(3, 688.0, &[(10.0, "A"), (678.0, "C")]);
    let mut a = s.a;
    let [st_a, st_c] = [s.stations[0], s.stations[1]];
    let e = edge_under(&a, 344.0, 0.0);
    assert_eq!(a.add_station_as(3, e, 344.0, 0.0, 120, "B".into(), scenes::TEMPLATE_SIDE, 2, 344.0, -10.0), 0, "{}", a.issues());
    let st_b = scenes::station_named(&a, "B");
    let e_mid = edge_under(&a, 344.0, 0.0);
    let express_slot = (0..3u8).find(|&slot| {
        let key = a.w.net.edge_recs[e_mid as usize].recs()[slot as usize].key;
        let t = a.w.net.track_of(crate::track::net::entry(e_mid, key, 0))
            .or_else(|| a.w.net.track_of(crate::track::net::entry(e_mid, key, 1)))
            .unwrap();
        a.w.net.platform_on(st_b, t).is_none()
    }).expect("one track has no platform at B");
    assert_eq!(a.set_tracks_way(&[e_mid], &[express_slot], &[3]), 0, "{}", a.issues());
    let key = a.w.net.edge_recs[e_mid as usize].recs()[express_slot as usize].key;
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &[], 4, 2, 1, 0, 0, "Express".into()), 0, "{}", a.issues());
    assert_eq!(a.platform_stop(l, st_a, 1, key as u32), 0, "{}", a.issues());
    assert_eq!(a.platform_stop(l, st_c, 0, key as u32), 0, "{}", a.issues());
    assert_eq!(a.line_stops(l), vec![st_a, st_c]);

    // Lengthen B to 400 m: room either side is 21 m (>= tight ~19.6 m, so the old gate passed it), while
    // `xo_room` (minus `Fit::Tight`'s platform clearance at both ends) is 18 m (< `xo_least`).
    assert_eq!(a.set_station_props(st_b, 400, "B".into()), 0, "{}", a.issues());
    let e_mid = edge_under(&a, 344.0, 0.0);
    let tight = geom::s_len(TRACK_PITCH_M, geom::curve_speed(crate::track::params::MIN_RADIUS));
    let (xa, xb, xc) = (a.w.net.node_x[st_a as usize], a.w.net.node_x[st_b as usize], a.w.net.node_x[st_c as usize]);
    let room_ab = (xb - xa) - a.w.net.platform_reach(st_a) - a.w.net.platform_reach(st_b);
    let room_bc = (xc - xb) - a.w.net.platform_reach(st_b) - a.w.net.platform_reach(st_c);
    assert!(room_ab >= tight && room_bc >= tight, "room_ab={room_ab} room_bc={room_bc} must be >= tight={tight}");

    for part in 0..2u32 {
        let p = crate::track::net::with_part(crate::track::net::entry(e_mid, key, 0), part);
        let (w0, w1, _) = a.w.net.d_window(a.w.net.entry_d(p).expect("part entry"));
        for other in (0..3usize).filter(|&s| s != express_slot as usize) {
            let sl = [express_slot as usize, other];
            assert!(
                a.w.net.xo_room(e_mid, (w0, w1), sl) < a.w.net.xo_least(e_mid, sl),
                "part {part} slots {sl:?} must have xo_room < xo_least"
            );
        }
    }

    // Strict `propose_cycle` offers no proposal (neither through nor reversing crossovers fit).
    let mut ld = a.w.net.line_data(l).unwrap();
    ld.circuit.set_runs(&a.w.net, crate::track::runs::autofill(&a.w.net, ld.circuit.runs(), &[st_a, st_b, st_c], false, crate::track::runs::PathHint::Search(crate::track::net::View::Planned.with_pick(TrainType::Train))));
    crate::track::wasm::platforms::settle_edit(&a.w.net, l, &mut ld, false);
    let inp = CycleInput::of(&a.w.net, l, &ld, crate::track::net::View::Planned).expect("cycle input");
    assert!(
        a.w.net.propose_cycle(&inp.runs(), &mut Candidates::default()).is_none(),
        "strict propose_cycle must return no proposal on platform-filled piece {e_mid}"
    );

    // Adding stop B commits unrouted with the line broken and B kept.
    assert_eq!(a.add_stop(l, st_b), 0, "{}", a.issues());
    assert!(a.line_broken(l), "line with no crossover room must be broken");
    assert!(a.line_stops(l).contains(&st_b), "added stop B must be kept");
}

/// T-6934 / T-7162: a new two-stop line on 2 one-way tracks whose end turnback has no room past the platform
/// commits unrouted with the line broken and both stops kept (hops A->B and B->A each reach on their own track).
/// T-7751: so does one whose double parts into two singles where a platform on one leaves no room between them, and the
/// search offers no turn there.
#[test]
fn t6934_unrouted_new_line_no_turnback_room_refuses_no_room() {
    // 260 m piece with two 120 m end stations leaves only 20 m clear between platforms (14 m after reaches < xo_least).
    let s = scenes::straight(2, 260.0, &[(10.0, "A"), (250.0, "B")]);
    let mut a = s.a;
    let [st_a, st_b] = [s.stations[0], s.stations[1]];
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &[], 4, 2, 1, 0, 0, "Short".into()), 0, "{}", a.issues());
    assert_eq!(a.add_stop(l, st_a), 0, "{}", a.issues());
    assert_eq!(a.add_stop(l, st_b), 0, "{}", a.issues());
    assert!(a.line_broken(l), "new 2-stop line with no turnback room must commit broken");
    assert_eq!(a.line_stops(l), vec![st_a, st_b]);

    use crate::track::wasm::{crossovers::turns::turns_tests::split_singles_scene, stubturn_tests::propose};
    // A 400 m platform on the single at `y`, high speed track on the upper and the lower single, and whether a turn fits.
    let cases = [
        (None, [false, false], true),
        // from right past the split: what is left of the throat beyond the platform is too short for a crossover
        (Some((400.0, -10.0)), [false, false], false),
        // 31 m past the split: room for regular track's curves, which a crossover onto a regular single has, not high speed's
        (Some((431.0, 10.0)), [false, false], true),
        (Some((431.0, 10.0)), [true, false], true),
        (Some((431.0, 10.0)), [false, true], true),
        (Some((431.0, 10.0)), [true, true], false),
    ];
    for (platform, fast, fits) in cases {
        let (mut a, w, e) = split_singles_scene([0, 0]);
        let single = |a: &TrackApi, e: u32| a.w.net.edge_ok(e) && a.w.net.edge_tracks[e as usize] == 1;
        if let Some((x, y)) = platform {
            let leg = scenes::piece_near(&a, x, y);
            assert!(single(&a, leg));
            assert_eq!(a.add_station_as(3, leg, x, y, 400, "S".into(), scenes::TEMPLATE_SINGLE, 1, x, 2.0 * y), 0, "{}", a.issues());
            assert_eq!(a.construct_all(), 0, "{}", a.issues());
        }
        let pieces: Vec<u32> = (0..a.w.net.edge_count() as u32)
            .filter(|&e| single(&a, e) && fast[usize::from(crate::track::wasm::test_util::mid_of(&a, e).1 < 0.0)])
            .collect();
        if !pieces.is_empty() {
            assert_eq!(a.rebuild_pieces(&pieces, &[], 99.0, 2, &[]), 0, "{}", a.issues());
        }
        let case = format!("platform {platform:?}, high speed {fast:?}");
        assert_eq!(propose(&a, &[w, e]).is_some(), fits, "a turn past the split is offered only where it fits: {case}");
        a.set_auto_crossovers(true);
        let l = a.new_line_id();
        assert_eq!(a.set_line_with_trains(l, &[], 4, 2, 1, 0, 0, "Split".into()), 0, "{}", a.issues());
        assert_eq!([a.add_stop(l, w), a.add_stop(l, e)], [0, 0], "{}", a.issues());
        assert_eq!(a.line_broken(l), !fits, "{case}");
        assert_eq!(a.line_stops(l), vec![w, e]);
    }
}

#[test]
fn t6485_single_keeps_its_side_at_a_loose_end() {
    let mut a = scenes::straight(1, 3000.0, &[]).a;
    let e = edge_under(&a, 40.0, 0.0);
    let py = 10.0 * a.w.net.k_at(0.0);
    assert_eq!(a.add_station_as(3, e, 40.0, 0.0, 200, "End".into(), scenes::TEMPLATE_SINGLE, 1, 40.0, py), 0, "{}", a.issues());
    let n = a.last_stations()[0];
    let (home, mid) = a.w.net.anchor_of(n).expect("end station on single track must be an anchor");
    assert_eq!(home, e);
    assert!((mid - 103.0).abs() < 0.001, "expected end_mid=103.0, got {mid}");
    let d = a.w.net.station_data(n).unwrap();
    let plats: Vec<_> = d.at.all().copied().collect();
    assert_eq!(plats.len(), 1, "{plats:?}");
    let crate::track::net::PlatformAt::On { face, .. } = plats[0];
    assert_eq!(face & crate::track::net::FACE_SIDES, crate::track::net::FACE_LEFT, "expected FACE_LEFT, got {face}");
}

#[test]
fn t6485_side_on_two_way_single_end_lays_its_loop() {
    let mut a = scenes::straight(1, 3000.0, &[]).a;
    let e = edge_under(&a, 40.0, 0.0);
    assert_eq!(a.add_station_as(3, e, 40.0, 0.0, 200, "End".into(), scenes::TEMPLATE_SIDE, 2, 40.0, 0.0), 0, "{}", a.issues());
    let n = a.last_stations()[0];
    let (home, _) = a.w.net.anchor_of(n).expect("end station must be an anchor");
    let d = a.w.net.station_data(n).unwrap();
    assert_eq!(d.at.all().count(), 2, "expected two platforms on the loop: {:?}", d.at);
    assert_eq!(a.w.net.edge_recs[home as usize].n(), 2, "expected passing loop track count 2");
    assert!(crate::track::loops::on_loop(&a.w.net, n, false), "expected passing loop under end station");
}

#[test]
fn t6485_end_node_click_is_the_edge_click() {
    let mut a = scenes::straight(1, 3000.0, &[]).a;
    let e_a = edge_under(&a, 40.0, 0.0);
    let end = a.w.net.edge_a[e_a as usize];
    let py = 10.0 * a.w.net.k_at(0.0);
    assert_eq!(a.add_station_as(1, end, 0.0, 0.0, 200, "End".into(), scenes::TEMPLATE_SINGLE, 1, 0.0, py), 0, "{}", a.issues());
    let na = a.last_stations()[0];

    let mut b = scenes::straight(1, 3000.0, &[]).a;
    let e_b = edge_under(&b, 40.0, 0.0);
    assert_eq!(b.add_station_as(3, e_b, 40.0, 0.0, 200, "End".into(), scenes::TEMPLATE_SINGLE, 1, 40.0, py), 0, "{}", b.issues());
    let nb = b.last_stations()[0];

    let (ha, ma) = a.w.net.anchor_of(na).expect("node click must place an anchor");
    let (hb, mb) = b.w.net.anchor_of(nb).expect("edge click must place an anchor");
    assert_eq!(ha, hb);
    assert!((ma - mb).abs() < 0.001, "mid {ma} vs {mb}");
    assert_eq!(a.w.net.station_data(na).unwrap().at, b.w.net.station_data(nb).unwrap().at);

    // T-7062: at a 2-port joint, kind-1 clicks pick the piece nearest the pointer instead of edge-id order.
    let joint_setup = || {
        let mut g = api_rich();
        assert_eq!(g.add_route(&[free(0.0, 0.0), free(1000.0, 0.0)].concat(), &[], 2, false), 0, "{}", g.issues());
        let e_west = g.route_pieces[0];
        let j = g.w.net.edge_b[e_west as usize];
        assert_eq!(g.add_route(&[crate::track::wasm::test_util::at_node(&g, j), free(2000.0, 0.0)].concat(), &[], 2, false), 0, "{}", g.issues());
        let e_east = g.route_pieces[0];
        assert!(e_west < e_east, "west piece must have lower id to test pointer over id order");
        (g, j, e_west, e_east)
    };
    let (mut g_east, j, _, e_east) = joint_setup();
    assert_eq!(g_east.add_station_as(1, j, 0.0, 0.0, 200, "East".into(), scenes::TEMPLATE_SIDE, 2, 1020.0, 0.0), 0, "{}", g_east.issues());
    let (home, _) = g_east.w.net.anchor_of(g_east.last_stations()[0]).expect("anchor on east piece");
    assert_eq!(home, e_east, "pointer east of 2-port joint must pick east piece despite higher edge id");

    let (mut g_west, j, e_west, _) = joint_setup();
    assert_eq!(g_west.add_station_as(1, j, 0.0, 0.0, 200, "West".into(), scenes::TEMPLATE_SIDE, 2, 980.0, 0.0), 0, "{}", g_west.issues());
    let (home, _) = g_west.w.net.anchor_of(g_west.last_stations()[0]).expect("anchor on west piece");
    assert_eq!(home, e_west, "pointer west of 2-port joint must pick west piece");

    // T-7062: pointer-less kind-1 and kind-4 clicks also place anchors and leave the track whole.
    const KIND_NODE: u32 = 1;
    const KIND_LEGACY_SPLIT: u32 = 4;
    let mut c = scenes::straight(2, 3000.0, &[]).a;
    let ec = edge_under(&c, 1500.0, 0.0);
    let end_c = c.w.net.edge_a[ec as usize];
    let live_edges = (0..c.w.net.edge_count() as u32).filter(|&k| c.w.net.edge_ok(k)).count();

    assert_eq!(c.add_station(KIND_NODE, end_c, 0.0, 0.0, 200, "End".into()), 0, "{}", c.issues());
    let end_st = c.last_stations()[0];
    assert_ne!(end_st, end_c, "pointer-less node click must not build a node station");
    assert_eq!(c.w.net.platform_len(end_c), 0, "track end node must stay bare");
    assert_eq!(c.w.net.anchor_of(end_st).map(|x| x.0), Some(ec), "pointer-less node click must place an anchor on the incident piece");

    assert_eq!(c.add_station(KIND_LEGACY_SPLIT, ec, 1500.0, 0.0, 200, "Mid".into()), 0, "{}", c.issues());
    let mid_st = c.last_stations()[0];
    assert_eq!(c.w.net.anchor_of(mid_st).map(|x| x.0), Some(ec), "kind 4 must place an anchor on the piece");
    let live_after = (0..c.w.net.edge_count() as u32).filter(|&k| c.w.net.edge_ok(k)).count();
    assert_eq!(live_after, live_edges, "kind 4 must leave the track whole instead of splitting it");
}

#[test]
fn t6485_picked_track_carries_across_a_joint() {
    let (mut a, drawn) = terminus_track(30.0);
    let py = -10.0 * a.w.net.k_at(0.0);
    let preview = hover_is_click(&mut a, drawn[0], 10.0, 0.0, 200, scenes::TEMPLATE_SINGLE, 1, 10.0, py, "End");
    let h = crate::track::wasm::stations::STATION_PICK_HEADER;
    assert!(((preview[h] + preview[h + 2]) / 2.0 - 103.0).abs() < 0.001, "hover box mid must match placed x=103: {preview:?}");
    let way = crate::track::wasm::test_util::preview_boxes_of(&a)[0].2.clone();
    assert!(way.len() >= 11, "{way:?}");
    assert!(((way[5] + way[way.len() - 3]) / 2.0 - 103.0).abs() < 0.001, "preview way mid must match placed x=103: {way:?}");
    let n = a.last_stations()[0];
    let (home, mid) = a.w.net.anchor_of(n).expect("end station must be an anchor");
    assert_eq!(home, drawn[1]);
    assert!((a.w.net.node_x[n as usize] - 103.0).abs() < 0.001, "x={}", a.w.net.node_x[n as usize]);
    assert!((mid - 73.0).abs() < 0.001, "mid={mid}");
    let d = a.w.net.station_data(n).unwrap();
    let plats: Vec<_> = d.at.all().copied().collect();
    assert_eq!(plats.len(), 1, "{plats:?}");
    let crate::track::net::PlatformAt::On { piece, key, face, .. } = plats[0];
    assert_eq!(piece, drawn[1]);
    assert_eq!(a.w.net.edge_recs[drawn[1] as usize].slot_of(key), Some(1), "expected right-hand track (slot 1)");
    assert_eq!(face & crate::track::net::FACE_SIDES, crate::track::net::FACE_RIGHT, "expected FACE_RIGHT, got {face}");

    // Crossover on the unpicked track (y = +2) within a platform length of the loose end: hover and click both slide
    // with the picked track (y = -2, clear past 206 m) to x = 103.
    let (mut b, _) = terminus_track(3000.0);
    draw_xo(&mut b, 140.0, 2.0, 260.0, -2.0);
    let eb = edge_under(&b, 10.0, 0.0);
    let py_b = -10.0 * b.w.net.k_at(0.0);
    hover_is_click(&mut b, eb, 10.0, 0.0, 200, scenes::TEMPLATE_SINGLE, 1, 10.0, py_b, "EndXo");
    let nb = b.last_stations()[0];
    assert!((b.w.net.node_x[nb as usize] - 103.0).abs() < 0.001, "x={}", b.w.net.node_x[nb as usize]);
}

#[test]
fn t6485_one_track_of_each_double_ending_together() {
    let mut a = api_rich();
    a.set_route_tangent(true);
    assert_eq!(a.add_route(&[free(0.0, 0.0), free(3000.0, 0.0)].concat(), &[], 2, false), 0, "{}", a.issues());
    let e0 = a.route_pieces[0];
    let k = a.w.net.k_at(0.0);
    a.set_route_beside(e0, e0);
    assert_eq!(a.add_route(&[free(0.0, 14.0 * k), free(3000.0, 14.0 * k)].concat(), &[], 2, false), 0, "{}", a.issues());
    a.set_route_beside(u32::MAX, u32::MAX);
    let e1 = a.route_pieces[0];
    let gap = a.beside_gap(e0, e0, 1.0, 2);
    let mid_y = gap / 2.0;

    hover_is_click(&mut a, e0, 10.0, 0.0, 200, scenes::TEMPLATE_SIDE, 2, 10.0, mid_y, "End");

    let placed = a.last_stations();
    assert_eq!(placed.len(), 2, "expected one anchor per double, got {placed:?}");
    let mut on_e0 = vec![];
    let mut on_e1 = vec![];
    for &st in &placed {
        let (home, _) = a.w.net.anchor_of(st).expect("anchor");
        for &crate::track::net::PlatformAt::On { piece, key, .. } in a.w.net.station_data(st).unwrap().at.all() {
            assert_eq!(piece, home);
            let slot = a.w.net.edge_recs[piece as usize].slot_of(key).unwrap();
            if piece == e0 { on_e0.push(slot); } else if piece == e1 { on_e1.push(slot); }
        }
    }
    assert_eq!(on_e0, vec![0], "expected inner (left) track of lower double e0");
    assert_eq!(on_e1, vec![1], "expected inner (right) track of upper double e1");
}

pub(super) fn t7329_scene_at(xo_a: f64, xo_b: f64, mid_x: f64) -> (TrackApi, u32, u32, u32) {
    let mut s = scenes::straight(2, 2400.0, &[(200.0, "A"), (1800.0, "B")]);
    draw_xo(&mut s.a, xo_a, -2.0, xo_b, 2.0);
    draw_xo(&mut s.a, 1620.0, 2.0, 1700.0, -2.0);
    assert_eq!(s.a.construct_all(), 0, "{}", s.a.issues());
    let l = s.a.new_line_id();
    assert_eq!(s.a.set_line_with_trains(l, &[s.stations[0], s.stations[1]], 4, 2, 1, 4, 0xff0000, "L".into()), 0, "{}", s.a.issues());
    assert!(s.a.w.svc.lines[l as usize].running && !s.a.line_broken(l));
    let xo = s.a.w.net.line_crossovers(l).into_iter().find(|&c| s.a.crossover_spot(c)[0] < 1000.0).expect("built crossover near A");
    assert!(s.a.w.net.edge_built[xo as usize]);
    let e = edge_under(&s.a, mid_x, 0.0);
    assert_eq!(s.a.add_station_as(3, e, mid_x, 0.0, 80, "Mid".into(), scenes::TEMPLATE_SIDE, 2, mid_x, 0.0), 0, "{}", s.a.issues());
    let mid = s.a.last_stations()[0];
    assert!(!s.a.w.net.station_built(mid));
    (s.a, mid, xo, l)
}

fn assert_no_xo_in(a: &TrackApi, lo: f64, hi: f64) {
    let net = &a.w.net;
    for e in live_edges(a) {
        if net.is_crossover_single(e) {
            let xa = net.node_x[net.edge_a[e as usize] as usize];
            let xb = net.node_x[net.edge_b[e as usize] as usize];
            assert!(!(lo..=hi).contains(&xa) && !(lo..=hi).contains(&xb), "crossover {e} has end inside [{lo}, {hi}]: ({xa}, {xb})");
        }
    }
}

fn assert_prices_agree(a: &mut TrackApi, tag: &str) -> f64 {
    let quote = a.blueprint_quote();
    let rows_sum: f64 = quote[1..].chunks(7).map(|r| r[6]).sum();
    let pieces_sum: f64 = a.blueprint_piece_costs().chunks(5).filter(|r| r[4] > 0.5).map(|r| r[3]).sum();
    let cash0 = a.cash();
    assert_eq!(a.construct_all(), 0, "{tag}: {}", a.issues());
    let left = a.blueprint_cost();
    assert!((quote[0] - left).abs() < 1e-6, "{tag}: off={} left={left}", quote[0]);
    let charged = cash0 - a.cash();
    let infra = charged - a.last_trains;
    assert!((rows_sum - charged).abs() < 1e-6, "{tag}: rows_sum={rows_sum} charged={charged}");
    assert!((pieces_sum - infra).abs() < 1e-6, "{tag}: pieces_sum={pieces_sum} infra={infra} (charged={charged}, trains={})", a.last_trains);
    charged
}

fn block_side(a: &mut TrackApi, x: f64) {
    let e = edge_under(a, x, 0.0);
    assert_eq!(a.add_station_as(3, e, x, 0.0, 80, "Block".into(), scenes::TEMPLATE_SIDE, 2, x, 0.0), 0, "{}", a.issues());
    let st = a.last_stations()[0];
    assert_eq!(a.construct(&[], &[st]), 0, "{}", a.issues());
}

fn assert_disabled_price(xo_a: f64, xo_b: f64, waited: bool) {
    let (mut a, mid, _, _) = t7329_scene_at(xo_a, xo_b, 520.0);
    if !waited {
        block_side(&mut a, 760.0);
    }
    assert_eq!(a.set_station_props(mid, 340, "Mid".into()), 0, "{}", a.issues());
    let before = a.blueprint_cost();
    assert_eq!(a.add_route(&[free(0.0, 5000.0), free(2000.0, 5000.0)].concat(), &[], 2, false), 0, "{}", a.issues());
    let route = a.blueprint_cost() - before;
    let mut off = a.route_pieces.clone();
    if waited {
        off.push(live_edges(&a).into_iter().find(|&e| a.w.net.is_blueprint_turnback(e)).expect("waiting crossover"));
    }
    assert_eq!(a.set_blueprint_off(&off, &[], true), 0, "{}", a.issues());
    let quote = a.blueprint_quote();
    if !waited {
        let station = |rows: Vec<f64>| rows.chunks_exact(5).find(|r| r[0] == 1.0 && r[1] == mid as f64).unwrap()[3];
        let replacement = station(a.blueprint_piece_costs()) - station(a.w.net.blueprint_piece_costs());
        let old = a.blueprint_cost() - quote[1..].chunks_exact(7).map(|r| r[6]).sum::<f64>();
        assert!(replacement > 0.0 && (route - old - replacement).abs() < 1e-6, "route={route} old={old} replacement={replacement}");
        assert!((quote[0] - route).abs() < 1e-6, "off={} route={route}", quote[0]);
    }
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let left = a.blueprint_cost();
    assert!((quote[0] - left).abs() < 1e-6, "waited={waited} off={} left={left}", quote[0]);
    let all_off = a.blueprint_quote();
    assert_eq!(all_off.len(), 1);
    assert!((all_off[0] - left).abs() < 1e-6, "waited={waited} all_off={all_off:?} left={left}");
}

#[test]
fn t7329_blueprint_lengthen_leaves_built_crossover_until_construct() {
    // Both setups: (1) xo between A and Mid (no waited bp xo), (2) xo beyond Mid (with waited bp xo).
    for (xo_a, xo_b, tag) in [(360.0, 440.0, "no_waited"), (620.0, 700.0, "with_waited")] {
        assert_disabled_price(xo_a, xo_b, tag == "with_waited");
        let (mut a, mid, xo, l) = t7329_scene_at(xo_a, xo_b, 520.0);
        if tag == "no_waited" {
            block_side(&mut a, 760.0);
        } else {
            assert!(live_edges(&a).into_iter().any(|e| a.w.net.is_blueprint_turnback(e)), "with_waited must have a waited blueprint crossover");
        }
        let cash0 = a.cash();
        let path0 = a.w.net.line_path(l).to_vec();
        let rt0 = a.w.svc.lines[l as usize].round_trip[0];
        assert_eq!(a.platform_cost(&[mid], 340), [0.0], "{tag}");
        // Rename does no route search.
        let _ = crate::track::scans::take();
        assert_eq!(a.set_station_props(mid, 80, "Mid Renamed".into()), 0, "{tag}: {}", a.issues());
        assert_eq!(crate::track::scans::take()[crate::track::scans::Scan::RouteCycle as usize], 0, "{tag}: rename searched");
        assert_eq!(a.set_station_props(mid, 340, "Mid".into()), 0, "{tag}: {}", a.issues());
        assert_eq!(a.cash(), cash0, "{tag}");
        assert!(a.w.net.edge_ok(xo) && a.w.net.edge_built[xo as usize], "{tag}");
        assert_eq!(a.w.net.line_path(l), path0.as_slice(), "{tag}");
        assert!((a.w.svc.lines[l as usize].round_trip[0] - rt0).abs() < 1e-6, "{tag}");
        assert!(a.w.svc.lines[l as usize].running && !a.line_broken(l), "{tag}");
        let cover_len: f64 = a.w.net.platform_cover(mid).iter().map(|c| c.to - c.from).sum();
        assert!((cover_len - 340.0).abs() < 1e-3, "{tag}: cover_len={cover_len}");

        assert_eq!(a.undo(), 0, "{tag}: {}", a.issues());
        assert_eq!(a.w.net.platform_len(mid), 80, "{tag}");
        assert_eq!(a.set_station_props(mid, 340, "Mid".into()), 0, "{tag}: {}", a.issues());

        let charged = assert_prices_agree(&mut a, tag);
        assert!(charged > 0.0, "{tag}");
        assert_no_xo_in(&a, 350.0, 690.0);
        assert!(a.w.svc.lines[l as usize].running && !a.line_broken(l), "{tag}");
        let new_xo = a.w.net.line_crossovers(l).into_iter().find(|&c| a.crossover_spot(c)[0] < 1000.0).expect("replacement crossover");
        assert!(a.w.net.edge_built[new_xo as usize], "{tag}");
    }

    // Station alone: quote == charge == built-first twin's construct + lengthen.
    let (mut a, mid, _, l) = t7329_scene_at(360.0, 440.0, 520.0);
    block_side(&mut a, 760.0);
    let (mut twin, twin_mid, _, _) = t7329_scene_at(360.0, 440.0, 520.0);
    block_side(&mut twin, 760.0);
    let twin_cash0 = twin.cash();
    assert_eq!(twin.construct(&[], &[twin_mid]), 0, "{}", twin.issues());
    assert_eq!(twin.set_station_props(twin_mid, 340, "Mid".into()), 0, "{}", twin.issues());
    let twin_total = twin_cash0 - twin.cash();

    assert_eq!(a.set_station_props(mid, 340, "Mid".into()), 0, "{}", a.issues());
    let quote = a.construct_cost(&[], &[mid]).unwrap();
    let cash0 = a.cash();
    assert_eq!(a.construct(&[], &[mid]), 0, "{}", a.issues());
    let charged = cash0 - a.cash();
    assert!((quote - charged).abs() < 1e-6, "quote={quote} charged={charged}");
    assert!((charged - twin_total).abs() < 1e-6, "charged={charged} twin_total={twin_total}");
    assert_no_xo_in(&a, 350.0, 690.0);
    assert!(a.w.svc.lines[l as usize].running && !a.line_broken(l));

    // With auto crossovers off and open track east, lengthening shifts clear of the built crossover (E31).
    let (mut b_open, mid_open, xo_open, _) = t7329_scene_at(360.0, 440.0, 520.0);
    auto_off(&mut b_open);
    assert_eq!(b_open.set_station_props(mid_open, 340, "Mid".into()), 0, "{}", b_open.issues());
    assert!(b_open.w.net.edge_ok(xo_open) && b_open.w.net.edge_built[xo_open as usize], "built crossover stays untouched");

    // Kept refusals: lengthening with auto crossovers off when both sides are blocked, and placing over a built crossover.
    let (mut b, mid_b, _, _) = t7329_scene_at(360.0, 440.0, 520.0);
    let e_east = edge_under(&b, 615.0, 0.0);
    assert_eq!(b.add_station_as(3, e_east, 615.0, 0.0, 80, "East".into(), scenes::TEMPLATE_SIDE, 2, 615.0, 0.0), 0, "{}", b.issues());
    let east_st = b.last_stations()[0];
    assert_eq!(b.construct(&[], &[east_st]), 0, "{}", b.issues());
    auto_off(&mut b);
    assert_ne!(b.set_station_props(mid_b, 340, "Mid".into()), 0);
    assert_eq!(meets_of(&b.issue_kinds()), "Junction");
    let mut c = scenes::straight(2, 2400.0, &[(200.0, "A"), (1800.0, "B")]);
    draw_xo(&mut c.a, 360.0, -2.0, 440.0, 2.0);
    assert_eq!(c.a.construct_all(), 0, "{}", c.a.issues());
    let e_place = edge_under(&c.a, 520.0, 0.0);
    assert_ne!(c.a.add_station_as(3, e_place, 520.0, 0.0, 340, "Over".into(), scenes::TEMPLATE_SIDE, 2, 520.0, 0.0), 0);
    assert_eq!(meets_of(&c.a.issue_kinds()), "Junction");
}

#[test]
fn t7329_island_blueprint_lengthen_over_built_crossover() {
    let make = || {
        let mut s = scenes::straight(2, 2400.0, &[(200.0, "A"), (2200.0, "B")]);
        draw_xo(&mut s.a, 860.0, -2.0, 940.0, 2.0);
        draw_xo(&mut s.a, 1220.0, -2.0, 1300.0, 2.0);
        draw_xo(&mut s.a, 1920.0, 2.0, 2000.0, -2.0);
        assert_eq!(s.a.construct_all(), 0, "{}", s.a.issues());
        let l = s.a.new_line_id();
        assert_eq!(s.a.set_line_with_trains(l, &[s.stations[0], s.stations[1]], 4, 2, 1, 4, 0xff0000, "L".into()), 0, "{}", s.a.issues());
        let mut a = s.a;
        let rails_before = a.rail_polylines();
        let e = edge_under(&a, 1020.0, 0.0);
        assert_eq!(a.add_station_as(3, e, 1020.0, 0.0, 80, "Mid".into(), scenes::TEMPLATE_ISLAND, 2, 1020.0, 0.0), 0, "{}", a.issues());
        let mid = a.last_stations()[0];
        (a, mid, l, rails_before)
    };
    let (mut a, mid, l, rails_before) = make();
    assert_eq!(a.rail_polylines(), rails_before, "placing blueprint island did not move built track");
    let cash0 = a.cash();
    assert_eq!(a.set_station_props(mid, 340, "Mid".into()), 0, "island lengthen over built crossover: {}", a.issues());
    assert_eq!(a.cash(), cash0);
    assert_eq!(a.rail_polylines(), rails_before, "lengthening blueprint island did not move built track");
    assert!(a.w.svc.lines[l as usize].running && !a.line_broken(l));
    // One undo restores length; re-apply then Construct alone matches quote and built-first twin rails.
    assert_eq!(a.undo(), 0, "{}", a.issues());
    assert_eq!(a.w.net.platform_len(mid), 80);
    assert_eq!(a.set_station_props(mid, 340, "Mid".into()), 0, "{}", a.issues());
    let quote = a.construct_cost(&[], &[mid]).unwrap();
    let cash_c = a.cash();
    assert_eq!(a.construct(&[], &[mid]), 0, "{}", a.issues());
    let charged = cash_c - a.cash();
    assert!((quote - charged).abs() < 1e-6, "quote={quote} charged={charged}");
    assert_no_xo_in(&a, 850.0, 1190.0);
    assert_ne!(a.rail_polylines(), rails_before, "Construct lays the island spread");
    assert!(a.w.svc.lines[l as usize].running && !a.line_broken(l));

    // Twin built first, then lengthened: same station spread pushes (shift magnitude) and clear crossover.
    let (mut twin, tmid, _, _) = make();
    assert_eq!(twin.construct(&[], &[tmid]), 0, "{}", twin.issues());
    assert_eq!(twin.set_station_props(tmid, 340, "Mid".into()), 0, "{}", twin.issues());
    let (ea, sa) = a.w.net.anchor_of(mid).unwrap();
    let (et, st) = twin.w.net.anchor_of(tmid).unwrap();
    let off_a = a.w.net.slot_offs_m(ea, sa);
    let off_t = twin.w.net.slot_offs_m(et, st);
    assert_eq!(off_a.len(), off_t.len());
    for (x, y) in off_a.iter().zip(&off_t) {
        assert!((x - y).abs() < 1e-3, "island spread offs differ: {off_a:?} vs {off_t:?}");
    }
}

fn draw_xo_on(a: &mut TrackApi, e: u32, x0: f64, y0: f64, x1: f64, y1: f64) {
    a.set_route_join(&[x0, y0, x1, y1]);
    assert_eq!(a.add_route(&[[2.0, e as f64, x0, y0, 0.0], [2.0, e as f64, x1, y1, 0.0]].concat(), &[], 1, false), 0, "{}", a.issues());
}

#[test]
fn t7329_island_quad_and_beside_crossover() {
    let make_quad = |xo_on_pair2: bool| {
        let mut a = api_rich();
        assert_eq!(a.add_route(&[free(0.0, 0.0), free(2400.0, 0.0)].concat(), &[], 2, false), 0, "{}", a.issues());
        let e1 = a.route_pieces[0];
        let k = a.w.net.k_at(0.0);
        let y2 = 9.0 * k;
        a.set_route_beside(e1, e1);
        assert_eq!(a.add_route(&[free(0.0, y2), free(2400.0, y2)].concat(), &[], 2, false), 0, "{}", a.issues());
        let e2 = a.route_pieces[0];
        let y2 = a.w.net.node_y[a.w.net.edge_a[e2 as usize] as usize];
        a.set_route_beside(u32::MAX, u32::MAX);
        if xo_on_pair2 {
            draw_xo_on(&mut a, e2, 860.0, y2 - 2.0 * k, 940.0, y2 + 2.0 * k);
        } else {
            draw_xo(&mut a, 860.0, -2.0 * k, 940.0, 2.0 * k);
            draw_xo(&mut a, 1220.0, -2.0 * k, 1300.0, 2.0 * k);
        }
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        let e = edge_under(&a, 1020.0, 0.0);
        assert_eq!(a.add_station_as(3, e, 1020.0, 0.0, 80, "Isl".into(), scenes::TEMPLATE_ISLAND, 2, 1020.0, 0.0), 0, "{}", a.issues());
        let st = a.last_stations()[0];
        (a, st, y2)
    };
    // (a) Crossover on pair 1-2: lengthening blueprint island passes it, holds pair 3-4 until Construct, then pushes pair 3-4.
    let (mut a, st, y2) = make_quad(false);
    let rails0 = a.rail_polylines();
    assert_eq!(a.set_station_props(st, 340, "Isl".into()), 0, "quad island over own xo: {}", a.issues());
    assert_eq!(a.rail_polylines(), rails0, "built tracks stay put at click");
    let e2_pre = edge_under(&a, 1020.0, y2);
    let planned_pushes = a.w.net.compute_station_spread(st, crate::track::net::SpreadAsk { planned: true, ..Default::default() }).1.expect("planned spread");
    assert!(planned_pushes.iter().any(|p| p.piece == e2_pre && p.d.out() > 0.1), "planned spread must include pair 3-4");
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert_no_xo_in(&a, 850.0, 1190.0);
    let e2 = edge_under(&a, 1020.0, y2);
    let k2 = a.w.net.edge_recs[e2 as usize].recs()[0].key;
    assert!(a.pushed_at(e2, k2, 1020.0).abs() > 0.1, "pair beside pushed after Construct");

    // (b) Crossover ONLY on tracks 3-4 beside the island: Construct won't clear it, so click refuses as on master.
    let (mut b, stb, _) = make_quad(true);
    assert_ne!(b.set_station_props(stb, 340, "Isl".into()), 0, "crossover on beside pair must refuse at click");
    assert!(b.issue_kinds().contains("NoRoomToSpread"), "{}", b.issue_kinds());
}

#[test]
fn t7329_island_facing_partner_and_curve() {
    // (a) Side platform blueprint lengthened over a built crossover, then gains a facing partner on parallel track.
    let mut a = api_rich();
    assert_eq!(a.add_route(&[free(0.0, 0.0), free(2400.0, 0.0)].concat(), &[], 2, false), 0, "{}", a.issues());
    let e1 = a.route_pieces[0];
    let k = a.w.net.k_at(0.0);
    let y2 = 14.0 * k;
    a.set_route_beside(e1, e1);
    assert_eq!(a.add_route(&[free(0.0, y2), free(2400.0, y2)].concat(), &[], 2, false), 0, "{}", a.issues());
    let e2_init = a.route_pieces[0];
    let y2 = a.w.net.node_y[a.w.net.edge_a[e2_init as usize] as usize];
    a.set_route_beside(u32::MAX, u32::MAX);
    draw_xo(&mut a, 860.0, -2.0 * k, 940.0, 2.0 * k);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    block_side(&mut a, 1260.0);
    let rails0 = a.rail_polylines();
    let e = edge_under(&a, 1020.0, 0.0);
    assert_eq!(a.add_station_as(3, e, 1020.0, 0.0, 80, "Side".into(), scenes::TEMPLATE_SIDE, 2, 1020.0, 0.0), 0, "{}", a.issues());
    let s1 = a.last_stations()[0];
    assert_eq!(a.set_station_props(s1, 340, "Side".into()), 0, "{}", a.issues());
    let e2 = edge_under(&a, 1020.0, y2);
    assert_eq!(a.add_station_as(3, e2, 1020.0, y2, 80, "Partner".into(), scenes::TEMPLATE_SIDE, 2, 1020.0, y2), 0, "{}", a.issues());
    assert_eq!(a.rail_polylines(), rails0, "built tracks stay put after gaining facing partner");
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert_no_xo_in(&a, 850.0, 1190.0);

    // (b) Island over a built crossover on a curve.
    let mut c = api_rich();
    assert_eq!(c.add_route(&[free(0.0, 0.0), free(2400.0, 1200.0)].concat(), &[1200.0, 0.0, 1200.0, 0.0], 2, false), 0, "{}", c.issues());
    let ce = c.route_pieces[0];
    let len = c.w.net.edge_len[ce as usize];
    let (x0, y0, th0) = crate::track::geom::pos_at(c.w.net.edge_pieces(ce), len * 0.42);
    let (x1, y1, th1) = crate::track::geom::pos_at(c.w.net.edge_pieces(ce), len * 0.42 + 80.0);
    let (mx, my, _) = crate::track::geom::pos_at(c.w.net.edge_pieces(ce), len * 0.42 + 160.0);
    let (x2, y2, th2) = crate::track::geom::pos_at(c.w.net.edge_pieces(ce), len * 0.42 + 360.0);
    let (x3, y3, th3) = crate::track::geom::pos_at(c.w.net.edge_pieces(ce), len * 0.42 + 440.0);
    let ck = c.w.net.k_at(y0);
    draw_xo_on(&mut c, ce, x0 + (-th0.sin()) * 2.0 * ck, y0 + th0.cos() * 2.0 * ck, x1 - (-th1.sin()) * 2.0 * ck, y1 - th1.cos() * 2.0 * ck);
    let ce2 = edge_under(&c, x2, y2);
    draw_xo_on(&mut c, ce2, x2 + (-th2.sin()) * 2.0 * ck, y2 + th2.cos() * 2.0 * ck, x3 - (-th3.sin()) * 2.0 * ck, y3 - th3.cos() * 2.0 * ck);
    assert_eq!(c.construct_all(), 0, "{}", c.issues());
    let c_rails0 = c.rail_polylines();
    let me = edge_under(&c, mx, my);
    assert_eq!(c.add_station_as(3, me, mx, my, 80, "CurveIsl".into(), scenes::TEMPLATE_ISLAND, 2, mx, my), 0, "{}", c.issues());
    let cmid = c.last_stations()[0];
    assert_eq!(c.set_station_props(cmid, 340, "CurveIsl".into()), 0, "curve island lengthen: {}", c.issues());
    assert_eq!(c.rail_polylines(), c_rails0, "curve built tracks stay put at click");
    let c_quote = c.construct_cost(&[], &[cmid]).unwrap();
    let c_cash0 = c.cash();
    assert_eq!(c.construct_all(), 0, "curve island construct: {}", c.issues());
    let c_charged = c_cash0 - c.cash();
    assert!((c_quote - c_charged).abs() < 1e-6, "curve quote={c_quote} charged={c_charged}");
}

#[test]
fn t7329_prices_joined_passage_and_scissors() {
    // 1. Joined blueprint station across two parallel doubles (one stop node covers a built crossover).
    for with_xo in [false, true] {
        let mut a = api_rich();
        assert_eq!(a.add_route(&[free(0.0, 0.0), free(2400.0, 0.0)].concat(), &[], 2, false), 0, "{}", a.issues());
        let e1 = a.route_pieces[0];
        let k = a.w.net.k_at(0.0);
        let y2 = 14.0 * k;
        a.set_route_beside(e1, e1);
        assert_eq!(a.add_route(&[free(0.0, y2), free(2400.0, y2)].concat(), &[], 2, false), 0, "{}", a.issues());
        let e2 = a.route_pieces[0];
        let y2 = a.w.net.node_y[a.w.net.edge_a[e2 as usize] as usize];
        a.set_route_beside(u32::MAX, u32::MAX);
        assert_eq!(a.add_station_as(3, e1, 200.0, 0.0, 100, "A".into(), scenes::TEMPLATE_SIDE, 2, 200.0, 0.0), 0, "{}", a.issues());
        let sa = a.last_stations()[0];
        assert_eq!(a.add_station_as(3, e1, 1800.0, 0.0, 100, "B".into(), scenes::TEMPLATE_SIDE, 2, 1800.0, 0.0), 0, "{}", a.issues());
        let sb = a.last_stations()[0];
        if with_xo {
            draw_xo(&mut a, 860.0, -2.0 * k, 940.0, 2.0 * k);
            draw_xo(&mut a, 1220.0, -2.0 * k, 1300.0, 2.0 * k);
        }
        draw_xo(&mut a, 1620.0, 2.0 * k, 1700.0, -2.0 * k);
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        let l = a.new_line_id();
        assert_eq!(a.set_line_with_trains(l, &[sa, sb], 4, 2, 1, 4, 0xff0000, "L".into()), 0, "{}", a.issues());
        let e_lo = edge_under(&a, 1020.0, 0.0);
        assert_eq!(a.add_station_as(3, e_lo, 1020.0, 0.0, 80, "Join".into(), scenes::TEMPLATE_SIDE, 2, 1020.0, 0.0), 0, "with_xo={with_xo} lo: {}", a.issues());
        let s_lo = a.last_stations()[0];
        let e_hi = edge_under(&a, 1020.0, y2);
        assert_eq!(a.add_station_as(3, e_hi, 1020.0, y2, 80, "Join".into(), scenes::TEMPLATE_SIDE, 2, 1020.0, y2), 0, "with_xo={with_xo} hi (y2={y2}): {}", a.issues());
        let s_hi = a.last_stations()[0];
        assert_eq!(a.w.net.station_of(s_lo), a.w.net.station_of(s_hi), "joined station");
        assert_eq!(a.set_station_props(s_lo, 340, "Join".into()), 0, "with_xo={with_xo} lengthen: {}", a.issues());
        assert_prices_agree(&mut a, if with_xo { "joined_with_xo" } else { "joined_no_xo" });
    }

    // 2. Passage-linked blueprint station over a built crossover.
    let (mut p, pmid, _, _) = t7329_scene_at(360.0, 440.0, 520.0);
    block_side(&mut p, 760.0);
    let pk = p.w.net.k_at(0.0);
    assert_eq!(p.add_route(&[free(400.0, 120.0 * pk), free(1000.0, 120.0 * pk)].concat(), &[], 2, false), 0, "{}", p.issues());
    let pe = p.route_pieces[0];
    assert_eq!(p.add_station_as(3, pe, 520.0, 120.0 * pk, 80, "Near".into(), scenes::TEMPLATE_SIDE, 2, 520.0, 120.0 * pk), 0, "{}", p.issues());
    let near = p.last_stations()[0];
    assert_eq!(p.construct(&[pe], &[near]), 0, "{}", p.issues());
    assert_eq!(p.link_stations(pmid, near), 0, "{}", p.issues());
    assert_eq!(p.set_station_props(pmid, 340, "Mid".into()), 0, "{}", p.issues());
    assert_prices_agree(&mut p, "passage");

    // 3. Two crossovers sharing a joint (Terminal scissors) in the way.
    let (mut s, end_st, _, sl) = terminus_line(false);
    assert_eq!(s.set_station_upgrade(&[end_st], crate::track::upgrades::TERMINAL, true), 0, "{}", s.issues());
    assert!(s.w.net.line_crossovers(sl).len() >= 3);
    let s_edges: Vec<u32> = live_edges(&s).into_iter().filter(|&e| !s.w.net.edge_built[e as usize]).collect();
    let other_st = s.line_stops(sl)[0];
    assert_eq!(s.construct(&s_edges, &[other_st]), 0, "{}", s.issues());
    assert_eq!(s.set_station_props(end_st, 340, "End".into()), 0, "{}", s.issues());
    assert!(s.w.net.crossovers_in_way(end_st).len() >= 2, "scissors has >=2 built crossovers in way");
    assert_prices_agree(&mut s, "scissors");

    // 4. Two blueprint stations reaching the same built crossover: paid once.
    let (mut t, m1, _, _) = t7329_scene_at(620.0, 700.0, 520.0);
    block_side(&mut t, 980.0);
    let e2 = edge_under(&t, 800.0, 0.0);
    assert_eq!(t.add_station_as(3, e2, 800.0, 0.0, 80, "Mid2".into(), scenes::TEMPLATE_SIDE, 2, 800.0, 0.0), 0, "{}", t.issues());
    let m2 = t.last_stations()[0];
    assert_eq!(t.set_station_props(m1, 340, "Mid".into()), 0, "{}", t.issues());
    assert_eq!(t.set_station_props(m2, 240, "Mid2".into()), 0, "{}", t.issues());
    assert_prices_agree(&mut t, "two_stations_one_xo");

    // 5. Two close blueprint stations over two crossovers (folded from t7329_two_close_blueprint_stations_over_two_crossovers).
    let mut s = scenes::straight(2, 2400.0, &[(300.0, "A"), (1800.0, "B")]);
    let (st_a, st_b) = (s.stations[0], s.stations[1]);
    draw_xo(&mut s.a, 400.0, -2.0, 480.0, 2.0);
    draw_xo(&mut s.a, 1620.0, 2.0, 1700.0, -2.0);
    let unbuilt_edges: Vec<u32> = (0..s.a.w.net.edge_count() as u32)
        .filter(|&e| s.a.w.net.edge_ok(e) && !s.a.w.net.edge_built[e as usize])
        .collect();
    assert_eq!(s.a.construct(&unbuilt_edges, &[st_b]), 0, "{}", s.a.issues());
    assert!(!s.a.w.net.station_built(st_a) && s.a.w.net.station_built(st_b));
    let l = s.a.new_line_id();
    assert_eq!(s.a.set_line_with_trains(l, &[st_a, st_b], 4, 2, 1, 4, 0xff0000, "L".into()), 0, "{}", s.a.issues());
    draw_xo(&mut s.a, 610.0, -2.0, 690.0, 2.0);
    let xo2_edges: Vec<u32> = (0..s.a.w.net.edge_count() as u32)
        .filter(|&e| s.a.w.net.edge_ok(e) && !s.a.w.net.edge_built[e as usize])
        .collect();
    assert_eq!(s.a.construct(&xo2_edges, &[]), 0, "{}", s.a.issues());
    block_side(&mut s.a, 1060.0);
    let e2 = edge_under(&s.a, 790.0, 0.0);
    assert_eq!(s.a.add_station_as(3, e2, 790.0, 0.0, 80, "M2".into(), scenes::TEMPLATE_SIDE, 2, 790.0, 0.0), 0, "{}", s.a.issues());
    let m2 = s.a.last_stations()[0];
    assert_eq!(s.a.set_station_props(st_a, 400, "A".into()), 0, "{}", s.a.issues());
    assert_eq!(s.a.set_station_props(m2, 400, "M2".into()), 0, "{}", s.a.issues());
    assert!(s.a.w.net.line_crossovers(l).iter().any(|&c| s.a.crossover_spot(c)[0] < 500.0), "L should start on xo1");
    assert!(st_a < m2, "clears run in node id order");
    assert!(!s.a.w.net.crossovers_in_way(st_a).is_empty() && !s.a.w.net.crossovers_in_way(m2).is_empty());

    assert_prices_agree(&mut s.a, "terminus_then_mid");
    assert!(s.a.runs_join(l) && !s.a.line_broken(l), "line broke on Construct");
    assert!(
        s.a.w.net.line_crossovers(l).iter().any(|&c| {
            let x = s.a.crossover_spot(c)[0];
            s.a.w.net.edge_built[c as usize] && (500.0..590.0).contains(&x)
        }),
        "expected built replacement crossover in 500..590"
    );
    assert_no_xo_in(&s.a, 100.0, 500.0);
    assert_no_xo_in(&s.a, 590.0, 990.0);
}

#[test]
fn t7329_reload_two_way_and_twice_and_between_ends() {
    // 1. After a reload: built automatic crossover (`is_auto_turnback`) with far side two-way; Construct straight away vs after save/load.
    let make_tw = || {
        let (mut a, _, _, l) = terminus_line(true);
        a.finalize_line_crossovers(l);
        let xo = a.w.net.line_crossovers(l).into_iter().find(|&c| a.crossover_spot(c)[0] < 500.0).expect("auto xo near End");
        assert!(a.w.net.is_auto_turnback(xo) && a.w.net.edge_built[xo as usize], "must be a built automatic crossover");
        let sx = a.crossover_spot(xo)[0];
        let mid_x = sx + 120.0;
        let far_x = mid_x + 260.0;
        let far = edge_under(&a, far_x, 0.0);
        assert_eq!(a.set_tracks_way(&[far, far], &[0, 1], &[3, 3]), 0, "{}", a.issues());
        block_side(&mut a, mid_x + 215.0);
        let me = edge_under(&a, mid_x, 0.0);
        assert_eq!(a.add_station_as(3, me, mid_x, 0.0, 80, "Mid".into(), scenes::TEMPLATE_SIDE, 2, mid_x, 0.0), 0, "{}", a.issues());
        let mid = a.last_stations()[0];
        assert_eq!(a.set_station_props(mid, 340, "Mid".into()), 0, "{}", a.issues());
        (a, far_x, l)
    };
    let (mut direct, far_x, dl) = make_tw();
    let dc0 = direct.cash();
    assert_eq!(direct.construct_all(), 0, "{}", direct.issues());
    let d_charge = dc0 - direct.cash();
    let d_ways = direct.w.net.slot_ways(edge_under(&direct, far_x, 0.0));

    let (orig, _, _) = make_tw();
    let mut loaded = api_rich();
    assert!(loaded.load(&orig.save()));
    loaded.set_fleets(&orig.fleets());
    let lc0 = loaded.cash();
    assert_eq!(loaded.construct_all(), 0, "{}", loaded.issues());
    let l_charge = lc0 - loaded.cash();
    let l_ways = loaded.w.net.slot_ways(edge_under(&loaded, far_x, 0.0));
    assert_eq!(d_ways, l_ways, "track directions match after reload");
    assert!((d_charge - l_charge).abs() < 1e-6, "charge matches after reload: {d_charge} vs {l_charge}");
    assert!(direct.w.svc.lines[dl as usize].running && loaded.w.svc.lines[dl as usize].running);

    // 2. Lengthened twice with a second crossover further out: both stand until Construct, then Construct moves both.
    let mut s = scenes::straight(2, 2400.0, &[(200.0, "A"), (1800.0, "B")]);
    let xo1 = draw_xo(&mut s.a, 480.0, -2.0, 560.0, 2.0);
    let xo2 = draw_xo(&mut s.a, 380.0, -2.0, 460.0, 2.0);
    draw_xo(&mut s.a, 1620.0, 2.0, 1700.0, -2.0);
    assert_eq!(s.a.construct_all(), 0, "{}", s.a.issues());
    let l2 = s.a.new_line_id();
    assert_eq!(s.a.set_line_with_trains(l2, &[s.stations[0], s.stations[1]], 4, 2, 1, 4, 0xff0000, "L2".into()), 0, "{}", s.a.issues());
    block_side(&mut s.a, 870.0);
    let e = edge_under(&s.a, 620.0, 0.0);
    assert_eq!(s.a.add_station_as(3, e, 620.0, 0.0, 80, "Twice".into(), scenes::TEMPLATE_SIDE, 2, 620.0, 0.0), 0, "{}", s.a.issues());
    let tw = s.a.last_stations()[0];
    assert_eq!(s.a.set_station_props(tw, 240, "Twice".into()), 0, "{}", s.a.issues());
    assert!(s.a.w.net.edge_ok(xo1) && s.a.w.net.edge_ok(xo2), "both crossovers still stand after first lengthen");
    assert_eq!(s.a.set_station_props(tw, 400, "Twice".into()), 0, "{}", s.a.issues());
    assert!(s.a.w.net.edge_ok(xo1) && s.a.w.net.edge_ok(xo2), "both crossovers still stand before Construct");
    assert_prices_agree(&mut s.a, "twice");
    assert_no_xo_in(&s.a, 420.0, 820.0);

    // 3. Between the ends of a long high-speed crossover: blueprint station resting between its ends constructs,
    // while placing a new station there is still refused.
    let mut h = api_rich();
    h.set_route_kind(1);
    assert_eq!(h.add_route(&[free(0.0, 0.0), free(3000.0, 0.0)].concat(), &[], 2, false), 0, "{}", h.issues());
    draw_xo(&mut h, 600.0, -2.0, 1100.0, 2.0);
    assert_eq!(h.construct_all(), 0, "{}", h.issues());
    let host = edge_under(&h, 850.0, 0.0);
    assert_ne!(h.add_station_as(3, host, 850.0, 0.0, 80, "NewBetween".into(), scenes::TEMPLATE_SIDE, 2, 850.0, 0.0), 0);
    assert!(h.issue_kinds().contains("PlatformCrossing"), "{}", h.issue_kinds());
    let mut h2 = api_rich();
    h2.set_route_kind(1);
    assert_eq!(h2.add_route(&[free(0.0, 0.0), free(3000.0, 0.0)].concat(), &[], 2, false), 0, "{}", h2.issues());
    let h_xo = draw_xo(&mut h2, 160.0, -2.0, 560.0, 2.0);
    assert_eq!(h2.construct_all(), 0, "{}", h2.issues());
    let end_e = edge_under(&h2, 50.0, 0.0);
    assert_eq!(h2.add_station_as(3, end_e, 40.0, 0.0, 80, "EndH".into(), scenes::TEMPLATE_SIDE, 2, 40.0, 0.0), 0, "{}", h2.issues());
    let eh = h2.last_stations()[0];
    // E31 slides the middle past x=160 onto the crossover host piece [160, 560]; crossover stands until Construct.
    assert_eq!(h2.set_station_props(eh, 400, "EndH".into()), 0, "{}", h2.issues());
    assert!(h2.w.net.node_x[eh as usize] > 160.0 && h2.w.net.node_x[eh as usize] < 560.0);
    assert!(h2.w.net.edge_ok(h_xo) && h2.w.net.edge_built[h_xo as usize], "HSR crossover stands before Construct");
    assert_eq!(h2.construct_all(), 0, "{}", h2.issues());
    assert_no_xo_in(&h2, 0.0, 410.0);
}

#[test]
fn t7329_end_station_no_room_and_node_station() {
    // 1. End station (E31): blueprint end station lengthened past built crossover keeps its end; planned line routes before & after Construct.
    let (mut a, end_st, _, l) = terminus_line(false);
    // Construct track + Other + crossover, leaving End in blueprint.
    let end_edges: Vec<u32> = live_edges(&a).into_iter().filter(|&e| !a.w.net.edge_built[e as usize]).collect();
    let other_st = a.line_stops(l)[0];
    assert_eq!(a.construct(&end_edges, &[other_st]), 0, "{}", a.issues());
    assert!(!a.w.net.station_built(end_st));
    let xos0 = a.w.net.line_crossovers(l);
    assert!(xos0.iter().any(|&c| a.w.net.edge_built[c as usize] && a.crossover_spot(c)[0] < 350.0));
    let cash0 = a.cash();
    assert_eq!(a.set_station_props(end_st, 400, "End".into()), 0, "{}", a.issues());
    assert_eq!(a.cash(), cash0);
    assert!((a.w.net.node_x[end_st as usize] - 203.0).abs() < 0.01, "E31 kept end: x={}", a.w.net.node_x[end_st as usize]);
    assert!(a.runs_join(l) && !a.line_broken(l), "planned line keeps route before Construct");
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert!(a.runs_join(l) && !a.line_broken(l), "line keeps route after Construct");

    // 2. No room: running line keeps running until Construct and is broken after it.
    let mut nr = scenes::straight(2, 700.0, &[(80.0, "A"), (620.0, "B")]);
    draw_xo(&mut nr.a, 200.0, -2.0, 280.0, 2.0);
    assert_eq!(nr.a.construct_all(), 0, "{}", nr.a.issues());
    let nl = nr.a.new_line_id();
    assert_eq!(nr.a.set_line_with_trains(nl, &[nr.stations[0], nr.stations[1]], 4, 2, 1, 4, 0xff0000, "NR".into()), 0, "{}", nr.a.issues());
    assert!(nr.a.w.svc.lines[nl as usize].running && !nr.a.line_broken(nl));
    let ne = edge_under(&nr.a, 350.0, 0.0);
    assert_eq!(nr.a.add_station_as(3, ne, 350.0, 0.0, 80, "Mid".into(), scenes::TEMPLATE_SIDE, 2, 350.0, 0.0), 0, "{}", nr.a.issues());
    let nmid = nr.a.last_stations()[0];
    assert_eq!(nr.a.set_station_props(nmid, 400, "Mid".into()), 0, "{}", nr.a.issues());
    assert!(nr.a.w.svc.lines[nl as usize].running && !nr.a.line_broken(nl), "still running before Construct");
    assert_eq!(nr.a.construct_all(), 0, "{}", nr.a.issues());
    assert!(nr.a.line_broken(nl), "broken after Construct when no room for replacement");

    // 3. Station at a node (unbuilt): lengthening over a built crossover works and charges at the click as on master.
    let mut ns = scenes::straight(2, 2400.0, &[(1800.0, "B")]);
    draw_xo(&mut ns.a, 200.0, -2.0, 280.0, 2.0);
    draw_xo(&mut ns.a, 1620.0, 2.0, 1700.0, -2.0);
    assert_eq!(ns.a.construct_all(), 0, "{}", ns.a.issues());
    let end_node = ns.a.w.net.edge_a[edge_under(&ns.a, 50.0, 0.0) as usize];
    crate::track::tests::station(&mut ns.a.w, end_node, 100);
    if let Some(mut d) = ns.a.w.net.station_data(end_node) {
        d.built = false;
        let _ = ns.a.w.apply(crate::track::world::Op::Station { node: end_node, data: Some(d) });
    }
    let nl2 = ns.a.new_line_id();
    assert_eq!(ns.a.set_line_with_trains(nl2, &[ns.stations[0], end_node], 4, 2, 1, 4, 0xff0000, "Node".into()), 0, "{}", ns.a.issues());
    let nc0 = ns.a.cash();
    assert!(ns.a.platform_cost(&[end_node], 340)[0] > 0.0, "node station still priced at click");
    assert_eq!(ns.a.set_station_props(end_node, 340, "NodeSt".into()), 0, "{}", ns.a.issues());
    assert!(nc0 - ns.a.cash() > 0.0, "node station still charged at click");
}

#[test]
fn t7329_beside_station_lengthened_past_neighbor_crossover() {
    for (tag, s1_x, s1_len, s2_x, facing) in [
        ("facing", 1020.0, 340, 1020.0, true),
        ("facing_away", 1020.0, 340, 1020.0, false),
    ] {
        // `xo_built = false` leaves the crossover as a blueprint so lengthening s1 drops it at the click
        // (matching master's state before s2 is placed and lengthened, without pinning s1's spread early).
        let make = |xo_built: bool| {
            let mut a = api_rich();
            assert_eq!(a.add_route(&[free(0.0, 0.0), free(2400.0, 0.0)].concat(), &[], 2, false), 0, "{tag}: {}", a.issues());
            let e1 = a.route_pieces[0];
            let k = a.w.net.k_at(0.0);
            let y2_req = 9.0 * k;
            a.set_route_beside(e1, e1);
            assert_eq!(a.add_route(&[free(0.0, y2_req), free(2400.0, y2_req)].concat(), &[], 2, false), 0, "{tag}: {}", a.issues());
            let e2_init = a.route_pieces[0];
            let y2 = a.w.net.node_y[a.w.net.edge_a[e2_init as usize] as usize];
            a.set_route_beside(u32::MAX, u32::MAX);
            if xo_built {
                draw_xo(&mut a, 860.0, 2.0 * k, 940.0, -2.0 * k);
                draw_xo(&mut a, 1275.0, -2.0 * k, 1355.0, 2.0 * k);
                assert_eq!(a.construct_all(), 0, "{tag}: {}", a.issues());
            } else {
                draw_xo(&mut a, 1275.0, -2.0 * k, 1355.0, 2.0 * k);
                assert_eq!(a.construct_all(), 0, "{tag}: {}", a.issues());
                draw_xo(&mut a, 860.0, 2.0 * k, 940.0, -2.0 * k);
            }
            let rails0 = a.rail_polylines();
            let e = edge_under(&a, s1_x, 0.0);
            let (tpl1, cnt1, py1) = if facing {
                (scenes::TEMPLATE_SIDE, 2, 0.0)
            } else {
                (scenes::TEMPLATE_SINGLE, 1, -5.0 * k)
            };
            assert_eq!(a.add_station_as(3, e, s1_x, 0.0, 80, "S1".into(), tpl1, cnt1, s1_x, py1), 0, "{tag}: {}", a.issues());
            let s1 = a.last_stations()[0];
            assert_eq!(a.set_station_props(s1, s1_len, "S1".into()), 0, "{tag}: {}", a.issues());
            let e2 = edge_under(&a, s2_x, y2);
            let tpl2 = if facing { scenes::TEMPLATE_SIDE } else { scenes::TEMPLATE_ISLAND };
            assert_eq!(a.add_station_as(3, e2, s2_x, y2, 80, "S2".into(), tpl2, 2, s2_x, y2), 0, "{tag}: {}", a.issues());
            let s2 = a.last_stations()[0];
            assert_eq!(a.set_station_props(s2, 340, "S2".into()), 0, "{tag} xo_built={xo_built} lengthen s2: {}", a.issues());
            if xo_built {
                assert_eq!(a.rail_polylines(), rails0, "{tag}: built track stays put at click");
            }
            assert_eq!(a.construct_all(), 0, "{tag} construct: {}", a.issues());
            (a, y2)
        };
        let (twin, _) = make(false);
        let (a, y2) = make(true);
        for y in [0.0, y2] {
            let ea = edge_under(&a, s2_x, y);
            let et = edge_under(&twin, s2_x, y);
            let (sa, _) = a.w.net.project(ea, s2_x, y);
            let (st, _) = twin.w.net.project(et, s2_x, y);
            let oa = a.w.net.slot_offs_m(ea, sa);
            let ot = twin.w.net.slot_offs_m(et, st);
            assert_eq!(oa.len(), ot.len(), "{tag} y={y}");
            for (x, z) in oa.iter().zip(&ot) {
                assert!((x - z).abs() < 1e-3, "{tag} y={y}: {oa:?} vs {ot:?}");
            }
        }
    }
}

#[test]
fn t7818_a_longer_platform_takes_the_side_with_room() {
    use crate::track::save::encode;
    use crate::track::scans::{self, Scan};

    let mut fails: Vec<String> = vec![];
    fn run_row(fails: &mut Vec<String>, name: &str, f: impl FnOnce(&mut Vec<String>)) {
        let mut row_fails = vec![];
        match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f(&mut row_fails))) {
            Ok(()) => fails.extend(row_fails),
            Err(p) => {
                let msg = p.downcast_ref::<String>().map(String::as_str)
                    .or_else(|| p.downcast_ref::<&str>().copied())
                    .unwrap_or("panic");
                fails.push(format!("{name}: PANIC: {msg}"));
            }
        }
    }
    let check_row = |fails: &mut Vec<String>, label: &str, a: &mut TrackApi, node: u32, new_len: u16, built: bool, max_shift: f64| {
        let old_x = a.w.net.node_x[node as usize];
        let old_half = a.w.net.platform_len(node) as f64 / 2.0;
        let (old_lo, old_hi) = (old_x - old_half, old_x + old_half);
        let before = (!built).then(|| encode(&a.w.net));
        let cash = a.cash();
        let price = a.platform_cost(&[node], new_len);
        if price.len() != 1 {
            let sh = a.w.net.platform_shift(node, new_len, true);
            let _ = a.set_station_props(node, new_len, "S".into());
            fails.push(format!("{label}: quote refused {price:?} shift={sh:?} issues={}", a.issue_kinds()));
            return;
        }
        if a.set_station_props(node, new_len, "S".into()) != 0 {
            fails.push(format!("{label}: lengthen refused: {}", a.issues()));
            return;
        }
        if (cash - a.cash() - price[0]).abs() >= 1e-6 {
            fails.push(format!("{label}: charged {} quoted {}", cash - a.cash(), price[0]));
        }
        let new_x = a.w.net.node_x[node as usize];
        let new_half = new_len as f64 / 2.0;
        let (new_lo, new_hi) = (new_x - new_half, new_x + new_half);
        if !(new_lo <= old_lo + 0.01 && new_hi >= old_hi - 0.01) {
            fails.push(format!("{label}: [{new_lo}, {new_hi}] misses [{old_lo}, {old_hi}]"));
        }
        if (new_x - old_x).abs() > max_shift + 0.05 {
            fails.push(format!("{label}: shifted {} > {max_shift}", (new_x - old_x).abs()));
        }
        if let Some(saved) = before {
            if a.undo() != 0 {
                fails.push(format!("{label}: undo failed"));
            } else if encode(&a.w.net) != saved {
                fails.push(format!("{label}: undo did not restore save"));
            }
        }
    };

    // 1. Another station on one side (built and blueprint).
    for built in [false, true] {
        run_row(&mut fails, &format!("station built={built}"), |fails| {
            let (mut a, drawn) = terminus_track(3000.0);
            assert_eq!(a.add_station_as(3, drawn[0], 850.0, 0.0, 100, "Obs".into(), scenes::TEMPLATE_SIDE, 2, 850.0, 0.0), 0, "{}", a.issues());
            assert_eq!(a.add_station_as(3, drawn[0], 1000.0, 0.0, 100, "S".into(), scenes::TEMPLATE_SIDE, 2, 1000.0, 0.0), 0, "{}", a.issues());
            let st = a.last_stations()[0];
            if built {
                assert_eq!(a.construct_all(), 0, "{}", a.issues());
            }
            check_row(fails, &format!("station built={built}"), &mut a, st, 260, built, 30.0);
        });
    }

    // 2. A branch on one side.
    run_row(&mut fails, "branch", |fails| {
        let (mut a, drawn) = terminus_track(900.0);
        let joint = a.w.net.edge_b[drawn[0] as usize];
        let mut br = vec![1.0, joint as f64, 900.0, 0.0, 0.0];
        br.extend(free_at(600.0, 300.0, 0));
        assert_eq!(a.add_route(&br, &[], 2, false), 0, "{}", a.issues());
        assert_eq!(a.add_station_as(3, drawn[1], 1000.0, 0.0, 100, "S".into(), scenes::TEMPLATE_SIDE, 2, 1000.0, 0.0), 0, "{}", a.issues());
        let st = a.last_stations()[0];
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        check_row(fails, "branch", &mut a, st, 260, true, 31.0);
    });

    // 3. A ramp on one side.
    run_row(&mut fails, "ramp", |fails| {
        let mut a = api_rich();
        let mut r1 = free_at(0.0, 0.0, 1);
        r1.extend(free_at(900.0, 0.0, 0));
        assert_eq!(a.add_route(&r1, &[], 2, false), 0, "{}", a.issues());
        let mut r2 = vec![1.0, a.route_end() as f64, 900.0, 0.0, 0.0];
        r2.extend(free_at(3000.0, 0.0, 0));
        assert_eq!(a.add_route(&r2, &[], 2, false), 0, "{}", a.issues());
        let e = a.route_pieces[0];
        assert_eq!(a.add_station_as(3, e, 1000.0, 0.0, 100, "S".into(), scenes::TEMPLATE_SIDE, 2, 1000.0, 0.0), 0, "{}", a.issues());
        let st = a.last_stations()[0];
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        check_row(fails, "ramp", &mut a, st, 260, true, 30.0);
    });

    // 4. A flat crossing on one side.
    run_row(&mut fails, "flat crossing", |fails| {
        let (mut a, drawn) = terminus_track(3000.0);
        let mut cross = free_at(900.0, -300.0, 0);
        cross.extend(free_at(900.0, 300.0, 0));
        assert_eq!(a.add_route(&cross, &[], 2, false), 0, "{}", a.issues());
        assert_eq!(a.add_station_as(3, drawn[0], 1000.0, 0.0, 100, "S".into(), scenes::TEMPLATE_SIDE, 2, 1000.0, 0.0), 0, "{}", a.issues());
        let st = a.last_stations()[0];
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        check_row(fails, "flat crossing", &mut a, st, 260, true, 31.0);
    });

    // 5. A track end 10 m away on one side (shifts only to keep END_PAD = 3 m, not full h = 80 m).
    run_row(&mut fails, "track end 10m", |fails| {
        let (mut a, drawn) = terminus_track(3000.0);
        assert_eq!(a.add_station_as(3, drawn[0], 60.0, 0.0, 100, "S".into(), scenes::TEMPLATE_SIDE, 2, 60.0, 0.0), 0, "{}", a.issues());
        let st = a.last_stations()[0];
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        check_row(fails, "track end 10m", &mut a, st, 260, true, 73.0);
    });

    // 6. A crossover on one side, with automatic crossovers off and on: same shift, crossover stays, platform-only charge.
    run_row(&mut fails, "crossover one side", |fails| {
        let mut ref_shift: Option<f64> = None;
        let mut ref_price: Option<f64> = None;
        for auto in [false, true] {
            let label = if auto { "crossover auto on" } else { "crossover auto off" };
            let (mut a, _) = terminus_track(3000.0);
            let k = a.w.net.k_at(0.0);
            let xo = draw_xo(&mut a, 820.0, -2.0 * k, 900.0, 2.0 * k);
            assert_eq!(a.construct_all(), 0, "{}", a.issues());
            let e = edge_under(&a, 1000.0, 0.0);
            assert_eq!(a.add_station_as(3, e, 1000.0, 0.0, 100, "S".into(), scenes::TEMPLATE_SIDE, 2, 1000.0, 0.0), 0, "{}", a.issues());
            let st = a.last_stations()[0];
            assert_eq!(a.construct_all(), 0, "{}", a.issues());
            if !auto {
                auto_off(&mut a);
            }
            let old_x = a.w.net.node_x[st as usize];
            let cash0 = a.cash();
            check_row(fails, label, &mut a, st, 260, true, 31.0);
            let shift = a.w.net.node_x[st as usize] - old_x;
            let charged = cash0 - a.cash();
            if !(a.w.net.edge_ok(xo) && a.w.net.edge_built[xo as usize]) {
                fails.push(format!("{label}: crossover was removed"));
            }
            if let (Some(rs), Some(rp)) = (ref_shift, ref_price) {
                if (shift - rs).abs() > 1e-3 {
                    fails.push(format!("{label}: shift {shift} != auto-off shift {rs}"));
                }
                if (charged - rp).abs() > 1e-6 {
                    fails.push(format!("{label}: charged {charged} != platform-only {rp}"));
                }
            } else {
                ref_shift = Some(shift);
                ref_price = Some(charged);
            }
        }
    });

    // 7. An island by a 2-track Y-branch: no narrowing ease, and the spread curve closes before the branch.
    run_row(&mut fails, "island by branch", |fails| {
        let mut a = api_rich();
        let mut r2 = free_at(900.0, 0.0, 0);
        r2.extend(free_at(3000.0, 0.0, 0));
        assert_eq!(a.add_route(&r2, &[], 2, false), 0, "{}", a.issues());
        let e = a.route_pieces[0];
        let joint = a.w.net.edge_a[e as usize];
        let mut b1 = vec![1.0, joint as f64, 900.0, 0.0, 0.0];
        b1.extend(free_at(600.0, 300.0, 0));
        assert_eq!(a.add_route(&b1, &[], 2, false), 0, "{}", a.issues());
        let mut b2 = vec![1.0, joint as f64, 900.0, 0.0, 0.0];
        b2.extend(free_at(600.0, -300.0, 0));
        assert_eq!(a.add_route(&b2, &[], 2, false), 0, "{}", a.issues());
        assert_eq!(a.add_station_as(3, e, 1060.0, 0.0, 100, "S".into(), scenes::TEMPLATE_ISLAND, 2, 1060.0, 0.0), 0, "{}", a.issues());
        let st = a.last_stations()[0];
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        check_row(fails, "island by branch", &mut a, st, 260, true, 7.1);
    });

    // 7b. Island with a branch on one side and a built crossover on the other: moves the crossover rather than refusing NoRoomToSpread.
    run_row(&mut fails, "island branch and crossover", |fails| {
        let mut a = api_rich();
        let mut r2 = free_at(900.0, 0.0, 0);
        r2.extend(free_at(3000.0, 0.0, 0));
        assert_eq!(a.add_route(&r2, &[], 2, false), 0, "{}", a.issues());
        let e = a.route_pieces[0];
        let joint = a.w.net.edge_a[e as usize];
        let mut b1 = vec![1.0, joint as f64, 900.0, 0.0, 0.0];
        b1.extend(free_at(600.0, 300.0, 0));
        assert_eq!(a.add_route(&b1, &[], 2, false), 0, "{}", a.issues());
        let mut b2 = vec![1.0, joint as f64, 900.0, 0.0, 0.0];
        b2.extend(free_at(600.0, -300.0, 0));
        assert_eq!(a.add_route(&b2, &[], 2, false), 0, "{}", a.issues());
        let k = a.w.net.k_at(0.0);
        draw_xo(&mut a, 1170.0, -2.0 * k, 1250.0, 2.0 * k);
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        let e = edge_under(&a, 1060.0, 0.0);
        assert_eq!(a.add_station_as(3, e, 1060.0, 0.0, 100, "S".into(), scenes::TEMPLATE_ISLAND, 2, 1060.0, 0.0), 0, "{}", a.issues());
        let st = a.last_stations()[0];
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        check_row(fails, "island branch and crossover", &mut a, st, 260, true, 7.1);
    });

    // 7c. Crossover (planned or built) on a passing loop: loop still grows both ways as on master.
    for xo_built in [false, true] {
        let label = if xo_built { "built crossover on passing loop" } else { "planned crossover on passing loop" };
        run_row(&mut fails, label, |fails| {
            let mut a = api_rich();
            for (x, to) in [(0.0, 1800.0), (2240.0, 4000.0)] {
                assert_eq!(a.add_route(&[free(x, 0.0), free(to, 0.0)].concat(), &[], 1, false), 0, "{}", a.issues());
            }
            let w = a.w.net.edge_b[edge_under(&a, 900.0, 0.0) as usize];
            let o = a.w.net.edge_a[edge_under(&a, 3000.0, 0.0) as usize];
            assert_eq!(a.add_route(&[[1.0, w as f64, 1800.0, 0.0, 0.0], [1.0, o as f64, 2240.0, 0.0, 0.0]].concat(), &[], 2, false), 0, "{}", a.issues());
            let e = edge_under(&a, 2020.0, 0.0);
            assert_eq!(a.add_station_as(3, e, 2020.0, 0.0, 120, "S".into(), scenes::TEMPLATE_SIDE, 2, 2020.0, 0.0), 0, "{}", a.issues());
            let st = a.last_stations()[0];
            assert_eq!(a.construct_all(), 0, "{}", a.issues());
            let k = a.w.net.k_at(0.0);
            draw_xo(&mut a, 2100.0, -2.0 * k, 2180.0, 2.0 * k);
            if xo_built {
                assert_eq!(a.construct_all(), 0, "{}", a.issues());
            }
            check_row(fails, label, &mut a, st, 280, true, 0.1);
        });
    }

    // 7d. Island with a branch at the crossover's joint: accepted, keeping full spread room before the joint.
    run_row(&mut fails, "island branch at crossover joint", |fails| {
        let (mut a, drawn) = terminus_track(900.0);
        let joint = a.w.net.edge_b[drawn[0] as usize];
        let mut br = vec![1.0, joint as f64, 900.0, 0.0, 0.0];
        br.extend(free_at(600.0, 300.0, 0));
        assert_eq!(a.add_route(&br, &[], 2, false), 0, "{}", a.issues());
        let k = a.w.net.k_at(0.0);
        a.set_route_join(&[820.0, -2.0 * k, 900.0, 2.0 * k]);
        let xo_pts = [[2.0, drawn[0] as f64, 820.0, -2.0 * k, 0.0], [1.0, joint as f64, 900.0, 2.0 * k, 0.0]].concat();
        assert_eq!(a.add_route(&xo_pts, &[], 1, false), 0, "{}", a.issues());
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        assert!(a.w.net.ports_at(joint).ends().iter().any(|&c| a.w.net.is_crossover_single(c >> 1)), "joint must hold a crossover");
        let e = edge_under(&a, 1020.0, 0.0);
        assert_eq!(a.add_station_as(3, e, 1020.0, 0.0, 100, "S".into(), scenes::TEMPLATE_ISLAND, 2, 1020.0, 0.0), 0, "{}", a.issues());
        let st = a.last_stations()[0];
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        check_row(fails, "island branch at crossover joint", &mut a, st, 260, true, 50.0);
    });

    // 7e. Automatic crossovers OFF, built 100 m island, branch 140 m west, crossover 150 m east, lengthened to 260 m:
    // accepted with master's shift (~12 m east), unaffected by the first-try crossover spread rule.
    run_row(&mut fails, "island auto off branch west xo east", |fails| {
        let (mut a, drawn) = terminus_track(900.0);
        let joint = a.w.net.edge_b[drawn[0] as usize];
        let mut br = vec![1.0, joint as f64, 900.0, 0.0, 0.0];
        br.extend(free_at(600.0, 300.0, 0));
        assert_eq!(a.add_route(&br, &[], 2, false), 0, "{}", a.issues());
        let k = a.w.net.k_at(0.0);
        draw_xo(&mut a, 1190.0, -2.0 * k, 1270.0, 2.0 * k);
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        let e = edge_under(&a, 1040.0, 0.0);
        assert_eq!(a.add_station_as(3, e, 1040.0, 0.0, 100, "S".into(), scenes::TEMPLATE_ISLAND, 2, 1040.0, 0.0), 0, "{}", a.issues());
        let st = a.last_stations()[0];
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        auto_off(&mut a);
        let old_x = a.w.net.node_x[st as usize];
        check_row(fails, "island auto off branch west xo east", &mut a, st, 260, true, 16.0);
        let shift = a.w.net.node_x[st as usize] - old_x;
        if !(8.0..=16.0).contains(&shift) {
            fails.push(format!("island auto off branch west xo east: expected ~12 m east shift, got {shift}"));
        }
    });

    // 7f. Automatic crossovers OFF, built 120 m side-platform station on a loop, west end 160 m, built crossover 140 m east,
    // lengthened to 280 m: slides ~1 m west as on master instead of extending the loop into the crossover.
    run_row(&mut fails, "loop auto off built xo", |fails| {
        let mut a = api_rich();
        for (x, to) in [(0.0, 1800.0), (2240.0, 4000.0)] {
            assert_eq!(a.add_route(&[free(x, 0.0), free(to, 0.0)].concat(), &[], 1, false), 0, "{}", a.issues());
        }
        let w = a.w.net.edge_b[edge_under(&a, 900.0, 0.0) as usize];
        let o = a.w.net.edge_a[edge_under(&a, 3000.0, 0.0) as usize];
        assert_eq!(a.add_route(&[[1.0, w as f64, 1800.0, 0.0, 0.0], [1.0, o as f64, 2240.0, 0.0, 0.0]].concat(), &[], 2, false), 0, "{}", a.issues());
        let e = edge_under(&a, 1960.0, 0.0);
        assert_eq!(a.add_station_as(3, e, 1960.0, 0.0, 120, "S".into(), scenes::TEMPLATE_SIDE, 2, 1960.0, 0.0), 0, "{}", a.issues());
        let st = a.last_stations()[0];
        let k = a.w.net.k_at(0.0);
        draw_xo(&mut a, 2100.0, -2.0 * k, 2180.0, 2.0 * k);
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        auto_off(&mut a);
        check_row(fails, "loop auto off built xo", &mut a, st, 280, true, 2.0);
    });

    // 8a. Middle crosses a joint under a running line, toward the line, with no Scan::TotalCost.
    run_row(&mut fails, "8a toward line", |fails| {
        let (mut a, drawn) = terminus_track(1880.0);
        let k = a.w.net.k_at(0.0);
        draw_xo(&mut a, 1550.0, -2.0 * k, 1630.0, 2.0 * k);
        let end = a.w.net.edge_a[drawn[0] as usize];
        assert_eq!(a.add_station_as(1, end, 0.0, 0.0, 100, "End".into(), scenes::TEMPLATE_SIDE, 2, 0.0, 0.0), 0, "{}", a.issues());
        let st_end = a.last_stations()[0];
        assert_eq!(a.add_station_as(3, drawn[1], 1900.0, 0.0, 100, "Other".into(), scenes::TEMPLATE_SIDE, 2, 1900.0, 0.0), 0, "{}", a.issues());
        let other = a.last_stations()[0];
        assert_eq!(a.add_station_as(3, drawn[1], 2010.0, 0.0, 100, "Obs".into(), scenes::TEMPLATE_SIDE, 2, 2010.0, 0.0), 0, "{}", a.issues());
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        let l = a.new_line_id();
        assert_eq!(a.set_line_with_trains(l, &[st_end, other], 4, 2, 1, 0, 0, "Line".into()), 0, "{}", a.issues());
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        let _ = scans::take();
        let price = a.platform_cost(&[other], 220);
        let total_scans = scans::take()[Scan::TotalCost as usize];
        if price.len() != 1 {
            fails.push(format!("8a toward line: quote refused {price:?}"));
        } else if total_scans != 0 {
            fails.push(format!("8a toward line: quote did {total_scans} TotalCost scans"));
        } else if a.set_station_props(other, 220, "Other".into()) != 0 {
            fails.push(format!("8a toward line: lengthen refused: {}", a.issues()));
        } else {
            if a.w.net.node_x[other as usize] >= 1880.0 {
                fails.push(format!("8a toward line: did not cross joint 1880 (x={})", a.w.net.node_x[other as usize]));
            }
            if !a.line_running(l) {
                fails.push("8a toward line: line stopped running".into());
            }
        }
    });

    // 10. Blocked on both sides: refused, naming the far obstacle, nothing moved.
    run_row(&mut fails, "10 blocked both sides", |fails| {
        let (mut a, drawn) = terminus_track(1120.0);
        let joint = a.w.net.edge_b[drawn[0] as usize];
        let mut br = vec![1.0, joint as f64, 1120.0, 0.0, 0.0];
        br.extend(free_at(1400.0, 300.0, 0));
        assert_eq!(a.add_route(&br, &[], 2, false), 0, "{}", a.issues());
        assert_eq!(a.add_station_as(3, drawn[0], 850.0, 0.0, 100, "Obs".into(), scenes::TEMPLATE_SIDE, 2, 850.0, 0.0), 0, "{}", a.issues());
        assert_eq!(a.add_station_as(3, drawn[0], 1000.0, 0.0, 100, "S".into(), scenes::TEMPLATE_SIDE, 2, 1000.0, 0.0), 0, "{}", a.issues());
        let st = a.last_stations()[0];
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        let before_x = a.w.net.node_x[st as usize];
        if a.set_station_props(st, 300, "S".into()) == 0 {
            fails.push("10 blocked both sides: unexpectedly accepted".into());
        } else {
            if meets_of(&a.issue_kinds()) != "Junction" {
                fails.push(format!("10 blocked both sides: expected Junction, got {}", a.issue_kinds()));
            }
            if a.w.net.node_x[st as usize] != before_x || a.w.net.platform_len(st) != 100 {
                fails.push(format!("10 blocked both sides: station moved ({} -> {})", before_x, a.w.net.node_x[st as usize]));
            }
        }
    });

    t7818_past_other_track_rows(&mut fails);
    assert!(fails.is_empty(), "t7818 failures:\n{}", fails.join("\n"));
}

fn t7818_past_other_track_rows(fails: &mut Vec<String>) {
    use crate::track::save::encode;
    fn run_row(fails: &mut Vec<String>, name: &str, f: impl FnOnce(&mut Vec<String>)) {
        let mut row_fails = vec![];
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f(&mut row_fails)));
        match res {
            Ok(()) => fails.extend(row_fails),
            Err(p) => {
                let msg = p.downcast_ref::<String>().map(String::as_str)
                    .or_else(|| p.downcast_ref::<&str>().copied())
                    .unwrap_or("panic");
                fails.push(format!("{name}: PANIC: {msg}"));
            }
        }
    }
    let check_row = |fails: &mut Vec<String>, label: &str, a: &mut TrackApi, node: u32, new_len: u16, built: bool, max_shift: f64| {
        let old_x = a.w.net.node_x[node as usize];
        let old_half = a.w.net.platform_len(node) as f64 / 2.0;
        let (old_lo, old_hi) = (old_x - old_half, old_x + old_half);
        let before = (!built).then(|| encode(&a.w.net));
        let cash = a.cash();
        let price = a.platform_cost(&[node], new_len);
        if price.len() != 1 {
            let sh = a.w.net.platform_shift(node, new_len, true);
            let _ = a.set_station_props(node, new_len, "S".into());
            fails.push(format!("{label}: quote refused {price:?} shift={sh:?} issues={}", a.issue_kinds()));
            return;
        }
        if a.set_station_props(node, new_len, "S".into()) != 0 {
            fails.push(format!("{label}: lengthen refused: {}", a.issues()));
            return;
        }
        if (cash - a.cash() - price[0]).abs() >= 1e-6 {
            fails.push(format!("{label}: charged {} quoted {}", cash - a.cash(), price[0]));
        }
        let new_x = a.w.net.node_x[node as usize];
        let new_half = new_len as f64 / 2.0;
        let (new_lo, new_hi) = (new_x - new_half, new_x + new_half);
        if !(new_lo <= old_lo + 0.01 && new_hi >= old_hi - 0.01) {
            fails.push(format!("{label}: [{new_lo}, {new_hi}] misses [{old_lo}, {old_hi}]"));
        }
        if (new_x - old_x).abs() > max_shift + 0.05 {
            fails.push(format!("{label}: shifted {} > {max_shift}", (new_x - old_x).abs()));
        }
        if let Some(saved) = before {
            if a.undo() != 0 {
                fails.push(format!("{label}: undo failed"));
            } else if encode(&a.w.net) != saved {
                fails.push(format!("{label}: undo did not restore save"));
            }
        }
    };

    // 11a. Four-track piece: S on track 0 slides past B's middle on track 3, keeping a running line.
    run_row(fails, "11a four-track past B", |fails| {
        let mut a = api_rich();
        let mut r = free_at(0.0, 0.0, 0);
        r.extend(free_at(3000.0, 0.0, 0));
        assert_eq!(a.add_route(&r, &[], 4, false), 0, "{}", a.issues());
        let e = a.route_pieces[0];
        assert_eq!(a.set_tracks_way(&[e, e], &[0, 3], &[3, 3]), 0, "{}", a.issues());
        let k = a.w.net.k_at(0.0);
        assert_eq!(a.add_station_as(3, e, 890.0, 0.0, 100, "C".into(), scenes::TEMPLATE_SINGLE, 1, 890.0, 8.0 * k), 0, "{}", a.issues());
        assert_eq!(a.add_station_as(3, e, 1000.0, 0.0, 100, "S".into(), scenes::TEMPLATE_SINGLE, 1, 1000.0, 8.0 * k), 0, "{}", a.issues());
        let st = a.last_stations()[0];
        assert_eq!(a.add_station_as(3, e, 1030.0, 0.0, 100, "B".into(), scenes::TEMPLATE_SINGLE, 1, 1030.0, -8.0 * k), 0, "{}", a.issues());
        assert_eq!(a.add_station_as(3, e, 2500.0, 0.0, 100, "Far".into(), scenes::TEMPLATE_SINGLE, 1, 2500.0, 8.0 * k), 0, "{}", a.issues());
        let far = a.last_stations()[0];
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        let l = a.new_line_id();
        assert_eq!(a.set_line_with_trains(l, &[st, far], 4, 2, 1, 0, 0, "L1".into()), 0, "{}", a.issues());
        if a.blueprint_cost() > 0.0 {
            assert_eq!(a.construct_all(), 0, "{}", a.issues());
        }
        check_row(fails, "11a four-track past B", &mut a, st, 180, true, 30.1);
        if a.w.net.node_x[st as usize] <= 1030.0 {
            fails.push(format!("11a four-track past B: S did not pass B at 1030 (x={})", a.w.net.node_x[st as usize]));
        }
        if !a.line_running(l) {
            fails.push("11a four-track past B: running line stopped".into());
        }
    });

    // 13. Planned branch on a built piece at 1100 with open track west: platform shifts clear and branch constructs.
    run_row(fails, "13 planned branch", |fails| {
        let (mut a, drawn) = terminus_track(3000.0);
        assert_eq!(a.add_station_as(3, drawn[0], 1000.0, 0.0, 100, "S".into(), scenes::TEMPLATE_SIDE, 2, 1000.0, 0.0), 0, "{}", a.issues());
        let st = a.last_stations()[0];
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        let e = edge_under(&a, 1000.0, 0.0);
        let mut br = vec![2.0, e as f64, 1100.0, 0.0, 0.0];
        br.extend(free_at(1400.0, 300.0, 0));
        assert_eq!(a.add_route(&br, &[], 2, false), 0, "{}", a.issues());
        check_row(fails, "13 planned branch", &mut a, st, 260, true, 32.0);
        if a.w.net.node_x[st as usize] + 130.0 > 1099.01 {
            fails.push(format!("13 planned branch: did not clear 1100 (east end={})", a.w.net.node_x[st as usize] + 130.0));
        }
        if a.construct_all() != 0 {
            fails.push(format!("13 planned branch: construct_all failed: {}", a.issues()));
        }
    });

    // 14. Planned branch at 1100 with station ending at 850 (100 -> 260 m): south single platform clears branch strip, accepted with shift 0.
    run_row(fails, "14 850/1100/260 master parity", |fails| {
        let (mut a, drawn) = terminus_track(3000.0);
        let k = a.w.net.k_at(0.0);
        assert_eq!(a.add_station_as(3, drawn[0], 800.0, 0.0, 100, "W".into(), scenes::TEMPLATE_SINGLE, 1, 800.0, -6.0 * k), 0, "{}", a.issues());
        assert_eq!(a.add_station_as(3, drawn[0], 1000.0, 0.0, 100, "S".into(), scenes::TEMPLATE_SINGLE, 1, 1000.0, -6.0 * k), 0, "{}", a.issues());
        let st = a.last_stations()[0];
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        let e = edge_under(&a, 1000.0, 0.0);
        let mut br = vec![2.0, e as f64, 1100.0, 0.0, 0.0];
        br.extend(free_at(1400.0, 300.0, 0));
        assert_eq!(a.add_route(&br, &[], 2, false), 0, "{}", a.issues());
        check_row(fails, "14 850/1100/260 master parity", &mut a, st, 260, true, 0.01);
    });

    // 15a & 15b. Line reversing partway at a loose-end station: on-piece keeps exact path; across a joint turns at S.
    for (tag, split_at) in [("15a partway reverse on-piece", None), ("15b partway reverse across joint", Some(120.0))] {
        run_row(fails, tag, |fails| {
            let mut a = api_rich();
            let (first_e, tail_e) = if let Some(jx) = split_at {
                let mut r0 = free_at(0.0, 0.0, 0);
                r0.extend(free_at(jx, 0.0, 0));
                assert_eq!(a.add_route(&r0, &[], 1, false), 0, "{tag}: {}", a.issues());
                let e0 = a.route_pieces[0];
                let mut r1 = vec![1.0, a.route_end() as f64, jx, 0.0, 0.0];
                r1.extend(free_at(1000.0, 0.0, 0));
                assert_eq!(a.add_route(&r1, &[], 1, false), 0, "{tag}: {}", a.issues());
                (e0, a.route_pieces[0])
            } else {
                let mut r0 = free_at(0.0, 0.0, 0);
                r0.extend(free_at(1000.0, 0.0, 0));
                assert_eq!(a.add_route(&r0, &[], 1, false), 0, "{tag}: {}", a.issues());
                (a.route_pieces[0], a.route_pieces[0])
            };
            let end_n = a.w.net.edge_a[first_e as usize];
            let junc_n = a.w.net.edge_b[tail_e as usize];
            let mut ra = vec![1.0, junc_n as f64, 1000.0, 0.0, 0.0];
            ra.extend(free_at(1600.0, 300.0, 0));
            assert_eq!(a.add_route(&ra, &[], 1, false), 0, "{tag}: {}", a.issues());
            let ea = a.route_pieces[0];
            let mut rb = vec![1.0, junc_n as f64, 1000.0, 0.0, 0.0];
            rb.extend(free_at(1600.0, -300.0, 0));
            assert_eq!(a.add_route(&rb, &[], 1, false), 0, "{tag}: {}", a.issues());
            let eb = a.route_pieces[0];
            assert_eq!(a.add_station_as(1, end_n, 0.0, 0.0, 100, "S".into(), scenes::TEMPLATE_SINGLE, 1, 0.0, 0.0), 0, "{tag}: {}", a.issues());
            let s = a.last_stations()[0];
            assert_eq!(a.add_station_as(3, ea, 1400.0, 200.0, 100, "A".into(), scenes::TEMPLATE_SINGLE, 1, 1400.0, 200.0), 0, "{tag}: {}", a.issues());
            let sa = a.last_stations()[0];
            assert_eq!(a.add_station_as(3, eb, 1400.0, -200.0, 100, "B".into(), scenes::TEMPLATE_SINGLE, 1, 1400.0, -200.0), 0, "{tag}: {}", a.issues());
            let sb = a.last_stations()[0];
            assert_eq!(a.construct_all(), 0, "{tag}: {}", a.issues());
            let l = a.new_line_id();
            assert_eq!(a.set_line_with_trains(l, &[sa, s, sb], 4, 2, 1, 0, 0, "Rev".into()), 0, "{tag}: {}", a.issues());
            if a.blueprint_cost() > 0.0 {
                assert_eq!(a.construct_all(), 0, "{tag}: {}", a.issues());
            }
            if split_at.is_none() {
                let path0 = a.w.net.line_data(l).unwrap().path.clone();
                if a.set_station_props(s, 120, "S".into()) != 0 {
                    fails.push(format!("{tag}: lengthen failed: {}", a.issues()));
                } else if a.w.net.line_data(l).unwrap().path != path0 {
                    fails.push(format!("{tag}: lengthen changed path"));
                }
                if a.set_station_props(s, 100, "S".into()) != 0 {
                    fails.push(format!("{tag}: shorten failed: {}", a.issues()));
                } else if a.w.net.line_data(l).unwrap().path != path0 {
                    fails.push(format!("{tag}: shorten changed path"));
                }
            } else {
                if a.set_station_props(s, 260, "S".into()) != 0 {
                    fails.push(format!("{tag}: lengthen across joint failed: {}", a.issues()));
                } else {
                    let path = &a.w.net.line_data(l).unwrap().path;
                    if path.iter().any(|&p| crate::track::net::path_edge(p) == first_e) {
                        fails.push(format!("{tag}: path still runs onto buffer piece {first_e}"));
                    }
                    if !a.line_running(l) {
                        fails.push(format!("{tag}: line stopped running"));
                    }
                }
            }
        });
    }

    // 16. Four-track terminus tie-break on (chainage, node): S lands level with B at 123 m, both lines keep running.
    run_row(fails, "16 tie-break", |fails| {
        let mut a = api_rich();
        let mut r = free_at(0.0, 0.0, 0);
        r.extend(free_at(3000.0, 0.0, 0));
        assert_eq!(a.add_route(&r, &[], 4, false), 0, "{}", a.issues());
        let e = a.route_pieces[0];
        assert_eq!(a.set_tracks_way(&[e, e], &[0, 3], &[3, 3]), 0, "{}", a.issues());
        let k = a.w.net.k_at(0.0);
        assert_eq!(a.add_station_as(3, e, 123.0, 0.0, 240, "B".into(), scenes::TEMPLATE_SINGLE, 1, 123.0, -8.0 * k), 0, "{}", a.issues());
        let sb = a.last_stations()[0];
        assert_eq!(a.add_station_as(3, e, 103.0, 0.0, 200, "S".into(), scenes::TEMPLATE_SINGLE, 1, 103.0, 8.0 * k), 0, "{}", a.issues());
        let ss = a.last_stations()[0];
        assert_eq!(a.add_station_as(3, e, 2500.0, 0.0, 100, "FB".into(), scenes::TEMPLATE_SINGLE, 1, 2500.0, -8.0 * k), 0, "{}", a.issues());
        let fb = a.last_stations()[0];
        assert_eq!(a.add_station_as(3, e, 2500.0, 0.0, 100, "FS".into(), scenes::TEMPLATE_SINGLE, 1, 2500.0, 8.0 * k), 0, "{}", a.issues());
        let fs = a.last_stations()[0];
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        let lb = a.new_line_id();
        assert_eq!(a.set_line_with_trains(lb, &[sb, fb], 4, 2, 1, 0, 0, "LB".into()), 0, "{}", a.issues());
        let ls = a.new_line_id();
        assert_eq!(a.set_line_with_trains(ls, &[ss, fs], 4, 2, 1, 0, 0, "LS".into()), 0, "{}", a.issues());
        if a.blueprint_cost() > 0.0 {
            assert_eq!(a.construct_all(), 0, "{}", a.issues());
        }
        if a.set_station_props(ss, 240, "S".into()) != 0 {
            fails.push(format!("16 tie-break: lengthen failed: {}", a.issues()));
        } else {
            if (a.w.net.node_x[ss as usize] - 123.0).abs() > 0.01 {
                fails.push(format!("16 tie-break: S at {}, expected 123.0", a.w.net.node_x[ss as usize]));
            }
            if !a.line_running(lb) || !a.line_running(ls) {
                fails.push(format!("16 tie-break: lines running lb={} ls={}", a.line_running(lb), a.line_running(ls)));
            }
        }
    });

    // 17. Line A - S - T - B: passes S, turns at T, returns through S; lengthening S across joint keeps T and path.
    run_row(fails, "17 A-S-T-B keeps T across joint", |fails| {
        let mut a = api_rich();
        let mut r0 = free_at(0.0, 0.0, 0);
        r0.extend(free_at(300.0, 0.0, 0));
        assert_eq!(a.add_route(&r0, &[], 1, false), 0, "{}", a.issues());
        let west_e = a.route_pieces[0];
        let mut r1 = vec![1.0, a.route_end() as f64, 300.0, 0.0, 0.0];
        r1.extend(free_at(1000.0, 0.0, 0));
        assert_eq!(a.add_route(&r1, &[], 1, false), 0, "{}", a.issues());
        let east_e = a.route_pieces[0];
        let end_n = a.w.net.edge_a[west_e as usize];
        let junc_n = a.w.net.edge_b[east_e as usize];
        let mut ra = vec![1.0, junc_n as f64, 1000.0, 0.0, 0.0];
        ra.extend(free_at(1600.0, 300.0, 0));
        assert_eq!(a.add_route(&ra, &[], 1, false), 0, "{}", a.issues());
        let ea = a.route_pieces[0];
        let mut rb = vec![1.0, junc_n as f64, 1000.0, 0.0, 0.0];
        rb.extend(free_at(1600.0, -300.0, 0));
        assert_eq!(a.add_route(&rb, &[], 1, false), 0, "{}", a.issues());
        let eb = a.route_pieces[0];
        assert_eq!(a.add_station_as(1, end_n, 0.0, 0.0, 100, "T".into(), scenes::TEMPLATE_SINGLE, 1, 0.0, 0.0), 0, "{}", a.issues());
        let st_t = a.last_stations()[0];
        assert_eq!(a.add_station_as(3, east_e, 340.0, 0.0, 100, "S".into(), scenes::TEMPLATE_SINGLE, 1, 340.0, 0.0), 0, "{}", a.issues());
        let st_s = a.last_stations()[0];
        assert_eq!(a.add_station_as(3, east_e, 441.0, 0.0, 100, "Obs".into(), scenes::TEMPLATE_SINGLE, 1, 441.0, 0.0), 0, "{}", a.issues());
        assert_eq!(a.add_station_as(3, ea, 1400.0, 200.0, 100, "A".into(), scenes::TEMPLATE_SINGLE, 1, 1400.0, 200.0), 0, "{}", a.issues());
        let sa = a.last_stations()[0];
        assert_eq!(a.add_station_as(3, eb, 1400.0, -200.0, 100, "B".into(), scenes::TEMPLATE_SINGLE, 1, 1400.0, -200.0), 0, "{}", a.issues());
        let sb = a.last_stations()[0];
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        let l = a.new_line_id();
        assert_eq!(a.set_line_with_trains(l, &[sa, st_s, st_t, sb], 4, 2, 1, 0, 0, "ASTB".into()), 0, "{}", a.issues());
        if a.blueprint_cost() > 0.0 {
            assert_eq!(a.construct_all(), 0, "{}", a.issues());
        }
        if a.set_station_props(st_s, 200, "S".into()) != 0 {
            fails.push(format!("17 A-S-T-B: lengthen refused: {}", a.issues()));
        } else {
            if a.w.net.node_x[st_s as usize] >= 300.0 {
                fails.push(format!("17 A-S-T-B: S did not cross joint 300 (x={})", a.w.net.node_x[st_s as usize]));
            }
            let path = &a.w.net.line_data(l).unwrap().path;
            let west_parts: Vec<u32> = path.iter()
                .filter(|&&p| crate::track::net::path_edge(p) == west_e)
                .map(|&p| crate::track::net::path_part(p))
                .collect();
            if west_parts != vec![2, 1, 1, 2] {
                fails.push(format!("17 A-S-T-B: expected west parts [2, 1, 1, 2], got {west_parts:?}"));
            }
            if !a.line_running(l) {
                fails.push("17 A-S-T-B: line stopped running".into());
            }
        }
    });
}

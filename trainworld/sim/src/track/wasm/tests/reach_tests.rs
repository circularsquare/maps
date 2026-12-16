use super::*;
use crate::track::wasm::test_util::{api_rich, auto_off, draw_xo, mid_of, scenes};

#[test]
#[ignore]
fn t6437_her_niigata_save_lengthens() {
    use crate::track::wasm::mend::mend_tests::load_real;
    let path = std::env::var("T6179_SAVE").expect("pass Niigata day 26 with --save");
    let load = || load_real(&path).unwrap();
    let original = load();
    let net = &original.w.net;
    let running: Vec<_> = original.rail_lines().filter(|&l| original.runs_join(l)).collect();
    let (mut crossovers, mut other, mut accepted) = (vec![], vec![], vec![]);
    for n in 0..net.node_count() as u32 {
        if !net.node_ok(n) || net.platform_len(n) == 0 {
            continue;
        }
        let mut a = load();
        a.set_cash(1e9);
        if a.set_station_props(n, net.platform_len(n) + 2 * CAR_LEN as u16, net.station_name(n).into()) == 0 {
            accepted.push(n);
            for &l in &running {
                assert!(a.runs_join(l), "station {n} broke line {l}");
            }
            continue;
        }
        let kinds = a.issue_kinds();
        eprintln!("station {n}: {kinds}");
        if room_kind(&kinds).is_some_and(|(kind, at, _)| {
            kind == "Junction" && at >= 0 && net.node_ports[at as usize].n > 2 &&
                net.node_ports[at as usize].ends().iter().filter(|&&p| net.crossover(p >> 1).is_none()).count() == 2
        }) {
            crossovers.push(n);
        } else {
            other.push((n, kinds));
        }
    }
    eprintln!("crossovers {} {crossovers:?}, other {} {other:?}, accepted {} {accepted:?}", crossovers.len(), other.len(), accepted.len());
    assert!(accepted.contains(&2) && crossovers.is_empty());
    assert_eq!(accepted.len(), 65);
    let reasons: Vec<_> = other.iter().map(|(n, kinds)| (*n, kinds.trim())).collect();
    assert_eq!(reasons, [
        (28, "PlatformRoom:Junction:30:-1.0"),
        (107, "PlatformLength"),
        (135, "PlatformLength"),
        (137, "PlatformLength"),
        (140, "PlatformLength"),
        (143, "PlatformLength"),
        (146, "PlatformLength"),
        (149, "PlatformLength\nPlatformRoom:Junction:121:-1.0"),
        (151, "PlatformLength"),
        (154, "PlatformLength\nPlatformCrossing"),
        (157, "PlatformLength"),
        (160, "PlatformLength"),
        (163, "PlatformLength\nPlatformRoom:Junction:112:-1.0"),
        (170, "PlatformRoom:Junction:171:-1.0"),
        (194, "PlatformRoom:Junction:195:-1.0"),
        (264, "PlatformRoom:Junction:266:-1.0"),
        (307, "PlatformRoom:Junction:308:-1.0"),
        (387, "PlatformRoom:Junction:388:-1.0"),
        (395, "PlatformRoom:End:394:-1.0\nNoRoomToSpread"),
        (412, "PlatformRoom:Junction:411:-1.0"),
        (424, "PlatformRoom:Junction:431:-1.0\nNoRoomToSpread"),
    ]);
}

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
        let (mut a, _) = terminus_track(3000.0);
        let mut feeder = vec![1.0, a.route_end() as f64, 0.0, 0.0, 0.0];
        feeder.extend(free_at(6000.0, 0.0, 0));
        assert_eq!(a.add_route(&feeder, &[], 1, false), 0, "{}", a.issues());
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
        let (_, end, covered) = a.w.net.loose_end_reached(home, mid, &a.w.net.anchor_keys(n, home), 104.0).unwrap();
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
    let y = -12.0 * a.w.net.k_at(0.0);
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
    assert_eq!(a.set_line_with_trains(l, &[other, n], 4, 2, 1, 30.0, 180.0, 0, 0, "Line".into()), 0, "{}", a.issues());
    (a, n, other, l)
}

#[test]
fn t6315_automatic_crossovers_off_keeps_the_planned_junction() {
    let (mut a, n, _, l) = terminus_line(false);
    let before = a.line_crossovers(l);
    auto_off(&mut a);
    assert_ne!(a.set_station_props(n, 300, "End".into()), 0);
    assert_eq!(meets_of(&a.issue_kinds()), "Junction");
    assert_eq!(before, a.line_crossovers(l));
}

#[test]
fn t6437_terminal_scissors_move() {
    let (mut a, n, _, l) = terminus_line(false);
    assert_eq!(a.set_station_upgrade(&[n], crate::track::upgrades::TERMINAL, true), 0, "{}", a.issues());
    let before = a.line_crossovers(l);
    assert!(before.len() >= 3, "{before:?}");
    assert_eq!(a.set_station_props(n, 300, "End".into()), 0, "{}", a.issues());
    let after = crossover_spots(&a, l);
    assert!(after.len() >= 3 && after.iter().all(|p| p[0] > 304.0), "{after:?}");
    assert!(a.runs_join(l));
}

fn island(a: &mut TrackApi, x: f64, name: &str) -> u32 {
    let e = edge_under(a, x, 0.0);
    assert_eq!(a.add_station_as(3, e, x, 0.0, 200, name.into(), scenes::TEMPLATE_ISLAND, 2, x, 0.0), 0, "{}", a.issues());
    a.last_stations()[0]
}

#[test]
fn t6437_drawn_crossover_turnback_moves() {
    let (mut a, _) = terminus_track(3000.0);
    let n = island(&mut a, 40.0, "End");
    let far = island(&mut a, 2000.0, "Far");
    let xo = draw_xo(&mut a, 240.0, 2.0, 390.0, -2.0);
    let span = |a: &TrackApi, e: u32| {
        let net = &a.w.net;
        let mut ends = [0, 1].map(|w| net.node_x[net.end_node(e, w) as usize]);
        ends.sort_by(f64::total_cmp);
        ends
    };
    let drawn = span(&a, xo);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &[far, n], 4, 2, 1, 30.0, 180.0, 0, 0, "Line".into()), 0, "{}", a.issues());
    assert!(a.runs_join(l) && a.line_crossovers(l).contains(&xo));
    let cash = a.cash();
    let price = a.platform_cost(&[n], 240);
    assert_eq!(a.set_station_props(n, 240, "End".into()), 0, "{}", a.issues());
    assert!((cash - a.cash() - price).abs() < 1e-6, "charged {} quoted {price}", cash - a.cash());
    for e in live_edges(&a).into_iter().filter(|&e| a.w.net.is_crossover_single(e)) {
        assert_ne!(span(&a, e), drawn, "crossover still on the drawn span");
    }
    let turn = a.line_turns(l).into_iter().find(|t| t.station == n).expect("turn at End");
    let replacement = a.throat_crossover(&turn, None).expect("crossover serving End");
    assert!(span(&a, replacement)[0] > 244.0, "{:?}", span(&a, replacement));
    assert!(a.stored_paths(l).into_iter().flatten().any(|&p| path_edge(p) == replacement));
    let after = crossover_spots(&a, l);
    assert!(!after.is_empty() && after.iter().all(|p| p[0] > 244.0), "{after:?}");
    assert!(a.runs_join(l));
}

#[test]
fn t6437_middle_station_drops_the_old_turnback() {
    let (mut a, _) = terminus_track(4500.0);
    let start = island(&mut a, 500.0, "A");
    let b = island(&mut a, 2000.0, "B");
    let end = island(&mut a, 3500.0, "C");
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &[start, b], 4, 2, 1, 30.0, 180.0, 0, 0, "Line".into()), 0, "{}", a.issues());
    a.finalize_line_crossovers(l);
    let old = a.line_crossovers(l).into_iter().find(|&xo| a.crossover_spot(xo)[0] > 1250.0).unwrap();
    assert!(a.w.net.edge_built[old as usize]);
    assert_eq!(a.add_stop(l, end), 0, "{}", a.issues());
    a.finalize_line_crossovers(l);
    assert!(a.w.net.edge_ok(old) && !a.line_crossovers(l).contains(&old));
    assert_eq!(a.set_station_props(b, 240, "B".into()), 0, "{}", a.issues());
    assert!(!a.w.net.edge_ok(old));
    assert!(a.runs_join(l));
}

#[test]
fn t6315_relay_cost_matches_the_charge_and_leaves_no_unused_blueprints() {
    let (mut a, n, _, l) = terminus_line(true);
    let before = a.line_crossovers(l);
    assert!(before.iter().any(|&xo| a.is_blueprint_turnback(xo) && a.crossover_spot(xo)[0] < 304.0));
    let cash = a.cash();
    let price = a.platform_cost(&[n], 300);
    assert!(price > 0.0);
    assert_eq!(before, a.line_crossovers(l));
    assert_eq!(a.set_station_props(n, 300, "End".into()), 0, "{}", a.issues());
    assert!((cash - a.cash() - price).abs() < 1e-6, "charged {} quoted {price}", cash - a.cash());
    let used = a.line_crossovers(l);
    assert!(!used.is_empty() && used.iter().all(|&xo| a.crossover_spot(xo)[0] > 304.0));
    assert!(live_edges(&a).into_iter().all(|e| !a.is_blueprint_turnback(e) || used.contains(&e)));
}

#[test]
fn t6340_built_automatic_crossover_moves_charged_as_new() {
    fn reload(a: &TrackApi) -> TrackApi {
        let mut b = api_rich();
        assert!(b.load(&a.save()));
        // The game restores owned cars separately from the network, from the save header.
        b.set_fleet(a.fleet());
        b
    }
    let (mut twin, n, _, l) = terminus_line(true);
    let cash = twin.cash();
    assert_eq!(twin.set_station_props(n, 340, "End".into()), 0, "{}", twin.issues());
    assert_eq!(twin.last_trains, 0.0);
    let platform = cash - twin.cash();
    assert!(platform > 0.0);
    let planned: Vec<_> = twin.line_crossovers(l).into_iter().filter(|&xo| twin.is_blueprint_turnback(xo)).collect();
    let finalized = twin.finalize_line_crossovers(l);
    let mut total = 0.0;
    let mut built = 0.0;
    let mut count = 0;
    // Finalizing buys cars and builds both ends. Only the crossover near End moves.
    for xo in planned.into_iter().filter(|&xo| twin.w.net.edge_built[xo as usize]) {
        let value = twin.w.net.crossover_built_value(xo);
        total += value;
        count += 1;
        if twin.crossover_spot(xo)[0] < 1000.0 {
            built += value;
        }
    }
    assert_eq!(finalized[0], count as f64);
    assert!((finalized[1] - twin.last_trains - total).abs() < 1e-6, "finalized {finalized:?}, trains {}, crossovers {total}", twin.last_trains);
    assert!(built > 0.0);

    let (mut a, _, _, l) = terminus_line(true);
    a.finalize_line_crossovers(l);
    let mut a = reload(&a);
    a.set_cash(cash);
    let cap = a.line_held(l)[service::HELD_CAP] as u32;
    assert_eq!(a.fleet(), 5 * cap.min(4));
    let n = a.line_stops(l)[1];
    let automatic = |a: &TrackApi, xo| a.is_auto_turnback(xo) && a.w.net.edge_built[xo as usize];
    assert!(a.line_crossovers(l).iter().any(|&xo| automatic(&a, xo) && a.crossover_spot(xo)[0] < 344.0));
    let quote = a.platform_cost(&[n], 340);
    assert_eq!(a.set_station_props(n, 340, "End".into()), 0, "{}", a.issues());
    assert_eq!(a.last_trains, 0.0);
    assert!((quote - (cash - a.cash())).abs() < 1e-6, "quoted {quote}, charged {}", cash - a.cash());
    assert!((quote - platform - built).abs() < 1e-6, "quoted {quote}, platform {platform}, new crossovers {built}");
    let expected = crossover_spots(&twin, l);
    assert!(!expected.is_empty() && expected.iter().all(|p| p[0] > 344.0));
    for game in [&a, &reload(&a)] {
        assert_eq!(crossover_spots(game, l), expected);
        assert!(game.line_crossovers(l).iter().all(|&xo| automatic(game, xo)));
        assert!(game.runs_join(l) && !game.line_broken(l));
    }
}

#[test]
fn t6340_planned_station_pays_for_built_replacement() {
    let (mut a, n, other, l) = terminus_line(false);
    assert_eq!(a.construct(&live_edges(&a), &[other]), 0, "{}", a.issues());
    assert!(!a.w.net.station_built(n));
    assert!(a.line_crossovers(l).iter().any(|&xo| a.w.net.edge_built[xo as usize] && a.crossover_spot(xo)[0] < 344.0));
    let cash = a.cash();
    let quote = a.platform_cost(&[n], 340);
    assert!(quote > 0.0);
    assert_eq!(a.set_station_props(n, 340, "End".into()), 0, "{}", a.issues());
    assert!((cash - a.cash() - quote).abs() < 1e-6, "charged {} quoted {quote}", cash - a.cash());
    assert!(!a.can_undo());
    assert!(!a.w.net.station_built(n));
    assert!(a.line_crossovers(l).iter().any(|&xo| a.is_auto_turnback(xo) && a.w.net.edge_built[xo as usize] && a.crossover_spot(xo)[0] > 344.0));
}

#[test]
fn t6340_short_room_squishes_then_names_the_station() {
    let (mut a, n, _, l) = terminus_line(true);
    a.finalize_line_crossovers(l);
    let least = geom::s_len(TRACK_PITCH_M, S_LEAST_V);
    let full = geom::s_len(TRACK_PITCH_M, AUTO_XO_V);
    let room = least + (full - least) / 3.0;
    let x = 343.0 + 2.0 * draw::PLAT_TURNOUT_CLEAR + room + 50.0;
    let e = edge_under(&a, x, 0.0);
    assert_eq!(a.add_station_as(3, e, x, 0.0, 100, "Near".into(), scenes::TEMPLATE_SIDE, 2, x, 0.0), 0, "{}", a.issues());
    assert_eq!(a.set_station_props(n, 340, "End".into()), 0, "{}", a.issues());
    let before = a.line_crossovers(l);
    let xo = *before.iter().min_by(|&&p, &&q| a.crossover_spot(p)[0].total_cmp(&a.crossover_spot(q)[0])).unwrap();
    let net = &a.w.net;
    let span = (net.node_x[net.edge_a[xo as usize] as usize] - net.node_x[net.edge_b[xo as usize] as usize]).abs();
    assert!(a.is_auto_turnback(xo) && net.edge_built[xo as usize]);
    assert!((least..full).contains(&span), "{least} <= {span} < {full}");
    let cash = a.cash();
    let spots = crossover_spots(&a, l);
    assert_ne!(a.set_station_props(n, 380, "End".into()), 0);
    assert_eq!(a.issue_kinds(), format!("NoRoomForCrossovers:{l}:{n}:{n}"));
    assert_eq!(a.cash(), cash);
    assert_eq!(a.w.net.platform_len(n), 340);
    assert_eq!(a.line_crossovers(l), before);
    assert_eq!(crossover_spots(&a, l), spots);
    assert!(a.runs_join(l));
}

#[test]
fn t6410_lengthen_uses_a_crossover_it_already_reaches() {
    let (mut a, n, _, l) = terminus_line(true);
    a.finalize_line_crossovers(l);
    let drawn = draw_xo(&mut a, 360.0, 2.0, 510.0, -2.0);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let before = a.line_crossovers(l);
    assert!(before.iter().any(|&xo| a.is_auto_turnback(xo) && a.crossover_spot(xo)[0] < 344.0));
    let cash = a.cash();
    let quote = a.platform_cost(&[n], 340);
    assert_eq!(a.set_station_props(n, 340, "End".into()), 0, "{}", a.issues());
    assert!((quote - (cash - a.cash())).abs() < 1e-6, "quoted {quote}, charged {}", cash - a.cash());
    assert!(a.line_crossovers(l).contains(&drawn));
    assert!(live_edges(&a).into_iter().all(|e| !a.is_auto_turnback(e) || before.contains(&e)));
    assert!(a.runs_join(l));
}

#[test]
fn t6410_lengthen_turns_past_the_platform() {
    let scenes::Straight { mut a, stations } = scenes::straight(2, 6000.0, &[(1500.0, "A"), (2820.0, "C"), (3000.0, "B")]);
    let fork = [2.0, edge_under(&a, 3500.0, 0.0) as f64, 3500.0, 0.0, 0.0];
    assert_eq!(a.add_route(&[fork, free(5500.0, 900.0)].concat(), &[], 2, false), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    a.set_auto_crossovers(true);
    let (start, b) = (stations[0], stations[2]);
    assert_eq!(a.set_line_with_trains(0, &[start, b], 4, 2, 0, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
    assert!(a.runs_join(0) && crossover_spots(&a, 0).iter().any(|p| (2880.0..2940.0).contains(&p[0])));
    assert_eq!(a.set_station_props(b, 200, "B".into()), 0, "{}", a.issues());
    assert!(a.runs_join(0));
    let net = &a.w.net;
    let back = net.back_path(0).unwrap();
    let reversals = net.shunts(net.shunt_m(net.line_stops(0)), &[b, start], &back);
    let far = a.line_crossovers(0).into_iter().find(|&xo| a.crossover_spot(xo)[0] > 3100.0).unwrap();
    assert!(reversals.iter().any(|&k| back[..k].iter().any(|&p| path_edge(p) == far)), "{back:?}");
    assert!(net.line_legacy_ends(0).is_empty());
}

fn crossover_spots(a: &TrackApi, l: u32) -> Vec<[f64; 2]> {
    let mut v: Vec<_> = a.line_crossovers(l).into_iter().map(|xo| a.crossover_spot(xo)).collect();
    v.sort_by(|a, b| a[0].total_cmp(&b[0]));
    v
}

#[test]
fn t6728_end_station_follows_its_tracks_across_joints() {
    let (mut a, drawn) = terminus_track(80.0);
    assert_eq!(a.set_edges_kind(&drawn[1..], 2), 0, "{}", a.issues());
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
fn t6728_short_end_placement_keeps_the_plain_joint() {
    let (mut a, drawn) = terminus_track(30.0);
    let end = a.w.net.edge_a[drawn[0] as usize];
    let pieces = live_edges(&a);
    assert_eq!(a.add_station_as(1, end, 0.0, 0.0, 200, "End".into(), scenes::TEMPLATE_SIDE, 2, 0.0, 0.0), 0, "{}", a.issues());
    let n = a.last_stations()[0];
    assert_eq!(a.w.net.anchor_of(n).unwrap().0, drawn[1]);
    assert!((a.w.net.node_x[n as usize] - 103.0).abs() < 0.5);
    assert_eq!(live_edges(&a), pieces);
}

#[test]
fn t6728_end_station_reports_the_first_obstruction() {
    let (mut a, drawn) = terminus_track(300.0);
    assert_eq!(a.set_edges_kind(&drawn[1..], 3), 0, "{}", a.issues());
    let joint = a.w.net.edge_b[drawn[0] as usize];
    assert_eq!(a.add_point(drawn[0], 120.0, 0.0), 0, "{}", a.issues());
    let end = edge_under(&a, 10.0, 0.0);
    assert_eq!(a.add_station_as(3, end, 10.0, 0.0, 100, "End".into(), scenes::TEMPLATE_SIDE, 2, 10.0, 0.0), 0, "{}", a.issues());
    let n = a.last_stations()[0];
    let refuse = |a: &mut TrackApi, reason: &str, at: u32| {
        assert_ne!(a.set_station_props(n, 800, "End".into()), 0);
        let (kind, hit, _) = room_kind(&a.issue_kinds()).unwrap_or_else(|| panic!("{}", a.issue_kinds()));
        assert_eq!((kind.as_str(), hit), (reason, at as i64));
    };
    refuse(&mut a, "Family", joint);
    let middle = edge_under(&a, 200.0, 0.0);
    assert_eq!(a.add_station_as(3, middle, 200.0, 0.0, 100, "Near".into(), scenes::TEMPLATE_SIDE, 2, 200.0, 0.0), 0, "{}", a.issues());
    let near = a.last_stations()[0];
    refuse(&mut a, "Station", near);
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
    assert_eq!(a.set_line_with_trains(l, &[other, n], 4, 2, 1, 30.0, 180.0, 0, 0, "Line".into()), 0, "{}", a.issues());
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
    assert!(a.line_crossovers(l).iter().all(|&xo| a.w.net.edge_built[xo as usize]));

    let (mut a, _) = terminus_track(6000.0);
    let e = edge_under(&a, 3000.0, 0.0);
    for x in [40.0, 3000.0] {
        assert_eq!(a.add_station_as(3, e, x, 0.0, 100, "S".into(), scenes::TEMPLATE_SIDE, 2, x, 0.0), 0, "{}", a.issues());
    }
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let stations: Vec<_> = a.nodes_info().chunks(10).filter(|c| c[7] > 0.0).map(|c| c[0] as u32).collect();
    let price = a.platform_cost(&stations[..1], 300);
    assert!(price > 0.0);
    assert_eq!(price, a.platform_cost(&stations[1..], 300));
}

/// A station refused for room names what its platform would reach (T-1870): a loose end, a
/// junction or another station; a station on a junction node is refused as such.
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
    assert_eq!(a.w.net.platform_len(near(&a, 0.0) as u32), 200);
    let e = edge_under(&a, 3050.0, 0.0);
    assert_ne!(a.add_station(2, e, 3050.0, 0.0, 200, "Junction".into()), 0);
    let (meets, at, _) = room(&a);
    assert_eq!((meets.as_str(), at), ("Junction", j as i64));
    assert_ne!(a.add_station(1, j, 0.0, 0.0, 200, "On it".into()), 0);
    assert_eq!(a.issue_kinds(), "StationJunction");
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

/// T-2978: a point added halfway round a 320 km/h curve and nudged takes the heading that bisects
/// the directions to its neighbours, so the curve keeps most of its speed: 260 of 288 km/h for a
/// 110 m nudge (15 px at zoom 14). A curve is limited by geometry too: the ends stay put, so the
/// bent arc through the nudged point cannot be as wide as the arc was.
#[test]
fn a_nudged_point_in_a_fast_curve_keeps_its_speed() {
    let mut a = api();
    a.set_route_hsr(true);
    a.set_design_speed(320.0);
    // a 3 km straight, then a tangent curve from its end 15 degrees off, as the drawing tool lays it
    let ends: Vec<f64> = free(0.0, 0.0).iter().chain(free(3000.0, 0.0).iter()).copied().collect();
    assert_eq!(a.add_route(&ends, &[], 2, false), 0, "{}", a.issues());
    let joint = a.route_end();
    let off = 15.0f64.to_radians();
    let to = [0.0, 0.0, 3000.0 + 5000.0 * off.cos(), 5000.0 * off.sin(), 0.0];
    let ends: Vec<f64> = [1.0, joint as f64, 0.0, 0.0, 0.0].iter().chain(to.iter()).copied().collect();
    assert_eq!(a.add_route(&ends, &[], 2, false), 0, "{}", a.issues());
    let curve = a.w.net.edge_count() as u32 - 1;
    let (px, py) = mid_of(&a, curve);
    assert_eq!(a.add_point(curve, px, py), 0, "{}", a.issues());
    let at = a.nodes_info().chunks(10).find(|c| c[4] == 2.0 && c[1] > 3100.0).expect("the point").to_vec();
    let (n, x0, y0) = (at[0] as u32, at[1], at[2]);
    // the slowest curve in a preview, km/h
    let slowest = |pv: &[f64]| {
        let (mut i, mut v) = (3, f64::INFINITY);
        for _ in 0..pv[2] as usize {
            let k = pv[i] as usize;
            for r in 0..k {
                let row = &pv[i + 1 + 4 * r..i + 5 + 4 * r];
                if row[2] > 0.0 {
                    v = v.min(row[3]);
                }
            }
            i += 1 + 4 * k;
            i += 1 + 3 * pv[i] as usize;
        }
        v
    };
    let before = slowest(&a.preview_move_node(n, x0, y0 + 0.01));
    assert!(before > 285.0, "{before}");
    for (dx, dy) in [(0.0, 110.0), (0.0, -110.0), (110.0, 0.0), (-80.0, 80.0), (0.0, 40.0), (40.0, 40.0)] {
        let pv = a.preview_move_node(n, x0 + dx, y0 + dy);
        assert_eq!(pv[0], 1.0, "{}", a.issue_kinds());
        let v = slowest(&pv);
        assert!(v > 0.88 * before, "nudge ({dx}, {dy}): {v:.0} of {before:.0} km/h");
        assert_eq!(a.move_node(n, x0 + dx, y0 + dy), 0, "{}", a.issues());
        assert_eq!(a.undo(), 0);
    }
}

/// Sign changes of curvature along the stretch's edges, in order of x.
fn curvature_flips(a: &TrackApi) -> usize {
    let net = &a.w.net;
    let mut es: Vec<u32> = (0..net.edge_count() as u32).filter(|&e| net.edge_ok(e)).collect();
    es.sort_by(|&p, &q| net.node_x[net.edge_a[p as usize] as usize].total_cmp(&net.node_x[net.edge_a[q as usize] as usize]));
    let mut last = 0.0f64;
    let mut flips = 0;
    for e in es {
        for p in net.edge_pieces(e) {
            if p.k.abs() > 1e-7 {
                if last != 0.0 && p.k.signum() != last {
                    flips += 1;
                }
                last = p.k.signum();
            }
        }
    }
    flips
}

/// Turn-sign changes of the polygon through the network's nodes in order of x: the S the points
/// themselves ask for.
fn polygon_flips(a: &TrackApi) -> usize {
    let mut pts: Vec<(f64, f64)> = a.nodes_info().chunks(10).map(|c| (c[1], c[2])).collect();
    pts.sort_by(|p, q| p.0.total_cmp(&q.0));
    let mut last = 0.0f64;
    let mut flips = 0;
    for w in pts.windows(3) {
        let cross = (w[1].0 - w[0].0) * (w[2].1 - w[1].1) - (w[1].1 - w[0].1) * (w[2].0 - w[1].0);
        if cross.abs() > 1.0 {
            if last != 0.0 && cross.signum() != last {
                flips += 1;
            }
            last = cross.signum();
        }
    }
    flips
}

/// T-2978: points on a straight stretch between two free ends, one dragged sideways by any
/// distance: the track through them bends one way each side, with no S (curvature keeps one
/// sign). The plain neighbours of the dragged point re-aim with it.
#[test]
fn a_dragged_point_among_plain_points_makes_no_s() {
    let mut worst = vec![];
    for (label, fracs, drag) in [("one point", vec![0.5], 0), ("two in a row", vec![0.4, 0.6], 1), ("three in a row", vec![0.3, 0.5, 0.7], 1)] {
        let mut a = api();
        let ends: Vec<f64> = free(0.0, 0.0).iter().chain(free(6000.0, 0.0).iter()).copied().collect();
        assert_eq!(a.add_route(&ends, &[], 2, false), 0, "{}", a.issues());
        for f in &fracs {
            let at = f * 6000.0;
            let e = (0..a.w.net.edge_count() as u32)
                .find(|&e| {
                    let p = a.w.net.project(e, at, 0.0);
                    a.w.net.edge_ok(e) && p.1.abs() < 1.0 && p.0 > 5.0 && a.w.net.edge_len[e as usize] - p.0 > 5.0
                })
                .unwrap();
            assert_eq!(a.add_point(e, at, 0.0), 0, "{}", a.issues());
        }
        let mid = fracs[drag] * 6000.0;
        let n = a.nodes_info().chunks(10).find(|c| (c[1] - mid).abs() < 1.0).unwrap()[0] as u32;
        for dy in [30.0, 80.0, 150.0, 300.0, -150.0] {
            assert_eq!(a.move_node(n, mid, dy), 0, "{}", a.issues());
            let (flips, asked) = (curvature_flips(&a), polygon_flips(&a));
                        if flips > asked {
                worst.push(format!("{label} drag {dy}: {flips}"));
            }
            assert_eq!(a.undo(), 0);
        }
    }
    assert!(worst.is_empty(), "{worst:?}");
}

/// T-2978: a nudge in the middle of a 320 km/h curve with a plain point either side. The curve
/// is 288 km/h; a 110 m nudge leaves 186 to 223 km/h and a 40 m one 242 (the old rule: the same
/// to within 3 km/h), since the arc through a moved point and fixed ends is tighter.
#[test]
fn a_nudged_point_with_neighbours_in_a_fast_curve_keeps_its_speed() {
    let mut a = api();
    a.set_route_hsr(true);
    a.set_design_speed(320.0);
    let ends: Vec<f64> = free(0.0, 0.0).iter().chain(free(3000.0, 0.0).iter()).copied().collect();
    assert_eq!(a.add_route(&ends, &[], 2, false), 0, "{}", a.issues());
    let joint = a.route_end();
    let off = 15.0f64.to_radians();
    let to = [0.0, 0.0, 3000.0 + 5000.0 * off.cos(), 5000.0 * off.sin(), 0.0];
    let ends: Vec<f64> = [1.0, joint as f64, 0.0, 0.0, 0.0].iter().chain(to.iter()).copied().collect();
    assert_eq!(a.add_route(&ends, &[], 2, false), 0, "{}", a.issues());
    let curve = a.w.net.edge_count() as u32 - 1;
    // halfway, then halfway along each half: points at a quarter, half and three quarters
    let (px, py) = mid_of(&a, curve);
    assert_eq!(a.add_point(curve, px, py), 0, "{}", a.issues());
    let second = a.w.net.edge_count() as u32 - 1;
    let (px, py) = mid_of(&a, curve);
    assert_eq!(a.add_point(curve, px, py), 0, "{}", a.issues());
    let (px, py) = mid_of(&a, second);
    assert_eq!(a.add_point(second, px, py), 0, "{}", a.issues());
    let mut pts: Vec<(u32, f64, f64)> = a.nodes_info().chunks(10).filter(|c| c[4] == 2.0 && c[1] > 3100.0).map(|c| (c[0] as u32, c[1], c[2])).collect();
    pts.sort_by(|p, q| p.1.total_cmp(&q.1));
    assert_eq!(pts.len(), 3);
    let (n, x0, y0) = pts[1];
    let slowest = |pv: &[f64]| {
        let (mut i, mut v) = (3, f64::INFINITY);
        for _ in 0..pv[2] as usize {
            let k = pv[i] as usize;
            for r in 0..k {
                let row = &pv[i + 1 + 4 * r..i + 5 + 4 * r];
                if row[2] > 0.0 {
                    v = v.min(row[3]);
                }
            }
            i += 1 + 4 * k;
            i += 1 + 3 * pv[i] as usize;
        }
        v
    };
    let before = slowest(&a.preview_move_node(n, x0, y0 + 0.01));
    let mut worst = f64::INFINITY;
    for (dx, dy) in [(0.0, 110.0), (0.0, -110.0), (110.0, 0.0), (0.0, 40.0)] {
        let pv = a.preview_move_node(n, x0 + dx, y0 + dy);
        assert_eq!(pv[0], 1.0, "{}", a.issue_kinds());
        let v = slowest(&pv);
        worst = worst.min(v / before);
    }
    assert!(worst > 0.6, "the slowest nudge kept {:.0}%", worst * 100.0);
}

/// T-3286: a platform lengthens through a node that is only where the track was clicked, joining the
/// pieces under it as a new station's does; a loose end still stops it.
#[test]
fn a_platform_lengthens_past_a_clicked_node() {
    let mut a = api();
    let ends: Vec<f64> = free(0.0, 0.0).iter().chain(free(1000.0, 0.0).iter()).copied().collect();
    assert_eq!(a.add_route(&ends, &[], 2, false), 0, "{}", a.issues());
    for x in [2000.0, 3000.0] {
        let joint = a.route_end();
        let to = [0.0, 0.0, x, 0.0, 0.0];
        let ends: Vec<f64> = [1.0, joint as f64, 0.0, 0.0, 0.0].iter().chain(to.iter()).copied().collect();
        assert_eq!(a.add_route(&ends, &[], 2, false), 0, "{}", a.issues());
    }
    let count = |a: &TrackApi| (0..a.w.net.edge_count() as u32).filter(|&e| a.w.net.edge_ok(e)).count();
    let e = edge_under(&a, 1100.0, 0.0);
    assert_eq!(a.add_station(2, e, 1100.0, 0.0, 60, "S".into()), 0, "{}", a.issues());
    let st = |a: &TrackApi| a.nodes_info().chunks(10).find(|c| c[7] > 0.0).unwrap()[0] as u32;
    let n = st(&a);
    let before = count(&a);
    assert_eq!(a.set_station_props(n, 400, "S".into()), 0, "{}", a.issues());
    assert_eq!(a.w.net.platform_len(n), 400);
    assert_eq!(count(&a), before, "R41: the platform lengthens across the clicked node while keeping pieces separate");
    assert_eq!(a.undo(), 0);
    assert_eq!((a.w.net.platform_len(n), count(&a)), (60, before));
    // a loose end stops it: 100 m from the start, 400 m needs 200 each way
    let e = edge_under(&a, 100.0, 0.0);
    assert_eq!(a.add_station(2, e, 100.0, 0.0, 60, "E".into()), 0, "{}", a.issues());
    let m = a.nodes_info().chunks(10).find(|c| c[7] > 0.0 && c[1] < 500.0).unwrap()[0] as u32;
    assert_ne!(a.set_station_props(m, 400, "E".into()), 0);
    assert_eq!(meets_of(&a.issue_kinds()), "End");
}

/// T-3288: the complex's rename sets a name and leaves the flag as it was; a typed rename flags it.
#[test]
fn a_complex_rename_does_not_flag_the_station() {
    let mut a = api();
    let ends: Vec<f64> = free(0.0, 0.0).iter().chain(free(3000.0, 0.0).iter()).copied().collect();
    assert_eq!(a.add_route(&ends, &[], 2, false), 0, "{}", a.issues());
    let e = edge_under(&a, 1500.0, 0.0);
    assert_eq!(a.add_station(2, e, 1500.0, 0.0, 60, "Old".into()), 0, "{}", a.issues());
    let n = a.nodes_info().chunks(10).find(|c| c[7] > 0.0).unwrap()[0] as u32;
    assert_eq!(a.set_station_name(n, "New".into()), 0, "{}", a.issues());
    assert_eq!((a.node_name(n), a.named_stations()), ("New".to_string(), vec![]));
    // T-3750: its own name typed over the complex's name it shows flags it, the name as it was
    assert_eq!(a.type_station_name(n, "New".into()), 0);
    assert_eq!((a.node_name(n), a.named_stations()), ("New".to_string(), vec![n]));
    assert_eq!(a.undo(), 0);
    assert_eq!(a.named_stations(), Vec::<u32>::new());
    assert_eq!(a.set_station_props(n, 60, "Typed".into()), 0);
    assert_eq!(a.named_stations(), vec![n]);
    assert_eq!(a.set_station_name(n, "Again".into()), 0);
    assert_eq!(a.named_stations(), vec![n]);
}

/// T-3412: a station placed within a split's 5 m of a bare end of track goes on the end; at a junction it is still refused.
#[test]
fn a_station_near_a_bare_end_goes_on_the_end_and_a_junction_still_refuses() {
    for (x, platform) in [(2.0, 200u16), (2998.0, 200), (3.0, 60), (2997.0, 100)] {
        let mut a = api();
        let mut ends = free_at(0.0, 0.0, 0);
        ends.extend(free_at(3000.0, 0.0, 0));
        assert_eq!(a.add_route(&ends, &[], 2, false), 0, "{}", a.issues());
        let e = edge_under(&a, 1500.0, 0.0);
        let before = a.w.net.edge_count();
        assert_eq!(a.add_station(2, e, x, 0.0, platform, "End".into()), 0, "at {x}: {}", a.issues());
        assert_eq!(a.w.net.edge_count(), before, "at {x}: no split, the end node is the station");
        let n = (0..a.w.net.node_count() as u32).find(|&n| a.w.net.node_ok(n) && a.w.net.platform_len(n) > 0).expect("a station");
        assert_eq!(a.w.net.node_ports[n as usize].n, 1, "at {x}: on the bare end");
        assert_eq!(a.undo(), 0);
        assert!(!(0..a.w.net.node_count() as u32).any(|n| a.w.net.node_ok(n) && a.w.net.platform_len(n) > 0));
    }
    // a junction: three pieces meet, a station within 5 m of it is refused as before
    let mut a = api();
    let mut ends = free_at(0.0, 0.0, 0);
    ends.extend(free_at(1000.0, 0.0, 0));
    assert_eq!(a.add_route(&ends, &[], 2, false), 0, "{}", a.issues());
    let j = (0..a.w.net.node_count() as u32).find(|&n| a.w.net.node_ok(n) && (a.w.net.node_x[n as usize] - 1000.0).abs() < 1.0 && a.w.net.node_y[n as usize].abs() < 1.0).unwrap();
    for to in [(2000.0, 0.0), (1000.0, 1000.0)] {
        let mut e2 = vec![1.0, j as f64, 0.0, 0.0, 0.0];
        e2.extend(free_at(to.0, to.1, 0));
        assert_eq!(a.add_route(&e2, &[], 2, false), 0, "{}", a.issues());
    }
    assert_eq!(a.w.net.node_ports[j as usize].n, 3);
    let e = edge_under(&a, 500.0, 0.0);
    assert_ne!(a.add_station(2, e, 998.0, 0.0, 100, "J".into()), 0);
    assert!(a.issue_kinds().contains("PlatformRoom:Junction:"), "{}", a.issue_kinds());
}

/// T-3690: a route ending on track within a split's 5 m of a piece's end goes where a click could put it: on a
/// plain joint, on a bare end it carries on past, else split 5 m in (a junction, a bare end it heads back from).
#[test]
fn a_route_end_near_a_piece_end_goes_on_the_joint_or_slides_in() {
    let node_at = |a: &TrackApi, x: f64, y: f64| (0..a.w.net.node_count() as u32).find(|&n| a.w.net.node_ok(n) && (a.w.net.node_x[n as usize] - x).abs() < 0.5 && (a.w.net.node_y[n as usize] - y).abs() < 0.5);
    let on = |a: &TrackApi, x: f64| vec![2.0, edge_under(a, x, 0.0) as f64, x, 0.0, 0.0];
    let route = |a: &mut TrackApi, from: Vec<f64>, to: Vec<f64>| {
        let ends: Vec<f64> = from.into_iter().chain(to).collect();
        a.add_route(&ends, &[], 2, false)
    };
    let mut a = api();
    let end = piece(&mut a, Err((0.0, 0.0, 0)), &[], (1000.0, 0.0, 0));
    piece(&mut a, Ok(end), &[], (2000.0, 0.0, 0));
    let joint = node_at(&a, 1000.0, 0.0).unwrap();
    assert_eq!(a.w.net.node_ports[joint as usize].n, 2);
    // a junction at 500
    assert_eq!({ let p = on(&a, 500.0); route(&mut a, p, free_at(900.0, -300.0, 0)) }, 0, "{}", a.issues());
    let junction = node_at(&a, 500.0, 0.0).unwrap();
    let live = |a: &TrackApi| (0..a.w.net.node_count() as u32).filter(|&n| a.w.net.node_ok(n)).count();
    let nodes = live(&a);

    // 3 m from the joint, from either piece and as either end: the joint is the junction
    for (x, rev) in [(997.0, false), (1003.0, false), (997.0, true)] {
        let (p, q) = (on(&a, x), free_at(x + 300.0, 200.0, 0));
        assert_eq!(if rev { route(&mut a, q, p) } else { route(&mut a, p, q) }, 0, "at {x}: {}", a.issues());
        assert_eq!(a.w.net.node_ports[joint as usize].n, 3, "at {x}");
        assert!(node_at(&a, x, 0.0).is_none());
        assert_eq!(a.undo(), 0);
    }
    // 3 m from the junction: a new junction 5 m from it, the old one as it was
    assert_eq!({ let p = on(&a, 503.0); route(&mut a, p, free_at(800.0, 250.0, 0)) }, 0, "{}", a.issues());
    assert_eq!(a.w.net.node_ports[junction as usize].n, 3);
    assert!(node_at(&a, 505.1, 0.0).is_some());
    assert_eq!(a.undo(), 0);
    // 3 m from the bare end: heading back along the track, a junction 5 m in; on past the end, from the end
    assert_eq!({ let p = on(&a, 3.0); route(&mut a, p, free_at(300.0, 150.0, 0)) }, 0, "{}", a.issues());
    assert!(node_at(&a, 5.1, 0.0).is_some());
    assert_eq!(a.undo(), 0);
    assert_eq!({ let p = on(&a, 3.0); route(&mut a, p, free_at(-300.0, 50.0, 0)) }, 0, "{}", a.issues());
    assert_eq!(a.w.net.node_ports[node_at(&a, 0.0, 0.0).unwrap() as usize].n, 2);
    assert_eq!(a.undo(), 0);
    assert_eq!(live(&a), nodes);
}

#[test]
fn a_branch_off_a_ramp_says_ramp() {
    let mut a = api();
    piece(&mut a, Err((0.0, 0.0, 0)), &[], (1000.0, 0.0, 1));
    let e = edge_under(&a, 500.0, 0.0);
    assert!(crate::track::geom::on_ramp(a.w.net.edge_vert(e), 499.0, 501.0));
    let ends: Vec<f64> = vec![2.0, e as f64, 500.0, 0.0, 0.0].into_iter().chain(free_at(700.0, 250.0, 0)).collect();
    assert_ne!(a.add_route(&ends, &[], 2, false), 0);
    assert!(a.issue_kinds().contains("SplitRamp"), "{}", a.issue_kinds());
    assert_eq!(a.preview_route(&ends, &[], 2, false)[0], 0.0);
    assert!(a.issue_kinds().contains("SplitRamp"), "{}", a.issue_kinds());
}

#[test]
fn a_route_ending_beside_a_bare_end_from_the_tracks_side_branches_in() {
    let node_at = |a: &TrackApi, x: f64, y: f64| (0..a.w.net.node_count() as u32).find(|&n| a.w.net.node_ok(n) && (a.w.net.node_x[n as usize] - x).abs() < 0.5 && (a.w.net.node_y[n as usize] - y).abs() < 0.5);
    let mut a = api();
    piece(&mut a, Err((0.0, 0.0, 0)), &[], (1000.0, 0.0, 0));
    let end = node_at(&a, 0.0, 0.0).unwrap();
    // from beside the track, 100 m along it: the end would have to be turned back to
    let ends: Vec<f64> = free_at(100.0, 70.0, 0).into_iter().chain([1.0, end as f64, 0.0, 0.0, 0.0]).collect();
    assert_eq!(a.preview_route(&ends, &[], 2, false)[0], 1.0, "{}", a.issue_kinds());
    assert_eq!(a.add_route(&ends, &[], 2, false), 0, "{}", a.issue_kinds());
    assert!(node_at(&a, 5.1, 0.0).is_some());
    assert_eq!(a.w.net.node_ports[end as usize].n, 1);
    // from beyond the end it joins the end itself, as before
    assert_eq!(a.undo(), 0);
    let ends: Vec<f64> = free_at(-100.0, 70.0, 0).into_iter().chain([1.0, end as f64, 0.0, 0.0, 0.0]).collect();
    assert_eq!(a.add_route(&ends, &[], 2, false), 0, "{}", a.issue_kinds());
    assert_eq!(a.w.net.node_ports[end as usize].n, 2);
}

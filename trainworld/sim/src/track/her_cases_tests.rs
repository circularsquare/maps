//! T-5785: one test per track case Anita reported (the case table: review/track-order-by-her-cases-2026-12-08.md, "Her
//! cases"), on a library scene (docs/test-scenes.md), asserting what she expected. A case still open is ignored under the
//! task that fixes it, so that task's landing switches it on.
//!
//! Cases an existing test already pins keep that test (`agent_cargo.py test <name>`):
//! - S2 Bastioni "no route to this platform": `t5348_passed_through_return_platform_and_reach_parity`
//! - S3 south platform redirected north: `t5199_explicit_platform_pick_never_overrides_terminus_or_other_picks`,
//!   `t5244_interior_return_side_ones_never_forces_outbound_run`
//! - R1 running past Bastioni despite a crossover: `t5348_nearby_crossover_turnback_invariant`
//! - R2 weird routes in edge cases: the loop tests ignored under T-5619 (`agent_cargo.py test -- --ignored` lists them)
//! - R4 a 2-stop line lays crossovers and still loops: `t5233_terminus_crossover_beats_far_end_loop`, the `t5208_` tests
//! - P5 12-02 playtest: `t5229_add_platform_on_third_track`, the `t5232_` tests
//! - D1 placed track moved: rule check I3 on in every scene's build

use super::geom;
use super::params::PLATFORM_MIN;
use super::wasm::test_util::scenes::{self, TEMPLATE_SIDE, TEMPLATE_SINGLE};
use super::wasm::test_util::{api_rich, ends, free, node_near, place_of};
use super::wasm::{TrackApi, REACH_STRIDE};

/// Every platform button of line `l` that isn't its stop yet, clicked on its own copy of `a`: where the hover says the
/// click is taken, the click is taken (a crossover offer accepted) and the button then shows the line stopping there.
fn clicks_respected(a: &mut TrackApi, l: u32, scene: &str) {
    let snap = a.save();
    for r in a.line_platforms(l).chunks_exact(7).filter(|r| r[3] != 1.0) {
        let (s, side, place) = (r[0] as u32, r[1] as u32, r[4] as u32);
        let at = format!("{scene} line {} at {} side {side} place {place}", a.line_name(l), a.w.net.station_name(s));
        let ok = a.platform_reach(l, s).chunks_exact(REACH_STRIDE).any(|q| q[0] as u32 == side && q[1] as u32 == place && q[2] == 1.0);
        if !ok {
            continue;
        }
        let mut b = api_rich();
        assert!(b.load(&snap));
        b.set_cash(1e9);
        let code = b.platform_stop(l, s, side, place);
        if code != 0 && !b.crossover_offer_info().is_empty() {
            assert_eq!(b.accept_crossover_offer(), 0, "{at}: {}", b.issue_text());
        } else {
            assert_eq!(code, 0, "{at}: the hover said taken, the click refused: {}", b.issue_text());
        }
        let on = b.line_platforms(l).chunks_exact(7).any(|q| q[0] as u32 == s && q[1] as u32 == side && q[4] as u32 == place && q[3] == 1.0);
        assert!(on, "{at}: clicked, but the line stops elsewhere: {:?}", b.line_platforms(l));
    }
}

/// S1, her 12-07: "stop assignment ... not respect my clicks".
#[test]
#[ignore = "T-5685: S1"]
fn her_s1_stop_clicks_respected() {
    // Each line as built, in Exact stops, and in Exact stops with its last stop taken off (the line then broken).
    for variant in ["plain", "exact", "exact, last stop off"] {
        let builds: [(&str, fn() -> (TrackApi, Vec<u32>)); 6] = [
            ("double_line", || {
                let s = scenes::double_line();
                (s.a, vec![s.line])
            }),
            ("single_loop", || {
                let s = scenes::single_loop();
                (s.a, vec![s.line])
            }),
            ("single_curve", || {
                let s = scenes::single_curve();
                (s.a, vec![s.line])
            }),
            ("joint_station", || {
                let s = scenes::joint_station();
                (s.a, vec![s.line])
            }),
            ("four_track", || {
                let s = scenes::four_track();
                (s.a, vec![s.local, s.express])
            }),
            ("y_junction", || {
                let s = scenes::y_junction();
                (s.a, vec![s.main_line, s.branch_line])
            }),
        ];
        for (scene, build) in builds {
            let (mut a, lines) = build();
            for l in lines {
                if variant != "plain" {
                    assert_eq!(a.set_line_exact(l, true), 0, "{}", a.issue_text());
                }
                if variant == "exact, last stop off" {
                    let last = a.w.net.line_runs(l)[0].len() as u32 - 1;
                    assert_eq!(a.take_place(l, place_of(&a, l, 0, last)), 0, "{}", a.issue_text());
                }
                clicks_respected(&mut a, l, &format!("{scene} {variant}"));
            }
        }
    }
}

/// R3, her 12-06: a train should "reverse right past a switch", instead of driving to the next dead-end spur.
#[test]
fn her_r3_reverse_right_past_a_switch() {
    let s = scenes::single_loop();
    let mut a = s.a;
    // A single branch leaves the two-way single at x 2000 eastward, with a station Spur near its end. Spur to East
    // reverses at the branch's switch: right past it, or out at West, 1700 m further west.
    let e = scenes::piece_near(&a, 2000.0, 0.0);
    assert_eq!(a.add_route(&ends([2.0, e as f64, 2000.0, 0.0, 0.0], free(2800.0, 600.0)), &[], 1, false), 0, "branch: {}", a.issue_text());
    let branch = scenes::piece_near(&a, 2800.0, 600.0);
    let (s_end, _) = a.w.net.project(branch, 2800.0, 600.0);
    let (bx, by, _) = geom::pos_at(a.w.net.edge_pieces(branch), if s_end > 1.0 { s_end - 150.0 } else { 150.0 });
    assert_eq!(a.add_station_as(3, branch, bx, by, PLATFORM_MIN, "Spur".into(), TEMPLATE_SINGLE, 0, bx, by - 10.0), 0, "Spur: {}", a.issue_text());
    let spur = scenes::station_named(&a, "Spur");
    let sw = node_near(&a, 2000.0, 0.0);
    assert!(!a.w.net.is_station(sw), "switch is not a station");
    assert!(a.w.net.node_compiled(sw).ends.iter().all(|x| x.arrive && x.leave), "tracks at switch are two-way");
    let build_line = |a: &mut TrackApi, stops: &[u32], name: &str| {
        let l = a.new_line_id();
        assert_eq!(a.set_line_with_trains(l, stops, 4, 2, 1, 30.0, 180.0, 0, 0, name.into()), 0, "{name}: {}", a.issue_text());
        assert!(!a.line_broken(l), "{name} runs");
        (l, a.line_plan_info(l)[0])
    };
    // (Spur - West runs the branch and 1700 m of main; Spur - East the branch and 3700 m, plus the reversing move)
    let (_, to_west) = build_line(&mut a, &[spur, s.west], "Spur - West");
    let (l_east, to_east) = build_line(&mut a, &[spur, s.east], "Spur - East");
    assert!(to_east < to_west + 3000.0, "Spur - East runs {to_east:.0} m, Spur - West {to_west:.0} m: out to West and back");
    assert!(build_line(&mut a, &[s.east, spur], "East - Spur").1 < to_west + 3000.0, "East - Spur must shunt past the switch");
    // (it runs onto the main past the switch, reverses there, and is drawn and booked on it: no jump at the switch)
    let net = &a.w.net;
    let path = net.line_path(l_east);
    let revs = net.path_reversals(path);
    assert_eq!(revs.len(), 1, "Spur - East reverses once: {revs:?}");
    let k = revs[0];
    assert_eq!(net.path_nodes(path[k - 1]).0, sw, "Spur - East runs in from the switch to reverse");
    let stops = net.line_stops(l_east);
    assert!(net.shunt_at(stops, path, k) && net.free_turn(stops, path, k), "a shunt, needing no stop");
    let ls = a.w.svc.lines[l_east as usize].clone();
    let e = net.shunt_m(&net.line_run_stops(l_east));
    let run = &ls.runs[0];
    let at = run.shunts.first().map(|&k| k as usize).expect("the run reverses in a shunt");
    assert!((run.seg_len(at - 1) - e).abs() < 1e-6 && (run.seg_len(at) - e).abs() < 1e-6, "both legs run E = {e} m");
    let (w0, w1, _) = run.window(net, at);
    assert!((w1 - w0 - e).abs() < 1e-6, "its way back is drawn over E only: {w0}..{w1}");
    let x = (net.node_x[sw as usize], net.node_y[sw as usize]);
    let (sx, sy) = a.w.svc.position(net, l_east, 0, run.node_s[at]);
    assert!(((sx - x.0).hypot(sy - x.1) - e).abs() < 1.0, "it reverses E = {e} m past the switch, at ({sx:.0}, {sy:.0})");
}

/// R5, her 12-02: a waypoint "just doesnt place ... and it makes the success 'pop' sound".
#[test]
fn her_r5_a_taken_waypoint_is_placed() {
    let s = scenes::double_line();
    let mut a = s.a;
    let mut placed = 0;
    for slot in 0..2u32 {
        for at in [0.2, 0.35, 0.65, 0.8] {
            if a.add_line_via(s.line, s.main, slot, at) != 0 {
                continue;
            }
            let there = a.line_vias(s.line).chunks_exact(6).any(|v| v[0] as u32 == s.main && v[1] as u32 == slot && (v[2] - at).abs() < 0.01);
            assert!(there, "slot {slot} at {at}: the add was taken but no waypoint is there: {:?}", a.line_vias(s.line));
            placed += 1;
            assert_eq!(a.undo(), 0);
        }
    }
    assert!(placed > 0, "some waypoint on L's own track is taken");
}

/// P1, her 12-07: a station "snaps away from where our cursor is ... near track joints". Her 12-08 call: a click lands
/// where clicked or is refused with its reason (R43).
#[test]
fn her_p1_station_stays_where_clicked_near_a_joint() {
    let s = scenes::eased_joint();
    let mut a = s.a;
    let which = if a.w.net.end_node(s.wide_piece, 0) == s.taper { 0 } else { 1 };
    assert_eq!(a.w.net.end_node(s.wide_piece, which), s.taper);
    assert_eq!(a.w.net.platform_continues_across(s.wide_piece, which), Ok(s.narrow_piece));
    // (the first click is far from any joint, so a miss there is the reading's, not the case's)
    let x = 1000.0;
    let e = scenes::piece_near(&a, x, 0.0);
    assert_eq!(a.add_station_as(3, e, x, 0.0, 120, "Far".into(), TEMPLATE_SIDE, 2, x, 0.0), 0, "Far: {}", a.issue_text());
    let m = scenes::station_named(&a, "Far");
    let (sx, sy) = (a.w.net.node_x[m as usize], a.w.net.node_y[m as usize]);
    assert!((sx - x).hypot(sy) < 0.5, "Far: clicked at ({x}, 0), the station's middle is at ({sx:.1}, {sy:.1})");
    let x = a.w.net.node_x[s.taper as usize] + 1.0;
    let e = scenes::piece_near(&a, x, 0.0);
    assert_eq!(a.add_station_as(3, e, x, 0.0, 120, "Near".into(), TEMPLATE_SIDE, 2, x, 0.0), 0, "{}", a.issue_text());
    let m = scenes::station_named(&a, "Near") as usize;
    assert!((a.w.net.node_x[m] - x).hypot(a.w.net.node_y[m]) < 0.5);
}

/// T-5348 (her 12-08 Cromakill): a terminus on double track with a crossover past the platform and track continuing
/// on to another station shunts `shunt_m` past the crossover, with automatic crossovers off. With them on, a new
/// crossover before the platform is laid where it saves more than `XO_TIE_S`, a drawn one past the end or not.
#[test]
fn her_t5348_turn_past_crossover() {
    use super::net::{path_edge, CycleInput};
    use super::wasm::test_util::{api_no_auto, draw_xo};

    let singles = |a: &TrackApi| -> Vec<u32> {
        let net = &a.w.net;
        (0..net.edge_count() as u32).filter(|&e| net.edge_ok(e) && net.edge_tracks[e as usize] == 1).collect()
    };
    let check_shunts = |a: &TrackApi, l: u32, drawn: &[u32], extra_singles: usize, one_way: bool, label: &str| {
        let net = &a.w.net;
        assert!(!a.line_broken(l), "{label}: line runs");
        let back = net.line_back[l as usize].as_ref().expect("return run");
        let stops = [net.line_stops(l).to_vec(), back.stops.clone()];
        let paths = [net.line_path(l).to_vec(), back.path.clone()];
        let used_edges: Vec<u32> = paths.iter().flatten().map(|&p| path_edge(p)).collect();
        for &s in drawn {
            assert!(
                used_edges.contains(&s),
                "{label}: drawn crossover {s} not used; drawn={drawn:?}, all_singles={:?}, used_edges={used_edges:?}, path0_len={}, path1_len={}",
                singles(a),
                paths[0].len(),
                paths[1].len(),
            );
        }
        assert_eq!(singles(a).len(), drawn.len() + extra_singles, "{label}: no new crossover laid");
        let e = net.shunt_m(&net.line_run_stops(l));
        let ls = a.w.svc.lines[l as usize].clone();
        for r in 0..2 {
            let revs = net.path_reversals(&paths[r]);
            assert_eq!(revs.len(), 1, "{label} run {r}: one reversal ({revs:?})");
            let k = revs[0];
            assert!(net.shunt_at(&stops[r], &paths[r], k), "{label} run {r}: reversal is a shunt");
            let run = &ls.runs[r];
            let at = run.shunts.first().map(|&x| x as usize).expect("run shunts");
            assert!((run.seg_len(at - 1) - e).abs() < 1e-6 && (run.seg_len(at) - e).abs() < 1e-6, "{label} run {r}: both legs E={e}");
            let (w0, w1, _) = run.window(net, at);
            assert!((w1 - w0 - e).abs() < 1e-6, "{label} run {r}: way back drawn over E={e}: {w0}..{w1}");
        }
        let ci = CycleInput::line(net, l, super::net::View::Planned).expect("CycleInput");
        let cr = ci.runs();
        let priced = net.cycle_cost(&cr, &paths).expect("cycle_cost");
        let cy = net.route_cycle(&cr).expect("route_cycle");
        assert!((cy.cost_s - priced).abs() < 1e-6, "{label}: route_cycle {} != cycle_cost {priced}", cy.cost_s);
        if one_way {
            let clean = (0..net.edge_count() as u32)
                .all(|edge| !net.edge_ok(edge) || net.edge_tracks[edge as usize] < 2 || net.piece_tracks(edge).all(|t| net.track(t).way != 3));
            assert!(clean, "{label}: no_two_way_double");
        }
    };

    // Layouts 1-4: double track 0..6000, stations PW(400), W(2100), E(3900), PE(5600), crossovers 100 m past W & E.
    for (label, two_way, facing, branch) in [
        ("one-way facing", false, true, false),
        ("one-way trailing", false, false, false),
        ("one-way facing + branch", false, true, true),
        ("two-way facing", true, true, false),
    ] {
        let mut a = api_no_auto();
        assert_eq!(a.add_route(&[free(0.0, 0.0), free(6000.0, 0.0)].concat(), &[], 2, false), 0, "{label}: {}", a.issue_text());
        for (x, name) in [(400.0, "PW"), (2100.0, "W"), (3900.0, "E"), (5600.0, "PE")] {
            let e = scenes::piece_near(&a, x, 0.0);
            assert_eq!(a.add_station(3, e, x, 0.0, 120, name.into()), 0, "{label} {name}: {}", a.issue_text());
        }
        if facing {
            draw_xo(&mut a, 1940.0, 2.0, 1830.0, -2.0);
            draw_xo(&mut a, 4060.0, -2.0, 4170.0, 2.0);
        } else {
            draw_xo(&mut a, 1830.0, 2.0, 1940.0, -2.0);
            draw_xo(&mut a, 4170.0, -2.0, 4060.0, 2.0);
        }
        let drawn = singles(&a);
        assert_eq!(drawn.len(), 2, "{label}: two drawn crossovers");
        if two_way {
            let wt = scenes::piece_near(&a, 1000.0, 0.0);
            let et = scenes::piece_near(&a, 5000.0, 0.0);
            let mut edges = vec![wt, wt, et, et];
            let mut slots = vec![0, 1, 0, 1];
            let mut ways = vec![3, 3, 3, 3];
            // Keep W..E and the crossover host pieces one-way (set_tracks_way carries past crossovers).
            for x in [1885.0, 3000.0, 4115.0] {
                let e = scenes::piece_near(&a, x, 0.0);
                edges.extend([e, e]);
                slots.extend([0, 1]);
                ways.extend([0, 0]);
            }
            assert_eq!(a.set_tracks_way(&edges, &slots, &ways), 0, "{label} two-way tails: {}", a.issue_text());
        }
        if branch {
            let eb = scenes::piece_near(&a, 4700.0, 0.0);
            assert_eq!(a.add_route(&ends([2.0, eb as f64, 4700.0, 0.0, 0.0], free(5200.0, 400.0)), &[], 1, false), 0, "{label} east branch: {}", a.issue_text());
            let wb = scenes::piece_near(&a, 1300.0, 0.0);
            assert_eq!(a.add_route(&ends([2.0, wb as f64, 1300.0, 0.0, 0.0], free(800.0, 400.0)), &[], 1, false), 0, "{label} west branch: {}", a.issue_text());
        }
        assert_eq!(a.construct_all(), 0, "{label}: {}", a.issue_text());
        let add_line = |a: &mut TrackApi| {
            let (w, es) = (node_near(a, 2100.0, 0.0), node_near(a, 3900.0, 0.0));
            let l = a.new_line_id();
            assert_eq!(a.set_line_with_trains(l, &[w, es], 4, 2, 0, 30.0, 180.0, 0, 0, "L".into()), 0, "{label}: {}", a.issue_text());
            l
        };
        let bare = a.save();
        let l = add_line(&mut a);
        check_shunts(&a, l, &drawn, if branch { 2 } else { 0 }, !two_way, label);

        if label == "one-way facing" {
            let secs = |a: &TrackApi, l: u32| {
                let net = &a.w.net;
                let input = CycleInput::line(net, l, super::net::View::Planned).unwrap();
                net.cycle_cost(&input.runs(), &[net.line_path(l).to_vec(), net.back_path(l).unwrap()]).unwrap()
            };
            let mut auto = api_rich();
            auto.set_auto_crossovers(true);
            assert!(auto.load(&bare));
            let new = add_line(&mut auto);
            let net = &auto.w.net;
            let mid = |&e: &u32| 0.5 * (net.node_x[net.edge_a[e as usize] as usize] + net.node_x[net.edge_b[e as usize] as usize]);
            let mut xs: Vec<f64> = singles(&auto).iter().map(mid).collect();
            xs.sort_by(f64::total_cmp);
            let (past_s, new_s) = (secs(&a, l), secs(&auto, new));
            let seen = format!("{label}: crossovers at {xs:.0?}, past the platforms {past_s:.1} s, before them {new_s:.1} s");
            assert!(!auto.line_broken(new) && xs.len() == 4 && xs[1] > 2160.0 && xs[2] < 3840.0, "one new crossover before each platform; {seen}");
            assert!(past_s - new_s > 2.0 * super::params::XO_TIE_S, "each saves more than a new crossover costs; {seen}");
        }
    }

    // Layout 5: one-way trailing with stop 0 turnless (on one-way single track), pinning a fresh shunt after a turnless stop 0.
    {
        let label = "one-way trailing + stop 0 turnless";
        let mut a = api_no_auto();
        assert_eq!(a.add_route(&[free(0.0, 0.0), free(5600.0, 0.0)].concat(), &[], 2, false), 0, "{label}: {}", a.issue_text());
        for (x, name) in [(300.0, "PW"), (1800.0, "E"), (5200.0, "PE")] {
            let e = scenes::piece_near(&a, x, 0.0);
            assert_eq!(a.add_station(3, e, x, 0.0, 120, name.into()), 0, "{label} {name}: {}", a.issue_text());
        }
        draw_xo(&mut a, 1530.0, 2.0, 1640.0, -2.0);
        draw_xo(&mut a, 3670.0, -2.0, 3560.0, 2.0);
        let drawn = singles(&a);
        assert_eq!(drawn.len(), 2, "{label}: two crossovers");
        let mid = scenes::piece_near(&a, 2900.0, 0.0);
        let pts = [2.0, mid as f64, 2400.0, -2.0, 0.0, 2.0, mid as f64, 3400.0, -2.0, 0.0];
        assert_eq!(a.add_route(&pts, &[2650.0, -250.0, 0.0, 0.0, 3150.0, -250.0, 0.0, 0.0], 1, false), 0, "{label} siding: {}", a.issue_text());
        let siding = singles(&a).into_iter().find(|s| !drawn.contains(s)).expect("siding single");
        assert_eq!(a.set_edge_oneway(siding, 1), 0, "{label} oneway: {}", a.issue_text());
        let (wx, wy, _) = geom::pos_at(a.w.net.edge_pieces(siding), a.w.net.edge_len[siding as usize] * 0.5);
        assert_eq!(a.add_station_as(3, siding, wx, wy, 120, "W".into(), TEMPLATE_SINGLE, 0, wx, wy - 10.0), 0, "{label} W: {}", a.issue_text());
        assert_eq!(a.construct_all(), 0, "{label}: {}", a.issue_text());
        let (w, es) = (scenes::station_named(&a, "W"), scenes::station_named(&a, "E"));
        assert!(a.w.net.turnless(w), "{label}: stop 0 W is turnless");
        let before = singles(&a).len();
        let l = a.new_line_id();
        assert_eq!(a.set_line_with_trains(l, &[w, es], 4, 2, 0, 30.0, 180.0, 0, 0, "L".into()), 0, "{label}: {}", a.issue_text());
        check_shunts(&a, l, &drawn, before - drawn.len(), true, label);
    }
}

/// T-5348 (her 12-09): a plain joint (piece boundary with no switch, station, or track end) inside `shunt_m` past a
/// crossover must not end the room a shunt needs; the shunt walks through it and reverses `shunt_m` past the switch.
/// Automatic crossovers are off: with them on, a quicker one before the platform is laid (`her_t5348_turn_past_crossover`).
#[test]
fn her_t5348_shunt_through_plain_joint() {
    use super::net::{path_edge, CycleInput};
    use super::wasm::test_util::{api_no_auto, draw_xo};

    let singles = |a: &TrackApi| -> Vec<u32> {
        let net = &a.w.net;
        (0..net.edge_count() as u32).filter(|&e| net.edge_ok(e) && net.edge_tracks[e as usize] == 1).collect()
    };

    for (label, facing, branch) in [
        ("one-way facing through plain joint", true, false),
        ("one-way trailing through plain joint + branch", false, true),
    ] {
        let mut a = api_no_auto();
        // Three contiguous double-track pieces with plain joints at x=1750 and x=4250 (80 m past crossovers at 1830/4170,
        // strictly inside shunt_m = 160 m).
        assert_eq!(a.add_route(&[free(0.0, 0.0), free(1750.0, 0.0)].concat(), &[], 2, false), 0, "{label} p1: {}", a.issue_text());
        let jw = node_near(&a, 1750.0, 0.0);
        assert_eq!(a.add_route(&ends([1.0, jw as f64, 1750.0, 0.0, 0.0], free(4250.0, 0.0)), &[], 2, false), 0, "{label} p2: {}", a.issue_text());
        let je = node_near(&a, 4250.0, 0.0);
        assert_eq!(a.add_route(&ends([1.0, je as f64, 4250.0, 0.0, 0.0], free(6000.0, 0.0)), &[], 2, false), 0, "{label} p3: {}", a.issue_text());
        for (x, name) in [(400.0, "PW"), (2100.0, "W"), (3900.0, "E"), (5600.0, "PE")] {
            let e = scenes::piece_near(&a, x, 0.0);
            assert_eq!(a.add_station(3, e, x, 0.0, 120, name.into()), 0, "{label} {name}: {}", a.issue_text());
        }
        if facing {
            draw_xo(&mut a, 1940.0, 2.0, 1830.0, -2.0);
            draw_xo(&mut a, 4060.0, -2.0, 4170.0, 2.0);
        } else {
            draw_xo(&mut a, 1830.0, 2.0, 1940.0, -2.0);
            draw_xo(&mut a, 4170.0, -2.0, 4060.0, 2.0);
        }
        let drawn = singles(&a);
        assert_eq!(drawn.len(), 2, "{label}: two drawn crossovers");
        if branch {
            let eb = scenes::piece_near(&a, 4800.0, 0.0);
            assert_eq!(a.add_route(&ends([2.0, eb as f64, 4800.0, 0.0, 0.0], free(5200.0, 400.0)), &[], 1, false), 0, "{label} east branch: {}", a.issue_text());
            let wb = scenes::piece_near(&a, 1200.0, 0.0);
            assert_eq!(a.add_route(&ends([2.0, wb as f64, 1200.0, 0.0, 0.0], free(800.0, 400.0)), &[], 1, false), 0, "{label} west branch: {}", a.issue_text());
        }
        assert_eq!(a.construct_all(), 0, "{label}: {}", a.issue_text());
        // Verify both plain joints survived and sit ~80 m past the crossovers (< shunt_m = 160 m).
        assert!(a.w.net.plain_joint_other(jw, scenes::piece_near(&a, 1790.0, 0.0)).is_some(), "{label}: west plain joint live");
        assert!(a.w.net.plain_joint_other(je, scenes::piece_near(&a, 4210.0, 0.0)).is_some(), "{label}: east plain joint live");
        let before = singles(&a).len();
        let (w, es) = (node_near(&a, 2100.0, 0.0), node_near(&a, 3900.0, 0.0));
        let l = a.new_line_id();
        assert_eq!(a.set_line_with_trains(l, &[w, es], 4, 2, 0, 30.0, 180.0, 0, 0, "L".into()), 0, "{label}: {}", a.issue_text());
        let net = &a.w.net;
        assert!(!a.line_broken(l), "{label}: line runs");
        assert_eq!(net.line_breaks(l), vec![], "{label}: all invariants hold");
        assert_eq!(singles(&a).len(), before, "{label}: no new crossover laid");
        let back = net.line_back[l as usize].as_ref().expect("return run");
        let paths = [net.line_path(l).to_vec(), back.path.clone()];
        let used: Vec<u32> = paths.iter().flatten().map(|&p| path_edge(p)).collect();
        for &s in &drawn {
            assert!(used.contains(&s), "{label}: drawn crossover {s} used");
        }
        let e = net.shunt_m(&net.line_run_stops(l));
        let ls = a.w.svc.lines[l as usize].clone();
        for r in 0..2 {
            let revs = net.path_reversals(&paths[r]);
            assert_eq!(revs.len(), 1, "{label} run {r}: one reversal");
            let k = revs[0];
            assert_eq!(net.shunt_span(&paths[r], k), Some(2), "{label} run {r}: shunt spans 2 pieces across plain joint");
            let run = &ls.runs[r];
            let at = run.shunts.first().map(|&x| x as usize).expect("run shunts");
            let in_len = run.seg_len(at - 2) + run.seg_len(at - 1);
            let out_len = run.seg_len(at) + run.seg_len(at + 1);
            assert!((in_len - e).abs() < 1e-3 && (out_len - e).abs() < 1e-3, "{label} run {r}: total shunt legs = E ({e}), got {in_len}/{out_len}");
            let rem = net.shunt_len_at(e, &paths[r], k).unwrap();
            let (w0, w1, _) = run.window(net, at);
            assert!((w1 - w0 - rem).abs() < 1e-6, "{label} run {r}: reversal leg drawn over rem={rem}: {w0}..{w1}");
        }
        let ci = CycleInput::line(net, l, super::net::View::Planned).expect("CycleInput");
        let cr = ci.runs();
        let priced = net.cycle_cost(&cr, &paths).expect("cycle_cost");
        let cy = net.route_cycle(&cr).expect("route_cycle");
        assert!((cy.cost_s - priced).abs() < 1e-6, "{label}: route_cycle {} != cycle_cost {priced}", cy.cost_s);
    }
}

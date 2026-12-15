//! T-6124 (R73): a train running against its track's way goes at most `WRONG_WAY_V` (40 km/h) once it is more than
//! `THROAT_MAX_M` (450 m) from where it turns back; the router prices the exact seconds that cap adds (`StubW::slow_s`),
//! replacing both `wrong_s` and the 400 m reuse cap (D6).

use crate::track::wasm::test_util::lay_piece;
use super::stubturn_tests::{api, continuous, cycle, double, draw_xo, edge_at, node_near, propose, station, wrong_way};
use super::*;
use crate::track::net::{path_edge, CycleRuns, Network, TurnCosts};
use crate::track::params::{WRONG_WAY_V, XO_TIE_S};
use crate::track::profile;

/// The wrong-way slowdown of the stub turns reversing at `r`, s: the largest.
fn slow_at(net: &Network, r: u32) -> Option<f64> {
    net.stub_moves().iter().filter_map(|&(p, q)| net.stub_w(p, q)).filter(|w| w.r == r).map(|w| w.slow_s).max_by(f64::total_cmp)
}

fn singles(a: &TrackApi) -> usize {
    let n = &a.w.net;
    (0..n.edge_count() as u32).filter(|&e| n.edge_ok(e) && n.is_crossover_single(e)).count()
}

/// W at 400 with its arrival crossover, E at 3000 on a one-way double, and E's arrival crossover drawn `d` m behind E
/// (its X on the eastbound track at 3000 - `d`), and that crossover's single.
fn behind_e(d: f64) -> (TrackApi, u32, u32, u32) {
    let mut a = double(4000.0, false);
    let (w, es) = (station(&mut a, 400.0, "W"), station(&mut a, 3000.0, "E"));
    draw_xo(&mut a, 550.0, 2.0, 700.0, -2.0);
    let xo = draw_xo(&mut a, 3000.0 - d, -2.0, 2850.0 - d, 2.0);
    (a, w, es, xo)
}

/// R73: free inside `THROAT_MAX_M` (450 m), then capped at 40 km/h (0.0675 s/m extra on 160 km/h track); with
/// candidates the drawn crossover is used up to ~750 m and a candidate at E is laid at 800 m and up.
#[test]
fn t6124_wrong_way_cost_scales_past_throat() {
    for (d, cost, drawn) in [(300.0, 0.0, true), (450.0, 0.0, true), (650.0, 13.5, true), (800.0, 23.6, false), (1200.0, 50.6, false), (1800.0, 91.1, false)] {
        let (a, w, es, _) = behind_e(d);
        let slow = slow_at(&a.w.net, es).expect("a stub turn at E");
        assert!((slow - cost).abs() < 0.5, "{d}: slow_s {slow} against {cost}");
        let cy = propose(&a, &[w, es]).expect("a cycle");
        assert_eq!(cy.laid.is_empty(), drawn, "{d}: {cy:?}");
        assert!(continuous(&a.w.net, &cy.cycle, &cy.laid), "{d}");
    }
}

/// A drawn S held to 40 km/h is about 10 s slower than a candidate's, so it is honoured only while `slow_s` stays under
/// the other 10 s of the 20 s tie: W 550 m (~6.8 s) yes, W 800 m (~23.6 s) no.
#[test]
fn t5424_slow_drawn_xo() {
    for (d, drawn) in [(550.0, true), (800.0, false)] {
        let (mut a, w, es, xo) = behind_e(d);
        assert_eq!(a.set_edges_limit(&[xo], 40), 0, "{}", a.issues());
        let off = cycle(&a, &[w, es]).expect("a cycle");
        assert!(off.runs.iter().flatten().any(|&p| path_edge(p) == xo), "{d}: existing track turns E on the drawn crossover");
        let cy = propose(&a, &[w, es]).expect("a cycle");
        assert_eq!(cy.laid.is_empty(), drawn, "{d}: {cy:?}");
        assert!(continuous(&a.w.net, &cy.cycle, &cy.laid), "{d}");
    }
}

/// `slow_s` scales with the track's speed: on 75 km/h tram track 800 m behind E adds ~14.7 s (< 20 s tie), so the drawn
/// crossover still beats a candidate.
#[test]
fn t5424_drawn_xo_honoured_on_tram() {
    let mut a = api();
    a.set_route_kind(3);
    let free = |x: f64| [0.0, 0.0, x, 0.0, 0.0];
    assert_eq!(a.add_route(&[free(0.0), free(4000.0)].concat(), &[], 2, false), 0, "{}", a.issues());
    let stop = |a: &mut TrackApi, x: f64, name: &str| {
        let e = edge_at(a, x);
        assert_eq!(a.add_station(3, e, x, 0.0, 40, name.into()), 0, "{}", a.issues());
        node_near(a, x)
    };
    let (w, es) = (stop(&mut a, 400.0, "W"), stop(&mut a, 3000.0, "E"));
    draw_xo(&mut a, 550.0, 2.0, 700.0, -2.0);
    draw_xo(&mut a, 2200.0, -2.0, 2050.0, 2.0);
    let slow = slow_at(&a.w.net, es).expect("a stub turn at E");
    assert!((slow - 14.7).abs() < 0.5, "tram 800 m slow_s {slow}");
    let back = [es, w];
    let c = CycleRuns { legacy: &[], runs: [&[w, es], &back], vias: [&[], &[]], one_way: false, tram: true, line: None, turn_s: TurnCosts { terminus_s: 180.0, dwell_s: 30.0 }, exact: [&[], &[]], lap: Default::default(), no_partway: false };
    let cy = a.w.net.propose_cycle(&c, &mut Default::default()).expect("a cycle");
    assert!(cy.laid.is_empty() && continuous(&a.w.net, &cy.cycle, &cy.laid), "{cy:?}");
}

/// Only W's one-way pieces farther than 450 m from E are slow: W runs 1,000 m from its crossover to E with a 700 m
/// two-way piece in the middle, so only the 150 m one-way piece at the X end is slow (~10.1 s); the 700 m two-way
/// piece and the 150 m near E are free.
#[test]
fn t5424_two_way_piece_free() {
    let (mut a, _, es, _) = behind_e(1000.0);
    for (x0, x1) in [(2100.0, 2150.0), (2850.0, 2900.0)] {
        let tmp = draw_xo(&mut a, x0, 2.0, x1, -2.0);
        assert_eq!(a.delete_edge(tmp), 0, "{}", a.issues());
    }
    let mid = edge_at(&a, 2500.0);
    let mut d = a.w.net.edge_data(mid).unwrap();
    for s in 0..2 {
        d.tracks.set_slot_way(s, 3, true);
    }
    a.w.apply(lay_piece(&a.w.net, mid, d)).unwrap();
    let slow = slow_at(&a.w.net, es).expect("a stub turn at E");
    assert!((slow - 10.125).abs() < 1.0, "only the 150 m one-way stretch past 450 m is slow: {slow}");
}

/// T-4863 test 1's layout on existing track: E turns on the crossover drawn on its tail, never back down the line to
/// W's crossover about 1.8 km away, and no wrong-way stretch it runs is longer than the throat.
#[test]
fn t5424_no_distant_wrong_way_with_tail() {
    let mut a = double(3400.0, false);
    let (w, es) = (station(&mut a, 800.0, "W"), station(&mut a, 3000.0, "E"));
    draw_xo(&mut a, 1000.0, 2.0, 1150.0, -2.0);
    let far = draw_xo(&mut a, 3200.0, -2.0, 3350.0, 2.0);
    let cy = cycle(&a, &[w, es]).expect("a cycle");
    let net = &a.w.net;
    assert!(cy.runs.iter().flatten().any(|&p| path_edge(p) == far), "E turns on its tail's crossover: {cy:?}");
    let all: Vec<_> = cy.runs.iter().flatten().copied().collect();
    let mut run = 0.0f64;
    for &p in &all {
        run = if wrong_way(net, p) { run + net.entry_len(p) } else { 0.0 };
        assert!(run <= crate::track::throat::THROAT_MAX_M, "{run} m wrong-way: {cy:?}");
    }
}

/// T-6124: with the 400 m reuse cap (D6) gone, a game-laid crossover is shared only while running to it at 40 km/h past
/// 450 m costs less than `XO_TIE_S` (20 s): ~600 m W shares one, ~1,100 m lays one at each end, and a hand-drawn one
/// between them serves both.
#[test]
fn t6124_shared_crossover_only_while_quicker() {
    for (b_x, drawn, want_singles) in [(1450.0, false, 1), (1950.0, false, 2), (1600.0, true, 1)] {
        let mut a = double(2800.0, false);
        let (sa, sb) = (station(&mut a, 700.0, "A"), station(&mut a, b_x, "B"));
        if drawn {
            draw_xo(&mut a, 1450.0, -2.0, 1300.0, 2.0);
        }
        a.set_auto_crossovers(true);
        let l = a.new_line_id();
        assert_eq!(a.set_line_with_trains(l, &[sa, sb], 4, 2, 0, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
        assert!(!a.line_broken(l), "b_x {b_x} drawn {drawn}");
        assert_eq!(singles(&a), want_singles, "b_x {b_x} drawn {drawn}");
        if want_singles == 1 {
            let shared = slow_at(&a.w.net, sa).unwrap_or(0.0).max(slow_at(&a.w.net, sb).unwrap_or(0.0));
            assert!(shared > 0.0 && shared < XO_TIE_S, "b_x {b_x} drawn {drawn}: shared slow_s {shared}");
        } else {
            // Confirm that without B's own crossover, turning B at A's crossover would cost more than XO_TIE_S.
            let mut probe = double(2800.0, false);
            let (_, pb) = (station(&mut probe, 700.0, "A"), station(&mut probe, b_x, "B"));
            draw_xo(&mut probe, 800.0, 2.0, 860.0, -2.0);
            let slow = slow_at(&probe.w.net, pb).expect("B stub turn to A's crossover");
            assert!(slow > XO_TIE_S, "b_x {b_x}: unshared slow_s {slow} <= {XO_TIE_S}");
        }
    }
}

/// R73: a built line turning via a crossover 1,200 m behind its terminus runs above 40 km/h inside the first 450 m
/// from E and tops out at `WRONG_WAY_V` (40 km/h) past 450 m.
#[test]
fn t6124_train_runs_wrong_way_at_40_past_450() {
    let (mut a, w, es, _) = behind_e(1200.0);
    crate::track::wasm::test_util::auto_off(&mut a);
    a.set_cash(1e9);
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &[w, es], 4, 2, 0, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
    assert_eq!(a.construct_line(l), 0, "{}", a.issues());
    assert_eq!(singles(&a), 2, "no auto-crossover laid; line uses the drawn crossover 1,200 m behind E");
    let run = &a.w.svc.lines[l as usize].runs[1];
    let near_v = profile::v_max(&run.free.phases, 0.0, 450.0);
    let far_v = profile::v_max(&run.free.phases, 450.0, 1200.0);
    assert!(near_v > WRONG_WAY_V + 5.0, "inside 450 m should run above 40 km/h: {near_v} m/s");
    assert!(far_v <= WRONG_WAY_V + 1e-6, "past 450 m should cap at 40 km/h: {far_v} m/s (cap {WRONG_WAY_V})");
    assert!(far_v >= WRONG_WAY_V - 1.0, "past 450 m should reach 40 km/h: {far_v} m/s");
}

/// R73: a shunt crossing a plain joint shares the first pieces of a >450 m stub turn, but reverses within `shunt_m`
/// (<= 440 m), so none of its shunt legs (`k - m .. k + m`) are capped to `WRONG_WAY_V` (40 km/h).
#[test]
fn t6124_shunt_through_plain_joint_not_capped() {
    use crate::track::wasm::test_util::{free, scenes};
    let mut a = api();
    a.set_auto_crossovers(true);
    a.set_cash(1e9);
    let ends = |p: [f64; 5], q: [f64; 5]| [p, q].concat();
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(1750.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    let jw = node_near(&a, 1750.0);
    assert_eq!(a.add_route(&ends([1.0, jw as f64, 1750.0, 0.0, 0.0], free(4250.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    let je = node_near(&a, 4250.0);
    assert_eq!(a.add_route(&ends([1.0, je as f64, 4250.0, 0.0, 0.0], free(6000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    for (x, name) in [(400.0, "PW"), (2100.0, "W"), (3900.0, "E"), (5600.0, "PE")] {
        let e = scenes::piece_near(&a, x, 0.0);
        assert_eq!(a.add_station(3, e, x, 0.0, 120, name.into()), 0, "{name}: {}", a.issues());
    }
    // Facing crossovers at 1830 and 4170 (80 m from plain joints at 1750/4250, 1,430 m from PW/PE > 450 m).
    draw_xo(&mut a, 1940.0, 2.0, 1830.0, -2.0);
    draw_xo(&mut a, 4060.0, -2.0, 4170.0, 2.0);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let (w, es) = (node_near(&a, 2100.0), node_near(&a, 3900.0));
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &[w, es], 4, 2, 0, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
    let net = &a.w.net;
    let back = net.line_back[l as usize].as_ref().expect("return run");
    let paths = [net.line_path(l).to_vec(), back.path.clone()];
    let ls = &a.w.svc.lines[l as usize];
    for r in 0..2 {
        let k = net.path_reversals(&paths[r])[0];
        assert_eq!(net.shunt_span(&paths[r], k), Some(2), "run {r}: shunt spans 2 pieces");
        // Confirm the first piece of the shunt really is a >450 m stub turn's slow leg.
        assert!(net.wrong_slow(paths[r][k - 2]).is_some(), "run {r}: first shunt leg has a stub slow window");
        let run = &ls.runs[r];
        let lim_at = |s: f64| run.limits.iter().rfind(|l| l[0] <= s).map_or(0.0, |l| l[1]);
        for idx in k - 2..k + 2 {
            let mid = run.seg_off[idx] + run.seg_len(idx) / 2.0;
            let v = lim_at(mid);
            assert!(v > WRONG_WAY_V + 1.0, "run {r} seg {idx}: shunt leg capped to {v} m/s at {mid}");
        }
    }
}

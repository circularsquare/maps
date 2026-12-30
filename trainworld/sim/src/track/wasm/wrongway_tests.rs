use super::stubturn_tests::{api, continuous, double, draw_xo, node_near, propose, station};
use super::TrackApi;
use crate::track::net::Network;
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
pub(crate) fn behind_e(d: f64) -> (TrackApi, u32, u32, u32) {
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
        assert_eq!(a.set_line_with_trains(l, &[sa, sb], 4, 2, 0, 0, 0, "L".into()), 0, "{}", a.issues());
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
    assert_eq!(a.set_line_with_trains(l, &[w, es], 4, 2, 0, 0, 0, "L".into()), 0, "{}", a.issues());
    assert_eq!(a.construct_line(l), 0, "{}", a.issues());
    assert_eq!(singles(&a), 2, "no auto-crossover laid; line uses the drawn crossover 1,200 m behind E");
    let cap = &a.w.svc.cap;
    let r = cap.res.iter().position(|r| r.kind == crate::track::capacity::ResKind::SingleTrack).expect("two-way stub");
    assert_eq!(cap.display_kind(&a.w.net, r), 17);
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
    use crate::track::wasm::test_util::{auto_off, free, scenes};
    let mut a = api();
    auto_off(&mut a);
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
    assert_eq!(a.set_line_with_trains(l, &[w, es], 4, 2, 0, 0, 0, "L".into()), 0, "{}", a.issues());
    let net = &a.w.net;
    let back = net.line_back[l as usize].as_ref().expect("return run");
    let paths = [net.line_path(l).to_vec(), back.path.clone()];
    let ls = &a.w.svc.lines[l as usize];
    for r in 0..2 {
        let k = net.path_reversals(&paths[r])[0];
        let stops = net.line_run_stops(l);
        assert!(matches!(net.reversal(net.shunt_m(&stops), &stops[r], &paths[r], k), crate::track::shunt::Reversal::Shunt { span: 2, .. }),
            "run {r}: shunt spans 2 pieces");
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

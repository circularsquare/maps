//! T-5424 (notes/T-5424-T-5426.md section 2.6): a stub turn's wrong-way running past the terminal throat costs
//! `stubturn::wrong_s`, in place of the 450 m cap; a crossover laid in the same plan turns another station's trains
//! only within `NEW_XO_REUSE_MAX_M` (Anita's Option 2).

use super::stubturn_tests::{api, continuous, cycle, double, draw_xo, edge_at, node_near, propose, station, wrong_way};
use super::*;
use crate::track::net::{path_edge, CycleRuns, Network, TurnCosts};
use crate::track::stubturn::wrong_s;

/// The wrong-way length of the stub turns reversing at `r`, m: the longest.
fn w_len_at(net: &Network, r: u32) -> Option<f64> {
    net.stub_moves().iter().filter_map(|&(p, q)| net.stub_w(p, q)).filter(|w| w.r == r).map(|w| w.len).max_by(f64::total_cmp)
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

/// Section 2.2: free inside `THROAT_MAX_M`, then one `XO_TIE_S` per further 450 m; with candidates the drawn crossover
/// is used up to about 900 m (section 2.4) and a candidate at E is laid past it.
#[test]
fn t5424_wrong_way_cost_scales_past_throat() {
    for (d, cost, drawn) in [(300.0, 0.0, true), (450.0, 0.0, true), (800.0, 15.6, true), (1200.0, 33.3, false), (1800.0, 60.0, false)] {
        let (a, w, es, _) = behind_e(d);
        let len = w_len_at(&a.w.net, es).expect("a stub turn at E");
        assert!((wrong_s(len) - cost).abs() < 0.5, "{d}: W {len} m, wrong_s {}", wrong_s(len));
        let cy = propose(&a, &[w, es]).expect("a cycle");
        assert_eq!(cy.laid.is_empty(), drawn, "{d}: {cy:?}");
        assert!(continuous(&a.w.net, &cy.cycle, &cy.laid), "{d}");
    }
}

/// Section 2.4: a drawn S held to 40 km/h is about 10 s slower than a candidate's, so it is honoured only while
/// `wrong_s` stays under the other 10 s of the 20 s tie: W 600 m (6.7 s) yes, W 800 m (15.6 s) no.
#[test]
fn t5424_slow_drawn_xo() {
    for (d, drawn) in [(600.0, true), (800.0, false)] {
        let (mut a, w, es, xo) = behind_e(d);
        assert_eq!(a.set_edges_limit(&[xo], 40), 0, "{}", a.issues());
        let off = cycle(&a, &[w, es]).expect("a cycle");
        assert!(off.runs.iter().flatten().any(|&p| path_edge(p) == xo), "{d}: existing track turns E on the drawn crossover");
        let cy = propose(&a, &[w, es]).expect("a cycle");
        assert_eq!(cy.laid.is_empty(), drawn, "{d}: {cy:?}");
        assert!(continuous(&a.w.net, &cy.cycle, &cy.laid), "{d}");
    }
}

/// `wrong_s` does not scale with speed: on tram track the drawn crossover 800 m behind E still beats a candidate.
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
    let back = [es, w];
    let c = CycleRuns { runs: [&[w, es], &back], vias: [&[], &[]], one_way: false, tram: true, line: None, turn_s: TurnCosts { terminus_s: 180.0, dwell_s: 30.0 }, exact: [&[], &[]], fresh: &[], lap: Default::default(), no_partway: false };
    let cy = a.w.net.propose_cycle(&c, &mut Default::default()).expect("a cycle");
    assert!(cy.laid.is_empty() && continuous(&a.w.net, &cy.cycle, &cy.laid), "{cy:?}");
}

/// Finding 5424-4: only W's one-way pieces are wrong-way legs. W runs 1,000 m from its crossover to E, 700 m of it on
/// a two-way piece: 300 m one-way, inside the throat, so it costs nothing.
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
    a.w.apply(crate::track::world::Op::Edge { id: mid, data: Some(d) }).unwrap();
    let len = w_len_at(&a.w.net, es).expect("a stub turn at E");
    assert!((len - 300.0).abs() < 5.0 && wrong_s(len) == 0.0, "W's one-way legs {len} m");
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

/// Option 2: stations 900 m apart with auto crossovers each lay their own turnback (the one laid for the other is
/// over `NEW_XO_REUSE_MAX_M` away), while one crossover drawn by hand between them, 600 m from A, serves both.
#[test]
fn t5424_new_crossover_not_shared_past_reuse_max() {
    for drawn in [false, true] {
        let mut a = double(2400.0, false);
        let (sa, sb) = (station(&mut a, 700.0, "A"), station(&mut a, 1600.0, "B"));
        if drawn {
            draw_xo(&mut a, 1450.0, -2.0, 1300.0, 2.0);
        }
        a.set_auto_crossovers(true);
        let l = a.new_line_id();
        assert_eq!(a.set_line_with_trains(l, &[sa, sb], 4, 2, 0, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
        assert!(!a.line_broken(l), "drawn {drawn}");
        assert_eq!(singles(&a), if drawn { 1 } else { 2 }, "drawn {drawn}");
    }
}

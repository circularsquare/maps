//! T-5813: each edit on the real NYC save runs each whole-world scan a fixed number of times, however many stops,
//! pairs or lines it has: the regression T-5669 brought (a scan inside a loop over stops) fails here in seconds,
//! naming the scan, where edit_bench takes half an hour. The three click/waypoint phases (`waypoint`, `stop hover`,
//! `stop click`) scale with the line's stops by Anita's 2026-12-11 answer (D4, R53: every slot/hop priced).

use super::mend::mend_tests::load_real;
use super::TrackApi;
use crate::track::scans::{take, Scan, ALL};

#[test]
#[ignore = "requires the Belgrade save"]
fn belgrade_stop_probe() {
    use crate::track::net::{with_bound, Bound, Network};
    use super::route_search::{close_offer, turn_offers, unturn_at};

    fn measure<T>(name: &str, f: impl FnOnce() -> T) -> (T, f64) {
        take();
        Network::take_search_counts();
        let start = std::time::Instant::now();
        let result = f();
        let ms = start.elapsed().as_secs_f64() * 1000.0;
        let routes = take()[Scan::RouteCycle as usize];
        let (settled, capped, proposals) = Network::take_search_counts();
        eprintln!("{name} {ms:.2} ms routes={routes} settled={settled} capped={capped} proposals={proposals}");
        (result, ms)
    }

    let path = std::env::var("TW_PROBE_SAVE").or_else(|_| std::env::var("T6179_SAVE")).expect("TW_PROBE_SAVE or agent_cargo --save");
    let load = || {
        let mut a = load_real(&path).expect("Belgrade");
        a.set_cash(1e9);
        a
    };
    let a = load();
    let l = a.rail_lines().find(|&l| a.line_stops(l).len() == 58).expect("58-stop line");
    let net = &a.w.net;
    measure("turn", || turn_offers(net, l));
    measure("unturn", || unturn_at(net, l));
    measure("close", || close_offer(net, l));
    for s in [1796, 1543, 1790, 1789, 1563] {
        let run = |mode| with_bound(mode, || {
            let mut a = load();
            assert!(a.line_stops(l).contains(&s));
            assert_eq!(a.toggle_stop(l, s), 0, "{}", a.issue_text());
            eprintln!("{s} {mode:?}");
            let (hover, _) = measure("hover", || a.click_path(l, s));
            let (code, ms) = measure("add", || a.toggle_stop(l, s));
            assert_eq!(code, 0, "{}", a.issue_text());
            assert!(a.line_stops(l).contains(&s));
            let runs = a.w.net.line_runs(l).clone();
            assert_eq!(a.undo(), 0);
            let (code, _) = measure("add without hover", || a.toggle_stop(l, s));
            assert_eq!(code, 0, "{}", a.issue_text());
            assert_eq!(&runs, a.w.net.line_runs(l));
            ((hover, runs), ms)
        });
        let (off, baseline) = run(Bound::Off);
        let (on, bounded) = run(Bound::On);
        assert_eq!(off, on, "station {s}");
        eprintln!("{s} same pick, add {:.2}x", baseline / bounded);
    }
}

#[test]
#[ignore = "requires boblovespi's save"]
fn t6454_click_split_probe() {
    use crate::track::gap_pass;
    use crate::track::net::{with_bound, Bound};
    use crate::track::scans::{take_steps, Step};
    use crate::track::world::Op;
    use std::sync::atomic::Ordering;

    struct GapCheckGuard(bool);
    impl Drop for GapCheckGuard {
        fn drop(&mut self) {
            gap_pass::CHECK.store(self.0, Ordering::Relaxed);
        }
    }
    let _gap_check = GapCheckGuard(gap_pass::CHECK.swap(false, Ordering::Relaxed));

    fn median3(mut xs: [f64; 3]) -> f64 {
        xs.sort_by(f64::total_cmp);
        xs[1]
    }

    fn median3_u64(mut xs: [u64; 3]) -> u64 {
        xs.sort_unstable();
        xs[1]
    }

    fn time_ms<T>(f: impl FnOnce() -> T) -> (T, f64) {
        let t = std::time::Instant::now();
        let r = f();
        (r, t.elapsed().as_secs_f64() * 1000.0)
    }

    fn print_steps(title: &str, row_ms: f64, runs: &[Vec<Step>; 3]) {
        let mut names: Vec<&'static str> = vec![];
        for r in runs {
            for s in r {
                if !names.contains(&s.name) {
                    names.push(s.name);
                }
            }
        }
        let stats = |name: &'static str| -> (f64, u64, u64) {
            let mut ms = [0.0; 3];
            let mut calls = [0u64; 3];
            let mut count = [0u64; 3];
            for (i, r) in runs.iter().enumerate() {
                if let Some(s) = r.iter().find(|s| s.name == name) {
                    ms[i] = s.ms;
                    calls[i] = s.calls;
                    count[i] = s.count;
                }
            }
            (median3(ms), median3_u64(calls), median3_u64(count))
        };
        let pct = |x: f64| if row_ms > 0.0 { 100.0 * x / row_ms } else { 0.0 };
        eprintln!("  -- {title} steps (row med {row_ms:.2} ms) --");
        let mut tw_sum = 0.0;
        for &name in names.iter().filter(|n| n.starts_with("tw.")) {
            let (ms, calls, count) = stats(name);
            tw_sum += ms;
            if count > 0 {
                eprintln!("    {name:<22} {ms:8.2} ms ({:5.1}%) calls={calls} count={count}", pct(ms));
            } else {
                eprintln!("    {name:<22} {ms:8.2} ms ({:5.1}%) calls={calls}", pct(ms));
            }
        }
        let (ce_ms, ce_calls, _) = stats("commit_edit");
        let edits_ms = row_ms - ce_ms;
        let unnamed_ms = row_ms - tw_sum;
        eprintln!("    {:<22} {tw_sum:8.2} ms ({:5.1}%)", "tw.* sum", pct(tw_sum));
        eprintln!("    {:<22} {ce_ms:8.2} ms ({:5.1}%) calls={ce_calls}", "commit_edit (whole)", pct(ce_ms));
        eprintln!("    {:<22} {edits_ms:8.2} ms ({:5.1}%)", "edits.rs (row-commit)", pct(edits_ms));
        eprintln!("    {:<22} {unnamed_ms:8.2} ms ({:5.1}%)", "unnamed (row-tw.sum)", pct(unnamed_ms));
        eprintln!("    of which:");
        for &name in names.iter().filter(|n| !n.starts_with("tw.") && **n != "commit_edit") {
            let (ms, calls, count) = stats(name);
            if calls == 0 {
                eprintln!("      {name:<20} count={count}");
            } else if count > 0 {
                eprintln!("      {name:<20} {ms:8.2} ms ({:5.1}%) calls={calls} count={count}", pct(ms));
            } else {
                eprintln!("      {name:<20} {ms:8.2} ms ({:5.1}%) calls={calls}", pct(ms));
            }
        }
    }

    fn probe_click(label: &str, path: &str, l: u32, s: u32, want_present: bool) {
        let load = || {
            let mut a = load_real(path).expect(label);
            a.allow_invariant_breaks();
            a.set_cash(1e9);
            a.w.gap_on = true;
            a.w.retime();
            a
        };
        let prep = || {
            let mut a = load();
            if a.line_stops(l).contains(&s) != want_present {
                assert_eq!(a.toggle_stop(l, s), 0, "{label} prep: {}", a.issue_text());
                a.settle_owed();
            }
            a
        };

        let mut whole_ms = [0.0; 3];
        let mut whole_routes = [0u32; 3];
        let mut whole_searches = [None; 3];
        let mut whole_steps: [Vec<Step>; 3] = Default::default();
        let mut edges_same = true;
        let mut edges_diff = (0usize, 0usize);
        let mut after_data = None;
        for i in 0..3 {
            let mut a = prep();
            a.set_answer_first(false);
            let e0 = a.w.net.edge_count();
            take();
            take_steps();
            let (code, ms) = time_ms(|| a.toggle_stop(l, s));
            assert_eq!(code, 0, "{label} whole[{i}]: {}", a.issue_text());
            whole_ms[i] = ms;
            whole_routes[i] = take()[Scan::RouteCycle as usize];
            whole_steps[i] = take_steps();
            whole_searches[i] = a.w.order_table.as_ref().map(|t| t.searches);
            let e1 = a.w.net.edge_count();
            if e1 != e0 {
                edges_same = false;
                edges_diff = (e0, e1);
            }
            if after_data.is_none() {
                after_data = a.w.net.line_data(l);
            }
        }

        let mut answered_ms = [0.0; 3];
        let mut follow_ms = [0.0; 3];
        let mut follow_steps: [Vec<Step>; 3] = Default::default();
        for i in 0..3 {
            let mut a = prep();
            let (code, ms) = time_ms(|| a.toggle_stop(l, s));
            assert_eq!(code, 0, "{label} answered[{i}]: {}", a.issue_text());
            assert!(a.owes(), "{label} answered[{i}] must owe services");
            answered_ms[i] = ms;
            take_steps();
            let (settled, fms) = time_ms(|| a.settle_owed());
            assert!(settled, "{label} answered[{i}] follow-up must settle");
            follow_ms[i] = fms;
            follow_steps[i] = take_steps();
        }

        let mut no_order_ms = [0.0; 3];
        for i in 0..3 {
            let mut a = prep();
            a.set_answer_first(false);
            let (code, ms) = time_ms(|| super::order_table::with_order(false, || a.toggle_stop(l, s)));
            assert_eq!(code, 0, "{label} no_order[{i}]: {}", a.issue_text());
            no_order_ms[i] = ms;
        }

        let mut routing_ms = [0.0; 3];
        for i in 0..3 {
            let mut a = prep();
            let (out, ms) = time_ms(|| a.dry(false, |a| a.toggle_stop(l, s)));
            assert_eq!(out.value, 0, "{label} routing[{i}]: {:?}", out.issues);
            routing_ms[i] = ms;
        }

        let mut train_steps: [Vec<Step>; 3] = Default::default();
        let train_ms = if edges_same {
            let after = after_data.expect("line_data after whole");
            let mut ts = [0.0; 3];
            let mut ok = true;
            for i in 0..3 {
                let mut a = prep();
                take_steps();
                let (code, ms) = time_ms(|| a.run(Op::Line { id: l, data: Some(after.clone()) }));
                if code != 0 {
                    eprintln!("{label}: Op::Line alone refused ({}), skipping train work row (click changed track/conns)", a.issue_text());
                    ok = false;
                    break;
                }
                ts[i] = ms;
                train_steps[i] = take_steps();
            }
            ok.then_some(ts)
        } else {
            eprintln!("{label}: click changed edge_count {} -> {}, skipping train work row", edges_diff.0, edges_diff.1);
            None
        };

        let w = median3(whole_ms);
        let ans = median3(answered_ms);
        let follow = median3(follow_ms);
        let no = median3(no_order_ms);
        let reorder = w - no;
        let routing = median3(routing_ms);
        let pct = |x: f64| if w > 0.0 { 100.0 * x / w } else { 0.0 };

        eprintln!("=== {label} (line {l}, station {s}) ===");
        eprintln!("  whole        : {whole_ms:?} -> med {w:.2} ms (100.0%) routes={whole_routes:?} searches={whole_searches:?}");
        eprintln!("  answered     : {answered_ms:?} -> med {ans:.2} ms ({:.1}%)", pct(ans));
        eprintln!("  follow-up    : {follow_ms:?} -> med {follow:.2} ms ({:.1}%)", pct(follow));
        eprintln!("  without_order: {no_order_ms:?} -> med {no:.2} ms");
        eprintln!("  re-order     : med {reorder:.2} ms ({:.1}%)", pct(reorder));
        eprintln!("  routing (dry): {routing_ms:?} -> med {routing:.2} ms ({:.1}%)", pct(routing));
        if let Some(ts) = train_ms {
            let train = median3(ts);
            let rest = w - reorder - routing - train;
            eprintln!("  train work   : {ts:?} -> med {train:.2} ms ({:.1}%)", pct(train));
            eprintln!("  rest         : med {rest:.2} ms ({:.1}%)", pct(rest));
            print_steps("train work", train, &train_steps);
        }
        print_steps("whole", w, &whole_steps);
        print_steps("follow-up", follow, &follow_steps);
    }

    with_bound(Bound::On, || {
        let bob_path = std::env::var("TW_PROBE_SAVE")
            .or_else(|_| std::env::var("T6179_SAVE"))
            .expect("TW_PROBE_SAVE or agent_cargo --save");
        let (bob_l, bob_s) = {
            let mut a = load_real(&bob_path).expect("boblovespi");
            a.allow_invariant_breaks();
            let l = a.rail_lines().max_by_key(|&l| (a.line_stops(l).len(), std::cmp::Reverse(l))).unwrap();
            let stops = a.line_stops(l);
            assert_eq!(stops.len(), 41, "boblovespi save changed: expected 41 stops on line {l}, got {}", stops.len());
            let s = stops[stops.len() / 2];
            eprintln!("boblovespi: line {l} ({} stops), middle station {s}", stops.len());
            (l, s)
        };
        probe_click("boblovespi remove", &bob_path, bob_l, bob_s, true);
        probe_click("boblovespi add", &bob_path, bob_l, bob_s, false);

        let nyc_path = concat!(env!("CARGO_MANIFEST_DIR"), "/../T-007-real-nyc.save");
        eprintln!("nyc: line 1, station 38");
        probe_click("nyc remove", nyc_path, 1, 38, true);
        probe_click("nyc add", nyc_path, 1, 38, false);
    });
}

/// Each phase's most runs of each scan, in `ALL`'s order, each max(2n, n + 10) of the count n a passing run gave
/// (2026-12-08: order 1 5 10 2 12, undo 0 3 1 2 0, drop end stop 1 5 6 2 7, service build 1 0 0 0 0;
/// 2026-12-10: markers 0 0 0 0 0;
/// 2026-12-11, T-6123 every slot/hop priced: waypoint 0 6 0 4 52, stop hover 0 0 6 0 56, stop click 0 6 6 4 58,
/// 2026-12-13: stop click after hover 0 6 6 4 7). A change
/// that makes a figure fail on purpose resets it by the same rule, and its landing report gives the scan, the old and
/// new count, and why the extra scans are real work and not a loop; a count that drops needs no change.
const BUDGET: [(&str, [u32; ALL.len()]); 10] = [
    ("table", [10; ALL.len()]),
    ("order", [11, 15, 20, 12, 24]),
    ("undo", [10, 13, 11, 12, 10]),
    ("waypoint", [10, 16, 10, 14, 104]),
    ("drop end stop", [11, 15, 16, 12, 17]),
    ("stop hover", [11, 16, 16, 14, 112]),
    ("stop click after hover", [10, 16, 16, 14, 17]),
    ("stop click", [11, 16, 16, 14, 116]),
    ("markers", [10, 10, 10, 10, 10]),
    ("service build", [11, 10, 10, 10, 10]),
];

/// Wall-time backstop per phase (10 s; passing run 0.00-0.22 s, since tests run side by side).
const MOST_SECS: f64 = 10.0;

fn check(phase: &str, t: std::time::Instant) -> [u32; ALL.len()] {
    let (counts, secs) = (take(), t.elapsed().as_secs_f64());
    eprintln!("T5813 {phase}: {secs:.2} s, {:?}", ALL.iter().map(|&s| (s, counts[s as usize])).collect::<Vec<_>>());
    let budget = BUDGET.iter().find(|b| b.0 == phase).expect("a budget row per phase").1;
    for &s in &ALL {
        let (n, most) = (counts[s as usize], budget[s as usize]);
        assert!(n <= most, "{phase}: {s:?} ran {n} times, budget {most}: a whole-world scan now runs in a loop over stops, pairs or lines: find the loop");
    }
    assert!(secs <= MOST_SECS, "{phase}: {secs:.2} s, budget {MOST_SECS} s");
    counts
}

#[test]
fn edit_scans_real_nyc() {
    crate::track::net::with_bound(crate::track::net::Bound::On, || {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../T-007-real-nyc.save");
    let mut a: TrackApi = load_real(path).expect("the NYC save is tracked in git");
    // the game sets cash from the save's header; an edit here only needs it not to refuse for money
    a.set_cash(1e9);
    // the line edit_bench edits: the rail line with the most stops, lowest id on a tie
    let l = a.rail_lines().max_by_key(|&l| (a.line_stops(l).len(), std::cmp::Reverse(l))).unwrap();
    let old = a.line_stops(l);
    assert_eq!((l, old.len()), (1, 49), "the NYC save changed: pick the line again");

    take();
    let t = std::time::Instant::now();
    let limit = super::route_search::line_cycle_cost(&a.w.net, l, &a.w.net.line_data(l).unwrap()).unwrap();
    let table = super::order_table::HopTable::prepare(&mut a.w, l, &old, limit);
    let cold = t.elapsed();
    check("table", t);
    let searches = table.searches;
    assert_eq!(searches, old.len() * 2);
    super::order_table::tests::check_cold_rows(table);

    take();
    let i = old.len() >> 1;
    let t = std::time::Instant::now();
    let mut order = old.clone();
    order.swap(i, i + 1);
    assert_eq!(a.set_stops(l, &order), 0, "{}", a.issue_text());
    assert_eq!(a.line_stops(l), order, "a swap leaves the station set unchanged");
    assert!(check("order", t)[Scan::AnyOneWay as usize] > 0, "the edit's scans counted on this thread");

    let t = std::time::Instant::now();
    a.undo();
    assert_eq!(a.line_stops(l), old);
    check("undo", t);

    let fwd = crate::track::runs::run_nodes(a.w.net.line_runs(l), &old, 0);
    let (pos, _) = a.w.net.stop_places(l, 0, &fwd, a.w.net.line_path(l)).expect("line 1 stop places");
    let hop_path = &a.w.net.line_path(l)[pos[i]..pos[i + 1]];
    let pe = hop_path
        .iter()
        .copied()
        .find(|&p| {
            let e = crate::track::net::path_edge(p);
            let k = crate::track::net::path_key(p);
            let dm = (a.w.net.edge_len[e as usize] * 5.0).round() as u32;
            a.w.net.via_hits(a.w.net.via_target((e, k, dm)), p)
        })
        .unwrap_or(hop_path[0]);
    let via_edge = crate::track::net::path_edge(pe);
    let via_slot = a.w.net.edge_recs[via_edge as usize].slot_of(crate::track::net::path_key(pe)).expect("track slot") as u32;
    take();
    let t = std::time::Instant::now();
    assert_eq!(a.add_line_via(l, via_edge, via_slot, 0.5), 0, "{}", a.issue_text());
    let vias = a.line_vias(l);
    assert_eq!(vias.len(), 6);
    assert_eq!(vias[4], i as f64, "waypoint must land in hop {i}, got {vias:?}");
    assert_eq!(a.undo(), 0);
    check("waypoint", t);

    let t = std::time::Instant::now();
    assert_eq!(a.drop_stop(l, 0), 0, "{}", a.issue_text());
    check("drop end stop", t);

    let mid = old[i];
    let cur = a.line_stops(l);
    let on_path: std::collections::HashSet<u32> = a
        .w
        .net
        .line_path(l)
        .iter()
        .flat_map(|&p| {
            let (u, v) = a.w.net.path_nodes(p);
            [u, v]
        })
        .collect();
    let mut near: Vec<u32> = (0..a.w.net.node_count() as u32)
        .filter(|&n| a.w.net.is_station(n) && !a.w.net.is_port(n) && !cur.contains(&n) && !on_path.contains(&n))
        .collect();
    near.sort_by(|&p, &q| a.w.net.passage_m(mid, p).total_cmp(&a.w.net.passage_m(mid, q)).then(p.cmp(&q)));
    let s = 38;
    assert!(near.contains(&s), "the NYC save changed: pick the station again");
    use super::order_table::{with_order, PRICED, WIDE};
    let routes = Scan::RouteCycle as usize;
    let (hover_off, warm_off, baseline, clicked) = with_order(false, || {
        take();
        assert!(a.click_path(l, s).len() > 2);
        let hover = take()[routes];
        assert_eq!(a.add_stop(l, s), 0, "{}", a.issue_text());
        let clicked = a.line_stops(l);
        assert_eq!(a.undo(), 0);
        let warm = take()[routes];
        let start = std::time::Instant::now();
        assert_eq!(a.add_stop(l, s), 0, "{}", a.issue_text());
        let baseline = start.elapsed();
        assert_eq!(a.undo(), 0);
        (hover, warm, baseline, clicked)
    });
    take();

    let t = std::time::Instant::now();
    assert!(a.click_path(l, s).len() > 2);
    let hc = check("stop hover", t);
    assert!(hc[routes] <= hover_off);
    assert!(hc[Scan::RouteCycle as usize] > 12, "stop hover must price every slot, not a shortlist");

    let t = std::time::Instant::now();
    assert_eq!(a.add_stop(l, s), 0, "{}", a.issue_text());
    let unchanged = a.line_stops(l) == clicked;
    let priced = PRICED.take();
    assert_eq!(a.undo(), 0);
    let warm = check("stop click after hover", t);
    let wide = WIDE.take();
    eprintln!("T6283 wide {wide:?}, baseline {baseline:?}, warm {} vs {warm_off}, hover {} vs {hover_off}, priced {priced}, unchanged {unchanged}", warm[routes], hc[routes]);
    assert!(!wide.is_zero() && wide <= baseline);
    assert!(priced <= 4);
    if unchanged { assert_eq!(priced, 0); }
    assert!(warm[routes] <= warm_off + priced);

    let t = std::time::Instant::now();
    assert_eq!(a.add_stop(l, s), 0, "{}", a.issue_text());
    let click = t.elapsed();
    eprintln!("T6283 cold table {cold:?} ({searches} searches), stop click {click:?}");
    assert_eq!(a.undo(), 0);
    let fresh = check("stop click", t);
    assert!(warm[Scan::RouteCycle as usize] < fresh[Scan::RouteCycle as usize]);

    let t = std::time::Instant::now();
    assert!(!a.marker_tiers(l).is_empty());
    check("markers", t);

    let t = std::time::Instant::now();
    a.w.svc.update_all(&a.w.net);
    check("service build", t);

    take();
    let t = std::time::Instant::now();
    assert_eq!(a.one_way_stop(l, s), 0, "{}", a.issue_text());
    assert_eq!(a.undo(), 0);
    let (counts, secs) = (take(), t.elapsed().as_secs_f64());
    eprintln!("T6123 shift-click: {secs:.2} s, {:?}", ALL.iter().map(|&s| (s, counts[s as usize])).collect::<Vec<_>>());

    let idx38 = near.iter().position(|&n| n == s).unwrap_or(0);
    if let Some(&xo_s) = near.first().filter(|&&n| n != s) {
        take();
        let t = std::time::Instant::now();
        let cp = a.click_path(l, xo_s);
        let (counts, secs) = (take(), t.elapsed().as_secs_f64());
        eprintln!(
            "T6123 crossover-only hover (station {xo_s}, idx38={idx38}, len={}): {secs:.2} s, {:?}",
            cp.len(),
            ALL.iter().map(|&s| (s, counts[s as usize])).collect::<Vec<_>>()
        );
    }

    while a.line_stops(l) != old {
        assert_eq!(a.undo(), 0);
    }
    crate::track::net::with_bound(crate::track::net::Bound::Off, || {
        take();
        let t = std::time::Instant::now();
        assert_eq!(a.add_line_via(l, via_edge, via_slot, 0.5), 0, "{}", a.issue_text());
        let vias = a.line_vias(l);
        assert_eq!(vias.len(), 6);
        assert_eq!(vias[4], i as f64, "unbounded waypoint must land in hop {i}, got {vias:?}");
        assert_eq!(a.undo(), 0);
        let (counts, secs) = (take(), t.elapsed().as_secs_f64());
        eprintln!("T6123 waypoint unbounded: {secs:.2} s, {:?}", ALL.iter().map(|&s| (s, counts[s as usize])).collect::<Vec<_>>());
    });
    });
}

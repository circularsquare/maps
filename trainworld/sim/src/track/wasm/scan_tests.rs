//! T-5813: each edit on the real NYC save runs each whole-world scan a fixed number of times, however many stops,
//! pairs or lines it has: the regression T-5669 brought (a scan inside a loop over stops) fails here in seconds,
//! naming the scan, where edit_bench takes half an hour.

use super::mend::mend_tests::load_real;
use super::TrackApi;
use crate::track::scans::{take, Scan, ALL};

/// Each phase's most runs of each scan, in `ALL`'s order, each max(2n, n + 10) of the count n a passing run gave
/// (2026-12-08: order 1 5 2 10 2 12, undo 0 3 0 1 2 0, drop end stop 1 5 0 6 2 7, service build 1 0 0 0 0 0;
/// 2026-12-09: stop hover 0 0 0 0 0 4, stop click 1 6 0 6 4 11; 2026-12-10: sort 1 3 0 0 2 190, drag 0 0 0 10 0 10,
/// waypoint 0 6 0 0 4 8, markers 0 0 0 0 0 0). A change
/// that makes a figure fail on purpose resets it by the same rule, and its landing report gives the scan, the old and
/// new count, and why the extra scans are real work and not a loop; a count that drops needs no change.
const BUDGET: [(&str, [u32; ALL.len()]); 10] = [
    ("drag", [10, 10, 10, 20, 10, 20]),
    ("order", [11, 15, 12, 20, 12, 24]),
    ("undo", [10, 13, 10, 11, 12, 10]),
    ("waypoint", [10, 16, 10, 10, 14, 18]),
    ("drop end stop", [11, 15, 10, 16, 12, 17]),
    ("stop hover", [11, 16, 10, 16, 14, 22]),
    ("stop click", [11, 16, 10, 16, 14, 22]),
    ("markers", [10, 10, 10, 10, 10, 10]),
    ("service build", [11, 10, 10, 10, 10, 10]),
    ("sort", [11, 13, 10, 10, 12, 380]),
];

/// Wall-time backstop per phase: 5x the passing run's (0.02-0.13 s), at least 10 s, since tests run side by side.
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
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../T-007-real-nyc.save");
    let mut a: TrackApi = load_real(path).expect("the NYC save is tracked in git");
    // the game sets cash from the save's header; an edit here only needs it not to refuse for money
    a.set_cash(1e9);
    // the line edit_bench edits: the rail line with the most stops, lowest id on a tie
    let l = a.rail_lines().max_by_key(|&l| (a.line_stops(l).len(), std::cmp::Reverse(l))).unwrap();
    let old = a.line_stops(l);
    assert_eq!((l, old.len()), (1, 49), "the NYC save changed: pick the line again");

    take();
    let i = old.len() >> 1;
    let t = std::time::Instant::now();
    let hint = a.order_gap(l, i as u32, (i + 2) as u32);
    assert!(hint == 1.0 || hint == 2.0, "drag hint for swap: {hint}");
    assert_eq!(a.line_stops(l), old);
    check("drag", t);

    let t = std::time::Instant::now();
    let mut order = old.clone();
    order.swap(i, i + 1);
    assert_eq!(a.order_stops(l, &order), 0, "{}", a.issue_text());
    assert_eq!(a.line_stops(l), order);
    assert!(check("order", t)[Scan::Complexes as usize] > 0, "the edit's complex scan counted on this thread");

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
    let s = near
        .into_iter()
        .find(|&n| a.click_path(l, n).len() > 2)
        .expect("a station off line 1's path reachable on existing track");
    assert_eq!(s, 38, "the NYC save changed: pick the station again");
    take();

    let t = std::time::Instant::now();
    assert!(a.click_path(l, s).len() > 2);
    let hc = check("stop hover", t);
    assert!(hc[Scan::RouteCycle as usize] >= 2, "stop hover must exercise shortlist, not stopped_at");

    let t = std::time::Instant::now();
    assert_eq!(a.add_stop(l, s), 0, "{}", a.issue_text());
    assert_eq!(a.undo(), 0);
    check("stop click", t);

    let t = std::time::Instant::now();
    assert!(!a.marker_tiers(l).is_empty());
    check("markers", t);

    let t = std::time::Instant::now();
    a.w.svc.update_all(&a.w.net);
    check("service build", t);

    let t = std::time::Instant::now();
    assert_eq!(a.sort_stops(l), 0, "{}", a.issue_text());
    check("sort", t);
}

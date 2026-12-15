//! T-5466: a click on track while an answered edit's services are owed (the runs naming dead track).

use super::*;

/// Her crash: `d_window` indexed `edge_len` with `d_piece(d) == u32::MAX` for a dead derived edge. Every track-click
/// query on a 4-track piece answers while the runs name the removed piece's track, and `d_window` / `d_len` / `d_time`
/// of a dead edge (and one past every id) give an empty window, not a panic.
#[test]
fn track_click_queries_on_stale_runs_do_not_panic() {
    let mut a = TrackApi::new(-73.985, 40.758, true);
    a.allow_invariant_breaks();
    a.set_cash(1e9);
    let ends = |p: f64, q: f64| vec![0.0, 0.0, p, 0.0, 0.0, 0.0, 0.0, q, 0.0, 0.0];
    assert_eq!(a.add_route(&ends(0.0, 6000.0), &[], 4, false), 0, "{}", a.issues());
    let mid = (0..a.w.net.node_count() as u32).find(|&k| a.w.net.node_ok(k) && a.w.net.node_x[k as usize] > 5000.0).unwrap();
    let from = [1.0, mid as f64, a.w.net.node_x[mid as usize], a.w.net.node_y[mid as usize], 0.0, 0.0, 0.0, 9000.0, 0.0, 0.0];
    assert_eq!(a.add_route(&from, &[], 4, false), 0, "{}", a.issues());
    let net = &a.w.net;
    let mut e: Vec<u32> = (0..net.edge_count() as u32).filter(|&x| net.edge_ok(x)).collect();
    e.sort_by_key(|&x| net.node_x[net.edge_b[x as usize] as usize].max(net.node_x[net.edge_a[x as usize] as usize]) as i64);
    assert_eq!(e.len(), 2);
    let mut st = vec![];
    for (i, (p, x)) in [(e[0], 1000.0), (e[0], 3000.0), (e[0], 5000.0), (e[1], 8000.0)].into_iter().enumerate() {
        assert_eq!(a.add_station(3, p, x, 30.0, 200, format!("S{i}")), 0, "{}", a.issues());
        let net = &a.w.net;
        st.push((0..net.node_count() as u32).filter(|&k| net.node_ok(k) && net.anchor_of(k).is_some() && !st.contains(&k)).min_by(|&p, &q| (net.node_x[p as usize] - x).abs().total_cmp(&(net.node_x[q as usize] - x).abs())).unwrap());
    }
    let l = a.w.net.alloc_line();
    assert_eq!(a.set_line_with_trains(l, &[st[0], st[1], st[3]], 4, 2, 0, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
    let l2 = a.w.net.alloc_line();
    assert_eq!(a.set_line_with_trains(l2, &[st[0], st[2]], 4, 2, 0, 30.0, 180.0, 0, 0, "K".into()), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let _ = a.take_changed_lines();
    assert_eq!(a.delete_edge(e[1]), 0, "{}", a.issues());
    assert!(a.owes() && !a.stale_runs().is_empty());
    let net = &a.w.net;
    let dead: Vec<u32> = a.w.svc.lines.iter().flat_map(|s| s.runs.iter().flat_map(|r| r.segs.iter().map(|x| x.edge()))).filter(|&d| !net.d_live(d)).chain([u32::MAX - 1, net.track_id_count() as u32 + 5]).collect();
    assert!(dead.len() > 2, "the runs name the removed track");
    for d in dead {
        assert_eq!(net.d_piece(d), u32::MAX);
        let (w0, w1, _) = net.d_window(d);
        assert_eq!((w0, w1, net.d_time(d)), (0.0, 0.0, 0.0), "dead edge {d}");
    }
    for (o, s) in a.w.svc.lines.iter().enumerate() {
        for r in &s.runs {
            drop(super::super::related::route_of(net, o as u32, r));
        }
    }
    let mut bad: Vec<&str> = vec![];
    let mut t = |name: &'static str, f: &mut dyn FnMut(&mut TrackApi)| {
        if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f(&mut a))).is_err() {
            bad.push(name);
        }
    };
    let p = e[0];
    t("removal_spans", &mut |a| drop(a.removal_spans(&[p], &[], &[], true)));
    t("removal_parts_lines", &mut |a| drop(a.removal_parts_lines(&[p], &[], &[])));
    t("track_removal_lines", &mut |a| drop(a.track_removal_lines(&[p], &[0], &[])));
    t("track_removal_spans", &mut |a| drop(a.track_removal_spans(&[p], &[0], &[])));
    t("station_track_removal_lines", &mut |a| drop(a.station_track_removal_lines(&[p], &[0], &[], u32::MAX)));
    t("removal_report", &mut |a| drop(a.removal_report(&[p], &[0], &[], &[], u32::MAX)));
    t("removal_report_parts", &mut |a| drop(a.removal_report(&[p], &[], &[], &[], u32::MAX)));
    t("station_track_removal_spans", &mut |a| drop(a.station_track_removal_spans(&[p], &[0], &[], u32::MAX)));
    t("track_way_effects", &mut |a| drop(a.track_way_effects(&[p], &[0], &[1])));
    t("oneway_effects_many", &mut |a| drop(a.oneway_effects_many(&[p], &[0])));
    t("trace_track", &mut |a| drop(a.trace_track(p, 0)));
    t("part_marks", &mut |a| drop(a.part_marks(p)));
    t("line_related", &mut |a| drop(a.line_related(l, &[])));
    t("line_related2", &mut |a| drop(a.line_related(l2, &[])));
    t("line_stretch_speeds", &mut |a| drop(a.line_stretch_speeds(l)));
    t("rebuild_parts_quote", &mut |a| drop(a.rebuild_parts_quote(&[p], &[], &[], 99.0, 0, 0)));
    assert!(bad.is_empty(), "{bad:?}");
    // (the queries above note breaks on this thread, and the next test reads that thread's notes)
    let _ = crate::track::invariants::take_noted();
}

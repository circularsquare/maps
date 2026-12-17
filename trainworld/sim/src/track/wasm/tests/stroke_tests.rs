use super::*;

/// T-244: a line over a stroke in pieces runs exactly as over the stroke in one edge: the
/// joints add no speed limit, no delay and no cost.
#[test]
fn pieces_run_like_the_whole_stroke() {
    let (ends, pis) = stroke(&|_| 0);
    let mut a = api();
    assert_eq!(a.add_route(&ends, &pis, 2, false), 0, "{}", a.issues());
    let (mut b, _) = one_edge(&pis);
    let mut times = vec![];
    for t in [&mut a, &mut b] {
        let end = |t: &TrackApi, x: f64| t.nodes_info().chunks(10).find(|c| (c[1] - x).abs() < 1e-6).unwrap()[0] as u32;
        let (w, e) = (end(t, 0.0), end(t, 7600.0));
        assert_eq!(t.add_station(1, w, 0.0, 0.0, 200, "West".into()), 0);
        assert_eq!(t.add_station(1, e, 0.0, 0.0, 200, "East".into()), 0);
        let id = t.new_line_id();
        assert_eq!(t.set_line_with_trains(id, &[w, e], 6, 4, 2, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", t.issues());
        let quote = t.blueprint_cost();
        assert_eq!(t.construct_all(), 0, "{}", t.issues());
        times.push((t.stop_times(id, 0, 0), t.stop_times(id, 1, 0), t.line_summary(id), t.lines_info()[9], quote, t.markers(0).len()));
    }
    let (p, q) = (&times[0], &times[1]);
    for k in 0..2 {
        let (x, y) = if k == 0 { (&p.0, &q.0) } else { (&p.1, &q.1) };
        assert_eq!(x.len(), y.len());
        for (s, t) in x.iter().zip(y) {
            assert!((s - t).abs() < 1e-3, "run {k}: {s} s against {t} s");
        }
    }
    for (s, t) in p.2.iter().zip(&q.2) {
        assert!((s - t).abs() < 1e-3, "summary {:?} against {:?}", p.2, q.2);
    }
    assert!((p.3 - q.3).abs() < 0.01, "length {} against {}", p.3, q.3);
    assert!((p.4 - q.4).abs() < 1e-6, "price {} against {}", p.4, q.4);
    assert_eq!(p.5, q.5, "capacity markers");
    // one track section for the line, as over one edge
    let sections = |t: &TrackApi| t.w.svc.cap.res.iter().filter(|r| r.kind == super::super::super::capacity::ResKind::Section).count();
    assert_eq!(sections(&a), sections(&b));
}

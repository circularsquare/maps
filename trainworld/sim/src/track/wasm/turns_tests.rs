//! T-5420: a line's crossovers (`turns.rs`) paid for on finalizing, and laid loading a save from before them.

use super::*;

fn api() -> TrackApi {
    let mut a = TrackApi::new(-73.985, 40.758, true);
    a.set_cash(1e9);
    a
}

fn free(x: f64, y: f64) -> [f64; 5] {
    [0.0, 0.0, x, y, 0.0]
}

fn node_near(a: &TrackApi, x: f64) -> u32 {
    let n = &a.w.net;
    let d = |k: u32| (n.node_x[k as usize] - x).hypot(n.node_y[k as usize]);
    (0..n.node_count() as u32).filter(|&k| n.node_ok(k)).min_by(|&p, &q| d(p).total_cmp(&d(q))).unwrap()
}

fn singles(a: &TrackApi) -> Vec<u32> {
    let net = &a.w.net;
    (0..net.edge_count() as u32).filter(|&e| net.edge_ok(e) && net.edge_tracks[e as usize] == 1).collect()
}

/// A double (0, 0) to (4000, 0) with stations W at 800 and E at 3200 and line `l` between them.
fn double_line(auto: bool, l: u32) -> (TrackApi, u32, u32) {
    let mut a = api();
    a.set_auto_crossovers(auto);
    assert_eq!(a.add_route(&[free(0.0, 0.0), free(4000.0, 0.0)].concat(), &[], 2, false), 0, "{}", a.issues());
    let e = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e)).unwrap();
    assert_eq!(a.add_station(3, e, 800.0, 0.0, 120, "W".into()), 0, "{}", a.issues());
    assert_eq!(a.add_station(3, e, 3200.0, 0.0, 120, "E".into()), 0, "{}", a.issues());
    let (w, es) = (node_near(&a, 800.0), node_near(&a, 3200.0));
    assert_eq!(a.set_line_with_trains(l, &[w, es], 4, 2, 0, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
    (a, w, es)
}

/// Finding 3: `finalize_line_crossovers` on built track short of cash builds nothing, reports the unpaid crossovers and
/// keeps the edit; with the cash, builds and charges them exactly.
#[test]
fn t5420_finalize_line_crossovers_low_cash() {
    let mut a = api();
    a.set_auto_crossovers(true);
    assert_eq!(a.add_route(&[free(0.0, 0.0), free(4000.0, 0.0)].concat(), &[], 2, false), 0, "{}", a.issues());
    let e = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e)).unwrap();
    assert_eq!(a.add_station(3, e, 800.0, 0.0, 120, "W".into()), 0, "{}", a.issues());
    assert_eq!(a.add_station(3, e, 3200.0, 0.0, 120, "E".into()), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let (w, es) = (node_near(&a, 800.0), node_near(&a, 3200.0));
    a.set_cash(0.001);
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &[w, es], 0, 0, 0, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
    let xs = singles(&a);
    assert!(!xs.is_empty(), "the line's turnbacks laid");
    assert!(xs.iter().all(|&s| !a.w.net.edge_built[s as usize]), "blueprint while its stops are edited");

    let short = a.finalize_line_crossovers(l);
    assert_eq!(short[0], 0.0, "short of cash builds nothing: {short:?}");
    assert_eq!(short[2], xs.len() as f64, "every crossover unpaid: {short:?}");
    assert!(short[3] > 0.0, "their cost reported: {short:?}");
    assert!(xs.iter().all(|&s| !a.w.net.edge_built[s as usize]), "left in blueprint");
    assert_eq!(a.w.net.line_stops(l), &[w, es], "the edit stands");

    a.set_cash(1e6);
    let paid = a.finalize_line_crossovers(l);
    assert_eq!(paid[0], xs.len() as f64, "built: {paid:?}");
    assert!(paid[1] > 0.0 && (a.cash() - (1e6 - paid[1])).abs() < 1e-6, "charged exactly: {paid:?}");
    assert!(xs.iter().all(|&s| a.w.net.edge_built[s as usize]), "built");
}

/// Finding 3: a save from before turnback crossovers (`OLD_TURNBACKS`) loads with its lines' turnbacks laid built and
/// free, and nothing else; the same network saved at the current level loads as it was.
#[test]
fn t5420_old_save_lays_free_built_turnbacks_only() {
    let (mut a, _, _) = double_line(false, 0);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert!(singles(&a).is_empty(), "made without crossovers");
    let bytes = a.save();

    let mut cur = api();
    cur.set_load_level(crate::track::save::LEVEL);
    assert!(cur.load(&bytes));
    assert!(singles(&cur).is_empty(), "a current save lays nothing at load");

    let mut b = api();
    b.set_cash(0.0);
    b.set_load_level(crate::track::save::OLD_TURNBACKS);
    assert!(b.load(&bytes));
    assert_eq!(b.cash(), 0.0, "free");
    let xs = singles(&b);
    assert_eq!(xs.len(), 2, "a turnback at each end: {xs:?}");
    assert!(xs.iter().all(|&s| b.w.net.edge_built[s as usize]), "built");
    let mid_x = |s: u32| (b.w.net.node_x[b.w.net.edge_a[s as usize] as usize] + b.w.net.node_x[b.w.net.edge_b[s as usize] as usize]) * 0.5;
    for end in [800.0, 3200.0] {
        let near = xs.iter().filter(|&&s| (mid_x(s) - end).abs() < crate::track::throat::THROAT_MAX_M).count();
        assert_eq!(near, 1, "one turnback in the throat at {end}, none mid-run: {:?}", xs.iter().map(|&s| mid_x(s)).collect::<Vec<_>>());
    }
    assert!(!b.line_broken(0) && b.runs_join(0), "the line runs over them");
}

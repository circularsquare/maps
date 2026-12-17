use crate::track::tests::{edge, node, single, station, world};
use crate::track::wasm::test_util::api_bare as api;

/// T-2920 stage 3: a station already stopped at once is still offered in passed_stations when the
/// path passes it a second time, and stop_passed / set_stops add the second stop keeping the path.
#[test]
fn passed_stations_and_stop_passed_allow_stopping_twice() {
    // A - Y - J along x, plus branch from junction near Y to B: line [A, Y, J, B] runs A -> Y -> J,
    // reverses at J, then runs back through Y to B.
    let mut w = world();
    let sa = node(&mut w, 0.0, 0.0, 0);
    let y = node(&mut w, 3000.0, 0.0, 0);
    let j = node(&mut w, 6000.0, 0.0, 0);
    let jb = node(&mut w, 1500.0, 0.0, 0);
    let sb = node(&mut w, 0.0, 3000.0, 0);
    edge(&mut w, sa, jb, &[], 0).unwrap();
    edge(&mut w, jb, y, &[], 0).unwrap();
    single(&mut w, y, j, &[], 0).unwrap();
    edge(&mut w, jb, sb, &[(1000.0, 0.0), (500.0, 1500.0)], 0).unwrap();
    for n in [sa, y, j, sb] {
        station(&mut w, n, 200);
    }
    let mut a = api();
    a.w = w;
    let id = a.new_line_id();
    assert_eq!(a.set_line_with_trains(id, &[sa, y, j, sb], 6, 4, 2, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
    assert_eq!(a.w.net.line_stops(id), &[sa, y, j, sb]);
    let path0 = a.w.net.line_path(id).to_vec();
    // gap 2 (between J and B) passes Y again even though Y is already stop 1
    assert_eq!(a.passed_stations(id), [2.0, y as f64]);
    // stop_passed adds the second stop at Y, keeping the path untouched
    assert_eq!(a.stop_passed(id, y), 0, "{}", a.issues());
    assert_eq!(a.w.net.line_stops(id), &[sa, y, j, y, sb]);
    assert_eq!(a.w.net.line_path(id), path0.as_slice());
    assert!(a.passed_stations(id).is_empty());
    assert_ne!(a.stop_passed(id, y), 0, "no unstopped pass of Y left");
    // undo and test via set_stops (as the panel's Add passed button does)
    assert_eq!(a.undo(), 0);
    assert_eq!(a.set_stops(id, &[sa, y, j, y, sb]), 0, "{}", a.issues());
    assert_eq!(a.w.net.line_stops(id), &[sa, y, j, y, sb]);
    assert!(a.passed_stations(id).is_empty());
}

use super::*;
use crate::track::tests::ring_fixture;

fn api(w: TrackWorld) -> TrackApi {
    let mut a = crate::track::wasm::test_util::api_rich();
    a.w = w;
    a
}

/// Build the turnbacks the last edit laid as blueprints: a line on part-built track runs (and reads) only the stretch
/// that is built.
fn build(a: &mut TrackApi) {
    let _ = a.construct_all();
}

/// A new line from clicks on `order`, each as the line tool sends it.
fn clicked(a: &mut TrackApi, order: &[u32]) -> u32 {
    let id = a.new_line_id();
    assert_eq!(a.set_line_with_trains(id, &order[..1], 6, 4, 2, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
    for &s in &order[1..] {
        assert_eq!(a.add_stop(id, s), 0, "{}", a.issues());
    }
    build(a);
    id
}

fn one_way_at(a: &TrackApi, id: u32) -> Vec<u32> {
    let mut v: Vec<u32> = a.line_stop_ways(id).chunks_exact(2).map(|c| c[0] as u32).collect();
    v.sort_unstable();
    v
}

#[test]
fn a_ring_clicked_once_each_stays_open_until_closed_and_then_stops_once_each() {
    let (w, ns) = ring_fixture();
    let mut a = api(w);
    let id = clicked(&mut a, &ns);
    assert_eq!(a.w.net.line_stops(id), &ns[..], "no end stands on a loop that comes back onto the line");
    assert_eq!(a.line_loop(id), 0);
    let mut closed_stops = ns.clone();
    closed_stops.push(ns[0]);
    assert_eq!(a.set_stops(id, &closed_stops), 0, "{}", a.issues());
    a.settle_owed();
    assert_eq!(a.w.net.line_stops(id), &closed_stops[..], "every station once");
    assert_eq!(a.line_loop(id), 1);
    assert!(one_way_at(&a, id).is_empty(), "a circle run both ways serves every stop both ways");
    assert_eq!(a.set_line_one_way(id, true), 0);
    let mut all = ns.clone();
    all.sort_unstable();
    assert_eq!(one_way_at(&a, id), all, "run one way, every stop one way");
}

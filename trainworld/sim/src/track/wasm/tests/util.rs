//! T-5490: helpers the track tests share: the api a test starts from, the route tool's ends, and lookups by place.

use super::TrackApi;

#[path = "scenes.rs"]
pub(crate) mod scenes;

/// The api at the tests' place, with a new game's money.
pub(crate) fn api_bare() -> TrackApi {
    TrackApi::new(-73.985, 40.758, true)
}

/// `api_bare`, money no object.
pub(crate) fn api_rich() -> TrackApi {
    api_rich_side(true)
}

/// `api_rich` driving on the given side.
pub(crate) fn api_rich_side(right_hand: bool) -> TrackApi {
    let mut a = TrackApi::new(-73.985, 40.758, right_hand);
    a.set_cash(1e9);
    a
}

/// `api_bare` with auto crossovers off.
pub(crate) fn api_no_xo() -> TrackApi {
    let mut a = api_bare();
    a.set_auto_crossovers(false);
    a
}

/// `api_rich` with auto crossovers off.
pub(crate) fn api_no_auto() -> TrackApi {
    api_hand(true)
}

/// `api_no_auto` driving on the given side.
pub(crate) fn api_hand(right_hand: bool) -> TrackApi {
    let mut a = api_rich_side(right_hand);
    a.set_auto_crossovers(false);
    a
}

/// A route end at a free point (sim frame).
pub(crate) fn free(x: f64, y: f64) -> [f64; 5] {
    [0.0, 0.0, x, y, 0.0]
}

/// A route end at node `n`.
pub(crate) fn at_node(a: &TrackApi, n: u32) -> [f64; 5] {
    [1.0, n as f64, a.w.net.node_x[n as usize], a.w.net.node_y[n as usize], 0.0]
}

/// The two ends of a route, as `add_route` takes them.
pub(crate) fn ends(a: [f64; 5], b: [f64; 5]) -> Vec<f64> {
    a.iter().chain(b.iter()).copied().collect()
}

/// The live node nearest (x, y).
pub(crate) fn node_near(a: &TrackApi, x: f64, y: f64) -> u32 {
    let n = &a.w.net;
    let d = |k: u32| (n.node_x[k as usize] - x).hypot(n.node_y[k as usize] - y);
    (0..n.node_count() as u32).filter(|&k| n.node_ok(k)).min_by(|&p, &q| d(p).total_cmp(&d(q))).unwrap()
}

/// Every live piece.
pub(crate) fn live(a: &TrackApi) -> Vec<u32> {
    (0..a.w.net.edge_count() as u32).filter(|&e| a.w.net.edge_ok(e)).collect()
}

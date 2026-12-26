//! T-7505: whether a line, or anything that is paid upkeep for (T-7662), is in an inactive city. The app owns the list and the city outlines, so the model asks it by
//! position; `game/zonePlace.ts` keeps each place's answer, so no second copy is kept here to go stale. Per thread, set
//! before a network loads and the same until the next load: a line is built again only when its own track or stops
//! change, so a list changed under a loaded network would leave the others as they were.

use super::frame::{canon_x, wrap_dx};
use super::net::Network;
use super::service::LineSvc;
use std::cell::RefCell;
use std::collections::HashSet;
use wasm_bindgen::prelude::*;

type Ask = Box<dyn Fn(f64, f64) -> bool>;

thread_local! {
    /// None with no inactive city, when no place is asked about.
    static ASK: RefCell<Option<Ask>> = const { RefCell::new(None) };
}

#[wasm_bindgen]
extern "C" {
    /// `{ at(x, y) }`: whether the place (world metres) is in an inactive city
    pub type InactiveCities;
    #[wasm_bindgen(method, structural)]
    fn at(this: &InactiveCities, x: f64, y: f64) -> bool;
}

#[wasm_bindgen]
pub fn set_inactive_cities(cities: Option<InactiveCities>) {
    ask(cities.map(|c| Box::new(move |x, y| c.at(x, y)) as Ask));
}

pub(crate) fn ask(f: Option<Ask>) {
    ASK.with(|a| *a.borrow_mut() = f);
}

fn none_inactive() -> bool {
    ASK.with(|a| a.borrow().is_none())
}

/// Whether the place (world metres) is in an inactive city.
pub(crate) fn inactive_at(x: f64, y: f64) -> bool {
    ASK.with(|a| a.borrow().as_ref().is_some_and(|at| at(x, y)))
}

/// Whether an edge's middle, halfway between its two nodes, is in an inactive city (the app's `edgeZone`). Upkeep and
/// lines both ask this, so trains run on track that costs nothing only where they turn before such a middle.
pub(crate) fn edge_inactive(net: &Network, e: usize) -> bool {
    let (a, b) = (net.edge_a[e] as usize, net.edge_b[e] as usize);
    inactive_at(canon_x(net.node_x[a] + 0.5 * wrap_dx(net.node_x[b] - net.node_x[a])), 0.5 * (net.node_y[a] + net.node_y[b]))
}

/// Whether line `l`, its service `ls`, has a stop or track in an inactive city, on either way (the app's `lineCities`). A
/// train is on a piece's track there once it reaches the piece's middle: a line may end short of it, at a station on the
/// border. A bus's track is its busways; it may drive through on road (`bus_paid`).
pub(crate) fn line_inactive(net: &Network, l: u32, ls: &LineSvc) -> bool {
    if none_inactive() {
        return false;
    }
    let stops = if let Some(plan) = &ls.bus {
        plan.stops.iter().any(|s| inactive_at(s.x, s.y))
    } else {
        let ways = (0..2).flat_map(|r| (0..ls.run_stop_count(r)).filter_map(move |k| ls.stop_node(r, k)));
        ls.stops.iter().copied().chain(ways).any(|n| inactive_at(net.node_x[n as usize], net.node_y[n as usize]))
    };
    let mut asked = HashSet::new();
    let mut track = |e: u32| asked.insert(e) && edge_inactive(net, e as usize);
    stops
        || ls.runs[..ls.live_runs()].iter().any(|r| (0..r.segs.len()).any(|i| {
            let e = net.d_piece(r.segs[i].edge());
            r.along(net, i, 0.5 * net.edge_len[e as usize]).is_some() && track(e)
        }))
        || net.bus_busways(l, || net.busways()).edges.into_iter().any(track)
}

/// The ground metres a bus route's road is cut into, as the app's `busKmByRegion` cuts it.
const ROAD_PIECE_M: f64 = 200.0;

/// The share of a bus line's road outside the inactive cities, each piece of it by its middle; 1 for any other line.
pub(crate) fn bus_paid(net: &Network, l: u32) -> f64 {
    let Some(r) = net.line_bus.get(l as usize).and_then(|b| b.as_ref()).filter(|_| !none_inactive()) else { return 1.0 };
    let cum = super::bus::Poly::new(net, &r.points, &r.kinds).cum;
    let (mut all, mut paid, mut from) = (0.0, 0.0, 0);
    for k in 1..cum.len() {
        let m = cum[k] - cum[from];
        if m < ROAD_PIECE_M && k + 1 < cum.len() {
            continue;
        }
        let (a, b) = (r.points[from], r.points[k]);
        all += m;
        if !inactive_at(0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1])) {
            paid += m;
        }
        from = k;
    }
    if all > 0.0 { paid / all } else { 1.0 }
}

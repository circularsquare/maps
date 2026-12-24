//! T-7505: whether a stop, or anything that is paid upkeep for (T-7662), is in an inactive city. The app owns the list and the city outlines, so the model asks it by
//! position; `game/zonePlace.ts` keeps each place's answer, so no second copy is kept here to go stale. Per thread, set
//! before a network loads and the same until the next load: a line is built again only when its own track or stops
//! change, so a list changed under a loaded network would leave the others as they were.

use super::net::Network;
use super::service::LineSvc;
use std::cell::RefCell;
use wasm_bindgen::prelude::*;

type Ask = Box<dyn Fn(f64, f64) -> bool>;

thread_local! {
    /// None with no inactive city, when no stop is asked about.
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

/// Whether line service `ls` stops in an inactive city, on either way.
pub(crate) fn stops_inactive(net: &Network, ls: &LineSvc) -> bool {
    if none_inactive() {
        return false;
    }
    if let Some(plan) = &ls.bus {
        return plan.stops.iter().any(|s| inactive_at(s.x, s.y));
    }
    let ways = (0..2).flat_map(|r| (0..ls.run_stop_count(r)).filter_map(move |k| ls.stop_node(r, k)));
    ls.stops.iter().copied().chain(ways).any(|n| inactive_at(net.node_x[n as usize], net.node_y[n as usize]))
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

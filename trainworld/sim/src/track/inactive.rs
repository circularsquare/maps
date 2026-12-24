//! T-7505: whether a stop is in an inactive city. The app owns the list and the city outlines, so the model asks it by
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

/// Whether line service `ls` stops in an inactive city, on either way.
pub(crate) fn stops_inactive(net: &Network, ls: &LineSvc) -> bool {
    ASK.with(|a| {
        let a = a.borrow();
        let Some(at) = a.as_ref() else { return false };
        if let Some(plan) = &ls.bus {
            return plan.stops.iter().any(|s| at(s.x, s.y));
        }
        let ways = (0..2).flat_map(|r| (0..ls.run_stop_count(r)).filter_map(move |k| ls.stop_node(r, k)));
        ls.stops.iter().copied().chain(ways).any(|n| at(net.node_x[n as usize], net.node_y[n as usize]))
    })
}

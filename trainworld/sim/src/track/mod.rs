//! The track model (T-040): SPEC 6 and notes/T-008.md in code. Design notes, API and numbers:
//! notes/T-040.md.
//!
//! - `params`: every constant (speeds, levels, costs, capacity).
//! - `geom`: PIs to arcs and straights, heights and ramps, positions, sampling.
//! - `frame`: the world frames, planar metres to and from longitude and latitude (T-125).
//! - `bridge`: a ground-level segment across water becomes a bridge with ramps on land (T-656).
//! - `building`: station buildings (T-2217): outlines round stations, their members and refusals.
//! - `bus`: bus lines (T-1464): a drawn route with no track, its stops and its trip.
//! - `ferry`: ferry lines (T-2193): ports, a route on water the app searched, the boats' trip.
//! - `inactive`: whether a line has a stop or track in a city the player has deactivated (T-7505), asked of the app.
//! - `cost`: build costs and the water mask interface.
//! - `cross`: exact intersections and the 1 km grid.
//! - `net`: the network as flat arrays with stable ids, derived geometry, ports, crossings,
//!   validity, routing, split planning.
//! - `compile`: each piece's tracks with stable ids, each track end's place across its node, and the
//!   moves through nodes: the derived graph the sim reads (T-3444 stage 3a1).
//! - `complexes`: station complexes, the one rule (T-3962): demand's snapshot reads it.
//! - `stops`: stop points, where a train stops at a station's platform, from the platforms (stage 4a1).
//! - `stubturn`: reversing on one-way multi-track by running back down a short stub to the next crossover (T-5415).
//! - `throat`: whether a track section is held one way or both, terminal throat apart (T-5049, T-5415).
//! - `derived`: the derived edges runs read, one track between derived nodes as a window of its piece
//!   (T-4030 stage b).
//! - `ways`: the way single track runs by itself, from the joins at its run's ends (T-3137).
//! - `profile`: minimum-time run profiles as constant-acceleration phases, holds.
//! - `capacity`: resources, utilisation, Kingman delay, holds per line.
//! - `overtake`: passing tracks (T-2231): where slower lines wait for faster ones to pass.
//! - `service`: per line and direction: runs, profiles per demand level, stop times, round trip,
//!   trains needed, the trips to draw.
//! - `related`: the lines related to a line (T-1168): where they meet it, spans beside it, crossings.
//! - `roads`: roads that ground-level track crosses (T-1929), and their crossing cost.
//! - `spacing`: each line's departure phase against the lines it shares track or a platform with (T-1925).
//! - `nudge`: rows of a line held at an offset from where the spacing placed them (T-3742).
//! - `streets`: the car's street speed by place, for a bus's speed (T-1577).
//! - `span`: each stop's service span for demand (T-842): the share of a period's riders with a
//!   train due within their tolerance.
//! - `boarding`: the boarding account (T-164): demand's riders per period turned into each
//!   train's load and each platform's crowd, a day at a time.
//! - `localtime`: each region's local time (T-309): the zone table and a place's shift.
//! - `names`: station and line names from a real network, tidied (T-1442); on load and in `realsave`.
//! - `save`: the network part of a save (varints, mm deltas).
//! - `trace`: a real railway's line as the corners the track tool places (T-727c).
//! - `upgrades`: station upgrades (T-1281): their bits, prices and turning rules.
//! - `wasm`: the wasm-bindgen API for the clock worker.
//! - `bench`: synthetic network builder for tests (`#[cfg(test)]`).
//! - `world`: edit operations with inverses, undo/redo, dirty sets; what the clock worker owns.

mod addtrack;
#[cfg(test)]
pub mod bench;
pub mod boarding;
pub mod bridge;
pub mod building;
pub mod bus;
pub mod bundle_ways;
pub mod capacity;
pub mod circuit;
mod old_place;
pub mod compile;
pub mod complexes;
pub mod cost;
pub mod cross;
pub mod daily;
pub mod derived;
pub mod drawn;
pub mod ends;
pub mod ferry;
pub use crate::shared::frame;
pub mod gap_pass;
pub mod geom;
pub mod heights;
mod hover;
pub mod inactive;
pub mod invariants;
#[cfg(test)]
mod invariants_tests;
pub mod lateral;
pub mod legacy;
pub mod localtime;
pub mod loops;
pub mod lv;
pub mod move_train;
pub mod moves;
pub mod names;
pub mod net;
pub mod nudge;
pub mod overtake;
mod pair_walk;
pub mod passing;
pub mod params;
pub mod perdir;
pub mod places;
pub mod platgoal;
pub mod profile;
pub mod related;
pub mod roads;
pub mod ring;
pub mod runs;
pub mod save;
pub mod service;
pub mod shunt;
pub mod spacing;
pub mod stops;
pub mod stubturn;
pub mod throat;
pub mod timing;
pub mod span;
pub mod streets;
pub mod trace;
pub mod tracks;
pub mod upgrades;
pub mod vias;
pub mod ways;
/// The clock worker's API (T-051).
pub mod wasm;
pub mod world;

/// T-5813: how often each whole-world function did its work on this thread, so a test can hold an edit to a budget
/// that does not grow with stops, pairs or lines (thread-local: cargo runs tests side by side).
#[cfg(test)]
pub(crate) mod scans {
    use std::cell::{Cell, RefCell};
    use std::time::Instant;

    #[derive(Clone, Copy, Debug)]
    pub(crate) enum Scan { Complexes, AnyOneWay, SpreadAll, TotalCost, RouteCycle }
    pub(crate) const ALL: [Scan; 5] = [Scan::Complexes, Scan::AnyOneWay, Scan::SpreadAll, Scan::TotalCost, Scan::RouteCycle];

    #[derive(Clone, Copy, Debug, Default)]
    pub(crate) struct Step {
        pub(crate) name: &'static str,
        pub(crate) ms: f64,
        pub(crate) calls: u64,
        pub(crate) count: u64,
    }

    thread_local! {
        static COUNTS: [Cell<u32>; ALL.len()] = const { [const { Cell::new(0) }; ALL.len()] };
        static STEPS: RefCell<Vec<Step>> = const { RefCell::new(Vec::new()) };
    }

    pub(crate) fn note(s: Scan) {
        COUNTS.with(|c| c[s as usize].set(c[s as usize].get() + 1));
    }

    /// The counts since the last `take`, by `Scan as usize`, and zeroed.
    pub(crate) fn take() -> [u32; ALL.len()] {
        COUNTS.with(|c| std::array::from_fn(|i| c[i].replace(0)))
    }

    pub(crate) fn without_counting(proof: impl FnOnce()) {
        let (before, steps) = (take(), STEPS.with(|v| v.borrow().clone()));
        proof();
        STEPS.with(|v| *v.borrow_mut() = steps);
        COUNTS.with(|c| c.iter().zip(before).for_each(|(slot, n)| slot.set(n)));
    }

    pub(crate) fn start() -> Instant {
        Instant::now()
    }

    fn slot<'a>(steps: &'a mut Vec<Step>, name: &'static str) -> &'a mut Step {
        if let Some(i) = steps.iter().position(|s| s.name == name) {
            return &mut steps[i];
        }
        steps.push(Step { name, ms: 0.0, calls: 0, count: 0 });
        steps.last_mut().unwrap()
    }

    pub(crate) fn lap(t: &mut Instant, name: &'static str) {
        let now = Instant::now();
        let ms = now.duration_since(*t).as_secs_f64() * 1000.0;
        *t = now;
        STEPS.with(|v| {
            let mut v = v.borrow_mut();
            let s = slot(&mut v, name);
            s.ms += ms;
            s.calls += 1;
        });
    }

    pub(crate) fn count(name: &'static str, n: usize) {
        STEPS.with(|v| {
            let mut v = v.borrow_mut();
            let s = slot(&mut v, name);
            s.count += n as u64;
        });
    }

    pub(crate) struct Scope(&'static str, Instant);

    impl Drop for Scope {
        fn drop(&mut self) {
            let ms = self.1.elapsed().as_secs_f64() * 1000.0;
            STEPS.with(|v| {
                let mut v = v.borrow_mut();
                let s = slot(&mut v, self.0);
                s.ms += ms;
                s.calls += 1;
            });
        }
    }

    pub(crate) fn scope(name: &'static str) -> Scope {
        Scope(name, Instant::now())
    }

    /// The timed steps since the last `take_steps`, in first-seen order, and emptied.
    pub(crate) fn take_steps() -> Vec<Step> {
        STEPS.with(|v| std::mem::take(&mut *v.borrow_mut()))
    }
}

#[cfg(test)]
mod merc_tests;
#[cfg(test)]
mod slot_tests;
#[cfg(test)]
mod her_cases_tests;
#[cfg(test)]
mod hours_tests;
#[cfg(test)]
mod moves_tests;
#[cfg(test)]
mod gap_pass_tests;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod transition_tests;
#[cfg(test)]
mod lv_tests;

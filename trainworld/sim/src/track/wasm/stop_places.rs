//! Where a clicked stop goes on a rail line: its quickest place, then the next ones where that can't be built.

use super::lines::{slot_cand, tapped_stop};
use super::platforms::{choose_slots, Choice, Slots, StopPick};
use super::*;
use crate::track::complexes::ComplexesOnce;
use crate::track::net::{HopBounds, NewStop};
use crate::track::runs::{stops_closed, PathHint, RunStop, Runs};

#[cfg(test)]
thread_local! {
    /// How many of the next places a stop click tries can't be built.
    pub(super) static REFUSE_PLACES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// The places `station` can take on rail line `id`, `d`. Filling a place's runs in searches too, so each is filled in
/// only when asked for, and ruled out by its order alone where it can be.
pub(super) struct StopPlaces<'a> {
    net: &'a Network,
    id: u32,
    d: &'a LineData,
    no_pick: bool,
    cx: &'a ComplexesOnce,
    new: NewStop,
    pub(super) orders: Vec<Vec<u32>>,
    pub(super) filled: Vec<std::cell::OnceCell<Runs>>,
}

impl<'a> StopPlaces<'a> {
    pub(super) fn new(net: &'a Network, id: u32, d: &'a LineData, station: u32, no_pick: bool, cx: &'a ComplexesOnce) -> Self {
        let orders = super::route_search::slot_orders(&d.stops, station, d.balloon());
        let filled = vec![Default::default(); orders.len()];
        StopPlaces { net, id, d, no_pick, cx, new: NewStop { station, ways: new_ways(net, d, station, no_pick, cx) }, orders, filled }
    }

    /// The line's runs with the stop in place `i`.
    pub(super) fn runs(&self, i: usize) -> &Runs {
        self.filled[i].get_or_init(|| slot_cand(self.net, self.id, self.d, &self.orders[i], self.no_pick, self.cx))
    }

    pub(super) fn all(&self) -> impl Iterator<Item = &Runs> + '_ {
        (0..self.orders.len()).map(|i| self.runs(i))
    }

    /// Seconds no trip with the stop in each place can beat, 0 where unknown. None for a loop, whose stops alone don't
    /// tell: its ends may stand at another station of their complex, and it may be routed as an open line.
    pub(super) fn floors(&self) -> Option<Vec<f64>> {
        let (net, d) = (self.net, self.d);
        if !d.stops.first().is_some_and(|&s| net.joined(self.new.station, s)) {
            return Some(vec![0.0; self.orders.len()]);
        }
        // A stop the line passes one way, or makes at another station of its complex, may be no part of both ways.
        let both_ways = |s: u32| d.runs.iter().all(|r| r.iter().any(|x| x.node == s && x.serves == s));
        (!stops_closed(&d.stops)).then(|| self.orders.iter().map(|o| net.order_floor(self.id, o, both_ways, &self.new).unwrap_or(0.0)).collect())
    }

    /// The quickest place whose runs are not in `left_out`.
    pub(super) fn choose(&self, left_out: &[Runs], auto_xo: bool) -> Option<Choice> {
        HopBounds::scoped(self.net, || {
            let slots = Slots { n: self.orders.len(), runs: &|i| self.runs(i), floors: self.floors(), left_out };
            choose_slots(self.net, self.id, self.d, &slots, auto_xo, None, None)
        })
    }
}

/// Every way `autofill_in` may have line `d`'s runs stop for `station`, put in between two of its stops (`NewStop::ways`).
fn new_ways(net: &Network, d: &LineData, station: u32, no_pick: bool, cx: &ComplexesOnce) -> Vec<[Option<RunStop>; 2]> {
    let at = Some(RunStop::auto(station));
    if !net.node_ok(station) || !net.way_limited(station) {
        return vec![[at; 2]];
    }
    if !net.one_way_kept(station) {
        return vec![[None; 2]];
    }
    // At a one-way station the other run stops at its partner, but where the line has no use for one or another stop may
    // take it first. At a platform on one of two tracks it need not: where the way back alone goes by, on the wrong track,
    // only that run stops.
    let beside = |s: u32| net.complexes_in(cx).members(station).any(|m| m == s);
    let alone = !(d.exact || no_pick || d.stops.iter().copied().chain(d.runs.iter().flatten().map(|s| s.node)).any(beside));
    let partner = net.leg_heading(station).map(|h| h + std::f64::consts::PI)
        .filter(|&th| alone && !net.serves_heading(station, th))
        .and_then(|th| net.serving_members(station, th, &[], cx).first().map(|&m| RunStop { serves: station, ..RunStop::auto(m) }));
    vec![[at, partner], [partner, at]]
}

impl TrackApi {
    /// The runs that put `station` onto rail line `id` in its quickest place not in `left_out`, priced by `choose_slots` on
    /// the one router, and `StopPick::retried`; on failure, caches the nearest straight-line candidate so a click after
    /// hover does not re-search.
    pub(super) fn best_runs(&mut self, id: u32, d: &LineData, station: u32, no_pick: bool, cx: &ComplexesOnce, left_out: &[Runs]) -> Result<(Runs, bool), Option<Runs>> {
        let net = &self.w.net;
        if d.bus.is_some() || d.ferry.is_some() || !net.is_station(station) || net.trackless(station)
            || d.stops.contains(&station) || tapped_stop(net, d.runs.iter().flatten(), station, cx).is_some() {
            return Err(None);
        }
        if d.stops.is_empty() {
            let from = net.edit_from(id);
            let runs = crate::track::runs::autofill_in(net, &d.runs, &[station], d.one_way, PathHint::Search(from.see(net, d)), cx);
            return Ok((runs, false));
        }
        let turnbacks = self.turnbacks_enabled();
        let price = || {
            let places = StopPlaces::new(net, id, d, station, no_pick, cx);
            match places.choose(left_out, turnbacks) {
                Some((i, price, _, route)) => Ok(StopPick { runs: places.runs(i).clone(), price, route, retried: !left_out.is_empty() }),
                None => Err(self.nearest_runs(id, d, &places.all().cloned().collect::<Vec<_>>())),
            }
        };
        let answer = |pick: &Result<StopPick, Option<Runs>>| pick.as_ref().map(|p| (p.runs.clone(), p.retried)).map_err(Clone::clone);
        // (a retry follows the first place's trial, already taken back)
        if left_out.is_empty() && (!self.untried() || &d.runs != net.line_runs(id)) {
            return answer(&price());
        }
        let key = (id, station, no_pick, turnbacks);
        if let Some((_, pick)) = self.w.stop_memo.pick.as_ref().filter(|(k, _)| *k == key && left_out.is_empty()) {
            #[cfg(test)]
            if crate::track::net::bound_mode() == crate::track::net::Bound::Check && !pick.as_ref().is_ok_and(|p| p.retried) {
                let fresh = price();
                assert_eq!(
                    pick.as_ref().map(|p| (&p.runs, p.price.cost.key(), p.price.on_track)),
                    fresh.as_ref().map(|p| (&p.runs, p.price.cost.key(), p.price.on_track)),
                    "stale stop pick {key:?}"
                );
            }
            return answer(pick);
        }
        let pick = price();
        let out = answer(&pick);
        self.w.stop_memo.pick = Some((key, pick));
        out
    }

    /// Fallback when `best_runs` found no routing slot for `station`: refuse tram track, delegate `Some(runs)` to
    /// `finish_line_edit` (refusing one-way or committing unrouted), else `no_route`.
    pub(super) fn refuse_no_insert(&mut self, id: u32, d: &LineData, station: u32, fallback: Option<Runs>) -> u32 {
        if self.train_kept_off(&d.stops, station) {
            return self.refuse(Issue::TramTrack { line: id });
        }
        if let Some(runs) = fallback {
            let mut next = d.clone();
            next.runs = runs;
            return self.finish_line_edit(id, next, false, false, crossovers::EditKind::Add, Err(super::platforms::PlatReach::NoRoute));
        }
        if let Some(&anchor) = d.stops.iter().find(|&&s| self.w.net.tram_stop(s)).or_else(|| d.stops.first()) {
            return self.no_route(id, anchor, station);
        }
        self.refuse(Issue::LinePath { line: id })
    }

    /// `add_stop`: puts `station` in its quickest place (`best_runs`). On a running line, a place that can't be built is left
    /// out for the next quickest; where none of `STOP_PLACES_MAX` can, the stop goes in at the first without a route, as
    /// `finish_line_edit` does for any stop edit.
    pub(super) fn add_stop_with(&mut self, id: u32, station: u32, no_pick: bool, cx: &ComplexesOnce) -> u32 {
        use crossovers::EditKind::Add;
        let Some(before) = self.w.net.line_data(id) else { return self.refuse(Issue::NoSuchLine { line: id }) };
        if let Some(node) = self.no_track_stop(&before, &[station]) {
            return self.refuse(Issue::NoTrackStop { line: id, node });
        }
        let (runs, retried) = match self.best_runs(id, &before, station, no_pick, cx, &[]) {
            Ok(pick) => pick,
            Err(fallback) => return self.refuse_no_insert(id, &before, station, fallback),
        };
        let place = |runs: &Runs| LineData { runs: runs.clone(), ..before.clone() };
        let stands = |a: &Self, res: &Result<u32, super::platforms::PlatReach>| matches!(res, Ok(0)) || a.crossover_offer.is_some() || a.money_short.is_some();
        let commit = |a: &mut Self, runs: &Runs| {
            #[cfg(test)]
            if REFUSE_PLACES.get() > 0 {
                REFUSE_PLACES.set(REFUSE_PLACES.get() - 1);
                if let Some(dry) = a.dry.as_mut() {
                    dry.tried = true;
                }
                return Err(super::platforms::PlatReach::NoRoute);
            }
            a.commit_line_in(id, place(runs), vec![], Add, false, false)
        };
        self.issues.clear();
        let res = commit(self, &runs);
        if !(before.path.is_empty() || retried || stands(self, &res)) {
            let (issues, memo) = (std::mem::take(&mut self.issues), std::mem::take(&mut self.w.stop_memo));
            let mut left_out = vec![runs.clone()];
            while left_out.len() < crate::track::params::STOP_PLACES_MAX {
                let Ok((runs, _)) = self.best_runs(id, &before, station, no_pick, cx, &left_out) else { break };
                self.issues.clear();
                let res = commit(self, &runs);
                if stands(self, &res) {
                    return self.finish_line_edit(id, place(&runs), false, false, Add, res);
                }
                left_out.push(runs);
            }
            self.issues = issues;
            self.w.stop_memo = memo;
            if let Some((_, Ok(pick))) = &mut self.w.stop_memo.pick {
                pick.retried = true;
            }
        }
        self.finish_line_edit(id, place(&runs), false, false, Add, res)
    }
}

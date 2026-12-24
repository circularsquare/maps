//! Where a clicked stop goes on a rail line: its quickest place, then the next ones where that can't be built.

use super::lines::{slot_cand, tapped_stop};
use super::*;
use crate::track::complexes::ComplexesOnce;
use crate::track::runs::{PathHint, Runs};

#[cfg(test)]
thread_local! {
    /// How many of the next places a stop click tries can't be built.
    pub(super) static REFUSE_PLACES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

impl TrackApi {
    /// The runs that put `station` onto rail line `id` in its quickest place not in `left_out`, priced by `choose_slots` on
    /// the one router, and `StopPick::retried`; on failure, caches the nearest straight-line candidate so a click after
    /// hover does not re-search.
    pub(super) fn best_runs(&mut self, id: u32, d: &LineData, station: u32, no_pick: bool, cx: &ComplexesOnce, left_out: &[Runs]) -> Result<(Runs, bool), Option<Runs>> {
        use super::platforms::{choose_slots, Slots, StopPick};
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
        let price = || crate::track::net::HopBounds::scoped(net, || {
            let orders = super::route_search::slot_orders(&d.stops, station, d.balloon());
            let places: Vec<std::cell::OnceCell<Runs>> = vec![Default::default(); orders.len()];
            let runs = |i: usize| places[i].get_or_init(|| slot_cand(net, id, d, &orders[i], no_pick, cx));
            // Filling a place's runs in searches too, so each is ruled out by its order alone where it can be. A stop the
            // line passes one way, or makes at another station of its complex, may be no part of both ways.
            let joined = net.joined(station, d.stops[0]);
            let both_ways = |s: u32| !d.stops.contains(&s) || d.runs.iter().all(|r| r.iter().any(|x| x.node == s && x.serves == s));
            let floors = orders.iter().map(|o| if joined { net.order_floor(id, o, both_ways).unwrap_or(0.0) } else { 0.0 }).collect();
            match choose_slots(net, id, d, &Slots { n: orders.len(), runs: &runs, floors: Some(floors), left_out }, turnbacks, None, None) {
                Some((i, _, _, price, route)) => Ok(StopPick { runs: runs(i).clone(), price, route, retried: !left_out.is_empty() }),
                None => Err(self.nearest_runs(id, d, &(0..orders.len()).map(|i| runs(i).clone()).collect::<Vec<_>>())),
            }
        });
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
                    pick.as_ref().map(|p| (&p.runs, p.price.key())),
                    fresh.as_ref().map(|p| (&p.runs, p.price.key())),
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
    /// out for the next quickest; where none of `STOP_PLACES_MAX` can, the click is refused, for the first one's reason if
    /// it has one, and the line runs on.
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
        if before.path.is_empty() || stands(self, &res) {
            return self.finish_line_edit(id, place(&runs), false, false, Add, res);
        }
        if !retried {
            let (issues, memo) = (std::mem::take(&mut self.issues), std::mem::take(&mut self.w.stop_memo));
            let mut left_out = vec![runs];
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
        match res {
            Ok(code) if !self.issues.is_empty() => code,
            _ => self.refuse_no_insert(id, &before, station, None),
        }
    }
}

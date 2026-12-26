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
    cx: &'a ComplexesOnce,
    new: NewStop,
    /// For a one-way station on an open line, each interior place is two candidates (run 0 or run 1) built directly
    /// from `d.runs` without `autofill_in`; `None` for ends or other stations.
    run_of: Vec<Option<usize>>,
    pub(super) orders: Vec<Vec<u32>>,
    pub(super) filled: Vec<std::cell::OnceCell<Runs>>,
}

impl<'a> StopPlaces<'a> {
    pub(super) fn new(net: &'a Network, id: u32, d: &'a LineData, station: u32, cx: &'a ComplexesOnce) -> Self {
        let raw_orders = super::route_search::slot_orders(&d.stops, station, d.balloon());
        let one_way_open = !d.exact
            && !stops_closed(&d.stops)
            && d.stops.len() >= 2
            && !d.runs[1].is_empty()
            && net.one_way_station(station)
            && net.one_way_kept(station);
        let (orders, run_of) = if one_way_open {
            let mut orders = Vec::with_capacity(raw_orders.len() * 2);
            let mut run_of = Vec::with_capacity(raw_orders.len() * 2);
            for o in raw_orders {
                let is_end = o.first() == Some(&station) || o.last() == Some(&station);
                if is_end {
                    orders.push(o);
                    run_of.push(None);
                } else {
                    orders.push(o.clone());
                    run_of.push(Some(0));
                    orders.push(o);
                    run_of.push(Some(1));
                }
            }
            (orders, run_of)
        } else {
            let n = raw_orders.len();
            (raw_orders, vec![None; n])
        };
        let filled = vec![Default::default(); orders.len()];
        StopPlaces { net, id, d, cx, new: NewStop { station, ways: new_ways(net, station) }, run_of, orders, filled }
    }

    /// The line's runs with the stop in place `i`.
    pub(super) fn runs(&self, i: usize) -> &Runs {
        self.filled[i].get_or_init(|| match self.run_of[i] {
            Some(r) => insert_one_way(self.d, &self.orders[i], self.new.station, r),
            None => slot_cand(self.net, self.id, self.d, &self.orders[i], self.cx),
        })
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
        let at = Some(RunStop::auto(self.new.station));
        (!stops_closed(&d.stops)).then(|| {
            self.orders.iter().zip(&self.run_of).map(|(o, &r)| {
                let single;
                let new_stop = match r {
                    Some(0) => { single = NewStop { station: self.new.station, ways: vec![[at, None]] }; &single }
                    Some(_) => { single = NewStop { station: self.new.station, ways: vec![[None, at]] }; &single }
                    None => &self.new,
                };
                net.order_floor(self.id, o, both_ways, new_stop).unwrap_or(0.0)
            }).collect()
        })
    }

    /// The quickest place whose runs are not in `left_out`.
    pub(super) fn choose(&self, left_out: &[Runs], auto_xo: bool) -> Option<Choice> {
        HopBounds::scoped(self.net, || {
            let slots = Slots { n: self.orders.len(), runs: &|i| self.runs(i), floors: self.floors(), left_out };
            choose_slots(self.net, self.id, self.d, &slots, auto_xo, None, None)
        })
    }
}

/// Insert `station` as an Auto stop into `d.runs[r]` at the position `order` puts it in.
fn insert_one_way(d: &LineData, order: &[u32], station: u32, r: usize) -> Runs {
    let k = order.iter().position(|&s| s == station).unwrap_or(1);
    let mut runs = d.runs.clone();
    let pos = runs[r].iter().position(|s| {
        d.stops.iter().position(|&x| x == s.serves).is_some_and(|i| if r == 0 { i >= k } else { i < k })
    }).unwrap_or(runs[r].len());
    runs[r].insert(pos, RunStop::auto(station));
    runs
}

/// Insert `station` into whichever stored lap of a closed loop passes it at a usable platform (`path_stands`).
fn loop_lap_insert(net: &Network, d: &LineData, station: u32) -> Option<Runs> {
    if d.exact || d.balloon() || !stops_closed(&d.stops) || d.runs[1].is_empty() {
        return None;
    }
    let back = d.back.as_ref().map_or(&[][..], |b| b.path.as_slice());
    let mut runs = d.runs.clone();
    let mut added = 0;
    let stands = crate::track::runs::both_stands(&d.runs, d.one_way);
    for (r, p) in [(0, d.path.as_slice()), (1, back)] {
        if runs[r].len() < 2 || p.is_empty() || !net.path_runs(p) || !crate::track::runs::path_stands(net, p, station) {
            continue;
        }
        let own: Vec<u32> = runs[r].iter().map(|s| s.node).collect();
        let sn = net.stop_nodes_for(p, &own);
        let turns = net.stop_turns(&sn, p);
        let rules = crate::track::net::StopRules { vias: &d.vias, run: r as u8, ..crate::track::net::StopRules::NONE };
        let Some((at, _)) = net.match_rows(&sn.nodes, &own, &stands, &turns, rules, &sn.arr) else {
            continue;
        };
        if let Some(gap) = (0..own.len() - 1).find(|&g| {
            own[g] != station
                && own[g + 1] != station
                && sn.nodes.get(at[g] + 1..at[g + 1]).is_some_and(|mid| mid.contains(&station))
        }) {
            runs[r].insert(gap + 1, RunStop::auto(station));
            added += 1;
        }
    }
    (added == 2 || added == 1 && net.one_way_station(station)).then_some(runs)
}

/// Every way `autofill_in` may have a line's runs stop for `station`, put in between two of its stops (`NewStop::ways`).
fn new_ways(net: &Network, station: u32) -> Vec<[Option<RunStop>; 2]> {
    let at = Some(RunStop::auto(station));
    if !net.one_way_station(station) {
        return vec![[at; 2]];
    }
    if !net.one_way_kept(station) {
        return vec![[None; 2]];
    }
    vec![[at, None], [None, at]]
}

impl TrackApi {
    /// The runs that put `station` onto rail line `id` in its quickest place not in `left_out`, priced by `choose_slots` on
    /// the one router, and `StopPick::retried`; on failure, caches the nearest straight-line candidate so a click after
    /// hover does not re-search.
    pub(super) fn best_runs(&mut self, id: u32, d: &LineData, station: u32, cx: &ComplexesOnce, left_out: &[Runs]) -> Result<(Runs, bool), Option<Runs>> {
        let net = &self.w.net;
        if d.bus.is_some() || d.ferry.is_some() || !net.is_station(station) || net.trackless(station)
            || d.stops.contains(&station) || tapped_stop(net, d.runs.iter().flatten(), station).is_some() {
            return Err(None);
        }
        if net.one_way_station(station) {
            if let Some(runs) = crate::track::runs::stand_in_to_stop(&d.runs, station) {
                return Ok((runs, false));
            }
        }
        if let Some(runs) = loop_lap_insert(net, d, station) {
            return Ok((runs, false));
        }
        if d.stops.is_empty() {
            let from = net.edit_from(id);
            let runs = crate::track::runs::autofill_in(net, &d.runs, &[station], d.one_way, PathHint::Search(from.see(net, d)), cx);
            return Ok((runs, false));
        }
        let turnbacks = self.turnbacks_enabled();
        let price = || {
            let places = StopPlaces::new(net, id, d, station, cx);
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
        let key = (id, station, turnbacks);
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
    pub(super) fn add_stop_with(&mut self, id: u32, station: u32, cx: &ComplexesOnce) -> u32 {
        use crossovers::EditKind::Add;
        use super::order_table::OneWayPlace;
        let Some(before) = self.w.net.line_data(id) else { return self.refuse(Issue::NoSuchLine { line: id }) };
        if let Some(node) = self.no_track_stop(&before, &[station]) {
            return self.refuse(Issue::NoTrackStop { line: id, node });
        }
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
        // A one-way station no train of an open line passes is placed by hop times: no floor rules enough places out.
        // Where they give no place that can be built, every place is priced, as for any other station.
        if !before.stops.contains(&station)
            && tapped_stop(&self.w.net, before.runs.iter().flatten(), station).is_none()
            && crate::track::runs::stand_in_to_stop(&before.runs, station).is_none()
        {
            for p in super::order_table::unpassed_one_way_places(&self.w.net, id, &before, station, self.turnbacks_enabled()).into_iter().take(2) {
                let runs = match p {
                    OneWayPlace::Mid(r) => {
                        // Between two stops the click tells where the line goes, not the hover (E25), also after an
                        // end was tried and refused.
                        if let Some(dry) = self.dry.as_mut() {
                            dry.tried = false;
                            self.issues.clear();
                            self.last_click_tier = (-1.0, -1.0);
                            return 0;
                        }
                        r
                    }
                    OneWayPlace::End(front) => {
                        let mut order = before.stops.clone();
                        if front { order.insert(0, station); } else { order.push(station); }
                        slot_cand(&self.w.net, id, &before, &order, cx)
                    }
                };
                self.issues.clear();
                let res = commit(self, &runs);
                if stands(self, &res) {
                    return self.finish_line_edit(id, place(&runs), false, false, Add, res);
                }
            }
        }
        let (runs, retried) = match self.best_runs(id, &before, station, cx, &[]) {
            Ok(pick) => pick,
            Err(fallback) => return self.refuse_no_insert(id, &before, station, fallback),
        };
        self.issues.clear();
        let res = commit(self, &runs);
        if !(before.path.is_empty() || retried || stands(self, &res)) {
            let (issues, memo) = (std::mem::take(&mut self.issues), std::mem::take(&mut self.w.stop_memo));
            let mut left_out = vec![runs.clone()];
            while left_out.len() < crate::track::params::STOP_PLACES_MAX {
                let Ok((runs, _)) = self.best_runs(id, &before, station, cx, &left_out) else { break };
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

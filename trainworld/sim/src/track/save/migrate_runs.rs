//! T-5416: load-time migration of pre-level-72 saves (without `LRS1`) into `Network::line_runs`.
//! Runs once from `TrackWorld::reload_with` right after `keep_backs`, before `merge_old_stations`.

use crate::track::net::{EXACT_ONLY, Network, PathEntry, Pin, RunStop, Runs, StopRules};
use crate::track::runs::stops_closed;

impl Network {
    /// Derive stored `RunStop` entries for one run from its routed `stops` and `path`
    /// (load-only helper moved from `net/paths.rs`); `came_in` the hop its train came in on at its first stop.
    pub(crate) fn derive_run_exact_stops(&self, stops: &[u32], path: &[PathEntry], rules: StopRules, pin: Pin, picks: &[(u32, u32)], came_in: Option<PathEntry>) -> Vec<RunStop> {
        let serves_of = |node: u32| picks.iter().find(|x| x.1 == node).map_or(node, |x| x.0);
        if stops.is_empty() {
            return vec![];
        }
        if path.is_empty() {
            return stops
                .iter()
                .copied()
                .filter(|&s| self.node_ok(s))
                .map(|s| {
                    let serves = serves_of(s);
                    if let Some(&(_, side, place)) = rules.plats.iter().find(|x| x.0 == s && x.1 < 2) {
                        RunStop { node: s, side, place: Some(place), pin, serves }
                    } else if let Some(side) = self.one_stop_side(rules.ones, s) {
                        let place = self.by_track(s).then(|| self.side_places(s, side).first().copied()).flatten();
                        RunStop { node: s, side, place, pin, serves }
                    } else {
                        RunStop { node: s, side: EXACT_ONLY, place: None, pin, serves }
                    }
                })
                .collect();
        }
        let sn = self.stop_nodes_for(path, stops);
        let Some((at, stopped)) = self.match_run(&sn.nodes, stops, &self.stop_turns(&sn, path), rules, &sn.arr) else {
            return stops
                .iter()
                .copied()
                .filter(|&s| self.node_ok(s))
                .map(|s| RunStop { node: s, side: EXACT_ONLY, place: None, pin, serves: serves_of(s) })
                .collect();
        };
        let mut out = Vec::with_capacity(stops.len());
        for (j, &s) in stops.iter().enumerate() {
            if !self.node_ok(s) || !stopped[j] {
                continue;
            }
            let serves = serves_of(s);
            let k = if j + 1 == stops.len() && stops.len() >= 2 && sn.nodes.last() == Some(&s) {
                sn.nodes.len() - 1
            } else {
                at[j]
            };
            if k == 0 {
                let stand = self.start_stand(came_in, path);
                let side = self.one_stop_side(rules.ones, s).or(stand.map(|x| x.0));
                // (a train that runs on past its end to turn stands where it arrived, though it leaves by the other side)
                let stands = self.arrive_stand(came_in, s).is_some() || self.first_stop_point(s, path[0]).is_some();
                if self.by_track(s) {
                    if !stands {
                        continue;
                    }
                    let place = stand.and_then(|x| x.1);
                    out.push(RunStop { node: s, side: side.unwrap_or(EXACT_ONLY), place, pin, serves });
                } else {
                    if !stands && self.one_side(s).is_some() {
                        continue;
                    }
                    out.push(RunStop { node: s, side: side.unwrap_or(EXACT_ONLY), place: None, pin, serves });
                }
            } else {
                let pin_e = sn.arr[k - 1];
                let side = self.arrive_side(pin_e);
                if self.one_stop_side(rules.ones, s).is_some_and(|w| side != Some(w)) {
                    continue;
                }
                if self.by_track(s) {
                    let Some(sd) = side else { continue };
                    let Some(place) = self.track_of(pin_e).and_then(|t| self.arrive_place(s, sd, t)) else { continue };
                    out.push(RunStop { node: s, side: sd, place: Some(place), pin, serves });
                } else {
                    if side.is_some_and(|sd| self.one_side(s).is_some_and(|w| w != sd)) {
                        continue;
                    }
                    out.push(RunStop { node: s, side: side.unwrap_or(EXACT_ONLY), place: None, pin, serves });
                }
            }
        }
        out
    }

    /// Derive `[run0, run1]` `RunStop` lists for live rail line `l` from its legacy `stops`/`path`/`back`/`ones`/`picks`/`plats`.
    /// A simple line's one-way stops the player set (`ones`) become the Pinned stop of the run that keeps them.
    fn derive_legacy_runs(&self, l: u32, pin: Pin) -> Runs {
        let mut runs = self.derive_legacy_runs_raw(l, pin);
        if pin == Pin::Auto {
            for &(st, sd) in self.line_rules(l).ones {
                let has = [0, 1].map(|r| runs[r].iter().any(|x| x.serves == st));
                if sd >= 2 || has[0] == has[1] || !self.can_one_stop(st) {
                    continue;
                }
                for x in runs[if has[0] { 0 } else { 1 }].iter_mut().filter(|x| x.serves == st) {
                    (x.side, x.place, x.pin) = (sd, None, Pin::Pinned);
                }
            }
        }
        runs
    }

    fn derive_legacy_runs_raw(&self, l: u32, pin: Pin) -> Runs {
        let (stops, path, rules, picks) = (self.line_stops(l), self.line_path(l), self.line_rules(l), self.line_picks(l));
        if path.is_empty() {
            let mut r0 = self.derive_run_exact_stops(stops, path, rules.for_run(0), pin, picks, None);
            let once = self.line_one_way[l as usize] || stops_closed(stops) || stops.len() < 2;
            let mut r1 = if once {
                vec![]
            } else {
                stops
                    .iter()
                    .rev()
                    .copied()
                    .filter(|&s| self.node_ok(s))
                    .map(|s| {
                        let r0_side = r0.iter().find(|x| x.node == s).map(|x| x.side).unwrap_or(EXACT_ONLY);
                        let rev_plat = rules.plats.iter().find(|x| x.0 == s && x.1 < 2 && x.1 != r0_side);
                        if let Some(&(_, side, place)) = rev_plat {
                            RunStop { node: s, side, place: Some(place), pin, serves: s }
                        } else {
                            RunStop { node: s, side: EXACT_ONLY, place: None, pin, serves: s }
                        }
                    })
                    .collect()
            };
            // Drop each `ones` station from the run its side doesn't arrive on (keep in run 0 by default).
            if !r1.is_empty() {
                for &(st, sd) in rules.ones {
                    if sd < 2 {
                        let r0_has = r0.iter().any(|x| x.node == st && x.side == sd);
                        if r0_has {
                            r1.retain(|x| x.node != st);
                        } else {
                            r0.retain(|x| x.node != st);
                            if let Some(x) = r1.iter_mut().find(|x| x.node == st) {
                                x.side = sd;
                                if x.place.is_none() && self.by_track(st) {
                                    x.place = self.side_places(st, sd).first().copied();
                                }
                            }
                        }
                    }
                }
            }
            return [r0, r1];
        }
        let fwd_stops = (!picks.is_empty()).then(|| self.way_stops(stops, path, rules, picks).map(|(fwd, _)| fwd)).flatten();
        let back = (!self.runs_once(l, stops, path)).then(|| self.back_run(l)).flatten();
        let run0 = self.derive_run_exact_stops(fwd_stops.as_deref().unwrap_or(stops), path, rules.for_run(0), pin, picks, back.as_ref().and_then(|b| b.1.last().copied()));
        let run1 = match back {
            Some((own, b)) => self.derive_run_exact_stops(&own, &b, rules.for_run(1), pin, picks, path.last().copied()),
            None => vec![],
        };
        [run0, run1]
    }

    /// T-5416: populate `line_runs` once on load for every rail line decoded without `LRS1`.
    /// - Exact with `LXS2`: already populated by `decode.rs` with `Pin::Pinned`, skipped here.
    /// - Exact with only `LXS1`: derived and marked `Pin::Pinned`.
    /// - Simple: derived and marked `Pin::Auto`, preserving saved `plats` and `picks` (`serves`).
    ///
    /// T-5533: a save from before full cycles (`cycle_lenient`) holds the runs its own build derived; where an exact
    /// line's stops no longer stand where its path stops (I2: a run-on end stored as the side it leaves by, before
    /// T-5467), they are derived again as above. Auto stops follow the path in the load's settle pass.
    pub fn migrate_runs(&mut self) {
        for l in 0..self.line_count() as u32 {
            let i = l as usize;
            if !self.line_ok(l) || self.is_bus(l) || self.is_ferry(l) || self.line_stops(l).is_empty() {
                continue;
            }
            let stored = !self.line_runs[i][0].is_empty() || !self.line_runs[i][1].is_empty();
            if stored && !(self.cycle_lenient && self.line_exact[i] && self.stops_off_path(l)) {
                continue;
            }
            // (an exact line's one-way stops are a view of its runs, `refresh_line_views`: the stale runs' go with them)
            if stored {
                self.line_ones[i].clear();
            }
            let pin = if self.line_exact[i] { Pin::Pinned } else { Pin::Auto };
            self.line_runs[i] = self.derive_legacy_runs(l, pin);
        }
        self.refresh_line_views();
    }
}

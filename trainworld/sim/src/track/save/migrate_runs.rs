//! T-5416 / T-5677: load-time migration of pre-level-72 saves from `load_table` into `line_runs`, before `keep_backs`.

use crate::track::net::{EXACT_ONLY, LineData, Network, PathEntry, Pin, RoutedBack, RunStop, Runs, SavedStops, StopRules};
use crate::track::runs::{has_unserved, serve_unserved, stops_at, stops_closed};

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
                        RunStop { node: s, side, place: Some(place), pin, one: false, serves }
                    } else if let Some(side) = self.one_stop_side(rules.ones, s) {
                        let place = self.by_track(s).then(|| self.side_places(s, side).first().copied()).flatten();
                        RunStop { node: s, side, place, pin, one: false, serves }
                    } else {
                        RunStop { node: s, side: EXACT_ONLY, place: None, pin, one: false, serves }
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
                .map(|s| RunStop { node: s, side: EXACT_ONLY, place: None, pin, one: false, serves: serves_of(s) })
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
                    out.push(RunStop { node: s, side: side.unwrap_or(EXACT_ONLY), place, pin, one: false, serves });
                } else {
                    if !stands && self.one_side(s).is_some() {
                        continue;
                    }
                    out.push(RunStop { node: s, side: side.unwrap_or(EXACT_ONLY), place: None, pin, one: false, serves });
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
                    out.push(RunStop { node: s, side: sd, place: Some(place), pin, one: false, serves });
                } else {
                    if side.is_some_and(|sd| self.one_side(s).is_some_and(|w| w != sd)) {
                        continue;
                    }
                    out.push(RunStop { node: s, side: side.unwrap_or(EXACT_ONLY), place: None, pin, one: false, serves });
                }
            }
        }
        out
    }

    /// Derive `[run0, run1]` for rail line `l` from `saved` stop blocks, plus any passing partner return when none was stored.
    /// R49 excludes only the ends, even when both ends are the same station.
    fn derive_legacy_runs(&self, l: u32, pin: Pin, saved: &SavedStops) -> (Runs, Option<RoutedBack>) {
        let stops = self.line_stops(l);
        let ones: Vec<(u32, u8)> = saved
            .ones
            .iter()
            .copied()
            .filter(|&(st, _)| stops.windows(3).any(|w| w[1] == st) && self.one_stop_side(&saved.ones, st).is_some())
            .collect();
        let mut view = SavedStops { ones, plats: saved.plats.clone(), picks: saved.picks.clone() };
        let (mut runs, offered) = self.derive_legacy_runs_raw(l, pin, &view);
        if pin == Pin::Auto {
            for &(st, sd) in &view.ones {
                let has = [0, 1].map(|r| runs[r].iter().any(|x| x.serves == st));
                if sd >= 2 || has[0] == has[1] || !self.can_one_stop(st) { continue; }
                for x in runs[if has[0] { 0 } else { 1 }].iter_mut().filter(|x| x.serves == st) {
                    (x.side, x.place, x.one) = (sd, None, true);
                }
            }
        }
        if let Some(ref b) = offered {
            // Rejecting the partner here would discard the migrated return before reload can repair it.
            if pin == Pin::Auto && has_unserved(&runs, stops) {
                // The return makes these now, so the old one-way marks that kept it from them go.
                view.ones.retain(|x| stops_at(&runs, x.0));
                serve_unserved(&mut runs, stops);
            }
            let rules = StopRules { ones: &view.ones, plats: &saved.plats, vias: self.line_vias(l), line: Some(l), run: 0 };
            if self.check_route_with(l, stops, self.line_path(l), false, Some(b), rules, &runs).is_err() {
                runs[1].clear();
                return (runs, None);
            }
        }
        (runs, offered)
    }

    fn derive_legacy_runs_raw(&self, l: u32, pin: Pin, saved: &SavedStops) -> (Runs, Option<RoutedBack>) {
        let (stops, path) = (self.line_stops(l), self.line_path(l));
        let rules = StopRules { ones: &saved.ones, plats: &saved.plats, vias: self.line_vias(l), line: Some(l), run: 0 };
        let picks = saved.picks.as_slice();
        if path.is_empty() {
            let mut r0 = self.derive_run_exact_stops(stops, path, rules.for_run(0), pin, picks, None);
            let once = stops_closed(stops) || stops.len() < 2;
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
                            RunStop { node: s, side, place: Some(place), pin, one: false, serves: s }
                        } else {
                            RunStop { node: s, side: EXACT_ONLY, place: None, pin, one: false, serves: s }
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
            return ([r0, r1], None);
        }
        let way = (!picks.is_empty()).then(|| self.way_stops(stops, path, rules, picks)).flatten();
        let fwd_nodes: &[u32] = way.as_ref().map_or(stops, |(f, _)| f.as_slice());
        let bwd_nodes: Vec<u32> = way.as_ref().map_or_else(|| stops.iter().rev().copied().collect(), |(_, b)| b.iter().rev().copied().collect());
        let (back, from_partner) = if self.runs_once(l, stops, path) {
            (None, false)
        } else if let Some((s, p)) = self.back_run(l) {
            (Some(RoutedBack { stops: s, path: p }), false)
        } else if let Some(b) = self.partner_offer(l, stops, path, rules, [fwd_nodes, &bwd_nodes]) {
            (Some(b), true)
        } else {
            (None, false)
        };
        let run0 = self.derive_run_exact_stops(fwd_nodes, path, rules.for_run(0), pin, picks, back.as_ref().and_then(|b| b.path.last().copied()));
        let run1 = back.as_ref().map_or_else(Vec::new, |b| self.derive_run_exact_stops(&b.stops, &b.path, rules.for_run(1), pin, picks, path.last().copied()));
        ([run0, run1], if from_partner { back } else { None })
    }

    /// 0.4 served a middle stop on one-way track (`leg_stop`) once a round trip, by the run along its track, and stored no
    /// mark. Mark it now, or `autofill_in` gives the other run a platform of the complex.
    pub(crate) fn keep_leg_stops(&self, d: &mut LineData) {
        let [first, middle @ .., last] = &d.stops[..] else { return };
        for &st in middle.iter().filter(|&s| s != first && s != last && self.leg_stop(*s)) {
            let own = usize::from(!self.path_serves(&d.path, st, &[]));
            let mut kept = false;
            for x in d.circuit.run_mut(own).iter_mut().filter(|x| x.node == st && x.serves == st) {
                (x.one, kept) = (true, true);
            }
            if kept {
                d.circuit.update_runs(|runs| runs[1 - own].retain(|x| x.serves != st));
            }
        }
    }

    /// T-5416 / T-5677: take `load_table` and populate `line_runs` for every rail line decoded without `LRS1` (and
    /// lenient exact lines whose stops are off path, T-5533). Returns `(line_id, saved)` for every line migrated
    /// without stored runs.
    pub fn migrate_runs(&mut self) -> Vec<(u32, SavedStops)> {
        let table = std::mem::take(&mut self.load_table);
        let empty = SavedStops::default();
        let mut migrated = vec![];
        for l in 0..self.line_count() as u32 {
            let i = l as usize;
            if !self.line_ok(l) || self.is_bus(l) || self.is_ferry(l) || self.line_stops(l).is_empty() { continue; }
            let stored = !self.line_circuit[i].runs()[0].is_empty() || !self.line_circuit[i].runs()[1].is_empty();
            if stored && !(self.cycle_lenient && self.line_exact[i] && self.stops_off_path(l)) { continue; }
            let pin = if self.line_exact[i] { Pin::Pinned } else { Pin::Auto };
            let own;
            let saved = if stored {
                own = SavedStops { ones: vec![], picks: crate::track::runs::picks_of(self.line_circuit[i].runs()), plats: self.line_plats[i].clone() };
                &own
            } else {
                table.lines.get(i).unwrap_or(&empty)
            };
            let (mut runs, offered) = self.derive_legacy_runs(l, pin, saved);
            crate::track::runs::share_ends(&mut runs, self.line_kind[i]);
            self.set_line_runs(i as u32, runs);
            if offered.is_some() { self.line_back[i] = offered; }
            migrated.push((l, saved.clone()));
        }
        self.refresh_line_views();
        migrated
    }
}

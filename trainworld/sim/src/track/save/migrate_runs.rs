//! T-5416 / T-5677: load-time migration of pre-level-72 saves from `load_table` into `line_runs`, before `keep_backs`.

use crate::track::circuit::{find_hop, laps_with, passed_before, Circuit, Ground};
use crate::track::net::{run_stop_nodes, EXACT_ONLY, LineData, Network, PathEntry, Pin, RoutedBack, RunStop, Runs, SavedStops, StopRules, View};
use crate::track::runs::{autofill, has_unserved, serve_unserved, stops_at, stops_closed, PathHint, Stand};
use crate::track::vias::{listed_stops, TrackSpot};

/// A waypoint as a save has it (`LRW1`, `LRW2`): after row `row` of the list its run shows (`listed_stops`), which can hold
/// stops only the other run makes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SavedVia {
    pub run: u8,
    pub row: u32,
    /// The stops of that row and the next. Loading can take stops off, and then the row says nothing.
    pub stops: (u32, u32),
    pub spot: TrackSpot,
}

/// Waypoints of saves, until each has its place in the line's own lists.
impl Network {
    /// The hop of its run's own stops that `v` of `d` is in. None on a run without stops yet.
    pub(crate) fn own_hop(&self, d: &LineData, v: &SavedVia) -> Option<usize> {
        let r = usize::from(v.run);
        let own = &d.circuit.runs()[r];
        if own.len() < 2 {
            return None;
        }
        let rows = self.service_table(d, r).1;
        if rows.len() != listed_stops(&d.stops, d.back.as_ref(), r).len() {
            return Some(self.hop_of_stops(own, v));
        }
        Some(rows.iter().take(v.row as usize + 1).filter(|r| !r.is_empty()).last().map_or(0, |r| r.end - 1).min(own.len() - 2))
    }

    fn hop_of_stops(&self, run: &[RunStop], v: &SavedVia) -> usize {
        let stops: Vec<u32> = run.iter().map(|s| s.node).collect();
        let found = find_hop(&stops, (Some(v.stops.0), Some(v.stops.1)), v.row as usize);
        let side = |k: usize| self.added(&v.spot, stops[k], stops[k + 1]);
        let now = if passed_before(&[(side(found.first), side(found.last))]) == 1 { found.first } else { found.last };
        let old = crate::track::old_place::hop_between(self, &stops, &v.spot, v.stops, v.row as usize);
        let neither = !stops.contains(&v.stops.0) && !stops.contains(&v.stops.1);
        if neither || now != old {
            crate::track::old_place::say(format!("{}\t{:?} row {} in {stops:?}: old {old} new {now}", if neither { "NEITHER" } else { "SAVED" }, v.stops, v.row));
        }
        now
    }

    /// `d`'s lists with the waypoints `saved`, and those whose run has no stops yet: they wait at its start.
    fn with_saved(&self, d: &LineData, saved: Vec<SavedVia>) -> (Circuit, Vec<SavedVia>) {
        let hops: Vec<Option<usize>> = saved.iter().map(|v| self.own_hop(d, v)).collect();
        let vias = saved.iter().zip(&hops).map(|(v, hop)| (usize::from(v.run), hop.unwrap_or(0), v.spot));
        let circuit = Circuit::of(laps_with(d.circuit.runs(), vias));
        (circuit, saved.into_iter().zip(hops).filter(|x| x.1.is_none()).map(|x| x.0).collect())
    }

    /// Put the waypoints of a decoded save into their lines' lists. Once, when the lines' runs are known and before any line
    /// is written. Those whose run is still to be filled stay in the table too, for `place_waiting`.
    pub(crate) fn own_vias(&mut self) {
        for (l, saved) in std::mem::take(&mut self.load_table.vias) {
            let Some(d) = self.line_data(l) else { continue };
            let (circuit, waiting) = self.with_saved(&d, saved);
            self.line_circuit[l as usize] = circuit;
            if !waiting.is_empty() {
                self.load_table.vias.insert(l, waiting);
            }
        }
    }

    /// Put line `l`'s waypoints that waited for their run's stops between the two they were saved between, now that `d` has
    /// that run.
    pub(crate) fn place_waiting(&self, l: u32, d: &mut LineData) {
        for v in self.load_table.vias.get(&l).into_iter().flatten() {
            let r = usize::from(v.run);
            if d.circuit.runs()[r].len() < 2 {
                continue;
            }
            let hop = self.hop_of_stops(&d.circuit.runs()[r], v);
            let Some(k) = d.circuit.all_vias().position(|x| (x.0, x.2) == (r, v.spot)) else { continue };
            d.circuit.remove_via(k);
            let behind = d.circuit.vias(r).filter(|x| x.0 == hop).count();
            d.circuit.insert_via(r, hop, behind, v.spot);
        }
    }

    /// `place_waiting` for every line whose run has its stops by now.
    pub(crate) fn place_filled(&mut self) {
        for l in self.load_table.vias.keys().copied().collect::<Vec<_>>() {
            let Some(mut d) = self.line_data(l) else { continue };
            self.place_waiting(l, &mut d);
            self.line_circuit[l as usize] = d.circuit;
            let runs = self.line_circuit[l as usize].runs();
            self.load_table.vias.get_mut(&l).unwrap().retain(|v| runs[usize::from(v.run)].len() < 2);
        }
        self.load_table.vias.retain(|_, waiting| !waiting.is_empty());
    }

    /// Give the lines of a clip whose waypoints wait their runs now, by the rule that fills a pasted line without any
    /// (`set_line_with_service`).
    pub(crate) fn fill_waiting(&mut self) {
        for l in self.load_table.vias.keys().copied().collect::<Vec<_>>() {
            if self.line_runs(l).iter().all(Vec::is_empty) {
                let Some(d) = self.line_data(l) else { continue };
                let runs = autofill(self, &[vec![], vec![]], &d.stops, d.one_way, PathHint::Search(View::Planned.into()));
                self.set_line_runs(l, runs);
            }
        }
        self.place_filled();
    }

    /// Where a run's stored path `p`, at its own stops `st` at path indices `at`, passes waypoint `v` on its own track, the
    /// run shunting `e` m in: the entry and the hop, of several the likest to its hop `idx` between `pair`.
    fn via_in_run(&self, v: &TrackSpot, pair: (u32, u32), idx: usize, e: f64, st: &[u32], p: &[PathEntry], at: &[usize]) -> Option<(usize, usize)> {
        if st.len() < 2 {
            return None;
        }
        let hop_of = |i: usize| (0..st.len() - 1).rev().find(|&k| at[k] <= i).unwrap_or(0);
        (0..p.len()).filter(|&i| self.via_hits(v.hop_via(), e, st, p, i)).map(|i| (i, hop_of(i))).min_by_key(|&(_, k)| {
            let same = (st[k], st[k + 1]) == pair;
            let d = k.abs_diff(idx);
            let tier: u8 = if k == idx && same {
                0
            } else if same && d <= 1 {
                1
            } else if d <= 1 && (st[k] == pair.0 || st[k + 1] == pair.1) {
                2
            } else if same {
                3
            } else {
                4
            };
            (tier, d)
        })
    }

    /// Where run `rules.run`'s own stops `st` are on its path `p` (`match_rows`), its trains standing at `stands`.
    fn rows_at(&self, st: &[u32], stands: &[Vec<Stand>; 2], p: &[PathEntry], rules: StopRules) -> Option<Vec<usize>> {
        if st.len() < 2 || p.is_empty() {
            return None;
        }
        let sn = self.stop_nodes_for(p, st);
        self.match_rows(&sn.nodes, st, stands, &self.stop_turns(&sn, p), rules, &sn.arr).map(|m| m.0)
    }

    /// Load conversion for old saves: on a two-run line, move any waypoint whose own run's stored path does not pass
    /// its track onto the other run when that run's stored path does; on a runs-once line (one-way loop), move a
    /// waypoint run 0 misses onto its track's partner when run 0's stored path passes that partner in the same hop.
    /// Returns whether any line changed.
    pub fn vias_to_passing_run(&mut self) -> bool {
        let mut changed = false;
        for l in 0..self.line_count() as u32 {
            if !self.line_ok(l) || !self.circuit(l).has_vias() {
                continue;
            }
            let Some(mut d) = self.line_data(l) else { continue };
            let once = self.line_runs_once(l);
            let (own, stands) = (run_stop_nodes(&d), self.line_stands(l));
            let paths = [d.path.clone(), self.back_path(l).unwrap_or_default()];
            let at = [0, 1].map(|r| self.rows_at(&own[r], &stands, &paths[r], self.line_rules(l).for_run(r as u8)));
            let e = self.shunt_m(&own);
            let mut moved = false;
            // (run, entry it is passed on, hop, spot)
            let mut out: Vec<(usize, usize, usize, TrackSpot)> = vec![];
            for (r, hop, v) in d.circuit.all_vias() {
                let stop = |k: usize| own[r].get(k).copied().unwrap_or(u32::MAX);
                let waits = self.load_table.vias.get(&l).and_then(|vias| vias.iter().find(|x| (usize::from(x.run), x.spot) == (r, v)));
                let (pair, idx) = waits.map_or(((stop(hop), stop(hop + 1)), hop), |x| (x.stops, x.row as usize));
                let passed = |v: &TrackSpot, on: usize| {
                    at[on].as_ref().filter(|_| self.via_live(v)).and_then(|at| self.via_in_run(v, pair, idx, e, &own[on], &paths[on], at))
                };
                let to = |key: u8| TrackSpot { key, s: v.s.clamp(0.0, self.edge_len[v.piece as usize] as f32), ..v };
                let elsewhere = || if once {
                    let track = self.piece_tracks(v.piece).find(|&t| self.track(t).key == v.key)?;
                    let v = to(self.track(self.track(track).partner?).key);
                    passed(&v, 0).filter(|x| x.1 == idx && own[0][idx..].starts_with(&[pair.0, pair.1])).map(|(i, _)| (r, i, hop, v))
                } else {
                    passed(&v, 1 - r).map(|(i, k)| (1 - r, i, k, to(v.key)))
                };
                let here = passed(&v, if once { 0 } else { r }).map(|(i, _)| (r, i, hop, v));
                let there = if here.is_none() && self.via_live(&v) { elsewhere() } else { None };
                moved |= there.is_some();
                out.push(here.or(there).unwrap_or((r, usize::MAX, hop, v)));
            }
            if moved {
                out.sort_by_key(|x| (x.0, x.1));
                d.circuit = Circuit::of(laps_with(d.circuit.runs(), out.into_iter().map(|x| (x.0, x.2, x.3))));
                changed |= self.set_line(l, Some(d)).is_ok();
            }
        }
        changed
    }
}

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
            let circuit = self.load_table.vias.get(&l).and_then(|vias| {
                let d = LineData { circuit: Circuit::new(runs.clone()), back: offered.clone(), ..self.line_data(l)? };
                Some(self.with_saved(&d, vias.clone()).0)
            });
            let rules = StopRules { ones: &view.ones, plats: &saved.plats, vias: circuit.as_ref(), line: Some(l), run: 0 };
            if self.check_route_with(l, stops, self.line_path(l), false, Some(b), rules, &runs).is_err() {
                runs[1].clear();
                return (runs, None);
            }
        }
        (runs, offered)
    }

    fn derive_legacy_runs_raw(&self, l: u32, pin: Pin, saved: &SavedStops) -> (Runs, Option<RoutedBack>) {
        let (stops, path) = (self.line_stops(l), self.line_path(l));
        // (the runs are still to be told from the rows, so a row is a hop)
        let circuit = self.load_table.vias.get(&l).map(|vias| {
            let rows = [0, 1].map(|r| listed_stops(stops, self.line_back[l as usize].as_ref(), r).into_iter().map(RunStop::auto).collect());
            Circuit::of(laps_with(&rows, vias.iter().map(|v| (usize::from(v.run), v.row as usize, v.spot))))
        });
        let rules = StopRules { ones: &saved.ones, plats: &saved.plats, vias: circuit.as_ref(), line: Some(l), run: 0 };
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
    pub(crate) fn keep_leg_stops(&self, runs: &mut Runs, stops: &[u32], path: &[PathEntry]) {
        let [first, middle @ .., last] = stops else { return };
        for &st in middle.iter().filter(|&s| s != first && s != last && self.leg_stop(*s)) {
            let own = usize::from(!self.path_serves(path, st, &[]));
            let mut kept = false;
            for x in runs[own].iter_mut().filter(|x| x.node == st && x.serves == st) {
                (x.one, kept) = (true, true);
            }
            if kept {
                runs[1 - own].retain(|x| x.serves != st);
            }
        }
    }

    /// T-5416 / T-5677: take `load_table`'s stop blocks and populate `line_runs` for every rail line decoded without `LRS1` (and
    /// lenient exact lines whose stops are off path, T-5533). Returns `(line_id, saved)` for every line migrated
    /// without stored runs.
    pub fn migrate_runs(&mut self) -> Vec<(u32, SavedStops)> {
        let table = std::mem::take(&mut self.load_table.lines);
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
                table.get(i).unwrap_or(&empty)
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

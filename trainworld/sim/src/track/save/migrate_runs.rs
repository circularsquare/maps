//! T-5416 / T-5677: load-time migration of pre-level-72 saves from `load_table` into `line_runs`, before `keep_backs`.

use crate::track::circuit::{find_hop, laps_with, passed_before, Circuit, Entry, Ground};
use crate::track::compile::TrackId;
use crate::track::net::{run_stop_nodes, EndWhy, EXACT_ONLY, LineData, LoopKind, Network, PathEntry, Pin, RoutedBack, RunStop, Runs, SavedStops, StopRules, View};
use crate::track::runs::{has_unserved, run_after, serve_unserved, stops_at, stops_closed, Stand};
use crate::track::vias::TrackSpot;

/// A waypoint as a save has it (`LRW1`, `LRW2`): after row `row` of the `rows` its run lists there (`SavedStops::listed`),
/// which can hold stops only the other run makes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SavedVia {
    pub run: u8,
    pub row: u32,
    pub rows: u32,
    /// The stops of that row and the next. Loading can take stops off, and then the row says nothing.
    pub stops: (u32, u32),
    pub spot: TrackSpot,
}

/// Give an old save's end `s` the platforms `keys` for its list. One the player picked gets none for a single platform,
/// which would make its trains turn there (`RunStop::turns_here`) where they may have turned past it.
fn relight(s: &mut RunStop, keys: u16) {
    s.lit = 0;
    s.light(keys);
    if s.picked() {
        s.lit = 0;
    }
}

/// Waypoints of saves, until each has its place in the line's own lists.
impl Network {
    /// Give the ends of lines from saves below `LIT_LEVEL` the platforms their trains used: an end open to any platform,
    /// and on a normal line each at a Terminal the player set no platform at, used its own and the one paired with it where
    /// trains had a way there. A line without a route has all of the station's until it runs again. One of `relaid`, laid
    /// again or moved on opening, can end on another platform than its trains used: where they have no way to the one paired
    /// with it, it gets the nearest one they have.
    pub(crate) fn light_old_ends(&mut self, relaid: &std::collections::BTreeSet<u32>) {
        self.ends_old = false;
        for l in 0..self.line_count() as u32 {
            let i = l as usize;
            if !self.line_ok(l) || self.is_bus(l) || self.is_ferry(l) || self.line_kind[i] == LoopKind::Circle { continue; }
            let terminal = |n: u32| self.station_upgrades(n) & crate::track::upgrades::TERMINAL != 0;
            let ends: Vec<(usize, usize)> = (0..2)
                .filter_map(|r| Some((r, self.line_runs(l)[r].len().checked_sub(1)?)))
                .filter(|&(r, k)| {
                    let s = self.line_runs(l)[r][k];
                    s.lit != 0 || !s.is_pinned() && terminal(s.node)
                })
                .collect();
            if ends.is_empty() { continue; }
            let mut line = self.line_circuit[i].clone();
            let broken = self.line_broken[i];
            if !broken {
                let paths = [self.line_path(l).to_vec(), self.back_path(l).unwrap_or_default()];
                line.settle_auto(self, &paths, self.line_balloon(l), self.line_exact[i]);
            }
            for &(r, k) in &ends {
                let s = line.runs()[r][k];
                // (E30: a list needs a Terminal)
                let keys = if terminal(s.node) { self.end_pair(&RunStop { place: s.place.filter(|_| !broken), ..s }) } else { 0 };
                line.change_stop(r, k, |s| relight(s, keys));
            }
            self.line_circuit[i] = line;
            if broken { continue; }
            let used = crate::track::service::build_line(self, l).ends;
            for (r, k) in ends {
                // (one that only waits for construction keeps its list)
                if used[r].station.is_none() || used[r].why.is_some() {
                    let cut_off = matches!(used[r].why, Some(EndWhy::MissingCrossover | EndWhy::NoRoom));
                    let near = if cut_off && relaid.contains(&l) { self.nearest_open(l, r) } else { None };
                    self.line_circuit[i].change_stop(r, k, |s| relight(s, near.unwrap_or(0)));
                }
            }
        }
        self.refresh_line_views();
    }

    /// Take the player's list off each last stop whose stored way goes on past the station. A list turns trains there on every
    /// later route (`RunStop::turns_here`), and in a save from before that rule it didn't.
    pub(crate) fn drop_passed_lists(&mut self) {
        let mut dropped = false;
        for l in 0..self.line_count() as u32 {
            if !self.line_ok(l) || !self.line_runs(l).iter().any(|run| run.last().is_some_and(RunStop::turns_here)) { continue; }
            let paths = [self.line_path(l).to_vec(), self.back_path(l).unwrap_or_default()];
            for r in 0..2 {
                let Some(end) = self.line_runs(l)[r].last().copied().filter(RunStop::turns_here) else { continue };
                if crate::track::runs::passes_end(self, &paths, self.line_loop(l) != LoopKind::None, r, end.node) {
                    let last = self.line_runs(l)[r].len() - 1;
                    self.line_circuit[l as usize].change_stop(r, last, |s| s.lit = 0);
                    dropped = true;
                }
            }
        }
        if dropped {
            self.refresh_line_views();
        }
    }

    /// The platform nearest the one run `r` of line `l` ends on that its trains can get in and out of too, as its bit.
    fn nearest_open(&self, l: u32, r: usize) -> Option<u16> {
        let runs = [self.line_path(l).to_vec(), self.back_path(l).unwrap_or_default()];
        let out = run_after(self.line_loop(l) != LoopKind::None, r);
        let at = self.end_stand(*runs[r].last()?)?;
        let slot = |t: TrackId| self.edge_recs[at.edge as usize].slot_of(self.track(t).key).map(usize::from);
        let mut tracks: Vec<TrackId> = self.piece_tracks(at.edge)
            .filter(|&t| slot(t).is_some_and(|s| s != at.slot && self.slot_has_platform(at.station, at.edge, s, true)))
            .collect();
        tracks.sort_by_key(|&t| slot(t).map(|s| s.abs_diff(at.slot)));
        let ways = self.turn_ways(at.station, &tracks, [&runs[r], &runs[out]], View::AsBuilt);
        let open = tracks.iter().zip(ways).find(|(_, w)| w.iter().all(Option::is_some))?.0;
        Some(1 << self.arrive_place(at.station, at.side, *open)?)
    }

    /// The hop of its run's own stops that `v` of `d` is in: of those its row spans, the one it lies nearest to (more than
    /// one where the list, in another order than the run's, has no row for a stop). None on a run without stops yet.
    pub(crate) fn own_hop(&self, d: &LineData, v: &SavedVia) -> Option<usize> {
        let r = usize::from(v.run);
        let own = &d.circuit.runs()[r];
        if own.len() < 2 {
            return None;
        }
        let rows = self.service_table(d, r).1;
        if rows.len() != v.rows as usize {
            return Some(self.hop_of_stops(own, v));
        }
        let (to, after) = rows.split_at((v.row as usize + 1).min(rows.len()));
        let first = to.iter().rfind(|r| !r.is_empty()).map_or(0, |r| r.end - 1).min(own.len() - 2);
        let last = after.iter().find(|r| !r.is_empty()).map_or(first, |r| r.start.saturating_sub(1)).min(own.len() - 2);
        let added = |k: &usize| self.added(&v.spot, Entry::Stop(own[*k]), Entry::Stop(own[*k + 1]));
        (first..=last.max(first)).min_by(|i, j| added(i).total_cmp(&added(j)))
    }

    fn hop_of_stops(&self, run: &[RunStop], v: &SavedVia) -> usize {
        let stops: Vec<u32> = run.iter().map(|s| s.node).collect();
        let found = find_hop(&stops, (Some(v.stops.0), Some(v.stops.1)), v.row as usize);
        let side = |k: usize| self.added(&v.spot, Entry::Stop(RunStop::auto(stops[k])), Entry::Stop(RunStop::auto(stops[k + 1])));
        if passed_before(&[(side(found.first), side(found.last))]) == 1 { found.first } else { found.last }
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
    fn rows_at(&self, e: f64, st: &[u32], stands: &[Vec<Stand>; 2], p: &[PathEntry], rules: StopRules) -> Option<Vec<usize>> {
        if st.len() < 2 || p.is_empty() {
            return None;
        }
        let sn = self.stop_nodes_for(p, st);
        self.match_rows(&sn.nodes, st, stands, &self.stop_turns(e, &sn, p), rules, &sn.arr).map(|m| m.0)
    }

    /// Load conversion for old saves: on a two-run line, move any waypoint whose own run's stored path does not pass
    /// its track onto the other run when that run's stored path does; on a runs-once line (one-way loop), move a
    /// waypoint run 0 misses onto its track's partner when run 0's stored path passes that partner in the same hop.
    /// Lines whose waypoints a save holds in another order than its route passes them get that order.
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
            let e = self.shunt_m(&own);
            let at = [0, 1].map(|r| self.rows_at(e, &own[r], &stands, &paths[r], self.line_rules(l).for_run(r as u8)));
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
            }
            // (written, it takes the order its route passes them in)
            if moved || self.passing_order(&d).is_some() {
                changed |= self.set_line(l, Some(d)).is_ok();
            }
        }
        changed
    }
}

impl Network {
    /// Derive stored `RunStop` entries for one run from its routed `stops` and `path`
    /// (load-only helper moved from `net/paths.rs`); `came_in` the hop its train came in on at its first stop.
    pub(crate) fn derive_run_exact_stops(&self, e: f64, stops: &[u32], path: &[PathEntry], rules: StopRules, pin: Pin, picks: &[(u32, u32)], came_in: Option<PathEntry>) -> Vec<RunStop> {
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
                        RunStop { node: s, side, place: Some(place), pin, lit: 0, one: false, stop_s: None, serves }
                    } else if let Some(side) = self.one_stop_side(rules.ones, s) {
                        let place = self.by_track(s).then(|| self.side_places(s, side).first().copied()).flatten();
                        RunStop { node: s, side, place, pin, lit: 0, one: false, stop_s: None, serves }
                    } else {
                        RunStop { node: s, side: EXACT_ONLY, place: None, pin, lit: 0, one: false, stop_s: None, serves }
                    }
                })
                .collect();
        }
        let sn = self.stop_nodes_for(path, stops);
        let Some((at, stopped)) = self.match_run(&sn.nodes, stops, &self.stop_turns(e, &sn, path), rules, &sn.arr) else {
            return stops
                .iter()
                .copied()
                .filter(|&s| self.node_ok(s))
                .map(|s| RunStop { node: s, side: EXACT_ONLY, place: None, pin, lit: 0, one: false, stop_s: None, serves: serves_of(s) })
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
                let stands = self.start_point(came_in, path[0], false).is_some();
                if self.by_track(s) {
                    if !stands {
                        continue;
                    }
                    let place = stand.and_then(|x| x.1);
                    out.push(RunStop { node: s, side: side.unwrap_or(EXACT_ONLY), place, pin, lit: 0, one: false, stop_s: None, serves });
                } else {
                    if !stands && self.one_side(s).is_some() {
                        continue;
                    }
                    out.push(RunStop { node: s, side: side.unwrap_or(EXACT_ONLY), place: None, pin, lit: 0, one: false, stop_s: None, serves });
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
                    out.push(RunStop { node: s, side: sd, place: Some(place), pin, lit: 0, one: false, stop_s: None, serves });
                } else {
                    if side.is_some_and(|sd| self.one_side(s).is_some_and(|w| w != sd)) {
                        continue;
                    }
                    out.push(RunStop { node: s, side: side.unwrap_or(EXACT_ONLY), place: None, pin, lit: 0, one: false, stop_s: None, serves });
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
        let mut view = SavedStops { ones, plats: saved.plats.clone(), picks: saved.picks.clone(), back: saved.back.clone() };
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
            let rows = [0, 1].map(|r| saved.listed(stops, r).into_iter().map(RunStop::auto).collect());
            Circuit::of(laps_with(&rows, vias.iter().map(|v| (usize::from(v.run), v.row as usize, v.spot))))
        });
        let rules = StopRules { ones: &saved.ones, plats: &saved.plats, vias: circuit.as_ref(), line: Some(l), run: 0 };
        let picks = saved.picks.as_slice();
        let e = self.shunt_m(&[stops, saved.back.as_deref().unwrap_or(stops)]);
        if path.is_empty() {
            let mut r0 = self.derive_run_exact_stops(e, stops, path, rules.for_run(0), pin, picks, None);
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
                            RunStop { node: s, side, place: Some(place), pin, lit: 0, one: false, stop_s: None, serves: s }
                        } else {
                            RunStop { node: s, side: EXACT_ONLY, place: None, pin, lit: 0, one: false, stop_s: None, serves: s }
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
        let way = (!picks.is_empty()).then(|| self.way_stops(e, stops, path, rules, picks)).flatten();
        let fwd_nodes: &[u32] = way.as_ref().map_or(stops, |(f, _)| f.as_slice());
        let bwd_nodes: Vec<u32> = way.as_ref().map_or_else(|| stops.iter().rev().copied().collect(), |(_, b)| b.iter().rev().copied().collect());
        let (back, from_partner) = if self.runs_once(l, stops, path) {
            (None, false)
        } else if let Some(path) = self.back_path(l) {
            (Some((saved.listed(stops, 1), RoutedBack { path })), false)
        } else if let Some(b) = self.partner_offer(l, stops, path, rules, [fwd_nodes, &bwd_nodes]) {
            (Some(b), true)
        } else {
            (None, false)
        };
        let e = self.shunt_m(&[fwd_nodes, back.as_ref().map_or(&[][..], |(s, _)| s.as_slice())]);
        let run0 = self.derive_run_exact_stops(e, fwd_nodes, path, rules.for_run(0), pin, picks, back.as_ref().and_then(|(_, b)| b.path.last().copied()));
        let run1 = back.as_ref().map_or_else(Vec::new, |(s, b)| self.derive_run_exact_stops(e, s, &b.path, rules.for_run(1), pin, picks, path.last().copied()));
        ([run0, run1], back.filter(|_| from_partner).map(|(_, b)| b))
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
                own = SavedStops { ones: vec![], picks: crate::track::runs::picks_of(self.line_circuit[i].runs()), plats: self.line_plats[i].clone(), back: table.get(i).and_then(|s| s.back.clone()) };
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

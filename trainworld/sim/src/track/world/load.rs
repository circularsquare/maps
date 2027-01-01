use super::*;

/// T-3961: most rounds of `TrackWorld::merge_old_stations` (each merges a station of every pair of neighbours).
const MERGE_ROUNDS: usize = 64;

/// Line `l` as `d` with its stops shared out between its runs again and routed so (`runs::resplit_routed`), or None
/// where the split stays as it is.
fn resplit_on_track(net: &Network, l: u32, d: &super::net::LineData, base: Option<[&[PathEntry]; 2]>, view: super::net::View, cx: &crate::track::complexes::ComplexesOnce) -> Option<super::net::LineData> {
    crate::track::runs::resplit_routed(net, l, d, base, view, cx, |trial| {
        let mut t = trial.clone();
        super::net::CycleInput::on_track(net, l, &mut t, view)
            .then(|| ([t.path.clone(), t.back.as_ref().map_or_else(Vec::new, |b| b.path.clone())], t))
    })
    .map(|(_, _, routed)| routed)
}

/// Line `l` as `d` routed with as few of its ends as can be back on the platform picked there before a running-side
/// switch (`had`, per run's last stop), each still from its side: a single crossover before a station turns trains at
/// one platform only.
fn keep_an_end(net: &Network, l: u32, d: &super::net::LineData, had: [Option<u8>; 2], view: super::net::View) -> Option<super::net::LineData> {
    if net.line_loop(l) == super::net::LoopKind::Circle {
        return None;
    }
    // (run 1 ends at the line's first stop)
    [&[1][..], &[0], &[1, 0]].into_iter().find_map(|kept| {
        let mut routed = d.clone();
        for &r in kept {
            let i = routed.circuit.runs()[r].len().checked_sub(1)?;
            let end = routed.circuit.runs()[r][i];
            let had = had[r].filter(|&p| end.picked() && end.place != Some(p))?;
            routed.circuit.change_stop(r, i, |s| s.repick(had));
        }
        super::net::CycleInput::on_track(net, l, &mut routed, view).then_some(routed)
    })
}

impl LineNote {
    pub(crate) fn of(net: &Network, l: u32) -> LineNote {
        if !net.line_ok(l) {
            return LineNote::default();
        }
        let i = l as usize;
        let built = net.saved_constructed(l);
        if net.is_bus(l) || net.is_ferry(l) {
            return LineNote { built, ..Default::default() };
        }
        let len = |r: usize, path: &[PathEntry]| (!path.is_empty()).then(|| net.line_run_m(l, r, path));
        let (trains, tph) = (net.trains_of(i).unwrap_or_default(), net.places_most(i, net.line_tph[i]));
        LineNote {
            built,
            len: [len(0, net.line_path(l)), net.line_back[i].as_ref().and_then(|b| len(1, &b.path))],
            rows: ROW_PLACES[net.rows(i) - ROWS_MIN].iter().map(|&k| (trains[k], tph[k])).collect(),
        }
    }

    /// Whether either direction is over 5% longer `now`. A return of unknown length isn't compared.
    pub(crate) fn longer(&self, now: &LineNote) -> bool {
        self.len.iter().zip(&now.len).any(|(was, now)| matches!((was, now), (Some(was), Some(now)) if *now > was * 1.05))
    }

    /// Whether some row has lost over half its trains and more than 2 `now`, and runs over 5% fewer an hour: a line that
    /// needs fewer trains for the same service has lost nothing.
    pub(crate) fn lost_trains(&self, now: &LineNote) -> bool {
        self.rows.iter().zip(&now.rows).any(|(&(was, was_tph), &(now, now_tph))| now + 2 < was && now * 2 < was && now_tph < was_tph * 0.95)
    }
}

impl TrackWorld {
    pub fn new(net: Network) -> TrackWorld {
        Self::loaded(net, false)
    }

    /// `new`, and with `merge` the station nodes an old save has joined into anchors on the way (T-3961,
    /// `merge_old_stations`), before the service is worked out from the network.
    pub fn loaded(net: Network, merge: bool) -> TrackWorld {
        let mut w = Self::opened(net, merge);
        w.rebuild_service();
        w.load_lines = None;
        w
    }

    /// Whether line `l` runs on built track first when it is routed again: during a load, whether its saved route was
    /// all built, whatever an earlier step did to its stored data; at any other time, whether it is built now.
    pub(crate) fn was_built(&self, l: u32) -> bool {
        self.load_lines.as_ref().and_then(|lines| lines.get(l as usize)).map(|was| was.built).unwrap_or_else(|| self.net.line_constructed(l))
    }

    /// Load repairs need the network first. Build service only after the last repair.
    pub(crate) fn opened(net: Network, merge: bool) -> TrackWorld {
        // T-4550: a save's moved trains run from the start, as they did before it was saved (clamped at the first `retime`)
        let mut svc = Service::default();
        svc.moves = net.line_moves.clone();
        let mut w = TrackWorld { load_routed: vec![], load_no_passing: vec![], load_lines: Some(vec![]), #[cfg(feature = "track-api")] order_table: None, #[cfg(feature = "track-api")] stop_memo: Default::default(), net, svc, gap_on: !cfg!(test), gap_left: 0, gap_cache: Default::default(), undo: vec![], redo: vec![], restore_to: None, switching: None, settle_scope: None, first: None, counts_lowered: false, svc_rest: None, svc_week: None, weekend_as_saved: false, rebuild_all: false, owed: None, owed_done: None, runs: 0, impact: vec![], drawn_xos: vec![], end_k_owed: vec![], #[cfg(test)] invariants: true, plans_on: 0, whole_hosts: false, auto_type: None, sketches: vec![] };
        w.reload_with(merge, true);
        w
    }

    /// Derive everything from the inputs (after a load or a bulk build).
    pub fn reload(&mut self) {
        self.reload_with(false, false);
        self.rebuild_service();
    }

    /// Old saves: record passed complex neighbors as stand-ins on `runs[r]` along `path`.
    /// When `only_missing` is false, checks every stop the run should make; when true, only
    /// one-way stops missing from `runs[r]` (not marked `one`, stations on one-way track included).
    fn keep_route_stand_ins(
        &self,
        runs: &mut crate::track::runs::Runs,
        stops: &[u32],
        r: usize,
        path: &[PathEntry],
        mig: Option<&super::net::SavedStops>,
        only_missing: bool,
        cx: &crate::track::complexes::ComplexesOnce,
    ) -> bool {
        let picks: &[(u32, u32)] = mig.map_or(&[], |s| s.picks.as_slice());
        let want: Vec<u32> = if only_missing {
            let one_marked = |st: u32| {
                runs.iter().flatten().any(|s| s.serves == st && s.one)
                    || mig.is_some_and(|s| s.ones.iter().any(|x| x.0 == st))
            };
            stops[1..stops.len().saturating_sub(1)]
                .iter()
                .copied()
                .filter(|&st| {
                    self.net.node_ok(st)
                        && self.net.way_limited(st)
                        && !one_marked(st)
                        && !runs[r].iter().any(|s| s.serves == st)
                })
                .collect()
        } else if let Some(saved) = mig {
            stops[1..stops.len().saturating_sub(1)]
                .iter()
                .copied()
                .filter(|&st| {
                    !saved.ones.iter().any(|x| x.0 == st)
                        && !(self.net.legacy_04 && self.net.leg_stop(st))
                })
                .collect()
        } else {
            runs[r].iter().map(|s| s.serves).collect()
        };
        if want.is_empty() {
            return false;
        }
        crate::track::runs::stops_on_route(&self.net, runs, r, stops, path, &want, picks, cx)
    }

    pub(crate) fn reload_with(&mut self, merge: bool, load: bool) {
        // (posted only inside a load, its later reloads included: `progress` is off at any other time)
        use crate::progress::step;
        step("deriving the network");
        #[cfg(feature = "track-api")]
        {
            self.order_table = None;
            self.stop_memo = Default::default();
            self.net.hover.forget();
        }
        self.net.touch_all();
        let t = self.net.take_touch();
        self.net.derive(&t);
        if load && self.net.store_old_side_ways() {
            self.derive_pending();
        }
        self.net.faces_onto_pieces();
        if load {
            super::remap::home_saved(&mut self.net);
        }
        if !self.net.bundles_known {
            super::legacy::find_bundles(&mut self.net);
        }
        // T-3974: a save's old crossover diagonals are plain pieces from here (limited to 50 km/h as loaded)
        self.net.loaded_crossovers.clear();
        // (before `migrate_runs` takes the one-way stops 0.4 saved)
        let retraced: Option<Vec<bool>> = self.load_lines.as_ref().is_some_and(Vec::is_empty)
            .then(|| (0..self.net.line_count() as u32).map(|l| self.net.retraced(l)).collect());
        // T-5416 / T-5677: migrate pre-level-72 saves (without `LRS1`) from `load_table` into `line_runs` before
        // `keep_backs` judges stored returns against the real runs and before `merge_old_stations` emits `Op::Line`.
        let migrated = self.net.migrate_runs();
        self.net.own_vias();
        if load {
            // (before anything below gives a line another way)
            self.net.drop_passed_lists();
        }
        let mut fill_ops = !migrated.is_empty();
        // Old saves: keep every stop a line's stored route makes by recording passed complex neighbors as stand-ins
        // before `keep_backs`, fills and `settle_lines`.
        if load {
            let cx = crate::track::complexes::ComplexesOnce::new();
            for l in 0..self.net.line_count() as u32 {
                if !self.net.line_ok(l) || self.net.is_bus(l) || self.net.is_ferry(l) || self.net.line_exact[l as usize] { continue; }
                let stops = self.net.line_stops(l);
                let path0 = self.net.line_path(l);
                if path0.is_empty() || stops.len() < 3 || crate::track::runs::stops_closed(stops) { continue; }
                if !stops[1..stops.len() - 1].iter().any(|&st| self.net.node_ok(st) && self.net.way_limited(st)) { continue; }
                let mig = migrated.iter().find(|x| x.0 == l).map(|x| &x.1);
                let mut runs = self.net.line_runs(l).clone();
                let mut changed = self.keep_route_stand_ins(&mut runs, stops, 0, path0, mig, false, &cx);
                if let Some(b) = self.net.line_back[l as usize].as_ref().filter(|b| !b.path.is_empty()) {
                    changed |= self.keep_route_stand_ins(&mut runs, stops, 1, &b.path, mig, false, &cx);
                }
                if changed {
                    let mut d = self.net.line_data(l).unwrap();
                    d.circuit.set_runs(&self.net, runs);
                    fill_ops |= self.net.set_line(l, Some(d)).is_ok();
                }
            }
        }
        if let Some(retraced) = retraced {
            self.load_lines = Some(retraced.into_iter().enumerate().map(|(l, retraced)| {
                let mut was = LineNote::of(&self.net, l as u32);
                was.len[1] = was.len[1].or(was.len[0].filter(|_| retraced));
                was
            }).collect());
        }
        // keep_backs checks both runs, including stops omitted from both in older saves.
        let mark_old = std::mem::take(&mut self.net.one_way_marks_old);
        for l in 0..self.net.line_count() as u32 {
            if !self.net.line_ok(l) || self.net.is_bus(l) || self.net.is_ferry(l) { continue; }
            if load
                && (self.net.line_stops(l).iter().any(|&s| self.net.trackless(s))
                    || self.net.line_runs(l).iter().flatten().any(|s| self.net.trackless(s.serves) || self.net.trackless(s.node)))
            {
                fill_ops |= self.drop_no_track_stops(l);
            }
            if self.net.line_exact[l as usize] { continue; }
            // Settling can add a passed station to the other run at no extra route cost.
            if mark_old && !self.net.line_runs(l)[1].is_empty() {
                let mut runs = self.net.line_runs(l).clone();
                if crate::track::runs::mark_ones(&self.net, &mut runs) {
                    let mut d = self.net.line_data(l).unwrap();
                    d.circuit.set_runs(&self.net, runs);
                    fill_ops |= self.net.set_line(l, Some(d)).is_ok();
                }
            }
            if crate::track::runs::has_unserved(self.net.line_runs(l), self.net.line_stops(l)) {
                let mut d = self.net.line_data(l).unwrap();
                d.circuit.update_runs(&self.net, |runs| crate::track::runs::serve_unserved(runs, &d.stops));
                fill_ops |= self.net.set_line(l, Some(d)).is_ok();
            }
        }
        // T-3954: a save from before kept returns (or a line that kept none) checks and fills partner returns here
        fill_ops |= self.net.keep_backs();
        self.net.place_filled();
        if load {
            fill_ops |= self.net.vias_to_passing_run();
        }
        // T-3954: a two-way rail line (open or both-ways ring) still with no passing stored return
        // after `keep_backs`'s partner lookup takes the writer's cycle (`on_track`).
        let cx = crate::track::complexes::ComplexesOnce::new();
        let mut unrouted = vec![];
        for l in 0..self.net.line_count() as u32 {
            if !self.net.line_ok(l) || self.net.is_bus(l) || self.net.is_ferry(l) { continue; }
            let (stops, path, rules, runs) = (self.net.line_stops(l), self.net.line_path(l), self.net.line_rules(l), self.net.line_runs(l));
            if path.is_empty() || self.net.runs_once(l, stops, path) || self.return_joins(l) { continue; }
            if load {
                self.load_routed.push(l);
            }
            let forward = self.net.check_route_with(l, stops, path, true, None, rules, runs).is_ok();
            let view = super::net::View::of_built(self.was_built(l));
            let Some(mut d) = self.net.line_data(l) else { continue };
            let mut filled = runs.clone();
            if forward && crate::track::runs::exact_closed(&filled[0]) && filled[1].is_empty() {
                filled[1] = crate::track::runs::return_lap(&self.net, &filled[0], &[], path);
                // (a loop with only one lap: `one_way_old_loops` sets it One way)
                if filled[1].is_empty() { continue; }
                if !d.exact { crate::track::runs::serve_unserved(&mut filled, &d.stops); }
            } else if !d.exact && (filled[0].is_empty() || filled[1].is_empty()) {
                let keep_outward = forward && !filled[0].is_empty();
                let hint = if forward { crate::track::runs::PathHint::Run0(path, None) } else { crate::track::runs::PathHint::Search(view.with_pick(d.pick)) };
                let [outward, back] = crate::track::runs::autofill_in(&self.net, &filled, &d.stops, d.one_way, hint, &cx);
                filled[1] = back;
                if keep_outward {
                    // A stop missing from the saved outward run may belong only to the return.
                    crate::track::runs::serve_unserved(&mut filled, &d.stops);
                } else {
                    filled[0] = outward;
                }
                if load && self.net.legacy_04 && !super::net::stops_closed(&d.stops) {
                    self.net.keep_leg_stops(&mut filled, &d.stops, &d.path);
                }
                if load && !forward && !super::net::stops_closed(&d.stops) {
                    let mig = migrated.iter().find(|x| x.0 == l).map(|x| &x.1);
                    self.keep_route_stand_ins(&mut filled, &d.stops, 0, path, mig, true, &cx);
                }
            } else if filled[1].is_empty() {
                crate::track::runs::seed_empty_lap1(&self.net, &mut filled, path);
            }
            d.circuit.set_runs(&self.net, filled);
            self.net.place_waiting(l, &mut d);
            // The mend needs both runs' stops even if the writer changes the saved path or finds no cycle.
            let mut routed = d.clone();
            let mut cycle = if forward { super::net::CycleInput::route(&self.net, l, &routed, view) } else { None };
            if load && !routed.exact && !super::net::stops_closed(&routed.stops) {
                if let Some(ref cy_runs) = cycle {
                    let mig = migrated.iter().find(|x| x.0 == l).map(|x| &x.1);
                    if routed.circuit.update_runs(&self.net, |runs| self.keep_route_stand_ins(runs, &routed.stops, 1, &cy_runs[1], mig, false, &cx)) {
                        d.circuit = routed.circuit.clone();
                        cycle = super::net::CycleInput::route(&self.net, l, &routed, view).or(cycle);
                    }
                }
            }
            if forward && cycle.is_none() {
                unrouted.push(l);
            }
            let found = cycle.is_some_and(|runs| super::net::CycleInput::put_on(&self.net, &mut routed, runs));
            if found && routed.back.is_some()
                && routed.path == path && routed.stops == stops
                && {
                    let rr = routed.run_rules(&self.net);
                    self.net.check_route_with(l, stops, path, false, routed.back.as_ref(), routed.rules(&rr, l), routed.circuit.runs()).is_ok()
                }
            {
                d = routed;
            } else if super::net::stops_closed(stops) || *d.circuit.runs() == *runs {
                continue;
            }
            fill_ops |= self.net.set_line(l, Some(d)).is_ok();
        }
        self.net.load_table.vias.clear();
        if fill_ops { self.net.touch_all(); let t = self.net.take_touch(); self.net.derive(&t); }
        if merge {
            step("merging old stations into anchors");
            self.merge_old_stations();
        }
        if load {
            // T-3971: a station saved with its passing loop only drawn gets the loop as real track
            self.lay_old_loops();
            // T-3972: and one saved with passing tracks gets them as real track
            // The mend asks again for every line still without a route, but only on a lenient load.
            unrouted.retain(|&l| self.net.cycle_lenient && !self.return_joins(l));
            let lost = self.lay_old_passing(&unrouted);
            self.load_no_passing.extend(lost);
            if std::mem::take(&mut self.net.legacy_old) {
                self.net.mark_legacy_stations();
            }
        }
        self.settle_net();
        if load {
            self.net.legacy_04 = false;
        }
    }

    /// Whether line `l` runs its stored path and return with no gap between them. Old saves skip the gap in `check_line`
    /// until the mend, which already needs both runs' stops.
    fn return_joins(&self, l: u32) -> bool {
        let net = &self.net;
        let (stops, path, runs) = (net.line_stops(l), net.line_path(l), net.line_runs(l));
        net.line_back[l as usize].as_ref().is_some_and(|back| {
            net.check_route_with(l, stops, path, false, Some(back), net.line_rules(l), runs).is_ok()
                && net.line_gap(runs, path, &back.path).is_none()
        })
    }

    /// T-7245: drop any trackless station (BRT station or ferry port) saved on a rail line,
    /// and re-route an unrouted line once on its existing track when two or more stops remain.
    fn drop_no_track_stops(&mut self, l: u32) -> bool {
        let Some(mut d) = self.net.line_data(l) else { return false };
        d.drop_stops(&self.net, |_, _, s| !self.net.trackless(s.serves) && !self.net.trackless(s.node));
        d.sync_stops(&self.net);
        d.only.retain(|x| !self.net.trackless(x.0));
        d.back = None;
        if d.path.is_empty() && d.stops.len() >= 2 {
            let view = super::net::View::of_built(self.was_built(l));
            let needs_r1 = !d.one_way && !crate::track::runs::exact_closed(&d.circuit.runs()[0]);
            if (!d.exact && (d.circuit.runs()[0].len() < 2 || (needs_r1 && d.circuit.runs()[1].len() < 2)))
                || (d.exact && d.circuit.runs()[0].len() < 2)
            {
                d.circuit.set_runs(&self.net, crate::track::runs::autofill(&self.net, d.circuit.runs(), &d.stops, d.one_way, crate::track::runs::PathHint::Search(view.with_pick(d.pick))));
            } else if d.exact && needs_r1 && d.circuit.runs()[1].is_empty() {
                d.circuit.update_runs(&self.net, |runs| crate::track::runs::seed_empty_lap1(&self.net, runs, &[]));
            }
            let mut routed = d.clone();
            if super::net::CycleInput::on_track(&self.net, l, &mut routed, view) {
                let rr = routed.run_rules(&self.net);
                let ok = self
                    .net
                    .check_route_with(
                        l,
                        &routed.stops,
                        &routed.path,
                        self.net.runs_once(l, &routed.stops, &routed.path),
                        routed.back.as_ref(),
                        routed.rules(&rr, l),
                        routed.circuit.runs(),
                    )
                    .is_ok();
                if ok {
                    d = routed;
                    self.load_routed.push(l);
                }
            }
        }
        self.net.set_line(l, Some(d)).is_ok()
    }

    pub(crate) fn derive_pending(&mut self) {
        let t = self.net.take_touch();
        if !t.is_empty() {
            self.net.derive(&t);
        }
    }

    /// Nothing done before now can be undone.
    pub(crate) fn forget_history(&mut self) {
        self.undo.clear();
        self.redo.clear();
    }

    pub(crate) fn resettle(&mut self) {
        self.settle_net();
        self.rebuild_service();
    }

    /// Load repairs already searched for returns on the lines they changed.
    pub(crate) fn settle_net(&mut self) {
        self.settle_net_of(None);
    }

    /// `settle_net` with only lines `only` (sorted) settled, or every line.
    pub(crate) fn settle_net_of(&mut self, only: Option<&[u32]>) {
        use crate::progress::step;
        step("settling lines");
        self.derive_pending();
        self.settle_lines(only);
        self.derive_pending();
        // T-5170: older saves without `LSS1` compute and store every faced station's spread once on load
        if !self.net.spreads_known {
            self.net.init_legacy_spreads();
        }
        if self.net.ends_state == super::net::EndsState::None {
            step("track ends");
            self.store_missing_ends();
        }
        if self.net.links_old {
            self.net.store_linked_ends();
        }
    }

    /// Work the service out once lines were cut, `was` being every line's rates from before. Each line of `cut` starts from
    /// the rates of the lines it was and gets departures of its own. Every other line keeps its own, as a load keeps them.
    pub(crate) fn settle_cut(&mut self, was: &[Option<LineRates>], cut: &[CutLine]) -> Result<(), Issue> {
        let new: Vec<u32> = cut.iter().map(|c| c.id).collect();
        let kept: Vec<(u32, LineRates)> = (0..).zip(was).filter(|(l, _)| self.net.line_ok(*l) && !new.contains(l))
            .filter_map(|(l, r)| Some((l, r.clone()?))).collect();
        self.put_rates(&kept);
        self.put_phases(&kept);
        self.net.settle_kept.retain(|k| !new.contains(&k.0));
        self.net.settle_kept_rest.retain(|k| !new.contains(&k.0));
        for CutLine { id, from, trains } in cut {
            self.net.set_auto(*id, None, Some(*trains))?;
            let ran = |tph: fn(&LineRates) -> &[f32; SLOTS]| std::array::from_fn(|s| from.iter().filter_map(|&l| was[l as usize].as_ref()).map(|r| tph(r)[s]).sum());
            self.net.line_tph[*id as usize] = ran(|r| &r.tph);
            put_at(&mut self.net.line_tph_rest, *id as usize, ran(|r| &r.tph_rest), [0.0; SLOTS]);
        }
        self.net.rates_from_save = true;
        self.end_k_owed = new.clone();
        self.rebuild_service_placing(&new);
        Ok(())
    }

    pub(crate) fn rebuild_service(&mut self) {
        self.rebuild_service_placing(&[]);
    }

    /// `rebuild_service`, with the departures of the lines `new` placed whatever they were.
    fn rebuild_service_placing(&mut self, new: &[u32]) {
        use crate::progress::step;
        self.counts_lowered = false;
        self.first = self.net.rates_from_save.then(|| FirstCome::saved(&self.net));
        self.owed = None;
        self.owed_done = None;
        self.svc.note_all();
        self.svc_rest = None;
        step("service");
        self.svc.update_all(&self.net);
        self.give_marks_to_lines();
        self.weekend_as_saved = self.net.rates_from_save && self.net.rest_solved;
        self.settle_train_counts(!self.net.rates_from_save);
        let stale = if std::mem::take(&mut self.weekend_as_saved) { self.stale_weekend_lines() } else { vec![] };
        self.net.held_rest_old.clear();
        // A rate outside the bounds can settle back to itself. Keep its saved departure placement.
        let moved = if stale.is_empty() { vec![] } else { self.settle_weekend_for(&stale) };
        step("departures and timetables");
        // T-1925: a network without phases (an older save, a new world) has every line placed once,
        // in id order; a reload for new water keeps them
        if !self.net.phases_placed {
            let all: Vec<u32> = (0..self.net.line_count() as u32).collect();
            self.place_departures(&all, &[]);
            self.net.phases_placed = true;
        } else if !new.is_empty() {
            self.place_departures(new, &[]);
        }
        // T-3735: the weekends' too, where a save carried none (`LWP1`)
        if !self.net.rest_solved || self.net.line_phase_rest.is_empty() {
            let all: Vec<u32> = (0..self.net.line_count() as u32).collect();
            self.place_weekend(&all, &[], &[]);
        } else {
            self.place_moved_weekends(&moved);
            if !new.is_empty() {
                self.place_weekend(new, &[], &[]);
            }
        }
        let old_load = self.net.end_k_old;
        if old_load {
            self.end_k_owed = (0..self.net.line_count() as u32).collect();
        }
        self.retime_with(old_load, None);
        // Sharing the weekday pattern changes which passes are timed together. Keep the old
        // weekend fleets through that search, including settles started by neighboring lines.
        if std::mem::take(&mut self.net.end_k_old) {
            self.store_manual_weekends(0..self.net.line_count() as u32);
            let manual = self.weekend_repairs(true);
            if !manual.is_empty() {
                let moved = self.settle_weekend_for(&manual);
                self.place_moved_weekends(&moved);
                if !moved.is_empty() { self.retime(); }
            }
        }
        self.first = None;
        self.forget_reached();
    }

    fn place_moved_weekends(&mut self, moved: &[u32]) {
        if !moved.is_empty() {
            let beside = super::spacing::beside(&self.net, &self.svc, moved);
            self.place_weekend(moved, &[], &beside);
        }
    }

    /// Saves below `ENDS_LEVEL` have no stored ends. Preserve the rails they drew at each joint.
    fn store_missing_ends(&mut self) {
        use crate::track::ends::LaidEnds;

        if self.net.legacy_04 && self.net.store_split_pairs() {
            self.derive_pending();
        }
        let all: Vec<u32> = (0..self.net.edge_count() as u32).collect();
        // Ease unpushed ends first so a joint between a pushed station piece and an unpushed extension puts the
        // push-holding ramp on the extension, never a cancelling negative ramp on the station's piece.
        let net = &self.net;
        let unpushed: Vec<u32> = all
            .iter()
            .copied()
            .filter(|&e| net.edge_ok(e))
            .flat_map(|e| {
                let len = net.edge_len[e as usize];
                [0u32, 1].into_iter().filter_map(move |w| {
                    let s = if w == 0 { 0.0 } else { len };
                    let clear = net.edge_recs[e as usize]
                        .recs()
                        .iter()
                        .all(|r| net.spread_push_at(e, r.key, s, &[]).out() <= 1e-6);
                    clear.then_some(e << 1 | w)
                })
            })
            .collect();
        for laid in [LaidEnds { ends: unpushed, ..Default::default() }, LaidEnds::of(&all)] {
            for (e, recs) in self.net.end_eases(&laid) {
                self.net.edge_recs[e as usize].set_eases(recs);
                self.net.touch.edges.push(e);
            }
        }
        // These legacy profiles change node order and rail crossings even where no later spread edit runs.
        self.derive_pending();
        self.net.ends_state = super::net::EndsState::PushFree;
    }

    /// One load pass per rail line: re-split open simple lines through the routed accept rule,
    /// settle Auto stops onto where the stored path and return stand, and route once through the
    /// writer if the line is still off its path (skipping lenient saves that `mend_old_cycles` handles).
    fn settle_lines(&mut self, only: Option<&[u32]>) {
        let cx = crate::track::complexes::ComplexesOnce::new();
        for l in 0..self.net.line_count() as u32 {
            if only.is_some_and(|v| v.binary_search(&l).is_err()) {
                continue;
            }
            let i = l as usize;
            let runs = self.net.line_circuit[i].runs();
            let open = self.net.line_ok(l) && !self.net.is_bus(l) && !self.net.is_ferry(l)
                && !self.net.line_path(l).is_empty() && !self.net.runs_once(l, self.net.line_stops(l), self.net.line_path(l))
                && !self.net.line_exact.get(i).copied().unwrap_or(false)
                && !runs[1].is_empty() && !crate::track::runs::exact_closed(&runs[0]);
            if open {
                if let Some(d) = self.net.line_data(l) {
                    let bp = self.net.back_path(l).unwrap_or_default();
                    let view = super::net::View::of_built(self.was_built(l));
                    if let Some(routed) = resplit_on_track(&self.net, l, &d, Some([&d.path, &bp]), view, &cx) {
                        let ok = {
                            let rr = routed.run_rules(&self.net);
                            self.net.check_route_with(l, &routed.stops, &routed.path, false, routed.back.as_ref(), routed.rules(&rr, l), routed.circuit.runs()).is_ok()
                        };
                        if ok && self.net.set_line(l, Some(routed)).is_ok() {
                            continue;
                        }
                    }
                }
            }
            if !self.net.invariant_line(l) {
                if self.net.line_ok(l) && !self.net.is_bus(l) && !self.net.is_ferry(l) && self.net.line_exact.get(i).copied().unwrap_or(false) {
                    self.settle_exact(l);
                }
                if !self.net.invariant_line(l) {
                    continue;
                }
            }
            let mut circuit = self.net.line_circuit[i].clone();
            let paths = [self.net.line_path(l).to_vec(), self.net.back_path(l).unwrap_or_default()];
            circuit.settle_auto(&self.net, &paths, self.net.line_balloon(l), self.net.line_exact.get(i).copied().unwrap_or(false));
            if circuit != self.net.line_circuit[i] {
                if let Some(d) = self.net.line_data(l) {
                    let _ = self.net.set_line(l, Some(crate::track::net::LineData { circuit, ..d }));
                }
            }
            if self.net.stops_off_path(l) && !self.net.cycle_lenient {
                let Some(mut d) = self.net.line_data(l) else { continue };
                if super::net::CycleInput::on_track(&self.net, l, &mut d, super::net::View::of_built(self.was_built(l)))
                    && (d.path.as_slice() != self.net.line_path(l) || d.circuit.runs() != self.net.line_runs(l) || d.back != self.net.line_back[i])
                    && {
                        let rr = d.run_rules(&self.net);
                        self.net.check_route_with(l, &d.stops, &d.path, self.net.runs_once(l, &d.stops, &d.path), d.back.as_ref(), d.rules(&rr, l), d.circuit.runs()).is_ok()
                    }
                {
                    let _ = self.net.set_line(l, Some(d));
                }
            }
        }
    }

    /// Store exact line `l` again where that changes its stop list (only while it has no route) or fills a platform.
    /// Only a changed stop list looks for a route: any other line without one stood still in the save, and still does.
    fn settle_exact(&mut self, l: u32) {
        let Some(d) = self.net.line_data(l) else { return };
        let relisted = d.path.is_empty() && {
            let mut synced = d.clone();
            synced.sync_stops(&self.net);
            synced.stops != d.stops
        };
        if !relisted && !crate::track::runs::fill_exact_blanks(&self.net, &mut d.circuit.clone()) {
            return;
        }
        let _ = self.net.set_line(l, Some(d));
        if !relisted {
            return;
        }
        let Some(mut r) = self.net.line_data(l) else { return };
        let routed = super::net::CycleInput::on_track(&self.net, l, &mut r, super::net::View::of_built(self.was_built(l)))
            && {
                let rr = r.run_rules(&self.net);
                self.net.check_route_with(l, &r.stops, &r.path, self.net.runs_once(l, &r.stops, &r.path), r.back.as_ref(), r.rules(&rr, l), r.circuit.runs()).is_ok()
            }
            && self.net.set_line(l, Some(r)).is_ok();
        self.net.line_broken[l as usize] = !routed && self.net.check_line(l).is_err();
    }

    /// T-3961 (07-saves step 6): every old station node whose two pieces join into one of the same length, to
    /// `legacy::MERGE_TOL_M`, becomes an anchor on the joined piece, with no undo and before the service is worked out:
    /// the station keeps its node's id, so everything keyed by it stays, and lines are written in parts. Rounds of
    /// merges that share no piece, each derived once, until no station is left to merge (neighbours share a piece, and
    /// the next round reads the pieces the last one made). A line the merge left broken that ran before keeps the
    /// stations on it as nodes and tries the rest again; if no merged station was on a broken line, it undoes it all.
    /// How many stations became anchors, in how many rounds.
    pub fn merge_old_stations(&mut self) -> (usize, usize) {
        let ran: Vec<bool> = (0..self.net.line_count() as u32).map(|l| self.net.line_ok(l) && self.net.check_line(l).is_ok()).collect();
        let mut kept: std::collections::HashSet<u32> = std::collections::HashSet::new();
        let mut rounds = 0;
        loop {
            let (mut undo, mut applied, mut merged) = (vec![], vec![], 0);
            // a station refused in one round is refused again unless a merge changed a piece it reads (it then ends the
            // joined piece) or it lost only to a neighbour's merge: later rounds look at those alone, in id order
            let mut look: Vec<u32> = (0..self.net.node_count() as u32).collect();
            for _ in 0..MERGE_ROUNDS {
                let mut pins = super::legacy::line_pins(&self.net);
                pins.extend(kept.iter().copied());
                let mut used = std::collections::HashSet::new();
                let mut next = vec![];
                let before = merged;
                for &n in &look {
                    let Ok(m) = super::legacy::station_merge_within(&self.net, n, super::legacy::MERGE_TOL_M, &pins) else { continue };
                    if used.contains(&m.keep) || used.contains(&m.gone) {
                        next.push(n);
                        continue;
                    }
                    used.extend([m.keep, m.gone]);
                    next.extend([m.joined.a, m.joined.b]);
                    let mut lines: Vec<u32> = self.net.lines_on_edge(m.keep).iter()
                        .chain(self.net.lines_on_edge(m.gone).iter())
                        .copied()
                        .filter(|&l| self.net.line_ok(l) && !self.net.is_bus(l) && !self.net.is_ferry(l))
                        .collect();
                    lines.sort_unstable();
                    lines.dedup();
                    if let Ok(inv) = self.apply_raw(Op::Batch(super::legacy::merge_ops(&self.net, &m))) {
                        undo.push(inv);
                        applied.push((n, lines));
                        merged += 1;
                    }
                }
                let t = self.net.take_touch();
                self.net.derive(&t);
                if merged == before {
                    break;
                }
                rounds += 1;
                next.sort_unstable();
                next.dedup();
                look = next;
            }
            let broken: std::collections::HashSet<u32> = (0..self.net.line_count() as u32)
                .filter(|&l| ran[l as usize] && self.net.check_line(l).is_err())
                .collect();
            if broken.is_empty() {
                return (merged, rounds);
            }
            for inv in undo.into_iter().rev() {
                let _ = self.apply_raw(inv);
            }
            let t = self.net.take_touch();
            self.net.derive(&t);
            let mut blamed = false;
            for (n, lines) in applied {
                if lines.iter().any(|l| broken.contains(l)) {
                    blamed |= kept.insert(n);
                }
            }
            if !blamed {
                return (0, rounds);
            }
        }
    }

    /// T-7192/T-7202: owe a `line_end_k` search to every line changed or nudged by an edit,
    /// plus every line sharing a passing station or merge with one of them before (`was`) or after,
    /// adding to any lines already in `end_k_owed`.
    pub(super) fn owe_end_k(&mut self, changed: &[u32], weekend: &[u32], nudged: &[u32], was: Vec<u32>) {
        let mut owed: Vec<u32> = changed.iter().chain(weekend).chain(nudged).copied().collect();
        owed.sort_unstable();
        owed.dedup();
        if owed.is_empty() && was.is_empty() {
            return;
        }
        for r in self.svc.cap.resources_of_lines(owed.iter().copied(), true) {
            let r = r as usize;
            if self.svc.cap.wait_point(r).is_some() || self.svc.cap.wire_kind(r) == 12 {
                owed.extend(self.svc.cap.users_of(r).iter().map(|u| u.line));
            }
        }
        owed.extend(was);
        owed.extend(self.end_k_owed.iter().copied());
        owed.sort_unstable();
        owed.dedup();
        self.end_k_owed = owed;
    }

    /// T-3346 stage 2: each train's own timetable worked out again (`timing::retime`), once the
    /// service has settled and the departures are placed.
    pub fn retime(&mut self) {
        self.retime_with(false, None);
    }

    /// `snap`: the lines as an open owed run found them, so the keys of the timing and gap groups are read again only for
    /// those moved since; None reads every line's.
    pub(super) fn retime_with(&mut self, old_load: bool, snap: Option<&RunSnap>) {
        let mut changed = vec![];
        let found = self.gap_and_time(snap, &mut changed);
        let mut moved = vec![];
        for (l, k) in found {
            let i = l as usize;
            if i >= self.net.line_count() || self.net.end_k_of(i) == k {
                continue;
            }
            if k.iter().any(Option::is_some) {
                if self.net.line_end_k.len() <= i {
                    self.net.line_end_k.resize(i + 1, [None; SLOTS]);
                }
                self.net.line_end_k[i] = k;
            } else if i < self.net.line_end_k.len() {
                self.net.line_end_k[i] = k;
            }
            self.svc.lines.make_mut(i).resolve(&self.net, i);
            moved.push(l);
        }
        if moved.is_empty() || self.svc.timing_held.is_some() {
            return;
        }
        #[cfg(test)]
        crate::track::scans::count("rt.own_end_rounds", 1);
        #[cfg(test)]
        let mut to = crate::track::scans::start();
        let outer = self.settle_scope.replace(self.sharing_closure(&moved));
        self.settle_weekdays(false);
        if self.net.rest_solved {
            let rest: Vec<u32> = if old_load {
                moved.iter().copied().filter(|&l| self.net.line_auto[l as usize].is_none()).collect()
            } else {
                moved.clone()
            };
            if !rest.is_empty() {
                let w_moved = self.settle_weekend_for(&rest);
                self.place_moved_weekends(&w_moved);
            }
        }
        self.settle_scope = outer;
        self.svc.note_changed(&moved);
        #[cfg(test)]
        crate::track::scans::lap(&mut to, "rt.own_end_settle");
        self.gap_and_time(snap, &mut changed);
    }

    /// Marks in `changed` the lines moved since `snap` (every line with none). A mark stays for the rest of the run: a line
    /// back as `snap` has it can still be in the keys as an earlier round left it.
    fn note_moved_lines(&self, snap: Option<&RunSnap>, changed: &mut Vec<bool>) {
        changed.resize(self.svc.lines.len(), snap.is_none());
        for l in snap.map_or(vec![], |s| s.changed_lines(self)) {
            if let Some(c) = changed.get_mut(l) {
                *c = true;
            }
        }
    }

    /// The gap pass, then the trains' own timetables worked out from its moves. The pass reads the pairs timed at the
    /// player's spacing (`timing::spaced_pairs`) and each slot's own timetable without the stored end wait
    /// (`line_trips_plain`), so neither its moves nor that wait feeds back into it and one round is enough. The exception is
    /// a line with auto-space on, whose stored wait is room for the pass.
    fn gap_and_time(&mut self, snap: Option<&RunSnap>, changed: &mut Vec<bool>) -> Vec<(u32, [Option<[u32; 2]>; SLOTS])> {
        #[cfg(test)]
        crate::track::scans::count("rt.gap_rounds", 1);
        #[cfg(test)]
        let mut tg = crate::track::scans::start();
        self.clamp_moves();
        self.note_moved_lines(snap, changed);
        self.gap_left = self.gap_moves(changed);
        #[cfg(test)]
        crate::track::scans::lap(&mut tg, "rt.gap_moves");
        let owed = std::mem::take(&mut self.end_k_owed);
        self.note_moved_lines(snap, changed);
        let found = super::timing::retime(&self.net, &mut self.svc, &owed, changed);
        #[cfg(test)]
        crate::track::scans::lap(&mut tg, "rt.timing_retime");
        found
    }

    /// T-3542: after an edit split or joined the slots (`Network::refresh_slots`, from `old`): the
    /// slots it split off start from what their periods ran (`Network::seed_slots`), those it joined
    /// go back to as made, and everything is worked out again as a load with saved rates does, the
    /// rates taken as they stand and the departures kept. Only stale weekend rates
    /// trigger a weekend settle here, as on load (London's weekends at 70% took 9 s natively).
    pub(super) fn reslot(&mut self, old: [usize; 5]) {
        self.net.seed_slots(old);
        if let Some((set, solved)) = self.restore_to.take() {
            self.put_rates(&set);
            if solved != self.net.rest_solved {
                self.net.rest_solved = solved;
                self.svc_rest = None;
            }
            self.put_phases(&set);
        } else if self.svc.timing_held.is_none() {
            self.end_k_owed = (0..self.net.line_count() as u32).collect();
        }
        let settled = self.net.rates_settled;
        (self.net.rates_from_save, self.net.phases_placed) = (settled, true);
        // trains already running keep their patterns (each era carries its own slots)
        let svc = &mut self.svc;
        let kept = (std::mem::take(&mut svc.eras), std::mem::take(&mut svc.shifts), std::mem::take(&mut svc.waited));
        self.reload();
        (self.svc.eras, self.svc.shifts, self.svc.waited) = kept;
    }

    /// T-3542: the edit that sets the game's rows (`line` None) or line `line`'s own (0: the game's)
    /// to `rows`, with what the switch does to each line it moves: a row split in two gives both its
    /// trains (and headway); rows joined into one take the most trains of them (the shortest headway),
    /// so no period quietly loses service. Weekend counts set by hand alike. None if nothing changes.
    pub fn rows_ops(&self, line: Option<u32>, rows: u8) -> Option<Op> {
        let net = &self.net;
        let now = match line { None => net.rows_default, Some(l) => *net.line_rows.get(l as usize)? };
        if now == rows {
            return None;
        }
        let mut ops = vec![Op::Rows { line, rows }];
        // a line back to the game's rows takes the game's hours too; one taking its own rows keeps
        // the game's hours as its own, so the game's next hours leave it as it is
        let own_hours = |l: u32| net.line_x.get(l as usize).is_some_and(|x| x.hours != [0; 5]);
        let hours_after = match (line, rows) {
            (Some(l), 0) if own_hours(l) => Some([0; 5]),
            (Some(l), _) if rows != 0 && !own_hours(l) && net.line_rows.get(l as usize) == Some(&0) => Some(net.hours_default),
            _ => None,
        };
        if let Some(cuts) = hours_after { ops.push(Op::Hours { line, cuts }); }
        // a line's rows after the edit
        let after = |l: usize| -> usize {
            let own = if line.is_some() { rows } else { net.line_rows[l] };
            let game = if line.is_none() { rows } else { net.rows_default };
            (if own == 0 { game } else { own } as usize).clamp(ROWS_MIN, ROWS_MAX)
        };
        let lines: Vec<u32> = match line {
            None => net.game_schedule_lines().collect(),
            Some(id) if net.line_ok(id) => vec![id],
            Some(_) => return None,
        };
        for l in lines {
            let (i, from) = (l as usize, net.rows(l as usize));
            let to = after(i);
            if from == to { continue; }
            // each new row's value from the old places of its periods: the most, or the shortest
            // headway that is some
            let remap = |p: [u32; 5], most: bool| -> [u32; 5] {
                let mut out = p;
                for &k in ROW_PLACES[to - ROWS_MIN] {
                    let olds = (0..5).filter(|&q| PERIOD_PLACE[to - ROWS_MIN][q] == k).map(|q| p[PERIOD_PLACE[from - ROWS_MIN][q]]);
                    out[k] = if most { olds.max().unwrap_or(0) } else { olds.filter(|&h| h > 0).min().unwrap_or(0) };
                }
                out
            };
            let Some(d) = net.line_data(l) else { continue };
            let mut x = d.x;
            if let Some(c) = hours_after { x.hours = c; }
            if let Some(t) = net.trains_of(i) {
                let (m, tx) = unplace(remap(t, true));
                x.trains = tx;
                match net.auto_of(i) {
                    Some(a) => {
                        let (am, ax) = unplace(remap(a, false));
                        x.auto = ax;
                        ops.push(Op::AutoTrains { id: l, auto: Some(am), trains: Some(m) });
                    }
                    None => ops.push(Op::TrainCounts { id: l, trains: Some(m), tph: d.tph }),
                }
            }
            if let Some(c) = d.weekend.counts {
                let (m, cx) = unplace(remap(places(c, x.weekend_counts), true));
                let (h, hx) = unplace(remap(places(d.weekend.headways, x.weekend_headways), false));
                (x.weekend_counts, x.weekend_headways) = (cx, hx);
                ops.push(Op::Weekend { id: l, weekend: Weekend { counts: Some(m), headways: h, ..d.weekend } });
            }
            if x != d.x {
                ops.push(Op::Extra { id: l, x });
            }
        }
        Some(Op::Batch(ops))
    }

    /// T-1925: place `lines`' departures (`spacing::place`) into `Network::line_phase`, and where
    /// their spare time stands into `line_split` (T-2972), with where that of the lines `beside` them stands.
    pub(super) fn place_departures(&mut self, lines: &[u32], beside: &[u32]) {
        let mut phase = std::mem::take(&mut self.net.line_phase);
        let mut split = std::mem::take(&mut self.net.line_split);
        super::spacing::place(&self.net, &self.svc, lines, beside, &mut phase, &mut split);
        self.net.line_phase = phase;
        self.net.line_split = split;
    }

    // Missing weekend entries inherit weekday timing, even when the weekdays have nonzero phases.
    pub(super) fn clear_weekend_if_shared(&mut self) -> bool {
        if self.net.rest_solved {
            return false;
        }
        self.net.line_phase_rest.clear();
        self.net.line_split_rest.clear();
        true
    }

    /// T-3735: `place_departures` on weekends, into `line_phase_rest` and `line_split_rest`: those of
    /// `lines` that run other rates then (`Network::runs_own_weekend`) are placed among every line's
    /// weekend trains, on the weekends' rates and headways swapped in as `settle_weekend`
    /// swaps them. The service placed on is the weekdays': weekend trains run its timetables. Every
    /// other line keeps a copy of its weekday phases and splits, as it runs its weekday departures.
    ///
    /// Of the lines `beside` them, only those running their own weekend rates are placed (`place_departures`).
    ///
    /// T-7462: only the lines in scope, which hold `lines`, `beside` and every line sharing track with them, and those a nudge
    /// moved (`nudged`) are read and written; every line where no weekend departures are kept yet.
    pub(super) fn place_weekend(&mut self, lines: &[u32], nudged: &[u32], beside: &[u32]) {
        if self.clear_weekend_if_shared() {
            return;
        }
        let n = self.net.line_count();
        let (mut phase, mut split) = (std::mem::take(&mut self.net.line_phase_rest), std::mem::take(&mut self.net.line_split_rest));
        let mut walk: Vec<u32> = if phase.is_empty() { (0..n as u32).collect() } else { self.scope().lines.iter().chain(nudged).copied().filter(|&l| (l as usize) < n).collect() };
        walk.sort_unstable();
        walk.dedup();
        let before: Vec<_> = walk.iter().map(|&l| (phase.get(l as usize).copied(), split.get(l as usize).copied())).collect();
        phase.extend((phase.len()..n).map(|l| self.net.line_phase_of(l as u32)));
        split.extend((split.len()..n).map(|l| self.net.line_split_of(l as u32)));
        let own: Vec<bool> = walk.iter().map(|&l| self.net.runs_own_weekend(l as usize)).collect();
        let share = |net: &Network, phase: &mut [[f32; SLOTS]], split: &mut [[f32; SLOTS]]| {
            for (&l, &own) in walk.iter().zip(&own) {
                let i = l as usize;
                if !own {
                    (phase[i], split[i]) = (net.line_phase_of(l), net.line_split_of(l));
                }
                // T-4510: the slots a player held on weekends stay where they were held
                net.overlay_rest_holds(l, &mut phase[i]);
            }
        };
        share(&self.net, &mut phase, &mut split);
        let with_own = |ls: &[u32]| -> Vec<u32> { ls.iter().copied().filter(|l| walk.binary_search(l).is_ok_and(|k| own[k])).collect() };
        let (todo, beside_own) = (with_own(lines), with_own(beside));
        #[cfg(test)]
        assert!(lines.iter().chain(beside).all(|&l| walk.binary_search(&l).is_ok() || !self.net.runs_own_weekend(l as usize)), "a line to place on weekends is outside the settle's scope");
        if !todo.is_empty() || !beside_own.is_empty() {
            let counts = self.weekend_own_of(walk.iter().copied());
            let week = self.swap_in_weekend(&counts);
            std::mem::swap(&mut self.net.line_tph, &mut self.net.line_tph_rest);
            std::mem::swap(&mut self.net.line_phase, &mut phase);
            std::mem::swap(&mut self.net.line_split, &mut split);
            // (the lattices read while placing are the weekends', in the weekdays' fields)
            self.net.rest_solved = false;
            self.net.placing_rest = true;
            self.place_departures(&todo, &beside_own);
            self.net.placing_rest = false;
            self.net.rest_solved = true;
            std::mem::swap(&mut self.net.line_phase, &mut phase);
            std::mem::swap(&mut self.net.line_split, &mut split);
            std::mem::swap(&mut self.net.line_tph, &mut self.net.line_tph_rest);
            self.put_back_weekdays(week);
            // a line placed alongside (its spare time moved) that runs its weekday pattern keeps it
            share(&self.net, &mut phase, &mut split);
        }
        #[cfg(test)]
        for l in (0..n as u32).filter(|&l| self.net.line_ok(l) && !self.net.runs_own_weekend(l as usize)) {
            let mut p = self.net.line_phase_of(l);
            self.net.overlay_rest_holds(l, &mut p);
            assert!((phase[l as usize], split[l as usize]) == (p, self.net.line_split_of(l)), "line {l} runs its weekday departures on weekends but keeps others");
        }
        let moved: Vec<u32> = walk.iter().zip(&own).zip(&before).filter(|&((&l, &own), &was)| own && was != (Some(phase[l as usize]), Some(split[l as usize]))).map(|((&l, _), _)| l).collect();
        self.net.line_phase_rest = phase;
        self.net.line_split_rest = split;
        // their weekend departures are drawn again
        self.svc.note_changed(&moved);
    }

    /// The bus lines timed again after street speeds were added (T-1577); nothing else is touched. With `area`, the
    /// lon/lat box of the grid just added (the last one, T-4155), only the lines whose route meets it and whose pace it
    /// moves (T-4585), and every BRT line with one of them (their lanes are worked out together): a grid only speaks where
    /// no earlier one does, and a bus samples the streets along its route's points. None when no line's pace moves.
    /// Returns how many lines were timed again.
    pub fn rework_buses(&mut self, area: Option<[f64; 4]>) -> usize {
        let mut buses = self.net.bus_lines();
        if let Some([w, s, e, n]) = area {
            // degrees: a straight stretch of route bows this little off its ends' box in a conic frame
            const SLACK: f64 = 0.02;
            let frame = self.net.frame();
            let meets = |l: u32| {
                self.net.line_bus[l as usize].as_ref().is_some_and(|r| {
                    let mut b = [f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY];
                    for p in &r.points {
                        let (lon, lat) = frame.to_lonlat(p[0], p[1]);
                        b = [b[0].min(lon), b[1].min(lat), b[2].max(lon), b[3].max(lat)];
                    }
                    b[0] - SLACK <= e && b[2] + SLACK >= w && b[1] - SLACK <= n && b[3] + SLACK >= s
                })
            };
            let mut hit: Vec<u32> = buses.iter().copied().filter(|&l| meets(l)).collect();
            // T-4585: a load puts in the speeds of every zone near its buses first, so a zone's speeds landing later (a
            // view's) mostly move no bus; timing the lines again then only settles the network again, and a settle is
            // path dependent (T-4239): on a big save it moved lines, so the network changed with no edit
            let paces = |net: &Network, ls: &[u32]| -> Vec<super::bus::Pace> {
                ls.iter().map(|&l| net.line_bus[l as usize].as_ref().map_or_else(Default::default, |r| super::bus::route_pace(net, &r.points, &r.kinds))).collect()
            };
            let now = paces(&self.net, &hit);
            let new = self.net.streets.grids.pop();
            let was = paces(&self.net, &hit);
            self.net.streets.grids.extend(new);
            let mut k = 0;
            hit.retain(|_| {
                k += 1;
                now[k - 1] != was[k - 1]
            });
            let brt = |l: u32| self.net.line_bus[l as usize].as_ref().is_some_and(|r| r.brt_any());
            if hit.iter().any(|&l| brt(l)) {
                hit.extend(buses.iter().copied().filter(|&l| brt(l)));
                hit.sort_unstable();
                hit.dedup();
            }
            buses = hit;
        }
        if buses.is_empty() {
            return 0;
        }
        self.svc.update(&self.net, &buses, &[], false);
        self.svc_rest = None;
        self.settle_train_counts(!self.net.rates_from_save);
        self.retime();
        buses.len()
    }

    /// Solve headways from a fixed whole-line fleet and the capacity-adjusted round trip.
    /// A positive derivative bound damps feedback from shared resources.
    /// Runs on edits only, with a bounded number of global capacity solves.
    /// Levels share no capacity, so each level settles on its own and a level already within
    /// tolerance is left alone to the bit: demand keeps its periods only then (T-124, T-415).
    /// T-1146: a line a loaded save left with no train allocation (a frequency-scheduled line)
    /// takes the whole trains its trains per hour need over the round trip the service has worked
    /// out for it (`LineSvc::fleet`), then the counts settle as for any line. A broken line takes
    /// none. Nothing in the game makes such a line any more; this is the one way out of one.
    /// Returns whether any line was given trains.
    pub fn allocate_unallocated(&mut self) -> bool {
        let mut any = false;
        for l in 0..self.net.line_count() {
            if !self.net.line_ok(l as u32) || self.net.line_trains[l].is_some() { continue; }
            let t = self.svc.lines.get(l).filter(|s| s.ok).map_or([0; 5], |s| self.net.places_most(l, s.trains));
            self.net.set_trains_of(l, Some(t));
            any = true;
        }
        if any { self.settle_train_counts(true); self.retime(); }
        any
    }

    /// T-5116: set each exact daily line's slot rates (`line_tph`) and physical fleet (`ls.trains`), of those in the settle's
    /// scope, from its explicit daily departure lists, noting each line either moved on. Returns the lines whose rates moved.
    pub(super) fn sync_daily_rates(&mut self) -> Vec<u32> {
        let (mut moved, mut noted) = (vec![], vec![]);
        let ps = self.net.period_slot();
        for l in self.scope().lines.iter().map(|&l| l as usize) {
            let Some(daily) = self.net.daily_of(l).cloned() else { continue };
            if !self.net.line_ok(l as u32) || !self.svc.lines.get(l).is_some_and(|s| s.ok) {
                continue;
            }
            let ls = &self.svc.lines[l];
            let tph = daily.slot_tph(WEEKDAYS, ls.one_way, ls.lead(&self.net, l), &ps);
            let rate_moved = self.net.line_tph[l] != tph;
            if rate_moved {
                self.net.line_tph[l] = tph;
                moved.push(l as u32);
            }
            let fleet = self.svc.daily_fleet(&self.net, l, WEEKDAYS);
            let trains = std::array::from_fn(|s| if tph[s] > 0.0 { fleet } else { 0 });
            let trains_moved = self.svc.lines[l].trains != trains;
            if trains_moved {
                self.svc.lines.make_mut(l).trains = trains;
            }
            if rate_moved || trains_moved {
                noted.push(l as u32);
            }
        }
        self.svc.note_changed(&noted);
        moved
    }

    /// T-4547: per line a nudge moves the phase of, its stored moves before and as they
    /// stand once the nudge has moved their departures: a move of a departure in a slot whose phase moves by `d` has its key
    /// moved by `d` (the 7:32 stays the 7:32 the row now runs). Moves of a departure no slot of the nudge sets, and moves
    /// waiting, stay. Weekend rows follow with the weekend moves (T-4549).
    pub(super) fn shift_moves(&self, set: &[super::nudge::NudgeSet]) -> Vec<(u32, Vec<Move>, Vec<Move>)> {
        let mut out: Vec<(u32, Vec<Move>, Vec<Move>)> = vec![];
        for x in set.iter().filter(|x| !x.weekend && self.net.line_ok(x.line)) {
            let Some(p) = x.phase else { continue };
            let d = (p - self.net.line_phase_of(x.line)[x.slot as usize]) as f64;
            if d.abs() < 1e-6 {
                continue;
            }
            let t = x.line;
            let l = t as usize;
            let i = match out.iter().position(|o| o.0 == t) {
                Some(i) => i,
                None => {
                    let st = self.net.stored_moves(l).to_vec();
                    if st.is_empty() {
                        continue;
                    }
                    out.push((t, st.clone(), st));
                    out.len() - 1
                }
            };
            let Some(lat) = self.svc.lattice(&self.net, l) else { continue };
            let mut buf = vec![];
            // matched on the list as it was, so a move shifted for one slot is not tried against the next
            let was = out[i].1.clone();
            for (k, m) in was.iter().enumerate() {
                if !matches!(m.kind, super::moves::MoveKind::Own | super::moves::MoveKind::With) {
                    continue;
                }
                if super::service::move_dep(&lat, m, self.svc.ref_day_row(l, m.row as usize), &mut buf).is_some_and(|dep| dep.1 == x.slot) {
                    let now = &mut out[i].2[k];
                    now.at = (now.at + d).rem_euclid(86400.0);
                }
            }
        }
        out.retain(|o| o.1 != o.2);
        out
    }

    /// T-3297: the whole network to the other running side, in place (ids kept): the single track
    /// `Network::flip_reversals` names turned round, every line the flip leaves broken moved through
    /// its same stops where it can be, every line that ran kept on built track where a built way serves
    /// its stops, and everything derived again. Not undoable: the history is dropped, as what it holds was
    /// drawn for the other side. The pieces turned round, the lines moved, and the lines left broken or with no built
    /// route.
    pub fn flip_right_hand(&mut self) -> (Vec<u32>, Vec<u32>, Vec<u32>) {
        let was_broken = self.net.line_broken.clone();
        // Read before the returns are cleared: a line with no return doesn't count as constructed.
        let ran: Vec<bool> = (0..self.net.line_count() as u32)
            .map(|l| self.net.line_ok(l) && !self.net.is_bus(l) && !self.net.is_ferry(l) && !was_broken[l as usize] && self.net.line_constructed(l))
            .collect();
        let reversed = self.net.flip_reversals();
        for &e in &reversed {
            let w = self.net.oneway_of(e);
            self.net.edge_recs[e as usize].set_way(3 - w);
        }
        // T-4770: a bundle running ways of its own turns them with the side, as the running side's turn
        for e in 0..self.net.edge_count() {
            if self.net.edge_ok(e as u32) && self.net.edge_recs[e].own_ways() {
                self.net.edge_recs[e].mirror_ways();
            }
        }
        self.net.right_hand = !self.net.right_hand;
        // Per line, the platform picked at each run's last stop.
        let had: Vec<[Option<u8>; 2]> = (0..self.net.line_count() as u32)
            .map(|l| {
                let runs = self.net.line_runs(l);
                [0, 1].map(|r| runs[r].last().filter(|s| s.picked()).and_then(|s| s.place))
            })
            .collect();
        self.reload_turned(|_| true);
        self.undo.clear();
        self.redo.clear();
        let (mut ops, mut moved, mut broken) = (vec![], vec![], vec![]);
        let (net, cx) = (&self.net, crate::track::complexes::ComplexesOnce::new());
        for l in 0..net.line_count() as u32 {
            let li = l as usize;
            let newly_broken = net.line_broken[li] && !was_broken[li];
            if !net.line_ok(l) || !(newly_broken || ran[li] && !net.line_constructed(l)) {
                continue;
            }
            if let Some(d) = net.line_data(l) {
                let view = super::net::View::of_built(ran[li]);
                // The reloads settled a line with no return as planned, so its split may be one for blueprint track.
                let resplit = if ran[li] { resplit_on_track(net, l, &d, None, view, &cx) } else { None };
                let routed = resplit
                    .or_else(|| {
                        let mut routed = d.clone();
                        super::net::CycleInput::on_track(net, l, &mut routed, view).then_some(routed)
                    })
                    .or_else(|| keep_an_end(net, l, &d, had[li], view));
                if let Some(routed) = routed {
                    if newly_broken || routed != d {
                        ops.push(Op::Line { id: l, data: Some(routed) });
                        moved.push(l);
                    }
                    continue;
                }
            }
            // (newly broken, or it ran and now has no built route: either way the player is told)
            broken.push(l);
        }
        if !ops.is_empty() {
            if self.apply_and_derive(Op::Batch(ops)).is_ok() {
                self.reload();
            } else {
                broken.extend(moved.drain(..).filter(|&l| self.net.line_broken[l as usize]));
            }
            self.undo.clear();
            self.redo.clear();
        }
        (reversed, moved, broken)
    }

    #[cfg(any(test, not(target_arch = "wasm32")))]
    pub(crate) fn turn_pieces(&mut self, pieces: &[bool]) {
        for (tracks, &turn) in self.net.edge_recs.iter_mut().zip(pieces) {
            if turn {
                tracks.turn_round(self.net.right_hand);
            }
        }
        self.reload_turned(|e| pieces[e as usize]);
    }

    fn reload_turned(&mut self, turned: impl Fn(u32) -> bool) {
        // Kept returns can now run against the track.
        self.net.line_back.iter_mut().for_each(|b| *b = None);
        // junction capacity moves with the side: rates are settled again, not kept from the save
        self.net.rates_from_save = false;
        self.reload();
        // T-4033: a double's tracks swap ways with the side, so each entry, waypoint and picked platform takes the track
        // that runs its way now
        let mut rekeyed = false;
        for l in 0..self.net.line_count() as u32 {
            let Some(mut d) = self.net.line_data(l).filter(|_| self.net.line_ok(l)) else { continue };
            let path: Vec<PathEntry> = d.path.iter().map(|&p| self.net.rekeyed(p).unwrap_or(p)).collect();
            let was = d.circuit.clone();
            d.circuit.each_spot(|v| {
                if turned(v.piece) {
                    v.key = self.net.switched_key(v.piece, v.key);
                }
            });
            d.circuit.each_stop(|s| {
                let its_piece_turned = || self.net.home_of(s.node).is_some_and(|home| turned(home.0));
                if let Some(place) = s.place.filter(|_| s.picked() && its_piece_turned()) {
                    s.repick(self.net.switched_place(s.node, place));
                }
            });
            if path != d.path || d.circuit != was {
                d.path = path;
                // (dropped below, but on the line until then: its waypoints may take new places in the stop order here)
                for p in d.back.iter_mut().flat_map(|b| &mut b.path) {
                    *p = self.net.rekeyed(*p).unwrap_or(*p);
                }
                rekeyed |= self.net.set_line(l, Some(d)).is_ok();
            }
        }
        if rekeyed {
            self.net.line_back.iter_mut().for_each(|b| *b = None);
            self.reload();
        }
    }
}

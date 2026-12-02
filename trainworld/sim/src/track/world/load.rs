use super::*;

/// T-3961: most rounds of `TrackWorld::merge_old_stations` (each merges a station of every pair of neighbours).
const MERGE_ROUNDS: usize = 64;

impl TrackWorld {
    pub fn new(net: Network) -> TrackWorld {
        Self::loaded(net, false)
    }

    /// `new`, and with `merge` the station nodes an old save has joined into anchors on the way (T-3961,
    /// `merge_old_stations`), before the service is worked out from the network.
    pub fn loaded(net: Network, merge: bool) -> TrackWorld {
        // T-4550: a save's moved trains run from the start, as they did before it was saved (clamped at the first `retime`)
        let mut svc = Service::default();
        svc.moves = net.line_moves.clone();
        let mut w = TrackWorld { net, svc, gap_on: !cfg!(test), gap_left: 0, gap_cache: Default::default(), undo: vec![], redo: vec![], restore_to: None, switching: None, settle_scope: None, settle_edited: vec![], settle_edited_rest: vec![], settle_reshare: vec![], settle_reshare_rest: vec![], off_history: false, svc_rest: None, weekend_as_saved: false, rebuild_all: false, pace_in: vec![], pace_in_rest: vec![], owed: None, owed_done: None, runs: 0, #[cfg(feature = "track-api")] sketch_shares: vec![] };
        w.reload_with(merge, true);
        w
    }

    /// Derive everything from the inputs (after a load or a bulk build).
    pub fn reload(&mut self) {
        self.reload_with(false, false);
    }

    pub(crate) fn reload_with(&mut self, merge: bool, load: bool) {
        // (everything is worked out below)
        self.owed = None;
        self.owed_done = None;
        self.svc.note_all();
        self.svc_rest = None;
        self.net.touch_all();
        let t = self.net.take_touch();
        self.net.derive(&t);
        if !self.net.bundles_known {
            super::legacy::find_bundles(&mut self.net);
        }
        // T-3974: a save's old crossover diagonals are plain pieces from here (limited to 50 km/h as loaded)
        self.net.loaded_crossovers.clear();
        // T-3954: a save from before kept returns (or a line that kept none) routes them once here
        self.net.keep_old_picks();
        if load {
            self.net.sync_back_vias();
        }
        self.net.keep_backs();
        if merge {
            self.merge_old_stations();
        }
        // T-3971: a station saved with its passing loop only drawn gets the loop as real track
        if load {
            self.lay_old_loops();
            // T-3972: and one saved with passing tracks gets them as real track
            self.lay_old_passing();
        }
        // T-4772: each line's platform picks as its path and return stop (a save from before them, or one they drifted in)
        self.net.keep_plats();
        // T-5170: older saves without `LSS1` compute and store every faced station's spread once on load
        if !self.net.spreads_known {
            self.net.init_legacy_spreads();
        }
        // T-5003: make/update derived share slots on load/reload when `shares_on` is enabled
        if self.net.shares_on {
            self.adopt_twins_to_shares();
            self.sync_shares_on_load();
        }
        self.svc.update_all(&self.net);
        self.weekend_as_saved = self.net.rates_from_save && self.net.rest_solved;
        self.pace_in.clear();
        if self.net.pace_from_save {
            // T-3233: the save's rates were settled with its pacing; pacing again would move them
            self.sync_daily_rates();
            self.settle_unpaced(false);
            self.pace_merges(true);
            self.settle_weekend(false);
            self.sync_daily_rates();
        } else {
            self.settle_train_counts(!self.net.rates_from_save);
        }
        self.weekend_as_saved = false;
        // T-1925: a network without phases (an older save, a new world) has every line placed once,
        // in id order; a reload for new water keeps them
        if !self.net.phases_placed {
            let all: Vec<u32> = (0..self.net.line_count() as u32).collect();
            self.place_departures(&all);
            self.pin_twin_phases();
            self.net.phases_placed = true;
        }
        // T-3735: the weekends' too, where a save carried none (`LWP1`)
        if !self.net.rest_solved || self.net.line_phase_rest.is_empty() {
            let all: Vec<u32> = (0..self.net.line_count() as u32).collect();
            self.place_weekend(&all);
        }
        self.retime();
    }

    /// T-3961 (07-saves step 6): every old station node whose two pieces join into one of the same length, to
    /// `legacy::MERGE_TOL_M`, becomes an anchor on the joined piece, with no undo and before the service is worked out:
    /// the station keeps its node's id, so everything keyed by it stays, and lines are written in parts. Rounds of
    /// merges that share no piece, each derived once, until no station is left to merge (neighbours share a piece, and
    /// the next round reads the pieces the last one made). A line the merge left broken that ran before undoes it all,
    /// and the network stays as it was. How many stations became anchors, in how many rounds.
    pub fn merge_old_stations(&mut self) -> (usize, usize) {
        let ran: Vec<bool> = (0..self.net.line_count() as u32).map(|l| self.net.line_ok(l) && self.net.check_line(l).is_ok()).collect();
        // a line written again in parts takes its rates from its rows (`set_line`), which loses a save's rates by slot
        // (`LPD1`, custom hours): they go back as they were, merged or undone
        let rates = self.net.line_tph.clone();
        let (mut undo, mut merged, mut rounds) = (vec![], 0, 0);
        // a station refused in one round is refused again unless a merge changed a piece it reads (it then ends the
        // joined piece) or it lost only to a neighbour's merge: later rounds look at those alone, in id order
        let mut look: Vec<u32> = (0..self.net.node_count() as u32).collect();
        for _ in 0..MERGE_ROUNDS {
            let pins = super::legacy::line_pins(&self.net);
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
                if let Ok(inv) = self.apply_raw(Op::Batch(super::legacy::merge_ops(&self.net, &m))) {
                    undo.push(inv);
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
        let broke = (0..self.net.line_count() as u32).any(|l| ran[l as usize] && self.net.check_line(l).is_err());
        if broke {
            for inv in undo.into_iter().rev() {
                let _ = self.apply_raw(inv);
            }
            let t = self.net.take_touch();
            self.net.derive(&t);
            self.net.line_tph = rates;
            return (0, rounds);
        }
        self.net.line_tph = rates;
        (merged, rounds)
    }

    /// T-3346 stage 2: each train's own timetable worked out again (`timing::retime`), once the
    /// service has settled and the departures are placed.
    pub fn retime(&mut self) {
        self.gap_and_time();
        // T-3931: where the trains' own timetables moved a headway line's round trip
        // (`timing::own_ends`), its counts follow it as the settle sizes them, and the trains are
        // timed again (a whole headway more at an end moves no departure, so this is one round
        // unless a full track keeps the train out). Not the pacing or the weekends: their rates
        // read no headway line's count while it has the trains its headway needs.
        for _ in 0..OWN_END_ROUNDS {
            if self.svc.timing_held.is_some() {
                break;
            }
            let moved = super::timing::own_ends(&self.net, &mut self.svc);
            if moved.is_empty() {
                break;
            }
            self.settle_unpaced(false);
            self.svc.note_changed(&moved);
            self.gap_and_time();
        }
    }

    /// The gap pass, then the trains' own timetables worked out from its moves. Which timed pairs the pass moves as one
    /// (`gap_pass::held_pairs`) is read from that timing, so after a load or the gap switched on, where no pair was read
    /// yet, the pass and the timing run again while the pairs change, and the first edit moves no train that a later one
    /// would not (T-4820). Settled, a pass costs nothing more: the pairs are the same.
    fn gap_and_time(&mut self) {
        for _ in 0..=GAP_ROUNDS {
            self.clamp_moves();
            self.gap_left = self.gap_moves();
            super::timing::retime(&self.net, &mut self.svc);
            if !self.gap_pairs_changed() {
                break;
            }
        }
    }

    /// T-3542: after an edit split or joined the slots (`Network::refresh_slots`, from `old`): the
    /// slots it split off start from what their periods ran (`Network::seed_slots`), those it joined
    /// go back to as made, and everything is worked out again as a load with saved rates does, the
    /// rates and pacing taken as they stand and the departures kept. The weekends keep their rates
    /// until the next edit settles them, as after a load (London's weekends at 70% took 9 s natively).
    pub(super) fn reslot(&mut self, old: [usize; 5]) {
        self.net.seed_slots(old);
        let settled = self.net.rates_settled;
        (self.net.rates_from_save, self.net.pace_from_save, self.net.phases_placed) = (settled, settled, true);
        // trains already running keep their patterns (each era carries its own slots)
        let (eras, shifts) = (std::mem::take(&mut self.svc.eras), std::mem::take(&mut self.svc.shifts));
        self.reload();
        (self.svc.eras, self.svc.shifts) = (eras, shifts);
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
        let lines: Vec<u32> = (0..net.line_count() as u32).filter(|&l| net.line_ok(l) && !net.is_twin(l) && match line {
            None => net.line_rows[l as usize] == 0,
            Some(id) => l == id,
        }).collect();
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
    /// their spare time stands into `line_split` (T-2972).
    pub(super) fn place_departures(&mut self, lines: &[u32]) {
        let mut phase = std::mem::take(&mut self.net.line_phase);
        let mut split = std::mem::take(&mut self.net.line_split);
        super::spacing::place(&self.net, &self.svc, lines, &mut phase, &mut split);
        self.net.line_phase = phase;
        self.net.line_split = split;
    }

    /// T-3735: `place_departures` on weekends, into `line_phase_rest` and `line_split_rest`: those of
    /// `lines` that run other rates then (`Network::runs_own_weekend`) are placed among every line's
    /// weekend trains, on the weekends' rates, headways and pacing swapped in as `settle_weekend`
    /// swaps them. The service placed on is the weekdays': weekend trains run its timetables. Every
    /// other line keeps a copy of its weekday phases and splits, as it runs its weekday departures.
    pub(super) fn place_weekend(&mut self, lines: &[u32]) {
        if !self.net.rest_solved {
            self.net.line_phase_rest.clear();
            self.net.line_split_rest.clear();
            return;
        }
        let n = self.net.line_count();
        let own: Vec<bool> = (0..n).map(|l| self.net.runs_own_weekend(l)).collect();
        let before = (std::mem::take(&mut self.net.line_phase_rest), std::mem::take(&mut self.net.line_split_rest));
        let copy = |net: &Network, own: &[bool], phase: &mut Vec<[f32; SLOTS]>, split: &mut Vec<[f32; SLOTS]>, from: &(Vec<[f32; SLOTS]>, Vec<[f32; SLOTS]>)| {
            phase.resize(n, [0.0; SLOTS]);
            split.resize(n, [0.5; SLOTS]);
            for l in 0..n {
                let (p, s) = if own[l] { (from.0.get(l), from.1.get(l)) } else { (None, None) };
                phase[l] = p.copied().unwrap_or_else(|| net.line_phase_of(l as u32));
                split[l] = s.copied().unwrap_or_else(|| net.line_split_of(l as u32));
                // T-4510: the slots a player held on weekends stay where they were held
                net.overlay_rest_holds(l as u32, &mut phase[l]);
            }
        };
        let (mut phase, mut split) = (vec![], vec![]);
        copy(&self.net, &own, &mut phase, &mut split, &before);
        let todo: Vec<u32> = lines.iter().copied().filter(|&l| own.get(l as usize) == Some(&true)).collect();
        let twins = (0..n).any(|t| self.net.is_twin(t as u32) && own.get(t) == Some(&true));
        if !todo.is_empty() || twins {
            let counts = self.weekend_own();
            let week = self.swap_in_weekend(&counts);
            std::mem::swap(&mut self.net.line_tph, &mut self.net.line_tph_rest);
            let paced = !self.net.line_pace_rest.is_empty();
            if paced { std::mem::swap(&mut self.net.line_pace, &mut self.net.line_pace_rest); }
            std::mem::swap(&mut self.net.line_phase, &mut phase);
            std::mem::swap(&mut self.net.line_split, &mut split);
            // (the lattices read while placing are the weekends', in the weekdays' fields)
            self.net.rest_solved = false;
            self.net.placing_rest = true;
            self.place_departures(&todo);
            self.net.placing_rest = false;
            self.pin_twin_phases();
            self.net.rest_solved = true;
            std::mem::swap(&mut self.net.line_phase, &mut phase);
            std::mem::swap(&mut self.net.line_split, &mut split);
            if paced { std::mem::swap(&mut self.net.line_pace, &mut self.net.line_pace_rest); }
            std::mem::swap(&mut self.net.line_tph, &mut self.net.line_tph_rest);
            self.put_back_weekdays(week);
            // a line placed alongside (its spare time moved) that runs its weekday pattern keeps it
            let placed = (phase, split);
            let (mut p2, mut s2) = (vec![], vec![]);
            copy(&self.net, &own, &mut p2, &mut s2, &placed);
            (phase, split) = (p2, s2);
        }
        let moved: Vec<u32> = (0..n as u32).filter(|&l| {
            let i = l as usize;
            before.0.get(i) != phase.get(i) || before.1.get(i) != split.get(i)
        }).filter(|&l| own[l as usize]).collect();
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

    /// T-5116: set each exact daily line's slot rates (`line_tph`) and physical fleet (`ls.trains`)
    /// from its explicit daily departure lists. Returns the lines whose rates moved.
    pub(super) fn sync_daily_rates(&mut self) -> Vec<u32> {
        let mut moved = vec![];
        let ps = self.net.period_slot();
        for l in 0..self.net.line_count() {
            let Some(daily) = self.net.daily_of(l).cloned() else { continue };
            if !self.net.line_ok(l as u32) || !self.svc.lines.get(l).is_some_and(|s| s.ok) {
                continue;
            }
            let ls = &self.svc.lines[l];
            let lead = (0.25 * (ls.runs[0].prof[MEDIUM].duration + ls.runs[1].prof[MEDIUM].duration)).clamp(0.0, 2.0 * 3600.0);
            let tph = daily.slot_tph(WEEKDAYS, ls.one_way, lead, &ps);
            if self.net.line_tph[l] != tph {
                self.net.line_tph[l] = tph;
                moved.push(l as u32);
            }
            let trip_len = [ls.trip_len(&self.net, l as u32, 0, MEDIUM), ls.trip_len(&self.net, l as u32, 1, MEDIUM)];
            let fleet = daily.fleet_needed(WEEKDAYS, trip_len, ls.one_way, ls.is_loop());
            self.svc.lines[l].trains = std::array::from_fn(|s| if tph[s] > 0.0 { fleet } else { 0 });
        }
        moved
    }

    /// T-5003: adopt any `LTW1` `Twin::Of` slots into `Network::line_share` and initialize
    /// `line_share_count` for `Twin::Parent` lines (on load/reload when `shares_on` is enabled).
    fn adopt_twins_to_shares(&mut self) {
        let n = self.net.line_count();
        if self.net.line_share.len() < n {
            self.net.line_share.resize(n, None);
        }
        if self.net.line_share_count.len() < n {
            self.net.line_share_count.resize(n, 0);
        }
        let mut counts: std::collections::HashMap<u32, u8> = Default::default();
        for l in 0..n as u32 {
            if !self.net.line_ok(l) {
                continue;
            }
            match self.net.line_twin_of(l) {
                Twin::Of(p) => {
                    let k = counts.entry(p).or_insert(0);
                    *k += 1;
                    self.net.line_share[l as usize] = Some((p, *k));
                    self.net.line_twin[l as usize] = Twin::None;
                }
                Twin::Parent { split } if self.net.line_share_count[l as usize] == 0 => {
                    self.net.line_share_count[l as usize] = if split { 2 } else { 1 };
                }
                _ => {}
            }
        }
    }

    /// T-5003: on load/reload (outside undo history), rescale any switched player line whose share count
    /// changed and sync all derived share slots before services are built.
    fn sync_shares_on_load(&mut self) {
        if !self.net.shares_on {
            return;
        }
        let mut rescaled = false;
        for l in 0..self.net.line_count() as u32 {
            if !self.net.line_ok(l) || self.net.is_share(l) {
                continue;
            }
            let old_p = self.net.line_share_n(l);
            if old_p == 0 {
                continue;
            }
            let plan = self.net.share_plan(l);
            let new_p = (1 + plan.routes.len()).min(u8::MAX as usize) as u8;
            if new_p != old_p {
                if let Some(mut d) = self.net.line_data(l) {
                    super::twin::rescale_shares(&mut d, old_p, new_p);
                    d.twin = Twin::Parent { split: new_p > 1 };
                    if self.net.set_line(l, Some(d)).is_ok() {
                        let _ = self.net.set_line_shares(l, new_p);
                        rescaled = true;
                    }
                }
            }
        }
        if rescaled {
            let t = self.net.take_touch();
            self.net.derive(&t);
        }
        self.sync_shares(None, self.net.rates_from_save);
    }

    /// T-5003: make, update or remove derived share slots (`Network::line_share`) for every player line
    /// with the switch on, outside the undo history. Called at the end of every edit, undo, redo, load and flip.
    pub(super) fn sync_shares(&mut self, out: Option<(&mut super::net::Touch, &mut super::net::Derived)>, preserve_rates: bool) {
        if !self.net.shares_on {
            return;
        }
        let has_any = self.net.line_share.iter().any(|s| s.is_some())
            || (0..self.net.line_count() as u32).any(|l| self.net.line_ok(l) && !self.net.is_share(l) && self.net.line_share_n(l) > 0);
        if !has_any {
            return;
        }
        let existing: Vec<(u32, u8, u32)> = (0..self.net.line_count() as u32)
            .filter_map(|s| {
                if !self.net.line_ok(s) {
                    return None;
                }
                let (p, k) = self.net.line_share_of(s)?;
                Some((p, k, s))
            })
            .collect();
        let mut plans: Vec<(u32, Vec<super::twin::ShareRoute>)> = vec![];
        for l in 0..self.net.line_count() as u32 {
            if !self.net.line_ok(l) || self.net.is_share(l) || self.net.line_share_n(l) == 0 {
                continue;
            }
            let plan = self.net.share_plan(l);
            if !plan.routes.is_empty() {
                plans.push((l, plan.routes));
            }
        }
        let mut kept: Vec<u32> = vec![];
        let mut changed = false;
        for (l, routes) in plans {
            let Some(d) = self.net.line_data(l) else { continue };
            let old_share_count = existing.iter().filter(|x| x.0 == l).count();
            let same_count = old_share_count == routes.len();
            for (idx, route) in routes.into_iter().enumerate() {
                let k = (idx + 1) as u8;
                let slot = existing.iter().find(|x| x.0 == l && x.1 == k).map(|x| x.2);
                let was = slot.and_then(|s| self.net.line_data(s));
                let mut want = super::twin::share_data(l, &d, route.stops, route.path, route.plats, was.as_ref().filter(|_| same_count));
                match slot {
                    Some(s) => {
                        kept.push(s);
                        if let Some(w) = &was {
                            want.day = w.day;
                        }
                        if was.as_ref().is_some_and(|w| *w != want && LineData { weekend: want.weekend, ..w.clone() } == want) {
                            if self.net.set_weekend(s, want.weekend).is_ok() {
                                changed = true;
                            }
                        } else if was.as_ref() != Some(&want) {
                            let saved_tph = self.net.line_tph[s as usize];
                            if self.net.set_line(s, Some(want)).is_ok() {
                                if preserve_rates && same_count {
                                    self.net.line_tph[s as usize] = saved_tph;
                                }
                                changed = true;
                                let back = self.net.back_to_keep(s);
                                let _ = self.net.set_back(s, back);
                            }
                        } else {
                            let back = self.net.back_to_keep(s);
                            if self.net.line_back.get(s as usize).cloned().flatten() != back {
                                let _ = self.net.set_back(s, back);
                                changed = true;
                            }
                        }
                    }
                    None => {
                        let s = self.net.alloc_line();
                        if self.net.line_share.len() <= s as usize {
                            self.net.line_share.resize(s as usize + 1, None);
                        }
                        self.net.line_share[s as usize] = Some((l, k));
                        if !self.net.stored_moves(s as usize).is_empty() {
                            self.set_moves(s as usize, vec![]);
                        }
                        if self.net.set_line(s, Some(want)).is_ok() {
                            kept.push(s);
                            changed = true;
                            let back = self.net.back_to_keep(s);
                            let _ = self.net.set_back(s, back);
                        } else {
                            self.net.line_share[s as usize] = None;
                        }
                    }
                }
            }
        }
        // Remove obsolete share slots in reverse id order so `line_free` hands back the same ids on undo
        let mut gone: Vec<u32> = existing.into_iter().map(|x| x.2).filter(|s| !kept.contains(s)).collect();
        gone.sort_unstable();
        for s in gone.into_iter().rev() {
            if !self.net.stored_moves(s as usize).is_empty() {
                self.set_moves(s as usize, vec![]);
            }
            if self.net.set_line(s, None).is_ok() {
                changed = true;
            }
        }
        if changed {
            let t2 = self.net.take_touch();
            let der2 = self.net.derive(&t2);
            self.note_lines(&t2, &der2);
            if let Some((t, der)) = out {
                merge_derived(t, der, t2, der2);
            }
        }
    }

    /// T-5003: snapshot live derived share slots before a trial, checked edit or sketch so a rollback
    /// restores them bit for bit (none when `shares_on` is off).
    pub(super) fn snapshot_shares(&self) -> Option<Vec<ShareSlotSnap>> {
        if !self.net.shares_on {
            return None;
        }
        let n = &self.net;
        let z = [0.0; SLOTS];
        let mut out = vec![];
        for id in 0..n.line_count() as u32 {
            if !n.line_ok(id) {
                continue;
            }
            let Some(share) = n.line_share_of(id) else { continue };
            let Some(data) = n.line_data(id) else { continue };
            let i = id as usize;
            out.push(ShareSlotSnap {
                id,
                share,
                data,
                tph: n.line_tph.get(i).copied().unwrap_or(z),
                tph_rest: n.line_tph_rest.get(i).copied().unwrap_or(z),
                phase: n.line_phase.get(i).copied().unwrap_or(z),
                split: n.line_split.get(i).copied().unwrap_or(SPLIT_NONE),
                pace: n.line_pace.get(i).copied().unwrap_or(z),
                phase_rest: n.line_phase_rest.get(i).copied().unwrap_or(z),
                split_rest: n.line_split_rest.get(i).copied().unwrap_or(SPLIT_NONE),
                pace_rest: n.line_pace_rest.get(i).copied().unwrap_or(z),
                back: n.line_back.get(i).cloned().flatten(),
                moves: n.stored_moves(i).to_vec(),
            });
        }
        Some(out)
    }

    /// T-5003: restore derived share slots from `snapshot_shares` after rolling back a trial, refused edit or sketch.
    pub(super) fn restore_shares(&mut self, snap: Option<Vec<ShareSlotSnap>>) {
        let Some(want) = snap else { return };
        if want.is_empty() && !self.net.line_share.iter().any(|s| s.is_some()) {
            return;
        }
        let want_ids: Vec<u32> = want.iter().map(|s| s.id).collect();
        let mut gone: Vec<u32> = (0..self.net.line_count() as u32)
            .filter(|&id| self.net.line_ok(id) && self.net.is_share(id) && !want_ids.contains(&id))
            .collect();
        gone.sort_unstable();
        let mut changed = false;
        for s in gone.into_iter().rev() {
            if !self.net.stored_moves(s as usize).is_empty() {
                self.set_moves(s as usize, vec![]);
            }
            if self.net.set_line(s, None).is_ok() {
                changed = true;
            }
        }
        for s in want {
            let i = s.id as usize;
            if self.net.line_share.len() <= i {
                self.net.line_share.resize(i + 1, None);
            }
            self.net.line_share[i] = Some(s.share);
            let _ = self.net.set_line(s.id, Some(s.data));
            self.net.line_tph[i] = s.tph;
            put_at(&mut self.net.line_tph_rest, i, s.tph_rest, [0.0; SLOTS]);
            put_at(&mut self.net.line_phase, i, s.phase, [0.0; SLOTS]);
            put_at(&mut self.net.line_split, i, s.split, SPLIT_NONE);
            put_at(&mut self.net.line_pace, i, s.pace, [0.0; SLOTS]);
            put_at(&mut self.net.line_phase_rest, i, s.phase_rest, [0.0; SLOTS]);
            put_at(&mut self.net.line_split_rest, i, s.split_rest, SPLIT_NONE);
            put_at(&mut self.net.line_pace_rest, i, s.pace_rest, [0.0; SLOTS]);
            let _ = self.net.set_back(s.id, s.back);
            if !s.moves.is_empty() || i < self.net.line_moves.len() {
                self.set_moves(i, s.moves);
            }
            changed = true;
        }
        if changed {
            let t2 = self.net.take_touch();
            let der2 = self.net.derive(&t2);
            self.note_lines(&t2, &der2);
        }
    }

    /// T-4547: per line a nudge moves the phase of (or whose parent's it does, for a twin), its stored moves before and as they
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
            for t in self.net.line_shares(x.line) {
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
        }
        out.retain(|o| o.1 != o.2);
        out
    }

    /// T-3333, T-5003: each twin or share's departures `k / n` of a headway after its parent's, level by
    /// level, so the parallel tracks' trains take even turns (the spacing places them as separate lines,
    /// which share nothing).
    pub(super) fn pin_twin_phases(&mut self) {
        let n = self.net.line_count();
        if !self.net.line_twin.iter().any(|t| matches!(t, Twin::Of(_))) && !self.net.line_share.iter().any(|s| s.is_some()) {
            return;
        }
        self.net.line_phase.resize(self.net.line_phase.len().max(n), [0.0; SLOTS]);
        for t in 0..n {
            let Some((p, k, total)) = self.net.share_slot_of(t as u32) else { continue };
            if !self.net.line_ok(t as u32) || !self.net.line_ok(p) {
                continue;
            }
            let pp = self.net.line_phase_of(p);
            let tph = self.net.line_tph[p as usize];
            let frac = (3600.0 * k as f64 / total as f64) as f32;
            self.net.line_phase[t] = std::array::from_fn(|lev| if tph[lev] > 0.0 { pp[lev] + frac / tph[lev] } else { pp[lev] });
        }
    }

    /// T-3297: the whole network to the other running side, in place (ids kept): the single track
    /// `Network::flip_reversals` names turned round, every line the flip leaves broken moved through
    /// its same stops where it can be, and everything derived again. Not undoable: the history is
    /// dropped, as what it holds was drawn for the other side. The pieces turned round, the lines
    /// moved, and the lines left broken.
    pub fn flip_right_hand(&mut self) -> (Vec<u32>, Vec<u32>, Vec<u32>) {
        let was_broken = self.net.line_broken.clone();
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
        // T-3332: a one-track station keeps its platform on its track, which now carries the other way
        for n in 0..self.net.node_count() as u32 {
            if self.net.one_side(n).is_some() {
                self.net.flip_one(n);
            }
        }
        self.net.right_hand = !self.net.right_hand;
        // T-3954: every one-way track runs the other way, so every kept return is routed again (`reload`)
        self.net.line_back.iter_mut().for_each(|b| *b = None);
        // junction capacity moves with the side: rates are settled again, not kept from the save
        self.net.rates_from_save = false;
        self.net.pace_from_save = false;
        self.reload();
        // T-4033: a double's tracks swap ways with the side, so each entry takes the track that runs its way now
        let mut rekeyed = false;
        for l in 0..self.net.line_count() as u32 {
            if self.net.shares_on && self.net.is_share(l) {
                continue;
            }
            let Some(mut d) = self.net.line_data(l).filter(|_| self.net.line_ok(l)) else { continue };
            let path: Vec<PathEntry> = d.path.iter().map(|&p| self.net.rekeyed(p).unwrap_or(p)).collect();
            if path != d.path {
                d.path = path;
                rekeyed |= self.net.set_line(l, Some(d)).is_ok();
            }
        }
        // T-4772: picks follow the entries onto their tracks
        rekeyed |= self.net.keep_plats();
        if rekeyed {
            self.net.line_back.iter_mut().for_each(|b| *b = None);
            self.reload();
        }
        self.undo.clear();
        self.redo.clear();
        let (mut ops, mut moved, mut broken) = (vec![], vec![], vec![]);
        let net = &self.net;
        for l in 0..net.line_count() as u32 {
            let li = l as usize;
            if !net.line_ok(l) || (net.shares_on && net.is_share(l)) || !net.line_broken[li] || was_broken.get(li).copied().unwrap_or(false) {
                continue;
            }
            let stops = net.line_stops(l);
            let once = net.line_runs_once(l);
            let rules = net.line_rules(l);
            let path = net.route_hops(stops, rules).ok().filter(|p| once || net.back_path_of(stops, p, rules).is_some());
            match (path, net.line_data(l)) {
                (Some(path), Some(mut d)) => {
                    d.path = path;
                    ops.push(Op::Line { id: l, data: Some(d) });
                    moved.push(l);
                }
                _ => broken.push(l),
            }
        }
        if !ops.is_empty() {
            if self.apply_and_derive(Op::Batch(ops)).is_ok() {
                self.reload();
            } else {
                broken.append(&mut moved);
            }
            self.undo.clear();
            self.redo.clear();
        }
        // T-3333, T-5003: lines on parallel tracks follow the flip, as after any edit
        if self.net.shares_on {
            let has_shares = self.net.line_share.iter().any(|s| s.is_some())
                || (0..self.net.line_count() as u32).any(|l| self.net.line_ok(l) && !self.net.is_share(l) && self.net.line_share_n(l) > 0);
            if has_shares {
                self.reload();
                self.undo.clear();
                self.redo.clear();
            }
        } else {
            let tw = self.twin_ops();
            if !tw.is_empty() && self.apply_and_derive(Op::Batch(tw)).is_ok() {
                self.reload();
                self.undo.clear();
                self.redo.clear();
            }
        }
        (reversed, moved, broken)
    }
}

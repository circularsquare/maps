//! Service rows, train slots and the clock-shaped reads (hours, mix, running trains).

use super::*;

/// What `Service::before_edit` reads the old trains from in a `Network`, kept by a run of edits (`RunSnap`). A field added
/// here has to be copied, exchanged and compared (`line_tables`, `swap_line_tables`, `line_moved`) before the crate builds.
pub(crate) struct LineTables {
    pub line_tph: Vec<[f32; SLOTS]>,
    pub line_tph_rest: Vec<[f32; SLOTS]>,
    pub line_trains: Vec<Option<[u32; ROWS]>>,
    pub line_auto: Vec<Option<[u32; ROWS]>>,
    pub line_weekend: Vec<Weekend>,
    pub line_x: Vec<Extra>,
    pub line_phase: Vec<[f32; SLOTS]>,
    pub line_split: Vec<[f32; SLOTS]>,
    pub line_phase_rest: Vec<[f32; SLOTS]>,
    pub line_split_rest: Vec<[f32; SLOTS]>,
    pub line_offset_rest: Vec<[Option<f32>; SLOTS]>,
    pub line_hold_rest: Vec<[f32; SLOTS]>,
    pub settle_kept: Vec<(u32, usize, u32, u64, u32)>,
    pub settle_kept_rest: Vec<(u32, usize, u32, u64, u32)>,
    pub line_end_k: Vec<[Option<[u32; 2]>; SLOTS]>,
    pub line_daily: Vec<Option<std::rc::Rc<super::super::daily::DailySchedule>>>,
    pub line_rows: Vec<u8>,
    pub rows_default: u8,
    pub period_slot: [usize; 5],
    pub slot_list: ([usize; SLOTS], usize),
    pub line_mix: Vec<Option<Box<Mix>>>,
    pub rest_solved: bool,
    pub line_lost: LostLines,
}

/// The entries of line `l` in a `settle_kept` list (sorted by line).
pub(crate) fn kept_slice(list: &[(u32, usize, u32, u64, u32)], l: u32) -> &[(u32, usize, u32, u64, u32)] {
    debug_assert!(list.windows(2).all(|w| w[0].0 <= w[1].0), "settle_kept must be sorted by line id");
    let start = list.partition_point(|e| e.0 < l);
    let end = start + list[start..].partition_point(|e| e.0 == l);
    &list[start..end]
}

impl LineTables {
    pub(crate) fn schedule(&self) -> LineSchedule<'_> {
        LineSchedule {
            line_trains: &self.line_trains,
            line_auto: &self.line_auto,
            line_weekend: &self.line_weekend,
            line_x: &self.line_x,
            line_rows: &self.line_rows,
            rows_default: self.rows_default,
            line_mix: &self.line_mix,
            line_tph: &self.line_tph,
            line_tph_rest: &self.line_tph_rest,
            line_phase: &self.line_phase,
            line_split: &self.line_split,
            line_phase_rest: &self.line_phase_rest,
            line_split_rest: &self.line_split_rest,
            rest_solved: self.rest_solved,
            line_lost: &self.line_lost,
        }
    }

    /// Whether line `l`'s rates moved between these and `n`, and whether its setup did.
    #[deny(unused_variables)]
    pub(crate) fn line_moved(&self, n: &Network, l: usize) -> (bool, bool) {
        fn moved<T: PartialEq>(was: &[T], now: &[T], l: usize, none: T) -> bool {
            was.get(l).unwrap_or(&none) != now.get(l).unwrap_or(&none)
        }
        let LineTables {
            line_tph, line_tph_rest, line_x, line_offset_rest, line_hold_rest, settle_kept, settle_kept_rest,
            line_end_k, line_daily, line_rows, rows_default, period_slot, slot_list, line_mix, rest_solved,
            // (`ask_of` and `phases_of` below)
            line_trains: _, line_auto: _, line_weekend: _, line_phase: _, line_split: _, line_phase_rest: _, line_split_rest: _,
            line_lost: _,
        } = self;
        let (z, id) = ([0.0; SLOTS], l as u32);
        // The rates are what an undo puts back: a list the settle writes belongs here and in `world::LineRates`.
        let rates = moved(line_tph, &n.line_tph, l, z)
            || moved(line_tph_rest, &n.line_tph_rest, l, z)
            || self.schedule().ask_of(l) != n.schedule().ask_of(l)
            || self.schedule().phases_of(l) != n.schedule().phases_of(l)
            || moved(line_end_k, &n.line_end_k, l, [None; SLOTS])
            || kept_slice(settle_kept, id) != kept_slice(&n.settle_kept, id)
            || kept_slice(settle_kept_rest, id) != kept_slice(&n.settle_kept_rest, id);
        // (the four of the whole game move every line)
        let setup = *rest_solved != n.rest_solved
            || *rows_default != n.rows_default
            || *period_slot != n.period_slot
            || *slot_list != n.slot_list
            || line_x.get(l) != n.line_x.get(l)
            || moved(line_offset_rest, &n.line_offset_rest, l, [None; SLOTS])
            || moved(line_hold_rest, &n.line_hold_rest, l, z)
            || moved(line_daily, &n.line_daily, l, None)
            || moved(line_rows, &n.line_rows, l, 0)
            || moved(line_mix, &n.line_mix, l, None);
        (rates, setup)
    }
}

/// How each line's rows, trains and headways are set, read from the network or from what a run kept of it (`LineTables`).
#[derive(Clone, Copy)]
pub(crate) struct LineSchedule<'a> {
    pub line_trains: &'a [Option<[u32; ROWS]>],
    pub line_auto: &'a [Option<[u32; ROWS]>],
    pub line_weekend: &'a [Weekend],
    pub line_x: &'a [Extra],
    pub line_rows: &'a [u8],
    pub rows_default: u8,
    pub line_mix: &'a [Option<Box<Mix>>],
    pub line_tph: &'a [[f32; SLOTS]],
    pub line_tph_rest: &'a [[f32; SLOTS]],
    pub line_phase: &'a [[f32; SLOTS]],
    pub line_split: &'a [[f32; SLOTS]],
    pub line_phase_rest: &'a [[f32; SLOTS]],
    pub line_split_rest: &'a [[f32; SLOTS]],
    pub rest_solved: bool,
    pub line_lost: &'a LostLines,
}

/// The numbers a line had before full track lowered them (`TrackWorld::remember_cut`), at its five places, 0 for none:
/// in `week` seconds on a headway line and trains on any other, for weekends seconds in `head` or trains in `rest`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct LostRows {
    pub week: [u32; 5],
    pub rest: [u32; 5],
    pub head: [u32; 5],
    /// the percent of the weekdays its weekends followed until a cut, 0 for none
    pub share: u16,
}

impl LostRows {
    pub fn forget_weekend(&mut self) {
        *self = LostRows { week: self.week, ..Default::default() };
    }
    /// On weekdays and on weekends, for a line set by headway or by count.
    pub fn numbers(&self, by_headway: bool) -> [[RowNumber; 5]; 2] {
        let week = self.week.map(|n| if by_headway { (n, 0) } else { (0, n) });
        [week, std::array::from_fn(|k| (self.head[k], self.rest[k]))]
    }
}

/// What a row is set to: its headway in seconds, or its trains where it has no headway; 0 in the other.
pub(crate) type RowNumber = (u32, u32);

pub(crate) fn row_numbers(auto: Option<[u32; 5]>, trains: [u32; 5]) -> [RowNumber; 5] {
    std::array::from_fn(|k| match auto { Some(a) if a[k] > 0 => (a[k], 0), _ => (0, trains[k]) })
}

/// Whether a row set to `now` runs at least as much as one set to `was`, in the same unit.
pub(crate) fn at_least(now: RowNumber, was: RowNumber) -> bool {
    if was.0 > 0 { now.0 > 0 && now.0 <= was.0 } else { now.1 >= was.1 }
}

pub(crate) type LostLines = std::collections::BTreeMap<u32, LostRows>;

/// T-7517: what a line is set to run: its trains and headways, on weekdays and weekends. An edit sets it, and a settle
/// lowers it to what runs, so an undo puts it back with the rates.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct LineAsk {
    trains: Option<[u32; ROWS]>,
    auto: Option<[u32; ROWS]>,
    weekend: Weekend,
    /// `Extra::trains`, `auto`, `weekend_counts` and `weekend_headways`
    x: [[u32; 2]; 4],
    /// (boxed: few lines have any, and the undo history holds many of these)
    lost: Option<Box<LostRows>>,
}

impl Network {
    /// Sets line `l` to run `a`.
    pub(crate) fn put_ask(&mut self, l: usize, a: &LineAsk) {
        (self.line_trains[l], self.line_auto[l], self.line_weekend[l]) = (a.trains, a.auto, a.weekend);
        let x = &mut self.line_x[l];
        [x.trains, x.auto, x.weekend_counts, x.weekend_headways] = a.x;
        self.put_lost(l as u32, a.lost.as_deref().copied().unwrap_or_default());
    }

    pub(crate) fn put_lost(&mut self, l: u32, lost: LostRows) {
        if lost == LostRows::default() { self.line_lost.remove(&l); } else { self.line_lost.insert(l, lost); }
    }
}

impl<'a> LineSchedule<'a> {
    pub fn ask_of(self, l: usize) -> LineAsk {
        let x = self.line_x.get(l).copied().unwrap_or_default();
        LineAsk {
            trains: self.line_trains.get(l).copied().flatten(),
            auto: self.line_auto.get(l).copied().flatten(),
            weekend: self.line_weekend.get(l).copied().unwrap_or_default(),
            x: [x.trains, x.auto, x.weekend_counts, x.weekend_headways],
            lost: self.line_lost.get(&(l as u32)).copied().map(Box::new),
        }
    }
    /// T-3542: line `l`'s `Mix`, None where its hours put one row alone in every slot, the one its
    /// periods have at the default hours.
    #[inline]
    pub fn mix(self, l: usize) -> Option<&'a Mix> {
        self.line_mix.get(l).and_then(|m| m.as_deref())
    }
    /// T-3542: each place's share of slot `s`'s hours on line `l`, where more than one place runs in
    /// it (None: `place(l, s)` alone).
    #[inline]
    pub fn mixed(self, l: usize, s: usize) -> Option<&'a [f64; 5]> {
        self.mix(l).filter(|m| m.mixed[s]).map(|m| &m.w[s])
    }
    /// T-3542: the rows line `l` sets its trains in (3, 4 or 5): its own, else the game's
    /// (`rows_default`), bus and ferry lines too (T-3767).
    #[inline]
    pub fn rows(self, l: usize) -> usize {
        (match self.line_rows.get(l).copied().unwrap_or(0) { 0 => self.rows_default, r => r } as usize).clamp(ROWS_MIN, ROWS_MAX)
    }
    /// The place (`params::places`) whose value line `l` runs in slot `s`; where its hours put more
    /// than one there (`mixed`), the one with the most of them.
    #[inline]
    pub fn place(self, l: usize, s: usize) -> usize {
        match self.mix(l) {
            Some(m) => m.main[s] as usize,
            None => PERIOD_PLACE[self.rows(l) - ROWS_MIN][s],
        }
    }
    /// Line `l`'s whole trains at its five places, None while it has none allocated.
    #[inline]
    pub fn trains_of(self, l: usize) -> Option<[u32; 5]> {
        let t = self.line_trains.get(l).copied().flatten()?;
        Some(places(t, self.line_x.get(l).map_or([0; 2], |x| x.trains)))
    }
    /// T-3542: the most whole trains any of line `l`'s places runs in slot `s` (the fleet there).
    #[inline]
    pub fn trains_most(self, l: usize, s: usize) -> u32 {
        self.trains_of(l).map_or(0, |t| self.most_at(l, s, t))
    }
    fn most_at(self, l: usize, s: usize, t: [u32; 5]) -> u32 {
        match self.mixed(l, s) {
            Some(w) => (0..5).filter(|&k| w[k] > 0.0).map(|k| t[k]).max().unwrap_or(0),
            None => t[self.place(l, s)],
        }
    }
    /// Line `l`'s headways at its five places, None for a line set by count.
    #[inline]
    pub fn auto_of(self, l: usize) -> Option<[u32; 5]> {
        let a = self.line_auto.get(l).copied().flatten()?;
        Some(places(a, self.line_x.get(l).map_or([0; 2], |x| x.auto)))
    }
    /// T-3542: what a settle keeps a line by in slot `s` (`settle_kept`): its trains there, or where
    /// its hours mix places a hash of their counts, so another count there is another state.
    #[inline]
    pub fn trains_key(self, l: usize, s: usize) -> u32 {
        self.trains_of(l).map_or(0, |t| self.mix_key(l, s, t))
    }
    /// T-3542, T-4297: a value of line `l`'s five places `p` (trains, headways) as slot `s` runs them: its
    /// place's, or where its hours mix places there a hash of every one's, so another value at any of them is
    /// another key (`running_trains` reads each).
    #[inline]
    pub fn mix_key(self, l: usize, s: usize, p: [u32; 5]) -> u32 {
        match self.mixed(l, s) {
            Some(w) => (0..5).filter(|&k| w[k] > 0.0).fold(0x811c9dc5u32, |h, k| (h ^ p[k] ^ (k as u32) << 28).wrapping_mul(0x01000193)),
            None => p[self.place(l, s)],
        }
    }
    /// Whether two of line `l`'s five places agree at every place its rows use (`row_slots`).
    #[inline]
    pub fn same_places<T: Copy + PartialEq>(self, l: usize, a: [T; 5], b: [T; 5]) -> bool {
        ROW_PLACES[self.rows(l) - ROWS_MIN].iter().all(|&k| a[k] == b[k])
    }
    /// T-3521: a line's trains an hour at level `lev` on kind of day `row` (`params::WEEKDAYS`,
    /// `WEEKEND`): the weekdays' `line_tph`, or the weekends' settled rate when there was one.
    #[inline]
    pub fn line_tph_on(self, l: usize, row: usize, lev: usize) -> f32 {
        if row == WEEKEND && self.rest_solved {
            self.line_tph_rest.get(l).map_or(0.0, |t| t[lev])
        } else {
            self.line_tph.get(l).map_or(0.0, |t| t[lev])
        }
    }
    /// T-8059: line `l`'s departure values: its weekday phase and split (`line_phase`, `line_split`), then its weekend
    /// ones, the weekdays' where none are stored.
    #[inline]
    pub fn phases_of(self, l: usize) -> [[f32; SLOTS]; 4] {
        let phase = self.line_phase.get(l).copied().unwrap_or([0.0; SLOTS]);
        let split = self.line_split.get(l).copied().unwrap_or([0.5; SLOTS]);
        [phase, split, self.line_phase_rest.get(l).copied().unwrap_or(phase), self.line_split_rest.get(l).copied().unwrap_or(split)]
    }
    /// T-3521: a headway line's headways on weekends (`line_auto` while the weekends settle): the
    /// weekdays' at its percent (`weekend_headway`), none where its weekend counts are set by hand
    /// (they run as a count line's, bar the headways stepped to, T-3557). None for a count line.
    /// At the line's five places (`params::places`).
    #[inline]
    pub fn weekend_auto(self, l: usize) -> Option<[u32; 5]> {
        let a = self.auto_of(l)?;
        match self.line_weekend.get(l).copied().unwrap_or_default() {
            // A level without a headway runs as a count line.
            Weekend { counts: Some(_), headways, .. } => {
                let h = places(headways, self.line_x[l].weekend_headways);
                (!self.same_places(l, h, [0; 5])).then_some(h)
            }
            Weekend { share: 100, .. } => Some(a),
            Weekend { share: p, .. } => Some(a.map(|h| weekend_headway(h, p))),
        }
    }
    /// Line `l`'s rows as set on weekdays, and on weekends set by hand.
    pub fn numbers_of(self, l: usize) -> [[RowNumber; 5]; 2] {
        let weekend = places(self.line_weekend[l].counts.unwrap_or_default(), self.line_x[l].weekend_counts);
        [row_numbers(self.auto_of(l), self.trains_of(l).unwrap_or_default()), row_numbers(self.weekend_auto(l), weekend)]
    }
}

impl Network {
    /// `LineTables` as they stand. Every field of `Network` is named: kept if `Service::before_edit` reads it and an edit
    /// moves it, else `_`.
    #[deny(unused_variables)]
    pub(crate) fn line_tables(&self) -> LineTables {
        let Network {
            line_tph, line_tph_rest, line_trains, line_auto, line_weekend, line_x, line_phase,
            line_split, line_phase_rest, line_split_rest, line_offset_rest, line_hold_rest, settle_kept, settle_kept_rest,
            line_end_k, line_daily, line_rows, rows_default, period_slot, slot_list, line_mix, rest_solved, line_lost,

            origin_lon: _, origin_lat: _, frame_kind: _, frame: _, right_hand: _,
            node_alive: _, node_x: _, node_y: _, node_level: _, node_flying: _, stations: _, station_free: _, node_station: _,
            platforms: _, platform_free: _, node_platforms: _, node_ports: _, dg: _, dedges: _, stubs: _, stub_parts: _,
            node_heading: _, node_free: _,
            edge_alive: _, edge_a: _, edge_b: _, edge_tracks: _, edge_built: _, edge_day: _, edge_off: _, edge_pis: _, edge_laid_ramps: _,
            edge_kind: _, edge_sep: _, edge_recs: _, edge_limit: _, edge_ramp: _, edge_shift: _, edge_bundle: _, bundle_members: _,
            next_bundle: _, bundles_known: _, loaded_crossovers: _, placed_turnbacks: _, auto_crossovers: _, #[cfg(test)] auto_turnbacks: _, cycle_lenient: _, edge_infer: _,
            edge_len: _, edge_pieces: _, edge_vert: _, edge_water: _, edge_terrain: _, edge_roads: _, edge_cost: _,
            edge_time: _, ordinary_time: _, edge_free: _, pis: _, laid_ramps: _, pieces: _, verts: _, water: _, terrain_spans: _, road_spans: _,

            // `RunSnap::line_ok` compares it; it isn't exchanged, so the reading sees which lines exist now
            line_alive: _,
            // the old trains have these in `line_phase`, `line_mix`, `Service::moves` and their `LineSvc`
            line_offset: _, hours_default: _, line_moves: _, line_stops: _, line_path: _, line_cars: _, line_pick: _,
            line_bus: _, stop_names: _, line_ferry: _, line_circuit: _, line_back: _, line_one_way: _, line_kind: _, line_limit: _,
            line_day: _, line_exact: _, line_xo_drops: _, line_xo_taken: _, line_ones: _, line_beside: _, line_plats: _,
            load_table: _, line_only: _, line_fare_dist: _, line_autospace: _, line_name: _, line_symbol: _,
            next_line_number: _, today: _, line_colour: _, line_group: _, line_group_name: _, line_group_look: _,
            line_group_outer: _, line_rank: _, node_rank: _, line_broken: _,
            rates_settled: _, rates_from_save: _, placing_rest: _, phases_placed: _, end_k_old: _,
            held_rest_old: _,
            mix_moved: _,
            #[cfg(test)]
            slots_pinned: _,
            #[cfg(test)]
            odd_stands: _,

            stops: _, paths: _, links: _, apart: _, node_conns: _, next_end: _, buildings: _, keeps: _, keep_free: _,
            keep_epoch: _, crossings: _, grid: _, edge_lines_off: _, edge_lines: _, water_mask: _, terrain: _, roads: _,
            streets: _, time_zones: _, touch: _, track_changes: _, names_changed: _, names_all: _, repriced: _, priced: _,
            node_wet: _, mask_epoch: _, wet_cache: _, brt_lanes: _, busways: _, busways_planned: _, spread_index: _, held: _, hover: _,
            spreads_known: _, ends_state: _, axes_old: _, axes_turned: _, faces_old: _, balloons_old: _,
            single_balloons_old: _, legacy_old: _, legacy_04: _, station_ways_old: _, conns_old: _, ends_old: _, one_way_marks_old: _, links_old: _,
            old_side_joins: _, move_plan: _, unmarked_crossovers: _, unmarked_branches: _,
        } = self;
        LineTables {
            line_tph: line_tph.clone(),
            line_tph_rest: line_tph_rest.clone(),
            line_trains: line_trains.clone(),
            line_auto: line_auto.clone(),
            line_weekend: line_weekend.clone(),
            line_x: line_x.clone(),
            line_phase: line_phase.clone(),
            line_split: line_split.clone(),
            line_phase_rest: line_phase_rest.clone(),
            line_split_rest: line_split_rest.clone(),
            line_offset_rest: line_offset_rest.clone(),
            line_hold_rest: line_hold_rest.clone(),
            settle_kept: settle_kept.clone(),
            settle_kept_rest: settle_kept_rest.clone(),
            line_end_k: line_end_k.clone(),
            line_daily: line_daily.clone(),
            line_rows: line_rows.clone(),
            rows_default: *rows_default,
            period_slot: *period_slot,
            slot_list: *slot_list,
            line_mix: line_mix.clone(),
            rest_solved: *rest_solved,
            line_lost: line_lost.clone(),
        }
    }

    /// Exchanges `LineTables` with the network's own.
    #[deny(unused_variables)]
    pub(crate) fn swap_line_tables(&mut self, t: &mut LineTables) {
        use std::mem::swap;
        let LineTables {
            line_tph, line_tph_rest, line_trains, line_auto, line_weekend, line_x, line_phase,
            line_split, line_phase_rest, line_split_rest, line_offset_rest, line_hold_rest, settle_kept, settle_kept_rest,
            line_end_k, line_daily, line_rows, rows_default, period_slot, slot_list, line_mix, rest_solved, line_lost,
        } = t;
        swap(&mut self.line_tph, line_tph);
        swap(&mut self.line_tph_rest, line_tph_rest);
        swap(&mut self.line_trains, line_trains);
        swap(&mut self.line_auto, line_auto);
        swap(&mut self.line_weekend, line_weekend);
        swap(&mut self.line_x, line_x);
        swap(&mut self.line_phase, line_phase);
        swap(&mut self.line_split, line_split);
        swap(&mut self.line_phase_rest, line_phase_rest);
        swap(&mut self.line_split_rest, line_split_rest);
        swap(&mut self.line_offset_rest, line_offset_rest);
        swap(&mut self.line_hold_rest, line_hold_rest);
        swap(&mut self.settle_kept, settle_kept);
        swap(&mut self.settle_kept_rest, settle_kept_rest);
        swap(&mut self.line_end_k, line_end_k);
        swap(&mut self.line_daily, line_daily);
        swap(&mut self.line_rows, line_rows);
        swap(&mut self.rows_default, rows_default);
        swap(&mut self.period_slot, period_slot);
        swap(&mut self.slot_list, slot_list);
        swap(&mut self.line_mix, line_mix);
        swap(&mut self.rest_solved, rest_solved);
        swap(&mut self.line_lost, line_lost);
    }

    #[inline]
    pub(crate) fn schedule(&self) -> LineSchedule<'_> {
        LineSchedule {
            line_trains: &self.line_trains,
            line_auto: &self.line_auto,
            line_weekend: &self.line_weekend,
            line_x: &self.line_x,
            line_rows: &self.line_rows,
            rows_default: self.rows_default,
            line_mix: &self.line_mix,
            line_tph: &self.line_tph,
            line_tph_rest: &self.line_tph_rest,
            line_phase: &self.line_phase,
            line_split: &self.line_split,
            line_phase_rest: &self.line_phase_rest,
            line_split_rest: &self.line_split_rest,
            rest_solved: self.rest_solved,
            line_lost: &self.line_lost,
        }
    }

    /// The network's frame (origin and kind).
    pub fn frame(&self) -> Frame {
        self.frame
    }

    /// T-3542: the slot serving each period (`params::SLOTS`): each period's row's earliest period
    /// on the line with the most rows (`refresh_slots`, `PERIOD_SLOT_N`). With every line on three
    /// rows it is `PERIOD_SLOT_3`, and a game costs and figures what it did with three levels.
    pub fn period_slot(&self) -> [usize; 5] {
        self.period_slot
    }
    /// Sets `period_slot` and keeps it through `refresh_slots` (tests: every period its own slot).
    #[cfg(test)]
    pub(crate) fn set_period_slot(&mut self, p: [usize; 5]) {
        self.period_slot = p;
        self.slot_list = slot_list(p);
        self.slots_pinned = true;
    }
    /// T-3542: `period_slot` from the lines' rows as they stand; true when it changed (the slots a
    /// change newly splits or joins are seeded or cleared by `TrackWorld::reslot`).
    pub fn refresh_slots(&mut self) -> bool {
        let moved = self.slots_from_rows();
        self.mix_moved = self.refresh_mix();
        moved
    }
    pub(super) fn slots_from_rows(&mut self) -> bool {
        #[cfg(test)]
        if self.slots_pinned { return false; }
        let n = (0..self.line_count()).filter(|&l| self.line_ok(l as u32)).map(|l| self.rows(l)).max().unwrap_or(ROWS_MIN);
        let p = PERIOD_SLOT_N[n - ROWS_MIN];
        if p == self.period_slot { return false; }
        self.period_slot = p;
        self.slot_list = slot_list(p);
        true
    }
    /// T-3542: every line's `Mix` from its hours, rows and the slots; returns the lines whose mix
    /// changed.
    pub fn refresh_mix(&mut self) -> Vec<u32> {
        let n = self.line_count();
        self.line_mix.resize(n, None);
        let mut moved = vec![];
        for l in 0..n {
            let m = if self.line_ok(l as u32) { Mix::of(self.hours(l), self.rows(l), self.period_slot).map(Box::new) } else { None };
            if m != self.line_mix[l] {
                self.line_mix[l] = m;
                moved.push(l as u32);
            }
        }
        moved
    }
    /// T-3542: the hours line `l` splits its day at: its own, else the game's (bus and ferry lines
    /// too, T-3767).
    pub fn hours(&self, l: usize) -> Cuts {
        // a line's own hours go with its own periods (a line following the game's periods follows its hours)
        if self.line_rows.get(l).copied().unwrap_or(0) == 0 {
            return self.hours_default;
        }
        match self.line_x.get(l).map_or([0; 5], |x| x.hours) { [0, 0, 0, 0, 0] => self.hours_default, c => c }
    }
    /// T-3542: the game's hours (`line` None) or line `line`'s own (all 0 for the game's); returns
    /// the old setting. Every line it moves is rescheduled.
    pub fn set_hours(&mut self, line: Option<u32>, cuts: Cuts) -> Result<Cuts, Issue> {
        let old = match line {
            None if cuts_ok(cuts) => std::mem::replace(&mut self.hours_default, cuts),
            Some(id) if self.line_ok(id) && (cuts == [0; 5] || cuts_ok(cuts)) => std::mem::replace(&mut self.line_x[id as usize].hours, cuts),
            Some(id) if !self.line_ok(id) => return Err(Issue::NoSuchLine { line: id }),
            _ => return Err(Issue::LineSchedule { line: line.unwrap_or(u32::MAX) }),
        };
        let moved: Vec<u32> = (0..self.line_count() as u32).filter(|&l| self.line_ok(l) && match line {
            None => true,
            Some(id) => l == id,
        }).collect();
        self.touch.schedules.extend(moved);
        Ok(old)
    }
    // `LineSchedule`'s rules, on the network as it stands.
    #[inline]
    pub fn mix(&self, l: usize) -> Option<&Mix> { self.schedule().mix(l) }
    #[inline]
    pub fn mixed(&self, l: usize, s: usize) -> Option<&[f64; 5]> { self.schedule().mixed(l, s) }
    #[inline]
    pub fn rows(&self, l: usize) -> usize { self.schedule().rows(l) }
    #[inline]
    pub fn place(&self, l: usize, s: usize) -> usize { self.schedule().place(l, s) }
    #[inline]
    pub fn trains_of(&self, l: usize) -> Option<[u32; 5]> { self.schedule().trains_of(l) }
    #[inline]
    pub fn trains_most(&self, l: usize, s: usize) -> u32 { self.schedule().trains_most(l, s) }
    #[inline]
    pub fn auto_of(&self, l: usize) -> Option<[u32; 5]> { self.schedule().auto_of(l) }
    #[inline]
    pub fn trains_key(&self, l: usize, s: usize) -> u32 { self.schedule().trains_key(l, s) }
    #[inline]
    pub fn same_places<T: Copy + PartialEq>(&self, l: usize, a: [T; 5], b: [T; 5]) -> bool { self.schedule().same_places(l, a, b) }
    #[inline]
    pub fn line_tph_on(&self, l: usize, row: usize, lev: usize) -> f32 { self.schedule().line_tph_on(l, row, lev) }
    #[inline]
    pub fn weekend_auto(&self, l: usize) -> Option<[u32; 5]> { self.schedule().weekend_auto(l) }

    /// T-3542: after `period_slot` changed from `old`: each slot now worked out that was not takes
    /// what its periods' slot had (rates both kinds of day, phase, split, kept lines), so the
    /// service starts from where it was; each no longer worked out goes back to as made (0, a split
    /// of half, no kept lines), as the slots no period uses stay.
    pub fn seed_slots(&mut self, old: [usize; 5]) {
        let was = slot_list(old);
        let before = |s: usize| was.0[..was.1].contains(&s);
        let new: Vec<(usize, usize)> = (0..SLOTS).filter(|&s| self.slot_worked(s) && !before(s)).map(|s| (s, old[s])).collect();
        let gone: Vec<usize> = (0..SLOTS).filter(|&s| !self.slot_worked(s) && before(s)).collect();
        fn fix<T: Copy>(v: &mut [[T; SLOTS]], new: &[(usize, usize)], gone: &[usize], none: T) {
            for a in v {
                for &(s, from) in new { a[s] = a[from]; }
                for &s in gone { a[s] = none; }
            }
        }
        fix(&mut self.line_tph, &new, &gone, 0.0);
        fix(&mut self.line_tph_rest, &new, &gone, 0.0);
        fix(&mut self.line_phase, &new, &gone, 0.0);
        fix(&mut self.line_split, &new, &gone, 0.5);
        fix(&mut self.line_phase_rest, &new, &gone, 0.0);
        fix(&mut self.line_split_rest, &new, &gone, 0.5);
        fix(&mut self.line_offset, &new, &gone, None);
        fix(&mut self.line_offset_rest, &new, &gone, None);
        fix(&mut self.line_hold_rest, &new, &gone, 0.0);
        fix(&mut self.line_end_k, &new, &gone, None);
        for kept in [&mut self.settle_kept, &mut self.settle_kept_rest] {
            kept.retain(|k| !gone.contains(&k.1));
            let add: Vec<_> = kept.iter().flat_map(|k| new.iter().filter(move |n| n.1 == k.1).map(move |n| (k.0, n.0, k.2, k.3, k.4))).collect();
            kept.extend(add);
            kept.sort_unstable();
        }
    }
    /// Whether place `k` of line `l` runs any of slot `s`'s hours.
    pub fn place_in(&self, l: usize, s: usize, k: usize) -> bool {
        match self.mixed(l, s) {
            Some(w) => w[k] > 0.0,
            None => self.place(l, s) == k,
        }
    }
    /// Line `l`'s rows in the day's order: each its place and the slots worked out it covers (one
    /// or more: a row of three rows covers three in a game of five; a row whose hours reach into
    /// another period, T-3542, that period's slot too).
    pub fn row_slots(&self, l: usize) -> Vec<(usize, Vec<usize>)> {
        let n = self.rows(l) - ROWS_MIN;
        if self.mix(l).is_some() {
            return ROW_PLACES[n].iter().map(|&k| (k, self.slots().filter(|&s| self.place_in(l, s, k)).collect())).collect();
        }
        ROW_PLACES[n].iter().map(|&k| {
            let mut s: Vec<usize> = (0..5).filter(|&p| PERIOD_PLACE[n][p] == k).map(|p| self.period_slot[p]).collect();
            s.dedup();
            (k, s)
        }).collect()
    }
    /// Line `l`'s whole trains in slot `s` (0 for none): its place's (`place`).
    pub fn trains_at(&self, l: usize, s: usize) -> u32 {
        self.trains_of(l).map_or(0, |t| t[self.place(l, s)])
    }
    /// T-3542: line `l`'s trains in slot `s` as its hours share it (`mixed`): each place's count
    /// times its share of the slot's hours; `trains_at` where one place runs it.
    pub fn trains_in(&self, l: usize, s: usize) -> f64 {
        match (self.mixed(l, s), self.trains_of(l)) {
            (Some(w), Some(t)) => (0..5).filter(|&k| w[k] > 0.0).map(|k| w[k] * t[k] as f64).sum(),
            _ => self.trains_at(l, s) as f64,
        }
    }
    pub(crate) fn count_fleet(&self, l: usize, row: usize) -> Option<[u32; SLOTS]> {
        if self.auto_of(l).is_some() || self.daily_of(l).is_some() {
            return None;
        }
        let counts = if row == WEEKEND { self.weekend_places_by(l, |_, _| None) } else { self.trains_of(l) }?;
        Some(std::array::from_fn(|s| self.schedule().most_at(l, s, counts)))
    }
    /// T-4239: `trains_key` as `settle_kept` holds it: where line `l`'s hours mix places in slot
    /// `s`, with the rates of its other slots, which its borrowed hours are held to
    /// (`running_borrowed`), so another rate there is another state.
    pub fn kept_key(&self, l: usize, s: usize) -> u32 {
        let key = self.trains_key(l, s);
        if self.mixed(l, s).is_none() {
            return key;
        }
        let tph = self.line_tph.get(l).copied().unwrap_or([0.0; SLOTS]);
        self.slots().filter(|&t| t != s && self.mixed(l, t).is_none()).fold(key, |h, t| (h ^ tph[t].to_bits()).wrapping_mul(0x01000193))
    }
    /// T-3542: line `l`'s fleet per slot: each slot's most trains of the places it runs there
    /// (`trains_most`), 0 in the slots not worked out.
    pub fn slot_trains(&self, l: usize) -> [u32; SLOTS] {
        match (self.mix(l), self.trains_of(l)) {
            (Some(_), Some(_)) => std::array::from_fn(|s| if self.slot_worked(s) { self.trains_most(l, s) } else { 0 }),
            (_, t) => self.places_in(l, t.unwrap_or([0; 5]), 0),
        }
    }
    /// Line `l`'s headway in slot `s`, None for a line set by count.
    pub fn auto_at(&self, l: usize, s: usize) -> Option<u32> {
        self.auto_of(l).map(|a| a[self.place(l, s)])
    }
    /// Sets line `l`'s trains from its five places.
    pub fn set_trains_of(&mut self, l: usize, t: Option<[u32; 5]>) {
        self.line_trains[l] = t.map(|t| unplace(t).0);
        if let Some(t) = t { self.line_x[l].trains = unplace(t).1; }
    }
    /// Sets line `l`'s headways from its five places.
    pub fn set_auto_of(&mut self, l: usize, a: Option<[u32; 5]>) {
        self.line_auto[l] = a.map(|a| unplace(a).0);
        if let Some(a) = a { self.line_x[l].auto = unplace(a).1; }
    }
    /// The slots worked out, in order: those serving some period. The others are never written
    /// or read (they keep their defaults).
    pub fn slots(&self) -> impl Iterator<Item = usize> + Clone {
        let (l, n) = self.slot_list;
        l.into_iter().take(n)
    }
    /// The slot a readout of three rows (high, medium, low) reads row `r` of line `l` from: a line
    /// of four or five rows shows its rush or morning, evening and night there (`ROW_SLOT`).
    pub fn row_slot(&self, _l: usize, r: usize) -> usize {
        ROW_SLOT[r]
    }
    /// A slot array of three rows' values (a save's, by the row each slot's periods have on a line
    /// of three rows) spread over the slots worked out, `none` in the others.
    pub fn rows_in<T: Copy>(&self, r: [T; ROWS], none: T) -> [T; SLOTS] {
        std::array::from_fn(|s| if self.slot_worked(s) { r[SLOT_ROW[s]] } else { none })
    }
    /// Line `l`'s five places (`params::places`) spread over the slots worked out, each slot from
    /// the place it runs, `none` in the others.
    pub fn places_in<T: Copy>(&self, l: usize, p: [T; 5], none: T) -> [T; SLOTS] {
        std::array::from_fn(|s| if self.slot_worked(s) { p[self.place(l, s)] } else { none })
    }
    /// Whether slot `s` is worked out (`slots`).
    pub fn slot_worked(&self, s: usize) -> bool {
        self.slot_list.0[..self.slot_list.1].contains(&s)
    }
    /// A slot array read back per row, each from the row's slot (`ROW_SLOT`).
    pub fn rows_of<T: Copy>(&self, s: [T; SLOTS]) -> [T; ROWS] {
        slots_to_rows(s)
    }
    /// A slot array back as line `l`'s five places: each the most of the slots worked out it runs in
    /// (a row tied across slots takes its busiest's), a place the line does not use (midday on a line
    /// of three rows) its first row's.
    pub fn places_most<T: Copy + PartialOrd>(&self, l: usize, s: [T; SLOTS]) -> [T; 5] {
        let mut out: [Option<T>; 5] = [None; 5];
        for k in self.slots() {
            if let Some(w) = self.mixed(l, k) {
                for p in (0..5).filter(|&p| w[p] > 0.0) {
                    if out[p].map_or(true, |v| s[k] > v) { out[p] = Some(s[k]); }
                }
                continue;
            }
            let o = &mut out[self.place(l, k)];
            if o.map_or(true, |v| s[k] > v) { *o = Some(s[k]); }
        }
        let first = out[0].unwrap_or(s[HIGH]);
        out.map(|v| v.unwrap_or(first))
    }
    /// A slot array's midday and afternoon slots (places 3 and 4), as `Extra` keeps them.
    pub fn extra_of<T: Copy>(&self, s: [T; SLOTS]) -> [T; 2] {
        [s[1], s[2]]
    }

    /// T-2607: the trains line `l` runs at level `lev` over a round trip of `trip_s`: its count, but
    /// on a line keeping a headway no more than the headway needs (a fraction), the time left over
    /// spent waiting at the ends, so the headway set is the headway run.
    pub fn running_trains(&self, l: usize, lev: usize, trip_s: f64) -> f64 {
        // T-3542: a slot whose hours several places run: each place's trains for its share of them
        if let Some(w) = self.mixed(l, lev) {
            let Some(f) = self.fleet(l) else { return 0.0 };
            return (0..5).filter(|&k| w[k] > 0.0).map(|k| w[k] * self.running_borrowed(l, lev, k, trip_s, &f)).sum();
        }
        running_place(self.trains_at(l, lev), self.auto_at(l, lev), trip_s)
    }
    /// T-4227: line `l`'s fleet as its fields stand: the weekdays', or the weekends' while a weekend
    /// settle or placing swaps them in. None while it has no trains allocated.
    pub fn fleet(&self, l: usize) -> Option<DayFleet> {
        Some(DayFleet { trains: self.trains_of(l)?, auto: self.auto_of(l), tph: self.line_tph.get(l).copied().unwrap_or([0.0; SLOTS]) })
    }
    /// T-3542: the trains an hour place `k` of line `l` runs in slot `s` where its hours mix places
    /// there (`mixed`): the slot's rate `tph` (the places' time-weighted mean, as settled) shared
    /// out by what each place's trains run over the round trip `trip_s`. `tph` itself elsewhere.
    pub fn place_tph(&self, l: usize, s: usize, k: usize, tph: f32, trip_s: f64) -> f32 {
        match self.fleet(l) {
            Some(f) => self.place_tph_in(l, s, k, tph, trip_s, &f),
            None => tph,
        }
    }
    /// `place_tph` shared out by fleet `f`: T-4227, a weekend rate by the weekend's trains
    /// (`Service::rest_fleet`), or a row with no weekday trains there would run none on weekends.
    pub fn place_tph_in(&self, l: usize, s: usize, k: usize, tph: f32, trip_s: f64, f: &DayFleet) -> f32 {
        let Some(w) = self.mixed(l, s) else { return tph };
        let (t, auto) = (f.trains, f.auto);
        let run = |k: usize| self.running_borrowed(l, s, k, trip_s, f);
        let all: f64 = (0..5).filter(|&j| w[j] > 0.0).map(|j| w[j] * run(j)).sum();
        if !(all > 0.0 && w[k] > 0.0 && trip_s > 0.0) { return 0.0; }
        // where the slot runs what its trains would (no full track cut it, within the settle's
        // tolerance), each place its own: a headway place exactly its headway
        if (tph as f64 * trip_s / (3600.0 * all) - 1.0).abs() < 2e-4 {
            return match auto.map(|a| a[k]) {
                Some(a) if a > 0 && t[k] as f64 >= trip_s / a as f64 && run(k) * a as f64 >= trip_s * (1.0 - 1e-9) => (3600.0 / a as f64) as f32,
                _ => (run(k) * 3600.0 / trip_s) as f32,
            };
        }
        (tph as f64 * run(k) / all) as f32
    }
    /// T-3542: the trains place `k` of line `l` runs in slot `lev` over a round trip of `trip_s`
    /// (`running_place`), where its hours reach into a period other than its own no more than it
    /// runs in its own (the rate of a slot it runs alone, the least of them): the borrowed hour of a
    /// row on full track never leaves more often than the row does on that track.
    pub fn running_borrowed(&self, l: usize, lev: usize, k: usize, trip_s: f64, f: &DayFleet) -> f64 {
        let run = running_place(f.trains[k], f.auto.map(|a| a[k]), trip_s);
        let own = self.slots().filter(|&s| s != lev && self.mixed(l, s).is_none() && self.place(l, s) == k).map(|s| f.tph[s] as f64).reduce(f64::min);
        match own {
            Some(r) if trip_s > 0.0 => run.min(r * trip_s / 3600.0),
            _ => run,
        }
    }

    /// T-3521: whether any line's weekend setting is other than the weekdays' trains at 100%,
    /// or any exact daily line has its own weekend departures (T-5116).
    pub fn any_weekend(&self) -> bool {
        self.line_weekend.iter().enumerate().any(|(l, w)| *w != Weekend::default() && self.daily_of(l).is_none())
            || self.line_daily.iter().enumerate().any(|(l, d)| self.line_ok(l as u32) && d.as_ref().is_some_and(|x| x.has_weekend()))
    }
    /// T-1925: a line's departure phase per level, seconds (`line_phase`; 0 where none is set).
    pub fn line_phase_of(&self, l: u32) -> [f32; SLOTS] {
        self.schedule().phases_of(l as usize)[0]
    }
    /// T-7192/T-7202: a line's stored whole-gap end stand per slot (`line_end_k`; `None` past the end).
    pub fn end_k_of(&self, l: usize) -> [Option<[u32; 2]>; SLOTS] {
        self.line_end_k.get(l).copied().unwrap_or([None; SLOTS])
    }
    /// T-7202: weekday rate (trains/h) of line `l` in slot `lev`, reading `line_tph_rest` while
    /// `placing_rest` has swapped the weekend rates into `line_tph` (as `offset_at` does).
    pub fn weekday_tph(&self, l: usize, lev: usize) -> f64 {
        let v = if self.placing_rest { &self.line_tph_rest } else { &self.line_tph };
        v.get(l).map_or(0.0, |t| t[lev] as f64)
    }
    /// T-3742: the offset line `l`'s departures in slot `s` are held at (`line_offset`), None where the spacing places them.
    pub fn offset_at(&self, l: u32, s: usize) -> Option<f32> {
        let v = if self.placing_rest { &self.line_offset_rest } else { &self.line_offset };
        v.get(l as usize).and_then(|o| o[s])
    }
    /// T-4550: line `l`'s moved trains as the player made them (`line_moves`; none for most).
    pub fn stored_moves(&self, l: usize) -> super::super::moves::Moves {
        self.line_moves.get(l).cloned().unwrap_or_default()
    }
    /// T-4550: put line `l`'s moved trains as the player made them (replacing them), sorted; what it put.
    pub fn set_stored_moves(&mut self, l: usize, v: Vec<super::super::moves::Move>) -> super::super::moves::Moves {
        if self.line_moves.len() <= l {
            self.line_moves.resize(l + 1, Default::default());
        }
        self.line_moves[l] = super::super::moves::sorted(v);
        self.line_moves[l].clone()
    }
    /// T-4550: whether line `l` has auto-space on (`line_autospace`).
    pub fn autospace(&self, l: usize) -> bool {
        self.line_autospace.get(l).copied().unwrap_or(false)
    }
    /// T-4558: turn line `l`'s auto-space on or off; what it was.
    pub fn set_autospace(&mut self, l: usize, on: bool) -> bool {
        if self.line_autospace.len() <= l {
            self.line_autospace.resize(l + 1, false);
        }
        std::mem::replace(&mut self.line_autospace[l], on)
    }
    /// T-5116: line `l`'s exact daily schedule (`line_daily`), None when in period mode.
    pub fn daily_of(&self, l: usize) -> Option<&std::rc::Rc<super::super::daily::DailySchedule>> {
        self.line_daily.get(l).and_then(|d| d.as_ref())
    }
    /// T-5116: set line `l`'s exact daily schedule; returns the previous one.
    pub fn set_daily(&mut self, l: usize, d: Option<std::rc::Rc<super::super::daily::DailySchedule>>) -> Option<std::rc::Rc<super::super::daily::DailySchedule>> {
        if self.line_daily.len() <= l {
            self.line_daily.resize(l + 1, None);
        }
        let prev = std::mem::replace(&mut self.line_daily[l], d);
        if prev != self.line_daily[l] {
            self.touch.schedules.push(l as u32);
        }
        prev
    }
    /// T-4510: `offset_at` for line `l`'s weekend departures (`line_offset_rest`).
    pub fn offset_rest_at(&self, l: u32, s: usize) -> Option<f32> {
        if self.placing_rest { return None }
        self.line_offset_rest.get(l as usize).and_then(|o| o[s])
    }
    /// T-4510: whether any slot of line `l`'s weekends is held (`offset_rest_at`).
    pub fn any_offset_rest(&self, l: u32) -> bool {
        !self.placing_rest && self.line_offset_rest.get(l as usize).is_some_and(|o| o.iter().any(|x| x.is_some()))
    }
    /// T-4510: whether any line's weekends are held anywhere.
    pub fn any_rest_holds(&self) -> bool {
        !self.placing_rest && self.line_offset_rest.iter().any(|o| o.iter().any(|x| x.is_some()))
    }
    /// T-4510: line `l`'s departure phase on weekends as they run: where it has its own weekend (`runs_own_weekend`)
    /// that phase, else the weekdays', and each slot held on weekends (`line_offset_rest`) at its held phase.
    pub fn weekend_phase_of(&self, l: u32) -> [f32; SLOTS] {
        let mut p = if self.runs_own_weekend(l as usize) { self.line_phase_rest_of(l) } else { self.line_phase_of(l) };
        self.overlay_rest_holds(l, &mut p);
        p
    }
    /// T-4510: the slots of `p` (a weekend phase of line `l`) that are held, put at their held phase.
    pub fn overlay_rest_holds(&self, l: u32, p: &mut [f32; SLOTS]) {
        if self.placing_rest { return }
        if let (Some(o), Some(h)) = (self.line_offset_rest.get(l as usize), self.line_hold_rest.get(l as usize)) {
            for s in 0..SLOTS { if o[s].is_some() { p[s] = h[s]; } }
        }
    }
    /// T-3742: whether any slot of line `l` is held (`offset_at`).
    pub fn any_offset(&self, l: u32) -> bool {
        self.line_offset.get(l as usize).is_some_and(|o| o.iter().any(|x| x.is_some()))
    }
    /// T-2972: the share of a line's spare time stood at its last stop per level (`line_split`).
    pub fn line_split_of(&self, l: u32) -> [f32; SLOTS] {
        self.schedule().phases_of(l as usize)[1]
    }
    /// T-3735: `line_phase_of` on weekends (`line_phase_rest`, else the weekdays').
    pub fn line_phase_rest_of(&self, l: u32) -> [f32; SLOTS] {
        self.schedule().phases_of(l as usize)[2]
    }
    /// T-3735: `line_split_of` on weekends (`line_split_rest`, else the weekdays').
    pub fn line_split_rest_of(&self, l: u32) -> [f32; SLOTS] {
        self.schedule().phases_of(l as usize)[3]
    }
    /// T-3735: whether line `l` runs other rates on weekends than on weekdays at some slot, so its
    /// weekend departures are laid out on their own (`Service::lattice`, `TrackWorld::place_weekend`);
    /// every other line runs its weekday departures every day.
    pub fn runs_own_weekend(&self, l: usize) -> bool {
        self.rest_solved && l < self.line_count() && (0..SLOTS).any(|lev| self.line_tph_on(l, WEEKEND, lev) != self.line_tph[l][lev])
    }
    /// T-3521, T-3542: line `l`'s whole trains at its five places on weekends (`LineData::weekend`):
    /// a manual headway takes the trains it needs, a manual count stays fixed. At a percent, a count line's rounded up and a
    /// headway line's those its weekend headway takes over each row's slots, `headway_trains(slots,
    /// headway)` (from the service; None rounds them up as a count line's), under 100% never more
    /// than the weekdays'. Its weekday trains at 100%; None while it has none.
    pub fn weekend_places_by(&self, l: usize, mut headway_trains: impl FnMut(&[usize], u32) -> Option<u32>) -> Option<[u32; 5]> {
        let t = self.trains_of(l)?;
        let mut c = t;
        match self.line_weekend.get(l).copied().unwrap_or_default() {
            Weekend { counts: Some(m), .. } => {
                c = places(m, self.line_x[l].weekend_counts);
                if let Some(h) = self.weekend_auto(l) {
                    for (k, slots) in self.row_slots(l) {
                        if c[k] > 0 && h[k] > 0 {
                            c[k] = headway_trains(&slots, h[k]).unwrap_or(c[k]);
                        }
                    }
                }
            }
            Weekend { share: 100, .. } => {}
            Weekend { share: p, .. } => {
                let auto = self.auto_of(l);
                for (k, slots) in self.row_slots(l) {
                    c[k] = match auto.and_then(|a| headway_trains(&slots, weekend_headway(a[k], p))) {
                        Some(n) if p <= 100 => n.min(t[k]),
                        Some(n) => n,
                        None => (t[k] as u64 * p as u64).div_ceil(100).min(u32::MAX as u64) as u32,
                    };
                }
            }
        }
        Some(c)
    }
    /// Seconds a line's local time runs ahead of the game clock (T-309): the region of its first
    /// stop's. 0 without a time zone table or stops.
    pub fn line_shift(&self, l: u32) -> f64 {
        if !self.time_zones.set || !self.line_ok(l) {
            return 0.0;
        }
        if let Some(p) = self.route_points(l) {
            return p.first().map_or(0.0, |p| self.line_shift_at(p[0], p[1]));
        }
        let Some(&s) = self.line_stops(l).first() else { return 0.0 };
        self.line_shift_at(self.node_x[s as usize], self.node_y[s as usize])
    }
    /// Seconds local time runs ahead of the game clock at a plane point (T-309).
    pub fn line_shift_at(&self, x: f64, y: f64) -> f64 {
        if !self.time_zones.set {
            return 0.0;
        }
        let (lon, lat) = self.frame.to_lonlat(x, y);
        self.time_zones.shift_at(lon, lat)
    }

    /// Plane metres per ground metre at plane `y`: `cosh(y / R)` in the Mercator frame, exactly 1
    /// in the others (frame.rs). Metre figures entering the plane are multiplied by it.
    #[inline]
    pub fn k_at(&self, y: f64) -> f64 {
        if self.frame.scaled() {
            super::frame::merc_k(y)
        } else {
            1.0
        }
    }
}

/// T-3542: `Network::running_trains` of one place: `n` trains, headway `auto`.
fn running_place(n: u32, auto: Option<u32>, trip_s: f64) -> f64 {
    let n = n as f64;
    match auto {
        Some(a) if a > 0 && trip_s > 0.0 => n.min(trip_s / a as f64),
        _ => n,
    }
}

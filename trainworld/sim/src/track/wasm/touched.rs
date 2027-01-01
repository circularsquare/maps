//! T-4113: what the edits applied since the clock worker last asked touched, for the state it builds to read
//! again only there (notes/T-4113.md). Collected from every applied edit's `Dirty` (undo and redo too, previews
//! not: they take themselves back), since one state can follow several edits.

use super::*;
use crate::track::world::Dirty;

/// T-4299: a stamp's hash, a word at a time (rustc's FxHasher step). Only the lines a settle noted are stamped, and a
/// line's phase tables reach 276,000 floats on her Asia save: SipHash, a call a float, took most of a state's model time.
/// A real change moves many words of a line's row, so two rows that differ hash alike only by chance (one in 2^64).
#[derive(Default)]
struct StampHash(u64);
impl StampHash {
    #[inline]
    fn add(&mut self, x: u64) {
        self.0 = (self.0.rotate_left(5) ^ x).wrapping_mul(0x51_7c_c1_b7_27_22_0a_95);
    }
}

/// What a line's stamp is made of, each value written whole (floats by their bits).
trait Stamp {
    fn stamp(&self, h: &mut StampHash);
}
macro_rules! stamp_int {
    ($($t:ty),*) => { $(impl Stamp for $t { fn stamp(&self, h: &mut StampHash) { h.add(*self as i64 as u64); } })* };
}
stamp_int!(u8, u32, i32, usize, bool);
impl Stamp for f64 {
    fn stamp(&self, h: &mut StampHash) { h.add(self.to_bits()); }
}
impl Stamp for f32 {
    fn stamp(&self, h: &mut StampHash) { h.add(self.to_bits() as u64); }
}
impl Stamp for String {
    fn stamp(&self, h: &mut StampHash) {
        h.add(self.len() as u64);
        for c in self.as_bytes().chunks(8) {
            let mut b = [0u8; 8];
            b[..c.len()].copy_from_slice(c);
            h.add(u64::from_le_bytes(b));
        }
    }
}
impl<T: Stamp> Stamp for Vec<T> {
    fn stamp(&self, h: &mut StampHash) { h.add(self.len() as u64); for x in self { x.stamp(h); } }
}

#[derive(Debug)]
pub(super) struct Touched {
    edges: Vec<u32>,
    nodes: Vec<u32>,
    /// the caller must take everything: a new or loaded world, or more noted than is worth keeping
    all: bool,
}

impl Default for Touched {
    fn default() -> Self {
        Touched { edges: vec![], nodes: vec![], all: true }
    }
}

impl Touched {
    pub(super) fn note(&mut self, d: &Dirty) {
        if self.all {
            return;
        }
        if self.edges.len() + self.nodes.len() > 1 << 18 {
            self.everything();
            return;
        }
        self.edges.extend_from_slice(&d.edges);
        self.nodes.extend_from_slice(&d.nodes);
    }

    pub(super) fn everything(&mut self) {
        self.edges.clear();
        self.nodes.clear();
        self.all = true;
    }

    /// T-4299: edges whose numbers moved with no edit (re-priced, `Network::take_priced`).
    pub(super) fn note_edges(&mut self, edges: &[u32]) {
        if !self.all {
            self.edges.extend_from_slice(edges);
        }
    }

    pub(super) fn note_nodes(&mut self, nodes: &[u32]) {
        if !self.all {
            self.nodes.extend_from_slice(nodes);
        }
    }
}

#[derive(Default)]
pub(super) struct Ahead {
    pub gen: u64,
    pub noted: Vec<u32>,
    pub out: Vec<u32>,
    pub now: Vec<(u32, Option<u64>)>,
    pub rows: Vec<f64>,
}

/// T-4299: the edges re-priced outside an edit (a road tile, water, terrain) named to both readers: the rows (an
/// edge's row holds its price; T-4291 named none of them) and the kept money.
pub(super) fn drain_priced_into(net: &mut Network, touched: &mut Touched, kept: &mut kept::Kept) {
    let p = net.take_priced();
    if !p.is_empty() {
        touched.note_edges(&p);
        kept.note_records(&p, &[]);
    }
}

impl TrackApi {
    /// T-4113: a line's stamp: everything the clock worker reads of its row, phase tables and drawn rows
    /// (workers/stateRows.ts `heavy`, its own calls, `line_phases`, `line_polylines_of` — the worker's kept rows), so equal stamps are equal rows.
    /// Also the drawn rows and `line_run_rows` it built, handed over so neither is built again.
    fn line_stamp(&self, l: u32) -> (u64, [Vec<f64>; 2]) {
        #[cfg(test)]
        crate::track::scans::count("line_stamp", 1);
        let mut h = StampHash::default();
        macro_rules! s { ($($e:expr),* $(,)?) => { $( $e.stamp(&mut h); )* }; }
        s!(self.line_stops(l), self.line_path(l), self.line_vias(l), self.line_name(l), self.line_symbol(l),
            self.line_group(l), self.line_group_name(l), self.line_group_symbol(l), self.line_group_colour(l));
        let outer = self.line_group_outer(l);
        for k in 0..outer.len() as u32 {
            s!(self.line_group_outer_name(l, k), self.line_group_outer_symbol(l, k), self.line_group_outer_colour(l, k));
        }
        s!(outer, self.line_back_stops(l), self.line_exact_asymmetric(l), self.line_back_run_stops(l), self.stop_times(l, 0, 0), self.stop_times(l, 0, 1), self.stop_times(l, 0, 2),
            self.line_stop_s(l, 0), self.line_stop_s(l, 1), self.line_stretch_speeds(l), self.line_water_m(l), self.passed_stations(l), self.line_reversals(l),
            self.line_end_turns(l), self.line_stop_ways(l), self.line_stop_runs(l), self.line_one_stops(l), self.line_stop_only(l), self.line_exact(l), self.line_visits(l), self.line_auto(l),
            self.line_type(l), self.line_tram(l), self.line_loop(l), self.line_one_way(l), self.line_limit(l),
            self.line_fare_dist(l), self.line_weekend(l), self.line_tph_rest(l), self.line_shift(l), self.line_period_count(l), self.line_periods_own(l),
            self.line_tph_by_period(l), self.line_hours(l), self.line_hours_own(l), self.line_row_headways(l), self.line_rows(l),
            self.line_row_weekend(l), self.line_rows_lost(l), self.line_daily_deps(l, false), self.line_daily_deps(l, true));
        // (a line broken for another reason than before has moved nothing else)
        if self.w.net.line_broken[l as usize] {
            s!(self.line_issue(l));
        }
        // Either run can still use the old track while the edited spines are already drawn.
        if let Some(ls) = self.svc_geom(l).filter(|x| !x.is_bus()) {
            s!(ls.one_way);
            for run in &ls.runs[..ls.live_runs()] {
                s!(run.segs.len());
                for seg in &run.segs { s!(seg.raw()); }
            }
        } else {
            s!(self.line_back_path(l));
        }
        let drawn = [self.line_polylines_of(&[l]), self.line_run_rows(l)];
        for rows in &drawn { s!(rows); }
        self.stamp_phases(l, &mut h);
        (h.0, drawn)
    }

    /// T-4299: `line_phases` into the stamp as it reads them (f32), from the profiles in place: the copy was most of a
    /// long line's stamp (276,000 floats on her Asia save)
    fn stamp_phases(&self, l: u32, h: &mut StampHash) {
        let Some(ls) = self.svc_geom(l) else { return h.add(0) };
        let mut one = |r: usize, p: &crate::track::profile::Profile| {
            let phases = ls.drawn_phases(r, p);
            h.add(phases.len() as u64);
            for x in phases.iter() {
                h.add((x.t as f32).to_bits() as u64 | ((x.s as f32).to_bits() as u64) << 32);
                h.add((x.v as f32).to_bits() as u64 | ((x.a as f32).to_bits() as u64) << 32);
            }
        };
        for r in 0..2 {
            for k in 0..SLOTS {
                one(r, &ls.runs[r].prof[k]);
                if self.w.net.slot_worked(k) {
                    for x in ls.runs[r].vars[k].iter() {
                        one(r, &x.prof);
                    }
                }
            }
        }
    }

    /// T-4291: the stamp of `line_phases(l)` alone, the words `line_stamp` takes of them: equal stamps, equal tables
    pub(super) fn phase_stamp(&self, l: u32) -> f64 {
        let mut h = StampHash::default();
        self.stamp_phases(l, &mut h);
        // (53 bits, which an f64 holds exactly)
        (h.0 >> 11) as f64
    }

    /// T-4113: of the lines the model noted (`svc.take_changed`), those whose stamp moved since the last take (a bus
    /// or ferry line, or one gone, always), and the stamps taken now, for `keep_stamps`.
    pub(super) fn stamped(&self, a: &mut Ahead, limit: usize) {
        fn push_rows(out: &mut Vec<f64>, l: u32, drawn: [Vec<f64>; 2]) {
            out.push(l as f64);
            for rows in drawn {
                out.push(rows.len() as f64);
                out.extend(rows);
            }
        }
        if self.stamps_off {
            a.out.clone_from(&a.noted);
            return;
        }
        if a.noted.first() == Some(&u32::MAX) {
            if a.out.is_empty() {
                // Size the whole handover once to avoid doubling a large save's buffer.
                let mut drawn = Vec::new();
                a.now = (0..self.w.net.line_count() as u32).map(|l| {
                    let stamp = self.live_stamp(l).map(|(hash, rows)| {
                        drawn.push((l, rows));
                        hash
                    });
                    (l, stamp)
                }).collect();
                a.rows.reserve_exact(drawn.iter().map(|(_, [a, b])| 3 + a.len() + b.len()).sum());
                for (l, rows) in drawn {
                    push_rows(&mut a.rows, l, rows);
                }
                a.out.push(u32::MAX);
            }
            return;
        }
        for &l in a.noted.iter().skip(a.now.len()).take(limit) {
            let live = self.live_stamp(l);
            let s = live.as_ref().map(|x| x.0);
            if s.is_none() || self.stamps.get(l as usize).copied().flatten() != s {
                a.out.push(l);
                if let Some((_, rows)) = live {
                    push_rows(&mut a.rows, l, rows);
                }
            }
            a.now.push((l, s));
        }
    }

    pub(super) fn keep_stamps(&mut self, now: Vec<(u32, Option<u64>)>) {
        for (l, s) in now {
            if self.stamps.len() <= l as usize {
                self.stamps.resize(l as usize + 1, None);
            }
            self.stamps[l as usize] = s;
        }
    }

    /// T-4299: the edges re-priced outside an edit (a road tile, water, terrain) named to both readers: the rows (an
    /// edge's row holds its price; T-4291 named none of them) and the kept money.
    pub(super) fn drain_priced(&mut self) {
        drain_priced_into(&mut self.w.net, &mut self.touched, &mut self.kept);
    }

    /// T-4299: the kept money (`wasm/kept.rs`) brought up to the model.
    pub(super) fn kept_now(&mut self) {
        self.kept_with(false);
    }

    /// `kept_now` with every line's money numbers compared too (`Kept::refresh`'s `full`).
    pub(super) fn kept_with(&mut self, full: bool) {
        self.kept.sync(&mut self.touched, &mut self.w, full);
    }

    /// a live train line's stamp; none for a bus or ferry line (whose rows read more) or a line gone
    fn live_stamp(&self, l: u32) -> Option<(u64, [Vec<f64>; 2])> {
        (self.w.net.line_ok(l) && !self.is_bus(l) && !self.is_ferry(l)).then(|| self.line_stamp(l))
    }
}

#[wasm_bindgen]
impl TrackApi {
    /// T-4249: whether an edit since the last call rebuilt, rescheduled or re-timed any line's service (the edits of one
    /// player action all count); false: no train runs otherwise, so the trips and the boarding account stand.
    pub fn take_service_moved(&mut self) -> bool {
        std::mem::take(&mut self.service_moved)
    }

    /// T-4249: true makes every edit rebuild every bus line and way back, as before edits took only those they reached
    /// (to time and compare against).
    pub fn set_rebuild_all(&mut self, on: bool) {
        self.w.rebuild_all = on;
    }

    /// T-4113: false hands `take_changed_lines` every line the model noted, stamped or not (`?patch=walk`, to time
    /// against).
    pub fn set_line_stamps(&mut self, on: bool) {
        self.stamps_off = !on;
        if !on {
            self.stamps.clear();
            self.ahead = None;
        }
    }

    /// T-4113: the edges and nodes the edits applied since the last call added, removed or changed, plus anchors near
    /// touched pieces so stations whose platform runs across a joint onto a changed piece are re-read (T-5770), and the
    /// stations where what all of a platform's lines are kept to changed (`sync_marks`), as
    /// `[edge count, edges..., nodes...]` ascending within each part, or `[u32::MAX]` for everything (a new or
    /// loaded world). What changes on a record without an edit touching it (a line's run moving its one-way arrows)
    /// is the caller's to find.
    pub fn take_touched(&mut self) -> Vec<u32> {
        self.drain_priced();
        self.sync_marks();
        let t = std::mem::replace(&mut self.touched, Touched { edges: vec![], nodes: vec![], all: false });
        self.touched_list(t.edges, t.nodes, t.all)
    }

    /// T-4149: the lines whose runs lie anywhere new on the track since the last call, ascending, or `[u32::MAX]` for every
    /// line (`Service::take_moved`). Of `dirty_lines`, only these have runs drawn anywhere new: the others had their
    /// profiles worked out again (a settle's timing) or were rebuilt onto the same track.
    pub fn take_moved_lines(&mut self) -> Vec<u32> {
        self.w.svc.take_moved()
    }

    /// T-4281: of the lines the last `take_moved_lines` listed, where each run moved, as `[line, run, lo, hi, drift, len]`
    /// each (`service::Span`: offsets of the run now, m; `len` the run's length now); a listed line's run not here may lie
    /// anywhere new
    pub fn take_moved_spans(&mut self) -> Vec<f64> {
        let spans = self.w.svc.take_spans();
        let svc = &self.w.svc;
        let len = |l: u32, r: u8| svc.lines.get(l as usize).map_or(f64::NAN, |ls| ls.runs[r as usize].len);
        spans.into_iter().flat_map(|(l, r, s)| [l as f64, r as f64, s.lo, s.hi, s.drift, len(l, r)]).collect()
    }

    /// Pieces whose track records may have changed, ascending, or [u32::MAX] for all.
    pub fn take_track_changes(&mut self) -> Vec<u32> {
        match self.w.net.track_changes.replace(Default::default()) {
            None => vec![u32::MAX],
            Some(ids) => ids.into_iter().collect(),
        }
    }

    /// T-4299: the edges and nodes whose list flags (the sets the rows read: an edge's off, high speed, way, joins, limit, ramp and ordinary tracks; a station's off, named, unbound, one track, one platform, fare zone, upgrades
    /// and their upkeep) moved since the last call, as `[edge count, edges..., nodes...]` ascending, or `[u32::MAX]` for
    /// every one: the rows patch their sets by these (`edge_flags_of`, `node_flags_of`) instead of reading every list.
    pub fn take_flag_changes(&mut self) -> Vec<u32> {
        self.kept_now();
        self.kept.take_flags()
    }

    /// T-4299: per live edge among `ids`, 8 numbers: id, off, high speed, way,
    /// joins, limit, ramp, ordinary tracks (`kept::edge_flags`).
    pub fn edge_flags_of(&self, ids: &[u32]) -> Vec<u32> {
        ids.iter().filter(|&&e| self.w.net.edge_ok(e)).flat_map(|&e| std::iter::once(e).chain(super::kept::edge_flags(&self.w.net, e))).collect()
    }

    pub fn peek_flag_nodes(&mut self) -> Vec<u32> {
        self.kept_now();
        self.kept.peek_flag_nodes()
    }

    /// T-4299: per live node among `ids`, 13 numbers: id, off, named, unbound, one track (0, 1, 2), one platform, fare zone,
    /// upgrades, upgrade upkeep a game day US$M, complex, distance group, next track left and right (`station_besides`).
    pub fn node_flags_of(&mut self, ids: &[u32]) -> Vec<f64> {
        self.kept_now();
        let n = &self.w.net;
        ids.iter().filter(|&&v| n.node_ok(v)).flat_map(|&v| {
            let (flags, beside) = self.kept.node_flags_kept(v);
            std::iter::once(v as f64).chain(flags.map(f64::from)).chain([self.kept.up_of(v)]).chain(self.kept.groups.get(&v).map_or([v, v], |g| [g[0], g[1]]).map(f64::from)).chain(beside)
        }).collect()
    }

    /// T-7894: per station with a track of another piece all along its platforms: id, that track's offset left and right
    /// of the station's piece (`station_slot_offs`'s frame, m; NaN for none).
    pub fn station_besides(&mut self) -> Vec<f64> {
        self.kept_now();
        self.kept.besides()
    }

    /// T-4214: `take_touched` without taking: what the edits since the last take touched, for the page's clickable map
    /// patched right after an edit (workers/clockPatch.ts), while the next state still reads them.
    pub fn peek_touched(&self) -> Vec<u32> {
        let t = &self.touched;
        self.touched_list(t.edges.clone(), t.nodes.clone(), t.all)
    }
}

impl TrackApi {
    fn touched_list(&self, mut e: Vec<u32>, mut n: Vec<u32>, all: bool) -> Vec<u32> {
        if all {
            return vec![u32::MAX];
        }
        let net = &self.w.net;
        let mut scope = e.clone();
        for &v in &n {
            if net.node_ok(v) {
                scope.extend(net.node_ports[v as usize].ends().iter().map(|&c| c >> 1));
            }
        }
        n.extend(net.anchors_near(&scope));
        for v in [&mut e, &mut n] {
            v.sort_unstable();
            v.dedup();
        }
        let mut out = Vec::with_capacity(1 + e.len() + n.len());
        out.push(e.len() as u32);
        out.extend(e);
        out.extend(n);
        out
    }
}

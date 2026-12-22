//! Placer-shared crossover room checks (`Network::xo_room`, `Network::xo_least`, `Network::turn_room`) and the
//! platform/span/throat queries both the proposer (`net/propose.rs`) and placer (`wasm/crossovers.rs`, `wasm/turns.rs`)
//! call.

use super::*;
use crate::track::pair_walk::placement::{any_steps, pair_on, split_pair, Walk};
use crate::track::shunt::{FarTurn, WalkAction, WalkStep, WALK_LEGS};
use crate::track::throat::{Fit, THROAT_MAX_M};

/// One stretch visited by `Network::throat_walk`: its path entry on `slots[0]` (carrying piece, direction, anchor part
/// and blueprint-node span), its far node, and its tracked slot pair.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::track) struct ThroatStep {
    pub entry: PathEntry,
    pub far_node: u32,
    pub slots: [usize; 2],
}

/// Upper bound on whether `lay_turn` can place a non-far turnback crossover for `(station, edge, dir_in, slots)`.
#[derive(Clone, Copy, Debug, Default)]
pub(in crate::track) struct TurnRoom {
    pub walk: bool,
    pub mate: [bool; 2],
    pub split: bool,
}

impl TurnRoom {
    /// Whether `lay_turn` can fit a non-far turnback with `facing` at a station whose Terminal upgrade is `terminal`.
    pub(in crate::track) fn fits(self, facing: bool, terminal: bool) -> bool {
        self.walk || self.mate[!facing as usize] || (!facing && !terminal && self.split)
    }
}

impl Network {
    /// Whether `slot` on `edge` is served by a platform at `station` (ignoring blueprint-only faces when `built_only`).
    pub(crate) fn slot_has_platform(&self, station: u32, edge: u32, slot: usize, built_only: bool) -> bool {
        if self.platform_len(station) == 0 || !self.edge_ok(edge) {
            return false;
        }
        let Some(key) = self.edge_recs[edge as usize].recs().get(slot).map(|r| r.key) else {
            return false;
        };
        if !built_only && self.anchor_of(station).is_some() {
            return self.platform_cover(station).iter().any(|c| c.piece == edge && c.keys.contains(&key));
        }
        let Some(tid) = self.piece_tracks(edge).find(|&t| self.track(t).key == key) else {
            return false;
        };
        if self.by_track(station) {
            return self.platform_on_as(station, tid, built_only).is_some();
        }
        let one = if built_only { self.station_one_built(station) } else { self.station_one(station) };
        one == 0
    }

    /// Whether a crossover between `slots` (or any track when `None`) touches a platform of `station` on `edge`
    /// (including any intermediate track crossed between `slots[0]` and `slots[1]`).
    pub(crate) fn slots_hit_station(&self, station: u32, edge: u32, slots: Option<[usize; 2]>) -> bool {
        match slots {
            Some([s0, s1]) => {
                let (lo, hi) = (s0.min(s1), s0.max(s1));
                (lo..=hi).any(|sl| self.slot_has_platform(station, edge, sl, false))
            }
            None => true,
        }
    }

    /// Open chainage intervals `(u, v)` on piece `e` where splitting is forbidden because it would cut inside the
    /// physical platform span (+ 1 m) of a station on `e` whose platforms are on other tracks (not in `slots`).
    /// End-node spans extend past `0` / `len` so `s > u && s < v` matches `s < c` at end 0 and `s > len - c` at end 1.
    fn other_platform_split_spans(&self, e: u32, slots: Option<[usize; 2]>) -> Vec<(f64, f64)> {
        let len = self.edge_len[e as usize];
        let mut out = vec![];
        for w in 0..2u32 {
            let m = self.end_node(e, w);
            if self.platform_len(m) > 0 && !self.slots_hit_station(m, e, slots) {
                let c = self.platform_reach(m) + 1.0;
                out.push(if w == 0 { (-1.0, c) } else { (len - c, len + 1.0) });
            }
        }
        for p in self.platforms_on(e, 1.0) {
            if !p.hits_slots(self, e, slots) {
                let c = self.platform_reach(p.node) + 1.0;
                out.push((p.mid - c, p.mid + c));
            }
        }
        out
    }

    /// Whether splitting piece `e` at chainage `s` would cut inside the physical platform span (+ 1 m) of a station on
    /// `e` whose platforms are on other tracks (not in `slots`). `Op::Split` cuts the whole bundle piece, so
    /// `check_anchor` / `check_station` cannot allow a split inside another track's platform on the same piece, even
    /// though a crossover span may pass straight past it.
    pub(crate) fn split_blocked_by_other_platform(&self, e: u32, s: f64, slots: Option<[usize; 2]>) -> bool {
        self.other_platform_split_spans(e, slots).iter().any(|&(u, v)| s > u && s < v)
    }

    /// Forbidden chainage spans on piece `e` from its blueprint nodes (`node_clear` on each side,
    /// matching real piece ends) and any blueprint crossover whose host stretch lies on `e`.
    fn blueprint_busy_spans(&self, e: u32, node_clear: f64, out: &mut Vec<(f64, f64)>) {
        let bps = self.edge_recs[e as usize].blueprint_nodes();
        if bps.is_empty() {
            return;
        }
        for b in bps {
            let s = b.chainage();
            out.push((s - node_clear, s + node_clear));
            for &c in self.node_ports[b.node as usize].ends() {
                let single = c >> 1;
                if !self.edge_ok(single) || self.edge_tracks[single as usize] != 1 {
                    continue;
                }
                if c & 1 == 1 && self.host_at(self.edge_a[single as usize], e).is_some() {
                    continue;
                }
                if let Some(run) = self.crossover(single) {
                    for step in run.chain {
                        if step.piece == e {
                            out.push((step.lo, step.hi));
                        }
                    }
                }
            }
        }
    }

    /// Forbidden chainage spans on piece `e` for a `fit` crossover between `slots` (or any track when `None`): its own
    /// tracks' platforms (T-5173), and, where the game picks the spot (`auto`), also other tracks' platforms, piece ends,
    /// blueprint nodes and crossover stretches, ramps and flat crossings. A tight fit may pass other tracks' platforms
    /// and flat crossings (T-5208); its split points still obey `split_blocked_by_other_platform`.
    pub(crate) fn busy_spans(&self, e: u32, slots: Option<[usize; 2]>, fit: Fit, auto: bool) -> Vec<(f64, f64)> {
        let len = self.edge_len[e as usize];
        let plat_clear = |own: bool| if own || auto { fit.plat_clear(own) } else { None };
        let mut busy = vec![];
        for w in 0..2u32 {
            let m = self.end_node(e, w);
            let clear = if self.platform_len(m) > 0 {
                plat_clear(self.slots_hit_station(m, e, slots)).map(|c| self.platform_reach(m) + c)
            } else {
                auto.then(|| fit.node_clear())
            };
            if let Some(c) = clear {
                busy.push(if w == 0 { (0.0, c) } else { (len - c, len) });
            }
        }
        for p in self.platforms_on(e, fit.own_plat_clear()) {
            if let Some(margin) = plat_clear(p.hits_slots(self, e, slots)) {
                let c = self.platform_reach(p.node) + margin;
                busy.push((p.mid - c, p.mid + c));
            }
        }
        if auto {
            self.blueprint_busy_spans(e, fit.node_clear(), &mut busy);
            busy.extend(self.ramp_spans(e).into_iter().map(|(a, b)| (a - 2.0, b + 2.0)));
            if fit == Fit::Normal {
                let c = fit.node_clear();
                for x in self.crossings.iter().filter(|x| matches!(x.kind, CrossKind::Flat(_))) {
                    busy.extend([(x.e1, x.s1), (x.e2, x.s2)].into_iter().filter(|&(q, _)| q == e).map(|(_, s)| (s - c, s + c)));
                }
            }
        }
        busy
    }

    /// Disjoint chainage intervals `(a, b)` on piece `e` where an auto-placed `fit` crossover between `slots` may sit.
    pub(crate) fn free_spans(&self, e: u32, slots: [usize; 2], fit: Fit) -> Vec<(f64, f64)> {
        let len = self.edge_len[e as usize];
        let mut busy = self.busy_spans(e, Some(slots), fit, true);
        busy.retain(|&(a, b)| b > 0.0 && a < len && b > a);
        busy.sort_by(|x, y| x.0.total_cmp(&y.0));
        let mut out = vec![];
        let mut cur = 0.0;
        for (a, b) in busy {
            let a = a.max(0.0);
            let b = b.min(len);
            if a > cur + 1e-6 {
                out.push((cur, a));
            }
            cur = cur.max(b);
        }
        if len > cur + 1e-6 {
            out.push((cur, len));
        }
        out
    }

    /// Shortest S-curve crossover length (m) a tight fit allows between `slots` on piece `e`.
    pub(crate) fn xo_least(&self, e: u32, slots: [usize; 2]) -> f64 {
        let recs = &self.edge_recs[e as usize];
        let (k0, k1) = (recs.recs()[slots[0]].key, recs.recs()[slots[1]].key);
        let (r0, r1) = (self.rail(e, k0), self.rail(e, k1));
        let base_d = (r1.own - r0.own).abs();
        Fit::Tight.least_len(base_d, self.edge_kind[e as usize].spec().min_radius)
    }

    /// Longest stretch (m) inside `window` of piece `e` where the placer may put a tight crossover between `slots`: inside
    /// one of its `free_spans` with both ends at allowed split points (`split_blocked_by_other_platform`). Zero on a
    /// crossover host or invalid slot pair.
    pub(crate) fn xo_room(&self, e: u32, window: (f64, f64), slots: [usize; 2]) -> f64 {
        if !self.edge_ok(e) || self.is_crossover_host(e) {
            return 0.0;
        }
        let n = self.edge_recs[e as usize].n() as usize;
        if n < 2 || slots[0] == slots[1] || slots[0] >= n || slots[1] >= n {
            return 0.0;
        }
        let len = self.edge_len[e as usize];
        let (w0, w1) = (window.0.max(0.0), window.1.min(len));
        if w1 <= w0 {
            return 0.0;
        }
        let mut by_lo = self.other_platform_split_spans(e, Some(slots));
        let mut by_hi = by_lo.clone();
        by_lo.sort_by(|x, y| x.0.total_cmp(&y.0));
        by_hi.sort_by(|x, y| y.1.total_cmp(&x.1));
        let mut best: f64 = 0.0;
        for (fa, fb) in self.free_spans(e, slots, Fit::Tight) {
            let (mut lo, mut hi) = (fa.max(w0), fb.min(w1));
            if hi <= lo {
                continue;
            }
            for &(u, v) in &by_lo {
                if lo > u && lo < v {
                    lo = v;
                }
            }
            for &(u, v) in &by_hi {
                if hi > u && hi < v {
                    hi = u;
                }
            }
            if hi > lo {
                best = best.max(hi - lo);
            }
        }
        best
    }

    /// The longest crossover (m) between `slots` of a piece that may end at node `n`, `c` the piece's end there, clear of
    /// what `plan_manual_crossover` refuses by and short of the part's own end. `xo_room` can't answer: it keeps split
    /// room clear at `n`. Zero at a station and where the double doesn't carry on past `n`.
    pub(in crate::track) fn join_room(&self, n: u32, c: u32, slots: [usize; 2]) -> f64 {
        let (e, low) = (c >> 1, c & 1 == 0);
        if !self.edge_ok(e) || self.is_crossover_host(e) || self.platform_len(n) > 0
            || (self.host_at(n, e).is_none() && self.corridor_step(e, c & 1).is_none())
        {
            return 0.0;
        }
        let at = self.port_s(n, c);
        // chainages as distances from `n` along the piece
        let ahead = |s: f64| if low { s - at } else { at - s };
        let span = |(a, b): (f64, f64)| if low { (ahead(a), ahead(b)) } else { (ahead(b), ahead(a)) };
        let mut room = ahead(if low { self.edge_len[e as usize] } else { 0.0 }) - SPLIT_ROOM;
        // what lies behind `n` doesn't count
        let mut keep_to = |limit: f64, end: f64| {
            if end > 0.0 {
                room = room.min(limit);
            }
        };
        for &(_, s, _) in self.cuts_of(e) {
            keep_to(ahead(s), ahead(s));
        }
        for b in self.edge_recs[e as usize].blueprint_nodes().iter().filter(|b| b.node != n) {
            let d = ahead(b.chainage());
            keep_to(d - SPLIT_ROOM, d);
        }
        let ramps = self.ramp_spans(e).into_iter().map(|(a, b)| (a - 2.0, b + 2.0));
        for (a, b) in self.busy_spans(e, Some(slots), Fit::Normal, false).into_iter().chain(ramps).map(span) {
            keep_to(a, b);
        }
        let mut others: Vec<_> = self.other_platform_split_spans(e, Some(slots)).into_iter().map(span).collect();
        others.sort_by(|x, y| y.1.total_cmp(&x.1));
        for (a, b) in others {
            if room > a && room < b {
                room = a;
            }
        }
        room.max(0.0)
    }

    /// Whether `window` of piece `e` has tight crossover room (`xo_room >= xo_least`, non-empty) for `slots`.
    /// Checks the window length before `xo_room` so short windows skip `platforms_on` and `ramp_spans`.
    pub(in crate::track) fn xo_fits(&self, e: u32, window: (f64, f64), slots: [usize; 2]) -> bool {
        if !self.edge_ok(e) || self.is_crossover_host(e) {
            return false;
        }
        let n = self.edge_recs[e as usize].n() as usize;
        if n < 2 || slots[0] == slots[1] || slots[0] >= n || slots[1] >= n {
            return false;
        }
        let len = self.edge_len[e as usize];
        let (w0, w1) = (window.0.max(0.0), window.1.min(len));
        if w1 <= w0 {
            return false;
        }
        let least = self.xo_least(e, slots);
        if w1 - w0 < least {
            return false;
        }
        let room = self.xo_room(e, (w0, w1), slots);
        room > 0.0 && room >= least
    }

    // Rejoining platform tracks can reach different distances onto the same piece.
    pub(in crate::track) fn platform_extent(&self, station: u32, edge: u32) -> Option<(f64, f64)> {
        self.platform_cover(station).into_iter().filter(|c| c.piece == edge)
            .map(|c| (c.from, c.to)).reduce(|(a, b), (x, y)| (a.min(x), b.max(y)))
    }

    /// Arrival-side `(start_s, fwd)` on `edge` for a train arriving at `station` in direction `dir_in`.
    pub(in crate::track) fn arrival_side(&self, station: u32, edge: u32, dir_in: u32) -> Option<(f64, bool)> {
        let len = self.edge_len[edge as usize];
        let reach = self.platform_reach(station);
        if self.anchor_of(station).is_some() {
            let (from, to) = self.platform_extent(station, edge)?;
            let arr_fwd = dir_in == 1;
            let arr_s = if arr_fwd { to } else { from };
            return Some((arr_s, arr_fwd));
        }
        let w = if self.edge_a[edge as usize] == station {
            0u32
        } else if self.edge_b[edge as usize] == station {
            1u32
        } else {
            return None;
        };
        let arr_fwd = w == 0;
        let arr_s = if arr_fwd { reach.min(len) } else { (len - reach).max(0.0) };
        Some((arr_s, arr_fwd))
    }

    /// Nearest anchor station (other than `skip`) on piece `e` ahead of `start_s` in direction `fwd`, returning the
    /// chainage bound (`mid - clear` if `fwd`, `mid + clear` if `!fwd`) where its platform clearance begins
    /// (`fit.plat_clear`).
    pub(in crate::track) fn anchor_obstacle(
        &self,
        e: u32,
        start_s: f64,
        fwd: bool,
        skip: u32,
        slots: Option<[usize; 2]>,
        fit: Fit,
        view: View,
    ) -> Option<f64> {
        let mut best: Option<f64> = None;
        for p in self.platforms_on(e, fit.own_plat_clear()) {
            if p.node == skip || (!view.planned_stations && !self.station_built(p.node)) {
                continue;
            }
            let Some(margin) = fit.plat_clear(p.hits_slots(self, e, slots)) else { continue };
            let clear = self.platform_reach(p.node) + margin;
            if fwd && p.mid + clear > start_s {
                let b = (p.mid - clear).max(start_s);
                best = Some(best.map_or(b, |x| x.min(b)));
            } else if !fwd && p.mid - clear < start_s {
                let b = (p.mid + clear).min(start_s);
                best = Some(best.map_or(b, |x| x.max(b)));
            }
        }
        best
    }

    /// Continuing track pair past node `m` from `(e, w, slots)`: straight on along `e` at a blueprint node, else `pair_on`.
    pub(in crate::track) fn next_pair_at(&self, m: u32, e: u32, w: u32, slots: [usize; 2]) -> Option<(u32, u32, [usize; 2])> {
        if self.host_at(m, e).is_some() {
            Some((e, 1 - w, slots))
        } else {
            pair_on(self, e, w, slots)
        }
    }

    /// Whether node `m` (reached at end `w` of piece `e`, real or blueprint) has an existing crossover single joining
    /// `slots[0]` and `slots[1]` of `e` across its host, returning `(single, host piece at its far node, that piece's
    /// far end, its slots there, is_facing)`. When `facing` is `None`, prefers trailing (`is_facing = false`).
    pub(in crate::track) fn crossover_at_node_info(
        &self,
        m: u32,
        e: u32,
        w: u32,
        slots: [usize; 2],
        facing: Option<bool>,
        view: View,
    ) -> Option<(u32, u32, u32, [usize; 2], bool)> {
        if !self.node_ok(m) || self.ports_at(m).n < 3 {
            return None;
        }
        let first = self.next_pair_at(m, e, w, slots)?;
        let ce = e << 1 | w;
        let mut facing_hit: Option<(u32, u32, u32, [usize; 2], bool)> = None;
        for &c in self.ports_at(m).ends() {
            let (s, sw) = (c >> 1, c & 1);
            if s == e || (view.built_only && !self.edge_built[s as usize]) {
                continue;
            }
            if self.crossover(s).is_none() {
                continue;
            }
            let m2 = self.end_node(s, 1 - sw);
            let (mut mid_e, mut mid_w, mut mid_slots) = first;
            let mut cur_n = m;
            let mut st = self.stretch_from(cur_n, mid_e << 1 | mid_w, 0, view);
            let mut hops = 1usize;
            while st.far != m2 && hops < WALK_LEGS {
                cur_n = st.far;
                let Some(next) = self.next_pair_at(cur_n, mid_e, 1 - mid_w, mid_slots) else { break };
                (mid_e, mid_w, mid_slots) = next;
                st = self.stretch_from(cur_n, mid_e << 1 | mid_w, 0, view);
                hops += 1;
            }
            let mid_other_w = 1 - mid_w;
            if st.far != m2 {
                continue;
            }
            let (far_0, far_1) = (
                self.linked_ends_at(m2, mid_e << 1 | mid_other_w, mid_slots[0]),
                self.linked_ends_at(m2, mid_e << 1 | mid_other_w, mid_slots[1]),
            );
            let at_m = self.linked_ends(s << 1 | sw, 0);
            let at_m2 = self.linked_ends(s << 1 | (1 - sw), 0);
            let has_01 = at_m.contains(&(ce, slots[0])) && at_m2.iter().any(|x| far_1.contains(x));
            let has_10 = at_m.contains(&(ce, slots[1])) && at_m2.iter().any(|x| far_0.contains(x));
            match facing {
                Some(false) if has_01 => return Some((s, mid_e, mid_other_w, mid_slots, false)),
                Some(true) if has_10 => return Some((s, mid_e, mid_other_w, mid_slots, true)),
                None if has_01 => return Some((s, mid_e, mid_other_w, mid_slots, false)),
                None if has_10 && facing_hit.is_none() => facing_hit = Some((s, mid_e, mid_other_w, mid_slots, true)),
                _ => {}
            }
        }
        facing_hit
    }

    /// Walk out depth-first from `(edge, start_s, fwd)` through the terminal throat (`THROAT_MAX_M`, at most
    /// `WALK_LEGS` stretches, no stretch twice, stopping at anchor obstacles, continuing straight through blueprint
    /// nodes, and at 3+ port real junctions taking only `pair_on`), taking every pair a plain joint offers (`any_steps`)
    /// that `line` runs at least one track of (or every pair where `line` is `None`). Returns the nearest branch result
    /// for which `hit` returns `Some`.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::track) fn throat_walk<T>(
        &self,
        station: u32,
        edge: u32,
        start_s: f64,
        fwd: bool,
        slots: [usize; 2],
        line: Option<[&[PathEntry]; 2]>,
        view: View,
        mut hit: impl FnMut(&[ThroatStep]) -> Option<T>,
    ) -> Option<T> {
        let mut branch = Vec::with_capacity(WALK_LEGS);
        let mut best: Option<(f64, T)> = None;
        self.throat_walk_dfs(station, edge, None, start_s, fwd, slots, 0.0, line, view, &mut branch, &mut hit, &mut best);
        best.map(|(_, v)| v)
    }

    #[allow(clippy::too_many_arguments)]
    fn throat_walk_dfs<T>(
        &self,
        station: u32,
        edge: u32,
        start_node: Option<u32>,
        start_s: f64,
        fwd: bool,
        slots: [usize; 2],
        dist: f64,
        line: Option<[&[PathEntry]; 2]>,
        view: View,
        branch: &mut Vec<ThroatStep>,
        hit: &mut impl FnMut(&[ThroatStep]) -> Option<T>,
        best: &mut Option<(f64, T)>,
    ) {
        let Some(key) = self.edge_recs.get(edge as usize).and_then(|r| r.recs().get(slots[0])).map(|r| r.key) else {
            return;
        };
        let st = match start_node {
            Some(n) => self.stretch_from(n, edge << 1 | u32::from(!fwd), key, view),
            None => self.stretch(edge, start_s, 0, fwd, key, view),
        };
        let far_s = if fwd { st.step.hi } else { st.step.lo };
        if self.anchor_obstacle(edge, start_s, fwd, station, Some(slots), Fit::Normal, view).is_some_and(|obs| {
            self.host_at(st.far, edge).is_none() || if fwd { obs < far_s - 1e-6 } else { obs > far_s + 1e-6 }
        }) {
            return;
        }
        let next_dist = dist + (if fwd { far_s - start_s } else { start_s - far_s }).max(0.0);
        if next_dist > THROAT_MAX_M + 1e-6 {
            let is_host = self.is_crossover_host(edge)
                || start_node.is_some_and(|n| {
                    self.ports_at(n).ends().iter().any(|&c| {
                        let s = c >> 1;
                        s != edge && self.edge_tracks[s as usize] == 1 && self.end_node(s, 1 - (c & 1)) == st.far && self.crossover(s).is_some()
                    })
                });
            if !is_host {
                return;
            }
        }
        if best.as_ref().is_some_and(|(d, _)| next_dist >= *d - 1e-6) {
            return;
        }
        if st.entries.is_empty()
            || branch.len() + st.entries.len() > WALK_LEGS
            || st.entries.iter().any(|&pe| branch.iter().any(|s| path_edge(s.entry) == edge && part_field(s.entry) == part_field(pe)))
        {
            return;
        }
        let prev_len = branch.len();
        for (i, &pe) in st.entries.iter().enumerate() {
            let far_node = if i + 1 == st.entries.len() { st.far } else { self.path_nodes(pe).1 };
            branch.push(ThroatStep { entry: pe, far_node, slots });
        }
        if let Some(val) = hit(branch) {
            *best = Some((next_dist, val));
            branch.truncate(prev_len);
            return;
        }
        if branch.len() < WALK_LEGS {
            let w = fwd as u32;
            if self.host_at(st.far, edge).is_some() {
                self.throat_walk_dfs(station, edge, Some(st.far), far_s, fwd, slots, next_dist, line, view, branch, hit, best);
            } else {
                let next: Vec<(u32, u32, [usize; 2])> = if let Some(pair) = pair_on(self, edge, w, slots) {
                    vec![pair]
                } else if self.port_count(st.far) < 3 {
                    let mut steps = any_steps(self, edge, w, slots);
                    if let Some(paths) = line {
                        steps.retain(|&(oe, _, nslots)| {
                            let recs = self.edge_recs[oe as usize].recs();
                            let keys = [recs[nslots[0]].key, recs[nslots[1]].key];
                            paths.iter().any(|path| path.iter().any(|&p| path_edge(p) == oe && keys.contains(&path_key(p))))
                        });
                    }
                    steps
                } else {
                    vec![]
                };
                for (oe, ow, nslots) in next {
                    let nfwd = ow == 0;
                    let nstart_s = if nfwd { 0.0 } else { self.edge_len[oe as usize] };
                    self.throat_walk_dfs(station, oe, Some(st.far), nstart_s, nfwd, nslots, next_dist, line, view, branch, hit, best);
                }
            }
        }
        branch.truncate(prev_len);
    }

    /// Walk out from `(edge, start_s, fwd)` through the terminal throat (`THROAT_MAX_M`) without crossing any station,
    /// returning `(single, mid_e, mid_other_w, mid_slots)` for the nearest existing crossover single between `slots[0]`
    /// and `slots[1]` matching `facing` (trailing, facing, or either), on `line`'s tracks where given.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::track) fn crossover_on_side_info(
        &self,
        station: u32,
        edge: u32,
        start_s: f64,
        fwd: bool,
        slots: [usize; 2],
        facing: Option<bool>,
        line: Option<[&[PathEntry]; 2]>,
        view: View,
    ) -> Option<(u32, u32, u32, [usize; 2])> {
        self.throat_walk(station, edge, start_s, fwd, slots, line, view, |branch| {
            let last = branch.last()?;
            let (single, mid_e, mid_other_w, mid_slots, _) =
                self.crossover_at_node_info(last.far_node, path_edge(last.entry), u32::from(path_dir(last.entry) == 0), last.slots, facing, view)?;
            Some((single, mid_e, mid_other_w, mid_slots))
        })
    }

    /// Whether existing crossover host `e` has room past its far switch `w` for `turn`'s shunt (always true for
    /// non-far turns).
    pub(in crate::track) fn host_room(&self, e: u32, w: u32, slots: [usize; 2], turn: Option<FarTurn<'_>>) -> bool {
        turn.is_none_or(|t| pair_on(self, e, w, slots).is_some_and(|(o, which, pair)| {
            let start = if which == 0 { 0.0 } else { self.edge_len[o as usize] };
            self.far_turn_run(o, start, 1 - which as usize, pair, t).is_some()
        }))
    }

    /// Chainage window and nearest anchor-station obstacle on `step.edge` ahead of `step.start_s` in `step.fwd`.
    pub(in crate::track) fn turn_step_window(&self, step: &WalkStep, station: u32, fit: Fit) -> ((f64, f64), Option<f64>) {
        let len = self.edge_len[step.edge as usize];
        let obs = self.anchor_obstacle(step.edge, step.start_s, step.fwd, station, Some(step.slots), fit, View::Planned);
        let window = if step.fwd { (step.start_s, obs.unwrap_or(len)) } else { (obs.unwrap_or(0.0), step.start_s) };
        (window, obs)
    }

    /// Upper bound for a parallel crossover on a 4+-track piece holding a blueprint crossover on a disjoint pair.
    fn bp_parallel_fits(&self, edge: u32, window: (f64, f64), slots: [usize; 2]) -> bool {
        let recs = &self.edge_recs[edge as usize];
        let bps = recs.blueprint_nodes();
        if recs.n() < 4 || bps.is_empty() {
            return false;
        }
        let least = self.xo_least(edge, slots);
        let keys = [recs.recs()[slots[0]].key, recs.recs()[slots[1]].key];
        for b in bps {
            for &port in self.node_ports[b.node as usize].ends() {
                let xo = port >> 1;
                if !self.edge_recs[xo as usize].is_crossover() {
                    continue;
                }
                if let Some(run) = self.crossover(xo) {
                    if run.chain.iter().any(|s| s.piece == edge && s.hi > window.0 && s.lo < window.1 && s.hi - s.lo >= least - 1e-6)
                        && !self.crossover_touches_keys(xo, edge, &keys)
                    {
                        return true;
                    }
                }
            }
        }
        false
    }

    fn turn_walk_fits(&self, station: u32, edge: u32, start_s: f64, fwd: bool, slots: [usize; 2], dist: f64, leg: usize, seen: &mut Vec<u32>) -> bool {
        let len = self.edge_len[edge as usize];
        if self.edge_tracks[edge as usize] < 2 || !(0.0..=len).contains(&start_s) {
            return false;
        }
        let host = self.is_crossover_host(edge);
        let step = WalkStep { edge, start_s, fwd, slots, dist, host };
        let (window, obs) = self.turn_step_window(&step, station, Fit::Tight);
        if !host {
            if self.xo_fits(edge, window, slots) || self.bp_parallel_fits(edge, window, slots) {
                return true;
            }
        } else if self.parallel_host_slot_free(edge, slots, Fit::Tight, None).is_some()
            && self.host_room(edge, fwd as u32, slots, None)
        {
            return true;
        }
        if obs.is_some() {
            return false;
        }
        let next_dist = dist + if fwd { len - start_s } else { start_s };
        if next_dist > THROAT_MAX_M + 1e-6 || leg + 1 >= WALK_LEGS {
            return false;
        }
        for (oe, ow, nslots) in any_steps(self, edge, fwd as u32, slots) {
            if seen.contains(&oe) {
                continue;
            }
            seen.push(oe);
            let nfwd = ow == 0;
            let nstart_s = if nfwd { 0.0 } else { self.edge_len[oe as usize] };
            let ok = self.turn_walk_fits(station, oe, nstart_s, nfwd, nslots, next_dist, leg + 1, seen);
            seen.pop();
            if ok {
                return true;
            }
        }
        false
    }

    /// Placer-shared upper bound on whether `lay_turn` can place a non-far turnback crossover for a train arriving at
    /// `station` on piece `e` in `dir_in`, switching between `slots[0]` and `slots[1]`.
    pub(in crate::track) fn turn_room(&self, station: u32, e: u32, dir_in: u32, slots: [usize; 2]) -> TurnRoom {
        let Some((start_s, fwd)) = self.arrival_side(station, e, dir_in) else {
            return TurnRoom::default();
        };
        let mate_for = |f: bool| {
            self.throat_walk(station, e, start_s, fwd, slots, None, View::Planned, |branch| {
                let last = branch.last()?;
                let (x, mid_e, w, pair, _) = self.crossover_at_node_info(
                    last.far_node,
                    path_edge(last.entry),
                    u32::from(path_dir(last.entry) == 0),
                    last.slots,
                    Some(f),
                    View::Planned,
                )?;
                (self.crossover(x).is_some_and(|r| r.chain.len() == 1 && r.chain[0].piece == mid_e)
                    && self.host_room(mid_e, w, pair, None))
                    .then_some(())
            })
            .is_some()
        };
        let mate = [mate_for(false), mate_for(true)];
        let mut seen = vec![e];
        let walk = self.turn_walk_fits(station, e, start_s, fwd, slots, 0.0, 0, &mut seen);
        let mut last: Option<WalkStep> = None;
        self.walk_turnback_side::<()>(e, start_s, fwd, slots, Walk::Throat, |st| {
            if self.anchor_obstacle(st.edge, st.start_s, st.fwd, station, Some(st.slots), Fit::Tight, View::Planned).is_some() {
                last = None;
                WalkAction::Stop
            } else {
                last = Some(st);
                WalkAction::Continue
            }
        });
        let split = last.is_some_and(|st| {
            let walked = st.dist + if st.fwd { self.edge_len[st.edge as usize] - st.start_s } else { st.start_s };
            THROAT_MAX_M - walked > 0.0 && split_pair(self, st.edge, st.fwd as u32, st.slots).is_some()
        });
        TurnRoom { walk, mate, split }
    }
}

//! Placer-shared crossover room checks (`Network::xo_room`, `Network::xo_least`, `Network::turn_room`) and the
//! platform/span/throat queries both the proposer (`net/propose.rs`) and placer (`wasm/crossovers.rs`, `wasm/turns.rs`)
//! call.

use super::*;
use crate::track::pair_walk::placement::{any_steps, pair_on, split_pairs, Walk};
use crate::track::shunt::{FarTurn, WalkAction, WalkStep, XoStretch, WALK_LEGS};
use crate::track::throat::{Fit, SNAP_SLACK_M, THROAT_MAX_M};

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

/// How far (m) a split point's projected chainage may stray from where it was asked for and still count as not snapped.
/// Projecting a point back onto a curved piece's fitted arcs is only good to about 0.2 mm; `split_plan`'s snaps move it
/// metres.
const PROJECT_EPS: f64 = 1e-3;

/// A free spot for a turnback crossover on piece `edge` between `slots[0]` (arriving) and `slots[1]` (leaving).
#[derive(Clone, Debug)]
pub(in crate::track) struct TurnbackSpot {
    pub edge: u32,
    /// Chainage `[lo, hi]` with `lo < hi`.
    pub span: [f64; 2],
    /// Slots on `edge` (in `edge`'s a->b frame): `[slot_in, slot_out]`.
    pub slots: [usize; 2],
    /// True when the turning stop lies past `span[1]` (toward `b`), false when before `span[0]` (toward `a`).
    pub toward_hi: bool,
    /// T-5181: the crossover stretch it shares, for a parallel crossover on a disjoint track pair of 4+ tracks.
    pub alongside: Option<XoStretch>,
    pub fit: Fit,
}

/// Curvature-proof sliding search over span `(a, b)`: try `extra` anchors and 10 m steps nearest first, stepping
/// length down from `want` to `least` at each anchor until `check` accepts.
pub(in crate::track) fn slide_spot<T>(
    (a, b): (f64, f64),
    near_hi: bool,
    near_limit: Option<f64>,
    min_margin: f64,
    extra: &[f64],
    mut lengths: impl FnMut(f64) -> Option<(f64, f64)>,
    mut check: impl FnMut(f64, f64, f64) -> Option<T>,
) -> Option<T> {
    let mut anchors: Vec<f64> = vec![if near_hi { b } else { a }];
    anchors.extend(extra.iter().copied().filter(|&x| x >= a && x <= b));
    let step = 10.0;
    let mut cur = if near_hi { b - step } else { a + step };
    while (near_hi && cur >= a + min_margin) || (!near_hi && cur <= b - min_margin) {
        anchors.push(cur);
        cur = if near_hi { cur - step } else { cur + step };
    }
    anchors.sort_by(|x, y| if near_hi { y.total_cmp(x) } else { x.total_cmp(y) });
    anchors.dedup_by(|x, y| (*x - *y).abs() < 0.5);
    for anchor in anchors {
        if near_limit.is_some_and(|lim| if near_hi { anchor < lim - 1e-6 } else { anchor > lim + 1e-6 }) {
            continue;
        }
        let Some((least, want)) = lengths(anchor) else { continue };
        let avail = if near_hi { anchor - a } else { b - anchor };
        if avail < least - 1e-6 {
            continue;
        }
        // Projection can shave a few µm off a split, so the shortest try keeps a small margin over `least`.
        let floor = if avail >= least + 0.35 { least + 0.25 } else { least };
        let mut try_len = avail.min(want).max(floor);
        loop {
            let (tlo, thi) = if near_hi { (anchor - try_len, anchor) } else { (anchor, anchor + try_len) };
            if let Some(hit) = check(tlo, thi, least) {
                return Some(hit);
            }
            if try_len <= floor + 1e-6 {
                break;
            }
            try_len = (try_len - ((try_len - floor) / 2.0).clamp(2.0, 20.0)).max(floor);
        }
    }
    None
}

/// A free spot for a turnback crossover between two split singles: `(edge, split_s, outward_fwd)` on arrival single
/// `a` (outer half linked) and departure single `b` (inner half linked).
#[derive(Clone, Copy, Debug)]
pub(in crate::track) struct SplitSpot {
    pub a: (u32, f64, bool),
    pub b: (u32, f64, bool),
}

struct SingleSeg {
    edge: u32,
    fwd: bool,
    dist0: f64,
    len: f64,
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
        let base_d = r1.own.gap(r0.own).abs();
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

    /// Whether crossover stretch `st` has room past its far switch `w` for `turn`'s shunt (always true for non-far turns).
    pub(in crate::track) fn host_room(&self, st: &XoStretch, w: u32, slots: [usize; 2], turn: Option<FarTurn<'_>>) -> bool {
        turn.is_none_or(|t| self.stretch_far_run(st, w, slots, t).is_some())
    }

    /// The track a train reverses on past far switch `w` of crossover stretch `st`, as (its piece, its end at the
    /// switch, `slots` there), and how far in it reverses (`far_turn_run`).
    pub(in crate::track) fn stretch_far_run(
        &self, st: &XoStretch, w: u32, slots: [usize; 2], turn: FarTurn<'_>,
    ) -> Option<((u32, u32, [usize; 2]), f64)> {
        let n = st.nodes[w as usize];
        let next @ (o, which, pair) = self.next_pair_at(n, st.edge, w, slots)?;
        Some((next, self.far_turn_run(o, self.port_s(n, o << 1 | which), 1 - which as usize, pair, turn)?))
    }

    /// Chainage window and nearest anchor-station obstacle on `step.edge` ahead of `step.start_s` in `step.fwd`.
    pub(in crate::track) fn turn_step_window(&self, step: &WalkStep, station: u32, fit: Fit) -> ((f64, f64), Option<f64>) {
        let len = self.edge_len[step.edge as usize];
        let obs = self.anchor_obstacle(step.edge, step.start_s, step.fwd, station, Some(step.slots), fit, View::Planned);
        let window = if step.fwd { (step.start_s, obs.unwrap_or(len)) } else { (obs.unwrap_or(0.0), step.start_s) };
        (window, obs)
    }

    fn turn_walk_fits(&self, station: u32, edge: u32, start_s: f64, fwd: bool, slots: [usize; 2], dist: f64, leg: usize, seen: &mut Vec<u32>) -> bool {
        let len = self.edge_len[edge as usize];
        if self.edge_tracks[edge as usize] < 2 || !(0.0..=len).contains(&start_s) {
            return false;
        }
        let host = self.is_crossover_host(edge);
        let step = WalkStep { edge, start_s, fwd, slots, dist, host };
        let (window, obs) = self.turn_step_window(&step, station, Fit::Tight);
        if (!host && self.xo_fits(edge, window, slots)) || self.stretch_spot(&step, window, Fit::Tight, None, None).is_some() {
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
                let (x, mid_e, ..) = self.crossover_at_node_info(
                    last.far_node,
                    path_edge(last.entry),
                    u32::from(path_dir(last.entry) == 0),
                    last.slots,
                    Some(f),
                    View::Planned,
                )?;
                self.crossover_stretch(x).is_some_and(|st| st.edge == mid_e).then_some(())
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
            THROAT_MAX_M - walked > 0.0 && !split_pairs(self, st.edge, st.fwd as u32, st.slots, None).is_empty()
        });
        TurnRoom { walk, mate, split }
    }

    /// Validate one split point `s` on piece `e`: `SPLIT_ROOM` from both ends, post-snap chainage within
    /// `PROJECT_EPS` of `SPLIT_ROOM`, not on a ramp, and not inside another track's platform. Returns post-snap chainage.
    pub(in crate::track) fn split_point_ok(&self, e: u32, s: f64, slots: Option<[usize; 2]>) -> Result<f64, Issue> {
        let refuse = Issue::SplitPoint { edge: e };
        if !self.edge_ok(e) {
            return Err(refuse);
        }
        let len = self.edge_len[e as usize];
        if s < SPLIT_ROOM || s > len - SPLIT_ROOM {
            return Err(refuse);
        }
        let (nd, _, _) = self.split_plan(e, s)?;
        let at = self.project(e, nd.x, nd.y).0;
        if at < SPLIT_ROOM - PROJECT_EPS || at > len - SPLIT_ROOM + PROJECT_EPS {
            return Err(refuse);
        }
        let (p_lo, p_hi) = (s.min(at), s.max(at));
        if self.ramp_spans(e).into_iter().any(|(a, b)| a - 2.0 < p_hi && p_lo < b + 2.0) {
            return Err(refuse);
        }
        if self.split_blocked_by_other_platform(e, s, slots) || self.split_blocked_by_other_platform(e, at, slots) {
            return Err(Issue::NoRoomForCrossover { edge: e });
        }
        Ok(at)
    }

    fn single_chain(&self, start_e: u32, start_w: u32, max_dist: f64, station: u32, fit: Fit) -> Vec<SingleSeg> {
        let mut out = vec![];
        let (mut cur_e, mut cur_w, mut dist) = (start_e, start_w, 0.0);
        let mut seen = vec![start_e];
        for _ in 0..WALK_LEGS {
            if !self.edge_ok(cur_e) || self.edge_tracks[cur_e as usize] != 1 {
                break;
            }
            let len = self.edge_len[cur_e as usize];
            let fwd = cur_w == 0;
            out.push(SingleSeg { edge: cur_e, fwd, dist0: dist, len });
            let start_s = if fwd { 0.0 } else { len };
            if self.anchor_obstacle(cur_e, start_s, fwd, station, Some([0, 0]), fit, View::Planned).is_some() {
                break;
            }
            dist += len;
            if dist >= max_dist {
                break;
            }
            let far_n = self.end_node(cur_e, fwd as u32);
            let Some((ne, nw)) = self.plain_joint_other(far_n, cur_e) else { break };
            if seen.contains(&ne) || self.edge_tracks[ne as usize] != 1 {
                break;
            }
            seen.push(ne);
            cur_e = ne;
            cur_w = nw;
        }
        out
    }

    /// T-3974 / T-4798 / T-5208: validate chainages `clicks` on piece `e` for a crossover between `slots[0]` and
    /// `slots[1]`, as tight as `fit` allows.
    pub(in crate::track) fn crossover_span(&self, e: u32, clicks: [f64; 2], slots: [usize; 2], fit: Fit) -> Result<[f64; 2], Issue> {
        let (refuse, no_room) = (Issue::SplitPoint { edge: e }, Issue::NoRoomForCrossover { edge: e });
        if !self.edge_ok(e) {
            return Err(refuse);
        }
        let n = self.edge_recs[e as usize].n() as usize;
        if n < 2 || slots[0] == slots[1] || slots[0] >= n || slots[1] >= n {
            return Err(no_room);
        }
        let recs = self.edge_recs[e as usize].recs();
        let d = self.track_off_at(e, recs[slots[1]].key, clicks[1]).gap(self.track_off_at(e, recs[slots[0]].key, clicks[0])).abs();
        let least = fit.least_len(d, self.edge_kind[e as usize].spec().min_radius);
        let (lo, hi) = (clicks[0].min(clicks[1]), clicks[0].max(clicks[1]));
        let (lo_at, hi_at) = (self.split_point_ok(e, lo, Some(slots))?, self.split_point_ok(e, hi, Some(slots))?);
        let (span_lo, span_hi) = (lo.min(lo_at), hi.max(hi_at));
        if self.ramp_spans(e).into_iter().any(|(a, b)| a - 2.0 < span_hi && span_lo < b + 2.0) {
            return Err(refuse);
        }
        if self.busy_spans(e, Some(slots), fit, false).iter().any(|&(a, b)| (a < hi && lo < b) || (a < hi_at && lo_at < b)) {
            return Err(no_room);
        }
        if (hi_at - lo_at) < least - 1e-6 {
            return Err(no_room);
        }
        Ok(clicks)
    }

    /// T-4798 / T-3975 / T-5049: find the nearest free spot on piece `e` inside `window = (w0, w1)` for a `fit` crossover
    /// between `slots[0]` and `slots[1]`, taking the highest speed that fits up to `AUTO_XO_V` or `e`'s own if lower (down
    /// to `fit.least_len`), or a length of `want_cap` m where crossovers share a gap.
    /// Curvature-proof: validates post-snap chainages and slides past arc-end snap zones / steps length down when needed.
    pub(in crate::track) fn spot_on_piece(
        &self,
        e: u32,
        window: (f64, f64),
        slots: [usize; 2],
        near_hi: bool,
        near_limit: Option<f64>,
        want_cap: Option<f64>,
        turn: Option<FarTurn<'_>>,
        fit: Fit,
    ) -> Option<[f64; 2]> {
        if !self.edge_ok(e) || self.is_crossover_host(e) {
            return None;
        }
        let n = self.edge_recs[e as usize].n() as usize;
        if n < 2 || slots[0] == slots[1] || slots[0] >= n || slots[1] >= n {
            return None;
        }
        let recs = &self.edge_recs[e as usize];
        let (k0, k1) = (recs.recs()[slots[0]].key, recs.recs()[slots[1]].key);
        let (r0, r1) = (self.rail(e, k0), self.rail(e, k1));
        let base_d = r1.own.gap(r0.own).abs();
        let v_cap = self.v_cap(e);
        let r_min = self.edge_kind[e as usize].spec().min_radius;
        let lengths = |gap| {
            let full = geom::s_len(gap, AUTO_XO_V.min(v_cap));
            let least = fit.least_len(gap, r_min);
            (least, want_cap.map_or(full, |c| c.clamp(least, full)))
        };
        let (least, want) = lengths(base_d);
        // (a cheap gate: `xo_room` answers for a tight fit only)
        if fit == Fit::Tight && self.xo_room(e, window, slots) < least {
            return None;
        }
        let want_in = |a: f64, b: f64| -> f64 {
            if r0.plain && r1.plain {
                return want;
            }
            let s0 = (b - a).min(want);
            let (lo0, hi0) = if near_hi { (b - s0, b) } else { (a, a + s0) };
            let d_true = r1.off_at(hi0).gap(r0.off_at(lo0)).abs().max(base_d);
            lengths(d_true).1
        };
        let len = self.edge_len[e as usize];
        let (w0, w1) = (window.0.max(0.0), window.1.min(len));
        if w1 - w0 < least {
            return None;
        }
        let mut free = self.free_spans(e, slots, fit);
        if near_hi {
            free.reverse();
        }
        let valid_in = |lo: f64, hi: f64, a: f64, b: f64| -> bool {
            if lo < a - 1e-6 || hi > b + 1e-6 || hi - lo < least - 1e-6 {
                return false;
            }
            let (Ok((nd0, _, _)), Ok((nd1, _, _))) = (self.split_plan(e, lo), self.split_plan(e, hi)) else {
                return false;
            };
            let (lo_at, hi_at) = (self.project(e, nd0.x, nd0.y).0, self.project(e, nd1.x, nd1.y).0);
            if lo_at < a - PROJECT_EPS || hi_at > b + PROJECT_EPS || hi_at - lo_at < least - PROJECT_EPS {
                return false;
            }
            if near_limit.is_some_and(|lim| if near_hi { hi_at < lim - PROJECT_EPS } else { lo_at > lim + PROJECT_EPS }) {
                return false;
            }
            let far = if near_hi { lo_at } else { hi_at };
            turn.is_none_or(|t| self.far_turn_run(e, far, (!near_hi) as usize, slots, t).is_some())
                && self.crossover_span(e, [lo, hi], slots, fit).is_ok()
        };
        let mut fit_pieces: Option<Vec<(f64, f64)>> = None;
        for (fa, fb) in free {
            let (a, b) = (fa.max(w0), fb.min(w1));
            // (a crossover found further on than `near_limit` is refused, by up to a projection's error at each side)
            let past = near_limit.is_some_and(|lim| if near_hi { b < lim - 2.0 * PROJECT_EPS } else { a > lim + 2.0 * PROJECT_EPS });
            if b - a < least || past {
                continue;
            }
            // A span flush with `len - SPLIT_ROOM` projects a hair past it, so keep clear of the exact edges.
            let (a, b) = if b - a > least + 0.1 { (a + 0.05, b - 0.05) } else { (a, b) };
            let span_want = want_in(a, b);
            let s_len = (b - a).min(span_want);
            let (lo, hi) = if near_hi { (b - s_len, b) } else { (a, a + s_len) };
            if valid_in(lo, hi, a, b) {
                return Some([lo, hi]);
            }
            // If `split_plan`'s 2 m boundary snap trimmed the length just under `least`, widen the far end if room allows.
            let (lo2, hi2) = if near_hi { ((lo - SNAP_SLACK_M).max(a), hi) } else { (lo, (hi + SNAP_SLACK_M).min(b)) };
            if valid_in(lo2, hi2, a, b) {
                return Some([lo2, hi2]);
            }
            // T-5049: curvature-proof sliding search — jump past arc-end snap zones and step s_len down from want to least.
            let pcs = fit_pieces.get_or_insert_with(|| {
                let f = self.fit_shape(&self.edge_vertices(e));
                f.pieces.iter().map(|p| (p.s0, p.s0 + p.len)).collect()
            });
            let mut extra: Vec<f64> = pcs.iter().flat_map(|&(ps0, ps1)| [ps0, ps1]).collect();
            if fit.plat_clear(false).is_none() {
                let margin = fit.own_plat_clear();
                for p in self.platforms_on(e, margin) {
                    if !p.hits_slots(self, e, Some(slots)) {
                        let c = self.platform_reach(p.node) + margin;
                        extra.extend([p.mid - c, p.mid + c]);
                    }
                }
            }
            if let Some(hit) = slide_spot(
                (a, b),
                near_hi,
                near_limit,
                least,
                &extra,
                |_| Some((least, span_want)),
                |tlo, thi, _| valid_in(tlo, thi, a, b).then_some([tlo, thi]),
            ) {
                return Some(hit);
            }
        }
        None
    }

    /// T-6889: where a double ends within `THROAT_MAX_M` and splits into two singles (`trip`'s, at a fork: `split_pairs`),
    /// find the nearest free spot between them for an arrival-side turnback crossover.
    pub(in crate::track) fn spot_past_split(
        &self,
        station: u32,
        edge: u32,
        start_s: f64,
        fwd: bool,
        slots: [usize; 2],
        trip: Option<&[PathEntry]>,
        fit: Fit,
    ) -> Option<SplitSpot> {
        let mut last: Option<WalkStep> = None;
        self.walk_turnback_side::<()>(edge, start_s, fwd, slots, Walk::Throat, |st| {
            let obs = self.anchor_obstacle(st.edge, st.start_s, st.fwd, station, Some(st.slots), fit, View::Planned);
            if obs.is_some() {
                last = None;
                WalkAction::Stop
            } else {
                last = Some(st);
                WalkAction::Continue
            }
        });
        let st = last?;
        let walked = st.dist + if st.fwd { self.edge_len[st.edge as usize] - st.start_s } else { st.start_s };
        let remain = THROAT_MAX_M - walked;
        if remain <= 0.0 {
            return None;
        }
        split_pairs(self, st.edge, st.fwd as u32, st.slots, trip).into_iter().find_map(|[a, b]| self.spot_between(station, a, b, remain, fit))
    }

    /// The nearest free spot for a crossover from single `a` to single `b`, each a (piece, end the walk enters by), at most
    /// `remain` m past there.
    fn spot_between(&self, station: u32, a: (u32, u32), b: (u32, u32), remain: f64, fit: Fit) -> Option<SplitSpot> {
        let chain_a = self.single_chain(a.0, a.1, remain, station, fit);
        let chain_b = self.single_chain(b.0, b.1, remain, station, fit);
        if chain_a.is_empty() || chain_b.is_empty() {
            return None;
        }
        let busy_b: Vec<Vec<(f64, f64)>> = chain_b.iter().map(|seg| self.busy_spans(seg.edge, Some([0, 0]), fit, true)).collect();
        for seg_a in &chain_a {
            let max_u = (remain - seg_a.dist0).min(seg_a.len);
            if max_u <= 0.0 {
                continue;
            }
            let (w0, w1) = if seg_a.fwd { (0.0, max_u) } else { (seg_a.len - max_u, seg_a.len) };
            let near_hi = !seg_a.fwd;
            let mut free = self.free_spans(seg_a.edge, [0, 0], fit);
            if near_hi {
                free.reverse();
            }
            let pcs: Vec<f64> = self.fit_shape(&self.edge_vertices(seg_a.edge)).pieces.iter().flat_map(|p| [p.s0, p.s0 + p.len]).collect();
            let a_key = self.edge_recs[seg_a.edge as usize].recs()[0].key;
            let a_fam = self.edge_kind[seg_a.edge as usize].spec().family;
            let a_v = self.v_cap(seg_a.edge);
            let a_rmin = self.edge_kind[seg_a.edge as usize].spec().min_radius;
            for (fa, fb) in free {
                let (a, b) = (fa.max(w0), fb.min(w1));
                if b - a <= 1e-6 {
                    continue;
                }
                let (a, b) = if b - a > 0.2 { (a + 0.05, b - 0.05) } else { (a, b) };
                let proj = std::cell::Cell::new(None::<(usize, f64)>);
                let hit = slide_spot(
                    (a, b),
                    near_hi,
                    None,
                    0.0,
                    &pcs,
                    |anchor| {
                        let (ax, ay, _) = self.track_pos_at(seg_a.edge, a_key, anchor);
                        let best = chain_b
                            .iter()
                            .enumerate()
                            .filter(|(_, sb)| self.edge_kind[sb.edge as usize].spec().family == a_fam)
                            .filter_map(|(bi, sb)| {
                                let (s_b, _) = self.project(sb.edge, ax, ay);
                                let b_key = self.edge_recs[sb.edge as usize].recs()[0].key;
                                let (bx, by, _) = self.track_pos_at(sb.edge, b_key, s_b);
                                let d_b = (ax - bx).hypot(ay - by) / self.k_at(ay);
                                let u_b = if sb.fwd { s_b } else { sb.len - s_b };
                                (sb.dist0 + u_b <= remain + 1e-6 && d_b > 0.5).then_some((bi, s_b, d_b))
                            })
                            .min_by(|x, y| x.2.total_cmp(&y.2))?;
                        proj.set(Some((best.0, best.1)));
                        let sb = &chain_b[best.0];
                        let v_cap = a_v.min(self.v_cap(sb.edge));
                        let r_min = a_rmin.max(self.edge_kind[sb.edge as usize].spec().min_radius);
                        let want = geom::s_len(best.2, AUTO_XO_V.min(v_cap));
                        let least = fit.least_len(best.2, r_min);
                        // (`s_cap` can hold a single joining two doubles under `S_LEAST_V`; a tight fit's least is its radius)
                        Some((if fit == Fit::Normal { least.min(want) } else { least }, want))
                    },
                    |tlo, thi, least| {
                        let (bi, s_b) = proj.get()?;
                        let sb = &chain_b[bi];
                        let (s_near, s_far) = if seg_a.fwd { (tlo, thi) } else { (thi, tlo) };
                        let a_at = self.split_point_ok(seg_a.edge, s_far, Some([0, 0])).ok()?;
                        if a_at < a - PROJECT_EPS || a_at > b + PROJECT_EPS || (a_at - s_near).abs() < least - PROJECT_EPS {
                            return None;
                        }
                        let b_at = self.split_point_ok(sb.edge, s_b, Some([0, 0])).ok()?;
                        if busy_b[bi].iter().any(|&(ba, bb)| (s_b > ba && s_b < bb) || (b_at > ba && b_at < bb)) {
                            return None;
                        }
                        let (Ok((nd_a, _, _)), Ok((nd_b, _, _))) = (self.split_plan(seg_a.edge, s_far), self.split_plan(sb.edge, s_b)) else {
                            return None;
                        };
                        if nd_a.level != nd_b.level {
                            return None;
                        }
                        Some(SplitSpot { a: (seg_a.edge, s_far, seg_a.fwd), b: (sb.edge, s_b, sb.fwd) })
                    },
                );
                if hit.is_some() {
                    return hit;
                }
            }
        }
        None
    }

    /// The nearest free spot one step of the walk out from `station` has for a `fit` crossover between its slots, else the
    /// crossover stretch another can lie along (`alongside`), and whether the walk ends there.
    fn spot_at_step(&self, st: &WalkStep, station: u32, want_cap: Option<f64>, turn: Option<FarTurn<'_>>, fit: Fit) -> (Option<TurnbackSpot>, bool) {
        let (window, obs) = self.turn_step_window(st, station, fit);
        let free = if st.host {
            None
        } else {
            let remain = (THROAT_MAX_M - st.dist).max(0.0);
            let near_limit = Some(if st.fwd { st.start_s + remain } else { st.start_s - remain });
            self.spot_on_piece(st.edge, window, st.slots, !st.fwd, near_limit, want_cap, turn, fit).map(|span| (span, None))
        };
        let spot = free
            .or_else(|| self.stretch_spot(st, window, fit, None, turn).map(|xs| (xs.span, Some(xs))))
            .map(|(span, alongside)| TurnbackSpot { edge: st.edge, span, slots: st.slots, toward_hi: !st.fwd, alongside, fit });
        (spot, obs.is_some())
    }

    /// Walk out from `(edge, start_s, fwd)` through the terminal throat (`THROAT_MAX_M`, so a train can turn on it by a
    /// stub turn) along `walk` to find the nearest free spot for a turnback crossover between `slots[0]` (arriving) and
    /// `slots[1]` (leaving).
    pub(in crate::track) fn spot_on_side(
        &self,
        station: u32,
        edge: u32,
        start_s: f64,
        fwd: bool,
        slots: [usize; 2],
        want_cap: Option<f64>,
        turn: Option<FarTurn<'_>>,
        fit: Fit,
        walk: Walk<'_>,
    ) -> Option<TurnbackSpot> {
        let mut parallel_cand: Option<TurnbackSpot> = None;
        let found = self.walk_turnback_side(edge, start_s, fwd, slots, walk, |st| {
            let (spot, ends) = self.spot_at_step(&st, station, want_cap, turn, fit);
            match spot {
                Some(free) if free.alongside.is_none() => return WalkAction::Take(free),
                beside => parallel_cand = parallel_cand.take().or(beside),
            }
            if ends { WalkAction::Stop } else { WalkAction::Continue }
        });
        found.or(parallel_cand)
    }

    /// Whether `lay_turn` can lay a turnback on the arrival side for `need` (the facing leg where `facing`), asked with the
    /// placer's own questions. The trip isn't known yet, so a spot on any way the walk could take counts. Only a tight fit
    /// is asked for: it goes wherever a normal one does.
    pub(in crate::track) fn turn_has_spot(&self, need: &TurnNeed, facing: bool) -> bool {
        let (station, Some((edge, start_s, fwd, slots))) = (need.station, self.arrival_start(need)) else { return false };
        // (asked inside the walk: a leg with no room across it must not hide one on another branch)
        let across_mate = self.throat_walk(station, edge, start_s, fwd, slots, None, View::Planned, |branch| {
            let last = branch.last()?;
            let (x, mid_e, w, pair, _) =
                self.crossover_at_node_info(last.far_node, path_edge(last.entry), u32::from(path_dir(last.entry) == 0), last.slots, Some(!facing), View::Planned)?;
            let st = self.crossover_stretch(x).filter(|st| st.edge == mid_e)?;
            self.parallel_host_slot_free(&st, pair, Fit::Tight, Some(facing == (w == 1))).then_some(())
        });
        across_mate.is_some()
            || self.spot_on_any_way(WalkStep { edge, start_s, fwd, slots, dist: 0.0, host: self.is_crossover_host(edge) }, station, &mut vec![edge])
            || (!facing && !need.is_terminal && self.spot_past_split(station, edge, start_s, fwd, slots, None, Fit::Tight).is_some())
    }

    /// Whether `spot_at_step` finds a tight spot at `st` or on any way on from it (`any_steps`); `seen` is the pieces walked.
    fn spot_on_any_way(&self, st: WalkStep, station: u32, seen: &mut Vec<u32>) -> bool {
        let len = self.edge_len[st.edge as usize];
        if self.edge_tracks[st.edge as usize] < 2 || !(0.0..=len).contains(&st.start_s) {
            return false;
        }
        let (spot, ends) = self.spot_at_step(&st, station, None, None, Fit::Tight);
        let dist = st.dist + if st.fwd { len - st.start_s } else { st.start_s };
        if spot.is_some() || ends || dist > THROAT_MAX_M + 1e-6 || seen.len() >= WALK_LEGS {
            return spot.is_some();
        }
        any_steps(self, st.edge, st.fwd as u32, st.slots).into_iter().any(|(edge, w, slots)| {
            if seen.contains(&edge) {
                return false;
            }
            seen.push(edge);
            let (fwd, host) = (w == 0, self.is_crossover_host(edge));
            let start_s = if fwd { 0.0 } else { self.edge_len[edge as usize] };
            let ok = self.spot_on_any_way(WalkStep { edge, start_s, fwd, slots, dist, host }, station, seen);
            seen.pop();
            ok
        })
    }
}

//! Placer-shared crossover room check (`Network::xo_room`, `Network::xo_least`) and the platform/span queries both
//! the proposer (`net/propose.rs`) and placer (`wasm/crossovers.rs`) call.

use super::*;
use crate::track::throat::{min_radius_s_len, AGGRESSIVE_PLAT_CLEAR};

/// Disjoint obstacle-free chainage intervals `(a, b)` in `[0, len]` outside `busy`.
pub(crate) fn free_between(len: f64, mut busy: Vec<(f64, f64)>) -> Vec<(f64, f64)> {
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
        if one != 0 {
            let slots = self.axis_platform_slots(station);
            return slots[(one - 1) as usize].is_some() && self.axis_slot(station, tid) == slots[(one - 1) as usize];
        }
        true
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

    /// T-5208: tight forbidden chainage spans on piece `e` for aggressive crossover fitting: only own-track platforms
    /// (+ `AGGRESSIVE_PLAT_CLEAR`), `SPLIT_ROOM` at non-station end nodes (when `with_split_ends`), and ramps.
    /// Flat crossings and other-track platform spans are allowed (split points still obey `split_blocked_by_other_platform`).
    pub(crate) fn busy_spans_aggressive(&self, e: u32, slots: Option<[usize; 2]>, with_split_ends: bool) -> Vec<(f64, f64)> {
        let len = self.edge_len[e as usize];
        let mut busy = vec![];
        for w in 0..2u32 {
            let m = self.end_node(e, w);
            let clear = if self.platform_len(m) > 0 {
                self.slots_hit_station(m, e, slots).then(|| self.platform_reach(m) + AGGRESSIVE_PLAT_CLEAR)
            } else if with_split_ends {
                Some(SPLIT_ROOM)
            } else {
                None
            };
            if let Some(c) = clear {
                busy.push(if w == 0 { (0.0, c) } else { (len - c, len) });
            }
        }
        for p in self.platforms_on(e, AGGRESSIVE_PLAT_CLEAR) {
            if p.hits_slots(self, e, slots) {
                let c = self.platform_reach(p.node) + AGGRESSIVE_PLAT_CLEAR;
                busy.push((p.mid - c, p.mid + c));
            }
        }
        if with_split_ends {
            for (a, b) in self.ramp_spans(e) {
                busy.push((a - 2.0, b + 2.0));
            }
        }
        busy
    }

    /// Shortest S-curve crossover length (m) the placer's aggressive pass allows between `slots` on piece `e`.
    pub(crate) fn xo_least(&self, e: u32, slots: [usize; 2]) -> f64 {
        let recs = &self.edge_recs[e as usize];
        let (k0, k1) = (recs.recs()[slots[0]].key, recs.recs()[slots[1]].key);
        let (r0, r1) = (self.rail(e, k0), self.rail(e, k1));
        let base_d = (r1.own - r0.own).abs();
        let r_min = self.edge_kind[e as usize].spec().min_radius;
        min_radius_s_len(base_d, r_min)
    }

    /// Longest stretch (m) inside `window` of piece `e` where the placer's aggressive pass may put a crossover between
    /// `slots`: inside one aggressive free span (`busy_spans_aggressive`, split ends included) with both ends at
    /// allowed split points (`split_blocked_by_other_platform`). Zero on a crossover host or invalid slot pair.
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
        let free = free_between(len, self.busy_spans_aggressive(e, Some(slots), true));
        let mut by_lo = self.other_platform_split_spans(e, Some(slots));
        let mut by_hi = by_lo.clone();
        by_lo.sort_by(|x, y| x.0.total_cmp(&y.0));
        by_hi.sort_by(|x, y| y.1.total_cmp(&x.1));
        let mut best: f64 = 0.0;
        for (fa, fb) in free {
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
}

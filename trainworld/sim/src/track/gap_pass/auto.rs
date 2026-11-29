//! T-4554 (T-4511 stage 12): auto-space. A line with the option on has its trains moved, in the gap pass's model before the
//! gap is cleared, to make the waits of everyone at the stops it shares as short as they go (notes/T-4511.md "Auto-space").
//! The score of a train's place is the sum of the squared gaps between departures (T-4514's wait is that over twice the day's
//! length) at each stop it leaves: at a stop it shares, the gaps of every line's departures together; at a stop it runs alone, its
//! own line's gaps, counted once for each such stop. A whole train moves by the same seconds at every stop, so the second part
//! is what keeps a line sharing two stops of twenty near its pattern: moving one of its trains uneven its own gaps at the
//! eighteen others.

use super::{Model, MIN_SHIFT_S};
use crate::track::moves::{Move, MoveKind};

/// Shifts are tried in steps of this many seconds.
const STEP_S: f64 = 15.0;
/// No train is moved further than this by auto-space, though its range may allow more.
const REACH_S: f64 = 360.0;
/// A gap longer than this (a night, a pause between periods) counts as this: no one waits for a train that is not running.
const GAP_CAP_S: f64 = 5400.0;
/// A better place has to win by this much (s squared) to be taken, so a tie leaves the train where it is.
const WIN: f64 = 1e-3;

fn sq(g: f64) -> f64 {
    let g = g.min(GAP_CAP_S);
    g * g
}

impl Model {
    /// Auto-space, then clear the gap from where it left each train; the pairs the gap could not clear.
    pub(super) fn settle(&mut self) -> Vec<(u32, u32)> {
        self.auto_space();
        self.solve()
    }

    /// The moves the model made, with the line each belongs to: where a train is further from home than a shift is,
    /// the gap moved it, otherwise auto-space did.
    pub(super) fn moves(&self) -> impl Iterator<Item = (u32, Move)> + '_ {
        self.trs.iter().filter(|t| !t.fixed && t.s.abs() >= MIN_SHIFT_S).map(|t| {
            let kind = if (t.s - t.home).abs() >= MIN_SHIFT_S { MoveKind::Gap } else { MoveKind::Auto };
            (t.line, Move { run: t.run, at: t.key, secs: t.s as f32, kind, row: t.row })
        })
    }

    /// Each auto line in id order has its trains moved in time order, twice over, each to the place in its range (within
    /// `REACH_S` of its pattern's) that scores best given the trains as they stand; the player's moved trains stay put and
    /// another auto line's are scored where they are. A pure function of the model, so every window agrees.
    fn auto_space(&mut self) {
        let mut order: Vec<u32> = (0..self.trs.len() as u32).filter(|&i| self.trs[i as usize].auto && !self.trs[i as usize].fixed).collect();
        if order.is_empty() {
            return;
        }
        order.sort_by(|&a, &b| {
            let (x, y) = (&self.trs[a as usize], &self.trs[b as usize]);
            x.line.cmp(&y.line).then(x.draw.total_cmp(&y.draw)).then(x.run.cmp(&y.run))
        });
        self.classes();
        let lines: Vec<u32> = order.iter().map(|&t| self.trs[t as usize].line).collect();
        for line in lines.iter().copied().collect::<std::collections::BTreeSet<u32>>() {
            for _ in 0..2 {
                for (&t, _) in order.iter().zip(&lines).filter(|x| *x.1 == line) {
                    self.space_one(t);
                }
            }
        }
        for tr in &mut self.trs {
            tr.home = tr.s;
        }
    }

    /// Hops whose departures are the same trains at the same distances from one another score alike, so a stretch of ten
    /// stops of the same lines is scored at one: `sig` names each hop's pattern.
    fn classes(&mut self) {
        self.sig = self
            .hops
            .iter()
            .map(|list| {
                let t0 = list.first().map_or(0.0, |x| x.0);
                list.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &(t, id)| {
                    let at = ((t - t0) * 1000.0).round() as i64 as u64;
                    ((h ^ id as u64).wrapping_mul(0x100_0000_01b3) ^ at).wrapping_mul(0x100_0000_01b3)
                })
            })
            .collect();
    }

    /// Put train `t` (and the trains moved with it) where it scores best.
    fn space_one(&mut self, t: u32) {
        let g = self.group(t);
        if g.iter().any(|&u| self.trs[u as usize].fixed) {
            return;
        }
        let Some((lo, hi)) = self.range(&g) else { return };
        let cur = self.trs[t as usize].s;
        let (lo, hi) = (lo.max(-REACH_S), hi.min(REACH_S));
        // the distinct hops the group leaves by pattern: one is scored, with the count of its kind
        let mut hops: Vec<u32> = g.iter().flat_map(|&u| self.trs[u as usize].stops.iter().map(|x| x.0)).collect();
        hops.sort_unstable();
        hops.dedup();
        let mut kinds: Vec<(u64, u32, f64)> = vec![];
        for h in hops {
            match kinds.iter_mut().find(|k| k.0 == self.sig[h as usize]) {
                Some(k) => k.2 += 1.0,
                None => kinds.push((self.sig[h as usize], h, 1.0)),
            }
        }
        // the stretch of each scored hop's list a shift within the range can change, with one departure beyond each side
        let mut windows: Vec<(u32, f64, f64, f64)> = vec![];
        for &(_, h, w) in &kinds {
            let (mut a, mut b) = (f64::INFINITY, f64::NEG_INFINITY);
            for &u in &g {
                let tr = &self.trs[u as usize];
                for x in tr.stops.iter().filter(|x| x.0 == h) {
                    (a, b) = (a.min(tr.draw + x.1), b.max(tr.draw + x.1));
                }
            }
            windows.push((h, a + lo - 1e-6, b + hi + 1e-6, w));
        }
        let own_cost = |m: &Model, u: u32, s: f64| -> f64 {
            let tr = &m.trs[u as usize];
            let at = |i: u32| m.trs[i as usize].draw + m.trs[i as usize].s;
            let mine = tr.draw + s;
            tr.alone * (tr.before.map_or(0.0, |b| sq(mine - at(b))) + tr.after.map_or(0.0, |a| sq(at(a) - mine)))
        };
        let mut cands: Vec<f64> = vec![cur];
        // a limit worked out as a whole number of steps may carry rounding noise either way: take its step
        let mut s = ((lo - 1e-4) / STEP_S).ceil() * STEP_S;
        while s <= hi + 1e-4 {
            if (s - cur).abs() > 1e-9 {
                cands.push(s);
            }
            s += STEP_S;
        }
        let costs: Vec<f64> = if g.len() == 1 {
            // one train: each scored hop's list without it, so a place costs the gaps it would split, found without moving it
            let tr = &self.trs[t as usize];
            let scored: Vec<(f64, f64, f64, Vec<f64>)> = windows
                .iter()
                .filter_map(|&(h, a, b, w)| {
                    let at = tr.draw + tr.stops.iter().find(|x| x.0 == h)?.1;
                    let list = &self.hops[h as usize];
                    let from = list.partition_point(|x| x.0 < a).saturating_sub(1);
                    let to = (list.partition_point(|x| x.0 <= b) + 1).min(list.len());
                    let others: Vec<f64> = list[from..to].iter().filter(|x| x.1 != t).map(|x| x.0).collect();
                    let base = others.windows(2).map(|p| sq(p[1] - p[0])).sum::<f64>();
                    Some((w, at, base, others))
                })
                .collect();
            cands
                .iter()
                .map(|&s| {
                    let mut c = own_cost(self, t, s);
                    for (w, at, base, others) in &scored {
                        let p = at + s;
                        let i = others.partition_point(|&x| x < p);
                        let (before, after) = (i.checked_sub(1).map(|j| others[j]), others.get(i).copied());
                        let mut v = *base;
                        if let (Some(x), Some(y)) = (before, after) {
                            v -= sq(y - x);
                        }
                        v += before.map_or(0.0, |x| sq(p - x)) + after.map_or(0.0, |y| sq(y - p));
                        c += w * v;
                    }
                    c
                })
                .collect()
        } else {
            // trains moved together: each place tried by moving them
            let mut v = vec![];
            for &s in &cands {
                self.shift(t, s);
                let mut c: f64 = g.iter().map(|&u| own_cost(self, u, self.trs[u as usize].s)).sum();
                for &(h, a, b, w) in &windows {
                    let list = &self.hops[h as usize];
                    let from = list.partition_point(|x| x.0 < a).saturating_sub(1);
                    let to = (list.partition_point(|x| x.0 <= b) + 1).min(list.len());
                    c += w * list[from..to].windows(2).map(|p| sq(p[1].0 - p[0].0)).sum::<f64>();
                }
                v.push(c);
            }
            v
        };
        let (mut best, mut best_cost) = (cur, costs[0]);
        for (&s, &c) in cands.iter().zip(&costs).skip(1) {
            if c < best_cost - WIN {
                (best, best_cost) = (s, c);
            }
        }
        self.shift(t, best);
    }
}

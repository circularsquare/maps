//! T-4554 (T-4511 stage 12): auto-space. A line with the option on has its trains moved, in the gap pass's model before the
//! gap is cleared, to make the waits of everyone at the stops it shares as short as they go (notes/T-4511.md "Auto-space").
//! The score of a train's place is the sum of the squared gaps between departures (T-4514's wait is that over twice the day's
//! length) at each stop it leaves: at a stop it shares, the gaps of every line's departures together; at a stop it runs alone, its
//! own line's gaps, counted once for each such stop. A whole train moves by the same seconds at every stop, so the second part
//! is what keeps a line sharing two stops of twenty near its pattern: moving one of its trains uneven its own gaps at the
//! eighteen others.

use super::{near, Model};
use crate::track::moves::{Move, MoveKind, MIN_MOVE_S};

/// Shifts are tried in steps of this many seconds.
const STEP_S: f64 = 15.0;
/// A gap longer than this (a night, a pause between periods) counts as this: no one waits for a train that is not running.
const GAP_CAP_S: f64 = 5400.0;
/// A better place has to win by this much (s squared) to be taken, so a tie leaves the train where it is.
const WIN: f64 = 1e-3;

fn sq(g: f64) -> f64 {
    let g = g.min(GAP_CAP_S);
    g * g
}

/// What leaving at `p` adds to the squared gaps between `others` (in time order), `i` being the first of them not before it.
fn split(others: &[f64], p: f64, i: usize) -> f64 {
    let (before, after) = (i.checked_sub(1).map(|j| others[j]), others.get(i).copied());
    let cut = match (before, after) {
        (Some(x), Some(y)) => sq(y - x),
        _ => 0.0,
    };
    before.map_or(0.0, |x| sq(p - x)) + after.map_or(0.0, |y| sq(y - p)) - cut
}

/// A hop a train scores (`Model::kinds_of`): the first of the hops of one kind (`Model::classes`) it leaves, the train and stop
/// that leave it (`at`: the train's index in its group times 1024 plus the stop's), when that one leaves it, the earliest and the
/// latest of the group there (unshifted), and how many hops of the kind it leaves.
#[derive(Clone, Copy)]
struct Kind {
    h: u32,
    at: u32,
    first: f64,
    a: f64,
    b: f64,
    w: f64,
}

/// Auto-space's work space: the hops each lone train scores, worked out once a pass, and buffers kept between placements.
#[derive(Default)]
pub(super) struct Scratch {
    kinds: Vec<Kind>,
    /// per train, its kinds in `kinds` (only a lone auto train's)
    of: Vec<(u32, u32)>,
    at: Vec<(u32, usize, f64)>,
    group: Vec<Kind>,
    others: Vec<f64>,
    cands: Vec<f64>,
    costs: Vec<f64>,
    terms: Vec<[f64; 3]>,
    stretch: Vec<f64>,
    mine: Vec<f64>,
}

impl Model {
    /// Auto-space, then clear the gap from where it left each train; the pairs the gap could not clear.
    pub(super) fn settle(&mut self) -> Vec<(u32, u32)> {
        #[cfg(test)]
        let t = std::time::Instant::now();
        self.auto_space();
        #[cfg(test)]
        let ta = t.elapsed().as_secs_f64() * 1e3;
        let left = self.solve();
        #[cfg(test)]
        super::parts_add(&[0.0, ta, t.elapsed().as_secs_f64() * 1e3 - ta]);
        left
    }

    /// The moves the model made, with the line each belongs to: where a train is further from home than a shift is,
    /// the gap moved it, otherwise auto-space did.
    pub(super) fn moves(&self) -> impl Iterator<Item = (u32, Move)> + '_ {
        self.trs.iter().filter(|t| !t.fixed && t.s.abs() >= MIN_MOVE_S).map(|t| {
            let (kind, other_line, other_at) = if (t.s - t.home).abs() >= MIN_MOVE_S {
                let (line, at) = t.cause.map_or((u32::MAX, 0.0), |(other, h)| {
                    let o = &self.trs[other as usize];
                    let dep = self.leaves(other, h).unwrap_or(o.draw + o.s);
                    (o.line, dep.rem_euclid(super::DAY) as f32)
                });
                (MoveKind::Gap, line, at)
            } else {
                (MoveKind::Auto, u32::MAX, 0.0)
            };
            (t.line, Move { run: t.run, at: t.key, secs: t.s as f32, kind, row: t.row, other_line, other_at })
        })
    }

    /// Each auto line in id order has its trains moved in time order, twice over, each to the place within its auto-space
    /// range (`Model::auto_range`: `Model::range` — its stands at the ends, its own line's order, its own local day, at most
    /// `SHIFT_MAX_S` — held at zero when any train in the group sits beside a gap of `GAP_CAP_S` or more) that scores best
    /// given the trains as they stand; the player's moved trains stay put and another auto line's are scored where they are.
    /// A pure function of the model, so every window agrees.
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
        // a lone train's hops and their kinds stay as they are through the pass: worked out once
        let mut scr = std::mem::take(&mut self.scr);
        scr.kinds.clear();
        scr.of = vec![(0, 0); self.trs.len()];
        for &t in &order {
            if self.trs[t as usize].partner.is_none() {
                let from = scr.kinds.len() as u32;
                let mut kinds = std::mem::take(&mut scr.kinds);
                self.kinds_of(&[t], &mut scr.at, &mut kinds);
                scr.kinds = kinds;
                scr.of[t as usize] = (from, scr.kinds.len() as u32);
            }
        }
        self.scr = scr;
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

    /// The hops the trains of `g` score, onto `out`: each hop they leave in hop order, and of the hops of one kind only the
    /// first, counted once for each.
    fn kinds_of(&self, g: &[u32], at: &mut Vec<(u32, usize, f64)>, out: &mut Vec<Kind>) {
        at.clear();
        for (n, &u) in g.iter().enumerate() {
            let tr = &self.trs[u as usize];
            at.extend(tr.stops.iter().enumerate().map(|(i, x)| (x.0, n * 1024 + i, tr.draw + x.1)));
        }
        at.sort_unstable_by(|x, y| x.0.cmp(&y.0).then(x.1.cmp(&y.1)));
        let start = out.len();
        let mut i = 0;
        while i < at.len() {
            let (h, first_at, first) = at[i];
            let (mut a, mut b) = (first, first);
            i += 1;
            while i < at.len() && at[i].0 == h {
                (a, b) = (a.min(at[i].2), b.max(at[i].2));
                i += 1;
            }
            let sig = self.sig[h as usize];
            match out[start..].iter_mut().find(|k| self.sig[k.h as usize] == sig) {
                Some(k) => k.w += 1.0,
                None => out.push(Kind { h, at: first_at as u32, first, a, b, w: 1.0 }),
            }
        }
    }

    /// Whether train `u` sits beside a gap of `GAP_CAP_S` or more on either side: on its own line (a service period's first
    /// or last train, or beside a pause of at least 90 min) or on any shared hop it leaves (including the day model's edges).
    fn at_edge(&self, u: u32) -> bool {
        let tr = &self.trs[u as usize];
        let own_before = tr.before.map_or(f64::INFINITY, |b| tr.draw - self.trs[b as usize].draw);
        let own_after = tr.after.map_or(f64::INFINITY, |a| self.trs[a as usize].draw - tr.draw);
        if own_before >= GAP_CAP_S || own_after >= GAP_CAP_S {
            return true;
        }
        tr.stops.iter().enumerate().any(|(i, &(h, off))| {
            let list = &self.hops[h as usize];
            let at = tr.draw + off + tr.s;
            let p = near(list, tr.pos[i] as usize, |e| e.0 < at || (e.0 == at && e.1 < u));
            let prev = p.checked_sub(1).map_or(f64::INFINITY, |j| at - list[j].0);
            let next = list.get(p + 1).map_or(f64::INFINITY, |e| e.0 - at);
            prev >= GAP_CAP_S || next >= GAP_CAP_S
        })
    }

    /// The auto-space range of `g`: `Model::range`, or empty when any train in `g` sits beside a gap at or past `GAP_CAP_S`
    /// (so service-period edges stay put and the service day never gets shorter or longer).
    fn auto_range(&self, g: &[u32]) -> Option<(f64, f64)> {
        if g.iter().any(|&u| self.at_edge(u)) {
            return None;
        }
        self.range(g)
    }

    /// Put train `t` (and the trains moved with it) where it scores best.
    fn space_one(&mut self, t: u32) {
        let lone = self.trs[t as usize].partner.is_none();
        let g: Vec<u32> = if lone { vec![] } else { self.group(t) };
        let g: &[u32] = if lone { std::slice::from_ref(&t) } else { &g };
        if g.iter().any(|&u| self.trs[u as usize].fixed) {
            return;
        }
        let Some((lo, hi)) = self.auto_range(g) else { return };
        let cur = self.trs[t as usize].s;
        let mut scr = std::mem::take(&mut self.scr);
        if !lone {
            let mut kinds = std::mem::take(&mut scr.group);
            kinds.clear();
            self.kinds_of(g, &mut scr.at, &mut kinds);
            scr.group = kinds;
        }
        let (k0, k1) = if lone { scr.of[t as usize] } else { (0, scr.group.len() as u32) };
        let kinds: &[Kind] = if lone { &scr.kinds[k0 as usize..k1 as usize] } else { &scr.group };
        // the stretch of each scored hop's list a shift within the range can change, with one departure beyond each side: from
        // a, where the first of the group sits now in the list
        let window = |m: &Model, k: &Kind| -> (u32, f64, f64, usize) {
            let u = g[k.at as usize / 1024];
            let hint = m.trs[u as usize].pos[k.at as usize % 1024] as usize;
            (k.h, k.a + lo - 1e-6, k.b + hi + 1e-6, hint)
        };
        // the places tried: where it is, then every whole step in the range (clamped to `[lo, hi]` so the 1e-4 slack never crosses a bound)
        let first = ((lo - 1e-4) / STEP_S).ceil() * STEP_S;
        let steps = if first <= hi + 1e-4 { ((hi + 1e-4 - first) / STEP_S).floor() as usize + 1 } else { 0 };
        let cands = &mut scr.cands;
        cands.clear();
        cands.push(cur);
        cands.extend((0..steps).map(|c| (first + STEP_S * c as f64).clamp(lo, hi)));
        let costs = &mut scr.costs;
        costs.clear();
        if lone {
            // one train: each scored hop's list without it, so a place costs what it does to the gap it splits (the other gaps
            // are the same wherever it goes, so left out), found without moving it. Inside a gap from x to y no longer than the
            // cap, (p - x)^2 + (y - p)^2 - (y - x)^2 is 2 (p - x)(p - y), a quadratic in the step: each gap adds its quadratic's
            // terms over the steps inside it (`terms`, as differences), so a hop costs a few sums whatever the steps
            let tr = &self.trs[t as usize];
            let pos = |i: Option<u32>| i.map(|i| self.trs[i as usize].draw + self.trs[i as usize].s);
            let (before, after) = (pos(tr.before), pos(tr.after));
            costs.extend(cands.iter().map(|&s| {
                let mine = tr.draw + s;
                tr.alone * (before.map_or(0.0, |b| sq(mine - b)) + after.map_or(0.0, |a| sq(a - mine)))
            }));
            let terms = &mut scr.terms;
            terms.clear();
            terms.resize(steps + 1, [0.0; 3]);
            let others = &mut scr.others;
            for k in kinds {
                let (h, a, b, hint) = window(self, k);
                let (at, w) = (k.first, k.w);
                let list = &self.hops[h as usize];
                let from = near(list, hint, |x| x.0 < a).saturating_sub(1);
                let mut to = from;
                while to < list.len() && list[to].0 <= b {
                    to += 1;
                }
                let to = (to + 1).min(list.len());
                others.clear();
                others.extend(list[from..to].iter().filter(|x| x.1 != t).map(|x| x.0));
                let p = at + cur;
                costs[0] += w * split(others, p, others.partition_point(|&x| x < p));
                if steps == 0 {
                    continue;
                }
                // step c leaves at base + STEP_S c; the steps up to y are those before `upto(y)` (one off at y itself costs
                // nothing: the cost is the same either side of a departure)
                let base = at + first;
                let upto = |y: f64| (((y - base) / STEP_S).floor() + 1.0).clamp(0.0, steps as f64) as usize;
                let mut c0 = 0;
                for i in 0..=others.len() {
                    let c1 = if i < others.len() { upto(others[i]) } else { steps };
                    if c1 > c0 {
                        match (i.checked_sub(1).map(|j| others[j]), others.get(i).copied()) {
                            (Some(x), Some(y)) if y - x <= GAP_CAP_S => {
                                // 2 w (u + STEP_S c)(v + STEP_S c)
                                let (u, v) = (base - x, base - y);
                                let q = [2.0 * w * STEP_S * STEP_S, 2.0 * w * STEP_S * (u + v), 2.0 * w * u * v];
                                for j in 0..3 {
                                    terms[c0][j] += q[j];
                                    terms[c1][j] -= q[j];
                                }
                            }
                            _ => {
                                for c in c0..c1 {
                                    costs[1 + c] += w * split(others, base + STEP_S * c as f64, i);
                                }
                            }
                        }
                        c0 = c1;
                    }
                }
            }
            let mut q = [0.0f64; 3];
            for c in 0..steps {
                for j in 0..3 {
                    q[j] += terms[c][j];
                }
                let x = c as f64;
                costs[1 + c] += (q[0] * x + q[1]) * x + q[2];
            }
        } else {
            // trains moved together: each place scored by the squared gaps of each hop's stretch with the group's departures put
            // in where that place puts them (the same gaps, in the same order, as moving them there would leave)
            let at_s = |m: &Model, u: u32, s: f64| if g.contains(&u) { m.trs[u as usize].draw + s } else { m.trs[u as usize].draw + m.trs[u as usize].s };
            let own = |m: &Model, u: u32, s: f64| -> f64 {
                let tr = &m.trs[u as usize];
                let mine = tr.draw + s;
                tr.alone * (tr.before.map_or(0.0, |b| sq(mine - at_s(m, b, s))) + tr.after.map_or(0.0, |a| sq(at_s(m, a, s) - mine)))
            };
            // per kind, the stretch's departures of other trains (one beyond each side of where the group can go) and the
            // group's own there, unshifted, both in time order
            let (stretch, mine, merged) = (&mut scr.stretch, &mut scr.mine, &mut scr.others);
            stretch.clear();
            mine.clear();
            let mut spans: Vec<(usize, usize, usize, usize)> = Vec::with_capacity(kinds.len());
            for k in kinds {
                let (h, a, b, hint) = window(self, k);
                let list = &self.hops[h as usize];
                let (s0, m0) = (stretch.len(), mine.len());
                let inside = near(list, hint, |x| x.0 < a);
                if let Some(x) = list[..inside].iter().rev().find(|x| !g.contains(&x.1)) {
                    stretch.push(x.0);
                }
                let mut i = inside;
                while i < list.len() && list[i].0 <= b {
                    if !g.contains(&list[i].1) {
                        stretch.push(list[i].0);
                    }
                    i += 1;
                }
                if let Some(x) = list[i..].iter().find(|x| !g.contains(&x.1)) {
                    stretch.push(x.0);
                }
                for &u in g {
                    let tr = &self.trs[u as usize];
                    mine.extend(tr.stops.iter().filter(|x| x.0 == h).map(|x| tr.draw + x.1));
                }
                mine[m0..].sort_by(f64::total_cmp);
                spans.push((s0, stretch.len(), m0, mine.len()));
            }
            for &s in cands.iter() {
                let mut c: f64 = g.iter().map(|&u| own(self, u, s)).sum();
                for (k, &(s0, s1, m0, m1)) in kinds.iter().zip(&spans) {
                    merged.clear();
                    let (xs, ms) = (&stretch[s0..s1], &mine[m0..m1]);
                    let (mut i, mut j) = (0, 0);
                    while i < xs.len() || j < ms.len() {
                        if j == ms.len() || (i < xs.len() && xs[i] <= ms[j] + s) {
                            merged.push(xs[i]);
                            i += 1;
                        } else {
                            merged.push(ms[j] + s);
                            j += 1;
                        }
                    }
                    c += k.w * merged.windows(2).map(|p| sq(p[1] - p[0])).sum::<f64>();
                }
                costs.push(c);
            }
        }
        let (mut best, mut best_cost) = (cur, costs[0]);
        for (&s, &c) in cands.iter().zip(costs.iter()).skip(1) {
            if (s - cur).abs() > 1e-9 && c < best_cost - WIN {
                (best, best_cost) = (s, c);
            }
        }
        self.scr = scr;
        if best != cur || !lone {
            self.shift(t, best);
        }
    }
}

impl crate::track::world::TrackWorld {
    /// T-5223: when auto-space is turned on for line `id`, return `""` if it moved at least one train,
    /// or a short reason code (`"noTrains"`, `"noShared"`, `"allFixed"`, `"packed"`, `"even"`) explaining why it did nothing.
    pub(crate) fn autospace_noop_reason(&self, id: u32) -> &'static str {
        if !self.gap_on {
            return "";
        }
        let l = id as usize;
        if self.svc.moves_of(l).iter().any(|m| m.kind == MoveKind::Auto) {
            return "";
        }
        if !self.svc.lines.get(l).is_some_and(|ls| ls.running && !ls.is_bus() && !ls.ferry) {
            return "noTrains";
        }
        if self.svc.lattice(&self.net, l).is_none() || self.net.trains_of(l).is_some_and(|t| t.iter().all(|&n| n == 0)) {
            return "noTrains";
        }
        let hops = super::shared_hops(&self.svc);
        let comps = super::components(&self.svc, &hops);
        let Some((lines, pairs)) = comps.lines.iter().zip(&comps.pairs).find(|(ls, _)| ls.contains(&id)) else {
            return "noShared";
        };
        let occ = self.occ_table();
        let mut any_line_train = false;
        let mut any_shared = false;
        let mut any_unfixed = false;
        let mut any_room = false;
        for row in 0..crate::track::params::DAY_ROWS {
            let mut model = self.build_row(row, &hops, &occ, &[], lines, pairs);
            let mut row_has_room = false;
            for t in 0..model.trs.len() as u32 {
                let tr = &model.trs[t as usize];
                if tr.line != id {
                    continue;
                }
                any_line_train = true;
                if tr.stops.is_empty() {
                    continue;
                }
                let has_other = tr.stops.iter().any(|&(h, off)| {
                    let at = tr.draw + off;
                    let list = &model.hops[h as usize];
                    let i = list.partition_point(|x| x.0 < at - GAP_CAP_S);
                    list[i..].iter().take_while(|x| x.0 <= at + GAP_CAP_S).any(|x| model.trs[x.1 as usize].line != id)
                });
                if !has_other {
                    continue;
                }
                any_shared = true;
                let g: Vec<u32> = if tr.partner.is_none() { vec![t] } else { model.group(t) };
                if g.iter().any(|&u| model.trs[u as usize].fixed) {
                    continue;
                }
                any_unfixed = true;
                if let Some((lo, hi)) = model.auto_range(&g) {
                    // `auto_space` tries multiples of STEP_S (15 s); a train has room if at least one non-zero step fits.
                    if lo <= -STEP_S + 1e-4 || hi >= STEP_S - 1e-4 {
                        any_room = true;
                        row_has_room = true;
                    }
                }
            }
            if row_has_room {
                model.auto_space();
                if model.trs.iter().any(|tr| tr.line == id && tr.home.abs() >= MIN_MOVE_S) {
                    return "";
                }
            }
        }
        if !any_line_train {
            return "noTrains";
        }
        if !any_shared {
            return "noShared";
        }
        if !any_unfixed {
            return "allFixed";
        }
        if !any_room {
            return "packed";
        }
        "even"
    }
}

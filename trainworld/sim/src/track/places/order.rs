//! The one order of the lines in each bundle (`f.mjs` `orders` and `solve`, a bundle's own lines only).
//!
//! Two lines that share a stretch of a bundle have one answer to which lies left, and it changes only
//! at a stored place. A line's sideways side is the sign of its offset along the bundle's normal.

use std::collections::{BTreeMap, HashMap};

use super::bundle::{BundleResult, OwnerMap, Run};
use super::near::{Hit, Tracks};
use super::{
    leave_near_px, leave_reach_px, APART_BIN_PX, APART_M, APART_WEIGHT, FREE_WEIGHT, LEAN_MAX, LEAN_PX,
    LEAVE_GAP_PX, LEAVE_MIN_PX, NEARER_MAX, NEARER_PX, NEARER_WEIGHT, SAME_TRACK_M, SPLIT_WEIGHT,
    TOGETHER_PX, TURN_COST,
};

/// The order of one bundle's lines, stretch by stretch.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct BundleOrder {
    /// First place of each stretch that keeps one order (the first is 0).
    pub cuts: Vec<usize>,
    /// Each stretch's lines, from the lowest offset along the bundle's normal to the highest.
    pub lines: Vec<Vec<u32>>,
    /// Each stretch's pairs that only the tie rule (`FREE_WEIGHT`) put in order, lower line first.
    pub tied: Vec<Vec<(u32, u32)>>,
    /// Pairs of lines times the stretches they share.
    pub pairs: usize,
    pub side_changes: usize,
}

impl BundleOrder {
    #[inline]
    pub fn stretch_at(&self, j: usize) -> usize {
        self.cuts.partition_point(|&c| c <= j).saturating_sub(1)
    }

    #[inline]
    pub fn lines_at(&self, j: usize) -> &[u32] {
        &self.lines[self.stretch_at(j)]
    }

    /// `(first place, one past the last place, lines)` of each stretch of a bundle with `n` places.
    pub fn stretches(&self, n: usize) -> impl Iterator<Item = (usize, usize, &[u32])> {
        self.lines.iter().enumerate().map(move |(c, v)| {
            (self.cuts[c], self.cuts.get(c + 1).copied().unwrap_or(n), v.as_slice())
        })
    }
}

/// The next zoom in, whose order this one keeps unless a crossing is saved or a tie made it. `orders` holds one per run.
#[derive(Clone, Copy)]
pub struct Nearer<'a> {
    pub bundles: &'a BundleResult,
    pub orders: &'a [BundleOrder],
}

/// Ground metres of bundle that each place stands for (half way to its neighbours).
pub(super) fn place_len_m(s_m: &[f64]) -> Vec<f64> {
    let n = s_m.len();
    (0..n).map(|j| 0.5 * (s_m[(j + 1).min(n - 1)] - s_m[j.saturating_sub(1)])).collect()
}

/// Mean offset of the lines at each place (px at the layout's zoom).
pub(super) fn middles_px(run: &Run) -> Vec<f64> {
    let n = run.s_m.len();
    let mut sum = vec![0.0; n];
    let mut cnt = vec![0u32; n];
    for rl in &run.lines {
        for (j, &d) in rl.d_px.iter().enumerate() {
            if !d.is_nan() {
                sum[j] += d;
                cnt[j] += 1;
            }
        }
    }
    sum.iter().zip(&cnt).map(|(&s, &c)| if c > 0 { s / c as f64 } else { 0.0 }).collect()
}

/// Which of two sides to take at each place of a chain, for the least total of `cost` (the price of
/// each side at each place) plus `turn` per change of side.
pub fn cheapest_sides(cost: &[[f64; 2]], turn: f64) -> Vec<usize> {
    let mut best = [0.0f64; 2];
    let mut from: Vec<[usize; 2]> = Vec::with_capacity(cost.len());
    for (i, c) in cost.iter().enumerate() {
        let mut came = [0, 1];
        if i > 0 {
            for s in 0..2 {
                if best[1 - s] + turn < best[s] {
                    came[s] = 1 - s;
                }
            }
            best = [0, 1].map(|s| best[came[s]] + if came[s] == s { 0.0 } else { turn });
        }
        best = [best[0] + c[0], best[1] + c[1]];
        from.push(came);
    }
    let mut side = usize::from(best[1] < best[0]);
    let mut out = vec![0; cost.len()];
    for i in (0..cost.len()).rev() {
        out[i] = side;
        side = from[i][side];
    }
    out
}

/// A track's end of stay in a bundle, and where it lies past it.
struct Leaving {
    /// Index in `run.lines`.
    line: usize,
    j: usize,
    /// 1 leaving forwards along the bundle, -1 backwards.
    dir: isize,
    /// Offset (px) at the last place in the bundle.
    d: f64,
    /// Sign of `d` off the bundle's middle there.
    side: f64,
    /// Offsets (px) further on, by index in `run.far`, outwards.
    beyond: Vec<(usize, f64)>,
}

fn sign(v: f64) -> f64 {
    if v > 0.0 { 1.0 } else if v < 0.0 { -1.0 } else { 0.0 }
}

fn nearest_to(hits: &[Hit], chain: usize, d0: f64) -> Option<&Hit> {
    hits.iter().filter(|q| q.chain as usize == chain).min_by(|p, q| {
        (p.d - d0).abs().total_cmp(&(q.d - d0).abs()).then_with(|| p.chain_m.total_cmp(&q.chain_m))
    })
}

fn line_index(run: &Run, line: u32) -> usize {
    run.lines.binary_search_by_key(&line, |l| l.line).expect("a member's line is in the bundle")
}

fn leavings(tracks: &Tracks, owners: &OwnerMap, run: &Run, px_u: f64, per_m: f64, middle: &[f64]) -> Vec<Leaving> {
    // Each member's stays: first and last place of every unbroken stretch.
    let mut stays: BTreeMap<usize, Vec<(usize, usize)>> = BTreeMap::new();
    for (j, mem) in run.mem.iter().enumerate() {
        for &x in mem {
            let v = stays.entry(x).or_default();
            match v.last_mut() {
                Some(last) if last.1 + 1 == j => last.1 = j,
                _ => v.push((j, j)),
            }
        }
    }

    let reach_px = leave_reach_px(per_m);
    let mut out = Vec::new();
    for (&x, v) in &stays {
        let line = line_index(run, tracks.chains[x].line);
        for &(first, last) in v {
            for (j, dir) in [(first, -1isize), (last, 1)] {
                let at = run.far_j0 + j;
                let Some(q0) = nearest_to(&run.far[at], x, 0.0) else { continue };
                let slot0 = owners.slot(x, q0.chain_m);
                let mut d = q0.d;
                let mut prev = at;
                let mut found_px = 0.0;
                let mut beyond = Vec::new();
                let mut i = at as isize + dir;
                while i >= 0 && (i as usize) < run.far.len() {
                    let u = i as usize;
                    let away_px = (run.far_s_m[u] - run.far_s_m[at]).abs() * per_m;
                    if away_px > reach_px {
                        break;
                    }
                    if let Some(q) = nearest_to(&run.far[u], x, d) {
                        // The last place in the bundle and the next one out can share an ownership slot.
                        if owners.owner_at(x, q.chain_m) == run.id as i32 && owners.slot(x, q.chain_m) != slot0 {
                            break;
                        }
                        d = q.d;
                        found_px += (run.far_s_m[u] - run.far_s_m[prev]).abs() * per_m;
                        beyond.push((u, d * px_u));
                    } else if away_px > LEAVE_GAP_PX {
                        break;
                    }
                    prev = u;
                    i += dir;
                }
                if found_px > LEAVE_MIN_PX {
                    let d0 = q0.d * px_u;
                    out.push(Leaving { line, j, dir, d: d0, side: sign(d0 - middle[j]), beyond });
                }
            }
        }
    }
    out
}

/// At a place, how strongly a pair wants its first line on the higher side (above 0) or the lower (below).
struct Vote {
    j: usize,
    pull: f64,
}

/// The first place both tracks are read at where they lie apart, and on which side the first then is.
fn parting(a: &[(usize, f64)], b: &[(usize, f64)], dir: isize, same_px: f64) -> f64 {
    let mut k = 0;
    for &(i, d) in a {
        while k < b.len() && (b[k].0 as isize - i as isize) * dir < 0 {
            k += 1;
        }
        if k < b.len() && b[k].0 == i && (d - b[k].1).abs() > same_px {
            return sign(d - b[k].1);
        }
    }
    0.0
}

/// One pair's stay together in a bundle, and which lies on the higher side over it.
struct Shared {
    first: usize,
    last: usize,
    /// 1 where the pair's first line starts on the higher side, else -1.
    side: i8,
    /// Places where the two change sides (ascending).
    turns: Vec<usize>,
    /// Only the tie rule chose the side.
    tied: bool,
}

impl Shared {
    fn side_at(&self, j: usize) -> i8 {
        let turned = self.turns.iter().take_while(|&&t| t <= j).count();
        if turned % 2 == 0 { self.side } else { -self.side }
    }
}

/// Which side each pair takes in the next zoom in's order, at each place of a bundle.
struct NearerSides {
    lines: usize,
    /// Per place and line: 0 for none, else 1 + index in `sides`, negative where that bundle runs the other way.
    at: Vec<i32>,
    /// Per stretch of the nearer layout met, by pair: 1 where the first is on the higher side, -1 on the
    /// lower, 0 where one is absent or only a tie put them in order.
    sides: Vec<Vec<i8>>,
}

impl NearerSides {
    fn new(tracks: &Tracks, run: &Run, near: Nearer) -> NearerSides {
        let lines = run.lines.len();
        let mut at = vec![0i32; run.s_m.len() * lines];
        let mut sides: Vec<Vec<i8>> = Vec::new();
        let mut known: HashMap<(i32, usize), i32> = HashMap::new();
        for (j, hits) in run.hits.iter().enumerate() {
            for q in hits {
                let ch = q.chain as usize;
                let slot = j * lines + line_index(run, tracks.chains[ch].line);
                let owners = &near.bundles.owners;
                let o = owners.owner_at(ch, q.chain_m);
                if at[slot] != 0 || o < 0 {
                    continue;
                }
                let other = &near.bundles.runs[o as usize];
                let oj = other.place_near(owners.own_s_at(ch, q.chain_m));
                let order = &near.orders[o as usize];
                let c = order.stretch_at(oj);
                let id = *known.entry((o, c)).or_insert_with(|| {
                    let here = |line: u32| run.lines.binary_search_by_key(&line, |l| l.line).ok();
                    let v: Vec<usize> = order.lines[c].iter().filter_map(|&l| here(l)).collect();
                    let mut side = vec![0i8; lines * lines];
                    for (i, &lower) in v.iter().enumerate() {
                        for &higher in &v[i + 1..] {
                            side[higher * lines + lower] = 1;
                            side[lower * lines + higher] = -1;
                        }
                    }
                    for &(a, b) in &order.tied[c] {
                        if let (Some(a), Some(b)) = (here(a), here(b)) {
                            side[a * lines + b] = 0;
                            side[b * lines + a] = 0;
                        }
                    }
                    sides.push(side);
                    sides.len() as i32
                });
                let same_way = other.nx[oj] * run.nx[j] + other.ny[oj] * run.ny[j] > 0.0;
                at[slot] = if same_way { id } else { -id };
            }
        }
        NearerSides { lines, at, sides }
    }

    fn side(&self, j: usize, a: usize, b: usize) -> f64 {
        let id = self.at[j * self.lines + a];
        if id == 0 {
            return 0.0;
        }
        f64::from(i32::from(self.sides[id.unsigned_abs() as usize - 1][a * self.lines + b]) * id.signum())
    }
}

/// Everything about one bundle that its pairs read.
struct Bundle<'a> {
    run: &'a Run,
    per_m: f64,
    same_px: f64,
    middle: Vec<f64>,
    len_px: Vec<f64>,
    /// By line: its ends of stay.
    leaving: Vec<Vec<Leaving>>,
    nearer: Option<NearerSides>,
    /// The side a lower line number takes when nothing else decides, seen from the bundle's north-west end.
    free_side: f64,
}

impl Bundle<'_> {
    /// The votes of one pair over the stretch `[first, last]` it shares, in place order. They are the same
    /// whichever line has the lower number, sign apart.
    fn votes(&self, a: usize, b: usize, first: usize, last: usize) -> Vec<Vote> {
        let run = self.run;
        let (da, db) = (&run.lines[a].d_px, &run.lines[b].d_px);
        let near_px = leave_near_px(self.per_m);
        let mut v = Vec::new();

        let here = |o: &Leaving| o.j >= first && o.j <= last;
        // The leaving of another line that `o` goes on together with, if any.
        let mate = |o: &Leaving, other: usize| -> Option<&Leaving> {
            let apart = |q: &Leaving| (run.s_m[q.j] - run.s_m[o.j]).abs() * self.per_m;
            self.leaving[other]
                .iter()
                .filter(|q| q.dir == o.dir && q.side == o.side && apart(q) <= near_px)
                .min_by(|p, q| apart(p).total_cmp(&apart(q)))
        };

        // Two that go on together, each the other's nearest, vote once: by where they part, at the last
        // place in the bundle they share.
        for o in &self.leaving[a] {
            let Some(q) = mate(o, b).filter(|q| here(o) || here(q)) else { continue };
            if mate(q, a).is_some_and(|m| std::ptr::eq(m, o)) {
                let pull = parting(&o.beyond, &q.beyond, o.dir, self.same_px);
                if pull != 0.0 {
                    let j = if o.dir > 0 { o.j.min(q.j) } else { o.j.max(q.j) };
                    v.push(Vote { j: j.clamp(first, last), pull });
                }
            }
        }

        for (me, other, way) in [(a, b, 1.0), (b, a, -1.0)] {
            for o in self.leaving[me].iter().filter(|o| here(o) && mate(o, other).is_none()) {
                let s0 = run.s_m[o.j];
                let d = o
                    .beyond
                    .iter()
                    .find(|&&(i, _)| (run.far_s_m[i] - s0).abs() * self.per_m >= LEAVE_GAP_PX)
                    .or(o.beyond.last())
                    .map_or(o.d, |x| x.1);
                let m = run.lines[other].d_px[o.j];
                let side = if (d - m).abs() > self.same_px { sign(d - m) } else { sign(d - self.middle[o.j]) };
                let next = o.j as isize + o.dir;
                let splits = usize::try_from(next).ok().and_then(|k| run.lines[me].d_px.get(k)).is_some_and(|d| !d.is_nan());
                v.push(Vote { j: o.j, pull: side * way * if splits { SPLIT_WEIGHT } else { 1.0 } });
            }
        }

        let apart_px = APART_M * self.per_m;
        let mut j = first;
        while j < last {
            let mut e = j + 1;
            while e < last && (run.s_m[e] - run.s_m[j]) * self.per_m < APART_BIN_PX {
                e += 1;
            }
            let d = da[j] - db[j];
            if d.abs() > apart_px {
                let px = (run.s_m[e] - run.s_m[j]) * self.per_m;
                v.push(Vote { j, pull: sign(d) * APART_WEIGHT * px / APART_BIN_PX });
            }
            j = e;
        }

        // Votes at one place are one answer, so they add up.
        v.sort_by_key(|x| x.j);
        v.dedup_by(|x, sum| {
            let same = x.j == sum.j;
            if same {
                sum.pull += x.pull;
            }
            same
        });
        if v.is_empty() {
            v.push(Vote { j: first, pull: 0.0 });
        }
        v
    }

    /// The answer for one pair over the stretch `[first, last]` it shares.
    fn settle(&self, a: usize, b: usize, first: usize, last: usize) -> Shared {
        let (da, db) = (&self.run.lines[a].d_px, &self.run.lines[b].d_px);
        let votes = self.votes(a, b, first, last);

        // Between votes, a pair leans to the side its tracks lie on and to the next zoom in's order.
        let mut lean = vec![[0.0f64; 2]; votes.len()];
        let mut k = 0;
        for j in first..=last {
            while k + 1 < votes.len() && votes[k + 1].j <= j {
                k += 1;
            }
            let d = da[j] - db[j];
            if d.abs() >= self.same_px {
                lean[k][0] += sign(d) * self.len_px[j] / LEAN_PX;
            }
            // Only an order with evidence behind it is passed on: one that came from the tie rule weighs nothing.
            if let Some(n) = &self.nearer {
                lean[k][1] += n.side(j, a, b) * self.len_px[j] / NEARER_PX;
            }
        }
        // Side 0 is the lower, side 1 the higher: a wish for one is a price on the other.
        let mut cost: Vec<[f64; 2]> = votes
            .iter()
            .zip(&lean)
            .map(|(v, l)| {
                let mut c = [0.0; 2];
                for (side, weight) in [
                    (v.pull, v.pull.abs()),
                    (l[0], l[0].abs().min(LEAN_MAX)),
                    (l[1], NEARER_WEIGHT * l[1].abs().min(NEARER_MAX)),
                ] {
                    if side > 0.0 {
                        c[0] += weight;
                    } else if side < 0.0 {
                        c[1] += weight;
                    }
                }
                c
            })
            .collect();
        let evidence: f64 = cost.iter().map(|c| c[0] - c[1]).sum();
        for c in &mut cost {
            c[usize::from(self.free_side < 0.0)] += FREE_WEIGHT;
        }
        let sides = cheapest_sides(&cost, TURN_COST);

        let mut turns = Vec::new();
        for i in 1..votes.len() {
            if sides[i] == sides[i - 1] {
                continue;
            }
            // Where the two tracks cross on the ground, if they do on the way and then lie apart.
            let (from, to) = (votes[i - 1].j, votes[i].j);
            let at = if (da[to] - db[to]).abs() > self.same_px {
                (from + 1..=to).find(|&j| (da[j] - db[j]) * (da[j - 1] - db[j - 1]) <= 0.0)
            } else {
                None
            };
            turns.push(at.unwrap_or(to));
        }
        let side: i8 = if sides[0] == 1 { 1 } else { -1 };
        // One side all the way, the free one, with no more evidence for it than against it.
        let tied = turns.is_empty() && f64::from(side) == self.free_side && evidence * self.free_side <= 0.0;
        Shared { first, last, side, turns, tied }
    }
}

/// Unbroken stretches of places where a line is in the bundle.
fn spans(d_px: &[f64]) -> Vec<(usize, usize)> {
    let mut v: Vec<(usize, usize)> = Vec::new();
    for (j, d) in d_px.iter().enumerate() {
        if d.is_nan() {
            continue;
        }
        match v.last_mut() {
            Some(last) if last.1 + 1 == j => last.1 = j,
            _ => v.push((j, j)),
        }
    }
    v
}

/// The order of the bundles `list` (indices in `bundles.runs`), one each, in the list's order.
/// `px_u` is px per plane unit at the layout's zoom.
pub fn order_bundles(
    tracks: &Tracks,
    bundles: &BundleResult,
    list: &[usize],
    px_u: f64,
    nearer: Option<Nearer>,
) -> Vec<BundleOrder> {
    list.iter().map(|&r| order_one(tracks, &bundles.owners, &bundles.runs[r], px_u, nearer)).collect()
}

fn order_one(tracks: &Tracks, owners: &OwnerMap, run: &Run, px_u: f64, nearer: Option<Nearer>) -> BundleOrder {
    let n = run.s_m.len();
    let n_lines = run.lines.len();
    let per_m = run.per_m(px_u);
    let middle = middles_px(run);
    let mut leaving: Vec<Vec<Leaving>> = (0..n_lines).map(|_| Vec::new()).collect();
    for o in leavings(tracks, owners, run, px_u, per_m, &middle) {
        leaving[o.line].push(o);
    }
    // North is up in the plane, so a bundle read from its north-west end runs towards (0.8, -0.6).
    let from_nw = (run.x[n - 1] - run.x[0]) * 0.8 - (run.y[n - 1] - run.y[0]) * 0.6 > 0.0;
    let b = Bundle {
        run,
        per_m,
        same_px: SAME_TRACK_M * per_m,
        middle,
        len_px: place_len_m(&run.s_m).into_iter().map(|m| m * per_m).collect(),
        leaving,
        nearer: nearer.map(|near| NearerSides::new(tracks, run, near)),
        free_side: if from_nw { -1.0 } else { 1.0 },
    };

    let stays: Vec<Vec<(usize, usize)>> = run.lines.iter().map(|l| spans(&l.d_px)).collect();
    let mut shared: Vec<Shared> = Vec::new();
    let mut of_pair = vec![(0usize, 0usize); n_lines * n_lines];
    for a in 0..n_lines {
        for c in a + 1..n_lines {
            let start = shared.len();
            let (mut i, mut k) = (0, 0);
            while i < stays[a].len() && k < stays[c].len() {
                let (p, q) = (stays[a][i], stays[c][k]);
                let (first, last) = (p.0.max(q.0), p.1.min(q.1));
                if first <= last {
                    shared.push(b.settle(a, c, first, last));
                }
                if p.1 < q.1 { i += 1 } else { k += 1 }
            }
            of_pair[a * n_lines + c] = (start, shared.len());
        }
    }

    // Changes of side near each other happen at one place: the middle one's.
    let mut flips: Vec<(usize, usize, usize)> = shared
        .iter()
        .enumerate()
        .flat_map(|(i, s)| s.turns.iter().enumerate().map(move |(k, &j)| (j, i, k)))
        .collect();
    flips.sort_unstable();
    let mut i = 0;
    while i < flips.len() {
        let mut e = i;
        while e + 1 < flips.len() && (run.s_m[flips[e + 1].0] - run.s_m[flips[i].0]) * per_m <= TOGETHER_PX {
            e += 1;
        }
        let j = flips[(i + e) / 2].0;
        for f in &mut flips[i..=e] {
            shared[f.1].turns[f.2] = j;
            f.0 = j;
        }
        i = e + 1;
    }

    let mut places: Vec<usize> = flips.iter().map(|f| f.0).collect();
    places.extend(stays.iter().flatten().flat_map(|&(first, last)| [first, last + 1]));
    places.push(0);
    places.retain(|&j| j < n);
    places.sort_unstable();
    places.dedup();

    let mut out = BundleOrder { pairs: shared.len(), side_changes: flips.len(), ..Default::default() };
    let mut wins = vec![0usize; n_lines];
    for j in places {
        let mut v: Vec<usize> = (0..n_lines).filter(|&l| !run.lines[l].d_px[j].is_nan()).collect();
        for &l in &v {
            wins[l] = 0;
        }
        let mut tied = Vec::new();
        for (i, &a) in v.iter().enumerate() {
            for &c in &v[i + 1..] {
                let (lo, hi) = of_pair[a * n_lines + c];
                let s = shared[lo..hi].iter().find(|s| s.first <= j && j <= s.last).expect("both lines are here");
                wins[if s.side_at(j) > 0 { a } else { c }] += 1;
                if s.tied {
                    tied.push((run.lines[a].line, run.lines[c].line));
                }
            }
        }
        v.sort_by(|&p, &q| {
            wins[p].cmp(&wins[q]).then_with(|| if b.free_side > 0.0 { q.cmp(&p) } else { p.cmp(&q) })
        });
        let v: Vec<u32> = v.into_iter().map(|l| run.lines[l].line).collect();
        if out.lines.last() != Some(&v) {
            out.cuts.push(j);
            out.lines.push(v);
            out.tied.push(tied);
        }
    }
    out
}

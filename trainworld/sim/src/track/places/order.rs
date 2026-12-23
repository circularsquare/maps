//! The one order of the lines in each bundle (`f.mjs` `orders` and `solve`, a bundle's own lines only).
//!
//! Which of two lines lies left at a place is decided once, at zoom 15 (`order_bundles`), and the layouts further out
//! copy it (`carry_order`). It changes only at a stored place. A line's sideways side is the sign of its offset along
//! the bundle's normal.

use std::cmp::Reverse;
use std::collections::BTreeMap;

use super::bundle::{BundleResult, OwnerMap, Run};
use super::near::{Hit, Tracks};
use super::{
    leave_near_px, LaidZoom, APART_BIN_PX, APART_M, APART_WEIGHT, FREE_WEIGHT, LEAN_MAX, LEAN_PX, LEAVE_GAP_PX,
    LEAVE_MIN_PX, LEAVE_REACH_PX, SAME_TRACK_M, SPLIT_WEIGHT, TOGETHER_PX, TURN_COST,
};

/// The order of one bundle's lines, stretch by stretch.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct BundleOrder {
    /// First place of each stretch that keeps one order (the first is 0).
    pub cuts: Vec<usize>,
    /// Each stretch's lines, from the lowest offset along the bundle's normal to the highest.
    pub lines: Vec<Vec<u32>>,
}

impl BundleOrder {
    #[inline]
    pub fn stretch_at(&self, j: usize) -> usize {
        stretch_of(&self.cuts, j)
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

    /// The order from place `j` on, unless it is still the last one.
    fn push(&mut self, j: usize, v: &[u32]) {
        if self.lines.last().is_none_or(|last| last != v) {
            self.cuts.push(j);
            self.lines.push(v.to_vec());
        }
    }
}

/// The stretch place `j` is in, of those that begin at `cuts`.
#[inline]
pub(super) fn stretch_of(cuts: &[usize], j: usize) -> usize {
    cuts.partition_point(|&c| c <= j).saturating_sub(1)
}

/// The side a lower line number takes when nothing else decides, 1 the higher, seen from the bundle's north-west end.
fn free_side(run: &Run) -> i8 {
    let last = run.s_m.len() - 1;
    // North is up in the plane, so a bundle read from its north-west end runs towards (0.8, -0.6).
    if (run.x[last] - run.x[0]) * 0.8 - (run.y[last] - run.y[0]) * 0.6 > 0.0 { -1 } else { 1 }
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
                    if away_px > LEAVE_REACH_PX {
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
}

impl Shared {
    fn side_at(&self, j: usize) -> i8 {
        let turned = self.turns.iter().take_while(|&&t| t <= j).count();
        if turned % 2 == 0 { self.side } else { -self.side }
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
    free_side: i8,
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

        // Between votes, a pair leans to the side its tracks lie on.
        let mut lean = vec![0.0f64; votes.len()];
        let mut k = 0;
        for j in first..=last {
            while k + 1 < votes.len() && votes[k + 1].j <= j {
                k += 1;
            }
            let d = da[j] - db[j];
            if d.abs() >= self.same_px {
                lean[k] += sign(d) * self.len_px[j] / LEAN_PX;
            }
        }
        // Side 0 is the lower, side 1 the higher: a wish for one is a price on the other.
        let mut cost: Vec<[f64; 2]> = votes
            .iter()
            .zip(&lean)
            .map(|(v, l)| {
                let mut c = [0.0; 2];
                for (side, weight) in [(v.pull, v.pull.abs()), (*l, l.abs().min(LEAN_MAX))] {
                    if side > 0.0 {
                        c[0] += weight;
                    } else if side < 0.0 {
                        c[1] += weight;
                    }
                }
                c
            })
            .collect();
        for c in &mut cost {
            c[usize::from(self.free_side < 0)] += FREE_WEIGHT;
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
        Shared { first, last, side: if sides[0] == 1 { 1 } else { -1 }, turns }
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
/// `px_u` is px per plane unit at the layout's zoom, the nearest one's.
pub fn order_bundles(tracks: &Tracks, bundles: &BundleResult, list: &[usize], px_u: f64) -> Vec<BundleOrder> {
    list.iter().map(|&r| order_one(tracks, &bundles.owners, &bundles.runs[r], px_u)).collect()
}

fn order_one(tracks: &Tracks, owners: &OwnerMap, run: &Run, px_u: f64) -> BundleOrder {
    let n = run.s_m.len();
    let n_lines = run.lines.len();
    let per_m = run.per_m(px_u);
    let middle = middles_px(run);
    let mut leaving: Vec<Vec<Leaving>> = (0..n_lines).map(|_| Vec::new()).collect();
    for o in leavings(tracks, owners, run, px_u, per_m, &middle) {
        leaving[o.line].push(o);
    }
    let b = Bundle {
        run,
        per_m,
        same_px: SAME_TRACK_M * per_m,
        middle,
        len_px: place_len_m(&run.s_m).into_iter().map(|m| m * per_m).collect(),
        leaving,
        free_side: free_side(run),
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

    let mut out = BundleOrder::default();
    let mut wins = vec![0usize; n_lines];
    for j in places {
        let mut v: Vec<usize> = (0..n_lines).filter(|&l| !run.lines[l].d_px[j].is_nan()).collect();
        for &l in &v {
            wins[l] = 0;
        }
        for (i, &a) in v.iter().enumerate() {
            for &c in &v[i + 1..] {
                let (lo, hi) = of_pair[a * n_lines + c];
                let s = shared[lo..hi].iter().find(|s| s.first <= j && j <= s.last).expect("both lines are here");
                wins[if s.side_at(j) > 0 { a } else { c }] += 1;
            }
        }
        v.sort_by(|&p, &q| wins[p].cmp(&wins[q]).then_with(|| if b.free_side > 0 { q.cmp(&p) } else { p.cmp(&q) }));
        out.push(j, &v.into_iter().map(|l| run.lines[l].line).collect::<Vec<u32>>());
    }
    out
}

/// A line at one place of a bundle, with the zoom 15 bundle it follows.
struct Carried<'a> {
    line: u32,
    /// Its tracks' offset (px).
    d: f64,
    /// Its track is read at this place, not filled in over a gap.
    read: bool,
    /// Index in the place's groups.
    group: Option<usize>,
    /// The order of its zoom 15 bundle where its own track is, or last was in it.
    order: &'a [u32],
}

/// The lines at one place of a bundle that follow one zoom 15 bundle.
struct Group<'a> {
    run: usize,
    /// That bundle's order. Its lines can come to a change of order at two places here, and take it together.
    order: &'a [u32],
    /// 1 where it runs the same way as this bundle, else -1.
    way: isize,
    /// Of its tracks' offsets here (px).
    sum: f64,
    count: f64,
}

/// A group, or a line in none: what is ordered at a place, whole.
struct Unit {
    /// Offset of its tracks (px).
    d: f64,
    read: bool,
    /// Its lowest line number.
    line: u32,
    /// The places its lines had in the order before: their sum, and how many had one.
    was: (f64, f64),
    /// Units with one `tie` have tracks too near each other to tell which lies higher. Lower ties lie lower.
    tie: usize,
}

impl Unit {
    fn new(d: f64, read: bool) -> Self {
        Unit { d, read, line: u32::MAX, was: (0.0, 0.0), tie: 0 }
    }

    /// Its place in the order before, if it was there.
    fn rank(&self) -> Option<f64> {
        (self.was.1 > 0.0).then(|| self.was.0 / self.was.1)
    }
}

/// The lines `here` (by line number) from the lowest to the highest, after a place where they were in the order `was`.
///
/// It is one sort, so no three lines can go round in a circle. Groups stay whole, with zoom 15's order inside. Units go
/// by their tracks, and where those tie by the order before, then new ones by line number.
fn carried_lines(here: &[Carried], groups: &[Group], was: &[u32], same_px: f64, free: i8) -> Vec<u32> {
    let mut units: Vec<Unit> = groups.iter().map(|g| Unit::new(g.sum / g.count, true)).collect();
    let mut of: Vec<usize> = Vec::with_capacity(here.len());
    for l in here {
        let u = l.group.unwrap_or(units.len());
        if u == units.len() {
            units.push(Unit::new(l.d, l.read));
        }
        of.push(u);
        units[u].line = units[u].line.min(l.line);
        if let Some(rank) = was.iter().position(|&x| x == l.line) {
            units[u].was.0 += rank as f64;
            units[u].was.1 += 1.0;
        }
    }

    // A track filled in over a gap says nothing, so its line stays next to the unit it was above, or else below.
    let held = |u: &Unit| !u.read && u.rank().is_some();
    let (unread, mut order): (Vec<usize>, Vec<usize>) = (0..units.len()).partition(|&u| held(&units[u]));
    order.sort_by(|&p, &q| units[p].d.total_cmp(&units[q].d));
    for i in 1..order.len() {
        let (p, q) = (order[i - 1], order[i]);
        units[q].tie = units[p].tie + usize::from(units[q].d - units[p].d > same_px);
    }
    let told: Vec<(f64, usize)> = order.iter().filter_map(|&u| Some((units[u].rank()?, units[u].tie))).collect();
    for u in unread {
        let below = told.iter().filter(|t| units[u].rank().is_some_and(|rank| t.0 <= rank)).max_by(|p, q| p.0.total_cmp(&q.0));
        let beside = below.or_else(|| told.iter().min_by(|p, q| p.0.total_cmp(&q.0)));
        units[u].tie = beside.map_or(0, |t| t.1);
        order.push(u);
    }
    order.sort_by(|&p, &q| {
        let (p, q) = (&units[p], &units[q]);
        let rank = |u: &Unit| u.rank().unwrap_or(f64::INFINITY);
        let number = if free > 0 { q.line.cmp(&p.line) } else { p.line.cmp(&q.line) };
        p.tie.cmp(&q.tie).then(rank(p).total_cmp(&rank(q))).then(number)
    });
    let mut place = vec![0; units.len()];
    for (i, &u) in order.iter().enumerate() {
        place[u] = i;
    }

    // Inside a group, by its order. A line that joins or leaves the bundle nearby can be missing from it, and goes next
    // to the line it is above in its own order, or else below.
    let seat: Vec<Option<isize>> = here
        .iter()
        .map(|l| groups[l.group?].order.iter().position(|&x| x == l.line).map(|i| i as isize))
        .collect();
    let mut v: Vec<(usize, isize, isize, u32)> = Vec::with_capacity(here.len());
    for (i, l) in here.iter().enumerate() {
        let (at, by) = match (l.group, seat[i]) {
            (None, _) => (0, 0),
            (_, Some(at)) => (at, 0),
            _ => {
                let seated = |x: &u32| {
                    let k = here.binary_search_by_key(x, |o| o.line).ok()?;
                    seat[k].filter(|_| here[k].group == l.group)
                };
                let own = l.order.iter().position(|&x| x == l.line).unwrap_or(0);
                let (below, above) = l.order.split_at(own);
                match below.iter().rev().find_map(seated) {
                    Some(at) => (at, 1 + own as isize),
                    None => (above.iter().find_map(seated).unwrap_or(0), own as isize - l.order.len() as isize),
                }
            }
        };
        let way = l.group.map_or(1, |g| groups[g].way);
        v.push((place[of[i]], at * way, by * way, l.line));
    }
    v.sort_unstable();
    v.into_iter().map(|x| x.3).collect()
}

/// The orders of the bundles `list` of the layout `z`, one each, as zoom 15 (`near`) draws the lines: those that
/// follow one bundle there in its order, and others by where that bundle, or their own track, lies.
pub fn carry_order(tracks: &Tracks, near: &LaidZoom, z: &LaidZoom, list: &[usize], px_u: f64) -> Vec<BundleOrder> {
    list.iter().map(|&r| carry_one(tracks, near, &z.res.runs[r], px_u)).collect()
}

fn carry_one(tracks: &Tracks, near: &LaidZoom, run: &Run, px_u: f64) -> BundleOrder {
    let same_px = SAME_TRACK_M * run.per_m(px_u);
    let free = free_side(run);
    let owners = &near.res.owners;
    let mut out = BundleOrder::default();
    let mut here: Vec<Carried> = Vec::new();
    let mut groups: Vec<Group> = Vec::new();
    // Each zoom 15 bundle at a place with each line it holds of those here, and its place there, in the order of `hits`.
    let mut held: Vec<(usize, u32, usize)> = Vec::new();
    // The zoom 15 bundle each of `run.lines` follows, with that bundle's order where it last held the line.
    let mut follows: Vec<Option<(usize, &[u32])>> = vec![None; run.lines.len()];
    for (j, hits) in run.hits.iter().enumerate() {
        held.clear();
        for q in hits {
            let ch = q.chain as usize;
            let Ok(r) = usize::try_from(owners.owner_at(ch, q.chain_m)) else { continue };
            let line = tracks.chains[ch].line;
            if !held.iter().any(|h| h.0 == r && h.1 == line) {
                held.push((r, line, near.res.runs[r].place_near(owners.own_s_at(ch, q.chain_m))));
            }
        }
        let lines_in = |r: usize| held.iter().filter(|h| h.0 == r).count();
        here.clear();
        groups.clear();
        for (l, follow) in run.lines.iter().zip(&mut follows) {
            let fullest = held.iter().filter(|h| h.1 == l.line).map(|h| h.0).max_by_key(|&r| (lines_in(r), Reverse(r)));
            // It keeps its bundle where a track of it runs on in none for a while, or it would go over the others and back.
            // With no track in any, its own says where it lies.
            let runs_on = hits.iter().any(|q| {
                tracks.chains[q.chain as usize].line == l.line && owners.owner_at(q.chain as usize, q.chain_m) < 0
            });
            *follow = fullest.map(|r| follow.filter(|f| runs_on && lines_in(f.0) >= lines_in(r)).unwrap_or((r, &[])));
            if l.d_px[j].is_nan() {
                continue;
            }
            let group = follow.as_mut().map(|(r, order)| {
                if let Some(h) = held.iter().find(|h| h.0 == *r && h.1 == l.line) {
                    *order = near.orders[*r].lines_at(h.2);
                }
                groups.iter().position(|g| g.run == *r).unwrap_or_else(|| {
                    let at = held.iter().find(|h| h.0 == *r).expect("a followed bundle holds a line here").2;
                    let other = &near.res.runs[*r];
                    let way = if other.nx[at] * run.nx[j] + other.ny[at] * run.ny[j] > 0.0 { 1 } else { -1 };
                    groups.push(Group { run: *r, order: near.orders[*r].lines_at(at), way, sum: 0.0, count: 0.0 });
                    groups.len() - 1
                })
            });
            here.push(Carried { line: l.line, d: l.d_px[j], read: false, group, order: follow.map_or(&[], |f| f.1) });
        }
        for q in hits {
            let ch = q.chain as usize;
            let i = here.binary_search_by_key(&tracks.chains[ch].line, |l| l.line).expect("a member's line is here");
            here[i].read = true;
            let owner = usize::try_from(owners.owner_at(ch, q.chain_m)).ok();
            if let Some(g) = groups.iter_mut().find(|g| Some(g.run) == owner) {
                g.sum += q.d * px_u;
                g.count += 1.0;
            }
        }
        // Zoom 15 fills in the same gaps, so its bundle still lists a line whose track isn't read here.
        for l in here.iter_mut().filter(|l| !l.read) {
            l.group = groups.iter().position(|g| g.order.contains(&l.line));
        }
        let was = out.lines.last().map_or(&[][..], |v| v);
        let lines = carried_lines(&here, &groups, was, same_px, free);
        out.push(j, &lines);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    // docs/ui-map.md "High-speed track and lines sharing track"
    #[test]
    fn places_carried_order_has_no_circle() {
        let lone = |line, d, read| Carried { line, d, read, group: None, order: &[] };
        let order = [2, 1];
        let grouped = |line, d| Carried { line, d, read: true, group: Some(0), order: &order };

        // Lines 1 and 2 enter one bundle, 2 lower, where line 3 was between them the other way round. Its track isn't
        // read, so pair by pair 2 is below 1, 1 below 3 and 3 below 2.
        for (way, want) in [(1, [2, 1]), (-1, [1, 2])] {
            for free in [1, -1] {
                let group = Group { run: 0, order: &order, way, sum: 10.0, count: 2.0 };
                let v = carried_lines(&[grouped(1, 6.0), grouped(2, 4.0), lone(3, 5.0, false)], &[group], &[1, 3, 2], 1.0, free);
                assert!(v[..2] == want || v[1..] == want, "the bundle stays whole: {v:?}");
            }
        }
        // Two tracks cross beside the unread line 1, which goes with the one it was above.
        let v = carried_lines(&[lone(1, 0.0, false), lone(2, 0.0, true), lone(3, 9.0, true)], &[], &[3, 1, 2], 1.0, 1);
        assert_eq!(v, [2, 3, 1]);
        // Each is within a track of the next, and exactly on it: the order before stays.
        for step in [0.0, 0.8] {
            let v = carried_lines(&[1, 2, 3].map(|l| lone(l, l as f64 * step, true)), &[], &[3, 2, 1], 1.0, -1);
            assert_eq!(v, [3, 2, 1], "{step} px apart");
        }
    }
}

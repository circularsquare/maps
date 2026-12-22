//! Once-per-save track metrics (`wander`), parallel-strand splitting (`strands`), and
//! per-zoom bundle detection (`find_bundles`, `cluster`, `curve_of`, `smooth_weighted`, `strays`).

use std::collections::{BTreeMap, BTreeSet, HashMap};

use crate::track::frame::merc_k;

use super::near::{seg_cells, Chain, Grid, Hit, Tracks};
use super::{
    CLUSTER_EPS_PX, COS_MIN, FILL_PX, JOIN_STEP_M, LEAVE_REACH_PX,
    MIN_CHAIN_PX, MIN_RUN_PX, OWN_COS_MIN, OWN_LINK_PX, OWN_MAX_D_PX, REACH_PX, REFINE_MARGIN_M,
    SAME_TRACK_D_PX, SHORT_PX, SPINE_M, SPINE_PX, STRAND_EPS_M, STRAND_GAP_M, STRAND_MIN_M,
    STRAND_MORE_M, STRAND_REACH_M, STRAND_STEP_M, STRAND_STRIDE, STRAND_TOL_M, STRAY_MARGIN_PX,
    STRAY_MAX_M, STRAY_SEARCH_PX, TOL_PX, TWICE_MAX_D_M, TWICE_MAX_D_PX, TWICE_MAX_PX,
};

/// How much a chain turns to and fro (ground metres of length it is worth):
/// a bundle's centre is taken from its steadiest long track (`f.mjs` `wander`).
pub fn wander(chain: &Chain) -> f64 {
    let step_m = 25.0;
    if chain.tot_m < step_m * 2.0 {
        return 0.0;
    }
    let mut k = 0usize;
    let (mut px, mut py) = chain.pos_at(0.0, &mut k);
    let mut hs = Vec::new();
    let mut s_m = step_m;
    while s_m <= chain.tot_m {
        let (x, y) = chain.pos_at(s_m, &mut k);
        let dx = x - px;
        let dy = y - py;
        if dx.hypot(dy) > 1.0 {
            hs.push(dy.atan2(dx));
        }
        px = x;
        py = y;
        s_m += step_m;
    }
    if hs.len() < 2 {
        return 0.0;
    }
    let d: Vec<f64> = hs
        .windows(2)
        .map(|w| {
            let diff = w[1] - w[0];
            diff.sin().atan2(diff.cos())
        })
        .collect();
    let mut sum = 0.0;
    let mut i = 0;
    while i < d.len() {
        let end = (i + 8).min(d.len());
        let mut a = 0.0;
        let mut b = 0.0;
        for &x in &d[i..end] {
            a += x.abs();
            b += x;
        }
        sum += a - b.abs();
        i += 4;
    }
    sum * 200.0
}

/// Chain indices ordered from steadiest long track to shortest/most wandering.
pub fn chain_order(tracks: &Tracks) -> Vec<usize> {
    let ranks: Vec<f64> = tracks.chains.iter().map(|c| c.tot_m - wander(c)).collect();
    let mut order: Vec<usize> = (0..tracks.chains.len()).collect();
    order.sort_by(|&a, &b| ranks[b].total_cmp(&ranks[a]).then_with(|| a.cmp(&b)));
    order
}

/// Counts from running `strands`.
#[derive(Clone, Copy, Debug, Default)]
pub struct StrandsStats {
    pub split_chains: usize,
    pub questions: u64,
    pub hits: u64,
}

/// Open-addressed coarse spatial table for one `real_line`, recording whether a cell within
/// `reach_pad` of a segment is visited by 0, 1 (`chain + 1`), or >= 2 (`-1`) distinct chains.
struct SameLineGrid {
    keys: Vec<i64>,
    vals: Vec<i32>,
    cap: usize,
    mask: usize,
    used: usize,
    has_multi: bool,
}

impl SameLineGrid {
    fn new() -> Self {
        Self { keys: vec![0; 256], vals: vec![0; 256], cap: 256, mask: 255, used: 0, has_multi: false }
    }

    #[inline]
    fn key(cx: i64, cy: i64) -> i64 {
        (cx << 32) ^ (cy & 0xffff_ffff)
    }

    #[inline]
    fn hash(k: i64) -> usize {
        ((k as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32) as usize
    }

    fn reset(&mut self, min_cap: usize) {
        let cap = (min_cap * 2).max(256).next_power_of_two();
        if self.vals.len() < cap {
            self.keys.resize(cap, 0);
            self.vals.resize(cap, 0);
        }
        self.cap = cap;
        self.mask = cap - 1;
        self.vals[..cap].fill(0);
        self.used = 0;
        self.has_multi = false;
    }

    fn grow(&mut self) {
        let new_cap = self.cap * 2;
        let new_mask = new_cap - 1;
        let mut nk = vec![0i64; new_cap];
        let mut nv = vec![0i32; new_cap];
        for i in 0..self.cap {
            let v = self.vals[i];
            if v == 0 {
                continue;
            }
            let k = self.keys[i];
            let mut h = Self::hash(k) & new_mask;
            while nv[h] != 0 {
                h = (h + 1) & new_mask;
            }
            nk[h] = k;
            nv[h] = v;
        }
        self.keys = nk;
        self.vals = nv;
        self.cap = new_cap;
        self.mask = new_mask;
    }

    #[inline]
    fn insert(&mut self, cx: i64, cy: i64, tag: i32) {
        if self.used * 2 >= self.cap {
            self.grow();
        }
        let k = Self::key(cx, cy);
        let mut h = Self::hash(k) & self.mask;
        loop {
            let v = self.vals[h];
            if v == 0 {
                self.keys[h] = k;
                self.vals[h] = tag;
                self.used += 1;
                return;
            }
            if self.keys[h] == k {
                if v != -1 && v != tag {
                    self.vals[h] = -1;
                    self.has_multi = true;
                }
                return;
            }
            h = (h + 1) & self.mask;
        }
    }

    #[inline]
    fn has_other(&self, cx: i64, cy: i64, tag: i32) -> bool {
        let k = Self::key(cx, cy);
        let mut h = Self::hash(k) & self.mask;
        loop {
            let v = self.vals[h];
            if v == 0 {
                return false;
            }
            if self.keys[h] == k {
                return v == -1 || v != tag;
            }
            h = (h + 1) & self.mask;
        }
    }
}

/// A line shows once in a bundle, unless its two tracks belong to two groups of lines:
/// where a line between them has a track outside them too (two pairs side by side), or where
/// they go round others and then part for good. Then each track counts as a line of its own
/// (`real_line + k * STRAND_STRIDE`, `f.mjs` `strands`).
pub fn strands(tracks: &mut Tracks) -> StrandsStats {
    for s in &mut tracks.strokes {
        s.line = s.real_line;
    }
    for c in &mut tracks.chains {
        c.line = c.real_line;
    }
    if tracks.chains.len() < 2 {
        return StrandsStats::default();
    }

    let mut by_line: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
    for (c, ch) in tracks.chains.iter().enumerate() {
        by_line.entry(ch.real_line).or_default().push(c);
    }
    if by_line.values().all(|v| v.len() < 2) {
        return StrandsStats::default();
    }

    // 20 plane units ~ 15 m at mid-latitudes (6-9 squares per 45 m query); pad by worst-case k_at(y).
    let max_k = tracks.chains.iter().flat_map(|c| &c.y).fold(1.0_f64, |m, &y| m.max(merc_k(y)));
    let reach_pad = (STRAND_REACH_M + STRAND_TOL_M + STRAND_STEP_M) * max_k + 1.0;
    let inv_cell = 1.0 / reach_pad;

    let mut grid: Option<Grid> = None;
    let mut against: HashMap<usize, BTreeSet<usize>> = HashMap::new();
    let mut hits: Vec<Hit> = Vec::new();
    let mut stats = StrandsStats::default();
    let mut same_grid = SameLineGrid::new();

    for chs in by_line.values() {
        if chs.len() < 2 {
            continue;
        }
        let est_segs: usize = chs.iter().map(|&c| tracks.chains[c].x.len()).sum();
        same_grid.reset(est_segs * 4);
        for &c in chs {
            let ch = &tracks.chains[c];
            let tag = (c + 1) as i32;
            for i in 0..ch.x.len().saturating_sub(1) {
                seg_cells(ch.x[i], ch.y[i], ch.x[i + 1], ch.y[i + 1], reach_pad, reach_pad, |cx, cy| {
                    same_grid.insert(cx, cy, tag);
                });
            }
        }
        if !same_grid.has_multi {
            continue;
        }
        let grid_ref = grid.get_or_insert_with(|| Grid::new(tracks, 20.0, STRAND_STEP_M, STRAND_TOL_M * max_k));

        for &c in chs {
            let line = tracks.chains[c].real_line;
            let tag = (c + 1) as i32;
            let mut by: HashMap<usize, Vec<(f64, u8, f64)>> = HashMap::new();

            tracks.chains[c].for_each_sample(STRAND_STEP_M, true, |s_m, x, y, nx, ny| {
                let cx = (x * inv_cell).floor() as i64;
                let cy = (y * inv_cell).floor() as i64;
                if !same_grid.has_other(cx, cy, tag) {
                    return;
                }
                let k = merc_k(y);
                let reach = STRAND_REACH_M * k;
                let tol = STRAND_TOL_M * k;
                stats.questions += 1;
                grid_ref.crossing(x, y, nx, ny, reach, tol, &mut hits);
                stats.hits += hits.len() as u64;

                let mut twin: Option<(Hit, usize)> = None;
                for &q in &hits {
                    if q.c <= COS_MIN {
                        continue;
                    }
                    let q_ch = q.chain as usize;
                    let q_line = tracks.chains[q_ch].real_line;
                    if q_ch != c && q_line == line && q.d.abs() > STRAND_GAP_M * k {
                        if twin.is_none_or(|(b, _)| q.d.abs() < b.d.abs()) {
                            twin = Some((q, q_ch));
                        }
                    }
                }
                let Some((twin_hit, twin_ch)) = twin else { return };

                let lo = 0.0_f64.min(twin_hit.d);
                let hi = 0.0_f64.max(twin_hit.d);
                let span = hi - lo;
                let e = STRAND_EPS_M * k;

                let mut any_inside = false;
                let mut has_pair = false;
                for &q in &hits {
                    if q.c <= COS_MIN {
                        continue;
                    }
                    let q_line = tracks.chains[q.chain as usize].real_line;
                    if q_line == line || q.d <= lo + e || q.d >= hi - e {
                        continue;
                    }
                    any_inside = true;
                    for &r in &hits {
                        if r.c <= COS_MIN {
                            continue;
                        }
                        let r_line = tracks.chains[r.chain as usize].real_line;
                        if r_line != q_line {
                            continue;
                        }
                        if (r.d <= lo + e || r.d >= hi - e) && r.d > lo - span && r.d < hi + span {
                            has_pair = true;
                            break;
                        }
                    }
                    if has_pair {
                        break;
                    }
                }
                let kind = if !any_inside { 0 } else if has_pair { 2 } else { 1 };
                by.entry(twin_ch).or_default().push((s_m, kind, twin_hit.chain_m));
            });

            let near_n = (STRAND_MIN_M / STRAND_STEP_M).ceil() as usize;
            for (o, v) in by {
                let pair_m = v.iter().filter(|x| x.1 == 2).count() as f64 * STRAND_STEP_M;
                let mut part = false;
                let last = v.len() - 1;
                for &(end, way) in &[(0usize, -1isize), (last, 1isize)] {
                    let (s_m, _, j_m) = v[end];
                    let near = if way < 0 {
                        &v[..near_n.min(v.len())]
                    } else {
                        &v[v.len().saturating_sub(near_n)..]
                    };
                    let inside_cnt = near.iter().filter(|x| x.1 != 0).count();
                    let more_c = if way > 0 { tracks.chains[c].tot_m - s_m } else { s_m };
                    let ref_i = (end as isize - way * 3).clamp(0, last as isize) as usize;
                    let w = if v[ref_i].2 < j_m { 1isize } else { -1isize };
                    let more_o = if w > 0 { tracks.chains[o].tot_m - j_m } else { j_m };
                    if inside_cnt * 2 > near.len() && more_c > STRAND_MORE_M && more_o > STRAND_MORE_M {
                        part = true;
                    }
                }
                if pair_m > STRAND_MIN_M || part {
                    against.entry(c).or_default().insert(o);
                    against.entry(o).or_default().insert(c);
                }
            }
        }
    }

    let mut order: Vec<usize> = against.keys().copied().collect();
    order.sort_by(|&a, &b| {
        tracks.chains[b]
            .tot_m
            .total_cmp(&tracks.chains[a].tot_m)
            .then_with(|| a.cmp(&b))
    });

    let mut assigned: HashMap<usize, u32> = HashMap::new();
    for c in order {
        let mut used = BTreeSet::new();
        for &o in &against[&c] {
            if let Some(&k) = assigned.get(&o) {
                used.insert(k);
            }
        }
        let mut k = 0u32;
        while used.contains(&k) {
            k += 1;
        }
        assigned.insert(c, k);
        if k > 0 {
            stats.split_chains += 1;
            let new_line = tracks.chains[c].real_line + k * STRAND_STRIDE;
            tracks.chains[c].line = new_line;
            for &(si, _) in &tracks.chains[c].parts {
                tracks.strokes[si].line = new_line;
            }
        }
    }
    stats
}

/// The first of the rising `v` at or past `s`. A chain read in order passes the last answer, `near`, and is seldom far.
fn first_from(v: &[f64], s: f64, near: Option<usize>) -> usize {
    const STEPS: usize = 4;
    if let Some(mut i) = near.map(|i| i.min(v.len())) {
        for _ in 0..STEPS {
            if i > 0 && v[i - 1] >= s {
                i -= 1;
            } else if i < v.len() && v[i] < s {
                i += 1;
            } else {
                return i;
            }
        }
    }
    v.partition_point(|&v| v < s)
}

/// Length-weighted triangular smoothing over possibly uneven track positions `s_m`, with reflected
/// ends so endpoints stay fixed (`f.mjs` `smooth`, generalized to uneven steps).
#[inline(never)]
pub fn smooth_weighted(v: &[f64], s_m: &[f64], r_m: f64) -> Vec<f64> {
    let n = v.len();
    if n < 3 || r_m <= 1e-9 {
        return v.to_vec();
    }
    let s0 = s_m[0];
    let s_end = s_m[n - 1];
    let mut seg_w = vec![0.0; n];
    seg_w[0] = (s_m[1] - s_m[0]).max(1e-9);
    for i in 1..n - 1 {
        seg_w[i] = (0.5 * (s_m[i + 1] - s_m[i - 1])).max(1e-9);
    }
    seg_w[n - 1] = (s_m[n - 1] - s_m[n - 2]).max(1e-9);

    let mut out = vec![0.0; n];
    let mut lo = 0usize;
    let mut hi = 0usize;
    for k in 0..n {
        let sk = s_m[k];
        let q = r_m.min((sk - s0).max(s_end - sk));
        if q <= 1e-9 {
            out[k] = v[k];
            continue;
        }
        while lo < k && sk - s_m[lo] >= q {
            lo += 1;
        }
        while lo > 0 && sk - s_m[lo - 1] < q {
            lo -= 1;
        }
        while hi + 1 < n && s_m[hi + 1] - sk < q {
            hi += 1;
        }
        while hi > k && s_m[hi] - sk >= q {
            hi -= 1;
        }

        let mut num = 0.0;
        let mut den = 0.0;
        for i in lo..=hi {
            let w = (1.0 - (s_m[i] - sk).abs() / q) * seg_w[i];
            num += w * v[i];
            den += w;
        }
        if sk - s0 < q {
            let rem = q - (sk - s0);
            for i in 1..n {
                let d_end = s_m[i] - s0;
                if d_end >= rem {
                    break;
                }
                let dist = (sk - s0) + d_end;
                let w = (1.0 - dist / q) * seg_w[i];
                num += w * (2.0 * v[0] - v[i]);
                den += w;
            }
        }
        if s_end - sk < q {
            let rem = q - (s_end - sk);
            for i in (0..n - 1).rev() {
                let d_end = s_end - s_m[i];
                if d_end >= rem {
                    break;
                }
                let dist = (s_end - sk) + d_end;
                let w = (1.0 - dist / q) * seg_w[i];
                num += w * (2.0 * v[n - 1] - v[i]);
                den += w;
            }
        }
        out[k] = if den > 0.0 { num / den } else { v[k] };
    }
    out
}

/// Smoothed spine of a leading chain at `fine_step_m` spacing (`f.mjs` `curveOf`).
#[derive(Clone, Debug)]
pub struct Curve {
    pub s_m: Vec<f64>,
    pub x: Vec<f64>,
    pub y: Vec<f64>,
    pub nx: Vec<f64>,
    pub ny: Vec<f64>,
}

impl Curve {
    /// Sample and double-smooth `chain` at `fine_step_m` ground metres (`s0_offset_m` shifts the
    /// starting phase for half-step yardstick checks).
    pub fn of_chain(chain: &Chain, fine_step_m: f64, px_u: f64, s0_offset_m: f64) -> Curve {
        let mut s_m = Vec::new();
        let mut rx = Vec::new();
        let mut ry = Vec::new();
        if chain.tot_m <= 1e-6 || fine_step_m <= 0.0 {
            return Curve { s_m, x: rx, y: ry, nx: Vec::new(), ny: Vec::new() };
        }
        let cap = (chain.tot_m / fine_step_m).ceil() as usize + 2;
        s_m.reserve(cap);
        rx.reserve(cap);
        ry.reserve(cap);
        let mut cursor = 0usize;
        let mut s = s0_offset_m.clamp(0.0, chain.tot_m);
        loop {
            let cur = s.min(chain.tot_m);
            let (px, py) = chain.pos_at(cur, &mut cursor);
            s_m.push(cur);
            rx.push(px);
            ry.push(py);
            if cur >= chain.tot_m - 1e-9 {
                break;
            }
            s += fine_step_m;
            if s > chain.tot_m && chain.tot_m - cur < 1e-6 {
                break;
            }
        }
        let n = s_m.len();
        if n < 2 {
            return Curve { s_m, x: rx, y: ry, nx: vec![0.0; n], ny: vec![0.0; n] };
        }
        let mid_y = ry[n / 2];
        let per_m = (px_u * merc_k(mid_y)).max(1e-9);
        let r_m = (SPINE_PX / per_m).max(SPINE_M);
        let sx = smooth_weighted(&smooth_weighted(&rx, &s_m, r_m), &s_m, r_m);
        let sy = smooth_weighted(&smooth_weighted(&ry, &s_m, r_m), &s_m, r_m);
        let mut nx = vec![0.0; n];
        let mut ny = vec![0.0; n];
        for k in 0..n {
            let a = k.saturating_sub(1);
            let b = (k + 1).min(n - 1);
            let dx = sx[b] - sx[a];
            let dy = sy[b] - sy[a];
            let h = dx.hypot(dy);
            if h > 1e-12 {
                nx[k] = -dy / h;
                ny[k] = dx / h;
            }
        }
        Curve { s_m, x: sx, y: sy, nx, ny }
    }

    /// Interpolated `(x, y, nx, ny)` at ground distance `s` along the smoothed curve.
    pub fn pos_norm_at_m(&self, s: f64) -> (f64, f64, f64, f64) {
        let n = self.s_m.len();
        if n == 0 {
            return (0.0, 0.0, 0.0, 0.0);
        }
        if s <= self.s_m[0] || n == 1 {
            return (self.x[0], self.y[0], self.nx[0], self.ny[0]);
        }
        if s >= self.s_m[n - 1] {
            return (self.x[n - 1], self.y[n - 1], self.nx[n - 1], self.ny[n - 1]);
        }
        let idx = self.s_m.partition_point(|&v| v < s).saturating_sub(1).min(n - 2);
        let a = self.s_m[idx];
        let b = self.s_m[idx + 1];
        let f = if b > a { ((s - a) / (b - a)).clamp(0.0, 1.0) } else { 0.0 };
        let x = self.x[idx] + (self.x[idx + 1] - self.x[idx]) * f;
        let y = self.y[idx] + (self.y[idx + 1] - self.y[idx]) * f;
        let nx = self.nx[idx] + (self.nx[idx + 1] - self.nx[idx]) * f;
        let ny = self.ny[idx] + (self.ny[idx + 1] - self.ny[idx]) * f;
        let h = nx.hypot(ny);
        if h > 1e-12 {
            (x, y, nx / h, ny / h)
        } else {
            (x, y, self.nx[idx], self.ny[idx])
        }
    }
}

/// Parameters for one zoom's bundle pass.
#[derive(Clone, Copy, Debug)]
pub struct BundleParams {
    pub zoom: f64,
    pub px_u: f64,
    /// Slot pitch per line in a bundle (px), passed in by the caller (e.g. `BAND_SHARE * lineRampPx`).
    pub slot_w_px: f64,
    /// A line's full width, which it has where it is in no bundle (px).
    pub lone_w_px: f64,
    pub fine_step_m: f64,
    pub far_step_m: f64,
    pub sideways_tol_m: f64,
    pub s0_offset_m: f64,
    /// Its bundles keep `Run.far`: only the layout that decides the orders reads it.
    pub keeps_far: bool,
}

/// Per-line offset and slot width profile along a bundle (`Run`).
#[derive(Clone, Debug)]
pub struct RunLine {
    pub line: u32,
    /// Signed offset left of the bundle spine at each sampled place (px, `NaN` when absent).
    pub d_px: Vec<f64>,
    /// Slot pitch in the bundle at each sampled place (px, `NaN` when absent).
    pub w_px: Vec<f64>,
}

/// One contiguous bundle along a leading chain (`f.mjs` `R`).
#[derive(Clone, Debug)]
pub struct Run {
    pub id: usize,
    pub lead: usize,
    /// Ground metres along the leading chain for each sampled place `0..n`.
    pub s_m: Vec<f64>,
    /// Spine position and unit normal at each sampled place `0..n` (plane units).
    pub x: Vec<f64>,
    pub y: Vec<f64>,
    pub nx: Vec<f64>,
    pub ny: Vec<f64>,
    /// Fine spine along `[s_m[0], s_m[n-1]]` so midpoints between far places follow the track's curve.
    pub spine_s_m: Vec<f64>,
    pub spine_x: Vec<f64>,
    pub spine_y: Vec<f64>,
    pub spine_nx: Vec<f64>,
    pub spine_ny: Vec<f64>,
    /// Member chain indices (sorted) at each sampled place `0..n`.
    pub mem: Vec<Vec<usize>>,
    /// Where the members' tracks lie at each sampled place `0..n`.
    pub hits: Vec<Vec<Hit>>,
    /// Per-line profiles (sorted by `line`).
    pub lines: Vec<RunLine>,
    /// Ground metres along the leading chain for `far` (includes already-asked places past both ends
    /// of the run, out to `LEAVE_REACH_PX`, so `order` never asks again). Empty without `BundleParams::keeps_far`.
    pub far_s_m: Vec<f64>,
    /// `PURE` neighbour hits seen at each place in `far_s_m` (including owned tracks).
    pub far: Vec<Vec<Hit>>,
    /// Index in `far` corresponding to `s_m[0]`.
    pub far_j0: usize,
}

impl Run {
    /// Length of this bundle along its leading chain in ground metres.
    pub fn len_m(&self) -> f64 {
        if self.s_m.len() < 2 {
            0.0
        } else {
            self.s_m[self.s_m.len() - 1] - self.s_m[0]
        }
    }

    /// px per ground metre at the bundle's mid latitude.
    pub fn per_m(&self, px_u: f64) -> f64 {
        (px_u * merc_k(0.5 * (self.y[0] + self.y[self.y.len() - 1]))).max(1e-9)
    }

    /// Index of the sampled place nearest ground distance `s` along the leading chain.
    pub fn place_near(&self, s: f64) -> usize {
        self.place_from(s, None)
    }

    /// `place_near`, looked for from the place `near`.
    pub fn place_from(&self, s: f64, near: Option<usize>) -> usize {
        let last = self.s_m.len() - 1;
        let j = first_from(&self.s_m, s, near).min(last);
        if j > 0 && s - self.s_m[j - 1] <= self.s_m[j] - s { j - 1 } else { j }
    }

    /// Interpolated fine spine `(x, y, nx, ny)` at ground distance `s` along the leading chain.
    pub fn spine_at_m(&self, s: f64) -> (f64, f64, f64, f64) {
        self.spine_on(self.spine_from(s, None), s)
    }

    /// The first spine point at or past `s`, looked for from `near`.
    pub fn spine_from(&self, s: f64, near: Option<usize>) -> usize {
        first_from(&self.spine_s_m, s, near)
    }

    /// `spine_at_m`, where `next` is `spine_from` there.
    pub fn spine_on(&self, next: usize, s: f64) -> (f64, f64, f64, f64) {
        let n = self.spine_s_m.len();
        if n == 0 {
            return (0.0, 0.0, 0.0, 0.0);
        }
        if s <= self.spine_s_m[0] || n == 1 {
            return (self.spine_x[0], self.spine_y[0], self.spine_nx[0], self.spine_ny[0]);
        }
        if s >= self.spine_s_m[n - 1] {
            return (
                self.spine_x[n - 1],
                self.spine_y[n - 1],
                self.spine_nx[n - 1],
                self.spine_ny[n - 1],
            );
        }
        let idx = next.saturating_sub(1).min(n - 2);
        let a = self.spine_s_m[idx];
        let b = self.spine_s_m[idx + 1];
        let f = if b > a { ((s - a) / (b - a)).clamp(0.0, 1.0) } else { 0.0 };
        let x = self.spine_x[idx] + (self.spine_x[idx + 1] - self.spine_x[idx]) * f;
        let y = self.spine_y[idx] + (self.spine_y[idx + 1] - self.spine_y[idx]) * f;
        let nx = self.spine_nx[idx] + (self.spine_nx[idx + 1] - self.spine_nx[idx]) * f;
        let ny = self.spine_ny[idx] + (self.spine_ny[idx + 1] - self.spine_ny[idx]) * f;
        let h = nx.hypot(ny);
        if h > 1e-12 {
            (x, y, nx / h, ny / h)
        } else {
            (x, y, self.spine_nx[idx], self.spine_ny[idx])
        }
    }

    /// Bundle middle `(x, y)` in plane units at ground distance `s` along the leading chain, read
    /// from the fine spine plus interpolated member offset (never a straight line between far places).
    pub fn mid_at_m(&self, s: f64, px_u: f64) -> Option<(f64, f64)> {
        let n = self.s_m.len();
        if n == 0 || s < self.s_m[0] - 1e-6 || s > self.s_m[n - 1] + 1e-6 {
            return None;
        }
        let j = self.s_m.partition_point(|&v| v < s).saturating_sub(1).min(n.saturating_sub(2));
        let j_next = (j + 1).min(n - 1);
        let f = if j_next > j && self.s_m[j_next] > self.s_m[j] {
            ((s - self.s_m[j]) / (self.s_m[j_next] - self.s_m[j])).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let mut sum = 0.0;
        let mut cnt = 0usize;
        for rl in &self.lines {
            let da = rl.d_px[j];
            let db = rl.d_px[j_next];
            if !da.is_nan() && !db.is_nan() {
                sum += da + (db - da) * f;
                cnt += 1;
            } else if !da.is_nan() && f < 0.5 {
                sum += da;
                cnt += 1;
            } else if !db.is_nan() && f >= 0.5 {
                sum += db;
                cnt += 1;
            }
        }
        if cnt == 0 {
            return None;
        }
        let mid_d_plane = (sum / cnt as f64) / px_u;
        let (sx, sy, snx, sny) = self.spine_at_m(s);
        Some((sx + snx * mid_d_plane, sy + sny * mid_d_plane))
    }

    /// Active member lines (sorted `u32` line IDs) at ground distance `s` along the leading chain.
    pub fn lines_at_m(&self, s: f64) -> Vec<u32> {
        let n = self.s_m.len();
        if n == 0 || s < self.s_m[0] - 1e-6 || s > self.s_m[n - 1] + 1e-6 {
            return Vec::new();
        }
        let j = self.place_near(s);
        self.lines.iter().filter(|rl| !rl.d_px[j].is_nan()).map(|rl| rl.line).collect()
    }
}

/// Per-chain ownership map at `step_m` resolution: every place is owned by at most one `Run`.
#[derive(Clone, Debug)]
pub struct OwnerMap {
    pub step_m: f64,
    pub base: Vec<usize>,
    pub len: Vec<usize>,
    /// `-1` when unowned, else `run_id as i32`.
    pub owner: Vec<i32>,
    /// Ground metres along the owning `Run`'s leading chain where this chain slot sits.
    pub own_s: Vec<f64>,
}

impl OwnerMap {
    pub fn new(tracks: &Tracks, step_m: f64) -> OwnerMap {
        let mut base = Vec::with_capacity(tracks.chains.len());
        let mut len = Vec::with_capacity(tracks.chains.len());
        let mut total = 0usize;
        for ch in &tracks.chains {
            base.push(total);
            let n = if step_m > 0.0 {
                (ch.tot_m / step_m).round() as usize + 1
            } else {
                1
            };
            len.push(n);
            total += n;
        }
        OwnerMap {
            step_m,
            base,
            len,
            owner: vec![-1; total],
            own_s: vec![0.0; total],
        }
    }

    #[inline]
    pub fn slot(&self, chain: usize, chain_m: f64) -> usize {
        let n = self.len[chain];
        if n <= 1 || self.step_m <= 0.0 {
            return 0;
        }
        ((chain_m / self.step_m).round() as isize).clamp(0, (n - 1) as isize) as usize
    }

    #[inline]
    pub fn owner_at(&self, chain: usize, chain_m: f64) -> i32 {
        let s = self.slot(chain, chain_m);
        self.owner[self.base[chain] + s]
    }

    /// Ground metres along the owning `Run`'s leading chain, linearly interpolated between adjacent
    /// slots of the same owner.
    #[inline]
    pub fn own_s_at(&self, chain: usize, chain_m: f64) -> f64 {
        let n = self.len[chain];
        if n <= 1 || self.step_m <= 0.0 {
            return self.own_s[self.base[chain]];
        }
        let u = (chain_m / self.step_m).clamp(0.0, (n - 1) as f64);
        let s0 = (u.floor() as usize).min(n - 1);
        let s1 = (s0 + 1).min(n - 1);
        let b = self.base[chain];
        let o0 = self.owner[b + s0];
        let o1 = self.owner[b + s1];
        if o0 >= 0 && o0 == o1 {
            let f = u - s0 as f64;
            self.own_s[b + s0] + (self.own_s[b + s1] - self.own_s[b + s0]) * f
        } else {
            let s = self.slot(chain, chain_m);
            self.own_s[b + s]
        }
    }

    #[inline]
    pub fn is_owned(&self, chain: usize, chain_m: f64) -> bool {
        self.owner_at(chain, chain_m) >= 0
    }

    pub fn has_unowned(&self, chain: usize) -> bool {
        let b = self.base[chain];
        let e = b + self.len[chain];
        self.owner[b..e].iter().any(|&o| o < 0)
    }

    /// Claim `(chain, slot)` for `run_id` at leading-chain ground distance `s_m` only if currently
    /// unowned; returns whether it was claimed.
    #[inline]
    fn claim_slot(&mut self, chain: usize, slot: usize, run_id: i32, s_m: f64) -> bool {
        let idx = self.base[chain] + slot;
        if self.owner[idx] < 0 {
            self.owner[idx] = run_id;
            self.own_s[idx] = s_m;
            true
        } else {
            false
        }
    }
}

/// Counts from one zoom's `find_bundles` pass.
#[derive(Clone, Copy, Debug, Default)]
pub struct BundleStats {
    pub questions: u64,
    pub places: u64,
    pub bundles: usize,
    pub bundle_km: f64,
    pub total_lines_in_bundles: usize,
}

/// Output of `find_bundles` for one zoom.
#[derive(Clone, Debug)]
pub struct BundleResult {
    pub runs: Vec<Run>,
    pub owners: OwnerMap,
    pub stats: BundleStats,
}

#[derive(Clone, Copy)]
struct ClusterGroup {
    id: u32,
    c: f64,
    w: f64,
    min_key: (u32, u32, i64),
}

struct ClusterScratch {
    groups: Vec<ClusterGroup>,
    group_of: Vec<u32>,
    /// Each line of a group, and the sum and count of its tracks' offsets.
    by_line: Vec<(u32, f64, u32)>,
}

impl ClusterScratch {
    fn new() -> Self {
        Self { groups: Vec::new(), group_of: Vec::new(), by_line: Vec::new() }
    }

    /// Merge tracks whose lines would overlap, over and over until none do (`f.mjs` `cluster`). A line by itself is
    /// `lone_w_px` wide, and lines side by side `slot_w_px` each.
    /// Appends sorted, deduplicated member chain indices of the cluster containing `own_idx` into `out_pool`
    /// and returns `(start, end)` in `out_pool`.
    fn run(
        &mut self,
        hits: &[Hit],
        own_idx: usize,
        tracks: &Tracks,
        params: &BundleParams,
        out_pool: &mut Vec<usize>,
    ) -> (u32, u32) {
        let px_u = params.px_u;
        self.groups.clear();
        self.group_of.clear();
        for (idx, h) in hits.iter().enumerate() {
            let id = idx as u32;
            self.group_of.push(id);
            self.groups.push(ClusterGroup {
                id,
                c: h.d * px_u,
                w: params.lone_w_px,
                min_key: (h.chain, h.stroke, (h.chain_m * 1000.0).round() as i64),
            });
        }

        loop {
            self.groups.sort_unstable_by(|a, b| a.c.total_cmp(&b.c).then_with(|| a.min_key.cmp(&b.min_key)));
            let mut merged = false;
            for i in 0..self.groups.len().saturating_sub(1) {
                if self.groups[i + 1].c - self.groups[i].c
                    < 0.5 * (self.groups[i].w + self.groups[i + 1].w) - CLUSTER_EPS_PX
                {
                    let right = self.groups.remove(i + 1);
                    let left = &mut self.groups[i];
                    let keep_id = left.id;
                    let drop_id = right.id;
                    if right.min_key < left.min_key {
                        left.min_key = right.min_key;
                    }
                    self.by_line.clear();
                    for (hi, gid) in self.group_of.iter_mut().enumerate() {
                        if *gid == drop_id {
                            *gid = keep_id;
                        }
                        if *gid == keep_id {
                            let h = &hits[hi];
                            let line = tracks.chains[h.chain as usize].line;
                            let d_px = h.d * px_u;
                            if let Some(entry) = self.by_line.iter_mut().find(|e| e.0 == line) {
                                entry.1 += d_px;
                                entry.2 += 1;
                            } else {
                                self.by_line.push((line, d_px, 1));
                            }
                        }
                    }
                    let lines = self.by_line.len() as f64;
                    left.c = self.by_line.iter().map(|&(_, d_sum, cnt)| d_sum / f64::from(cnt)).sum::<f64>() / lines;
                    left.w = if self.by_line.len() == 1 { params.lone_w_px } else { lines * params.slot_w_px };
                    merged = true;
                    break;
                }
            }
            if !merged {
                break;
            }
        }

        let start = out_pool.len() as u32;
        let own_gid = self.group_of[own_idx];
        for (hi, &gid) in self.group_of.iter().enumerate() {
            if gid == own_gid {
                out_pool.push(hits[hi].chain as usize);
            }
        }
        let slice = &mut out_pool[start as usize..];
        slice.sort_unstable();
        let mut write = 0usize;
        for read in 0..slice.len() {
            if write == 0 || slice[read] != slice[write - 1] {
                slice[write] = slice[read];
                write += 1;
            }
        }
        out_pool.truncate(start as usize + write);
        (start, out_pool.len() as u32)
    }
}

/// Compact per-queried-place indices into chain-level flat arenas (reused across chains).
#[derive(Clone, Copy, Default)]
struct PlaceSlot {
    has_own: bool,
    mem_lo: u32,
    mem_hi: u32,
    items_lo: u32,
    items_hi: u32,
    seen_lo: u32,
    seen_hi: u32,
}

#[derive(Clone, Copy)]
struct SampledPlace {
    s_m: f64,
    x: f64,
    y: f64,
    nx: f64,
    ny: f64,
    eval_idx: usize,
}

#[derive(Default)]
struct ChainArenas {
    evals: Vec<PlaceSlot>,
    slot_of: Vec<i32>,
    far_idx: Vec<usize>,
    need_fine: Vec<bool>,
    sampled: Vec<SampledPlace>,
    next_sampled: Vec<SampledPlace>,
    mem_pool: Vec<usize>,
    items_pool: Vec<Hit>,
    seen_pool: Vec<Hit>,
    raw_hits: Vec<Hit>,
    cluster_hits: Vec<Hit>,
}

impl ChainArenas {
    fn reset(&mut self, n_fine: usize) {
        self.evals.clear();
        self.slot_of.clear();
        self.slot_of.resize(n_fine, -1);
        self.far_idx.clear();
        self.need_fine.clear();
        self.sampled.clear();
        self.next_sampled.clear();
        self.mem_pool.clear();
        self.items_pool.clear();
        self.seen_pool.clear();
    }
}

fn places_differ_or_moved(
    ea: PlaceSlot,
    eb: PlaceSlot,
    ya: f64,
    yb: f64,
    arenas: &ChainArenas,
    sideways_tol_m: f64,
) -> bool {
    let mem_a = &arenas.mem_pool[ea.mem_lo as usize..ea.mem_hi as usize];
    let mem_b = &arenas.mem_pool[eb.mem_lo as usize..eb.mem_hi as usize];
    if ea.has_own != eb.has_own || mem_a != mem_b {
        return true;
    }
    if mem_a.is_empty() {
        return false;
    }
    let items_a = &arenas.items_pool[ea.items_lo as usize..ea.items_hi as usize];
    let items_b = &arenas.items_pool[eb.items_lo as usize..eb.items_hi as usize];
    let k_a = merc_k(ya);
    let k_b = merc_k(yb);
    for &m in mem_a {
        let Some(ha) = nearest_hit_for_chain(items_a, m) else { return true };
        let Some(hb) = nearest_hit_for_chain(items_b, m) else { return true };
        if (ha.d / k_a - hb.d / k_b).abs() > sideways_tol_m {
            return true;
        }
    }
    false
}

fn nearest_hit_for_chain(items: &[Hit], chain: usize) -> Option<Hit> {
    let mut best: Option<Hit> = None;
    for &q in items {
        if q.chain as usize == chain {
            if best.is_none_or(|b| {
                let diff = q.d.abs() - b.d.abs();
                diff < -1e-12 || (diff.abs() <= 1e-12 && q.chain_m < b.chain_m)
            }) {
                best = Some(q);
            }
        }
    }
    best
}

#[allow(clippy::too_many_arguments)]
fn eval_place_at(
    c: usize,
    x: f64,
    y: f64,
    nx: f64,
    ny: f64,
    reach: f64,
    tol: f64,
    tracks: &Tracks,
    grid: &Grid,
    owners: &OwnerMap,
    params: &BundleParams,
    scratch: &mut ClusterScratch,
    arenas: &mut ChainArenas,
    stats: &mut BundleStats,
) -> usize {
    stats.questions += 1;
    grid.crossing(x, y, nx, ny, reach, tol, &mut arenas.raw_hits);

    let seen_lo = arenas.seen_pool.len() as u32;
    arenas.seen_pool.extend_from_slice(&arenas.raw_hits);
    let seen_hi = arenas.seen_pool.len() as u32;

    let items_lo = arenas.items_pool.len() as u32;
    for &q in &arenas.raw_hits {
        if !owners.is_owned(q.chain as usize, q.chain_m) {
            arenas.items_pool.push(q);
        }
    }
    let items_hi = arenas.items_pool.len() as u32;
    let items = &arenas.items_pool[items_lo as usize..items_hi as usize];

    let mut own: Option<usize> = None;
    for (idx, &q) in items.iter().enumerate() {
        if q.chain as usize == c && q.c > OWN_COS_MIN {
            if own.is_none_or(|bi| {
                let b = items[bi];
                let diff = q.d.abs() - b.d.abs();
                diff < -1e-12 || (diff.abs() <= 1e-12 && q.chain_m < b.chain_m)
            }) {
                own = Some(idx);
            }
        }
    }

    let slot = if let Some(own_item_idx) = own {
        let own_hit = items[own_item_idx];
        if (own_hit.d * params.px_u).abs() <= OWN_MAX_D_PX {
            arenas.cluster_hits.clear();
            let mut own_in_cluster = 0usize;
            for (idx, &q) in items.iter().enumerate() {
                if idx == own_item_idx {
                    own_in_cluster = arenas.cluster_hits.len();
                    arenas.cluster_hits.push(q);
                } else if q.c > COS_MIN {
                    arenas.cluster_hits.push(q);
                }
            }
            let (mem_lo, mem_hi) = scratch.run(
                &arenas.cluster_hits,
                own_in_cluster,
                tracks,
                params,
                &mut arenas.mem_pool,
            );
            PlaceSlot { has_own: true, mem_lo, mem_hi, items_lo, items_hi, seen_lo, seen_hi }
        } else {
            PlaceSlot { has_own: false, mem_lo: 0, mem_hi: 0, items_lo, items_hi, seen_lo, seen_hi }
        }
    } else {
        PlaceSlot { has_own: false, mem_lo: 0, mem_hi: 0, items_lo, items_hi, seen_lo, seen_hi }
    };

    let idx = arenas.evals.len();
    arenas.evals.push(slot);
    idx
}

#[allow(clippy::too_many_arguments)]
fn eval_place_into(
    c: usize,
    fk: usize,
    curve: &Curve,
    reach: f64,
    tol: f64,
    tracks: &Tracks,
    grid: &Grid,
    owners: &OwnerMap,
    params: &BundleParams,
    scratch: &mut ClusterScratch,
    arenas: &mut ChainArenas,
    stats: &mut BundleStats,
) -> usize {
    let idx = eval_place_at(
        c,
        curve.x[fk],
        curve.y[fk],
        curve.nx[fk],
        curve.ny[fk],
        reach,
        tol,
        tracks,
        grid,
        owners,
        params,
        scratch,
        arenas,
        stats,
    );
    arenas.slot_of[fk] = idx as i32;
    idx
}

/// Find bundles along `chain_list` for one zoom, using adaptive far/fine sampling ("places by need")
/// with bisection to `JOIN_STEP_M` at membership/sideways changes and `PURE` neighbour reads
/// (`f.mjs` `bundles`, `addRun`, `strays`).
pub fn find_bundles(
    tracks: &Tracks,
    chain_list: &[usize],
    grid: &Grid,
    params: &BundleParams,
) -> BundleResult {
    let mut owners = OwnerMap::new(tracks, JOIN_STEP_M);
    let mut runs: Vec<Run> = Vec::new();
    let mut stats = BundleStats::default();

    // Precompute per-chain tie ground positions and endpoint tie flags from `tracks.ties`.
    let mut tie_ms: Vec<Vec<f64>> = vec![Vec::new(); tracks.chains.len()];
    let mut has_tie_start = vec![false; tracks.chains.len()];
    let mut has_tie_end = vec![false; tracks.chains.len()];
    for t in &tracks.ties {
        for &(s_idx, end) in &[(t.a_stroke, t.a_end), (t.b_stroke, t.b_end)] {
            let s = &tracks.strokes[s_idx];
            let ch = s.chain as usize;
            let s_m = s.chain_off_m
                + if (end == 0) == (s.chain_dir > 0) { 0.0 } else { s.tot_m };
            tie_ms[ch].push(s_m);
            if s_m <= 1e-3 {
                has_tie_start[ch] = true;
            }
            if s_m >= tracks.chains[ch].tot_m - 1e-3 {
                has_tie_end[ch] = true;
            }
        }
    }
    for v in &mut tie_ms {
        v.sort_by(f64::total_cmp);
    }

    let reach = REACH_PX / params.px_u;
    let tol = TOL_PX / params.px_u;
    let far_stride = if params.fine_step_m > 0.0 {
        ((params.far_step_m / params.fine_step_m).round() as usize).max(1)
    } else {
        1
    };

    let mut scratch = ClusterScratch::new();
    let mut arenas = ChainArenas::default();
    let mut mem: Vec<Vec<usize>> = Vec::new();
    let mut has_own: Vec<bool> = Vec::new();
    let mut all_chains: Vec<usize> = Vec::new();
    let mut touched_chains: BTreeSet<usize> = BTreeSet::new();

    for &c in chain_list {
        let chain = &tracks.chains[c];
        if chain.x.is_empty() || !owners.has_unowned(c) {
            continue;
        }
        let mid_y = chain.y[chain.y.len() / 2];
        let per_m = (params.px_u * merc_k(mid_y)).max(1e-9);
        if chain.tot_m * per_m < MIN_CHAIN_PX {
            continue;
        }

        let curve = Curve::of_chain(chain, params.fine_step_m, params.px_u, params.s0_offset_m);
        let n_fine = curve.s_m.len();
        if n_fine < 2 {
            continue;
        }

        arenas.reset(n_fine);
        let mut k = 0usize;
        while k < n_fine {
            arenas.far_idx.push(k);
            if k + far_stride >= n_fine {
                break;
            }
            k += far_stride;
        }
        if *arenas.far_idx.last().unwrap() != n_fine - 1 {
            arenas.far_idx.push(n_fine - 1);
        }

        // 1. Ask at the far places.
        let n_far = arenas.far_idx.len();
        for fi in 0..n_far {
            let fk = arenas.far_idx[fi];
            eval_place_into(
                c,
                fk,
                &curve,
                reach,
                tol,
                tracks,
                grid,
                &owners,
                params,
                &mut scratch,
                &mut arenas,
                &mut stats,
            );
        }

        // 2. Decide which stretches need fine places (between triggered far places and +/- 200 m).
        if far_stride > 1 {
            arenas.need_fine.resize(n_fine, false);
            let mark_range = |s_lo: f64, s_hi: f64, flags: &mut [bool]| {
                let i0 = curve.s_m.partition_point(|&v| v < s_lo);
                let i1 = curve.s_m.partition_point(|&v| v <= s_hi);
                for f in &mut flags[i0..i1.min(n_fine)] {
                    *f = true;
                }
            };

            let e0 = arenas.evals[arenas.slot_of[0] as usize];
            if e0.mem_hi - e0.mem_lo >= 2 {
                mark_range(0.0, curve.s_m[0] + REFINE_MARGIN_M, &mut arenas.need_fine);
            }
            let e_last = arenas.evals[arenas.slot_of[n_fine - 1] as usize];
            if e_last.mem_hi - e_last.mem_lo >= 2 {
                mark_range(
                    (curve.s_m[n_fine - 1] - REFINE_MARGIN_M).max(0.0),
                    curve.s_m[n_fine - 1],
                    &mut arenas.need_fine,
                );
            }

            for fi in 0..n_far.saturating_sub(1) {
                let ka = arenas.far_idx[fi];
                let kb = arenas.far_idx[fi + 1];
                let ea = arenas.evals[arenas.slot_of[ka] as usize];
                let eb = arenas.evals[arenas.slot_of[kb] as usize];
                let mem_a = &arenas.mem_pool[ea.mem_lo as usize..ea.mem_hi as usize];
                let mem_b = &arenas.mem_pool[eb.mem_lo as usize..eb.mem_hi as usize];
                let mut trigger = ea.has_own != eb.has_own || mem_a != mem_b;

                if !trigger && !mem_a.is_empty() {
                    let items_a = &arenas.items_pool[ea.items_lo as usize..ea.items_hi as usize];
                    let items_b = &arenas.items_pool[eb.items_lo as usize..eb.items_hi as usize];
                    let k_a = merc_k(curve.y[ka]);
                    let k_b = merc_k(curve.y[kb]);
                    for &m in mem_a {
                        let ha = nearest_hit_for_chain(items_a, m);
                        let hb = nearest_hit_for_chain(items_b, m);
                        if let (Some(ha), Some(hb)) = (ha, hb) {
                            let d_diff_m = (ha.d / k_a - hb.d / k_b).abs();
                            if d_diff_m > params.sideways_tol_m {
                                trigger = true;
                                break;
                            }
                            let tot_m = tracks.chains[m].tot_m;
                            if ha.chain_m <= params.far_step_m
                                || ha.chain_m >= tot_m - params.far_step_m
                                || hb.chain_m <= params.far_step_m
                                || hb.chain_m >= tot_m - params.far_step_m
                            {
                                trigger = true;
                                break;
                            }
                        } else {
                            trigger = true;
                            break;
                        }
                    }
                }

                if !trigger && !tie_ms[c].is_empty() {
                    let sa = curve.s_m[ka];
                    let sb = curve.s_m[kb];
                    let p = tie_ms[c].partition_point(|&t| t < sa);
                    if p < tie_ms[c].len() && tie_ms[c][p] <= sb {
                        trigger = true;
                    }
                }

                if trigger {
                    mark_range(
                        (curve.s_m[ka] - REFINE_MARGIN_M).max(0.0),
                        curve.s_m[kb] + REFINE_MARGIN_M,
                        &mut arenas.need_fine,
                    );
                }
            }

            // 3. Ask at the needed fine places, reusing far places without re-asking.
            for fk in 0..n_fine {
                if arenas.need_fine[fk] && arenas.slot_of[fk] < 0 {
                    eval_place_into(
                        c,
                        fk,
                        &curve,
                        reach,
                        tol,
                        tracks,
                        grid,
                        &owners,
                        params,
                        &mut scratch,
                        &mut arenas,
                        &mut stats,
                    );
                }
            }
        }

        // Compact queried places in ascending order along the chain.
        for fk in 0..n_fine {
            let slot = arenas.slot_of[fk];
            if slot >= 0 {
                arenas.sampled.push(SampledPlace {
                    s_m: curve.s_m[fk],
                    x: curve.x[fk],
                    y: curve.y[fk],
                    nx: curve.nx[fk],
                    ny: curve.ny[fk],
                    eval_idx: slot as usize,
                });
            }
        }

        // 3b. Bisect neighbouring fine places that differ in members or sideways offset down to `JOIN_STEP_M`.
        if params.fine_step_m > JOIN_STEP_M + 1e-6 && arenas.sampled.len() >= 2 {
            loop {
                let mut added = false;
                arenas.next_sampled.clear();
                let cur_len = arenas.sampled.len();
                for i in 0..cur_len {
                    let a = arenas.sampled[i];
                    arenas.next_sampled.push(a);
                    if i + 1 >= cur_len {
                        break;
                    }
                    let b = arenas.sampled[i + 1];
                    let gap = b.s_m - a.s_m;
                    if gap > JOIN_STEP_M + 1e-6 && gap <= params.fine_step_m + 1e-6 {
                        let ea = arenas.evals[a.eval_idx];
                        let eb = arenas.evals[b.eval_idx];
                        if places_differ_or_moved(ea, eb, a.y, b.y, &arenas, params.sideways_tol_m) {
                            let s_mid = 0.5 * (a.s_m + b.s_m);
                            let (mx, my, mnx, mny) = curve.pos_norm_at_m(s_mid);
                            let eval_idx = eval_place_at(
                                c,
                                mx,
                                my,
                                mnx,
                                mny,
                                reach,
                                tol,
                                tracks,
                                grid,
                                &owners,
                                params,
                                &mut scratch,
                                &mut arenas,
                                &mut stats,
                            );
                            arenas.next_sampled.push(SampledPlace {
                                s_m: s_mid,
                                x: mx,
                                y: my,
                                nx: mnx,
                                ny: mny,
                                eval_idx,
                            });
                            added = true;
                        }
                    }
                }
                std::mem::swap(&mut arenas.sampled, &mut arenas.next_sampled);
                if !added {
                    break;
                }
            }
        }

        let m_len = arenas.sampled.len();
        stats.places += m_len as u64;
        if m_len < 2 {
            continue;
        }

        mem.resize_with(m_len, Vec::new);
        has_own.clear();
        all_chains.clear();
        for (j, sp) in arenas.sampled.iter().enumerate() {
            let ev = arenas.evals[sp.eval_idx];
            let m_slice = &arenas.mem_pool[ev.mem_lo as usize..ev.mem_hi as usize];
            mem[j].clear();
            mem[j].extend_from_slice(m_slice);
            all_chains.extend_from_slice(m_slice);
            has_own.push(ev.has_own);
        }
        all_chains.sort_unstable();
        all_chains.dedup();

        // 4. Gap filling and short crossing removal (`f.mjs` lines 144-152).
        for &x in &all_chains {
            let lx = tracks.chains[x].line;
            let mut last: Option<usize> = None;
            for j in 0..m_len {
                if mem[j].binary_search(&x).is_ok() {
                    if let Some(prev) = last {
                        if j > prev + 1 {
                            let s_prev = arenas.sampled[prev].s_m;
                            let s_j = arenas.sampled[j].s_m;
                            let y_mid = 0.5 * (arenas.sampled[prev].y + arenas.sampled[j].y);
                            let pm = params.px_u * merc_k(y_mid);
                            let gap_px = (s_j - s_prev) * pm;

                            let mut a = prev;
                            while a > 0 && mem[a - 1].binary_search(&x).is_ok() {
                                a -= 1;
                            }
                            let mut b = j;
                            while b + 1 < m_len && mem[b + 1].binary_search(&x).is_ok() {
                                b += 1;
                            }

                            let mut lim = FILL_PX;
                            let mut twice = gap_px < TWICE_MAX_PX;
                            if twice {
                                for i in prev + 1..j {
                                    let ev_i = arenas.evals[arenas.sampled[i].eval_idx];
                                    let items_i =
                                        &arenas.items_pool[ev_i.items_lo as usize..ev_i.items_hi as usize];
                                    let q = nearest_hit_for_chain(items_i, x);
                                    let has_twin_line = mem[i]
                                        .iter()
                                        .any(|&y| y != x && tracks.chains[y].line == lx);
                                    let ok = q.is_some_and(|h| {
                                        (h.d * params.px_u).abs()
                                            < TWICE_MAX_D_M * pm + TWICE_MAX_D_PX
                                    }) && has_twin_line;
                                    if !ok {
                                        twice = false;
                                        break;
                                    }
                                }
                            }
                            if twice {
                                let span_m = (s_prev - arenas.sampled[a].s_m)
                                    + (arenas.sampled[b].s_m - s_j);
                                lim = lim.max(span_m * pm);
                            }
                            if gap_px <= lim {
                                for i in prev + 1..j {
                                    if has_own[i] {
                                        let ev_i = arenas.evals[arenas.sampled[i].eval_idx];
                                        let items_i = &arenas.items_pool
                                            [ev_i.items_lo as usize..ev_i.items_hi as usize];
                                        if nearest_hit_for_chain(items_i, x).is_some() {
                                            if let Err(pos) = mem[i].binary_search(&x) {
                                                mem[i].insert(pos, x);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    last = Some(j);
                }
            }
        }

        // A free track going this way between a bundle's own outermost tracks is in it.
        for (m, sp) in mem.iter_mut().zip(&arenas.sampled) {
            if m.len() < 2 {
                continue;
            }
            let ev = arenas.evals[sp.eval_idx];
            let items = &arenas.items_pool[ev.items_lo as usize..ev.items_hi as usize];
            let (lo, hi) = m
                .iter()
                .filter_map(|&x| nearest_hit_for_chain(items, x))
                .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), h| (lo.min(h.d), hi.max(h.d)));
            let inside = |q: Hit| q.c > COS_MIN && lo < q.d && q.d < hi;
            for x in items.iter().filter(|&&q| inside(q)).map(|q| q.chain as usize) {
                if let Err(pos) = m.binary_search(&x) {
                    if nearest_hit_for_chain(items, x).is_some_and(inside) {
                        m.insert(pos, x);
                        all_chains.push(x);
                    }
                }
            }
        }
        all_chains.sort_unstable();
        all_chains.dedup();

        for &x in all_chains.iter().filter(|&&x| x != c) {
            let mut j = 0usize;
            while j < m_len {
                if mem[j].binary_search(&x).is_err() {
                    j += 1;
                    continue;
                }
                let mut e = j;
                while e + 1 < m_len && mem[e + 1].binary_search(&x).is_ok() {
                    e += 1;
                }
                let sj = arenas.sampled[j].s_m;
                let se = arenas.sampled[e].s_m;
                let y_mid = 0.5 * (arenas.sampled[j].y + arenas.sampled[e].y);
                let pm = params.px_u * merc_k(y_mid);
                let ev_j = arenas.evals[arenas.sampled[j].eval_idx];
                let ev_e = arenas.evals[arenas.sampled[e].eval_idx];
                let ha = nearest_hit_for_chain(
                    &arenas.items_pool[ev_j.items_lo as usize..ev_j.items_hi as usize],
                    x,
                );
                let hb = nearest_hit_for_chain(
                    &arenas.items_pool[ev_e.items_lo as usize..ev_e.items_hi as usize],
                    x,
                );
                if (se - sj) * pm < SHORT_PX
                    && sj * pm > 6.0
                    && (chain.tot_m - se) * pm > 6.0
                    && ha.is_some_and(|a| hb.is_some_and(|b| a.d * b.d < 0.0))
                {
                    for m_vec in &mut mem[j..=e] {
                        if let Ok(pos) = m_vec.binary_search(&x) {
                            m_vec.remove(pos);
                        }
                    }
                }
                j = e + 1;
            }
        }

        // 5. Extract runs where >= 2 tracks run together.
        let was_runs = runs.len();
        touched_chains.clear();
        let mut j = 0usize;
        while j < m_len {
            if mem[j].len() < 2 {
                j += 1;
                continue;
            }
            let mut e = j;
            while e + 1 < m_len && mem[e + 1].len() >= 2 {
                e += 1;
            }
            let sj = arenas.sampled[j].s_m;
            let se = arenas.sampled[e].s_m;
            let y_mid = 0.5 * (arenas.sampled[j].y + arenas.sampled[e].y);
            let pm = params.px_u * merc_k(y_mid);
            if e > j && (se - sj + JOIN_STEP_M) * pm >= MIN_RUN_PX {
                add_run(
                    c,
                    &curve,
                    &arenas.sampled,
                    j,
                    e,
                    &arenas,
                    &mem[j..=e],
                    tracks,
                    params,
                    &mut owners,
                    &mut runs,
                    &mut touched_chains,
                );
            }
            j = e + 1;
        }

        // 6. Absorb short strays along the bundles just made.
        if runs.len() > was_runs {
            strays(
                tracks,
                &runs,
                was_runs,
                &touched_chains,
                &has_tie_start,
                &has_tie_end,
                params,
                &mut owners,
            );
        }
    }

    stats.bundles = runs.len();
    stats.bundle_km = runs.iter().map(|r| r.len_m()).sum::<f64>() / 1000.0;
    stats.total_lines_in_bundles = runs.iter().map(|r| r.lines.len()).sum();

    BundleResult { runs, owners, stats }
}

#[allow(clippy::too_many_arguments)]
fn add_run(
    lead: usize,
    curve: &Curve,
    sampled: &[SampledPlace],
    j0: usize,
    j1: usize,
    arenas: &ChainArenas,
    mem_slice: &[Vec<usize>],
    tracks: &Tracks,
    params: &BundleParams,
    owners: &mut OwnerMap,
    runs: &mut Vec<Run>,
    touched_chains: &mut BTreeSet<usize>,
) {
    let slice = &sampled[j0..=j1];
    let n = slice.len();
    let id = runs.len();
    let k0 = curve.s_m.partition_point(|&v| v < slice[0].s_m).saturating_sub(1);
    let k1 = curve
        .s_m
        .partition_point(|&v| v < slice[n - 1].s_m)
        .min(curve.s_m.len().saturating_sub(1));

    let mut s_m = Vec::with_capacity(n);
    let mut x = Vec::with_capacity(n);
    let mut y = Vec::with_capacity(n);
    let mut nx = Vec::with_capacity(n);
    let mut ny = Vec::with_capacity(n);
    let mut mem_out = Vec::with_capacity(n);
    let mut run_hits: Vec<Vec<Hit>> = Vec::with_capacity(n);
    let mut hits_by_chain: BTreeMap<usize, Vec<(f64, usize)>> = BTreeMap::new();
    let mut ch_hits: Vec<Hit> = Vec::new();

    for j in 0..n {
        let sp = slice[j];
        let ev = arenas.evals[sp.eval_idx];
        let items = &arenas.items_pool[ev.items_lo as usize..ev.items_hi as usize];

        s_m.push(sp.s_m);
        x.push(sp.x);
        y.push(sp.y);
        nx.push(sp.nx);
        ny.push(sp.ny);
        mem_out.push(mem_slice[j].clone());

        let mut v = Vec::new();
        for &ch in &mem_slice[j] {
            ch_hits.clear();
            for &q in items {
                if q.chain as usize == ch {
                    ch_hits.push(q);
                }
            }
            if ch_hits.is_empty() {
                continue;
            }
            ch_hits.sort_unstable_by(|p, q| {
                p.d.abs().total_cmp(&q.d.abs()).then_with(|| p.chain_m.total_cmp(&q.chain_m))
            });
            let d0 = ch_hits[0].d;
            for (idx, &q) in ch_hits.iter().enumerate() {
                if idx == 0 || ((q.d - d0) * params.px_u).abs() < SAME_TRACK_D_PX {
                    v.push(q);
                }
            }
        }
        for &q in &v {
            let ch = q.chain as usize;
            hits_by_chain.entry(ch).or_default().push((q.chain_m, j));
            touched_chains.insert(ch);
        }
        run_hits.push(v);
    }

    // Keep already-asked `PURE` neighbour reads past both ends of the run so `order` never asks again.
    let y_mid = 0.5 * (y[0] + y[n - 1]);
    let per_m = (params.px_u * merc_k(y_mid)).max(1e-9);
    let (mut far_s_m, mut far, mut far_j0) = (Vec::new(), Vec::new(), 0);
    if params.keeps_far {
        let far_pad_m = LEAVE_REACH_PX / per_m;
        let far_lo = sampled[..j0].partition_point(|p| p.s_m < s_m[0] - far_pad_m);
        let past = j1 + 1 + sampled[j1 + 1..].partition_point(|p| p.s_m <= s_m[n - 1] + far_pad_m);
        for sp in &sampled[far_lo..past] {
            let ev = arenas.evals[sp.eval_idx];
            far_s_m.push(sp.s_m);
            far.push(arenas.seen_pool[ev.seen_lo as usize..ev.seen_hi as usize].to_vec());
        }
        far_j0 = j0 - far_lo;
    }

    // Mark ownership on each member chain (storing metres along the leading chain).
    let base_link_m = OWN_LINK_PX / per_m;
    let run_id_i32 = id as i32;

    for (ch, mut ch_hits) in hits_by_chain {
        ch_hits.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        let mut prev_linked = false;
        for i in 0..ch_hits.len() {
            let (a_m, ja) = ch_hits[i];
            if let Some(&(b_m, jb)) = ch_hits.get(i + 1) {
                let ds_bundle_m = (s_m[jb] - s_m[ja]).abs();
                let consecutive = jb.abs_diff(ja) == 1;
                let max_track_m = if consecutive {
                    base_link_m.max(ds_bundle_m * 1.5 + 15.0 / per_m)
                } else {
                    base_link_m
                };
                if (consecutive || ds_bundle_m <= base_link_m) && b_m - a_m <= max_track_m {
                    if !prev_linked {
                        let sl0 = owners.slot(ch, a_m);
                        owners.claim_slot(ch, sl0, run_id_i32, s_m[ja]);
                    }
                    let max_sl = owners.len[ch].saturating_sub(1);
                    let s0 = ((a_m / owners.step_m).ceil() as isize).clamp(0, max_sl as isize) as usize;
                    let s1 = ((b_m / owners.step_m).floor() as isize).clamp(0, max_sl as isize) as usize;
                    if s0 <= s1 && b_m > a_m + 1e-9 {
                        let denom = b_m - a_m;
                        for sl in s0..=s1 {
                            let sm = sl as f64 * owners.step_m;
                            let f = ((sm - a_m) / denom).clamp(0.0, 1.0);
                            let s_interp = s_m[ja] + (s_m[jb] - s_m[ja]) * f;
                            owners.claim_slot(
                                ch,
                                sl,
                                run_id_i32,
                                s_interp.clamp(s_m[0], s_m[n - 1]),
                            );
                        }
                    } else {
                        let sl = owners.slot(ch, a_m);
                        owners.claim_slot(ch, sl, run_id_i32, s_m[ja]);
                    }
                    prev_linked = true;
                    continue;
                }
            }
            let sl = owners.slot(ch, a_m);
            owners.claim_slot(ch, sl, run_id_i32, s_m[ja]);
            prev_linked = false;
        }
    }

    // Per-line offset and slot width profiles along the bundle.
    let sw = params.slot_w_px;
    let mut line_map: BTreeMap<u32, RunLine> = BTreeMap::new();
    let mut per_place: BTreeMap<u32, (f64, usize, f64)> = BTreeMap::new();

    for j in 0..n {
        per_place.clear();
        for &q in &run_hits[j] {
            let l = tracks.chains[q.chain as usize].line;
            let e = per_place.entry(l).or_insert((0.0, 0, 0.0));
            e.0 += q.d * params.px_u;
            e.1 += 1;
            if sw > e.2 {
                e.2 = sw;
            }
        }
        for (&l, &(d_sum, cnt, w)) in &per_place {
            let rl = line_map.entry(l).or_insert_with(|| RunLine {
                line: l,
                d_px: vec![f64::NAN; n],
                w_px: vec![f64::NAN; n],
            });
            rl.d_px[j] = d_sum / cnt as f64;
            rl.w_px[j] = w;
        }
    }

    // Interpolate short gaps (<= FILL_PX) per line, weighted by ground length.
    for rl in line_map.values_mut() {
        let mut last: Option<usize> = None;
        for j in 0..n {
            if !rl.d_px[j].is_nan() {
                if let Some(prev) = last {
                    if j > prev + 1 && (s_m[j] - s_m[prev]) * per_m <= FILL_PX {
                        let span = (s_m[j] - s_m[prev]).max(1e-9);
                        for i in prev + 1..j {
                            let f = (s_m[i] - s_m[prev]) / span;
                            rl.d_px[i] = rl.d_px[prev] + (rl.d_px[j] - rl.d_px[prev]) * f;
                            rl.w_px[i] = rl.w_px[prev] + (rl.w_px[j] - rl.w_px[prev]) * f;
                        }
                    }
                }
                last = Some(j);
            }
        }
    }

    runs.push(Run {
        id,
        lead,
        s_m,
        x,
        y,
        nx,
        ny,
        spine_s_m: curve.s_m[k0..=k1].to_vec(),
        spine_x: curve.x[k0..=k1].to_vec(),
        spine_y: curve.y[k0..=k1].to_vec(),
        spine_nx: curve.nx[k0..=k1].to_vec(),
        spine_ny: curve.ny[k0..=k1].to_vec(),
        mem: mem_out,
        hits: run_hits,
        lines: line_map.into_values().collect(),
        far_s_m,
        far,
        far_j0,
    });
}

/// Absorb short unowned hooks/gaps along chains that touch bundles `from..runs.len()` (`f.mjs` `strays`).
#[allow(clippy::too_many_arguments)]
fn strays(
    tracks: &Tracks,
    runs: &[Run],
    from: usize,
    touched_chains: &BTreeSet<usize>,
    has_tie_start: &[bool],
    has_tie_end: &[bool],
    params: &BundleParams,
    owners: &mut OwnerMap,
) {
    let from_i32 = from as i32;
    let mut hits: Vec<f64> = Vec::new();

    for &ch_idx in touched_chains {
        let ch = &tracks.chains[ch_idx];
        let base = owners.base[ch_idx];
        let len = owners.len[ch_idx];
        if len == 0 {
            continue;
        }
        let mut cursor = 0usize;
        let mut i = 0usize;
        while i < len {
            if owners.owner[base + i] >= 0 {
                i += 1;
                continue;
            }
            let mut e = i;
            while e + 1 < len && owners.owner[base + e + 1] < 0 {
                e += 1;
            }

            let oa = if i > 0 { owners.owner[base + i - 1] } else { -1 };
            let ob = if e + 1 < len { owners.owner[base + e + 1] } else { -1 };
            let o = oa.max(ob);
            let open = (i == 0 && !has_tie_start[ch_idx]) || (e + 1 == len && !has_tie_end[ch_idx]);
            if o >= from_i32 && (oa == ob || (open && (i == 0 || e + 1 == len))) {
                let s_start = (i as f64 * owners.step_m).min(ch.tot_m);
                let s_end = (e as f64 * owners.step_m).min(ch.tot_m);
                let (_, ym) = ch.pos_at(0.5 * (s_start + s_end), &mut cursor);
                let pm = params.px_u * merc_k(ym);
                let gap_px = (s_end - s_start + owners.step_m) * pm;

                if gap_px < FILL_PX.max(STRAY_MAX_M * pm) {
                    let r = &runs[o as usize];
                    let anchor_slot = if oa == o { i - 1 } else { e + 1 };
                    let anchor_s = owners.own_s[base + anchor_slot];
                    let j0 = r
                        .s_m
                        .partition_point(|&v| v < anchor_s)
                        .min(r.s_m.len().saturating_sub(1));
                    let w_px: f64 = r
                        .lines
                        .iter()
                        .filter_map(|rl| (!rl.w_px[j0].is_nan()).then_some(rl.w_px[j0]))
                        .sum();
                    let max_d_px = w_px * 0.5 + STRAY_MARGIN_PX;
                    let search_m = STRAY_SEARCH_PX / pm.max(1e-9);
                    let s_lo = anchor_s - search_m;
                    let s_hi = anchor_s + search_m;
                    let sp_lo = r.spine_s_m.partition_point(|&v| v < s_lo);
                    let sp_hi = r.spine_s_m.partition_point(|&v| v <= s_hi).min(r.spine_s_m.len());

                    hits.clear();
                    let mut all_near = sp_lo + 1 < sp_hi;
                    for sl in i..=e {
                        let s_pos = (sl as f64 * owners.step_m).min(ch.tot_m);
                        let (px, py) = ch.pos_at(s_pos, &mut cursor);
                        let mut best_d = f64::INFINITY;
                        let mut best_s = anchor_s;
                        for sp in sp_lo + 1..sp_hi {
                            let (ax, ay) = (px - r.spine_x[sp - 1], py - r.spine_y[sp - 1]);
                            let (dx, dy) = (r.spine_x[sp] - r.spine_x[sp - 1], r.spine_y[sp] - r.spine_y[sp - 1]);
                            let f = ((ax * dx + ay * dy) / (dx * dx + dy * dy).max(1e-12)).clamp(0.0, 1.0);
                            let d_px = (ax - dx * f).hypot(ay - dy * f) * params.px_u;
                            if d_px < best_d {
                                best_d = d_px;
                                best_s = r.spine_s_m[sp - 1] + (r.spine_s_m[sp] - r.spine_s_m[sp - 1]) * f;
                            }
                        }
                        if best_d >= max_d_px {
                            all_near = false;
                            break;
                        }
                        hits.push(best_s);
                    }
                    if all_near {
                        for (off, &best_s) in hits.iter().enumerate() {
                            owners.claim_slot(ch_idx, i + off, o, best_s);
                        }
                    }
                }
            }
            i = e + 1;
        }
    }
}

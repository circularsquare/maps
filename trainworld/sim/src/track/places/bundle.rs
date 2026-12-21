//! Once-per-save track metrics (`wander`) and parallel-strand splitting (`strands`).

use std::collections::{BTreeSet, HashMap};

use crate::track::frame::merc_k;

use super::near::{Chain, Grid, Hit, Tracks};
use super::{
    COS_MIN, STRAND_EPS_M, STRAND_GAP_M, STRAND_MIN_M, STRAND_MORE_M, STRAND_REACH_M,
    STRAND_STEP_M, STRAND_STRIDE, STRAND_TOL_M,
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
    pub squares: u64,
    pub hits: u64,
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

    // 20 plane units ~ 15 m at mid-latitudes (6-9 squares per 45 m query); pad by worst-case k_at(y).
    let max_k = tracks.chains.iter().flat_map(|c| &c.y).fold(1.0_f64, |m, &y| m.max(merc_k(y)));
    let grid = Grid::new(tracks, 20.0, STRAND_STEP_M, STRAND_TOL_M * max_k);
    let mut against: HashMap<usize, BTreeSet<usize>> = HashMap::new();
    let mut hits: Vec<Hit> = Vec::new();
    let mut stats = StrandsStats::default();

    for c in 0..tracks.chains.len() {
        let line = tracks.chains[c].real_line;
        let mut by: HashMap<usize, Vec<(f64, u8, f64)>> = HashMap::new();

        tracks.chains[c].for_each_sample(STRAND_STEP_M, true, |s_m, x, y, nx, ny| {
            let k = merc_k(y);
            let reach = STRAND_REACH_M * k;
            let tol = STRAND_TOL_M * k;
            stats.questions += 1;
            stats.squares += grid.crossing(x, y, nx, ny, reach, tol, &mut hits) as u64;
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

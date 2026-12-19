//! Furness balancing with Anderson mixing and per-pack pull cap (`bin/joint_gravity.rs`).

use std::collections::VecDeque;

/// Diagonal-relative Tikhonov regularisation in `least_squares`: keeps near-collinear or
/// cap-kinked secant pairs from producing huge extrapolation leaps while leaving well-conditioned
/// slow-mode steps intact.
const LS_DIAG_REG: f64 = 1e-3;

pub struct Balanced {
    pub row: Vec<f64>,
    pub col: Vec<f64>,
    pub steps: usize,
    /// max over columns of the step's change |col' / col - 1|: their error against their fill of
    /// d inside the pull band; the rows are exact
    pub err: f64,
    /// per pack (`part`), the band `col / d` was held in
    pub band: Vec<(f64, f64)>,
    /// per pack, the column sums over d of the columns inside the band (1 when none is held)
    pub fill: Vec<f64>,
    /// per zone: its column held at the band
    pub edge: Vec<bool>,
}

/// The balance over the zones `zs`: row = o / (W col), col = d / (W^T row), where `sums(v, true)` is
/// W v and `sums(v, false)` is W^T v. A Furness step maps log col to log col and the solution is its
/// fixed point. Plain Furness crawls along the few slow modes between weakly joined packs and
/// regions (500 steps to 2e-4 on the Northeast); Anderson mixing of the last `mix` steps removes
/// them (T-297). `mix` 0 is plain Furness. Zones outside `zs` keep `base_row` and `base_col` (a fixed
/// pack's factors, T-786; zero otherwise).
///
/// T-1000: a column's pull 1 / (W^T row) is held within `cap` of its pack's (`part`, `np` packs)
/// d-weighted geometric mean pull, as `kernel::gravity` holds it. Each pack's columns then move by
/// one factor so that they still meet its d's total (exactly 1 when none is held): its columns
/// inside the band share what the held ones leave or take over, and its net exchange with every
/// other pack stays nil, as without the cap.
#[allow(clippy::too_many_arguments)]
pub fn balance(
    o: &[f64],
    d: &[f64],
    c0: &[f64],
    base_row: &[f64],
    base_col: &[f64],
    zs: &[usize],
    part: &[u16],
    np: usize,
    cap: f64,
    sums: &dyn Fn(&[f64], bool) -> Vec<f64>,
    tol: f64,
    max_steps: usize,
    mix: usize,
    log: &mut dyn FnMut(usize, f64, usize),
) -> Balanced {
    let lcap = cap.ln();
    let act: Vec<usize> = zs.iter().copied().filter(|&g| d[g] > 0.0).collect();
    let mut x: Vec<f64> = act.iter().map(|&g| if c0[g] > 0.0 { c0[g] } else { d[g] }.ln()).collect();
    // a column no home reaches gets 0, as in plain Furness
    let mut dead = vec![false; act.len()];
    let mut hist: VecDeque<(Vec<f64>, Vec<f64>)> = VecDeque::new();
    let mut prev: Option<(Vec<f64>, Vec<f64>, f64, f64)> = None;
    let mut best: Option<Balanced> = None;
    let mut c = base_col.to_vec();
    for k in 0..max_steps {
        for (i, &g) in act.iter().enumerate() {
            c[g] = if dead[i] { 0.0 } else { x[i].exp() };
        }
        let s = sums(&c, true);
        let mut row = base_row.to_vec();
        for &g in zs {
            if o[g] > 0.0 && s[g] > 0.0 {
                row[g] = o[g] / s[g];
            }
        }
        let s = sums(&row, false);
        // each pack's mean log pull
        let mut lp = vec![0f64; np];
        let mut wp = vec![0f64; np];
        for &g in &act {
            if s[g] > 0.0 {
                lp[part[g] as usize] -= d[g] * s[g].ln();
                wp[part[g] as usize] += d[g];
            }
        }
        for (l, w) in lp.iter_mut().zip(&wp) {
            if *w > 0.0 {
                *l /= w;
            }
        }
        let mut gx = vec![0f64; act.len()];
        let mut f = vec![0f64; act.len()];
        let mut edge = vec![false; d.len()];
        // per pack, d's total as the columns would meet it this step
        let mut met = vec![0f64; np];
        for (i, &g) in act.iter().enumerate() {
            if s[g] > 0.0 {
                let (lb, m) = (-s[g].ln(), lp[part[g] as usize]);
                if lb < m - lcap || lb > m + lcap {
                    let e = lb.clamp(m - lcap, m + lcap);
                    gx[i] = d[g].ln() + e;
                    met[part[g] as usize] += d[g] * (e - lb).exp();
                    edge[g] = true;
                } else {
                    gx[i] = (d[g] / s[g]).ln();
                    met[part[g] as usize] += d[g];
                }
            } else {
                dead[i] = true;
                gx[i] = x[i];
            }
        }
        let shift: Vec<f64> = met.iter().zip(&wp).map(|(&m, &w)| if w > 0.0 { (m / w).ln() } else { 0.0 }).collect();
        let (mut err, mut worst) = (0f64, 0usize);
        for (i, &dd) in dead.iter().enumerate() {
            if !dd {
                gx[i] -= shift[part[act[i]] as usize];
                f[i] = gx[i] - x[i];
                let e = (-f[i]).exp_m1().abs();
                if e > err {
                    (err, worst) = (e, act[i]);
                }
            }
        }
        log(k, err, worst);
        if best.as_ref().is_none_or(|b| err < b.err) {
            let band = lp.iter().zip(&shift).map(|(&m, &sh)| ((m - lcap - sh).exp(), (m + lcap - sh).exp())).collect();
            best = Some(Balanced { row, col: c.clone(), steps: k + 1, err, band, fill: shift.iter().map(|sh| (-sh).exp()).collect(), edge });
        }
        if err < tol {
            break;
        }
        let fnorm = f.iter().map(|v| v * v).sum::<f64>().sqrt();
        if let Some((fp, gp, fnp, err_prev)) = prev.take() {
            // Restart Anderson on an L2 jump or a 2x max-error spike (which L2 dilution across
            // many packs hides); harmless single-zone cap flips while error falls keep history.
            if fnorm > 2.0 * fnp || err > 2.0 * err_prev {
                hist.clear();
            } else if mix > 0 {
                hist.push_back((f.iter().zip(&fp).map(|(a, b)| a - b).collect(), gx.iter().zip(&gp).map(|(a, b)| a - b).collect()));
                if hist.len() > mix {
                    hist.pop_front();
                }
            }
        }
        let gamma = if hist.is_empty() { None } else { least_squares(&hist, &f) };
        if gamma.is_none() {
            hist.clear();
        }
        x = match &gamma {
            Some(gm) => {
                let mut xn = gx.clone();
                for (j, (_, dg)) in hist.iter().enumerate() {
                    for (v, dv) in xn.iter_mut().zip(dg) {
                        *v -= gm[j] * dv;
                    }
                }
                xn
            }
            None => gx.clone(),
        };
        prev = Some((f, gx, fnorm, err));
    }
    let mut b = best.unwrap();
    b.steps = b.steps.max(1);
    b
}

/// gamma minimising |f - sum_j gamma_j df_j| (normal equations, diagonal-relative regularisation);
/// None when singular.
fn least_squares(hist: &VecDeque<(Vec<f64>, Vec<f64>)>, f: &[f64]) -> Option<Vec<f64>> {
    let m = hist.len();
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
    let mut a = vec![vec![0f64; m + 1]; m];
    for i in 0..m {
        for j in 0..m {
            a[i][j] = dot(&hist[i].0, &hist[j].0);
        }
        a[i][m] = dot(&hist[i].0, f);
    }
    for (i, r) in a.iter_mut().enumerate() {
        r[i] *= 1.0 + LS_DIAG_REG;
    }
    for p in 0..m {
        let piv = (p..m).max_by(|&i, &j| a[i][p].abs().total_cmp(&a[j][p].abs()))?;
        a.swap(p, piv);
        if a[p][p].abs() <= 1e-300 {
            return None;
        }
        for i in p + 1..m {
            let r = a[i][p] / a[p][p];
            for j in p..=m {
                a[i][j] -= r * a[p][j];
            }
        }
    }
    let mut x = vec![0f64; m];
    for i in (0..m).rev() {
        x[i] = (a[i][m] - (i + 1..m).map(|j| a[i][j] * x[j]).sum::<f64>()) / a[i][i];
    }
    x.iter().all(|v| v.is_finite()).then_some(x)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two blocks of 40 zones joined weakly, as packs are: Anderson reaches what plain Furness reaches
    /// after thousands of steps, in a small fraction of them.
    /// Checks docs/demand-kernel.md "Gravity between zones".
    #[test]
    fn anderson_matches_long_furness() {
        let n = 80;
        let mut w = vec![0f64; n * n];
        let mut seed = 7u64;
        let mut rnd = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 11) as f64 / (1u64 << 53) as f64
        };
        let pos: Vec<f64> = (0..n).map(|i| i as f64 + rnd()).collect();
        for i in 0..n {
            for j in 0..n {
                let k = if (i < 40) == (j < 40) { 1.0 } else { 0.002 };
                w[i * n + j] = k * (-(pos[i] - pos[j]).abs() / 6.0).exp() * (1.0 + 0.5 * rnd());
            }
        }
        let mut o: Vec<f64> = (0..n).map(|_| 1.0 + 9.0 * rnd()).collect();
        let d: Vec<f64> = (0..n).map(|i| if i % 13 == 5 { 0.0 } else { 1.0 + 9.0 * rnd() }).collect();
        // each block's homes equal its jobs, as each pack's do
        for b in [0..40, 40..80] {
            let (so, sd): (f64, f64) = (o[b.clone()].iter().sum(), d[b.clone()].iter().sum());
            o[b.clone()].iter_mut().for_each(|v| *v *= sd / so);
        }
        let sums = |v: &[f64], rows: bool| -> Vec<f64> {
            (0..n).map(|g| (0..n).map(|h| v[h] * if rows { w[g * n + h] } else { w[h * n + g] }).sum()).collect()
        };
        let zs: Vec<usize> = (0..n).collect();
        let z = vec![0f64; n];
        let part = vec![0u16; n];
        let slow = balance(&o, &d, &d, &z, &z, &zs, &part, 1, f64::INFINITY, &sums, 1e-10, 50000, 0, &mut |_, _, _| {});
        let fast = balance(&o, &d, &d, &z, &z, &zs, &part, 1, f64::INFINITY, &sums, 1e-10, 50000, 8, &mut |_, _, _| {});
        eprintln!("furness {} steps, anderson {}", slow.steps, fast.steps);
        assert!(slow.err < 1e-10 && fast.err < 1e-10, "{} {}", slow.err, fast.err);
        assert!(fast.steps * 10 < slow.steps, "anderson {} steps, furness {}", fast.steps, slow.steps);
        // flows agree (the factors themselves are fixed only up to row x a, col / a); the weak link
        // fixes the blocks' relative scale only to about err / (the link's share), hence 1e-6
        for i in 0..n {
            for j in 0..n {
                let (a, b) = (slow.row[i] * slow.col[j], fast.row[i] * fast.col[j]);
                assert!((a - b).abs() <= 1e-6 * a.max(b).max(1e-300), "{i} {j} {a} {b}");
            }
        }
        for j in 0..n {
            assert_eq!(fast.col[j] == 0.0, d[j] == 0.0);
        }
        // T-786: block A solved with block B held at the joint solution gives the joint flows back
        let a: Vec<usize> = (0..40).collect();
        let (mut br, mut bc) = (vec![0f64; n], vec![0f64; n]);
        br[40..n].copy_from_slice(&fast.row[40..n]);
        bc[40..n].copy_from_slice(&fast.col[40..n]);
        let part = balance(&o, &d, &d, &br, &bc, &a, &part, 1, f64::INFINITY, &sums, 1e-10, 50000, 8, &mut |_, _, _| {});
        for i in 0..40 {
            for j in 0..n {
                let (x, y) = (fast.row[i] * fast.col[j], part.row[i] * part.col[j]);
                assert!((x - y).abs() <= 1e-6 * x.max(y).max(1e-300), "fixed: {i} {j} {x} {y}");
            }
        }
    }

    /// T-1000: a far cluster with five times the jobs of its homes. Its columns are held at the
    /// band, short of their jobs; the others share what they leave at one fill; rows exact.
    /// Checks docs/demand-kernel.md "Gravity between zones".
    #[test]
    fn pull_cap_holds_far_surplus() {
        let pos: Vec<f64> = (0..40).map(|i| i as f64).chain((0..10).map(|i| 200.0 + i as f64)).collect();
        let n = pos.len();
        let w: Vec<f64> = (0..n * n).map(|k| (-(pos[k / n] - pos[k % n]).abs() / 6.0).exp()).collect();
        let mut o: Vec<f64> = (0..n).map(|i| if i < 40 { 10.0 } else { 1.0 }).collect();
        let d: Vec<f64> = (0..n).map(|i| if i < 40 { 10.0 } else { 5.0 }).collect();
        let (so, sd): (f64, f64) = (o.iter().sum(), d.iter().sum());
        o.iter_mut().for_each(|v| *v *= sd / so);
        let sums = |v: &[f64], rows: bool| -> Vec<f64> { (0..n).map(|g| (0..n).map(|h| v[h] * if rows { w[g * n + h] } else { w[h * n + g] }).sum()).collect() };
        let zs: Vec<usize> = (0..n).collect();
        let z = vec![0f64; n];
        let part = vec![0u16; n];
        let b = balance(&o, &d, &d, &z, &z, &zs, &part, 1, 20.0, &sums, 1e-11, 5000, 8, &mut |_, _, _| {});
        assert!(b.err < 1e-10, "err {} after {} steps", b.err, b.steps);
        let (sr, sc) = (sums(&b.col, true), sums(&b.row, false));
        for g in 0..n {
            assert!((b.row[g] * sr[g] / o[g] - 1.0).abs() < 1e-9, "row {g}");
            let r = b.col[g] * sc[g] / d[g];
            if b.edge[g] {
                assert!(g >= 40 && r < 0.5 && (b.col[g] / d[g] / b.band[0].1 - 1.0).abs() < 1e-8, "held {g}: fill {r}");
            } else {
                assert!((r / b.fill[0] - 1.0).abs() < 1e-8, "inside {g}: {r} against {}", b.fill[0]);
            }
        }
        assert!(b.edge[40..].iter().all(|&e| e) && b.fill[0] > 1.0);
        let total: f64 = (0..n).map(|g| b.col[g] * sc[g]).sum();
        assert!((total / sd - 1.0).abs() < 1e-9);
    }

    /// T-7110: multi-pack unit with many columns at both edges of the 20x pull cap (like
    /// Maharashtra at 5 km reach): safeguarded Anderson settles well inside the step cap and
    /// matches plain Furness's fixed point.
    /// Checks docs/demand-kernel.md "Gravity between zones".
    #[test]
    fn many_capped_columns_settle_and_match_furness() {
        let np = 4usize;
        let per = 40usize;
        let n = np * per;
        let mut seed = 42u64;
        let mut rnd = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 11) as f64 / (1u64 << 53) as f64
        };
        let mut x = vec![0f64; n];
        let mut y = vec![0f64; n];
        let mut o = vec![0f64; n];
        let mut d = vec![0f64; n];
        let mut part = vec![0u16; n];
        for p in 0..np {
            let cx = (p % 2) as f64 * 50.0;
            let cy = (p / 2) as f64 * 50.0;
            for i in 0..per {
                let g = p * per + i;
                part[g] = p as u16;
                if i < 15 {
                    x[g] = cx + (rnd() - 0.5) * 6.0;
                    y[g] = cy + (rnd() - 0.5) * 6.0;
                    o[g] = 100.0 + 400.0 * rnd();
                    d[g] = 40.0 + 160.0 * rnd();
                } else {
                    x[g] = cx + (rnd() - 0.5) * 90.0;
                    y[g] = cy + (rnd() - 0.5) * 90.0;
                    o[g] = 1.0 + 15.0 * rnd();
                    d[g] = 30.0 + 150.0 * rnd();
                }
            }
            let r = p * per..(p + 1) * per;
            let (so, sd): (f64, f64) = (o[r.clone()].iter().sum(), d[r.clone()].iter().sum());
            o[r].iter_mut().for_each(|v| *v *= sd / so);
        }
        let mut w = vec![0f64; n * n];
        for i in 0..n {
            for j in 0..n {
                let dist = ((x[i] - x[j]).powi(2) + (y[i] - y[j]).powi(2)).sqrt().max(1.0);
                let k = if part[i] == part[j] { 1.0 } else { 0.5 };
                w[i * n + j] = k * dist.powf(-1.0) * (-dist / 5.0).exp();
            }
        }
        let sums = |v: &[f64], rows: bool| -> Vec<f64> {
            (0..n).map(|g| (0..n).map(|h| v[h] * if rows { w[g * n + h] } else { w[h * n + g] }).sum()).collect()
        };
        let zs: Vec<usize> = (0..n).collect();
        let z = vec![0f64; n];
        let fast = balance(&o, &d, &d, &z, &z, &zs, &part, np, 20.0, &sums, 1e-8, 120, 12, &mut |_, _, _| {});
        let slow = balance(&o, &d, &d, &z, &z, &zs, &part, np, 20.0, &sums, 1e-8, 5000, 0, &mut |_, _, _| {});
        let held_jobs: f64 = (0..n).filter(|&g| fast.edge[g]).map(|g| d[g]).sum();
        let total_jobs: f64 = d.iter().sum();
        assert!(held_jobs / total_jobs > 0.4, "expected >40% jobs at cap, got {:.1}%", 100.0 * held_jobs / total_jobs);
        assert!(fast.err < 1e-8, "anderson err {} after {} steps", fast.err, fast.steps);
        assert!(slow.err < 1e-8, "furness err {} after {} steps", slow.err, slow.steps);
        assert!(fast.steps * 3 < slow.steps, "anderson {} steps vs furness {}", fast.steps, slow.steps);
        for i in 0..n {
            for j in 0..n {
                let (a, b) = (slow.row[i] * slow.col[j], fast.row[i] * fast.col[j]);
                assert!((a - b).abs() <= 1e-5 * a.max(b).max(1e-300), "flow mismatch ({i}, {j}): {a} vs {b}");
            }
        }
    }
}

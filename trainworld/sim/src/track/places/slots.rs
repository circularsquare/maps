//! Where a bundle's lines are drawn at a zoom: side by side in the bundle's order round its smoothed middle (`g.mjs`
//! `draw` and `inLook`). Offsets are along the bundle's normal.

use super::bundle::{smooth_weighted, Run};
use super::near::Tracks;
use super::order::{middles_px, BundleOrder};
use super::{CENTRE_M, CENTRE_PX};

/// Offset from a bundle's middle of a slot `own` wide, where the slots are `all` wide together and those below it `before`.
#[inline]
fn slot_mid(before: f64, own: f64, all: f64) -> f64 {
    before + 0.5 * own - 0.5 * all
}

/// Offset of slot `i` of `n` from the bundle's middle where every slot is `slot_w_px` wide (px).
#[inline]
pub fn slot_px(i: usize, n: usize, slot_w_px: f64) -> f64 {
    slot_mid(i as f64, 1.0, n as f64) * slot_w_px
}

/// Where a bundle's lines lie across it in one view, stretch by stretch.
#[derive(Clone, Debug, Default)]
pub struct Slots {
    /// First place of each stretch over which neither the order nor a slot changes.
    pub cuts: Vec<usize>,
    /// Each stretch's lines, from the lowest to the highest, and their offsets from the bundle's middle (px).
    pub lines: Vec<Vec<(u32, f64)>>,
}

impl Slots {
    /// Every slot `slot_w_px` wide.
    pub fn even(order: &BundleOrder, slot_w_px: f64) -> Slots {
        let at = |v: &Vec<u32>| v.iter().enumerate().map(|(i, &l)| (l, slot_px(i, v.len(), slot_w_px))).collect();
        Slots { cuts: order.cuts.clone(), lines: order.lines.iter().map(at).collect() }
    }

    /// Each slot as wide as its line is there. `wide` holds the strokes' widths, in line widths of `line_px`.
    pub fn by_width(tracks: &Tracks, run: &Run, order: &BundleOrder, wide: &[f64], line_px: f64) -> Slots {
        let n = run.s_m.len();
        let row_of = |line: u32| run.lines.binary_search_by_key(&line, |l| l.line).expect("a bundle has its tracks' lines");
        // A row of places for each of the bundle's lines.
        let mut widths = vec![0.0f64; run.lines.len() * n];
        for (j, hits) in run.hits.iter().enumerate() {
            for h in hits {
                let w = &mut widths[row_of(tracks.chains[h.chain as usize].line) * n + j];
                *w = w.max(wide[h.stroke as usize]);
            }
        }
        widths.chunks_exact_mut(n).for_each(fill_from_nearest);

        let mut out = Slots::default();
        for (a, b, lines) in order.stretches(n) {
            let rows: Vec<&[f64]> = lines.iter().map(|&l| &widths[row_of(l) * n..][..n]).collect();
            for j in a..b {
                if j > a && rows.iter().all(|w| w[j] == w[j - 1]) {
                    continue;
                }
                let all: f64 = rows.iter().map(|w| w[j]).sum();
                let mut before = 0.0;
                let mut here = Vec::with_capacity(lines.len());
                for (&line, w) in lines.iter().zip(&rows) {
                    here.push((line, slot_mid(before, w[j], all) * line_px));
                    before += w[j];
                }
                // A line by itself in the bundle stays in its middle however wide it gets.
                if j == a || out.lines.last() != Some(&here) {
                    out.cuts.push(j);
                    out.lines.push(here);
                }
            }
        }
        out
    }
}

/// Give each 0 the nearest value.
fn fill_from_nearest(v: &mut [f64]) {
    let known: Vec<usize> = (0..v.len()).filter(|&j| v[j] > 0.0).collect();
    for (q, &p) in known.iter().enumerate() {
        let from = if q == 0 { 0 } else { (known[q - 1] + p) / 2 + 1 };
        let to = known.get(q + 1).map_or(v.len(), |&next| (p + next) / 2 + 1);
        let w = v[p];
        v[from..to].fill(w);
    }
}

/// A bundle's middle at each place (px off the spine, at `px_u` px per plane unit), for a layout made at `layout_px_u`.
pub fn bundled_middles(run: &Run, order: &BundleOrder, layout_px_u: f64, px_u: f64) -> Vec<f64> {
    let k = px_u / layout_px_u;
    let r_m = CENTRE_M.max(CENTRE_PX / run.per_m(px_u));
    let raw: Vec<f64> = middles_px(run).into_iter().map(|d| d * k).collect();
    let mut out = Vec::with_capacity(raw.len());
    for (a, b, _) in order.stretches(raw.len()) {
        out.extend(smooth_weighted(&raw[a..b], &run.s_m[a..b], r_m));
    }
    out
}

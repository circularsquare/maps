//! Tracks from `line_polylines` rows, stroke joints and chains, and the segment-level grid search.

use std::collections::HashMap;

use crate::track::frame::merc_k;
use crate::track::params::{PAIR_COVER_M, TRACK_PITCH_M};

use super::{DD_SLOPE, JOINT_COS, JOINT_SLACK_M};

/// Stride, column and flag layout of a packed `line_polylines` buffer (supplied by `wasm::bundles`).
#[derive(Clone, Copy, Debug)]
pub struct PolylineLayout {
    pub row_stride: usize,
    pub pt_stride: usize,
    pub col_line: usize,
    pub col_run: usize,
    pub col_entry: usize,
    pub col_flags: usize,
    pub col_branch: usize,
    pub col_drawn_by: usize,
    pub col_first: usize,
    pub col_count: usize,
    pub pt_col_lane: usize,
    pub flag_blueprint: u32,
    pub flag_pair: u32,
    pub flag_stroke: u32,
    /// Drawn only where lines lie on their own track, so never given a place.
    pub flag_unplaced: u32,
}

#[derive(Clone, Debug)]
pub struct Stroke {
    pub line: u32,
    pub orig_row: u32,
    pub turned: bool,
    pub is_double: bool,
    /// How far its rails lie off its middle at each end, ground m: 0 for a single.
    pub half_m: [f64; 2],
    pub is_blueprint: bool,
    pub x: Vec<f64>,
    pub y: Vec<f64>,
    /// The track's own points where `x` and `y` are eased onto a double's middle, else empty.
    pub own: Vec<(f64, f64)>,
    pub cum_m: Vec<f64>,
    pub tot_m: f64,
    pub chain: u32,
    /// Start offset of this stroke in its chain's `cum_m` (includes joint gaps).
    pub chain_off_m: f64,
    pub chain_dir: i8,
}

#[derive(Clone, Debug)]
pub struct Chain {
    pub line: u32,
    /// `(stroke_idx, dir)` in canonical traversal order (`1` forward, `-1` backward).
    pub parts: Vec<(usize, i8)>,
    pub x: Vec<f64>,
    pub y: Vec<f64>,
    pub cum_m: Vec<f64>,
    pub tot_m: f64,
}

/// Two stroke ends that meet and lost the mate race in `chainsOf`: no chain runs on through them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tie {
    pub a_stroke: usize,
    pub a_end: u8,
    pub b_stroke: usize,
    pub b_end: u8,
}

#[derive(Clone, Debug, Default)]
pub struct Tracks {
    pub strokes: Vec<Stroke>,
    /// By packed row: the stroke it is drawn by, its own or the one its `drawn_by` names. None for a row too short to draw.
    pub stroke_of: Vec<Option<usize>>,
    pub chains: Vec<Chain>,
    /// By stroke end (`2 * stroke + end`): the number of the point where it meets others, if it does.
    pub meets: Vec<Option<usize>>,
    pub ties: Vec<Tie>,
}

impl Stroke {
    /// The track's own point at vertex `k`.
    #[inline]
    pub fn own_at(&self, k: usize) -> (f64, f64) {
        self.own.get(k).copied().unwrap_or((self.x[k], self.y[k]))
    }

    /// Ground metres of vertex `k` along the stroke's chain.
    #[inline]
    pub fn chain_m(&self, k: usize) -> f64 {
        self.chain_off_m + if self.chain_dir > 0 { self.cum_m[k] } else { self.tot_m - self.cum_m[k] }
    }

    /// How far the stroke is eased off its own track `chain_m` metres along its chain (plane units).
    pub fn lift_at(&self, chain_m: f64) -> (f64, f64) {
        if self.own.is_empty() {
            return (0.0, 0.0);
        }
        let on = chain_m - self.chain_off_m;
        let m = if self.chain_dir > 0 { on } else { self.tot_m - on };
        let k = self.cum_m.partition_point(|&v| v <= m).clamp(1, self.x.len() - 1) - 1;
        let (a, b) = (self.cum_m[k], self.cum_m[k + 1]);
        let f = if b > a { ((m - a) / (b - a)).clamp(0.0, 1.0) } else { 0.0 };
        let by = |k: usize| (self.x[k] - self.own[k].0, self.y[k] - self.own[k].1);
        let (p, q) = (by(k), by(k + 1));
        (p.0 + (q.0 - p.0) * f, p.1 + (q.1 - p.1) * f)
    }
}

#[derive(Clone, Copy, Debug)]
struct EndPt {
    stroke: usize,
    end: u8,
    x: f64,
    y: f64,
    dx: f64,
    dy: f64,
    len: f64,
    half_m: f64,
}

#[derive(Clone, Copy, Debug)]
struct Joint {
    a: usize,
    ae: u8,
    b: usize,
    be: u8,
    gap_m: f64,
}

fn cum_ground_m(x: &[f64], y: &[f64]) -> Vec<f64> {
    let mut cum = Vec::with_capacity(x.len());
    cum.push(0.0);
    let mut acc = 0.0;
    for i in 1..x.len() {
        let k = merc_k(0.5 * (y[i - 1] + y[i]));
        acc += (x[i] - x[i - 1]).hypot(y[i] - y[i - 1]) / k;
        cum.push(acc);
    }
    cum
}

fn cum_plane_len(x: &[f64], y: &[f64]) -> Vec<f64> {
    let mut cum = Vec::with_capacity(x.len());
    cum.push(0.0);
    let mut acc = 0.0;
    for i in 1..x.len() {
        acc += (x[i] - x[i - 1]).hypot(y[i] - y[i - 1]);
        cum.push(acc);
    }
    cum
}

fn end_tangent(x: &[f64], y: &[f64], end: u8) -> (f64, f64, f64) {
    let n = x.len();
    if end == 0 {
        for q in 1..n {
            let dx = x[0] - x[q];
            let dy = y[0] - y[q];
            let h = dx.hypot(dy);
            if h >= 1e-6 {
                return (dx, dy, h);
            }
        }
        let dx = x[0] - x[1];
        let dy = y[0] - y[1];
        (dx, dy, dx.hypot(dy).max(1e-12))
    } else {
        for q in (0..n - 1).rev() {
            let dx = x[n - 1] - x[q];
            let dy = y[n - 1] - y[q];
            let h = dx.hypot(dy);
            if h >= 1e-6 {
                return (dx, dy, h);
            }
        }
        let dx = x[n - 1] - x[n - 2];
        let dy = y[n - 1] - y[n - 2];
        (dx, dy, dx.hypot(dy).max(1e-12))
    }
}

fn cmp_pt(a: (f64, f64), b: (f64, f64)) -> std::cmp::Ordering {
    a.0.total_cmp(&b.0).then_with(|| a.1.total_cmp(&b.1))
}

fn cmp_pts(ax: &[f64], ay: &[f64], bx: &[f64], by: &[f64]) -> std::cmp::Ordering {
    for i in 0..ax.len().min(bx.len()) {
        let o = cmp_pt((ax[i], ay[i]), (bx[i], by[i]));
        if o != std::cmp::Ordering::Equal {
            return o;
        }
    }
    ax.len().cmp(&bx.len())
}

/// Turn `(x, y)` to the lexicographically smaller of its forward and reversed point lists; returns whether it was turned.
fn canonicalize_dir(x: &mut [f64], y: &mut [f64]) -> bool {
    let n = x.len();
    for i in 0..n / 2 {
        match cmp_pt((x[i], y[i]), (x[n - 1 - i], y[n - 1 - i])) {
            std::cmp::Ordering::Less => return false,
            std::cmp::Ordering::Greater => {
                x.reverse();
                y.reverse();
                return true;
            }
            std::cmp::Ordering::Equal => {}
        }
    }
    false
}

fn find_joints(strokes: &[Stroke]) -> Vec<Joint> {
    let mut by_line: HashMap<u32, Vec<EndPt>> = HashMap::new();
    for (s_idx, s) in strokes.iter().enumerate() {
        let n = s.x.len();
        for end in [0u8, 1u8] {
            let k = if end == 0 { 0 } else { n - 1 };
            let (dx, dy, len) = end_tangent(&s.x, &s.y, end);
            by_line.entry(s.line).or_default().push(EndPt {
                stroke: s_idx,
                end,
                x: s.x[k],
                y: s.y[k],
                dx,
                dy,
                len,
                half_m: s.half_m[end as usize],
            });
        }
    }

    let mut joints = Vec::new();
    for ends in by_line.values_mut() {
        ends.sort_by(|a, b| a.x.total_cmp(&b.x).then_with(|| a.y.total_cmp(&b.y)));
        for i in 0..ends.len() {
            let p = ends[i];
            // As far as the two widest doubles reach.
            let max_d = (PAIR_COVER_M + JOINT_SLACK_M) * merc_k(p.y) * 1.05 + 1.0;
            for q in &ends[i + 1..] {
                if q.x - p.x > max_d {
                    break;
                }
                if (q.y - p.y).abs() > max_d || p.stroke == q.stroke {
                    continue;
                }
                let k = merc_k(0.5 * (p.y + q.y));
                let gap_m = (p.x - q.x).hypot(p.y - q.y) / k;
                if gap_m > p.half_m + q.half_m + JOINT_SLACK_M {
                    continue;
                }
                let cos = (p.dx * q.dx + p.dy * q.dy) / (p.len * q.len);
                if cos > JOINT_COS {
                    continue;
                }
                let (a, ae, b, be) = if (p.stroke, p.end) < (q.stroke, q.end) {
                    (p.stroke, p.end, q.stroke, q.end)
                } else {
                    (q.stroke, q.end, p.stroke, p.end)
                };
                joints.push(Joint { a, ae, b, be, gap_m });
            }
        }
    }
    joints
}

/// Insert interpolated vertices at sorted plane distances `cuts` along `(x, y)` so linear easing ends cleanly.
fn insert_plane_cuts(x: &mut Vec<f64>, y: &mut Vec<f64>, cum_plane: &[f64], cuts: &[f64]) {
    if cuts.is_empty() {
        return;
    }
    let mut nx = Vec::with_capacity(x.len() + cuts.len());
    let mut ny = Vec::with_capacity(y.len() + cuts.len());
    let mut ci = 0usize;
    nx.push(x[0]);
    ny.push(y[0]);
    for k in 0..x.len() - 1 {
        let a = cum_plane[k];
        let b = cum_plane[k + 1];
        while ci < cuts.len() && cuts[ci] <= b - 1e-6 {
            let d = cuts[ci];
            ci += 1;
            if d > a + 1e-6 && b > a {
                let f = (d - a) / (b - a);
                nx.push(x[k] + (x[k + 1] - x[k]) * f);
                ny.push(y[k] + (y[k + 1] - y[k]) * f);
            }
        }
        nx.push(x[k + 1]);
        ny.push(y[k + 1]);
    }
    *x = nx;
    *y = ny;
}

/// The first of the group `a` is in, where `up` leads each member towards it.
pub(super) fn root(up: &mut [usize], mut a: usize) -> usize {
    while up[a] != a {
        up[a] = up[up[a]];
        a = up[a];
    }
    a
}

/// `Tracks::stroke_of` of `strokes`, laid out from the rows of `buf`.
fn strokes_of_rows(buf: &[f64], layout: PolylineLayout, strokes: &[Stroke]) -> Vec<Option<usize>> {
    let n_rows = buf[0] as usize;
    let col = |i: usize, c: usize| buf[1 + i * layout.row_stride + c];
    let mut own: Vec<Option<usize>> = vec![None; n_rows];
    for (s, stroke) in strokes.iter().enumerate() {
        own[stroke.orig_row as usize] = Some(s);
    }
    // By line, its stroke rows in the order `drawn_by` counts them.
    let mut drawing: HashMap<u32, Vec<usize>> = HashMap::new();
    for i in 0..n_rows {
        if col(i, layout.col_flags) as u32 & layout.flag_stroke != 0 {
            drawing.entry(col(i, layout.col_line) as u32).or_default().push(i);
        }
    }
    (0..n_rows)
        .map(|i| {
            own[i].or_else(|| {
                let n = usize::try_from(col(i, layout.col_drawn_by) as i32).ok()?;
                own[*drawing.get(&(col(i, layout.col_line) as u32))?.get(n)?]
            })
        })
        .collect()
}

/// The two stroke ends (`2 * stroke + end`) wherever a run goes from one stroke to the next, whatever the angle.
fn route_joints(buf: &[f64], layout: PolylineLayout, strokes: &[Stroke], stroke_of: &[Option<usize>]) -> Vec<[usize; 2]> {
    let n_rows = buf[0] as usize;
    let col = |i: usize, c: usize| buf[1 + i * layout.row_stride + c];
    let run_of = |i: usize| [layout.col_line, layout.col_run, layout.col_branch].map(|c| col(i, c) as i64);
    let mut routed: Vec<(usize, usize)> = (0..n_rows)
        .filter(|&i| col(i, layout.col_flags) as u32 & layout.flag_stroke == 0)
        .filter_map(|i| Some((i, stroke_of[i]?)))
        .collect();
    // Stable: the pieces one entry is cut into share its number and are packed in travel order.
    routed.sort_by_key(|&(i, _)| (run_of(i), col(i, layout.col_entry) as i64));

    // The end of its stroke at which the run leaves row `i`, or comes in to it.
    let end_of = |(i, si): (usize, usize), leaves: bool| -> Option<usize> {
        let s = &strokes[si];
        if s.orig_row as usize == i {
            return Some(2 * si + usize::from(leaves != s.turned));
        }
        let (first, count) = (col(i, layout.col_first) as usize, col(i, layout.col_count) as usize);
        let k = if leaves { count.checked_sub(1)? } else { 0 };
        let p = 1 + n_rows * layout.row_stride + (first + k) * layout.pt_stride;
        let (x, y) = (*buf.get(p)?, *buf.get(p + 1)?);
        let far_m = [0, s.x.len() - 1].map(|k| (s.x[k] - x).hypot(s.y[k] - y) / merc_k(y));
        let end = usize::from(far_m[1] < far_m[0]);
        // Further off, the row ends partway along the stroke.
        (far_m[end] <= s.half_m[end] + JOINT_SLACK_M).then_some(2 * si + end)
    };
    routed
        .windows(2)
        .filter(|w| run_of(w[0].0) == run_of(w[1].0))
        .filter_map(|w| Some([end_of(w[0], true)?, end_of(w[1], false)?]))
        .filter(|[a, b]| a != b)
        .collect()
}

/// By stroke end (`2 * stroke + end`): the point where it meets others, if it does. Ends at one point share a number,
/// also where two of them meet only through a third.
fn meeting_points(strokes: usize, pairs: impl Iterator<Item = [usize; 2]>) -> Vec<Option<usize>> {
    let mut up: Vec<usize> = (0..2 * strokes).collect();
    let mut met = vec![false; up.len()];
    for pair in pairs {
        let [a, b] = pair.map(|e| {
            met[e] = true;
            root(&mut up, e)
        });
        up[a.max(b)] = a.min(b);
    }
    (0..up.len()).map(|e| met[e].then(|| root(&mut up, e))).collect()
}

/// Ease the ends that meet at a double onto its middle (`rule.mjs` `DD`). A point where ends meet has one place, the
/// end of its first double, and every end there goes straight towards it, so no two are drawn wider apart than they lie.
fn ease_onto_doubles(strokes: &mut [Stroke], meets: &[Option<usize>]) {
    let end_at = |s: &Stroke, end: usize| {
        let k = if end == 0 { 0 } else { s.x.len() - 1 };
        (s.x[k], s.y[k])
    };
    let mut place: Vec<Option<(f64, f64)>> = vec![None; meets.len()];
    for (e, p) in meets.iter().enumerate() {
        if let Some(p) = p.filter(|_| strokes[e / 2].is_double) {
            place[p].get_or_insert(end_at(&strokes[e / 2], e % 2));
        }
    }

    for (i, s) in strokes.iter_mut().enumerate() {
        let to = [0, 1].map(|end| {
            let (at, to) = (end_at(s, end), place[meets[2 * i + end]?]?);
            ((to.0 - at.0).hypot(to.1 - at.1) / merc_k(at.1) >= 0.05).then_some(to)
        });
        if to == [None; 2] {
            continue;
        }
        let cum = cum_plane_len(&s.x, &s.y);
        let tot = cum[cum.len() - 1];
        // The shift at each end and how far in it reaches, never past the other end, which has a place of its own.
        let by = [0, 1].map(|end| {
            let (at, to) = (end_at(s, end), to[end]?);
            let d = (to.0 - at.0, to.1 - at.1);
            Some((d, (d.0.hypot(d.1) / DD_SLOPE).min(tot)))
        });
        let mut cuts: Vec<f64> = Vec::new();
        for (end, (_, len)) in by.iter().enumerate().filter_map(|(end, b)| Some((end, (*b)?))) {
            if len < tot - 1e-3 {
                cuts.push(if end == 0 { len } else { tot - len });
            }
        }
        cuts.sort_by(f64::total_cmp);
        cuts.dedup_by(|a, b| (*a - *b).abs() < 1e-6);
        insert_plane_cuts(&mut s.x, &mut s.y, &cum, &cuts);

        s.own = s.x.iter().copied().zip(s.y.iter().copied()).collect();
        let cum = cum_plane_len(&s.x, &s.y);
        let last = cum.len() - 1;
        for (end, (d, len)) in by.iter().enumerate().filter_map(|(end, b)| Some((end, (*b)?))) {
            for k in 0..=last {
                let far = if end == 0 { cum[k] } else { cum[last] - cum[k] };
                let w = (1.0 - far / len).max(0.0);
                s.x[k] += d.0 * w;
                s.y[k] += d.1 * w;
            }
        }
        // To the digit, so a chain that runs on has no gap there.
        for (k, to) in [(0, to[0]), (last, to[1])] {
            if let Some(to) = to {
                (s.x[k], s.y[k]) = to;
            }
        }
        s.cum_m = cum_ground_m(&s.x, &s.y);
        s.tot_m = *s.cum_m.last().unwrap_or(&0.0);
    }
}

/// Build flattened chain geometry and the exact starting `cum_m` offset of each part (including joint gaps).
fn build_chain_geom(strokes: &[Stroke], parts: &[(usize, i8)]) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
    let cap: usize = parts.iter().map(|&(si, _)| strokes[si].x.len()).sum();
    let mut cx: Vec<f64> = Vec::with_capacity(cap);
    let mut cy: Vec<f64> = Vec::with_capacity(cap);
    let mut part_vtx = Vec::with_capacity(parts.len());
    for &(si, dir) in parts {
        let s = &strokes[si];
        let n = s.x.len();
        let mut first_idx = None;
        for i in 0..n {
            let k = if dir > 0 { i } else { n - 1 - i };
            let (px, py) = (s.x[k], s.y[k]);
            if let (Some(&lx), Some(&ly)) = (cx.last(), cy.last()) {
                if (px - lx).hypot(py - ly) < 1e-9 {
                    if first_idx.is_none() {
                        first_idx = Some(cx.len() - 1);
                    }
                    continue;
                }
            }
            if first_idx.is_none() {
                first_idx = Some(cx.len());
            }
            cx.push(px);
            cy.push(py);
        }
        part_vtx.push(first_idx.unwrap_or(0));
    }
    let cum_m = cum_ground_m(&cx, &cy);
    let part_offs = part_vtx.into_iter().map(|idx| cum_m[idx]).collect();
    (cx, cy, cum_m, part_offs)
}

impl Tracks {
    /// Parse `line_polylines` (`[row_count, rows x row_stride, points x pt_stride]`) into
    /// canonicalized strokes, joints, chains, and loose-end ties. Order- and direction-independent.
    pub fn from_polylines(buf: &[f64], layout: PolylineLayout) -> Tracks {
        if buf.is_empty() {
            return Tracks::default();
        }
        let n_rows = buf[0] as usize;
        let pts_start = 1 + n_rows * layout.row_stride;
        if n_rows == 0 || buf.len() < pts_start {
            return Tracks { stroke_of: vec![None; n_rows], ..Tracks::default() };
        }

        let mut strokes = Vec::with_capacity(n_rows);
        for i in 0..n_rows {
            let r = 1 + i * layout.row_stride;
            let flags = buf[r + layout.col_flags] as u32;
            let drawn_by = buf[r + layout.col_drawn_by] as i32;
            if (drawn_by >= 0 && (flags & layout.flag_stroke) == 0) || (flags & layout.flag_unplaced) != 0 {
                continue;
            }
            let first = buf[r + layout.col_first] as usize;
            let count = buf[r + layout.col_count] as usize;
            if count < 2 {
                continue;
            }
            let p_end = pts_start + (first + count) * layout.pt_stride;
            if p_end > buf.len() {
                continue;
            }

            let line = buf[r + layout.col_line] as u32;
            let mut x: Vec<f64> = Vec::with_capacity(count);
            let mut y: Vec<f64> = Vec::with_capacity(count);
            let mut half_m = [0, count - 1].map(|k| {
                0.5 * TRACK_PITCH_M * buf[pts_start + (first + k) * layout.pt_stride + layout.pt_col_lane]
            });
            let is_double = (flags & layout.flag_pair) != 0 || half_m.iter().any(|&h| h > 0.0);
            for k in 0..count {
                let p = pts_start + (first + k) * layout.pt_stride;
                let px = buf[p];
                let py = buf[p + 1];
                if let (Some(&lx), Some(&ly)) = (x.last(), y.last()) {
                    if (px - lx).hypot(py - ly) < 1e-9 {
                        continue;
                    }
                }
                x.push(px);
                y.push(py);
            }
            if x.len() < 2 {
                continue;
            }
            let turned = canonicalize_dir(&mut x, &mut y);
            if turned {
                half_m.reverse();
            }
            let cum_m = cum_ground_m(&x, &y);
            let tot_m = *cum_m.last().unwrap_or(&0.0);
            if tot_m < 1e-6 {
                continue;
            }
            strokes.push(Stroke {
                line,
                orig_row: i as u32,
                turned,
                is_double,
                half_m,
                is_blueprint: (flags & layout.flag_blueprint) != 0,
                x,
                y,
                own: Vec::new(),
                cum_m,
                tot_m,
                chain: 0,
                chain_off_m: 0.0,
                chain_dir: 1,
            });
        }

        // Canonicalize input order once: every later stroke index, joint, chain and tie follows from geometry alone.
        strokes.sort_by(|a, b| {
            a.line
                .cmp(&b.line)
                .then_with(|| a.is_double.cmp(&b.is_double))
                .then_with(|| a.is_blueprint.cmp(&b.is_blueprint))
                .then_with(|| cmp_pts(&a.x, &a.y, &b.x, &b.y))
        });

        let joints = find_joints(&strokes);

        // Score candidates on un-eased endpoints (matching `f.mjs` `chainsOf`); canonical stroke indices break exact ties.
        let mut cand: Vec<(f64, Joint)> = joints
            .iter()
            .copied()
            .map(|j| (j.gap_m - strokes[j.a].tot_m.min(strokes[j.b].tot_m) * 1e-4, j))
            .collect();
        cand.sort_by(|x, y| {
            x.0.total_cmp(&y.0)
                .then_with(|| (x.1.a, x.1.ae, x.1.b, x.1.be).cmp(&(y.1.a, y.1.ae, y.1.b, y.1.be)))
        });

        let stroke_of = strokes_of_rows(buf, layout, &strokes);
        let by_route = route_joints(buf, layout, &strokes, &stroke_of);
        let on_ground = joints.iter().map(|j| [2 * j.a + j.ae as usize, 2 * j.b + j.be as usize]);
        let meets = meeting_points(strokes.len(), on_ground.chain(by_route));
        ease_onto_doubles(&mut strokes, &meets);

        let mut mate: Vec<Option<(usize, u8)>> = vec![None; strokes.len() * 2];
        let mut ties = Vec::new();
        for (_, j) in cand {
            let p = j.a * 2 + j.ae as usize;
            let q = j.b * 2 + j.be as usize;
            if mate[p].is_some() || mate[q].is_some() {
                ties.push(Tie { a_stroke: j.a, a_end: j.ae, b_stroke: j.b, b_end: j.be });
            } else {
                mate[p] = Some((j.b, j.be));
                mate[q] = Some((j.a, j.ae));
            }
        }

        let mut done = vec![false; strokes.len()];
        let mut chains = Vec::new();
        for s0 in 0..strokes.len() {
            if done[s0] {
                continue;
            }
            let mut s = s0;
            let mut end = 0u8;
            // Each stroke end has at most one mate, so walking back either hits a free end or returns to `s0`.
            while let Some((t, k)) = mate[s * 2 + end as usize] {
                if t == s0 {
                    break;
                }
                s = t;
                end = 1 - k;
            }
            let mut parts = Vec::new();
            let mut dir: i8 = if end == 0 { 1 } else { -1 };
            loop {
                if done[s] {
                    break;
                }
                done[s] = true;
                parts.push((s, dir));
                let exit_end = if dir > 0 { 1usize } else { 0usize };
                let Some((next_s, next_end)) = mate[s * 2 + exit_end] else { break };
                if done[next_s] {
                    break;
                }
                dir = if next_end == 0 { 1 } else { -1 };
                s = next_s;
            }
            let (x, y, cum_m, part_offs) = build_chain_geom(&strokes, &parts);
            let tot_m = *cum_m.last().unwrap_or(&0.0);
            let line = strokes[parts[0].0].line;
            let c_idx = chains.len() as u32;
            for (p_idx, &(si, d)) in parts.iter().enumerate() {
                strokes[si].chain = c_idx;
                strokes[si].chain_off_m = part_offs[p_idx];
                strokes[si].chain_dir = d;
            }
            chains.push(Chain { line, parts, x, y, cum_m, tot_m });
        }

        Tracks { strokes, stroke_of, chains, meets, ties }
    }

    /// Total track length in kilometres.
    pub fn total_km(&self) -> f64 {
        self.strokes.iter().map(|s| s.tot_m).sum::<f64>() / 1000.0
    }
}

impl Chain {
    /// Interpolated `(x, y)` at ground distance `s_m`, advancing cursor `k`.
    #[inline]
    pub fn pos_at(&self, s_m: f64, k: &mut usize) -> (f64, f64) {
        let n = self.x.len();
        if s_m <= 0.0 || n < 2 {
            return (self.x[0], self.y[0]);
        }
        if s_m >= self.tot_m {
            return (self.x[n - 1], self.y[n - 1]);
        }
        while *k + 1 < n - 1 && self.cum_m[*k + 1] < s_m {
            *k += 1;
        }
        while *k > 0 && self.cum_m[*k] > s_m {
            *k -= 1;
        }
        let a = self.cum_m[*k];
        let b = self.cum_m[*k + 1];
        let f = if b > a { ((s_m - a) / (b - a)).clamp(0.0, 1.0) } else { 0.0 };
        (self.x[*k] + (self.x[*k + 1] - self.x[*k]) * f, self.y[*k] + (self.y[*k + 1] - self.y[*k]) * f)
    }

    /// Visit samples every `step_m` metres along the chain with `(s_m, x, y, nx, ny)`.
    #[cfg(test)]
    pub fn for_each_sample(&self, step_m: f64, mut visit: impl FnMut(f64, f64, f64, f64, f64)) {
        if self.tot_m <= 1e-6 || step_m <= 0.0 {
            return;
        }
        let mut kp = 0usize;
        let mut kc = 0usize;
        let mut kn = 0usize;
        let mut s_m = 0.0_f64;
        loop {
            let cur = s_m.min(self.tot_m);
            let (x, y) = self.pos_at(cur, &mut kc);
            let (px, py) = self.pos_at((cur - step_m).max(0.0), &mut kp);
            let (nx_p, ny_p) = self.pos_at((cur + step_m).min(self.tot_m), &mut kn);
            let dx = nx_p - px;
            let dy = ny_p - py;
            let h = dx.hypot(dy);
            if h >= 1e-6 {
                visit(cur, x, y, -dy / h, dx / h);
            }
            if cur >= self.tot_m - 1e-9 {
                break;
            }
            s_m += step_m;
        }
    }
}

/// One stroke crossing a perpendicular ray.
#[derive(Clone, Copy, Debug)]
pub struct Hit {
    pub stroke: u32,
    pub chain: u32,
    /// Ground metres along `chain` (matching `Chain.cum_m`).
    pub chain_m: f64,
    pub d: f64,
    pub c: f64,
}

/// Whether two hits of one stroke are one pass of it at the plane's `y`: between two passes the track goes further along
/// than across, by more than a hit's tolerance `tol` at each end.
#[inline]
fn same_pass(p: &Hit, q: &Hit, y: f64, tol: f64) -> bool {
    (p.chain_m - q.chain_m).abs() * merc_k(y) <= (p.d - q.d).abs() + 4.0 * tol
}

/// Spatial hash grid storing decimated track segments in every square they cross.
pub struct Grid {
    cell: f64,
    mask: usize,
    keys: Vec<i64>,
    from: Vec<u32>,
    len: Vec<u32>,
    list: Vec<u32>,
    px: Vec<f64>,
    py: Vec<f64>,
    pm: Vec<f64>,
    p_stroke: Vec<u32>,
    p_chain: Vec<u32>,
}

#[inline]
fn cell_key(a: i64, b: i64) -> i64 {
    (a << 32) ^ (b & 0xffff_ffff)
}

#[inline]
fn cell_hash(k: i64) -> usize {
    ((k as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32) as usize
}

/// Enumerate every grid cell `(cx, cy)` whose `pad`-expanded square intersects segment `(ax, ay)-(bx, by)`.
fn seg_cells(ax: f64, ay: f64, bx: f64, by: f64, cell: f64, pad: f64, mut emit: impl FnMut(i64, i64)) {
    let inv = 1.0 / cell;
    let x_min = ax.min(bx);
    let x_max = ax.max(bx);
    let y_min = ay.min(by);
    let y_max = ay.max(by);
    let cx0 = ((x_min - pad) * inv).floor() as i64;
    let cx1 = ((x_max + pad) * inv).floor() as i64;
    let cy0 = ((y_min - pad) * inv).floor() as i64;
    let cy1 = ((y_max + pad) * inv).floor() as i64;

    let nx = (cx1 - cx0 + 1) as u64;
    let ny = (cy1 - cy0 + 1) as u64;
    if nx * ny <= 4 {
        for cx in cx0..=cx1 {
            for cy in cy0..=cy1 {
                emit(cx, cy);
            }
        }
        return;
    }

    let dx = bx - ax;
    let dy = by - ay;
    if nx <= ny {
        for cx in cx0..=cx1 {
            let sx0 = cx as f64 * cell - pad;
            let sx1 = (cx + 1) as f64 * cell + pad;
            let (t0, t1) = if dx.abs() < 1e-12 {
                (0.0, 1.0)
            } else {
                let a = (sx0 - ax) / dx;
                let b = (sx1 - ax) / dx;
                (a.min(b).max(0.0), a.max(b).min(1.0))
            };
            if t0 > t1 {
                continue;
            }
            let ya = ay + t0 * dy;
            let yb = ay + t1 * dy;
            let r0 = ((ya.min(yb) - pad) * inv).floor() as i64;
            let r1 = ((ya.max(yb) + pad) * inv).floor() as i64;
            for cy in r0.max(cy0)..=r1.min(cy1) {
                emit(cx, cy);
            }
        }
    } else {
        for cy in cy0..=cy1 {
            let sy0 = cy as f64 * cell - pad;
            let sy1 = (cy + 1) as f64 * cell + pad;
            let (t0, t1) = if dy.abs() < 1e-12 {
                (0.0, 1.0)
            } else {
                let a = (sy0 - ay) / dy;
                let b = (sy1 - ay) / dy;
                (a.min(b).max(0.0), a.max(b).min(1.0))
            };
            if t0 > t1 {
                continue;
            }
            let xa = ax + t0 * dx;
            let xb = ax + t1 * dx;
            let c0 = ((xa.min(xb) - pad) * inv).floor() as i64;
            let c1 = ((xa.max(xb) + pad) * inv).floor() as i64;
            for cx in c0.max(cx0)..=c1.min(cx1) {
                emit(cx, cy);
            }
        }
    }
}

impl Grid {
    /// Build a segment grid by walking canonical `tracks.chains` and each chain's `parts` in
    /// canonical direction, skipping interior vertices nearer than `min_step_m` ground metres.
    /// `max_tol` (plane units) is the largest per-query tolerance that will be passed to `crossing`.
    pub fn new(tracks: &Tracks, cell: f64, min_step_m: f64, max_tol: f64) -> Grid {
        let mut px = Vec::new();
        let mut py = Vec::new();
        let mut pm = Vec::new();
        let mut p_stroke = Vec::new();
        let mut p_chain = Vec::new();
        let mut segs: Vec<u32> = Vec::new();

        for (c_idx, ch) in tracks.chains.iter().enumerate() {
            for &(s_idx, dir) in &ch.parts {
                let s = &tracks.strokes[s_idx];
                let n = s.x.len();
                if n < 2 {
                    continue;
                }
                let at = |i: usize| -> usize { if dir > 0 { i } else { n - 1 - i } };
                let cm = |k: usize| -> f64 {
                    s.chain_off_m + if dir > 0 { s.cum_m[k] } else { s.tot_m - s.cum_m[k] }
                };
                let k0 = at(0);
                let mut last_m = cm(k0);
                px.push(s.x[k0]);
                py.push(s.y[k0]);
                pm.push(last_m);
                p_stroke.push(s_idx as u32);
                p_chain.push(c_idx as u32);
                for i in 1..n {
                    let k = at(i);
                    let m = cm(k);
                    if i + 1 == n || m - last_m >= min_step_m {
                        segs.push((px.len() - 1) as u32);
                        px.push(s.x[k]);
                        py.push(s.y[k]);
                        pm.push(m);
                        p_stroke.push(s_idx as u32);
                        p_chain.push(c_idx as u32);
                        last_m = m;
                    }
                }
            }
        }

        let pad = max_tol + 1e-6;
        let mut entries: Vec<(i64, u32)> = Vec::with_capacity(segs.len() * 2);
        for &p in &segs {
            let i = p as usize;
            seg_cells(px[i], py[i], px[i + 1], py[i + 1], cell, pad, |cx, cy| {
                entries.push((cell_key(cx, cy), p));
            });
        }

        // Open-addressed table sized for <= 50% load factor even if every entry has a unique key.
        let size = (entries.len().max(32) * 2).next_power_of_two();
        let mask = size - 1;
        let mut keys = vec![0i64; size];
        let mut len = vec![0u32; size];
        let mut slots = Vec::with_capacity(entries.len());

        for &(k, _) in &entries {
            let mut h = cell_hash(k) & mask;
            while len[h] != 0 && keys[h] != k {
                h = (h + 1) & mask;
            }
            keys[h] = k;
            len[h] += 1;
            slots.push(h as u32);
        }

        let mut from = vec![0u32; size];
        let mut sum = 0u32;
        for h in 0..size {
            from[h] = sum;
            sum += len[h];
        }
        let mut fill = from.clone();
        let mut list = vec![0u32; sum as usize];
        for (idx, &(_, p)) in entries.iter().enumerate() {
            let h = slots[idx] as usize;
            list[fill[h] as usize] = p;
            fill[h] += 1;
        }

        Grid { cell, mask, keys, from, len, list, px, py, pm, p_stroke, p_chain }
    }

    #[inline]
    fn slot(&self, k: i64) -> usize {
        let mut h = cell_hash(k) & self.mask;
        while self.len[h] != 0 && self.keys[h] != k {
            h = (h + 1) & self.mask;
        }
        h
    }

    #[inline]
    fn test_seg(&self, p: usize, x: f64, y: f64, nx: f64, ny: f64, ux: f64, uy: f64, r: f64, tol: f64, out: &mut Vec<Hit>) {
        let ax = self.px[p] - x;
        let ay = self.py[p] - y;
        let bx = self.px[p + 1] - x;
        let by = self.py[p + 1] - y;
        let ta = ax * ux + ay * uy;
        let tb = bx * ux + by * uy;
        if ta.min(tb) > tol || ta.max(tb) < -tol {
            return;
        }
        let f = if ta != tb { (-ta / (tb - ta)).clamp(0.0, 1.0) } else { 0.0 };
        let d = (ax + (bx - ax) * f) * nx + (ay + (by - ay) * f) * ny;
        if d.abs() > r {
            return;
        }
        let dx = bx - ax;
        let dy = by - ay;
        let l = dx.hypot(dy);
        if l < 1e-6 {
            return;
        }
        let c = ((dx * ux + dy * uy) / l).abs();
        let stroke = self.p_stroke[p];
        let chain = self.p_chain[p];
        let chain_m = self.pm[p] + (self.pm[p + 1] - self.pm[p]) * f;
        let hit = Hit { stroke, chain, chain_m, d, c };
        match out.iter().position(|q| q.stroke == stroke && same_pass(q, &hit, y, tol)) {
            Some(i) => {
                let diff = out[i].d.abs() - d.abs();
                if diff > 1e-12 || (diff.abs() <= 1e-12 && chain_m < out[i].chain_m) {
                    out[i] = hit;
                }
            }
            None => out.push(hit),
        }
    }

    /// Every pass of a stroke along the normal `(nx, ny)` out to `r` either way, with lateral
    /// tolerance `tol` (must be `<= max_tol` passed to `Grid::new`). Returns squares walked.
    ///
    /// Kept as its own non-inlined function so V8's WASM tier-up promotes it per call rather than
    /// running the caller's whole loop in Liftoff.
    #[inline(never)]
    pub fn crossing(&self, x: f64, y: f64, nx: f64, ny: f64, r: f64, tol: f64, out: &mut Vec<Hit>) -> u32 {
        out.clear();
        let (ux, uy) = (ny, -nx);
        let ax = x - nx * r;
        let ay = y - ny * r;
        let bx = x + nx * r;
        let by = y + ny * r;
        let dx = bx - ax;
        let dy = by - ay;
        let inv = 1.0 / self.cell;

        let mut cx = (ax * inv).floor() as i64;
        let mut cy = (ay * inv).floor() as i64;
        let ex = (bx * inv).floor() as i64;
        let ey = (by * inv).floor() as i64;

        let step_x = if dx > 0.0 { 1i64 } else if dx < 0.0 { -1 } else { 0 };
        let step_y = if dy > 0.0 { 1i64 } else if dy < 0.0 { -1 } else { 0 };
        let t_delta_x = if dx != 0.0 { (self.cell / dx).abs() } else { f64::INFINITY };
        let t_delta_y = if dy != 0.0 { (self.cell / dy).abs() } else { f64::INFINITY };
        let mut t_max_x = if dx > 0.0 {
            ((cx + 1) as f64 * self.cell - ax) / dx
        } else if dx < 0.0 {
            (cx as f64 * self.cell - ax) / dx
        } else {
            f64::INFINITY
        };
        let mut t_max_y = if dy > 0.0 {
            ((cy + 1) as f64 * self.cell - ay) / dy
        } else if dy < 0.0 {
            (cy as f64 * self.cell - ay) / dy
        } else {
            f64::INFINITY
        };

        let max_steps = ((ex - cx).abs() + (ey - cy).abs() + 2) as u32;
        let mut squares = 0u32;
        for _ in 0..max_steps {
            squares += 1;
            let h = self.slot(cell_key(cx, cy));
            let n = self.len[h];
            if n != 0 {
                let start = self.from[h] as usize;
                for &p in &self.list[start..start + n as usize] {
                    self.test_seg(p as usize, x, y, nx, ny, ux, uy, r, tol, out);
                }
            }
            if cx == ex && cy == ey {
                break;
            }
            if t_max_x < t_max_y {
                cx += step_x;
                t_max_x += t_delta_x;
            } else {
                cy += step_y;
                t_max_y += t_delta_y;
            }
        }
        out.sort_unstable_by(|p, q| {
            p.d.total_cmp(&q.d)
                .then_with(|| p.chain.cmp(&q.chain))
                .then_with(|| p.chain_m.total_cmp(&q.chain_m))
        });
        squares
    }

    /// Reference brute-force scan over every segment in the grid, for testing `crossing`.
    #[cfg(test)]
    pub fn crossing_all(&self, x: f64, y: f64, nx: f64, ny: f64, r: f64, tol: f64, out: &mut Vec<Hit>) {
        out.clear();
        let (ux, uy) = (ny, -nx);
        for p in 0..self.px.len().saturating_sub(1) {
            if self.p_stroke[p] != self.p_stroke[p + 1] {
                continue;
            }
            self.test_seg(p, x, y, nx, ny, ux, uy, r, tol, out);
        }
        out.sort_unstable_by(|p, q| {
            p.d.total_cmp(&q.d)
                .then_with(|| p.chain.cmp(&q.chain))
                .then_with(|| p.chain_m.total_cmp(&q.chain_m))
        });
    }
}

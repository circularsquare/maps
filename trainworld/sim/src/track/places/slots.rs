//! Where a bundle's lines are drawn at a zoom, in its two looks, and the zoom it goes from one to the
//! other (`g.mjs` `draw`, `inLook`, `spread`, `bareZoom` and `pieces`).
//!
//! Bundled: side by side in the bundle's order round its smoothed middle. On their own tracks: each line
//! on its track, pushed only as far as its neighbours need. Offsets are along the bundle's normal.

use crate::track::frame::merc_k;
use crate::track::params::TRACK_PITCH_M;

use super::bundle::{smooth_weighted, BundleResult, Run};
use super::near::{root, Tracks};
use super::order::{cheapest_sides, middles_px, place_len_m, BundleOrder};
use super::{
    px_per_unit, Widths, CENTRE_M, CENTRE_PX, OPEN_COMPARE_ZOOM, OPEN_FIRST_ZOOM, OPEN_LAST_ZOOM, OPEN_LINK_PX,
    OPEN_SHARE, OWN_BACK_M, OWN_OVER_M, OWN_SAME_M, SAME_TRACK_M, SIDE_RAMP_PX,
};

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

/// The bundled look's middle at each place (px off the spine, at `px_u` px per plane unit), for a layout made at `layout_px_u`.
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

/// The share left at `per_m` px a metre of an ease onto a double, `len_px` long there: it goes as the double's two
/// rails are drawn apart (`strokeWidth.ts` `lineGrowth` and `lineSpreadPx`).
pub fn ease_left(len_px: f64, per_m: f64, lone_px: f64) -> f64 {
    let apart = ((7.0 * TRACK_PITCH_M * per_m / lone_px - 4.0) / 3.0).clamp(0.0, 1.0);
    (1.0 - apart).min(0.5 * lone_px / len_px)
}

/// Where a track is drawn on its own (px off the spine): `d` off it, and what is left of its `ease`.
fn drawn_px(d: f64, ease: (f64, f64), per_m: f64, px_u: f64, lone_px: f64) -> f64 {
    if ease.1 < 1e-9 { d * px_u } else { (d + ease.0 * ease_left(ease.1 * px_u, per_m, lone_px)) * px_u }
}

/// A line's track at one place of a bundle, or two of its tracks nearer than `OWN_SAME_M`.
#[derive(Clone, Copy, Debug)]
pub struct OwnGroup {
    pub chain: u32,
    pub real_line: u32,
    /// Offset of the track, before easing (plane units).
    pub d: f64,
    /// How far easing moves it across the bundle, and in all (plane units).
    ease: (f64, f64),
    /// Ground metres to the nearest place where this one and the next in the order change sides.
    pub turn_m: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct OwnTrack {
    pub chain: u32,
    /// Index in the place's groups.
    pub group: u32,
    d: f64,
    ease: (f64, f64),
}

impl OwnTrack {
    /// Where the track is drawn before any push (px off the spine).
    pub fn at_px(&self, per_m: f64, px_u: f64, lone_px: f64) -> f64 {
        drawn_px(self.d, self.ease, per_m, px_u, lone_px)
    }
}

/// The order of a bundle's tracks zoomed in: as they lie, but for short crosses that go over by little (`OWN_OVER_M`). On a
/// shared track two keep the side they come from or go to, and change sides where the bundle does.
#[derive(Clone, Debug, Default)]
pub struct OwnLook {
    groups: Vec<OwnGroup>,
    group_from: Vec<usize>,
    tracks: Vec<OwnTrack>,
    track_from: Vec<usize>,
}

impl OwnLook {
    /// Groups at place `j`, from the lowest offset to the highest.
    pub fn groups_at(&self, j: usize) -> &[OwnGroup] {
        &self.groups[self.group_from[j]..self.group_from[j + 1]]
    }

    /// Groups at the places before `j`.
    pub fn groups_from(&self, j: usize) -> usize {
        self.group_from[j]
    }

    /// Groups at every place together.
    pub fn groups_len(&self) -> usize {
        self.groups.len()
    }

    pub fn tracks_at(&self, j: usize) -> &[OwnTrack] {
        &self.tracks[self.track_from[j]..self.track_from[j + 1]]
    }

    /// Where each group at place `j` is drawn (px off the spine), at `px_u` px per plane unit. `wide` gives the room its
    /// `i`th group takes beside another line's (px).
    pub fn places_px(&self, j: usize, per_m: f64, px_u: f64, lone_px: f64, wide: impl Fn(usize) -> f64, out: &mut Vec<f64>) {
        let v = self.groups_at(j);
        out.clear();
        out.extend(v.iter().map(|g| drawn_px(g.d, g.ease, per_m, px_u, lone_px)));
        side_by_side(out, |i| {
            if v[i].real_line == v[i + 1].real_line {
                0.0
            } else {
                0.5 * (wide(i) + wide(i + 1)) * (v[i].turn_m * per_m / SIDE_RAMP_PX).min(1.0)
            }
        });
    }

    /// Each group's width (px), from the strokes' own in `wide` (line widths of `line_px`). `run` is the look's bundle.
    pub fn widths_px(&self, run: &Run, wide: &[f64], line_px: f64) -> Vec<f64> {
        let mut out = vec![0.0f64; self.groups.len()];
        for (j, hits) in run.hits.iter().enumerate() {
            // `own_look` made a track of each hit, in this order.
            for (t, h) in self.tracks_at(j).iter().zip(hits) {
                let w = &mut out[self.group_from[j] + t.group as usize];
                *w = w.max(wide[h.stroke as usize] * line_px);
            }
        }
        out
    }
}

/// Move `d` the least in total so that each stays at least `gap(i)` below the next, in this order.
fn side_by_side(d: &mut [f64], gap: impl Fn(usize) -> f64) {
    // Take the gaps out, and what is left to do is to pool the ones out of order.
    let mut pools: Vec<(f64, usize)> = Vec::with_capacity(d.len());
    let mut at = 0.0;
    for i in 0..d.len() {
        if i > 0 {
            at += gap(i - 1);
        }
        let mut c = (d[i] - at, 1usize);
        while let Some(&(s, n)) = pools.last() {
            if s / (n as f64) < c.0 / c.1 as f64 {
                break;
            }
            c = (c.0 + s, c.1 + n);
            pools.pop();
        }
        pools.push(c);
    }
    let mut i = 0;
    at = 0.0;
    for (s, n) in pools {
        for _ in 0..n {
            if i > 0 {
                at += gap(i - 1);
            }
            d[i] = s / n as f64 + at;
            i += 1;
        }
    }
}

/// What two tracks pay per metre of shared track to lie the other way round than in the bundle: next to nothing beside a
/// change of side, so it only settles where on the shared track they change.
const SHARED_COST: f64 = 1e-3;

/// Two tracks' sides along a bundle, side 1 where the second lies higher.
struct PairSides {
    /// First place of the stretch they are together on, and what each side costs at its places (ground metres).
    from: usize,
    cost: Vec<[f64; 2]>,
    /// `(place, side, whether they change sides there)`, in place order.
    sides: Vec<(usize, usize, bool)>,
    /// Sides asked for so far, in place order.
    read: usize,
}

impl PairSides {
    /// Settle the stretch together. A change costs half of `OWN_BACK_M`, so two of them nearer than that never pay for
    /// tracks that could be drawn either way round in between.
    fn settle(&mut self) {
        let v = cheapest_sides(&self.cost, 0.5 * OWN_BACK_M);
        for (i, &side) in v.iter().enumerate() {
            if i == 0 || side != v[i - 1] {
                self.sides.push((self.from + i, side, i > 0));
            }
        }
        self.cost.clear();
    }

    fn side_at(&mut self, j: usize) -> usize {
        while self.read + 1 < self.sides.len() && self.sides[self.read + 1].0 <= j {
            self.read += 1;
        }
        self.sides[self.read].1
    }
}

/// The zoomed-in order of the bundles `list`, one look each. `orders` goes with `list`.
pub fn own_looks(tracks: &Tracks, bundles: &BundleResult, list: &[usize], orders: &[BundleOrder]) -> Vec<OwnLook> {
    list.iter().zip(orders).map(|(&r, o)| own_look(tracks, &bundles.runs[r], o)).collect()
}

fn own_look(tracks: &Tracks, run: &Run, order: &BundleOrder) -> OwnLook {
    let n = run.s_m.len();
    let mut look = OwnLook { group_from: vec![0], track_from: vec![0], ..Default::default() };
    for (j, hits) in run.hits.iter().enumerate() {
        let from = look.groups.len();
        let same = OWN_SAME_M * merc_k(run.y[j]);
        for q in hits {
            let real_line = tracks.chains[q.chain as usize].real_line;
            // The bundle was found on the eased tracks. Zoomed in, the lines go back to the tracks themselves.
            let by = tracks.strokes[q.stroke as usize].lift_at(q.chain_m);
            let ease = (by.0 * run.nx[j] + by.1 * run.ny[j], by.0.hypot(by.1));
            let d = q.d - ease.0;
            let at = look.groups[from..]
                .iter()
                .position(|g| g.real_line == real_line && (g.chain == q.chain || (g.d - d).abs() < same))
                .unwrap_or_else(|| {
                    look.groups.push(OwnGroup { chain: q.chain, real_line, d, ease, turn_m: f64::INFINITY });
                    look.groups.len() - 1 - from
                });
            look.tracks.push(OwnTrack { chain: q.chain, group: at as u32, d, ease });
        }
        look.group_from.push(look.groups.len());
        look.track_from.push(look.tracks.len());
    }

    let mut chains: Vec<u32> = look.groups.iter().map(|g| g.chain).collect();
    chains.sort_unstable();
    chains.dedup();
    let local: Vec<usize> = look.groups.iter().map(|g| chains.binary_search(&g.chain).unwrap()).collect();
    let mut pair_of = vec![u32::MAX; chains.len() * chains.len()];
    let mut pairs: Vec<PairSides> = Vec::new();

    let len_m = place_len_m(&run.s_m);
    // By chain: its line's place in the bundle's order.
    let mut rank = vec![0; chains.len()];
    for (from, to, lines) in order.stretches(n) {
        for (r, &c) in rank.iter_mut().zip(&chains) {
            *r = lines.iter().position(|&l| l == tracks.chains[c as usize].line).unwrap_or(usize::MAX);
        }
        for j in from..to {
            let at = look.group_from[j]..look.group_from[j + 1];
            let k_y = merc_k(run.y[j]);
            for i in at.clone() {
                for k in at.clone() {
                    let (a, b) = (local[i], local[k]);
                    if a >= b {
                        continue;
                    }
                    let id = &mut pair_of[a * chains.len() + b];
                    if *id == u32::MAX {
                        *id = pairs.len() as u32;
                        pairs.push(PairSides { from: j, cost: Vec::new(), sides: Vec::new(), read: 0 });
                    }
                    let p = &mut pairs[*id as usize];
                    if p.from + p.cost.len() < j {
                        p.settle();
                        p.from = j;
                    }
                    let d_m = (look.groups[k].d - look.groups[i].d) / k_y;
                    let (second_higher, other_way) = if d_m.abs() <= SAME_TRACK_M {
                        (rank[b] >= rank[a], SHARED_COST * len_m[j])
                    } else {
                        (d_m > 0.0, if d_m.abs() <= OWN_OVER_M { len_m[j] } else { f64::INFINITY })
                    };
                    p.cost.push(if second_higher { [other_way, 0.0] } else { [0.0, other_way] });
                }
            }
        }
    }
    let mut turned = vec![false; n];
    for p in &mut pairs {
        p.settle();
        for &(j, _, _) in &p.sides {
            turned[j] = true;
        }
    }

    // Sort each place's groups by those sides. The order holds until a pair turns or a track comes or goes.
    let mut ranked: Vec<usize> = Vec::new();
    let mut was: Vec<usize> = Vec::new();
    let mut new_at: Vec<u32> = Vec::new();
    let mut wins: Vec<usize> = Vec::new();
    for j in 0..n {
        let at = look.group_from[j]..look.group_from[j + 1];
        let here = &local[at.clone()];
        if turned[j] || was != here {
            wins.clear();
            wins.resize(here.len(), 0);
            for i in 0..here.len() {
                for k in 0..here.len() {
                    if here[i] < here[k] {
                        let p = &mut pairs[pair_of[here[i] * chains.len() + here[k]] as usize];
                        wins[if p.side_at(j) == 1 { k } else { i }] += 1;
                    }
                }
            }
            let g = &look.groups[at.clone()];
            ranked.clear();
            ranked.extend(0..here.len());
            ranked.sort_by(|&p, &q| wins[p].cmp(&wins[q]).then_with(|| g[p].d.total_cmp(&g[q].d)));
            was.clear();
            was.extend_from_slice(here);
        }

        let mut sorted: Vec<OwnGroup> = ranked.iter().map(|&i| look.groups[at.start + i]).collect();
        for i in 0..ranked.len().saturating_sub(1) {
            let (a, b) = (here[ranked[i]], here[ranked[i + 1]]);
            let p = &pairs[pair_of[a.min(b) * chains.len() + a.max(b)] as usize];
            sorted[i].turn_m = p
                .sides
                .iter()
                .filter(|x| x.2)
                .map(|x| (run.s_m[j] - 0.5 * (run.s_m[x.0 - 1] + run.s_m[x.0])).abs())
                .fold(f64::INFINITY, f64::min);
        }
        new_at.clear();
        new_at.resize(ranked.len(), 0);
        for (to, &i) in ranked.iter().enumerate() {
            new_at[i] = to as u32;
        }
        look.groups[at].copy_from_slice(&sorted);
        for t in &mut look.tracks[look.track_from[j]..look.track_from[j + 1]] {
            t.group = new_at[t.group as usize];
        }
    }
    look
}

/// A part of a bundle that goes from the bundled look to the lines' own tracks as one.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Piece {
    pub from: usize,
    /// The zoom it opens at.
    pub opens: f64,
}

/// The zoom each piece of the bundles `list` opens at, by bundle. `orders` and `looks` go with `list`;
/// `layout_zoom` is 15, since a slot has one width from there in.
pub fn opening_zooms(
    tracks: &Tracks,
    bundles: &BundleResult,
    list: &[usize],
    orders: &[BundleOrder],
    looks: &[OwnLook],
    layout_zoom: f64,
    w: &Widths,
) -> Vec<Vec<Piece>> {
    let slot_w_px = w.slot_px;
    let layout_px_u = px_per_unit(layout_zoom);
    let px_u = px_per_unit(OPEN_COMPARE_ZOOM);
    let mut index = vec![usize::MAX; bundles.runs.len()];
    let mut member = vec![false; tracks.chains.len()];

    // By bundle and place: whether the two looks agree there, in order and within one slot, and which part it is in.
    let mut calm: Vec<Vec<bool>> = Vec::with_capacity(list.len());
    let mut part: Vec<Vec<usize>> = Vec::with_capacity(list.len());
    let mut starts: Vec<(usize, usize)> = Vec::new();
    // By part: each place's zoom and the metres it stands for.
    let mut bare: Vec<Vec<(f64, f64)>> = Vec::new();
    let mut own: Vec<f64> = Vec::new();

    for (at, ((&r, order), look)) in list.iter().zip(orders).zip(looks).enumerate() {
        index[r] = at;
        let run = &bundles.runs[r];
        let n = run.s_m.len();
        let per_m = run.per_m(px_u);
        let middle = bundled_middles(run, order, layout_px_u, px_u);
        let len_m = place_len_m(&run.s_m);
        let mut calm_r: Vec<bool> = Vec::with_capacity(n);
        let mut part_r: Vec<usize> = Vec::with_capacity(n);
        for (a, b, lines) in order.stretches(n) {
            for j in a..b {
                look.places_px(j, per_m, px_u, w.lone_px, |_| slot_w_px, &mut own);
                let slot_of = |chain: u32| {
                    let line = tracks.chains[chain as usize].line;
                    lines.iter().position(|&l| l == line).expect("a track's line is in the order")
                };
                // How far the two looks lie apart, and the furthest a track lies off the bundle's middle.
                let (mut off, mut out) = (0.0f64, 0.0f64);
                for t in look.tracks_at(j) {
                    off = off.max((own[t.group as usize] - middle[j] - slot_px(slot_of(t.chain), lines.len(), slot_w_px)).abs());
                    out = out.max((t.at_px(per_m, px_u, w.lone_px) - middle[j]).abs());
                }
                let same_order = look.groups_at(j).windows(2).all(|g| slot_of(g[0].chain) <= slot_of(g[1].chain));
                // A bundle is cut only where opening one side and not the other changes nothing: neither where a line
                // lies nor in what order. Near a crossing the lines close up, so how far apart the looks are isn't enough.
                let is_calm = same_order && off < slot_w_px;
                if j == 0 || (is_calm && !calm_r[j - 1]) {
                    starts.push((at, j));
                    bare.push(Vec::new());
                }
                calm_r.push(is_calm);
                part_r.push(bare.len() - 1);
                // The bundle keeps its width as the map grows, so a track is at its edge at one zoom.
                let half_px = 0.5 * slot_w_px * lines.len() as f64;
                let zoom = if out > 0.0 { OPEN_COMPARE_ZOOM + (half_px / out).log2() } else { f64::INFINITY };
                bare.last_mut().unwrap().push((zoom, len_m[j]));
            }
        }
        calm.push(calm_r);
        part.push(part_r);
        for t in &look.tracks {
            member[t.chain as usize] = true;
        }
    }

    // Parts of two bundles that a track runs straight on between open together.
    let mut up: Vec<usize> = (0..bare.len()).collect();
    let owners = &bundles.owners;
    for ch in (0..tracks.chains.len()).filter(|&ch| member[ch]) {
        let mut last: Option<(usize, usize)> = None;
        for slot in owners.base[ch]..owners.base[ch] + owners.len[ch] {
            if owners.owner[slot] < 0 {
                continue;
            }
            let r = owners.owner[slot] as usize;
            if let Some((o, was)) = last {
                if o != r && index[o] != usize::MAX && index[r] != usize::MAX {
                    let gap_m = (slot - was - 1) as f64 * owners.step_m;
                    let ends = [(o, was), (r, slot)].map(|(q, s)| (index[q], bundles.runs[q].place_near(owners.own_s[s])));
                    if gap_m * bundles.runs[o].per_m(layout_px_u) < OPEN_LINK_PX && ends.iter().all(|&(q, j)| !calm[q][j]) {
                        let [a, b] = ends.map(|(q, j)| root(&mut up, part[q][j]));
                        up[a] = b;
                    }
                }
            }
            last = Some((r, slot));
        }
    }

    let mut joined: Vec<Vec<(f64, f64)>> = vec![Vec::new(); bare.len()];
    for (p, v) in bare.iter().enumerate() {
        joined[root(&mut up, p)].extend_from_slice(v);
    }
    let opens: Vec<f64> = joined
        .iter_mut()
        .map(|v| {
            v.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.total_cmp(&b.1)));
            let share = OPEN_SHARE * v.iter().map(|x| x.1).sum::<f64>();
            let mut m = 0.0;
            let zoom = v.iter().find(|x| {
                m += x.1;
                m >= share
            });
            zoom.map_or(OPEN_LAST_ZOOM, |x| x.0.clamp(OPEN_FIRST_ZOOM, OPEN_LAST_ZOOM))
        })
        .collect();

    let mut out: Vec<Vec<Piece>> = vec![Vec::new(); list.len()];
    for (p, &(at, from)) in starts.iter().enumerate() {
        out[at].push(Piece { from, opens: opens[root(&mut up, p)] });
    }
    out
}

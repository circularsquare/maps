//! The place table: where every point of a drawn line lies at each zoom, one row a point in each view laid out: Line
//! view's, then Traffic's.
//!
//! A row holds the point's move off its own track in its bundle at four zooms (east and south, in line widths), and its
//! share at each (0 at a line's full width, 1 at a slot's). A move is the way to the bundle's middle, which grows with the
//! ground, and from there to the line's slot, which doesn't. The slot's part at zoom 13 is stored too: it is the whole move
//! where the ground is nothing, so further out each line is at its bundle's middle plus its slot. Zoomed in, the app fades both out for the whole map at once
//! (`rendererParts.ts` `placesClosed`), so nothing is stored for a line on its own track. Between two pieces of a layout
//! a line jumps, and each jump is spread over the track either side of it (`f.mjs` `ease`). Ends that meet store one place.

use std::collections::HashMap;

use crate::track::frame::merc_k;

use super::near::{Chain, PolylineLayout, Stroke, Tracks};
use super::order::stretch_of;
use super::slots::{bundled_middles, Slots};
use super::{px_per_unit, Laid, LaidZoom, Widths};

/// Numbers a row: the slot's part of the first of `KEY`'s moves, a move for each of `KEY` (each east and south), then a
/// share for each.
pub const STRIDE: usize = MOVES_AT + 3 * KEYS;
/// Units per line width and share.
pub const SCALE: i16 = 1024;

const KEYS: usize = 4;
const MOVES_AT: usize = 2;
const SHARES_AT: usize = MOVES_AT + 2 * KEYS;

/// A jump is spread over at least this much either side, and turns 1 in 5, or up to 1 in 2.5 once that would take
/// more than `EASE_LONG_PX`.
const EASE_MIN_PX: f64 = 30.0;
const EASE_SLOPE: f64 = 0.2;
const EASE_STEEP: f64 = 0.4;
const EASE_LONG_PX: f64 = 120.0;
/// How fast the spread shrinks along a bundle, away from the place that needs it.
const EASE_DECAY: f64 = 0.7;
/// A smaller jump is none (px).
const SAME_PX: f64 = 0.02;

/// How far a place between two stored points may lie off the straight line between them, in table units (0.1 px).
const BEND: f64 = 12.0;

#[derive(Clone, Copy)]
struct Key {
    zoom: f64,
    /// Index in `LAYOUT_ZOOMS`.
    layout: usize,
}

/// What each of a row's moves is for (`linePlace.ts` `PLACE_KEYS`). Past 15 a slot keeps its width and its distance from the
/// track grows with the ground, until bundles are open everywhere: at 17.1 on the equator, sooner anywhere else.
const KEY: [Key; KEYS] = [
    Key { zoom: 13.0, layout: 2 },
    Key { zoom: 14.0, layout: 1 },
    Key { zoom: 15.0, layout: 0 },
    Key { zoom: 17.2, layout: 0 },
];

/// A move in px along the plane's axes, the share, and the slot's part of the move (0 but at the first of `KEY`).
type Move = [f64; 5];

const STILL: Move = [0.0; 5];

/// How far a line is moved, px. Further out than the first key its slot's part counts alone.
fn move_px(m: &Move) -> f64 {
    m[0].hypot(m[1]).max(m[3].hypot(m[4]))
}

type Row = [i16; STRIDE];

#[inline]
fn lerp(a: f64, b: f64, f: f64) -> f64 {
    a + (b - a) * f
}

/// 0 to 1 over 0 to 1, flat at both ends.
#[inline]
fn ramp(t: f64) -> f64 {
    let t = t.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// How far either side a jump of `px` is spread (px).
pub fn spread_px(px: f64) -> f64 {
    EASE_MIN_PX.max((px / EASE_SLOPE).min(EASE_LONG_PX.max(px / EASE_STEEP)))
}

/// Places along a chain, one a slot of `OwnerMap`, with the last at the chain's end.
#[derive(Clone, Copy)]
struct Samples {
    step_m: f64,
    slots: usize,
    n: usize,
    tot_m: f64,
}

impl Samples {
    fn of(laid: &Laid, c: usize) -> Samples {
        let owners = &laid.zooms[0].res.owners;
        let slots = owners.len[c];
        Samples { step_m: owners.step_m, slots, n: slots.max(2), tot_m: laid.tracks.chains[c].tot_m }
    }

    fn m(&self, i: usize) -> f64 {
        if i + 1 == self.n { self.tot_m } else { i as f64 * self.step_m }
    }

    fn slot(&self, i: usize) -> usize {
        i.min(self.slots - 1)
    }

    /// The sample before `m`, and how far on to the next.
    fn at(&self, m: f64) -> (usize, f64) {
        let i = ((m / self.step_m).max(0.0) as usize).min(self.n - 2);
        let (a, b) = (self.m(i), self.m(i + 1));
        (i, if b > a { ((m - a) / (b - a)).clamp(0.0, 1.0) } else { 0.0 })
    }

    /// Every sample within `reach_m` of `m`, and at most one more either side.
    fn within(&self, m: f64, reach_m: f64) -> std::ops::Range<usize> {
        let a = ((m - reach_m) / self.step_m).floor().max(0.0) as usize;
        let b = ((m + reach_m) / self.step_m).ceil().max(0.0) as usize + 1;
        a.min(self.n - 1)..b.min(self.n)
    }
}

/// Where a chain passes a point at which ends meet.
#[derive(Clone, Copy)]
struct Stop {
    m: f64,
    joint: usize,
}

/// The points where ends meet.
struct Stops {
    by_chain: Vec<Vec<Stop>>,
    /// By stroke end, as `Tracks.meets`: where it lies along its chain, m, halfway over what gap there is where the
    /// chain runs on.
    end_m: Vec<f64>,
}

impl Stops {
    fn of(laid: &Laid) -> Stops {
        let tracks = &laid.tracks;
        let joint = &tracks.meets;
        let mut end_m: Vec<f64> = Vec::with_capacity(joint.len());
        for s in &tracks.strokes {
            end_m.extend([s.chain_m(0), s.chain_m(s.x.len() - 1)]);
        }
        let mut by_chain: Vec<Vec<Stop>> = vec![Vec::new(); tracks.chains.len()];
        for (stops, ch) in by_chain.iter_mut().zip(&tracks.chains) {
            let mut last: Option<usize> = None;
            for &(s, dir) in &ch.parts {
                let ends = if dir > 0 { [2 * s, 2 * s + 1] } else { [2 * s + 1, 2 * s] };
                for e in ends {
                    let Some(here) = joint[e] else { continue };
                    // A chain runs on from one stroke to the next only where their ends meet.
                    let on = last.filter(|&p| p / 2 != s && joint[p] == joint[e]);
                    if let Some(p) = on {
                        let m = 0.5 * (end_m[p] + end_m[e]);
                        (end_m[p], end_m[e]) = (m, m);
                        stops.last_mut().unwrap().m = m;
                    } else {
                        stops.push(Stop { m: end_m[e], joint: here });
                    }
                    last = Some(e);
                }
            }
        }
        Stops { by_chain, end_m }
    }

    /// Metres of vertex `k` of stroke `si` along its chain, an end's at the point where it meets others.
    fn vertex_m(&self, si: usize, s: &Stroke, k: usize) -> f64 {
        match k {
            0 => self.end_m[2 * si],
            k if k == s.x.len() - 1 => self.end_m[2 * si + 1],
            k => s.chain_m(k),
        }
    }
}

/// Shift a chain's samples to come in to each stop at the place an earlier chain set there, and set the rest. The
/// stops' own places are in `set`. `reach_m` gives how far either side a shift there is spread.
fn meet(at: Samples, v: &mut [Move], stops: &[Stop], set: &mut [Option<Move>], reach_m: impl Fn(f64, Move) -> f64) {
    let read = |v: &[Move], m: f64| -> Move {
        let (i, f) = at.at(m);
        std::array::from_fn(|q| lerp(v[i][q], v[i + 1][q], f))
    };
    // A stop is held where its place is set, or where the chain itself comes by twice.
    let held: Vec<Stop> = stops
        .iter()
        .enumerate()
        .filter(|&(q, s)| {
            set[s.joint].is_some() || stops.iter().enumerate().any(|(p, o)| p != q && o.joint == s.joint)
        })
        .map(|(_, s)| *s)
        .collect();
    for s in &held {
        let now = read(v, s.m);
        let Some(to) = set[s.joint] else {
            set[s.joint] = Some(now);
            continue;
        };
        let by: Move = std::array::from_fn(|k| to[k] - now[k]);
        if by.iter().all(|d| d.abs() < 1e-9) {
            continue;
        }
        // On each side the shift is over by the next held stop, so that one stays where it is.
        let full = 2.0 * reach_m(s.m, by);
        let reach = [-1.0, 1.0].map(|side| {
            held.iter().map(|o| side * (o.m - s.m)).filter(|&d| d > 1e-6).fold(full, f64::min)
        });
        for i in at.within(s.m, reach[0].max(reach[1])) {
            let past = at.m(i) - s.m;
            let w = 1.0 - ramp(past.abs() / reach[usize::from(past > 0.0)]);
            for (q, d) in v[i].iter_mut().zip(by) {
                *q += w * d;
            }
        }
    }
    for s in stops {
        if set[s.joint].is_none() {
            set[s.joint] = Some(read(v, s.m));
        }
    }
}

/// How much room the lines of every bundle take in one view.
pub struct View {
    /// By `LAYOUT_ZOOMS` and bundle.
    slots: Vec<Vec<Slots>>,
}

impl View {
    /// Line view: every line takes one slot's width.
    pub fn line(laid: &Laid) -> View {
        let slots = laid.zooms.iter().zip(&laid.widths).map(|(z, w)| z.orders.iter().map(|o| Slots::even(o, w.slot_px)).collect());
        View { slots: slots.collect() }
    }

    /// Traffic: a line is as wide as its riders make it, by packed row in `riders` (line widths).
    pub fn traffic(laid: &Laid, riders: &[f64]) -> View {
        let tracks = &laid.tracks;
        let wide: Vec<f64> = tracks.strokes.iter().map(|s| riders[s.orig_row as usize]).collect();
        let slots = laid.zooms.iter().zip(&laid.widths).map(|(z, w)| {
            z.res.runs.iter().zip(&z.orders).map(|(r, o)| Slots::by_width(tracks, r, o, &wide, w.line_px)).collect()
        });
        View { slots: slots.collect() }
    }
}

/// Every place along every chain, every `JOIN_STEP_M`, before it is written to rows.
pub struct Places {
    samples: Vec<Samples>,
    stops: Stops,
    pub views: Vec<ViewPlaces>,
}

/// One view's moves and shares.
pub struct ViewPlaces {
    /// By chain and sample, empty for a chain that never leaves its own track.
    pub stored: Vec<Vec<Row>>,
    /// The one place of each point where ends meet (`Tracks.meets`).
    joints: Vec<Row>,
}

/// Where a sample lies in a bundle.
#[derive(Clone, Copy)]
struct Spot {
    run: usize,
    /// Metres along the bundle's leading chain.
    s: f64,
    /// Nearest place.
    j: usize,
    /// `Run::spine_from`.
    spine: usize,
    stretch: usize,
}

/// A step in a chain's place.
struct Jump {
    m: f64,
    /// The first sample past it, which `m` may lie on.
    next: usize,
    by: Move,
    reach_m: f64,
    /// The bundles and places either side.
    ends: [Option<(usize, usize)>; 2],
}

/// Spread a jump over `reach_m` either side.
#[inline(never)]
fn ease(at: Samples, v: &mut [Move], j: &Jump, reach_m: f64) {
    for i in at.within(j.m, reach_m) {
        let w = ramp(0.5 * ((at.m(i) - j.m) / reach_m + 1.0)) - if i >= j.next { 1.0 } else { 0.0 };
        for (q, d) in v[i].iter_mut().zip(j.by) {
            *q += w * d;
        }
    }
}

/// How far vertex `k` was eased off its own track (plane units).
fn lift(s: &Stroke, k: usize) -> (f64, f64) {
    let (x, y) = s.own_at(k);
    (s.x[k] - x, s.y[k] - y)
}

/// A chain's sample on the plane, and `merc_k` there.
#[derive(Clone, Copy)]
struct Sampled {
    at: (f64, f64),
    k: f64,
}

#[inline(never)]
fn points_of(ch: &Chain, at: Samples) -> Vec<Sampled> {
    let mut k = 0;
    (0..at.n)
        .map(|i| {
            let p = ch.pos_at(at.m(i), &mut k);
            Sampled { at: p, k: merc_k(p.1) }
        })
        .collect()
}

/// The same by sample of a chain, empty where nothing is eased.
fn lifts_of(laid: &Laid, c: usize, at: Samples) -> Vec<(f64, f64)> {
    let strokes = &laid.tracks.strokes;
    let parts = &laid.tracks.chains[c].parts;
    if parts.iter().all(|&(s, _)| strokes[s].own.is_empty()) {
        return Vec::new();
    }
    let mut out = vec![(0.0, 0.0); at.n];
    for s in parts.iter().map(|p| &strokes[p.0]).filter(|s| !s.own.is_empty()) {
        for i in at.within(s.chain_off_m, s.tot_m) {
            let m = at.m(i);
            if m >= s.chain_off_m && m <= s.chain_off_m + s.tot_m {
                out[i] = s.lift_at(m);
            }
        }
    }
    out
}

/// A lift (plane units) at `px_u`, in px: onto the middle of the double it meets. On its own track (share 0) that is half
/// a line's width at the most, since a double reaches over both rails there; in a slot (share 1) it is all of it.
fn lift_px(off: (f64, f64), px_u: f64, lone_px: f64, share: f64) -> (f64, f64) {
    let (x, y) = (off.0 * px_u, off.1 * px_u);
    // Easing can take a share past 1, and more than the whole lift would draw the single past the double.
    let left = lerp((0.5 * lone_px / x.hypot(y).max(1e-9)).min(1.0), 1.0, share.clamp(0.0, 1.0));
    (x * left, y * left)
}

/// The places round `s` among `a..b`, and how far on from the first to the second. `near` is the one nearest `s` of all.
fn between(s_m: &[f64], s: f64, near: usize, a: usize, b: usize) -> (usize, usize, f64) {
    let mut j = near.clamp(a, b - 1);
    while j > a && s_m[j] > s {
        j -= 1;
    }
    while j + 1 < b && s_m[j + 1] <= s {
        j += 1;
    }
    let i = (j + 1).min(b - 1);
    let f = if i > j { ((s - s_m[j]) / (s_m[i] - s_m[j])).clamp(0.0, 1.0) } else { 0.0 };
    (j, i, f)
}

/// Where slot `slot` of chain `c` lies. `stretch_at` gives the stretch a bundle's place is in. `was` is the slot before,
/// near which it is looked for.
fn spot(z: &LaidZoom, stretch_at: impl Fn(usize, usize) -> usize, c: usize, slot: usize, was: Option<&Spot>) -> Option<Spot> {
    let owners = &z.res.owners;
    let q = owners.base[c] + slot;
    let r = usize::try_from(owners.owner[q]).ok()?;
    let (run, s) = (&z.res.runs[r], owners.own_s[q]);
    let was = was.filter(|w| w.run == r);
    let j = run.place_from(s, was.map(|w| w.j));
    let stretch = was.filter(|w| w.j == j).map_or_else(|| stretch_at(r, j), |w| w.stretch);
    Some(Spot { run: r, s, j, spine: run.spine_from(s, was.map(|w| w.spine)), stretch })
}

/// Each bundle's middles at one key (px), whatever the view.
fn middles_of(laid: &Laid, key: Key) -> Vec<Vec<f64>> {
    let z = &laid.zooms[key.layout];
    let at = |(r, o)| bundled_middles(r, o, px_per_unit(z.zoom), px_per_unit(key.zoom));
    z.res.runs.iter().zip(&z.orders).map(at).collect()
}

/// Reads one key's places off its layout, in one view.
struct Look<'a> {
    laid: &'a Laid,
    /// px a plane unit at the key.
    px_u: f64,
    z: &'a LaidZoom,
    w: Widths,
    /// By bundle.
    slots: &'a [Slots],
    /// `middles_of`.
    middles: &'a [Vec<f64>],
    /// The key whose slot part is stored.
    first: bool,
}

impl<'a> Look<'a> {
    fn new(laid: &'a Laid, view: &'a View, middles: &'a [Vec<f64>], key: Key) -> Look<'a> {
        let (z, w, slots) = (&laid.zooms[key.layout], laid.widths[key.layout], &view.slots[key.layout]);
        Look { laid, px_u: px_per_unit(key.zoom), z, w, slots, middles, first: key.zoom == KEY[0].zoom }
    }

    /// To its line's slot from the track's point, which `at_share` gives by share, px. None where the bundle has no slot for
    /// the line.
    fn to_slot(&self, c: usize, q: Spot, at_share: impl Fn(f64) -> (f64, f64)) -> Option<Move> {
        let (run, slots, px_u) = (&self.z.res.runs[q.run], &self.slots[q.run], self.px_u);
        let lines = &slots.lines[q.stretch];
        let line = self.laid.tracks.chains[c].line;
        let off = lines.iter().find(|l| l.0 == line)?.1;
        let end = slots.cuts.get(q.stretch + 1).copied().unwrap_or(run.s_m.len());
        let (j, i, f) = between(&run.s_m, q.s, q.j, slots.cuts[q.stretch], end);
        let mid = &self.middles[q.run];
        let d = lerp(mid[j], mid[i], f) + off;
        let (x, y, nx, ny) = run.spine_on(q.spine, q.s);
        let share = f64::from(u8::from(lines.len() > 1));
        let p = at_share(share);
        let slot = if self.first { off } else { 0.0 };
        Some([(x - p.0) * px_u + nx * d, (y - p.1) * px_u + ny * d, share, nx * slot, ny * slot])
    }

    /// A chain's places before easing, and where they jump. Empty for a chain in no bundle.
    ///
    /// Not inlined, as the rest here that runs once a chain or a row: V8 takes up its optimised code of a function at
    /// the next call, so a first call that is one long loop is slow to its end.
    #[inline(never)]
    fn moves(&self, c: usize, at: Samples, points: &[Sampled], lifts: &[(f64, f64)]) -> (Vec<Move>, Vec<Jump>) {
        let owners = &self.z.res.owners;
        if owners.owner[owners.base[c]..][..owners.len[c]].iter().all(|&o| o < 0) {
            return (Vec::new(), Vec::new());
        }
        let px_u = self.px_u;
        let mut out: Vec<Move> = Vec::with_capacity(at.n);
        let mut jumps = Vec::new();
        let mut was: Option<Spot> = None;
        for i in 0..at.n {
            let mut here = spot(self.z, |r, j| stretch_of(&self.slots[r].cuts, j), c, at.slot(i), was.as_ref());
            if was.is_none() && here.is_none() {
                out.push(STILL);
                continue;
            }
            // The point with its lift as drawn, which its row adds back.
            let at_share = |share: f64| {
                let p = points[i].at;
                let Some(&off) = lifts.get(i).filter(|o| **o != (0.0, 0.0)) else { return p };
                let left = lift_px(off, px_u, self.w.lone_px, share);
                (p.0 - off.0 + left.0 / px_u, p.1 - off.1 + left.1 / px_u)
            };
            let v = match here {
                Some(q) => self.to_slot(c, q, at_share).unwrap_or_else(|| {
                    here = None;
                    STILL
                }),
                None => STILL,
            };
            if i > 0 {
                let u = out[i - 1];
                let by: Move = std::array::from_fn(|q| v[q] - u[q]);
                let ds = at.m(i) - at.m(i - 1);
                let runs_on = match (was, here) {
                    (Some(a), Some(b)) => a.run == b.run && a.stretch == b.stretch && (a.s - b.s).abs() <= 3.0 * at.step_m,
                    _ => false,
                };
                // A line that gets thinner by some px counts as one that moves by as much.
                let len = move_px(&by).max(by[2].abs() * (self.w.lone_px - self.w.slot_px));
                if !runs_on && len > SAME_PX {
                    // A cut in a bundle's slots lies at one place for all its lines.
                    let f = match (was, here) {
                        (Some(a), Some(b)) if a.run == b.run && a.stretch != b.stretch && a.s != b.s => {
                            let s_m = &self.z.res.runs[a.run].s_m;
                            let cut = self.slots[a.run].cuts[a.stretch.max(b.stretch)];
                            ((0.5 * (s_m[cut - 1] + s_m[cut]) - a.s) / (b.s - a.s)).clamp(0.0, 1.0)
                        }
                        _ => 0.5,
                    };
                    jumps.push(Jump {
                        m: at.m(i - 1) + ds * f,
                        next: i,
                        by,
                        reach_m: spread_px(len) / (px_u * points[i].k),
                        ends: [was, here].map(|s| s.map(|s| (s.run, s.j))),
                    });
                }
            }
            out.push(v);
            was = here;
        }
        (out, jumps)
    }
}

/// Every chain's places at every key, in each of `views`.
pub fn places(laid: &Laid, views: &[View]) -> Places {
    let samples: Vec<Samples> = (0..laid.tracks.chains.len()).map(|c| Samples::of(laid, c)).collect();
    let stops = Stops::of(laid);
    let middles = KEY.map(|key| middles_of(laid, key));
    let views = views.iter().map(|v| view_places(laid, v, &middles, &samples, &stops)).collect();
    Places { samples, stops, views }
}

fn view_places(laid: &Laid, view: &View, middles: &[Vec<Vec<f64>>; KEYS], samples: &[Samples], stops: &Stops) -> ViewPlaces {
    let tracks = &laid.tracks;
    let n = tracks.chains.len();
    let mut joints: Vec<Row> = vec![[0; STRIDE]; tracks.meets.len()];

    // Every place goes into its row before it is eased, a chain at a time: as `Move`s they take four times the memory.
    let mut stored: Vec<Vec<Row>> = vec![Vec::new(); n];
    let looks: [Look; KEYS] = std::array::from_fn(|k| Look::new(laid, view, &middles[k], KEY[k]));
    // By key: how far a jump at each place of each bundle is spread, and each chain's jumps.
    let mut needs = KEY.map(|key| -> Vec<Vec<f64>> {
        laid.zooms[key.layout].res.runs.iter().map(|r| vec![0.0; r.s_m.len()]).collect()
    });
    let mut jumps = KEY.map(|_| -> Vec<Vec<Jump>> { Vec::with_capacity(n) });
    for c in 0..n {
        let at = samples[c];
        let (points, lifts) = (points_of(&tracks.chains[c], at), lifts_of(laid, c, at));
        for (k, look) in looks.iter().enumerate() {
            let (v, js) = look.moves(c, at, &points, &lifts);
            for j in &js {
                for (r, p) in j.ends.into_iter().flatten() {
                    needs[k][r][p] = needs[k][r][p].max(j.reach_m);
                }
            }
            jumps[k].push(js);
            if !v.is_empty() {
                if stored[c].is_empty() {
                    stored[c] = vec![[0; STRIDE]; at.n];
                }
                store(&mut stored[c], &v, k, per_width(look.w.line_px));
            }
        }
    }

    let mut v: Vec<Move> = Vec::new();
    for (k, ((key, mut need), jumps)) in KEY.iter().zip(needs).zip(jumps).enumerate() {
        // Lines side by side shift over one length, so they stay a slot apart on the way.
        for (f, run) in need.iter_mut().zip(&laid.zooms[key.layout].res.runs) {
            let s = &run.s_m;
            for j in 1..f.len() {
                f[j] = f[j].max(f[j - 1] - EASE_DECAY * (s[j] - s[j - 1]));
            }
            for j in (1..f.len()).rev() {
                f[j - 1] = f[j - 1].max(f[j] - EASE_DECAY * (s[j] - s[j - 1]));
            }
        }

        let per_width = per_width(laid.widths[key.layout].line_px);
        let mut set: Vec<Option<Move>> = vec![None; tracks.meets.len()];
        for &c in &laid.chains {
            let (at, here) = (samples[c], &stops.by_chain[c]);
            if stored[c].is_empty() {
                if here.iter().all(|s| set[s.joint].map_or(true, |m| m == STILL)) {
                    here.iter().for_each(|s| set[s.joint] = Some(STILL));
                    continue;
                }
                stored[c] = vec![[0; STRIDE]; at.n];
            }
            load(&stored[c], &mut v, k, per_width);
            for j in &jumps[c] {
                let reach = j.ends.iter().flatten().fold(j.reach_m, |h, &(r, p)| h.max(need[r][p]));
                ease(at, &mut v, j, reach);
            }
            meet(at, &mut v, here, &mut set, |m, by| {
                let y = tracks.chains[c].pos_at(m, &mut 0).1;
                spread_px(move_px(&by)) / (px_per_unit(key.zoom) * merc_k(y))
            });
            store(&mut stored[c], &v, k, per_width);
        }
        for (row, m) in joints.iter_mut().zip(set) {
            store(std::slice::from_mut(row), &[m.unwrap_or_default()], k, per_width);
        }
    }
    ViewPlaces { stored, joints }
}

/// Table units a px.
fn per_width(line_px: f64) -> f64 {
    f64::from(SCALE) / line_px
}

/// Read key `k` of `rows` back into `v`, as `store` wrote it.
#[inline(never)]
fn load(rows: &[Row], v: &mut Vec<Move>, k: usize, per_width: f64) {
    v.clear();
    v.extend(rows.iter().map(|row| {
        let at = |q: usize| f64::from(row[q]);
        let [x, y] = [0, 1].map(|q| at(MOVES_AT + 2 * k + q) / per_width);
        let [slot_x, slot_y] = if k == 0 { [at(0) / per_width, at(1) / per_width] } else { [0.0; 2] };
        [x, -y, at(SHARES_AT + k) / f64::from(SCALE), slot_x, -slot_y]
    }));
}

/// Write the moves `v` in as key `k` of `rows`, at `per_width` units a px.
#[inline(never)]
fn store(rows: &mut [Row], v: &[Move], k: usize, per_width: f64) {
    for (row, m) in rows.iter_mut().zip(v) {
        row[MOVES_AT + 2 * k] = word(m[0] * per_width);
        row[MOVES_AT + 2 * k + 1] = word(-m[1] * per_width);
        if k == 0 {
            (row[0], row[1]) = (word(m[3] * per_width), word(-m[4] * per_width));
        }
        row[SHARES_AT + k] = word(m[2] * f64::from(SCALE));
    }
}

/// `v.round()`, which is a call in WASM and a half added is not.
#[inline]
fn word(v: f64) -> i16 {
    (v + 0.5_f64.copysign(v)) as i16
}

impl Places {
    /// `row` in each of the `V` views.
    fn rows<const V: usize>(&self, widths: &[Widths; 3], c: usize, m: f64, off: (f64, f64)) -> [Row; V] {
        std::array::from_fn(|v| self.row(&self.views[v], widths, c, m, off))
    }

    /// The table row `m` metres along chain `c`, for a point lifted `off` (plane units): between the chain's samples
    /// and its stops, each with the joint's one place.
    #[inline(never)]
    fn row(&self, view: &ViewPlaces, widths: &[Widths; 3], c: usize, m: f64, off: (f64, f64)) -> Row {
        let (at, stops) = (self.samples[c], &self.stops.by_chain[c]);
        let still = [0; STRIDE];
        let sample = |i: usize| (at.m(i), view.stored[c].get(i).unwrap_or(&still));
        let stop = |s: &Stop| (s.m, &view.joints[s.joint]);
        let (i, q) = (at.at(m).0, stops.partition_point(|s| s.m <= m));
        let (mut a, mut b) = (sample(i), sample(i + 1));
        if let Some(s) = stops[..q].last().filter(|s| s.m >= a.0) {
            a = stop(s);
        }
        if let Some(s) = stops.get(q).filter(|s| s.m < b.0) {
            b = stop(s);
        }
        let f = if b.0 > a.0 { ((m - a.0) / (b.0 - a.0)).clamp(0.0, 1.0) } else { 0.0 };
        if off == (0.0, 0.0) && (f == 0.0 || a.1 == b.1) {
            return *a.1;
        }
        let mut now = [0.0; STRIDE];
        for (q, o) in now.iter_mut().enumerate() {
            *o = lerp(f64::from(a.1[q]), f64::from(b.1[q]), f);
        }
        if off != (0.0, 0.0) {
            for (q, key) in KEY.iter().enumerate() {
                let w = &widths[key.layout];
                let per_width = per_width(w.line_px);
                let share = now[SHARES_AT + q] / f64::from(SCALE);
                let (x, y) = lift_px(off, px_per_unit(key.zoom), w.lone_px, share);
                now[MOVES_AT + 2 * q] += x * per_width;
                now[MOVES_AT + 2 * q + 1] -= y * per_width;
            }
        }
        now.map(word)
    }
}

/// A point to write: metres along the chain, how far on from the row's last own point, and its table row in each view.
#[derive(Clone, Copy)]
struct Point<const V: usize> {
    m: f64,
    f: f64,
    rows: [Row; V],
}

/// A number for each word of a point's rows.
type Each<const V: usize> = [[f64; STRIDE]; V];

/// How far each word goes from `a` to `b`, and the metres between them.
#[inline]
fn change<const V: usize>(a: &Point<V>, b: &Point<V>) -> (Each<V>, f64) {
    let mut by = [[0.0; STRIDE]; V];
    for v in 0..V {
        for q in 0..STRIDE {
            by[v][q] = f64::from(i32::from(b.rows[v][q]) - i32::from(a.rows[v][q]));
        }
    }
    (by, (b.m - a.m).abs().max(1e-9))
}

/// Put in `kept` those of `points` that the straight lines between the kept ones would miss in some view. The first
/// (`from`) and the last are kept anyway, and left out.
///
/// The loops over a row have no way out halfway, so they compile to SIMD.
#[inline(never)]
fn keep_bends<const V: usize>(mut from: Point<V>, points: &[Point<V>], kept: &mut Vec<Point<V>>) {
    let any: (Each<V>, Each<V>) = ([[f64::NEG_INFINITY; STRIDE]; V], [[f64::INFINITY; STRIDE]; V]);
    kept.clear();
    let (mut lo, mut hi) = any;
    for (i, p) in points.iter().enumerate() {
        let (mut by, mut m) = change(&from, p);
        let mut within = true;
        for v in 0..V {
            for q in 0..STRIDE {
                let slope = by[v][q] / m;
                within &= (lo[v][q] <= slope) & (slope <= hi[v][q]);
            }
        }
        if i > 0 && !within {
            from = points[i - 1];
            kept.push(from);
            (lo, hi) = any;
            (by, m) = change(&from, p);
        }
        for v in 0..V {
            for q in 0..STRIDE {
                let (a, b) = ((by[v][q] - BEND) / m, (by[v][q] + BEND) / m);
                lo[v][q] = if a > lo[v][q] { a } else { lo[v][q] };
                hi[v][q] = if b < hi[v][q] { b } else { hi[v][q] };
            }
        }
    }
}

/// Packed rows with their added points, and each point's table rows, a view after the other, in packed order.
pub struct Table {
    pub polylines: Vec<f64>,
    pub places: Vec<i16>,
}

impl Table {
    fn put<const V: usize>(&mut self, rows: &[Row; V]) {
        for row in rows {
            self.places.extend_from_slice(row);
        }
    }
}

/// How many values of a table are held at the most a word can store, 32 line widths: their points are drawn too near
/// their track.
pub fn held(places: &[i16]) -> usize {
    places.iter().filter(|w| [i16::MIN, i16::MAX].contains(w)).count()
}

/// Write the places to the rows they were laid out from.
pub fn write(tracks: &Tracks, widths: &[Widths; 3], places: &Places, polylines: &[f64], layout: PolylineLayout) -> Table {
    match places.views.len() {
        1 => write_views::<1>(tracks, widths, places, polylines, layout),
        _ => write_views::<2>(tracks, widths, places, polylines, layout),
    }
}

fn write_views<const V: usize>(tracks: &Tracks, widths: &[Widths; 3], places: &Places, polylines: &[f64], layout: PolylineLayout) -> Table {
    let n_rows = polylines.first().map_or(0, |&n| n as usize);
    let pts_at = (1 + n_rows * layout.row_stride).min(polylines.len());
    let col = |i: usize, c: usize| polylines[1 + i * layout.row_stride + c];

    let mut stroke_of: Vec<Option<usize>> = vec![None; n_rows];
    for (s, stroke) in tracks.strokes.iter().enumerate() {
        stroke_of[stroke.orig_row as usize] = Some(s);
    }
    // By line, its stroke rows in the order `drawn_by` counts them.
    let mut drawing: HashMap<u32, Vec<usize>> = HashMap::new();
    for i in 0..n_rows {
        if col(i, layout.col_flags) as u32 & layout.flag_stroke != 0 {
            drawing.entry(col(i, layout.col_line) as u32).or_default().push(i);
        }
    }

    // With room for the points added (a quarter more on New York), so neither is moved as it grows.
    let room = polylines.len() + polylines.len() * 3 / 10;
    let mut out = Table {
        polylines: Vec::with_capacity(room),
        places: Vec::with_capacity(room / layout.pt_stride * V * STRIDE),
    };
    out.polylines.extend_from_slice(&polylines[..pts_at]);
    let mut work = Work::<V> { at: Vec::new(), inner: Vec::new(), kept: Vec::new() };
    for i in 0..n_rows {
        let (first, count) = (col(i, layout.col_first) as usize, col(i, layout.col_count) as usize);
        let points = &polylines[pts_at + first * layout.pt_stride..][..count * layout.pt_stride];
        let new_first = out.places.len() / (V * STRIDE);
        if let Some(si) = stroke_of[i] {
            write_stroke(&tracks.strokes[si], si, widths, places, points, layout.pt_stride, &mut work, &mut out);
        } else {
            let drawn_by = usize::try_from(col(i, layout.col_drawn_by) as i32).ok();
            let line = col(i, layout.col_line) as u32;
            let by = drawn_by.and_then(|n| stroke_of[*drawing.get(&line)?.get(n)?]);
            write_drawn::<V>(by.map(|si| (si, &tracks.strokes[si])), widths, places, points, layout.pt_stride, &mut out);
        }
        let r = 1 + i * layout.row_stride;
        out.polylines[r + layout.col_first] = new_first as f64;
        out.polylines[r + layout.col_count] = (out.places.len() / (V * STRIDE) - new_first) as f64;
    }
    out
}

/// What `write_stroke` works in, kept from row to row.
struct Work<const V: usize> {
    /// The stroke's vertex at each point of the row.
    at: Vec<usize>,
    inner: Vec<Point<V>>,
    kept: Vec<Point<V>>,
}

/// Write the row that stroke `s`, the `si`th, was laid out from, with points added where its place bends.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn write_stroke<const V: usize>(
    s: &Stroke, si: usize, widths: &[Widths; 3], places: &Places, points: &[f64], stride: usize, work: &mut Work<V>, out: &mut Table,
) {
    let c = s.chain as usize;
    let on = &places.samples[c];
    let still = places.views.iter().all(|v| v.stored[c].is_empty()) && s.own.is_empty();
    let last = s.x.len() - 1;
    let metres = |k: usize| places.stops.vertex_m(si, s, k);
    let vertex = |k: usize| {
        let m = metres(k);
        Point { m, f: 0.0, rows: places.rows(widths, c, m, lift(s, k)) }
    };
    let Work { at, inner, kept } = work;
    let count = points.len() / stride;
    // The stroke may run the other way from the row, and leaves out points on top of each other.
    at.clear();
    at.resize(count, 0);
    let mut k = 0;
    for q in 0..count {
        let q = if s.turned { count - 1 - q } else { q };
        let p = &points[q * stride..];
        while k < last && (s.own_at(k).0 - p[0]).hypot(s.own_at(k).1 - p[1]) >= 1e-9 {
            k += 1;
        }
        at[q] = k;
    }

    let mut before: Option<Point<V>> = None;
    for (q, p) in points.chunks_exact(stride).enumerate() {
        let was = before.filter(|_| at[q] != at[q - 1]);
        let here = if was.is_none() && q > 0 { before.unwrap() } else { vertex(at[q]) };
        if let Some(was) = was.filter(|_| !still) {
            // Read along the stroke whichever way the row runs, so a turned row gets the same points.
            let on_way = at[q - 1] < at[q];
            let (a, b) = if on_way { (at[q - 1], at[q]) } else { (at[q], at[q - 1]) };
            let (from, to) = if on_way { (was, here) } else { (here, was) };
            let share = |m: f64| if from.m != to.m { ((m - from.m) / (to.m - from.m)).clamp(0.0, 1.0) } else { 1.0 };
            inner.clear();
            for v in a..b {
                if v > a {
                    inner.push(Point { f: share(metres(v)), ..vertex(v) });
                }
                let (lo, hi) = (metres(v).min(metres(v + 1)), metres(v).max(metres(v + 1)));
                let first = inner.len();
                for i in on.within(lo, 0.0).start..on.within(hi, 0.0).end {
                    let m = on.m(i);
                    if m > lo + 1e-6 && m < hi - 1e-6 {
                        inner.push(Point { m, f: share(m), rows: places.rows(widths, c, m, s.lift_at(m)) });
                    }
                }
                if s.chain_dir < 0 {
                    inner[first..].reverse();
                }
            }
            inner.push(Point { f: 1.0, ..to });
            keep_bends(from, inner, kept);
            if s.turned {
                kept.reverse();
            }
            let last_p = &points[(q - 1) * stride..][..stride];
            for x in kept.iter() {
                let f = if s.turned { 1.0 - x.f } else { x.f };
                out.polylines.extend(last_p.iter().zip(p).map(|(&a, &b)| lerp(a, b, f)));
                out.put(&x.rows);
            }
        }
        out.polylines.extend_from_slice(p);
        out.put(&here.rows);
        before = Some(here);
    }
}

/// Write a row that stroke `by` (its index and itself) draws, at the places it has there, or that nothing moves.
#[inline(never)]
fn write_drawn<const V: usize>(
    by: Option<(usize, &Stroke)>, widths: &[Widths; 3], places: &Places, points: &[f64], stride: usize, out: &mut Table,
) {
    out.polylines.extend_from_slice(points);
    let Some((si, s)) = by else {
        out.places.resize(out.places.len() + points.len() / stride * V * STRIDE, 0);
        return;
    };
    let mut last: Option<(usize, f64, f64)> = None;
    for p in points.chunks_exact(stride) {
        let (seg, f) = nearest(s, (p[0], p[1]), last);
        last = Some((seg, p[0], p[1]));
        let m = lerp(places.stops.vertex_m(si, s, seg), places.stops.vertex_m(si, s, seg + 1), f);
        out.put(&places.rows::<V>(widths, s.chain as usize, m, s.lift_at(m)));
    }
}

/// The stroke's segment nearest `p` on its own track, and how far along it. `last` is the row's point before and
/// its segment, which `p` is looked for near.
fn nearest(s: &Stroke, p: (f64, f64), last: Option<(usize, f64, f64)>) -> (usize, f64) {
    let n = s.x.len() - 1;
    let range = last.map_or(0..n, |(seg, x, y)| {
        let reach = 1.5 * (p.0 - x).hypot(p.1 - y) / merc_k(p.1) + 50.0;
        let a = s.cum_m.partition_point(|&m| m < s.cum_m[seg] - reach).saturating_sub(1);
        a..s.cum_m.partition_point(|&m| m <= s.cum_m[seg + 1] + reach).min(n)
    });
    let mut best = (f64::INFINITY, range.start, 0.0);
    for k in range {
        let ((ax, ay), (bx, by)) = (s.own_at(k), s.own_at(k + 1));
        let (dx, dy) = (bx - ax, by - ay);
        let f = (((p.0 - ax) * dx + (p.1 - ay) * dy) / (dx * dx + dy * dy).max(1e-18)).clamp(0.0, 1.0);
        let d = (ax + dx * f - p.0).hypot(ay + dy * f - p.1);
        if d < best.0 {
            best = (d, k, f);
        }
    }
    (best.1, best.2)
}

#[cfg(test)]
mod tests {
    use super::*;

    // docs/ui-map.md "High-speed track and lines sharing track"
    #[test]
    fn places_table_later_chain_takes_the_place_set_where_ends_meet() {
        let at = Samples { step_m: 10.0, slots: 101, n: 101, tot_m: 1000.0 };
        let near = |a: Move, b: Move| a.iter().zip(b).all(|(p, q)| (p - q).abs() < 1e-9);

        // On its own track, past a place set on the way, one not set, and one set at its end.
        let mut v = vec![STILL; at.n];
        let mut set = [Some([6.0, 0.0, 1.0, 0.0, 0.0]), None, Some([0.0, -9.0, 0.0, 0.0, 0.0])];
        let stops = [Stop { m: 430.0, joint: 0 }, Stop { m: 700.0, joint: 1 }, Stop { m: 1000.0, joint: 2 }];
        meet(at, &mut v, &stops, &mut set, |_, _| 100.0);
        assert!(near(v[43], [6.0, 0.0, 1.0, 0.0, 0.0]));
        assert!(near(v[100], [0.0, -9.0, 0.0, 0.0, 0.0]));
        assert!(near(set[1].unwrap(), STILL) && near(v[0], STILL));

        // A loop: the end comes back to where the start is drawn, and the start stays.
        let mut v = vec![STILL; at.n];
        v[0] = [4.0, 0.0, 0.0, 0.0, 0.0];
        let mut set = [None];
        meet(at, &mut v, &[Stop { m: 0.0, joint: 0 }, Stop { m: 1000.0, joint: 0 }], &mut set, |_, _| 100.0);
        assert!(near(v[0], [4.0, 0.0, 0.0, 0.0, 0.0]) && near(v[100], v[0]));

        // Two set 6 m apart: the shift between them is short, and the one on the free side is as long as ever.
        let mut v = vec![STILL; at.n];
        let mut set = [Some([6.0, 0.0, 0.0, 0.0, 0.0]), Some([-6.0, 0.0, 0.0, 0.0, 0.0])];
        meet(at, &mut v, &[Stop { m: 430.0, joint: 0 }, Stop { m: 436.0, joint: 1 }], &mut set, |_, _| 100.0);
        assert!(v[33][0] > 2.9 && v[42][0] > 5.9 && v[44][0] < -5.9 && v[54][0] < -2.5, "{v:?}");
    }

    // docs/ui-map.md "High-speed track and lines sharing track"
    #[test]
    fn places_table_eases_a_jump_that_lies_on_a_sample() {
        let at = Samples { step_m: 10.0, slots: 101, n: 101, tot_m: 1000.0 };
        // The first sample past the jump already has its place after it.
        for m in [490.0, 495.0, 500.0] {
            let mut v: Vec<Move> = (0..at.n).map(|i| if i < 50 { STILL } else { [8.0, 0.0, 1.0, 0.0, 0.0] }).collect();
            ease(at, &mut v, &Jump { m, next: 50, by: [8.0, 0.0, 1.0, 0.0, 0.0], reach_m: 60.0, ends: [None; 2] }, 60.0);
            assert!(v.windows(2).all(|w| w[1][0] >= w[0][0] && w[1][0] - w[0][0] < 1.1), "at {m} m: {v:?}");
            assert!(v[0][0] == 0.0 && v[100] == [8.0, 0.0, 1.0, 0.0, 0.0]);
        }
    }
}

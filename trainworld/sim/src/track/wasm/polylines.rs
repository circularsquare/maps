//! T-5473 stage 5a / T-5833: the map's track geometry, finished by the sim (`notes/T-5473-s5a.md` has the buffers' layout).
//! Every track's rail as a polyline with its stored profile and station spreads laid in (`drawn.rs`), each
//! single-lead link, each rail line's spines (forward plan and stored return) along their rails, and where its trains stand at each stop.
//! Points are the sim's plane (as `edge_render`): x, y and height, m; offsets scaled by `k_at` as `track_pos_at` does.

use super::*;
use crate::track::compile::{HostSpan, TrackId};
use crate::track::derived::DEntry;
use crate::track::drawn::{lead_len, spaced, Lead, Rail, SAME_S};
use crate::track::geom::render_chainages;
use crate::track::lateral::LineOff;
use crate::track::net::{entry, path_dir, path_key, with_part, LoopKind, PathEntry};
use crate::track::net::END_PAD;
use crate::track::params::{CABIN_ROUND_M, PAIR_COVER_M, TRACK_PITCH_M};
use crate::track::service::LineSvc;

/// Numbers per rail row, line entry row, stand row, platform way row, and per point (`polyline_strides`).
pub(super) const RAIL_STRIDE: usize = 11;
pub(super) const LINE_STRIDE: usize = 17;
pub(super) const STAND_STRIDE: usize = 16;
pub(super) const PLAT_STRIDE: usize = 4;
pub(super) const PT_STRIDE: usize = 3;
pub(super) const LINE_PT_STRIDE: usize = 6;
/// `LINE_STRIDE` row flag bits (column 8): bits 0-1 are lead-moved ends (1 a, 2 b); bit 2 faded; bit 3 blueprint;
/// bit 4 turn branch; bit 5 terminal platform branch; bit 6 alt terminus branch; bit 8 (T-6004, track-rules E19) a
/// stroke row, drawing the routed rows that name it (`stroke_groups`), with bit 7 midway between neighbouring rails.
pub(super) const LINE_FADED: u32 = 4;
pub(super) const LINE_BLUEPRINT: u32 = 8;
pub(super) const LINE_TURN: u32 = 16;
pub(super) const LINE_TERMINAL: u32 = 32;
pub(super) const LINE_ALT: u32 = 64;
pub(super) const LINE_PAIR: u32 = 128;
pub(super) const LINE_STROKE: u32 = 256;
/// A stroke row that no routed row names: the half circle between the two tracks of the pair that ends there (`round_end`).
pub(super) const LINE_ROUND: u32 = 512;
/// `RAIL_STRIDE`'s rail kinds: a piece's track, a lead drawn along a piece (`Lead`), or where a cable's wire goes round
/// (`round_end`), in place of the rest of its two tracks.
pub(super) const RAIL_TRACK: f64 = 0.0;
pub(super) const RAIL_LEAD: f64 = 1.0;
pub(super) const RAIL_ROUND: f64 = 2.0;

impl Rail<'_> {
    /// The rail from chainage `a` to `b` (`b < a` runs backward) onto `out`, `PT_STRIDE` numbers a point; how many.
    pub(super) fn sample(&self, a: f64, b: f64, out: &mut Vec<f64>) -> usize {
        self.sample_into::<PT_STRIDE>(a, b, out)
    }

    fn sample_into<const STRIDE: usize>(&self, a: f64, b: f64, out: &mut Vec<f64>) -> usize {
        let mut ss = self.chainages(a.min(b), a.max(b));
        if b < a {
            ss.reverse();
        }
        for &s in &ss {
            out.extend(self.point(s));
            if STRIDE == LINE_PT_STRIDE {
                let [x, y] = self.tangent(s, 1.0);
                out.extend([0.0, -y, x]);
            }
        }
        ss.len()
    }
}

/// Chainages for the middle of rails `a` and `b` over `[lo, hi]`, ascending: both rails' chainages, `spaced`.
pub(super) fn mid_chainages(a: &Rail, b: &Rail, lo: f64, hi: f64) -> Vec<f64> {
    let mut ss = a.chainages(lo, hi);
    ss.extend(b.chainages(lo, hi));
    spaced(lo, hi, ss)
}

fn sample_mid(net: &Network, a: &LineRow, b: &LineRow, mut ss: Vec<f64>, backward: bool, out: &mut Vec<f64>) -> usize {
    if backward {
        ss.reverse();
    }
    for &s in &ss {
        let (p, q) = (a.point_at_frame(s), b.point_at_frame(s));
        let mid = [0, 1, 2].map(|k| (p[k] + q[k]) / 2.0);
        let (dx, dy) = (p[0] - q[0], p[1] - q[1]);
        let d = dx.hypot(dy);
        let gap = d / net.k_at(mid[1]);
        out.extend(mid);
        out.push(gap / TRACK_PITCH_M);
        out.extend(if d > 0.0 { [dx / d, dy / d] } else { [0.0; 2] });
    }
    ss.len()
}

/// A lead's points (`Lead`): along its piece from the node over `lead_len`, matching `Rail::off_at` (`stored_at(s)` of
/// `rail`, the reached track, plus `(from - to)` fading to 0 over `reach`) so lead, line and cut track meet exactly; how many.
fn lead_into(net: &Network, l: &Lead, rail: &Rail<'_>, out: &mut Vec<f64>) -> usize {
    let e = l.piece;
    let len = net.edge_len[e as usize];
    let start = net.port_s(l.node, e << 1 | l.end as u32);
    let sign = if l.end == 0 { 1.0 } else { -1.0 };
    let reach = lead_len(if l.end == 0 { len - start } else { start });
    let mut ds: Vec<f64> = render_chainages(net.edge_pieces(e), net.edge_vert(e)).into_iter().map(|s| sign * (s - start)).collect();
    ds.extend((0..=(reach / OFFSET_STEP_M).floor() as usize).map(|j| j as f64 * OFFSET_STEP_M));
    let ds = spaced(0.0, reach, ds);
    for &d in &ds {
        let s = start + sign * d;
        let (x, y, th) = geom::pos_at(net.edge_pieces(e), s);
        let f = if reach > 0.0 { 1.0 - d / reach } else { 0.0 };
        let o = (rail.stored_at(s) + LineOff::left(l.from.gap(l.to) * f)).own_line_m() * net.k_at(y);
        out.extend([x - th.sin() * o, y + th.cos() * o, geom::height_at(net.edge_vert(e), s)]);
    }
    ds.len()
}

/// Halfway between a cable's two wires at chainage `s`, and the way across to wire `a`, half their gap long.
fn between(a: &Rail, b: &Rail, s: f64) -> ([f64; 3], [f64; 2]) {
    let (p, q) = (a.point(s), b.point(s));
    ([0, 1, 2].map(|k| (p[k] + q[k]) / 2.0), [(p[0] - q[0]) / 2.0, (p[1] - q[1]) / 2.0])
}

/// The half circle a cable's wire goes round on past its last stop, from `mid` and `side` (`between`) over to the other wire,
/// bulging the way `on` points, and `straight` m on before it and back after it: `LINE_PT_STRIDE` numbers a point, the pair's
/// gap that it closes among them.
pub(super) fn round_end(mid: [f64; 3], side: [f64; 2], on: [f64; 2], straight: f64) -> Vec<[f64; LINE_PT_STRIDE]> {
    const STEPS: usize = 16;
    let turn = if side[0] * on[1] - side[1] * on[0] > 0.0 { 1.0 } else { -1.0 };
    let ahead = [-side[1] * turn, side[0] * turn];
    let (r, far) = (side[0].hypot(side[1]).max(1e-9), straight / (TRACK_PITCH_M / 2.0));
    let at = |sin: f64, cos: f64, far: f64| {
        let [x, y] = [0, 1].map(|k| mid[k] + side[k] * cos + ahead[k] * (sin + far));
        let [dx, dy] = [0, 1].map(|k| (ahead[k] * cos - side[k] * sin) / r);
        [x, y, mid[2], 1.0, -dy, dx]
    };
    let mut out: Vec<_> = (0..=STEPS).map(|j| (PI * j as f64 / STEPS as f64).sin_cos()).map(|(sin, cos)| at(sin, cos, far)).collect();
    if far > 0.0 {
        out.insert(0, at(0.0, 1.0, 0.0));
        out.push(at(0.0, -1.0, 0.0));
    }
    out
}

/// Where cable `e`'s bare wire goes round at each of its ends, a then b: past the station there, with nothing beyond it.
fn wire_ends(net: &Network, e: u32) -> [Option<f64>; 2] {
    let len = net.edge_len[e as usize];
    [(net.edge_a[e as usize], 1.0), (net.edge_b[e as usize], -1.0)].map(|(n, back)| {
        if net.port_count(n) != 1 {
            return None;
        }
        let from_end = |mid: f64| if back > 0.0 { mid } else { len - mid };
        let last = net.cuts_of(e).iter().filter(|c| from_end(c.1) <= net.platform_len(c.2) as f64 / 2.0 + END_PAD + SAME_S);
        last.map(|c| c.1 - back * CABIN_ROUND_M).min_by(|x, y| from_end(*x).total_cmp(&from_end(*y)))
    })
}

/// The ids among `ids` that are `ok`, ascending, each once (an id asked for twice is answered once).
fn live_unique(ids: &[u32], ok: impl Fn(u32) -> bool) -> Vec<u32> {
    let mut v: Vec<u32> = ids.iter().copied().filter(|&i| ok(i)).collect();
    v.sort_unstable();
    v.dedup();
    v
}

/// `[row count, rows, points]` as the exports send them.
fn packed(rows: Vec<f64>, stride: usize, pts: Vec<f64>) -> Vec<f64> {
    let mut out = Vec::with_capacity(1 + rows.len() + pts.len());
    out.push((rows.len() / stride) as f64);
    out.extend(rows);
    out.extend(pts);
    out
}

/// `packed` of `parts` one after another.
pub(super) fn join_packed(mut parts: Vec<Vec<f64>>, stride: usize, pt_stride: usize) -> Vec<f64> {
    if parts.len() == 1 {
        return parts.remove(0);
    }
    let (mut rows, mut pts) = (vec![], vec![]);
    for part in parts {
        let (first, at) = ((pts.len() / pt_stride) as f64, 1 + part[0] as usize * stride);
        for row in part[1..at].chunks_exact(stride) {
            rows.extend_from_slice(row);
            let n = rows.len();
            rows[n - 2] += first;
        }
        pts.extend_from_slice(&part[at..]);
    }
    packed(rows, stride, pts)
}

/// Every track and lead of live `pieces` in the one layout `net` has.
pub(super) fn rail_polylines_in(net: &Network, pieces: &[u32]) -> Vec<f64> {
    let pieces = live_unique(pieces, |e| net.edge_ok(e));
    rail_rows(net, &pieces, &net.leads_at(&pieces), |t| Some(net.track_rail(t)), |l| net.track_rail(l.to_track))
}

/// Every track of `piece`, planned ones too, without its leads.
pub(super) fn held_tracks(net: &Network, piece: u32) -> Vec<f64> {
    rail_rows(net, &[piece], &[], |t| Some(net.track_rail(t)), |l| net.track_rail(l.to_track))
}

/// Every track and lead of live `pieces` as `rail_polylines` sends them: built ones in today's layout, planned ones in
/// Construct's.
fn rail_polylines_drawn(net: &Network, pieces: &[u32]) -> Vec<f64> {
    let pieces = live_unique(pieces, |e| net.edge_ok(e));
    let mut leads = net.leads_at(&pieces);
    if net.construct_moves() {
        let built = |l: &Lead| net.is_laid(Shown::Lead(l.track, l.to_track));
        leads.retain(built);
        leads.extend(net.in_construct_layout(|net| net.leads_at(&pieces)).into_iter().filter(|l| !built(l)));
    }
    rail_rows(net, &pieces, &leads, |t| {
        let tr = net.track(t);
        Some(net.as_drawn(Shown::Track(tr.piece, tr.key), |net| net.track_rail(t)))
    }, |l| net.as_drawn(Shown::Lead(l.track, l.to_track), |net| net.track_rail(l.to_track)))
}

/// `reached`: the rail of the track a lead runs to, in the lead's own layout.
fn rail_rows<'a>(net: &'a Network, pieces: &[u32], leads: &[Lead], rail_of: impl Fn(TrackId) -> Option<Rail<'a>>, reached: impl Fn(&Lead) -> Rail<'a>) -> Vec<f64> {
    let (mut rows, mut pts) = (vec![], vec![]);
    for &e in pieces {
        let (n, built, kind) = (net.edge_tracks[e as usize] as f64, net.edge_built[e as usize] as u8 as f64, net.edge_kind[e as usize] as u8 as f64);
        for t in net.piece_tracks(e) {
            let tr = net.track(t);
            let Some(rail) = rail_of(t) else { continue };
            let slot = net.edge_recs[e as usize].slot_of(tr.key).map_or(-1.0, |s| s as f64);
            let first = (pts.len() / PT_STRIDE) as f64;
            let count = rail.sample(0.0, net.edge_len[e as usize], &mut pts);
            rows.extend([e as f64, t.0 as f64, tr.key as f64, slot, tr.way as f64, RAIL_TRACK, n, built, net.track_kind(e, tr.key) as u8 as f64, first, count as f64]);
        }
        if net.edge_kind[e as usize].spec().ring && net.edge_tracks[e as usize] == 2 {
            let mut rails = net.piece_tracks(e).map(|t| rail_of(t).unwrap());
            let (a, b) = (rails.next().unwrap(), rails.next().unwrap());
            for (end, s) in wire_ends(net, e).into_iter().enumerate().filter_map(|(end, s)| Some((end, s?))) {
                let first = (pts.len() / PT_STRIDE) as f64;
                let (mid, side) = between(&a, &b, s);
                let round = round_end(mid, side, a.tangent(s, if end == 0 { -1.0 } else { 1.0 }), 0.0);
                pts.extend(round.iter().flat_map(|p| &p[..PT_STRIDE]));
                rows.extend([e as f64, -1.0, -1.0, -1.0, end as f64, RAIL_ROUND, n, built, kind, first, round.len() as f64]);
            }
        }
    }
    let lead_built = |l: &Lead| net.is_laid(Shown::Lead(l.track, l.to_track));
    for l in leads.iter().filter(|l| pieces.binary_search(&l.piece).is_ok()) {
        let e = l.piece as usize;
        let built = lead_built(l);
        let target = net.track(l.to_track);
        // A lead closes its target track's end when every track that end moves to arrives over a lead along this piece
        // (and on a built track, only built leads close it so it keeps its end until Construct).
        let target_built = net.is_laid(Shown::Track(target.piece, target.key));
        let moves_to = net.reached_tracks(l.node, l.piece, l.end, l.to_track);
        let closes = !moves_to.is_empty() && moves_to.iter().all(|&other| {
            leads.iter().any(|m| {
                m.node == l.node && m.piece == l.piece && m.end == l.end && m.to_track == l.to_track && m.track == other
                    && (!target_built || lead_built(m))
            })
        });
        let closed_key = if closes { target.key as f64 } else { -1.0 };
        let first = (pts.len() / PT_STRIDE) as f64;
        let count = lead_into(net, l, &reached(l), &mut pts);
        rows.extend([l.piece as f64, l.single as f64, closed_key, -1.0, l.end as f64, RAIL_LEAD, net.edge_tracks[e] as f64, built as u8 as f64, net.track_kind(l.piece, target.key) as u8 as f64, first, count as f64]);
    }
    packed(rows, RAIL_STRIDE, pts)
}

/// One entry of a line's run as drawn: its rail (with a lead's moved end, `lead_ends`), the window of its piece it runs
/// over and its way along it.
pub(super) struct EntryAt<'a> {
    pub(super) rail: Rail<'a>,
    pub(super) window: [f64; 2],
    pub(super) dir: u32,
    pub(super) moved: u8,
}

impl EntryAt<'_> {
    /// Chainage `d` m along the entry from where it starts.
    pub(super) fn piece_s(&self, d: f64) -> f64 {
        if self.dir == 0 { self.window[0] + d } else { self.window[1] - d }
    }
    /// Position and piece heading `(x, y, th)` on this entry's own rail at `d` m from its start.
    pub(super) fn pos_at(&self, d: f64) -> (f64, f64, f64) {
        let cs = self.piece_s(d).clamp(0.0, self.rail.len());
        self.rail.centre_at(cs).at_off(self.rail.off_at(cs))
    }
    fn end(&self) -> f64 {
        self.piece_s(self.window[1] - self.window[0])
    }
}

/// Platform track beyond `entry`'s end at `stop`, `half` m of it, outward from `stop`.
/// `window` is `entry`'s `[a, b]` span on its piece (so an anchor stop starts at `max(mid, b)` or `min(mid, a)`).
pub(super) fn end_walk(net: &Network, entry: PathEntry, window: (f64, f64), stop: u32, half: f64) -> (Vec<PathEntry>, Vec<[f64; 2]>) {
    if net.platform_len(stop) == 0 {
        return (vec![], vec![]);
    }
    let (end_e, end_key, end_dir) = (path_edge(entry), path_key(entry), path_dir(entry));
    // Anchor terminus: walk outward from the anchor's mid on the end piece; node-station terminus: step
    // across the station node via `track_partner` (since `platform_walk_from` stops at station nodes).
    let (start_e, start_s, start_key, side, is_anchor) = if let Some((ae, mid)) = net.anchor_of(stop) {
        (ae, mid, end_key, if end_dir == 0 { 1usize } else { 0usize }, true)
    } else {
        let end_w = if end_dir == 0 { 1 } else { 0 };
        let Some(slot) = net.edge_recs[end_e as usize].slot_of(end_key).map(|s| s as usize) else { return (vec![], vec![]) };
        let Some((peer_e, peer_w, peer_slot)) = net.track_partner(end_e, end_w, slot) else { return (vec![], vec![]) };
        let Some(peer_key) = net.edge_recs[peer_e as usize].recs().get(peer_slot).map(|r| r.key) else { return (vec![], vec![]) };
        let s0 = if peer_w == 0 { 0.0 } else { net.edge_len[peer_e as usize] };
        (peer_e, s0, peer_key, if peer_w == 0 { 1usize } else { 0usize }, false)
    };
    let Some(sides) = net.platform_walk_from(start_e, start_s, &[start_key], half, net.over_crossovers(stop)) else { return (vec![], vec![]) };
    let mut segs: Vec<(u32, u8, f64, f64, u32)> = vec![];
    let slen = net.edge_len[start_e as usize];
    let (end_a, end_b) = window;
    if side == 1 {
        let from_s = if is_anchor { start_s.max(end_b) } else { start_s };
        let to_s = (start_s + half).min(slen);
        if to_s - from_s > SAME_S {
            let part = net.cuts_of(start_e).partition_point(|c| c.1 < (from_s + to_s) * 0.5) as u32;
            segs.push((start_e, start_key, from_s, to_s, part));
        }
    } else {
        let from_s = if is_anchor { start_s.min(end_a) } else { start_s };
        let to_s = (start_s - half).max(0.0);
        if from_s - to_s > SAME_S {
            let part = net.cuts_of(start_e).partition_point(|c| c.1 < (from_s + to_s) * 0.5) as u32;
            segs.push((start_e, start_key, from_s, to_s, part));
        }
    }
    for h in &sides[side].hops {
        if let Some((a, b)) = h.span(net.edge_len[h.piece as usize], half) {
            if b - a > SAME_S {
                let (from_s, to_s) = hop_endpoints(h.end, a, b, true);
                let hdir = if from_s <= to_s { 0 } else { 1 };
                segs.push((h.piece, h.keys[0], from_s, to_s, net.enter_part(h.piece, hdir)));
            }
        }
    }
    let (mut entries, mut windows) = (Vec::with_capacity(segs.len()), Vec::with_capacity(segs.len()));
    for (e, key, from_s, to_s, part) in segs {
        let Some(t) = net.piece_tracks(e).find(|&t| net.track(t).key == key) else { continue };
        let dir = if from_s <= to_s { 0 } else { 1 };
        entries.push(with_part(net.track_entry(t, dir), part));
        windows.push([from_s.min(to_s), from_s.max(to_s)]);
    }
    (entries, windows)
}

/// Lead-moved `EntryAt`s for an arbitrary path list (`entries` + per-entry piece `windows`), with optional
/// neighbouring tracks `ends = [before_first, after_last]` so join ends snap to the same leads as the run.
pub(super) fn path_entries<'a>(
    net: &'a Network,
    entries: &[PathEntry],
    windows: &[[f64; 2]],
    ends: [Option<TrackId>; 2],
    leads: &[Lead],
) -> Vec<EntryAt<'a>> {
    let tracks: Vec<Option<TrackId>> = entries
        .iter()
        .map(|&p| net.entry_track(p).or_else(|| net.piece_tracks(path_edge(p)).find(|&t| net.track(t).key == path_key(p))))
        .collect();
    entries
        .iter()
        .enumerate()
        .filter_map(|(k, &p)| {
            let t = tracks[k]?;
            let dir = path_dir(p);
            let prev = if k > 0 { tracks[k - 1] } else { ends[0] };
            let next = tracks.get(k + 1).copied().flatten().or(ends[1]);
            let across = if dir == 0 { [prev, next] } else { [next, prev] };
            let (rail, moved) = lead_ends(leads, net.track_rail(t), across);
            Some(EntryAt { rail, window: windows[k], dir, moved })
        })
        .collect()
}

/// T-4750: where the track the line runs on across end `k` of a track is a lead's track and this track is the one the
/// lead reaches, the line's trains run over the lead: that end moves onto the track it leaves from.
fn lead_ends<'a>(leads: &[Lead], mut rail: Rail<'a>, across: [Option<TrackId>; 2]) -> (Rail<'a>, u8) {
    let mut moved = 0;
    for k in 0..2 {
        let Some(nb) = across[k] else { continue };
        if let Some(l) = leads.iter().find(|l| l.piece == rail.e && l.end as usize == k && l.track == nb && rail.net.track(l.to_track).key == rail.key) {
            rail = rail.moved_to(k, l.from);
            moved |= 1 << k;
        }
    }
    (rail, moved)
}

fn seg_track(net: &Network, seg: DEntry) -> TrackId {
    net.entry_track(net.d_path_entry(seg)).unwrap_or_else(|| net.d_track(seg.edge()))
}

fn entry_neighbors(ls: &LineSvc, r: usize, k: usize) -> (Option<DEntry>, Option<DEntry>) {
    let live = ls.live_runs();
    let mine = &ls.runs[r].segs;
    // (across a run's first and last entries: the other run's, or on a run alone its own, round)
    let wrap = if live == 2 && !ls.runs[1 - r].segs.is_empty() { &ls.runs[1 - r].segs } else { mine };
    let prev = if k > 0 { Some(mine[k - 1]) } else { wrap.last().copied() };
    let next = mine.get(k + 1).copied().or_else(|| wrap.first().copied());
    (prev, next)
}

/// Entry `k` of run `r` as drawn (`EntryAt`), with `leads` already computed for its piece.
pub(super) fn line_entry<'a>(net: &'a Network, ls: &LineSvc, r: usize, k: usize, leads: &[Lead]) -> EntryAt<'a> {
    let x = ls.runs[r].segs[k];
    let t = seg_track(net, x);
    let (prev, next) = entry_neighbors(ls, r, k);
    let (prev, next) = (prev.map(|d| seg_track(net, d)), next.map(|d| seg_track(net, d)));
    let across = if x.dir() == 0 { [prev, next] } else { [next, prev] };
    let (rail, moved) = lead_ends(leads, net.track_rail(t), across);
    let (a, b, _) = ls.runs[r].window(net, k);
    EntryAt { rail, window: [a, b], dir: x.dir(), moved }
}

/// Entry `k` of run `r` as drawn, plus its partner's lead-moved rail the other way (`reverse_entry`) when its piece
/// is drawn as one pair (`paired_partner`), except where a same-run neighbour runs the same track the other way
/// (a mid-run reversal on a plain double keeps its own rail with side 0 so the blend never crosses zero).
pub(super) fn line_entry_pair<'a>(net: &'a Network, ls: &LineSvc, r: usize, k: usize, leads: &[Lead]) -> (EntryAt<'a>, Option<Rail<'a>>) {
    let entry = line_entry(net, ls, r, k, leads);
    let segs = &ls.runs[r].segs;
    let x = segs[k];
    let t = seg_track(net, x);
    let reverses_on_own = (k > 0 && {
        let nb = segs[k - 1];
        seg_track(net, nb) == t && nb.dir() != x.dir()
    }) || segs.get(k + 1).is_some_and(|&nb| seg_track(net, nb) == t && nb.dir() != x.dir());
    let partner = (!reverses_on_own).then(|| net.paired_partner(t)).flatten();
    let other = partner.map(|q| {
        let (prev, next) = entry_neighbors(ls, r, k);
        let rev = |d: Option<DEntry>| d.and_then(|d| net.entry_track(net.reverse_entry(net.d_path_entry(d))));
        let (rp, rn) = (rev(prev), rev(next));
        let across = if x.dir() == 0 { [rp, rn] } else { [rn, rp] };
        lead_ends(leads, net.track_rail(q), across).0
    });
    (entry, other)
}

/// The entries of line `ls`'s live runs as drawn (none for a run with no track entries).
pub(super) fn line_entries<'a>(net: &'a Network, ls: &LineSvc, leads: &[Lead]) -> [Vec<EntryAt<'a>>; 2] {
    let live = ls.live_runs();
    [0, 1].map(|r| {
        if r < live {
            (0..ls.runs[r].segs.len()).map(|k| line_entry(net, ls, r, k, leads)).collect()
        } else {
            vec![]
        }
    })
}

/// The live rail lines among `ids` with a drawn run, and the pieces they run over.
fn drawn_lines<'a>(api: &'a TrackApi, ids: &[u32]) -> (Vec<(u32, &'a LineSvc)>, Vec<u32>) {
    let net = &api.w.net;
    let ids = live_unique(ids, |l| net.line_ok(l) && !net.is_bus(l) && !net.is_ferry(l));
    let lines: Vec<(u32, &LineSvc)> = ids.into_iter().filter_map(|l| api.drawn_run(l, 0).map(|ls| (l, ls))).collect();
    let mut pieces: Vec<u32> = lines.iter().flat_map(|(_, ls)| ls.runs.iter().take(ls.live_runs()).flat_map(|r| r.segs.iter().map(|x| net.d_piece(x.edge())))).collect();
    pieces.sort_unstable();
    pieces.dedup();
    (lines, pieces)
}

/// One emitted spine of a rail line: its piece path, derived entries, tracks, and per-entry stretches.
pub(super) struct DrawnSpine {
    path: Vec<PathEntry>,
    pub(super) d_entries: Vec<DEntry>,
    tracks: Vec<TrackId>,
    stretches: Vec<u32>,
}

/// The spines of rail line `l` that `line_polylines` emits (`[fwd, back]`), `None` where empty, a piece or `d_entry`
/// is missing, or `stop_places` does not match.
pub(super) fn line_spines(net: &Network, l: u32) -> [Option<DrawnSpine>; 2] {
    if !net.line_ok(l) || net.is_bus(l) || net.is_ferry(l) || net.line_broken[l as usize] {
        return [None, None];
    }
    let build = |r: u8, stops: Vec<u32>, path: Vec<PathEntry>| -> Option<DrawnSpine> {
        if path.is_empty() || !path.iter().all(|&p| net.edge_ok(path_edge(p))) {
            return None;
        }
        let d_entries: Vec<DEntry> = path.iter().map(|&p| net.d_entry(p)).collect::<Option<_>>()?;
        let stretches = spine_stretches(net, l, r, &stops, &path)?;
        let tracks = d_entries.iter().map(|&d| net.d_track(d.edge())).collect();
        Some(DrawnSpine { path, d_entries, tracks, stretches })
    };
    let fwd = build(0, crate::track::runs::run_nodes(net.line_runs(l), net.line_stops(l), 0), net.line_path(l).to_vec());
    let back = if fwd.is_some() { net.back_path(l).and_then(|p| build(1, net.back_rows(l), p)) } else { None };
    [fwd, back]
}

/// Per-entry `app_entry` index into `app_groups(path)`.
fn spine_app_entries(path: &[PathEntry]) -> Vec<u32> {
    let groups = crate::track::net::app_groups(path);
    let mut out = vec![0u32; path.len()];
    for (g, r) in groups.into_iter().enumerate() {
        for i in r {
            out[i] = g as u32;
        }
    }
    out
}

/// Per-entry stop-to-stop stretch index along a spine (`0..stops.len().saturating_sub(1)`).
fn spine_stretches(net: &Network, l: u32, run: u8, stops: &[u32], path: &[PathEntry]) -> Option<Vec<u32>> {
    let (pos, _) = net.stop_places(l, run, stops, path)?;
    let max_s = stops.len().saturating_sub(2);
    let mut out = Vec::with_capacity(path.len());
    let mut s = 0usize;
    for i in 0..path.len() {
        while s < pos.len() && pos[s] <= i {
            s += 1;
        }
        out.push(s.saturating_sub(1).min(max_s) as u32);
    }
    Some(out)
}

/// Host-piece coordinate frame for a row on a built crossover single (`net.crossover(e)`).
#[derive(Clone, Copy)]
pub(super) struct RowFrame {
    pub(super) span: HostSpan,
    pub(super) e_len: f64,
    pub(super) chain_len: f64,
}

impl RowFrame {
    pub(super) fn to_host(self, s_e: f64) -> f64 {
        self.span.to_host(s_e, self.e_len, self.chain_len)
    }

    pub(super) fn to_single(self, s_m: f64) -> f64 {
        self.span.to_single(s_m, self.e_len, self.chain_len)
    }

    pub(super) fn host_window(self, w: [f64; 2]) -> [f64; 2] {
        let (a, b) = (self.to_host(w[0]), self.to_host(w[1]));
        if a <= b { [a, b] } else { [b, a] }
    }

    /// Lateral offset (ground m) of crossover track `(e, key)` in host coordinates at host chainage `s_m`.
    pub(super) fn off_in_host(self, net: &Network, e: u32, key: u8, s_m: f64) -> f64 {
        rail_beside(net, (e, key, self.to_single(s_m)), self.span.piece, s_m)
    }
}

/// Lateral offset (ground m) of the rail of track `key` of piece `e` at its chainage `s_e`, from host piece `m`'s line at `s_m`.
fn rail_beside(net: &Network, (e, key, s_e): (u32, u8, f64), m: u32, s_m: f64) -> f64 {
    let (x, y, th) = geom::pos_at(net.edge_pieces(e), s_e);
    let off = net.track_off_at(e, key, s_e).own_line_m() * net.k_at(y);
    net.left_at(m, s_m, x - th.sin() * off, y + th.cos() * off)
}

/// Ground distance in metres between two plane points, using their midpoint Mercator scale.
fn point_gap_m(net: &Network, pa: [f64; 3], pb: [f64; 3]) -> f64 {
    let k = net.k_at(0.5 * (pa[1] + pb[1]));
    (pa[0] - pb[0]).hypot(pa[1] - pb[1]) / k
}

/// Host chain spans `(spans, e_len, chain_len)` for a built crossover single `e`; `None` off a crossover,
/// on an unbuilt or planned single, on a tail merge, or where the host rails at either end lie over `PAIR_COVER_M` apart.
pub(super) fn crossover_spans(net: &Network, e: u32) -> Option<(Vec<HostSpan>, f64, f64)> {
    if !net.edge_ok(e) || !net.edge_built[e as usize] || !net.edge_recs[e as usize].is_crossover() || net.edge_planned(e) {
        return None;
    }
    let e_len = net.edge_len[e as usize];
    if e_len <= 0.0 {
        return None;
    }
    let run = net.crossover(e)?;
    let (spans, chain_len) = run.spans(net);
    if chain_len <= 0.0 || spans.is_empty() {
        return None;
    }
    let key = net.edge_recs[e as usize].recs().first()?.key;
    let end_fits = |span: HostSpan, w: usize| -> bool {
        let s_xo = [0.0, e_len][w];
        let hs = span.to_host(s_xo, e_len, chain_len);
        let recs = net.edge_recs[span.piece as usize].recs();
        if recs.len() < 2 {
            return true;
        }
        if recs.len() == 2 {
            let pa = net.rail(span.piece, recs[0].key).point(hs);
            let pb = net.rail(span.piece, recs[1].key).point(hs);
            return point_gap_m(net, pa, pb) <= PAIR_COVER_M;
        }
        let xo_here = rail_beside(net, (e, key, s_xo), span.piece, hs);
        let across = span.off_in_host(run.offs[1 - w]).gap(span.off_in_host(run.offs[w]));
        let mut offs: Vec<(f64, u8)> = recs.iter().map(|r| (net.track_off_at(span.piece, r.key, hs).own_line_m(), r.key)).collect();
        offs.sort_by(|a, b| a.0.total_cmp(&b.0));
        let idx = (0..offs.len()).min_by(|&i, &j| (offs[i].0 - xo_here).abs().total_cmp(&(offs[j].0 - xo_here).abs())).unwrap();
        let nb = if across > 0.0 { idx.saturating_add(1).min(offs.len() - 1) } else { idx.saturating_sub(1) };
        if nb == idx {
            return true;
        }
        let pa = net.rail(span.piece, offs[idx].1).point(hs);
        let pb = net.rail(span.piece, offs[nb].1).point(hs);
        point_gap_m(net, pa, pb) <= PAIR_COVER_M
    };
    if !end_fits(spans[0], 0) || !end_fits(*spans.last().unwrap(), 1) {
        return None;
    }
    Some((spans, e_len, chain_len))
}

/// Host-piece frame for a row on `e` centred at own chainage `mid_s`: `None` off a crossover,
/// on an unbuilt or planned single or host, or on a tail merge.
pub(super) fn row_frame(net: &Network, e: u32, mid_s: f64) -> Option<RowFrame> {
    let (spans, e_len, chain_len) = crossover_spans(net, e)?;
    let s_chain = (mid_s / e_len) * chain_len;
    let span = spans.iter().copied().find(|h| s_chain < h.s1).or_else(|| spans.last().copied())?;
    net.shares_line_stroke(span.piece).then_some(RowFrame { span, e_len, chain_len })
}

/// One routed row of a line (a spine, turn, terminal or alt entry), before its points are sampled: its rail, run and
/// entry, the piece window it runs over and its way along it, flags, and the columns it is sent with.
#[derive(Clone)]
struct LineRow<'a> {
    rail: Rail<'a>,
    frame: Option<RowFrame>,
    run: u32,
    entry: u32,
    window: [f64; 2],
    dir: u32,
    flags: u32,
    /// -1 on branches
    app_entry: i32,
    stretch: u32,
    nodes: (u32, u32),
    /// -1 on spines
    branch: i32,
}

impl LineRow<'_> {
    /// The chainages it starts and ends at, in travel order.
    fn ends(&self) -> (f64, f64) {
        let [a, b] = self.window;
        if self.dir == 0 { (a, b) } else { (b, a) }
    }

    fn frame_piece(&self) -> u32 {
        self.frame.map_or(self.rail.e, |f| f.span.piece)
    }

    fn frame_window(&self) -> [f64; 2] {
        self.frame.map_or(self.window, |f| f.host_window(self.window))
    }

    fn own_s(&self, s: f64) -> f64 {
        self.frame.map_or(s, |f| f.to_single(s))
    }

    fn point_at_frame(&self, s: f64) -> [f64; 3] {
        self.rail.point(self.own_s(s))
    }

    fn off_at_frame(&self, net: &Network, s: f64) -> f64 {
        match self.frame {
            Some(f) => f.off_in_host(net, self.rail.e, self.rail.key, s),
            None => net.track_off_at(self.rail.e, self.rail.key, s).own_line_m(),
        }
    }

    /// Sent as one `LINE_STRIDE` row with `flags`, `drawn_by` and its points' `first` and `count`.
    fn put(&self, l: u32, flags: u32, drawn_by: i32, first: usize, count: usize, rows: &mut Vec<f64>) {
        rows.extend([
            l as f64,
            self.run as f64,
            self.entry as f64,
            self.rail.e as f64,
            self.rail.key as f64,
            self.dir as f64,
            self.window[0],
            self.window[1],
            flags as f64,
            self.app_entry as f64,
            self.stretch as f64,
            self.nodes.0 as f64,
            self.nodes.1 as f64,
            self.branch as f64,
            drawn_by as f64,
            first as f64,
            count as f64,
        ]);
    }
}

struct StrokeGroup {
    members: Vec<usize>,
    /// The two rows that define the pair's rails at the accepted frame chainages.
    pair: Option<(usize, usize, Vec<f64>)>,
}

pub(super) fn same_window(a: [f64; 2], b: [f64; 2]) -> bool {
    (0..2).all(|k| (a[k] - b[k]).abs() < SAME_S)
}

fn neighbouring_offs(net: &Network, e: u32, x: f64, y: f64, skip: [Option<u8>; 2], s: f64) -> bool {
    let (lo, hi) = (x.min(y), x.max(y));
    !net.piece_tracks(e).any(|t| {
        let key = net.track(t).key;
        if skip[0] == Some(key) || skip[1] == Some(key) {
            return false;
        }
        let z = net.track_off_at(e, key, s).own_line_m();
        lo < z && z < hi
    })
}

pub(super) fn neighbouring_tracks(net: &Network, e: u32, a: u8, b: u8, s: f64) -> bool {
    if a == b {
        return false;
    }
    if net.edge_tracks[e as usize] == 2 {
        return true;
    }
    neighbouring_offs(net, e, net.track_off_at(e, a, s).own_line_m(), net.track_off_at(e, b, s).own_line_m(), [Some(a), Some(b)], s)
}

pub(super) fn neighbouring_in_frame(net: &Network, host: u32, a_off: f64, a_key: Option<u8>, b_off: f64, b_key: Option<u8>, s: f64) -> bool {
    if let (Some(ka), Some(kb)) = (a_key, b_key) {
        return neighbouring_tracks(net, host, ka, kb, s);
    }
    neighbouring_offs(net, host, a_off, b_off, [a_key, b_key], s)
}

/// Whether two rows in the same frame piece `e` may form a `LINE_PAIR` stroke at frame chainage `s`:
/// at least one must lie on `e` itself, on a different, neighbouring track.
fn can_pair(net: &Network, e: u32, a: &LineRow, b: &LineRow, s: f64) -> bool {
    if !net.shares_line_stroke(e) || (a.frame.is_some() && b.frame.is_some()) {
        return false;
    }
    if a.rail.e == b.rail.e && a.rail.key == b.rail.key {
        return false;
    }
    let a_key = a.frame.is_none().then_some(a.rail.key);
    let b_key = b.frame.is_none().then_some(b.rail.key);
    neighbouring_in_frame(net, e, a.off_at_frame(net, s), a_key, b.off_at_frame(net, s), b_key, s)
}

fn frame_chainages(r: &LineRow, lo: f64, hi: f64) -> Vec<f64> {
    match r.frame {
        None => r.rail.chainages(lo, hi),
        Some(f) => {
            let (a, b) = (f.to_single(lo), f.to_single(hi));
            r.rail.chainages(a.min(b), a.max(b)).into_iter().map(|s| f.to_host(s)).collect()
        }
    }
}

fn pair_fits(net: &Network, a: &LineRow, b: &LineRow, lo: f64, hi: f64) -> Option<Vec<f64>> {
    let mut ss = frame_chainages(a, lo, hi);
    ss.extend(frame_chainages(b, lo, hi));
    let ss = spaced(lo, hi, ss);
    ss.iter()
        .all(|&s| point_gap_m(net, a.point_at_frame(s), b.point_at_frame(s)) <= PAIR_COVER_M)
        .then_some(ss)
}

/// Frame chainages in `(lo, hi)` where the ground distance between `a` and `b` crosses `PAIR_COVER_M`,
/// each placed on the `<= PAIR_COVER_M` side so the narrower sub-window pairs cleanly.
fn pair_crossings(net: &Network, a: &LineRow, b: &LineRow, lo: f64, hi: f64) -> Vec<f64> {
    if a.frame.is_some() || b.frame.is_some() || (a.rail.plain && b.rail.plain) {
        return vec![];
    }
    let gap = |s: f64| point_gap_m(net, a.point_at_frame(s), b.point_at_frame(s));
    let mut ss = frame_chainages(a, lo, hi);
    ss.extend(frame_chainages(b, lo, hi));
    let ss = spaced(lo, hi, ss);
    let mut out = vec![];
    let mut prev_s = ss[0];
    let mut prev_ok = gap(prev_s) <= PAIR_COVER_M;
    for &s in &ss[1..] {
        let ok = gap(s) <= PAIR_COVER_M;
        if ok != prev_ok {
            let (mut ok_s, mut bad_s) = if prev_ok { (prev_s, s) } else { (s, prev_s) };
            for _ in 0..16 {
                let mid = 0.5 * (ok_s + bad_s);
                if gap(mid) <= PAIR_COVER_M {
                    ok_s = mid;
                } else {
                    bad_s = mid;
                }
            }
            if ok_s > lo + SAME_S && ok_s < hi - SAME_S {
                out.push(ok_s);
            }
        }
        prev_s = s;
        prev_ok = ok;
    }
    out
}

/// Whether crossover row `xo` stays laterally between host rows `a` and `b` over host window `w`.
fn crossover_between(net: &Network, a: &LineRow, b: &LineRow, xo: &LineRow, w: [f64; 2]) -> bool {
    [w[0], 0.5 * (w[0] + w[1]), w[1]].into_iter().all(|s| {
        let (oa, ob, ox) = (a.off_at_frame(net, s), b.off_at_frame(net, s), xo.off_at_frame(net, s));
        oa.min(ob) - SAME_S <= ox && ox <= oa.max(ob) + SAME_S
    })
}

fn drawable_window([a, b]: [f64; 2]) -> bool {
    b - a > SAME_S
}

fn split_row_at<'a>(mut r: LineRow<'a>, bs: &[f64], src_idx: usize, out: &mut Vec<LineRow<'a>>, src: &mut Vec<usize>) {
    let [a, b] = r.window;
    let lo = bs.partition_point(|&s| !drawable_window([a, s]));
    let start = out.len();
    // Mapping host breaks onto a shorter crossover can bring them within SAME_S again.
    for &s in &bs[lo..] {
        if !drawable_window([s, b]) {
            break;
        }
        if !drawable_window([r.window[0], s]) {
            continue;
        }
        let mut piece = r.clone();
        piece.window[1] = s;
        piece.flags &= !2;
        out.push(piece);
        src.push(src_idx);
        r.window[0] = s;
        r.flags &= !1;
    }
    let reverse = r.dir != 0;
    out.push(r);
    src.push(src_idx);
    if reverse && out.len() > start + 1 {
        out[start..].reverse();
    }
}

/// Split each routed row at its crossover host-chain joints (pass 1) and at the frame-window ends
/// of its line's overlapping rows on the same or a neighbouring track of the same frame piece
/// (pass 2) so rows that can pair share exact frame windows before `stroke_groups` while unrelated
/// tracks stay uncut. Returns the cut rows in travel order and each cut piece's index in the input.
fn cut_rows<'a>(net: &Network, rows: Vec<LineRow<'a>>) -> (Vec<LineRow<'a>>, Vec<usize>) {
    let mut pass1: Vec<LineRow<'a>> = Vec::with_capacity(rows.len());
    let mut pass1_src: Vec<usize> = Vec::with_capacity(rows.len());
    for (idx, r) in rows.into_iter().enumerate() {
        let e = r.rail.e;
        if let Some((spans, e_len, chain_len)) = crossover_spans(net, e) {
            let bs: Vec<f64> = spans.iter().take(spans.len().saturating_sub(1)).map(|h| (h.s1 / chain_len) * e_len).collect();
            let start = pass1.len();
            split_row_at(r, &bs, idx, &mut pass1, &mut pass1_src);
            for piece in &mut pass1[start..] {
                piece.frame = row_frame(net, e, 0.5 * (piece.window[0] + piece.window[1]));
            }
            continue;
        }
        pass1.push(r);
        pass1_src.push(idx);
    }

    let mut by_piece: HashMap<u32, Vec<usize>> = HashMap::new();
    for (idx, r) in pass1.iter().enumerate() {
        by_piece.entry(r.frame_piece()).or_default().push(idx);
    }
    let mut row_breaks: Vec<Vec<f64>> = vec![Vec::new(); pass1.len()];
    for (e, idxs) in by_piece {
        let m = idxs.len();
        if m <= 1 {
            continue;
        }
        let mut parent: Vec<usize> = (0..m).collect();
        let find = |parent: &mut [usize], mut x: usize| {
            while parent[x] != x {
                parent[x] = parent[parent[x]];
                x = parent[x];
            }
            x
        };
        let mut extra_breaks: Vec<(usize, Vec<f64>)> = vec![];
        for i in 0..m {
            let ri = &pass1[idxs[i]];
            let wi = ri.frame_window();
            for j in (i + 1)..m {
                let rj = &pass1[idxs[j]];
                let wj = rj.frame_window();
                let (start, end) = (wi[0].max(wj[0]), wi[1].min(wj[1]));
                if end - start <= SAME_S {
                    continue;
                }
                let same_track = ri.rail.e == rj.rail.e && ri.rail.key == rj.rail.key;
                if same_track || can_pair(net, e, ri, rj, (start + end) * 0.5) {
                    let (a, b) = (find(&mut parent, i), find(&mut parent, j));
                    if a != b {
                        parent[b] = a;
                    }
                    if !same_track {
                        let cs = pair_crossings(net, ri, rj, start, end);
                        if !cs.is_empty() {
                            extra_breaks.push((i, cs));
                        }
                    }
                }
            }
        }
        let mut comp_breaks: HashMap<usize, Vec<f64>> = HashMap::new();
        for i in 0..m {
            let root = find(&mut parent, i);
            let b = comp_breaks.entry(root).or_default();
            let w = pass1[idxs[i]].frame_window();
            b.push(w[0]);
            b.push(w[1]);
        }
        for (i, cs) in extra_breaks {
            let root = find(&mut parent, i);
            comp_breaks.entry(root).or_default().extend(cs);
        }
        for b in comp_breaks.values_mut() {
            b.sort_by(f64::total_cmp);
            let mut w = 0;
            for i in 0..b.len() {
                if w == 0 || b[i] - b[w - 1] >= SAME_S {
                    b[w] = b[i];
                    w += 1;
                }
            }
            b.truncate(w);
        }
        for i in 0..m {
            let root = find(&mut parent, i);
            row_breaks[idxs[i]] = comp_breaks[&root].clone();
        }
    }
    let mut out = Vec::with_capacity(pass1.len());
    let mut src = Vec::with_capacity(pass1.len());
    for (idx, r) in pass1.into_iter().enumerate() {
        let bs = &row_breaks[idx];
        match r.frame {
            None => split_row_at(r, bs, pass1_src[idx], &mut out, &mut src),
            Some(f) => {
                let mut own_bs: Vec<f64> = bs.iter().map(|&s| f.to_single(s)).collect();
                if !f.span.same_dir {
                    own_bs.reverse();
                }
                split_row_at(r, &own_bs, pass1_src[idx], &mut out, &mut src);
            }
        }
    }
    (out, src)
}

/// Glue back neighbouring cut pieces of one source row that landed in groups of one, and remap
/// multi-member stroke groups to the final row indices.
fn rejoin_lone<'a>(rows: Vec<LineRow<'a>>, src: &[usize], groups: Vec<StrokeGroup>) -> (Vec<LineRow<'a>>, Vec<StrokeGroup>) {
    let mut lone = vec![false; rows.len()];
    for g in &groups {
        if g.members.len() == 1 {
            lone[g.members[0]] = true;
        }
    }
    let mut out: Vec<LineRow<'a>> = Vec::with_capacity(rows.len());
    let mut remap = vec![0usize; rows.len()];
    let mut last_src = usize::MAX;
    let mut last_lone = false;
    for (i, r) in rows.into_iter().enumerate() {
        if lone[i] && last_lone && src[i] == last_src {
            let prev = out.last_mut().unwrap();
            prev.window = [prev.window[0].min(r.window[0]), prev.window[1].max(r.window[1])];
            prev.flags |= r.flags;
            prev.frame = None;
            remap[i] = out.len() - 1;
        } else {
            remap[i] = out.len();
            out.push(r);
            last_src = src[i];
            last_lone = lone[i];
        }
    }
    let groups = groups
        .into_iter()
        .filter(|g| g.members.len() > 1)
        .map(|mut g| {
            for m in &mut g.members {
                *m = remap[*m];
            }
            if let Some((a, b, _)) = &mut g.pair {
                *a = remap[*a];
                *b = remap[*b];
            }
            g
        })
        .collect();
    (out, groups)
}

/// E19: rows are cut to each other's breaks first (`cut_rows`). Leads can move two runs on the same
/// track to different ends. Only identical shapes share a half, and only neighbouring tracks of a
/// built piece (or a host track and its crossover single) can share the middle of a window. Host rows
/// run first so a host-host pair forms before crossover singles either absorb into it or pair with a lone host track.
fn stroke_groups(net: &Network, rows: &[LineRow]) -> Vec<StrokeGroup> {
    let mut shapes: HashMap<u32, Vec<(usize, usize)>> = HashMap::new();
    let mut groups: Vec<StrokeGroup> = vec![];
    let order = (0..rows.len()).filter(|&i| rows[i].frame.is_none()).chain((0..rows.len()).filter(|&i| rows[i].frame.is_some()));
    'rows: for i in order {
        let q = &rows[i];
        let e = q.frame_piece();
        let qw = q.frame_window();
        let bucket = shapes.entry(e).or_default();
        let matching = bucket.iter().copied().filter(|&(j, _)| same_window(rows[j].frame_window(), qw));
        for (j, g) in matching.clone() {
            let p = &rows[j];
            if p.rail.e == q.rail.e
                && p.rail.key == q.rail.key
                && (0..2).all(|k| p.rail.off_at(p.window[k]).gap(q.rail.off_at(q.window[k])).abs() < SAME_S)
            {
                groups[g].members.push(i);
                continue 'rows;
            }
        }
        if net.shares_line_stroke(e) {
            if q.frame.is_some() {
                for (_, g) in matching.clone() {
                    if let Some((ai, bi, _)) = groups[g].pair {
                        if rows[ai].frame.is_none() && rows[bi].frame.is_none() && crossover_between(net, &rows[ai], &rows[bi], q, qw) {
                            groups[g].members.push(i);
                            bucket.push((i, g));
                            continue 'rows;
                        }
                    }
                }
            }
            let mid = (qw[0] + qw[1]) / 2.0;
            for (j, g) in matching {
                let p = &rows[j];
                if groups[g].pair.is_some() || !can_pair(net, e, p, q, mid) {
                    continue;
                }
                let pw = p.frame_window();
                if let Some(ss) = pair_fits(net, p, q, pw[0], pw[1]) {
                    groups[g].pair = Some((j, i, ss));
                    groups[g].members.push(i);
                    bucket.push((i, g));
                    continue 'rows;
                }
            }
        }
        bucket.push((i, groups.len()));
        groups.push(StrokeGroup { members: vec![i], pair: None });
    }
    groups
}

fn consecutive_rows(p: &LineRow, q: &LineRow) -> bool {
    p.run == q.run && p.branch == q.branch
}

/// The row a stroke takes its columns from: among host-piece rows when any exist (a pair stroke always
/// carries its host piece, window and dir), its first spine row its trains run, else its first row
/// they run, else its first (a spine row keeps the stroke in its band; a faded row only leads where every row is faded).
fn stroke_lead(rows: &[LineRow], g: &[usize]) -> usize {
    let pick = |cand: &[usize]| -> Option<usize> {
        let runs = |i: &&usize| rows[**i].flags & LINE_FADED == 0;
        cand.iter().filter(runs).find(|&&i| rows[i].branch < 0).or_else(|| cand.iter().find(runs)).or(cand.first()).copied()
    };
    let hosts: Vec<usize> = g.iter().copied().filter(|&i| rows[i].frame.is_none()).collect();
    if !hosts.is_empty() { pick(&hosts).unwrap() } else { pick(g).unwrap() }
}

/// `line_polylines` of the lines among `ids`: both spines (forward plan and stored return) in full, plus branch rows
/// (off-spine turn legs, terminal platform extensions, and `TERMINAL` alt ends), each on its own rail; then, per
/// stretch of track two or more of those rows run over (`stroke_groups`), one stroke row the map draws them with, which
/// each of them names in `drawn_by`.
pub(super) fn line_polylines_in(api: &TrackApi, ids: &[u32]) -> Vec<f64> {
    let net = &api.w.net;
    join_packed(lines_as_drawn(net, ids, |ids| line_polylines_by(net, ids, |l| api.svc_geom(l))), LINE_STRIDE, LINE_PT_STRIDE)
}

/// `read` of the live lines among `ids`, ascending, each stretch of them that is drawn in one layout at once.
fn lines_as_drawn<T>(net: &Network, ids: &[u32], read: impl Fn(&[u32]) -> T) -> Vec<T> {
    let ids = live_unique(ids, |l| net.line_ok(l));
    if ids.is_empty() || !net.construct_moves() {
        return vec![read(&ids)];
    }
    ids.chunk_by(|&a, &b| net.is_laid(Shown::Line(a)) == net.is_laid(Shown::Line(b)))
        .map(|same| net.as_drawn(Shown::Line(same[0]), |_| read(same)))
        .collect()
}

/// `line_polylines` of one line against the service `build_line` produces on the current network (used inside dry runs
/// where settled `svc_geom` still holds the old service).
pub(super) fn rows_after(api: &TrackApi, line: u32) -> Vec<f64> {
    let ls = crate::track::service::build_line(&api.w.net, line);
    let svc = ls.ok.then_some(&ls);
    api.w.net.as_drawn(Shown::Line(line), |net| line_polylines_by(net, &[line], |_| svc))
}

/// `rows_after` of a line still waiting for Construct, on a network where all it needs is built.
pub(super) fn rows_waiting(net: &Network, line: u32) -> Vec<f64> {
    let ls = LineSvc { running: false, ..crate::track::service::build_line(net, line) };
    let svc = ls.ok.then_some(&ls);
    line_polylines_by(net, &[line], |_| svc)
}

/// `rows_waiting`'s rows marked blueprint where `net`, today's network, has no track yet.
pub(super) fn as_waiting(net: &Network, mut rows: Vec<f64>) -> Vec<f64> {
    let n = rows[0] as usize;
    for row in rows[1..].chunks_exact_mut(LINE_STRIDE).take(n) {
        if !net.entry_built(entry(row[3] as u32, row[4] as u8, 0)) {
            row[8] = (row[8] as u32 | LINE_BLUEPRINT) as f64;
        }
    }
    rows
}

/// The rows of `rails` (`rail_polylines_in`) on pieces whose rails lie elsewhere in `today`'s.
pub(super) fn rails_elsewhere(rails: &[f64], today: &[f64]) -> Vec<f64> {
    fn by_piece(buf: &[f64]) -> std::collections::BTreeMap<u32, Vec<(&[f64], &[f64])>> {
        let (rows, pts) = buf[1..].split_at(buf[0] as usize * RAIL_STRIDE);
        let mut out = std::collections::BTreeMap::<u32, Vec<_>>::new();
        for row in rows.chunks_exact(RAIL_STRIDE) {
            let [first, count] = [row[RAIL_STRIDE - 2], row[RAIL_STRIDE - 1]].map(|x| x as usize * PT_STRIDE);
            out.entry(row[0] as u32).or_default().push((row, &pts[first..first + count]));
        }
        out
    }
    let old = by_piece(today);
    let (mut rows, mut pts) = (vec![], vec![]);
    for (e, now) in by_piece(rails) {
        if old.get(&e).is_some_and(|was| was.iter().map(|x| x.1).eq(now.iter().map(|x| x.1))) { continue; }
        for (row, p) in now {
            rows.extend_from_slice(row);
            let at = rows.len() - 2;
            rows[at] = (pts.len() / PT_STRIDE) as f64;
            pts.extend_from_slice(p);
        }
    }
    packed(rows, RAIL_STRIDE, pts)
}

pub(super) fn line_polylines_by<'a>(
    net: &Network,
    ids: &[u32],
    svc_of: impl Fn(u32) -> Option<&'a crate::track::service::LineSvc>,
) -> Vec<f64> {
    let ids = live_unique(ids, |l| net.line_ok(l) && !net.is_bus(l) && !net.is_ferry(l) && !net.line_broken[l as usize] && !net.line_path(l).is_empty());
    let spines: Vec<(u32, [Option<DrawnSpine>; 2])> = ids
        .into_iter()
        .filter_map(|l| {
            let sp = line_spines(net, l);
            sp[0].is_some().then_some((l, sp))
        })
        .collect();
    #[cfg(test)]
    crate::track::scans::count("line_polylines", spines.len());
    let mut pieces: Vec<u32> = spines.iter().flat_map(|(_, sp)| sp.iter().flatten().flat_map(|s| s.path.iter().map(|&p| path_edge(p)))).collect();
    for &(l, _) in &spines {
        if let Some(ls) = svc_of(l) {
            pieces.extend(ls.runs.iter().take(ls.live_runs()).flat_map(|r| r.segs.iter().map(|x| net.d_piece(x.edge()))));
        }
    }
    pieces.sort_unstable();
    pieces.dedup();
    let leads = net.leads_at(&pieces);
    let (mut rows, mut pts) = (vec![], vec![]);
    for (l, sp) in &spines {
        let l = *l;
        let svc = svc_of(l);
        let line_running = svc.is_some_and(|ls| ls.ok && ls.running);
        let mut live_segs: Vec<DEntry> = svc
            .filter(|ls| ls.ok && ls.running)
            .map_or_else(Vec::new, |ls| ls.runs.iter().take(ls.live_runs()).flat_map(|run| run.segs.iter().copied()).collect());
        live_segs.sort_unstable();
        let mut end_window = [(0.0, 0.0); 2];
        let mut end_faded = [false; 2];
        let mut end_stretch = [0u32; 2];
        let mut routed: Vec<LineRow> = vec![];
        for r in 0..2 {
            let Some(s) = sp[r].as_ref() else {
                continue;
            };
            let mine = &s.tracks;
            let wrap = sp[1 - r].as_ref().map_or(mine, |o| &o.tracks);
            let (wrap_prev, wrap_next) = (wrap.last().copied(), wrap.first().copied());
            let wins = net.line_windows(l, r, &s.path);
            let app_entries = spine_app_entries(&s.path);
            let last_k = s.path.len() - 1;
            for (k, &p) in s.path.iter().enumerate() {
                let t = mine[k];
                let dir = path_dir(p);
                let prev = if k > 0 { Some(mine[k - 1]) } else { wrap_prev };
                let next = mine.get(k + 1).copied().or(wrap_next);
                let across = if dir == 0 { [prev, next] } else { [next, prev] };
                let (rail, moved) = lead_ends(&leads, net.track_rail(t), across);
                let (a, b) = wins[k].unwrap();
                let mut flags = moved as u32;
                let faded = live_segs.binary_search(&s.d_entries[k]).is_err();
                if faded {
                    flags |= LINE_FADED;
                }
                if !net.entry_built(p) {
                    flags |= LINE_BLUEPRINT;
                }
                if k == last_k {
                    end_window[r] = (a, b);
                    end_faded[r] = faded;
                    end_stretch[r] = s.stretches[k];
                }
                routed.push(LineRow { rail, frame: None, run: r as u32, entry: k as u32, window: [a, b], dir, flags, app_entry: app_entries[k] as i32, stretch: s.stretches[k], nodes: net.path_nodes(p), branch: -1 });
            }
        }
        let mut next_branch = 0u32;
        // (a) Turn rows: unbroken stretches of live run entries whose d_entry is on no spine row.
        if let Some(ls) = svc {
            let mut spine_d: Vec<DEntry> = sp.iter().flatten().flat_map(|s| s.d_entries.iter().copied()).collect();
            spine_d.sort_unstable();
            spine_d.dedup();
            let entries = line_entries(net, ls, &leads);
            let turn_faded = if line_running { 0 } else { LINE_FADED };
            for (r, xs) in entries.into_iter().enumerate().take(ls.live_runs()) {
                let run = &ls.runs[r];
                let mut cur_branch: Option<u32> = None;
                for (k, (&seg, x)) in run.segs.iter().zip(xs).enumerate() {
                    if spine_d.binary_search(&seg).is_ok() {
                        cur_branch = None;
                        continue;
                    }
                    let branch = *cur_branch.get_or_insert_with(|| {
                        let b = next_branch;
                        next_branch += 1;
                        b
                    });
                    let p = net.d_path_entry(seg);
                    let stretch = (run.stop_idx.iter().filter(|&&idx| idx as usize <= k).count() as u32).saturating_sub(1);
                    let mut flags = x.moved as u32 | LINE_TURN | turn_faded;
                    if !net.entry_built(p) {
                        flags |= LINE_BLUEPRINT;
                    }
                    let EntryAt { rail, window, dir, .. } = x;
                    routed.push(LineRow { rail, frame: None, run: r as u32, entry: k as u32, window, dir, flags, app_entry: -1, stretch, nodes: net.path_nodes(p), branch: branch as i32 });
                }
            }
        }
        // (b) Terminal rows: stand track's platform beyond the spine's end where trains reverse on an open line; on a cable both
        // tracks as far as its cabins go straight on, and the half circle between.
        let mut rounds: Vec<(LineRow, Vec<[f64; LINE_PT_STRIDE]>)> = vec![];
        if net.line_loop(l) == LoopKind::None {
            for r in 0..2 {
                let Some(s) = sp[r].as_ref() else { continue };
                let Some(&last) = s.path.last() else { continue };
                let other_first = sp[1 - r].as_ref().and_then(|o| o.path.first().copied());
                let terminal = other_first.is_none_or(|of| net.path_nodes(last).1 != net.path_nodes(of).0 || net.turns_back(last, of));
                if !terminal {
                    continue;
                }
                let stop = net.path_nodes(last).1;
                let ring = net.edge_kind[path_edge(last) as usize].spec().ring;
                let (entries, windows) = end_walk(net, last, end_window[r], stop, if ring { CABIN_ROUND_M } else { net.platform_len(stop) as f64 / 2.0 });
                let mut branch: Option<u32> = None;
                let mut entry_idx = 0u32;
                let term_faded = if end_faded[r] { LINE_FADED } else { 0 };
                let first_row = routed.len();
                for (p, window) in entries.into_iter().zip(windows) {
                    let Some(t) = net.piece_tracks(path_edge(p)).find(|&t| net.track(t).key == path_key(p)) else { continue };
                    let b_id = *branch.get_or_insert_with(|| {
                        let b = next_branch;
                        next_branch += 1;
                        b
                    });
                    let mut flags = LINE_TERMINAL | term_faded;
                    if !net.entry_built(p) {
                        flags |= LINE_BLUEPRINT;
                    }
                    let rail = net.track_rail(t);
                    // end_walk already skips an empty hop from the station anchor to its joint.
                    let mut nodes = net.path_nodes(p);
                    if entry_idx == 0 {
                        nodes.0 = stop;
                    }
                    routed.push(LineRow { rail, frame: None, run: r as u32, entry: entry_idx, window, dir: path_dir(p), flags, app_entry: -1, stretch: end_stretch[r], nodes, branch: b_id as i32 });
                    entry_idx += 1;
                }
                if ring {
                    let back: Vec<LineRow> = routed[first_row..].iter().filter_map(|q| {
                        let t = net.piece_tracks(q.rail.e).find(|&t| net.track(t).key != q.rail.key)?;
                        Some(LineRow { rail: net.track_rail(t), dir: 1 - q.dir, branch: next_branch as i32, ..q.clone() })
                    }).collect();
                    next_branch += 1;
                    if let (Some(out), Some(home)) = (routed.last().filter(|_| routed.len() > first_row).cloned(), back.last()) {
                        // its cabins go on the way its run ends, where a cable that turns at the stop does not
                        let (a, b) = end_window[r];
                        let (s, back_s) = if path_dir(last) == 0 { (b, (b - CABIN_ROUND_M).max(a)) } else { (a, (a + CABIN_ROUND_M).min(b)) };
                        let mut rails = net.piece_tracks(path_edge(last)).map(|t| net.track_rail(t));
                        let (one, two) = (rails.next().unwrap(), rails.next().unwrap());
                        let (stop_mid, from) = (between(&one, &two, s).0, between(&one, &two, back_s).0);
                        let len = (stop_mid[0] - from[0]).hypot(stop_mid[1] - from[1]).max(1e-9);
                        let on = [0, 1].map(|k| (stop_mid[k] - from[k]) / len);
                        let end = out.ends().1;
                        let (mid, side) = between(&out.rail, &home.rail, end);
                        let way = out.rail.tangent(end, if out.dir == 0 { 1.0 } else { -1.0 });
                        if (on[0] * way[1] - on[1] * way[0]).abs() < 0.02 {
                            rounds.push((out, round_end(mid, side, on, 0.0)));
                            routed.extend(back);
                        } else {
                            let r = side[0].hypot(side[1]).copysign(on[1] * side[0] - on[0] * side[1]);
                            rounds.push((out, round_end(stop_mid, [on[1] * r, -on[0] * r], on, CABIN_ROUND_M)));
                            routed.truncate(first_row);
                        }
                    }
                }
            }
        }
        // (c) Alt rows: the ways to the other platforms a Terminal end uses.
        let alt_faded = if line_running { 0 } else { LINE_FADED };
        for alt in svc.map_or_else(Vec::new, |ls| super::crossovers::alt_ends_in(net, l, ls)) {
            for row in alt.rows {
                let (e, slot, w0, w1, dir, stretch) = (row[0] as u32, row[1] as usize, row[2], row[3], row[4] as u32, row[5] as u32);
                let Some(t) = super::gap::slot_track(net, e, slot) else { continue };
                let len = net.edge_len[e as usize];
                let (a, b) = (w0 * len, w1 * len);
                let rail = net.track_rail(t);
                let part = net.cuts_of(e).partition_point(|c| c.1 < (a + b) * 0.5) as u32;
                let p = with_part(net.track_entry(t, dir), part);
                let mut flags = LINE_ALT | alt_faded;
                if !net.entry_built(p) {
                    flags |= LINE_BLUEPRINT;
                }
                routed.push(LineRow { rail, frame: None, run: alt.run as u32, entry: 0, window: [a, b], dir, flags, app_entry: -1, stretch, nodes: net.path_nodes(p), branch: next_branch as i32 });
                next_branch += 1;
            }
        }
        // A station anchor and its joint coincide. Keep the chain's outer nodes for branch attachment.
        let mut kept = 0;
        let mut first_node = routed.first().map(|r| r.nodes.0);
        for i in 0..routed.len() {
            let last = i + 1 == routed.len() || !consecutive_rows(&routed[i], &routed[i + 1]);
            if drawable_window(routed[i].window) {
                if let Some(node) = first_node.take() {
                    routed[i].nodes.0 = node;
                }
                if kept != i {
                    routed.swap(kept, i);
                }
                kept += 1;
            } else if last && first_node.is_none() {
                routed[kept - 1].nodes.1 = routed[i].nodes.1;
            }
            if last {
                first_node = routed.get(i + 1).map(|r| r.nodes.0);
            }
        }
        routed.truncate(kept);
        let (cut, src) = cut_rows(net, routed);
        let groups = stroke_groups(net, &cut);
        let (routed, groups) = rejoin_lone(cut, &src, groups);
        let mut drawn_by = vec![-1; routed.len()];
        for (s, g) in groups.iter().enumerate() {
            for &i in &g.members {
                drawn_by[i] = s as i32;
            }
        }
        for (q, &by) in routed.iter().zip(&drawn_by) {
            let first = pts.len() / LINE_PT_STRIDE;
            let (from, to) = q.ends();
            let count = q.rail.sample_into::<LINE_PT_STRIDE>(from, to, &mut pts);
            q.put(l, q.flags, by, first, count, &mut rows);
        }
        for g in groups {
            let lead = stroke_lead(&routed, &g.members);
            let q = &routed[lead];
            let first = pts.len() / LINE_PT_STRIDE;
            let (from, to) = q.ends();
            let (count, flags) = match g.pair {
                Some((ai, bi, ss)) => {
                    let (a, b) = (&routed[ai], &routed[bi]);
                    let (a, b) = if q.rail.e == a.rail.e && q.rail.key == a.rail.key { (a, b) } else { (b, a) };
                    (sample_mid(net, a, b, ss, to < from, &mut pts), LINE_PAIR)
                }
                None => (q.rail.sample_into::<LINE_PT_STRIDE>(from, to, &mut pts), 0),
            };
            let mut sflags = q.flags | LINE_STROKE | flags;
            if q.flags & LINE_FADED != 0 {
                if let Some(&ri) = g.members.iter().find(|&&i| routed[i].flags & LINE_FADED == 0) {
                    sflags &= !LINE_FADED;
                    let mut live = q.clone();
                    live.run = routed[ri].run;
                    live.stretch = routed[ri].stretch;
                    live.branch = routed[ri].branch;
                    live.put(l, sflags, -1, first, count, &mut rows);
                    continue;
                }
            }
            q.put(l, sflags, -1, first, count, &mut rows);
        }
        for (q, round) in rounds {
            q.put(l, q.flags | LINE_STROKE | LINE_ROUND, -1, pts.len() / LINE_PT_STRIDE, round.len(), &mut rows);
            pts.extend(round.iter().flatten());
        }
    }
    packed(rows, LINE_STRIDE, pts)
}

/// A joint's empty routing part has no drawn rail. Arrivals use the preceding rail, departures the next.
fn stand_segment(entries: &[EntryAt<'_>], k: usize, cs: f64, arriving: bool) -> Option<(usize, f64)> {
    if drawable_window(entries[k].window) {
        return Some((k, cs));
    }
    let before = || (0..k).rev().find(|&j| drawable_window(entries[j].window));
    let after = || (k + 1..entries.len()).find(|&j| drawable_window(entries[j].window));
    let j = if arriving { before().or_else(after) } else { after().or_else(before) }?;
    Some((j, if j < k { entries[j].end() } else { entries[j].piece_s(0.0) }))
}

/// `stop_stand_points` of the lines among `ids`.
pub(super) fn stop_stands_in(api: &TrackApi, ids: &[u32]) -> Vec<f64> {
    lines_as_drawn(&api.w.net, ids, |ids| stands_by(api, ids)).concat()
}

fn stands_by(api: &TrackApi, ids: &[u32]) -> Vec<f64> {
    let net = &api.w.net;
    let (lines, pieces) = drawn_lines(api, ids);
    let leads = net.leads_at(&pieces);
    let mut rows = vec![];
    for (l, ls) in lines {
        let entries = line_entries(net, ls, &leads);
        let paths: [Vec<PathEntry>; 2] = [0, 1].map(|r| if r < ls.live_runs() { ls.runs[r].piece_path(net) } else { vec![] });
        let sp = line_spines(net, l);
        let stored = net.line_runs(l);
        let ins = [0, 1].map(|r| crate::track::runs::came_in(net.line_loop(l), r, [&paths[0], &paths[1]]));
        for r in 0..ls.live_runs() {
            let run = &ls.runs[r];
            if run.segs.is_empty() {
                continue;
            }
            let kept = stored[r].len() == run.stop_idx.len();
            for (i, &s) in run.stop_s.iter().enumerate() {
                let k = run.seg_off.partition_point(|&o| o <= s).saturating_sub(1).min(run.segs.len() - 1);
                let d = (s - run.seg_off[k]).clamp(0.0, run.seg_len(k));
                let (mut via_run, mut via_seg, mut cs) = (r, k, entries[r][k].piece_s(d));
                let mut arriving = i + 1 == run.stop_s.len();
                let mut flip = false;
                // T-5467: a run's first stop where the train came in on its incoming hop (`came_in`: the other run's
                // last on an open line, this lap's own last on a balloon) and stands there as it arrived (`start_stand`),
                // on that hop's track where it is not the one this run leaves on; facing the way it came in unless it
                // turns back there (an end it runs on past to turn, it leaves still that way)
                if i == 0 && run.stop_idx[0] == 0 {
                    let n0 = net.path_nodes(paths[r][0]).0;
                    if let Some((o, p)) = ins[r].filter(|&(_, p)| net.arrive_stand(Some(p), n0).is_some() && net.entry_track(p) != net.entry_track(paths[r][0])) {
                        if let Some(j) = paths[o].iter().rposition(|&q| q == p) {
                            (via_run, via_seg, cs) = (o, j, entries[o][j].end());
                            arriving = true;
                            flip = net.turns_back(p, paths[r][0]);
                        }
                    }
                }
                let Some((j, cs)) = stand_segment(&entries[via_run], via_seg, cs, arriving) else { continue };
                let x = &entries[via_run][j];
                let at = x.rail.point(cs);
                let ahead = if x.dir == 0 { 1.0 } else { -1.0 };
                let tg = x.rail.tangent(cs, if flip { -ahead } else { ahead });
                let st = kept.then(|| stored[r][i]);
                let (side, place, pin) = st.map_or((-1.0, -1.0, -1.0), |q| {
                    let pin = net.circuit(l).arriving(r, i).is_pinned();
                    (q.side as f64, q.place.map_or(-1.0, |p| p as f64), pin as u8 as f64)
                });
                let seg = ls.runs[via_run].segs[j];
                let (via_run, via_entry) = [via_run, 1 - via_run]
                    .into_iter()
                    .find_map(|sr| sp[sr].as_ref()?.d_entries.iter().position(|&de| de == seg).map(|j| (sr as f64, j as f64)))
                    .unwrap_or((via_run as f64, -1.0));
                let node = run.nodes[run.stop_idx[i] as usize];
                rows.extend([l as f64, r as f64, i as f64, node as f64, st.map_or(node, |q| q.serves) as f64, side, place, pin, via_run, via_entry, x.rail.e as f64, x.rail.key as f64, at[0], at[1], tg[0], tg[1]]);
            }
        }
    }
    rows
}

/// Order a `PlatformHop::span` `(a, b)` for sampling outward away from the station (`outward = true`) or inward.
fn hop_endpoints(end: u32, a: f64, b: f64, outward: bool) -> (f64, f64) {
    if (end == 0) == outward { (a, b) } else { (b, a) }
}

/// Per-track polylines of a platform centred at `(piece, s)` of length `platform` m on tracks `keys`
/// (`Network::platform_walk_from`), stitched across every joint the walk continues over and cut to `[s - half, s + half]`
/// (extending straight from the track end where the walk stops short). Ordered from `-half` (toward `piece`'s a end) to
/// `+half` (toward b). Packed as `[rows, rows x PLAT_STRIDE, points]`, each row `[key, off_at_s, first_pt, pt_count]`.
pub(super) fn platform_way_in(net: &Network, piece: u32, s: f64, platform: u16, keys: &[u8], over: bool) -> Vec<f64> {
    if !net.edge_ok(piece) || platform == 0 {
        return vec![];
    }
    let keys: Vec<u8> = if keys.is_empty() {
        net.edge_recs[piece as usize].recs().iter().map(|r| r.key).collect()
    } else {
        keys.to_vec()
    };
    if keys.is_empty() {
        return vec![];
    }
    let len = net.edge_len[piece as usize];
    let s = s.clamp(0.0, len);
    let half = platform as f64 / 2.0;
    let Some(sides) = net.platform_walk_from(piece, s, &keys, half, over) else { return vec![] };
    let rail_of = |e: u32, key: u8| -> Option<Rail<'_>> {
        let t = net.piece_tracks(e).into_iter().find(|&t| net.track(t).key == key)?;
        Some(net.track_rail(t))
    };
    let append_seg = |dst: &mut Vec<f64>, seg: &[f64]| {
        let skip = if dst.len() >= PT_STRIDE && seg.len() >= PT_STRIDE {
            let n = dst.len();
            (dst[n - 3] - seg[0]).hypot(dst[n - 2] - seg[1]) < SAME_S
        } else {
            false
        };
        dst.extend_from_slice(&seg[if skip { PT_STRIDE } else { 0 }..]);
    };
    let extend_end = |st_piece: u32, st_end: u32, st_covered: f64, key: u8| -> Option<[f64; 3]> {
        let rem = half - st_covered;
        if rem <= SAME_S {
            return None;
        }
        let r = rail_of(st_piece, key)?;
        let end_s = if st_end == 0 { 0.0 } else { net.edge_len[st_piece as usize] };
        let sign = if st_end == 0 { -1.0 } else { 1.0 };
        let p = r.point(end_s);
        let tg = r.tangent(end_s, sign);
        let d = rem * net.k_at(p[1]);
        Some([p[0] + tg[0] * d, p[1] + tg[1] * d, p[2]])
    };
    let (mut rows, mut pts) = (vec![], vec![]);
    let mut seg = vec![];
    for &key in &keys {
        let Some(mid_rail) = rail_of(piece, key) else { continue };
        let off = mid_rail.off_at(s).own_line_m();
        let first = (pts.len() / PT_STRIDE) as f64;
        let mut track_pts = vec![];
        if let Some((st, stop_key)) = sides[0].stops.iter().find_map(|st| Some((st, Network::key_on(&st.own, &st.keys, key)?))) {
            if let Some(p) = extend_end(st.piece, st.end, st.covered, stop_key) {
                track_pts.extend(p);
            }
        }
        for h in sides[0].hops.iter().rev() {
            if let Some((a, b)) = h.span(net.edge_len[h.piece as usize], half) {
                if let Some(r) = Network::key_on(&h.own, &h.keys, key).and_then(|k| rail_of(h.piece, k)) {
                    let (from_s, to_s) = hop_endpoints(h.end, a, b, false);
                    seg.clear();
                    r.sample(from_s, to_s, &mut seg);
                    append_seg(&mut track_pts, &seg);
                }
            }
        }
        seg.clear();
        mid_rail.sample((s - half).max(0.0), (s + half).min(len), &mut seg);
        append_seg(&mut track_pts, &seg);
        for h in &sides[1].hops {
            if let Some((a, b)) = h.span(net.edge_len[h.piece as usize], half) {
                if let Some(r) = Network::key_on(&h.own, &h.keys, key).and_then(|k| rail_of(h.piece, k)) {
                    let (from_s, to_s) = hop_endpoints(h.end, a, b, true);
                    seg.clear();
                    r.sample(from_s, to_s, &mut seg);
                    append_seg(&mut track_pts, &seg);
                }
            }
        }
        if let Some((st, stop_key)) = sides[1].stops.iter().find_map(|st| Some((st, Network::key_on(&st.own, &st.keys, key)?))) {
            if let Some(p) = extend_end(st.piece, st.end, st.covered, stop_key) {
                track_pts.extend(p);
            }
        }
        let count = track_pts.len() / PT_STRIDE;
        pts.extend(track_pts);
        rows.extend([key as f64, off, first, count as f64]);
    }
    if rows.is_empty() {
        return vec![];
    }
    packed(rows, PLAT_STRIDE, pts)
}

/// First and last `(x, y)` of each track's platform from `platform_way_in`: `(key, (ax, ay), (bx, by))`, ordered
/// from `-half` (toward `piece`'s a end) to `+half` (toward b).
pub(super) fn platform_ends_in(net: &Network, piece: u32, s: f64, platform: u16, keys: &[u8]) -> Vec<(u8, (f64, f64), (f64, f64))> {
    let buf = platform_way_in(net, piece, s, platform, keys, false);
    if buf.is_empty() {
        return vec![];
    }
    let n = buf[0] as usize;
    let pts_start = 1 + n * PLAT_STRIDE;
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let r = 1 + i * PLAT_STRIDE;
        let key = buf[r] as u8;
        let first = buf[r + 2] as usize;
        let count = buf[r + 3] as usize;
        if count >= 2 {
            let a = pts_start + first * PT_STRIDE;
            let b = pts_start + (first + count - 1) * PT_STRIDE;
            out.push((key, (buf[a], buf[a + 1]), (buf[b], buf[b + 1])));
        }
    }
    out
}

#[wasm_bindgen]
impl TrackApi {
    /// T-5473: numbers per row of `rail_polylines`, `line_polylines` and `stop_stand_points`, and per point:
    /// `[RAIL_STRIDE, LINE_STRIDE, STAND_STRIDE, PT_STRIDE, LINE_PT_STRIDE]` (`notes/T-5473-s5a.md`).
    pub fn polyline_strides() -> Vec<u32> {
        [RAIL_STRIDE, LINE_STRIDE, STAND_STRIDE, PT_STRIDE, LINE_PT_STRIDE].map(|v| v as u32).to_vec()
    }
    /// T-5473: every live track's rail and every single-lead link as drawn: `[rows, rows x RAIL_STRIDE, points]`, each
    /// row `[piece, track id (a lead: its single's piece), key (-1), slot (-1), way, kind (0 track, 1 lead), piece's
    /// tracks, built, the track's own kind (a lead: of the track it runs to), first point, point count]`, each point `[x, y, height]` m, a to b.
    pub fn rail_polylines(&self) -> Vec<f64> {
        let n = &self.w.net;
        rail_polylines_drawn(n, &(0..n.edge_count() as u32).collect::<Vec<_>>())
    }
    /// T-5473: `rail_polylines` of the live pieces among `pieces` (an edit's `dirty_edges` and their neighbours).
    pub fn rail_polylines_of(&self, pieces: &[u32]) -> Vec<f64> {
        rail_polylines_drawn(&self.w.net, pieces)
    }
    /// T-5473 / T-5833 / T-5852: every rail line's spines (forward plan and return spine) and branch rows (turn,
    /// terminal platform, alt terminus) along their rails (each routed row is an entry, or a piece of one cut where
    /// another row of its line ends on that piece; pieces of one entry are consecutive with the same entry): `[rows,
    /// rows x LINE_STRIDE, points]`, each row `[line, run,
    /// entry, piece, key, dir, from, to (the piece's window, m from a), flags (1 moved a, 2 moved b, 4 faded, 8
    /// blueprint, 16 turn, 32 terminal, 64 alt, 128 midway between neighbouring rails of a piece or a host track and its
    /// crossover, 256 a stroke row),
    /// app_entry (-1 on branches), stretch, node_a, node_b, branch (-1 on spines, per-line id from 0 on branches),
    /// drawn_by (T-6004: a row drawn by a stroke row, that stroke's index among its line's stroke rows; else -1), first
    /// point, point count]`, each point in travel order `[x, y, height, lane, ax, ay]`. Lane is the two rails' gap as a share of
    /// track pitch, zero for a single rail; `(ax, ay)` is the piece's left unit normal. Stroke rows follow routed rows in their lead row's columns.
    pub fn line_polylines(&self) -> Vec<f64> {
        line_polylines_in(self, &(0..self.w.net.line_count() as u32).collect::<Vec<_>>())
    }
    /// T-5473: `line_polylines` of the lines among `ids` (`take_changed_lines`).
    pub fn line_polylines_of(&self, ids: &[u32]) -> Vec<f64> {
        line_polylines_in(self, ids)
    }
    /// T-5473: where each drawn rail line's trains stand at each stop of each run, `STAND_STRIDE` numbers each: `[line,
    /// run, stop, node, serves, side, place, pinned (-1 each where the stored stops are not the run's), via run, via
    /// entry (the `line_polylines` spine entry it stands on, or -1 where the run is off its spine on a turn branch),
    /// piece, key, x, y, tx, ty]`, the tangent the way the run leaves.
    pub fn stop_stand_points(&self) -> Vec<f64> {
        stop_stands_in(self, &(0..self.w.net.line_count() as u32).collect::<Vec<_>>())
    }
    /// T-5473: `stop_stand_points` of the lines among `ids`.
    pub fn stop_stand_points_of(&self, ids: &[u32]) -> Vec<f64> {
        stop_stands_in(self, ids)
    }
    /// T-5770: per-track polylines of a platform centred at `(piece, s)` of length `platform` m on `keys`
    /// (`Network::platform_walk_from`), stitched across joints and cut to the platform: `[rows, rows x PLAT_STRIDE,
    /// points]`, each row `[key, off_at_s, first_pt, pt_count]`, each point `[x, y, height]` m from `-half` to `+half`.
    pub fn platform_way(&self, piece: u32, s: f64, platform: u16, keys: &[u8]) -> Vec<f64> {
        platform_way_in(&self.w.net, piece, s, platform, keys, false)
    }
    /// T-5770: `platform_way` for an existing anchor station `node`; empty for non-anchors.
    pub fn station_platform_way(&self, node: u32) -> Vec<f64> {
        let net = &self.w.net;
        let Some((e, mid)) = net.anchor_of(node) else { return vec![] };
        let keys = net.anchor_keys(node, e);
        net.as_drawn(Shown::Station(node), |net| platform_way_in(net, e, mid, net.platform_len(node), &keys, net.over_crossovers(node)))
    }
    /// `rail_polylines` of the last open-ground station preview's piece.
    pub fn preview_rails(&self) -> Vec<f64> {
        self.preview_rails.clone()
    }
    /// Its station's `station_slot_offs`.
    pub fn preview_slot_offs(&self) -> Vec<f64> {
        self.preview_slot_offs.clone()
    }
}

#[path = "i5.rs"]
mod i5;

#[cfg(test)]
#[path = "polylines_tests.rs"]
pub(super) mod polylines_tests;

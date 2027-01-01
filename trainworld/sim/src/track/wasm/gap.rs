//! Where a line's route fails or turns aside (`route_faults`, T-6515, T-6517, T-6516, T-7199):
//! missing track (1), one-way track (2), can't turn back (3), a gap bypassed by an automatic crossover (4) or
//! reversal (5), no route (6), or a detour over an hour (7).

use std::collections::{BTreeMap, HashMap, HashSet};
use std::f64::consts::PI;

use super::hop_way::HopWay;
use super::*;
use crate::track::compile::TrackId;
use crate::track::complexes::ComplexesOnce;
use crate::track::cross;
use crate::track::net::{path_dir, path_edge, path_key, Circuit, CycleInput, Reach, View};
use crate::track::params::{CYCLE_SETTLE_MAX, LEVEL_H};
use crate::track::runs::{autofill_in, exact_closed, PathHint, Runs};

const REASON_GAP: f64 = 1.0;
const REASON_ONE_WAY: f64 = 2.0;
const REASON_NO_TURN: f64 = 3.0;
const REASON_BY_CROSSOVER: f64 = 4.0;
const REASON_BY_REVERSAL: f64 = 5.0;
const REASON_NO_ROUTE: f64 = 6.0;
const REASON_TOO_LONG: f64 = 7.0;

struct TurnPlace {
    stop: u32,
    pt: [f64; 2],
    missing_return: bool,
}

const TIE_M: f64 = 1.0;
/// Lateral margin (m) subtracted from a piece's centre-line distance floor so offset rails are never skipped.
const LATERAL_PAD_M: f64 = 50.0;
/// Max walk (m) from an automatic crossover or reversal to the loose end it bypasses (`aside.py`).
const ASIDE_WALK_M: f64 = 2000.0;
/// Max sideways offset (m) between two unjoined ends facing each other at the same joint (`neartest.py`).
const JOINT_SIDE_M: f64 = 2.0;
/// Min angle (deg) between two pieces' headings out of a joint to count as facing each other (`neartest.py`).
const JOINT_FACE_DEG: f64 = 135.0;
/// Max reach (m) straight ahead from a loose end to a free end or track side (`neartest.py`).
const AHEAD_M: f64 = 50.0;
/// Distance (m) within which a free end ahead is accepted regardless of bearing cone (`neartest.py`).
const AHEAD_ANY_ANGLE_M: f64 = 4.0;
/// Half-angle (deg) of the straight-ahead search cone past `AHEAD_ANY_ANGLE_M` (`neartest.py`).
const CONE_DEG: f64 = 20.0;
/// Max angle (deg) between the loose end's forward heading and the target track's direction (`neartest.py`).
const MEET_DEG: f64 = 45.0;
/// Max vertical separation (levels) between a loose end and the track it lines up with (`neartest.py`).
const LEVEL_GAP: f64 = 0.5;
/// Skip a loose end within this distance (m) past a platform on its piece (E14, `neartest.py`).
const PLATFORM_PAST_M: f64 = 30.0;

enum PairGap {
    Joined,
    Gap(f64, [f64; 2], [f64; 2]),
    Unnamed,
}

pub(super) fn slot_track(net: &Network, e: u32, slot: usize) -> Option<TrackId> {
    let key = net.edge_recs.get(e as usize)?.recs().get(slot)?.key;
    net.piece_tracks(e).find(|&t| net.track(t).key == key)
}

/// Per-node cache of `Network::joined_at`, mapped to `TrackId` pairs so each joint is read at most once per query.
struct NodeJoins {
    cache: Vec<Option<Vec<((TrackId, usize), (TrackId, usize))>>>,
}

impl NodeJoins {
    fn new(net: &Network) -> Self {
        Self { cache: vec![None; net.node_count()] }
    }

    fn pairs(&mut self, net: &Network, n: u32) -> &[((TrackId, usize), (TrackId, usize))] {
        let i = n as usize;
        if i >= self.cache.len() {
            return &[];
        }
        if self.cache[i].is_none() {
            let pairs = net
                .joined_at(n)
                .into_iter()
                .filter_map(|((ea, wa, sa), (eb, wb, sb))| {
                    Some(((slot_track(net, ea, sa)?, wa), (slot_track(net, eb, sb)?, wb)))
                })
                .collect();
            self.cache[i] = Some(pairs);
        }
        self.cache[i].as_deref().unwrap_or(&[])
    }

    fn has_partner(&mut self, net: &Network, n: u32, t: TrackId, end: usize, tram: bool) -> bool {
        let me = (t, end);
        self.pairs(net, n).iter().any(|&(a, b)| {
            let other = if a == me {
                b.0
            } else if b == me {
                a.0
            } else {
                return false;
            };
            let piece = net.track(other).piece;
            piece != u32::MAX && !net.edge_barred(piece, tram)
        })
    }
}

struct SidePiece {
    edge: u32,
    a: [f64; 2],
    b: [f64; 2],
    plen: f64,
    keys: Vec<u8>,
}

/// Aggregated drawn ends of one piece at one joint within a part: `(piece, end_w, node, sum_x, sum_y, count)`.
type EndGroup = (u32, usize, u32, f64, f64, u32);

struct PartData {
    tracks: Vec<TrackId>,
    pieces: HashSet<u32>,
    side_pieces: Option<Vec<SidePiece>>,
    loose_ends: Option<Vec<EndGroup>>,
    all_ends: Option<Vec<EndGroup>>,
}

/// Connected components of tracks for one vehicle family (`tram`), filled lazily for tracks a stop asks about.
/// Each part caches its piece set, piece table, and grouped ends once per query.
struct Parts {
    tram: bool,
    /// 0 = not visited yet; otherwise 1-based part id.
    part: Vec<u32>,
    data: Vec<PartData>,
}

impl Parts {
    fn new(net: &Network, tram: bool) -> Self {
        Self { tram, part: vec![0; net.track_id_count()], data: vec![] }
    }

    fn part_of(&mut self, net: &Network, joins: &mut NodeJoins, start: TrackId) -> u32 {
        let idx = start.0 as usize;
        if idx >= self.part.len() {
            return 0;
        }
        if self.part[idx] != 0 {
            return self.part[idx];
        }
        let tr0 = net.track(start);
        if tr0.piece == u32::MAX || net.edge_barred(tr0.piece, self.tram) {
            return 0;
        }
        let id = (self.data.len() + 1) as u32;
        self.part[idx] = id;
        let mut tracks = vec![start];
        let mut pieces = HashSet::new();
        pieces.insert(tr0.piece);
        let mut head = 0;
        while head < tracks.len() {
            let t = tracks[head];
            head += 1;
            let piece = net.track(t).piece;
            for w in 0..2 {
                let n = net.end_node(piece, w as u32);
                let me = (t, w);
                for &(a, b) in joins.pairs(net, n) {
                    let next = if a == me {
                        b.0
                    } else if b == me {
                        a.0
                    } else {
                        continue;
                    };
                    let ni = next.0 as usize;
                    if ni >= self.part.len() || self.part[ni] != 0 {
                        continue;
                    }
                    let np = net.track(next).piece;
                    if np == u32::MAX || net.edge_barred(np, self.tram) {
                        continue;
                    }
                    self.part[ni] = id;
                    tracks.push(next);
                    pieces.insert(np);
                }
            }
        }
        self.data.push(PartData { tracks, pieces, side_pieces: None, loose_ends: None, all_ends: None });
        id
    }

    fn side_parts(&mut self, net: &Network, joins: &mut NodeJoins, tracks: &[TrackId]) -> Vec<u32> {
        let mut ids = vec![];
        for &t in tracks {
            let id = self.part_of(net, joins, t);
            if id != 0 && !ids.contains(&id) {
                ids.push(id);
            }
        }
        ids
    }

    fn share_piece(&self, parts_a: &[u32], parts_b: &[u32]) -> bool {
        for &pa in parts_a {
            let sa = &self.data[pa as usize - 1].pieces;
            for &pb in parts_b {
                let sb = &self.data[pb as usize - 1].pieces;
                let (small, big) = if sa.len() <= sb.len() { (sa, sb) } else { (sb, sa) };
                if small.iter().any(|e| big.contains(e)) {
                    return true;
                }
            }
        }
        false
    }

    fn ensure_side_pieces(&mut self, net: &Network, ids: &[u32]) {
        for &id in ids {
            let pd = &mut self.data[id as usize - 1];
            if pd.side_pieces.is_none() {
                pd.side_pieces = Some(build_side_pieces(net, &pd.tracks));
            }
        }
    }

    fn ensure_ends(&mut self, net: &Network, joins: &mut NodeJoins, ids: &[u32], loose_only: bool) {
        let tram = self.tram;
        for &id in ids {
            let pd = &mut self.data[id as usize - 1];
            let slot = if loose_only { &mut pd.loose_ends } else { &mut pd.all_ends };
            if slot.is_none() {
                *slot = Some(group_part_ends(net, joins, &pd.tracks, tram, loose_only));
            }
        }
    }

    fn side_pieces_of(&self, id: u32) -> &[SidePiece] {
        self.data[id as usize - 1].side_pieces.as_deref().unwrap_or(&[])
    }

    fn ends_of(&self, id: u32, loose_only: bool) -> &[EndGroup] {
        let pd = &self.data[id as usize - 1];
        if loose_only { pd.loose_ends.as_deref().unwrap_or(&[]) } else { pd.all_ends.as_deref().unwrap_or(&[]) }
    }
}

fn build_side_pieces(net: &Network, tracks: &[TrackId]) -> Vec<SidePiece> {
    let mut by_edge: BTreeMap<u32, Vec<u8>> = BTreeMap::new();
    for &t in tracks {
        let tr = net.track(t);
        if tr.piece != u32::MAX {
            by_edge.entry(tr.piece).or_default().push(tr.key);
        }
    }
    by_edge
        .into_iter()
        .map(|(edge, keys)| {
            let [a, b] = [0, 1].map(|w| net.line_end(edge, w)).map(|(x, y)| [x, y]);
            let plen = net.edge_pieces(edge).iter().map(|p| p.plen).sum();
            SidePiece { edge, a, b, plen, keys }
        })
        .collect()
}

fn group_part_ends(
    net: &Network,
    joins: &mut NodeJoins,
    tracks: &[TrackId],
    tram: bool,
    loose_only: bool,
) -> Vec<EndGroup> {
    let mut groups: HashMap<(u32, usize), (u32, f64, f64, u32)> = HashMap::new();
    for &t in tracks {
        let tr = net.track(t);
        if tr.piece == u32::MAX {
            continue;
        }
        for w in 0..2 {
            let n = net.end_node(tr.piece, w as u32);
            if loose_only && joins.has_partner(net, n, t, w, tram) {
                continue;
            }
            let s = if w == 0 { 0.0 } else { net.edge_len[tr.piece as usize] };
            let pt = net.rail(tr.piece, tr.key).point(s);
            let e = groups.entry((tr.piece, w)).or_insert((n, 0.0, 0.0, 0));
            e.1 += pt[0];
            e.2 += pt[1];
            e.3 += 1;
        }
    }
    groups.into_iter().map(|((piece, w), (n, sx, sy, cnt))| (piece, w, n, sx, sy, cnt)).collect()
}

fn collect_side_ends(parts: &Parts, ids: &[u32], from_b: bool, loose_only: bool, out: &mut Vec<(bool, u32, [f64; 2])>) {
    if ids.len() == 1 {
        for &(_, _, node, sx, sy, cnt) in parts.ends_of(ids[0], loose_only) {
            out.push((from_b, node, [sx / cnt as f64, sy / cnt as f64]));
        }
        return;
    }
    // Ends of one piece at one joint are one place even when its tracks lie in separate parts of this side.
    let mut merged: HashMap<(u32, usize), (u32, f64, f64, u32)> = HashMap::new();
    for &id in ids {
        for &(piece, w, node, sx, sy, cnt) in parts.ends_of(id, loose_only) {
            let e = merged.entry((piece, w)).or_insert((node, 0.0, 0.0, 0));
            e.1 += sx;
            e.2 += sy;
            e.3 += cnt;
        }
    }
    for (_, (node, sx, sy, cnt)) in merged {
        out.push((from_b, node, [sx / cnt as f64, sy / cnt as f64]));
    }
}

fn nearest_on(net: &Network, parts: &Parts, target_ids: &[u32], x: f64, y: f64, cap: f64, pad: f64) -> Option<([f64; 2], f64, u32, f64)> {
    let mut best: Option<([f64; 2], f64, u32, f64)> = None;
    let mut lim = cap;
    for &id in target_ids {
        for sp in parts.side_pieces_of(id) {
            let floor = ((sp.a[0] - x).hypot(sp.a[1] - y) + (sp.b[0] - x).hypot(sp.b[1] - y) - sp.plen) * 0.5 - pad;
            if floor > lim {
                continue;
            }
            let (s, _) = geom::project(net.edge_pieces(sp.edge), x, y);
            for &key in &sp.keys {
                let pt = net.rail(sp.edge, key).point(s);
                let d = (pt[0] - x).hypot(pt[1] - y);
                if d < lim {
                    lim = d;
                    best = Some(([pt[0], pt[1]], d, sp.edge, s));
                }
            }
        }
    }
    best
}

struct Cand {
    from_b: bool,
    node: u32,
    pt: [f64; 2],
    lb: f64,
}

#[derive(Clone, Copy)]
struct Best {
    score: f64,
    extra: f64,
    node: u32,
    from_b: bool,
    other_edge: u32,
    other_s: f64,
    pt_a: [f64; 2],
    pt_b: [f64; 2],
}

impl TrackApi {
    fn stop_tracks(&self, line: &Circuit, r: usize, i: usize, tram: bool) -> Vec<TrackId> {
        let net = &self.w.net;
        let rs = line.arriving(r, i);
        if rs.picked() && net.by_track(rs.node) {
            if let Some(place) = rs.place {
                let Some((e, slot, _)) = net.place_track(rs.node, rs.side, place) else {
                    return vec![];
                };
                if net.edge_barred(e, tram) {
                    return vec![];
                }
                let Some(t) = slot_track(net, e, slot) else {
                    return vec![];
                };
                return if net.platform_on(rs.node, t).is_some() { vec![t] } else { vec![] };
            }
        }
        self.one_way_station_tracks(rs.node, tram)
    }

    fn pair_gap(
        &self,
        joins: &mut NodeJoins,
        rail_parts: &mut Parts,
        tram_parts: &mut Parts,
        line: &Circuit,
        r: usize,
        i: usize,
        tram: bool,
    ) -> PairGap {
        let net = &self.w.net;
        let rs_a = &line.runs()[r][i];
        let rs_b = &line.runs()[r][i + 1];
        let tracks_a = self.stop_tracks(line, r, i, tram);
        let tracks_b = self.stop_tracks(line, r, i + 1, tram);
        if tracks_a.is_empty() || tracks_b.is_empty() {
            return PairGap::Unnamed;
        }
        let parts = if tram { &mut *tram_parts } else { &mut *rail_parts };
        let parts_a = parts.side_parts(net, joins, &tracks_a);
        let parts_b = parts.side_parts(net, joins, &tracks_b);
        if parts_a.is_empty() || parts_b.is_empty() {
            return PairGap::Unnamed;
        }
        if parts_a.iter().any(|p| parts_b.contains(p)) {
            return PairGap::Joined;
        }
        // Train line whose sides meet once tram track is allowed: not a gap.
        if !tram {
            let ta = self.stop_tracks(line, r, i, true);
            let tb = self.stop_tracks(line, r, i + 1, true);
            let tpa = tram_parts.side_parts(net, joins, &ta);
            let tpb = tram_parts.side_parts(net, joins, &tb);
            if tpa.iter().any(|p| tpb.contains(p)) {
                return PairGap::Unnamed;
            }
        }
        let parts = if tram { &mut *tram_parts } else { &mut *rail_parts };
        // Two sides holding different tracks of one piece: a missing crossover, not a gap.
        if parts.share_piece(&parts_a, &parts_b) {
            return PairGap::Unnamed;
        }

        parts.ensure_ends(net, joins, &parts_a, true);
        parts.ensure_ends(net, joins, &parts_b, true);
        let mut raw = vec![];
        collect_side_ends(parts, &parts_a, false, true, &mut raw);
        collect_side_ends(parts, &parts_b, true, true, &mut raw);
        if raw.is_empty() {
            parts.ensure_ends(net, joins, &parts_a, false);
            parts.ensure_ends(net, joins, &parts_b, false);
            collect_side_ends(parts, &parts_a, false, false, &mut raw);
            collect_side_ends(parts, &parts_b, true, false, &mut raw);
        }
        if raw.is_empty() {
            return PairGap::Unnamed;
        }

        parts.ensure_side_pieces(net, &parts_a);
        parts.ensure_side_pieces(net, &parts_b);

        let pa = [net.node_x[rs_a.node as usize], net.node_y[rs_a.node as usize]];
        let pb = [net.node_x[rs_b.node as usize], net.node_y[rs_b.node as usize]];
        // One scale per pair so triangle inequality holds for the lower bound.
        let k0 = net.k_at(pa[1]);
        let dist = |p: [f64; 2], q: [f64; 2]| (p[0] - q[0]).hypot(p[1] - q[1]) / k0;
        let direct = dist(pa, pb);

        let mut cands: Vec<Cand> = raw
            .into_iter()
            .map(|(from_b, node, pt)| {
                let lb = 0.5 * (dist(pa, pt) + dist(pt, pb) - direct).max(0.0);
                Cand { from_b, node, pt, lb }
            })
            .collect();
        cands.sort_by(|a, b| {
            a.lb.total_cmp(&b.lb)
                .then_with(|| a.node.cmp(&b.node))
                .then_with(|| a.from_b.cmp(&b.from_b))
                .then_with(|| a.pt[0].total_cmp(&b.pt[0]))
                .then_with(|| a.pt[1].total_cmp(&b.pt[1]))
        });

        let pad = LATERAL_PAD_M * k0;
        let mut min_score = f64::INFINITY;
        let mut near_best: Vec<Best> = vec![];
        for c in &cands {
            if c.lb > min_score + TIE_M {
                break;
            }
            let cap = if min_score.is_finite() { (min_score + TIE_M + 1e-6 - c.lb) * k0 } else { f64::INFINITY };
            let target = if c.from_b { &parts_a } else { &parts_b };
            let Some((other, d, other_edge, other_s)) = nearest_on(net, parts, target, c.pt[0], c.pt[1], cap, pad) else {
                continue;
            };
            let (pt_a, pt_b) = if c.from_b { (other, c.pt) } else { (c.pt, other) };
            let gap = d / k0;
            let extra = (dist(pa, pt_a) + gap + dist(pt_b, pb) - direct).max(0.0);
            let score = gap + 0.5 * extra;
            if score < min_score {
                min_score = score;
                near_best.retain(|b| b.score <= min_score + TIE_M);
            }
            if score <= min_score + TIE_M {
                near_best.push(Best { score, extra, node: c.node, from_b: c.from_b, other_edge, other_s, pt_a, pt_b });
            }
        }

        let Some(b) = near_best
            .into_iter()
            .min_by(|a, b| a.extra.total_cmp(&b.extra).then_with(|| a.node.cmp(&b.node)))
        else {
            return PairGap::Unnamed;
        };

        let other_pt = if b.from_b { b.pt_a } else { b.pt_b };
        let own_target = if b.from_b { &parts_b } else { &parts_a };
        if let Some((_, _, own_edge, own_s)) = nearest_on(net, parts, own_target, other_pt[0], other_pt[1], f64::INFINITY, pad) {
            let (edge_a, s_a, edge_b, s_b) = if b.from_b {
                (b.other_edge, b.other_s, own_edge, own_s)
            } else {
                (own_edge, own_s, b.other_edge, b.other_s)
            };
            let p = net.edge_pieces(edge_a);
            let q = net.edge_pieces(edge_b);
            let moved = cross::same_copy(p, q);
            let q_same = moved.as_deref().unwrap_or(q);
            let mut hits = vec![];
            cross::intersect_alignments(p, q_same, false, &mut hits);
            hits.sort_by(|&(sa, ta, _), &(sb, tb, _)| {
                ((sa - s_a).abs() + (ta - s_b).abs())
                    .total_cmp(&((sb - s_a).abs() + (tb - s_b).abs()))
                    .then_with(|| sa.total_cmp(&sb))
                    .then_with(|| ta.total_cmp(&tb))
            });
            let sep = |sa: f64, sb: f64| {
                let (xa, ya, _) = geom::pos_at(p, sa);
                let (xb, yb, _) = geom::pos_at(q_same, sb);
                (xa - xb).hypot(ya - yb)
            };
            let d0 = sep(s_a, s_b);
            for &(sx, tx, _) in &hits {
                let mut prev = d0;
                let mut closer = true;
                for frac in [0.25, 0.5, 0.75] {
                    let d = sep(s_a + frac * (sx - s_a), s_b + frac * (tx - s_b));
                    if d > prev + 1e-9 {
                        closer = false;
                        break;
                    }
                    prev = d;
                }
                if !closer {
                    continue;
                }
                let (hx, hy, _) = geom::pos_at(p, sx);
                let x_pt = [hx, hy];
                let extra = (dist(pa, x_pt) + dist(x_pt, pb) - direct).max(0.0);
                if 0.5 * extra <= 2.0 * b.score {
                    return PairGap::Gap(0.0, x_pt, x_pt);
                }
            }
        }

        let k_gap = net.k_at(0.5 * (b.pt_a[1] + b.pt_b[1]));
        let metres = (b.pt_a[0] - b.pt_b[0]).hypot(b.pt_a[1] - b.pt_b[1]) / k_gap;
        PairGap::Gap(metres, b.pt_a, b.pt_b)
    }

    fn turn_place(&self, line: u32, runs: &Runs) -> Option<TurnPlace> {
        let net = &self.w.net;
        if !net.line_broken.get(line as usize).copied().unwrap_or(false) {
            return None;
        }
        let path = net.line_path(line);
        if path.is_empty() {
            return None;
        }
        let back = net.back_path(line).unwrap_or_default();
        if net.gone_entry([path, &back]).is_some()
            || path.iter().chain(back.iter()).any(|&p| net.entry_track(p).is_none())
        {
            return None;
        }
        let ((r, k), missing_return) = net.line_gap_with_source(runs, path, &back)?;
        if exact_closed(&runs[0]) && r == 1 {
            return None;
        }
        let entry = if r == 0 { path[k] } else { back[k] };
        let node = net.path_nodes(entry).1;
        if !net.node_ok(node) {
            return None;
        }
        let pt = [net.node_x[node as usize], net.node_y[node as usize]];
        let stop = runs
            .iter()
            .flatten()
            .filter(|rs| net.node_ok(rs.node))
            .min_by(|a, b| {
                let da = (net.node_x[a.node as usize] - pt[0]).hypot(net.node_y[a.node as usize] - pt[1]);
                let db = (net.node_x[b.node as usize] - pt[0]).hypot(net.node_y[b.node as usize] - pt[1]);
                da.total_cmp(&db).then_with(|| a.serves.cmp(&b.serves))
            })?
            .serves;
        Some(TurnPlace { stop, pt, missing_return })
    }

    fn line_runs_for(&self, line: u32, station: u32, cx: &ComplexesOnce) -> Option<(Circuit, bool)> {
        let net = &self.w.net;
        if !net.line_ok(line) || net.is_bus(line) || net.is_ferry(line) {
            return None;
        }
        if station == u32::MAX {
            return Some((net.circuit(line).clone(), net.run_type([net.line_stops(line), &crate::track::runs::all_nodes(net.line_runs(line))], net.line_pick[line as usize]) == TrainType::Tram));
        }
        if !net.node_ok(station) {
            return None;
        }
        let orders = slot_orders(net.line_stops(line), station, net.line_balloon(line));
        let first = orders.first()?;
        let from = net.edit_from(line);
        let view = from.see_stops(net, &Runs::default(), first, net.circuit(line), net.line_pick[line as usize]);
        let runs = autofill_in(net, net.line_runs(line), first, self.line_one_way(line), PathHint::Search(view), cx);
        Some((Circuit::new(runs), net.run_type([first, &[]], view.pick) == TrainType::Tram))
    }

    /// The stops of the hop an opposed joint alone keeps `line` from running over `runs` (`line_runs_for`), and where the
    /// rails meet. For a refused `station`, only a hop that touches it: any other the line already has.
    fn opposed_place(&self, line: u32, station: u32, runs: &Runs) -> Option<(u32, u32, [f64; 2])> {
        let net = &self.w.net;
        let from = net.edit_from(line);
        let pick = net.line_pick[line as usize];
        let view = if station == u32::MAX { View::of_built(net.line_constructed(line)).with_pick(pick) } else { from.see_stops(net, runs, &[], net.circuit(line), pick) };
        let joint = CycleInput::opposed_joint(net, line, runs, view)?;
        let (a, b) = (runs[joint.run][joint.stop].serves, runs[joint.run][joint.stop + 1].serves);
        if station != u32::MAX && a != station && b != station {
            return None;
        }
        let (lo, hi) = net.path_window(joint.into)?;
        let pt = net.rail(path_edge(joint.into), path_key(joint.into)).point(if path_dir(joint.into) == 0 { hi } else { lo });
        Some((a, b, [pt[0], pt[1]]))
    }

    /// Walk straight on from track `start` out of end `start_w` along joined non-crossover tracks until reaching a loose
    /// end, stopping at `ASIDE_WALK_M` or `limit_stop`.
    fn walk_on(
        &self,
        joins: &mut NodeJoins,
        start: TrackId,
        start_w: usize,
        tram: bool,
        limit_stop: u32,
    ) -> Option<(TrackId, usize)> {
        let net = &self.w.net;
        let mut cur_t = start;
        let mut cur_w = start_w;
        let mut walked = 0.0;
        let mut seen = HashSet::new();
        while seen.insert(cur_t) {
            let piece = net.track(cur_t).piece;
            if piece == u32::MAX {
                return None;
            }
            let node = net.end_node(piece, cur_w as u32);
            if node == limit_stop {
                return None;
            }
            let h_out = head_in(net, piece, cur_w) + PI;
            let me = (cur_t, cur_w);
            let mut next: Option<(f64, TrackId, usize)> = None;
            for &(a, b) in joins.pairs(net, node) {
                let (ot, ow) = if a == me {
                    b
                } else if b == me {
                    a
                } else {
                    continue;
                };
                let np = net.track(ot).piece;
                if np == u32::MAX || net.edge_barred(np, tram) || net.is_crossover_single(np) || self.w.net.is_auto_turnback(np) {
                    continue;
                }
                let turn = ang_deg(head_in(net, np, ow), h_out);
                if next.is_none_or(|(best, _, _)| turn < best) {
                    next = Some((turn, ot, ow));
                }
            }
            let Some((_, nt, nw)) = next else {
                return Some((cur_t, cur_w));
            };
            let np = net.track(nt).piece;
            if net.stops_cut_on(np).any(|s| s == limit_stop) {
                return None;
            }
            walked += net.edge_len[np as usize];
            if walked > ASIDE_WALK_M {
                return None;
            }
            cur_t = nt;
            cur_w = 1 - nw;
        }
        None
    }

    /// Whether loose end `(t, w)` looks meant to join track at the same joint or straight ahead (`neartest.py`).
    fn lined_up(&self, joins: &mut NodeJoins, t: TrackId, w: usize, tram: bool) -> Option<(f64, [f64; 2], [f64; 2])> {
        let net = &self.w.net;
        let e = net.track(t).piece;
        if e == u32::MAX || !net.edge_ok(e) {
            return None;
        }
        let node = net.end_node(e, w as u32);
        let s_me = if w == 0 { 0.0 } else { net.edge_len[e as usize] };
        let rail_me = net.rail(e, net.track(t).key);
        let [x, y, z_me] = rail_me.point(s_me);
        let pt_a = [x, y];
        let h_me = head_in(net, e, w);
        let off_me = rail_me.off_at(s_me);
        let side_me = net.place_past(node, e << 1 | w as u32, off_me);

        // Same joint: a free end of another piece at this node facing us within `JOINT_SIDE_M`.
        let mut best_joint: Option<(f64, [f64; 2])> = None;
        for &c in net.node_ports[node as usize].ends() {
            let oe = c >> 1;
            let ov = (c & 1) as usize;
            if oe == e || !net.edge_ok(oe) || net.edge_barred(oe, tram) || net.is_crossover_single(oe) {
                continue;
            }
            if ang_deg(h_me, head_in(net, oe, ov)) < JOINT_FACE_DEG {
                continue;
            }
            let s_o = if ov == 0 { 0.0 } else { net.edge_len[oe as usize] };
            for ot in net.piece_tracks(oe) {
                if joins.has_partner(net, node, ot, ov, tram) {
                    continue;
                }
                let rail_o = net.rail(oe, net.track(ot).key);
                let off_o = rail_o.off_at(s_o);
                let side_o = net.place_past(node, c, off_o);
                let g = (side_me + side_o).abs();
                if g <= JOINT_SIDE_M && best_joint.is_none_or(|(bg, _)| g < bg) {
                    let p = rail_o.point(s_o);
                    best_joint = Some((g, [p[0], p[1]]));
                }
            }
        }
        if let Some((_, pt_b)) = best_joint {
            let k_gap = net.k_at(0.5 * (pt_a[1] + pt_b[1]));
            let metres = (pt_a[0] - pt_b[0]).hypot(pt_a[1] - pt_b[1]) / k_gap;
            return Some((metres, pt_a, pt_b));
        }

        // Skip the straight-ahead check at a platform's own buffer end (E14, `aside.py` order: same-joint first).
        if at_platform(net, e, w) {
            return None;
        }

        // Ahead: a free end or track side of another piece within `AHEAD_M`.
        let k = net.k_at(y);
        let h = h_me + PI;
        let (ux, uy) = (h.cos(), h.sin());
        let box_r = (AHEAD_M + LATERAL_PAD_M) * k;
        // `in_box` returns None only when the grid has fewer cells than this ~200 m box (<= 3 cells total).
        let cands = net.grid.in_box([x - box_r, y - box_r, x + box_r, y + box_r])
            .unwrap_or_else(|| (0..net.edge_count() as u32).collect());
        let here = net.node_ports[node as usize].ends();
        let max_dz = LEVEL_GAP * LEVEL_H;
        let mut best_m = f64::INFINITY;
        let mut best_pt: Option<[f64; 2]> = None;

        for oe in cands {
            if oe == e
                || !net.edge_ok(oe)
                || net.edge_barred(oe, tram)
                || net.is_crossover_single(oe)
                || here.iter().any(|&c| (c >> 1) == oe)
            {
                continue;
            }
            for ov in 0..2 {
                if ang_deg(h, head_in(net, oe, ov)) > MEET_DEG {
                    continue;
                }
                let onode = net.end_node(oe, ov as u32);
                let s_o = if ov == 0 { 0.0 } else { net.edge_len[oe as usize] };
                for ot in net.piece_tracks(oe) {
                    if joins.has_partner(net, onode, ot, ov, tram) {
                        continue;
                    }
                    let [ex, ey, ez] = net.rail(oe, net.track(ot).key).point(s_o);
                    let dm = (ex - x).hypot(ey - y) / k;
                    if dm > AHEAD_M || (ez - z_me).abs() > max_dz {
                        continue;
                    }
                    if dm > AHEAD_ANY_ANGLE_M && ang_deg(h, (ey - y).atan2(ex - x)) > CONE_DEG {
                        continue;
                    }
                    if dm < best_m {
                        best_m = dm;
                        best_pt = Some([ex, ey]);
                    }
                }
            }
            let (_, d_proj) = net.project(oe, x, y);
            if d_proj / k > AHEAD_M + LATERAL_PAD_M {
                continue;
            }
            let vert = net.edge_vert(oe);
            let len_o = net.edge_len[oe as usize];
            for ot in net.piece_tracks(oe) {
                let chords = net.rail(oe, net.track(ot).key).chords(0.0, len_o);
                for ch in chords {
                    let (x0, y0) = (ch.x0, ch.y0);
                    let (sx, sy) = (ch.th0.cos() * ch.plen, ch.th0.sin() * ch.plen);
                    let den = ux * sy - uy * sx;
                    if den.abs() < 1e-9 {
                        continue;
                    }
                    let f = ((x0 - x) * sy - (y0 - y) * sx) / den;
                    let g = ((x0 - x) * uy - (y0 - y) * ux) / den;
                    let dm = f / k;
                    if f > 0.0 && (0.0..=1.0).contains(&g) && dm <= AHEAD_M {
                        let a = ang_deg(h, ch.th0);
                        if a.min(180.0 - a) > MEET_DEG {
                            continue;
                        }
                        let z_hit = geom::height_at(vert, ch.s0 + g * ch.len);
                        if (z_hit - z_me).abs() > max_dz {
                            continue;
                        }
                        if dm < best_m - 1e-6 {
                            best_m = dm;
                            best_pt = Some([x + ux * f, y + uy * f]);
                        }
                    }
                }
            }
        }
        let pt_b = best_pt?;
        let k_gap = net.k_at(0.5 * (pt_a[1] + pt_b[1]));
        let metres = (pt_a[0] - pt_b[0]).hypot(pt_a[1] - pt_b[1]) / k_gap;
        Some((metres, pt_a, pt_b))
    }

    /// Rule B (T-6516): on a running line, mark the first gap an automatic crossover or free-turn reversal gets around.
    fn aside_place(
        &self,
        line: u32,
        runs: &Runs,
        tram: bool,
        joins: &mut Option<NodeJoins>,
    ) -> Option<(f64, u32, u32, f64, [f64; 2], [f64; 2])> {
        let net = &self.w.net;
        let path0 = net.line_path(line);
        if path0.is_empty() {
            return None;
        }
        let back_owned: Vec<PathEntry> = if runs[1].len() >= 2 {
            if let Some(bp) = net.back_path(line).filter(|b| !b.is_empty()) {
                bp
            } else {
                let s0: Vec<u32> = runs[0].iter().map(|s| s.node).collect();
                net.return_path(&s0, path0, None)
            }
        } else {
            vec![]
        };
        let run_paths: [&[PathEntry]; 2] = [path0, &back_owned];
        let mut shunt_m = None;

        for (r, &path) in run_paths.iter().enumerate() {
            if path.len() < 2 || runs[r].len() < 2 {
                continue;
            }
            let mut stop_nodes: Option<Vec<u32>> = None;
            let mut places: Option<Option<Vec<usize>>> = None;

            for q in 1..path.len() {
                let (p0, p1) = (path[q - 1], path[q]);
                let (e0, e1) = (path_edge(p0), path_edge(p1));
                let auto0 = self.w.net.is_auto_turnback(e0);
                let auto1 = self.w.net.is_auto_turnback(e1);
                let enter_xo = auto1 && !auto0;
                let leave_xo = auto0 && !auto1;
                let rev = !enter_xo && !leave_xo && net.turns_back(p0, p1) && {
                    let sn = stop_nodes.get_or_insert_with(|| runs[r].iter().map(|s| s.node).collect());
                    let turn_n = net.path_nodes(p1).0;
                    !sn.contains(&turn_n) && net.free_turn(*shunt_m.get_or_insert_with(|| net.shunt_m(&net.line_run_stops(line))), sn, path, q)
                };
                if !enter_xo && !leave_xo && !rev {
                    continue;
                }

                let (track, start_w, reason, forward) = if enter_xo {
                    let Some(t) = net.entry_track(p0) else { continue };
                    (t, 1 - path_dir(p0) as usize, REASON_BY_CROSSOVER, true)
                } else if leave_xo {
                    let Some(t) = net.entry_track(p1) else { continue };
                    (t, path_dir(p1) as usize, REASON_BY_CROSSOVER, false)
                } else {
                    let Some(t) = net.entry_track(p0) else { continue };
                    (t, 1 - path_dir(p0) as usize, REASON_BY_REVERSAL, true)
                };

                let sn = stop_nodes.get_or_insert_with(|| runs[r].iter().map(|s| s.node).collect());
                let pos = places.get_or_insert_with(|| net.stop_places(line, r as u8, sn, path).map(|(p, _)| p));
                let (from, to, limit_stop) = if let Some(pos) = pos {
                    let j = pos.partition_point(|&p| p < q).saturating_sub(1).min(runs[r].len() - 2);
                    (runs[r][j].serves, runs[r][j + 1].serves, if forward { runs[r][j + 1].node } else { runs[r][j].node })
                } else {
                    (runs[r][0].serves, runs[r][runs[r].len() - 1].serves, u32::MAX)
                };

                let j = joins.get_or_insert_with(|| NodeJoins::new(net));
                let Some((end_t, end_w)) = self.walk_on(j, track, start_w, tram, limit_stop) else {
                    continue;
                };
                if let Some((metres, pt_a, pt_b)) = self.lined_up(j, end_t, end_w, tram) {
                    return Some((reason, from, to, metres, pt_a, pt_b));
                }
            }
        }
        None
    }
}

/// Heading (rad) pointing into piece `e` from its end `w` (0 = a, 1 = b).
fn head_in(net: &Network, e: u32, w: usize) -> f64 {
    let s = if w == 0 { 0.0 } else { net.edge_len[e as usize] };
    let (_, _, th) = geom::pos_at(net.edge_pieces(e), s);
    if w == 0 { th } else { th + PI }
}

/// Unsigned angle difference in degrees, in `[0, 180]`.
fn ang_deg(a: f64, b: f64) -> f64 {
    geom::wrap(a - b).abs().to_degrees()
}

/// Whether end `w` of piece `e` is at a platform or within `PLATFORM_PAST_M` past one on `e` (E14).
fn at_platform(net: &Network, e: u32, w: usize) -> bool {
    let node = net.end_node(e, w as u32);
    if net.platform_len(node) > 0 {
        return true;
    }
    let len = net.edge_len[e as usize];
    for &(_, s_cut, m) in net.cuts_of(e) {
        let plen = net.platform_len(m) as f64;
        if plen > 0.0 {
            let d = if w == 0 { s_cut } else { len - s_cut };
            if d <= plen * 0.5 + PLATFORM_PAST_M {
                return true;
            }
        }
    }
    let other = net.end_node(e, (1 - w) as u32);
    let olen = net.platform_len(other) as f64;
    olen > 0.0 && len <= olen * 0.5 + PLATFORM_PAST_M
}

fn track_middle(net: &Network, t: TrackId) -> [f64; 2] {
    let tr = net.track(t);
    let pt = net.rail(tr.piece, tr.key).point(0.5 * net.edge_len[tr.piece as usize]);
    [pt[0], pt[1]]
}

#[wasm_bindgen]
impl TrackApi {
    /// T-6515, T-6517, T-6516, T-7199: where each queried line's route fails or turns aside, as flat rows of 9:
    /// `[line, reason, from, to, metres, lon a, lat a, lon b, lat b]`.
    /// - `stations[k]` is the refused station node id for `lines[k]`, or `u32::MAX` for the line as it stands.
    /// - `reason`: `1` = missing track (gap), `2` = one-way track running the wrong way, `3` = can't turn back,
    ///   `4` = gap bypassed by an automatic crossover, `5` = gap bypassed by a reversal, `6` = no route,
    ///   `7` = first hop over an hour slower than the quickest track (R123).
    /// - Reason 2 marks the joint where opposite directions meet when that alone stops the line (`CycleInput::opposed_joint`),
    ///   with the hop it stops; else the middle of the first track of a hop that runs the wrong way. A train passes through
    ///   a middle stop, so a hop that is only reached by turning there counts as one.
    /// - `from`, `to`: station node ids (`RunStop::serves`) in travel order (swapped on the return run; equal for reason 3).
    /// - `metres`: straight-line ground metres between point a and point b (`k_at` at the gap); `0` for reasons 2, 3, 6 and 7.
    /// - `lon a, lat a` is on `from`'s side (or the loose end for reasons 4-5, or `from` for reasons 6-7);
    ///   `lon b, lat b` is on `to`'s side (or the point it lines up with, or `to` for reasons 6-7; equal for reasons 2 and 3).
    /// - At most one row per line; no row means no named fault was found, or `line` is a bus, ferry, or dead line.
    ///   Match rows by `line`, not by index in the input slice.
    pub fn route_faults(&self, lines: &[u32], stations: &[u32]) -> Vec<f64> {
        // An open Issues list asks again on each edit. Only an inferred turn has a fallback.
        let mut left = CYCLE_SETTLE_MAX;
        self.route_faults_with_budget(lines, stations, &mut left)
    }
}

impl TrackApi {
    pub(super) fn route_faults_with_budget(&self, lines: &[u32], stations: &[u32], left: &mut usize) -> Vec<f64> {
        let net = &self.w.net;
        let mut joins: Option<NodeJoins> = None;
        let mut rail_parts: Option<Parts> = None;
        let mut tram_parts: Option<Parts> = None;
        let cx = ComplexesOnce::new();
        let f = net.frame();
        let mut out = vec![];
        let mut push = |line: u32, reason: f64, from: u32, to: u32, metres: f64, pt_a: [f64; 2], pt_b: [f64; 2]| {
            let (lon_a, lat_a) = f.to_lonlat(pt_a[0], pt_a[1]);
            let (lon_b, lat_b) = f.to_lonlat(pt_b[0], pt_b[1]);
            out.extend([line as f64, reason, from as f64, to as f64, metres, lon_a, lat_a, lon_b, lat_b]);
        };
        for (&line, &station) in lines.iter().zip(stations) {
            let Some((circuit, tram)) = self.line_runs_for(line, station, &cx) else {
                continue;
            };
            let runs = circuit.runs();
            if station == u32::MAX && !self.line_broken(line) {
                if let Some((reason, from, to, metres, pt_a, pt_b)) = self.aside_place(line, runs, tram, &mut joins) {
                    push(line, reason, from, to, metres, pt_a, pt_b);
                }
                continue;
            }
            let joins = joins.get_or_insert_with(|| NodeJoins::new(net));
            let rail_parts = rail_parts.get_or_insert_with(|| Parts::new(net, false));
            let tram_parts = tram_parts.get_or_insert_with(|| Parts::new(net, true));
            let open = !exact_closed(&runs[0]);
            // (a gap on any hop comes first: track there lays again the crossovers that turn trains at a one-way piece)
            let mut found = false;
            let mut against = None;
            'line: for r in 0..runs.len() {
                for i in 0..runs[r].len().saturating_sub(1) {
                    match self.pair_gap(joins, rail_parts, tram_parts, &circuit, r, i, tram) {
                        PairGap::Gap(metres, pt_a, pt_b) => {
                            push(line, REASON_GAP, runs[r][i].serves, runs[r][i + 1].serves, metres, pt_a, pt_b);
                            found = true;
                            break 'line;
                        }
                        PairGap::Joined if against.is_none() => {
                            let end_xo = open && i == 0 && self.w.net.turnbacks_enabled();
                            if let HopWay::Against(tk) = self.hop_way(runs[r][i].node, runs[r][i + 1].node, tram, end_xo) {
                                against = Some((runs[r][i].serves, runs[r][i + 1].serves, tk));
                                // (a stop clicked now is refused here, whatever stopped the line before)
                                if station != u32::MAX { break 'line; }
                            }
                        }
                        PairGap::Joined | PairGap::Unnamed => {}
                    }
                }
            }
            if found {
                continue;
            }
            let one_way = self.opposed_place(line, station, runs).or_else(|| against.map(|(from, to, tk)| (from, to, track_middle(net, tk))));
            if let Some((from, to, pt)) = one_way {
                push(line, REASON_ONE_WAY, from, to, 0.0, pt, pt);
            } else if station == u32::MAX {
                // A missing stored return can also mean the search refused a hop after the turn.
                let place = self.turn_place(line, runs);
                let mut own = CYCLE_SETTLE_MAX;
                let budget = match place {
                    Some(TurnPlace { missing_return: false, .. }) => None,
                    Some(_) => Some(&mut *left),
                    None => Some(&mut own),
                };
                let reach = budget.and_then(|n| CycleInput::reach(net, line, View::of_built(net.line_constructed(line)), n));
                if let Some(Reach::Fails { run, stop, next, turn, late }) = reach {
                    let a = runs[run][stop];
                    let b = runs[run][next];
                    let against = (!late && !turn && stop > 0).then(|| self.hop_way_through(a.node, b.node, tram));
                    if let Some(HopWay::Against(tk)) = against {
                        let pt = track_middle(net, tk);
                        push(line, REASON_ONE_WAY, a.serves, b.serves, 0.0, pt, pt);
                    } else if net.node_ok(a.node) && net.node_ok(b.node) {
                        let pt_a = [net.node_x[a.node as usize], net.node_y[a.node as usize]];
                        let pt_b = [net.node_x[b.node as usize], net.node_y[b.node as usize]];
                        let reason = if late { REASON_TOO_LONG } else if turn { REASON_NO_TURN } else { REASON_NO_ROUTE };
                        push(line, reason, a.serves, b.serves, 0.0, pt_a, pt_b);
                    }
                } else if let Some(TurnPlace { stop, pt, .. }) = place {
                    push(line, REASON_NO_TURN, stop, stop, 0.0, pt, pt);
                }
            }
        }
        out
    }
}

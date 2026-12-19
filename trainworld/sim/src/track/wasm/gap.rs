//! Where a line's route fails (`route_faults`, T-6515, T-6517): missing track (1), one-way track (2), or can't turn back (3).

use std::collections::{BTreeMap, HashMap, HashSet};

use super::lines::HopWay;
use super::*;
use crate::track::compile::TrackId;
use crate::track::complexes::ComplexesOnce;
use crate::track::runs::{autofill_in, departing, exact_closed, Runs};

const REASON_GAP: f64 = 1.0;
const REASON_ONE_WAY: f64 = 2.0;
const REASON_NO_TURN: f64 = 3.0;
const TIE_M: f64 = 1.0;
/// Lateral margin (m) subtracted from a piece's centre-line distance floor so offset rails are never skipped.
const LATERAL_PAD_M: f64 = 50.0;

enum PairGap {
    Joined,
    Gap(f64, [f64; 2], [f64; 2]),
    Unnamed,
}

fn slot_track(net: &Network, e: u32, slot: usize) -> Option<TrackId> {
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
            let a = net.edge_a[edge as usize] as usize;
            let b = net.edge_b[edge as usize] as usize;
            let plen = net.edge_pieces(edge).iter().map(|p| p.plen).sum();
            SidePiece { edge, a: [net.node_x[a], net.node_y[a]], b: [net.node_x[b], net.node_y[b]], plen, keys }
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

fn nearest_on(net: &Network, parts: &Parts, target_ids: &[u32], x: f64, y: f64, cap: f64, pad: f64) -> Option<([f64; 2], f64)> {
    let mut best: Option<([f64; 2], f64)> = None;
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
                    best = Some(([pt[0], pt[1]], d));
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
    pt_a: [f64; 2],
    pt_b: [f64; 2],
}

impl TrackApi {
    fn stop_tracks(&self, runs: &Runs, r: usize, i: usize, tram: bool) -> Vec<TrackId> {
        let net = &self.w.net;
        // A shared end's pin lives on its arriving copy (`share_ends`), never its departing copy.
        let rs = if departing(runs, r, i) { runs[1 - r].last().unwrap() } else { &runs[r][i] };
        if rs.is_pinned() && net.by_track(rs.node) {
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
        runs: &Runs,
        r: usize,
        i: usize,
        tram: bool,
    ) -> PairGap {
        let net = &self.w.net;
        let rs_a = &runs[r][i];
        let rs_b = &runs[r][i + 1];
        let tracks_a = self.stop_tracks(runs, r, i, tram);
        let tracks_b = self.stop_tracks(runs, r, i + 1, tram);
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
            let ta = self.stop_tracks(runs, r, i, true);
            let tb = self.stop_tracks(runs, r, i + 1, true);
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
            let Some((other, d)) = nearest_on(net, parts, target, c.pt[0], c.pt[1], cap, pad) else {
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
                near_best.push(Best { score, extra, node: c.node, pt_a, pt_b });
            }
        }

        let Some(b) = near_best
            .into_iter()
            .min_by(|a, b| a.extra.total_cmp(&b.extra).then_with(|| a.node.cmp(&b.node)))
        else {
            return PairGap::Unnamed;
        };
        let k_gap = net.k_at(0.5 * (b.pt_a[1] + b.pt_b[1]));
        let metres = (b.pt_a[0] - b.pt_b[0]).hypot(b.pt_a[1] - b.pt_b[1]) / k_gap;
        PairGap::Gap(metres, b.pt_a, b.pt_b)
    }

    fn turn_place(&self, line: u32, runs: &Runs) -> Option<(u32, [f64; 2])> {
        let net = &self.w.net;
        if !net.line_broken.get(line as usize).copied().unwrap_or(false) {
            return None;
        }
        let path = net.line_path(line);
        if path.is_empty() {
            return None;
        }
        let back = net.back_path(line).unwrap_or_default();
        if net.dead_step([path, &back]).is_some()
            || path.iter().chain(back.iter()).any(|&p| net.entry_track(p).is_none())
        {
            return None;
        }
        let (r, k) = net.line_gap(runs, path, &back)?;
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
        Some((stop, pt))
    }

    fn line_runs_for(&self, line: u32, station: u32, cx: &ComplexesOnce) -> Option<(Runs, bool)> {
        let net = &self.w.net;
        if !net.line_ok(line) || net.is_bus(line) || net.is_ferry(line) {
            return None;
        }
        if station == u32::MAX {
            return Some((net.line_runs(line).clone(), net.line_tram(line)));
        }
        if !net.node_ok(station) {
            return None;
        }
        let orders = slot_orders(net.line_stops(line), station, net.line_balloon(line));
        let first = orders.first()?;
        let runs = autofill_in(net, net.line_runs(line), first, self.line_one_way(line), None, cx);
        Some((runs, net.stops_tram(first)))
    }
}

#[wasm_bindgen]
impl TrackApi {
    /// T-6515, T-6517: where each queried line's route fails, as flat rows of 9:
    /// `[line, reason, from, to, metres, lon a, lat a, lon b, lat b]`.
    /// - `stations[k]` is the refused station node id for `lines[k]`, or `u32::MAX` for the line as it stands.
    /// - `reason`: `1` = missing track (gap), `2` = one-way track running the wrong way, `3` = can't turn back.
    /// - `from`, `to`: station node ids (`RunStop::serves`) in travel order (swapped on the return run; equal for reason 3).
    /// - `metres`: straight-line ground metres between point a and point b (`k_at` at the gap); `0` for reasons 2 and 3.
    /// - `lon a, lat a` is on `from`'s side; `lon b, lat b` is on `to`'s side (equal for reasons 2 and 3).
    /// - At most one row per line; no row means no named fault was found, or `line` is a bus, ferry, or dead line.
    ///   Match rows by `line`, not by index in the input slice.
    pub fn route_faults(&self, lines: &[u32], stations: &[u32]) -> Vec<f64> {
        let net = &self.w.net;
        let mut joins = NodeJoins::new(net);
        let mut rail_parts = Parts::new(net, false);
        let mut tram_parts = Parts::new(net, true);
        let cx = ComplexesOnce::new();
        let f = net.frame();
        let mut out = vec![];
        for (&line, &station) in lines.iter().zip(stations) {
            let Some((runs, tram)) = self.line_runs_for(line, station, &cx) else {
                continue;
            };
            let open = !exact_closed(&runs[0]);
            let mut found = false;
            'line: for r in 0..runs.len() {
                for i in 0..runs[r].len().saturating_sub(1) {
                    match self.pair_gap(&mut joins, &mut rail_parts, &mut tram_parts, &runs, r, i, tram) {
                        PairGap::Gap(metres, pt_a, pt_b) => {
                            let (lon_a, lat_a) = f.to_lonlat(pt_a[0], pt_a[1]);
                            let (lon_b, lat_b) = f.to_lonlat(pt_b[0], pt_b[1]);
                            out.extend([
                                line as f64,
                                REASON_GAP,
                                runs[r][i].serves as f64,
                                runs[r][i + 1].serves as f64,
                                metres,
                                lon_a,
                                lat_a,
                                lon_b,
                                lat_b,
                            ]);
                            found = true;
                            break 'line;
                        }
                        PairGap::Joined => {
                            let end_xo = open && i == 0 && self.turnbacks_enabled();
                            if let HopWay::Against(tk) = self.hop_way(runs[r][i].node, runs[r][i + 1].node, tram, end_xo) {
                                let tr = net.track(tk);
                                let pt = net.rail(tr.piece, tr.key).point(0.5 * net.edge_len[tr.piece as usize]);
                                let (lon, lat) = f.to_lonlat(pt[0], pt[1]);
                                out.extend([
                                    line as f64,
                                    REASON_ONE_WAY,
                                    runs[r][i].serves as f64,
                                    runs[r][i + 1].serves as f64,
                                    0.0,
                                    lon,
                                    lat,
                                    lon,
                                    lat,
                                ]);
                                found = true;
                                break 'line;
                            }
                        }
                        PairGap::Unnamed => {}
                    }
                }
            }
            if !found && station == u32::MAX {
                if let Some((stop, pt)) = self.turn_place(line, &runs) {
                    let (lon, lat) = f.to_lonlat(pt[0], pt[1]);
                    out.extend([
                        line as f64,
                        REASON_NO_TURN,
                        stop as f64,
                        stop as f64,
                        0.0,
                        lon,
                        lat,
                        lon,
                        lat,
                    ]);
                }
            }
        }
        out
    }
}
